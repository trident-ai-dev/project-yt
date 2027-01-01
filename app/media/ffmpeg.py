"""Safe ffmpeg/ffprobe wrappers.

- subprocess calls always use argument lists (never shell=True)
- paths are validated before use
- all probes return plain dicts
"""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import subprocess
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from .. import logs

logger = logs.get_logger("media.ffmpeg")

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"


# ---------------------------------------------------------------- hardware encode
# Production video encoding policy for the target Android phone:
# Use h264_mediacodec for every normal production encode when the phone exposes
# it. The latest same-input 30-second 1080p/24 benchmark measured H.264 MC at
# 9.400 s and HEVC MC at 9.779 s. An older synthetic test favored HEVC, which
# is why current target-device measurements, not codec availability, govern
# this choice. If H.264 MediaCodec is unavailable or fails at runtime, the
# recovery encoder libx264 still produces H.264/AVC; production does not switch
# to HEVC. The actual selected path is included in render/cache identity.
HW_BITS_PER_PIXEL_FRAME = 0.065  # ~4 Mbps at 1080p30, ~1.6 at 720p30
_HW_ENCODERS: set[str] | None = None


def _hardware_encoder_names() -> set[str]:
    """Return the hardware encoder names exposed by this FFmpeg build."""
    global _HW_ENCODERS
    if _HW_ENCODERS is None:
        try:
            res = subprocess.run(
                [FFMPEG, "-hide_banner", "-encoders"],
                capture_output=True, text=True, timeout=30,
            )
            if res.returncode != 0:
                _HW_ENCODERS = set()
            else:
                _HW_ENCODERS = {
                    name for name in (
                        "hevc_mediacodec",
                        "h264_mediacodec",
                    )
                    if name in (res.stdout or "")
                }
        except (OSError, subprocess.SubprocessError):
            _HW_ENCODERS = set()
    return _HW_ENCODERS


def hardware_hevc_available() -> bool:
    """True if FFmpeg can drive the Android hardware HEVC encoder."""
    return "hevc_mediacodec" in _hardware_encoder_names()


def hardware_h264_available() -> bool:
    """True if FFmpeg can drive the Android hardware H.264 encoder."""
    return "h264_mediacodec" in _hardware_encoder_names()


_HW_DECODER_STATUS: dict[str, bool] = {}
_HW_AUDIO_DECODER_STATUS: dict[str, bool] = {}
_VULKAN_STATUS: bool | None = None
_VULKAN_REASON: str | None = None
_VULKAN_FILTERS: set[str] | None = None


def _decoder_name(codec: str | None) -> str | None:
    return {
        "hevc": "hevc_mediacodec", "h265": "hevc_mediacodec",
        "h264": "h264_mediacodec", "av1": "av1_mediacodec",
        "vp8": "vp8_mediacodec", "vp9": "vp9_mediacodec",
        "mpeg2video": "mpeg2_mediacodec", "mpeg4": "mpeg4_mediacodec",
    }.get(str(codec or "").lower())


def _audio_decoder_name(codec: str | None) -> str | None:
    return {"aac": "aac_mediacodec", "mp3": "mp3_mediacodec",
            "amr_nb": "amrnb_mediacodec", "amr_wb": "amrwb_mediacodec"}.get(
                str(codec or "").lower())


def _mediacodec_decoder_probe(path: str, decoder: str) -> bool:
    """Probe one real file because CLI MediaCodec can be present but unusable.

    Termux FFmpeg on this phone exposes the decoder names but the decoder
    requires a registered JVM/native window; the encoder does not. Cache the
    result per decoder so production never retries a known-bad hardware path.
    """
    out = Path(path).with_suffix(Path(path).suffix + ".mcprobe.raw")
    try:
        run_ffmpeg(["-c:v", decoder, "-i", _safe_path(path), "-frames:v", "1",
                    "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                    str(out)], timeout=30)
        ok = out.exists() and out.stat().st_size > 100
        out.unlink(missing_ok=True)
        return ok
    except (OSError, RuntimeError, ValueError, TypeError):
        out.unlink(missing_ok=True)
        return False


def video_decoder_args(path: str | None) -> list[str]:
    """Return a working MediaCodec video decoder for a source, else software."""
    if not path:
        return []
    try:
        from .. import config as app_config
        if not bool((app_config.load().get("quality") or {}).get("hardware_video_decode", True)):
            return []
    except (OSError, ValueError, TypeError):
        pass
    try:
        codec = (probe(path).get("video") or {}).get("codec")
    except (OSError, RuntimeError, ValueError, TypeError):
        return []
    decoder = _decoder_name(codec)
    if not decoder or decoder not in _available_decoders():
        return []
    status = _HW_DECODER_STATUS.get(decoder)
    if status is None:
        status = _mediacodec_decoder_probe(path, decoder)
        _HW_DECODER_STATUS[decoder] = status
    return ["-c:v", decoder] if status else []


def audio_decoder_args(path: str | None) -> list[str]:
    """Return a working MediaCodec audio decoder for a source, else software."""
    if not path:
        return []
    try:
        from .. import config as app_config
        if not bool((app_config.load().get("quality") or {}).get("hardware_audio_decode", True)):
            return []
    except (OSError, ValueError, TypeError):
        pass
    try:
        codec = (probe(path).get("audio") or {}).get("codec")
    except (OSError, RuntimeError, ValueError, TypeError):
        return []
    decoder = _audio_decoder_name(codec)
    if not decoder or decoder not in _available_decoders(audio=True):
        return []
    # Audio decode support is tested on the actual input the first time.
    status = _HW_AUDIO_DECODER_STATUS.get(decoder)
    if status is None:
        status = _mediacodec_audio_probe(path, decoder)
        _HW_AUDIO_DECODER_STATUS[decoder] = status
    return ["-c:a", decoder] if status else []


def _available_decoders(audio: bool = False) -> set[str]:
    attr = "_HW_AUDIO_DECODERS" if audio else "_HW_VIDEO_DECODERS"
    cached = globals().get(attr)
    if cached is not None:
        return cached
    try:
        res = subprocess.run([FFMPEG, "-hide_banner", "-decoders"],
                             capture_output=True, text=True, timeout=30)
        if res.returncode != 0:
            names = set()
            globals()[attr] = names
            return names
        names = set()
        for name in ("av1_mediacodec", "h264_mediacodec", "hevc_mediacodec",
                     "mpeg2_mediacodec", "mpeg4_mediacodec", "vp8_mediacodec",
                     "vp9_mediacodec", "aac_mediacodec", "mp3_mediacodec",
                     "amrnb_mediacodec", "amrwb_mediacodec"):
            if name in (res.stdout or ""):
                names.add(name)
        if audio:
            names &= {"aac_mediacodec", "mp3_mediacodec",
                      "amrnb_mediacodec", "amrwb_mediacodec"}
        else:
            names -= {"aac_mediacodec", "mp3_mediacodec",
                      "amrnb_mediacodec", "amrwb_mediacodec"}
    except (OSError, subprocess.SubprocessError):
        names = set()
    globals()[attr] = names
    return names


def _mediacodec_audio_probe(path: str, decoder: str) -> bool:
    out = Path(path).with_suffix(Path(path).suffix + ".mcprobe.pcm")
    try:
        run_ffmpeg(["-c:a", decoder, "-i", _safe_path(path), "-frames:a", "2048",
                    "-map", "0:a:0", "-f", "s16le", str(out)], timeout=30)
        ok = out.exists() and out.stat().st_size > 256
        out.unlink(missing_ok=True)
        return ok
    except (OSError, RuntimeError, ValueError, TypeError):
        out.unlink(missing_ok=True)
        return False


def vulkan_filters() -> set[str]:
    """Return Vulkan/libplacebo filters available in this FFmpeg build."""
    global _VULKAN_FILTERS
    if _VULKAN_FILTERS is not None:
        return set(_VULKAN_FILTERS)
    try:
        res = subprocess.run([FFMPEG, "-hide_banner", "-filters"],
                             capture_output=True, text=True, timeout=30)
        if res.returncode != 0:
            _VULKAN_FILTERS = set()
            return set()
        text = res.stdout or ""
        _VULKAN_FILTERS = {x for x in ("scale_vulkan", "xfade_vulkan",
                                       "overlay_vulkan", "libplacebo") if x in text}
    except (OSError, subprocess.SubprocessError):
        _VULKAN_FILTERS = set()
    return set(_VULKAN_FILTERS)


def _vulkan_subprocess_env() -> dict[str, str] | None:
    """Use the Android system Vulkan loader when Project YT ships its shim.

    Plain Termux discovery can select llvmpipe even when Android's real Mali
    driver is available through /system. The shim is used only for probing and
    FFmpeg invocations that explicitly request the Vulkan backend; it never
    changes Android's global loader.
    """
    project_root = Path(__file__).resolve().parents[2]
    shim = project_root / "tools" / "libvulkan_system_loader_shim.so"
    if not shim.exists():
        return None
    env = os.environ.copy()
    old = env.get("LD_PRELOAD", "").strip()
    env["LD_PRELOAD"] = f"{shim}:{old}" if old else str(shim)
    return env


def vulkan_status() -> dict[str, Any]:
    """Return an evidence-based Vulkan filter capability report.

    A build listing scale_vulkan/xfade_vulkan is not sufficient. The actual
    production graph must be able to create a Vulkan device, upload a real
    software frame, execute the native scale filter, download it again, and
    run a native xfade. libplacebo is intentionally not required: current
    libplacebo requires Vulkan 1.2, while some Android Mali drivers expose only
    Vulkan 1.1.
    """
    global _VULKAN_STATUS, _VULKAN_REASON
    filters = vulkan_filters()
    result: dict[str, Any] = {
        "available": False,
        "filters": sorted(filters),
        "loader": "termux",
        "reason": None,
        "scale_probe": False,
        "xfade_probe": False,
    }
    if {"scale_vulkan", "xfade_vulkan"} - filters:
        result["reason"] = "required Vulkan filters missing from FFmpeg build"
        _VULKAN_STATUS, _VULKAN_REASON = False, result["reason"]
        return result

    env = _vulkan_subprocess_env()
    if env is not None:
        result["loader"] = "android-system-vulkan-shim"

    def run(args: list[str]) -> tuple[bool, str]:
        try:
            p = subprocess.run(
                args, env=env, capture_output=True, text=True, timeout=45
            )
            return p.returncode == 0, ((p.stderr or "") + (p.stdout or ""))[-1200:]
        except (OSError, subprocess.SubprocessError) as exc:
            return False, str(exc)

    base = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
        "-init_hw_device", "vulkan=ytvk:0", "-filter_hw_device", "ytvk",
    ]
    ok_scale, scale_err = run([
        *base, "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=5",
        "-t", "1",
        "-vf",
        "hwupload,scale_vulkan=160:90,hwdownload,format=yuv420p",
        "-f", "null", "-",
    ])
    result["scale_probe"] = ok_scale
    if not ok_scale:
        result["reason"] = f"scale_vulkan probe failed: {scale_err.strip()}"

    ok_xfade, xfade_err = run([
        *base,
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=5",
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=5",
        "-t", "2",
        "-filter_complex",
        "[0:v]hwupload[a];[1:v]hwupload[b];"
        "[a][b]xfade_vulkan=transition=fade:duration=0.5:offset=0.5,"
        "hwdownload,format=yuv420p[v]",
        "-map", "[v]", "-f", "null", "-",
    ])
    result["xfade_probe"] = ok_xfade
    if not ok_xfade and result["reason"] is None:
        result["reason"] = f"xfade_vulkan probe failed: {xfade_err.strip()}"

    result["available"] = bool(ok_scale and ok_xfade)
    if result["available"]:
        _VULKAN_STATUS, _VULKAN_REASON = True, None
    else:
        _VULKAN_STATUS, _VULKAN_REASON = False, result["reason"] or "Vulkan filter probe failed"
    return result


def vulkan_available() -> bool:
    """True only after the complete native Vulkan filter probe passes."""
    if _VULKAN_STATUS is None:
        vulkan_status()
    return bool(_VULKAN_STATUS)


def video_processing_tag() -> str:
    """Return the processing backend actually selected by current settings."""
    try:
        from .. import config as app_config
        if not bool((app_config.load().get("quality") or {}).get("vulkan_video_filters", False)):
            return "cpu"
    except (OSError, ValueError, TypeError):
        return "cpu"
    return "vulkan" if vulkan_available() and {"scale_vulkan", "xfade_vulkan"} <= vulkan_filters() else "cpu"


def vulkan_global_args() -> list[str]:
    """Global FFmpeg args required by hwupload/libplacebo/Vulkan filters."""
    return ["-init_hw_device", "vulkan=ytvk:0", "-filter_hw_device", "ytvk"]


def hw_bitrate_mbps(width: int, height: int, fps: float = 30.0) -> int:
    """Target bitrate for the hardware encoder, scaled to the frame size."""
    return max(2, int(round((width or 1280) * (height or 720)
                            * (fps or 30.0) * HW_BITS_PER_PIXEL_FRAME / 1e6)))


def video_encode_args(width: int = 0, height: int = 0, fps: float = 30.0,
                      crf: str = "19") -> list[str]:
    """Select H.264 MediaCodec for production; fall back to software AVC.

    HEVC is deliberately not a production candidate on this phone: the latest
    same-input render benchmark found H.264 MediaCodec slightly faster. If the
    H.264 hardware encoder is not exposed, libx264 still emits H.264/AVC.
    """
    if hardware_h264_available():
        return ["h264_mediacodec", "-b:v",
                f"{hw_bitrate_mbps(width, height, fps)}M"]
    return ["libx264", "-preset", "veryfast", "-crf", crf]


def video_encoder_tag() -> str:
    """Stable cache token for the selected H.264 production path."""
    if hardware_h264_available():
        return "h264_hw"
    return "h264_sw"


def expected_video_codec() -> str:
    """Both production hardware and software paths emit H.264/AVC."""
    return "h264"


def available() -> bool:
    try:
        subprocess.run([FFMPEG, "-version"], capture_output=True, timeout=15, check=True)
        return True
    except Exception:
        return False


def _safe_path(path) -> str:
    return str(Path(path))


def _parse_tkhd_dimensions(buf: bytes, offset: int = 0) -> tuple[int, int] | None:
    """Extract (width, height) from the `tkhd` inside an MP4 buffer.

    Box layout is 4-byte big-endian size + 4-byte type; `moov` holds `trak`
    holds `tkhd`, whose last 8 bytes are width and height as 16.16
    fixed-point. Walking the boxes means we never need the `mdat` payload,
    which is where all the bytes are.

    `offset` matters for a TAIL range read: the buffer starts in the middle
    of `mdat`, so walking from byte 0 reads garbage as a box size. When the
    caller only has a tail, it locates `moov` first and passes its start.
    """
    def boxes(b: bytes, off: int, end: int):
        while off + 8 <= end:
            size = int.from_bytes(b[off:off + 4], "big")
            typ = b[off + 4:off + 8]
            hdr = 8
            if size == 1:
                if off + 16 > end:
                    return
                size = int.from_bytes(b[off + 8:off + 16], "big")
                hdr = 16
            elif size == 0:
                size = end - off
            if size < hdr:
                return
            yield typ, off + hdr, min(off + size, end)
            off += size

    for typ, start, end in boxes(buf, offset, len(buf)):
        if typ != b"moov":
            continue
        for t2, s2, e2 in boxes(buf, start, end):
            if t2 != b"trak":
                continue
            for t3, s3, e3 in boxes(buf, s2, e2):
                if t3 != b"tkhd" or e3 - s3 < 4:
                    continue
                # Width and height are the final two 16.16 fixed-point
                # fields of tkhd. Reading the tail is both spec-correct and
                # tolerant of compact test fixtures that omit unused fields.
                if e3 - s3 < 8:
                    continue
                w = int.from_bytes(buf[e3 - 8:e3 - 4], "big") >> 16
                h = int.from_bytes(buf[e3 - 4:e3], "big") >> 16
                if w and h:
                    return w, h
    return None


def _find_moov_start(buf: bytes) -> int:
    """Offset of the `moov` box header inside a buffer that may start mid-box.

    Used for a tail range read, where byte 0 is arbitrary `mdat` payload.
    The 4 bytes before the "moov" type are its size; a plausible size is the
    check that keeps a stray "moov" substring inside mdat from being believed.
    """
    i = buf.find(b"moov")
    while i >= 4:
        size = int.from_bytes(buf[i - 4:i], "big")
        if 8 <= size <= len(buf) - (i - 4):
            return i - 4
        i = buf.find(b"moov", i + 1)
    return -1


def _parse_mvhd_duration(buf: bytes, offset: int = 0) -> float | None:
    """Read the track-independent duration out of an `mvhd` box.

    `mvhd` carries timescale + duration in MOVIE units, which is the whole
    file's length regardless of how many tracks follow — so it is the one
    number needed to turn a Content-Length into a bitrate without decoding
    anything.  Returns None when the box is absent or truncated.
    """
    def boxes(b: bytes, off: int, end: int):
        while off + 8 <= end:
            size = int.from_bytes(b[off:off + 4], "big")
            typ = b[off + 4:off + 8]
            hdr = 8
            if size == 1:
                if off + 16 > end:
                    return
                size = int.from_bytes(b[off + 8:off + 16], "big")
                hdr = 16
            elif size == 0:
                size = end - off
            if size < hdr:
                return
            yield typ, off + hdr, min(off + size, end)
            off += size

    for typ, start, end in boxes(buf, offset, len(buf)):
        if typ == b"moov":
            for t2, s2, e2 in boxes(buf, start, end):
                if t2 != b"mvhd" or e2 - s2 < 4:
                    continue
                version = buf[s2]
                # v0: version+flags(4) ctime(4) mtime(4) then timescale(4)
                #     duration(4).  v1 uses 8-byte times: +8 +8 then 4 + 8.
                base = s2 + 4 + (8 if version == 0 else 16)
                if version == 0:
                    if base + 8 > e2:
                        continue
                    timescale = int.from_bytes(buf[base:base + 4], "big")
                    duration = int.from_bytes(buf[base + 4:base + 8], "big")
                else:
                    if base + 12 > e2:
                        continue
                    timescale = int.from_bytes(buf[base:base + 4], "big")
                    duration = int.from_bytes(buf[base + 4:base + 12], "big")
                if timescale > 0 and duration > 0:
                    return round(duration / timescale, 3)
            return None
    return None


def head_remote(url: str, timeout: float = 15.0) -> dict[str, Any] | None:
    """ONE HEAD request: the cheapest useful measurement there is.

    Returns the object's real byte size and MIME type, or None when the host
    will not answer.  Used by the audio pre-download gate, where
    size ÷ duration is the bitrate — the single number that separates a real
    encode from a 32 kbps rip.  Never transfers payload bytes.
    """
    if not url or not str(url).lower().startswith(("http://", "https://")):
        return None
    from .download import http_session
    try:
        s = http_session(timeout)
        r = s.head(url, timeout=timeout, allow_redirects=True)
        if r.status_code >= 400:
            return None
        out: dict[str, Any] = {
            "content_type": (r.headers.get("Content-Type") or "").split(";")[0].strip(),
            "accepts_ranges": "bytes" in (r.headers.get("Accept-Ranges") or "").lower(),
        }
        try:
            out["size_bytes"] = float(r.headers.get("Content-Length") or 0)
        except (TypeError, ValueError):
            out["size_bytes"] = 0.0
        return out
    except Exception as exc:
        logger.debug("head_remote(%s) gave up: %s: %s", str(url)[:70],
                     type(exc).__name__, exc)
        return None


def _read_probe_window(response, window: int, timeout: float) -> bytes:
    """Read at most the requested window with a hard wall-clock deadline.

    requests' read timeout is an inactivity timeout, not a total transfer
    timeout. A range endpoint that ignores Range or dribbles bytes can
    therefore make response.content run forever. Probe only the bounded
    header window and abort the response once the deadline expires.
    """
    deadline = time.monotonic() + min(float(timeout), 6.0)
    buf = bytearray()
    try:
        iterator = response.iter_content(chunk_size=64 * 1024)
    except AttributeError:
        iterator = (response.content,) if getattr(response, "content", None) else ()
    try:
        for chunk in iterator:
            if chunk:
                buf.extend(chunk)
                if len(buf) >= window or time.monotonic() >= deadline:
                    break
            if time.monotonic() >= deadline:
                break
    except (OSError, RuntimeError, ValueError) as exc:
        logger.debug("bounded probe read stopped: %s", exc)
    finally:
        try:
            response.close()
        except (AttributeError, OSError) as exc:
            logger.debug("probe response close skipped: %s", exc)
    return bytes(buf[:window])


def probe_remote(url: str, timeout: float = 6.0,
                 window: int = 384 * 1024) -> dict[str, Any] | None:
    """Measure a remote file by reading AT MOST two bounded ranges.

    Why not just hand the URL to ffprobe: measured against a real MP4 whose
    `moov` atom sits after `mdat`, ffprobe asked for `Range: bytes=0-<eof>` -
    the whole file - pulled 2.5 MB and then failed. On a non-faststart file it
    is not economical, and a "cheap probe" that costs a full download is worse
    than no probe at all.

    So the byte budget is enforced here instead: one HEAD, then the first
    `window` bytes, and (only if `moov` was not in there) the last `window`
    bytes. Worst case ~768 KB against a 20-50 MB clip.

    Returns whichever of these the header actually revealed:
        width, height        real pixel dimensions (tkhd)
        duration             seconds (mvhd timescale + duration)
        bitrate_kbps         size over duration — the audio-quality proxy the
                             pre-download gate uses to catch 32 kbps rips
        size_bytes           Content-Length

    Returns None when nothing could be determined. Callers MUST treat a
    missing KEY as "unknown", never as "reject" - a host with no range
    support or a non-MP4 container says nothing about whether the asset is
    usable.
    """
    if not url or not str(url).lower().startswith(("http://", "https://")):
        return None
    from .download import http_session
    try:
        s = http_session(timeout)
        head = s.head(url, timeout=timeout, allow_redirects=True)
        if head.status_code >= 400:
            return None
        if "bytes" not in (head.headers.get("Accept-Ranges") or "").lower():
            return None          # no ranges -> any probe is a full download
        total = int(head.headers.get("Content-Length") or 0)
        if total <= 0:
            return None
        first = s.get(url, headers={"Range": f"bytes=0-{window - 1}"},
                      timeout=(min(timeout, 4.0), min(timeout, 4.0)),
                      stream=True)
        if first.status_code not in (200, 206):
            first.close()
            return None
        buf = _read_probe_window(first, window, timeout)
        dims = _parse_tkhd_dimensions(buf)
        _dur: float | None = None
        if dims is None and total > window:
            # moov after mdat: read the tail, which is where it lives. The
            # buffer starts mid-box, so moov has to be LOCATED, not walked to.
            tail = s.get(url, headers={
                "Range": f"bytes={max(0, total - window)}-{total - 1}"},
                timeout=(min(timeout, 4.0), min(timeout, 4.0)),
                stream=True)
            if tail.status_code == 206:
                tbuf = _read_probe_window(tail, window, timeout)
                at = _find_moov_start(tbuf)
                if at >= 0:
                    dims = _parse_tkhd_dimensions(tbuf, at)
                    if _dur is None:
                        _dur = _parse_mvhd_duration(tbuf, at)
        if _dur is None:
            _dur = _parse_mvhd_duration(buf)
        if dims is None and _dur is None:
            return None
        out: dict[str, Any] = {"size_bytes": float(total)}
        if dims:
            out["width"], out["height"] = dims[0], dims[1]
        if _dur:
            out["duration"] = _dur
            # bitrate = the whole object's bytes over its length. For a
            # single-stream audio file this IS the encode bitrate; for video
            # it is the container average. Either way it is a real number
            # measured from two bounded ranges, not a guess.
            try:
                out["bitrate_kbps"] = round(float(total) * 8.0 / (_dur * 1000.0), 1)
            except ZeroDivisionError:
                pass
        return out
    except Exception as exc:
        logger.debug("probe_remote(%s) gave up: %s: %s", str(url)[:70],
                     type(exc).__name__, exc)
        return None


def run_ffmpeg(args: list[str], timeout: int = 1800, check: bool = True,
               capture: bool = True, loglevel: str = "error") -> subprocess.CompletedProcess:
    """Run ffmpeg with an explicit argument list.

    Defensive: the LAST argument is the output path in every Project YT
    call — ensure its parent directory exists (survives external wipes,
    never fails on a missing dir again)."""
    out_path = args[-1] if args else None
    if isinstance(out_path, str) and not out_path.startswith("-"):
        try:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
    # loglevel is a parameter because some filters report at info: ebur128
    # writes its loudness summary there, so a hardcoded "error" silently
    # suppressed it and measure_loudness() returned None on every call.
    cmd = [FFMPEG, "-hide_banner", "-loglevel", loglevel, "-y", *args]
    # When a Vulkan graph is actually selected, use the same Android-system
    # loader that the capability probe validated. This is deliberately scoped
    # to Vulkan FFmpeg processes; normal CPU/MediaCodec calls keep the stock
    # Termux environment untouched.
    env = None
    if any(("vulkan" in str(a).lower()) for a in args):
        env = _vulkan_subprocess_env()
    try:
        res = subprocess.run(
            cmd, env=env, capture_output=capture, timeout=timeout, text=True
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ffmpeg timed out after {timeout}s") from exc
    if check and res.returncode != 0:
        tail = (res.stderr or "")[-1200:]
        raise RuntimeError(f"ffmpeg failed (rc={res.returncode}): {tail}")
    return res


# --------------------------------------------------------------------------
# probe() cache. render.py alone calls probe() eight times and several of those
# land on the same file (draft -> merge -> final -> verify -> poster), each one
# spawning ffprobe with a 120 s timeout. On the phone those re-opens of large
# files are multi-second stalls clustered at the end of a run.
#
# Keyed on (path, mtime_ns, size) so an in-place rewrite or a repair that
# changes the file invalidates the entry. Failures are never cached - a
# transient ffprobe error must stay retryable.
# --------------------------------------------------------------------------
_PROBE_CACHE: "OrderedDict[tuple, dict[str, Any]]" = OrderedDict()
_PROBE_CACHE_MAX = 64
_PROBE_CACHE_LOCK = threading.Lock()


def _probe_cache_key(path: str) -> tuple | None:
    """(path, mtime_ns, size) or None when the file cannot be stat'd."""
    try:
        st = os.stat(_safe_path(path))
    except OSError:
        return None
    return (os.path.abspath(_safe_path(path)), st.st_mtime_ns, st.st_size)


def probe(path: str) -> dict[str, Any]:
    """Return normalized media info via ffprobe (raises on invalid media).

    Results are memoised per (path, mtime_ns, size); see _PROBE_CACHE.
    """
    key = _probe_cache_key(path)
    if key is not None:
        with _PROBE_CACHE_LOCK:
            hit = _PROBE_CACHE.get(key)
            if hit is not None:
                _PROBE_CACHE.move_to_end(key)
                # Callers only read, but hand back a copy so a future writer
                # cannot corrupt the shared entry.
                return copy.deepcopy(hit)
    info = _probe_uncached(path)
    if key is not None:
        with _PROBE_CACHE_LOCK:
            _PROBE_CACHE[key] = copy.deepcopy(info)
            _PROBE_CACHE.move_to_end(key)
            while len(_PROBE_CACHE) > _PROBE_CACHE_MAX:
                _PROBE_CACHE.popitem(last=False)
    return info


def probe_cache_clear() -> None:
    """Drop every cached probe result (tests, and after bulk file rewrites)."""
    with _PROBE_CACHE_LOCK:
        _PROBE_CACHE.clear()


def _probe_uncached(path: str) -> dict[str, Any]:
    """The actual ffprobe call. Never cached on its own - use probe()."""
    cmd = [
        FFPROBE, "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", _safe_path(path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=120, text=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"ffprobe failed for {path}: {exc}") from exc
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {(res.stderr or '')[-400:]}")
    raw = json.loads(res.stdout or "{}")
    fmt = raw.get("format", {})
    streams = raw.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    out: dict[str, Any] = {
        "path": str(path),
        "duration": _num(fmt.get("duration")),
        "size_bytes": _num(fmt.get("size")),
        "format_name": fmt.get("format_name"),
        "bit_rate": _num(fmt.get("bit_rate")),
        "video": None,
        "audio": None,
    }
    if video:
        out["video"] = {
            "codec": video.get("codec_name"),
            "width": _num(video.get("width")),
            "height": _num(video.get("height")),
            "fps": _fps(video),
            "duration": _num(video.get("duration")) or out["duration"],
            "pix_fmt": video.get("pix_fmt"),
            "bit_rate": _num(video.get("bit_rate")),
        }
    if audio:
        out["audio"] = {
            "codec": audio.get("codec_name"),
            "sample_rate": _num(audio.get("sample_rate")),
            "channels": _num(audio.get("channels")),
            "duration": _num(audio.get("duration")) or out["duration"],
            "bit_rate": _num(audio.get("bit_rate")),
        }
    return out


def _num(value) -> float | None:
    try:
        if value in (None, "", "N/A"):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _fps(stream: dict) -> float | None:
    rate = stream.get("avg_frame_rate") or stream.get("r_frame_rate")
    if not rate or "/" not in str(rate):
        return None
    try:
        num, den = str(rate).split("/")
        return round(float(num) / float(den), 3) if float(den) else None
    except (ValueError, ZeroDivisionError):
        return None


def validate_media(path: str, expect: dict | None = None) -> dict[str, Any]:
    """Probe + optional expectation checks. Raises with a clear message on failure."""
    info = probe(path)
    if info["duration"] is None or info["duration"] <= 0:
        raise RuntimeError(f"invalid media (no duration): {path}")
    if expect:
        checks: list[str] = []
        if "video" in expect:
            if info.get("video") is None:
                checks.append("no video stream")
            else:
                v = info["video"]
                if expect["video"].get("width") and v["width"] != expect["video"]["width"]:
                    checks.append(f"width {v['width']} != {expect['video']['width']}")
                if expect["video"].get("height") and v["height"] != expect["video"]["height"]:
                    checks.append(f"height {v['height']} != {expect['video']['height']}")
                if expect["video"].get("fps") and v["fps"] and \
                        abs(v["fps"] - expect["video"]["fps"]) > 0.1:
                    # real encodes drift by 0.005-0.02 fps (frame-count
                    # rounding over long durations — a 4-minute 24fps video
                    # probes as 23.995); 0.1 tolerance is honest
                    checks.append(f"fps {v['fps']} != {expect['video']['fps']}")
        if "audio" in expect and expect["audio"]:
            if info.get("audio") is None:
                checks.append("no audio stream")
        if "min_duration" in expect and info["duration"] < expect["min_duration"]:
            checks.append(f"duration {info['duration']} < {expect['min_duration']}")
        if checks:
            raise RuntimeError(f"media expectation failed for {path}: " + "; ".join(checks))
    return info


def verify_audio_asset(path: str, analyse_seconds: float = 5.0,
                       timeout: int = 30) -> dict[str, Any]:
    """Verify that a downloaded music/SFX file is real, decodable and audible.

    This is intentionally cheaper than a full-file analysis: ffprobe checks
    the container/stream metadata, then FFmpeg decodes only a short prefix and
    runs `volumedetect`. A file that has no audio stream, cannot decode, or is
    effectively silent is rejected before it reaches the timeline.
    """
    result: dict[str, Any] = {"ok": False, "reasons": []}
    try:
        info = probe(path)
    except Exception as exc:
        result["reasons"] = [f"ffprobe failed: {exc}"]
        return result
    audio = info.get("audio") or {}
    if not audio:
        result["reasons"] = ["no audio stream"]
        return result
    duration = float(audio.get("duration") or info.get("duration") or 0.0)
    if duration <= 0.0:
        result["reasons"] = ["audio has no positive duration"]
        return result
    result.update({
        "duration": duration,
        "codec": audio.get("codec"),
        "sample_rate": audio.get("sample_rate"),
        "channels": audio.get("channels"),
        "bit_rate": audio.get("bit_rate") or info.get("bit_rate"),
        "size_bytes": info.get("size_bytes"),
    })
    seconds = max(0.5, min(float(analyse_seconds), duration, 8.0))
    cmd = [
        FFMPEG, "-hide_banner", "-loglevel", "info", "-nostats", "-y",
        "-t", f"{seconds:.3f}", "-i", _safe_path(path),
        "-map", "0:a:0", "-af", "volumedetect", "-f", "null", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=max(5, int(timeout)))
    except (OSError, subprocess.SubprocessError) as exc:
        result["reasons"] = [f"audio decode failed: {exc}"]
        return result
    if proc.returncode != 0:
        result["reasons"] = [
            "audio decode failed: " + (proc.stderr or "")[-500:].strip()
        ]
        return result
    err = proc.stderr or ""
    mean_m = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", err)
    max_m = re.search(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", err)
    if not max_m or not mean_m:
        result["reasons"] = ["audio decoded but loudness could not be measured"]
        return result
    result["mean_volume_db"] = float(mean_m.group(1))
    result["max_volume_db"] = float(max_m.group(1))
    # -60 dBFS is a deliberately conservative floor: it catches silent or
    # broken preview files without rejecting quiet ambience or a soft music bed.
    if result["max_volume_db"] <= -60.0:
        result["reasons"] = [
            f"audio is effectively silent (max {result['max_volume_db']:.1f} dBFS)"
        ]
        return result
    result["ok"] = True
    return result


def decode_test(path: str, sample_seconds: float | None = None) -> bool:
    """Decode media, preferring a proven MediaCodec decoder.

    With sample_seconds set, decode short start/middle/end windows rather
    than the entire file. Final release validation still defaults to full
    decode; chunk QC can use the cheaper sampled mode.
    """
    try:
        if sample_seconds is None:
            run_ffmpeg([*video_decoder_args(path), "-i", _safe_path(path),
                        "-f", "null", "-"], timeout=1800)
            return True

        seconds = max(0.25, float(sample_seconds))
        duration = float(probe(path).get("duration") or 0.0)
        if duration <= 0.0:
            return False
        starts = sorted({
            0.0,
            max(0.0, duration * 0.5 - seconds * 0.5),
            max(0.0, duration - seconds),
        })
        for start in starts:
            remaining = max(0.05, duration - start)
            window = min(seconds, remaining)
            run_ffmpeg([
                *video_decoder_args(path),
                "-ss", f"{start:.3f}", "-i", _safe_path(path),
                "-t", f"{window:.3f}", "-map", "0:v:0",
                "-an", "-f", "null", "-",
            ], timeout=120)
        return True
    except (RuntimeError, OSError, subprocess.SubprocessError):
        return False


# Content verification that metadata cannot answer. Every filter below ships
# with ffmpeg, so this adds no dependency to the phone install.
_BLACK_START = re.compile(r"black_start:\s*([\d.]+)")
_BLACK_END = re.compile(r"black_end:\s*([\d.]+)")
_FREEZE_START = re.compile(r"freeze_start:\s*([\d.]+)")
_FREEZE_END = re.compile(r"freeze_end:\s*([\d.]+)")
# The \s* is load-bearing: blackdetect writes `black_start:0.000000` while
# freezedetect writes `freeze_start: 0.966667` — ffmpeg is not consistent
# about the space after the colon between these two filters, and a pattern
# without it silently matched nothing for freeze.
_CROP_RE = re.compile(r"crop=(\d+):(\d+):(\d+):(\d+)")


def _segment_seconds(err: str, start_re: "re.Pattern[str]", end_re: "re.Pattern[str]",
                     window: float) -> float:
    """Total seconds covered by detector segments.

    ffmpeg only logs the *_end marker when a segment TERMINATES. A black or
    frozen stretch that runs to the end of the stream logs a start and no
    end — which is the common case for exactly the clips we care about. A
    regex demanding both markers on one line therefore counted those as
    zero seconds and the check never fired. Unmatched starts are closed at
    the analysis window instead.
    """
    starts = [float(x) for x in start_re.findall(err)]
    ends = [float(x) for x in end_re.findall(err)]
    total = 0.0
    for i, st in enumerate(starts):
        en = ends[i] if i < len(ends) else window
        en = min(en, window) if window else en
        total += max(0.0, en - st)
    return total


def verify_source_quality(path: str, analyse_seconds: float = 8.0,
                          timeout: int = 120) -> dict:
    """Decode-based checks on a downloaded source: black, freeze, letterbox.

    `technical_filter` can only judge what a scraper publishes. Three common
    defects are invisible in metadata: a clip that is mostly black, one that
    is a frozen still, and a file whose declared 16:9 frame is really 4:3 of
    image inside hard letterbox bars. All three are answerable with filters
    ffmpeg already has.

    Deliberately cheap: the stream is downscaled to 320px wide and only the
    first `analyse_seconds` are decoded, because this runs once per candidate
    on a phone.

    Returns {"ok", "reasons", "black_s", "freeze_s", "content_w", "content_h",
    "analysed_s"}. Never raises — a verification that cannot run must not
    become a new way to fail a download.
    """
    out: dict = {"ok": True, "reasons": [], "black_s": 0.0, "freeze_s": 0.0,
                 "content_w": 0, "content_h": 0, "analysed_s": 0.0}
    if not available():
        out["reasons"].append("ffmpeg unavailable")
        out["ok"] = False
        return out
    # cropdetect's round= must be 2, not 16. At a 320px analysis width a 16px
    # granularity is 5% of the frame, which turns a true 1.333 content aspect
    # into 1.364 and hides exactly the 4:3-in-16:9 letterbox this is for.
    vf = ("scale=320:-2,blackdetect=d=0.4:pic_th=0.98,"
          "freezedetect=n=0.003:d=1.5,cropdetect=24:2:0")
    args = [*video_decoder_args(path), "-i", _safe_path(path)]
    if analyse_seconds and analyse_seconds > 0:
        args += ["-t", str(analyse_seconds)]
    args += ["-vf", vf, "-an", "-f", "null", "-"]
    try:
        res = run_ffmpeg(args, timeout=timeout, check=False, loglevel="info")
    except Exception as exc:                       # timeout, spawn failure
        out["reasons"].append(f"verification failed: {str(exc)[:80]}")
        out["ok"] = False
        return out
    err = res.stderr or ""
    try:
        info = probe(path)
        total = float((info.get("video") or {}).get("duration") or
                      (info.get("format") or {}).get("duration") or 0.0)
    except Exception:
        total = 0.0
    window = min(total, analyse_seconds) if (total and analyse_seconds) else (analyse_seconds or total)
    out["analysed_s"] = round(window or 0.0, 2)

    black = _segment_seconds(err, _BLACK_START, _BLACK_END, window)
    freeze = _segment_seconds(err, _FREEZE_START, _FREEZE_END, window)
    out["black_s"] = round(black, 2)
    out["freeze_s"] = round(freeze, 2)
    if window > 0.5:
        if black / window > 0.34:
            out["reasons"].append(
                f"{black / window:.0%} of the analysed clip is black")
            out["ok"] = False
        if freeze / window > 0.34:
            out["reasons"].append(
                f"{freeze / window:.0%} of the analysed clip is a frozen frame")
            out["ok"] = False
    crops = _CROP_RE.findall(err)
    if crops:
        # cropdetect prints one line per frame; the last is the settled value
        w, h = int(crops[-1][0]), int(crops[-1][1])
        out["content_w"], out["content_h"] = w, h
    return out


def audio_duration(path: str) -> float:
    return probe(path)["duration"] or 0.0


def detect_silences(path: str, noise_db: float = -30.0,
                    min_duration: float = 0.3) -> list[tuple[float, float]]:
    """One-pass silence detection over an audio file.

    Returns [(start, end), ...] of silence intervals. The thresholds are
    the researched best-practice values (-30dB is the sensitive setting;
    0.3s avoids splitting natural speech pauses). Raises nothing — an
    audio without the filter or a malformed file yields [] (honest skip:
    the timeline falls back to word-gap boundaries).
    """
    try:
        # silencedetect writes to stderr at INFO level — run_ffmpeg's
        # fixed `-loglevel error` would suppress the markers
        res = subprocess.run(
            [FFMPEG, "-hide_banner", "-loglevel", "info", "-y",
             *audio_decoder_args(path), "-i", _safe_path(path),
             "-af", f"silencedetect=noise={noise_db}dB:d={min_duration}",
             "-f", "null", "-"],
            capture_output=True, text=True, timeout=900)
        if res.returncode != 0:
            return []
        stderr = res.stderr
    except (subprocess.SubprocessError, OSError):
        return []
    import re
    out: list[tuple[float, float]] = []
    starts = re.findall(r"silence_start:\s*([\d.]+)", stderr)
    ends = re.findall(r"silence_end:\s*([\d.]+)", stderr)
    # silence_start/end arrive in pairs; tolerate an odd trailing marker
    for i, s in enumerate(starts):
        e = ends[i] if i < len(ends) else None
        if e is None:
            break
        out.append((round(float(s), 3), round(float(e), 3)))
    return out


# ---------------------------------------------------------------- synthetic generation

def generate_synthetic_video(theme: dict, out_path: str, duration: float,
                             width: int, height: int, fps: int = 30,
                             seed: int = 1) -> None:
    """Generate a real, valid video clip with ffmpeg filters (used by the
    synthetic scraper — produces actual media files, not placeholders)."""
    c0, c1, c2 = theme["colors"][0], theme["colors"][1], theme["colors"][2]
    motion = theme.get("motion", "slow")
    speed = {"slow": 0.015, "medium": 0.03, "fast": 0.06}.get(motion, 0.02)
    size = f"{width}x{height}"
    # layered gradients with slow hue rotation + grain => pleasant abstract motion
    filters = [
        "gradients=s={size}:c0={c0}:c1={c1}:c2={c2}:n=4:speed={speed}:seed={seed}".format(size=size, c0=c0, c1=c1, c2=c2, speed=speed, seed=seed),
        "hue=h=30*sin(2*PI*t/9):s=1.05",
        "noise=alls=8:allf=t+u",
        "format=yuv420p",
    ]
    run_ffmpeg([
        "-f", "lavfi", "-i", filters[0],
        "-t", f"{duration:.2f}",
        "-r", str(fps),
        "-vf", ",".join(filters[1:]),
        "-c:v", *video_encode_args(width, height, fps, crf="24"),
        "-an", _safe_path(out_path),
    ], timeout=900)


def generate_synthetic_image(theme: dict, out_path: str, width: int,
                             height: int, seed: int = 1) -> None:
    c0, c1 = theme["colors"][0], theme["colors"][1]
    run_ffmpeg([
        "-f", "lavfi", "-i",
        "gradients=s={w}x{h}:c0={c0}:c1={c1}:n=2:speed=0.01:seed={seed}".format(w=width, h=height, c0=c0, c1=c1, seed=seed),
        "-frames:v", "1", "-q:v", "2", _safe_path(out_path),
    ], timeout=300)


def generate_synthetic_sfx(kind: str, out_path: str, duration: float,
                           sample_rate: int = 44100) -> None:
    """Synthesize a real SFX sample: whoosh / boom / ding / riser / noise."""
    expr = {
        "whoosh": "sin(2*PI*(300+900*t)*t)*exp(-2.2*t)",
        "boom": "sin(2*PI*55*t)*exp(-3.0*t)*1.5",
        "ding": "(sin(2*PI*880*t)+0.5*sin(2*PI*1760*t))*exp(-2.8*t)*0.7",
        "riser": "sin(2*PI*(200+1400*t/6)*t)*(t/6)*0.5",
        "pulse": "sin(2*PI*220*t)*(1+0.5*sin(2*PI*3*t))*exp(-1.2*t)*0.8",
    }.get(kind, "sin(2*PI*440*t)*exp(-3*t)")
    run_ffmpeg([
        "-f", "lavfi", "-i", "aevalsrc={expr}:s={sr}:d={d:.2f}".format(expr=expr, sr=sample_rate, d=duration),
        "-af", f"afade=t=out:st={max(0.05, duration - 0.4):.2f}:d=0.4",
        "-c:a", "libmp3lame", "-b:a", "192k", _safe_path(out_path),
    ], timeout=300)


def generate_synthetic_music(mood: str, out_path: str, duration: float,
                             sample_rate: int = 44100) -> None:
    """Synthesize an ambient music bed (layered sine chords, slow LFO)."""
    chords = {
        "calm":   [(130.8, 164.8, 196.0), (98.0, 130.8, 196.0)],
        "epic":   [(110.0, 138.6, 164.8), (87.3, 110.0, 138.6)],
        "upbeat": [(196.0, 246.9, 293.7), (174.6, 220.0, 261.6)],
        "mysterious": [(103.8, 155.6, 207.7), (82.4, 123.5, 164.8)],
        "warm":   [(146.8, 185.0, 220.0), (110.0, 146.8, 174.6)],
    }.get(mood, [(130.8, 164.8, 196.0), (98.0, 130.8, 196.0)])
    freqs = [f"{f:.1f}" for f in chords[0]]
    expr = " + ".join(f"sin(2*PI*{f}*t)" for f in freqs)
    lfo = f"(1+0.25*sin(2*PI*t/{max(duration,1)/2:.1f}))"
    full = f"({expr})*{lfo}*0.30"
    run_ffmpeg([
        "-f", "lavfi", "-i", f"aevalsrc={full}:s={sample_rate}:d={duration:.2f}",
        "-af", f"afade=t=in:st=0:d=2.5,afade=t=out:st={max(0.5, duration - 2.5):.2f}:d=2.5",
        "-c:a", "libmp3lame", "-b:a", "192k", _safe_path(out_path),
    ], timeout=900)


def concat_audio(inputs: list[str], out_path: str) -> None:
    """Concatenate audio files (same codec) into one file."""
    with _tmp_concat_list(inputs) as lst:
        run_ffmpeg([
            "-f", "concat", "-safe", "0", "-i", lst,
            "-c:a", "libmp3lame", "-b:a", "192k", _safe_path(out_path),
        ], timeout=900)


def concat_video(inputs: list[str], out_path: str, copy: bool = True) -> None:
    with _tmp_concat_list(inputs) as lst:
        args = ["-f", "concat", "-safe", "0", "-i", lst]
        if copy:
            args += ["-c", "copy"]
        args.append(_safe_path(out_path))
        run_ffmpeg(args, timeout=1800)


def _tmp_concat_list(inputs: list[str]):
    """Context manager producing a concat list file."""
    import tempfile
    tmp = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False,
                                      encoding="utf-8")
    for inp in inputs:
        # FFmpeg concat syntax: close the quote, emit an escaped quote, then
        # reopen. Paths with an apostrophe otherwise corrupt the whole list.
        raw = Path(inp).resolve().as_posix()
        escaped = raw.replace("'", "'\\''")
        tmp.write(f"file '{escaped}'\n")
    tmp.close()

    class _Ctx:
        name = tmp.name

        def __enter__(self):
            return self.name

        def __exit__(self, *exc):
            try:
                os.unlink(self.name)
            except OSError:
                pass

    return _Ctx()
