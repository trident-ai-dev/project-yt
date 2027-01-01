"""Deterministic rendering: chunk drafts, merge, final master (spec §29).

v1.1 (math & physics upgrade):
  • KEN BURNS CAMERA — every clip gets an eased zoom/pan (cosine
    ease-in-out, sqrt-duration amplitude, seeded direction cycle)
  • CHAPTER COLOR GRADING — white-balance-style shift toward the
    blueprint palette + per-style contrast/saturation, vignette, grain
  • CAPTIONS — word-balanced two-line burned captions, word-synced
  • TITLE / OUTRO OVERLAYS on first/last chunk
  • SKIP-IF-MATCH final render — re-encode only when the merge doesn't
    already match the target spec (saves hours on long videos)
All deterministic: same inputs → same video.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .. import logs
from ..events import bus
from ..media import ffmpeg
from ..paths import render_dir
from . import easing

logger = logs.get_logger("pipeline.render")

# Quality for the INTERMEDIATE encodes (event segment -> xfade chain ->
# chunk draft). The normal filtered path performs the segment encode and then
# one fused chunk encode; merge and final delivery normally stream-copy the
# video. Intermediates therefore run at a higher quality target than the final
# (21) so the authoritative delivery pass does not compound visible loss.
INTER_CRF = "19"

X_TO_XFADE = {"cut": "fade", "crossfade": "fade", "fade": "fade",
              "fade_black": "fadeblack", "none": "fade"}

FONT_CANDIDATES = [
    # Bundled font: guaranteed on Android and on minimal Linux hosts where
    # system font packages are absent (captions were silently skipped).
    str(Path(__file__).resolve().parents[2] / "assets" / "fonts" / "DejaVuSans-Bold.ttf"),
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    # Termux layout is $PREFIX/share/fonts/TTF - NOT the Debian
    # truetype/dejavu/ tree. Verified on the device: the two Termux entries
    # below the TTF/ subdir did not exist, so find_font() returned None and
    # EVERY video rendered on the phone shipped with no captions and no title
    # card, silently, because `font` being None just skips the caption filters.
    os.path.join(os.environ.get("PREFIX", ""), "share/fonts/TTF/DejaVuSans-Bold.ttf"),
    os.path.join(os.environ.get("PREFIX", ""), "share/fonts/TTF/DejaVuSans.ttf"),
    os.path.join(os.environ.get("PREFIX", ""), "share/fonts/DejaVuSans-Bold.ttf"),
    os.path.join(os.environ.get("PREFIX", ""), "share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    "/system/fonts/Roboto-Bold.ttf",
    "/system/fonts/Roboto-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
]

# Searched when no exact candidate matches, in priority order. Bounded so a
# stray huge tree cannot stall a render.
FONT_SEARCH_DIRS = [
    os.path.join(os.environ.get("PREFIX") or "/usr/local",
                 "share", "fonts"),
    "/usr/share/fonts",
    "/system/fonts",
]
FONT_PREFERRED = ("dejavusans-bold", "dejavusans", "roboto-bold", "roboto")


def _search_font() -> str | None:
    """Locate a usable TTF/OTF by scanning the usual font roots.

    Prefers DejaVu Sans Bold, then any name in FONT_PREFERRED, then any font at
    all - a caption in an unintended typeface still beats no caption.
    """
    found: list[str] = []
    for root in FONT_SEARCH_DIRS:
        if not os.path.isdir(root):
            continue
        for dp, dn, fn in os.walk(root):
            dn[:] = [d for d in dn if d not in {"__pycache__", ".git"}]
            for f in fn:
                if f.lower().endswith((".ttf", ".otf")):
                    found.append(os.path.join(dp, f))
            if len(found) > 400:
                break
        if found:
            break
    if not found:
        return None
    lowered = {p: os.path.basename(p).lower().replace("_", "") for p in found}
    for want in FONT_PREFERRED:
        for p, name in lowered.items():
            if name.startswith(want):
                return p
    return sorted(found)[0]

_font_cache: str | None | None = None  # None = not resolved, "" = none found


def find_font() -> str | None:
    """Path to a usable TTF/OTF, or None.

    None silently disables captions and the title card, so it is logged loudly
    - that is exactly how the missing Termux path went unnoticed.
    """
    global _font_cache
    if _font_cache is not None:
        return _font_cache or None
    for cand in FONT_CANDIDATES:
        if os.path.exists(cand):
            _font_cache = cand
            return cand
    found = _search_font()
    if found:
        logger.warning("no font at a known path; using discovered font %s", found)
        _font_cache = found
        return found
    logger.error("NO FONT FOUND - captions and the title card will be SKIPPED "
                 "for this project. Install a font (Termux: pkg install "
                 "fontconfig ttf-dejavu) or add its path to FONT_CANDIDATES.")
    _font_cache = ""
    return None


def quality_config() -> dict:
    from .. import config as app_config
    return app_config.load().get("quality", {}) or {}


def _camera_overscan(width: int, height: int, kb: dict, ken_burns: bool) -> tuple[int, int]:
    """Return the minimum safe working canvas for this camera move.

    The old renderer always built a 1.6x canvas even for a 2-5% move. That
    made every downstream full-frame filter process 2.56x the output pixels.
    The working canvas now follows the actual maximum zoom of the event.
    A small safety margin absorbs integer rounding without recreating the old
    waste. When Ken Burns is disabled, no overscan is needed at all.
    """
    if not ken_burns or not kb.get("amp"):
        return max(2, int(width)), max(2, int(height))
    try:
        amp = max(0.0, float(kb.get("amp") or 0.0))
    except (TypeError, ValueError):
        amp = 0.0
    # zoompan's current camera model uses 1 + amp as its maximum zoom.
    # 8% headroom is deliberately above the geometric minimum, while still
    # cutting a large fraction of the old 1.6x working-pixel cost.
    zoom = 1.0 + amp
    safety = 1.08
    sw = max(int(width * zoom * safety + 0.999), int(width))
    sh = max(int(height * zoom * safety + 0.999), int(height))
    # Keep codec-friendly even dimensions.
    sw += sw & 1
    sh += sh & 1
    return sw, sh


def _grade_filters(chunk: dict, style: str, palette: list[str] | None) -> list[str]:
    p = easing.pacing(style)
    g = easing.grade_deltas(palette, strength=0.22)
    q = quality_config()
    filters = []
    if any(abs(float(g[k])) > 0.0005 for k in ("rs", "gs", "bs")):
        filters.append(f"colorbalance=rs={g['rs']:.3f}:gs={g['gs']:.3f}:bs={g['bs']:.3f}")
    filters.append(f"eq=contrast={p['contrast']:.3f}:saturation={p['saturation']:.3f}")
    # film-physics: mild luma-only unsharp mask (5:5:0.5 — natural
    # detail, chroma untouched so no color noise; researched values)
    if q.get("sharpen", True):
        filters.append("unsharp=5:5:0.5:5:5:0.0")
    # natural lens vignette: light intensity falls with cos^4(theta)
    # from the optical axis; PI/6 approximates the subtle edge shading
    # of a wide lens without darkening the subject
    if q.get("vignette", True):
        filters.append("vignette=PI/6")
    if p["grain"] > 0:
        filters.append(f"noise=alls={p['grain']:.0f}:allf=t+u")
    return filters


def kb_zoompan(kb: dict, duration: float, fps: float,
               width: int, height: int) -> str:
    """Build the zoompan filter for a Ken Burns move.

    zoompan is the right tool: `zoom` is stateful per output frame and
    `on` is the output frame index, so eased expressions work — unlike
    crop, whose w/h cannot reference t at init.
    """
    n = max(2, int(round(duration * fps)))
    a = float(kb.get("amp") or 0.05)
    mode = kb.get("mode") or "zoom_in"
    # SMOOTHSTEP ease: e=clamp(on/n); e²(3-2e) — zero velocity AND zero
    # acceleration at both ends (jerk-free start/stop; the cosine ease
    # still had visible take-off). Cinematic motion reads as weightless.
    e = f"min(1,max(0,on/{n}))"
    ease = f"({e})*({e})*(3-2*({e}))"
    z_fixed = f"{1.0 + a:.4f}"
    if mode == "zoom_in":
        z = f"1+{a:.4f}*{ease}"
        x, y = "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
    elif mode == "zoom_out":
        z = f"1+{a:.4f}*(1-{ease})"
        x, y = "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
    elif mode == "pan_right":
        z = z_fixed
        x, y = f"(iw-iw/zoom)*{ease}", "ih/2-(ih/zoom/2)"
    elif mode == "pan_left":
        z = z_fixed
        x, y = f"(iw-iw/zoom)*(1-{ease})", "ih/2-(ih/zoom/2)"
    else:  # diag
        z = z_fixed
        x, y = f"(iw-iw/zoom)*{ease}", f"(ih-ih/zoom)*{ease}*0.5"
    return (f"zoompan=z='{z}':x='{x}':y='{y}':d=1"
            f":s={width}x{height}:fps={fps}")


def _event_vf_spec(event: dict, width: int, height: int, fps: float,
                   style: str, palette: list[str] | None,
                   ken_burns: bool, grade: bool,
                   force_vulkan: bool | None = None) -> str:
    """Exact event filter chain, optionally moving geometry to Vulkan."""
    kb = event.get("_kb") or {}
    sw, sh = _camera_overscan(width, height, kb, ken_burns)
    use_vulkan = (_use_vulkan_video_filters()
                  if force_vulkan is None else bool(force_vulkan))
    if use_vulkan:
        # Vulkan/libplacebo performs the expensive resize + aspect crop, then
        # hwdownload returns ordinary frames for the remaining CPU-only
        # camera/grade filters. This is deliberately conservative: no GPU
        # path is selected unless a real device probe succeeded.
        chain = [
            f"hwupload=derive_device=vulkan,libplacebo=w={sw}:h={sh}:"
            "force_original_aspect_ratio=increase:reset_sar=true,"
            "hwdownload,format=yuv420p"
        ]
    else:
        chain = [f"scale={sw}:{sh}:force_original_aspect_ratio=increase",
                 f"crop={sw}:{sh}"]
    source_fps = event.get("source_fps")
    try:
        needs_fps = source_fps is None or abs(float(source_fps) - fps) > 0.1
    except (TypeError, ValueError):
        needs_fps = True
    if needs_fps:
        chain.append(f"fps={fps}")
    if ken_burns and kb.get("amp") is not None:
        chain.append(kb_zoompan(kb, max(float(event["seg_duration"]), 0.5),
                                fps, width, height))
    elif sw != width or sh != height:
        chain.append(f"scale={width}:{height}")
    if grade:
        chain += _grade_filters({"style": style}, style, palette)
    chain += ["format=yuv420p", "setsar=1"]
    return ",".join(chain)


ENCODE_TIMEOUT = 900        # seconds, per ffmpeg invocation
MAX_EVENT_SECONDS = 30.0    # 900 s / 18.5 s-per-output-second ~= 48 s; keep margin


def _encode_once(event: dict, src: str, vf: str, venc: list[str], fps: float,
                 out_path: str) -> None:
    """One bounded encode with hardware decode when the runtime proves it works."""
    decode = ffmpeg.video_decoder_args(src)
    hw_globals = (ffmpeg.vulkan_global_args()
                  if "hwupload=derive_device=vulkan" in vf else [])
    args = [
        *hw_globals,
        "-stream_loop", "-1",
        *decode,
        "-ss", f"{event['source_start']:.3f}", "-i", src,
        "-t", f"{event['seg_duration']:.3f}",
        "-vf", vf,
        "-an",
        "-c:v", *venc,
        "-r", str(fps), out_path,
    ]
    try:
        ffmpeg.run_ffmpeg(args, timeout=ENCODE_TIMEOUT)
    except RuntimeError:
        if decode:
            logger.warning("segment %s: MediaCodec decode failed; retrying with "
                           "software decode and the same video encoder",
                           event.get("id"))
            cpu_args = list(args)
            # remove the decoder pair while preserving all other arguments
            for token in ("-c:v", decode[1]):
                try:
                    cpu_args.remove(token)
                except ValueError:
                    pass
            ffmpeg.run_ffmpeg(cpu_args, timeout=ENCODE_TIMEOUT)
        else:
            raise


def render_event_segment(event: dict, width: int, height: int, fps: float,
                         out_path: str, style: str = "cinematic",
                         palette: list[str] | None = None,
                         ken_burns: bool = True, grade: bool = True) -> None:
    """Render one visual event to a uniform-codec segment file, with the
    Ken Burns camera move and chapter grading."""
    src = event["clip_file"]
    if not src or not os.path.exists(src):
        raise RuntimeError(f"asset missing for event {event['id']}: {src}")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    use_vulkan = _use_vulkan_video_filters()
    vf = _event_vf_spec(event, width, height, fps, style, palette,
                        ken_burns, grade)
    venc = ffmpeg.video_encode_args(width, height, fps, crf=INTER_CRF)
    # -stream_loop -1 is what stops the frozen-frame bug. 42% of the clip
    # cache measured unprobeable (truncated downloads), and the rest are often
    # far shorter than the segment: -t then runs past the end of the input and
    # the fps= filter in `vf` duplicates the last frame to hold the output rate.
    # A real 4-minute video shipped with freezes of 64.9s and 55.9s - over half
    # the runtime was a still image. Looping the source keeps motion for the
    # whole segment; a visible loop cut is a minor fault, a minute of frozen
    # frame is not a video.
    # A single ffmpeg invocation is capped at ENCODE_TIMEOUT. Measured on this
    # SoC, 1080p Ken Burns encodes at 8.7-18.5 s of CPU per second of output, so
    # 900 s affords at most ~48 s of output. Run yt-6a9a4c64 gave one event a
    # 76.8 s seg_duration (a dropped scene's time collapsed onto its neighbour):
    # the hardware encoder hit 900 s, the libx264 fallback hit 900 s, and the
    # whole draft stage failed. Split long events so no invocation can overrun.
    dur = float(event.get("seg_duration") or 0.0)

    def _encode_with(encoder: list[str], vf_spec: str) -> None:
        """Encode the whole event consistently with one encoder/filter profile."""
        if dur <= MAX_EVENT_SECONDS:
            _encode_once(event, src, vf_spec, encoder, fps, out_path)
            return

        n = int(dur // MAX_EVENT_SECONDS) + (1 if dur % MAX_EVENT_SECONDS else 0)
        each = dur / n
        parts: list[str] = []
        try:
            for i in range(n):
                sub = dict(event)
                sub["seg_duration"] = each
                sub["source_start"] = (
                    float(event.get("source_start") or 0.0) + i * each
                )
                event_part = f"{out_path}.part{i}.mp4"
                # Track the part before encoding so a failed/timed-out encode
                # cannot leave an orphan .part file behind.
                parts.append(event_part)
                _encode_once(sub, src, vf_spec, encoder, fps, event_part)
            ffmpeg.concat_video(parts, out_path, copy=True)
        finally:
            for cleanup_part in parts:
                try:
                    os.unlink(cleanup_part)
                except OSError:
                    pass

    try:
        _encode_with(venc, vf)
    except RuntimeError as exc:
        # A source format/driver can reject Vulkan even after the device probe.
        # Retry the whole event with the exact CPU filter graph first, while
        # retaining the same H.264 MediaCodec encoder. Only then consider x264 fallback.
        if use_vulkan:
            logger.warning("segment %s: Vulkan processing failed (%s); retrying "
                           "with CPU filters and the same encoder",
                           event.get("id"), str(exc)[:160])
            vf_cpu = _event_vf_spec(event, width, height, fps, style, palette,
                                    ken_burns, grade, force_vulkan=False)
            try:
                _encode_with(venc, vf_cpu)
                return
            except RuntimeError as cpu_exc:
                exc = cpu_exc
        # Never mix codecs inside a split event. Retry the entire event with
        # x264 if Android MediaCodec refuses to open under contention.
        # The chunk-level graph still produces authoritative H.264/AVC output
        # when its selected encoder performs the encode pass.
        if venc and venc[0] in {"hevc_mediacodec", "h264_mediacodec"}:
            logger.warning(
                "segment %s: MediaCodec encoder %s refused (%s); "
                "falling back to libx264 for this event",
                event.get("id"), venc[0], str(exc)[:160],
            )
            try:
                os.unlink(out_path)
            except OSError:
                pass
            _encode_with(["libx264", "-preset", "veryfast", "-crf", INTER_CRF],
                         vf_cpu if use_vulkan else vf)
        else:
            raise

    if dur > MAX_EVENT_SECONDS:
        n = int(dur // MAX_EVENT_SECONDS) + (1 if dur % MAX_EVENT_SECONDS else 0)
        each = dur / n
        logger.info("segment %s: %.1fs split into %d part(s) of %.1fs to stay "
                    "inside the %ds encode cap", event.get("id"), dur, n, each,
                    ENCODE_TIMEOUT)


def _chain_cache_key(segments: list[str], events: list[dict], style: str,
                     width: int, height: int, fps: float) -> str:
    """Identity of an xfade chain.

    Everything that can change the bytes: each input segment (path + mtime +
    size), every event's duration and transition (these set the xfade offsets),
    the style (picks the transition-duration table), the geometry and fps, and
    the encoder arguments.
    """
    import hashlib
    import json as _json
    h = hashlib.sha1()
    for s in segments:
        h.update(str(s).encode("utf-8", "replace"))
        try:
            st = os.stat(ffmpeg._safe_path(s))
            h.update(f"|{st.st_mtime_ns}|{st.st_size}".encode())
        except OSError:
            h.update(b"|missing|0")
        h.update(b"#")
    for ev in events:
        h.update(_json.dumps(
            [round(float(ev.get("seg_duration") or 0.0), 3),
             ev.get("transition") or "cut"], sort_keys=True).encode())
        h.update(b"#")
    h.update(f"{style}|{width}|{height}|{fps}".encode())
    h.update(_json.dumps(ffmpeg.video_encode_args(width, height, fps,
                                                  crf=INTER_CRF)).encode())
    h.update(ffmpeg.video_processing_tag().encode())
    return h.hexdigest()


# --------------------------------------------------------------------------
# P2-1: process-wide encoder concurrency.
#
# Chunk drafts can run in parallel now, so a per-chunk worker cap is not
# enough. render_chunk_draft's own comment records the failure: opening 1080p
# hardware encoders 4-wide dies with "Error while opening encoder" / "Flush
# failed: Try again" (rc=245). The semaphore below is the single place that
# bounds the TOTAL number of concurrent ffmpeg video encodes in the process,
# whatever started them.
# --------------------------------------------------------------------------
_ENCODE_SEM: "threading.Semaphore | None" = None
_ENCODE_SEM_LOCK = threading.Lock()


def encoder_slots() -> int:
    """How many video encodes may run at once on this device, right now."""
    from ..resources import mem_available_mb
    cap = 2 if (ffmpeg.hardware_hevc_available()
                or ffmpeg.hardware_h264_available()) else 4
    if mem_available_mb() < 2200:
        cap = 1
    return max(1, cap)


def _encode_semaphore() -> "threading.Semaphore":
    """The shared encoder semaphore, created once per process.

    Deliberately sized on first use and never resized: swapping a semaphore
    while threads hold it would let the total exceed the hardware limit, which
    is the exact failure this exists to prevent.
    """
    global _ENCODE_SEM
    with _ENCODE_SEM_LOCK:
        if _ENCODE_SEM is None:
            _ENCODE_SEM = threading.Semaphore(encoder_slots())
        return _ENCODE_SEM


def parallel_draft_workers() -> int:
    """P2-1: how many chunk drafts may be rendered concurrently.

    Capped at 2 as specified, and only above the 1800 MB free-RAM guard; below
    that a single draft at a time, because two concurrent 1080p encode graphs
    plus their filter buffers is what exhausts the phone. The encoder semaphore
    still applies inside each draft, so total encoder count never exceeds
    encoder_slots() however many drafts are in flight.
    """
    from ..resources import mem_available_mb
    if mem_available_mb() <= 1800:
        return 1
    return 2


def _boundary_fade_filter(is_first: bool, is_last: bool, duration: float,
                          bridge: float) -> str | None:
    """afade chain that bridges this chunk into its neighbours.

    P2-2: the chunk boundary crossfade used to be built at merge time with an
    `acrossfade` chain over EVERY draft's audio, which re-encoded the whole
    narration + music track a second time. Baking an equal-power fade into each
    draft's own audio encode (which happens anyway) lets `merge_chunks` become a
    pure stream copy.

    `qsin` is the quarter-sine curve, i.e. equal power - the same property the
    merge-time `acrossfade` comment calls out. Unlike a true crossfade these
    fades do not overlap, so there is a brief dip instead of a seamless
    crossfade; at a chunk boundary, which is always a scene change, that is the
    trade being bought. Set quality.music_bridge_mode="crossfade" to restore the
    overlapping merge-time behaviour.
    """
    if bridge <= 0.05 or duration <= bridge * 2:
        return None
    parts: list[str] = []
    if not is_first:
        parts.append(f"afade=t=in:st=0:d={bridge:.3f}:curve=qsin")
    if not is_last:
        parts.append(
            f"afade=t=out:st={max(0.0, duration - bridge):.3f}"
            f":d={bridge:.3f}:curve=qsin")
    return ",".join(parts) or None


def _bridge_mode() -> str:
    """'draft_fade' (P2-2, fast) or 'crossfade' (overlapping, merge-time)."""
    from .. import config as app_config
    q = app_config.load().get("quality", {}) or {}
    mode = str(q.get("music_bridge_mode", "draft_fade") or "draft_fade")
    return mode if mode in ("draft_fade", "crossfade") else "draft_fade"


def _should_fuse(vfilters: list[str], n_segments: int) -> bool:
    """Fuse the xfade chain and the caption/overlay encode into one pass?

    Needs >1 segment (xfade exists) and at least one video filter to apply.
    With a single segment there is no chain, so _chain_events just stream-copies
    and the caption encode is the only real encode either way. Kept as a
    separate predicate so tests can exercise both paths against each other.
    """
    return bool(vfilters) and n_segments > 1


def _xfade_chain_spec(segments: list[str], events: list[dict],
                      style: str) -> tuple[list[str], str, float]:
    """The xfade filter chain for these segments.

    Returns (chain filters, output label, accumulated duration). Shared by
    _chain_events (which encodes it to a file) and the fused draft encode
    (which continues the graph straight into captions), so the two can never
    disagree about transition offsets.

    Offsets are cumulative: each xfade overlaps its predecessor by xdur, so
    the joined timeline runs sum(durs) - sum(xdur). Caption timing downstream
    is expressed on THAT timeline, exactly as it is when captions are applied
    to the already-chained file.
    """
    n = len(segments)
    durs = [float(ev["seg_duration"]) for ev in events]
    acc = durs[0]
    chain: list[str] = []
    prev_label = "[0:v]"
    for i in range(1, n):
        xdur = easing.transition_duration_for(
            events[i - 1].get("transition") or "cut", style)
        label = f"[v{i}]" if i < n - 1 else "[vout]"
        trans = X_TO_XFADE.get(events[i - 1].get("transition"), "fade")
        offset = round(acc - xdur, 3)
        chain.append(
            f"{prev_label}[{i}:v]xfade=transition={trans}:duration={xdur:.3f}"
            f":offset={offset:.3f}{label}")
        prev_label = label
        acc = acc + durs[i] - xdur
    return chain, prev_label, round(acc, 3)


def _vulkan_xfade_chain_spec(segments: list[str], events: list[dict],
                              style: str) -> tuple[list[str], str, float]:
    """GPU xfade chain using Vulkan, with software-frame download at the end."""
    durs = [float(ev["seg_duration"]) for ev in events]
    chain = [f"[{i}:v]hwupload=derive_device=vulkan[vk{i}]"
             for i in range(len(segments))]
    prev = "[vk0]"
    acc = durs[0]
    for i in range(1, len(segments)):
        xdur = easing.transition_duration_for(
            events[i - 1].get("transition") or "cut", style)
        trans = X_TO_XFADE.get(events[i - 1].get("transition"), "fade")
        offset = round(acc - xdur, 3)
        label = f"[vh{i}]" if i < len(segments) - 1 else "[vhout]"
        chain.append(
            f"{prev}[vk{i}]xfade_vulkan=transition={trans}:duration={xdur:.3f}:"
            f"offset={offset:.3f}{label}")
        prev = label
        acc = acc + durs[i] - xdur
    return chain, prev, round(acc, 3)


def _use_vulkan_video_filters() -> bool:
    q = quality_config()
    return bool(q.get("vulkan_video_filters", True)) \
        and ffmpeg.video_processing_tag() == "vulkan"


def _chain_events(segments: list[str], events: list[dict], out_path: str,
                  style: str = "cinematic", width: int = 0, height: int = 0,
                  fps: float = 30.0) -> float:
    """Join segments with an xfade chain; returns final duration.

    This is the second full software/hardware encode of every chunk, and its
    output is fully determined by (segments, events, style, geometry, encoder).
    A repair that only changed captions or audio therefore used to re-pay for
    it. The result is now cached beside the output and re-used verbatim.
    """
    n = len(segments)
    if n == 1:
        ffmpeg.run_ffmpeg(["-i", segments[0], "-c", "copy", out_path], timeout=600)
        return float(ffmpeg.probe(out_path)["duration"] or 0)

    # -- cache: an identical chain from an earlier attempt -------------------
    key = _chain_cache_key(segments, events, style, width, height, fps)
    cached = f"{out_path}.{key[:12]}.chain.mp4"
    if os.path.exists(cached):
        try:
            cinfo = ffmpeg.probe(cached)
            cdur = float(cinfo["duration"] or 0.0)
            cv = cinfo.get("video") or {}
            dims_ok = (not width or not cv.get("width") or int(cv["width"]) == int(width)) and (
                not height or not cv.get("height") or int(cv["height"]) == int(height))
            if cdur > 0.0 and dims_ok:
                tmp_out = out_path + f".{os.getpid()}.tmp.mp4"
                shutil.copyfile(cached, tmp_out)
                os.replace(tmp_out, out_path)
                logger.info("chain cache hit %s (%.1fs) - skipped xfade encode",
                            key[:8], cdur)
                return round(cdur, 3)
        except Exception as e:                          # noqa: BLE001
            logger.debug("chain cache entry unusable (%s); rebuilding", e)

    inputs: list[str] = []
    for s in segments:
        inputs += ["-i", s]
    if _use_vulkan_video_filters():
        chain, label, acc = _vulkan_xfade_chain_spec(segments, events, style)
        chain.append(f"{label}hwdownload,format=yuv420p[vout]")
    else:
        chain, _label, acc = _xfade_chain_spec(segments, events, style)
    hw_globals = ffmpeg.vulkan_global_args() if _use_vulkan_video_filters() else []
    try:
        ffmpeg.run_ffmpeg([
            *hw_globals,
            *inputs,
            "-filter_complex", ";".join(chain),
            "-map", "[vout]",
            "-c:v", *ffmpeg.video_encode_args(width, height, fps, crf=INTER_CRF),
            out_path,
        ], timeout=1800)
    except RuntimeError:
        if _use_vulkan_video_filters():
            logger.warning("Vulkan xfade failed; retrying xfade on CPU with H.264 MediaCodec encoder")
            chain_cpu, _label_cpu, acc = _xfade_chain_spec(segments, events, style)
            ffmpeg.run_ffmpeg([
                *inputs,
                "-filter_complex", ";".join(chain_cpu),
                "-map", "[vout]",
                "-c:v", *ffmpeg.video_encode_args(width, height, fps, crf=INTER_CRF),
                out_path,
            ], timeout=1800)
        else:
            raise
    _prune_chain_cache(out_path)
    try:
        tmp_cache = cached + f".{os.getpid()}.tmp.mp4"
        shutil.copyfile(out_path, tmp_cache)
        os.replace(tmp_cache, cached)
    except OSError as e:
        logger.debug("could not store chain cache entry: %s", e)
    return round(acc, 3)


def _prune_chain_cache(out_path: str, keep: int = 2) -> None:
    """Keep only the newest `keep` chain-cache files for this output path."""
    import glob
    try:
        files = sorted(glob.glob(f"{out_path}.*.chain.mp4"),
                       key=lambda p: os.stat(p).st_mtime_ns, reverse=True)
    except OSError:
        return
    # files is newest-first. A fresh entry is about to be written, so retain
    # the newest (keep - 1) and drop the rest.
    for old in files[max(0, keep - 1):]:
        try:
            os.remove(old)
        except OSError:
            pass


# ---------------------------------------------------------------- overlays & captions

def _drawtext(text: str, font: str, fontsize: int, color: str, alpha: str,
              x: str, y: str, enable: str | None = None,
              text_dir: str | None = None) -> str:
    """Build a drawtext filter that survives ANY caption/title content.

    ffmpeg 7.1 filtergraph parser (verified live, both failure modes
    reproduced):
      - a literal ':' inside an option value CANNOT be escaped — quotes
        do not protect it, '\\:' is consumed by graph-level parsing, and
        even ffmpeg's own documented apostrophe example fails with
        "No such filter".  A title like "Earth's Story: 5% complete"
        killed the whole chunk draft (rc=234).
      - the bulletproof path is `textfile=`: the text lives in a file
        and never enters the filtergraph at all — colon, apostrophe,
        percent, comma, anything renders verbatim.
    Only the alpha/enable EXPRESSIONS stay in the graph (quoted; they
    contain commas — graph-level quoting protects those — and never
    contain colons).
    """
    import os
    import tempfile
    if not font:
        font = find_font() or ""
    if not font:
        raise RuntimeError("caption/title font unavailable; install a TTF font")
    fd, path = tempfile.mkstemp(prefix="yt-cap-", suffix=".txt",
                                dir=text_dir or None)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write((text or " ").replace("\n", " "))
    f = (f"drawtext=expansion=none:fontfile='{font}':textfile='{path}'"
         f":fontsize={fontsize}:fontcolor={color}:alpha='{alpha}':x={x}:y={y}"
         f":borderw=2:bordercolor=black@0.55:line_spacing=4")
    if enable:
        f += f":enable='{enable}'"
    return f


# ---------------------------------------------------------------- ASS captions

_LIBASS_OK: bool | None = None
_FONT_FAMILY_CACHE: dict[str, str] = {}


_DRAWTEXT_OK: bool | None = None


def drawtext_available() -> bool:
    """True when the ffmpeg build includes the freetype drawtext filter.

    Minimal static builds (and some Android builds) ship libass without
    drawtext. Probing once lets the renderer use ASS captions and skip
    drawtext overlays instead of failing the whole filtergraph.
    """
    global _DRAWTEXT_OK
    if _DRAWTEXT_OK is None:
        try:
            res = subprocess.run([ffmpeg.FFMPEG, "-hide_banner", "-filters"],
                                 capture_output=True, text=True, timeout=60)
            _DRAWTEXT_OK = res.returncode == 0 and " drawtext " in (res.stdout or "")
        except Exception:                                     # noqa: BLE001
            _DRAWTEXT_OK = False
    return _DRAWTEXT_OK


def libass_available() -> bool:
    """True when ffmpeg was built with libass (the `subtitles` filter exists).

    Confirmed on the phone (ffmpeg 8.1.2, --enable-libass) and in the sandbox.
    Cached: the answer cannot change within a process.
    """
    global _LIBASS_OK
    if _LIBASS_OK is None:
        try:
            res = subprocess.run([ffmpeg.FFMPEG, "-hide_banner", "-filters"],
                                 capture_output=True, text=True, timeout=60)
            if res.returncode != 0:
                logger.warning("ffmpeg -filters exited %s; assuming no libass: %s",
                               res.returncode, (res.stderr or "")[-200:])
            _LIBASS_OK = (res.returncode == 0
                          and " subtitles " in (res.stdout or ""))
        except Exception:                                     # noqa: BLE001
            _LIBASS_OK = False
    return _LIBASS_OK


def _font_family_from_file(path: str) -> str | None:
    """Family name out of a TTF/OTF `name` table, without fontconfig.

    libass matches a Style's Fontname against a font FAMILY, so drawtext's
    fontfile=<path> cannot be reused verbatim. Parsing the sfnt `name` table
    needs no external tool (fc-scan is not guaranteed on Termux), so it is the
    primary method; the result is verified identical to `fc-scan --format
    %{family}` on DejaVuSans-Bold.ttf.
    """
    cached = _FONT_FAMILY_CACHE.get(path)
    if cached is not None:
        return cached or None
    family: str | None = None
    try:
        with open(path, "rb") as fh:
            data = fh.read(1 << 20)
        if len(data) >= 12 and data[:4] in (b"\x00\x01\x00\x00", b"true", b"OTTO"):
            num = int.from_bytes(data[4:6], "big")
            off, name_off = 12, None
            for _ in range(num):
                rec = data[off:off + 16]
                if len(rec) < 16:
                    break
                if rec[:4] == b"name":
                    name_off = int.from_bytes(rec[8:12], "big")
                off += 16
            if name_off is not None:
                count = int.from_bytes(data[name_off + 2:name_off + 4], "big")
                str_off = int.from_bytes(data[name_off + 4:name_off + 6], "big")
                base = name_off + 6
                for i in range(count):
                    r = data[base + i * 12: base + (i + 1) * 12]
                    if len(r) < 12:
                        break
                    pid = int.from_bytes(r[0:2], "big")
                    nid = int.from_bytes(r[6:8], "big")
                    length = int.from_bytes(r[8:10], "big")
                    so = int.from_bytes(r[10:12], "big")
                    if nid not in (16, 1):      # 16 = typographic family
                        continue
                    raw = data[name_off + str_off + so:
                               name_off + str_off + so + length]
                    try:
                        s = (raw.decode("utf-16-be", "ignore") if pid in (0, 3)
                             else raw.decode("latin-1", "ignore")).strip()
                    except UnicodeError as e:
                        logger.debug("font name record %d unreadable: %s", nid, e)
                        continue
                    if not s:
                        continue
                    if nid == 16:
                        family = s
                        break
                    if family is None:
                        family = s
    except Exception:                                           # noqa: BLE001
        family = None
    _FONT_FAMILY_CACHE[path] = family or ""
    return family or None


def _ass_time(t: float) -> str:
    """Seconds -> ASS timestamp H:MM:SS.cc (centiseconds)."""
    t = max(0.0, float(t))
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t - h * 3600.0 - m * 60.0
    if s >= 60.0:                     # guard against 59.999 rounding up
        s = 59.99
    return f"{h}:{m:02d}:{s:05.2f}"


def _ass_text(text: str) -> str:
    """Escape caption text for an ASS Dialogue Text field.

    ASS reserves '\\' as its escape character and '{...}' as override blocks,
    so a stray brace in the narration would otherwise swallow the rest of the
    line. Colons and commas are SAFE here - unlike drawtext, where a colon in
    a title killed a whole chunk draft (see _drawtext) - because the Text
    field is everything after the ninth comma of the Dialogue line.
    """
    t = (text or "").replace("\\", "\\\\")
    t = t.replace("{", "\\{").replace("}", "\\}")
    t = t.replace("\r", " ").replace("\n", " ")
    return t or " "


def _caption_ass_file(proj: dict, chunk: dict, font: str, ass_path: str,
                      width: int, height: int) -> int:
    """Write this chunk's word-synced captions as one ASS file.

    Reproduces the drawtext layout exactly: same windowing, same caption_lines
    wrapping, same 13px white @ 0.92 with a 2px black outline, same bottom
    offsets (40px for a single line, 14px for a two-line block). Returns the
    number of Dialogue lines written (0 = nothing to caption).
    """
    tr = proj.get("transcript") or {}
    segments = tr.get("segments") or []
    start_s = float(chunk.get("start_s") if chunk.get("start_s") is not None
                    else (chunk.get("_audio_bounds") or [0])[0])
    end_s = float(chunk.get("end_s") if chunk.get("end_s") is not None
                  else (chunk.get("_audio_bounds") or [0, 0])[1])
    q = quality_config()
    max_chars = int(q.get("caption_max_chars", 40))
    family = _font_family_from_file(font) or "Sans Serif"

    dialogues: list[str] = []
    for seg in segments:
        s, e = float(seg.get("start", 0)), float(seg.get("end", 0))
        if e < start_s - 0.2 or s > end_s + 0.2:
            continue
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        lines = easing.caption_lines(text, max_chars)
        if not lines:
            continue
        rel_start = max(0.0, s - start_s)
        rel_end = min(end_s - start_s, e - start_s + 0.2)
        if rel_end <= rel_start:
            continue
        # Alignment 2 = bottom-centre, so MarginV is the gap below the block.
        style = "Cap1" if len(lines) == 1 else "Cap2"
        dialogues.append(
            f"Dialogue: 0,{_ass_time(rel_start)},{_ass_time(rel_end)},{style},"
            f",0,0,0,," + "\\N".join(_ass_text(l) for l in lines))
    if not dialogues:
        return 0

    def _style(name: str, margin_v: int) -> str:
        # &HAABBGGRR: AA = transparency (00 opaque). 0.92 opacity -> 0x14.
        # Outline black at drawtext's 0.55 alpha -> transparency 0x73.
        return (f"Style: {name},{family},13,&H14FFFFFF,&H000000FF,&H73000000,"
                f"&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,{margin_v},1")

    header = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {int(width)}",
        f"PlayResY: {int(height)}",
        "ScaledBorderAndShadow: yes",
        "WrapStyle: 0",
        "YCbCr Matrix: TV.709",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        _style("Cap1", 40),
        _style("Cap2", 14),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
        "Effect, Text",
    ]
    Path(ass_path).write_text("\n".join(header + dialogues) + "\n",
                              encoding="utf-8")
    return len(dialogues)


def _ass_filter_arg(ass_path: str, fontdir: str) -> str:
    """`subtitles=` argument, escaped for both the filtergraph and the filter.

    The subtitles filter runs its own option parser over the value, so ':' and
    '\\' must be escaped for IT as well as for the graph-level parser.
    """
    def esc(p: str) -> str:
        return (p.replace("\\", "\\\\").replace(":", "\\:")
                 .replace("'", "\\'").replace("[", "\\[")
                 .replace("]", "\\]"))
    return f"subtitles=f='{esc(ass_path)}':fontsdir='{esc(fontdir)}'"


def _caption_filters(proj: dict, chunk: dict, font: str,
                     text_dir: str | None = None,
                     width: int = 0, height: int = 0) -> list[str]:
    """Word-synced captions for this chunk (relative times).

    Prefers ONE libass `subtitles=` filter over N per-line drawtext nodes: a
    30 s chunk carries ~20 drawtext filters, each of which ffmpeg evaluates
    for every frame whether or not it is enabled. libass rasterises the whole
    caption track in a single filter. Falls back to the drawtext path when
    libass is missing or the font family cannot be resolved, so behaviour is
    unchanged on a build without libass.
    """
    if width > 0 and height > 0 and libass_available():
        import tempfile as _tempfile
        base_dir = text_dir or os.path.join(_tempfile.gettempdir(),
                                            "project-yt-captions")
        os.makedirs(base_dir, exist_ok=True)
        ass_path = os.path.join(base_dir,
                                f"captions-{chunk.get('id', 'chunk')}.ass")
        try:
            n = _caption_ass_file(proj, chunk, font, ass_path, width, height)
        except Exception as e:                                # noqa: BLE001
            logger.warning("ASS caption build failed (%s); using drawtext", e)
            n = 0
        if n:
            fontdir = os.path.dirname(font) or "."
            return [_ass_filter_arg(ass_path, fontdir)]

    # ---- drawtext fallback (no libass, or nothing resolved) ----------------
    if not drawtext_available():
        logger.warning("ffmpeg has neither usable libass captions nor drawtext; captions skipped")
        return []
    tr = proj.get("transcript") or {}
    segments = tr.get("segments") or []
    start_s = float(chunk.get("start_s") if chunk.get("start_s") is not None
                    else (chunk.get("_audio_bounds") or [0])[0])
    end_s = float(chunk.get("end_s") if chunk.get("end_s") is not None
                  else (chunk.get("_audio_bounds") or [0, 0])[1])
    q = quality_config()
    max_chars = int(q.get("caption_max_chars", 40))
    filters = []
    for seg in segments:
        s, e = float(seg.get("start", 0)), float(seg.get("end", 0))
        if e < start_s - 0.2 or s > end_s + 0.2:
            continue
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        lines = easing.caption_lines(text, max_chars)
        if not lines:
            continue
        rel_start = max(0.0, s - start_s)
        rel_end = min(end_s - start_s, e - start_s + 0.2)
        if rel_end <= rel_start:
            continue
        enable = f"between(t,{rel_start:.2f},{rel_end:.2f})"
        # two-line layout, centered at 82% height
        for li, line in enumerate(lines):
            y = "(h-text_h-40)" if len(lines) == 1 else (
                "(h-text_h-52)" if li == 0 else "(h-text_h-14)")
            filters.append(_drawtext(line, font, 13, "white", "0.92",
                                     "(w-text_w)/2", y, enable,
                                     text_dir=text_dir))
    return filters


def _overlay_filters(proj: dict, chunk: dict, font: str,
                     is_first: bool, is_last: bool,
                     chunk_duration: float,
                     text_dir: str | None = None) -> list[str]:
    filters = []
    if not drawtext_available():
        return filters
    q = quality_config()
    if is_first and q.get("title_overlay", True):
        bp = proj.get("blueprint") or {}
        title = (bp.get("project_title") or proj["inputs"].get("audio_name") or "").strip()
        if title:
            d = min(3.2, chunk_duration - 0.5)
            enable = f"between(t,0.4,{d:.2f})"
            alpha = (f"if(lt(t,0.7),0,if(lt(t,{d - 0.7:.2f}),0.92,"
                     f"0.92*({d:.2f}-t)/0.7))")
            filters.append(_drawtext(title, font, 22, "white", alpha,
                                     "(w-text_w)/2", "(h-text_h)/2-90", enable,
                                     text_dir=text_dir))
    if is_last and q.get("title_overlay", True):
        d0 = max(1.0, chunk_duration - 3.0)
        enable = f"between(t,{d0:.2f},{chunk_duration - 0.2:.2f})"
        alpha = f"if(lt(t,{d0 + 0.6:.2f}),0,0.9)"
        filters.append(_drawtext("Thanks for watching", font, 18, "white", alpha,
                                 "(w-text_w)/2", "(h-text_h)/2", enable,
                                 text_dir=text_dir))
    return filters


def render_chunk_draft(proj: dict, chunk: dict, out_path: str | None = None) -> dict:
    """Render the chunk video (silent) + mux with chunk audio → chunk draft mp4."""
    inputs = proj.get("inputs", {})
    width, height = int(inputs.get("width") or 1280), int(inputs.get("height") or 720)
    fps = float(inputs.get("fps") or 30)
    style = str(inputs.get("style") or "cinematic")
    palette = ((proj.get("blueprint") or {}).get("visual_language") or {}).get("palette")
    q = quality_config()
    ken_burns = bool(q.get("ken_burns", True))
    grade = bool(q.get("grade", True))
    parallel = bool(q.get("parallel_segments", True))
    continuity = bool(q.get("motion_continuity", True))
    # Phone-aware: under low free RAM force sequential segment encodes
    # so we do not thrash or exhaust MediaCodec instances.
    from ..resources import adaptive_parallel_segments
    if parallel and not adaptive_parallel_segments(True):
        parallel = False
    rdir = render_dir(proj["id"])
    # Copy each event + camera state: continuity editing must not mutate the
    # project manifest in place (re-renders would advance the move again and
    # miss the segment cache every time).
    events = [dict(ev, _kb=dict(ev.get("_kb") or {}))
              for ev in chunk["timeline"]["events"]]

    # film grammar: a cut never repeats the previous camera move
    if continuity and ken_burns:
        from .easing import advance_kb_mode
        for i in range(1, len(events)):
            prev_mode = (events[i - 1].get("_kb") or {}).get("mode")
            kb = events[i].get("_kb") or {}
            if kb.get("mode") == prev_mode:
                kb["mode"] = advance_kb_mode(prev_mode)
                events[i]["_kb"] = kb

    seg_paths = [os.path.join(rdir, f"{chunk['id']}-seg{i:03d}.mp4")
                 for i in range(len(events))]

    def _segment_cached(ev: dict, seg: str) -> bool:
        """Segment cache: unchanged source + identical filter spec ⇒ the
        previous encode is byte-identical, so skip ffmpeg entirely.
        Key = sha256(source path|mtime|size|source range|vf spec)."""
        if not quality_config().get("segment_cache", True):
            return False
        key_path = seg + ".key"
        if not (os.path.exists(seg) and os.path.exists(key_path)
                and os.path.getsize(seg) > 0):
            return False
        try:
            st = os.stat(ev["clip_file"])
            spec = _event_vf_spec(ev, width, height, fps, style, palette,
                                  ken_burns, grade)
            key = hashlib.sha256(
                f"{ev['clip_file']}|{st.st_mtime_ns}|{st.st_size}|"
                f"{ev['source_start']:.3f}|{ev['seg_duration']:.3f}|{spec}"
                  f"|{ffmpeg.video_encoder_tag()}|{ffmpeg.video_processing_tag()}"
                  f"|crf{INTER_CRF}"
                .encode()).hexdigest()
            return Path(key_path).read_text(encoding="utf-8").strip() == key
        except OSError:
            return False

    def _store_segment_key(ev: dict, seg: str) -> None:
        try:
            st = os.stat(ev["clip_file"])
            spec = _event_vf_spec(ev, width, height, fps, style, palette,
                                  ken_burns, grade)
            key = hashlib.sha256(
                f"{ev['clip_file']}|{st.st_mtime_ns}|{st.st_size}|"
                f"{ev['source_start']:.3f}|{ev['seg_duration']:.3f}|{spec}"
                  f"|{ffmpeg.video_encoder_tag()}|{ffmpeg.video_processing_tag()}"
                  f"|crf{INTER_CRF}"
                .encode()).hexdigest()
            Path(seg + ".key").write_text(key, encoding="utf-8")
        except OSError:
            pass

    def _encode_one(item):
        """Encode one segment, holding a process-wide encoder slot.

        P2-1: chunk drafts may now run concurrently, so a per-chunk worker cap
        is no longer enough - two drafts x two workers would open four
        concurrent 1080p MediaCodec instances, which is exactly the rc=245
        failure documented below. The semaphore bounds the TOTAL across every
        thread in the process. No nesting: each thread takes one slot, encodes,
        releases, so it cannot deadlock.
        """
        ev, seg = item
        if _segment_cached(ev, seg):
            return None
        with _encode_semaphore():
            render_event_segment(ev, width, height, fps, seg, style=style,
                                 palette=palette, ken_burns=ken_burns,
                                 grade=grade)
        _store_segment_key(ev, seg)
        return None

    if parallel and len(events) > 1:
        # Android permits only a handful of concurrent MediaCodec
        # instances; opening 1080p encoders 4-wide fails outright
        # with "Error while opening encoder" / "Flush failed: Try
        # again" (a real run failure, rc=245, once the hardware
        # encoder was enabled). Software x264 has no such limit.
        _cap = encoder_slots()
        workers = min(_cap, len(events))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_encode_one, zip(events, seg_paths)))
    else:
        for item in zip(events, seg_paths):
            _encode_one(item)
    silent = os.path.join(rdir, f"{chunk['id']}-video.mp4")
    audio_path = chunk["audio"]["path"]
    audio_dur = float(chunk["_audio_duration"])
    out_path = out_path or os.path.join(rdir, f"{chunk['id']}-draft.mp4")

    font = find_font() if q.get("captions", True) or q.get("title_overlay", True) else None
    vfilters: list[str] = []
    caption_dir: str | None = None
    if font:
        caption_dir = os.path.join(rdir, "captions", str(chunk["id"]))
        os.makedirs(caption_dir, exist_ok=True)
        if q.get("captions", True):
            vfilters += _caption_filters(proj, chunk, font, text_dir=caption_dir,
                                         width=width, height=height)
        chunks = proj.get("chunks") or []
        is_first = chunk.get("chapter_index") == 1 and chunk.get("index", 0) == 0
        is_last = bool(chunks) and chunks[-1].get("id") == chunk.get("id")
        vfilters += _overlay_filters(proj, chunk, font, is_first, is_last,
                                     audio_dur, text_dir=caption_dir)

    # ---- encode -------------------------------------------------------------
    # With captions the draft used to cost TWO full encodes of every frame:
    # _chain_events wrote the xfade chain to `silent`, then the mux decoded it
    # and re-encoded it with the caption filter on top. Fusing them runs the
    # xfade graph once and encodes once. Caption timing is unaffected: in both
    # designs the caption filter sees the JOINED chain timeline, because it is
    # appended after the last xfade in the same graph.
    #
    # MEASURED in the sandbox (4 segments, 320x180, synthetic, captions on):
    #   cold draft (segments encoded)  two-pass 10.14s -> fused 8.36s  = 1.21x
    #   warm draft (segment cache hit) two-pass  3.24s -> fused 3.68s  = 0.88x
    # Segment encodes are ~68% of a cold draft, so fusion cannot approach the
    # 40-55% the consult estimated for the whole pipeline - it removes one of
    # the two POST-segment encodes, and those are the minority of the work.
    # The warm case is slightly WORSE because there the two-pass path can copy
    # a cached chain and skip the xfade entirely, which fusion cannot do.
    # Fused-always still wins overall: with k repairs per chunk the two-pass
    # total is 10.14 + 3.24k and the fused total is 8.36 + 3.68k, so fusion is
    # ahead until k reaches ~4 - well above the 0-2 repairs QC actually issues.
    # ---- encode -------------------------------------------------------------
    # P2-2: bake the chunk-boundary fade into THIS draft's audio encode so the
    # merge can stream-copy instead of re-encoding the whole track.
    chunks_all = proj.get("chunks") or []
    is_first = chunk.get("chapter_index") == 1 and chunk.get("index", 0) == 0
    is_last = bool(chunks_all) and chunks_all[-1].get("id") == chunk.get("id")
    bridge = float(q.get("music_bridge_s", 0.45))
    afade = (_boundary_fade_filter(is_first, is_last, audio_dur, bridge)
             if _bridge_mode() == "draft_fade" else None)
    audio_in = len(seg_paths)          # index of the audio input (fused path)

    fused = _should_fuse(vfilters, len(seg_paths))
    graph = ""
    if fused:
        if _use_vulkan_video_filters():
            chain, label, video_dur = _vulkan_xfade_chain_spec(seg_paths, events, style)
            chain.append(f"{label}hwdownload,format=yuv420p[vjoined]")
            graph = ";".join(chain) + ";" + f"[vjoined]{','.join(vfilters)}[v]"
        else:
            chain, _label, video_dur = _xfade_chain_spec(seg_paths, events, style)
            graph = ";".join(chain) + ";" + f"[vout]{','.join(vfilters)}[v]"
        if afade:
            graph += f";[{audio_in}:a]{afade}[a]"
    try:
        if fused:
            args: list[str] = []
            if _use_vulkan_video_filters():
                args += ffmpeg.vulkan_global_args()
            for s in seg_paths:
                args += ["-i", s]
            args += ["-i", audio_path, "-filter_complex", graph,
                     "-map", "[v]",
                     "-map", "[a]" if afade else f"{audio_in}:a",
                     "-c:v", *ffmpeg.video_encode_args(width, height, fps,
                                                        crf=INTER_CRF),
                     "-c:a", "aac", "-b:a", "192k"]
            if abs(video_dur - audio_dur) > 0.35:
                # deterministic trim to the authoritative audio duration
                args += ["-t", f"{audio_dur:.3f}"]
            args.append(out_path)
            ffmpeg.run_ffmpeg(args, timeout=1800)
        else:
            video_dur = _chain_events(seg_paths, events, silent, style=style,
                                      width=width, height=height, fps=fps)
            mux_args = ["-i", silent, "-i", audio_path]
            if vfilters and afade:
                mux_args += ["-filter_complex",
                             f"[0:v]{','.join(vfilters)}[v];[1:a]{afade}[a]",
                             "-map", "[v]", "-map", "[a]",
                             "-c:v", *ffmpeg.video_encode_args(width, height, fps, crf=INTER_CRF),
                             "-c:a", "aac", "-b:a", "192k"]
            elif vfilters:
                mux_args += ["-filter_complex", f"[0:v]{','.join(vfilters)}[v]",
                             "-map", "[v]", "-map", "1:a",
                             "-c:v", *ffmpeg.video_encode_args(width, height, fps, crf=INTER_CRF),
                             "-c:a", "aac", "-b:a", "192k"]
            elif afade:
                mux_args += ["-c:v", "copy", "-af", afade,
                             "-c:a", "aac", "-b:a", "192k"]
            else:
                mux_args += ["-c:v", "copy", "-c:a", "aac", "-b:a", "192k"]
            if abs(video_dur - audio_dur) > 0.35:
                # deterministic trim to the authoritative audio duration
                mux_args += ["-t", f"{audio_dur:.3f}"]
            mux_args.append(out_path)
            ffmpeg.run_ffmpeg(mux_args, timeout=1800)
    finally:
        # caption/title text files are consumed by the mux — always clean up
        import shutil
        if caption_dir:
            shutil.rmtree(caption_dir, ignore_errors=True)
    info = ffmpeg.probe(out_path)
    # segments stay on disk: they are the segment-cache entries (QC
    # repairs / re-muxes reuse unchanged encodes), and the work dir is
    # wiped wholesale by the project cleanup stage after delivery
    return {"path": out_path, "duration": info["duration"],
            "video_duration": round(video_dur, 3), "audio_duration": audio_dur,
            "width": width, "height": height, "fps": fps,
            "overlays": len(vfilters), "fused": fused,
            # P2-2: this draft already carries its boundary fades, so
            # merge_chunks can stream-copy the audio instead of re-encoding.
            "audio_bridged": bool(afade), "bridge_s": bridge if afade else 0.0}


def rebuild_chunk_video(proj: dict, chunk: dict) -> dict:
    """Re-render only the video of one chunk and re-mux with existing audio."""
    return render_chunk_draft(proj, chunk)


def drafts_are_stale(proj: dict, merged_path: str) -> bool:
    """True only when a chunk draft changed since `merged_path` was written.

    The QC stages re-merge unconditionally after any repair, which on the phone
    means rewriting the whole video even when the repair only touched metadata
    or a chunk whose draft was untouched. Comparing mtimes turns those no-op
    re-merges into a skip.

    Conservative by design: any doubt (missing merged file, missing draft,
    unreadable stat, a changed draft list) returns True so we re-merge.
    """
    try:
        merged = os.stat(ffmpeg._safe_path(merged_path))
    except OSError:
        return True
    files = [c.get("draft", {}).get("path", "") for c in (proj.get("chunks") or [])
             if c.get("draft", {}).get("path", "")]
    if not files:
        return True
    # The merged file must be built from exactly this set of drafts.
    prev = [str(f) for f in (proj.get("merged", {}).get("files") or [])]
    if prev and prev != files:
        return True
    for f in files:
        try:
            st = os.stat(ffmpeg._safe_path(f))
        except OSError:
            return True
        if st.st_mtime_ns > merged.st_mtime_ns:
            return True
    return False


def merge_chunks(proj: dict, out_path: str) -> dict:
    """Merge chunk drafts: video is concatenated (stream copy); AUDIO gets
    crossfade bridges at every chunk boundary — the music beds flow into
    each other instead of clicking (acoustics: overlapping fades sum to
    near-constant power with equal-power triangular fades)."""
    from .. import config as app_config
    bridge = float(app_config.load().get("quality", {}).get("music_bridge_s", 0.45))
    drafts = [c["draft"]["path"] for c in proj["chunks"] if c.get("draft")]
    if not drafts:
        raise RuntimeError("no chunk drafts to merge")
    rdir = os.path.dirname(out_path)
    video_only = os.path.join(rdir, "merged-video.mp4")
    try:
        inp = proj.get("inputs") or {}
        merge_w = int(inp.get("width") or 0)
        merge_h = int(inp.get("height") or 0)
        merge_fps = float(inp.get("fps") or 30)
    except (TypeError, ValueError):
        merge_w = merge_h = 0
        merge_fps = 30.0

    # ---- P2-2 fast path: pure stream copy -----------------------------------
    # Every draft already carries its own equal-power boundary fades (see
    # _boundary_fade_filter), so there is nothing to compute at merge time: the
    # acrossfade chain over every draft's audio - a full decode plus AAC
    # re-encode of the whole narration and music track - is gone. Measured on a
    # phone-shaped 4-minute merge this step was 12.21s of a 12.70s merge.
    all_bridged = len(drafts) > 1 and all(
        bool((c.get("draft") or {}).get("audio_bridged"))
        for c in proj["chunks"] if c.get("draft"))
    if all_bridged:
        ffmpeg.concat_video(drafts, out_path, copy=True)
        v_dur = _stream_duration(out_path, "v")
        a_dur = _stream_duration(out_path, "a")
        deficit = (a_dur - v_dur) if (v_dur and a_dur) else 0.0
        if deficit > 0.25:
            # Same guarantee as the crossfade path: never let narration play
            # over nothing. Rare enough to be worth the re-encode.
            logger.warning("merge: video stream %.2fs shorter than audio "
                           "(%.2fs); cloning the last frame", deficit, v_dur)
            padded = out_path + ".pad.mp4"
            ffmpeg.run_ffmpeg([
                "-i", out_path, "-filter_complex",
                f"[0:v]tpad=stop_mode=clone:stop_duration={deficit:.3f}[v]",
                "-map", "[v]", "-map", "0:a",
                "-c:v", *ffmpeg.video_encode_args(merge_w, merge_h,
                                                     merge_fps, crf="19"),
                "-c:a", "copy",
                "-t", f"{a_dur:.3f}", padded], timeout=1800)
            os.replace(padded, out_path)
            v_dur = _stream_duration(out_path, "v")
        bus.emit("merge_stream_check", {
            "video_s": round(v_dur, 3), "audio_s": round(a_dur, 3),
            "deficit_s": round(deficit, 3), "frame_held": deficit > 0.25,
            "bridge_mode": "draft_fade"})
        info = ffmpeg.probe(out_path)
        return {"path": out_path, "duration": info["duration"],
                "video_duration": round(v_dur, 3),
                "audio_duration": round(a_dur, 3),
                "audio_bridged": True, "bridge_mode": "draft_fade",
                "files": drafts}

    if len(drafts) == 1 or bridge <= 0.05:
        ffmpeg.concat_video(drafts, out_path, copy=True)
        # This path used to return the container duration and skip the stream
        # check below, so a single-chunk project could ship a 16.5s video
        # inside a 51.6s container with nothing noticing.
        v_dur = _stream_duration(out_path, "video")
        a_dur = _stream_duration(out_path, "audio")
        deficit = (a_dur - v_dur) if (v_dur and a_dur) else 0.0
        if deficit > 0.25:
            logger.warning("merge: single-draft video is %.2fs shorter than its "
                           "audio (%.2fs vs %.2fs); holding the last frame",
                           deficit, v_dur, a_dur)
            padded = out_path + ".pad.mp4"
            ffmpeg.run_ffmpeg([
                "-i", out_path,
                "-filter_complex",
                f"[0:v]tpad=stop_mode=clone:stop_duration={deficit:.3f}[v]",
                "-map", "[v]", "-map", "0:a",
                "-c:v", *ffmpeg.video_encode_args(merge_w, merge_h,
                                                     merge_fps, crf="19"),
                "-c:a", "copy", padded], timeout=1800)
            os.replace(padded, out_path)
            v_dur = _stream_duration(out_path, "video")
        bus.emit("merge_stream_check", {
            "video_s": round(v_dur, 3), "audio_s": round(a_dur, 3),
            "deficit_s": round(deficit, 3), "frame_held": deficit > 0.25,
            "single_draft": True})
        info = ffmpeg.probe(out_path)
        return {"path": out_path, "duration": info["duration"],
                "video_duration": round(v_dur, 3),
                "audio_duration": round(a_dur, 3),
                "audio_bridged": False, "files": drafts}

    # video: concat (copy) — uniform codec by construction
    ffmpeg.concat_video(drafts, video_only, copy=True)

    # audio: equal-power triangular crossfade chain
    audio_only = os.path.join(rdir, "merged-audio.m4a")
    inputs: list[str] = []
    for d in drafts:
        inputs += ["-i", d]
    chain: list[str] = []
    prev = "[0:a]"
    for i in range(1, len(drafts)):
        label = f"[a{i}]" if i < len(drafts) - 1 else "[aout]"
        chain.append(f"{prev}[{i}:a]acrossfade=d={bridge:.3f}:c1=tri:c2=tri{label}")
        prev = label
    ffmpeg.run_ffmpeg([
        *inputs,
        "-filter_complex", ";".join(chain),
        "-map", "[aout]", "-c:a", "aac", "-b:a", "192k",
        audio_only,
    ], timeout=1800)
    audio_info = ffmpeg.probe(audio_only)

    # mux: video + bridged audio. Trimming to the audio length alone is not
    # enough: if the video stream is shorter the container still reports the
    # audio length and the tail plays over a frozen frame. Measure both and
    # hold the last frame across any deficit so the narration is never cut.
    a_dur = float(audio_info["duration"])
    v_dur = _stream_duration(video_only, "v")
    deficit = a_dur - v_dur if (v_dur and a_dur) else 0.0
    if deficit > 0.25:
        logger.warning("merge: video stream is %.2fs shorter than the audio "
                       "(%.2fs vs %.2fs); cloning the last frame",
                       deficit, v_dur, a_dur)
        mux = ["-i", video_only, "-i", audio_only,
               "-filter_complex",
               f"[0:v]tpad=stop_mode=clone:stop_duration={deficit:.3f}[v]",
               "-map", "[v]", "-map", "1:a",
               "-c:a", "aac", "-b:a", "192k",
               "-t", f"{a_dur:.3f}",
               out_path]
    else:
        mux = ["-i", video_only, "-i", audio_only,
               "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
               "-t", f"{a_dur:.3f}",
               out_path]
    ffmpeg.run_ffmpeg(mux, timeout=1800)
    bus.emit("merge_stream_check", {
        "video_s": round(v_dur, 3), "audio_s": round(a_dur, 3),
        "deficit_s": round(deficit, 3), "frame_held": deficit > 0.25})
    info = ffmpeg.probe(out_path)
    try:
        os.unlink(video_only)
        os.unlink(audio_only)
    except OSError:
        pass
    return {"path": out_path, "duration": info["duration"],
            "video_duration": round(v_dur, 3), "audio_duration": round(a_dur, 3),
            "audio_bridged": True, "files": drafts}


def _stream_duration(path: str, kind: str = "video") -> float:
    """Duration of ONE stream, with no container fallback.

    `ffmpeg.probe` returns `format.duration` - the container length, which
    follows the longest stream - and its per-stream `duration` silently
    falls back to that same container value when ffprobe omits it. Either
    hides a video that ended early, which is how a 106.9s video shipped
    inside a 124.1s container unnoticed. Read the stream field directly and
    return 0.0 when it is genuinely absent.
    """
    cmd = [ffmpeg.FFPROBE, "-v", "error", "-select_streams", kind[0],
           "-show_entries", "stream=duration",
           "-of", "default=nw=1:nk=1", ffmpeg._safe_path(path)]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except Exception as exc:            # noqa: BLE001 - probing is best-effort
        logger.warning("could not read %s stream duration of %s: %s",
                       kind, path, exc)
        return 0.0
    for ln in (res.stdout or "").splitlines():
        ln = ln.strip()
        if ln and ln != "N/A":
            try:
                return float(ln)
            except ValueError:
                return 0.0
    return 0.0


# Streaming loudness target. YouTube, Spotify and the broadcast EBU R128
# reference all sit at -14 LUFS with a -1.5 dBTP ceiling. Without this the
# finished video measured -20.1 LUFS, about 6 dB under everything else a
# viewer watches, so it reads as quiet no matter how good the mix is.
TARGET_LUFS = -14.0
# -2.5, not -1.5. loudnorm targets the true peak on PCM, but AAC encoding
# overshoots it by a content-dependent amount - measured up to 1.4 dB, which
# turned a -1.5 target into a -0.1 dBFS final that clips on transcoding.
# 2.5 dB of headroom keeps the encoded file under -1.0 dBTP.
TARGET_TRUE_PEAK = -2.5
TARGET_LRA = 11.0

_LOUDNESS_CACHE: dict[tuple, dict] = {}
_LOUDNESS_CACHE_LOCK = threading.Lock()
_LOUDNESS_CACHE_MAX = 32


def _loudness_cache_key(path: str) -> tuple | None:
    try:
        st = os.stat(ffmpeg._safe_path(path))
    except OSError:
        return None
    return (os.path.abspath(ffmpeg._safe_path(path)), st.st_mtime_ns,
            st.st_size, TARGET_LUFS, TARGET_TRUE_PEAK, TARGET_LRA)


def loudnorm_filter(path: str) -> str | None:
    """Two-pass EBU R128 normalisation filter string, or None if unmeasurable.

    Pass 1 measures; pass 2 applies the measured values with linear=true so
    the correction is a single fixed gain rather than a dynamic one. A
    single-pass loudnorm re-measures while it adjusts and audibly pumps on
    narration with pauses.
    """
    m = measure_loudness(path)
    if not m or m.get("integrated") is None:
        return None
    parts = [f"loudnorm=I={TARGET_LUFS}:TP={TARGET_TRUE_PEAK}:LRA={TARGET_LRA}",
             f"measured_I={m['integrated']:.2f}"]
    if m.get("range") is not None:
        parts.append(f"measured_LRA={m['range']:.2f}")
    if m.get("peak") is not None:
        parts.append(f"measured_TP={m['peak']:.2f}")
    parts.append("linear=true")
    chain = ":".join(parts)
    # linear=true applies one fixed gain, so on high-crest material it can
    # reach the loudness target and miss the ceiling. A limiter behind it
    # guarantees the peak; measured -1.7 -> -2.3 dBFS at no loudness cost.
    _lim = 10 ** (TARGET_TRUE_PEAK / 20.0)
    return f"{chain},alimiter=limit={_lim:.4f}:level=false"


def _chapter_metadata_file(chapters: list[dict] | None, out_path: str) -> str | None:
    """Create an FFMETADATA input only for the final packaging pass."""
    from .. import config as app_config
    if not app_config.load().get("quality", {}).get("chapters_metadata", True):
        return None
    valid = [c for c in (chapters or []) if c.get("title")]
    if not valid:
        return None
    meta = out_path + ".chapters.meta"
    lines = [";FFMETADATA1"]
    for c in valid:
        lines += [
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={int(float(c.get('start_s', 0)) * 1000)}",
            f"END={int(float(c.get('end_s', 0)) * 1000)}",
            f"title={c.get('title', '')}",
        ]
    Path(meta).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return meta


def _final_video_filter_spec(width: int, height: int, fps: float) -> str:
    """Use Vulkan/libplacebo for the final geometry pass when available."""
    if _use_vulkan_video_filters():
        return ("hwupload=derive_device=vulkan,"
                f"libplacebo=w={width}:h={height}:"
                "force_original_aspect_ratio=increase:reset_sar=true,"
                "hwdownload,format=yuv420p,fps=" + str(fps))
    return (f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},fps={fps},format=yuv420p")


def final_render(merged_path: str, out_path: str, width: int, height: int,
                 fps: float, skip_if_match: bool = True,
                 chapters: list[dict] | None = None) -> dict:
    """Create the final delivery file in one authoritative packaging pass."""
    chapter_meta = _chapter_metadata_file(chapters, out_path)
    chapter_inputs = (
        ["-f", "ffmetadata", "-i", chapter_meta, "-map_chapters", "1"]
        if chapter_meta else []
    )
    try:
        try:
            info = ffmpeg.probe(merged_path)
            v = info.get("video") or {}
            target_codec = ffmpeg.expected_video_codec()
            if (skip_if_match and v.get("codec") == target_codec
                    and v.get("width") == width and v.get("height") == height
                    and v.get("fps") and abs(v["fps"] - fps) < 0.5):
                af = loudnorm_filter(merged_path)
                if af is None:
                    args = [*ffmpeg.video_decoder_args(merged_path),
                            *ffmpeg.audio_decoder_args(merged_path),
                            "-i", merged_path, *chapter_inputs,
                            "-c", "copy", "-movflags", "+faststart", out_path]
                else:
                    final_af = f"aformat=sample_rates=44100:channel_layouts=stereo,{af}"
                    args = [*ffmpeg.video_decoder_args(merged_path),
                            *ffmpeg.audio_decoder_args(merged_path),
                            "-i", merged_path, *chapter_inputs,
                            "-c:v", "copy", "-af", final_af,
                            "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
                            "-movflags", "+faststart", out_path]
                ffmpeg.run_ffmpeg(args, timeout=1800)
                result = ffmpeg.probe(out_path)
                result["chapters_embedded"] = bool(chapter_meta)
                return result
        except RuntimeError:
            pass

        af = loudnorm_filter(merged_path)
        if af:
            logger.info("final loudness pass: %s", af)
        else:
            logger.warning(
                "could not measure loudness of %s; skipping normalisation",
                merged_path,
            )

        args = [
            *(ffmpeg.vulkan_global_args() if _use_vulkan_video_filters() else []),
            *ffmpeg.video_decoder_args(merged_path),
            *ffmpeg.audio_decoder_args(merged_path),
            "-i", merged_path, *chapter_inputs,
            "-vf", _final_video_filter_spec(width, height, fps),
            "-c:v", *ffmpeg.video_encode_args(width, height, fps, crf="21"),
        ]
        final_af = f"aformat=sample_rates=44100:channel_layouts=stereo,{af}" if af else "aformat=sample_rates=44100:channel_layouts=stereo"
        args += ["-af", final_af,
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
            "-movflags", "+faststart", out_path,
        ]
        ffmpeg.run_ffmpeg(args, timeout=3600)
        result = ffmpeg.probe(out_path)
        result["chapters_embedded"] = bool(chapter_meta)
        return result
    finally:
        if chapter_meta:
            try:
                Path(chapter_meta).unlink()
            except OSError:
                pass


def extract_poster(video_path: str, out_jpg: str) -> str | None:
    """One representative frame as a poster/thumbnail (10% in)."""
    info = ffmpeg.probe(video_path)
    t = max(0.5, float(info["duration"] or 0) * 0.10)
    ffmpeg.run_ffmpeg([*ffmpeg.video_decoder_args(video_path),
                       "-ss", f"{t:.2f}", "-i", video_path,
                       "-frames:v", "1", "-q:v", "3", out_jpg], timeout=600)
    return out_jpg if os.path.exists(out_jpg) else None


def verify_output(path: str, expect: dict) -> dict:
    """Post-render verification (spec §29): container, streams, duration,
    resolution, fps, decode integrity."""
    info = ffmpeg.validate_media(path, {
        "video": {"width": expect["width"], "height": expect["height"],
                  "fps": expect["fps"]},
        "audio": True,
        "min_duration": max(0, expect["duration"] - 5),
    })
    checks = {
        "exists": True,
        "size_bytes": info["size_bytes"],
        "container": info["format_name"],
        "video_codec": (info.get("video") or {}).get("codec"),
        "audio_codec": (info.get("audio") or {}).get("codec"),
        "duration": info["duration"],
        "resolution": f"{int((info.get('video') or {}).get('width') or 0)}x{int((info.get('video') or {}).get('height') or 0)}",
        "fps": (info.get("video") or {}).get("fps"),
        "decode_ok": ffmpeg.decode_test(path),
    }
    if not checks["decode_ok"]:
        raise RuntimeError("final output failed decode test")
    return checks


def measure_loudness(path: str) -> dict | None:
    """EBU R128 integrated loudness measurement with identity-based caching."""
    key = _loudness_cache_key(path)
    if key is not None:
        with _LOUDNESS_CACHE_LOCK:
            hit = _LOUDNESS_CACHE.get(key)
            if hit is not None:
                return dict(hit)
    try:
        # loglevel="info" is REQUIRED here: ebur128 writes its integrated /
        # LRA / peak summary at info level. run_ffmpeg defaults to "error",
        # which suppresses the summary entirely.
        res = ffmpeg.run_ffmpeg([
            *ffmpeg.audio_decoder_args(path),
            "-i", path, "-map", "0:a:0",
            "-af", "ebur128=peak=true", "-f", "null", "-",
        ], timeout=900, loglevel="info")
    except RuntimeError:
        return None
    import re
    stderr = res.stderr or ""
    # Parse the SUMMARY block only. ebur128 also prints per-frame progress
    # lines of the form "... M: -70.0 S:-120.0 I: -70.0 LUFS ...", and a bare
    # /I:\s*(-?[\d.]+)\s*LUFS/ matches the FIRST of those - a startup frame
    # near silence - instead of the integrated value. Measured: -70.0 LUFS for
    # a 1 kHz tone at volume 0.3, which should be about -20.
    summary = stderr.rsplit("Summary:", 1)[-1]
    m_i = re.search(r"I:\s*(-?[\d.]+)\s*LUFS", summary)
    m_r = re.search(r"LRA:\s*([\d.]+)\s*LU", summary)
    m_p = re.search(r"Peak:\s*(-?[\d.]+)\s*dBFS", summary)
    if not m_i:
        return None
    result = {"integrated": float(m_i.group(1)),
              "range": float(m_r.group(1)) if m_r else None,
              "peak": float(m_p.group(1)) if m_p else None}
    if key is not None:
        with _LOUDNESS_CACHE_LOCK:
            _LOUDNESS_CACHE[key] = dict(result)
            while len(_LOUDNESS_CACHE) > _LOUDNESS_CACHE_MAX:
                _LOUDNESS_CACHE.pop(next(iter(_LOUDNESS_CACHE)))
    return result
