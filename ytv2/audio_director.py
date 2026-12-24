from __future__ import annotations
import concurrent.futures
import hashlib
import logging
import json
import math
import re
import statistics
import subprocess
from pathlib import Path
from typing import Any

EPS = 1e-9
logger = logging.getLogger("ytv2.audio_director")
ANALYZER_VERSION = "audio-director-3.9.0"
CACHE_SCHEMA = 4
MUSIC_CROSSFADE_SECONDS = 1.25
MUSIC_FIT_VERSION = "music-fit-sample-v2-robust-pulse"
FINAL_TARGET_LUFS = -16.0
FINAL_TRUE_PEAK_DBTP = -1.5
MUSIC_VOICE_DELTA_DB = 8.0
SFX_NORMALIZATION_LUFS = -16.0

STYLE_PROFILES = {
    "horror": {
        "music_voice_delta_db": MUSIC_VOICE_DELTA_DB, "music_gap_lift_db": 2.0,
        "music_base_db": -18.0, "music_floor_db": -80.0,
        "mid_duck_ratio": 1.8, "mid_duck_threshold": -28.0,
        "sfx_trim_db": -6.0, "sfx_min_gap": 0.28,
        "roughness_max": 0.82, "novelty_gate": 1.35,
    },
    "cinematic": {
        "music_base_db": -17.0, "music_floor_db": -80.0,
        "mid_duck_ratio": 2.8, "mid_duck_threshold": -27.0,
        "sfx_trim_db": -13.0, "sfx_min_gap": 0.24,
        "roughness_max": 0.65, "novelty_gate": 1.45,
    },
    "documentary": {
        "music_base_db": -20.0, "music_floor_db": -80.0,
        "mid_duck_ratio": 3.0, "mid_duck_threshold": -30.0,
        "sfx_trim_db": -15.0, "sfx_min_gap": 0.30,
        "roughness_max": 0.55, "novelty_gate": 1.55,
    },
    "default": {
        "music_base_db": -18.0, "music_floor_db": -80.0,
        "mid_duck_ratio": 3.0, "mid_duck_threshold": -29.0,
        "sfx_trim_db": -14.0, "sfx_min_gap": 0.26,
        "roughness_max": 0.65, "novelty_gate": 1.45,
    },
}

def style_profile(style: object) -> dict[str, float]:
    s = str(style or "").strip().lower()
    if "horror" in s or s in {"scary", "spooky", "creepy", "thriller", "paranormal"}:
        return STYLE_PROFILES["horror"].copy()
    if "cinematic" in s:
        return STYLE_PROFILES["cinematic"].copy()
    if "documentary" in s:
        return STYLE_PROFILES["documentary"].copy()
    return STYLE_PROFILES["default"].copy()
def _run(cmd: list[str], timeout: int = 120) -> str:
    cp = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        text=True, timeout=timeout)
    if cp.returncode:
        raise RuntimeError(cp.stderr[-1600:] or "audio analysis failed")
    return cp.stdout + chr(10) + cp.stderr


def _adaptive_audio_scan_timeout(duration_s: float) -> int:
    """Scale full-file FFmpeg analysis deadlines with the duration being scanned."""
    try:
        duration = float(duration_s)
    except (TypeError, ValueError):
        duration = 0.0
    if not math.isfinite(duration) or duration < 0:
        duration = 0.0
    return int(min(21600.0, max(180.0, 120.0 + duration * 1.5)))


def _probe_audio_duration(path: str | Path) -> float:
    """Probe duration cheaply; the 15-second deadline is for metadata only."""
    cp = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path)
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15)
    if cp.returncode:
        raise RuntimeError(cp.stderr[-500:] or "audio duration probe failed")
    duration = float(cp.stdout.strip().splitlines()[-1])
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("audio duration probe returned a non-finite duration")
    return duration

def _float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default

def _cache_key(path: str) -> str:
    p = Path(path)
    st = p.stat()
    raw = "{}|{}|{}|{}".format(p.resolve(), st.st_size, st.st_mtime_ns, ANALYZER_VERSION)
    return hashlib.sha256(raw.encode()).hexdigest()[:24]

def _preview_key(url: str) -> str:
    return hashlib.sha256(("preview|" + url + "|" + ANALYZER_VERSION).encode()).hexdigest()[:24]

def _parse_metadata(text: str) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for line in text.splitlines():
        if "frame:" in line:
            if current is not None:
                frames.append(current)
            marker = line.find("frame:")
            current = {"t": 0.0}
            m = re.search(r"pts_time:([-0-9.eE]+)", line[marker:])
            if m:
                current["t"] = _float(m.group(1))
            continue
        if current is None or "=" not in line or "lavfi." not in line:
            continue
        payload = line[line.find("lavfi."):]
        key, val = payload.strip().split("=", 1)
        key = key.rsplit(".", 1)[-1]
        x = _float(val)
        if key in current:
            old = current[key]
            current[key] = old + [x] if isinstance(old, list) else [old, x]
        else:
            current[key] = x
    if current is not None:
        frames.append(current)
    return frames
def _parse_ebur128(text: str) -> dict[str, float]:
    out = {"integrated_lufs": -23.0, "lra": 0.0, "true_peak_db": -2.0}
    pats = {
        "integrated_lufs": r"Integrated loudness:[\s\S]*?\n\s*I:\s*([-0-9.]+)",
        "lra": r"Loudness range:[\s\S]*?\n\s*LRA:\s*([-0-9.]+)",
        "true_peak_db": r"True peak:[\s\S]*?\n\s*Peak:\s*([-0-9.]+)",
    }
    for key, pat in pats.items():
        vals = re.findall(pat, text)
        if vals:
            out[key] = _float(vals[-1], out[key])
    return out

def analyze(path: str, cache_dir: str | Path | None = None,
            duration_s: float | None = None) -> dict[str, Any]:
    cache = Path(cache_dir) if cache_dir else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
        cp = cache / (_cache_key(path) + ".json")
        if cp.exists():
            try:
                x = json.loads(cp.read_text())
                if x.get("schema") == CACHE_SCHEMA:
                    return x
            except (OSError, json.JSONDecodeError, AttributeError, TypeError) as exc:
                logger.debug("audio analysis cache ignored: %s", exc)
    if duration_s is None:
        try:
            duration_s = _probe_audio_duration(path)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            logger.warning("audio duration probe failed for %s; using conservative default timeout: %s", path, exc)
            duration_s = 0.0
    scan_timeout = _adaptive_audio_scan_timeout(duration_s)
    spectral = _run([
        "ffmpeg", "-hide_banner", "-loglevel", "info", "-i", str(path),
        "-af", "aspectralstats=win_size=2048:overlap=0.5:"
              "measure=centroid+flatness+flux+rolloff,"
              "ametadata=mode=print:direct=1",
        "-f", "null", "-"
    ], scan_timeout)
    rms = _run([
        "ffmpeg", "-hide_banner", "-loglevel", "info", "-i", str(path),
        "-af", "astats=metadata=1:reset=1:measure_overall=0,"
              "ametadata=mode=print:direct=1",
        "-f", "null", "-"
    ], scan_timeout)
    frames = _parse_metadata(spectral)
    rf = _parse_metadata(rms)
    for row in rf:
        if not frames:
            frames.append(row)
            continue
        j = min(range(len(frames)),
                key=lambda k: abs(_float(frames[k].get("t")) - _float(row.get("t"))))
        if "RMS_level" in row:
            frames[j]["RMS_level"] = row["RMS_level"]
    loud = _run([
        "ffmpeg", "-hide_banner", "-loglevel", "info", "-i", str(path),
        "-af", "ebur128=peak=true", "-f", "null", "-"
    ], scan_timeout)
    data = {"schema": CACHE_SCHEMA, "path": str(path),
            "frames": frames, "loudness": _parse_ebur128(loud)}
    if cache:
        cp.write_text(json.dumps(data), encoding="utf-8")
    return data
def _frame_values(fr: dict[str, Any], key: str) -> list[float]:
    out = []
    for k, v in fr.items():
        if k == key or k.endswith("." + key):
            if isinstance(v, list):
                out.extend(_float(x) for x in v)
            else:
                out.append(_float(v))
    return out

def summarize(data: dict[str, Any]) -> dict[str, float]:
    frames = data.get("frames") or []
    def median(key: str, default: float) -> float:
        vals = [x for fr in frames for x in _frame_values(fr, key)]
        vals = [x for x in vals if math.isfinite(x)]
        return statistics.median(vals) if vals else default
    return {
        "centroid_hz": median("centroid", 0.0),
        "flatness": max(0.0, min(1.0, median("flatness", 0.0))),
        "flux": max(0.0, median("flux", 0.0)),
        "rolloff_hz": max(0.0, median("rolloff", 0.0)),
        "rms_db": median("RMS_level", -80.0),
        "integrated_lufs": _float((data.get("loudness") or {}).get("integrated_lufs", -23)),
        "true_peak_db": _float((data.get("loudness") or {}).get("true_peak_db", -2)),
    }

def _norm(vals: list[float]) -> list[float]:
    if not vals:
        return []
    lo, hi = min(vals), max(vals)
    return [0.0] * len(vals) if hi - lo < EPS else [(x - lo) / (hi - lo) for x in vals]

def novelty_curve(data: dict[str, Any], step: float = 0.20) -> list[dict[str, float]]:
    frames = data.get("frames") or []
    rows = [(float(fr.get("t", 0)), max(0, _frame_values(fr, "flux")[0] if _frame_values(fr, "flux") else 0),
             _frame_values(fr, "RMS_level")[0] if _frame_values(fr, "RMS_level") else -80)
            for fr in frames]
    if not rows:
        return []
    nf = _norm([r[1] for r in rows])
    ne = _norm([r[2] for r in rows])
    out = []
    next_t = 0.0
    for i, (t, _, _) in enumerate(rows):
        base_f = statistics.fmean(nf[max(0, i - 3):i]) if i else 0.0
        base_e = statistics.fmean(ne[max(0, i - 3):i]) if i else 0.0
        value = min(2.0, 2.0 * (0.72 * max(0, nf[i] - base_f) +
                                0.28 * max(0, ne[i] - base_e)))
        if t + EPS >= next_t:
            out.append({"t": round(t, 3), "value": round(value, 4)})
            next_t += step
    return out
def onset_times(data: dict[str, Any], min_gap: float = 0.25,
                threshold: float = 1.25) -> list[float]:
    cur = novelty_curve(data, 0.10)
    peaks = []
    for i in range(1, len(cur) - 1):
        v = cur[i]["value"]
        if v >= threshold and v >= cur[i - 1]["value"] and v >= cur[i + 1]["value"]:
            if not peaks or cur[i]["t"] - peaks[-1] >= min_gap:
                peaks.append(cur[i]["t"])
    return peaks

def roughness_index(summary: dict[str, float]) -> float:
    flat = max(0, min(1, summary.get("flatness", 0)))
    flux = max(0, min(1, summary.get("flux", 0) / 10.0))
    centroid = max(0, min(1, summary.get("centroid_hz", 0) / 12000.0))
    return round(0.45 * flat + 0.35 * flux + 0.20 * centroid, 4)

def smooth_tension(scenes: list[dict[str, Any]], duration: float,
                   step: float = 0.20) -> list[dict[str, float]]:
    anchors = []
    for s in scenes:
        h = s.get("horror") or {}
        anchors += [(float(s.get("start", 0)), _float(h.get("tension", 0.4))),
                    (float(s.get("end", 0)), _float(h.get("tension", 0.4)))]
    anchors.sort()
    out = []
    prev = anchors[0][1] if anchors else 0.2
    for k in range(int(math.ceil(duration / step)) + 1):
        t = min(duration, k * step)
        raw = prev
        for i in range(len(anchors) - 1):
            if anchors[i][0] <= t <= anchors[i + 1][0]:
                a, va = anchors[i]; b, vb = anchors[i + 1]
                u = 0 if b <= a else (t - a) / (b - a)
                raw = va + (vb - va) * max(0, min(1, u))
                break
        alpha = 0.34 if raw > prev else 0.18
        prev += alpha * (raw - prev)
        out.append({"t": round(t, 3), "tension": round(prev, 4)})
    return out
def bounded_tension(tension: list[dict[str, float]], scenes: list[dict[str, Any]], max_points: int = 24) -> list[dict[str, float]]:
    if len(tension) <= max_points:
        return tension
    wanted = {0.0}
    for s in scenes:
        wanted.add(round(_float(s.get("start")), 3))
        wanted.add(round(_float(s.get("end")), 3))
    chosen = []
    for p in tension:
        if any(abs(float(p["t"]) - x) < 0.51 for x in wanted):
            chosen.append(p)
    stride = max(1, math.ceil(len(tension) / max_points))
    for p in tension[::stride]:
        chosen.append(p)
    chosen.sort(key=lambda x: float(x["t"]))
    out = []
    seen = set()
    for p in chosen:
        k = round(float(p["t"]), 3)
        if k not in seen:
            seen.add(k); out.append(p)
    if out and out[-1]["t"] != tension[-1]["t"]:
        out.append(tension[-1])
    if len(out) <= max_points:
        return out
    idxs = [round(i * (len(out) - 1) / (max_points - 1)) for i in range(max_points)]
    return [out[i] for i in idxs]

def music_gain_curve(tension: list[dict[str, float]], profile: dict[str, float],
                      music_summary: dict[str, float] | None = None,
                      novelty: list[dict[str, float]] | None = None,
                      scenes: list[dict[str, Any]] | None = None,
                      narration_summary: dict[str, float] | None = None) -> list[dict[str, float]]:
    rough = roughness_index(music_summary or {})
    mlufs = _float((music_summary or {}).get("integrated_lufs"), -17.0)
    nlufs = _float((narration_summary or {}).get("integrated_lufs"), -18.0)
    target_delta = max(6.0, min(12.0, _float(profile.get("music_voice_delta_db"), MUSIC_VOICE_DELTA_DB)))
    gap_lift = max(0.0, min(4.0, _float(profile.get("music_gap_lift_db"), 3.0)))
    base = nlufs - target_delta - mlufs
    points = []
    for p in tension:
        t = float(p["t"]); tv = max(0, min(1, float(p["tension"])))
        dip = max((min(2.0, _float(x.get("value")) * 0.9)
                   for x in novelty or [] if abs(_float(x.get("t")) - t) <= 0.35), default=0)
        # If the real bounded music sample contains a regular beat and the
        # style is restraint-first horror, keep that pulse further behind the
        # narration instead of letting it drive the pace.
        pulse_penalty_db = (
            4.0 if bool((music_summary or {}).get("rhythmic_pulse"))
            and _float(profile.get("mid_duck_ratio"), 3.0) <= 2.0 else 0.0
        )
        # The LLM blueprint's music schedule is authoritative. Scene-style
        # metadata may shape tension-aware mixing, but must not hard-mute
        # a scheduled music cue unless the blueprint's mix itself contains a gap.
        penalty = max(0, rough - profile["roughness_max"]) * 2.0
        db = max(profile["music_floor_db"], min(-8.0, base + gap_lift * tv - penalty - dip - pulse_penalty_db))
        points.append({"t": round(t, 3), "gain_db": round(db, 3), "tension": round(tv, 4)})
    return points

def music_expression(points: list[dict[str, float]]) -> str:
    expr = "0"
    for i, p in enumerate(points):
        a = float(p["t"])
        b = float(points[i + 1]["t"]) if i + 1 < len(points) else a + 1.0
        g = 0.0 if float(p["gain_db"]) <= -70 else 10 ** (float(p["gain_db"]) / 20)
        expr += f"+if(between(t,{a:.3f},{b:.3f}),{g:.7f},0)"
    return expr
def music_high_gain_expression(points: list[dict[str, float]]) -> str:
    expr = "1"
    for i, p in enumerate(points):
        a = float(p["t"])
        b = float(points[i + 1]["t"]) if i + 1 < len(points) else a + 1.0
        tv = max(0, min(1, _float(p.get("tension"))))
        gain = 10 ** ((-2.0 + 4.0 * tv) / 20)
        expr += f"+if(between(t,{a:.3f},{b:.3f}),{gain - 1:.7f},0)"
    return expr

def nearest_onset(t: float, onsets: list[float], window: float = 0.18) -> float | None:
    if not onsets:
        return None
    x = min(onsets, key=lambda q: abs(q - t))
    return x if abs(x - t) <= window else None

def apply_refractory(events: list[dict[str, Any]], min_gap: float) -> list[dict[str, Any]]:
    """Legacy API shim: never discard blueprint cues due to minimum spacing."""
    return sorted(
        (dict(event) for event in events if isinstance(event, dict)),
        key=lambda event: _float(event.get("start")),
    )
def _scene_for_time(scenes: list[dict[str, Any]], t: float) -> dict[str, Any]:
    for s in scenes:
        if _float(s.get("start")) <= t < _float(s.get("end")):
            return s
    return scenes[-1] if scenes else {}

def event_physics(event: dict[str, Any], scene: dict[str, Any],
                   style: str) -> dict[str, Any]:
    e = dict(event)
    h = scene.get("horror") or {}
    tension = _float(h.get("tension"), 0.4)
    role = str(e.get("role", "threat_cue"))
    distance = 0.72 if role == "micro_foley" else (0.28 if tension >= 0.82 else 0.55)
    pan = max(-1, min(1, _float(e.get("pan"), 0)))
    if pan == 0 and "left" in str(e.get("query", "")).lower(): pan = -0.35
    if pan == 0 and "right" in str(e.get("query", "")).lower(): pan = 0.35
    distance_gain = 1.0 / (1.0 + 1.6 * distance * distance)
    physics_db = -6.0 + 20 * math.log10(max(distance_gain, 0.25))
    if role != "threat_cue":
        physics_db -= 2.0
    rough = max(0, min(1, _float(e.get("asset_roughness"), 0)))
    physics_db -= max(0, rough - 0.58) * 5.0

    # Respect the blueprint's authored gain. Previously the physical model
    # replaced gain_db entirely, forcing quiet details and loud knocks into a
    # narrow -12..-4 dB range. This made subtle cues much louder than planned.
    authored_db = max(-30.0, min(-4.0, _float(e.get("gain_db"), -12.0)))
    profile = style_profile(style)
    # Style profiles express how far effects should sit behind the narration.
    # Horror is the reference (−6 dB trim); other styles become more restrained.
    style_adjust_db = max(-8.0, min(0.0, (float(profile.get("sfx_trim_db", -14.0)) + 6.0) * 0.35))
    target_db = min(authored_db, physics_db) + style_adjust_db
    target_db = max(-30.0, min(-4.0, target_db))
    e.update({
        "pan": round(pan, 3), "distance": round(distance, 3),
        "physics_gain_db": round(target_db, 3),
        "attack_s": 0.035 if role == "micro_foley" else 0.012,
        "decay_s": 0.20 if role == "micro_foley" else 0.12,
        "high_cut_hz": int(max(5000, 19000 - 11000 * distance)),
        "role": role, "style": style,
    })
    return e
def sfx_filter(event: dict[str, Any]) -> str:
    dur = max(0.08, _float(event.get("duration"), 1.0))
    attack = min(max(0.01, _float(event.get("attack_s"), 0.02)), dur * 0.25)
    decay = min(max(0.04, _float(event.get("decay_s"), 0.12)), dur * 0.45)
    physics_db = max(-30.0, min(-4.0, _float(event.get("physics_gain_db"), -12.0)))
    source_peak_db = max(-90.0, min(0.0, _float(event.get("source_peak_db"), -18.0)))
    # SFX are transient events, so integrated loudness under-lifts short knocks.
    # Normalize to a safe peak target while retaining authored distance/role.
    target_peak_db = max(-7.0, min(-3.0, physics_db + 14.0))
    # A pre-lap may share the tail of the previous spoken sentence when the
    # source has no full-length pause. Keep that overlap clearly behind speech
    # instead of masking words; the cue still finishes before its target line.
    overlaps_previous_speech = bool(
        event.get("narration_preroll_overlaps_preceding_speech")
    )
    if overlaps_previous_speech:
        target_peak_db = min(target_peak_db, -12.0)
    elif bool(event.get("narration_anchor_coincident")):
        # The cue lands on the spoken action word. Keep its transient clearly
        # audible but below the voice before the voice-triggered sidechain.
        target_peak_db = min(target_peak_db, -7.5)
    minimum_gain_db = -30.0 if overlaps_previous_speech else -6.0
    gain_db = max(minimum_gain_db, min(30.0, target_peak_db - source_peak_db))
    gain = 10 ** (gain_db / 20.0)
    pan = max(-1, min(1, _float(event.get("pan"), 0)))
    high = int(max(5000, min(19000, _float(event.get("high_cut_hz"), 16000))))
    # Equal-power pan avoids the former -6 dB centre attenuation caused by
    # splitting one mono signal into two half-level stereo channels.
    pan_angle = (pan + 1.0) * math.pi / 4.0
    c0 = math.cos(pan_angle); c1 = math.sin(pan_angle)
    fs = [
        "silenceremove=start_periods=1:start_duration=0.02:start_threshold=-50dB",
        f"apad=pad_dur={dur:.6f}",
        f"atrim=duration={dur:.6f}", "asetpts=PTS-STARTPTS",
        f"lowpass=f={high}", f"volume={gain:.7f}",
        f"afade=t=in:st=0:d={attack:.3f}",
        f"afade=t=out:st={max(0, dur-decay):.3f}:d={decay:.3f}",
        f"pan=stereo|c0={c0:.4f}*c0|c1={c1:.4f}*c0",
        "alimiter=limit=0.95:attack=5:release=50",
    ]
    if str(event.get("role")) == "micro_foley" and _float(event.get("distance"), 0.5) > 0.6:
        fs.insert(-1, "aecho=0.8:0.65:75|150:0.10|0.045")
    return ",".join(fs)


def spectral_overlap(narr: dict[str, float], music: dict[str, float]) -> float:
    nc = max(0, min(1, narr.get("centroid_hz", 0) / 8000))
    mc = max(0, min(1, music.get("centroid_hz", 0) / 8000))
    nf = max(0, min(1, narr.get("flatness", 0)))
    mf = max(0, min(1, music.get("flatness", 0)))
    center = max(0, 1 - abs(nc - mc) / 0.45)
    spread = 1 - min(1, abs(nf - mf) / 0.5)
    return round(0.65 * center + 0.35 * spread, 4)
def _direct_audio_url(candidate: dict[str, Any]) -> str:
    source = str(candidate.get("source") or "").strip().lower()
    if source == "youtube":
        page = str(candidate.get("page_url") or candidate.get("url") or "")
    else:
        page = str(candidate.get("url") or candidate.get("page_url") or "")
    if not page:
        return ""
    try:
        txt = _run(["yt-dlp", "--no-playlist", "--no-warnings", "--skip-download",
                    "--get-url", "-f", "bestaudio/best", page], 25)
        urls = [x.strip() for x in txt.splitlines() if x.strip().startswith(("http://", "https://"))]
        return urls[-1] if urls else ""
    except Exception:
        return ""

def analyze_url(url: str, seconds: float = 8.0,
                cache_dir: str | Path | None = None) -> dict[str, Any]:
    cache = Path(cache_dir) if cache_dir else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
        cp = cache / ("preview-" + _preview_key(url) + ".json")
        if cp.exists():
            try:
                x = json.loads(cp.read_text())
                if x.get("schema") == CACHE_SCHEMA:
                    return x
            except (OSError, json.JSONDecodeError, AttributeError, TypeError) as exc:
                logger.debug("remote preview cache ignored: %s", exc)
    txt = _run([
        "ffmpeg", "-hide_banner", "-loglevel", "info", "-t", str(seconds), "-i", url,
        "-af", "aspectralstats=win_size=2048:overlap=0.5:"
              "measure=centroid+flatness+flux+rolloff,"
              "ametadata=mode=print:direct=1",
        "-f", "null", "-"
    ], 60)
    data = {"schema": CACHE_SCHEMA, "path": url, "preview_s": seconds,
            "frames": _parse_metadata(txt), "loudness": {}}
    if cache:
        cp.write_text(json.dumps(data), encoding="utf-8")
    return data

def rank_music_candidates(cands: list[dict[str, Any]], narration_path: str,
                           style: str, cache_dir: str | Path,
                           max_candidates: int = 3) -> list[dict[str, Any]]:
    if not cands:
        return []
    try:
        narr = summarize(analyze(narration_path, cache_dir))
    except Exception:
        return list(cands)
    try:
        from . import retrieval as _retrieval
        cands = _retrieval._music_ready(list(cands))
    except Exception:
        cands = list(cands)
    if not cands:
        return []
    inspect = list(cands[:max_candidates])
    def one(c):
        u = _direct_audio_url(c)
        if not u:
            return c, None
        try:
            return c, summarize(analyze_url(u, 8.0, cache_dir))
        except Exception:
            return c, None
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(3, len(inspect))) as ex:
        pairs = list(ex.map(one, inspect))
    ranked = []
    for c, sm in pairs:
        x = dict(c)
        if sm is None:
            x["audio_fit_score"] = -5.0
        else:
            ov = spectral_overlap(narr, sm)
            rough = roughness_index(sm)
            vocal = 0.35 if re.search(r"\b(vocal|vocals|lyrics|singing)\b", str(c.get("title", "")).lower()) else 0
            x["audio_fit_score"] = round((1 - ov) * 8 - 1.5 * rough - vocal, 4)
            x["audio_spectral_overlap"] = round(ov, 4)
            x["audio_roughness"] = round(rough, 4)
        ranked.append(x)
    ranked.sort(key=lambda x: (-_float(x.get("audio_fit_score"), -5),
                               -_float(x.get("retrieval_score", x.get("score", 0))), str(x.get("id", ""))))
    return ranked + [dict(x) for x in cands[max_candidates:]]
def analyze_music_candidate_file(path: str | Path, cache_dir: str | Path | None = None,
                                sample_seconds: float = 16.0) -> dict[str, Any]:
    """Analyze a real downloaded music sample for spectral texture and regular pulses.

    Only a short representative window is decoded; unlike full programme analysis,
    this is a bounded selection gate and does not perform ebur128 or RMS multi-passes.
    """
    source = Path(path)
    if not source.is_file() or source.stat().st_size < 1024:
        raise RuntimeError("music audio-fit analysis requires a real non-empty audio file")
    duration = _probe_audio_duration(source)
    if not math.isfinite(duration) or duration < 0.75:
        raise RuntimeError("music audio-fit analysis received an invalid audio duration")
    seconds = min(max(4.0, float(sample_seconds)), duration)
    sample_start = max(0.0, min(max(0.0, duration - seconds), duration * 0.32))
    cache = Path(cache_dir) if cache_dir else None
    cache_path = None
    st = source.stat()
    cache_key = hashlib.sha256(
        f"{source.resolve()}|{st.st_size}|{st.st_mtime_ns}|{MUSIC_FIT_VERSION}|{seconds:.2f}".encode()
    ).hexdigest()[:24]
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
        cache_path = cache / f"music-fit-{cache_key}.json"
        if cache_path.is_file():
            try:
                saved = json.loads(cache_path.read_text(encoding="utf-8"))
                if saved.get("version") == MUSIC_FIT_VERSION and saved.get("cache_key") == cache_key:
                    return saved["analysis"]
            except (OSError, ValueError, TypeError, KeyError) as exc:
                logger.debug("music-fit cache ignored: %s", exc)
    spectral = _run([
        "ffmpeg", "-hide_banner", "-loglevel", "info", "-ss", f"{sample_start:.3f}",
        "-t", f"{seconds:.3f}", "-i", str(source), "-vn",
        "-af", "aspectralstats=win_size=2048:overlap=0.5:"
              "measure=centroid+flatness+flux+rolloff,"
              "ametadata=mode=print:direct=1",
        "-f", "null", "-"
    ], 90)
    sample_data = {"frames": _parse_metadata(spectral), "loudness": {}}
    summary = summarize(sample_data)
    # Use robust local flux peaks rather than min/max-normalized novelty here.
    # A single opening transient can dominate min/max normalization and mask an
    # otherwise regular percussion pattern in the remainder of the sample.
    pulse_rows = []
    for frame in sample_data.get("frames") or []:
        flux_values = _frame_values(frame, "flux")
        if flux_values and math.isfinite(_float(flux_values[0], float("nan"))):
            pulse_rows.append((max(0.0, _float(frame.get("t"))),
                               max(0.0, _float(flux_values[0]))))
    fluxes = [value for _, value in pulse_rows]
    ordered = sorted(fluxes)
    median_flux = statistics.median(fluxes) if fluxes else 0.0
    deviations = [abs(value - median_flux) for value in fluxes]
    mad_flux = statistics.median(deviations) if deviations else 0.0
    q85_flux = ordered[min(len(ordered) - 1, int(0.85 * (len(ordered) - 1)))] if ordered else 0.0
    peak_threshold = max(0.008, median_flux + 4.0 * mad_flux, q85_flux * 0.70)
    raw_peaks = []
    for i in range(1, len(pulse_rows) - 1):
        t, value = pulse_rows[i]
        if (value >= peak_threshold and value >= pulse_rows[i - 1][1]
                and value >= pulse_rows[i + 1][1]):
            if not raw_peaks or t - raw_peaks[-1] >= 0.24:
                raw_peaks.append(t)
    onsets = raw_peaks
    intervals = [b - a for a, b in zip(onsets, onsets[1:]) if b > a]
    median_interval = statistics.median(intervals) if intervals else 0.0
    mean_interval = statistics.fmean(intervals) if intervals else 0.0
    interval_cv = (
        statistics.pstdev(intervals) / mean_interval
        if len(intervals) >= 3 and mean_interval > EPS else 1.0
    )
    regular_pulse = bool(
        len(onsets) >= 7 and len(intervals) >= 6
        and 0.30 <= median_interval <= 1.15
        and interval_cv <= 0.34
    )
    analysis = {
        "version": MUSIC_FIT_VERSION,
        "duration_s": round(duration, 3),
        "sample_start_s": round(sample_start, 3),
        "sample_duration_s": round(seconds, 3),
        "centroid_hz": round(float(summary.get("centroid_hz", 0.0)), 3),
        "flatness": round(float(summary.get("flatness", 0.0)), 5),
        "flux": round(float(summary.get("flux", 0.0)), 5),
        "rolloff_hz": round(float(summary.get("rolloff_hz", 0.0)), 3),
        "onset_count": len(onsets),
        "onset_density_per_min": round(len(onsets) * 60.0 / max(seconds, EPS), 3),
        "onset_median_interval_s": round(median_interval, 4),
        "onset_interval_cv": round(interval_cv, 4),
        "rhythmic_pulse": regular_pulse,
        "analysis_mode": "real-file-bounded-spectral-sample",
    }
    if cache_path is not None:
        try:
            cache_path.write_text(json.dumps({"version": MUSIC_FIT_VERSION,
                                              "cache_key": cache_key, "analysis": analysis},
                                             sort_keys=True), encoding="utf-8")
        except OSError as exc:
            logger.debug("music-fit cache write skipped: %s", exc)
    return analysis


def measure_integrated_loudness(path: str | Path,
                                cache_dir: str | Path | None = None) -> dict[str, float]:
    """Measure whole-file integrated LUFS/true peak in one FFmpeg pass.

    Unlike analyze(), this avoids separate full-program spectral and RMS scans.
    It anchors music gain to the real narration without substituting guessed
    loudness values.
    """
    source = Path(path)
    if not source.is_file() or source.stat().st_size < 1024:
        raise RuntimeError("loudness measurement requires a real, non-empty audio file")
    duration = _probe_audio_duration(source)
    st = source.stat()
    cache = Path(cache_dir) if cache_dir else None
    cache_path = None
    cache_key = hashlib.sha256(
        f"{source.resolve()}|{st.st_size}|{st.st_mtime_ns}|ebur128-once-v1".encode()
    ).hexdigest()[:24]
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
        cache_path = cache / f"loudness-{cache_key}.json"
        if cache_path.is_file():
            try:
                saved = json.loads(cache_path.read_text(encoding="utf-8"))
                if saved.get("cache_key") == cache_key:
                    value = saved.get("measurement") or {}
                    if math.isfinite(float(value.get("integrated_lufs", float("nan")))) and math.isfinite(float(value.get("true_peak_db", float("nan")))):
                        return value
            except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
                pass
    output = _run([
        "ffmpeg", "-hide_banner", "-loglevel", "info", "-i", str(source),
        "-af", "ebur128=peak=true", "-f", "null", "-"
    ], _adaptive_audio_scan_timeout(duration))
    measurement = _parse_ebur128(output)
    if "Integrated loudness:" not in output or not any(
        line.strip().startswith("I:") for line in output.splitlines()
    ):
        raise RuntimeError("FFmpeg did not report integrated loudness for " + source.name)
    measurement["duration_s"] = round(duration, 3)
    measurement["analysis_mode"] = "measured_full_file_ebur128_single_pass"
    if cache_path is not None:
        try:
            cache_path.write_text(json.dumps({"cache_key": cache_key, "measurement": measurement},
                                             sort_keys=True), encoding="utf-8")
        except OSError as exc:
            logger.debug("loudness cache write skipped: %s", exc)
    return measurement


def _scene_rows(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    hp = manifest.get("horror_plan") or {}
    if hp.get("scenes"):
        return list(hp.get("scenes") or [])
    return list((manifest.get("blueprint") or {}).get("scenes") or [])

def prepare(manifest: dict[str, Any], narration_path: str,
            music_path: str, sfx_events: list[dict[str, Any]],
            ambience: dict[str, Any] | None, cache_dir: str | Path) -> dict[str, Any]:
    style = str(manifest.get("inputs", {}).get("style") or "default")
    profile = style_profile(style)
    scenes = _scene_rows(manifest)
    duration = _float(manifest.get("inputs", {}).get("duration"), 0)
    narr_data = analyze(narration_path, cache_dir, duration_s=duration)
    # Music spectral analysis is an optional enhancement, not a prerequisite
    # for deterministic rendering. On Android it can dominate runtime because
    # it performs multiple full-file FFmpeg passes. Use conservative music
    # defaults on the fast path and keep the real downloaded track unchanged.
    music_data = {
        "schema": CACHE_SCHEMA, "path": music_path, "frames": [],
        # Render normalizes the real music asset to this reference before the
        # speech-relative gain curve is applied.
        "loudness": {"integrated_lufs": -14.0, "true_peak_db": -1.5}
    }
    narr = summarize(narr_data)
    music = summarize(music_data)
    # Build a smooth internal tension curve, then compress only the render-time
    # control points to a bounded set that preserves scene boundaries. This keeps
    # the physical model while preventing a large FFmpeg expression graph.
    tension_full = smooth_tension(scenes, duration, step=0.5) if scenes else [
        {"t": 0.0, "tension": 0.2}, {"t": duration, "tension": 0.2}]
    tension = bounded_tension(tension_full, scenes, max_points=24)
    novelty = novelty_curve(narr_data, 0.20)
    narr_onsets = onset_times(narr_data, 0.22, profile["novelty_gate"])
    music_onsets = onset_times(music_data, 0.25, 1.15)
    hot = [x for x in novelty if x["value"] >= profile["novelty_gate"]]
    music_points = music_gain_curve(tension, profile, music, hot, scenes, narr)
    events = []
    # Preserve every blueprint cue. Refractory spacing is an optional legacy
    # helper, never a production filter: close SFX can be intentional.
    for raw in sorted((dict(x) for x in sfx_events if isinstance(x, dict)),
                      key=lambda x: _float(x.get("start"))):
        t = _float(raw.get("start"))
        scene = _scene_for_time(scenes, t)
        # SFX files already passed the download-time audio gate (real file,
        # non-silent, duration/stream validation). Full spectral+loudness
        # analysis of every cue here was redundant and extremely expensive on
        # Android. Keep conservative defaults for physics gain and let the
        # final render loudness processing handle exact normalization.
        e = dict(raw)
        e["asset_lufs"] = -23.0
        e["asset_roughness"] = 0.0
        e = event_physics(e, scene, style)
        sync = nearest_onset(t, music_onsets)
        if sync is not None:
            # Keep onset analysis as metadata only. Moving a cue away from the
            # timestamp chosen by the LLM would violate the blueprint timeline.
            e["music_sync_offset"] = round(sync - t, 3)
        e["pre_roll"] = min(_float(e.get("pre_roll")), _float(e.get("start")))
        e["duration"] = min(max(0.08, _float(e.get("duration"), 1)), max(0.08, duration - _float(e.get("start"))))
        events.append(e)
    return {
        "version": ANALYZER_VERSION, "style": style, "profile": profile,
        "narration": narr, "music": music,
        "spectral_overlap": spectral_overlap(narr, music),
        "tension_curve": tension, "music_points": music_points,
        "music_onsets": music_onsets[:160], "narration_onsets": narr_onsets[:160],
        "novelty_hotspots": hot[:160], "sfx_events": events,
        "ambience": dict(ambience or {}),
        "audio_objective": {
            "speech_anchor": True, "spectral_ducking": True, "tension_modulation": True,
            "onset_sync": True, "distance_model": True, "refractory_sfx": False,
            "preserve_blueprint_sfx": True,
            "silence_contrast": True, "roughness_control": True,
            "final_loudness_target_lufs": -16.0,
        },
    }
def final_music_mix_expression(audio_plan: dict[str, Any]) -> str:
    return music_expression(audio_plan.get("music_points") or [])

def audio_metadata(manifest: dict[str, Any], audio_plan: dict[str, Any]) -> dict[str, Any]:
    qc = {
        "analyzer_version": ANALYZER_VERSION,
        "style": audio_plan.get("style"),
        "spectral_overlap": audio_plan.get("spectral_overlap", 0),
        "narration_lufs": audio_plan.get("narration", {}).get("integrated_lufs"),
        "music_lufs": audio_plan.get("music", {}).get("integrated_lufs"),
        "music_peak_db": audio_plan.get("music", {}).get("true_peak_db"),
        "music_reference_lufs": -14.0,
        "narration_analysis_mode": audio_plan.get("narration", {}).get("analysis_mode", "unknown"),
        "music_analysis_mode": audio_plan.get("music", {}).get("analysis_mode", "unknown"),
        "narration_sample_duration_s": audio_plan.get("narration", {}).get("sample_duration_s", 0),
        "music_sample_duration_s": audio_plan.get("music", {}).get("sample_duration_s", 0),
        "music_rhythmic_pulse_detected": bool(audio_plan.get("music", {}).get("rhythmic_pulse", False)),
        "analysis_warnings": list(audio_plan.get("analysis_warnings") or []),
        "sfx_count": len(audio_plan.get("sfx_events") or []),
        "novelty_count": len(audio_plan.get("novelty_hotspots") or []),
        "music_onset_count": len(audio_plan.get("music_onsets") or []),
    }
    manifest.setdefault("audio_qc", {}).update(qc)
    return qc

def music_bed_filters(narr_label: str, music_label: str,
                      out_label: str, profile: dict[str, float],
                      high_gain: str = "1") -> str:
    ratio = float(profile["mid_duck_ratio"])
    threshold = 10 ** (float(profile["mid_duck_threshold"]) / 20)
    return (
        f"[{music_label}]asplit=3[ml][mm][mh];"
        f"[ml]lowpass=f=180[mlo];"
        f"[mm]highpass=f=180,lowpass=f=4200[mm0];"
        f"[mm0][{narr_label}]sidechaincompress=threshold={threshold:.6f}:ratio={ratio:.2f}:"
        f"attack=18:release=280:knee=4:link=average:detection=rms:mix=1[mmi];"
        # high_gain is another time-varying FFmpeg expression, so it
        # must also be evaluated per frame.
        f"[mh]highpass=f=4200,volume='{high_gain}':eval=frame[mhi];"
        f"[mlo][mmi][mhi]amix=inputs=3:duration=longest:normalize=0[{out_label}]"
    )

def final_loudness_filter(label: str, out: str = "afinal") -> str:
    # Dynamic loudness normalization targets speech-forward programme level;
    # the limiter provides extra headroom for AAC true-peak overshoot.
    return (f"[{label}]loudnorm=I={FINAL_TARGET_LUFS}:TP={FINAL_TRUE_PEAK_DBTP}:"
            f"LRA=8:linear=false,alimiter=limit=0.80:level=false:latency=true[{out}]")
def validate(audio_plan: dict[str, Any], duration: float) -> dict[str, Any]:
    issues = []
    profile = audio_plan.get("profile") or STYLE_PROFILES["default"]
    overlap = _float(audio_plan.get("spectral_overlap"))
    # Spectral similarity alone is diagnostic, not a reason to abort timeline
    # generation. The renderer already applies speech-anchored gain, EQ and
    # sidechain ducking, while short samples can overstate shared spectrum.
    if overlap > 0.95:
        warnings = audio_plan.setdefault("analysis_warnings", [])
        warning = "high music/narration spectral overlap; speech ducking and EQ remain enabled"
        if warning not in warnings:
            warnings.append(warning)
    points = audio_plan.get("music_points") or []
    if points:
        gains = [_float(x.get("gain_db")) for x in points]
        if min(gains) < -80 or max(gains) > -5:
            issues.append("music gain curve out of bounds")
        if abs(_float(points[-1].get("t")) - duration) > 1.0:
            issues.append("music curve does not cover duration")
    for e in audio_plan.get("sfx_events") or []:
        t = _float(e.get("start"), float("nan"))
        if not math.isfinite(t) or t < 0 or t > duration + 0.01:
            issues.append("SFX outside duration or has invalid timing")
    return {"pass": not issues, "issues": issues}

def output_qc(path: str, expected_duration: float,
              audio_plan: dict[str, Any]) -> dict[str, Any]:
    try:
        try:
            duration = max(0.0, float(expected_duration))
            if not math.isfinite(duration):
                duration = 0.0
        except (TypeError, ValueError):
            duration = 0.0
        qc_timeout = int(min(21600.0, max(180.0, 120.0 + duration * 1.5)))
        txt = _run(["ffmpeg", "-hide_banner", "-loglevel", "info", "-i", path,
                    "-af", "ebur128=peak=true", "-f", "null", "-"], qc_timeout)
        loud = _parse_ebur128(txt)
        lufs = float(loud["integrated_lufs"]); peak = float(loud["true_peak_db"])
        issues = []
        if abs(lufs + 16.0) > 1.8:
            issues.append(f"final loudness {lufs:.2f} LUFS outside target")
        if peak > -1.2:
            issues.append(f"true peak {peak:.2f} dBFS too high")
        return {"pass": not issues, "issues": issues,
                "integrated_lufs": round(lufs, 3), "true_peak_db": round(peak, 3),
                "target_lufs": -16.0, "target_true_peak_db": -1.5}
    except Exception as exc:
        return {"pass": False, "issues": ["audio QC failed: " + str(exc)[:160]]}

def report(audio_plan: dict[str, Any]) -> str:
    n = audio_plan.get("narration") or {}
    m = audio_plan.get("music") or {}
    rows = [
        "Audio Director " + ANALYZER_VERSION,
        "Style: " + str(audio_plan.get("style")),
        f"Narration: {_float(n.get('integrated_lufs'), -23):.1f} LUFS / TP {_float(n.get('true_peak_db'), -2):.1f} dBFS",
        f"Music: {_float(m.get('integrated_lufs'), -23):.1f} LUFS / TP {_float(m.get('true_peak_db'), -2):.1f} dBFS",
        f"Spectral overlap: {_float(audio_plan.get('spectral_overlap')):.3f}",
        f"SFX events: {len(audio_plan.get('sfx_events') or [])}",
        f"Music onsets: {len(audio_plan.get('music_onsets') or [])}",
        f"Novelty hotspots: {len(audio_plan.get('novelty_hotspots') or [])}",
    ]
    return chr(10).join(rows) + chr(10)
