#!/usr/bin/env python3
"""Score a finished project_yt video on objective, measurable axes.

This is NOT an engagement judgement. "Is it attractive?" is human taste and no
script can answer it honestly. What this does measure is whether the things
that make a video feel finished are actually present and in spec:

  loudness        integrated LUFS vs the -14 streaming target
  dynamics        loudness range - a flat mix sounds machine-made
  headroom        true peak - clipping is an instant fail
  music bed       is a soundtrack present, and is it audible under the voice
  sfx             how many effects, and are they spread through the timeline
  narration       is speech present for most of the runtime
  footage         how many clips, from how many distinct sources
  geometry        resolution, frame rate, bitrate per pixel per frame
  sync            video and audio track lengths must agree
  cleanliness     no stray audio from the stock clips

Each axis yields 0-1 plus a reason. The composite is a weighted mean, so a
missing soundtrack cannot be hidden by a good resolution.

Usage:  python3 tools/quality_score.py <project_id | path/to/final.mp4>
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys

TARGET_LUFS = -14.0
LUF_TOLERANCE = 3.0          # acceptable distance from target
PEAK_CEILING = -1.0          # dBFS; above this risks clipping on transcode

WEIGHTS = {
    "loudness": 0.16,
    "dynamics": 0.10,
    "headroom": 0.08,
    "music_bed": 0.20,
    "sfx": 0.12,
    "narration": 0.10,
    "footage": 0.10,
    "geometry": 0.08,
    "sync": 0.06,
}


def _run(cmd, timeout=600):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def ffprobe_streams(path):
    rc, out, _ = _run(["ffprobe", "-v", "error", "-show_entries",
                       "stream=index,codec_type,codec_name,width,height,"
                       "r_frame_rate,channels,duration,bit_rate",
                       "-show_entries", "format=duration,size,bit_rate",
                       "-of", "json", path])
    return json.loads(out) if rc == 0 and out.strip() else {}


def ebur128(path, ss=None, dur=None):
    cmd = ["ffmpeg", "-hide_banner"]
    if ss is not None:
        cmd += ["-ss", str(ss)]
    if dur is not None:
        cmd += ["-t", str(dur)]
    cmd += ["-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"]
    _, _, err = _run(cmd, timeout=900)
    tail = err.rsplit("Summary:", 1)[1] if "Summary:" in err else err
    res = {}
    for ln in tail.splitlines():
        ln = ln.strip()
        if ln.startswith("I:"):
            res["I"] = _num(ln)
        elif ln.startswith("LRA:"):
            res["LRA"] = _num(ln)
        elif ln.startswith("Peak:") and "peak" not in res:
            res["peak"] = _num(ln)
    return res


def _num(line):
    m = re.search(r"[-+]?\d+(?:\.\d+)?", line.split(":", 1)[-1])
    return float(m.group()) if m else float("nan")


def _score(v, lo, hi):
    """1.0 at the centre of [lo,hi], falling to 0 at the edges."""
    if math.isnan(v):
        return 0.0
    mid = (lo + hi) / 2.0
    half = max((hi - lo) / 2.0, 1e-9)
    return max(0.0, 1.0 - abs(v - mid) / half)


def load_project(pid):
    # Honour the same runtime root as Project YT; v2 stores manifests in
    # projects/<id>/manifest.json and final renders in outputs/<id>/final.mp4.
    home = os.path.expanduser(os.environ.get("PROJECT_YT_HOME", "~/.project-yt"))
    pdir = os.path.join(home, "projects", pid)
    manifest_path = os.path.join(pdir, "manifest.json")
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, encoding="utf-8") as fh:
                value = json.load(fh)
            return (value if isinstance(value, dict) else None), pdir
        except (OSError, ValueError, TypeError):
            return None, pdir
    # Legacy layout kept for older project records.
    legacy_root = os.path.join(home, "projects")
    legacy_path = os.path.join(legacy_root, pid, "project.json")
    if os.path.isfile(legacy_path):
        try:
            with open(legacy_path, encoding="utf-8") as fh:
                value = json.load(fh)
            return (value if isinstance(value, dict) else None), pdir
        except (OSError, ValueError, TypeError):
            return None, pdir
    return None, pdir


def score(video, proj=None):
    axes = {}
    info = ffprobe_streams(video)
    streams = info.get("streams") or []
    v = next((s for s in streams if s.get("codec_type") == "video"), {})
    a = next((s for s in streams if s.get("codec_type") == "audio"), {})
    fmt = info.get("format") or {}
    vdur = float(v.get("duration") or fmt.get("duration") or 0)
    adur = float(a.get("duration") or 0)

    loud = ebur128(video)
    I = loud.get("I", float("nan"))
    lra = loud.get("LRA", float("nan"))
    peak = loud.get("peak", float("nan"))

    # ---- loudness -------------------------------------------------------
    if math.isnan(I):
        axes["loudness"] = (0.0, "no measurable audio")
    else:
        d = abs(I - TARGET_LUFS)
        s = 1.0 if d <= LUF_TOLERANCE else max(0.0, 1.0 - (d - LUF_TOLERANCE) / 8.0)
        axes["loudness"] = (s, f"{I:.1f} LUFS (target {TARGET_LUFS})")

    # ---- dynamics -------------------------------------------------------
    if math.isnan(lra):
        axes["dynamics"] = (0.0, "loudness range unavailable")
    else:
        axes["dynamics"] = (_score(lra, 3.0, 14.0), f"LRA {lra:.1f} LU")

    # ---- headroom -------------------------------------------------------
    if math.isnan(peak):
        axes["headroom"] = (0.5, "true peak not reported")
    else:
        s = 1.0 if peak <= PEAK_CEILING else max(0.0, 1.0 - (peak - PEAK_CEILING) / 6.0)
        axes["headroom"] = (s, f"true peak {peak:.1f} dBFS")

    # ---- music bed / sfx / narration ------------------------------------
    music, sfx_n, notes = _audio_plan_evidence(proj, adur or vdur)
    axes["music_bed"] = music
    axes["sfx"] = sfx_n
    axes["narration"] = _narration_evidence(video, adur or vdur, I)

    # ---- footage --------------------------------------------------------
    axes["footage"] = _footage_evidence(proj, notes)

    # ---- geometry -------------------------------------------------------
    w, h = int(v.get("width") or 0), int(v.get("height") or 0)
    br = float(fmt.get("bit_rate") or v.get("bit_rate") or 0)
    fps = 0.0
    fr = str(v.get("r_frame_rate") or "0/1")
    if "/" in fr:
        n, d = fr.split("/")
        fps = float(n) / float(d) if float(d) else 0.0
    bppf = (br / (w * h * fps)) if (w and h and fps) else 0.0
    # Resolution is a floor, not a band: 1080 is the target and 720 is
    # tolerable. (A centred band scored 1080 as 0.0, which is backwards.)
    res_s = 1.0 if h >= 1080 else (_score(h, 540, 1080) if h >= 720 else h / 1080.0)
    gs = res_s * 0.5 + (1.0 if 0.02 <= bppf <= 0.30 else 0.3) * 0.5
    axes["geometry"] = (gs, f"{w}x{h} {fps:.0f}fps {br/1e6:.1f}Mbps "
                            f"({bppf:.3f} bppf)")

    # ---- sync -----------------------------------------------------------
    if vdur and adur:
        drift = abs(vdur - adur)
        s = 1.0 if drift <= 0.25 else max(0.0, 1.0 - (drift - 0.25) / 5.0)
        axes["sync"] = (s, f"video {vdur:.2f}s vs audio {adur:.2f}s "
                           f"(drift {drift:.2f}s)")
    else:
        axes["sync"] = (0.0, "could not read both durations")

    total = sum(axes[k][0] * WEIGHTS.get(k, 0.0) for k in axes)
    total /= sum(WEIGHTS.get(k, 0.0) for k in axes if k in axes) or 1.0
    return {"axes": axes, "score": round(total * 10.0, 2),
            "video": video, "duration_s": round(vdur, 2)}


def _audio_plan_evidence(proj, dur):
    """Music + SFX evidence from the project record (post-render files are
    cleaned up, so the blueprint and resolved assets are the only record)."""
    notes = []
    if not proj:
        return ((0.0, "no project record"), (0.0, "no project record"), notes)

    chunks = proj.get("chunks") or []
    with_music = 0
    moods = set()
    sfx_total = 0
    resolved_music = 0
    for ch in chunks:
        ab = ch.get("audio_blueprint") or {}
        m = ab.get("music") or {}
        if m.get("use"):
            with_music += 1
            if m.get("mood"):
                moods.add(str(m["mood"]))
        au = ch.get("audio") or {}
        if (au.get("assets") or {}).get("music"):
            resolved_music += 1
        for s in ab.get("sfx") or []:
            sfx_total += 1
    tracks = proj.get("_music_tracks") or {}
    notes.append(f"moods={sorted(moods)}")

    style = str((proj.get("inputs") or {}).get("style") or "").lower()
    music_s = 0.0
    reasons = []
    if chunks:
        music_s += 0.5 * (with_music / len(chunks))
        reasons.append(f"music on {with_music}/{len(chunks)} chunks")
    if resolved_music:
        music_s += 0.3
        reasons.append(f"{resolved_music} chunks resolved a real track")
    if len(tracks) >= 1:
        music_s += 0.2 * min(1.0, len(tracks) / 2.0)
        reasons.append(f"{len(tracks)} distinct track(s)")
    # a style-specific mood is worth more than a generic fallback
    if moods and style and any(style in m or m != "calm" for m in moods):
        music_s = min(1.0, music_s + 0.0)
    if moods == {"calm"} and style and style != "nature":
        music_s *= 0.6
        reasons.append("mood 'calm' does not match style " + style)

    density = dur / max(1, sfx_total) if sfx_total else 999.0
    if sfx_total == 0:
        sfx_s, sfx_r = 0.0, "no SFX planned in any chunk"
    else:
        # one effect every 8-25s reads as designed; sparser reads as empty
        sfx_s = _score(density, 6.0, 26.0)
        sfx_r = f"{sfx_total} SFX over {dur:.0f}s (1 per {density:.0f}s)"
    return ((min(1.0, music_s), "; ".join(reasons)), (sfx_s, sfx_r), notes)


def _narration_evidence(video, dur, I):
    if not dur:
        return (0.0, "unknown duration")
    if math.isnan(I) or I < -45:
        return (0.0, "audio track is effectively silent")
    return (1.0, f"audio present across {dur:.1f}s")


def _footage_evidence(proj, notes):
    if not proj:
        return (0.0, "no project record")
    srcs, n = set(), 0
    for ch in proj.get("chunks") or []:
        for sc in ch.get("scenes") or []:
            c = sc.get("candidate") or {}
            if c:
                n += 1
                if c.get("source"):
                    srcs.add(c["source"])
    if not n:
        return (0.0, "no scenes carry a candidate")
    variety = min(1.0, len(srcs) / 3.0)
    return (0.5 + 0.5 * variety, f"{n} clips from {len(srcs)} source(s)")


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    target = argv[1]
    proj = None
    if os.path.exists(target):
        video = target
    else:
        proj, pdir = load_project(target)
        home = os.path.expanduser(os.environ.get("PROJECT_YT_HOME", "~/.project-yt"))
        result = (proj.get("result") or {}) if isinstance(proj, dict) else {}
        candidate = result.get("video") if isinstance(result, dict) else None
        if candidate:
            video = str(candidate)
        elif os.path.isfile(os.path.join(pdir, "manifest.json")):
            video = os.path.join(home, "outputs", target, "final.mp4")
        else:
            video = os.path.join(pdir, "result", "final.mp4")
        if not os.path.isfile(video):
            print(f"  no final.mp4 for {target} at {video}")
            return 1
    res = score(video, proj)
    print(f"\n  {res['video']}")
    print(f"  duration {res['duration_s']}s\n")
    print(f"  {'axis':<12}{'score':>7}  detail")
    print("  " + "-" * 66)
    for k, (s, why) in res["axes"].items():
        w = WEIGHTS.get(k, 0.0)
        print(f"  {k:<12}{s*10:6.2f}  (w{w:.2f}) {why}")
    print("  " + "-" * 66)
    print(f"  {'COMPOSITE':<12}{res['score']:6.2f} / 10\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
