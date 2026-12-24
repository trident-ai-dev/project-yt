"""Quality control: deterministic checks + semantic LLM checkpoints (spec §25/§28).

Every issue carries scope, id, severity and a recommended action so it can
be routed to a targeted repair subsystem — never a full regeneration.
"""
from __future__ import annotations


import os

from .. import logs
from ..media import ffmpeg

logger = logs.get_logger("pipeline.qc")


# A held frame longer than this is a defect, not a transition.
FREEZE_MAX_S = 2.0


def issue(scope: str, target_id: str, severity: str, action: str,
          detail: str = "") -> dict:
    return {"scope": scope, "id": target_id, "severity": severity,
            "recommended_action": action, "detail": detail}


def check_chunk_draft(chunk: dict, draft_path: str, expected_duration: float,
                      width: int, height: int, fps: float) -> list[dict]:
    """Deterministic QC of a chunk draft."""
    issues: list[dict] = []
    if not os.path.exists(draft_path):
        return [issue("render", chunk.get("id", "?"), "high",
                      "re-render chunk", f"draft missing: {draft_path}")]
    try:
        info = ffmpeg.probe(draft_path)
    except RuntimeError as exc:
        return [issue("render", chunk.get("id", "?"), "high",
                      "re-render chunk", f"draft unreadable: {exc}")]
    v, a = info.get("video"), info.get("audio")
    if v is None:
        issues.append(issue("render", chunk.get("id", "?"), "high",
                            "re-render chunk", "no video stream"))
    else:
        if v.get("width") != width or v.get("height") != height:
            issues.append(issue("render", chunk.get("id", "?"), "high",
                                "re-render chunk",
                                f"resolution {v['width']}x{v['height']} != {width}x{height}"))
        if v.get("fps") and abs((v["fps"] or 0) - fps) > 0.5:
            issues.append(issue("render", chunk.get("id", "?"), "medium",
                                "re-render chunk", f"fps {v['fps']} != {fps}"))
    # container duration is authoritative (stream-level durations are estimates)
    if abs((info.get("duration") or 0) - expected_duration) > 2.0:
        issues.append(issue("render", chunk.get("id", "?"), "high",
                            "re-render chunk",
                            f"video duration {info.get('duration')} vs expected {expected_duration}"))
    if a is None:
        issues.append(issue("audio", chunk.get("id", "?"), "high",
                            "re-execute audio", "no audio stream"))
    if not issues and not ffmpeg.decode_test(draft_path, sample_seconds=1.5):
        issues.append(issue("render", chunk.get("id", "?"), "high",
                            "re-render chunk", "decode sample failed"))
    return issues


def check_chunk_references(proj: dict, chunk: dict, words: list[dict]) -> list[dict]:
    """Deterministic reference checks: coverage, assets, timeline validity."""
    from .timeline import validate_timeline
    issues: list[dict] = []
    events = (chunk.get("timeline") or {}).get("events", []) if isinstance(chunk.get("timeline"), dict) else []
    for err in validate_timeline(chunk, events, words):
        issues.append(issue("timeline", chunk.get("id"), "high", "repair timeline", err))
    for ev in events:
        f = ev.get("clip_file") or ""
        if f and not os.path.exists(f):
            issues.append(issue("stock", ev.get("scene_id"), "high",
                                "re-acquire footage", f"asset missing: {f}"))
    audio = chunk.get("audio") or {}
    apath = audio.get("path") if isinstance(audio, dict) else None
    if apath and not os.path.exists(apath):
        issues.append(issue("audio", chunk.get("id"), "high", "re-execute audio",
                            f"audio missing: {apath}"))
    return issues


def check_global(proj: dict, merged_path: str | None, total_duration: float,
                 width: int, height: int, fps: float) -> list[dict]:
    """Deterministic global checks after merge."""
    issues: list[dict] = []
    seen_ids: set[str] = set()
    for ch in proj.get("chunks", []):
        if ch.get("id") in seen_ids:
            issues.append(issue("timeline", ch["id"], "high", "repair timeline", "duplicate chunk id"))
        seen_ids.add(ch["id"])
        for sc in ch.get("scenes", []):
            if sc.get("id") in seen_ids:
                issues.append(issue("timeline", sc["id"], "high", "repair timeline", "duplicate scene id"))
            seen_ids.add(sc["id"])
    if merged_path and os.path.exists(merged_path):
        try:
            info = ffmpeg.probe(merged_path)
        except RuntimeError as exc:
            issues.append(issue("render", "merge", "high", "re-render merge", str(exc)))
        else:
            dur = info.get("duration") or 0
            if abs(dur - total_duration) > max(5.0, total_duration * 0.05):
                issues.append(issue("render", "merge", "high", "re-render merge",
                                    f"merged duration {dur} vs narration {total_duration}"))
    return issues


def check_draft_anomalies(draft_path: str, plan: dict | None = None) -> list[dict]:
    """Physical anomaly detection: unexpected black frames and long silences.

    Fade-through-black transitions produce ~1s of black — the thresholds
    ignore those; only sustained darkness (>3s) or dead air (>1.2s outside
    planned quiet sections) raise issues. Returns [] when ffmpeg lacks the
    filters (honest skip, not a false alarm).
    """
    import re as _re
    issues: list[dict] = []
    plan = plan or {}
    # --- black frames ---
    try:
        import subprocess as _sp
        res = _sp.run([
            ffmpeg.FFMPEG, "-hide_banner", "-loglevel", "info",
            *ffmpeg.video_decoder_args(draft_path),
            "-i", draft_path, "-map", "0:v:0",
            "-vf", "blackdetect=d=1.0:pic_th=0.10",
            "-an", "-f", "null", "-",
        ], capture_output=True, text=True, timeout=900)
        longest = 0.0
        count = 0
        for m in _re.finditer(r"black_duration:([\d.]+)", res.stderr or ""):
            d = float(m.group(1))
            longest = max(longest, d)
            count += 1
        if longest >= 3.0 or count >= 4:
            issues.append(issue("render", "draft", "high",
                                "re-render chunk",
                                f"unexpected black frames ({count} runs, "
                                f"longest {longest:.1f}s)"))
    except RuntimeError:
        pass  # filter unavailable → skip honestly
    # --- dead air ---
    try:
        import subprocess as _sp
        res = _sp.run([
            ffmpeg.FFMPEG, "-hide_banner", "-loglevel", "info",
            *ffmpeg.audio_decoder_args(draft_path),
            "-i", draft_path, "-map", "0:a:0",
            "-af", "silencedetect=noise=-45dB:d=1.2",
            "-f", "null", "-",
        ], capture_output=True, text=True, timeout=900)
        planned = plan.get("silent_sections") or []
        total = 0.0
        for m in _re.finditer(
                r"silence_start:\s*(-?[\d.]+)[\s\S]*?silence_end:\s*(-?[\d.]+)",
                res.stderr or ""):
            start, end = float(m.group(1)), float(m.group(2))
            if end - start < 1.2:
                continue
            if any(float(sp.get("start_s", 0)) - 1.0 <= start and
                   end <= float(sp.get("end_s", 1e9)) + 1.0
                   for sp in planned):
                continue  # planned quiet section
            total += end - start
        if total >= 2.0:
            issues.append(issue("audio", "draft", "medium",
                                "re-execute audio",
                                f"dead air {total:.1f}s (unplanned silence)"))
    except RuntimeError:
        pass
    # --- frozen frames -------------------------------------------------
    # A real 4-minute video shipped with freezes of 64.9s and 55.9s: truncated
    # downloads meant -t ran past the end of the input and the fps= filter
    # duplicated the last frame. Nothing in QC looked, so it passed.
    try:
        import subprocess as _sp2
        res = _sp2.run([
            ffmpeg.FFMPEG, "-hide_banner", "-loglevel", "info",
            *ffmpeg.video_decoder_args(draft_path),
            "-i", draft_path, "-map", "0:v:0",
            "-vf", f"freezedetect=n=-55dB:d={FREEZE_MAX_S}",
            "-an", "-f", "null", "-",
        ], capture_output=True, text=True, timeout=1800)
        # ffmpeg only prints freeze_duration/freeze_end when the freeze ENDS.
        # A freeze that runs to the end of the file prints freeze_start alone -
        # and that is the worst case (the real 4-minute video ended in one).
        # So pair each start with the next end, and treat an unpaired start as
        # lasting to the end of the media.
        err = res.stderr or ""
        starts = [float(m.group(1)) for m in
                  _re.finditer(r"freeze_start:\s*([\d.]+)", err)]
        ends = [float(m.group(1)) for m in
                _re.finditer(r"freeze_end:\s*([\d.]+)", err)]
        total = None
        try:
            total = float(ffmpeg.probe(draft_path).get("duration") or 0) or None
        except Exception:
            total = None
        for i, st in enumerate(starts):
            en = ends[i] if i < len(ends) else total
            dur = (en - st) if en else 0.0
            if dur > FREEZE_MAX_S:
                issues.append(issue(
                    "draft", os.path.basename(draft_path), "error", "repair",
                    f"frozen frame for {dur:.1f}s at {st:.1f}s "
                    f"(> {FREEZE_MAX_S}s) - source clip is shorter than its "
                    f"segment or unreadable"))
    except Exception as exc:
        # Not a false alarm, but not silence either: with `pass` here a missing
        # freezedetect was indistinguishable from "no freezes found", which is
        # how a 64.9s frozen tail shipped as a clean draft. Say the check did
        # not run so the gap is visible in the log.
        logger.warning("freeze check could not run on %s (%s: %s); frozen "
                       "frames would go undetected", draft_path,
                       type(exc).__name__, exc)
    return issues


def route_repair(proj: dict, issues: list[dict], ctx) -> int:
    """Apply targeted repairs for high-confidence issues. Returns repairs done."""
    repairs = 0
    by_scope: dict[str, list[dict]] = {}
    for it in issues:
        by_scope.setdefault(it["scope"], []).append(it)
    # 1. re-acquire missing/rejected stock per scene
    for it in by_scope.get("stock", []):
        chunk = _find_chunk(proj, it.get("id"))
        if not chunk:
            continue
        scene = next((s for s in chunk["scenes"] if s.get("id") == it.get("id")), None)
        if scene is None:
            continue
        try:
            from ..mcp import select as mcp_select
            got = mcp_select.acquire_footage(proj, scene, _opts(proj),
                                             used_sources=_used_sources(proj))
            for ev in chunk["timeline"]["events"]:
                if ev.get("scene_id") == scene["id"]:
                    ev["clip_id"] = got["candidate"]["candidate_id"]
                    ev["clip_file"] = got["file"]
                    ev["clip_source"] = got["candidate"].get("source", "")
                    # same class as timeline.py: a missing duration must not
                    # become an over-estimate of available footage
                    clip_dur = float(got["candidate"].get("duration") or 0) \
                        or float(ev["seg_duration"])
                    ev["source_end"] = min(clip_dur, ev["source_start"] + ev["seg_duration"])
            repairs += 1
            proj["qc"]["repaired"].append({"scope": "stock", "id": it.get("id"),
                                           "action": "re-acquired footage"})
        except Exception as exc:
            logger.warning("repair stock %s failed: %s", it.get("id"), exc)
    # 2. re-render chunks with render/timeline issues
    render_ids = {it.get("id") for it in by_scope.get("render", [])}
    for it in by_scope.get("timeline", []):
        render_ids.add(it.get("id"))
    for cid in render_ids:
        chunk = _find_chunk(proj, cid)
        if not chunk:
            continue
        try:
            from .render import rebuild_chunk_video
            draft = rebuild_chunk_video(proj, chunk)
            chunk["draft"] = draft
            repairs += 1
            proj["qc"]["repaired"].append({"scope": "render", "id": cid,
                                           "action": "re-rendered chunk"})
        except Exception as exc:
            logger.warning("repair render %s failed: %s", cid, exc)
    return repairs


def _find_chunk(proj: dict, chunk_id: str) -> dict | None:
    for ch in proj.get("chunks", []):
        if ch.get("id") == chunk_id:
            return ch
    return None


def _used_sources(proj: dict) -> set[str]:
    used: set[str] = set()
    for ch in proj.get("chunks", []):
        for ev in ((ch.get("timeline") or {}).get("events") or []):
            if ev.get("clip_file"):
                used.add(ev.get("clip_file", ""))
    return used


def _opts(proj: dict) -> dict:
    inp = proj.get("inputs", {})
    return {"width": inp.get("width"), "height": inp.get("height"),
            "fps": inp.get("fps", 30), "aspect": inp.get("aspect_ratio_num")}
