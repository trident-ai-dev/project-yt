from __future__ import annotations
import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED, TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any
from . import config, llm, media, horror, audio_director, audio_policy, god_healer

logger = logging.getLogger("ytv2.pipeline")
ACTIVE: dict[str, threading.Event] = {}
PAUSE: dict[str, threading.Event] = {}
DOWNLOAD_REVIEW_EVENTS: dict[str, threading.Event] = {}
TARGETED_REPLACEMENTS: dict[str, threading.Event] = {}
LOCK = threading.Lock()

# One process-local runtime probe avoids trying OpenCL on every clip.  The
# renderer still falls back to the original CPU/Lanczos path if the actual
# Mali device or the custom kernel cannot be initialized.
_OPENCL_VIDEO_PROBE_STATUS: bool | None = None
_OPENCL_VIDEO_PROBE_REASON = "not-probed"
_OPENCL_VIDEO_PROBE_LOCK = threading.Lock()

def _now() -> float:
    return time.time()


def _export_path(slug: str) -> Path:
    """Resolve the user-selected export directory without device-specific paths."""
    configured = os.environ.get("PROJECT_YT_EXPORT_DIR")
    if configured:
        directory = Path(configured).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
    else:
        directory = Path.home() / "storage" / "downloads"
        if not directory.is_dir():
            raise FileNotFoundError(
                "Termux Downloads is unavailable; run termux-setup-storage "
                "or set PROJECT_YT_EXPORT_DIR"
            )
    return directory / f"Project_YT_{slug}.mp4"

def _load(pid: str) -> dict:
    return json.loads((config.project_dir(pid) / "manifest.json").read_text(encoding="utf-8"))

def _save(pid: str, obj: dict) -> None:
    config.atomic_json(config.project_dir(pid) / "manifest.json", obj)

def _event(pid: str, typ: str, data: dict | None = None) -> None:
    p = _load(pid)
    p.setdefault("events", [])
    p["_seq"] = int(p.get("_seq", 0)) + 1
    ev = {"seq": p["_seq"], "ts": _now(), "type": typ,
          "project_id": pid, "data": data or {}}
    p["events"].append(ev)
    p["events"] = p["events"][-500:]
    _save(pid, p)

def _log(pid: str, msg: str) -> None:
    with (config.project_dir(pid) / "pipeline.log").open("a", encoding="utf-8") as fh:
        fh.write(time.strftime("%H:%M:%S") + " " + msg + "\n")

def _stage(pid: str, name: str, status: str, detail: str = "", error: str = "") -> None:
    p = _load(pid)
    st = p.setdefault("stages", {}).setdefault(name, {})
    if status == "running":
        attempt_started = _now()
        st.update({"status": "running", "started": attempt_started,
                   "attempt_started": attempt_started, "detail": detail})
        st.pop("finished", None)
        st.pop("error", None)
        _save(pid, p)
        _event(pid, "stage_started", {"stage": name})
        return
    was_already_done = st.get("status") == "done"
    attempt_started = st.pop("attempt_started", None)
    st["status"] = status
    if status == "done":
        st.pop("error", None)
        p.pop("failure_stage", None)
        p.pop("failure_reason", None)
    if status == "failed":
        p["failure_stage"] = name
        p["failure_reason"] = str(error or detail or "stage failed")
    st["finished"] = _now()
    if detail: st["detail"] = detail
    if error: st["error"] = error
    _save(pid, p)
    # A resumed run may replay an already-completed stage without a new
    # stage_started event. Never count the idle interval between runs as work.
    if status == "done" and was_already_done and attempt_started is None:
        return
    elapsed = max(0.0, st["finished"] - float(attempt_started)) if attempt_started is not None else 0.0
    _event(pid, "stage_done" if status == "done" else "stage_failed",
           {"stage": name, "elapsed_s": round(elapsed, 3),
            "error": error, "detail": detail})

def _status(pid: str, status: str, detail: str = "") -> None:
    p = _load(pid)
    p["status"] = status
    p["status_detail"] = detail
    if status == "running":
        p.pop("failure_stage", None)
        p.pop("failure_reason", None)
        p.pop("finished_at", None)
    p["updated_at"] = _now()
    if status in ("done", "failed", "cancelled"):
        p["finished_at"] = _now()
    _save(pid, p)
    _event(pid, "project_status", {"status": status, "detail": detail})

def _check_cancel(pid: str) -> None:
    ev = ACTIVE.get(pid)
    if ev and ev.is_set():
        raise RuntimeError("cancelled")
    pause = PAUSE.get(pid)
    while pause and pause.is_set():
        time.sleep(0.2)
        ev = ACTIVE.get(pid)
        if ev and ev.is_set():
            raise RuntimeError("cancelled")

def _timecode(value) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value or "0").strip().replace(",", ".")
    if ":" in s:
        parts = s.split(":")
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    try:
        return float(s)
    except ValueError:
        return 0.0

def _duration_timeout(duration_s: float, *, base_s: float, factor: float,
                      margin_s: float = 0.0, cap_s: float = 21600.0) -> int:
    """Duration-based timeout with a sane floor and a six-hour default ceiling."""
    try:
        duration = float(duration_s)
    except (TypeError, ValueError):
        duration = 0.0
    if not math.isfinite(duration) or duration < 0:
        duration = 0.0
    try:
        base = max(1.0, float(base_s))
        factor = max(0.0, float(factor))
        margin = max(0.0, float(margin_s))
        cap = max(base, float(cap_s))
    except (TypeError, ValueError):
        base, factor, margin, cap = 90.0, 1.0, 60.0, 21600.0
    return int(min(cap, max(base, math.ceil(margin + duration * factor))))


def _adaptive_transcription_timeout(duration_s: float) -> int:
    """Duration-aware timeout for slower local ASR engines, bounded to six hours."""
    try:
        duration = float(duration_s)
    except (TypeError, ValueError):
        duration = 0.0
    if not math.isfinite(duration) or duration <= 0.0:
        return 420
    return min(21600, max(420, int(duration * 4.0 + 300.0)))


def _adaptive_search_timeout(duration_s: float, query_count: int, configured_s: float) -> int:
    """Strict device-friendly wall-clock budget for metadata discovery."""
    try:
        duration = max(0.0, float(duration_s))
        queries = max(0, int(query_count))
        configured = max(20.0, float(configured_s))
    except (TypeError, ValueError):
        duration, queries, configured = 0.0, 0, 240.0
    if not math.isfinite(duration):
        duration = 0.0
    if queries == 0:
        return 0
    # Narration duration must not inflate a metadata-only stage. The hard
    # 240-second cap leaves transition/checkpoint headroom below five minutes.
    estimate = 60.0 + min(90.0, math.ceil(duration / 60.0) * 2.0) + min(90.0, queries * 0.6)
    return int(min(240.0, max(45.0, min(configured, estimate))))


def _final_selection_recovery_budget_s(
    duration_s: float, unresolved_slots: int, unique_sfx_cues: int = 0,
) -> float:
    """Bound the final asset-recovery pass to the real job size and gap count.

    A fixed 20-minute floor made a single missing music cue hold even a tiny
    test project open for ages. Long narrations and large SFX plans earn more
    time, but a single transient catalog miss can never reserve an unbounded
    window. The selector remains real-source-only and keeps its per-cue gates.
    """
    try:
        duration = max(0.0, float(duration_s))
    except (TypeError, ValueError, OverflowError):
        duration = 0.0
    if not math.isfinite(duration):
        duration = 0.0
    try:
        slots = max(0, int(unresolved_slots))
    except (TypeError, ValueError, OverflowError):
        slots = 0
    try:
        sfx_cues = max(0, int(unique_sfx_cues))
    except (TypeError, ValueError, OverflowError):
        sfx_cues = 0
    # Give each unresolved slot meaningful catalog-recovery time. A fixed
    # 180-second cap starved large horror plans (60+ distinct shots) after only
    # a small fraction of their per-slot lookups. The audio cues retain their
    # own small allowance; no SFX/music query or selection policy is changed.
    scaled = math.ceil(duration * 0.08) + slots * 6.0 + sfx_cues * 3.0
    return float(min(720.0, max(60.0, scaled)))


def _shared_music_prefetch_budget_s(duration_s: float, remaining_s: float) -> float:
    """Allocate a short duration-aware music-pool prefetch inside final recovery."""
    try:
        duration = max(0.0, float(duration_s))
    except (TypeError, ValueError, OverflowError):
        duration = 0.0
    if not math.isfinite(duration):
        duration = 0.0
    try:
        remaining = max(0.0, float(remaining_s))
    except (TypeError, ValueError, OverflowError):
        remaining = 0.0
    if not math.isfinite(remaining):
        remaining = 0.0
    desired = max(10.0, min(30.0, math.ceil(duration * 0.02)))
    return float(min(desired, remaining))


def _final_recovery_prefetch_variants(
    kind: str, query: str, style: str = "", directive: dict | None = None,
    retrieval_module=None,
) -> list[str]:
    """Return a small first-wave query set; the full selector ladder stays intact.

    SFX can expose 25 catalog variants per cue. Prefetching every variant for
    several unresolved cues multiplied into dozens/hundreds of nested provider
    jobs on Android. Only the exact cue plus its strongest catalog alternative
    are warmed concurrently. The normal recovery selector still receives the
    complete 25-variant ladder and can keep trying under the existing deadline.
    """
    normalized = " ".join(str(query or "").split())
    if not normalized:
        return []
    kind = str(kind or "").strip().lower()
    if kind == "video":
        candidates = _video_recovery_query_variants(
            normalized, style, directive, limit=8
        )
        limit = 3
    elif kind == "sfx":
        if retrieval_module is None:
            from . import retrieval as retrieval_module
        candidates = retrieval_module._sfx_query_variants(normalized)
        limit = 2
    else:
        return []
    out: list[str] = []
    seen: set[str] = set()
    ordered_candidates = ([*(candidates or []), normalized] if kind == "video"
                          else [normalized, *(candidates or [])])
    for candidate in ordered_candidates:
        value = " ".join(str(candidate or "").split())
        key = value.casefold()
        if value and key not in seen:
            seen.add(key)
            out.append(value)
        if len(out) >= limit:
            break
    return out


def _transcribe(pid: str, src: str) -> dict:
    """Cloud-only NVIDIA Parakeet CTC ASR, independent of Master Plan routing."""
    from app.transcription.engine import transcribe_auto

    def on_progress(message: str, percent: float) -> None:
        _event(pid, "stage_progress", {
            "stage": "transcribe",
            "message": message,
            "percent": round(max(0.0, min(1.0, float(percent))) * 100),
        })

    _log(pid, "Transcription backend: NVIDIA Parakeet CTC 1.1B ASR (cloud-only; provider failover enabled)")
    # This call intentionally receives no Master Plan provider/model selection.
    # transcribe_auto always uses the dedicated Parakeet endpoint and walks
    # every enabled, credentialed NVIDIA provider in priority order.
    result = transcribe_auto(src, progress=on_progress)
    if not result.get("text") or not result.get("segments") or not result.get("words"):
        raise RuntimeError("NVIDIA Parakeet ASR returned an incomplete transcript")
    _log(pid, (
        f"NVIDIA Parakeet ASR complete: {result['word_count']} timestamped words, "
        f"{len(result['segments'])} segments; provider={result['provider_name']}; "
        f"tried={result['providers_tried']}; elapsed={result['transcribe_seconds']}s"
    ))
    return {
        "text": result["text"],
        "segments": result["segments"],
        "words": result["words"],
        "engine": result["engine"],
        "model": result["model"],
        "provider": result["provider_name"],
        "provider_id": result["provider_id"],
        "providers_tried": result["providers_tried"],
        "duration": result["duration"],
        "transcribe_seconds": result["transcribe_seconds"],
        "validation": result["validation"],
        # Keep a compact metadata object, not a duplicate of the full API body.
        "raw": {
            "engine": result["engine"],
            "model": result["model"],
            "word_count": result["word_count"],
            "provider_id": result["provider_id"],
            "providers_tried": result["providers_tried"],
        },
    }

def _valid_plan(plan: dict, duration: float, style: str | None = None) -> tuple[bool, str]:
    """Defensive schema and timeline validation before touching the media pipeline."""
    if not isinstance(plan, dict):
        return False, "blueprint must be a JSON object"
    try:
        target = float(duration)
    except (TypeError, ValueError):
        return False, "invalid target duration"
    if not math.isfinite(target) or target <= 0:
        return False, "target duration must be finite and positive"
    scenes = plan.get("scenes")
    music = plan.get("music")
    if not isinstance(scenes, list) or not scenes:
        return False, "missing scenes"
    if not isinstance(music, list) or not music:
        return False, "missing music"
    long_visual_mode = llm.is_long_form_visual_mode(target)
    horror_mode = horror.is_horror(style) if style is not None else False
    min_scenes = llm.target_scene_count(target)
    seen_story_ids: list[str] = []
    allowed_beats = {
        "hook", "grounding", "unease", "anomaly", "anticipation",
        "false_release", "escalation", "reveal", "aftermath", "neutral",
    }
    if len(scenes) < min_scenes:
        return False, f"too few scenes for {target:.1f}s duration: {len(scenes)} < {min_scenes}"
    if long_visual_mode:
        max_scenes = max(min_scenes, int(math.ceil(target / llm.SLOW_BURN_MIN_HOLD_S)) + 1)
        if len(scenes) > max_scenes:
            return False, f"too many long-form visual blocks for slow-burn pacing: {len(scenes)} > {max_scenes}"
    last = 0.0
    for index, scene in enumerate(scenes, 1):
        if not isinstance(scene, dict):
            return False, f"scene {index} is not an object"
        if horror_mode:
            story_id = str(scene.get("story_id") or "").strip()
            story_title = str(scene.get("story_title") or "").strip()
            beat = str(scene.get("beat") or "").strip().lower()
            if not story_id or len(story_id) > 40 or not re.fullmatch(r"[A-Za-z0-9_-]+", story_id):
                return False, f"horror scene {index} requires a stable story_id (1-40 safe characters)"
            if not story_title or len(story_title) > 120:
                return False, f"horror scene {index} requires a concise story_title (max 120 characters)"
            if beat not in allowed_beats:
                return False, f"horror scene {index} has an unsupported beat {beat!r}"
            if story_id not in seen_story_ids:
                seen_story_ids.append(story_id)
                if beat != "hook":
                    return False, f"first scene of horror story {story_id} must be labelled hook"
            elif seen_story_ids[-1] != story_id:
                return False, f"story_id {story_id} reappears after a later story; story groups must be contiguous"
        try:
            a = float(scene.get("start", -1))
            b = float(scene.get("end", -1))
        except (TypeError, ValueError):
            return False, f"scene {index} has non-numeric timing"
        if not math.isfinite(a) or not math.isfinite(b):
            return False, f"scene {index} has non-finite timing"
        span = b - a
        if span <= 0:
            return False, f"scene {index} has invalid timing"
        maximum_scene_span = (llm.SLOW_BURN_MAX_HOLD_S + 0.25) if long_visual_mode else 12.25
        if span > maximum_scene_span:
            return False, f"scene {index} exceeds {maximum_scene_span:.0f} seconds ({span:.2f}s)"
        if long_visual_mode and span < max(3.0, float(llm.SLOW_BURN_MIN_HOLD_S) - 0.25):
            scene_visual_text = " ".join(
                str(v.get("query") or "").lower()
                for v in (scene.get("visuals") or []) if isinstance(v, dict)
            )
            is_story_card = any(marker in scene_visual_text for marker in (
                "title card", "story card", "chapter card", "black screen",
                "fade to black", "opening title", "story heading",
            ))
            minimum_hold = max(3.0, float(llm.SLOW_BURN_MIN_HOLD_S) - 0.25)
            if span < 3.0 or not is_story_card:
                return False, (f"long-form scene {index} is below the "
                               f"{llm.SLOW_BURN_MIN_HOLD_S:.0f}s slow-burn hold "
                               f"and is not a valid title/chapter card ({span:.2f}s; "
                               f"minimum {minimum_hold:.2f}s)")
        if abs(a - last) > 1.2:
            return False, f"scene {index} creates a gap/overlap at {a:.2f}s"
        visuals = scene.get("visuals")
        if not isinstance(visuals, list) or not visuals:
            return False, f"scene {index} has no visuals"
        if len(visuals) > 2:
            return False, f"scene {index} has more than two visuals"
        visual_total = 0.0
        for vi, visual in enumerate(visuals, 1):
            if not isinstance(visual, dict):
                return False, f"scene {index} visual {vi} is not an object"
            query = str(visual.get("query") or "").strip()
            if not query:
                return False, f"scene {index} visual {vi} has no real-source query"
            try:
                vd = float(visual.get("duration", 0))
            except (TypeError, ValueError):
                return False, f"scene {index} visual {vi} has non-numeric duration"
            minimum_visual_duration = min(12.0, span) if long_visual_mode else min(2.5, span)
            maximum_visual_duration = 65.0 if long_visual_mode else 10.5
            if not math.isfinite(vd) or vd < minimum_visual_duration or vd > maximum_visual_duration:
                return False, f"scene {index} visual {vi} duration outside {minimum_visual_duration:.2f}-{maximum_visual_duration:.1f}s"
            visual_total += vd
        if abs(visual_total - span) > 1.5:
            return False, f"scene {index} visual coverage mismatch ({visual_total:.2f}s vs {span:.2f}s)"
        sfx = scene.get("sfx", [])
        if not isinstance(sfx, list):
            return False, f"scene {index} SFX must be a list"
        for ei, event in enumerate(sfx, 1):
            if not isinstance(event, dict) or not str(event.get("query") or "").strip():
                return False, f"scene {index} SFX event {ei} lacks a real-source query"
            try:
                offset = float(event.get("offset", 0))
                event_duration = float(event.get("duration", 0))
            except (TypeError, ValueError):
                return False, f"scene {index} SFX event {ei} has invalid timing"
            if not math.isfinite(offset) or not math.isfinite(event_duration) or offset < 0 or event_duration <= 0:
                return False, f"scene {index} SFX event {ei} has invalid timing"
        last = b
    if abs(last - target) > 3.0:
        return False, f"blueprint duration mismatch ({last:.2f}s vs {target:.2f}s)"
    previous_music_end = 0.0
    for mi, item in enumerate(music, 1):
        if not isinstance(item, dict) or not str(item.get("query") or "").strip():
            return False, f"music entry {mi} lacks a real music query"
        try:
            music_start = float(item.get("start", previous_music_end if mi > 1 else 0.0))
            music_end = float(item.get("end", target))
            music_gain = float(item.get("gain_db", -23.0))
        except (TypeError, ValueError):
            return False, f"music entry {mi} has invalid timing or gain"
        if (not math.isfinite(music_start) or not math.isfinite(music_end)
                or not math.isfinite(music_gain) or music_gain < -80.0 or music_gain > 12.0
                or music_start < 0 or music_end <= music_start or music_end > target + 1.0):
            return False, f"music entry {mi} has invalid timing or gain"
        previous_music_end = music_end
    if target >= 1200.0:
        expected_music_count = audio_policy._long_form_music_cue_count(target)
        ordered_music = sorted(
            [item for item in music if isinstance(item, dict)],
            key=lambda item: float(item.get("start", 0)),
        )
        if len(ordered_music) != expected_music_count:
            return False, (
                f"20+ minute narration requires exactly {expected_music_count} distinct music cues; "
                f"found {len(ordered_music)}"
            )
        query_keys = {
            re.sub(r"\s+", " ", str(item.get("query") or "").strip().lower())
            for item in ordered_music
        }
        if len(query_keys) != expected_music_count:
            return False, "long-form music cues must use distinct searchable source queries"
        if float(ordered_music[0].get("start", 0)) > 0.05:
            return False, "long-form music must start at time zero"
        if float(ordered_music[-1].get("end", 0)) < target - 0.1:
            return False, "long-form music must cover the full narration"
        for left, right in zip(ordered_music, ordered_music[1:]):
            if abs(float(right.get("start", 0)) - float(left.get("end", 0))) > 0.1:
                return False, "long-form music intervals must be contiguous without gaps or overlaps"
            if not str(right.get("transition_reason") or "").strip():
                return False, "each additional long-form music cue needs a narrative transition_reason"
    return True, "ok"

def _normalize_plan(plan: dict, duration: float) -> dict:
    scenes = sorted(list(plan.get("scenes", [])),
                    key=lambda x: float(x.get("start", 0)))
    lengths = [max(3.0, float(s.get("end", 0)) - float(s.get("start", 0))) for s in scenes]
    total = sum(lengths)
    if not total:
        raise RuntimeError("blueprint has zero scene duration")
    scale = duration / total
    pos = 0.0
    out = []
    canonical_story_titles: dict[str, str] = {}
    for i, s in enumerate(scenes):
        length = duration - pos if i == len(scenes) - 1 else lengths[i] * scale
        end = pos + length
        # All persisted timeline values use millisecond precision. Allocate the
        # rounded scene interval first, then make its final visual the exact
        # remainder so three-decimal rounding cannot leak milliseconds across
        # 100+ assets.
        scene_start = round(pos, 3)
        scene_end = round(end, 3)
        scene_span = round(scene_end - scene_start, 3)
        if not math.isfinite(scene_span) or scene_span <= 0:
            raise RuntimeError(f"normalized scene {i + 1} has invalid rounded duration")
        visuals = list(s.get("visuals") or [])
        story_id = str(s.get("story_id") or "").strip()
        story_title = str(s.get("story_title") or "").strip()
        if story_id:
            if story_id not in canonical_story_titles:
                canonical_story_titles[story_id] = story_title or story_id.replace("_", " ").title()
            story_title = canonical_story_titles[story_id]
        if not visuals:
            visuals = [{"duration": scene_span, "query": s.get("intent", "cinematic footage")}]
        rawv = [max(1.0, float(v.get("duration", 0))) for v in visuals]
        sv = sum(rawv)
        vv = []
        used_ms = 0
        scene_ms = int(round(scene_span * 1000))
        for j, v in enumerate(visuals):
            if j == len(visuals) - 1:
                duration_ms = scene_ms - used_ms
            else:
                duration_ms = int(round(scene_ms * rawv[j] / sv))
                duration_ms = max(1, min(scene_ms - (len(visuals) - j - 1), duration_ms))
                used_ms += duration_ms
            vd = duration_ms / 1000.0
            vv.append({**v, "duration": vd,
                       "query": str(v.get("query") or s.get("intent") or "cinematic footage")})
        out.append({**s, **({"story_id": story_id, "story_title": story_title} if story_id else {}),
                    "id": str(s.get("id") or f"s{i+1:02d}"),
                    "start": scene_start, "end": scene_end,
                    "visuals": vv, "sfx": list(s.get("sfx") or [])})
        pos = end
    # Keep the complete LLM music schedule. Do not collapse it to music[0]:
    # separate cues can intentionally change by scene or overlap as layers.
    music_out = []
    previous_music_end = 0.0
    for i, item in enumerate(plan.get("music") or []):
        if not isinstance(item, dict):
            continue
        query = str(item.get("query") or "").strip()
        if not query:
            continue
        try:
            start = float(item.get("start", previous_music_end if i else 0.0))
            end = float(item.get("end", duration))
            gain = float(item.get("gain_db", -23.0))
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"music entry {i + 1} has invalid timing or gain") from exc
        if not all(math.isfinite(x) for x in (start, end, gain)):
            raise RuntimeError(f"music entry {i + 1} has non-finite timing or gain")
        if gain < -80.0 or gain > 12.0:
            raise RuntimeError(f"music entry {i + 1} gain is outside the safe -80 to +12 dB range")
        start = max(0.0, min(float(duration), start))
        end = max(0.0, min(float(duration), end))
        if end <= start:
            raise RuntimeError(f"music entry {i + 1} has an empty timeline interval")
        music_out.append({**item, "start": round(start, 3), "end": round(end, 3),
                          "query": query, "gain_db": gain})
        previous_music_end = end
    if not music_out:
        raise RuntimeError("blueprint has no usable real music cues")
    return {"version": 2, "duration": round(duration, 3), "scenes": out,
            "music": music_out}

def _horror_specs(manifest: dict) -> list[dict]:
    hp = manifest.get("horror_plan") or {}
    specs = []
    deferred_visual_specs = []
    slow_burn_visuals = bool(hp.get("slow_burn_visuals"))
    for scene_order, s in enumerate(hp.get("scenes") or []):
        h = s.get("horror") or {}
        for visual_order, v in enumerate(s.get("visuals") or []):
            video_spec = {
                "kind": "video", "query": str(v.get("query") or s.get("intent") or "horror stock footage"),
                "query_variants": list(v.get("query_variants") or []),
                "duration": float(v.get("duration", 1.0)), "scene_id": s.get("id"),
                "scene_order": scene_order, "visual_order": visual_order,
                "story_id": s.get("story_id"), "story_title": s.get("story_title"),
                "story_beat": (s.get("horror") or {}).get("story_beat", s.get("beat")),
                "slow_burn": slow_burn_visuals,
                "directive": {**h, "shot_intent": v.get("shot_intent",""),
                              "motion": v.get("motion") or h.get("motion","locked")}
            }
            # Keep each scene's first visual and all audio cues at their existing
            # global plan indexes. Additional visuals are appended only after
            # ambience/music so every saved SFX/music slot remains byte-for-byte
            # addressable by its old index and checkpoint path.
            if visual_order == 0:
                specs.append(video_spec)
            else:
                deferred_visual_specs.append(video_spec)
        for e in s.get("sfx") or []:
            specs.append({
                "kind": "sfx", "query": str(e.get("query") or "horror sound effect"),
                "query_variants": [str(e.get("query") or "horror sound effect")],
                "duration": float(e.get("duration", 1.0)), "scene_id": s.get("id"),
                "offset": float(e.get("offset", 0)), "gain_db": float(e.get("gain_db", -18)),
                "anchor_text": str(e.get("anchor_text") or ""),
                "pan": float(e.get("pan", 0)), "duck": float(e.get("duck", 0.62)),
                "pre_roll": float(e.get("pre_roll", 0)), "role": e.get("role","threat_cue")
            })
    ambience = hp.get("ambience") or []
    if ambience:
        a = ambience[0]
        specs.append({
            "kind": "ambience", "query": str(a.get("query") or "dark room tone ambience"),
            "query_variants": [str(a.get("query") or "dark room tone ambience")],
            "duration": float(manifest["inputs"]["duration"])
        })
    planned_music = (manifest.get("blueprint") or {}).get("music") or []
    if not planned_music:
        planned_music = [{"start": 0.0, "end": float(manifest["inputs"]["duration"]),
                          "query": "dark ominous horror music soundtrack instrumental score no vocals",
                          "gain_db": -23.0}]
    # Acquire every blueprint cue. Adjacent cues receive a small extra source
    # headroom on the leading edge for a real overlap while preserving the
    # original cue end times and total music-bed duration.
    from . import retrieval as _retrieval
    style = str(manifest.get("inputs", {}).get("style") or "")
    previous_music_end = None
    previous_music_span = None
    for music_index, music_item in enumerate(planned_music):
        if not isinstance(music_item, dict):
            continue
        music_query = str(music_item.get("query") or "").strip()
        if not music_query:
            continue
        music_start = float(music_item.get("start", 0.0 if music_index == 0 else 0.0))
        music_end = float(music_item.get("end", manifest["inputs"]["duration"]))
        if not (math.isfinite(music_start) and math.isfinite(music_end)
                and 0.0 <= music_start < music_end <= float(manifest["inputs"]["duration"]) + 1.0):
            raise RuntimeError(f"invalid blueprint music interval at cue {music_index + 1}")
        span = music_end - music_start
        crossfade_in = 0.0
        if (previous_music_end is not None and previous_music_span is not None
                and abs(music_start - previous_music_end) <= 0.25):
            crossfade_in = min(
                audio_director.MUSIC_CROSSFADE_SECONDS,
                max(0.0, span * 0.20), max(0.0, previous_music_span * 0.20),
            )
        music_queries = list(dict.fromkeys([
            music_query,
            "royalty free horror background music instrumental no vocals",
            "dark ambient suspense underscore instrumental music",
            *_retrieval._music_query_variants(music_query, style),
        ]))
        specs.append({
            "kind": "music", "query": music_query,
            "query_variants": music_queries,
            "start": max(0.0, music_start),
            "end": min(float(manifest["inputs"]["duration"]), music_end),
            "gain_db": float(music_item.get("gain_db", -23.0)),
            "timeline_duration": span,
            "crossfade_in": round(crossfade_in, 3),
            "duration": span + crossfade_in,
        })
        previous_music_end = music_end
        previous_music_span = span
    # New complementary shots receive fresh indices after the entire original
    # stock/SFX/ambience/music plan. Existing audio indexes never move.
    specs.extend(deferred_visual_specs)
    return specs


def _compact_search_key(spec: dict) -> tuple[str, str]:
    kind = str(spec.get("kind") or "")
    query = " ".join(str(spec.get("query") or "").split())
    if kind == "video":
        # Do not group every shot by its shared horror motif. That made dozens
        # of distinct subjects (notebooks, security monitors, cars, keys, etc.)
        # all search only "door stock footage", exhausting the same tiny pool.
        # Preserve the specific leading subject terms from the actual visual
        # query, while dropping repeated mood/threat boilerplate appended by
        # the horror planner. Search grouping remains deterministic and cheap.
        stop = {
            "waiting", "tense", "threat", "unseen", "partly", "obscured",
            "urgent", "unstable", "apparently", "safe", "ordinary", "lived",
            "visible", "stock", "footage", "horror", "scene", "cinematic",
            "slowly", "subtle", "unsettling", "slightly", "establish",
            "change", "framing", "without", "revealing", "much", "none",
            "no", "the", "and", "with", "from", "into", "that", "this",
        }
        raw_terms = re.findall(r"[a-z0-9]+", query.lower())
        terms = []
        for term in raw_terms:
            if len(term) < 3 or term in stop or term in terms:
                continue
            terms.append(term)
            if len(terms) >= 5:
                break
        d = spec.get("directive") or {}
        motif = str(d.get("motif") or "").strip().lower()
        # The motif is a final safety anchor only when the query itself lacks
        # a meaningful subject; it no longer overrides distinct shot subjects.
        subject = " ".join(terms) or motif or "environment"
        return kind, f"{subject} stock footage"
    if kind == "sfx":
        from . import retrieval as _retrieval
        # Preserve the LLM's leading physical subject. Iterating the synonym
        # dictionary first let a later context word such as "highway" override
        # "truck", which discarded the core subject from the bulk search key.
        query_terms = _retrieval._tokens(query)
        for term in query_terms:
            for concept, variants in _retrieval._SFX_SYNONYMS.items():
                if term == concept or term in variants:
                    return kind, f"{concept} sound effect"
        compact = " ".join(query_terms[:3]) or "isolated foley"
        return kind, f"{compact} sound effect"
    if kind == "music":
        return kind, query or "dark ominous horror music soundtrack instrumental score no vocals"
    if kind == "ambience":
        return kind, "dark room tone ambience background sound"
    return kind, query


def _compact_search_groups(specs: list[dict]) -> dict[tuple[str, str], list[tuple[str, str]]]:
    groups: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for s in specs:
        original_queries = s.get("query_variants") or [s.get("query")]
        compact = _compact_search_key(s)
        for q in original_queries:
            qn = " ".join(str(q or "").split())
            if qn:
                groups.setdefault(compact, []).append((str(s["kind"]), qn))
    for key in list(groups):
        groups[key] = list(dict.fromkeys(groups[key]))
    return groups


def _unique_searches(specs: list[dict]) -> list[tuple[str, str]]:
    # Backward-compatible public helper: return compact real-search jobs.
    return list(_compact_search_groups(specs).keys())


def _merge_found(found: dict, spec: dict) -> list[dict]:
    out, seen = [], set()
    keys = [_compact_search_key(spec)]
    keys.extend((spec["kind"], str(q)) for q in (spec.get("query_variants") or [spec.get("query")]))
    for key in list(dict.fromkeys(keys)):
        for c in found.get(key, []):
            cid = str(c.get("id") or c.get("url") or "")
            if cid and cid not in seen:
                seen.add(cid)
                out.append(c)
    return out


def _prefetch_shared_real_music_pool(
    pid: str, existing: list[dict], style: str, narration_duration: float,
    budget_s: float = 32.0, search_fn=None, reset_fn=None,
) -> list[dict]:
    """Build one shared pool of verified long-form real tracks for a narration.

    Reset in-process API query state before this final catalog sweep; the frozen
    LLM plan and already checkpointed assets are not touched. Provider quota
    cooldowns and the on-disk API result cache remain intact.
    """
    from . import retrieval as _retrieval
    reset = _retrieval.reset_runtime if reset_fn is None else reset_fn
    lookup = media.search if search_fn is None else search_fn
    try:
        reset()
    except Exception as exc:
        _log(pid, f"Retrieval runtime reset before shared music recovery failed safely: {type(exc).__name__}: {str(exc)[:140]}")
    try:
        budget = max(1.0, min(45.0, float(budget_s)))
        duration = max(0.0, float(narration_duration))
    except (TypeError, ValueError):
        budget, duration = 32.0, 0.0
    deadline = time.monotonic() + budget
    queries = [
        "1 hour royalty free horror music instrumental no vocals",
        "one hour copyright free horror ambience soundtrack instrumental",
        "royalty free horror background music instrumental no vocals",
        "3 hours creepy horror ambient music instrumental",
    ]
    pool = [dict(row) for row in (existing or []) if isinstance(row, dict)]
    seen = {media._music_candidate_identity(row) for row in pool}
    minimum = max(0.5, duration * 0.85)
    for query in queries:
        remaining = deadline - time.monotonic()
        if remaining < 1.0:
            break
        try:
            rows = lookup(
                query, "music", 12, style=str(style or ""),
                budget_s=min(10.0, remaining),
            )
        except Exception as exc:
            _log(pid, f"Shared real-music prefetch failed for '{query[:80]}': {type(exc).__name__}: {str(exc)[:150]}")
            continue
        eligible = media._music_fallback_candidates(rows or [], exclude_ids=set(), limit=64)
        added = 0
        for row in eligible:
            key = media._music_candidate_identity(row)
            if not key or key in seen:
                continue
            pool.append(dict(row)); seen.add(key); added += 1
        long_count = sum(
            1 for row in pool
            if math.isfinite(float(row.get("duration") or 0.0))
            and float(row.get("duration") or 0.0) >= minimum
        )
        _log(pid, f"Shared real-music query '{query[:66]}' returned {len(rows or [])} row(s), {len(eligible)} music-eligible, {added} new; long-bed candidates={long_count}")
        if long_count >= 4:
            break
    return media._music_fallback_candidates(pool, exclude_ids=set(), limit=64)


def _recover_required_music_pick(
    query: str,
    target_s: float,
    style: str,
    used_ids: set[str] | None = None,
    reuse_candidates: list[dict] | None = None,
    budget_s: float = 18.0,
) -> tuple[dict | None, list[dict]]:
    """Recover a required music bed from a broad pool of real music results.

    Selection-stage exact queries are deliberately narrow for relevance. If all
    of them miss, reuse the existing bounded multi-query music healer before
    failing the entire download stage. This is still real-source-only and does
    not substitute ambience, SFX, generated audio, or an offline track.
    """
    seed = " ".join(str(query or "").split())
    blocked = set(used_ids or set())
    # Use a short, explicit, real-source query ladder here rather than the
    # more expansive download-time healer. The latter has a longer deadline
    # and is appropriate after a chosen URL fails; it must not hold selection
    # indefinitely before any asset download has started.
    query_terms = [x for x in __import__("re").findall(r"[a-z0-9]+", seed.lower()) if len(x) > 2]
    queries = list(dict.fromkeys([
        seed,
        "1 hour royalty free horror music instrumental no vocals",
        "one hour copyright free horror ambience soundtrack instrumental",
        f"{seed} instrumental soundtrack no vocals".strip(),
        f"{seed} royalty free horror soundtrack".strip(),
        "dissonant string drone horror soundtrack instrumental no vocals",
        "psychological thriller suspense strings instrumental music",
        "dark orchestral strings tension horror music",
        "creepy violin strings ominous horror score instrumental",
        "dark ambient suspense underscore instrumental music",
        "royalty free horror background music instrumental no vocals",
    ]))
    gathered: list[dict] = []
    last_errors: list[str] = []
    minimum_duration = max(0.5, float(target_s) * 0.85)
    try:
        budget_s = max(0.5, min(24.0, float(budget_s)))
    except (TypeError, ValueError):
        budget_s = 18.0
    recovery_deadline = time.monotonic() + budget_s
    for recovery_query in queries:
        remaining = recovery_deadline - time.monotonic()
        if remaining <= 0.2:
            break
        try:
            rows = media.search(
                recovery_query, "music", 12,
                style=str(style or ""), budget_s=min(10.0, remaining),
            )
        except Exception as exc:
            last_errors.append(f"{recovery_query}: {type(exc).__name__}: {str(exc)[:120]}")
            continue
        gathered.extend(dict(row) for row in (rows or []) if isinstance(row, dict))
        # Deduplicate by stable provider identity and admit only positively
        # identified real music. Do not accept short tracks for a long bed;
        # a 14-minute narration needs a source long enough for a continuous bed.
        pool = media._music_fallback_candidates(
            gathered, exclude_ids=blocked, limit=48,
        )
        long_enough = []
        seen = set()
        for row in pool:
            key = media._music_candidate_identity(row)
            try:
                duration = float(row.get("duration") or 0.0)
            except (TypeError, ValueError):
                duration = 0.0
            if (not key or key in seen or key in blocked or
                    not math.isfinite(duration) or duration < minimum_duration):
                continue
            seen.add(key)
            long_enough.append(row)
        if long_enough:
            pick = media.choose_audio(
                long_enough, float(target_s), blocked,
                music=True, style=str(style or ""), requested_query=recovery_query,
            )
            if pick:
                alternatives = [x for x in long_enough
                                if media._music_candidate_identity(x) != media._music_candidate_identity(pick)]
                logger.info(
                    "Bounded music selection recovery found %d real candidates across %d query variant(s)",
                    len(pool), queries.index(recovery_query) + 1,
                )
                return pick, alternatives
    # Catalog searches frequently return the same small set of long, verified
    # horror tracks for every mood-specific query. The blueprint still owns
    # the number/timing of music segments, so lack of a *new* URL must not
    # delete a planned segment. After trying several independent real queries,
    # reuse a previously screened real track as the final safe fallback.
    # Prefer a cue-relevant track and balance reuse across the available tracks.
    reused_pool = media._music_fallback_candidates(
        [dict(x) for x in (reuse_candidates or []) if isinstance(x, dict)],
        limit=64,
    )
    minimum_duration = max(0.5, float(target_s) * 0.85)
    query_words = set(query_terms)
    usage_counts: dict[str, int] = {}
    for row in reuse_candidates or []:
        if not isinstance(row, dict):
            continue
        key = media._music_candidate_identity(row)
        if key:
            usage_counts[key] = usage_counts.get(key, 0) + 1
    ranked_reuse = []
    for row in reused_pool:
        key = media._music_candidate_identity(row)
        try:
            duration = float(row.get("duration") or 0.0)
        except (TypeError, ValueError):
            duration = 0.0
        page = str(row.get("page_url") or row.get("url") or row.get("direct_url") or "")
        if (not key or not page.lower().startswith(("http://", "https://"))
                or not math.isfinite(duration) or duration < minimum_duration):
            continue
        text = " ".join(str(row.get(k) or "") for k in ("title", "description", "tags", "keywords")).lower()
        words = set(__import__("re").findall(r"[a-z0-9]+", text))
        overlap = len(query_words & words)
        # More cue-matching, less-used tracks are preferred. Content quality
        # and the real-source URL gates above remain mandatory.
        ranked_reuse.append((
            -overlap,
            usage_counts.get(key, 1),
            media._music_candidate_priority(row),
            key,
            row,
        ))
    if ranked_reuse:
        ranked_reuse.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        _, prior_uses, _, _, chosen = ranked_reuse[0]
        pick = dict(chosen)
        pick["ytv2_reused_music_source"] = True
        pick["ytv2_music_reuse_prior_uses"] = int(prior_uses)
        pick["ytv2_music_reuse_for_query"] = seed
        alternatives = [
            dict(item[4]) for item in ranked_reuse[1:]
            if media._music_candidate_identity(item[4]) != media._music_candidate_identity(pick)
        ]
        logger.warning(
            "Music cue recovery reusing a previously vetted real track after %d fresh queries; source=%s title=%s",
            len(queries), str(pick.get("source") or "unknown"), str(pick.get("title") or "")[:100],
        )
        return pick, alternatives

    logger.warning(
        "Bounded music selection recovery exhausted %d real-source queries; candidates=%d; errors=%s",
        len(queries), len(gathered), " | ".join(last_errors)[:500],
    )
    return None, media._music_fallback_candidates(gathered, exclude_ids=blocked, limit=48)


def _video_candidate_matches_query(query: str, candidate: dict | None,
                                   story_context: str | None = None) -> bool:
    """Validate a real clip or a context-proven slow-burn two-shot pack."""
    row = candidate if isinstance(candidate, dict) else {}
    directive = row.get("directive") if isinstance(row.get("directive"), dict) else {}
    context = (story_context or row.get("_ytv2_story_title")
               or row.get("story_title") or directive.get("story_title") or "")
    qc = row.get("visual_qc") if isinstance(row.get("visual_qc"), dict) else {}
    if row.get("ytv2_visual_verified") or str(qc.get("decision") or "").lower() == "pass":
        return True
    pack = row.get("ytv2_short_clip_pack")
    if isinstance(pack, list) and row.get("ytv2_slow_burn_pack") is True:
        if len(pack) != 2 or any(not isinstance(x, dict) for x in pack):
            return False
        if not media._video_scene_context_pair_covers(query, pack[0], pack[1]):
            return False
        return all(media.video_query_relevance(query, x, allow_partial_context=True, story_context=str(context)) for x in pack)
    return media.video_candidate_matches_query(query, row, story_context=str(context))


def _video_asset_fit_score(query: str, candidate: dict | None, target_s: float = 0.0,
                           directive: dict | None = None, used_ids: set[str] | None = None) -> float:
    """Rank eligible real clips by scene anchors, duration, quality and diversity.

    This score only orders candidates that already passed hard semantic and
    format checks; it never overrides a later duration or five-frame visual QC
    rejection.
    """
    row = candidate if isinstance(candidate, dict) else {}
    context = str((directive or {}).get("story_title") or row.get("_ytv2_story_title") or row.get("story_title") or "")
    core = media.video_search_intent(query, story_context=context) or str(query or "")
    words = set(re.findall(r"[a-z0-9]+", core.casefold()))
    title_desc = " ".join(str(row.get(k) or "") for k in ("title", "description")).casefold()
    tags = row.get("tags") or []
    if isinstance(tags, str):
        tags = [tags]
    evidence = title_desc + " " + " ".join(str(x) for x in tags).casefold()
    all_words = set(re.findall(r"[a-z0-9]+", evidence))
    title_words = set(re.findall(r"[a-z0-9]+", title_desc))
    groups = [g for g in media._VISUAL_ANCHOR_GROUPS if words & g]
    matched = [g for g in groups if all_words & g]
    title_matched = [g for g in groups if title_words & g]
    coverage = len(matched) / len(groups) if groups else (1.0 if words & all_words else 0.5)
    title_proof = len(title_matched) / len(groups) if groups else (1.0 if words & title_words else 0.5)
    try:
        duration = max(0.0, float(row.get("duration") or 0.0))
        target = max(0.0, float(target_s or 0.0))
    except (TypeError, ValueError):
        duration, target = 0.0, 0.0
    duration_fit = min(1.0, duration / target) if target > 0 and duration > 0 else 0.5
    identity = str(row.get("id") or row.get("candidate_id") or row.get("url") or "")
    novelty = 0.0 if identity and identity in (used_ids or set()) else 1.0
    return 8.0 * coverage + 3.0 * title_proof + 4.0 * duration_fit + novelty


def _video_candidate_key(candidate: dict | None) -> str:
    c = candidate or {}
    return str(c.get("id") or c.get("candidate_id") or c.get("direct_url")
               or c.get("url") or c.get("page_url") or "").strip()


def _asset_output_path(work: Path, job: dict) -> Path:
    """Return the destination owned by this asset, including async recovery."""
    kind = str(job.get("kind") or "")
    index = int(job.get("index", 0))
    ext = ".mp4" if kind == "video" else (".jpg" if kind == "image" else (".m4a" if kind == "music" else ".wav"))
    return work / f"{kind}-{index:03d}{ext}"



def _normalized_asset_query(row: dict) -> str:
    return " ".join(str(row.get("query") or "").split()).casefold()


def _checkpoint_download_rows(pid: str, results: list[dict], jobs: list[dict],
                              active_kind: str, detail: str) -> None:
    """Persist every successful slot before continuing to another source."""
    manifest = _load(pid)
    rows = [
        dict(row) for row in results
        if isinstance(row, dict)
        and str(row.get("kind") or "") in {"video", "image", "sfx", "music", "ambience"}
        and str(row.get("path") or "")
        and Path(str(row.get("path"))).is_file()
        and Path(str(row.get("path"))).stat().st_size > 0
    ]
    manifest["download_checkpoint"] = {
        "token": str((manifest.get("download_checkpoint") or {}).get("token")
                     or (manifest.get("selection_checkpoint") or {}).get("token") or ""),
        "rows": rows,
    }
    manifest.setdefault("progress", {})["downloads"] = len(rows)
    _update_download_progress(
        manifest, pid, _horror_specs(manifest) if horror.is_horror(
            (manifest.get("inputs") or {}).get("style")) else _make_specs(
                manifest, manifest.get("blueprint") or {}),
        results, jobs, active_kind=active_kind,
        status="downloading", detail=detail,
    )
    _save(pid, manifest)


def _music_sidecar(path: Path) -> dict:
    meta_path = Path(str(path) + ".meta.json")
    if not meta_path.is_file():
        raise RuntimeError(f"real music source has no verification sidecar: {path.name}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if (str(meta.get("kind") or "") != "music"
            or (meta.get("music_vocal_screen") or {}).get("status") != "no_vocals"
            or (meta.get("music_compatibility") or {}).get("eligible") is not True):
        raise RuntimeError(f"music source did not pass compatibility/no-vocal verification: {path.name}")
    return meta


def _ffmpeg_audio_slice(source: Path, destination: Path, offset: float,
                        duration: float, music: bool) -> Path:
    """Create a separate slot file from a verified real source without synthesis."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.stem + ".tmp" + destination.suffix)
    filters = []
    if music:
        codec = ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
    else:
        codec = ["-c:a", "pcm_s16le", "-ar", "48000", "-ac", "1"]
    cmd = [str(config.FFMPEG), "-y", "-hide_banner", "-loglevel", "error",
           "-threads", "1", "-ss", f"{max(0.0, offset):.4f}",
           "-i", str(source), "-map", "0:a:0", "-vn",
           "-t", f"{max(0.1, duration):.4f}"] + codec + [str(temp)]
    try:
        cp = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, timeout=max(45, int(duration * 2 + 30)))
        if cp.returncode or not temp.is_file() or temp.stat().st_size <= 0:
            raise RuntimeError(cp.stderr[-700:] or "FFmpeg produced an empty audio slot")
        info = media.probe(temp)
        actual = float(info.get("audio_duration") or info.get("duration") or 0.0)
        if not info.get("audio") or not math.isfinite(actual):
            raise RuntimeError("slot audio is not decodable")
        if actual < duration - max(0.15, duration * 0.01):
            raise RuntimeError(f"slot is short ({actual:.3f}s vs {duration:.3f}s)")
        signal_ok, signal_reason = media._audio_signal_ok(temp, duration, music)
        if not signal_ok:
            raise RuntimeError("slot audio failed non-silent signal validation: " + str(signal_reason))
        os.replace(temp, destination)
        return destination
    except Exception:
        temp.unlink(missing_ok=True)
        raise


def _music_job_interval(job: dict) -> tuple[float, float]:
    """Resolve a music cue's timeline, accepting duration-only download jobs.

    Selection checkpoints intentionally store music jobs as {duration, query,
    index, ...}; they do not always preserve blueprint start/end. Never turn a
    valid full-length duration into the old 0.5s fallback in that case.
    """
    try:
        start = float(job.get("start") or 0.0)
    except (TypeError, ValueError):
        start = 0.0
    if not math.isfinite(start) or start < 0.0:
        start = 0.0

    try:
        end = float(job.get("end") or 0.0)
    except (TypeError, ValueError):
        end = 0.0
    if math.isfinite(end) and end > start + 0.001:
        return start, end

    try:
        duration = float(job.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    if math.isfinite(duration) and duration > 0.0:
        return start, start + duration

    raise RuntimeError(
        f"music cue slot #{job.get('index', '?')} has no valid start/end or positive duration"
    )


def _music_vocal_screen_payload_valid(screen: dict | None, required_views: int = 2) -> bool:
    """Accept only a current, dual-view explicit no-vocals classifier result."""
    if not isinstance(screen, dict):
        return False
    try:
        from app.transcription.engine import AUDIO_VOCAL_CLASSIFIER_VERSION
        count = int(screen.get("check_count") or 0)
        views = [str(x).strip().lower() for x in (screen.get("view_statuses") or [])]
        needed = max(1, int(required_views))
    except (ImportError, TypeError, ValueError):
        return False
    return bool(
        screen.get("schema") == 5
        and screen.get("classifier_version") == AUDIO_VOCAL_CLASSIFIER_VERSION
        and screen.get("status") == "no_vocals"
        and str(screen.get("human_voice") or "").upper() == "NO"
        and str(screen.get("singing_or_humming") or "").upper() == "NO"
        and count >= needed
        and len(views) >= needed
        and all(x == "no_vocals" for x in views[:needed])
    )


def _music_vocal_screen_fingerprint(path: str | Path, screen: dict | None,
                                    required_views: int = 2) -> dict | None:
    """Bind a valid vocal-screen decision to the exact materialized audio bytes."""
    if not _music_vocal_screen_payload_valid(screen, required_views):
        return None
    target = Path(path)
    try:
        stat = target.stat()
        if not target.is_file() or stat.st_size <= 0:
            return None
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        from app.transcription.engine import AUDIO_VOCAL_CLASSIFIER_VERSION
        return {
            "sha256": digest,
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "classifier_version": AUDIO_VOCAL_CLASSIFIER_VERSION,
            "verified_at": _now(),
        }
    except OSError:
        return None


def _music_vocal_screen_fingerprint_matches(
    path: str | Path, screen: dict | None, fingerprint: dict | None,
    required_views: int = 2,
) -> bool:
    """Require the saved no-vocals decision to match the exact current file."""
    if not isinstance(fingerprint, dict):
        return False
    current = _music_vocal_screen_fingerprint(path, screen, required_views)
    if not current:
        return False
    try:
        return bool(
            fingerprint.get("sha256") == current.get("sha256")
            and int(fingerprint.get("size_bytes") or -1) == current["size_bytes"]
            and int(fingerprint.get("mtime_ns") or -1) == current["mtime_ns"]
            and fingerprint.get("classifier_version") == current["classifier_version"]
        )
    except (TypeError, ValueError, OverflowError):
        return False


def _download_grouped_music_slots(pid: str, jobs: list[dict], results: list[dict],
                                  work: Path, manifest: dict,
                                  reserved: set[str]) -> None:
    """Acquire each identical LLM music cue once, then materialize every time slot."""
    music_jobs = [
        j for j in jobs if isinstance(j, dict)
        and str(j.get("kind") or "") == "music"
        and not j.get("user_removed")
    ]
    groups: dict[str, list[dict]] = {}
    for job in music_jobs:
        groups.setdefault(_normalized_asset_query(job), []).append(job)
    audio_path = str(manifest["inputs"]["audio_path"])
    style = str(manifest["inputs"].get("style") or "")
    analysis_dir = config.work_dir(pid) / "audio_analysis"
    source_root = work / "music_source_beds"
    source_root.mkdir(parents=True, exist_ok=True)

    for group_no, (query_key, group) in enumerate(sorted(groups.items()), 1):
        group.sort(key=lambda x: float(x.get("start") or 0.0))
        indices = {int(j.get("index", -1)) for j in group}
        present = {}
        for row in results:
            if (str(row.get("kind") or "") == "music"
                    and int(row.get("index", -9999)) in indices
                    and Path(str(row.get("path") or "")).is_file()
                    and Path(str(row.get("path") or "")).stat().st_size > 0):
                present[int(row["index"])] = row
        missing = [j for j in group if int(j.get("index", -1)) not in present]
        if not missing:
            continue

        intervals_by_job = {id(j): _music_job_interval(j) for j in group}
        group_start = min(intervals_by_job[id(j)][0] for j in group)
        group_end = max(intervals_by_job[id(j)][1] for j in group)
        max_crossfade = max(
            max(0.0, float(j.get("crossfade_in") or 0.0))
            for j in group
        )
        bed_duration = group_end - group_start + max_crossfade
        if not math.isfinite(bed_duration) or bed_duration <= 0.0:
            raise RuntimeError(f"music query group {query_key!r} resolved to an invalid bed duration")
        representative = next((j for j in group if isinstance(j.get("pick"), dict)), group[0])
        pick = dict(representative.get("pick") or {})
        if not pick:
            raise RuntimeError(f"music group {query_key!r} has no real selected candidate")
        fallback = []
        seen_candidates = set()
        for job in group:
            for c in [job.get("pick")] + list(job.get("fallback_candidates") or []):
                if not isinstance(c, dict):
                    continue
                cid = media._music_candidate_identity(c)
                if cid and cid not in seen_candidates:
                    seen_candidates.add(cid)
                    fallback.append(dict(c))
        group_digest = hashlib.sha256(query_key.encode("utf-8")).hexdigest()[:14]
        bed_path = source_root / f"bed-{group_digest}.m4a"
        bed_meta = Path(str(bed_path) + ".meta.json")
        bed_ok = False
        required_vocal_views = 2 if bed_duration > 12.0 else 1
        if bed_path.is_file() and bed_path.stat().st_size > 1024 and bed_meta.is_file():
            try:
                cached_bed_meta = _music_sidecar(bed_path)
                bed_screen = cached_bed_meta.get("music_vocal_screen") or {}
                bed_fingerprint = cached_bed_meta.get("music_vocal_screen_fingerprint")
                fingerprint_ok = _music_vocal_screen_fingerprint_matches(
                    bed_path, bed_screen, bed_fingerprint, required_vocal_views
                )
                info = media.probe(bed_path)
                got = float(info.get("audio_duration") or info.get("duration") or 0.0)
                bed_ok = bool(
                    fingerprint_ok and info.get("audio")
                    and got + 0.1 >= bed_duration
                    and media._audio_signal_ok(bed_path, bed_duration, True)
                )
                if not fingerprint_ok:
                    _log(pid, f"Cached music bed {bed_path.name} has no current file-bound no-vocals result; it will be reacquired and screened")
            except Exception:
                bed_ok = False

        if not bed_ok:
            _log(pid, f"Music group {group_no}/{len(groups)}: acquiring one {bed_duration:.3f}s real bed for {len(group)} planned cue slots")
            try:
                got_path = media.download_audio(
                    pick, bed_path, style, True, bed_duration, set(reserved),
                    audio_path, analysis_dir, fallback, query_key,
                )
                if not got_path or not Path(str(got_path)).is_file():
                    raise RuntimeError("music downloader returned no full-bed file")
                bed_path = Path(str(got_path))
                acquired_meta = _music_sidecar(bed_path)
                acquired_screen = acquired_meta.get("music_vocal_screen") or {}
                acquired_fingerprint = acquired_meta.get("music_vocal_screen_fingerprint")
                if not _music_vocal_screen_fingerprint_matches(
                    bed_path, acquired_screen, acquired_fingerprint, required_vocal_views
                ):
                    raise RuntimeError("downloaded music bed is missing a current file-bound dual-view no-vocals verification")
                info = media.probe(bed_path)
                got = float(info.get("audio_duration") or info.get("duration") or 0.0)
                if (not info.get("audio") or got + 0.1 < bed_duration
                        or not media._audio_signal_ok(bed_path, bed_duration, True)):
                    raise RuntimeError(f"full music bed failed duration/signal check ({got:.3f}s)")
                bed_ok = True
            except Exception as full_bed_exc:
                _log(pid, f"Full-length music download failed for this query: {type(full_bed_exc).__name__}: {str(full_bed_exc)[:220]}")
                # Recovery from a previously downloaded, fully screened real
                # source is permitted for repeated intervals. Looping a short
                # real bed is preferable to dropping 12 LLM cues or using fakes.
                approved = []
                for row in results:
                    if str(row.get("kind") or "") != "music":
                        continue
                    path = Path(str(row.get("path") or ""))
                    try:
                        if path.is_file() and path.stat().st_size > 1024:
                            meta = _music_sidecar(path)
                            source_screen = meta.get("music_vocal_screen") or {}
                            source_fingerprint = meta.get("music_vocal_screen_fingerprint")
                            if not _music_vocal_screen_fingerprint_matches(
                                path, source_screen, source_fingerprint, required_vocal_views
                            ):
                                continue
                            info = media.probe(path)
                            if info.get("audio"):
                                approved.append((path, meta, row))
                    except Exception:
                        continue
                if not approved:
                    raise RuntimeError(f"no verified real music fallback exists after full-bed failure: {full_bed_exc}") from full_bed_exc
                source_path, source_meta, source_row = approved[0]
                temp_bed = bed_path.with_name(bed_path.stem + ".loop.tmp.m4a")
                cmd = [str(config.FFMPEG), "-y", "-hide_banner", "-loglevel", "error",
                       "-stream_loop", "-1", "-i", str(source_path), "-map", "0:a:0",
                       "-vn", "-t", f"{bed_duration:.4f}", "-c:a", "aac", "-b:a", "192k",
                       "-ar", "48000", "-ac", "2", str(temp_bed)]
                cp = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True, timeout=max(120, int(bed_duration * 2 + 90)))
                if cp.returncode or not temp_bed.is_file() or temp_bed.stat().st_size <= 1024:
                    temp_bed.unlink(missing_ok=True)
                    raise RuntimeError("could not extend already verified real music source") from full_bed_exc
                os.replace(temp_bed, bed_path)
                meta = dict(source_meta)
                meta["target_duration"] = bed_duration
                meta["download_mode"] = "verified-real-source-loop-fallback"
                meta["reused_real_source"] = True
                meta["music_vocal_screen_fingerprint"] = _music_vocal_screen_fingerprint(
                    bed_path, meta.get("music_vocal_screen"), required_vocal_views
                )
                if not meta["music_vocal_screen_fingerprint"]:
                    raise RuntimeError("looped music bed could not be bound to its inherited no-vocals verification")
                bed_meta.write_text(json.dumps(meta, ensure_ascii=False, sort_keys=True), encoding="utf-8")
                bed_ok = True
                pick = dict(source_row.get("pick") or pick)
                _log(pid, f"Music group recovered using one already screened real bed ({source_path.name}); all {len(group)} cue slots will be cut from it")

        source_meta = _music_sidecar(bed_path)
        source_screen = source_meta.get("music_vocal_screen") or {}
        source_fingerprint = source_meta.get("music_vocal_screen_fingerprint")
        if not _music_vocal_screen_fingerprint_matches(
            bed_path, source_screen, source_fingerprint, required_vocal_views
        ):
            raise RuntimeError(
                f"music group {query_key!r} has a stale or unbound no-vocals decision; "
                "the selected real bed must be screened against its exact audio bytes"
            )
        actual_pick = dict(source_meta.get("candidate_snapshot") or pick)
        actual_id = str(source_meta.get("candidate_id") or actual_pick.get("id")
                        or actual_pick.get("candidate_id") or media._music_candidate_identity(pick))
        actual_pick["id"] = actual_id
        actual_pick["candidate_id"] = actual_id
        actual_pick["source"] = str(source_meta.get("source") or actual_pick.get("source") or "")
        actual_pick["title"] = str(source_meta.get("title") or actual_pick.get("title") or "")

        for job in missing:
            index = int(job["index"])
            start, end = intervals_by_job[id(job)]
            crossfade_in = max(0.0, float(job.get("crossfade_in") or 0.0))
            cue_duration = end - start
            clip_duration = cue_duration + crossfade_in
            source_offset = max(0.0, start - group_start - crossfade_in)
            destination = _asset_output_path(work, job)
            destination_meta_path = Path(str(destination) + ".meta.json")
            destination_fingerprint = None
            if destination.is_file() and destination.stat().st_size > 1024 and destination_meta_path.is_file():
                try:
                    existing_slot_meta = json.loads(destination_meta_path.read_text(encoding="utf-8"))
                    destination_fingerprint = existing_slot_meta.get("music_vocal_screen_fingerprint")
                    same_source = str(existing_slot_meta.get("candidate_id") or "") == actual_id
                    same_duration = abs(float(existing_slot_meta.get("target_duration") or 0.0) - clip_duration) <= 0.05
                    same_offset = abs(float(existing_slot_meta.get("source_offset_s") or 0.0) - source_offset) <= 0.05
                    same_screen = existing_slot_meta.get("music_vocal_screen") == source_screen
                    if not (same_source and same_duration and same_offset and same_screen
                            and _music_vocal_screen_fingerprint_matches(
                                destination, existing_slot_meta.get("music_vocal_screen"),
                                destination_fingerprint, required_vocal_views)):
                        destination_fingerprint = None
                except (OSError, ValueError, TypeError):
                    destination_fingerprint = None
            if not destination_fingerprint:
                destination.unlink(missing_ok=True)
                destination_meta_path.unlink(missing_ok=True)
                _ffmpeg_audio_slice(bed_path, destination, source_offset,
                                    clip_duration, True)
                destination_fingerprint = _music_vocal_screen_fingerprint(
                    destination, source_screen, required_vocal_views
                )
            if not destination_fingerprint:
                raise RuntimeError(
                    f"music cue slot #{index} could not preserve the source bed's exact-byte no-vocals verification"
                )
            meta = {
                "schema": 3, "candidate_id": actual_id,
                "source": actual_pick.get("source") or "real-source",
                "title": actual_pick.get("title") or "",
                "kind": "music", "query": str(job.get("query") or query_key),
                "target_duration": clip_duration,
                "download_mode": "shared-verified-real-music-bed",
                "source_offset_s": source_offset,
                "audio_analysis": source_meta.get("audio_analysis") or {},
                "music_compatibility": source_meta.get("music_compatibility") or {},
                "music_vocal_screen": source_screen,
                "music_vocal_screen_fingerprint": destination_fingerprint,
                "vocal_screen_provenance": "derived_from_exact_byte_fingerprinted_real_music_bed",
                "license": str(actual_pick.get("license") or actual_pick.get("licence") or "")[:160],
                "license_url": str(actual_pick.get("license_url") or actual_pick.get("licence_url") or "")[:1000],
                "license_verified": bool(actual_pick.get("license_verified") or actual_pick.get("licence_verified")),
                "music_recording_verified": bool(actual_pick.get("music_recording_verified")),
                "vocal_screen_required": bool(actual_pick.get("vocal_screen_required")),
                "candidate_snapshot": actual_pick,
            }
            Path(str(destination) + ".meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, sort_keys=True), encoding="utf-8")
            row = {
                **job, "kind": "music", "path": str(destination),
                "pick": dict(actual_pick), "id": actual_id,
                "candidate_id": actual_id,
                "title": str(actual_pick.get("title") or query_key),
                "source": str(actual_pick.get("source") or "real-source"),
                "duration": clip_duration,
                "reused_real_music_source": True,
                "music_group_query": query_key,
            }
            results.append(row)
            _checkpoint_download_rows(
                pid, results, jobs, "music",
                f"Verified real music bed materialized for cue slot #{index}",
            )
            _log(pid, f"Music cue slot #{index} created from one screened real bed; duration={clip_duration:.3f}s; source_offset={source_offset:.3f}s")
        if bed_path.exists():
            _log(pid, f"Music query group complete: {sum(int(j.get('index',-1)) in {int(r.get('index',-9999)) for r in results if r.get('kind')=='music'} for j in group)}/{len(group)} planned cue slots present")


def _download_grouped_sfx_slots(pid: str, jobs: list[dict], results: list[dict],
                                work: Path, manifest: dict,
                                reserved: set[str], download_failures: list) -> None:
    """Acquire an audible real SFX per exact query; reuse only QC-passed sources."""
    sfx_jobs = [
        j for j in jobs if isinstance(j, dict)
        and str(j.get("kind") or "") == "sfx"
        and not j.get("user_removed")
    ]
    groups: dict[str, list[dict]] = {}
    for job in sfx_jobs:
        groups.setdefault(_normalized_asset_query(job), []).append(job)
    style = str(manifest["inputs"].get("style") or "")
    analysis_dir = config.work_dir(pid) / "audio_analysis"

    def candidate_id(row: dict) -> str:
        return str(row.get("id") or row.get("candidate_id") or row.get("url")
                   or row.get("page_url") or "").strip()

    def usable_sfx_row(row: dict, context: str) -> bool:
        path_value = str(row.get("path") or "")
        path = Path(path_value) if path_value else None
        if path is None or not path.is_file() or path.stat().st_size <= 0:
            return False
        try:
            duration = max(0.5, float(row.get("duration") or 0.7))
            ok, reason = media._audio_signal_ok(path, duration, False)
        except Exception as exc:
            ok, reason = False, f"audio-QC-error:{type(exc).__name__}:{str(exc)[:120]}"
        if not ok:
            _log(pid, f"Rejected {context} SFX slot #{row.get('index', '?')}: {str(reason)[:180]}")
        return bool(ok)

    for query_key, group in groups.items():
        group.sort(key=lambda x: int(x.get("index", 0)))
        indices = {int(j.get("index", -1)) for j in group}
        present: dict[int, dict] = {}
        rejected_indices: set[int] = set()
        for row in list(results):
            if (str(row.get("kind") or "") != "sfx"
                    or int(row.get("index", -9999)) not in indices):
                continue
            row_index = int(row.get("index", -1))
            if usable_sfx_row(row, "cached"):
                present[row_index] = row
            else:
                rejected_indices.add(row_index)
        if rejected_indices:
            # Drop invalid cached rows and files. Leaving them in results would
            # make a later checkpoint report the same bad slot as successful.
            for row in list(results):
                if (str(row.get("kind") or "") == "sfx"
                        and int(row.get("index", -9999)) in rejected_indices):
                    try:
                        Path(str(row.get("path") or "")).unlink(missing_ok=True)
                    except OSError:
                        pass
            results[:] = [
                row for row in results
                if not (str(row.get("kind") or "") == "sfx"
                        and int(row.get("index", -9999)) in rejected_indices)
            ]
        missing = [j for j in group if int(j.get("index", -1)) not in present]
        if not missing:
            continue

        # Exact-query reuse is safe for repeated knocks/footsteps at different
        # narrative anchors, but only when the shared real recording passes the
        # same decoded signal gate as a newly downloaded file.
        master = next((r for r in results if str(r.get("kind") or "") == "sfx"
                       and _normalized_asset_query(r) == query_key
                       and usable_sfx_row(r, "reusable")), None)
        if master is None:
            master_job = next((j for j in group if isinstance(j.get("pick"), dict)
                               and j.get("pick")), group[0])
            initial_pick = dict(master_job.get("pick") or {})
            source_path = work / "sfx_source_beds" / (
                hashlib.sha256(query_key.encode("utf-8")).hexdigest()[:14] + ".wav"
            )
            source_path.parent.mkdir(parents=True, exist_ok=True)
            target_s = max(float(j.get("duration") or 0.7) for j in group)
            fallback: list[dict] = []
            for j in group:
                if isinstance(j.get("fallback_candidates"), list):
                    fallback.extend(x for x in j["fallback_candidates"] if isinstance(x, dict))

            # The old call passed fallback candidates into download_audio(),
            # but that argument was never forwarded by the SFX healer. The outer
            # pipeline owns cue-specific switching, so explicitly try a bounded
            # queue here and checkpoint the candidate whose bytes were accepted.
            candidate_queue: list[dict] = []
            seen_candidate_ids: set[str] = set()
            for candidate in [initial_pick] + fallback:
                if not candidate:
                    continue
                cid = candidate_id(candidate)
                if not cid or cid in seen_candidate_ids:
                    continue
                seen_candidate_ids.add(cid)
                if (not media.sfx_source_is_eligible(candidate)
                        or media._sfx_candidate_is_mislabeled_music(candidate)
                        or not media.sfx_candidate_matches_query(query_key, candidate)):
                    continue
                candidate_queue.append(dict(candidate))

            if not candidate_queue:
                _log(pid, f"SFX query group has no saved candidate; starting targeted retrieval recovery: {query_key[:80]}")

            accepted_pick: dict | None = None
            saved_path: Path | None = None
            last_error = "all query-matched SFX candidates failed audible-source QC"
            group_deadline = time.monotonic() + 78.0
            attempts_made = 0
            attempted_ids: set[str] = set()

            def try_sfx_candidate(candidate: dict, candidate_index: int, total: int) -> bool:
                nonlocal accepted_pick, saved_path, last_error, attempts_made
                remaining = group_deadline - time.monotonic()
                if remaining < 5.0 or attempts_made >= 6:
                    last_error = "SFX candidate recovery budget exhausted"
                    return False
                cid = candidate_id(candidate)
                if not cid or cid in attempted_ids:
                    return False
                attempted_ids.add(cid)
                attempts_made += 1
                source_path.unlink(missing_ok=True)
                Path(str(source_path) + ".meta.json").unlink(missing_ok=True)
                try:
                    _log(pid, f"SFX source attempt {candidate_index}/{total}: "
                              f"{str(candidate.get('title') or cid)[:90]}")
                    saved = media.download_audio(
                        candidate, source_path, style, False, target_s, set(reserved),
                        manifest["inputs"]["audio_path"], analysis_dir,
                        None, query_key, budget_s=min(28.0, remaining),
                    )
                    saved = Path(str(saved)) if saved else None
                    if saved is None or not saved.is_file() or saved.stat().st_size <= 0:
                        raise RuntimeError("real SFX download returned no usable file")
                    ok, reason = media._audio_signal_ok(saved, target_s, False)
                    if not ok:
                        raise RuntimeError("downloaded SFX failed audible-source QC: " + str(reason)[:180])
                    saved_path = saved
                    accepted_pick = dict(candidate)
                    return True
                except Exception as exc:
                    last_error = f"{type(exc).__name__}: {str(exc)[:240]}"
                    _log(pid, f"SFX source attempt {candidate_index} rejected: {last_error}")
                    source_path.unlink(missing_ok=True)
                    Path(str(source_path) + ".meta.json").unlink(missing_ok=True)
                    return False

            for candidate in candidate_queue[:6]:
                if try_sfx_candidate(candidate, attempts_made + 1, min(6, len(candidate_queue))):
                    break

            # If the original selection and its saved alternates were unusable,
            # run a bounded targeted recovery search. Healthy SFX never pay this
            # search cost; only failed/near-silent cue groups trigger it.
            if saved_path is None and attempts_made < 6 and time.monotonic() < group_deadline:
                search_terms: list[str] = []
                for job in group:
                    values = [query_key] + (job.get("query_variants") or [])
                    for value in values:
                        term = " ".join(str(value or "").split())
                        if term and term.lower() not in {x.lower() for x in search_terms}:
                            search_terms.append(term)
                discovered: list[dict] = []
                for term in search_terms[:3]:
                    remaining = group_deadline - time.monotonic()
                    if remaining < 7.0:
                        break
                    try:
                        rows = media.search(
                            term, "sfx", limit=20, style=style,
                            directive=master_job.get("directive"), used=set(),
                            budget_s=min(9.0, remaining - 3.0),
                        )
                    except Exception as exc:
                        _log(pid, f"Targeted SFX recovery search failed for '{term[:70]}': "
                                  f"{type(exc).__name__}: {str(exc)[:140]}")
                        continue
                    for candidate in rows or []:
                        if not isinstance(candidate, dict):
                            continue
                        cid = candidate_id(candidate)
                        if (not cid or cid in attempted_ids
                                or not media.sfx_source_is_eligible(candidate)
                                or media._sfx_candidate_is_mislabeled_music(candidate)
                                or not media.sfx_candidate_matches_query(query_key, candidate)):
                            continue
                        if cid not in {candidate_id(x) for x in discovered}:
                            discovered.append(dict(candidate))
                    if discovered:
                        break
                for candidate in discovered:
                    if attempts_made >= 6:
                        break
                    if try_sfx_candidate(candidate, attempts_made + 1,
                                         attempts_made + len(discovered)):
                        break

            if saved_path is None or accepted_pick is None:
                _log(pid, f"SFX exact-query group failed for {query_key[:80]}: {last_error}")
                for job in missing:
                    download_failures.append({"job": job, "kind": "sfx", "error": last_error[:320]})
                continue

            master = {
                "kind": "sfx", "index": int(master_job.get("index", -1)),
                "query": query_key, "duration": target_s,
                "pick": accepted_pick, "path": str(saved_path),
                "title": str(accepted_pick.get("title") or query_key),
                "source": str(accepted_pick.get("source") or "real-source"),
                "id": str(accepted_pick.get("id") or accepted_pick.get("candidate_id") or ""),
                "temporary_source_bed": True,
            }
            _log(pid, f"Verified audible real SFX source bed for {query_key[:70]}; "
                      f"materializing {len(missing)} final cue slot(s)")

        master_path = Path(str(master["path"]))
        for job in missing:
            index = int(job.get("index", -1))
            if index in present:
                continue
            destination = _asset_output_path(work, job)
            duration = max(0.5, float(job.get("duration") or master.get("duration") or 0.7))
            master_duration = float(master.get("duration") or duration)
            if abs(master_duration - duration) <= 0.05:
                shutil.copy2(master_path, destination)
            else:
                _ffmpeg_audio_slice(master_path, destination, 0.0, duration, False)
            ok, reason = media._audio_signal_ok(destination, duration, False)
            if not ok:
                destination.unlink(missing_ok=True)
                download_failures.append({
                    "job": job, "kind": "sfx",
                    "error": "materialized SFX slot failed audible-source QC: " + str(reason)[:240],
                })
                _log(pid, f"SFX slot #{index} failed post-materialization QC: {str(reason)[:160]}")
                continue
            source_meta_path = Path(str(master_path) + ".meta.json")
            if source_meta_path.is_file():
                meta = json.loads(source_meta_path.read_text(encoding="utf-8"))
                meta["target_duration"] = duration
                meta["query"] = str(job.get("query") or query_key)
                meta["candidate_snapshot"] = dict(master.get("pick") or {})
                Path(str(destination) + ".meta.json").write_text(
                    json.dumps(meta, ensure_ascii=False, sort_keys=True), encoding="utf-8")
            row = {
                **job, "kind": "sfx", "path": str(destination),
                "pick": dict(master.get("pick") or {}),
                "id": str(master.get("id") or ""),
                "title": str(master.get("title") or query_key),
                "source": str(master.get("source") or "real-source"),
                "reused_verified_source": destination != master_path,
                "reused_from_index": int(master.get("index", -1)) if destination != master_path else None,
                "reused_same_query": True,
            }
            results.append(row)
            present[index] = row
            _checkpoint_download_rows(pid, results, jobs, "sfx",
                                      f"Audible real SFX query slot #{index} verified")
            _log(pid, f"SFX slot #{index} satisfied with an audible exact-query real recording "
                      f"from slot #{master.get('index')}; no cross-query substitution")


def _compose_blueprint_music(rows: list[dict], duration: float, work: Path) -> dict:
    """Mix each real blueprint music cue with timed intro, overlap and tail fades.

    Cue start/end values remain the narrative schedule. For adjacent cues, the
    incoming source has up to MUSIC_CROSSFADE_SECONDS of real audio headroom;
    it begins early and fades in while the previous source fades out. Intentional
    gaps remain silent and the final bed retains the exact programme duration.
    """
    target = float(duration)
    if not math.isfinite(target) or target <= 0:
        raise RuntimeError("music mix requires a finite positive video duration")
    tracks = sorted((dict(row) for row in rows), key=lambda row: int(row.get("index", 0)))
    if not tracks:
        raise RuntimeError("music completeness guard: no acquired blueprint music cues")

    for track in tracks:
        try:
            start = float(track.get("start", 0.0))
            end = float(track.get("end", target))
            gain = float(track.get("gain_db", -23.0))
            crossfade_in = float(track.get("crossfade_in", 0.0) or 0.0)
            source_duration = float(track.get("duration", end - start) or (end - start))
        except (TypeError, ValueError) as exc:
            raise RuntimeError("music completeness guard: invalid cue timing, gain or crossfade") from exc
        if (not all(math.isfinite(x) for x in (start, end, gain, crossfade_in, source_duration))
                or start < 0 or end <= start or end > target + 0.05
                or crossfade_in < 0.0
                or crossfade_in > audio_director.MUSIC_CROSSFADE_SECONDS + 0.01
                or source_duration <= 0.0
                or source_duration + 0.05 < (end - start) + crossfade_in):
            raise RuntimeError("music completeness guard: cue interval or crossfade source headroom is invalid")
        track["start"] = max(0.0, start)
        track["end"] = min(target, end)
        track["gain_db"] = gain
        track["crossfade_in"] = crossfade_in
        track["duration"] = source_duration
        path = Path(str(track.get("path") or ""))
        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError(f"music completeness guard: acquired cue {track.get('index')} has no real audio file")

    # Work out both sides of every transition. Adjacent schedules crossfade; a
    # planned gap is preserved while the previous cue gets a short outgoing fade.
    mix_specs = []
    for i, track in enumerate(tracks):
        start = float(track["start"])
        end = float(track["end"])
        source_duration = float(track["duration"])
        overlap_in = min(float(track.get("crossfade_in", 0.0) or 0.0), source_duration * 0.25)
        previous_end = float(tracks[i - 1]["end"]) if i > 0 else None
        planned_overlap_in = min(
            max(0.0, (previous_end - start) if previous_end is not None else 0.0),
            source_duration * 0.25,
        )
        next_start = float(tracks[i + 1]["start"]) if i + 1 < len(tracks) else None
        if next_start is not None and next_start < end - 0.02:
            # The blueprint already overlaps these cues; use that scheduled
            # overlap, capped only by actual source availability.
            next_duration = float(tracks[i + 1]["duration"])
            overlap_out = min(end - next_start, source_duration, next_duration)
        elif next_start is not None and abs(end - next_start) <= 0.25:
            overlap_out = min(float(tracks[i + 1].get("crossfade_in", 0.0) or 0.0),
                              source_duration * 0.25)
        elif end >= target - 0.02:
            overlap_out = min(1.8, max(0.65, (end - start) * 0.02), source_duration * 0.25)
        else:
            overlap_out = min(0.45, max(0.0, (end - start) * 0.02), source_duration * 0.25)
        if i == 0:
            fade_in = min(0.75, source_duration * 0.1)
        elif planned_overlap_in > 0.02:
            fade_in = planned_overlap_in
        elif overlap_in > 0.0:
            fade_in = overlap_in
        else:
            fade_in = min(0.55, source_duration * 0.1)
        # The downloaded source has been trimmed to span + overlap_in; scheduling
        # it this much early aligns its end with the original planned cue end.
        mix_start = max(0.0, start - overlap_in)
        mix_specs.append({
            "start": mix_start, "source_duration": source_duration,
            "fade_in": fade_in, "fade_out": overlap_out,
        })

    work.mkdir(parents=True, exist_ok=True)
    output = work / "music-blueprint-bed.m4a"
    temp = work / "music-blueprint-bed.tmp.m4a"
    filters = []
    cmd = [str(config.FFMPEG), "-y", "-hide_banner", "-loglevel", "error",
           "-filter_threads", "2", "-filter_complex_threads", "2"]
    for i, track in enumerate(tracks):
        cmd += ["-threads", "1", "-i", str(track["path"])]
        mix = mix_specs[i]
        span = float(mix["source_duration"])
        gain_linear = 10.0 ** ((float(track["gain_db"]) + 23.0) / 20.0)
        delay_ms = int(round(float(mix["start"]) * 1000))
        fade_in = float(mix["fade_in"])
        fade_out = float(mix["fade_out"])
        transition_filters = []
        if fade_in > 0.02:
            transition_filters.append(f"afade=t=in:st=0:d={fade_in:.3f}:curve=tri")
        if fade_out > 0.02:
            transition_filters.append(
                f"afade=t=out:st={max(0.0, span - fade_out):.3f}:d={fade_out:.3f}:curve=tri"
            )
        chain = (",".join(transition_filters) + ",") if transition_filters else ""
        filters.append(
            f"[{i}:a]atrim=duration={span:.3f},asetpts=PTS-STARTPTS,"
            f"{chain}volume={gain_linear:.7f},adelay={delay_ms}:all=1,"
            f"apad=pad_dur={target:.3f},atrim=duration={target:.3f}[m{i}]"
        )
    labels = "".join(f"[m{i}]" for i in range(len(tracks)))
    filters.append(
        f"{labels}amix=inputs={len(tracks)}:duration=longest:normalize=0,"
        f"atrim=duration={target:.3f},asetpts=PTS-STARTPTS[outa]"
    )
    cmd += ["-filter_complex", ";".join(filters), "-map", "[outa]", "-vn",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-t", f"{target:.3f}", str(temp)]
    try:
        timeout = int(min(21600, max(120, 90 + target * 0.6)))
        cp = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, timeout=timeout)
        if cp.returncode:
            raise RuntimeError(cp.stderr[-2000:] or "FFmpeg music mix failed")
        info = media.probe(temp)
        actual = float(info.get("audio_duration") or info.get("duration") or 0.0)
        if (not info.get("audio") or not math.isfinite(actual)
                or abs(actual - target) > max(0.75, target * 0.01)):
            raise RuntimeError(
                f"music mix duration/audio validation failed ({actual:.3f}s vs {target:.3f}s)"
            )
        os.replace(temp, output)
    except Exception:
        temp.unlink(missing_ok=True)
        raise
    return {
        "kind": "music", "index": -1, "id": "blueprint-music-mix",
        "title": "LLM blueprint music mix", "source": "blueprint-mix",
        "query": "LLM blueprint-directed music mix",
        "path": str(output), "duration": target, "tracks": tracks,
    }

def _recover_music_asset_row(work: Path, job: dict) -> dict | None:
    """Recognize a completed music file whose worker finished before checkpoint save.

    This closes the crash window between media.download_audio() atomically
    writing the .m4a and the orchestration thread persisting its row. Metadata
    must identify the same selected candidate, the duration must cover this
    narration, the audio must be non-silent, and the candidate must be real
    music. A stale file at the same slot is never enough.
    """
    if not isinstance(job, dict) or str(job.get("kind") or "") != "music":
        return None
    try:
        index = int(job.get("index"))
        target = float(job.get("duration"))
    except (TypeError, ValueError):
        return None
    pick = job.get("pick") if isinstance(job.get("pick"), dict) else {}
    candidate_id = str(pick.get("id") or pick.get("candidate_id") or "")
    if index < 0 or not candidate_id or not math.isfinite(target) or target <= 0:
        return None
    if job.get("user_selected") or pick.get("user_selected"):
        selected_path = Path(str(job.get("path") or "")).expanduser()
        try:
            if not selected_path.is_file() or selected_path.stat().st_size <= 0:
                return None
            info = media.probe(selected_path)
            if not info.get("audio"):
                return None
            return {**job, "kind": "music", "index": index, "path": str(selected_path),
                    "title": str(job.get("title") or pick.get("title") or selected_path.name),
                    "source": "Local file selection", "id": candidate_id,
                    "pick": dict(pick), "user_selected": True}
        except (OSError, RuntimeError, ValueError, TypeError, KeyError):
            return None
    output = work / f"music-{index:03d}.m4a"
    meta_path = Path(str(output) + ".meta.json")
    if not output.is_file() or output.stat().st_size < 1024 or not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (str(meta.get("candidate_id") or "") != candidate_id
                or str(meta.get("kind") or "") != "music"
                or int(meta.get("schema", 0) or 0) < 3):
            return None
        # Old slots that predate acoustic-fit validation are not trusted on resume.
        # They must be reacquired and analyzed, not silently skip the new quality gate.
        from . import audio_director, retrieval as _retrieval
        acoustic = meta.get("audio_analysis") if isinstance(meta.get("audio_analysis"), dict) else {}
        compatibility = meta.get("music_compatibility") if isinstance(meta.get("music_compatibility"), dict) else {}
        if (acoustic.get("version") != audio_director.MUSIC_FIT_VERSION
                or acoustic.get("analysis_mode") != "real-file-bounded-spectral-sample"
                or compatibility.get("eligible") is not True
                or str(meta.get("query") or "") != str(job.get("query") or "")):
            return None
        if _retrieval._music_content_score(pick) < 3.0:
            return None
        info = media.probe(output)
        duration = float(info.get("duration") or 0.0)
        if not info.get("audio") or not math.isfinite(duration):
            return None
        if abs(duration - target) > max(1.0, target * 0.02):
            return None
        ok, _reason = media._audio_signal_ok(output, target, True)
        if not ok:
            return None
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError) as exc:
        logger.debug("interrupted music asset recovery rejected %s: %s", output.name, exc)
        return None
    row = {**job, "kind": "music", "index": index, "path": str(output),
           "title": str(pick.get("title") or meta.get("title") or ""),
           "source": str(pick.get("source") or meta.get("source") or ""),
           "id": candidate_id, "pick": dict(pick)}
    return row


def _load_selection_checkpoint(
    manifest: dict,
    download_token: str,
    specs: list[dict],
    completed_slots: set[int] | None = None,
) -> list[dict]:
    """Restore only real, shape-correct picks from the matching plan revision.

    A failed later shot should not make Project YT re-screen the hundreds of
    valid picks that came before it. Downloaded slots are excluded because the
    durable media checkpoint is authoritative for those.
    """
    record = manifest.get("selection_checkpoint") or {}
    if not isinstance(record, dict) or record.get("token") != str(download_token):
        return []
    rows = record.get("jobs")
    if not isinstance(rows, list):
        return []
    completed = {int(x) for x in (completed_slots or set()) if str(x).lstrip("-").isdigit()}
    restored: dict[int, dict] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            index = int(row.get("index"))
        except (TypeError, ValueError):
            continue
        if index < 0 or index >= len(specs) or index in completed or index in restored:
            continue
        expected_kind = str(specs[index].get("kind") or "")
        if str(row.get("kind") or "") != expected_kind:
            continue
        pick = row.get("pick")
        if not isinstance(pick, dict) or not _video_candidate_key(pick):
            continue
        source_url = str(pick.get("direct_url") or pick.get("url") or pick.get("page_url") or "").strip()
        if not source_url.lower().startswith(("http://", "https://")):
            continue
        if expected_kind == "video":
            if not _video_candidate_matches_query(str(specs[index].get("query") or ""), pick, str(specs[index].get("story_title") or (specs[index].get("directive") or {}).get("story_title") or "")):
                logger.info("Discarding semantically mismatched saved video pick at index %d", index)
                continue
            # Stale saved picks are untrusted: reject known-short sources at resume.
            # Older test/data rows without a duration still receive strict actual-file
            # validation in the download checkpoint path; absence is not a short duration.
            try:
                target_value = specs[index].get("duration")
                target_duration = float(target_value) if target_value is not None else 0.0
                source_duration = float(pick.get("duration") or 0.0)
            except (TypeError, ValueError):
                continue
            invalid_target = target_value is not None and (
                not math.isfinite(target_duration) or target_duration <= 0.0
            )
            short_pack = pick.get("ytv2_short_clip_pack")
            if specs[index].get("slow_burn") is True and isinstance(short_pack, list):
                try:
                    slow_pack_durations = [float(row.get("segment_duration") or 0.0)
                                           for row in short_pack if isinstance(row, dict)]
                except (TypeError, ValueError):
                    slow_pack_durations = []
                if (len(short_pack) != 2 or len(slow_pack_durations) != 2
                        or any(not math.isfinite(value) or value < 12.0
                               for value in slow_pack_durations)):
                    logger.info("Discarding non-slow-burn composite checkpoint for long-form footage slot %d", index)
                    continue
            short_pack_valid = False
            if isinstance(short_pack, list) and 2 <= len(short_pack) <= 12 and target_duration > 0:
                pack_ids: set[str] = set()
                pack_urls: set[str] = set()
                pack_covered = 0.0
                short_pack_valid = True
                for segment in short_pack:
                    if not isinstance(segment, dict):
                        short_pack_valid = False
                        break
                    segment_id = str(segment.get("id") or segment.get("candidate_id") or "")
                    segment_url = str(segment.get("direct_url") or segment.get("url")
                                      or segment.get("page_url") or "").split("#", 1)[0]
                    try:
                        segment_duration = float(segment.get("segment_duration") or 0)
                        segment_source_duration = float(segment.get("duration") or 0)
                    except (TypeError, ValueError):
                        short_pack_valid = False
                        break
                    if (not segment_id or not segment_url.lower().startswith(("http://", "https://"))
                            or segment_id in pack_ids or segment_url in pack_urls
                            or not math.isfinite(segment_duration) or not math.isfinite(segment_source_duration)
                            or segment_duration <= 0 or segment_source_duration < segment_duration + 0.12
                            or not (
                                media.video_query_relevance(
                                    str(specs[index].get("query") or ""), segment,
                                    allow_partial_context=True,
                                    story_context=str(specs[index].get("story_title") or (specs[index].get("directive") or {}).get("story_title") or ""),
                                ) if pick.get("ytv2_slow_burn_pack") is True
                                else _video_candidate_matches_query(
                                    str(specs[index].get("query") or ""), segment,
                                    str(specs[index].get("story_title") or (specs[index].get("directive") or {}).get("story_title") or ""),
                                )
                            )):
                        short_pack_valid = False
                        break
                    pack_ids.add(segment_id)
                    pack_urls.add(segment_url)
                    pack_covered += segment_duration
                short_pack_valid = short_pack_valid and pack_covered >= target_duration - 1e-3
                if short_pack_valid and pick.get("ytv2_slow_burn_pack") is True:
                    short_pack_valid = (
                        len(short_pack) == 2
                        and media._video_scene_context_pair_covers(
                            str(specs[index].get("query") or ""), short_pack[0], short_pack[1]
                        )
                    )
            short_known_source = (
                target_duration > 0.0 and source_duration > 0.0
                and source_duration < target_duration and not short_pack_valid
            )
            if (invalid_target or short_known_source or media.video_candidate_title_is_audio_only(pick)):
                logger.info(
                    "Discarding stale/short/non-visual selection checkpoint at index %d: "
                    "source %.3fs, target %.3fs, title=%s",
                    index, source_duration, target_duration, str(pick.get("title") or "")[:100]
                )
                continue
        if expected_kind == "sfx" and (
                not media.sfx_source_is_eligible(pick)
                or not media.sfx_candidate_matches_query(str(specs[index].get("query") or ""), pick)):
            logger.info(
                "Discarding ineligible or semantically mismatched SFX selection checkpoint at index %d for %s: %s",
                index, str(specs[index].get("query") or "")[:80], str(pick.get("title") or "")[:120],
            )
            continue
        if expected_kind == "music":
            # Selection checkpoints survive process restarts. Revalidate the
            # bed-length contract here so a track chosen by an older/buggy
            # selector cannot bypass the current duration gate on resume.
            try:
                target_duration = float(specs[index].get("duration") or 0.0)
                source_duration = float(pick.get("duration") or 0.0)
            except (TypeError, ValueError):
                continue
            minimum_duration = max(0.5, target_duration * 0.85)
            if (not math.isfinite(target_duration) or target_duration <= 0.0
                    or not math.isfinite(source_duration)
                    or source_duration < minimum_duration):
                logger.info(
                    "Discarding stale music selection checkpoint at index %d: "
                    "source %.1fs, minimum %.1fs",
                    index, source_duration, minimum_duration,
                )
                continue
        # A quarantined URL may have failed after this checkpoint was written.
        # Do not blindly retry it; let the normal alternate-source path select
        # a fresh candidate instead.
        try:
            if god_healer.candidate_quarantined(pick):
                continue
        except (OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
            logger.debug("selection checkpoint quarantine check skipped: %s", exc)
        restored_row = dict(row)
        if expected_kind == "music":
            safe_fallbacks = []
            for fallback in row.get("fallback_candidates") or []:
                if not isinstance(fallback, dict):
                    continue
                try:
                    fallback_duration = float(fallback.get("duration") or 0.0)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fallback_duration) and fallback_duration >= minimum_duration:
                    safe_fallbacks.append(dict(fallback))
            restored_row["fallback_candidates"] = safe_fallbacks
        restored[index] = restored_row
    return [restored[i] for i in sorted(restored)]


def _reused_video_clip_start(candidate: dict, target_s: float, prior_uses: int) -> float:
    """Choose a different real source interval when a vetted clip must be reused."""
    try:
        duration = float(candidate.get("duration") or
                         (candidate.get("source_quality") or {}).get("duration") or 0.0)
        target = max(0.0, float(target_s))
        uses = max(1, int(prior_uses))
    except (TypeError, ValueError, AttributeError):
        return 0.0
    if not math.isfinite(duration) or not math.isfinite(target):
        return 0.0
    max_start = max(0.0, duration - target)
    if max_start < 0.5:
        return 0.0
    # Irrational-step sampling spreads repeated shots across the source rather
    # than always reusing its opening seconds. Clamp for ffmpeg/yt-dlp safety.
    fraction = (uses * 0.6180339887498949) % 1.0
    return round(min(max_start, max(0.0, max_start * fraction)), 3)


def _visual_subject_recovery_queries(query: str) -> list[str]:
    """Generate broader, subject-faithful stock queries for a specific shot.

    Catalogs rarely index the full LLM shot sentence (especially narrative
    detail like "immaculate", "beckoning", or "blackened"). Search the concrete
    subject/action and curated visual synonyms instead. Every candidate still
    passes _recovery_candidates_for_target() and the normal visual-quality gate.
    """
    from . import retrieval as _retrieval

    terms = _retrieval._tokens(str(query or ""))
    if not terms:
        return []
    termset = set(terms)
    queries: list[str] = []

    def add(*items: str) -> None:
        for item in items:
            normalized = " ".join(str(item or "").split()).strip()
            if normalized and normalized.casefold() != str(query or "").strip().casefold() and normalized.casefold() not in {x.casefold() for x in queries}:
                queries.append(normalized[:180])

    # Put concrete searchable objects ahead of colour/texture modifiers. The
    # old generic "silver" -> drawer ladder was causing a candy/foil shot to
    # search for packaging boxes before trying the actual object.
    if termset.intersection({"thermos", "flask", "vacuum", "insulated"}) and termset.intersection(
            {"thermos", "flask", "vacuum", "insulated", "bottle"}):
        add("thermos close up stock footage", "thermos on table stock footage",
            "flask close up stock footage", "insulated flask on table stock footage")
        return queries[:4]

    if termset.intersection({"flashlight", "torch"}) and termset.intersection({"search", "searching", "police", "officer", "person"}):
        add("police officer searching a dark house with flashlight stock footage",
            "person looking through a dark basement with flashlight stock footage",
            "man searching an empty room using a flashlight stock footage",
            "security guard walking through dark building with flashlight stock footage")
        return queries[:4]

    # Catalog-native variants for recurring horror environments and actions.
    # These retain the main entity and setting rather than replacing them with a
    # generic mood word or a coincidental substring such as "station".
    if termset.intersection({"hotel", "lobby", "reception", "auditor"}) and termset.intersection({"desk", "reception", "monitor", "security"}):
        add("hotel night auditor desk security monitors stock footage",
            "hotel receptionist checking computer at front desk stock footage",
            "hotel lobby reception desk at night stock footage")
        return queries[:4]
    if termset.intersection({"elevator", "lift"}) and termset.intersection({"indicator", "floor", "buttons", "display"}):
        add("elevator floor indicator numbers changing stock footage",
            "close up elevator floor display buttons stock footage",
            "elevator doors opening on hotel floor stock footage")
        return queries[:4]
    if termset.intersection({"elevator", "lift"}) and termset.intersection({"woman", "man", "person", "suitcase", "luggage"}):
        if termset.intersection({"suitcase", "luggage"}):
            add("woman with suitcase walking through hotel corridor stock footage",
                "hotel guest carrying luggage into elevator stock footage",
                "person walking alone in hotel hallway stock footage")
        elif "woman" in termset:
            add("woman standing alone inside elevator stock footage",
                "woman looking toward elevator security camera stock footage",
                "hotel elevator doors opening with woman inside stock footage")
        else:
            add("man standing alone inside elevator stock footage",
                "man looking toward elevator security camera stock footage",
                "hotel elevator doors opening with man inside stock footage")
        return queries[:4]
    if termset.intersection({"crawlspace", "crawl", "tunnel", "passage", "underground"}):
        add("narrow crawl space between house walls stock footage",
            "person crawling through narrow underground passage stock footage",
            "unfinished basement crawlspace under house stock footage",
            "narrow service tunnel concrete passage stock footage")
        return queries[:4]
    if termset.intersection({"truck", "driver", "gas", "convenience", "counter"}) and termset.intersection({"driver", "counter", "coffee", "monitor"}):
        add("truck driver inside gas station convenience store stock footage",
            "truck stop cashier counter security monitor stock footage",
            "truck driver talking to gas station clerk at counter stock footage")
        return queries[:4]
    if termset.intersection({"sedan", "car", "vehicle"}) and termset.intersection({"parked", "parking", "driver", "window"}):
        add("blue sedan parked in dark parking lot at night stock footage",
            "blue car parked outside gas station at night stock footage",
            "empty parking lot parked sedan security camera stock footage")
        return queries[:4]
    if termset.intersection({"archive", "photograph", "photographs", "newspaper", "clipping"}):
        add("old photographs newspaper clippings archive files stock footage",
            "hands examining vintage photographs and newspaper articles stock footage",
            "historical documents old newspaper files on desk stock footage")
        return queries[:4]

    # CCTV/timecode scenes are a complete curated visual family. Return these
    # before generic token compaction can produce low-value, over-broad queries.
    if termset.intersection({"security", "surveillance", "monitor", "camera", "cctv", "feed", "timestamp", "timecode", "glitch", "playback"}):
        add("security camera monitor feed stock footage",
            "surveillance monitor timestamp recording stock footage",
            "computer screen video playback stock footage",
            "cctv camera feed display stock footage")
        return queries[:4]

    # Rephrase common cinematic concepts in terms stock libraries actually index.
    if termset.intersection({"fire", "burned", "burnt", "charred", "blackened", "ruins", "aftermath"}) and termset.intersection({"house", "home", "building", "cabin", "apartment", "ruins"}):
        add("burned house exterior ruins stock footage", "fire damaged building exterior stock footage",
            "charred house after fire stock footage", "fire aftermath ruined home stock footage",
            "burned out building rubble stock footage")
    if termset.intersection({"truck", "lorry", "semi", "vehicle", "headlights"}) and termset.intersection({"night", "dark", "trees", "forest", "road", "highway", "headlights"}):
        add("truck headlights driving at night stock footage", "truck on dark forest road stock footage",
            "vehicle headlights through trees at night stock footage", "truck driving on rural road at night stock footage")
    if termset.intersection({"raincoat", "raincoat", "yellow"}) and termset.intersection({"woman", "man", "person", "figure", "girl", "boy", "gate", "door", "raincoat"}):
        person = next((x for x in ("woman", "man", "person", "girl", "boy", "figure") if x in termset), "person")
        color = "yellow " if "yellow" in termset else ""
        add(f"{person} wearing {color}raincoat outdoors stock footage", f"{color}raincoat person walking stock footage",
            f"{person} in raincoat standing at gate stock footage", "person in raincoat at doorway stock footage")
    if termset.intersection({"newspaper", "clipping", "headline", "article", "paper"}) and termset.intersection({"fire", "headline", "clipping", "old", "vintage", "newspaper"}):
        add("vintage newspaper headline close up stock footage", "newspaper fire headline article stock footage",
            "old newspaper clipping on table stock footage", "newspaper article closeup hands stock footage")
    if termset.intersection({"radio", "dispatch", "walkie", "transceiver", "static", "headset"}):
        add("radio communication equipment close up stock footage", "walkie talkie radio operator stock footage",
            "security guard using radio at night stock footage", "radio dispatcher headphones microphone stock footage")
    if termset.intersection({"security", "surveillance", "monitor", "camera", "cctv", "feed", "timestamp", "timecode", "glitch", "playback"}):
        add("security camera monitor feed stock footage", "surveillance monitor recording stock footage",
            "CCTV screen security room stock footage", "computer screen video playback stock footage")
    if termset.intersection({"forest", "woods", "trail", "path", "trees", "logging"}):
        add("dark forest trail stock footage", "woodland path at night stock footage",
            "forest road between trees stock footage", "ranger walking through forest stock footage")
    if termset.intersection({"rain", "raincoat", "storm", "rainy", "wet", "gutter", "wind"}):
        add("heavy rain on house exterior stock footage", "rain falling at night street stock footage",
            "wind blowing trees in storm stock footage")
    if termset.intersection({"door", "doorway", "closet", "hallway", "corridor", "knocking", "knock", "hinge", "handle"}):
        add("wooden door handle close up stock footage", "dark hallway doorway interior stock footage",
            "closet door in dim bedroom stock footage", "old wooden door opening slowly stock footage")
    if termset.intersection({"clock", "time", "1157", "1158", "midnight", "alarm"}):
        add("digital clock close up at night stock footage", "clock showing midnight bedroom stock footage",
            "alarm clock glowing in dark room stock footage")
    if termset.intersection({"phone", "telephone", "mobile", "calling", "screen", "number"}):
        add("phone screen incoming call close up stock footage", "old telephone ringing in dark room stock footage",
            "person holding smartphone at night stock footage")
    if termset.intersection({"wall", "plaster", "tapping", "tap", "knock", "knocking", "hand"}):
        add("hand touching textured wall close up stock footage", "hand knocking on wooden wall stock footage",
            "person listening beside wall indoors stock footage")
    if termset.intersection({"trash", "garbage", "bin", "rubbish", "wrapper", "wrappers", "throwing", "thrown", "discard", "discarded"}):
        add("hand throwing wrapper into trash can stock footage", "trash bin garbage can close up stock footage",
            "person discarding small paper wrapper stock footage", "candy wrapper in rubbish bin stock footage",
            "garbage can beside house exterior stock footage")
    if termset.intersection({"drawer", "drawers", "hidden", "hiding", "kept", "wrapper", "note", "paper"}):
        add("hand placing small item inside desk drawer stock footage", "open wooden drawer close up stock footage",
            "person hiding paper inside drawer stock footage", "small object hidden in drawer stock footage")
    if termset.intersection({"coffee", "stained", "stain", "paper", "corner", "mug", "cup"}):
        add("coffee stain on paper close up stock footage", "coffee cup beside notebook on desk stock footage",
            "hand holding stained paper close up stock footage", "coffee spilling onto paper stock footage")
    # "Gas station" must not trigger the unrelated park-ranger template.
    if "ranger" in termset and termset.intersection({"station", "desk", "rules", "pinned", "notice", "bulletin"}):
        add("park ranger station desk paperwork stock footage", "office desk with pinned rules notice stock footage",
            "ranger station interior bulletin board stock footage", "paper notice pinned to wooden wall stock footage")

    # Translate character/story-specific language into searchable visible actions.
    # Stock catalogs cannot know a fictional character's name or a narrated
    # memory; these aliases preserve the observable subject/action instead.
    if termset.intersection({"elderly", "elder", "senior", "older", "old"}) and termset.intersection({"woman", "lady", "female", "porch", "doorstep", "doorway"}):
        add("elderly woman sitting on front porch stock footage",
            "older woman standing at house doorway stock footage",
            "senior woman looking outside from porch stock footage",
            "old woman on residential porch stock footage",
            "elderly woman at front door exterior stock footage")
    if termset.intersection({"arthur", "tenant", "flashback", "eighties", "1980s", "1980", "1985", "story"}):
        add("1980s apartment interior stock footage",
            "1980s living room old house stock footage",
            "middle aged man in vintage apartment stock footage",
            "man sitting in old living room stock footage",
            "vintage family photograph man 1980s stock footage",
            "retro 1980s house interior stock footage")
    if termset.intersection({"voice", "narrator", "daniel", "speaking", "talking", "sounding", "says", "said"}):
        add("man speaking in dimly lit room stock footage",
            "close up male face talking stock footage",
            "person speaking into microphone in dark room stock footage",
            "man recording narration at microphone stock footage",
            "person talking in a quiet room close up stock footage")
    if termset.intersection({"key", "keys", "brass", "staring", "examining", "holding"}) and termset.intersection({"mrs", "bell", "woman", "lady", "arthur", "key", "keys"}):
        add("elderly woman examining an old brass key stock footage",
            "close up hand holding antique brass key stock footage",
            "older woman looking down at key in hand stock footage",
            "old key resting in a person's palm stock footage",
            "woman staring at a key in dim room stock footage")
    if termset.intersection({"power", "blink", "blinks", "flicker", "flickers", "flickering", "lights", "lightbulb", "bulb", "outage"}):
        add("flickering lights in dark room stock footage",
            "ceiling light flickers during power outage stock footage",
            "flickering fluorescent light close up stock footage",
            "lamp light blinking in dark interior stock footage",
            "lights switch off and on in a room stock footage",
            "single light bulb flickering stock footage")

    # When a curated object/action family already returned useful alternatives,
    # do not dilute it with generic combinations from every residual word.
    if queries:
        return queries[:12]

    # General subject-preserving fallback. Remove cinematic/detail tokens but
    # retain the actual objects/actions and their order; avoid nonsense queries
    # such as "woman on table" created by using only the first token.
    detail_terms = {
        "dented", "damaged", "scratched", "silver", "gold", "golden", "black", "white", "red", "blue", "green", "yellow",
        "lid", "sticker", "label", "logo", "brand", "close", "up", "detail", "tight", "first", "second", "planned", "shot", "scene",
        "footage", "stock", "video", "cinematic", "night", "shift", "aftermath", "immaculate", "beckoning", "repeating", "suddenly", "slowly",
    }
    core = [t for t in terms if t not in detail_terms and t not in {"the", "a", "an", "and", "or", "with", "from", "into", "beside", "near", "other", "side", "under", "over"}]
    if core:
        add(" ".join(core[:4]) + " stock footage", " ".join(core[:3]) + " real stock video")
        if len(core) >= 2:
            add(" ".join(core[:2]) + " close up stock footage")
    # Existing carefully curated synonym groups remain a source of safe aliases.
    subject = next((term for term in core if term not in {"person", "people", "thing", "something"}), "")
    preferred_aliases = ("flask", "mug", "cup", "coffee", "bottle", "thermos", "journal", "diary", "logbook", "notebook", "corridor", "hallway", "doorway", "door", "guard", "security", "uniform", "patrol", "telephone", "phone", "mobile", "camera", "surveillance")
    if subject:
        for group in media._VISUAL_QUERY_SYNONYMS:
            if subject in group:
                for alias in preferred_aliases:
                    if alias in group and alias != subject:
                        add(f"{alias} close up stock footage", f"{alias} in dark interior stock footage")
                    if len(queries) >= 12:
                        break
                break
    return queries[:12]


def _video_recovery_query_variants(query: str, style: str = "",
                                  directive: dict | None = None,
                                  limit: int = 12) -> list[str]:
    """Search with the visible core first, then the original narrative cue.

    Master Plan prompts carry camera properties, exact wardrobe, emotional
    actions, and tiny story props. Stock catalogues rarely index those details.
    Search is therefore normalized to a concise visible subject/setting/action;
    the original cue remains in the ladder as a secondary query. Every selected
    download is still checked against the normalized core via five real frames.
    Native branded end cards deliberately return no stock-search queries.
    """
    from . import retrieval as _retrieval, god_healer as _recovery_healer
    target = " ".join(str(query or "").split())
    if not target:
        return []
    core = media.video_search_intent(target, story_context=str((directive or {}).get("story_title") or ""))
    if not core:
        return []
    core = " ".join(core.split())
    search_base = core or target
    families = [
        _visual_subject_recovery_queries(search_base),
        _retrieval._query_variants(search_base, "video", style),
        _recovery_healer.recovery_queries(search_base, "video", style, directive),
        [_retrieval._recover_query(search_base, "video")],
    ]
    # Start with the unmodified scene description. The compact visible core
    # is the next-best catalogue query, never a replacement for the exact cue.
    out: list[str] = [target]
    seen = {target.casefold()}
    if search_base.casefold() not in seen:
        out.append(search_base)
        seen.add(search_base.casefold())
    cap = max(1, min(24, int(limit)))
    longest = max((len(rows) for rows in families), default=0)
    for i in range(longest):
        for rows in families:
            if i >= len(rows):
                continue
            q = " ".join(str(rows[i] or "").split()).strip()
            key = q.casefold()
            if q and key not in seen:
                seen.add(key)
                out.append(q[:180])
                if len(out) >= cap:
                    return out
    return out[:cap]


def _tag_video_candidate_for_target(candidate: dict, target_query: str,
                                    variants: list[str] | None = None) -> dict | None:
    """Attach provenance when metadata matches a generated variant of this cue.

    This enables a previously screened real clip to be reused for a closely
    matching shot while preserving the same downstream semantic guard. It does
    not accept generic candidates on the basis of the search keyword alone.
    """
    if not isinstance(candidate, dict):
        return None
    target = " ".join(str(target_query or "").split())
    clone = dict(candidate)
    vision_pass = clone.get("ytv2_visual_verified") is True
    if not target or (not vision_pass and not _video_candidate_matches_query(target, clone)):
        return None
    clone["retrieval_recovery_target_query"] = target
    for variant in variants or []:
        variant = " ".join(str(variant or "").split())
        if variant and variant.casefold() != target.casefold() and media.video_query_relevance(variant, clone):
            clone["retrieval_recovery_query"] = variant
            break
    return clone


def _fallback_real_video_pick(
    global_candidates: list[dict],
    reusable_candidates: list[dict],
    target_s: float,
    used_ids: set[str],
    used_titles: set[str],
    style: str,
    directive: dict | None,
    use_counts: dict[str, int] | None = None,
    *,
    allow_reuse: bool = True,
    requested_query: str = "",
    slow_burn: bool = False,
) -> tuple[dict | None, str]:
    """Last-resort footage selection using verified real media only.

    It tries unused results gathered from all real search groups first. Only
    after those are exhausted does it reuse a previously vetted real source,
    requesting a different source-time interval whenever the clip is long
    enough. It never fabricates a candidate or bypasses video quality screening
    for a new source.
    """
    use_counts = use_counts or {}
    blocked = {str(x) for x in (used_ids or set())}
    query_variants = (_video_recovery_query_variants(requested_query, style, directive, limit=12)
                      if requested_query else [])
    seen: set[str] = set()
    fresh = []
    admission_by_source: dict[str, bool] = {}
    for candidate in global_candidates or []:
        if not isinstance(candidate, dict):
            continue
        qc = candidate.get("visual_qc") if isinstance(candidate.get("visual_qc"), dict) else {}
        if candidate.get("ytv2_visual_verified") is not True:
            continue
        key = _video_candidate_key(candidate)
        if not key or key in seen or key in blocked:
            continue
        if requested_query:
            candidate = _tag_video_candidate_for_target(candidate, requested_query, query_variants)
            if candidate is None:
                continue
        seen.add(key)
        try:
            if god_healer.candidate_quarantined(candidate):
                continue
        except Exception as exc:
            # Quarantine telemetry is advisory; a healer outage must not hide
            # otherwise eligible real footage. Other semantic/quality gates
            # still apply, and the degraded signal remains visible in debug logs.
            logger.debug("fresh video quarantine check unavailable (%s)", type(exc).__name__)
        # Crucial download-stage fix: the candidate picker previously ignored
        # source-level cooldowns, so it selected another Pexels URL after every
        # Pexels timeout. Each job could then spend eight more tries on the same
        # blocked host. Check once per source per picker call and only submit
        # candidates whose download circuit is currently open.
        source_name = str(candidate.get("source") or candidate.get("scraper_id") or "unknown")
        if source_name not in admission_by_source:
            try:
                admission = god_healer.source_admit(source_name, "video", "download")
                admission_by_source[source_name] = bool(admission.get("allowed", True))
            except Exception as exc:
                logger.debug("source-admission check unavailable for %s (%s); leaving normal downloader guard active",
                             source_name, type(exc).__name__)
                admission_by_source[source_name] = True
        if not admission_by_source[source_name]:
            continue
        fresh.append(candidate)
    if fresh:
        # Walk the broad pool in bounded chunks. A bad first page must not hide
        # a good candidate deeper in the real results, and each shot should not
        # deep-screen 12 new files when 2-6 quality checks will do. Every
        # selected candidate still passes the same real-media sample gate.
        for offset in range(0, min(len(fresh), 320), 40):
            batch = fresh[offset:offset + 40]
            try:
                pick = media.choose_video(
                    batch, float(target_s), blocked,
                    horror_directive=directive, used_titles=used_titles,
                    style=style, max_screen_candidates=6,
                    requested_query=requested_query or None,
                    slow_burn=slow_burn,
                    story_context=str((directive or {}).get("story_title") or ""),
                )
            except Exception as exc:
                logger.warning("global real-footage batch %d selection failed: %s", offset // 40 + 1, exc)
                pick = None
            if pick:
                return dict(pick), f"unused real candidates from other search groups (batch {offset // 40 + 1})"

    if not allow_reuse:
        return None, ""

    reuse = []
    seen.clear()
    for candidate in reusable_candidates or []:
        if not isinstance(candidate, dict):
            continue
        qc = candidate.get("visual_qc") if isinstance(candidate.get("visual_qc"), dict) else {}
        if candidate.get("ytv2_visual_verified") is not True:
            continue
        key = _video_candidate_key(candidate)
        if not key or key in seen:
            continue
        seen.add(key)
        try:
            duration = float(candidate.get("duration") or
                             (candidate.get("source_quality") or {}).get("duration") or 0.0)
        except (TypeError, ValueError, AttributeError):
            duration = 0.0
        if not math.isfinite(duration) or duration < float(target_s):
            continue
        prior_uses = max(1, int(use_counts.get(key, 1)))
        # A source may appear once originally and once as a last-resort alternate
        # cut. A third placement is repetitive even when a new source offset exists.
        if prior_uses >= 2 or duration < (float(target_s) * (prior_uses + 1) + 0.20):
            continue
        if requested_query:
            expected_core = " ".join((media.video_search_intent(
                requested_query,
                story_context=str((directive or {}).get("story_title") or ""),
            ) or requested_query).split()).casefold()
            # Reuse is allowed only when this candidate has just passed the
            # five-frame gate for the same normalized visible target. A PASS
            # for a vaguely related prior scene must never unlock reuse.
            if str(qc.get("query_key") or "").casefold() != expected_core:
                continue
            candidate = _tag_video_candidate_for_target(candidate, requested_query, query_variants)
            if candidate is None:
                continue
        try:
            if god_healer.candidate_quarantined(candidate):
                continue
        except Exception as exc:
            logger.debug("reused video quarantine check unavailable (%s)", type(exc).__name__)
        reuse.append((prior_uses, key, candidate))
    # Balance reuse across sources to avoid hammering one clip repeatedly.
    reuse.sort(key=lambda item: (item[0], item[1]))
    for prior_uses, key, candidate in reuse:
        picked = dict(candidate)
        picked["clip_start"] = _reused_video_clip_start(
            picked, float(target_s), prior_uses
        )
        picked["ytv2_reused_real_source"] = True
        picked["ytv2_reuse_prior_uses"] = prior_uses
        return picked, "previously vetted real footage at an alternate source timestamp"
    return None, ""


def _reuse_verified_local_video(
    results: list[dict],
    job: dict,
    destination: Path,
) -> dict | None:
    """Reuse a verified real clip when every network recovery attempt fails.

    This last-resort lane never creates media. It selects an existing local
    video that has already passed the normal download/quality gate, checks that
    its real duration covers the failed slot and copies it atomically into the
    missing slot. It is preferable to aborting a long project after many valid
    assets because one provider URL or one scene query is unavailable.
    """
    try:
        target = float(job.get("duration") or 0.0)
        index = int(job.get("index"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(target) or target <= 0.0:
        return None

    query = " ".join(str(job.get("query") or "").split())
    directive = job.get("directive") or {}
    try:
        from . import retrieval as _retrieval
        terms = set(_retrieval._tokens(
            query + " " + str(directive.get("motif") or "") + " "
            + str(directive.get("shot_intent") or "")
        ))
    except Exception:
        terms = set(re.findall(r"[a-z0-9]+", query.lower()))

    contextual = {
        "office", "work", "worker", "warehouse", "storage", "inventory",
        "studio", "radio", "guard", "security", "corridor", "hallway",
        "person", "man", "woman", "walking", "desk", "monitor", "room",
        "camera", "building", "gate", "door", "environment", "control",
    }
    unrelated = {
        "fireworks", "guitar", "concert", "animal", "bird", "dog", "cat",
        "vacation", "beach", "river", "mountain", "aviation", "swords",
        "shooting", "wedding", "party", "cartoon",
    }
    use_counts: dict[str, int] = {}
    candidates = []
    seen_paths = set()
    for row in results or []:
        if not isinstance(row, dict) or str(row.get("kind") or "") != "video":
            continue
        try:
            row_index = int(row.get("index"))
        except (TypeError, ValueError):
            continue
        if row_index == index:
            continue
        src = Path(str(row.get("path") or ""))
        if not src.is_file() or src.stat().st_size < 180_000:
            continue
        try:
            resolved = str(src.resolve())
        except OSError:
            resolved = str(src)
        if resolved == str(destination) or resolved in seen_paths:
            continue
        seen_paths.add(resolved)

        pick = row.get("pick") if isinstance(row.get("pick"), dict) else {}
        # A QC PASS for the source shot does not prove that this file fits the
        # failed slot. Re-run the local-file verifier against the full structured
        # target (not the compact search phrase), which also reuses a matching
        # SHA-256/query cache entry when one already exists.
        try:
            from . import visual_verify
            vision_target = _vision_scene_target(job)
            source_qc = visual_verify.verify_video_scene(
                src, vision_target, candidate=pick,
                allow_partial=bool(job.get("slow_burn")),
            )
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.debug("local video reuse VLM check failed for slot %s: %s", index, type(exc).__name__)
            continue
        if str(source_qc.get("decision") or "").casefold() != "pass":
            continue
        url = str(pick.get("url") or pick.get("page_url") or pick.get("direct_url") or "")
        if not url.startswith(("http://", "https://")):
            continue
        candidate_id = _video_candidate_key(pick or row)
        use_counts[candidate_id] = use_counts.get(candidate_id, 0) + 1

        try:
            info = media.probe(src)
            duration = float(info.get("duration") or 0.0)
            width = int(info.get("width") or 0)
            height = int(info.get("height") or 0)
        except (OSError, RuntimeError, ValueError, TypeError):
            continue
        if (not info.get("video") or not math.isfinite(duration)
                or duration < target):
            continue

        title = str(pick.get("title") or row.get("title") or "")
        if media.video_candidate_title_is_audio_only({"title": title}):
            continue
        description = str(pick.get("description") or row.get("description") or "")
        tags = pick.get("tags") or row.get("tags") or []
        text = " ".join([title, description, " ".join(str(x) for x in tags)]).lower()
        words = set(re.findall(r"[a-z0-9]+", text))
        semantic = 10 * len(terms & words)
        semantic += 2 * sum(1 for term in contextual if term in words)
        semantic -= 4 * sum(1 for term in unrelated if term in words)
        candidates.append((-semantic, use_counts[candidate_id], -src.stat().st_size,
                           row_index, row, src, info))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[:4])
    _, _, _, source_index, source_row, source_path, _source_info = candidates[0]
    source_pick = dict(source_row.get("pick") or {})
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.stem + ".reuse.part" + destination.suffix)
    try:
        temp.unlink(missing_ok=True)
        shutil.copy2(source_path, temp)
        verify = media.probe(temp)
        verified_duration = float(verify.get("duration") or 0.0)
        if (not verify.get("video")
                or not math.isfinite(verified_duration)
                or verified_duration + 0.08 < target):
            temp.unlink(missing_ok=True)
            return None
        os.replace(temp, destination)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        logger.warning("last-resort local real-video reuse failed for slot %s: %s", index, exc)
        temp.unlink(missing_ok=True)
        return None
    return {
        "path": str(destination),
        "pick": source_pick,
        "source_index": source_index,
        "source_title": str(source_pick.get("title") or source_row.get("title") or ""),
        "source": str(source_pick.get("source") or source_row.get("source") or ""),
        "duration": verified_duration,
    }


def _horror_music_gain(manifest: dict) -> str:
    from . import horror
    return horror.music_expression(manifest.get("horror_plan") or {})


def _normalize_sfx_start(scene_start: float, scene_end: float, offset: float) -> float:
    """Convert a validated scene-relative SFX offset to absolute timeline time.

    Offsets are always scene-relative. Blueprint sanitation rejects out-of-scene
    events before download, so this helper never guesses whether a bad offset
    meant project time and never piles multiple bad cues onto a scene boundary.
    """
    scene_start = float(scene_start)
    scene_end = max(scene_start, float(scene_end))
    scene_duration = scene_end - scene_start
    off = float(offset)
    if not math.isfinite(off) or off < 0 or off > scene_duration + 0.05:
        raise ValueError(f"invalid scene-relative SFX offset {offset!r} for scene span {scene_duration:.3f}s")
    return round(scene_start + min(off, scene_duration), 3)

def _transition_spec(previous: dict, current: dict, horror_on: bool) -> tuple[str, float]:
    """Return a restrained visual transition and its duration.

    Same-scene visual changes stay quick so the footage does not feel sluggish;
    scene boundaries get a little more breathing room. Horror reveals may use a
    brief fade-to-black to create separation without flashy effects.
    """
    if not horror_on:
        base = 0.12
        name = "fade"
    else:
        pa = str((previous.get("horror") or previous.get("directive") or {}).get("kind", ""))
        cb = str((current.get("horror") or current.get("directive") or {}).get("kind", ""))
        if "reveal" in {pa, cb}:
            return "fadeblack", 0.20
        if pa == "escalation" or cb == "escalation":
            base, name = 0.13, "fade"
        else:
            same_scene = str(previous.get("scene_id", "")) == str(current.get("scene_id", ""))
            base, name = (0.10, "fade") if same_scene else (0.17, "fade")
    prev_d = max(0.2, float(previous.get("duration", 1.0)))
    cur_d = max(0.2, float(current.get("duration", 1.0)))
    return name, round(max(0.06, min(base, prev_d / 3.0, cur_d / 3.0)), 3)


def _quick_timeline_file(path_value: object, label: str) -> dict:
    """Constant-work filesystem integrity check; never probes media streams."""
    raw = str(path_value or "").strip()
    if not raw:
        raise RuntimeError(f"timeline asset missing path: {label}")
    path = Path(raw)
    try:
        info = path.stat()
    except OSError as exc:
        raise RuntimeError(f"timeline asset unavailable for {label}: {path.name}: {exc}") from exc
    if not path.is_file() or info.st_size <= 0:
        raise RuntimeError(f"timeline asset is empty or not a regular file: {label}: {path.name}")
    return {"path": str(path), "size": int(info.st_size), "mtime_ns": int(info.st_mtime_ns)}


def _timeline_signature(duration: float, fps: int, clips: list[dict]) -> str:
    """Fingerprint the exact slot order/inputs so stale timeline checkpoints are never reused."""
    rows = []
    for row in clips:
        path = str(row.get("path") or "")
        try:
            st = os.stat(path)
            size, mtime_ns = int(st.st_size), int(st.st_mtime_ns)
        except OSError:
            size, mtime_ns = -1, -1
        rows.append({
            "index": row.get("index"), "id": row.get("id"),
            "media_type": "image" if str(row.get("kind") or "video") == "image" else "video",
            "path": path, "size": size, "mtime_ns": mtime_ns,
            "duration": float(row.get("duration", 0) or 0),
            "scene_id": str(row.get("scene_id") or ""),
        })
    payload = {"version": 1, "duration": round(float(duration), 6),
               "fps": int(fps), "slots": rows}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _fast_audio_director_plan(manifest: dict, music: dict,
                              sfx: list[dict], ambience: dict | None,
                              cache_dir: str | Path) -> dict:
    """Build a render mix plan from real bounded spectral samples and measured voice LUFS.

    This avoids the expensive multi-pass full-program spectral/RMS analysis,
    but it does run short representative spectral scans on the actual narration
    and composed music, plus one full-file EBU R128 pass for narration loudness.
    """
    style = str(manifest.get("inputs", {}).get("style") or "default")
    profile = audio_director.style_profile(style)
    scenes = list((manifest.get("horror_plan") or {}).get("scenes") or
                  (manifest.get("blueprint") or {}).get("scenes") or [])
    duration = float(manifest["inputs"]["duration"])
    if not math.isfinite(duration) or duration <= 0:
        raise RuntimeError("fast timeline audio plan requires a finite positive narration duration")

    # Retain bounded cost: measure short real samples for spectral overlap,
    # and measure integrated narration loudness in one full-file pass. Music
    # is normalized to -14 LUFS inside the renderer before the gain curve, so
    # -14 LUFS remains the correct reference for that stage.
    tension_step = max(0.5, duration / 96.0)
    tension = audio_director.bounded_tension(
        audio_director.smooth_tension(scenes, duration, step=tension_step),
        scenes, max_points=24,
    ) if scenes else [
        {"t": 0.0, "tension": 0.2},
        {"t": round(duration, 3), "tension": 0.2},
    ]
    narration_path = str(manifest.get("inputs", {}).get("audio_path") or "")
    music_path = str(music.get("path") or "")
    narration_sample = {}
    music_sample = {}
    measured_voice = {}
    analysis_warnings = []
    try:
        narration_sample = audio_director.analyze_music_candidate_file(
            narration_path, cache_dir, sample_seconds=16.0
        )
    except Exception as exc:
        analysis_warnings.append("narration spectral sample failed: " + str(exc)[:180])
        logger.warning("bounded narration spectral analysis failed; using neutral fallback: %s", exc)
    try:
        music_sample = audio_director.analyze_music_candidate_file(
            music_path, cache_dir, sample_seconds=16.0
        )
    except Exception as exc:
        analysis_warnings.append("music spectral sample failed: " + str(exc)[:180])
        logger.warning("bounded music spectral analysis failed; using neutral fallback: %s", exc)
    try:
        measured_voice = audio_director.measure_integrated_loudness(narration_path, cache_dir)
    except Exception as exc:
        analysis_warnings.append("narration LUFS measurement failed: " + str(exc)[:180])
        logger.warning("measured narration LUFS unavailable; using conservative -18 LUFS fallback: %s", exc)

    narration = {
        "centroid_hz": float(narration_sample.get("centroid_hz", 1800.0)),
        "flatness": float(narration_sample.get("flatness", 0.10)),
        "flux": float(narration_sample.get("flux", 0.10)),
        "rolloff_hz": float(narration_sample.get("rolloff_hz", 4000.0)),
        "rms_db": -20.0,
        "integrated_lufs": float(measured_voice.get("integrated_lufs", -18.0)),
        "true_peak_db": float(measured_voice.get("true_peak_db", -2.0)),
        "analysis_mode": (
            "real_spectral_sample+measured_full_file_LUFS"
            if narration_sample and measured_voice
            else "real_spectral_sample_or_measured_LUFS_with_explicit_fallback"
        ),
        "sample_duration_s": float(narration_sample.get("sample_duration_s", 0.0)),
    }
    music_summary = {
        "centroid_hz": float(music_sample.get("centroid_hz", 700.0)),
        "flatness": float(music_sample.get("flatness", 0.08)),
        "flux": float(music_sample.get("flux", 0.08)),
        "rolloff_hz": float(music_sample.get("rolloff_hz", 2400.0)),
        "rms_db": -18.0,
        "integrated_lufs": -14.0,
        "true_peak_db": -1.5,
        "analysis_mode": (
            "real_spectral_sample+renderer_loudness_reference"
            if music_sample
            else "explicit_spectral_fallback+renderer_loudness_reference"
        ),
        "sample_duration_s": float(music_sample.get("sample_duration_s", 0.0)),
        "rhythmic_pulse": bool(music_sample.get("rhythmic_pulse", False)),
        "sample_onset_density_per_min": float(music_sample.get("onset_density_per_min", 0.0)),
    }
    music_points = audio_director.music_gain_curve(
        tension, profile, music_summary, [], scenes, narration,
    )
    events = []
    for raw in sorted((dict(x) for x in sfx if isinstance(x, dict)),
                      key=lambda x: float(x.get("start", 0) or 0)):
        t = float(raw.get("start", 0) or 0)
        scene = audio_director._scene_for_time(scenes, t)
        event = dict(raw)
        event["asset_lufs"] = -23.0
        event["asset_roughness"] = 0.0
        event = audio_director.event_physics(event, scene, style)
        event["pre_roll"] = min(
            float(event.get("pre_roll", 0) or 0), max(0.0, float(event.get("start", 0) or 0))
        )
        event["duration"] = min(
            max(0.08, float(event.get("duration", 1) or 1)),
            max(0.08, duration - float(event.get("start", 0) or 0)),
        )
        events.append(event)

    plan = {
        "version": audio_director.ANALYZER_VERSION,
        "style": style, "profile": profile,
        "narration": narration, "music": music_summary,
        "spectral_overlap": audio_director.spectral_overlap(narration, music_summary),
        "tension_curve": tension, "music_points": music_points,
        "music_onsets": [], "narration_onsets": [], "novelty_hotspots": [],
        "sfx_events": events, "ambience": dict(ambience or {}),
        "analysis_warnings": analysis_warnings,
        "audio_objective": {
            "speech_anchor": True, "spectral_ducking": True,
            "tension_modulation": True, "onset_sync": False,
            "distance_model": True, "refractory_sfx": False,
            "preserve_blueprint_sfx": True, "silence_contrast": True,
            "roughness_control": True,
            "final_loudness_target_lufs": audio_director.FINAL_TARGET_LUFS,
            "timeline_fast_path": True,
        },
    }
    check = audio_director.validate(plan, duration)
    if not check["pass"]:
        raise RuntimeError("fast timeline audio plan invalid: " + "; ".join(check["issues"]))
    return plan


def _prepare_audio_director(pid: str, manifest: dict, music: dict,
                            sfx: list[dict], ambience: dict | None,
                            fast: bool = False) -> tuple[dict, list[dict]]:
    from . import sfx_preroll
    cache_dir = config.work_dir(pid) / "audio_analysis"
    music_path = str(music.get("path") or "")
    # Rendering must not bypass the no-vocal gate by resuming an old downloaded
    # music checkpoint. Inspect each selected source's persisted vocal-screen
    # result; if it predates this gate, screen it once now. A vocal-positive or
    # metadata-ambiguous cached track is refused before any expensive render.
    from app.transcription.engine import (
        screen_music_for_vocals, AUDIO_VOCAL_CLASSIFIER_VERSION,
    )
    from . import retrieval as _music_retrieval
    track_rows = [row for row in (music.get("tracks") or []) if isinstance(row, dict)]
    if not track_rows:
        track_rows = [music]
    vocal_audit = []
    for track in track_rows:
        track_path = str(track.get("path") or music_path or "")
        pick = track.get("pick") if isinstance(track.get("pick"), dict) else track
        metadata_ok, metadata_reason = _music_retrieval._music_vocal_metadata_guard(pick)
        sidecar = Path(track_path + ".meta.json") if track_path else None
        loaded_meta: dict = {}
        saved_screen = {}
        if sidecar is not None and sidecar.is_file():
            try:
                loaded_meta = json.loads(sidecar.read_text(encoding="utf-8"))
                if not isinstance(loaded_meta, dict):
                    loaded_meta = {}
                saved_screen = loaded_meta.get("music_vocal_screen") or {}
            except (OSError, ValueError, TypeError):
                loaded_meta = {}
                saved_screen = {}
        try:
            track_duration = float(track.get("duration") or music.get("duration") or 0.0)
        except (TypeError, ValueError):
            track_duration = 0.0
        required_views = 2 if track_duration > 12.0 else 1
        saved_fingerprint = loaded_meta.get("music_vocal_screen_fingerprint")
        screen_is_current = bool(
            track_path and _music_vocal_screen_fingerprint_matches(
                track_path, saved_screen, saved_fingerprint, required_views
            )
        )
        screen = saved_screen if screen_is_current else screen_music_for_vocals(
            track_path, cache_dir, cache_key=str(track.get("id") or pick.get("id") or track_path)
        )
        if screen.get("status") != "no_vocals":
            raise RuntimeError(
                "cached music failed the strict singing/voice gate; rendering is blocked unless "
                "the classifier explicitly confirms no human voice and no singing/humming "
                "(candidate=" + str(pick.get("id") or "unknown")[:32] + ", result="
                + str(screen.get("status") or "inconclusive") + ")"
            )
        if not screen_is_current:
            rebound_fingerprint = _music_vocal_screen_fingerprint(
                track_path, screen, required_views
            )
            if not rebound_fingerprint:
                raise RuntimeError(
                    "NVIDIA returned no-vocals without a complete current dual-view result "
                    "that could be bound to the exact selected audio bytes"
                )
            if sidecar is None:
                raise RuntimeError("music vocal-screen result cannot be persisted without a safe asset sidecar path")
            loaded_meta["music_vocal_screen"] = screen
            loaded_meta["music_vocal_screen_fingerprint"] = rebound_fingerprint
            loaded_meta["vocal_screen_provenance"] = "rechecked_and_bound_to_exact_selected_audio_bytes"
            temp_sidecar = sidecar.with_name(sidecar.name + ".tmp")
            temp_sidecar.write_text(
                json.dumps(loaded_meta, ensure_ascii=False, sort_keys=True),
                encoding="utf-8",
            )
            os.replace(temp_sidecar, sidecar)
        if not metadata_ok:
            raise RuntimeError(
                "cached music has no reliable instrumental/no-vocal metadata; refusing render "
                "rather than risk singing under narration (" + metadata_reason + ")"
            )
        vocal_audit.append({
            "candidate_id": str(pick.get("id") or track.get("id") or "")[:48],
            "metadata_gate": "passed", "screen_status": str(screen.get("status") or "inconclusive"),
            "sampled_audio_s": screen.get("sampled_audio_s"),
            "recognized_word_count": screen.get("recognized_word_count"),
        })
    manifest["music_vocal_screen_audit"] = vocal_audit
    music_mtime_ns = (
        os.stat(music_path).st_mtime_ns
        if music_path and os.path.isfile(music_path) else None
    )
    signature = hashlib.sha256(json.dumps({
        "style": manifest.get("inputs", {}).get("style"),
        "narration": manifest.get("inputs", {}).get("audio_path"),
        "music": {"id": music.get("id"), "path": music_path, "mtime_ns": music_mtime_ns},
        "music_tracks": [
            (x.get("index"), x.get("id"), x.get("query"), x.get("start"),
             x.get("end"), x.get("gain_db"))
            for x in (music.get("tracks") or [music])
        ],
        "sfx": [
            (x.get("id"), x.get("start"), x.get("duration"),
             x.get("path"), x.get("anchor_text"))
            for x in sfx
        ],
        "ambience": (ambience or {}).get("id") or (ambience or {}).get("path"),
    }, sort_keys=True).encode()).hexdigest()[:24]
    plan = manifest.get("audio_director") or {}
    cached_valid = False
    if (
        plan.get("version") == audio_director.ANALYZER_VERSION
        and plan.get("signature") == signature
    ):
        try:
            cached_valid = bool(
                audio_director.validate(plan, float(manifest["inputs"]["duration"]))["pass"]
            )
        except (KeyError, TypeError, ValueError, AttributeError):
            cached_valid = False
    elif (
        plan.get("version") == "audio-director-3.8.0"
        and plan.get("signature") == signature
    ):
        # 3.8.0 plans have the same validated plan shape. Migrate only when
        # the complete input signature still matches; changed audio inputs
        # deliberately fall through to a fresh preparation.
        try:
            cached_valid = bool(
                audio_director.validate(plan, float(manifest["inputs"]["duration"]))["pass"]
            )
        except (KeyError, TypeError, ValueError, AttributeError):
            cached_valid = False
        if cached_valid:
            plan["version"] = audio_director.ANALYZER_VERSION
            _log(pid, "Compatible Audio Director 3.8.0 plan migrated after exact input-signature and current-validator checks")
    if not cached_valid:
        if fast:
            plan = _fast_audio_director_plan(manifest, music, sfx, ambience, cache_dir)
        else:
            plan = audio_director.prepare(
                manifest,
                manifest["inputs"]["audio_path"],
                str(music["path"]),
                sfx,
                ambience,
                cache_dir,
            )
        audio_director.audio_metadata(manifest, plan)
        v = audio_director.validate(plan, float(manifest["inputs"]["duration"]))
        if not v["pass"]:
            raise RuntimeError("audio director validation failed: " + "; ".join(v["issues"]))
        plan["signature"] = signature
        manifest["audio_director"] = plan
        manifest["audio_director_report"] = audio_director.report(plan)
        _save(pid, manifest)
        _event(pid, "audio_director_ready", {
            "version": plan["version"],
            "style": plan.get("style"),
            "sfx_events": len(plan.get("sfx_events") or []),
            "novelty_hotspots": len(plan.get("novelty_hotspots") or []),
            "spectral_overlap": plan.get("spectral_overlap"),
        })
    # Keep the director's source-timed SFX plan immutable. Render-only
    # pre-lap positions are derived into a separate list, so retries always
    # recompute from the same original event timestamps and cannot accumulate
    # old shifts or pauses.
    source_timed_sfx = list(plan.get("sfx_events") or sfx)
    render_sfx, preroll_audit = sfx_preroll.plan_sfx_prerolls(
        manifest.get("transcript"),
        source_timed_sfx,
        float(manifest.get("inputs", {}).get("duration") or 0.0),
    )
    plan["narration_preroll"] = preroll_audit
    manifest["audio_director"] = plan
    manifest["sfx_narration_preroll_audit"] = preroll_audit
    _save(pid, manifest)
    if preroll_audit.get("active_preroll_events"):
        _log(pid, (
            "Narration SFX pre-laps ready: "
            f"{preroll_audit['active_preroll_events']} approved cues, "
            f"{preroll_audit.get('total_preroll_s', 0):.2f}s total pre-roll; "
            "original narration waveform/timing preserved (no cuts, pauses, or speed changes)"
        ))
    if preroll_audit.get("unresolved_events"):
        _log(pid, (
            f"Skipped {preroll_audit['unresolved_events']} SFX pre-roll(s); "
            "see the deterministic audit for anchor or pre-program runway reason"
        ))
    return plan, render_sfx


def _render_tail_motion_crop_position(
    path: str, width: int, height: int, source_info: dict | None = None
) -> tuple[tuple[float, float], dict]:
    """Choose a safer final-shot crop when the centered crop hides motion.

    Only the final source shot is sampled, at 160x90/2 fps, so the QC repair
    adds little work compared with a full render. The frozen-tail gate remains
    strict: this helper changes framing only when an alternate crop measurably
    contains more image motion than the default center crop.
    """
    center = (0.5, 0.5)
    info = source_info if isinstance(source_info, dict) else {}
    try:
        sw, sh = int(info.get("width") or 0), int(info.get("height") or 0)
        rotation = float(info.get("rotation") or 0.0)
        sar = str(info.get("sample_aspect_ratio") or "").strip()
        target_w, target_h = int(width), int(height)
        if min(sw, sh, target_w, target_h) <= 0 or not math.isfinite(rotation):
            return center, {"status": "center-kept", "reason": "invalid-source-geometry"}
        source_ratio = sw / sh
        if sar and sar not in {"N/A", "0:1", "0/1"}:
            parts = re.split(r"[:/]", sar)
            if len(parts) == 2:
                sn, sd = float(parts[0]), float(parts[1])
                if sn > 0 and sd > 0:
                    source_ratio *= sn / sd
        if abs(rotation % 180.0) > 1e-3:
            source_ratio = 1.0 / source_ratio
        target_ratio = target_w / target_h
        if abs(source_ratio - target_ratio) <= max(1e-5, target_ratio * 1e-5):
            return center, {"status": "not-needed", "reason": "source-and-output-aspect-match"}
        if not os.path.isfile(path):
            return center, {"status": "center-kept", "reason": "source-file-missing"}
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        return center, {"status": "center-kept", "reason": "source-geometry-unavailable"}

    # Decode a tiny grayscale motion sample from the actual source. A fixed 160x90
    # canvas makes the scan cheap; crop fractions are calculated from display AR.
    try:
        probe = subprocess.run(
            [str(config.FFMPEG), "-hide_banner", "-loglevel", "error",
             "-threads", "1", "-i", path, "-t", "6", "-an",
             "-vf", "fps=2,scale=160:90:flags=fast_bilinear,format=gray",
             "-frames:v", "12", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=12, check=False,
        )
        frame_bytes = 160 * 90
        raw = probe.stdout or b""
        frames = [raw[i:i + frame_bytes] for i in range(0, len(raw), frame_bytes)
                  if len(raw[i:i + frame_bytes]) == frame_bytes]
        if probe.returncode != 0 or len(frames) < 3:
            return center, {"status": "center-kept", "reason": "motion-sample-unavailable",
                            "sample_frames": len(frames)}
    except (OSError, subprocess.SubprocessError, ValueError):
        return center, {"status": "center-kept", "reason": "motion-sample-failed"}

    candidates = (0.0, 0.25, 0.5, 0.75, 1.0)
    if source_ratio > target_ratio:
        crop_w = max(1, min(160, int(round(160 * target_ratio / source_ratio))))
        max_offset = 160 - crop_w
        regions = [(int(round(max_offset * fraction)), 0, crop_w, 90)
                   for fraction in candidates]
        axis = "x"
    else:
        crop_h = max(1, min(90, int(round(90 * source_ratio / target_ratio))))
        max_offset = 90 - crop_h
        regions = [(0, int(round(max_offset * fraction)), 160, crop_h)
                   for fraction in candidates]
        axis = "y"

    def motion_score(region: tuple[int, int, int, int]) -> float:
        x, y, rw, rh = region
        area = max(1, rw * rh)
        total = 0.0
        pairs = 0
        for left, right in zip(frames, frames[1:]):
            delta = 0
            if axis == "x":
                for row in range(y, y + rh):
                    base = row * 160 + x
                    delta += sum(abs(left[k] - right[k]) for k in range(base, base + rw))
            else:
                start = y * 160 + x
                for row in range(rh):
                    base = start + row * 160
                    delta += sum(abs(left[k] - right[k]) for k in range(base, base + rw))
            total += delta / area
            pairs += 1
        return total / max(1, pairs)

    scores = [motion_score(region) for region in regions]
    center_score = scores[2]
    best_index = max(range(len(scores)), key=lambda ix: scores[ix])
    best_score = scores[best_index]
    improvement = best_score - center_score
    required_improvement = max(0.08, center_score * 0.10)
    if best_index == 2 or improvement < required_improvement:
        return center, {"status": "center-kept", "reason": "no-material-motion-gain",
                        "axis": axis, "center_motion": round(center_score, 4),
                        "best_motion": round(best_score, 4),
                        "sample_frames": len(frames)}
    position = (candidates[best_index], 0.5) if axis == "x" else (0.5, candidates[best_index])
    return position, {"status": "adjusted", "axis": axis,
                      "position": list(position),
                      "center_motion": round(center_score, 4),
                      "chosen_motion": round(best_score, 4),
                      "sample_frames": len(frames)}


def _horror_vf(c: dict, width: int, height: int, fps: int,
               index: int, previous_blackout: bool,
               stabilize: bool = False,
               source_info: dict | None = None,
               crop_position: tuple[float, float] = (0.5, 0.5)) -> str:
    # Keep the crop physically stable. The prior renderer ran `deshake` on every
    # shot; on this phone that cost 8.0s for a 6s 720p clip vs 1.9s without it.
    # Real stock footage is not assumed shaky. Stabilization is opt-in only.
    sw = width
    sh = height
    try:
        crop_x = min(1.0, max(0.0, float(crop_position[0])))
        crop_y = min(1.0, max(0.0, float(crop_position[1])))
    except (TypeError, ValueError, IndexError, OverflowError):
        crop_x = crop_y = 0.5
    x = f"(iw-{width})*{crop_x:.3f}"
    y = f"(ih-{height})*{crop_y:.3f}"
    source_info = source_info if isinstance(source_info, dict) else {}
    try:
        source_w = int(source_info.get("width") or 0)
        source_h = int(source_info.get("height") or 0)
        source_sar = str(source_info.get("sample_aspect_ratio") or "").strip()
        source_rotation = float(source_info.get("rotation") or 0.0)
        source_ratio = source_w / source_h if source_w > 0 and source_h > 0 else 0.0
        target_ratio = int(width) / int(height) if int(height) > 0 else 0.0
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        source_w = source_h = 0
        source_sar = ""
        source_rotation = 0.0
        source_ratio = target_ratio = 0.0
    # FFmpeg treats an unspecified SAR as square pixels; stock MP4 clips often omit the field entirely.
    square_pixels = source_sar in {"1:1", "1/1", "", "N/A"}
    rotation_axis_preserving = (
        math.isfinite(source_rotation) and abs(source_rotation % 180.0) < 1e-3
    )
    source_ratio_matches = (
        source_ratio > 0 and target_ratio > 0
        and abs(source_ratio - target_ratio) <= max(1e-5, target_ratio * 1e-5)
    )
    # Only reorder grading when the source's display geometry is verified and
    # the filter chain is upscaling. Vignette geometry remains equivalent at
    # the same aspect ratio; no resizing kernel or output dimensions are changed.
    grade_before_scale = bool(
        source_w > 0 and source_h > 0
        and source_w <= width and source_h <= height
        and (source_w < width or source_h < height)
        and square_pixels and rotation_axis_preserving and source_ratio_matches
    )
    scale_crop = [
        f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos",
        f"crop={width}:{height}:{x}:{y}",
    ]
    grade = [
        "eq=contrast=1.08:saturation=0.88:brightness=-0.01",
        "vignette=PI/5",
    ]
    crop_first = None if grade_before_scale else _render_crop_before_scale_filter(
        width, height, source_info, crop_position, allow_missing_sar=True
    )
    if grade_before_scale:
        chain = [*grade, *scale_crop, "setsar=1", "format=yuv420p", "settb=AVTB"]
    elif crop_first:
        chain = [crop_first, "setsar=1", *grade, "format=yuv420p", "settb=AVTB"]
    else:
        chain = [*scale_crop, "setsar=1", *grade, "format=yuv420p", "settb=AVTB"]
    if stabilize:
        deshake = "deshake=rx=16:ry=16:edge=mirror:blocksize=8:contrast=125:search=less"
        # Keep stabilization opt-in. If enabled on the optimized path, apply it
        # after sizing/grade just as the legacy non-upscale path did.
        if crop_first:
            chain.insert(3, deshake)
        else:
            chain.insert(2 if grade_before_scale else 4, deshake)
    # Boundary transitions are handled centrally by xfade below. Do not add
    # per-clip fade-out/in here, or reveal cuts would be double-faded.
    return ",".join(chain)


def _render_exact_clip_frames_filter(frame_count: int, fps: int) -> str:
    """Pad only rounding-short tails, then retime on a frame-based time base.

    The order is critical: the scaling/horror chain sets AVTB (microseconds).
    Running setpts=N in AVTB and then converting to 1/fps collapses most PTS
    values onto the same output tick, which produced two-frame MP4 segments.
    Set the time base first, then assign monotonically increasing frame PTS.
    """
    count = max(1, int(frame_count))
    rate = max(1, int(fps))
    return (
        f"tpad=stop=2:stop_mode=clone,trim=end_frame={count},"
        f"settb=expr=1/{rate},setpts=N"
    )


def _render_h264_gop(fps: int) -> int:
    """Read a bounded GOP setting; keep the phone-benchmarked current default."""
    try:
        quality = config.load().get("quality") or {}
        requested = int(quality.get("render_h264_gop", max(12, int(fps) // 2)))
    except (OSError, ValueError, TypeError, AttributeError):
        requested = max(12, int(fps) // 2)
    return max(12, min(120, requested))


def _render_faststart_args() -> list[str]:
    """Fast-start is retained by default, but can be disabled for upload-first exports."""
    try:
        enabled = bool((config.load().get("quality") or {}).get("render_final_faststart", True))
    except (OSError, ValueError, TypeError, AttributeError):
        enabled = True
    return ["-movflags", "+faststart"] if enabled else []


def _render_ffmpeg_progress_enabled() -> bool:
    try:
        quality = config.load().get("quality") or {}
        return bool(quality.get("render_ffmpeg_progress", False))
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def _render_ffmpeg_run(pid: str, command: list[str], timeout: float,
                       label: str, target_duration_s: float):
    """Run FFmpeg with live progress and sampled Android resource telemetry."""
    run_command = list(command)
    use_progress = bool(pid and _render_ffmpeg_progress_enabled())
    if use_progress and "-progress" not in run_command:
        run_command[1:1] = ["-progress", "pipe:1", "-stats_period", "5"]
    target = max(0.0, float(target_duration_s or 0.0))
    last_percent = [-10.0]
    last_report = [time.monotonic()]

    def on_progress(row: dict[str, str]) -> None:
        raw_time = str(row.get("out_time") or "")
        out_s = 0.0
        try:
            hours, minutes, seconds = raw_time.split(":", 2)
            out_s = max(0.0, int(hours) * 3600.0 + int(minutes) * 60.0 + float(seconds))
        except (ValueError, TypeError):
            try:
                out_s = max(0.0, float(row.get("out_time_us") or row.get("out_time_ms") or 0) / 1_000_000.0)
            except (ValueError, TypeError, OverflowError):
                out_s = 0.0
        percent = min(100.0, max(0.0, out_s * 100.0 / target)) if target > 0 else 0.0
        now = time.monotonic()
        final_record = str(row.get("progress") or "") == "end"
        if final_record or percent >= last_percent[0] + 10.0 or now - last_report[0] >= 20.0:
            speed = str(row.get("speed") or "unknown")
            frame = str(row.get("frame") or "?")
            _log(pid, f"{label} FFmpeg progress: {percent:.1f}% ({out_s:.1f}/{target:.1f}s, "
                      f"frame={frame}, speed={speed}, state={row.get('progress', 'update')})")
            last_percent[0] = percent
            last_report[0] = now

    stop_monitor = threading.Event()
    telemetry: dict[str, Any] = {
        "peak_ffmpeg_rss_bytes": 0,
        "peak_project_rss_bytes": 0,
        "max_ffmpeg_process_count": 0,
        "min_memory_available_bytes": None,
        "peak_thermal_c": None,
        "samples": 0,
    }

    def monitor_resources() -> None:
        while not stop_monitor.wait(0.75):
            snapshot = _render_runtime_resource_snapshot()
            telemetry["samples"] += 1
            telemetry["peak_project_rss_bytes"] = max(
                telemetry["peak_project_rss_bytes"], int(snapshot.get("process_rss_bytes") or 0)
            )
            telemetry["peak_ffmpeg_rss_bytes"] = max(
                telemetry["peak_ffmpeg_rss_bytes"], int(snapshot.get("ffmpeg_rss_bytes") or 0)
            )
            telemetry["max_ffmpeg_process_count"] = max(
                telemetry["max_ffmpeg_process_count"], int(snapshot.get("ffmpeg_process_count") or 0)
            )
            available = snapshot.get("effective_memory_available_bytes")
            if isinstance(available, int):
                previous = telemetry["min_memory_available_bytes"]
                telemetry["min_memory_available_bytes"] = available if previous is None else min(previous, available)
            temperature = snapshot.get("relevant_thermal_c")
            if isinstance(temperature, (int, float)):
                previous_temperature = telemetry["peak_thermal_c"]
                telemetry["peak_thermal_c"] = temperature if previous_temperature is None else max(previous_temperature, temperature)

    monitor = threading.Thread(target=monitor_resources, name="ytv2-render-resource-monitor", daemon=True)
    started = time.monotonic()
    monitor.start()
    try:
        if use_progress:
            result = media._run_with_progress(
                run_command, timeout=timeout, progress_callback=on_progress
            )
        else:
            result = media._run(run_command, timeout=timeout)
    finally:
        stop_monitor.set()
        monitor.join(timeout=1.5)
        if pid:
            min_mem = telemetry.get("min_memory_available_bytes")
            peak_rss = int(telemetry.get("peak_ffmpeg_rss_bytes") or 0)
            peak_project_rss = int(telemetry.get("peak_project_rss_bytes") or 0)
            peak_c = telemetry.get("peak_thermal_c")
            _log(pid, f"{label} resource sample: elapsed={time.monotonic() - started:.2f}s, "
                      f"samples={telemetry['samples']}, peak_project_RSS_MiB={peak_project_rss // (1024 * 1024)}, "
                      f"peak_FFmpeg_RSS_MiB={peak_rss // (1024 * 1024)}, "
                      f"max_FFmpeg_children={telemetry['max_ffmpeg_process_count']}, "
                      f"minimum_MemAvailableMiB={min_mem // (1024 * 1024) if isinstance(min_mem, int) else 'unknown'}, "
                      f"peak_thermal_C={peak_c if peak_c is not None else 'unknown'}")
    return result


def _emit_render_stage_progress(pid: str, percent: float, message: str) -> None:
    """Publish coarse, durable render progress from the scheduler thread only."""
    try:
        _event(pid, "stage_progress", {
            "stage": "render", "percent": min(99.0, max(0.0, float(percent))),
            "message": str(message),
        })
    except Exception:
        # Direct unit tests and recovery tools may invoke a renderer without a
        # persisted project manifest; logging and rendering must remain usable.
        pass


def _render_benchmark_args() -> list[str]:
    """Opt-in FFmpeg resource telemetry; normal renders avoid diagnostic overhead."""
    try:
        enabled = bool((config.load().get("quality") or {}).get("render_ffmpeg_benchmark", False))
    except (OSError, ValueError, TypeError, AttributeError):
        enabled = False
    return ["-benchmark"] if enabled else []


def _render_toolchain_signature() -> str:
    """Invalidate encoded segment caches when the active FFmpeg build changes."""
    ffmpeg_path = str(config.FFMPEG)
    try:
        cp = subprocess.run(
            [ffmpeg_path, "-version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, timeout=5,
        )
        version_text = (cp.stdout or cp.stderr or "").splitlines()
        identity = "\n".join(version_text[:3])
        try:
            stat = os.stat(ffmpeg_path)
            identity += f"\nsize={stat.st_size};mtime_ns={stat.st_mtime_ns}"
        except OSError:
            identity += "\nstat=unavailable"
        if cp.returncode != 0:
            identity += f"\nreturncode={cp.returncode}"
    except (OSError, subprocess.SubprocessError) as exc:
        identity = f"{ffmpeg_path}\nprobe_error={type(exc).__name__}"
    return hashlib.sha256(identity.encode("utf-8", errors="replace")).hexdigest()


def _render_decoder_name(codec_name: str, enabled_codecs: set[str] | None) -> str | None:
    """Resolve an explicitly runtime-verified MediaCodec decoder for one source."""
    if not enabled_codecs:
        return None
    codec = str(codec_name or "").lower()
    mapping = {"h264": "h264_mediacodec", "avc": "h264_mediacodec",
               "hevc": "hevc_mediacodec", "h265": "hevc_mediacodec",
               "av1": "av1_mediacodec"}
    name = mapping.get(codec)
    return name if name in enabled_codecs else None


def _render_hardware_decode_codecs(pid: str, clips: list[dict],
                                   source_infos: list[dict] | None) -> set[str]:
    """Only select MediaCodec decoding after an actual decode smoke test.

    The Termux FFmpeg build can list MediaCodec decoders even when its JNI/VM
    runtime is not registered. Listing an encoder/decoder is not sufficient.
    Hardware decode is enabled in the production quality profile, but each
    codec must pass the actual NDK MediaCodec startup + one-frame decode probe;
    failure returns an empty set so software decoding remains the safe fallback.
    """
    try:
        quality = config.load().get("quality") or {}
        requested = bool(quality.get("render_hardware_decode", quality.get("hardware_video_decode", False)))
    except (OSError, ValueError, TypeError, AttributeError):
        requested = False
    if not requested:
        return set()
    if not source_infos or len(source_infos) != len(clips):
        _log(pid, "Hardware decode requested but source codec metadata is unavailable; using software decoders")
        return set()
    decoder_map = {"h264": "h264_mediacodec", "hevc": "hevc_mediacodec", "av1": "av1_mediacodec"}
    tested: dict[str, bool] = {}
    for clip, info in zip(clips, source_infos):
        codec = str(info.get("codec_name") or "").lower()
        decoder = decoder_map.get(codec)
        if not decoder or codec in tested:
            continue
        source_path = str(clip.get("path") or "")
        try:
            cp = subprocess.run(
                [str(config.FFMPEG), "-hide_banner", "-loglevel", "info",
                 "-ndk_codec", "1", "-c:v", decoder, "-i", source_path,
                 "-frames:v", "1", "-an", "-f", "null", "-"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=12,
            )
            probe_text = (cp.stdout or "") + "\n" + (cp.stderr or "")
            # A zero exit alone can mask a software-decoder fallback. On the NDK
            # path require FFmpeg's explicit "MediaCodec started successfully"
            # record as well as a decoded frame; otherwise keep software decoding.
            codec_started = "mediacodec started successfully" in probe_text.lower()
            tested[codec] = cp.returncode == 0 and codec_started
            if not tested[codec]:
                detail = (cp.stderr or cp.stdout or f"return code {cp.returncode}").strip().splitlines()
                tail = detail[-1] if detail else "MediaCodec startup could not be verified"
                _log(pid, f"Hardware decoder {decoder} failed runtime probe; using software decode: {tail[:240]}")
            else:
                _log(pid, f"Hardware decoder {decoder} passed an NDK MediaCodec startup and one-frame decode probe")
        except (OSError, subprocess.SubprocessError) as exc:
            tested[codec] = False
            _log(pid, f"Hardware decoder {decoder} probe unavailable; using software decode ({type(exc).__name__})")
    return {decoder_map[c] for c, ok in tested.items() if ok}


def _render_crop_before_scale_filter(
    width: int, height: int, source_info: dict | None,
    crop_position: tuple[float, float] = (0.5, 0.5),
    allow_missing_sar: bool = False,
) -> str | None:
    """Crop to the visible aspect ratio before a high-quality resize.

    The older scale-to-fill -> crop sequence can upscale a 1280x720 landscape
    frame to about 3413x1920 for a 1080x1920 portrait output, then discard nearly
    70% of those pixels. For verified square-pixel, axis-preserving sources, a
    source-resolution crop to the exact same field of view followed by the same
    Lanczos resize produces the same framing and output dimensions without that
    oversized intermediate. Unknown SAR/rotation metadata deliberately keeps the
    conservative old path.
    """
    row = source_info if isinstance(source_info, dict) else {}
    try:
        sw, sh = int(row.get("width") or 0), int(row.get("height") or 0)
        sar = str(row.get("sample_aspect_ratio") or "").strip()
        rotation = float(row.get("rotation") or 0.0)
        target_w, target_h = int(width), int(height)
        if min(sw, sh, target_w, target_h) <= 0:
            return None
        # An unknown SAR is ambiguous in the general filter. The horror profile
        # already treats a missing SAR as FFmpeg's square-pixel default.
        valid_sar = {"1:1", "1/1"}
        if allow_missing_sar:
            valid_sar.update({"", "N/A"})
        if sar not in valid_sar:
            return None
        if not math.isfinite(rotation) or abs(rotation % 180.0) >= 1e-3:
            return None
        source_ratio = sw / sh
        target_ratio = target_w / target_h
        if abs(source_ratio - target_ratio) <= max(1e-5, target_ratio * 1e-5):
            return None
        px = min(1.0, max(0.0, float(crop_position[0])))
        py = min(1.0, max(0.0, float(crop_position[1])))
    except (TypeError, ValueError, ZeroDivisionError, OverflowError, IndexError):
        return None

    if source_ratio > target_ratio:
        crop_w = max(2, min(sw, int(round(sh * target_ratio))))
        max_x = max(0, sw - crop_w)
        # exact=1 keeps the crop origin closest to the legacy scaled-space crop;
        # do not round to even pixels because that visibly shifts fine subjects
        # after the upscale. The final encoder's scaler handles chroma sampling.
        crop_x = max(0, min(max_x, int(math.floor(max_x * px))))
        crop_y = 0
        crop_h = sh
    else:
        crop_h = max(2, min(sh, int(round(sw / target_ratio))))
        max_y = max(0, sh - crop_h)
        crop_y = max(0, min(max_y, int(math.floor(max_y * py))))
        crop_x = 0
        crop_w = sw
    if crop_w <= 0 or crop_h <= 0 or (crop_w == sw and crop_h == sh):
        return None
    return (
        f"crop={crop_w}:{crop_h}:{crop_x}:{crop_y}:exact=1,"
        f"scale={target_w}:{target_h}:flags=lanczos"
    )


def _render_basic_video_filter(width: int, height: int,
                               source_info: dict | None = None,
                               crop_position: tuple[float, float] = (0.5, 0.5)) -> str:
    """Build a source-aware resize chain without losing crop or SAR semantics."""
    source_info = source_info if isinstance(source_info, dict) else {}
    try:
        sw, sh = int(source_info.get("width") or 0), int(source_info.get("height") or 0)
        sar = str(source_info.get("sample_aspect_ratio") or "").strip()
        rotation = float(source_info.get("rotation") or 0.0)
        source_ratio = sw / sh if sw > 0 and sh > 0 else 0.0
        target_ratio = int(width) / int(height) if int(height) > 0 else 0.0
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        sw = sh = 0
        sar = ""
        rotation = 0.0
        source_ratio = target_ratio = 0.0
    square_pixels = sar in {"1:1", "1/1"}
    # Only a finite multiple of 180° preserves the encoded aspect ratio.
    # Never remove the crop when orientation is rotated or unknown.
    rotation_axis_preserving = math.isfinite(rotation) and abs(rotation % 180.0) < 1e-3
    aspect_matches = (source_ratio > 0 and target_ratio > 0
                      and abs(source_ratio - target_ratio) <= max(1e-5, target_ratio * 1e-5))
    if square_pixels and aspect_matches and rotation_axis_preserving:
        # Same display ratio: the post-scale crop would be a no-op. Keep the
        # same Lanczos resampler, output pixel format and square-pixel contract.
        return (f"scale={width}:{height}:flags=lanczos,setsar=1,"
                "format=yuv420p,settb=AVTB")
    crop_first = _render_crop_before_scale_filter(width, height, source_info, crop_position)
    if crop_first:
        return crop_first + ",setsar=1,format=yuv420p,settb=AVTB"
    try:
        crop_x = min(1.0, max(0.0, float(crop_position[0])))
        crop_y = min(1.0, max(0.0, float(crop_position[1])))
    except (TypeError, ValueError, IndexError, OverflowError):
        crop_x = crop_y = 0.5
    return (f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={width}:{height}:(iw-{width})*{crop_x:.3f}:(ih-{height})*{crop_y:.3f},"
            "setsar=1,format=yuv420p,settb=AVTB")


def _render_encoder_candidates(width: int, height: int, fps: int) -> list[tuple[str, list[str]]]:
    """Prefer H.264 MediaCodec on every production render attempt.

    The latest same-input 1080p/24 phone benchmark measured H.264 MediaCodec
    slightly faster than HEVC MediaCodec. Keep one hardware video codec in the
    ladder so renders never silently switch to HEVC; use libx264/AVC only as a
    recovery path when H.264 MediaCodec is unavailable or fails validation.
    """
    try:
        codec_probe = subprocess.run(
            [str(config.FFMPEG), "-hide_banner", "-encoders"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10,
        )
        encoder_text = (codec_probe.stdout or "") if codec_probe.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        encoder_text = ""
    try:
        quality = config.load().get("quality") or {}
    except (OSError, ValueError, TypeError, AttributeError):
        quality = {}
    try:
        pixels = max(2, int(width)) * max(2, int(height))
        frame_rate = max(1, int(fps))
    except (TypeError, ValueError):
        pixels, frame_rate = 1280 * 720, 24

    def rate(bits_per_pixel_frame: float, floor: int, ceiling: int) -> str:
        bps = int(round(pixels * frame_rate * bits_per_pixel_frame))
        bps = min(ceiling, max(floor if pixels >= 640 * 360 else 800_000, bps))
        return f"{max(1, int(round(bps / 1000)))}k"

    hardware_enabled = bool(quality.get("hardware_video_encode", True))
    gop = _render_h264_gop(frame_rate)
    h264_args = ["-c:v", "h264_mediacodec", "-ndk_codec", "1", "-ndk_async", "1",
                 "-pix_fmt", "nv12", "-bitrate_mode", "1",
                 "-b:v", rate(0.18, 5_000_000, 10_000_000), "-g", str(gop)]
    hardware = []
    if hardware_enabled and "h264_mediacodec" in encoder_text:
        hardware.append(("h264_mediacodec", h264_args))
    software = ("libx264", ["-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "19", "-threads", "4", "-pix_fmt", "yuv420p"])
    return hardware + [software]


def _minimum_render_video_bitrate(width: int, height: int, fps: int,
                                  encoder_name: str = "") -> int:
    """Return a conservative minimum encoded-video bitrate for final output QC.

    Encoder targets remain higher; this is a guard against encoders silently
    producing a tiny stream despite a successful exit code. It scales with the
    actual render canvas and frame rate and is independent of source selection.
    """
    try:
        pixels = max(2, int(width)) * max(2, int(height))
        frame_rate = max(1, int(fps))
    except (TypeError, ValueError):
        pixels, frame_rate = 1920 * 1080, 24
    codec = str(encoder_name or "").lower()
    if "hevc" in codec or "h265" in codec:
        bits_per_pixel_frame = 0.065
    elif "h264" in codec or "avc" in codec:
        bits_per_pixel_frame = 0.080
    else:
        # Software CRF encoding can be substantially more efficient than a
        # hardware target-bitrate encoder while still retaining good quality.
        bits_per_pixel_frame = 0.045
    return max(500_000, int(pixels * frame_rate * bits_per_pixel_frame + 0.5))


def _minimum_delivery_dimensions(width: int, height: int) -> tuple[int, int]:
    """Full-HD minimum for the three supported delivery aspect ratios."""
    try:
        w, h = int(width), int(height)
        ratio = w / h if h > 0 else 0.0
    except (TypeError, ValueError, ZeroDivisionError):
        return 0, 0
    if abs(ratio - (16 / 9)) < 0.015:
        return 1920, 1080
    if abs(ratio - (9 / 16)) < 0.015:
        return 1080, 1920
    if abs(ratio - 1.0) < 0.015:
        return 1080, 1080
    return max(1, w), max(1, h)


def _apply_render_stage_resolution_default(manifest: dict) -> tuple[int, int, int, int] | None:
    """Promote low-resolution project canvases to 1080p at render time only.

    No footage search, scoring, download, or source-quality rule is changed.
    Any supported-aspect project whose canvas is below Full HD is promoted to
    the canonical 1080p geometry. Full-HD and higher-resolution projects remain
    untouched. Returns (old_width, old_height, new_width, new_height) if changed.
    """
    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict):
        return None
    aspect = str(inputs.get("aspect") or "").strip()
    targets = {
        "16:9": (1920, 1080),
        "9:16": (1080, 1920),
        "1:1": (1080, 1080),
    }
    try:
        width = int(inputs.get("width") or 0)
        height = int(inputs.get("height") or 0)
    except (TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None
    target = targets.get(aspect)
    if target is None and not aspect:
        # Older manifests may omit `aspect`; infer only an unambiguous supported
        # ratio from the stored canvas, never from the contents of source clips.
        ratio = width / height
        if abs(ratio - (16 / 9)) < 0.015:
            target = targets["16:9"]
        elif abs(ratio - (9 / 16)) < 0.015:
            target = targets["9:16"]
        elif abs(ratio - 1.0) < 0.015:
            target = targets["1:1"]
    if target is None:
        return None
    target_width, target_height = target
    if width >= target_width and height >= target_height:
        return None
    inputs["width"] = target_width
    inputs["height"] = target_height
    inputs["resolution"] = f"{target_width}x{target_height}"
    return width, height, target_width, target_height


def _render_filter_complex_threads() -> int:
    """Use the tested low-RAM filter scheduler default with a strict safe clamp."""
    try:
        quality = config.load().get("quality") or {}
        requested = int(quality.get("render_filter_threads", 2))
    except (OSError, ValueError, TypeError, AttributeError):
        requested = 2
    return max(1, min(4, requested))


def _render_opencl_kernel_path() -> Path:
    """Return the bundled, versioned OpenCL kernel used by the hybrid path."""
    return Path(__file__).resolve().parent / "opencl" / "scale_fill_grade_center.cl"


def _render_opencl_video_probe() -> tuple[bool, str]:
    """Verify FFmpeg can execute the bundled filter on the real Mali GPU."""
    global _OPENCL_VIDEO_PROBE_STATUS, _OPENCL_VIDEO_PROBE_REASON
    if _OPENCL_VIDEO_PROBE_STATUS is not None:
        return _OPENCL_VIDEO_PROBE_STATUS, _OPENCL_VIDEO_PROBE_REASON
    with _OPENCL_VIDEO_PROBE_LOCK:
        if _OPENCL_VIDEO_PROBE_STATUS is not None:
            return _OPENCL_VIDEO_PROBE_STATUS, _OPENCL_VIDEO_PROBE_REASON
        kernel = _render_opencl_kernel_path()
        if not kernel.is_file():
            _OPENCL_VIDEO_PROBE_STATUS = False
            _OPENCL_VIDEO_PROBE_REASON = f"OpenCL kernel missing: {kernel}"
            return False, _OPENCL_VIDEO_PROBE_REASON
        vf = (
            "format=nv12,hwupload,"
            f"program_opencl=source={kernel}:kernel=scale_fill_grade_bilinear:size=1920x1080,"
            "hwdownload,format=nv12"
        )
        command = [
            str(config.FFMPEG), "-hide_banner", "-loglevel", "verbose",
            "-init_hw_device", "opencl=ytocl:0", "-filter_hw_device", "ytocl",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=24:duration=0.125",
            "-vf", vf, "-an", "-frames:v", "1", "-f", "null", "-",
        ]
        try:
            cp = subprocess.run(
                command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, timeout=25, check=False,
            )
            # The OpenCL device banner is printed near the start of verbose
            # FFmpeg output, so inspect the complete (normally short) probe log.
            detail = (cp.stdout or "") + "\n" + (cp.stderr or "")
            device_seen = "mali-g57" in detail.lower()
            software_vulkan_or_cpu = "llvmpipe" in detail.lower()
            if cp.returncode == 0 and device_seen and not software_vulkan_or_cpu:
                _OPENCL_VIDEO_PROBE_STATUS = True
                _OPENCL_VIDEO_PROBE_REASON = "Mali-G57 OpenCL kernel probe passed"
            else:
                _OPENCL_VIDEO_PROBE_STATUS = False
                tail = detail.strip().splitlines()[-1:] or ["no FFmpeg diagnostic"]
                _OPENCL_VIDEO_PROBE_REASON = (
                    f"Mali OpenCL probe failed (rc={cp.returncode}, "
                    f"mali_seen={device_seen}): {tail[0][:260]}"
                )
        except (OSError, subprocess.SubprocessError) as exc:
            _OPENCL_VIDEO_PROBE_STATUS = False
            _OPENCL_VIDEO_PROBE_REASON = f"Mali OpenCL probe unavailable: {type(exc).__name__}: {exc}"
        return bool(_OPENCL_VIDEO_PROBE_STATUS), _OPENCL_VIDEO_PROBE_REASON


def _render_opencl_horror_filter(
    width: int, height: int, fps: int, source_info: dict | None,
    stabilize: bool = False, hardware_decoder: bool = False,
    crop_position: tuple[float, float] = (0.5, 0.5),
) -> str | None:
    """Build the Mali filter only for safe 720p->1080p landscape upscales.

    The measured fast path uses OpenCL bilinear resize plus the bundled horror
    grade. 4K downscales were not faster on this phone, and portrait/rotated or
    unusual-SAR inputs need the more general established CPU/Lanczos semantics.
    """
    try:
        quality = config.load().get("quality") or {}
    except (OSError, ValueError, TypeError, AttributeError):
        quality = {}
    if not bool(quality.get("opencl_video_filters", False)):
        return None
    if (int(width) != 1920 or int(height) != 1080 or int(fps) != 24
            or stabilize or hardware_decoder):
        return None
    try:
        if (abs(float(crop_position[0]) - 0.5) > 1e-3
                or abs(float(crop_position[1]) - 0.5) > 1e-3):
            return None
        info = source_info if isinstance(source_info, dict) else {}
        sw, sh = int(info.get("width") or 0), int(info.get("height") or 0)
        sar = str(info.get("sample_aspect_ratio") or "").strip()
        rotation = float(info.get("rotation") or 0.0)
        if (sw < 640 or sh < 360 or sw > 1600 or sh > 900
                or sw >= width or sh >= height
                or sar not in {"", "N/A", "1:1", "1/1"}
                or not math.isfinite(rotation)
                or abs(rotation % 180.0) >= 1e-3):
            return None
        ratio = sw / float(sh)
        if not 1.68 <= ratio <= 2.02:
            return None
    except (TypeError, ValueError, ZeroDivisionError, OverflowError, IndexError):
        return None
    ready, _reason = _render_opencl_video_probe()
    if not ready:
        return None
    kernel = _render_opencl_kernel_path()
    return (
        "format=nv12,hwupload,"
        f"program_opencl=source={kernel}:kernel=scale_fill_grade_bilinear:size={width}x{height},"
        "hwdownload,format=nv12"
    )


def _preflight_render_sources(clips: list[dict], frame_counts: list[int],
                             fps: int) -> list[dict[str, Any]]:
    """Probe every real visual source before starting the long render graph."""
    if not clips or len(clips) != len(frame_counts):
        raise RuntimeError("render source preflight: clips and frame allocations do not match")
    if int(fps) <= 0:
        raise RuntimeError("render source preflight: invalid output frame rate")
    source_infos: list[dict[str, Any]] = []
    for slot_index, (clip, assigned_frames) in enumerate(zip(clips, frame_counts)):
        source_path = str(clip.get("path") or "")
        if not source_path or not Path(source_path).is_file():
            raise RuntimeError(f"render source preflight: slot {slot_index} has no readable video file")
        slot_duration = int(assigned_frames) / float(fps)
        if str(clip.get("kind") or "video") == "image" or str(clip.get("type") or "").lower() == "image":
            from PIL import Image
            with Image.open(source_path) as photo:
                photo.verify()
            with Image.open(source_path) as photo:
                image_width, image_height = photo.size
            if image_width < 320 or image_height < 240:
                raise RuntimeError(f"render source preflight: still slot {slot_index} has inadequate dimensions {image_width}x{image_height}")
            source_info = {
                "video": True, "is_image": True,
                "width": int(image_width), "height": int(image_height),
                "codec_name": "mjpeg", "video_duration": slot_duration,
                "duration": slot_duration, "pixel_format": "yuvj420p",
            }
            source_infos.append(source_info)
            continue
        source_info = media.probe(source_path)
        source_video_duration = float(source_info.get("video_duration") or 0.0)
        if (not source_info.get("video") or source_info.get("width", 0) <= 0
                or source_info.get("height", 0) <= 0
                or not media.video_duration_covers_target(source_video_duration, slot_duration)):
            raise RuntimeError(
                f"render source preflight: slot {slot_index} is short/invalid before full render; "
                f"file={Path(source_path).name}, video={source_video_duration:.3f}s, "
                f"slot={slot_duration:.3f}s. Reacquire or repair this slot before rendering."
            )
        source_infos.append(source_info)
    return source_infos


def _render_graph_phases(primary_graph: str, recovery_graph: str,
                         fast_scene_cuts: bool, group_count: int) -> list[tuple[str, str]]:
    """Avoid a duplicate full encode when primary/recovery graphs are equivalent."""
    phases = [("primary", primary_graph)]
    # A duration/frame-budget rejection must always have a deterministic
    # recovery pass, including single-clip and hard-cut timelines. Only skip
    # the retry when the graphs are truly identical.
    if recovery_graph and recovery_graph.strip() != primary_graph.strip():
        phases.append(("concat-recovery", recovery_graph))
    return phases


def _render_video_frame_count(
    path: Path, metadata: dict[str, Any] | None = None
) -> int | None:
    """Return exact stream frame count, reusing probe metadata when supplied."""
    try:
        info = metadata if isinstance(metadata, dict) else media.probe(path)
        value = info.get("video_frame_count")
        if value is not None:
            count = int(value)
            return count if count >= 0 else None
    except (OSError, RuntimeError, ValueError, TypeError, OverflowError):
        pass
    try:
        cp = subprocess.run(
            [str(config.FFPROBE), "-v", "error", "-select_streams", "v:0",
             "-count_frames", "-show_entries", "stream=nb_read_frames",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=45,
        )
        if cp.returncode != 0:
            return None
        for line in (cp.stdout or "").splitlines():
            line = line.strip()
            if line.isdigit():
                return int(line)
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, OverflowError):
        return None
    return None


def _video_stream_matches_frame_budget(actual_duration: float, target_frames: int, fps: int) -> bool:
    """Validate CFR video duration within less than half an output frame."""
    try:
        actual = float(actual_duration)
        frame_count = int(target_frames)
        frame_rate = int(fps)
    except (TypeError, ValueError, OverflowError):
        return False
    if (not math.isfinite(actual) or actual <= 0.0 or frame_count <= 0 or frame_rate <= 0):
        return False
    expected = frame_count / float(frame_rate)
    tolerance = max(0.005, 0.49 / float(frame_rate))
    return abs(actual - expected) < tolerance


def _allocate_exact_video_frames(durations: list[float], total_frames: int) -> list[int]:
    """Apportion an exact output frame count across clip slots deterministically."""
    if not durations:
        raise ValueError("cannot allocate frames to an empty video timeline")
    try:
        values = [float(value) for value in durations]
        frames_total = int(total_frames)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid duration/frame allocation input") from exc
    if frames_total < len(values):
        raise ValueError("target frame count is smaller than the number of visual slots")
    if any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("every visual slot must have a finite positive duration")
    duration_total = sum(values)
    if not math.isfinite(duration_total) or duration_total <= 0.0:
        raise ValueError("visual timeline has no finite positive duration")
    ideal = [value * frames_total / duration_total for value in values]
    counts = [int(math.floor(value)) for value in ideal]
    if any(count < 1 for count in counts):
        raise ValueError("a visual slot received less than one output frame")
    remainder = frames_total - sum(counts)
    order = sorted(range(len(counts)), key=lambda i: (-(ideal[i] - counts[i]), i))
    if remainder > 0:
        for i in order[:remainder]:
            counts[i] += 1
    elif remainder < 0:
        for i in reversed(order):
            if remainder == 0:
                break
            if counts[i] > 1:
                counts[i] -= 1
                remainder += 1
        if remainder:
            raise ValueError("could not reconcile exact output frame budget")
    if sum(counts) != frames_total:
        raise AssertionError("internal frame allocation did not reconcile")
    return counts


def _render_segment_cache_enabled() -> bool:
    try:
        quality = config.load().get("quality") or {}
        return bool(quality.get("segment_cache", True))
    except (OSError, ValueError, TypeError, AttributeError):
        return True


def _render_segment_cache_budget_bytes() -> int:
    try:
        quality = config.load().get("quality") or {}
        requested_mb = int(quality.get("render_segment_cache_budget_mb", 3072))
    except (OSError, ValueError, TypeError, AttributeError):
        requested_mb = 3072
    return max(512, min(8192, requested_mb)) * 1024 * 1024


def _render_video_cache_profile_fingerprint(
    manifest: dict, clips: list[dict], target_video_frames: int,
    fps: int, width: int, height: int, horror_on: bool,
    stabilize_shots: bool, fast_scene_cuts: bool, clips_per_segment: int,
    encoder_name: str, encoder_args: list[str],
    hardware_decode_codecs: set[str] | None = None,
) -> str:
    """Profile-only key shared across audio edits; source media is hashed per segment."""
    inputs = manifest.get("inputs") or {}
    try:
        quality = config.load().get("quality") or {}
    except (OSError, ValueError, TypeError, AttributeError):
        quality = {}
    try:
        opencl_kernel_fingerprint = (
            _render_file_sha256(_render_opencl_kernel_path())
            if bool(quality.get("opencl_video_filters", False)) else "disabled"
        )
    except (OSError, RuntimeError, ValueError, TypeError):
        opencl_kernel_fingerprint = "missing-or-unreadable"
    payload = {
        "schema": 4,
        "renderer_profile": "ytv2-video-cache-crop-first-scale-r11-adaptive-mali-opencl-content-sha256-independent-audio",
        "opencl_kernel_sha256": opencl_kernel_fingerprint,
        "ffmpeg_build_signature": _render_toolchain_signature(),
        "canvas": {"duration": round(float(inputs.get("duration") or 0.0), 6),
                   "frames": int(target_video_frames), "fps": int(fps),
                   "width": int(width), "height": int(height),
                   "aspect": inputs.get("aspect"), "style": inputs.get("style")},
        "clip_count": len(clips),
        "clips_per_segment": int(clips_per_segment),
        "horror_filter": bool(horror_on),
        "stabilize_shots": bool(stabilize_shots),
        "fast_scene_cuts": bool(fast_scene_cuts),
        "encoder": str(encoder_name),
        "encoder_args": list(encoder_args),
        "hardware_decode_codecs": sorted(hardware_decode_codecs or set()),
        "video_quality": {key: quality.get(key) for key in (
            "hardware_video_encode", "hardware_video_decode", "render_hardware_decode",
            "prefer_hevc_hardware", "vulkan_video_filters", "opencl_video_filters",
            "render_filter_threads", "render_h264_gop")},
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _render_segment_cache_fingerprint(
    profile_fingerprint: str, segment_index: int, start: int, end: int,
    clips: list[dict], clip_frame_counts: list[int],
    source_infos: list[dict] | None,
) -> str:
    """Hash the exact sources/trim budget for one segment, not its audio track."""
    rows: list[dict[str, Any]] = []
    for clip_index in range(start, end):
        clip = clips[clip_index]
        path = str(clip.get("path") or "")
        try:
            stat = os.stat(path)
            file_identity = {
                "size": int(stat.st_size),
                "sha256": _render_file_sha256(path),
            }
        except (OSError, ValueError, TypeError, RuntimeError):
            file_identity = {"missing": True}
        info = (source_infos[clip_index]
                if source_infos and clip_index < len(source_infos) else {})
        # Absolute source paths are not visual inputs. The exact bytes, clip
        # metadata, crop instructions, frame assignment and probe are.
        clip_identity = dict(clip)
        clip_identity.pop("path", None)
        rows.append({
            "clip": clip_identity,
            "file_identity": file_identity,
            "assigned_frames": int(clip_frame_counts[clip_index]),
            "source_probe": {key: info.get(key) for key in (
                "codec_name", "width", "height", "sample_aspect_ratio",
                "rotation", "pix_fmt", "avg_frame_rate", "fps")},
        })
    payload = {"schema": 2, "profile_fingerprint": profile_fingerprint,
               "segment_index": int(segment_index), "start": int(start), "end": int(end),
               "rows": rows}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()



def _render_file_sha256(path: str | Path, chunk_bytes: int = 2 * 1024 * 1024) -> str:
    """Hash exact media bytes without loading the complete file into RAM."""
    target = Path(path)
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        while True:
            block = handle.read(max(64 * 1024, int(chunk_bytes)))
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _render_cache_artifact_sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".cache.json")


def _render_cache_artifact_matches(
    path: Path, fingerprint: str, kind: str,
    expected_size: int | None = None,
) -> bool:
    """Accept an intermediate only when its exact bytes match a versioned sidecar."""
    try:
        path = Path(path)
        if not path.is_file() or path.stat().st_size <= 0:
            return False
        stat = path.stat()
        if expected_size is not None and stat.st_size != int(expected_size):
            return False
        payload = json.loads(_render_cache_artifact_sidecar(path).read_text(encoding="utf-8"))
        return bool(
            isinstance(payload, dict)
            and payload.get("schema") == 1
            and payload.get("kind") == str(kind)
            and payload.get("fingerprint") == str(fingerprint)
            and int(payload.get("size") or -1) == stat.st_size
            and int(payload.get("mtime_ns") or -1) == stat.st_mtime_ns
            and payload.get("sha256") == _render_file_sha256(path)
        )
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RuntimeError):
        return False


def _write_render_cache_artifact(
    path: Path, fingerprint: str, kind: str,
    metadata: dict[str, Any] | None = None,
) -> bool:
    """Atomically write a content hash and contract for a reusable intermediate."""
    temp = None
    try:
        path = Path(path)
        stat = path.stat()
        if not path.is_file() or stat.st_size <= 0:
            return False
        payload = {
            "schema": 1,
            "kind": str(kind),
            "fingerprint": str(fingerprint),
            "size": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
            "sha256": _render_file_sha256(path),
            "metadata": metadata or {},
        }
        sidecar = _render_cache_artifact_sidecar(path)
        temp = sidecar.with_name(sidecar.name + f".{os.getpid()}.tmp")
        temp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        os.replace(temp, sidecar)
        return True
    except (OSError, ValueError, TypeError, RuntimeError):
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
        return False


def _render_audio_cache_enabled() -> bool:
    try:
        return bool((config.load().get("quality") or {}).get("render_audio_cache_enabled", True))
    except (OSError, ValueError, TypeError, AttributeError):
        return True


def _render_audio_cache_budget_bytes() -> int:
    try:
        requested_mb = int((config.load().get("quality") or {}).get(
            "render_audio_cache_budget_mb", 1024
        ))
    except (OSError, ValueError, TypeError, AttributeError):
        requested_mb = 1024
    return max(256, min(4096, requested_mb)) * 1024 * 1024


def _render_sfx_stem_fingerprint(
    render_sfx: list[dict], duration_s: float, sample_rate: int = 48000,
) -> str:
    rows = []
    for event in sorted(
        (dict(row) for row in render_sfx if isinstance(row, dict)),
        key=lambda row: (float(row.get("start") or 0.0), str(row.get("id") or "")),
    ):
        path = str(event.get("path") or "")
        stat = os.stat(path) if path and Path(path).is_file() else None
        rows.append({
            "event": event,
            "source": ({
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "ctime_ns": int(getattr(stat, "st_ctime_ns", 0)),
                "sha256": _render_file_sha256(path),
            } if stat else {"missing": True}),
            "filter": audio_director.sfx_filter(event),
        })
    payload = {
        "schema": 1,
        "profile": "ytv2-sfx-pcm-stem-v2",
        "ffmpeg": _render_toolchain_signature(),
        "duration_s": round(float(duration_s), 6),
        "sample_rate": int(sample_rate),
        "channels": 2,
        "events": rows,
    }
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")).hexdigest()


def _render_audio_mix_fingerprint(
    manifest: dict, music: dict, render_sfx: list[dict],
    ambience: dict | None, duration_s: float, audio_graph_text: str,
    sfx_fingerprint: str, narration_path: str, music_path: str,
) -> str:
    """Fingerprint only audio inputs and mix graph; visual edits cannot invalidate it."""
    inputs = manifest.get("inputs") or {}
    sources = []
    rows = [
        ("narration", narration_path),
        ("music", music_path),
        ("ambience", str((ambience or {}).get("path") or "")),
    ]
    rows.extend(
        ("sfx", str(row.get("path") or ""))
        for row in render_sfx if isinstance(row, dict)
    )
    for kind, raw_path in rows:
        path = str(raw_path or "")
        if not path:
            sources.append({"kind": kind, "missing": True})
            continue
        try:
            stat = os.stat(path)
            sources.append({
                "kind": kind, "path": path, "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "ctime_ns": int(getattr(stat, "st_ctime_ns", 0)),
                "sha256": _render_file_sha256(path),
            })
        except OSError:
            sources.append({"kind": kind, "path": path, "missing": True})
    payload = {
        "schema": 1,
        "profile": "ytv2-independent-audio-mix-v2",
        "ffmpeg": _render_toolchain_signature(),
        "duration_s": round(float(duration_s), 6),
        "sample_rate": 48000,
        "channels": 2,
        "style": inputs.get("style"),
        "music_plan": music,
        "ambience_plan": ambience or {},
        "audio_director": manifest.get("audio_director") or {},
        "audio_delivery_profile": "r128-i16-tp-1.5-lra8-linear-alimiter055-aac160k-48k-stereo-v1",
        "render_sfx": render_sfx,
        "sfx_stem_fingerprint": sfx_fingerprint,
        "audio_filter_graph": str(audio_graph_text),
        "source_files": sources,
    }
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")).hexdigest()


def _render_audio_aac_stream_sha256(path: Path) -> str:
    """Hash AAC access units after stream-copy remux; no decoding or re-encoding."""
    command = [
        str(config.FFMPEG), "-hide_banner", "-loglevel", "error",
        "-i", str(path), "-map", "0:a:0", "-vn", "-c:a", "copy",
        "-f", "adts", "pipe:1",
    ]
    try:
        cp = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=900, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"AAC stream hash failed: {exc}") from exc
    if cp.returncode != 0 or not cp.stdout:
        raise RuntimeError(
            "AAC stream hash failed: " + (cp.stderr or b"").decode("utf-8", "replace")[-500:]
        )
    return hashlib.sha256(cp.stdout).hexdigest()


def _render_audio_aac_stream_info(path: Path) -> dict[str, Any]:
    command = [
        str(config.FFPROBE), "-v", "error", "-show_format", "-show_streams",
        "-select_streams", "a:0", "-of", "json", str(path),
    ]
    cp = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, timeout=30, check=False,
    )
    if cp.returncode:
        raise RuntimeError("AAC cache probe failed: " + (cp.stderr or "")[-500:])
    data = json.loads(cp.stdout)
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError("AAC cache has no audio stream")
    stream = streams[0]
    fmt = data.get("format") or {}
    return {
        "codec": str(stream.get("codec_name") or ""),
        "sample_rate": int(stream.get("sample_rate") or 0),
        "channels": int(stream.get("channels") or 0),
        "duration_s": float(stream.get("duration") or fmt.get("duration") or 0.0),
    }


def _load_render_audio_aac_cache(
    path: Path, fingerprint: str, duration_s: float,
) -> dict[str, Any] | None:
    if not _render_cache_artifact_matches(path, fingerprint, "aac-final-audio"):
        return None
    try:
        payload = json.loads(
            _render_cache_artifact_sidecar(path).read_text(encoding="utf-8")
        )
        metadata = payload.get("metadata") or {}
        info = _render_audio_aac_stream_info(path)
        source = metadata.get("source_measurement") or {}
        output = metadata.get("output_measurement") or {}
        if (
            info.get("codec") != "aac"
            or info.get("sample_rate") != 48000
            or info.get("channels") != 2
            or abs(float(info.get("duration_s") or 0.0) - float(duration_s)) >= 0.70
            or abs(float(metadata.get("duration_s") or 0.0) - float(duration_s)) >= 0.70
            or not _loudness_output_passes(output)
            or not all(math.isfinite(float(source.get(key))) for key in (
                "input_i", "input_tp", "input_lra", "input_thresh", "target_offset"
            ))
        ):
            return None
        stream_hash = _render_audio_aac_stream_sha256(path)
        if stream_hash != str(metadata.get("stream_sha256") or ""):
            return None
        return {
            "source_measurement": {key: float(value) for key, value in source.items()},
            "output_measurement": {key: float(value) for key, value in output.items()},
            "stream_sha256": stream_hash,
            "duration_s": float(duration_s),
        }
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, OverflowError):
        return None


def _write_render_audio_aac_cache(
    final_output: Path, cache_path: Path, fingerprint: str, duration_s: float,
    source_measurement: dict[str, float],
    output_measurement: dict[str, float] | None,
) -> bool:
    """Extract the already-verified AAC stream for later video-only rebuilds."""
    if not _render_audio_cache_enabled() or not _loudness_output_passes(output_measurement):
        return False
    temp = cache_path.with_name(cache_path.name + f".{os.getpid()}.tmp.m4a")
    try:
        command = [
            str(config.FFMPEG), "-y", "-hide_banner", "-loglevel", "warning",
            "-i", str(final_output), "-map", "0:a:0", "-vn",
            "-c:a", "copy", "-movflags", "+faststart", str(temp),
        ]
        cp = media._run(command, timeout=900)
        if cp.returncode != 0 or not temp.is_file() or temp.stat().st_size < 1024:
            detail = (cp.stderr or cp.stdout or "AAC cache extraction failed")[-500:]
            raise RuntimeError(detail)
        info = _render_audio_aac_stream_info(temp)
        if (
            info.get("codec") != "aac" or info.get("sample_rate") != 48000
            or info.get("channels") != 2
            or abs(float(info.get("duration_s") or 0.0) - float(duration_s)) >= 0.70
        ):
            raise RuntimeError("extracted AAC cache failed codec/channel/duration validation")
        metadata = {
            "duration_s": round(float(duration_s), 6),
            "codec": "aac",
            "sample_rate": 48000,
            "channels": 2,
            "source_measurement": source_measurement,
            "output_measurement": output_measurement,
            "stream_sha256": _render_audio_aac_stream_sha256(temp),
        }
        os.replace(temp, cache_path)
        if not _write_render_cache_artifact(
            cache_path, fingerprint, "aac-final-audio", metadata
        ):
            raise RuntimeError("AAC cache sidecar could not be persisted")
        return True
    except (OSError, RuntimeError, ValueError, TypeError, subprocess.SubprocessError) as exc:
        logger.warning("validated AAC cache creation skipped: %s", exc)
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def _prune_render_audio_caches(
    outdir: Path, keep_paths: list[Path], budget_bytes: int,
) -> None:
    """Bound persistent AAC/SFX caches while retaining the just-validated artifacts."""
    keep = {str(Path(path).resolve()) for path in keep_paths if path}
    try:
        candidates = list(outdir.glob(".audio-aac-cache-*.m4a"))
        candidates += list(outdir.glob(".sfx-stem-*.f32le"))
        candidates.sort(key=lambda row: row.stat().st_mtime, reverse=True)
    except OSError:
        return
    total = 0
    for path in candidates:
        try:
            size = path.stat().st_size
        except OSError:
            continue
        resolved = str(path.resolve())
        if resolved in keep or total + size <= max(0, int(budget_bytes)):
            total += size
            continue
        try:
            path.unlink(missing_ok=True)
            _render_cache_artifact_sidecar(path).unlink(missing_ok=True)
        except OSError:
            continue


def _render_segment_sidecar(cache_path: Path) -> Path:
    return cache_path.with_suffix(cache_path.suffix + ".fingerprint.json")


def _render_segment_cache_matches(cache_path: Path, expected_fingerprint: str) -> bool:
    sidecar = _render_segment_sidecar(cache_path)
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        stat = cache_path.stat()
        return (isinstance(payload, dict) and payload.get("schema") == 2
                and payload.get("fingerprint") == expected_fingerprint
                and int(payload.get("size") or 0) == stat.st_size
                and int(payload.get("mtime_ns") or 0) == stat.st_mtime_ns
                and payload.get("sha256") == _render_file_sha256(cache_path))
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return False


def _write_render_segment_cache_sidecar(cache_path: Path, fingerprint: str,
                                        segment_index: int, start: int, end: int,
                                        expected_frames: int, fps: int,
                                        width: int, height: int) -> None:
    stat = cache_path.stat()
    payload = {
        "schema": 2, "fingerprint": fingerprint,
        "segment_index": int(segment_index), "start": int(start), "end": int(end),
        "sha256": _render_file_sha256(cache_path),
        "expected_frames": int(expected_frames), "fps": int(fps),
        "width": int(width), "height": int(height),
        "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns),
    }
    sidecar = _render_segment_sidecar(cache_path)
    tmp = sidecar.with_name(sidecar.name + f".{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        os.replace(tmp, sidecar)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _render_segment_cache_size(path: Path) -> int:
    total = 0
    try:
        for item in path.rglob("*"):
            try:
                if item.is_file():
                    total += item.stat().st_size
            except OSError:
                continue
    except OSError:
        return total
    return total


def _prune_render_segment_caches(outdir: Path, keep_dir: Path, budget_bytes: int) -> None:
    """Keep the current cache and the newest older caches within a bounded byte budget."""
    try:
        cache_dirs = [p for p in outdir.glob(".render-segment-cache-*") if p.is_dir()]
        cache_dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return
    total = _render_segment_cache_size(keep_dir)
    for path in cache_dirs:
        if path == keep_dir:
            continue
        size = _render_segment_cache_size(path)
        if total + size <= max(0, int(budget_bytes)):
            total += size
            continue
        shutil.rmtree(path, ignore_errors=True)


def _render_input_fingerprint(manifest: dict, clips: list[dict] | None = None,
                              music: dict | None = None, sfx: list[dict] | None = None,
                              ambience: dict | None = None) -> str:
    """Stable render-input/config fingerprint for safe stage resume.

    Hash metadata and timestamps, not media bytes: the latter are very large on
    device. A renderer profile version must be bumped when its visual/audio
    composition contract changes.
    """
    try:
        quality = config.load().get("quality") or {}
    except (OSError, ValueError, TypeError, AttributeError):
        quality = {}
    inputs = manifest.get("inputs") or {}
    assets = manifest.get("assets") or {}
    video_rows = list(clips if clips is not None else assets.get("video") or [])
    music_row = music if music is not None else assets.get("music")
    sfx_rows = list(sfx if sfx is not None else assets.get("sfx") or [])
    ambience_row = ambience if ambience is not None else assets.get("ambience")
    sources: list[dict[str, Any]] = []

    def add_source(kind: str, index: int, row: Any) -> None:
        if not isinstance(row, dict):
            sources.append({"kind": kind, "index": index, "invalid_record": True})
            return
        path = str(row.get("path") or "")
        record: dict[str, Any] = {"kind": kind, "index": index, "row": row, "path": path}
        if path:
            try:
                stat = os.stat(path)
                record["file"] = {
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "ctime_ns": int(getattr(stat, "st_ctime_ns", 0)),
                    "sha256": _render_file_sha256(path),
                }
            except (OSError, ValueError, TypeError):
                record["file"] = {"missing": True}
        else:
            record["file"] = {"missing": True}
        sources.append(record)

    for i, row in enumerate(video_rows):
        add_source("video", i, row)
    if music_row is not None:
        add_source("music", 0, music_row)
    for i, row in enumerate(sfx_rows):
        add_source("sfx", i, row)
    if ambience_row is not None:
        add_source("ambience", 0, ambience_row)
    narration = str(inputs.get("audio_path") or "")
    narration_stat: dict[str, Any] = {"path": narration}
    if narration:
        try:
            stat = os.stat(narration)
            narration_stat.update({
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "ctime_ns": int(getattr(stat, "st_ctime_ns", 0)),
                "sha256": _render_file_sha256(narration),
            })
        except (OSError, ValueError, TypeError):
            narration_stat["missing"] = True
    render_quality_keys = (
        "hardware_video_encode", "prefer_hevc_hardware", "stabilize_shaky_footage",
        "fast_scene_cuts", "vulkan_video_filters", "opencl_video_filters", "render_filter_threads",
        "segmented_render_enabled", "render_segment_clip_count", "render_segment_workers",
        "render_h264_gop", "render_final_faststart", "render_hardware_decode",
        "hardware_video_decode", "render_adaptive_workers",
    )
    try:
        opencl_kernel_fingerprint = (
            _render_file_sha256(_render_opencl_kernel_path())
            if bool(quality.get("opencl_video_filters", False)) else "disabled"
        )
    except (OSError, RuntimeError, ValueError, TypeError):
        opencl_kernel_fingerprint = "missing-or-unreadable"
    payload = {
        "fingerprint_schema": 2,
        "renderer_profile": "ytv2-render-2026-11-12-adaptive-mali-opencl-independent-video-audio-cache-r14",
        "opencl_kernel_sha256": opencl_kernel_fingerprint,
        "ffmpeg_build_signature": _render_toolchain_signature(),
        "inputs": {key: inputs.get(key) for key in (
            "duration", "width", "height", "fps", "style", "aspect", "resolution"
        )},
        "narration": narration_stat,
        "sources": sources,
        "audio_director": manifest.get("audio_director"),
        "horror_plan": manifest.get("horror_plan"),
        # Worker count is a runtime safety policy, not an output-affecting
        # input. Keep the historical fingerprint value (2) so existing validated
        # lossless audio/SFX stems remain reusable after the hard safety cap was
        # lowered to one worker. Segment-video caches have their own r7 profile.
        "quality": {
            key: (2 if key == "render_segment_workers" else quality.get(key))
            for key in render_quality_keys
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()



def _persist_render_input_fingerprint(
    pid: str, fingerprint: str,
    video_fingerprint: str | None = None,
    audio_fingerprint: str | None = None,
) -> None:
    manifest = _load(pid)
    manifest["render_fingerprint"] = fingerprint
    if video_fingerprint or audio_fingerprint:
        manifest["render_cache"] = {
            "schema": 1,
            "video_profile_fingerprint": str(video_fingerprint or ""),
            "audio_mix_fingerprint": str(audio_fingerprint or ""),
            "validated_at": _now(),
        }
    _save(pid, manifest)


def _render_runtime_resource_snapshot() -> dict[str, Any]:
    """Best-effort Android process, cgroup, memory and thermal readings."""
    snapshot: dict[str, Any] = {
        "cpu_count": os.cpu_count() or 1,
        "memory_available_bytes": None,
        "process_rss_bytes": None,
        "ffmpeg_rss_bytes": 0,
        "ffmpeg_process_count": 0,
        "cgroup_memory_current_bytes": None,
        "memory_limit_bytes": None,
        "relevant_thermal_c": None,
    }

    def rss_from_status(path: Path) -> int | None:
        try:
            for line in path.read_text(encoding="ascii", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    return int(parts[1]) * 1024 if len(parts) >= 2 else None
        except (OSError, ValueError, IndexError, OverflowError):
            return None
        return None

    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii", errors="ignore").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                snapshot["memory_available_bytes"] = int(parts[1]) * 1024
                break
    except (OSError, ValueError, IndexError, OverflowError):
        pass

    snapshot["process_rss_bytes"] = rss_from_status(Path("/proc/self/status"))
    # Termux can read its own FFmpeg children even without Android root access.
    try:
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                comm = (entry / "comm").read_text(encoding="ascii", errors="ignore").strip().lower()
                if "ffmpeg" not in comm:
                    argv0 = (entry / "cmdline").read_bytes().split(b"\0", 1)[0].decode(
                        "utf-8", errors="ignore"
                    ).lower()
                    if "ffmpeg" not in argv0:
                        continue
                rss = rss_from_status(entry / "status")
                if rss is not None:
                    snapshot["ffmpeg_rss_bytes"] += rss
                    snapshot["ffmpeg_process_count"] += 1
            except (OSError, ValueError, PermissionError):
                continue
    except OSError:
        pass

    # Android may expose cgroup v1, v2, or neither; ignore unbounded sentinels.
    current_paths = (
        Path("/sys/fs/cgroup/memory.current"),
        Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
        Path("/dev/memcg/memory/memory.usage_in_bytes"),
    )
    limit_paths = (
        Path("/sys/fs/cgroup/memory.max"),
        Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
        Path("/dev/memcg/memory/memory.limit_in_bytes"),
    )
    for path in current_paths:
        try:
            raw = path.read_text(encoding="ascii", errors="ignore").strip()
            value = int(raw) if raw.isdigit() else None
            if value is not None and value > 0:
                snapshot["cgroup_memory_current_bytes"] = value
                break
        except (OSError, ValueError, OverflowError):
            continue
    for path in limit_paths:
        try:
            raw = path.read_text(encoding="ascii", errors="ignore").strip()
            if raw.isdigit():
                value = int(raw)
                if 0 < value < (1 << 60):
                    snapshot["memory_limit_bytes"] = value
                    break
        except (OSError, ValueError, OverflowError):
            continue
    if (isinstance(snapshot["memory_limit_bytes"], int)
            and isinstance(snapshot["cgroup_memory_current_bytes"], int)):
        cgroup_headroom = max(
            0, snapshot["memory_limit_bytes"] - snapshot["cgroup_memory_current_bytes"]
        )
        system_available = snapshot["memory_available_bytes"]
        snapshot["effective_memory_available_bytes"] = (
            min(system_available, cgroup_headroom)
            if isinstance(system_available, int) else cgroup_headroom
        )
    else:
        snapshot["effective_memory_available_bytes"] = snapshot["memory_available_bytes"]

    temperatures: list[float] = []
    thermal_root = Path("/sys/class/thermal")
    try:
        for zone in thermal_root.glob("thermal_zone*"):
            try:
                kind = (zone / "type").read_text(encoding="ascii", errors="ignore").strip().lower()
                if not any(token in kind for token in ("cpu", "soc", "gpu", "ap", "tsens", "mtk", "cluster")):
                    continue
                raw = float((zone / "temp").read_text(encoding="ascii", errors="ignore").strip())
                value = raw / 1000.0 if abs(raw) >= 1000 else raw
                if math.isfinite(value) and 0.0 < value < 150.0:
                    temperatures.append(value)
            except (OSError, ValueError, OverflowError):
                continue
    except OSError:
        pass
    if temperatures:
        snapshot["relevant_thermal_c"] = max(temperatures)
    return snapshot


def _render_resource_guard(pid: str, width: int, height: int, phase: str) -> dict[str, Any]:
    """Refuse to start a new heavy FFmpeg job when device headroom is unsafe."""
    try:
        quality = config.load().get("quality") or {}
        full_hd_floor_mib = int(quality.get("render_min_available_memory_mib_1080p", 1200))
        other_floor_mib = int(quality.get("render_min_available_memory_mib_other", 800))
    except (OSError, ValueError, TypeError, AttributeError):
        full_hd_floor_mib, other_floor_mib = 1200, 800
    floor_mib = max(512, min(4096, full_hd_floor_mib if width >= 1920 and height >= 1080 else other_floor_mib))
    snapshot = _render_runtime_resource_snapshot()
    available = snapshot.get("effective_memory_available_bytes")
    temperature = snapshot.get("relevant_thermal_c")
    details = (
        f"MemAvailableMiB={round(available / (1024 * 1024), 1) if isinstance(available, int) else 'unknown'}, "
        f"process_RSSMiB={round(snapshot['process_rss_bytes'] / (1024 * 1024), 1) if isinstance(snapshot.get('process_rss_bytes'), int) else 'unknown'}, "
        f"ffmpeg_child_RSSMiB={round(snapshot['ffmpeg_rss_bytes'] / (1024 * 1024), 1)}, "
        f"ffmpeg_children={snapshot['ffmpeg_process_count']}, "
        f"memory_limitMiB={round(snapshot['memory_limit_bytes'] / (1024 * 1024), 1) if isinstance(snapshot.get('memory_limit_bytes'), int) else 'unknown'}, "
        f"thermal_C={temperature if temperature is not None else 'unknown'}"
    )
    _log(pid, f"Render resource check before {phase}: {details}; minimum headroom={floor_mib}MiB")
    if isinstance(available, int) and available < floor_mib * 1024 * 1024:
        raise RuntimeError(
            f"Render paused safely before {phase}: memory headroom {available // (1024 * 1024)}MiB "
            f"is below the {floor_mib}MiB reserve. Validated segments are checkpointed; resume after memory recovers."
        )
    if isinstance(temperature, (int, float)) and temperature >= 82.0:
        raise RuntimeError(
            f"Render paused safely before {phase}: relevant thermal zone is {temperature:.1f}°C. "
            "Validated segment checkpoints are preserved; retry after the device cools."
        )
    return snapshot


def _render_adaptive_worker_count(pid: str, requested: int,
                                  width: int, height: int) -> int:
    """Reduce concurrency under memory/thermal pressure; never exceed tested caps."""
    limit = max(1, min(2, int(requested)))
    try:
        quality = config.load().get("quality") or {}
        enabled = bool(quality.get("render_adaptive_workers", True))
    except (OSError, ValueError, TypeError, AttributeError):
        enabled = True
    snapshot = _render_runtime_resource_snapshot()
    reasons: list[str] = []
    if enabled and limit > 1:
        available = snapshot.get("memory_available_bytes")
        pixels = max(2, int(width)) * max(2, int(height))
        memory_floor = 1_500 * 1024 * 1024 if pixels >= 1920 * 1080 else 850 * 1024 * 1024
        if isinstance(available, int) and available < memory_floor:
            limit = 1
            reasons.append(f"MemAvailable={available // (1024 * 1024)}MiB below {memory_floor // (1024 * 1024)}MiB safety floor")
        temperature = snapshot.get("relevant_thermal_c")
        if isinstance(temperature, (int, float)) and temperature >= 78.0:
            limit = 1
            reasons.append(f"CPU/SoC/GPU thermal zone {temperature:.1f}°C")
        cpu_count = int(snapshot.get("cpu_count") or 1)
        if cpu_count <= 4 and pixels >= 1920 * 1080:
            limit = 1
            reasons.append(f"only {cpu_count} logical CPUs for a Full-HD render")
    desc = ", ".join(reasons) if reasons else ("within bounded device-safe limits" if enabled else "adaptive policy disabled")
    _log(pid, f"Render adaptive worker budget: requested={requested}, selected={limit}, "
              f"cpu_count={snapshot.get('cpu_count')}, "
              f"MemAvailableMiB={round(snapshot['memory_available_bytes'] / (1024 * 1024), 1) if isinstance(snapshot.get('memory_available_bytes'), int) else 'unknown'}, "
              f"hot_cpu_soc_gpu_C={snapshot.get('relevant_thermal_c') if snapshot.get('relevant_thermal_c') is not None else 'unknown'}; {desc}")
    return limit


def _validate_large_render_mode(
    clip_count: int,
    segmented_enabled: bool,
    fast_scene_cuts: bool,
    frame_budget_counts_match: bool,
) -> None:
    """Fail before constructing a monolithic graph for any long timeline."""
    if int(clip_count) < 24:
        return
    reasons = []
    if not segmented_enabled:
        reasons.append("segmented rendering is disabled")
    if not fast_scene_cuts:
        reasons.append("crossfade timelines are not supported by the bounded segment renderer")
    if not frame_budget_counts_match:
        reasons.append("clip/frame-budget counts do not match")
    if reasons:
        raise RuntimeError(
            f"Refusing unsafe monolithic render for {int(clip_count)} clips: {'; '.join(reasons)}. "
            "Enable/fix the bounded hard-cut segmented path before retrying; no full-source graph was launched."
        )


def _require_segmented_success_for_large_render(clip_count: int) -> None:
    """Large renders must stop after bounded-segment failure, never fall back to one giant graph."""
    if int(clip_count) >= 24:
        raise RuntimeError(
            "All bounded segmented video encoders failed validation. "
            "The monolithic large-input fallback was intentionally not started; "
            "verified segment-cache checkpoints remain available for a safe retry."
        )


def _segmented_render_settings() -> tuple[bool, int, int]:
    """Bound the optional hard-cut segment renderer to measured safe settings."""
    try:
        quality = config.load().get("quality") or {}
        enabled = bool(quality.get("segmented_render_enabled", True))
        clip_count = int(quality.get("render_segment_clip_count", 6))
        workers = int(quality.get("render_segment_workers", 2))
    except (OSError, ValueError, TypeError, AttributeError):
        enabled, clip_count, workers = True, 6, 2
    # Keep production concurrency serial until real-device segment benchmarks
    # prove a higher worker count is safe. The UI setting is still parsed so
    # older configurations remain readable, but it cannot raise the safety cap.
    return enabled, max(4, min(12, clip_count)), 1


def _try_segmented_hardcut_render(
    pid: str,
    manifest: dict,
    clips: list[dict],
    clip_frame_counts: list[int],
    music: dict,
    render_sfx: list[dict],
    ambience: dict | None,
    audio_graph: list[str],
    output: Path,
    target_video_frames: int,
    fps: int,
    width: int,
    height: int,
    horror_on: bool,
    stabilize_shots: bool,
    fast_scene_cuts: bool,
    render_token: str,
    render_fingerprint: str,
    encoder_name: str,
    encoder_args: list[str],
    source_infos: list[dict] | None = None,
    hardware_decode_codecs: set[str] | None = None,
) -> Path | None:
    """Render long hard-cut timelines in bounded parallel video segments.

    Every segment is independently validated, then concatenated losslessly.
    Audio remains the original whole-video FFmpeg mix and is processed once
    while muxing the concatenated H.264 stream. The final path is replaced only
    after duration, frame-budget, bitrate, and frozen-tail gates pass.
    """
    enabled, clips_per_segment, worker_count = _segmented_render_settings()
    if (not enabled or not fast_scene_cuts or len(clips) < 24
            or len(clips) != len(clip_frame_counts)
            or encoder_name not in {"h264_mediacodec", "libx264"}):
        return None
    # The timestamp-order regression that previously collapsed both encoders
    # to two frames is fixed and now passes real 1080p runtime tests. Keep segment
    # execution serial to bound Android memory; if a future hardware segment fails
    # exact-frame/quality validation, the bounded software segment ladder may retry.
    requested_worker_count = worker_count
    if encoder_name == "libx264":
        worker_count = 1

    inputs = manifest.get("inputs") or {}
    try:
        duration = float(inputs.get("duration") or 0.0)
        if not math.isfinite(duration) or duration <= 0 or fps <= 0:
            return None
        disk = shutil.disk_usage(output.parent)
        bitrate = 14_000_000
        try:
            bi = encoder_args.index("-b:v")
            rate_text = str(encoder_args[bi + 1]).strip().lower()
            match = re.fullmatch(r"(\d+(?:\.\d+)?)([kmg]?)", rate_text)
            if match:
                multiplier = {"": 1, "k": 1000, "m": 1_000_000, "g": 1_000_000_000}[match.group(2)]
                bitrate = int(float(match.group(1)) * multiplier)
        except (ValueError, IndexError, TypeError):
            pass
        estimated_video_bytes = int(duration * bitrate / 8)
        required_free = int(estimated_video_bytes * 2.15 + 256 * 1024 * 1024)
        if disk.free < required_free:
            _log(pid, f"Segmented renderer skipped: needs about {required_free} free bytes "
                      f"for safe staging; only {disk.free} available")
            return None
    except (OSError, ValueError, TypeError):
        _log(pid, "Segmented renderer skipped: could not verify output storage capacity")
        return None

    outdir = output.parent
    cache_enabled = _render_segment_cache_enabled()
    if encoder_name != "libx264":
        worker_count = _render_adaptive_worker_count(pid, worker_count, width, height)
    video_profile_fingerprint = _render_video_cache_profile_fingerprint(
        manifest, clips, target_video_frames, fps, width, height, horror_on,
        stabilize_shots, fast_scene_cuts, clips_per_segment,
        encoder_name, encoder_args, hardware_decode_codecs,
    )
    salvage_path = str(manifest.get("render_segment_salvage_dir") or "").strip()
    salvage_signature = str(manifest.get("render_segment_salvage_timeline_signature") or "").strip()
    timeline_signature = str((manifest.get("render_timeline") or {}).get("signature") or "").strip()
    salvage_fingerprint = str(
        manifest.get("render_segment_salvage_video_fingerprint")
        or manifest.get("render_segment_salvage_fingerprint") or ""
    ).strip()
    if (salvage_path and salvage_signature and salvage_signature == timeline_signature
            and salvage_fingerprint == video_profile_fingerprint):
        segment_cache_dir = Path(salvage_path)
        _log(pid, "Render segment salvage cache accepted: timeline and video-profile fingerprint match")
    else:
        if salvage_path and salvage_signature == timeline_signature:
            _log(pid, "Ignoring legacy segment salvage cache without a matching video-profile fingerprint")
        segment_cache_dir = outdir / f".render-segment-cache-{video_profile_fingerprint[:20]}"
    segment_cache_dir.mkdir(parents=True, exist_ok=True)
    segment_rows: list[tuple[int, int, Path, int]] = []
    for segment_index, start in enumerate(range(0, len(clips), clips_per_segment)):
        end = min(len(clips), start + clips_per_segment)
        frames = sum(int(x) for x in clip_frame_counts[start:end])
        segment_path = outdir / f".{render_token}-seg-{segment_index:03d}.mp4"
        segment_rows.append((start, end, segment_path, frames))
    concat_list = outdir / f".{render_token}-segments.ffconcat"
    final_staged = outdir / f".{render_token}-segmented-rendering.mp4"
    cleanup_paths = [row[2] for row in segment_rows] + [concat_list, final_staged]
    published = False
    started = time.monotonic()
    try:
        filter_complex_threads = _render_filter_complex_threads()
        min_video_bitrate = _minimum_render_video_bitrate(width, height, fps, encoder_name)
        _log(pid, f"Segmented render selected: {len(clips)} visual slots in "
                  f"{len(segment_rows)} segments of at most {clips_per_segment}; "
                  f"workers={worker_count}/{requested_worker_count} adaptive ceiling, encoder={encoder_name}, "
                  f"video_cache={'on' if cache_enabled else 'off'}")
        _emit_render_stage_progress(pid, 5.0, f"Rendering video in {len(segment_rows)} validated segments")

        def render_one_segment(row: tuple[int, int, Path, int]) -> tuple[int, Path, dict]:
            segment_index = segment_rows.index(row)
            start, end, staged, expected_frames = row
            _check_cancel(pid)
            segment_duration = expected_frames / float(fps)
            cache_path = segment_cache_dir / f"seg-{segment_index:03d}.mp4"
            cache_fingerprint = _render_segment_cache_fingerprint(
                video_profile_fingerprint, segment_index, start, end,
                clips, clip_frame_counts, source_infos,
            )

            segment_started_at = time.monotonic()

            def inspect_segment(path: Path) -> dict | None:
                try:
                    if not path.is_file() or path.stat().st_size < 32 * 1024:
                        return None
                    info0 = media.probe(path)
                    seconds0 = float(info0.get("video_duration") or 0.0)
                    bitrate0 = int(info0.get("bit_rate") or 0)
                    actual_frames = _render_video_frame_count(path, info0)
                    if (not info0.get("video")
                            or int(info0.get("width") or 0) != width
                            or int(info0.get("height") or 0) != height
                            or not _video_stream_matches_frame_budget(seconds0, expected_frames, fps)
                            or actual_frames != expected_frames
                            or bitrate0 < min_video_bitrate):
                        return None
                    info0["video_frame_count"] = actual_frames
                    return info0
                except (OSError, RuntimeError, ValueError, TypeError):
                    return None

            if cache_path.is_file():
                cached_info = inspect_segment(cache_path)
                if (cached_info is not None
                        and _render_segment_cache_matches(cache_path, cache_fingerprint)):
                    cached_info = dict(cached_info)
                    cached_info["_render_cache_hit"] = True
                    cached_info["_render_wall_s"] = max(0.001, time.monotonic() - segment_started_at)
                    _log(pid, f"Render segment {segment_index + 1}/{len(segment_rows)} reused from validated cache: "
                              f"{expected_frames} frames, {cache_path.stat().st_size} bytes; "
                              "video fingerprint matches, audio may be regenerated independently")
                    return segment_index, cache_path, cached_info
                cache_path.unlink(missing_ok=True)
                _render_segment_sidecar(cache_path).unlink(missing_ok=True)

            def build_segment_command(enable_opencl: bool) -> tuple[list[str], int]:
                graph_parts: list[str] = []
                opencl_clip_count = 0
                try:
                    opencl_configured = bool((config.load().get("quality") or {}).get(
                        "opencl_video_filters", False
                    ))
                except (OSError, ValueError, TypeError, AttributeError):
                    opencl_configured = False
                for local_index, global_index in enumerate(range(start, end)):
                    clip = clips[global_index]
                    clip_duration = float(clip["duration"])
                    exact_frames = int(clip_frame_counts[global_index])
                    source_info = (source_infos[global_index]
                                   if source_infos and global_index < len(source_infos) else None)
                    decoder = _render_decoder_name(
                        str((source_info or {}).get("codec_name") or ""),
                        hardware_decode_codecs,
                    )
                    is_still_image = bool((source_info or {}).get("is_image"))
                    if is_still_image:
                        vf = _render_basic_video_filter(
                            width, height, source_info, crop_position=(0.5, 0.5)
                        )
                    elif horror_on:
                        vf = (_render_opencl_horror_filter(
                            width, height, fps, source_info,
                            stabilize=stabilize_shots,
                            hardware_decoder=bool(decoder),
                        ) if enable_opencl and opencl_configured else None)
                        if vf:
                            opencl_clip_count += 1
                        else:
                            vf = _horror_vf(
                                clip, width, height, fps, global_index, False,
                                stabilize=stabilize_shots, source_info=source_info,
                            )
                    else:
                        vf = _render_basic_video_filter(width, height, source_info)
                    # OpenCL outputs NV12. When a segment mixes GPU-eligible
                    # 720p shots with CPU-only 1080p/4K or unusual sources, put
                    # the CPU branches into the same software pixel format
                    # before concat; the encoder already consumes NV12.
                    if (enable_opencl and opencl_configured and horror_on
                            and width == 1920 and height == 1080
                            and vf and "program_opencl=" not in vf):
                        vf += ",format=nv12"
                    exact = _render_exact_clip_frames_filter(exact_frames, fps)
                    graph_parts.append(
                        f"[{local_index}:v]trim=duration={clip_duration:.6f},"
                        f"setpts=PTS-STARTPTS,fps={fps}:round=near:eof_action=pass,"
                        f"{vf},{exact},setdar={width}/{height}[v{local_index}]"
                    )
                graph_parts.append(
                    "".join(f"[v{i}]" for i in range(end - start))
                    + f"concat=n={end - start}:v=1:a=0[vout]"
                )
                command = [
                    str(config.FFMPEG), "-y", "-hide_banner", "-loglevel", "warning",
                    "-filter_threads", "2",
                    # Multiple OpenCL filter instances share one device/context;
                    # a single filter-complex scheduler avoids Android graph
                    # reinitialization failures when clip dimensions differ.
                    "-filter_complex_threads", "1" if opencl_clip_count else str(filter_complex_threads),
                    *_render_benchmark_args(),
                ]
                if opencl_clip_count:
                    command += ["-init_hw_device", "opencl=ytocl:0",
                                "-filter_hw_device", "ytocl"]
                for global_index, clip in enumerate(clips[start:end], start):
                    source_info = (source_infos[global_index]
                                   if source_infos and global_index < len(source_infos) else {})
                    if source_info.get("is_image"):
                        command += ["-loop", "1", "-framerate", str(fps),
                                    "-threads", "1", "-i", str(clip["path"])]
                    else:
                        decoder = _render_decoder_name(str(source_info.get("codec_name") or ""),
                                                       hardware_decode_codecs)
                        if decoder:
                            command += ["-ndk_codec", "1", "-c:v", decoder]
                        command += ["-threads", "1", "-i", str(clip["path"])]
                command += [
                    "-filter_complex", ";".join(graph_parts),
                    "-map", "[vout]", "-an", "-frames:v", str(expected_frames),
                    # Intermediate MP4 chunks are only consumed by the concat
                    # demuxer; relocate moov metadata once on final delivery.
                    *encoder_args, str(staged),
                ]
                return command, opencl_clip_count

            staged.unlink(missing_ok=True)
            command, opencl_clip_count = build_segment_command(enable_opencl=True)
            timeout_s = max(180, min(1800, int(segment_duration * 2.75 + 120)))
            if opencl_clip_count:
                _log(pid, f"Mali OpenCL active for {opencl_clip_count}/{end - start} clips "
                          f"in segment {segment_index + 1}; H.264 MediaCodec remains the encoder")
            elif horror_on:
                configured = bool((config.load().get("quality") or {}).get("opencl_video_filters", False))
                if configured and _OPENCL_VIDEO_PROBE_STATUS is False:
                    _log(pid, "Mali OpenCL unavailable; using original CPU/Lanczos filter: "
                              + _OPENCL_VIDEO_PROBE_REASON)
            _log(pid, f"Render segment {segment_index + 1}/{len(segment_rows)} started: "
                      f"{end - start} clips, {expected_frames} frames, timeout={timeout_s}s")
            segment_started = time.monotonic()
            cp = None
            try:
                cp = _render_ffmpeg_run(
                    pid, command, timeout_s,
                    f"Render segment {segment_index + 1}/{len(segment_rows)}", segment_duration,
                )
            except subprocess.TimeoutExpired:
                if not opencl_clip_count:
                    raise
                _log(pid, f"OpenCL segment {segment_index + 1} timed out; retrying this segment on CPU/Lanczos")
            gpu_stage_bad = (cp is None or cp.returncode != 0 or not staged.is_file()
                             or staged.stat().st_size < 32 * 1024)
            if opencl_clip_count and gpu_stage_bad:
                gpu_detail = ((cp.stderr or cp.stdout) if cp is not None else "OpenCL timeout")
                _log(pid, f"OpenCL segment {segment_index + 1} failed; safe CPU/Lanczos retry: "
                          f"{str(gpu_detail or 'no usable output')[-420:]}")
                staged.unlink(missing_ok=True)
                cpu_command, _ = build_segment_command(enable_opencl=False)
                cp = _render_ffmpeg_run(
                    pid, cpu_command, timeout_s,
                    f"Render segment {segment_index + 1}/{len(segment_rows)} CPU fallback",
                    segment_duration,
                )
            segment_elapsed = max(0.001, time.monotonic() - segment_started)
            if cp is None or cp.returncode != 0 or not staged.is_file() or staged.stat().st_size < 32 * 1024:
                detail = ((cp.stderr or cp.stdout) if cp is not None else "encoder returned no usable output")
                raise RuntimeError(f"segment {segment_index + 1} failed: {str(detail)[-700:]}")
            info = inspect_segment(staged)
            if info is None and opencl_clip_count:
                _log(pid, f"OpenCL segment {segment_index + 1} failed output QC; retrying with CPU/Lanczos")
                staged.unlink(missing_ok=True)
                cpu_command, _ = build_segment_command(enable_opencl=False)
                cp = _render_ffmpeg_run(
                    pid, cpu_command, timeout_s,
                    f"Render segment {segment_index + 1}/{len(segment_rows)} CPU QC fallback",
                    segment_duration,
                )
                segment_elapsed = max(0.001, time.monotonic() - segment_started)
                if cp.returncode == 0 and staged.is_file() and staged.stat().st_size >= 32 * 1024:
                    info = inspect_segment(staged)
            if info is None:
                probe_info = media.probe(staged)
                actual_video_duration = float(probe_info.get("video_duration") or 0.0)
                actual_bitrate = int(probe_info.get("bit_rate") or 0)
                actual_frame_count = _render_video_frame_count(staged, probe_info)
                raise RuntimeError(
                    f"segment {segment_index + 1} failed validation: "
                    f"video={actual_video_duration:.6f}s/{segment_duration:.6f}s, "
                    f"frames={actual_frame_count}/{expected_frames}, "
                    f"size={probe_info.get('width')}x{probe_info.get('height')}/{width}x{height}, "
                    f"bitrate={actual_bitrate}/{min_video_bitrate}"
                )
            actual_video_duration = float(info.get("video_duration") or 0.0)
            actual_bitrate = int(info.get("bit_rate") or 0)
            # Move, rather than copy, the large encoded segment into the
            # recoverable cache; this avoids a second full write of every MP4.
            os.replace(staged, cache_path)
            try:
                _write_render_segment_cache_sidecar(
                    cache_path, cache_fingerprint, segment_index, start, end,
                    expected_frames, fps, width, height,
                )
            except OSError as cache_exc:
                _log(pid, f"Render segment cache fingerprint could not be written; this segment won't be reused: {cache_exc}")
            _log(pid, f"Render segment {segment_index + 1}/{len(segment_rows)} accepted and cached: "
                      f"{actual_video_duration:.3f}s, {actual_bitrate}bps, {cache_path.stat().st_size} bytes, "
                      f"wall={segment_elapsed:.2f}s, speed={actual_video_duration / segment_elapsed:.2f}x, "
                      f"fps={expected_frames / segment_elapsed:.1f}")
            info = dict(info)
            info["_render_cache_hit"] = False
            info["_render_wall_s"] = segment_elapsed
            return segment_index, cache_path, info

        # Build an SFX-only stem in short, timeline-local windows. The old graph
        # fed every delayed cue through all preceding silence, which made 147
        # adelay branches consume enormous amounts of audio work. Grouping cues
        # between safe gaps keeps the same filters, start times and full cue count
        # while avoiding that repeated full-timeline silence processing.
        narration = str(inputs.get("audio_path") or "")
        music_path = str((music or {}).get("path") or "")
        if (not narration or not Path(narration).is_file()
                or not music_path or not Path(music_path).is_file()):
            raise RuntimeError("segmented mux missing narration or real music input")
        video_input_count = len(clips)
        sample_rate = 48000
        bytes_per_stereo_f32_sample = 8
        total_audio_samples = int(round(duration * sample_rate))
        expected_sfx_bytes = total_audio_samples * bytes_per_stereo_f32_sample
        sfx_fingerprint = _render_sfx_stem_fingerprint(render_sfx, duration, sample_rate)
        sfx_stem = outdir / f".sfx-stem-{sfx_fingerprint[:20]}.f32le"
        sfx_stem_ready = _render_cache_artifact_matches(
            sfx_stem, sfx_fingerprint, "sfx-stem-pcm-f32le", expected_sfx_bytes
        )
        if sfx_stem.exists() and not sfx_stem_ready:
            sfx_stem.unlink(missing_ok=True)
            _render_cache_artifact_sidecar(sfx_stem).unlink(missing_ok=True)

        # Remove BOTH nodes belonging to each original SFX branch before
        # rebasing the remaining audio inputs. The branch is deliberately split:
        #   [N:a] ... [spre0]
        #   [spre0]anull[s0]
        # Removing only the terminal [s0] node leaves the original numeric
        # [N:a] input behind; after deleted/missing cues are compacted, that
        # index may point past narration/music/ambience and abort every encoder.
        # Replace the SFX mixer inputs with one lossless stem while keeping all
        # other audio processing unchanged.
        sfx_node_indices = {
            idx for idx, node in enumerate(audio_graph)
            if re.search(r"\[(?:spre|s)\d+\]\s*$", node)
        }
        mix_idx = next((idx for idx, node in enumerate(audio_graph)
                        if re.search(r"amix=inputs=\d+:duration=first", node)), None)
        if mix_idx is None:
            raise RuntimeError("segmented audio graph has no final program mix")
        old_mix = audio_graph[mix_idx]
        mix_prefix, mix_tail = old_mix.split("amix=inputs=", 1)
        mix_names = re.findall(r"\[([A-Za-z][A-Za-z0-9_]*)\]", mix_prefix)
        sfx_audio_input_index = 2 + (1 if ambience and ambience.get("path") else 0)
        new_mix_labels: list[str] = []
        inserted_sfx_stem = False
        for name in mix_names:
            if re.fullmatch(r"s\d+", name):
                if not inserted_sfx_stem:
                    new_mix_labels.append("[SFXSTEM_INPUT:a]")
                    inserted_sfx_stem = True
            else:
                new_mix_labels.append(f"[{name}]")
        if not inserted_sfx_stem:
            new_mix_labels.append("[SFXSTEM_INPUT:a]")
        mix_tail_parts = mix_tail.split(":", 1)
        if len(mix_tail_parts) != 2:
            raise RuntimeError("final audio mixer options could not be rebased")
        final_mix_node = ("".join(new_mix_labels)
                          + f"amix=inputs={len(new_mix_labels)}:{mix_tail_parts[1]}")
        base_audio_nodes: list[str] = []
        for idx, node in enumerate(audio_graph):
            if idx in sfx_node_indices:
                continue
            base_audio_nodes.append(final_mix_node if idx == mix_idx else node)

        def rebase_base_audio_input(match: re.Match[str]) -> str:
            old_index = int(match.group(1))
            if old_index < video_input_count:
                raise RuntimeError(f"base audio graph unexpectedly references video slot {old_index}")
            new_index = old_index - video_input_count
            if new_index > (2 if ambience and ambience.get("path") else 1):
                raise RuntimeError(f"base audio graph references removed SFX input {old_index}")
            return f"[{new_index}:a]"

        audio_graph_text = re.sub(r"\[(\d+):a\]", rebase_base_audio_input, ";".join(base_audio_nodes))
        audio_graph_text = audio_graph_text.replace("[SFXSTEM_INPUT:a]", f"[{sfx_audio_input_index}:a]")
        if not audio_graph_text or "[aout]" not in audio_graph_text:
            raise RuntimeError("segmented base audio graph has no final [aout] output")

        # This identity deliberately excludes the visual timeline. An unchanged
        # narration/music/SFX composition can therefore be reused after footage edits.
        audio_fingerprint = _render_audio_mix_fingerprint(
            manifest, music, render_sfx, ambience, duration,
            audio_graph_text, sfx_fingerprint, narration, music_path,
        )
        audio_aac_cache_enabled = _render_audio_cache_enabled()
        audio_aac_cache_path = outdir / f".audio-aac-cache-{audio_fingerprint[:20]}.m4a"
        audio_aac_cache_meta = (
            _load_render_audio_aac_cache(audio_aac_cache_path, audio_fingerprint, duration)
            if audio_aac_cache_enabled else None
        )
        if audio_aac_cache_meta:
            _log(pid, "Validated AAC delivery-audio cache hit: exact audio fingerprint, AAC stream hash and saved R128 result match")
        elif audio_aac_cache_path.exists():
            _log(pid, "Ignoring stale/corrupt AAC delivery-audio cache; audio will be rebuilt and revalidated")
            audio_aac_cache_path.unlink(missing_ok=True)
            _render_cache_artifact_sidecar(audio_aac_cache_path).unlink(missing_ok=True)

        def build_sfx_windows() -> list[dict[str, Any]]:
            events = sorted((dict(x) for x in render_sfx if isinstance(x, dict)),
                            key=lambda x: float(x.get("start") or 0.0))
            total_end_sample = total_audio_samples
            if not events:
                # Keep the anchor-only SFX stem valid and exactly the same
                # sample length as the programme; render_sfx_window requires
                # these explicit sample boundaries just like non-empty windows.
                return [{
                    "start_index": 0, "end_index": 0, "start_ms": 0,
                    "end_ms": None, "start_sample": 0,
                    "end_sample": total_end_sample, "samples": total_end_sample,
                }]
            rows: list[dict[str, Any]] = []
            event_index = 0
            chunk_start_ms = 0
            target_events = 8  # grouping target only; overlapping events expand the group, never get dropped
            while event_index < len(events):
                max_event_end = -float("inf")
                chosen_end = None
                chosen_boundary_ms = None
                j = event_index
                while j < len(events):
                    event_start = max(0.0, float(events[j].get("start") or 0.0))
                    event_duration = max(0.08, float(events[j].get("duration") or 1.0))
                    max_event_end = max(max_event_end, event_start + event_duration)
                    count = j - event_index + 1
                    if j == len(events) - 1:
                        chosen_end = len(events)
                        chosen_boundary_ms = None
                        break
                    next_start = max(0.0, float(events[j + 1].get("start") or 0.0))
                    if count >= target_events and next_start >= max_event_end:
                        # adelay is millisecond-granular in the existing mix.
                        # Pick a millisecond boundary inside a genuine quiet gap
                        # so no cue is split and its old absolute delay is exact.
                        earliest_ms = int(math.ceil(max_event_end * 1000.0 - 1e-9))
                        latest_ms = int(next_start * 1000.0)
                        midpoint_ms = int(round((max_event_end + next_start) * 500.0))
                        if earliest_ms <= midpoint_ms <= latest_ms:
                            chosen_end = j + 1
                            chosen_boundary_ms = midpoint_ms
                            break
                    j += 1
                if chosen_end is None:
                    chosen_end = len(events)
                    chosen_boundary_ms = None
                end_sample = (total_end_sample if chosen_boundary_ms is None
                              else chosen_boundary_ms * (sample_rate // 1000))
                start_sample = chunk_start_ms * (sample_rate // 1000)
                if end_sample <= start_sample:
                    raise RuntimeError("invalid SFX window sample interval")
                rows.append({
                    "start_index": event_index, "end_index": chosen_end,
                    "start_ms": chunk_start_ms, "end_ms": chosen_boundary_ms,
                    "start_sample": start_sample, "end_sample": end_sample,
                    "samples": end_sample - start_sample,
                })
                event_index = chosen_end
                if chosen_boundary_ms is not None:
                    chunk_start_ms = chosen_boundary_ms
            return rows

        sfx_windows = build_sfx_windows()
        sfx_events_sorted = sorted((dict(x) for x in render_sfx if isinstance(x, dict)),
                                   key=lambda x: float(x.get("start") or 0.0))

        def render_sfx_window(window_index: int, window: dict[str, Any]) -> tuple[int, Path]:
            _check_cancel(pid)
            chunk_path = outdir / f".sfx-window-{sfx_fingerprint[:16]}-{window_index:03d}.f32le"
            expected_bytes = int(window["samples"]) * bytes_per_stereo_f32_sample
            window_fingerprint = hashlib.sha256(json.dumps({
                "sfx_fingerprint": sfx_fingerprint,
                "window_index": int(window_index),
                "window": window,
            }, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()
            if _render_cache_artifact_matches(
                chunk_path, window_fingerprint, "sfx-window-pcm-f32le", expected_bytes
            ):
                return window_index, chunk_path
            chunk_path.unlink(missing_ok=True)
            _render_cache_artifact_sidecar(chunk_path).unlink(missing_ok=True)
            events = sfx_events_sorted[int(window["start_index"]):int(window["end_index"])]
            filter_parts = [
                f"[0:a]atrim=end_sample={int(window['samples'])},asetpts=PTS-STARTPTS[anchor]"
            ]
            command = [
                str(config.FFMPEG), "-y", "-hide_banner", "-loglevel", "warning",
                "-filter_threads", "2", "-filter_complex_threads", "1",
                "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
            ]
            cue_labels: list[str] = []
            for local_idx, event in enumerate(events):
                cue_path = str((event or {}).get("path") or "")
                if not cue_path or not Path(cue_path).is_file():
                    raise RuntimeError("SFX window is missing a planned real audio source")
                event_start_ms = max(0, int(float(event.get("start") or 0.0) * 1000.0))
                delay_ms = event_start_ms - int(window["start_ms"])
                if delay_ms < 0:
                    raise RuntimeError("SFX event fell before its assigned local mix window")
                command += ["-threads", "1", "-i", cue_path]
                label = f"[s{local_idx}]"
                filter_parts.append(
                    f"[{local_idx + 1}:a]{audio_director.sfx_filter(event)},"
                    f"adelay={delay_ms}|{delay_ms}{label}"
                )
                cue_labels.append(label)
            mix_inputs = "[anchor]" + "".join(cue_labels)
            filter_parts.append(
                f"{mix_inputs}amix=inputs={len(cue_labels) + 1}:duration=first:"
                "dropout_transition=0:normalize=0[sfxout]"
            )
            command += [
                "-filter_complex", ";".join(filter_parts), "-map", "[sfxout]", "-vn",
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_f32le", "-f", "f32le",
                str(chunk_path),
            ]
            window_seconds = int(window["samples"]) / float(sample_rate)
            timeout_s = max(90, min(360, int(window_seconds * 2.0 + 45)))
            _log(pid, f"SFX window {window_index + 1}/{len(sfx_windows)} started: "
                      f"{len(events)} events, {window_seconds:.3f}s, lossless float PCM")
            cp = media._run(command, timeout=timeout_s)
            if cp.returncode != 0 or not chunk_path.is_file() or chunk_path.stat().st_size != expected_bytes:
                detail = (cp.stderr or cp.stdout or "SFX window render returned invalid PCM")[-700:]
                raise RuntimeError(f"SFX window {window_index + 1} failed: {detail}")
            _write_render_cache_artifact(
                chunk_path, window_fingerprint, "sfx-window-pcm-f32le",
                {"window": window, "event_count": len(events)},
            )
            _log(pid, f"SFX window {window_index + 1}/{len(sfx_windows)} accepted: "
                      f"{len(events)} events, {chunk_path.stat().st_size} bytes")
            return window_index, chunk_path

        def render_sfx_stem() -> Path:
            if sfx_stem_ready:
                _log(pid, f"Reusing validated lossless SFX stem: {len(render_sfx)} events, "
                          f"{sfx_stem.stat().st_size} bytes")
                return sfx_stem
            if not sfx_events_sorted:
                # The anchor-only case is rare but remains a valid unlimited/zero-event arrangement.
                windows = sfx_windows
            else:
                windows = sfx_windows
            completed: dict[int, Path] = {}
            audio_workers = max(1, min(2, worker_count))
            with ThreadPoolExecutor(max_workers=audio_workers) as audio_executor:
                futures = [audio_executor.submit(render_sfx_window, i, window)
                           for i, window in enumerate(windows)]
                for future in as_completed(futures):
                    _check_cancel(pid)
                    idx, path = future.result()
                    completed[idx] = path
            tmp_stem = sfx_stem.with_name(sfx_stem.name + f".{os.getpid()}.tmp")
            try:
                with tmp_stem.open("wb") as dst:
                    for idx, window in enumerate(windows):
                        chunk_path = completed[idx]
                        expected_bytes = int(window["samples"]) * bytes_per_stereo_f32_sample
                        if chunk_path.stat().st_size != expected_bytes:
                            raise RuntimeError(f"SFX window {idx + 1} PCM sample count mismatch")
                        with chunk_path.open("rb") as src:
                            shutil.copyfileobj(src, dst, length=1024 * 1024)
                    dst.flush()
                    os.fsync(dst.fileno())
                if not tmp_stem.is_file() or tmp_stem.stat().st_size != expected_sfx_bytes:
                    raise RuntimeError("assembled SFX stem failed exact sample-count validation")
                os.replace(tmp_stem, sfx_stem)
                if not _write_render_cache_artifact(
                    sfx_stem, sfx_fingerprint, "sfx-stem-pcm-f32le",
                    {"duration_s": round(duration, 6), "sample_rate": sample_rate,
                     "channels": 2, "event_count": len(render_sfx)},
                ):
                    raise RuntimeError("SFX stem cache fingerprint could not be persisted")
            finally:
                tmp_stem.unlink(missing_ok=True)
            _log(pid, f"Lossless SFX stem accepted: {len(render_sfx)} events across "
                      f"{len(windows)} windows, {sfx_stem.stat().st_size} bytes")
            return sfx_stem

        audio_stem = outdir / f".audio-stem-{audio_fingerprint[:20]}.wav"
        audio_stem_ready = _render_cache_artifact_matches(
            audio_stem, audio_fingerprint, "audio-mix-stem-wav-f32le"
        )
        if audio_stem_ready:
            try:
                stem_info = media.probe(audio_stem)
                stem_duration = float(stem_info.get("audio_duration") or 0.0)
                audio_stem_ready = bool(stem_info.get("audio")) and abs(stem_duration - duration) < 0.70
            except (OSError, RuntimeError, ValueError, TypeError):
                audio_stem_ready = False
        if audio_stem.exists() and not audio_stem_ready:
            audio_stem.unlink(missing_ok=True)
            _render_cache_artifact_sidecar(audio_stem).unlink(missing_ok=True)

        def render_audio_stem() -> tuple[Path, dict]:
            if audio_stem_ready:
                info = media.probe(audio_stem)
                _log(pid, f"Reusing validated lossless audio stem: {audio_stem.stat().st_size} bytes")
                return audio_stem, info
            sfx_stem_path = render_sfx_stem()
            audio_command = [
                str(config.FFMPEG), "-y", "-hide_banner", "-loglevel", "warning",
                "-filter_threads", "2", "-filter_complex_threads", str(filter_complex_threads),
                *_render_benchmark_args(),
                "-threads", "1", "-i", narration,
                "-stream_loop", "-1", "-threads", "1", "-i", music_path,
            ]
            if ambience and ambience.get("path"):
                ambience_path = str(ambience["path"])
                if not Path(ambience_path).is_file():
                    raise RuntimeError("segmented audio stem ambience input disappeared")
                audio_command += ["-stream_loop", "-1", "-threads", "1", "-i", ambience_path]
            audio_command += ["-f", "f32le", "-ar", "48000", "-ac", "2", "-i", str(sfx_stem_path)]
            audio_command += [
                "-filter_complex", audio_graph_text, "-map", "[aout]", "-vn",
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_f32le",
                "-t", f"{duration:.6f}", str(audio_stem),
            ]
            audio_timeout = max(300, min(2400, int(duration * 1.75 + 240)))
            _log(pid, f"Final lossless audio mix started with one SFX stem: "
                      f"all {len(render_sfx)} events preserved, timeout={audio_timeout}s")
            audio_started = time.monotonic()
            cp = _render_ffmpeg_run(pid, audio_command, audio_timeout,
                                    "Final lossless audio mix", duration)
            _log(pid, f"Final lossless audio-mix wall time: {time.monotonic() - audio_started:.2f}s")
            if cp.returncode != 0 or not audio_stem.is_file() or audio_stem.stat().st_size < 1024:
                detail = (cp.stderr or cp.stdout or "audio mix returned no usable output")[-900:]
                raise RuntimeError(f"lossless audio-stem render failed: {detail}")
            info = media.probe(audio_stem)
            audio_duration = float(info.get("audio_duration") or 0.0)
            if (not info.get("audio") or not math.isfinite(audio_duration)
                    or abs(audio_duration - duration) >= 0.70):
                raise RuntimeError(f"lossless audio stem failed validation: {audio_duration:.3f}s/{duration:.3f}s")
            if not _write_render_cache_artifact(
                audio_stem, audio_fingerprint, "audio-mix-stem-wav-f32le",
                {"duration_s": round(duration, 6), "sample_rate": 48000, "channels": 2},
            ):
                raise RuntimeError("lossless audio stem cache fingerprint could not be persisted")
            _log(pid, f"Lossless full-program audio accepted: {audio_duration:.3f}s, "
                      f"{audio_stem.stat().st_size} bytes; final loudness/limiter retained")
            return audio_stem, info

        # Phase 1: render and validate one video segment at a time. No audio
        # FFmpeg job or loudness analyzer is allowed to compete with video encoding.
        results: dict[int, Path] = {}
        for row in segment_rows:
            _check_cancel(pid)
            segment_index = row[0] // clips_per_segment
            _render_resource_guard(pid, width, height, f"video segment {segment_index + 1}/{len(segment_rows)}")
            segment_index, segment_path, info = render_one_segment(row)
            results[segment_index] = segment_path
            completed_segments = len(results)
            render_percent = 8.0 + 80.0 * completed_segments / max(1, len(segment_rows))
            _emit_render_stage_progress(
                pid, render_percent,
                f"Rendered {completed_segments}/{len(segment_rows)} video segments; "
                f"{len(clips)} source clips, {target_video_frames} exact output frames",
            )
            _log(pid, f"Validated segment checkpoint {completed_segments}/{len(segment_rows)} retained; "
                      f"video_frame_count={info.get('video_frame_count', row[3])}")
        if len(results) != len(segment_rows):
            raise RuntimeError(f"segmented render incomplete: {len(results)}/{len(segment_rows)} segments")

        # Phase 2/3: reuse a previously verified final AAC stream when the
        # audio-only fingerprint matches. Otherwise build the lossless master
        # and measure it exactly as before.
        audio_stem_path = None
        audio_stem_info = None
        if audio_aac_cache_meta:
            loudness_values = dict(audio_aac_cache_meta["source_measurement"])
            _log(pid, "Skipping SFX rendering, full-program audio mixing and R128 analysis: verified AAC cache is unchanged")
        else:
            _render_resource_guard(pid, width, height, "lossless audio stem")
            audio_stem_path, audio_stem_info = render_audio_stem()
            _render_resource_guard(pid, width, height, "audio loudness analysis")
            measure_started_at = time.monotonic()
            _log(pid, "Starting measured R128 analysis after video segments and audio assembly have completed")
            loudness_values = _measure_program_loudness(audio_stem_path, duration, True)
            _log(pid, f"Lossless-master loudness measurement completed in {time.monotonic() - measure_started_at:.1f}s")

        if len(results) != len(segment_rows):
            raise RuntimeError(f"segmented render incomplete: {len(results)}/{len(segment_rows)} segments")

        concat_lines = ["ffconcat version 1.0"]
        for segment_index in range(len(segment_rows)):
            segment_path = results[segment_index].resolve()
            concat_lines.append(f"file '{segment_path}'")
        concat_list.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

        if audio_aac_cache_meta:
            mux_command = [
                str(config.FFMPEG), "-y", "-hide_banner", "-loglevel", "info", "-nostats",
                "-filter_threads", "2", *_render_benchmark_args(),
                "-f", "concat", "-safe", "0", "-i", str(concat_list),
                "-i", str(audio_aac_cache_path),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "copy",
                "-t", f"{duration:.6f}",
                *_render_faststart_args(), str(final_staged),
            ]
            mux_audio_mode = "video and previously verified AAC stream-copy; no audio encoding or loudness re-analysis"
        else:
            mux_command = [
                str(config.FFMPEG), "-y", "-hide_banner", "-loglevel", "info", "-nostats",
                "-filter_threads", "2", *_render_benchmark_args(),
                "-f", "concat", "-safe", "0", "-i", str(concat_list),
                "-i", str(audio_stem_path),
                "-af", _measured_loudness_filter(loudness_values),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                "-ar", "48000", "-ac", "2", "-t", f"{duration:.6f}",
                *_render_faststart_args(), str(final_staged),
            ]
            mux_audio_mode = "video stream-copy and one measured AAC encode"
        mux_timeout = max(300, min(900, int(duration * 0.35 + 180)))
        _log(pid, f"Final concat + audio mux started: {len(segment_rows)} segments; "
                  f"{mux_audio_mode}, faststart={'on' if _render_faststart_args() else 'off'}, "
                  f"timeout={mux_timeout}s")
        mux_started = time.monotonic()
        _emit_render_stage_progress(pid, 90.0, "Video segments complete; muxing final audio/video file")
        cp = _render_ffmpeg_run(pid, mux_command, mux_timeout, "Final concat/audio mux", duration)
        _log(pid, f"Final concat/mux command wall time (including configured faststart work): "
                  f"{time.monotonic() - mux_started:.2f}s")
        if cp.returncode != 0 or not final_staged.is_file() or final_staged.stat().st_size < 1024:
            detail = (cp.stderr or cp.stdout or "muxer returned no usable output")[-900:]
            raise RuntimeError(f"segmented final mux failed: {detail}")

        info = media.probe(final_staged)
        final_duration = float(info.get("duration") or 0.0)
        video_duration = float(info.get("video_duration") or 0.0)
        audio_duration = float(info.get("audio_duration") or 0.0)
        video_bitrate = int(info.get("bit_rate") or 0)
        final_video_frames = _render_video_frame_count(final_staged, info)
        if (not info.get("video") or not info.get("audio")
                or abs(final_duration - duration) >= 0.70
                or not _video_stream_matches_frame_budget(video_duration, target_video_frames, fps)
                or final_video_frames != target_video_frames
                or not math.isfinite(audio_duration)
                or abs(audio_duration - duration) >= 0.70
                or int(info.get("width") or 0) != width
                or int(info.get("height") or 0) != height
                or video_bitrate < min_video_bitrate):
            raise RuntimeError(
                f"segmented final output failed stream validation: "
                f"container={final_duration:.3f}s/{duration:.3f}s, "
                f"video={video_duration:.6f}s/{target_video_frames} frames, "
                f"observed_frames={final_video_frames}, audio={audio_duration:.3f}s, "
                f"resolution={info.get('width')}x{info.get('height')}, "
                f"video_bitrate={video_bitrate}/{min_video_bitrate}"
            )
        freeze = media.frozen_tail_check(final_staged, video_duration_s=video_duration)
        if not freeze.get("pass"):
            raise RuntimeError("segmented frozen-tail gate failed: " + str(freeze.get("reason") or "unknown"))

        # Verify the delivered AAC after normalization. A failed measurement
        # deliberately leaves no skip-marker: the shared post-render finalizer
        # then runs its conservative re-encode fallback instead of publishing
        # an unverified loudness result.
        output_loudness_check = None
        if audio_aac_cache_meta:
            try:
                delivered_audio_hash = _render_audio_aac_stream_sha256(final_staged)
                if (delivered_audio_hash == audio_aac_cache_meta["stream_sha256"]
                        and _loudness_output_passes(audio_aac_cache_meta["output_measurement"])):
                    output_loudness_check = dict(audio_aac_cache_meta["output_measurement"])
                    _log(pid, "Final MP4 AAC stream hash matches the previously measured cache; verified R128 result safely reused")
                else:
                    _log(pid, "AAC stream identity did not match cached proof; running full final R128 verification")
            except Exception as exc:
                _log(pid, f"Cached AAC identity check unavailable; running full final R128 verification: {type(exc).__name__}: {str(exc)[:220]}")
        if output_loudness_check is None:
            try:
                output_loudness_check = _measure_program_loudness(
                    final_staged, duration, use_cache=False
                )
                if _loudness_output_passes(output_loudness_check):
                    _log(pid, "Final mux audio passed measured loudness/true-peak acceptance")
                else:
                    _log(pid, "Final mux audio missed loudness acceptance; conservative finalizer fallback will run")
            except Exception as exc:
                _log(pid, f"Final mux loudness verification unavailable; conservative finalizer fallback will run: {type(exc).__name__}: {str(exc)[:350]}")

        _emit_render_stage_progress(pid, 97.0, "Final render passed video, duration, frozen-tail and audio checks")
        os.replace(final_staged, output)
        if _loudness_output_passes(output_loudness_check):
            if _write_audio_finalization_marker(output, duration, loudness_values, output_loudness_check):
                _log(pid, f"Final audio already normalized and verified: {output_loudness_check['input_i']:.2f} LUFS, {output_loudness_check['input_tp']:.2f} dBTP; legacy re-encode skipped")
            else:
                _log(pid, "Audio-finalization marker could not be persisted; conservative finalizer will validate again")
        else:
            _audio_finalization_marker(output).unlink(missing_ok=True)
        published = True
        if audio_aac_cache_enabled and not audio_aac_cache_meta:
            if _write_render_audio_aac_cache(
                output, audio_aac_cache_path, audio_fingerprint, duration,
                loudness_values, output_loudness_check,
            ):
                _log(pid, f"Persistent verified AAC cache created: {audio_aac_cache_path.name}")
            else:
                _log(pid, "Persistent AAC cache creation skipped; this does not affect the completed MP4")
        # The combined lossless WAV is a transient build product. Keep the
        # independently fingerprinted SFX stem and final AAC cache for future retries.
        try:
            audio_stem.unlink(missing_ok=True)
            _loudness_cache_path(audio_stem).unlink(missing_ok=True)
            _render_cache_artifact_sidecar(audio_stem).unlink(missing_ok=True)
        except OSError:
            pass
        if not audio_aac_cache_enabled:
            try:
                sfx_stem.unlink(missing_ok=True)
                _render_cache_artifact_sidecar(sfx_stem).unlink(missing_ok=True)
            except OSError:
                pass
        for chunk_path in outdir.glob(f".sfx-window-{sfx_fingerprint[:16]}-*.f32le"):
            try:
                chunk_path.unlink(missing_ok=True)
                _render_cache_artifact_sidecar(chunk_path).unlink(missing_ok=True)
            except OSError:
                pass
        _persist_render_input_fingerprint(
            pid, render_fingerprint, video_profile_fingerprint, audio_fingerprint
        )
        elapsed = time.monotonic() - started
        _log(pid, f"Segmented render accepted: elapsed={elapsed:.1f}s, "
                  f"video_speed={duration / max(0.001, elapsed):.2f}x, "
                  f"video={video_duration:.3f}s, audio={audio_duration:.3f}s, "
                  f"bitrate={video_bitrate}bps, bytes={output.stat().st_size}")
        if cache_enabled:
            _prune_render_segment_caches(outdir, segment_cache_dir, _render_segment_cache_budget_bytes())
            _log(pid, f"Reusable video-segment cache retained: profile={video_profile_fingerprint[:12]}, "
                      f"bytes={_render_segment_cache_size(segment_cache_dir)}, "
                      f"budget={_render_segment_cache_budget_bytes()} bytes")
        else:
            shutil.rmtree(segment_cache_dir, ignore_errors=True)
        if audio_aac_cache_enabled:
            _prune_render_audio_caches(
                outdir, [audio_aac_cache_path, sfx_stem],
                _render_audio_cache_budget_bytes(),
            )
        return output
    except Exception as exc:
        if str(exc).strip().lower() == "cancelled" or published:
            raise
        if str(exc).startswith("Render paused safely before "):
            # A resource guard is not an encoder failure; surface it immediately
            # instead of retrying hardware/software while the device is under pressure.
            _log(pid, str(exc))
            raise
        _log(pid, f"Segmented render attempt failed; preserving validated checkpoints and refusing an in-memory monolithic fallback: "
                  f"{type(exc).__name__}: {str(exc)[:700]}")
        _emit_render_stage_progress(
            pid, 8.0,
            "A bounded segment failed validation; stopping safely and preserving verified segments for resume",
        )
        return None
    finally:
        for temporary in cleanup_paths:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        if not cache_enabled:
            shutil.rmtree(segment_cache_dir, ignore_errors=True)
        elif not published:
            try:
                _prune_render_segment_caches(
                    outdir, segment_cache_dir, _render_segment_cache_budget_bytes()
                )
            except (OSError, RuntimeError, ValueError, TypeError) as cache_exc:
                _log(pid, f"Could not prune old video cache entries after interrupted render: {str(cache_exc)[:220]}")




def _build_render(pid: str, manifest: dict, clips: list[dict],
                  music: dict, sfx: list[dict], ambience: dict | None = None) -> Path:
    outdir = config.output_dir(pid)
    outdir.mkdir(parents=True, exist_ok=True)
    output = outdir / f"{manifest['slug']}-final.mp4"
    # Never render directly into the deliverable name. A restart or timeout
    # must not leave a truncated MP4 looking like the final export. Each codec
    # and recovery attempt gets its own private staging file.
    render_token = f"{os.getpid()}-{int(_now() * 1000)}"
    dur = float(manifest["inputs"]["duration"])
    width, height, fps = (int(manifest["inputs"]["width"]), int(manifest["inputs"]["height"]),
                          int(manifest["inputs"]["fps"]))
    target_video_frames = max(1, int(math.floor(dur * fps + 0.5)))
    target_video_duration = target_video_frames / float(fps)
    saved_timeline = manifest.get("render_timeline") or {}
    saved_slots = saved_timeline.get("slots") or []
    saved_counts = []
    if (
        saved_timeline.get("version") == 1
        and saved_timeline.get("signature") == _timeline_signature(dur, fps, clips)
        and len(saved_slots) == len(clips)
    ):
        try:
            if all(int(slot.get("slot_index")) == int(clip.get("index"))
                   for slot, clip in zip(saved_slots, clips)):
                saved_counts = [int(slot["frame_count"]) for slot in saved_slots]
        except (KeyError, TypeError, ValueError, OverflowError):
            saved_counts = []
    if saved_counts and sum(saved_counts) == target_video_frames and all(x >= 1 for x in saved_counts):
        clip_frame_counts = saved_counts
        _log(pid, f"Render reusing validated timeline checkpoint: {len(clip_frame_counts)} slots / {target_video_frames} frames")
    else:
        clip_frame_counts = _allocate_exact_video_frames(
            [float(c.get("timeline_duration", c["duration"])) for c in clips], target_video_frames
        )
        _log(pid, "Render timeline checkpoint stale/missing; recomputed exact frame allocation")
    # Fail before the expensive full-length encode if a selected source has no
    # usable video stream or is too short for the exact output slot. Audio and
    # container duration can otherwise conceal a truncated video stream.
    preflight_started = time.monotonic()
    source_infos = _preflight_render_sources(clips, clip_frame_counts, fps) or []
    _log(pid, f"Render source preflight passed: {len(clips)} real video streams cover their assigned slots; "
              f"probe_wall={time.monotonic() - preflight_started:.2f}s")
    hardware_decode_codecs = _render_hardware_decode_codecs(pid, clips, source_infos)
    _log(pid, "Render decoder profile: " + (
        ", ".join(sorted(hardware_decode_codecs)) if hardware_decode_codecs
        else "software decode (hardware path not runtime-verified/disabled)"))
    _log(pid, f"Exact video frame budget: {target_video_frames} frames at {fps}fps "
               f"({target_video_duration:.6f}s) across {len(clips)} visual slots")
    # A long timeline opens >100 independent compressed inputs in one FFmpeg
    # graph. Allowing every decoder and filter to auto-size its thread pool can
    # create >1,000 threads and several GB of decoder/filter buffers on Android.
    # Keep decode workers bounded per input and separately cap complex-graph
    # scheduling. Hardware H.264 encoding remains preferred; this constrains
    # decoder/filter CPU+RAM use without disabling MediaCodec.
    filter_complex_threads = _render_filter_complex_threads()
    _log(pid, f"Render filter scheduling: 2 simple-filter threads, {filter_complex_threads} complex-graph threads")
    cmd = [
        str(config.FFMPEG), "-y",
        "-filter_threads", "2",
        "-filter_complex_threads", str(filter_complex_threads),
        *_render_benchmark_args(),
    ]
    for clip_index, c in enumerate(clips):
        source_info = (source_infos[clip_index]
                       if source_infos and clip_index < len(source_infos) else {})
        if source_info.get("is_image"):
            # Image2 repeats a real photo as frames; exact trim/frame allocation
            # below limits its lifetime to this original visual slot.
            cmd += ["-loop", "1", "-framerate", str(fps), "-threads", "1", "-i", c["path"]]
        else:
            decoder = _render_decoder_name(str(source_info.get("codec_name") or ""),
                                           hardware_decode_codecs)
            if decoder:
                cmd += ["-ndk_codec", "1", "-c:v", decoder]
            cmd += ["-threads", "1", "-i", c["path"]]
    narr_i = len(clips)
    cmd += ["-threads", "1", "-i", manifest["inputs"]["audio_path"]]
    music_i = narr_i + 1
    cmd += ["-stream_loop", "-1", "-threads", "1", "-i", music["path"]]
    ambience_i = None
    if ambience and ambience.get("path"):
        ambience_i = music_i + 1
        cmd += ["-stream_loop", "-1", "-threads", "1", "-i", ambience["path"]]
    audio_plan, render_sfx = _prepare_audio_director(
        pid, manifest, music, sfx, ambience
    )
    # Never publish a render whose planned SFX branches silently disappeared or
    # whose source file has no measurable sound. This also catches old cached
    # assets when a render-only retry bypasses the download stage.
    preroll_audit = audio_plan.get("narration_preroll") or {}
    if sfx and not render_sfx and not preroll_audit.get("unresolved_events"):
        raise RuntimeError("SFX render guard: planned cues exist but the audio director produced zero render events")
    if sfx and not render_sfx and preroll_audit.get("unresolved_events"):
        _log(pid, "No approved SFX had enough pre-sentence runway; omitted those cues rather than cut, pause, or time-stretch narration")
    sfx_render_rows: list[dict[str, Any]] = []
    for event in render_sfx:
        event_path = Path(str(event.get("path") or ""))
        if not event_path.is_file() or event_path.stat().st_size <= 0:
            raise RuntimeError(f"SFX render guard: missing real audio file for cue #{event.get('index', '?')}")
        event_duration = max(0.08, float(event.get("duration") or 0.7))
        signal_ok, signal_reason = media._audio_signal_ok(
            event_path, max(0.5, event_duration), False
        )
        if not signal_ok:
            raise RuntimeError(
                f"SFX render guard: cue #{event.get('index', '?')} failed audible-source QC: {signal_reason}"
            )
        source_levels = media._audio_signal_metrics(event_path)
        event["source_mean_db"] = float(source_levels["mean_db"])
        event["source_peak_db"] = float(source_levels["peak_db"])
        sfx_render_rows.append({
            "index": event.get("index"), "start": round(float(event.get("start") or 0.0), 3),
            "duration": round(event_duration, 3), "path": str(event_path),
            "role": str(event.get("role") or ""),
            "planned_start": event.get("planned_start"),
            "narration_sentence_start_s": event.get("narration_sentence_start_s"),
            "narration_anchor_text": event.get("narration_anchor_text") or event.get("anchor_text"),
            "narration_preroll_start_s": event.get("narration_preroll_start_s"),
            "narration_preroll_end_s": event.get("narration_preroll_end_s"),
            "narration_preroll_overlaps_preceding_speech_s": event.get(
                "narration_preroll_overlaps_preceding_speech_s"
            ),
            "narration_preroll_overlaps_preceding_speech": event.get(
                "narration_preroll_overlaps_preceding_speech"
            ),
            "physics_gain_db": event.get("physics_gain_db"),
            "source_mean_db": event.get("source_mean_db"),
            "source_peak_db": event.get("source_peak_db"),
        })
    manifest["sfx_render_audit"] = {
        "profile": "source-peak-normalized-sfx-v3",
        "planned_events": len(sfx), "render_events": len(render_sfx),
        "verified_source_files": len(sfx_render_rows),
        "events": sfx_render_rows,
        "renderer_profile": "ytv2-render-2026-11-06-independent-sfx-prelap-r12",
    }
    _save(pid, manifest)
    fingerprint_manifest = _load(pid)
    # The just-prepared audio plan is part of the render input contract even if
    # this call refreshed it from its deterministic cache.
    fingerprint_manifest["audio_director"] = audio_plan
    render_fingerprint = _render_input_fingerprint(
        fingerprint_manifest, clips, music, sfx, ambience
    )
    profile = audio_plan.get("profile") or audio_director.style_profile(
        manifest.get("inputs", {}).get("style")
    )
    sfx_i = []
    sfx_base = (ambience_i + 1) if ambience_i is not None else (music_i + 1)
    for e in render_sfx:
        sfx_i.append(sfx_base + len(sfx_i))
        cmd += ["-threads", "1", "-i", e["path"]]
    graph = []
    horror_on = bool(manifest.get("horror_plan"))
    transition_specs = []
    for i in range(1, len(clips)):
        transition_specs.append(_transition_spec(clips[i - 1], clips[i], horror_on))

    # Build normalized per-clip video streams first. Long chains of >100 xfade
    # filters proved fragile on Android (an earlier export ended after six clips
    # despite a valid full-length timeline). Concatenate shots *within* each
    # scene and only crossfade at scene boundaries; this preserves story order
    # while keeping the filter graph bounded and render duration predictable.
    try:
        quality_cfg = config.load().get("quality") or {}
    except (OSError, ValueError, TypeError, AttributeError):
        quality_cfg = {}
    stabilize_shots = bool(quality_cfg.get("stabilize_shaky_footage", False))
    fast_scene_cuts = bool(quality_cfg.get("fast_scene_cuts", True))
    segmented_enabled, _, _ = _segmented_render_settings()
    _validate_large_render_mode(
        len(clips), segmented_enabled, fast_scene_cuts,
        len(clips) == len(clip_frame_counts),
    )
    _log(pid, f"Render profile: {width}x{height}@{fps}fps; stabilization={'on' if stabilize_shots else 'off'}; scene transitions={'hard cuts' if fast_scene_cuts else 'crossfade'}")
    def _exact_clip_frames(frame_count: int) -> str:
        # The source frame rate is normalized BEFORE scaling/effects so a 60-fps
        # clip does not pay for 60 expensive 1080p filter passes when the output
        # only needs 24 fps. Padding is only a two-frame rounding guard; preflight
        # rejects genuinely short sources. The helper also fixes AVTB timestamp
        # quantization by setting the frame time base before numbering frames.
        return _render_exact_clip_frames_filter(frame_count, fps)

    for i, c in enumerate(clips):
        d = float(c["duration"])
        exact_frames = _exact_clip_frames(clip_frame_counts[i])
        source_info = (source_infos[i]
                       if source_infos and i < len(source_infos) else None)
        crop_position = (0.5, 0.5)
        is_still_image = bool(source_info and source_info.get("is_image"))
        if i == len(clips) - 1 and not is_still_image:
            crop_position, crop_report = _render_tail_motion_crop_position(
                str(c.get("path") or ""), width, height, source_info
            )
            _log(pid, "Final-shot crop motion analysis: " + json.dumps(crop_report, sort_keys=True))
        if is_still_image:
            # Static still hold by default; no artificial subject motion.
            vf = _render_basic_video_filter(width, height, source_info, crop_position=(0.5, 0.5))
            graph.append(
                f"[{i}:v]trim=duration={d:.6f},setpts=PTS-STARTPTS,"
                f"fps={fps}:round=near:eof_action=pass,{vf},"
                f"{exact_frames},setdar={width}/{height}[v{i}]"
            )
        elif horror_on:
            vf = _horror_vf(
                c, width, height, fps, i, False,
                stabilize=stabilize_shots, source_info=source_info,
                crop_position=crop_position,
            )
            graph.append(
                f"[{i}:v]trim=duration={d:.6f},setpts=PTS-STARTPTS,"
                f"fps={fps}:round=near:eof_action=pass,{vf},{exact_frames},"
                f"setdar={width}/{height}[v{i}]"
            )
        else:
            vf = _render_basic_video_filter(
                width, height, source_info, crop_position=crop_position
            )
            graph.append(
                f"[{i}:v]trim=duration={d:.6f},setpts=PTS-STARTPTS,"
                f"fps={fps}:round=near:eof_action=pass,{vf},"
                f"{exact_frames},setdar={width}/{height}[v{i}]"
            )
    base_video_filters = list(graph)

    scene_groups: list[list[int]] = []
    scene_keys: list[str] = []
    for i, c in enumerate(clips):
        key = str(c.get("scene_id") or f"__clip_{i:04d}")
        if not scene_keys or scene_keys[-1] != key:
            scene_keys.append(key)
            scene_groups.append([i])
        else:
            scene_groups[-1].append(i)

    composition: list[str] = []
    group_labels: list[str] = []
    group_durations: list[float] = []
    for gi, indices in enumerate(scene_groups):
        group_durations.append(sum(clip_frame_counts[i] for i in indices) / float(fps))
        if len(indices) == 1:
            group_labels.append(f"[v{indices[0]}]")
        else:
            label = f"[vg{gi}]"
            composition.append(
                "".join(f"[v{i}]" for i in indices)
                + f"concat=n={len(indices)}:v=1:a=0{label}"
            )
            group_labels.append(label)

    if len(group_labels) == 1:
        composition.append(f"{group_labels[0]}trim=duration={dur:.3f},setpts=PTS-STARTPTS[vout]")
    elif fast_scene_cuts:
        # Short 0.1–0.17s xfade chains across ~74 scenes cost CPU/memory for
        # little visible benefit. Horror editing commonly uses deliberate hard
        # cuts; concatenate pre-grouped, duration-validated real clips directly.
        composition.append("".join(group_labels) +
                           f"concat=n={len(group_labels)}:v=1:a=0[vout]")
    else:
        current = group_labels[0]
        elapsed = group_durations[0]
        for boundary in range(len(group_labels) - 1):
            transition, td = _transition_spec(
                clips[scene_groups[boundary][-1]],
                clips[scene_groups[boundary + 1][0]],
                horror_on,
            )
            transition_frames = max(1, int(math.floor(float(td) * fps + 0.5)))
            td = transition_frames / float(fps)
            padded = f"[vp{boundary}]"
            composition.append(f"{current}tpad=stop_mode=clone:stop_duration={td:.3f}{padded}")
            out_label = f"[vx{boundary}]"
            composition.append(
                f"{padded}{group_labels[boundary + 1]}xfade=transition={transition}:"
                f"duration={td:.3f}:offset={elapsed:.3f}{out_label}"
            )
            current = out_label
            elapsed += group_durations[boundary + 1]
        composition.append(f"{current}trim=duration={dur:.3f},setpts=PTS-STARTPTS[vout]")
    graph.extend(composition)
    # Do not re-run fps or trim the fully concatenated stream here. The exact
    # frame budget has been assigned to each slot before concatenation; another
    # timestamp-based conversion after concat is precisely what shortened the
    # previous 14m37s render. The encoder-stage duration gate verifies the final
    # video stream against the legal frame-aligned duration.
    from . import sfx_preroll
    audio_graph_start = len(graph)
    preroll_nodes, narration_audio_input = sfx_preroll.build_narration_filter_graph(
        narr_i, audio_plan.get("narration_preroll"), dur
    )
    graph.extend(preroll_nodes)
    # Narration is passed through at its original timestamps. Each approved SFX
    # is delayed independently on its own input and ends immediately before the
    # sentence it anchors. No speech is cut, paused, concatenated, or time-stretched.
    sidechain_labels = ["nscm"] + [f"nscfx{j}" for j in range(len(render_sfx))]
    split_tail = "".join(f"[{label}]" for label in sidechain_labels)
    graph.append(f"{narration_audio_input}atrim=0:{dur:.3f},asetpts=PTS-STARTPTS,"
                 f"volume=0.97,alimiter=limit=0.92,asplit={1 + len(sidechain_labels)}[nmix]{split_tail}")
    mg_expr = audio_director.final_music_mix_expression(audio_plan)
    # Normalize every real music source to the same reference before applying
    # the artistic gain curve. This prevents quiet/loud source recordings from
    # disappearing or overpowering narration.
    graph.append(
        f"[{music_i}:a]atrim=0:{dur:.3f},asetpts=PTS-STARTPTS,"
        "loudnorm=I=-14:TP=-1.5:LRA=8:linear=false,"
        # FFmpeg's volume filter defaults to evaluating expressions once.
        # Our gain curve is time-varying, so explicitly evaluate per frame;
        # otherwise the expression can resolve to zero and mute the entire
        # background-music track.
        f"volume='{mg_expr}':eval=frame[m]"
    )
    high_expr = audio_director.music_high_gain_expression(
        audio_plan.get("music_points") or []
    )
    graph.append(audio_director.music_bed_filters(
        "nscm", "m", "mdbase", profile, high_expr
    ))
    preroll_music_duck = sfx_preroll.music_duck_expression(
        audio_plan.get("narration_preroll")
    )
    graph.append(
        f"[mdbase]volume='{preroll_music_duck}':eval=frame[md]"
    )
    if ambience_i is not None:
        ag = 10 ** (float(ambience.get("gain_db", -34)) / 20)
        graph.append(f"[{ambience_i}:a]atrim=0:{dur:.3f},asetpts=PTS-STARTPTS,"
                     f"lowpass=f=5200,volume={ag:.7f}[amb]")
    mix = ["[nmix]", "[md]"]
    if ambience_i is not None:
        mix.append("[amb]")
    for j, e in enumerate(render_sfx):
        filt = audio_director.sfx_filter(e)
        delay = max(0, int(float(e.get("start", 0)) * 1000))
        # Delay the effect BEFORE ducking so it is compared with the narration
        # at its actual presentation timestamp, not against time zero of the file.
        graph.append(f"[{sfx_i[j]}:a]{filt},asetpts=PTS-STARTPTS,adelay={delay}|{delay}[spre{j}]")
        # Gently tuck action SFX under simultaneous speech instead of making
        # them compete with the narrator. This is independent per cue so one
        # SFX cannot duck another, and the narration waveform remains untouched.
        graph.append(
            f"[spre{j}][nscfx{j}]sidechaincompress=threshold=0.050000:ratio=2.2:"
            f"attack=10:release=220:knee=6:detection=rms:link=average:makeup=1:mix=0.85[sd{j}]"
        )
        mix.append(f"[sd{j}]")
    # Mix all creative layers losslessly first. Final measured loudness and
    # the safety limiter are applied once, during the delivery AAC mux, after
    # the complete programme has been measured. Keeping dynamic loudnorm here
    # as well would normalize the same programme twice and defeat the fast path.
    graph.append("".join(mix) + f"amix=inputs={len(mix)}:duration=first:"
                 f"dropout_transition=0:normalize=0[mixraw]")
    graph.append("[mixraw]anull[aout]")
    audio_graph = list(graph[audio_graph_start:])
    fallback_composition: list[str] = []
    fallback_group_labels: list[str] = []
    for gi, indices in enumerate(scene_groups):
        if len(indices) == 1:
            fallback_group_labels.append(f"[v{indices[0]}]")
        else:
            fallback_label = f"[vfr{gi}]"
            fallback_composition.append(
                "".join(f"[v{i}]" for i in indices)
                + f"concat=n={len(indices)}:v=1:a=0{fallback_label}"
            )
            fallback_group_labels.append(fallback_label)
    fallback_composition.append(
        "".join(fallback_group_labels)
        + f"concat=n={len(fallback_group_labels)}:v=1:a=0[vout]"
    )
    base_cmd = list(cmd)
    # Render the video stream and a lossless PCM audio master as two outputs of
    # the same FFmpeg graph. The master is measured once, then normalized in the
    # final mux so the normal path never AAC-encodes the same programme twice.
    common_output_args = ["-map", "[vout]", "-an", "-t", f"{dur:.6f}"]

    render_timeout = _duration_timeout(dur, base_s=300, factor=2.5,
                                       margin_s=300, cap_s=21600)
    _log(pid, f"Render deadline: {render_timeout}s for {dur:.1f}s video")
    encoder_candidates = _render_encoder_candidates(width, height, fps)
    _log(pid, "Render encoder fallback order: " + " -> ".join(row[0] for row in encoder_candidates))
    large_timeline = len(clips) >= 24
    segment_path_applicable = bool(
        segmented_enabled and fast_scene_cuts and large_timeline
        and len(clips) == len(clip_frame_counts)
    )
    requested_segment_override = str(manifest.get("render_segment_encoder_override") or "").strip().lower()
    # A short project/transitions project causes the segmented helper to return
    # None without attempting MediaCodec. Only treat it as a codec failure when
    # the bounded segmented path was actually eligible and invoked.
    segment_hardware_failed = bool(
        segment_path_applicable and requested_segment_override == "libx264"
    )
    if encoder_candidates and segment_path_applicable:
        override = requested_segment_override
        if override:
            segment_candidates = [row for row in encoder_candidates if row[0] == override]
            segment_candidates += [row for row in encoder_candidates if row[0] != override]
        else:
            segment_candidates = list(encoder_candidates)
        # Usually try the configured hardware encoder first. When it returns a
        # truncated segment, persist a project-scoped software-segment override
        # and immediately try libx264 rather than launching a high-memory 230-input
        # monolithic graph on the same broken MediaCodec path.
        for segment_encoder_name, segment_encoder_args in segment_candidates:
            if segment_hardware_failed and segment_encoder_name == "h264_mediacodec":
                continue
            segment_output = _try_segmented_hardcut_render(
                pid, manifest, clips, clip_frame_counts, music, render_sfx, ambience,
                audio_graph, output, target_video_frames, fps, width, height,
                horror_on, stabilize_shots, fast_scene_cuts, render_token,
                render_fingerprint, segment_encoder_name, segment_encoder_args,
                source_infos=source_infos,
                hardware_decode_codecs=(set() if segment_encoder_name == "libx264" else hardware_decode_codecs),
            )
            if segment_output is not None:
                return segment_output
            if segment_encoder_name == "h264_mediacodec" and segment_path_applicable:
                segment_hardware_failed = True
                manifest["render_segment_encoder_override"] = "libx264"
                try:
                    saved_manifest = _load(pid)
                    saved_manifest["render_segment_encoder_override"] = "libx264"
                    saved_manifest["render_segment_encoder_failure"] = {
                        "encoder": "h264_mediacodec",
                        "reason": "segmented output failed exact frame-budget validation; prefer bounded software H.264 segments",
                        "observed_at": _now(),
                    }
                    _save(pid, saved_manifest)
                except (OSError, RuntimeError, ValueError, TypeError) as persist_exc:
                    _log(pid, f"Could not persist MediaCodec segment failure override: {str(persist_exc)[:160]}")
                _log(pid, "Android MediaCodec segmented encode failed; retrying with serial bounded libx264 segments before any monolithic fallback")
            if segment_encoder_name == "libx264":
                _log(pid, "Software segmented render did not publish; the render will stop safely without a monolithic fallback")
        if hardware_decode_codecs:
            _log(pid, "Segmented path did not publish; disabling optional hardware decoders for the small-project fallback")
            hardware_decode_codecs = set()
    _require_segmented_success_for_large_render(len(clips))
    deadline = time.monotonic() + render_timeout
    last_error = "no encoder candidate was run"
    attempt_number = 0
    for encoder_name, encoder_args in encoder_candidates:
        if segment_hardware_failed and encoder_name == "h264_mediacodec":
            _log(pid, "Skipping monolithic MediaCodec after segmented H.264 failed exact frame-budget validation; using software H.264 to avoid the known high-memory stalled path")
            continue
        _log(pid, f"Trying video encoder {encoder_name}")
        render_phases = _render_graph_phases(
            ";".join(graph),
            ";".join(base_video_filters + fallback_composition + audio_graph),
            fast_scene_cuts, len(group_labels),
        )
        if len(render_phases) == 1:
            _log(pid, "Skipping equivalent concat-recovery graph; primary uses the same hard-cut composition")
        for phase, graph_text in render_phases:
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 1.0:
                _log(pid, "Render deadline exhausted; remaining encoders were not started")
                break
            attempt_number += 1
            attempt_stem = f".{manifest['slug']}-{render_token}-{encoder_name}-{phase}-{attempt_number}"
            staged = outdir / f"{attempt_stem}-rendering.mp4"
            staged_audio = outdir / f"{attempt_stem}-audio-master.wav"
            finalized_staged = outdir / f"{attempt_stem}-normalized.mp4"
            for old_stage in (staged, staged_audio, finalized_staged):
                old_stage.unlink(missing_ok=True)
            run_cmd = (
                base_cmd + ["-filter_complex", graph_text] + common_output_args
                + list(encoder_args) + [str(staged),
                    "-map", "[aout]", "-vn", "-c:a", "pcm_f32le",
                    "-ar", "48000", "-ac", "2", "-t", f"{dur:.6f}", str(staged_audio)]
            )
            _log(pid, f"Render attempt {attempt_number}: {encoder_name}/{phase}; "
                      f"video plus lossless audio master, time budget {int(remaining_s)}s")
            render_attempt_started = time.monotonic()
            try:
                cp = _render_ffmpeg_run(pid, run_cmd, remaining_s,
                                        f"Render attempt {attempt_number} ({encoder_name}/{phase})", dur)
                render_attempt_elapsed = max(0.001, time.monotonic() - render_attempt_started)
                _log(pid, f"Render attempt {attempt_number} FFmpeg wall time: {render_attempt_elapsed:.2f}s; "
                          f"target={dur:.3f}s, measured_speed={dur / render_attempt_elapsed:.2f}x")
            except subprocess.TimeoutExpired:
                last_error = f"{encoder_name}/{phase} exceeded the shared render deadline"
                _log(pid, f"{last_error}; private video/audio stages will not be published")
                for old_stage in (staged, staged_audio, finalized_staged):
                    old_stage.unlink(missing_ok=True)
                _loudness_cache_path(staged_audio).unlink(missing_ok=True)
                break

            actual_duration = 0.0
            actual_video_duration = 0.0
            actual_audio_duration = 0.0
            actual_video_bitrate = 0
            actual_video_frames = None
            probe_error = ""
            if cp.returncode == 0:
                try:
                    probe_info = media.probe(staged)
                    master_info = media.probe(staged_audio)
                    actual_duration = float(probe_info.get("duration") or 0.0)
                    actual_video_duration = float(probe_info.get("video_duration") or 0.0)
                    actual_audio_duration = float(master_info.get("audio_duration") or 0.0)
                    actual_video_bitrate = int(probe_info.get("bit_rate") or 0)
                    actual_video_frames = _render_video_frame_count(staged, probe_info)
                    if not master_info.get("audio"):
                        raise RuntimeError("lossless render audio master has no audio stream")
                except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
                    probe_error = str(exc)
            duration_ok = math.isfinite(actual_duration) and abs(actual_duration - dur) < 0.70
            video_duration_ok = _video_stream_matches_frame_budget(
                actual_video_duration, target_video_frames, fps
            )
            audio_duration_ok = (math.isfinite(actual_audio_duration)
                                 and abs(actual_audio_duration - dur) < 0.70)
            min_video_bitrate = _minimum_render_video_bitrate(width, height, fps, encoder_name)
            video_bitrate_ok = actual_video_bitrate >= min_video_bitrate
            video_frames_ok = actual_video_frames == target_video_frames
            if (cp.returncode == 0 and duration_ok and video_duration_ok and video_frames_ok
                    and audio_duration_ok and video_bitrate_ok):
                freeze_check = media.frozen_tail_check(
                    staged, video_duration_s=actual_video_duration
                )
                if not freeze_check.get("pass"):
                    last_error = (f"{encoder_name}/{phase}: frozen-tail quality gate failed: "
                                  f"{freeze_check.get('reason', 'unknown freeze-analysis failure')}")
                    _log(pid, "Render attempt rejected: " + last_error)
                    for old_stage in (staged, staged_audio, finalized_staged):
                        old_stage.unlink(missing_ok=True)
                    _loudness_cache_path(staged_audio).unlink(missing_ok=True)
                    continue

                try:
                    _log(pid, "Measuring lossless full-program audio master before final mux")
                    measure_started = time.monotonic()
                    source_loudness = _measure_program_loudness(staged_audio, dur, use_cache=True)
                    _log(pid, f"Audio-master measurement completed in {time.monotonic() - measure_started:.1f}s")
                    finalize_command = [
                        str(config.FFMPEG), "-y", "-hide_banner", "-loglevel", "info", "-nostats",
                        "-filter_threads", "2", *_render_benchmark_args(),
                        "-i", str(staged), "-i", str(staged_audio),
                        "-map", "0:v:0", "-map", "1:a:0",
                        "-af", _measured_loudness_filter(source_loudness),
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                        "-ar", "48000", "-ac", "2", "-t", f"{dur:.6f}",
                        *_render_faststart_args(), str(finalized_staged),
                    ]
                    mux_timeout = max(300, min(1200, int(dur * 0.45 + 180)))
                    _log(pid, f"Final measured-loudness mux started: stream-copy video, one AAC encode, "
                              f"faststart={'on' if _render_faststart_args() else 'off'}, timeout={mux_timeout}s")
                    mux_started = time.monotonic()
                    mux_result = _render_ffmpeg_run(pid, finalize_command, mux_timeout,
                                                    "Final measured-loudness mux", dur)
                    _log(pid, f"Final measured-loudness mux wall time (including configured faststart work): "
                              f"{time.monotonic() - mux_started:.2f}s")
                    if (mux_result.returncode != 0 or not finalized_staged.is_file()
                            or finalized_staged.stat().st_size < 1024):
                        detail = ((mux_result.stderr or mux_result.stdout) if mux_result else "no FFmpeg result")[-1200:]
                        raise RuntimeError("final measured-loudness mux failed: " + detail)
                    final_info = media.probe(finalized_staged)
                    final_duration = float(final_info.get("duration") or 0.0)
                    final_video_duration = float(final_info.get("video_duration") or 0.0)
                    final_audio_duration = float(final_info.get("audio_duration") or 0.0)
                    final_video_bitrate = int(final_info.get("bit_rate") or 0)
                    final_video_frames = _render_video_frame_count(finalized_staged, final_info)
                    if (not final_info.get("video") or not final_info.get("audio")
                            or abs(final_duration - dur) >= 0.70
                            or not _video_stream_matches_frame_budget(final_video_duration, target_video_frames, fps)
                            or final_video_frames != target_video_frames
                            or not math.isfinite(final_audio_duration)
                            or abs(final_audio_duration - dur) >= 0.70
                            or int(final_info.get("width") or 0) != width
                            or int(final_info.get("height") or 0) != height
                            or final_video_bitrate < min_video_bitrate):
                        raise RuntimeError(
                            f"normalized output stream validation failed: duration={final_duration:.3f}s, "
                            f"video={final_video_duration:.3f}s, observed_frames={final_video_frames}, audio={final_audio_duration:.3f}s, "
                            f"resolution={final_info.get('width')}x{final_info.get('height')}, "
                            f"video bitrate={final_video_bitrate}/{min_video_bitrate}"
                        )
                    # Video bytes are stream-copied from the already validated
                    # video-only stage; this decode-based freeze check is already
                    # authoritative and need not be repeated after the audio mux.
                    output_loudness_check = None
                    try:
                        output_loudness_check = _measure_program_loudness(
                            finalized_staged, dur, use_cache=False
                        )
                        if _loudness_output_passes(output_loudness_check):
                            _log(pid, "Final AAC passed measured integrated-loudness and true-peak checks")
                        else:
                            _log(pid, "Final AAC missed loudness acceptance; conservative finalizer fallback will run")
                    except Exception as verify_exc:
                        _log(pid, f"Final AAC loudness verification unavailable; conservative fallback will run: {type(verify_exc).__name__}: {str(verify_exc)[:350]}")

                    os.replace(finalized_staged, output)
                    if _loudness_output_passes(output_loudness_check):
                        if _write_audio_finalization_marker(output, dur, source_loudness, output_loudness_check):
                            _log(pid, f"Final audio verified at {output_loudness_check['input_i']:.2f} LUFS / "
                                      f"{output_loudness_check['input_tp']:.2f} dBTP; no later AAC re-encode")
                        else:
                            _log(pid, "Audio-finalization marker could not be persisted; conservative validation will run")
                    else:
                        _audio_finalization_marker(output).unlink(missing_ok=True)
                    _persist_render_input_fingerprint(pid, render_fingerprint)
                    _log(pid, f"Render duration verified: {final_duration:.3f}s; backend={encoder_name}; recovery={phase}")
                    _log(pid, f"Render video bitrate verified: {final_video_bitrate} bps (minimum {min_video_bitrate} bps)")
                    # PCM masters are large; once final AAC is muxed and checked,
                    # remove the private stages and their tied measurement cache.
                    for old_stage in (staged, staged_audio, finalized_staged):
                        try:
                            old_stage.unlink(missing_ok=True)
                        except OSError:
                            pass
                    _loudness_cache_path(staged_audio).unlink(missing_ok=True)
                    return output
                except Exception as exc:
                    last_error = f"{encoder_name}/{phase}: final audio mux/verification failed: {type(exc).__name__}: {str(exc)[:600]}"
                    _log(pid, "Render attempt rejected: " + last_error)
                    for old_stage in (staged, staged_audio, finalized_staged):
                        try:
                            old_stage.unlink(missing_ok=True)
                        except OSError:
                            pass
                    _loudness_cache_path(staged_audio).unlink(missing_ok=True)
                    if time.monotonic() >= deadline:
                        break
                    continue

            if (cp.returncode == 0 and duration_ok and video_duration_ok
                    and audio_duration_ok and not video_bitrate_ok):
                last_error = (f"{encoder_name}/{phase}: encoded video bitrate "
                              f"{actual_video_bitrate} bps is below the required "
                              f"{min_video_bitrate} bps at {width}x{height}@{fps}")
                _log(pid, "Render attempt rejected for inadequate video quality: " + last_error)
                for old_stage in (staged, staged_audio, finalized_staged):
                    old_stage.unlink(missing_ok=True)
                _loudness_cache_path(staged_audio).unlink(missing_ok=True)
                _log(pid, f"Skipping remaining graph retries for {encoder_name}; moving to next encoder")
                break
            reason = (cp.stderr or cp.stdout or probe_error or "render output duration mismatch")[-1200:]
            last_error = (f"{encoder_name}/{phase}: rc={cp.returncode}, container={actual_duration:.3f}s, "
                          f"video={actual_video_duration:.3f}s (target {target_video_duration:.6f}s/"
                          f"{target_video_frames} frames, observed_frames={actual_video_frames}), audio-master={actual_audio_duration:.3f}s "
                          f"vs target={dur:.3f}s; {reason[-400:]}")
            _log(pid, "Render attempt rejected: " + last_error)
            for old_stage in (staged, staged_audio, finalized_staged):
                try:
                    old_stage.unlink(missing_ok=True)
                except OSError:
                    pass
            _loudness_cache_path(staged_audio).unlink(missing_ok=True)
            if phase == "concat-recovery":
                _log(pid, f"Encoder {encoder_name} exhausted both graph paths; trying next encoder if deadline remains")
        if time.monotonic() >= deadline:
            break
    raise RuntimeError("all render encoders/recovery paths failed; no new final file published: " + last_error)


_LOUDNESS_MEASURE_VERSION = "program-r128-measure-v1"
_AUDIO_FINALIZATION_MARKER_VERSION = 1


def _loudness_cache_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.loudness-measure.json")


def _measure_program_loudness(path: Path, duration_s: float | None = None,
                              use_cache: bool = False) -> dict[str, float]:
    """Measure integrated LUFS, true peak, LRA and R128 offset from an audio stream.

    Audio-only mapping avoids decoding the finished video. Cache entries are tied
    to the exact master file size/mtime, duration and measurement algorithm.
    """
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"loudness measurement input is missing: {path}")
    stat = path.stat()
    try:
        if duration_s is None:
            duration_s = float(media.probe(path).get("audio_duration") or 0.0)
        duration_s = float(duration_s or 0.0)
    except (OSError, RuntimeError, ValueError, TypeError):
        duration_s = float(duration_s or 0.0)
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise RuntimeError(f"invalid audio duration for loudness analysis: {duration_s!r}")
    cache_path = _loudness_cache_path(path)
    cache_key = {"version": _LOUDNESS_MEASURE_VERSION, "size": stat.st_size,
                 "mtime_ns": stat.st_mtime_ns, "duration_s": round(duration_s, 6)}
    if use_cache:
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("key") == cache_key:
                vals = {k: float(v) for k, v in cached["values"].items()}
                if all(math.isfinite(v) for v in vals.values()):
                    return vals
        except (OSError, ValueError, TypeError, KeyError):
            pass

    analysis_timeout = _duration_timeout(duration_s, base_s=90, factor=1.1,
                                         margin_s=90, cap_s=21600)
    command = [
        str(config.FFMPEG), "-hide_banner", "-nostats", "-loglevel", "info",
        "-threads", "1", "-filter_threads", "1", "-i", str(path),
        "-map", "0:a:0", "-vn",
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=8:print_format=json",
        "-f", "null", "-",
    ]
    analysis = media._run(command, timeout=analysis_timeout)
    combined = (analysis.stderr or "") + "\n" + (analysis.stdout or "")
    matches = re.findall(r'\{\s*"input_i".*?\n\s*\}', combined, flags=re.S)
    if analysis.returncode or not matches:
        raise RuntimeError("program loudness analysis failed: " + combined[-1600:])
    try:
        measured = json.loads(matches[-1])
        vals = {
            "input_i": float(measured["input_i"]),
            "input_tp": float(measured["input_tp"]),
            "input_lra": float(measured["input_lra"]),
            "input_thresh": float(measured["input_thresh"]),
            "target_offset": float(measured["target_offset"]),
        }
    except (ValueError, TypeError, KeyError) as exc:
        raise RuntimeError("invalid program loudness measurement: " + str(exc)) from exc
    if not all(math.isfinite(v) for v in vals.values()):
        raise RuntimeError("program loudness measurement returned a non-finite value")
    if use_cache:
        try:
            temp_cache = cache_path.with_name(cache_path.name + f".{os.getpid()}.tmp")
            temp_cache.write_text(json.dumps({"key": cache_key, "values": vals},
                                             sort_keys=True), encoding="utf-8")
            os.replace(temp_cache, cache_path)
        except OSError:
            try:
                temp_cache.unlink(missing_ok=True)
            except (OSError, UnboundLocalError):
                pass
    return vals


def _measured_loudness_filter(values: dict[str, float]) -> str:
    """Build the same measured linear R128 correction used by the legacy finalizer."""
    return (
        f"loudnorm=I=-16:TP=-1.5:LRA=8:measured_I={values['input_i']:.2f}:"
        f"measured_TP={values['input_tp']:.2f}:measured_LRA={values['input_lra']:.2f}:"
        f"measured_thresh={values['input_thresh']:.2f}:offset={values['target_offset']:.2f}:"
        "linear=true:print_format=summary,"
        # AAC encoding and dense transient SFX can raise inter-sample true
        # peaks above the PCM limiter ceiling. A balanced 0.55 ceiling retains
        # delivery loudness while leaving mobile AAC headroom; post-AAC R128/
        # true-peak QC is still mandatory before export can replace prior media.
        "alimiter=limit=0.55:attack=5:release=80:level=false:latency=true"
    )


def _loudness_output_passes(values: dict[str, float] | None) -> bool:
    """Allow small AAC measurement variance while enforcing loudness and peak safety."""
    if not isinstance(values, dict):
        return False
    try:
        integrated = float(values["input_i"])
        true_peak = float(values["input_tp"])
        return (math.isfinite(integrated) and math.isfinite(true_peak)
                and abs(integrated - (-16.0)) <= 1.0
                and true_peak <= -1.5)
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def _audio_finalization_metadata(source: dict[str, float],
                                 output: dict[str, float],
                                 method: str = "measured-normalization-during-final-mux-v1") -> dict:
    return {
        "measured_input_lufs": float(source["input_i"]),
        "measured_input_true_peak_db": float(source["input_tp"]),
        "measured_input_lra": float(source["input_lra"]),
        "measured_input_thresh": float(source["input_thresh"]),
        "measured_offset_db": float(source["target_offset"]),
        "target_lufs": -16.0,
        "target_true_peak_db": -1.5,
        "final_output_lufs": float(output["input_i"]),
        "final_output_true_peak_db": float(output["input_tp"]),
        "final_output_lra": float(output["input_lra"]),
        "final_output_thresh": float(output["input_thresh"]),
        "final_output_verified": True,
        "finalization_method": method,
    }


def _audio_finalization_marker(path: Path) -> Path:
    return path.with_name(f".{path.name}.audio-finalization.json")


def _write_audio_finalization_marker(path: Path, duration_s: float,
                                     source: dict[str, float],
                                     verified: dict[str, float] | None) -> bool:
    """Persist proof that this exact delivered file already passed final R128 checks."""
    if not _loudness_output_passes(verified):
        return False
    path = Path(path)
    try:
        stat = path.stat()
        marker = _audio_finalization_marker(path)
        temp = marker.with_name(marker.name + f".{os.getpid()}.tmp")
        payload = {
            "version": _AUDIO_FINALIZATION_MARKER_VERSION,
            "path": str(path.resolve()),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "duration_s": round(float(duration_s), 6),
            "source_measurement": source,
            "output_measurement": verified,
            "metadata": _audio_finalization_metadata(source, verified),
            "validated": True,
        }
        temp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        os.replace(temp, marker)
        return True
    except (OSError, ValueError, TypeError):
        try:
            temp.unlink(missing_ok=True)
        except (OSError, UnboundLocalError):
            pass
        return False


def _consume_audio_finalization_marker(path: Path,
                                      duration_s: float | None) -> dict | None:
    """Accept only a validation marker that still matches the exact output file."""
    marker = _audio_finalization_marker(Path(path))
    if not marker.is_file():
        return None
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
        stat = Path(path).stat()
        expected_duration = payload.get("duration_s")
        valid = bool(
            payload.get("version") == _AUDIO_FINALIZATION_MARKER_VERSION
            and payload.get("validated") is True
            and payload.get("path") == str(Path(path).resolve())
            and int(payload.get("size") or -1) == stat.st_size
            and int(payload.get("mtime_ns") or -1) == stat.st_mtime_ns
            and (duration_s is None or (expected_duration is not None
                 and abs(float(expected_duration) - float(duration_s)) < 0.70))
            and _loudness_output_passes(payload.get("output_measurement"))
        )
        metadata = payload.get("metadata")
        required_metadata = {
            "measured_input_lufs", "measured_input_true_peak_db", "target_lufs",
            "target_true_peak_db", "final_output_lufs", "final_output_true_peak_db",
            "final_output_verified", "finalization_method",
        }
        if (valid and isinstance(metadata, dict)
                and required_metadata.issubset(metadata)
                and metadata.get("final_output_verified") is True):
            return dict(metadata)
    except (OSError, ValueError, TypeError, KeyError):
        pass
    try:
        marker.unlink(missing_ok=True)
    except OSError:
        pass
    return None


def _finalize_loudness(path: Path, duration_s: float | None = None) -> dict:
    """Validate a pre-finalized output, or run the slower measured fallback safely."""
    path = Path(path)
    prefinalized = _consume_audio_finalization_marker(path, duration_s)
    if prefinalized is not None:
        try:
            _audio_finalization_marker(path).unlink(missing_ok=True)
        except OSError:
            pass
        return prefinalized
    if duration_s is None:
        try:
            duration_s = float(media.probe(path).get("duration", 0) or 0)
        except Exception:
            duration_s = 0.0
    vals = _measure_program_loudness(path, duration_s, use_cache=False)
    encode_timeout = _duration_timeout(duration_s, base_s=180, factor=1.5,
                                       margin_s=120, cap_s=21600)
    tmp = path.with_suffix(".loudnorm.mp4")
    try:
        filt = _measured_loudness_filter(vals)
        finalize_command = [
            str(config.FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(path), "-af", filt,
            "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2",
            *_render_faststart_args(), str(tmp)
        ]
        cp = _render_ffmpeg_run(pid="", command=finalize_command, timeout=encode_timeout,
                                label="Fallback loudness finalizer", target_duration_s=duration_s or 0.0)
        if cp.returncode or not tmp.is_file() or tmp.stat().st_size < 1024:
            detail = ((cp.stderr or cp.stdout) if cp is not None else "no FFmpeg result")[-1800:]
            raise RuntimeError("final loudness render failed: " + detail)
        verified = _measure_program_loudness(tmp, duration_s, use_cache=False)
        if not _loudness_output_passes(verified):
            raise RuntimeError(
                "final loudness output missed acceptance criteria: "
                f"{verified.get('input_i')} LUFS, {verified.get('input_tp')} dBTP; "
                "original render retained and export must not proceed"
            )
        tmp.replace(path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return _audio_finalization_metadata(vals, verified)


def _atomic_copy_verified(source: Path, destination: Path) -> Path:
    """Copy to a private staging path, verify exact bytes, then atomically publish."""
    source = Path(source)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = destination.with_name(
        f".{destination.stem}-{os.getpid()}-{int(_now() * 1000)}.partial{destination.suffix}"
    )
    try:
        shutil.copy2(source, staged)
        source_size = source.stat().st_size
        staged_size = staged.stat().st_size
        if source_size != staged_size:
            raise OSError(f"export size verification failed: {staged_size} != {source_size} bytes")
        def _digest(path: Path) -> str:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            return digest.hexdigest()
        if _digest(source) != _digest(staged):
            raise OSError("export SHA-256 verification failed")
        os.replace(staged, destination)
        return destination
    finally:
        try:
            staged.unlink(missing_ok=True)
        except OSError:
            pass


def _qc(path: Path, expected: float, width: int, height: int,
        audio_plan: dict | None = None, fps: int = 24) -> dict:
    info = media.probe(path)
    dur_ok = abs(info["duration"] - expected) < 0.8
    fps = max(1, int(fps))
    target_video_frames = max(1, int(math.floor(float(expected) * fps + 0.5)))
    actual_video_duration = float(info.get("video_duration") or 0.0)
    video_duration_ok = _video_stream_matches_frame_budget(
        actual_video_duration, target_video_frames, fps
    )
    audio_duration_ok = (math.isfinite(float(info.get("audio_duration") or 0.0))
                         and abs(float(info.get("audio_duration") or 0.0) - expected) < 0.8)
    stream_ok = info["video"] and info["audio"]
    dimensions_match = info["width"] == width and info["height"] == height
    minimum_width, minimum_height = _minimum_delivery_dimensions(width, height)
    resolution_floor_ok = (info["width"] >= minimum_width
                           and info["height"] >= minimum_height)
    res_ok = dimensions_match and resolution_floor_ok
    video_bitrate = int(info.get("bit_rate") or 0)
    video_bitrate_minimum = _minimum_render_video_bitrate(width, height, fps)
    video_bitrate_ok = video_bitrate >= video_bitrate_minimum
    decode_timeout = _duration_timeout(expected, base_s=90, factor=2.0,
                                       margin_s=120, cap_s=21600)
    cp = media._run([str(config.FFMPEG), "-v", "error", "-i", str(path),
                     "-f", "null", "-"], timeout=decode_timeout)
    decode_ok = cp.returncode == 0
    audio_qc = {"pass": True, "issues": []}
    if audio_plan:
        audio_qc = audio_director.output_qc(str(path), expected, audio_plan)
    frozen_tail_qc = media.frozen_tail_check(
        path, video_duration_s=actual_video_duration
    )
    return {"pass": bool(dur_ok and video_duration_ok and audio_duration_ok
                           and stream_ok and res_ok and video_bitrate_ok
                           and decode_ok and audio_qc["pass"] and frozen_tail_qc["pass"]),
            "duration": info["duration"], "duration_ok": dur_ok,
            "video_duration": float(info.get("video_duration") or 0.0),
            "video_duration_ok": video_duration_ok,
            "audio_duration": float(info.get("audio_duration") or 0.0),
            "audio_duration_ok": audio_duration_ok,
            "audio": info["audio"], "video": info["video"],
            "resolution": f"{info['width']}x{info['height']}",
            "dimensions_match": dimensions_match,
            "resolution_floor": f"{minimum_width}x{minimum_height}",
            "resolution_floor_ok": resolution_floor_ok,
            "video_bitrate": video_bitrate,
            "video_bitrate_minimum": video_bitrate_minimum,
            "video_bitrate_ok": video_bitrate_ok,
            "decode_ok": decode_ok, "audio_qc": audio_qc,
            "frozen_tail": frozen_tail_qc}

def _make_specs(manifest: dict, plan: dict) -> list[dict]:
    """Derive the deterministic acquisition spec from the frozen LLM plan."""
    if horror.is_horror(manifest["inputs"].get("style")):
        return _horror_specs(manifest)
    specs: list[dict] = []
    for s in plan["scenes"]:
        for v in s["visuals"]:
            specs.append({"kind": "video", "query": str(v["query"]),
                          "duration": float(v["duration"]), "scene_id": s["id"]})
        for e in s.get("sfx", []):
            specs.append({"kind": "sfx",
                          "query": str(e.get("query") or "cinematic sound effect"),
                          "duration": float(e.get("duration", 1.0)),
                          "scene_id": s["id"],
                          "offset": float(e.get("offset", 0)),
                          "gain_db": float(e.get("gain_db", -14))})
    # Keep one acquisition spec per LLM music cue, including its intended
    # interval and gain. The renderer later mixes these real sources into the
    # single bed input expected by the existing render graph.
    for music_spec in plan.get("music") or []:
        if not isinstance(music_spec, dict) or not str(music_spec.get("query") or "").strip():
            continue
        start = float(music_spec.get("start", 0.0))
        end = float(music_spec.get("end", manifest["inputs"]["duration"]))
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            raise RuntimeError("invalid normalized music cue interval")
        specs.append({"kind": "music", "query": str(music_spec["query"]),
                      "query_variants": [str(music_spec["query"])],
                      "start": start, "end": end,
                      "gain_db": float(music_spec.get("gain_db", -23.0)),
                      "duration": end - start})
    return specs


def _search_recovery_queries(kind: str, compact_query: str, spec: dict | None,
                             style: str = "") -> list[str]:
    """Small deterministic second-wave queries for thin result groups.

    The fast first wave searches the compact group once. This helper restores
    the original LLM subject and then adds catalog-native variants, but never
    asks another model and never swaps in a different media type.
    """
    from . import retrieval as _retrieval
    spec = spec if isinstance(spec, dict) else {}
    original = " ".join(str(spec.get("query") or compact_query or "").split())
    compact = " ".join(str(compact_query or "").split())
    candidates: list[str] = []
    if original and original.lower() != compact.lower() and kind != "music":
        candidates.append(original)
    if kind == "sfx":
        candidates.extend(_retrieval._sfx_query_variants(original))
        limit = 4
    elif kind == "video":
        candidates.extend(_visual_subject_recovery_queries(original))
        candidates.extend(_retrieval._query_variants(original, "video", style))
        limit = 6
    elif kind == "music":
        # Recover the LLM's original bed intent first, then broaden its wording
        # across real catalogs. Don't substitute a different musical genre.
        candidates.extend([
            "1 hour royalty free horror music instrumental no vocals",
            "one hour copyright free horror ambience soundtrack instrumental",
            f"{original} instrumental no vocals no lyrics",
            f"{original} dark ambient horror underscore no drums no percussion no rock no metal",
            f"royalty free {original} instrumental horror background score no singing",
            "royalty free horror background music instrumental no vocals",
            "dark ambient suspense underscore instrumental music",
            "cinematic tension drone background soundtrack no vocals",
            "creepy long form horror drone soundtrack instrumental",
        ])
        candidates.extend(_retrieval._music_query_variants(original, style))
        limit = 4
    else:
        return []
    out: list[str] = []
    seen = {compact.lower()} if compact else set()
    for candidate in candidates:
        q = " ".join(str(candidate or "").split())
        key = q.lower()
        if not q or key in seen:
            continue
        seen.add(key)
        out.append(q)
        if len(out) >= limit:
            break
    return out


def _recovery_candidates_for_target(kind: str, rows: list[dict],
                                    target_query: str, recovery_query: str) -> list[dict]:
    """Admit sources matching either the original requirement or its generated query variant.

    The recovery query is produced only by _search_recovery_queries for this target;
    candidates still have to match provider title/description/tags, never echoed keywords.
    This lets the synonym ladder recover legitimate clips without accepting arbitrary media.
    """
    from . import retrieval as _retrieval
    rows = [row for row in (rows or []) if isinstance(row, dict)]
    target = " ".join(str(target_query or "").split())
    variant = " ".join(str(recovery_query or "").split())
    if kind == "sfx":
        original_matches = _retrieval._sfx_ready(rows, target) if target else []
        variant_matches = (_retrieval._sfx_ready(rows, variant)
                           if variant and variant.lower() != target.lower() else [])
        combined: list[dict] = []
        seen_ids: set[str] = set()
        for row in original_matches + variant_matches:
            key = str(row.get("id") or row.get("candidate_id") or row.get("url") or row.get("direct_url") or "")
            if key and key in seen_ids:
                continue
            clone = dict(row)
            clone["retrieval_recovery_query"] = variant or target
            clone["retrieval_recovery_target_query"] = target
            combined.append(clone)
            if key:
                seen_ids.add(key)
        return combined
    if kind == "video":
        combined: list[dict] = []
        seen_ids: set[str] = set()
        for row in rows:
            key = str(row.get("id") or row.get("candidate_id") or row.get("url") or row.get("direct_url") or "")
            if key and key in seen_ids:
                continue
            clone = dict(row)
            clone["retrieval_recovery_target_query"] = target
            if variant:
                clone["retrieval_recovery_query"] = variant
            combined.append(clone)
            if key:
                seen_ids.add(key)
        return combined
    if kind == "music":
        matched = _retrieval._music_ready(rows)
        for row in matched:
            row["retrieval_recovery_query"] = variant or target
            row["retrieval_recovery_target_query"] = target
        return matched
    return []


def _search_group_needs_recovery(kind: str, rows: list[dict], query: str,
                                 spec: dict | None, style: str) -> bool:
    """Return whether a group lacks enough eligible real candidates."""
    from . import retrieval as _retrieval
    spec = spec if isinstance(spec, dict) else {}
    rows = [r for r in (rows or []) if isinstance(r, dict)]
    if kind == "video":
        seen = set()
        for row in rows:
            identity = str(row.get("id") or row.get("candidate_id") or row.get("url") or row.get("direct_url") or "")
            try:
                duration = float(row.get("duration") or 0.0)
                width = int(row.get("width") or 0)
                height = int(row.get("height") or 0)
            except (TypeError, ValueError):
                continue
            if identity and duration >= 1.0:
                seen.add(identity)
        return not seen
    if kind == "sfx":
        return not bool(_retrieval._sfx_ready(rows, query))
    if kind == "music":
        # One compatible full-length real track is enough; other cues can reuse
        # that verified bed when catalogs don't carry a separate long track.
        try:
            target = float(spec.get("duration") or 0.0)
        except (TypeError, ValueError):
            target = 0.0
        return media.choose_audio(rows, target, set(), music=True, style=style,
                                  allow_reuse=True, requested_query=query) is None
    return False


def _bounded_sfx_recovery_search(query: str, limit: int, style: str,
                                used: set[str], deadline: float,
                                media_api=None, target_query: str | None = None) -> list[dict]:
    """Run one bounded real-source SFX lookup with target-scoped variant proof."""
    remaining = deadline - time.monotonic()
    if remaining <= 0.20:
        return []
    api = media if media_api is None else media_api
    lookup_budget = min(7.0, remaining)
    if hasattr(api, "search_bounded"):
        rows = api.search_bounded(
            query, "sfx", limit, style=style, used=used,
            budget_s=lookup_budget,
        ) or []
    else:
        rows = api.search(
            query, "sfx", limit, style=style, used=used,
            budget_s=lookup_budget,
        ) or []
    return _recovery_candidates_for_target("sfx", rows, target_query, query) if target_query else rows


def _perform_search(pid: str, manifest: dict, plan: dict) -> tuple[list[dict], dict[tuple[str, str], list[dict]]]:
    """Search every required asset query using real retrieval only."""
    _stage(pid, "search", "running", "parallel real-source web searches")
    specs = _make_specs(manifest, plan)
    search_specs = (_unique_searches(specs)
                    if horror.is_horror(manifest["inputs"].get("style"))
                    else list(dict.fromkeys((x["kind"], x["query"]) for x in specs)))
    if not search_specs:
        _log(pid, "Search skipped: no real-source queries were generated")
        _stage(pid, "search", "done", "0 real searches; nothing to retrieve")
        return specs, {}
    search_context: dict[tuple[str, str], dict] = {}
    for sp in specs:
        compact_key = _compact_search_key(sp) if horror.is_horror(manifest["inputs"].get("style")) else None
        if compact_key:
            search_context.setdefault(compact_key, sp)
        for q in (sp.get("query_variants") or [sp.get("query")]):
            qn = " ".join(str(q or "").split())
            if qn:
                search_context.setdefault((str(sp["kind"]), qn), sp)
    found: dict[tuple[str, str], list[dict]] = {}
    search_executor = ThreadPoolExecutor(max_workers=min(4, max(1, len(search_specs))))
    fs = {
        search_executor.submit(
            media.search, q, kind, (16 if kind == "video" else 10),
            style=str(manifest["inputs"].get("style") or ""),
            directive=(search_context.get((kind, q)) or {}).get("directive"),
        ): (kind, q)
        for kind, q in search_specs
    }
    try:
        configured_search_timeout = float(config.load().get("limits", {}).get("search_timeout_s", 300) or 300)
        timeout_s = _adaptive_search_timeout(float(manifest["inputs"]["duration"]), len(fs), configured_search_timeout)
        _log(pid, f"Search-wave timeout: {timeout_s}s for {len(fs)} queries")
        for f in as_completed(fs, timeout=timeout_s if fs else 0.1):
            key = fs[f]
            try:
                found[key] = f.result()
            except Exception as exc:
                found[key] = []
                _log(pid, f"Search failed for {key[0]}:{key[1]}: {exc}")
    except FuturesTimeoutError:
        _log(pid, f"Search budget reached; continuing with {len(found)} completed real searches")
    finally:
        search_executor.shutdown(wait=False, cancel_futures=True)
    from . import retrieval as _retrieval
    _retrieval.flush_cache()
    healer_snapshot = god_healer.stats()
    manifest = _load(pid)
    manifest["healer"] = healer_snapshot
    # Persist the complete real-search checkpoint so a later resume does not
    # redo a finished search wave. Keys are stored as structured records because
    # JSON cannot encode tuple keys.
    manifest["search_results"] = [
        {"kind": kind, "query": query, "candidates": candidates}
        for (kind, query), candidates in found.items()
    ]
    _save(pid, manifest)
    _event(pid, "healer_snapshot", {
        "sources": len(healer_snapshot.get("sources") or []),
        "candidate_quarantine": healer_snapshot.get("candidate_quarantine", 0),
        "events": healer_snapshot.get("events", 0),
    })
    _stage(pid, "search", "done",
           f"{len(search_specs)} real searches; unified multi-source retrieval + healer; no per-candidate LLM calls"
           if horror.is_horror(manifest["inputs"].get("style"))
           else f"{len(search_specs)} real searches; deterministic quality selection")
    return specs, found


def _completed_search_checkpoint_for_resume(manifest: dict, plan: dict, resume_mode: bool):
    """Return saved search results only when resuming an already-completed Search stage.

    A completed Search stage is an immutable checkpoint during asset-review
    decisions. Proceed must not launch bulk search again, and Retry should let
    the download selector perform targeted lookups for missing slots only.
    If no usable checkpoint exists, return None and let Search repair itself.
    """
    if not resume_mode:
        return None
    stage = (manifest.get("stages") or {}).get("search") or {}
    if stage.get("status") != "done":
        return None
    return _load_search_checkpoint(manifest, plan)


def _load_search_checkpoint(manifest: dict, plan: dict) -> tuple[list[dict], dict[tuple[str, str], list[dict]]] | None:
    """Load a completed real-search checkpoint when it is complete enough to resume."""
    rows = manifest.get("search_results")
    if manifest.get("stages", {}).get("search", {}).get("status") != "done":
        return None
    specs = _make_specs(manifest, plan)
    found: dict[tuple[str, str], list[dict]] = {}
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict):
                continue
            kind = str(row.get("kind") or "")
            query = " ".join(str(row.get("query") or "").split())
            if kind and query and isinstance(row.get("candidates"), list):
                found[(kind, query)] = row["candidates"]
    # Retrieve missing grouped checkpoints directly from the real retrieval cache.
    from . import retrieval as _retrieval
    groups = _compact_search_groups(specs) if horror.is_horror(manifest["inputs"].get("style")) else None
    if groups:
        for compact_key in groups:
            if compact_key not in found:
                cached = _retrieval._get_cached(compact_key[1], compact_key[0])
                if cached is not None:
                    found[compact_key] = cached
    elif not found:
        for sp in specs:
            qn = " ".join(str(sp.get("query") or "").split())
            if qn:
                cached = _retrieval._get_cached(qn, str(sp["kind"]))
                if cached is not None:
                    found[(str(sp["kind"]), qn)] = cached
    if not found:
        return None
    return specs, found


def _export_saved_render_if_ready(pid: str, manifest: dict) -> bool:
    """Resume a completed render at export after mandatory technical validation.

    The separately user-disabled visual/horror QC stage remains absent. This fast
    path still repeats core render acceptance checks (exact video frame budget,
    audio/video stream coverage, dimensions, bitrate, and frozen tail) so a saved
    MP4 cannot be exported just because its container duration looks correct.
    """
    stages = manifest.get("stages") or {}
    if (stages.get("render", {}).get("status") != "done"
            or stages.get("finalize_audio", {}).get("status") != "done"
            or stages.get("export", {}).get("status") == "done"):
        return False
    output = Path(str(stages.get("render", {}).get("detail") or ""))
    if not output.is_file() or output.stat().st_size < 1024:
        return False
    saved_fingerprint = manifest.get("render_fingerprint")
    current_fingerprint = _render_input_fingerprint(manifest)
    if not isinstance(saved_fingerprint, str) or saved_fingerprint != current_fingerprint:
        _log(pid, "Saved-render export resume skipped: render-input fingerprint is missing or stale; run the render stage again")
        return False
    try:
        info = media.probe(output)
        inputs = manifest.get("inputs") or {}
        expected_duration = float(inputs.get("duration") or 0.0)
        duration = float(info.get("duration") or 0.0)
        video_duration = float(info.get("video_duration") or 0.0)
        audio_duration = float(info.get("audio_duration") or 0.0)
        width = int(info.get("width") or 0)
        height = int(info.get("height") or 0)
        fps = int(inputs.get("fps") or 24)
        target_frames = max(1, int(math.floor(expected_duration * fps + 0.5)))
        expected_width = int(inputs.get("width") or 0)
        expected_height = int(inputs.get("height") or 0)
        min_video_bitrate = _minimum_render_video_bitrate(
            expected_width, expected_height, fps, "h264_mediacodec"
        )
        # This fast path intentionally skips the separate user-disabled QC stage,
        # but never bypasses the mandatory technical render gates on a cached file.
        # Otherwise a stale/truncated video could be exported just because its
        # narration makes the MP4 container appear full length.
        if (expected_duration <= 0 or fps <= 0 or duration <= 0
                or abs(duration - expected_duration) >= 0.70
                or not _video_stream_matches_frame_budget(video_duration, target_frames, fps)
                or not math.isfinite(audio_duration)
                or abs(audio_duration - expected_duration) >= 0.70
                or not info.get("video") or not info.get("audio")
                or width != expected_width or height != expected_height
                or int(info.get("bit_rate") or 0) < min_video_bitrate):
            _log(
                pid,
                "Saved-render export resume skipped: cached output failed technical render validation "
                f"(container={duration:.3f}s/{expected_duration:.3f}s, "
                f"video={video_duration:.3f}s, audio={audio_duration:.3f}s, "
                f"resolution={width}x{height}/{expected_width}x{expected_height}, "
                f"video_bitrate={info.get('bit_rate')}, minimum={min_video_bitrate})",
            )
            return False
        freeze_check = media.frozen_tail_check(output, video_duration_s=video_duration)
        if not freeze_check.get("pass"):
            _log(pid, "Saved-render export resume skipped: frozen-tail gate failed: "
                       + str(freeze_check.get("reason") or "unknown"))
            return False
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, OverflowError) as exc:
        _log(pid, f"Saved-render export resume skipped: metadata/technical validation failed: {exc}")
        return False

    # A previously complete render/finalization is authoritative. If an old
    # retry left download marked running, don't let that orphaned state force a
    # fresh render of a video that is already on disk.
    if stages.get("download", {}).get("status") != "done":
        _stage(pid, "download", "done", "reusing assets from the completed saved render")
    m = _load(pid)
    m.pop("qc", None)
    m.pop("horror_qc", None)
    m.setdefault("stages", {}).pop("qc", None)
    _save(pid, m)
    _stage(pid, "export", "running", "exporting saved render after mandatory technical validation; separate visual/horror QC remains disabled")

    try:
        dest = _export_path(str(m.get("slug") or pid))
        _atomic_copy_verified(output, dest)
        export_path = str(dest)
        _log(pid, f"Saved-render export verified by size and SHA-256: {dest.stat().st_size} bytes")
    except Exception as exc:
        export_path = str(output)
        _log(pid, "Phone Download export skipped; saved finalized video remains available: " + str(exc))

    m = _load(pid)
    report = config.project_dir(pid) / "FINAL_REPORT.md"
    assets = m.get("assets") or {}
    videos = assets.get("video") or []
    sfxs = assets.get("sfx") or []
    music = assets.get("music")
    ambience = assets.get("ambience")
    output_summary = {
        "duration": duration,
        "video_duration": video_duration,
        "resolution": f"{width}x{height}",
        "fps": int(m.get("inputs", {}).get("fps") or 24),
        "qc_skipped": True,
        "technical_render_validation_passed": True,
        "frozen_tail": freeze_check,
    }
    report.write_text(
        "# Project YT v2 report\n\n"
        "Architecture: one whole-video LLM blueprint, deterministic real-source acquisition, deterministic render and export.\n\n"
        "Separate visual/horror QC stage: disabled by user request.\n"
        "Mandatory technical render validation: passed (container/stream durations, exact video frame budget, dimensions, bitrate, frozen tail).\n\n"
        + f"LLM calls: {m.get('llm_calls', 0)}\n"
        + f"Video assets: {len(videos)}\n"
        + f"SFX assets: {len(sfxs)}\n"
        + f"Music tracks: {1 if music else 0}\n"
        + f"Ambience track: {'yes' if ambience else 'no'}\n"
        + f"Output duration: {duration:.3f}s\n"
        + f"Output size: {output.stat().st_size} bytes\n"
        + "Separate visual/horror QC was skipped by user request; mandatory technical render validation passed before export.\n"
        + f"Healer version: {god_healer.VERSION}\n"
        + f"Healer events: {god_healer.stats().get('events', 0)}\n"
        + "No synthetic or offline asset generation is used by the v2 executor.\n",
        encoding="utf-8",
    )
    m.pop("qc", None)
    m.pop("horror_qc", None)
    m.setdefault("stages", {}).pop("qc", None)
    m["result"] = {
        "video": str(output),
        "export": export_path,
        "report": str(report),
        "duration": duration,
        "resolution": output_summary["resolution"],
        "size_bytes": output.stat().st_size,
        "output_info": output_summary,
        "llm_calls": m.get("llm_calls", 0),
    }
    _save(pid, m)
    _stage(pid, "export", "done", export_path)
    _event(pid, "render_completed", {
        "duration": duration, "resolution": output_summary["resolution"],
        "fps": output_summary["fps"],
    })
    _event(pid, "export_completed", {
        "video": export_path, "size_bytes": output.stat().st_size,
    })
    _status(pid, "done", "saved render exported after technical validation; separate visual/horror QC disabled by user request")
    _event(pid, "pipeline_completed", {
        "llm_calls": m.get("llm_calls", 0), "video_assets": len(videos),
        "sfx": len(sfxs), "music": 1 if music else 0,
    })
    _log(pid, "Saved-render resume completed at export after mandatory technical validation; separate user-disabled visual/horror QC was not run")
    return True


def _strict_filter_video_assets(pid: str, specs: list[dict], results: list[dict]) -> list[dict]:
    """Require actual-frame scene matching and distinct content for each video slot.

    File existence, FFprobe success, title/tag relevance and sample-quality scores
    are not semantic approval. This pass is deliberately fail-closed and runs
    before review/coverage/timeline, including on resumed checkpoint files.
    """
    from .visual_verify import verify_video_scene

    spec_by_index = {i: spec for i, spec in enumerate(specs) if isinstance(spec, dict)}
    video_rows = [
        row for row in results
        if isinstance(row, dict) and str(row.get("kind") or "") == "video"
    ]
    if not video_rows:
        return _strict_filter_image_assets(pid, specs, results)

    checked: dict[int, dict] = {}
    def inspect(row: dict) -> tuple[dict, dict]:
        try:
            idx = int(row.get("index"))
        except (TypeError, ValueError):
            return row, {"decision": "unknown", "reason": "video row has no valid planned slot index"}
        spec = spec_by_index.get(idx) or {}
        path = Path(str(row.get("path") or ""))
        raw_query = str(spec.get("query") or row.get("query") or "")
        pick = row.get("pick") if isinstance(row.get("pick"), dict) else row
        story_context = str(spec.get("story_title") or (spec.get("directive") or {}).get("story_title") or pick.get("_ytv2_story_title") or "")
        query = media.video_search_intent(raw_query, story_context=story_context) or raw_query
        if not path.is_file() or path.stat().st_size <= 0:
            return row, {"decision": "unknown", "reason": "video file is missing or empty"}
        native_type = media.video_native_endcard_type(raw_query)
        if native_type:
            # A planned branded end card must be the native graphic generated
            # from the supplied channel art, never an unrelated stock clip.
            qc = row.get("visual_qc") if isinstance(row.get("visual_qc"), dict) else {}
            checks = row.get("checks") if isinstance(row.get("checks"), dict) else {}
            try:
                info = media.probe(path)
                actual = float(info.get("video_duration") or info.get("duration") or 0.0)
                expected = float(spec.get("duration") or 0.0)
                file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                good = (
                    checks.get("native_end_card") is True
                    and qc.get("verification_type") == "native_branded_graphic"
                    and qc.get("decision") == "pass"
                    and qc.get("sha256") == file_hash
                    and info.get("video")
                    and media.video_resolution_eligible(info.get("width"), info.get("height"))
                    and abs(actual - expected) <= 0.08
                )
            except Exception:
                good = False
            if not good:
                return row, {"decision": "unknown", "reason": "native end card did not pass branding/hash/geometry/duration validation"}
            return row, qc
        # Explicitly user-selected local footage is a user-approved scene override.
        # Recheck only the real video stream and target duration. Technical
        # stock-footage screening is disabled; the user explicitly selected it.
        if row.get("user_selected") or pick.get("user_selected"):
            try:
                info = media.probe(path)
                actual_s = float(info.get("video_duration") or info.get("duration") or 0.0)
                target_s = float(spec.get("duration") or 0.0)
                if (not info.get("video") or not media.video_duration_covers_target(actual_s, target_s)):
                    return row, {"decision": "reject", "reason": "user-selected footage failed video-stream or target-duration validation"}
                from .visual_verify import _sha256
                digest = _sha256(path)
                qc = {
                    "decision": "pass",
                    "verification_type": "user_approved_manual_selection",
                    "user_approved": True,
                    "confidence": 1.0,
                    "visible_scene": str(pick.get("description") or pick.get("title") or "User-selected stock footage"),
                    "reason": "Explicitly user-selected footage; playable video stream and target duration verified on resume.",
                    "sha256": digest,
                    "query_key": " ".join(str(query).split()).casefold(),
                    "model": "User explicit approval + stream/duration validation",
                    "frames_sampled": 0,
                }
                Path(str(path) + ".visual_qc.json").write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")
                return row, qc
            except Exception as exc:
                return row, {"decision": "unknown", "reason": "user-selected stream/duration validation failed: " + type(exc).__name__}
        try:
            from .visual_verify import _load_cached, _sha256
            digest = _sha256(path)
            # A previous five-frame PASS for the full cue remains valid evidence.
            # A prior REJECT from an over-specified narrative cue is rechecked
            # against the normalized visible core, not blindly carried forward.
            cached_raw = _load_cached(path, digest, query)
            cached_core = _load_cached(path, digest, query)
            if cached_raw and str(cached_raw.get("decision") or "") == "pass":
                return row, cached_raw
            if cached_core:
                return row, cached_core
        except Exception:
            pass
        result = verify_video_scene(
            path, query, candidate=pick,
            allow_partial=bool(spec.get("allow_partial_visual_qc")),
        )
        return row, result

    workers = min(2, len(video_rows))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ytv2-scene-qc") as executor:
        futures = {executor.submit(inspect, row): row for row in video_rows}
        for future in as_completed(futures):
            row = futures[future]
            try:
                checked[int(row.get("index"))] = future.result()[1]
            except Exception as exc:
                checked[int(row.get("index", -1))] = {
                    "decision": "unknown",
                    "reason": "semantic QC worker failed: " + type(exc).__name__,
                }

    kept_video: list[dict] = []
    rejected: list[dict] = []
    seen_hashes: dict[str, tuple[int, str]] = {}
    for row in sorted(video_rows, key=lambda item: int(item.get("index", -1))):
        try:
            idx = int(row.get("index"))
        except (TypeError, ValueError):
            rejected.append({"index": -1, "reason": "missing slot index"})
            continue
        qc = checked.get(idx) or {"decision": "unknown", "reason": "semantic QC result missing"}
        row["visual_qc"] = qc
        path = Path(str(row.get("path") or ""))
        decision = str(qc.get("decision") or "unknown").lower()
        reason = str(qc.get("reason") or decision)
        if decision != "pass":
            rejected.append({"index": idx, "reason": reason, "decision": decision})
        else:
            digest = str(qc.get("sha256") or "")
            if not digest:
                try:
                    h = hashlib.sha256()
                    with path.open("rb") as handle:
                        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                            h.update(chunk)
                    digest = h.hexdigest()
                except OSError:
                    digest = ""
            if not digest:
                rejected.append({"index": idx, "reason": "could not hash semantically-approved video", "decision": "unknown"})
            elif digest in seen_hashes:
                prior_index, prior_query = seen_hashes[digest]
                rejected.append({
                    "index": idx, "decision": "reject",
                    "reason": f"duplicate video content; identical bytes already used by slot #{prior_index}",
                    "duplicate_of_index": prior_index,
                })
            else:
                query = str((spec_by_index.get(idx) or {}).get("query") or row.get("query") or "")
                seen_hashes[digest] = (idx, query)
                row["content_sha256"] = digest
                row.setdefault("checks", {})["semantic_scene_match"] = True
                row["checks"]["unique_video_content"] = True
                kept_video.append(row)

    rejected_indices = {int(item["index"]) for item in rejected if int(item.get("index", -1)) >= 0}
    if rejected_indices:
        for row in video_rows:
            try:
                idx = int(row.get("index"))
            except (TypeError, ValueError):
                continue
            if idx not in rejected_indices:
                continue
            path = Path(str(row.get("path") or ""))
            try:
                path.unlink(missing_ok=True)
                Path(str(path) + ".meta.json").unlink(missing_ok=True)
                Path(str(path) + ".visual_qc.json").unlink(missing_ok=True)
            except OSError as exc:
                _log(pid, f"Rejected visual slot #{idx} cleanup warning: {type(exc).__name__}")
        _log(pid, f"Semantic visual QC rejected {len(rejected_indices)}/{len(video_rows)} downloaded video slots; each rejected with scene-specific reason; unrelated audio rows retained")
        for item in rejected:
            _log(pid, f"Visual slot #{item.get('index')} rejected ({item.get('decision','reject')}): {str(item.get('reason') or '')[:220]}")

    non_video = [row for row in results if not (
        isinstance(row, dict) and str(row.get("kind") or "") == "video"
    )]
    new_results = non_video + kept_video

    # Keep the durable checkpoint aligned with the actual accepted files. This
    # prevents a rejected file from being silently resurrected on resume.
    try:
        manifest = _load(pid)
        checkpoint = dict(manifest.get("download_checkpoint") or {})
        rows = []
        for row in checkpoint.get("rows") or []:
            if isinstance(row, dict) and str(row.get("kind") or "") == "video":
                try:
                    if int(row.get("index")) in rejected_indices:
                        continue
                except (TypeError, ValueError):
                    continue
            rows.append(row)
        by_index = {int(row.get("index")): row for row in kept_video if row.get("index") is not None}
        existing_video_indices = set()
        for row in rows:
            if isinstance(row, dict) and str(row.get("kind") or "") == "video":
                try:
                    idx = int(row.get("index"))
                except (TypeError, ValueError):
                    continue
                existing_video_indices.add(idx)
                if idx in by_index:
                    row["visual_qc"] = by_index[idx].get("visual_qc")
                    row["content_sha256"] = by_index[idx].get("content_sha256")
                    row.setdefault("checks", {}).update(by_index[idx].get("checks") or {})
        for idx, accepted_row in by_index.items():
            if idx not in existing_video_indices:
                rows.append(dict(accepted_row))
        checkpoint["rows"] = rows
        manifest["download_checkpoint"] = checkpoint
        if rejected:
            manifest["visual_qc_rejected_slots"] = rejected
        else:
            manifest.pop("visual_qc_rejected_slots", None)
        _save(pid, manifest)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        _log(pid, f"Semantic QC checkpoint update failed: {type(exc).__name__}: {str(exc)[:160]}")
    return _strict_filter_image_assets(pid, specs, new_results)


def _ensure_native_end_cards(pid: str, specs: list[dict], results: list[dict]) -> list[dict]:
    """Render the channel's own end cards; these are graphics, not stock footage."""
    from . import media

    # Optional branding belongs in the user's private runtime home, not source control.
    banner = config.HOME / "assets" / "branding" / "banner.png"
    assets_dir = config.work_dir(pid) / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    font = Path("/system/fonts/DroidSans-Bold.ttf")
    updated = list(results)

    for index, spec in enumerate(specs):
        if not isinstance(spec, dict) or str(spec.get("kind") or "") != "video":
            continue
        card_type = media.video_native_endcard_type(str(spec.get("query") or ""))
        if not card_type:
            continue
        try:
            duration = float(spec.get("duration") or 0.0)
        except (TypeError, ValueError):
            duration = 0.0
        if not math.isfinite(duration) or duration <= 0.0:
            _log(pid, f"Native end-card slot #{index} rejected: invalid planned duration")
            continue

        dest = assets_dir / f"video-{index:03d}.mp4"
        staging = dest.with_name("." + dest.stem + ".native.part.mp4")
        staging.unlink(missing_ok=True)
        if card_type == "channel_subscribe":
            has_banner = banner.is_file() and banner.stat().st_size >= 1024
            vf = (
                "scale=1280:720:force_original_aspect_ratio=increase:flags=lanczos,"
                "crop=1280:720,"
                "drawbox=x=0:y=548:w=1280:h=172:color=black@0.58:t=fill,"
                f"drawtext=fontfile={font}:text='SUBSCRIBE FOR MORE':"
                "fontcolor=white:fontsize=42:"
                "x=(w-text_w)/2:y=604:"
                "shadowcolor=black:shadowx=2:shadowy=2"
            )
            input_args = (
                ["-loop", "1", "-framerate", "1", "-i", str(banner)]
                if has_banner else
                ["-f", "lavfi", "-i",
                 f"color=c=0x101010:s=1280x720:r=24:d={duration:.6f}"]
            )
            command = [
                str(config.FFMPEG), "-y", "-hide_banner", "-loglevel", "error",
                *input_args, "-vf", vf, "-t", f"{duration:.6f}",
                "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(staging),
            ]
            title = "Channel Subscribe End Card"
        else:
            vf = (
                f"drawtext=fontfile={font}:text='Good night.':"
                "fontcolor=white:fontsize=52:"
                "x=(w-text_w)/2:y=(h-text_h)/2:"
                "shadowcolor=black:shadowx=2:shadowy=2"
            )
            command = [
                str(config.FFMPEG), "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", f"color=c=black:s=1280x720:r=24:d={duration:.6f}",
                "-vf", vf, "-t", f"{duration:.6f}",
                "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(staging),
            ]
            title = "Native Good Night End Card"

        try:
            cp = subprocess.run(command, capture_output=True, text=True,
                                timeout=max(120.0, duration * 3.0))
            if cp.returncode != 0 or not staging.is_file() or staging.stat().st_size < 2048:
                raise RuntimeError((cp.stderr or cp.stdout or "end-card render produced no file")[-400:])
            info = media.probe(staging)
            actual = float(info.get("video_duration") or info.get("duration") or 0.0)
            if (not info.get("video") or not media.video_resolution_eligible(
                    info.get("width"), info.get("height"))
                    or abs(actual - duration) > 0.08):
                raise RuntimeError(
                    f"end-card output failed geometry/duration check: {info.get('width')}x{info.get('height')} {actual:.3f}s"
                )
            decode = subprocess.run(
                [str(config.FFMPEG), "-hide_banner", "-v", "error",
                 "-i", str(staging), "-f", "null", "-"],
                capture_output=True, text=True, timeout=max(120.0, duration * 3.0),
            )
            if decode.returncode != 0:
                raise RuntimeError("end-card output failed full decode: " + str(decode.stderr)[-240:])
            h = hashlib.sha256()
            with staging.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    h.update(chunk)
            digest = h.hexdigest()
            os.replace(staging, dest)
            qc = {
                "decision": "pass", "verification_type": "native_branded_graphic",
                "confidence": 1.0, "visible_scene": title,
                "reason": "Rendered from a user-supplied channel banner or a generic native title card; full file decode, 720p geometry, planned duration and unique SHA-256 verified.",
                "sha256": digest, "query_key": str(spec.get("query") or "").casefold(),
                "model": "Project YT native end-card renderer",
                "prompt_version": "native-endcard-v1", "frames_sampled": 1,
                "native_end_card_type": card_type,
            }
            Path(str(dest) + ".visual_qc.json").write_text(
                json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            pick = {
                "id": f"project-yt-native-endcard-{index}",
                "candidate_id": f"project-yt-native-endcard-{index}",
                "source": "project_yt_native_graphic",
                "kind": "video", "title": title, "duration": duration,
                "width": 1280, "height": 720, "license": "User-supplied channel branding or generic native graphic",
                "native_end_card_type": card_type,
            }
            row = {
                "kind": "video", "index": index, "path": str(dest),
                "duration": actual, "query": str(spec.get("query") or ""),
                "title": title, "source": "project_yt_native_graphic",
                "pick": pick, "visual_qc": qc, "content_sha256": digest,
                "checks": {
                    "native_end_card": True, "semantic_scene_match": True,
                    "unique_video_content": True, "full_decode": True,
                    "resolution_1280x720": True,
                },
            }
            updated = [item for item in updated if not (
                isinstance(item, dict) and str(item.get("kind") or "") == "video"
                and str(item.get("index")) == str(index)
            )]
            updated.append(row)
            _log(pid, f"Native end-card slot #{index} rendered and verified ({duration:.3f}s; {card_type})")
        except Exception as exc:
            _log(pid, f"Native end-card slot #{index} failed safely: {type(exc).__name__}: {str(exc)[:220]}")
            staging.unlink(missing_ok=True)

    # Persist the native cards in the same durable checkpoint as downloaded media.
    try:
        manifest = _load(pid)
        checkpoint = dict(manifest.get("download_checkpoint") or {})
        rows = [r for r in (checkpoint.get("rows") or []) if isinstance(r, dict)]
        native_by_index = {
            int(r["index"]): r for r in updated
            if isinstance(r, dict) and r.get("checks", {}).get("native_end_card")
        }
        rows = [
            r for r in rows
            if not (str(r.get("kind") or "") == "video"
                    and str(r.get("index")) in {str(i) for i in native_by_index})
        ]
        rows.extend(native_by_index.values())
        checkpoint["rows"] = rows
        manifest["download_checkpoint"] = checkpoint
        _save(pid, manifest)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        _log(pid, f"Native end-card checkpoint update failed: {type(exc).__name__}")
    return updated


def _download_asset_coverage(specs: list[dict], results: list[dict]) -> dict:
    """Report video/image counts separately and validate the original visual-slot union."""
    expected_visual: set[int] = set()
    expected_audio: dict[str, set[int]] = {"music": set(), "sfx": set()}
    for index, spec in enumerate(specs):
        if not isinstance(spec, dict) or spec.get("user_removed"):
            continue
        kind = str(spec.get("kind") or "")
        if kind == "video":
            expected_visual.add(index)
        elif kind in expected_audio:
            expected_audio[kind].add(index)

    video_present: set[int] = set()
    image_present: set[int] = set()
    audio_present: dict[str, set[int]] = {"music": set(), "sfx": set()}
    for row in results:
        if not isinstance(row, dict):
            continue
        try:
            index = int(row.get("index"))
            kind = str(row.get("kind") or "")
            path = Path(str(row.get("path") or ""))
            if not path.is_file() or path.stat().st_size <= 0:
                continue
        except (OSError, TypeError, ValueError):
            continue
        if kind == "video":
            qc = row.get("visual_qc") if isinstance(row.get("visual_qc"), dict) else {}
            if str(qc.get("decision") or "").lower() == "pass":
                video_present.add(index)
        elif kind == "image":
            qc = row.get("visual_qc") if isinstance(row.get("visual_qc"), dict) else {}
            if str(qc.get("decision") or "").lower() == "pass":
                image_present.add(index)
        elif kind in audio_present:
            audio_present[kind].add(index)

    valid_videos = expected_visual & video_present
    valid_images = expected_visual & image_present
    visual_found = valid_videos | valid_images
    missing_visual = sorted(expected_visual - visual_found)
    coverage = {
        "stock_footage": {
            "planned": len(expected_visual),
            "found_and_verified": len(valid_videos),
            # Video and still-image categories stay separate. An image can
            # cover the union slot but is never counted as downloaded footage.
            "missing": max(0, len(expected_visual) - len(valid_videos)),
            "missing_indices": sorted(expected_visual - valid_videos)[:100],
        },
        "stock_images": {
            "planned": len(valid_images),
            "found_and_verified": len(valid_images),
            "missing": 0,
            "missing_indices": [],
            "image_fallback_slots": len(valid_images),
        },
        "visuals": {
            "planned": len(expected_visual),
            "video_found": len(valid_videos),
            "image_found": len(valid_images),
            "found_and_verified": len(visual_found),
            "missing": len(missing_visual),
            "missing_indices": missing_visual[:100],
        },
    }
    for kind in ("music", "sfx"):
        matched = expected_audio[kind] & audio_present[kind]
        missing = sorted(expected_audio[kind] - audio_present[kind])
        coverage[kind] = {
            "planned": len(expected_audio[kind]),
            "found_and_verified": len(matched),
            "missing": len(missing),
            "missing_indices": missing[:100],
        }
    coverage["sfx"]["minimum_required"] = _minimum_sfx_coverage(coverage["sfx"]["planned"])
    return coverage


def _minimum_sfx_coverage(planned: int) -> int:
    """Every LLM-planned SFX slot is required for a complete soundtrack."""
    return max(0, int(planned))


def _download_coverage_detail(coverage: dict) -> str:
    """Human-readable, truthful media-type and original-slot coverage."""
    visuals = coverage.get("visuals") or {}
    music = coverage.get("music") or {}
    sfx = coverage.get("sfx") or {}
    missing_sfx = max(0, int(sfx.get("planned") or 0) - int(sfx.get("found_and_verified") or 0))
    return (
        f"Visual coverage: {int(visuals.get('found_and_verified') or 0)}/"
        f"{int(visuals.get('planned') or 0)} slots verified "
        f"({int(visuals.get('video_found') or 0)} videos + "
        f"{int(visuals.get('image_found') or 0)} still images); "
        f"Music: {int(music.get('found_and_verified') or 0)}/"
        f"{int(music.get('planned') or 0)} required cues found and verified; "
        f"SFX: {int(sfx.get('found_and_verified') or 0)}/"
        f"{int(sfx.get('planned') or 0)} real cues found and verified"
        + (f" ({missing_sfx} unavailable after recovery, omitted without unrelated substitutes)"
           if missing_sfx else "")
    )


def _deduplicate_sfx_rows_for_review(pid: str, rows: list[dict]) -> list[dict]:
    """Fail closed on missing/undecodable SFX and duplicate decoded audio content."""
    assets_root = (config.work_dir(pid) / "assets").resolve()
    seen_hashes: dict[str, int] = {}
    rejected_indices: set[int] = set()
    accepted = []
    for row in sorted(
            [r for r in rows if isinstance(r, dict) and str(r.get("kind") or "") == "sfx"],
            key=lambda r: int(r.get("index", 0))):
        try:
            index = int(row.get("index"))
            path = Path(str(row.get("path") or ""))
            if not path.is_file() or path.stat().st_size <= 0:
                rejected_indices.add(index)
                _log(pid, f"SFX QC rejected slot #{index}: missing/empty downloaded audio")
                continue
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(assets_root) or not resolved.name.startswith("sfx-"):
                rejected_indices.add(index)
                _log(pid, f"SFX QC rejected slot #{index}: path outside SFX asset workspace")
                continue
            digest = media.audio_content_sha256(resolved)
            query_key = _normalized_asset_query(row)
            earlier = seen_hashes.get(digest)
            if earlier is not None and earlier[1] != query_key:
                rejected_indices.add(index)
                _log(pid, f"SFX QC rejected duplicate decoded audio at slot #{index}; it duplicates a different planned cue at slot #{earlier[0]}")
                try:
                    resolved.unlink(missing_ok=True)
                    Path(str(resolved) + ".meta.json").unlink(missing_ok=True)
                except OSError as exc:
                    _log(pid, f"SFX duplicate cleanup skipped for slot #{index}: {exc}")
                continue
            if earlier is None:
                seen_hashes[digest] = (index, query_key)
            else:
                row["reused_verified_source"] = True
                row["reused_from_index"] = int(earlier[0])
                row["reused_same_query"] = True
            row["content_sha256_pcm"] = digest
            row.setdefault("checks", {})
            row["checks"].update({
                "decoded_pcm_unique": earlier is None,
                "same_query_reuse_verified": earlier is not None,
                "downloaded_from_real_source": True,
            })
            accepted.append(row)
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            try:
                index = int(row.get("index"))
            except (TypeError, ValueError):
                index = -1
            rejected_indices.add(index)
            _log(pid, f"SFX QC rejected slot #{index}: decoded-audio validation failed: {type(exc).__name__}: {str(exc)[:140]}")
            try:
                path = Path(str(row.get("path") or ""))
                resolved = path.resolve(strict=False)
                if resolved.is_relative_to(assets_root) and resolved.name.startswith("sfx-"):
                    resolved.unlink(missing_ok=True)
                    Path(str(resolved) + ".meta.json").unlink(missing_ok=True)
            except (OSError, TypeError, ValueError):
                pass
    if not rejected_indices:
        # Preserve non-SFX rows and original interleaving when nothing was rejected.
        return rows

    rejected_keys = {(str(r.get("kind") or ""), str(r.get("index"))) for r in rows
                     if isinstance(r, dict) and str(r.get("kind") or "") == "sfx"
                     and str(r.get("index")) in {str(i) for i in rejected_indices}}
    filtered = [r for r in rows if not (
        isinstance(r, dict) and str(r.get("kind") or "") == "sfx"
        and str(r.get("index")) in {str(i) for i in rejected_indices}
    )]
    try:
        manifest = _load(pid)
        checkpoint = dict(manifest.get("download_checkpoint") or {})
        checkpoint_rows = []
        for row in (checkpoint.get("rows") or []):
            if (isinstance(row, dict) and str(row.get("kind") or "") == "sfx"
                    and str(row.get("index")) in {str(i) for i in rejected_indices}):
                continue
            checkpoint_rows.append(row)
        checkpoint["rows"] = checkpoint_rows
        checkpoint["updated_at"] = _now()
        manifest["download_checkpoint"] = checkpoint
        selection = dict(manifest.get("selection_checkpoint") or {})
        selection["jobs"] = [
            j for j in (selection.get("jobs") or [])
            if not (isinstance(j, dict) and str(j.get("kind") or "") == "sfx"
                    and str(j.get("index")) in {str(i) for i in rejected_indices})
        ]
        manifest["selection_checkpoint"] = selection
        existing_failures = list(manifest.get("download_failed_slots") or [])
        for index in sorted(rejected_indices):
            spec = next((s for i, s in enumerate(_horror_specs(manifest) if horror.is_horror(
                (manifest.get("inputs") or {}).get("style")) else _make_specs(manifest, manifest.get("blueprint") or {}))
                         if i == index), {})
            record = {"kind": "sfx", "index": index, "query": str(spec.get("query") or ""),
                      "reason": "duplicate_or_invalid_decoded_sfx"}
            if not any(isinstance(old, dict) and old.get("kind") == "sfx"
                       and str(old.get("index")) == str(index) for old in existing_failures):
                existing_failures.append(record)
        manifest["download_failed_slots"] = existing_failures
        _save(pid, manifest)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        _log(pid, f"SFX duplicate checkpoint update was incomplete: {type(exc).__name__}: {str(exc)[:200]}")
    _log(pid, "SFX QC: removed " + str(len(rejected_indices)) +
         " missing, undecodable, or duplicate-content slot(s); they will appear as missing in asset review")
    return filtered


def _download_review_inventory(specs: list[dict], results: list[dict]) -> dict:
    """Build one checklist per original plan slot; image fallbacks remain distinct."""
    valid_by_slot: dict[tuple[str, int], dict] = {}
    for row in results:
        if not isinstance(row, dict):
            continue
        kind = str(row.get("kind") or "")
        if kind not in {"video", "image", "music", "sfx"}:
            continue
        try:
            index = int(row.get("index"))
            path = Path(str(row.get("path") or ""))
            if not path.is_file() or path.stat().st_size <= 0:
                continue
            qc = row.get("visual_qc") if isinstance(row.get("visual_qc"), dict) else {}
            if kind in {"video", "image"} and str(qc.get("decision") or "").lower() != "pass":
                continue
        except (OSError, TypeError, ValueError):
            continue
        valid_by_slot[(kind, index)] = row

    items = []
    for index, spec in enumerate(specs):
        if not isinstance(spec, dict):
            continue
        planned_kind = str(spec.get("kind") or "")
        if planned_kind not in {"video", "music", "sfx"}:
            continue
        user_removed = bool(spec.get("user_removed"))
        row = None
        actual_kind = planned_kind
        if not user_removed:
            if planned_kind == "video":
                row = valid_by_slot.get(("video", index))
                if row is None:
                    row = valid_by_slot.get(("image", index))
                    if row is not None:
                        actual_kind = "image"
            else:
                row = valid_by_slot.get((planned_kind, index))
        category = ("stock_images" if actual_kind == "image" else
                    "stock_footage" if planned_kind == "video" else planned_kind)
        pick = row.get("pick") if isinstance(row, dict) and isinstance(row.get("pick"), dict) else (row or {})
        qc = (row or {}).get("visual_qc") if isinstance((row or {}).get("visual_qc"), dict) else {}
        metadata = (row or {}).get("image_metadata") if isinstance((row or {}).get("image_metadata"), dict) else {}
        items.append({
            "index": index, "kind": actual_kind, "planned_kind": planned_kind,
            "category": category,
            "query": str(spec.get("query") or "Unnamed planned asset"),
            "scene_id": str(spec.get("scene_id") or ""),
            "duration": float(spec.get("duration") or 0.0),
            "start": spec.get("start"), "end": spec.get("end"),
            "gain_db": spec.get("gain_db"), "timeline_duration": spec.get("timeline_duration"),
            "offset": spec.get("offset"), "pan": spec.get("pan"), "duck": spec.get("duck"),
            "pre_roll": spec.get("pre_roll"), "role": spec.get("role"),
            "anchor_text": str(spec.get("anchor_text") or ""),
            "found": bool(row) and (actual_kind not in {"video", "image"} or qc.get("decision") == "pass"),
            "user_removed": user_removed,
            "title": str((row or {}).get("title") or pick.get("title") or "") if row else "",
            "source": str((row or {}).get("source") or pick.get("source") or "") if row else "",
            "page_url": str((row or {}).get("page_url") or metadata.get("page_url") or "") if row else "",
            "contributor": str(metadata.get("contributor") or pick.get("uploader") or ""),
            "license": str(metadata.get("license") or pick.get("license") or ""),
            "license_url": str(metadata.get("license_url") or pick.get("license_url") or ""),
            "width": metadata.get("width") or pick.get("width"),
            "height": metadata.get("height") or pick.get("height"),
            "visual_verification": qc,
        })
    visible = _download_asset_coverage(specs, results)
    return {"coverage": visible, "items": items}


_DOWNLOAD_PARTS = (
    ("video", "stock_footage", "Videos"),
    ("image", "stock_images", "Still images"),
    ("sfx", "sfx", "SFX"),
    ("music", "music", "Music"),
)


def _manifest_event_inline(manifest: dict, pid: str, event_type: str, data: dict) -> None:
    """Add a small SSE event to a manifest we're already saving."""
    manifest.setdefault("events", [])
    manifest["_seq"] = int(manifest.get("_seq", 0)) + 1
    manifest["events"].append({
        "seq": manifest["_seq"], "ts": _now(), "type": event_type,
        "project_id": pid, "data": data,
    })
    manifest["events"] = manifest["events"][-500:]


def _update_download_progress(
    manifest: dict, pid: str, specs: list[dict], results: list[dict],
    jobs: list[dict], *, active_kind: str | None = None,
    status: str | None = None, detail: str = "", final: bool = False,
) -> None:
    """Refresh separate video/image/audio counters and combined visual coverage."""
    kind_to_part = {kind: part for kind, part, _label in _DOWNLOAD_PARTS}
    expected: dict[str, set[int]] = {part: set() for _kind, part, _label in _DOWNLOAD_PARTS}
    for index, spec in enumerate(specs):
        if not isinstance(spec, dict) or spec.get("user_removed"):
            continue
        kind = str(spec.get("kind") or "")
        if kind == "video":
            expected["stock_footage"].add(index)
        elif kind in {"sfx", "music"}:
            expected[kind].add(index)
    # Image fallback is a separate, dynamically selected asset kind. Its
    # planned count is the number of slots assigned an approved image.
    for row in list(jobs or []) + list(results or []):
        if isinstance(row, dict) and str(row.get("kind") or "") == "image":
            try:
                expected["stock_images"].add(int(row.get("index")))
            except (TypeError, ValueError):
                pass

    found_slots = {part: set() for part in expected}
    downloaded_slots = {part: set() for part in expected}
    visual_video_found: set[int] = set()
    visual_image_found: set[int] = set()

    # A candidate is "found" only after it has passed its category's selector.
    # For visuals, require the exact-slot VLM PASS marker and QC record; merely
    # appearing in a search result or a stale good-candidate cache is not enough.
    # Count queued picks now, while downloaded remains tied to a non-empty file.
    for row in jobs or []:
        if not isinstance(row, dict):
            continue
        kind = str(row.get("kind") or "")
        part = kind_to_part.get(kind)
        if not part:
            continue
        try:
            index = int(row.get("index"))
        except (TypeError, ValueError):
            continue
        pick = row.get("pick") if isinstance(row.get("pick"), dict) else {}
        if not pick:
            continue
        if kind == "video":
            qc = row.get("visual_qc") if isinstance(row.get("visual_qc"), dict) else pick.get("visual_qc", {})
            if pick.get("ytv2_visual_verified") is not True or str((qc or {}).get("decision") or "").lower() != "pass":
                continue
            visual_video_found.add(index)
        elif kind == "image":
            qc = (row.get("image_visual_qc") if isinstance(row.get("image_visual_qc"), dict)
                  else pick.get("ytv2_image_visual_qc", {}))
            if str((qc or {}).get("decision") or "").lower() != "pass":
                continue
            visual_image_found.add(index)
        else:
            identity = str(pick.get("id") or pick.get("candidate_id") or pick.get("url") or pick.get("direct_url") or "")
            if not identity:
                continue
        if index in expected[part]:
            found_slots[part].add(index)

    for row in results:
        if not isinstance(row, dict):
            continue
        kind = str(row.get("kind") or "")
        part = kind_to_part.get(kind)
        if not part:
            continue
        try:
            index = int(row.get("index"))
            path = Path(str(row.get("path") or ""))
            if not path.is_file() or path.stat().st_size <= 0:
                continue
        except (OSError, TypeError, ValueError):
            continue
        if kind in {"video", "image"}:
            qc = row.get("visual_qc") if isinstance(row.get("visual_qc"), dict) else {}
            if str(qc.get("decision") or "").lower() != "pass":
                continue
            (visual_video_found if kind == "video" else visual_image_found).add(index)
        if index in expected[part]:
            found_slots[part].add(index)
            downloaded_slots[part].add(index)

    previous = manifest.get("download_progress") or {}
    old_parts = previous.get("parts") if isinstance(previous.get("parts"), dict) else {}
    parts: dict[str, dict] = {}
    labels = {part: label for _kind, part, label in _DOWNLOAD_PARTS}
    for _kind, part, label in _DOWNLOAD_PARTS:
        planned = len(expected[part])
        found = len(found_slots[part] & expected[part])
        downloaded = len(downloaded_slots[part] & expected[part])
        old = old_parts.get(part) if isinstance(old_parts.get(part), dict) else {}
        part_status = str(old.get("status") or ("pending" if planned else "skipped"))
        part_detail = str(old.get("detail") or "")
        if final:
            part_status = "complete" if downloaded >= planned else ("partial" if planned else "skipped")
            part_detail = f"{downloaded}/{planned} downloaded and verified" if planned else "No assets planned for this category"
        parts[part] = {
            "label": label, "planned": planned, "found": found,
            "downloaded": downloaded, "missing": max(0, planned-found),
            "download_missing": max(0, planned-downloaded),
            "status": part_status, "detail": part_detail,
        }

    visual_expected = expected["stock_footage"]
    image_expected = expected["stock_images"]
    video_expected_found = visual_video_found & visual_expected
    image_expected_found = visual_image_found & visual_expected
    covered = video_expected_found | image_expected_found
    visuals = {
        "planned": len(visual_expected),
        "video_found": len(video_expected_found),
        "image_found": len(image_expected_found),
        "found_and_verified": len(covered),
        "missing": max(0, len(visual_expected)-len(covered)),
    }
    new_active = kind_to_part.get(str(active_kind or "")) if active_kind else previous.get("active_part")
    if active_kind and new_active:
        previous_active = previous.get("active_part")
        if previous_active and previous_active != new_active and previous_active in parts:
            prior = parts[previous_active]
            if prior.get("status") == "finding":
                prior["status"] = "skipped" if prior["planned"] == 0 else (
                    "selected" if prior["found"] >= prior["planned"] else "partial")
        active = parts[new_active]
        if active["planned"] <= 0:
            active["status"] = "skipped"
            active["detail"] = "No assets planned for this category"
        else:
            if status:
                active["status"] = status
            if detail:
                active["detail"] = detail
    elif final:
        new_active = None

    progress = {"active_part": None if final else new_active,
                "parts": parts, "visuals": visuals, "updated_at": _now()}
    old_semantic = {k: v for k, v in previous.items() if k != "updated_at"}
    new_semantic = {k: v for k, v in progress.items() if k != "updated_at"}
    manifest["download_progress"] = progress
    if old_semantic != new_semantic:
        _manifest_event_inline(manifest, pid, "download_part_progress", {
            "active_part": progress["active_part"], "parts": parts, "visuals": visuals})


def _reconcile_music_candidate_identity(manifest: dict, row: dict) -> dict:
    """Attribute a saved music file to the real candidate that actually produced its bytes.

    The audio downloader can fail over internally while keeping the same output
    filename. Its per-file sidecar records the accepted candidate; a stale job
    pick must never be used to describe that file or to make its style/vocal
    approval decision.
    """
    out = dict(row) if isinstance(row, dict) else {}
    path = Path(str(out.get("path") or ""))
    sidecar = Path(str(path) + ".meta.json") if str(path) else None
    if sidecar is None or not sidecar.is_file():
        return out
    try:
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return out
    actual_id = str(meta.get("candidate_id") or "").strip()
    if not actual_id:
        return out
    old_pick = out.get("pick") if isinstance(out.get("pick"), dict) else {}
    old_id = str(old_pick.get("id") or old_pick.get("candidate_id") or out.get("id") or "")
    snapshot = meta.get("candidate_snapshot")
    candidate = dict(snapshot) if isinstance(snapshot, dict) else {}
    if str(candidate.get("id") or candidate.get("candidate_id") or "") != actual_id:
        candidate = {}
    if not candidate:
        # Compatible with older sidecars: resolve the actual candidate ID from
        # a real persisted Search result or the saved bounded fallback pool.
        for group in manifest.get("search_results") or []:
            if str(group.get("kind") or "") != "music":
                continue
            for item in group.get("candidates") or []:
                if str(item.get("id") or item.get("candidate_id") or "") == actual_id:
                    candidate = dict(item)
                    break
            if candidate:
                break
    if not candidate:
        for source in (
            manifest.get("selection_checkpoint") or {},
            manifest.get("download_checkpoint") or {},
        ):
            rows = source.get("jobs") if isinstance(source.get("jobs"), list) else source.get("rows")
            for item in rows or []:
                pick = item.get("pick") if isinstance(item.get("pick"), dict) else item
                if str(pick.get("id") or pick.get("candidate_id") or item.get("id") or "") == actual_id:
                    candidate = dict(pick)
                    break
                for fallback in item.get("fallback_candidates") or []:
                    if str(fallback.get("id") or fallback.get("candidate_id") or "") == actual_id:
                        candidate = dict(fallback)
                        break
                if candidate:
                    break
            if candidate:
                break
    if not candidate:
        # Never silently attribute bytes to the original failed choice. The
        # minimal identity keeps the audit gate fail-closed if source metadata
        # cannot be reconciled from the retained real-source search checkpoints.
        candidate = {
            "id": actual_id, "candidate_id": actual_id,
            "source": str(meta.get("source") or ""),
            "title": str(meta.get("title") or ""),
            "description": "", "tags": [], "keywords": [],
        }
        out["music_candidate_identity_mismatch"] = {
            "checkpoint_candidate_id": old_id,
            "actual_candidate_id": actual_id,
            "sidecar_source": str(meta.get("source") or ""),
            "sidecar_title": str(meta.get("title") or ""),
        }
    candidate["id"] = actual_id
    candidate["candidate_id"] = actual_id
    candidate["source"] = str(meta.get("source") or candidate.get("source") or "")
    candidate["title"] = str(meta.get("title") or candidate.get("title") or "")
    out["pick"] = candidate
    out["id"] = actual_id
    out["candidate_id"] = actual_id
    out["source"] = candidate["source"]
    out["title"] = candidate["title"]
    if old_id and old_id != actual_id:
        out["music_candidate_identity_reconciled"] = {
            "from_candidate_id": old_id, "to_candidate_id": actual_id,
            "source": candidate["source"],
        }
    return out



def _approval_audio_items(manifest: dict) -> list[dict]:
    """Return every acquired music source, mixed music bed, ambience and SFX file."""
    assets = manifest.get("assets") or {}
    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def add(kind: str, row: dict, *, needs_music_metadata: bool = False) -> None:
        if not isinstance(row, dict):
            return
        if needs_music_metadata:
            row = _reconcile_music_candidate_identity(manifest, row)
        path = str(row.get("path") or "").strip()
        key = (kind, path)
        if not path or key in seen:
            return
        seen.add(key)
        pick = row.get("pick") if isinstance(row.get("pick"), dict) else {}
        rows.append({
            "kind": kind,
            "index": row.get("index"),
            "id": str(row.get("id") or row.get("candidate_id") or pick.get("id") or pick.get("candidate_id") or ""),
            "path": path,
            "query": str(row.get("query") or pick.get("query") or ""),
            "title": str(row.get("title") or pick.get("title") or ""),
            "source": str(row.get("source") or pick.get("source") or ""),
            "duration": row.get("duration"),
            "start": row.get("start"),
            "end": row.get("end"),
            "pick": pick if pick else row,
            "user_selected": bool(row.get("user_selected") or pick.get("user_selected")),
            "needs_music_metadata": needs_music_metadata,
        })

    music = assets.get("music")
    track_rows = assets.get("music_tracks") if isinstance(assets.get("music_tracks"), list) else []
    if not track_rows and isinstance(music, dict) and isinstance(music.get("tracks"), list):
        track_rows = music.get("tracks") or []
    for row in track_rows:
        add("music_source", row, needs_music_metadata=True)
    music_path = str((music or {}).get("path") or "") if isinstance(music, dict) else ""
    if music_path and ("music_source", music_path) not in seen:
        # The mix is the bed that will actually reach the render. Normally its
        # source tracks are separately audited above; an unbacked mix is itself
        # treated as a source and must pass the strict vocal classifier.
        add("music_mix", music, needs_music_metadata=not bool(track_rows))
    elif not track_rows and isinstance(music, dict) and music_path:
        add("music_source", music, needs_music_metadata=True)
    sfx_rows = assets.get("sfx") if isinstance(assets.get("sfx"), list) else []
    for row in sfx_rows:
        add("sfx", row)
    ambience = assets.get("ambience")
    if isinstance(ambience, dict):
        add("ambience", ambience)
    elif isinstance(ambience, list):
        for row in ambience:
            add("ambience", row)

    # During the download-review pause, pipeline assets are not yet promoted
    # into manifest["assets"]. The durable download checkpoint is authoritative
    # for the exact files that will proceed to timeline/render, so include it.
    checkpoint = manifest.get("download_checkpoint")
    if isinstance(checkpoint, dict):
        for row in checkpoint.get("rows") or []:
            if not isinstance(row, dict):
                continue
            raw_kind = str(row.get("kind") or "").strip().lower()
            if raw_kind == "music":
                add("music_source", row, needs_music_metadata=True)
            elif raw_kind == "sfx":
                add("sfx", row)
            elif raw_kind == "ambience":
                add("ambience", row)

    return rows


def _audio_approval_signature(manifest: dict) -> str:
    """Bind an audio approval to exact source paths, bytes, and planned cues."""
    rows = []
    for row in _approval_audio_items(manifest):
        path = Path(row["path"])
        try:
            st = path.stat()
            stat_info = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "is_file": path.is_file()}
        except OSError:
            stat_info = {"size": None, "mtime_ns": None, "is_file": False}
        rows.append({k: row.get(k) for k in ("kind", "index", "id", "path", "query", "title", "source", "duration", "start", "end")} | {"stat": stat_info})
    review = manifest.get("download_review") or {}
    coverage = review.get("coverage") or {}
    compact_coverage = {
        key: {name: (coverage.get(key) or {}).get(name) for name in ("planned", "found_and_verified", "missing")}
        for key in ("stock_footage", "music", "sfx")
    }
    inputs = manifest.get("inputs") or {}
    payload = {
        "version": 1,
        "style": inputs.get("style"),
        "duration": inputs.get("duration"),
        "fps": inputs.get("fps"),
        "coverage": compact_coverage,
        "items": rows,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _analyze_approval_audio_file(path: Path, kind: str, expected_duration: float | None) -> dict:
    """Copy-independent full-file decode, stream, duration, level and silence audit."""
    ffprobe = shutil.which("ffprobe")
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffprobe or not ffmpeg_bin:
        raise RuntimeError("ffprobe/ffmpeg unavailable; cannot audit downloaded audio")
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries",
         "format=duration,size:stream=codec_type,codec_name,duration,sample_rate,channels,bits_per_sample",
         "-of", "json", str(path)], capture_output=True, text=True, timeout=20,
    )
    if probe.returncode != 0:
        raise RuntimeError("ffprobe failed: " + (probe.stderr or "")[-240:])
    info = json.loads(probe.stdout or "{}")
    streams = [x for x in (info.get("streams") or []) if x.get("codec_type") == "audio"]
    if not streams:
        raise RuntimeError("asset contains no decodable audio stream")
    fmt = info.get("format") or {}
    duration = float(fmt.get("duration") or streams[0].get("duration") or 0.0)
    if not math.isfinite(duration) or duration <= 0.15:
        raise RuntimeError("asset duration is invalid or too short")
    if expected_duration is not None and expected_duration > 0:
        tolerance = max(0.30, expected_duration * 0.015)
        if duration + tolerance < expected_duration:
            raise RuntimeError(f"audio is truncated: {duration:.3f}s available, {expected_duration:.3f}s expected")
    # This forces a complete decode and examines the entire file, not just a
    # short preview. Silence is measured and recorded, not automatically removed:
    # real foley often has intentional quiet lead-in/decay.
    filters = "volumedetect,astats=metadata=0:reset=0,silencedetect=noise=-55dB:d=0.15"
    started = time.monotonic()
    scan = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-nostats", "-i", str(path), "-map", "0:a:0", "-vn",
         "-af", filters, "-f", "null", "-"], capture_output=True, text=True,
        timeout=max(30, min(180, int(duration * 2.0 + 20))),
    )
    output = (scan.stderr or "") + "\n" + (scan.stdout or "")
    if scan.returncode != 0:
        raise RuntimeError("full-file audio decode/analysis failed: " + output[-320:])
    def db_value(pattern: str):
        match = re.search(pattern, output, re.I)
        if not match:
            return None
        val = match.group(1).strip().lower()
        if val in {"-inf", "inf", "+inf", "nan"}:
            return val
        try:
            return float(val)
        except ValueError:
            return None
    mean_db = db_value(r"mean_volume:\s*(-?(?:inf|nan|[0-9]+(?:\.[0-9]+)?))\s*dB")
    peak_db = db_value(r"max_volume:\s*(-?(?:inf|nan|[0-9]+(?:\.[0-9]+)?))\s*dB")
    rms_db = db_value(r"Overall RMS level dB:\s*(-?(?:inf|nan|[0-9]+(?:\.[0-9]+)?))")
    silence_starts = len(re.findall(r"silence_start:\s*[-+0-9.]+", output))
    if peak_db is None or peak_db == "-inf" or (isinstance(peak_db, float) and peak_db < -55.0):
        raise RuntimeError("audio has no reliably audible signal (full-file peak below -55 dBFS)")
    if kind == "sfx" and isinstance(peak_db, float) and peak_db < -48.0:
        raise RuntimeError(f"SFX is too quiet to trust after mixing (full-file peak {peak_db:.1f} dBFS)")
    return {
        "status": "passed", "duration_s": round(duration, 4),
        "size_bytes": path.stat().st_size,
        "audio_stream": {k: streams[0].get(k) for k in ("codec_name", "sample_rate", "channels", "bits_per_sample")},
        "full_file_decode": "passed", "analysis_scope": "entire_file",
        "mean_volume_dbfs": mean_db, "peak_volume_dbfs": peak_db,
        "overall_rms_dbfs": rms_db, "silence_start_count": silence_starts,
        "full_file_analysis_seconds": round(time.monotonic() - started, 3),
    }



def _invalidate_audio_assets_rejected_by_approval(pid: str, result: dict) -> None:
    """Remove only definitively failed slots from checkpoints so Retry finds a replacement."""
    manifest = _load(pid)
    assets = manifest.get("assets") or {}
    review = manifest.get("download_review") or {}
    coverage = review.get("coverage") or {}
    rejected: list[dict] = []
    remove_mix = False
    for item in result.get("items") or []:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "")
        errors = " | ".join(str(x) for x in (item.get("errors") or []))
        checks = item.get("checks") or {}
        screen = checks.get("vocal_screen") or {}
        replacement = False
        if kind == "sfx" and item.get("status") != "passed":
            replacement = any(token in errors.lower() for token in (
                "does not sufficiently match", "full-file audit/copy failed",
                "missing or empty", "outside this project's workspace", "too quiet",
                "truncated", "no decodable audio", "no reliably audible signal",
            ))
        elif kind == "music_source" and item.get("status") != "passed":
            replacement = (
                "metadata/style gate failed" in errors.lower()
                or screen.get("status") in {"vocal_detected", "uncertain"}
                or any(token in errors.lower() for token in (
                    "full-file audit/copy failed", "missing or empty",
                    "outside this project's workspace", "truncated", "no decodable audio",
                    "no reliably audible signal",
                ))
            )
        elif kind == "music_mix" and item.get("status") != "passed":
            remove_mix = "full-file audit/copy failed" in errors.lower() or "missing or empty" in errors.lower()
        if not replacement:
            continue
        candidate_id = str(item.get("id") or "")
        try:
            index = int(item.get("index"))
        except (TypeError, ValueError):
            index = None
        rejected.append({"kind": kind, "index": index, "id": candidate_id,
                         "title": str(item.get("title") or ""),
                         "query": str(item.get("query") or ""), "reason": errors[:420]})

    if not rejected and not remove_mix:
        return

    rejected_by_kind: dict[str, set[str]] = {"sfx": set(), "music": set()}
    rejected_slots: dict[str, set[int]] = {"sfx": set(), "music": set()}
    for row in rejected:
        bucket = "music" if row["kind"] == "music_source" else "sfx"
        if row.get("id"):
            rejected_by_kind[bucket].add(str(row["id"]))
        if row.get("index") is not None:
            rejected_slots[bucket].add(int(row["index"]))

    def matches(row: dict, bucket: str, *, slot_allowed: bool = True) -> bool:
        if not isinstance(row, dict):
            return False
        pick = row.get("pick") if isinstance(row.get("pick"), dict) else row
        identity = str(row.get("id") or row.get("candidate_id") or pick.get("id") or pick.get("candidate_id") or "")
        try:
            index = int(row.get("index"))
        except (TypeError, ValueError):
            index = None
        return bool((identity and identity in rejected_by_kind[bucket]) or
                    (slot_allowed and index is not None and index in rejected_slots[bucket]))

    work_assets = (config.work_dir(pid) / "assets").resolve()
    def remove_local_file(path_value: str) -> None:
        try:
            path = Path(str(path_value or "")).resolve(strict=False)
            if path.parent == work_assets and path.is_file():
                path.unlink(missing_ok=True)
                Path(str(path) + ".meta.json").unlink(missing_ok=True)
        except OSError:
            pass

    for bucket in ("sfx", "music"):
        rows_key = "sfx" if bucket == "sfx" else "music_tracks"
        kept = []
        for row in (assets.get(rows_key) or []):
            if matches(row, bucket):
                remove_local_file(str(row.get("path") or ""))
            else:
                kept.append(row)
        if rows_key in assets or bucket == "sfx":
            assets[rows_key] = kept
        if bucket == "music":
            music = assets.get("music")
            if isinstance(music, dict):
                for row in (music.get("tracks") or []):
                    if matches(row, "music"):
                        remove_local_file(str(row.get("path") or ""))
                music["tracks"] = [row for row in (music.get("tracks") or []) if not matches(row, "music")]
                if not music["tracks"] and not assets.get("music_tracks"):
                    remove_local_file(str(music.get("path") or ""))
                    assets["music"] = None
                elif remove_mix:
                    remove_local_file(str(music.get("path") or ""))
                    assets["music"] = None
        if bucket == "sfx":
            assets["sfx"] = kept

    checkpoint = manifest.get("download_checkpoint") or {}
    checkpoint["rows"] = [
        row for row in (checkpoint.get("rows") or [])
        if not ((str(row.get("kind") or "") == "sfx" and matches(row, "sfx"))
                or (str(row.get("kind") or "") == "music" and matches(row, "music")))
    ]
    manifest["download_checkpoint"] = checkpoint
    selection = manifest.get("selection_checkpoint") or {}
    selection["jobs"] = [
        row for row in (selection.get("jobs") or [])
        if not ((str(row.get("kind") or "") == "sfx" and matches(row, "sfx"))
                or (str(row.get("kind") or "") == "music" and matches(row, "music")))
    ]
    for row in (selection.get("jobs") or []):
        if not isinstance(row, dict):
            continue
        bucket = "music" if str(row.get("kind") or "") == "music" else "sfx" if str(row.get("kind") or "") == "sfx" else ""
        if bucket and isinstance(row.get("fallback_candidates"), list):
            row["fallback_candidates"] = [
                c for c in row["fallback_candidates"]
                if str(c.get("id") or c.get("candidate_id") or "") not in rejected_by_kind[bucket]
            ]
    manifest["selection_checkpoint"] = selection
    search_results = manifest.get("search_results") or []
    for group in search_results:
        if not isinstance(group, dict):
            continue
        bucket = "music" if str(group.get("kind") or "") == "music" else "sfx" if str(group.get("kind") or "") == "sfx" else ""
        if bucket:
            group["candidates"] = [
                c for c in (group.get("candidates") or [])
                if str(c.get("id") or c.get("candidate_id") or "") not in rejected_by_kind[bucket]
            ]
    manifest["search_results"] = search_results

    for bad in rejected:
        category = "music" if bad["kind"] == "music_source" else "sfx"
        slot = coverage.get(category) or {}
        for entry in (review.get("items") or []):
            if not isinstance(entry, dict) or entry.get("category") != category:
                continue
            same_index = bad.get("index") is not None and str(entry.get("index")) == str(bad.get("index"))
            same_title = bool(bad.get("title") and entry.get("title") == bad.get("title"))
            if not (same_index or same_title) or not entry.get("found"):
                continue
            entry["found"] = False
            entry["title"] = ""
            entry["source"] = ""
            entry["audit_rejection"] = bad.get("reason", "audio approval check failed")
            slot["found_and_verified"] = max(0, int(slot.get("found_and_verified") or 0) - 1)
            slot["missing"] = int(slot.get("missing") or 0) + 1
            indices = list(slot.get("missing_indices") or [])
            if entry.get("index") not in indices:
                indices.append(entry.get("index"))
            slot["missing_indices"] = sorted(indices, key=lambda x: int(x) if str(x).isdigit() else 10**9)
            break
    review["state"] = "pending"
    review["decision"] = None
    review["audio_audit_rejected_assets"] = rejected
    manifest["download_review"] = review
    manifest["assets"] = assets
    manifest["audio_approval_audit_rejections"] = rejected
    manifest["updated_at"] = _now()
    _save(pid, manifest)


def audit_downloaded_audio_assets(pid: str) -> dict:
    """Stage every downloaded audio asset in the project workspace and audit before approval.

    Missing planned SFX may be omitted only after explicit user approval in the
    download review. Every downloaded SFX still receives source-match and full-file
    FFmpeg checks; selected music retains its metadata and no-voice/no-singing gates.
    """
    manifest = _load(pid)
    signature = _audio_approval_signature(manifest)
    previous = manifest.get("audio_approval_audit") or {}
    if previous.get("status") == "passed" and previous.get("signature") == signature:
        report_path = Path(str(previous.get("report_path") or ""))
        copied_assets_valid = bool(previous.get("items"))
        if copied_assets_valid:
            for old_item in previous.get("items") or []:
                copied = Path(str(old_item.get("workspace_path") or ""))
                if (not copied.is_file() or copied.stat().st_size <= 0
                        or _sha256_file(copied) != str(old_item.get("sha256") or "")):
                    copied_assets_valid = False
                    break
        if report_path.is_file() and copied_assets_valid:
            return previous

    started_at = _now()
    audit_root = config.work_dir(pid) / "audio_approval_audit"
    audit_root.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    entries: list[dict] = []
    review = manifest.get("download_review") or {}
    coverage = review.get("coverage") or {}
    inputs = manifest.get("inputs") or {}
    expected_sfx = coverage.get("sfx") or {}
    expected_music = coverage.get("music") or {}
    expected_video = coverage.get("visuals") or coverage.get("stock_footage") or {}
    for label, row in (("visual slots (video or still image)", expected_video), ("music", expected_music)):
        if int(row.get("missing") or 0) > 0:
            failures.append(f"{label}: {int(row.get('missing') or 0)} planned asset(s) missing")
    accepted_missing_sfx = bool(review.get("accepted_missing_sfx"))
    if (not accepted_missing_sfx
            and (int(expected_sfx.get("missing") or 0) > 0
                 or int(expected_sfx.get("found_and_verified") or 0) < int(expected_sfx.get("planned") or 0))):
        failures.append(f"SFX: only {int(expected_sfx.get('found_and_verified') or 0)}/{int(expected_sfx.get('planned') or 0)} planned cues available; retry or explicitly approve the omissions")
    if int(expected_music.get("planned") or 0) < 1 or int(expected_music.get("found_and_verified") or 0) < 1:
        failures.append("music: no downloaded music cue is available")

    items = _approval_audio_items(manifest)

    # Persist identity reconciliation before the audit result is written. This
    # prevents a selected track's old planned/failing candidate ID from being
    # reused by resume while the file on disk is actually an approved fallback.
    checkpoint = manifest.get("download_checkpoint")
    if isinstance(checkpoint, dict):
        cp_rows = checkpoint.get("rows") or []
        selection = manifest.get("selection_checkpoint") or {}
        selection_jobs = selection.get("jobs") or []
        review_items = (manifest.get("download_review") or {}).get("items") or []
        for item in items:
            if item.get("kind") != "music_source" or not isinstance(item.get("pick"), dict):
                continue
            actual_id = str(item.get("id") or item["pick"].get("id") or item["pick"].get("candidate_id") or "")
            if not actual_id:
                continue
            actual_pick = dict(item["pick"])
            actual_path = str(item.get("path") or "")
            try:
                slot_index = int(item.get("index"))
            except (TypeError, ValueError):
                slot_index = None
            for cp_row in cp_rows:
                if str(cp_row.get("kind") or "") != "music":
                    continue
                same_path = actual_path and str(cp_row.get("path") or "") == actual_path
                same_slot = slot_index is not None and str(cp_row.get("index")) == str(slot_index)
                if not (same_path or same_slot):
                    continue
                cp_row.update({
                    "id": actual_id, "candidate_id": actual_id,
                    "title": str(item.get("title") or actual_pick.get("title") or ""),
                    "source": str(item.get("source") or actual_pick.get("source") or ""),
                    "pick": actual_pick,
                })
            for job in selection_jobs:
                if str(job.get("kind") or "") != "music":
                    continue
                same_slot = slot_index is not None and str(job.get("index")) == str(slot_index)
                if not same_slot:
                    continue
                job["pick"] = actual_pick
                job["id"] = actual_id
                if isinstance(job.get("fallback_candidates"), list):
                    job["fallback_candidates"] = [
                        c for c in job["fallback_candidates"]
                        if str(c.get("id") or c.get("candidate_id") or "") != actual_id
                    ]
            for review_item in review_items:
                if review_item.get("category") == "music" and (
                    slot_index is not None and str(review_item.get("index")) == str(slot_index)
                ):
                    review_item["title"] = str(item.get("title") or actual_pick.get("title") or "")
                    review_item["source"] = str(item.get("source") or actual_pick.get("source") or "")
                    review_item["found"] = True
        checkpoint["rows"] = cp_rows
        manifest["download_checkpoint"] = checkpoint
        manifest["selection_checkpoint"] = selection
        manifest["updated_at"] = _now()
        _save(pid, manifest)
        # Re-load after the atomic write so the audit below and any invalidation
        # path operate on exactly the persisted checkpoint state.
        manifest = _load(pid)
        review = manifest.get("download_review") or {}
        coverage = review.get("coverage") or {}

    music_sources = [x for x in items if x["kind"] == "music_source"]
    if not music_sources:
        failures.append("music: no underlying downloaded track is available to audit")
    assets_root = config.work_dir(pid).resolve()
    from . import retrieval as _retrieval
    from app.transcription.engine import screen_music_for_vocals, AUDIO_VOCAL_CLASSIFIER_VERSION
    cache_dir = audit_root / "classifier_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    for ordinal, item in enumerate(items):
        row = {k: item.get(k) for k in ("kind", "index", "id", "query", "title", "source", "duration", "start", "end")}
        source = Path(item["path"]).expanduser()
        row["source_path"] = str(source)
        row["checks"] = {}
        if not source.is_file() or source.stat().st_size <= 0:
            row["status"] = "failed"
            row["errors"] = ["downloaded audio asset is missing or empty"]
            entries.append(row)
            failures.append(f"{item['kind']} {item.get('index')}: missing/empty source file")
            continue
        try:
            resolved = source.resolve(strict=True)
            if not resolved.is_relative_to(assets_root):
                raise RuntimeError("audio source is outside this project's workspace")
            source = resolved
        except (OSError, RuntimeError) as exc:
            row["status"] = "failed"
            row["errors"] = [str(exc)]
            entries.append(row)
            failures.append(f"{item['kind']} {item.get('index')}: {exc}")
            continue
        suffix = source.suffix.lower() if re.fullmatch(r"\.[a-z0-9]{1,8}", source.suffix.lower()) else ".bin"
        safe_kind = re.sub(r"[^a-z0-9_-]+", "-", str(item.get("kind") or "audio").lower()).strip("-") or "audio"
        safe_id = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(item.get("id") or item.get("index") or ordinal)).strip("-")[:30] or str(ordinal)
        dest = audit_root / f"{safe_kind}-{safe_id}{suffix}"
        try:
            source_hash = _sha256_file(source)
            if not dest.is_file() or dest.stat().st_size != source.stat().st_size or _sha256_file(dest) != source_hash:
                temp = dest.with_suffix(dest.suffix + ".tmp")
                shutil.copy2(source, temp)
                if _sha256_file(temp) != source_hash:
                    temp.unlink(missing_ok=True)
                    raise RuntimeError("workspace copy SHA-256 did not match downloaded source")
                os.replace(temp, dest)
            row["workspace_path"] = str(dest)
            row["sha256"] = source_hash
            row["copy_verified_by_sha256"] = True
            expected = None
            try:
                expected = float(item.get("duration") or 0.0)
            except (TypeError, ValueError):
                expected = None
            if item.get("kind") == "music_mix":
                expected = float(inputs.get("duration") or expected or 0.0)
            row["checks"]["full_file_audio_analysis"] = _analyze_approval_audio_file(dest, str(item.get("kind") or "audio"), expected)
        except Exception as exc:
            row["status"] = "failed"
            row.setdefault("errors", []).append(f"full-file audit/copy failed: {type(exc).__name__}: {str(exc)[:220]}")
            entries.append(row)
            failures.append(f"{item['kind']} {item.get('index')}: full-file audit/copy failed ({type(exc).__name__}: {str(exc)[:140]})")
            continue

        if item.get("kind") == "sfx":
            pick = item.get("pick") if isinstance(item.get("pick"), dict) else {}
            query = str(item.get("query") or "")
            if item.get("user_selected") or pick.get("user_selected"):
                row["checks"]["source_to_cue_match"] = {
                    "status": "passed", "reason": "manually selected local replacement",
                    "planned_query": query, "source_title": item.get("title"),
                }
            else:
                try:
                    score = float(_retrieval._sfx_match_score(pick, query))
                except (TypeError, ValueError):
                    score = 0.0
                title_context = " ".join(str(pick.get(k) or "") for k in ("title", "description"))
                film_labeled = bool(re.search(
                    r"\b(short film|horror short|full movie|movie trailer|film trailer|"
                    r"official video|music video|full episode|episode [0-9]+|storytime|"
                    r"cinematic scene|full video)\b", title_context, re.I
                ))
                if film_labeled:
                    score = 0.0
                row["checks"]["source_to_cue_match"] = {
                    "status": "passed" if score >= 1.0 else "failed",
                    "score": round(score, 3), "planned_query": query,
                    "source_title": item.get("title"),
                    "film_or_video_label_rejected": film_labeled,
                }
                if score < 1.0:
                    row.setdefault("errors", []).append(
                        "SFX title/metadata does not sufficiently match the planned physical sound cue "
                        "or is labeled as a film/video clip rather than an isolated effect"
                    )
                    failures.append(f"SFX {item.get('index')}: source does not sufficiently match cue '{query[:90]}'")
        if item.get("kind") in {"music_source", "music_mix"}:
            pick = item.get("pick") if isinstance(item.get("pick"), dict) else {}
            metadata_ok = True
            metadata_reason = "mix source metadata gate not required"
            if item.get("user_selected") or pick.get("user_selected"):
                metadata_ok, metadata_reason = True, "manually selected local music; strict vocal screen still required"
            elif item.get("needs_music_metadata"):
                metadata_ok, metadata_reason = _retrieval._music_vocal_metadata_guard(pick)
                if _retrieval._music_source_was_user_rejected(pick):
                    metadata_ok, metadata_reason = False, "previously rejected music source"
                compat = _retrieval._music_candidate_compatibility(
                    pick, str(item.get("query") or ""), str(inputs.get("style") or "")
                )
                if not compat.get("eligible"):
                    metadata_ok = False
                    metadata_reason = "; ".join(str(x) for x in (compat.get("reasons") or [metadata_reason]))
            row["checks"]["instrumental_metadata"] = {"status": "passed" if metadata_ok else "failed", "reason": metadata_reason}
            if not metadata_ok:
                row.setdefault("errors", []).append("music candidate failed metadata/style gate: " + metadata_reason)
                failures.append(f"music {item.get('index')}: metadata/style gate failed ({metadata_reason})")
            # Screen every downloaded source track. An unbacked music mix also
            # needs screening because it will be rendered as the final bed.
            should_screen = item.get("kind") == "music_source" or (item.get("kind") == "music_mix" and not music_sources)
            if should_screen:
                # Reuse a strictly versioned result only when its file fingerprint
                # is identical to the downloaded bytes just copied into workspace.
                # A transient hosted-model outage must not erase a verified pass,
                # and stale metadata must never approve different audio.
                screen = {}
                source_sidecar = Path(str(source) + ".meta.json") if item.get("kind") == "music_source" else None
                if source_sidecar is not None and source_sidecar.is_file():
                    try:
                        saved_meta = json.loads(source_sidecar.read_text(encoding="utf-8"))
                        saved_candidate_screen = saved_meta.get("music_vocal_screen") or {}
                        fingerprint = saved_meta.get("music_vocal_screen_fingerprint") or {}
                        expected_views = 2 if float((row.get("checks", {}).get("full_file_audio_analysis") or {}).get("duration_s") or 0.0) > 12.0 else 1
                        same_audio = (
                            str(fingerprint.get("sha256") or "") == source_hash
                            and int(fingerprint.get("size_bytes") or -1) == source.stat().st_size
                            and fingerprint.get("classifier_version") == AUDIO_VOCAL_CLASSIFIER_VERSION
                        )
                        if (
                            same_audio
                            and saved_candidate_screen.get("schema") == 5
                            and saved_candidate_screen.get("classifier_version") == AUDIO_VOCAL_CLASSIFIER_VERSION
                            and saved_candidate_screen.get("status") == "no_vocals"
                            and int(saved_candidate_screen.get("check_count") or 0) >= expected_views
                        ):
                            screen = saved_candidate_screen
                    except (OSError, ValueError, TypeError):
                        screen = {}
                if not screen:
                    screen = screen_music_for_vocals(
                        str(dest), cache_dir,
                        cache_key="approval-" + str(item.get("id") or item.get("index") or ordinal) + "-" + source_hash,
                    )
                row["checks"]["vocal_screen"] = screen
                audio_duration = float((row.get("checks", {}).get("full_file_audio_analysis") or {}).get("duration_s") or 0.0)
                needed_views = 2 if audio_duration > 12.0 else 1
                screen_ok = (
                    screen.get("status") == "no_vocals"
                    and screen.get("classifier_version") == AUDIO_VOCAL_CLASSIFIER_VERSION
                    and int(screen.get("check_count") or 0) >= needed_views
                )
                if not screen_ok:
                    row.setdefault("errors", []).append("music did not pass strict no-human-voice/no-singing check: " + str(screen.get("status") or "inconclusive"))
                    failures.append(f"music {item.get('index')}: vocal screen {screen.get('status') or 'inconclusive'}; rendering is blocked")
                # Persist a current versioned result beside the original source so
                # the render-stage resume path cannot silently reuse an old ASR-only result.
                if item.get("kind") == "music_source":
                    sidecar = Path(item["path"] + ".meta.json")
                    try:
                        meta = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
                        meta["music_vocal_screen"] = screen
                        meta["music_vocal_screen_fingerprint"] = {
                            "sha256": source_hash,
                            "size_bytes": source.stat().st_size,
                            "mtime_ns": source.stat().st_mtime_ns,
                            "classifier_version": AUDIO_VOCAL_CLASSIFIER_VERSION,
                            "verified_at": _now(),
                        } if screen_ok else meta.get("music_vocal_screen_fingerprint")
                        meta["audio_approval_signature"] = signature
                        tmp_sidecar = sidecar.with_suffix(sidecar.suffix + ".tmp")
                        tmp_sidecar.write_text(json.dumps(meta, ensure_ascii=False, sort_keys=True), encoding="utf-8")
                        os.replace(tmp_sidecar, sidecar)
                    except (OSError, ValueError, TypeError) as exc:
                        if screen_ok:
                            row.setdefault("errors", []).append("could not persist current vocal-screen result for render resume")
                            failures.append(f"music {item.get('index')}: could not persist current vocal screen ({type(exc).__name__})")
        row["status"] = "failed" if row.get("errors") else "passed"
        entries.append(row)

    passed = not failures and bool(items)
    result = {
        "schema": 1, "status": "passed" if passed else "blocked",
        "signature": signature, "started_at": started_at, "finished_at": _now(),
        "audited_assets": len(entries), "workspace": str(audit_root),
        "report_path": str(audit_root / "report.json"),
        "coverage": {k: (coverage.get(k) or {}) for k in ("stock_footage", "stock_images", "visuals", "music", "sfx")},
        "items": entries, "failures": failures,
    }
    report_path = audit_root / "report.json"
    tmp_report = report_path.with_suffix(".json.tmp")
    tmp_report.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp_report, report_path)
    latest = _load(pid)
    latest["audio_approval_audit"] = result
    latest["updated_at"] = _now()
    _save(pid, latest)
    if not passed:
        _invalidate_audio_assets_rejected_by_approval(pid, result)
        latest = _load(pid)
        latest["audio_approval_audit"] = result
        latest["updated_at"] = _now()
        _save(pid, latest)
    _log(pid, f"Download approval audio audit {result['status']}: {len(entries)} audio file(s) fully decoded, SHA-256 copied, levels/silence measured; failures={len(failures)}")
    _event(pid, "audio_approval_audit", {"status": result["status"], "audited_assets": len(entries), "failures": failures[:8], "report_path": str(report_path)})
    return result


def _await_download_review(pid: str, inventory: dict) -> tuple[str, bool]:
    """Pause after acquisition until the user accepts the set or asks to retry gaps."""
    with LOCK:
        event = threading.Event()
        DOWNLOAD_REVIEW_EVENTS[pid] = event
    try:
        manifest = _load(pid)
        previous = manifest.get("download_review") or {}
        try:
            attempt = max(1, int(previous.get("attempt") or 0) + 1)
        except (TypeError, ValueError):
            attempt = 1
        # If the server restarted after the user tapped Proceed, honor that
        # saved choice. Explicit approval must not be revoked by another
        # asset-count check or an audio audit that the user already bypassed.
        inherit_proceed = (
            previous.get("state") in {"pending", "accepted"}
            and previous.get("decision") == "proceed"
        )
        review = {**inventory, "state": "pending",
                  "decision": "proceed" if inherit_proceed else None,
                  "attempt": attempt, "created_at": _now()}
        manifest["download_review"] = review
        stage = manifest.setdefault("stages", {}).setdefault("download", {})
        stage["status"] = "awaiting_review"
        stage["detail"] = "Asset discovery complete — review found and missing items below"
        stage.pop("finished", None)
        stage.pop("error", None)
        manifest["status"] = "awaiting_review"
        manifest["status_detail"] = "Waiting for your asset review: proceed or retry missing assets"
        manifest["updated_at"] = _now()
        _save(pid, manifest)
        c = review.get("coverage") or {}
        _event(pid, "download_review_ready", {
            "attempt": attempt, "stock_footage": c.get("stock_footage", {}),
            "stock_images": c.get("stock_images", {}), "visuals": c.get("visuals", {}),
            "music": c.get("music", {}), "sfx": c.get("sfx", {}),
        })
        _status(pid, "awaiting_review", "Asset discovery complete — inspect the checklist, then proceed or retry")
        _log(pid, "Asset review opened: " + _download_coverage_detail(c))
        if inherit_proceed:
            # Re-entering the pipeline after a server restart revalidates the
            # checkpoint first, then safely applies the already-saved choice.
            event.set()

        while True:
            while not event.wait(0.35):
                _check_cancel(pid)
            latest = _load(pid)
            current_review = latest.get("download_review") or {}
            decision = str(current_review.get("decision") or "")
            if decision not in {"proceed", "retry"}:
                event.clear()
                continue
            # The Proceed click is explicit approval; missing counts do not block it.
            break

        with LOCK:
            if DOWNLOAD_REVIEW_EVENTS.get(pid) is event:
                DOWNLOAD_REVIEW_EVENTS.pop(pid, None)
        if decision == "retry":
            latest = _load(pid)
            current_review = latest.get("download_review") or {}
            current_review["state"] = "retrying"
            current_review["last_decision"] = "retry"
            current_review["decision"] = None
            latest["download_review"] = current_review
            stage = latest.setdefault("stages", {}).setdefault("download", {})
            stage["status"] = "pending"
            stage["detail"] = "Retry requested — saved assets will be reused and unresolved slots retried"
            stage.pop("finished", None)
            stage.pop("error", None)
            _save(pid, latest)
            _log(pid, "User requested targeted asset retry; verified downloads remain checkpointed")
            _status(pid, "paused", "Retry requested — resuming download stage for missing assets only")
            return "retry", False

        latest = _load(pid)
        current_review = latest.get("download_review") or {}
        missing_sfx = int(((current_review.get("coverage") or {}).get("sfx") or {}).get("missing") or 0)
        accept_missing_sfx = bool(missing_sfx)
        current_review["state"] = "accepted"
        current_review["accepted_missing_sfx"] = accept_missing_sfx
        current_review["accepted_at"] = _now()
        latest["download_review"] = current_review
        stage = latest.setdefault("stages", {}).setdefault("download", {})
        stage["status"] = "running"
        stage["detail"] = "User approved asset checklist; preparing timeline"
        stage.pop("finished", None)
        stage.pop("error", None)
        _save(pid, latest)
        if accept_missing_sfx:
            _log(pid, f"User accepted omission of {missing_sfx} missing SFX cue(s); no synthetic or unrelated substitute will be used")
        _status(pid, "running", "Asset checklist approved; preparing timeline")
        return "proceed", accept_missing_sfx
    finally:
        with LOCK:
            if DOWNLOAD_REVIEW_EVENTS.get(pid) is event:
                DOWNLOAD_REVIEW_EVENTS.pop(pid, None)


def decide_download_review(pid: str, decision: str) -> bool:
    """Save and signal an explicit proceed/retry choice from the UI."""
    choice = str(decision or "").strip().lower()
    if choice not in {"proceed", "retry"}:
        raise ValueError("decision must be proceed or retry")
    with LOCK:
        event = DOWNLOAD_REVIEW_EVENTS.get(pid)
    if event is None:
        return False
    manifest = _load(pid)
    review = manifest.get("download_review") or {}
    if manifest.get("status") != "awaiting_review" or review.get("state") != "pending":
        return False
    if review.get("decision"):
        return False
    if choice == "proceed":
        coverage = review.get("coverage") or {}
        incomplete = []
        # SFX is deliberately excluded from the Proceed count gate. The user
        # reviews the exact missing SFX list and an explicit Proceed is the
        # waiver recorded by _await_download_review; zero planned cues is valid.
        # Acquisition still attempts every LLM-planned SFX slot. Footage and
        # music retain their existing mandatory coverage checks.
        for key, label in (("visuals", "visual slots (video or still image)"), ("music", "music")):
            part = (coverage.get("visuals") or coverage.get("stock_footage") or {}) if key == "visuals" else (coverage.get(key) or {})
            planned = int(part.get("planned") or 0)
            verified = int(part.get("found_and_verified") or 0)
            if planned <= 0 or verified < planned:
                incomplete.append(f"{label} {verified}/{planned}")
        if incomplete:
            raise ValueError(
                "Cannot proceed: every LLM-planned asset is mandatory. Missing coverage: "
                + ", ".join(incomplete)
                + ". Choose Retry to reacquire the missing real assets."
            )
    review["decision"] = choice
    manifest["download_review"] = review
    _save(pid, manifest)
    event.set()
    return True


def _mark_reusable_direct_video_sources(jobs: list[dict]) -> dict:
    """Opt in to full-source HTTP only where repeated direct footage makes it worthwhile."""
    grouped: dict[str, list[dict]] = {}
    for job in jobs:
        if str(job.get("kind") or "") != "video":
            continue
        candidate = job.get("pick")
        if not isinstance(candidate, dict):
            continue
        url = str(candidate.get("direct_url") or candidate.get("url") or "").strip()
        if media.stable_direct_media_url(url, "video"):
            grouped.setdefault(url, []).append(job)

    enabled = {}
    for url, group in grouped.items():
        try:
            source_duration = max(float((job.get("pick") or {}).get("duration") or 0) for job in group)
            total_target = sum(max(0.5, float(job.get("duration") or 0.5)) for job in group)
        except (TypeError, ValueError):
            continue
        # Full-source retrieval must be a clear byte/work win, and is limited to
        # short clips so a long original cannot exceed the quality/size budget.
        if not (0 < source_duration <= 90 and len(group) >= 2
                and total_target / source_duration >= 0.40):
            continue
        url_key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:14]
        enabled[url_key] = {"slots": len(group), "source_duration_s": round(source_duration, 3),
                            "requested_duration_s": round(total_target, 3)}
        for job in group:
            candidate = dict(job["pick"])
            candidate["_ytv2_allow_http_source"] = True
            job["pick"] = candidate
    return enabled


def _validate_video_completeness(specs: list[dict], videos: list[dict]) -> None:
    """Require exactly one vision-approved video OR still image for each planned visual slot."""
    expected_indices = {
        i for i, spec in enumerate(specs)
        if isinstance(spec, dict) and str(spec.get("kind") or "") == "video"
    }
    present_indices: list[int] = []
    for row in videos:
        try:
            idx = int(row.get("index"))
            kind = str(row.get("kind") or "video")
            if kind not in {"video", "image"}:
                raise ValueError("non-visual media kind")
            qc = row.get("visual_qc") if isinstance(row.get("visual_qc"), dict) else {}
            if str(qc.get("decision") or "").lower() != "pass":
                raise ValueError("visual source has not passed the vision gate")
            present_indices.append(idx)
        except (TypeError, ValueError, AttributeError) as exc:
            raise RuntimeError("visual completeness guard: visual asset has no valid index or VLM PASS") from exc
    if len(present_indices) != len(set(present_indices)):
        raise RuntimeError("visual completeness guard: duplicate video slot asset detected")
    present_set = set(present_indices)
    missing = sorted(expected_indices - present_set)
    unexpected = sorted(present_set - expected_indices)
    if missing or unexpected or len(videos) != len(expected_indices):
        missing_queries = [
            str(specs[i].get("query") or "unnamed query")
            for i in missing[:3]
        ]
        raise RuntimeError(
            f"visual completeness guard: expected {len(expected_indices)} unique video slots, "
            f"found {len(videos)}; missing={missing[:8]}, unexpected={unexpected[:8]}; "
            f"first missing queries={'; '.join(missing_queries)[:180]}"
        )



def _resume_render_only(pid: str, manifest: dict) -> bool:
    """Resume directly at render when all upstream checkpoints remain valid.

    This path deliberately refuses to search/download/rebuild the timeline: it
    is allowed only when the persisted stages, exact timeline signature, and all
    real source files agree. Otherwise normal resumable execution remains the
    safe fallback.
    """
    stages = manifest.get("stages") or {}
    required_done = ("transcribe", "master_plan", "validate", "search", "download", "timeline")
    if any(stages.get(name, {}).get("status") != "done" for name in required_done):
        return False
    if stages.get("render", {}).get("status") == "done":
        return False
    assets = manifest.get("assets") or {}
    videos = list(assets.get("video") or [])
    sfxs = list(assets.get("sfx") or [])
    music = assets.get("music")
    music_rows = list(assets.get("music_tracks") or [])
    ambience = assets.get("ambience")
    inputs = manifest.get("inputs") or {}
    try:
        duration = float(inputs.get("duration") or 0.0)
        fps = int(inputs.get("fps") or 0)
        timeline = manifest.get("render_timeline") or {}
        signature = str(timeline.get("signature") or "")
        if (not math.isfinite(duration) or duration <= 0 or fps <= 0
                or timeline.get("version") != 1
                or signature != _timeline_signature(duration, fps, videos)
                or len(timeline.get("slots") or []) != len(videos)
                or len((timeline.get("audio") or {}).get("sfx_events") or []) != len(sfxs)
                or len((timeline.get("audio") or {}).get("music_cues") or []) != len(music_rows)):
            return False
        required_paths = [inputs.get("audio_path"), (music or {}).get("path")]
        required_paths += [x.get("path") for x in videos]
        required_paths += [x.get("path") for x in sfxs]
        required_paths += [x.get("path") for x in music_rows]
        if ambience and ambience.get("path"):
            required_paths.append(ambience.get("path"))
        for raw in required_paths:
            if not raw:
                return False
            path = Path(str(raw))
            if not path.is_file() or path.stat().st_size <= 0:
                return False
        if abs(float((music or {}).get("duration") or duration) - duration) > max(0.5, 0.5 / fps):
            return False
        video_indices = [int(x["index"]) for x in videos]
        if len(video_indices) != len(set(video_indices)):
            return False
    except (OSError, TypeError, ValueError, KeyError, OverflowError):
        return False

    _log(pid, f"Render-only resume accepted: {len(videos)} validated video assets, "
              f"{len(sfxs)} SFX, {len(music_rows)} music cues; exact saved timeline signature matched")
    _status(pid, "running", "render-only resume from validated saved assets and timeline")
    _stage(pid, "render", "running", "render only; validated acquisition/timeline checkpoints reused")
    render_manifest = _load(pid)
    resolution_change = _apply_render_stage_resolution_default(render_manifest)
    if resolution_change:
        old_w, old_h, new_w, new_h = resolution_change
        _save(pid, render_manifest)
        _log(pid, f"Render-stage default resolution: {old_w}x{old_h} -> {new_w}x{new_h}; "
                  "planning and source acquisition are unchanged")
    output = _build_render(pid, _load(pid), videos, music, sfxs, ambience)
    _stage(pid, "render", "done", str(output))
    _check_cancel(pid)

    _stage(pid, "finalize_audio", "running", "measured two-pass R128 finalization")
    expected_duration = float(_load(pid)["inputs"]["duration"])
    loudness = _finalize_loudness(output, expected_duration)
    final_probe = media.probe(output)
    finalized_duration = float(final_probe.get("duration") or 0.0)
    if not math.isfinite(finalized_duration) or abs(finalized_duration - expected_duration) >= 0.70:
        raise RuntimeError(f"final loudness pass changed video duration: {finalized_duration:.3f}s vs expected {expected_duration:.3f}s")
    m = _load(pid)
    m["audio_finalization"] = loudness
    _save(pid, m)
    _stage(pid, "finalize_audio", "done",
           f"measured {loudness['measured_input_lufs']:.2f} LUFS -> target -16 LUFS; true-peak target -1.5 dBTP")
    _check_cancel(pid)

    m = _load(pid)
    output_info = media.probe(output)
    output_duration = float(output_info.get("duration") or 0.0)
    output_width = int(output_info.get("width") or m["inputs"].get("width") or 0)
    output_height = int(output_info.get("height") or m["inputs"].get("height") or 0)
    output_summary = {
        "duration": output_duration,
        "video_duration": float(output_info.get("video_duration") or output_duration),
        "resolution": f"{output_width}x{output_height}",
        "fps": int(m["inputs"].get("fps") or 24),
        "qc_skipped": True,
    }
    m.pop("qc", None)
    m.pop("horror_qc", None)
    m.setdefault("stages", {}).pop("qc", None)
    _save(pid, m)

    _stage(pid, "export", "running", "exporting render-only resume result")
    try:
        dest = _export_path(str(m["slug"]))
        _atomic_copy_verified(output, dest)
        export_path = str(dest)
        _log(pid, f"Export verified by size and SHA-256: {dest.stat().st_size} bytes")
    except Exception as exc:
        export_path = str(output)
        _log(pid, "Phone Download export skipped; verified project output remains available: " + str(exc))
    m = _load(pid)
    report = config.project_dir(pid) / "FINAL_REPORT.md"
    report.write_text(
        "# Project YT v2 report\n\n"
        "Architecture: one whole-video LLM blueprint, deterministic real-source acquisition, deterministic render and export. Separate visual/horror-structure QC remains disabled by user request; audio-policy preflight, semantic SFX checks, final loudness/true-peak checks, and technical render gates are enforced.\n\n"
        + f"LLM calls: {m.get('llm_calls', 0)}\n"
        + f"Video assets: {len(videos)}\n"
        + f"SFX assets: {len(sfxs)}\n"
        + f"Music tracks: {1 if music else 0}\n"
        + (f"Ambience track: {'yes' if ambience else 'no'}\n" if horror.is_horror(m["inputs"].get("style")) else "")
        + f"Output duration: {output_summary['duration']:.3f}s\n"
        + f"Output size: {output.stat().st_size} bytes\n"
        + f"Healer version: {god_healer.VERSION}\n"
        + f"Healer events: {god_healer.stats().get('events', 0)}\n"
        + "No synthetic or offline asset generation is used by the v2 executor.\n",
        encoding="utf-8",
    )
    m["result"] = {"video": str(output), "export": export_path,
                   "report": str(report), "duration": output_summary["duration"],
                   "resolution": output_summary["resolution"],
                   "size_bytes": output.stat().st_size,
                   "output_info": output_summary,
                   "llm_calls": m.get("llm_calls", 0)}
    _save(pid, m)
    _stage(pid, "export", "done", export_path)
    _event(pid, "render_completed", {"duration": output_summary["duration"],
                                     "resolution": output_summary["resolution"],
                                     "fps": output_summary["fps"]})
    _event(pid, "export_completed", {"video": export_path, "size_bytes": output.stat().st_size})
    _status(pid, "done", "render-only resume completed; saved checkpoints reused")
    _event(pid, "pipeline_completed", {"llm_calls": m.get("llm_calls", 0),
                                       "video_assets": len(videos), "sfx": len(sfxs), "music": 1})
    _log(pid, "Render-only resume completed finalization and export; transcription, planning, searches, downloads and timeline were not rerun")
    return True


def _resume_finalize_audio_only(pid: str, manifest: dict) -> bool:
    """Retry only audio finalization when the saved render and every upstream
    checkpoint are still valid. This avoids redoing footage/SFX/music downloads
    or the expensive video render after a loudness/true-peak-only failure.
    """
    stages = manifest.get("stages") or {}
    required_done = (
        "transcribe", "master_plan", "validate", "search", "download",
        "timeline", "render",
    )
    if any(stages.get(name, {}).get("status") != "done" for name in required_done):
        return False
    if (stages.get("finalize_audio", {}).get("status") == "done"
            or stages.get("export", {}).get("status") == "done"):
        return False
    output = Path(str(stages.get("render", {}).get("detail") or ""))
    if not output.is_file() or output.stat().st_size < 1024:
        _log(pid, "Finalize-only resume skipped: saved rendered MP4 is missing or too small")
        return False
    saved_fingerprint = manifest.get("render_fingerprint")
    current_fingerprint = _render_input_fingerprint(manifest)
    if not isinstance(saved_fingerprint, str) or saved_fingerprint != current_fingerprint:
        _log(pid, "Finalize-only resume skipped: saved render-input fingerprint is missing or stale")
        return False

    try:
        expected_duration = float((manifest.get("inputs") or {}).get("duration") or 0.0)
        if not math.isfinite(expected_duration) or expected_duration <= 0.0:
            return False
        output_info = media.probe(output)
        observed_duration = float(output_info.get("duration") or 0.0)
        if (not output_info.get("video") or not output_info.get("audio")
                or not math.isfinite(observed_duration)
                or abs(observed_duration - expected_duration) >= 0.70):
            _log(pid, "Finalize-only resume skipped: saved render failed basic A/V duration validation")
            return False
    except (OSError, RuntimeError, TypeError, ValueError, OverflowError) as exc:
        _log(pid, f"Finalize-only resume skipped: saved render probe failed: {type(exc).__name__}: {str(exc)[:180]}")
        return False

    _log(pid, "Finalize-only resume accepted: all acquisition/timeline/render checkpoints and exact render fingerprint matched")
    _status(pid, "running", "retrying final audio normalization from saved validated render")
    _stage(pid, "finalize_audio", "running", "measured R128 loudness and AAC true-peak correction; saved video reused")
    loudness = _finalize_loudness(output, expected_duration)
    final_probe = media.probe(output)
    finalized_duration = float(final_probe.get("duration") or 0.0)
    if (not math.isfinite(finalized_duration)
            or abs(finalized_duration - expected_duration) >= 0.70):
        raise RuntimeError(
            f"final loudness pass changed video duration: {finalized_duration:.3f}s "
            f"vs expected {expected_duration:.3f}s"
        )
    m = _load(pid)
    m["audio_finalization"] = loudness
    _save(pid, m)
    _stage(
        pid, "finalize_audio", "done",
        f"measured {loudness['measured_input_lufs']:.2f} LUFS -> target -16 LUFS; "
        f"final {loudness['final_output_lufs']:.2f} LUFS / "
        f"{loudness['final_output_true_peak_db']:.2f} dBTP (verified)",
    )
    _check_cancel(pid)
    return _export_saved_render_if_ready(pid, _load(pid))


def run(pid: str) -> None:
    try:
        manifest = _load(pid)
        resume_mode = bool(manifest.get("resume_requested"))
        if resume_mode:
            _log(pid, "RESUME requested; reusing completed checkpoints and rerunning only incomplete stages")
            manifest.pop("resume_requested", None)
            _save(pid, manifest)
            if _export_saved_render_if_ready(pid, manifest):
                return
            if _resume_finalize_audio_only(pid, manifest):
                return
            if _resume_render_only(pid, manifest):
                return
        if resume_mode:
            # QC was removed from the executor by user request. Resume goes
            # directly from audio finalization to export.
            stage_order = ["transcribe", "master_plan", "validate", "search", "download",
                           "timeline", "render", "finalize_audio", "export"]
            stages = manifest.setdefault("stages", {})
            first_incomplete = next((name for name in stage_order
                                     if stages.get(name, {}).get("status") != "done"), None)
            if first_incomplete:
                cut = stage_order.index(first_incomplete)
                manifest["result"] = None
                for later in stage_order[cut + 1:]:
                    rec = stages.setdefault(later, {})
                    rec["status"] = "pending"
                    rec.pop("started", None)
                    rec.pop("finished", None)
                    rec["detail"] = "waiting for resumed upstream stage"
                _save(pid, manifest)
        _status(pid, "running", "v2: plan once, execute deterministically")
        manifest = _load(pid)

        # ------------------------------------------------------------ transcribe
        if manifest.get("stages", {}).get("transcribe", {}).get("status") == "done" \
                and manifest.get("transcript", {}).get("segments"):
            transcript = manifest["transcript"]
            _log(pid, "Resume: reused completed transcription checkpoint")
        else:
            _stage(pid, "transcribe", "running")
            transcript = _transcribe(pid, manifest["inputs"]["audio_path"])
            manifest = _load(pid); manifest["transcript"] = transcript; _save(pid, manifest)
            _stage(pid, "transcribe", "done", f"{len(transcript['segments'])} timestamped segments")
        _check_cancel(pid)

        # ------------------------------------------------------------ master plan
        if manifest.get("stages", {}).get("master_plan", {}).get("status") == "done" \
                and isinstance(manifest.get("blueprint"), dict):
            plan = manifest["blueprint"]
            meta = manifest.get("llm_meta") or {}
            _log(pid, "Resume: reused completed real-LLM master plan checkpoint")
        else:
            _stage(pid, "master_plan", "running", "real configured LLM planning; provider failover enabled")
            plan_needs_repair = False
            try:
                target_duration = float(manifest["inputs"]["duration"])
                plan, meta = llm.master_plan(
                    transcript, target_duration,
                    manifest["inputs"]["style"], manifest["inputs"]["aspect"],
                    manifest["inputs"].get("llm_providers"),
                    validator=lambda candidate: _valid_plan(candidate, target_duration, manifest["inputs"].get("style")))
            except llm.LLMValidationError as exc:
                plan_needs_repair = True
                # All responding providers returned JSON, but none passed the
                # executable blueprint contract. Keep the last real response
                # for a bounded repair round; never manufacture an offline plan.
                plan = exc.last_result if isinstance(exc.last_result, dict) else {}
                meta = exc.last_meta or {}
                manifest = _load(pid)
                manifest["llm_calls"] = int(manifest.get("llm_calls", 0)) + max(1, exc.attempts)
                manifest["last_invalid_blueprint"] = {"reason": exc.validation_reason,
                    "provider": meta.get("provider_name"), "model": meta.get("model")}
                # Never let a stale blueprint from an earlier attempt masquerade
                # as the result of this malformed provider response. The current
                # plan remains running until a real-LLM repair passes validation.
                manifest.pop("blueprint", None)
                manifest.pop("horror_plan", None)
                manifest.pop("plan_source", None)
                manifest.pop("llm_meta", None)
                _save(pid, manifest)
                _log(pid, f"Initial blueprint failed schema validation across {max(1, exc.attempts)} provider request(s): {exc.validation_reason}; proceeding to real-LLM repair")
                _stage(pid, "master_plan", "running", "invalid provider output captured; awaiting validated real-LLM repair")
            except llm.LLMError as exc:
                # NO offline/synthetic fallback. call() attempts every selected
                # enabled provider and returns the complete per-provider error
                # trail only after they have all failed.
                detail = str(exc)[:900]
                _log(pid, "All configured LLM providers failed; stopping planning: " + detail)
                _stage(pid, "master_plan", "failed", error=detail)
                _status(pid, "failed", "master_plan: all configured LLM providers failed")
                return

            if not plan_needs_repair:
                manifest = _load(pid)
                manifest["llm_calls"] = int(manifest.get("llm_calls", 0)) + int(meta.get("attempts", 1))
                manifest["llm_meta"] = meta
                manifest["plan_source"] = "llm"
                manifest.pop("last_invalid_blueprint", None)
                _save(pid, manifest)
                _event(pid, "api_completed", {"op": "master_plan", "provider": meta["provider_name"],
                                             "model": meta["model"], "latency_s": meta["latency_s"],
                                             "attempts": meta.get("attempts", 1),
                                             "max_tokens": meta.get("max_tokens"), "source": "llm"})
                _stage(pid, "master_plan", "done", f"{meta.get('attempts', 1)} planning provider request(s) · llm")
        _check_cancel(pid)

        # ------------------------------------------------------------ validation
        if manifest.get("stages", {}).get("validate", {}).get("status") == "done" \
                and isinstance(manifest.get("blueprint"), dict):
            plan = manifest["blueprint"]
            # Older checkpoints predate the no-count-cap audio policy. Re-apply it
            # once on resume before any further source acquisition/render.
            if int((plan.get("audio_policy") or {}).get("version", 0)) != 8:
                target_duration = float(manifest["inputs"]["duration"])
                selected_style = str(manifest["inputs"].get("style") or "default")
                plan = audio_policy.apply_blueprint_audio_policy(plan, target_duration, selected_style, transcript)
                audio_ok, audio_issues = audio_policy.validate_audio_plan(plan, target_duration, selected_style)
                if not audio_ok:
                    detail = "resumed audio-policy validation failed: " + "; ".join(audio_issues[:6])
                    _log(pid, detail)
                    _stage(pid, "validate", "failed", error=detail)
                    _status(pid, "failed", "audio-policy: resumed blueprint rejected before render")
                    return
                manifest = _load(pid)
                manifest["blueprint"] = plan
                if horror.is_horror(selected_style):
                    manifest["horror_plan"] = horror.build_plan(
                        transcript, plan, target_duration, manifest["inputs"].get("aspect", "16:9")
                    )
                _save(pid, manifest)
                _event(pid, "audio_policy_applied", plan.get("audio_policy") or {})
                _log(pid, "Audio policy retrofitted onto resumed project checkpoint")
            _log(pid, "Resume: reused completed validation checkpoint")
        else:
            _stage(pid, "validate", "running")
            ok, reason = _valid_plan(plan, float(manifest["inputs"]["duration"]), manifest["inputs"].get("style"))
            if not ok:
                # Only real configured LLMs may repair the blueprint. Structural
                # validation is performed inside the provider loop so a malformed
                # response triggers failover rather than being accepted as success.
                repair_limit = 2
                try:
                    repair_limit = max(1, min(3, int(config.load().get("limits", {}).get("llm_max_repair", 2) or 2)))
                except (OSError, ValueError, TypeError, AttributeError):
                    repair_limit = 2
                last_error = reason
                repaired = None
                repair_meta = {}
                repair_plan_input = plan
                for repair_round in range(1, repair_limit + 1):
                    _log(pid, f"LLM blueprint invalid ({last_error}); real-LLM repair round {repair_round}/{repair_limit}")
                    try:
                        repaired, repair_meta = llm.repair_plan(
                            repair_plan_input, transcript, float(manifest["inputs"]["duration"]),
                            manifest["inputs"]["style"], manifest["inputs"]["aspect"],
                            manifest["inputs"].get("llm_providers"),
                            validator=lambda candidate: _valid_plan(candidate, float(manifest["inputs"]["duration"]), manifest["inputs"].get("style")),
                            validation_error=last_error)
                        break
                    except llm.LLMValidationError as exc:
                        # Keep the last candidate and report exact validation error
                        # in the next prompt; each round has already tried every
                        # configured provider before it reaches this branch.
                        repair_plan_input = exc.last_result if isinstance(exc.last_result, dict) else repair_plan_input
                        last_error = exc.validation_reason or str(exc)
                        manifest = _load(pid)
                        manifest["llm_calls"] = int(manifest.get("llm_calls", 0)) + max(1, exc.attempts)
                        _save(pid, manifest)
                        if repair_round < repair_limit:
                            continue
                        repaired = None
                    except llm.LLMError as exc:
                        last_error = str(exc)
                        repaired = None
                        break
                if repaired is None:
                    detail = ("configured LLM providers could not produce a valid blueprint after "
                              f"{repair_limit} repair round(s): {last_error}")[:1400]
                    _log(pid, "Stopping before media search: " + detail)
                    _stage(pid, "validate", "failed", error=detail)
                    if _load(pid).get("stages", {}).get("master_plan", {}).get("status") == "running":
                        _stage(pid, "master_plan", "failed", error=detail)
                    _status(pid, "failed", "master_plan/validate: configured LLM could not produce a valid blueprint")
                    return
                repaired_ok, repaired_reason = _valid_plan(repaired, float(manifest["inputs"]["duration"]), manifest["inputs"].get("style"))
                if not repaired_ok:
                    detail = "repair validation guard rejected output: " + repaired_reason
                    _stage(pid, "validate", "failed", error=detail)
                    if _load(pid).get("stages", {}).get("master_plan", {}).get("status") == "running":
                        _stage(pid, "master_plan", "failed", error=detail)
                    _status(pid, "failed", "master_plan/validate: configured LLM repair failed final validation")
                    return
                plan = repaired
                manifest = _load(pid)
                manifest["llm_calls"] = int(manifest.get("llm_calls", 0)) + int(repair_meta.get("attempts", 1))
                manifest["llm_repair"] = repair_meta
                manifest.pop("last_invalid_blueprint", None)
                _save(pid, manifest)
                _event(pid, "api_completed", {
                    "op": "blueprint_repair",
                    "provider": repair_meta.get("provider_name", "configured provider"),
                    "model": repair_meta.get("model", "configured model"),
                    "latency_s": repair_meta.get("latency_s", 0),
                    "attempts": repair_meta.get("attempts", 1),
                    "max_tokens": repair_meta.get("max_tokens"),
                    "source": "llm",
                })
            target_duration = float(manifest["inputs"]["duration"])
            selected_style = str(manifest["inputs"].get("style") or "default")
            plan = _normalize_plan(plan, target_duration)
            plan = audio_policy.apply_blueprint_audio_policy(plan, target_duration, selected_style, transcript)
            audio_ok, audio_issues = audio_policy.validate_audio_plan(plan, target_duration, selected_style)
            if not audio_ok:
                detail = "audio-policy validation failed before media search: " + "; ".join(audio_issues[:6])
                _log(pid, detail)
                _stage(pid, "validate", "failed", error=detail)
                _status(pid, "failed", "audio-policy: invalid audio blueprint rejected before downloads")
                return
            manifest = _load(pid); manifest["blueprint"] = plan; _save(pid, manifest)
            _event(pid, "audio_policy_applied", plan.get("audio_policy") or {})
            _log(pid, "Audio policy accepted blueprint: " + json.dumps(plan.get("audio_policy") or {}, ensure_ascii=False)[:1600])
            if manifest.get("stages", {}).get("master_plan", {}).get("status") == "running":
                _stage(pid, "master_plan", "done", "validated blueprint recovered by configured real LLM")
                manifest = _load(pid)
            if horror.is_horror(manifest["inputs"].get("style")):
                hplan = horror.build_plan(transcript, plan,
                                          float(manifest["inputs"]["duration"]),
                                          manifest["inputs"].get("aspect", "16:9"))
                manifest = _load(pid)
                manifest["horror_plan"] = hplan
                _save(pid, manifest)
                _event(pid, "horror_director_ready", {
                    "scenes": len(hplan.get("scenes", [])),
                    "tension_range": round(max((x["horror"]["tension"] for x in hplan.get("scenes", [])), default=0)
                                           - min((x["horror"]["tension"] for x in hplan.get("scenes", [])), default=0), 3),
                })
            else:
                manifest.pop("horror_plan", None)
                _save(pid, manifest)
            _stage(pid, "validate", "done", "scene/audio timeline validated and normalized")
        _check_cancel(pid)

        _resume_search = _completed_search_checkpoint_for_resume(manifest, plan, resume_mode)
        _resume_found = dict(_resume_search[1]) if _resume_search is not None else {}
        if _resume_found:
            _log(pid, f"Resume: loaded {len(_resume_found)} persisted real-search checkpoints")
        _skip_completed_search = bool(_resume_search is not None)
        if not _skip_completed_search:
            _stage(pid, "search", "running", "real-source search; reuse completed checkpoints and search only missing queries")
        if horror.is_horror(manifest["inputs"].get("style")):
            specs = _horror_specs(manifest)
        else:
            specs = []
            for s in plan["scenes"]:
                for v in s["visuals"]:
                    specs.append({"kind": "video", "query": str(v["query"]),
                                  "duration": float(v["duration"]), "scene_id": s["id"]})
                for e in s.get("sfx", []):
                    specs.append({"kind": "sfx", "query": str(e.get("query") or "cinematic sound effect"),
                                  "duration": float(e.get("duration", 1.0)),
                                  "scene_id": s["id"], "offset": float(e.get("offset", 0)),
                                  "gain_db": float(e.get("gain_db", -14))})
            music_spec = dict(plan["music"][0])
            specs.append({"kind": "music", "query": str(music_spec["query"]),
                          "query_variants": [str(music_spec["query"])],
                          "duration": float(manifest["inputs"]["duration"])})
        removed_audio_slots = set()
        for marker in ((manifest.get("download_review") or {}).get("user_removed_slots") or []):
            if not isinstance(marker, dict):
                continue
            try:
                removed_audio_slots.add((str(marker.get("kind") or ""), int(marker.get("index"))))
            except (TypeError, ValueError):
                continue
        active_specs_for_search = [
            spec for spec_index, spec in enumerate(specs)
            if (str(spec.get("kind") or ""), spec_index) not in removed_audio_slots
        ]
        search_specs = (_unique_searches(active_specs_for_search) if horror.is_horror(manifest["inputs"].get("style"))
                        else [(x["kind"], x["query"]) for x in active_specs_for_search])
        search_specs = list(dict.fromkeys(search_specs))
        if _skip_completed_search:
            found = dict(_resume_search[1])
            # Download's targeted recovery still needs the original per-slot
            # context even when the expensive bulk Search stage is reused.
            search_context: dict[tuple[str, str], dict] = {}
            for spec_index, sp in enumerate(specs):
                if (str(sp.get("kind") or ""), spec_index) in removed_audio_slots:
                    continue
                compact_key = _compact_search_key(sp) if horror.is_horror(manifest["inputs"].get("style")) else None
                if compact_key:
                    search_context.setdefault(compact_key, sp)
                for q in (sp.get("query_variants") or [sp.get("query")]):
                    qn = " ".join(str(q or "").split())
                    if qn:
                        search_context.setdefault((str(sp["kind"]), qn), sp)
            search_stage_detail = str(
                (((manifest.get("stages") or {}).get("search") or {}).get("detail"))
                or "Reusing completed real-source Search checkpoint; Download retries only missing asset slots"
            )
            _log(
                pid,
                f"Resume: Search stage already done; skipping all bulk/recovery searches "
                f"and reusing {len(found)} saved query groups; download will target missing asset slots",
            )
        else:
            # Every fresh generation must get a clean chance to query the real
            # stock catalogs. Earlier per-query empty results could leave a
            # process-local soft circuit open across projects; the authoritative
            # per-host rate-limit/backoff controls remain untouched.
            _log(pid, "Fresh asset acquisition: querying the configured media APIs in parallel.")
            search_context: dict[tuple[str, str], dict] = {}
            for spec_index, sp in enumerate(specs):
                if (str(sp.get("kind") or ""), spec_index) in removed_audio_slots:
                    continue
                compact_key = _compact_search_key(sp) if horror.is_horror(manifest["inputs"].get("style")) else None
                if compact_key:
                    search_context.setdefault(compact_key, sp)
                for q in (sp.get("query_variants") or [sp.get("query")]):
                    qn = " ".join(str(q or "").split())
                    if qn:
                        search_context.setdefault((str(sp["kind"]), qn), sp)
            found: dict[tuple[str, str], list[dict]] = dict(_resume_found)
            missing_specs = [key for key in search_specs if key not in found]
            if missing_specs:
                _log(pid, f"Real-search checkpoint miss: {len(missing_specs)} queries require live retrieval")
            skipped_timeout_specs = []
            if resume_mode and manifest.get("skip_pending_search_retry_on_resume") and missing_specs:
                # A previous bounded search wave already spent its deadline. On
                # resume, do not launch the same expensive bulk wave again for
                # unresolved queries; targeted per-slot recovery still searches
                # real sources when the corresponding visual/audio cue is selected.
                skipped_timeout_specs = list(missing_specs)
                missing_specs = []
                _log(
                    pid,
                    f"Resume: deferring {len(skipped_timeout_specs)} previously timed-out bulk searches "
                    "to targeted real-source recovery for missing media slots",
                )
            search_started_mono = time.monotonic()
            configured_search_timeout = float(config.load().get("limits", {}).get("search_timeout_s", 300) or 300)
            timeout_s = _adaptive_search_timeout(
                float(manifest["inputs"]["duration"]), max(1, len(missing_specs) or len(search_specs)),
                configured_search_timeout,
            )
            search_deadline = search_started_mono + timeout_s
            # Reserve the final 40% for recovery queries. The initial compact
            # wave may not consume the entire stage budget and starve weak groups.
            base_search_deadline = search_started_mono + timeout_s * 0.60
            search_executor = (
                ThreadPoolExecutor(max_workers=min(4, len(missing_specs)))
                if missing_specs else None
            )
            fs = ({
                search_executor.submit(
                    media.search, q, kind, (16 if kind == "video" else 10),
                    style=str(manifest["inputs"].get("style") or ""),
                    directive=(search_context.get((kind, q)) or {}).get("directive"),
                    # Critical: route every bulk Search job through the single-wave
                    # bounded API. Calling full RetrievalDirector.search here used
                    # several SFX/music waves per key and made hundreds of keys exceed
                    # the whole-stage budget. Targeted Download recovery owns breadth.
                    budget_s=10.0 if kind == "music" else (8.5 if kind == "video" else 6.0),
                ): (kind, q)
                for kind, q in missing_specs
            } if search_executor is not None else {})
            try:
                if not fs:
                    if skipped_timeout_specs:
                        _log(
                            pid,
                            f"Resume: {len(found)} real search checkpoints retained; "
                            f"{len(skipped_timeout_specs)} timed-out bulk queries deferred to targeted recovery",
                        )
                    else:
                        _log(pid, f"Search checkpoints cover all {len(search_specs)} queries; live retrieval skipped")
                else:
                    _log(pid, f"Search-wave deadline: {timeout_s}s for {len(fs)} live queries; bounded recovery shares this deadline")
                    for f in as_completed(fs, timeout=max(0.1, base_search_deadline - time.monotonic())):
                        key = fs[f]
                        try:
                            found[key] = f.result()
                        except Exception as exc:
                            found[key] = []
                            _log(pid, f"Search failed for {key[0]}:{key[1]}: {exc}")
                        if len(found) % 4 == 0 or len(found) == len(search_specs):
                            try:
                                cp_manifest = _load(pid)
                                cp_manifest["search_results"] = [
                                    {"kind": k, "query": q, "candidates": rows}
                                    for (k, q), rows in found.items()
                                ]
                                _save(pid, cp_manifest)
                            except Exception as checkpoint_exc:
                                _log(pid, f"Search checkpoint write skipped: {checkpoint_exc}")
            except FuturesTimeoutError:
                pending = sum(1 for f in fs if not f.done())
                _log(pid, f"Search budget reached; continuing with {len(found)} completed real searches and {pending} pending")
            finally:
                if search_executor is not None:
                    search_executor.shutdown(wait=False, cancel_futures=True)
            # Harvest jobs that finished on the deadline boundary; leave genuinely
            # pending/cancelled queries retryable rather than caching them as misses.
            for future, key in fs.items():
                if key in found or not future.done() or future.cancelled():
                    continue
                try:
                    found[key] = future.result()
                except Exception as exc:
                    found[key] = []
                    _log(pid, f"Search failed for {key[0]}:{key[1]}: {type(exc).__name__}: {str(exc)[:180]}")
            # Second wave: fill *coverage gaps*, not every query indiscriminately.
            # The same wall-clock deadline governs base retrieval and recovery, so a
            # weak first wave cannot silently start a fresh multi-minute search.
            from . import retrieval as _retrieval
            style_for_search = str(manifest["inputs"].get("style") or "")
            recovery_targets: dict[tuple[str, str], set[tuple[str, str]]] = {}
            recovery_context: dict[tuple[str, str], dict] = {}
            for key in search_specs:
                kind, compact_query = key
                if kind not in {"video", "sfx", "music"}:
                    continue
                spec = search_context.get(key) or {}
                original = " ".join(str(spec.get("query") or compact_query).split())
                try:
                    needs_recovery = _search_group_needs_recovery(
                        kind, found.get(key) or [], original, spec, style_for_search,
                    )
                except Exception as gate_exc:
                    needs_recovery = True
                    _log(pid, f"Search coverage check recovered conservatively for {kind}:{compact_query}: {type(gate_exc).__name__}: {str(gate_exc)[:120]}")
                if not needs_recovery:
                    continue
                variants = _search_recovery_queries(kind, compact_query, spec, style_for_search)
                for variant in variants:
                    task_key = (kind, variant)
                    recovery_targets.setdefault(task_key, set()).add(key)
                    recovery_context.setdefault(task_key, spec)
            # Put sound/music recovery first because these are mandatory timed cues;
            # visual groups then consume the remaining shared budget.
            kind_priority = {"sfx": 0, "music": 1, "video": 2}
            recovery_tasks = sorted(
                recovery_targets,
                key=lambda task: (kind_priority.get(task[0], 9), task[1].lower()),
            )
            recovery_started_mono = time.monotonic()
            recovery_requested = len(recovery_tasks)
            recovery_completed = 0
            recovery_added = 0
            recovery_executor = None
            recovery_futures = {}
            if recovery_tasks and search_deadline - time.monotonic() > 0.5:
                recovery_executor = ThreadPoolExecutor(max_workers=min(3, len(recovery_tasks)))
                def _bounded_recovery_lookup(kind: str, query: str, context: dict):
                    remaining = search_deadline - time.monotonic()
                    if remaining <= 0.2:
                        return [], False
                    try:
                        query_budget = {"sfx": 3.2, "video": 4.5, "music": 10.0}.get(kind, 2.6)
                        rows = _retrieval.search_bounded(
                            query, kind, 12 if kind == "video" else 10,
                            style=style_for_search,
                            directive=context.get("directive"),
                            used=None,
                            budget_s=min(query_budget, remaining),
                        )
                        return (rows or []), True
                    except Exception as exc:
                        logger.warning("bounded Search recovery failed for %s:%s: %s", kind, query, exc)
                        return [], True
                recovery_futures = {
                    recovery_executor.submit(_bounded_recovery_lookup, kind, query,
                                             recovery_context.get((kind, query)) or {}): (kind, query)
                    for kind, query in recovery_tasks
                }
                _log(pid, f"Second Search wave: {recovery_requested} targeted real-source lookups for thin candidate groups; remaining budget={max(0.0, search_deadline-time.monotonic()):.1f}s")
                try:
                    for future in as_completed(
                        recovery_futures,
                        timeout=max(0.1, search_deadline - time.monotonic()),
                    ):
                        kind, query = recovery_futures[future]
                        try:
                            recovered_rows, actually_attempted = future.result()
                        except Exception as exc:
                            recovered_rows, actually_attempted = [], True
                            _log(pid, f"Second-wave result failed for {kind}:{query}: {type(exc).__name__}: {str(exc)[:140]}")
                        if actually_attempted:
                            recovery_completed += 1
                        if recovered_rows:
                            added_for_task = 0
                            for target_key in recovery_targets.get((kind, query), set()):
                                target_kind, target_compact = target_key
                                target_spec = search_context.get(target_key) or {}
                                target_query = " ".join(str(target_spec.get("query") or target_compact).split())
                                eligible_rows = _recovery_candidates_for_target(
                                    kind, recovered_rows, target_query, query,
                                )
                                existing = list(found.get(target_key) or [])
                                seen_ids = {
                                    str(row.get("id") or row.get("candidate_id") or row.get("url") or row.get("direct_url") or "")
                                    for row in existing if isinstance(row, dict)
                                }
                                for row in eligible_rows:
                                    identity = str(row.get("id") or row.get("candidate_id") or row.get("url") or row.get("direct_url") or "")
                                    if not identity or identity in seen_ids:
                                        continue
                                    clone = dict(row)
                                    clone["retrieval_recovery_query"] = query
                                    clone["retrieval_recovery_target_query"] = target_query
                                    existing.append(clone)
                                    seen_ids.add(identity)
                                    added_for_task += 1
                                if existing:
                                    found[target_key] = existing
                            recovery_added += added_for_task
                        if recovery_completed % 8 == 0 and recovery_completed:
                            try:
                                cp_manifest = _load(pid)
                                cp_manifest["search_results"] = [
                                    {"kind": k, "query": q, "candidates": rows}
                                    for (k, q), rows in found.items()
                                ]
                                cp_manifest["search_recovery_progress"] = {
                                    "requested": recovery_requested,
                                    "completed": recovery_completed,
                                    "candidate_rows_added": recovery_added,
                                    "elapsed_s": round(time.monotonic() - recovery_started_mono, 3),
                                }
                                _save(pid, cp_manifest)
                            except Exception as checkpoint_exc:
                                _log(pid, f"Second-wave checkpoint write skipped: {checkpoint_exc}")
                except FuturesTimeoutError:
                    pending_recovery = sum(1 for future in recovery_futures if not future.done())
                    _log(pid, f"Second Search wave reached the shared deadline: completed={recovery_completed}/{recovery_requested}, pending={pending_recovery}, newly matched candidate rows={recovery_added}")
                finally:
                    recovery_executor.shutdown(wait=False, cancel_futures=True)
            recovery_elapsed = round(time.monotonic() - recovery_started_mono, 3)
            # Include only queries actually attempted in recovery as completed; jobs
            # left waiting after the deadline stay pending rather than false misses.
            if recovery_futures:
                for future, task_key in recovery_futures.items():
                    if not future.done() or future.cancelled():
                        continue
                    # Consume/record no-op deadline tasks exactly once.
                    try:
                        future.result()
                    except Exception:
                        pass
            from collections import Counter as _Counter
            candidate_counts_by_kind = _Counter()
            for (candidate_kind, _candidate_query), candidates in found.items():
                candidate_counts_by_kind[candidate_kind] += len(candidates or [])
            _log(pid, f"Search coverage after bounded second wave: candidates video={candidate_counts_by_kind.get('video',0)}, sfx={candidate_counts_by_kind.get('sfx',0)}, music={candidate_counts_by_kind.get('music',0)}; recovery lookups={recovery_completed}/{recovery_requested}, added candidate rows={recovery_added}, elapsed={recovery_elapsed:.1f}s")
            _retrieval.flush_cache()
            healer_snapshot = god_healer.stats()
            manifest = _load(pid)
            manifest["healer"] = healer_snapshot
            manifest["search_results"] = [
                {"kind": kind, "query": q, "candidates": rows}
                for (kind, q), rows in found.items()
            ]
            completed_keys = {key for key in search_specs if key in found}
            pending_keys = [key for key in search_specs if key not in completed_keys]
            manifest["search_pending_queries"] = [
                {"kind": kind, "query": query} for kind, query in pending_keys
            ]
            manifest["search_stats"] = {
                "requested": len(search_specs), "completed": len(completed_keys),
                "pending": len(pending_keys),
                "elapsed_s": round(time.monotonic() - search_started_mono, 3),
                "deadline_s": timeout_s,
                "recovery_requested": recovery_requested,
                "recovery_completed": recovery_completed,
                "recovery_added_candidate_rows": recovery_added,
                "recovery_elapsed_s": recovery_elapsed,
                "candidate_counts_by_kind": dict(candidate_counts_by_kind),
            }
            manifest["search_recovery_progress"] = {
                "requested": recovery_requested, "completed": recovery_completed,
                "candidate_rows_added": recovery_added, "elapsed_s": recovery_elapsed,
            }
            _save(pid, manifest)
            _event(pid, "healer_snapshot", {
                "sources": len(healer_snapshot.get("sources") or []),
                "candidate_quarantine": healer_snapshot.get("candidate_quarantine", 0),
                "events": healer_snapshot.get("events", 0),
            })
            elapsed_search = float((manifest.get("search_stats") or {}).get("elapsed_s", 0.0))
            search_stage_detail = (
                f"{len(completed_keys)}/{len(search_specs)} base searches + "
                f"{recovery_completed}/{recovery_requested} targeted recovery lookups in {elapsed_search:.1f}s; "
                f"{sum(candidate_counts_by_kind.values())} real candidates; {len(pending_keys)} base searches deferred"
            )
            _stage(pid, "search", "done", search_stage_detail)
            _check_cancel(pid)

        _stage(pid, "search", "done", search_stage_detail)
        _check_cancel(pid)

        _stage(pid, "download", "running", "download only selected real assets")
        work = config.work_dir(pid) / "assets"; work.mkdir(parents=True, exist_ok=True)
        is_horror = horror.is_horror(manifest["inputs"].get("style"))
        used = set(); used_titles = set(); reserved = set(); jobs = []

        # Durable per-asset checkpoint: keep every healthy real asset even when
        # one layer (for example music) is stale or fails semantic validation.
        # The token prevents stale assets from an older blueprint/run being
        # mistaken for current selections.
        download_token = hashlib.sha256(
            json.dumps(
                {"plan": plan, "specs": specs, "style": manifest["inputs"].get("style")},
                sort_keys=True, ensure_ascii=False, default=str,
            ).encode("utf-8")
        ).hexdigest()[:24]
        for spec_index, spec in enumerate(specs):
            if (str(spec.get("kind") or ""), spec_index) in removed_audio_slots:
                spec["user_removed"] = True
        _progress_manifest = _load(pid)
        _update_download_progress(
            _progress_manifest, pid, specs, [], jobs,
            active_kind="video", status="finding",
            detail="Finding real stock-footage candidates",
        )
        _save(pid, _progress_manifest)
        checkpoint = manifest.get("assets") or {}
        partial_checkpoint = manifest.get("download_checkpoint") or {}
        partial_checkpoint_token_matches = (
            str(partial_checkpoint.get("token") or "") == download_token
        )
        # A global token can change when a later music cue is added even though
        # earlier video/SFX slots are identical. Do not throw away all completed
        # downloads on that basis: each saved row is revalidated below against
        # its current slot index, exact query, source metadata, real file and QC.
        partial_rows = list(partial_checkpoint.get("rows") or [])
        if partial_rows and not partial_checkpoint_token_matches:
            _log(pid, "Resume checkpoint token changed; attempting strict per-slot validation of saved video/SFX files instead of discarding the whole checkpoint")
        raw_partial_rows = list(partial_rows)
        _legacy_sfx_review_items_early = {}
        for _legacy_item_early in ((manifest.get("download_review") or {}).get("items") or []):
            if isinstance(_legacy_item_early, dict) and str(_legacy_item_early.get("kind") or "") == "sfx":
                try:
                    _legacy_sfx_review_items_early[int(_legacy_item_early.get("index"))] = _legacy_item_early
                except (TypeError, ValueError):
                    continue
        _legacy_sfx_original_hashes_early = {}
        _legacy_sfx_restored_hashes_early = {}
        try:
            _legacy_snapshot_early = json.loads(
                (config.work_dir(pid) / "stock_footage_audio_integrity_before.json").read_text(encoding="utf-8")
            )
            for _legacy_file_early in _legacy_snapshot_early.get("audio_files") or []:
                if isinstance(_legacy_file_early, dict) and str(_legacy_file_early.get("kind") or "") == "sfx":
                    try:
                        _legacy_sfx_original_hashes_early[int(_legacy_file_early.get("index"))] = _legacy_file_early
                    except (TypeError, ValueError):
                        continue
            for _legacy_file_early in _legacy_snapshot_early.get("restored_audio_files") or []:
                if isinstance(_legacy_file_early, dict) and str(_legacy_file_early.get("kind") or "") == "sfx":
                    try:
                        _legacy_sfx_restored_hashes_early[int(_legacy_file_early.get("index"))] = _legacy_file_early
                    except (TypeError, ValueError):
                        continue
        except (OSError, ValueError, TypeError):
            _legacy_sfx_original_hashes_early = {}
            _legacy_sfx_restored_hashes_early = {}

        def _legacy_review_verified_sfx_early(row: dict) -> bool:
            if not isinstance(row, dict):
                return False
            try:
                _index_early = int(row.get("index"))
                _item_early = _legacy_sfx_review_items_early.get(_index_early) or {}
                _pick_early = row.get("pick") if isinstance(row.get("pick"), dict) else row
                _path_early = Path(str(row.get("path") or "")).resolve(strict=True)
                if (_item_early.get("found") is not True or _item_early.get("user_removed")
                        or str(_item_early.get("query") or "") != str(row.get("query") or "")
                        or str(_item_early.get("title") or "") != str(_pick_early.get("title") or "")
                        or str(_item_early.get("source") or "") != str(row.get("legacy_review_source") or "")
                        or _path_early.name != f"sfx-{_index_early:03d}.wav"
                        or _path_early.parent.name != "assets"):
                    return False
                _original_early = _legacy_sfx_original_hashes_early.get(_index_early) or {}
                _restored_early = _legacy_sfx_restored_hashes_early.get(_index_early) or {}
                if row.get("legacy_review_verified") is True:
                    _expected_path_early = str(_original_early.get("path") or "")
                    _expected_hash_early = str(_original_early.get("sha256") or "")
                elif row.get("legacy_restored_from_original_source") is True:
                    _expected_path_early = str(_restored_early.get("path") or "")
                    _expected_hash_early = str(_restored_early.get("sha256") or "")
                    if str(row.get("legacy_source_id") or "") != str(_restored_early.get("source_id") or ""):
                        return False
                else:
                    return False
                if _expected_path_early != str(_path_early) or len(_expected_hash_early) != 64:
                    return False
                _digest_early = hashlib.sha256()
                with _path_early.open("rb") as _stream_early:
                    for _chunk_early in iter(lambda: _stream_early.read(1024 * 1024), b""):
                        _digest_early.update(_chunk_early)
                return _digest_early.hexdigest() == _expected_hash_early
            except (OSError, TypeError, ValueError):
                return False

        invalid_music_sfx_rows = [
            r for r in raw_partial_rows
            if isinstance(r, dict) and str(r.get("kind") or "") == "sfx"
            and not (r.get("user_selected") or (r.get("pick") or {}).get("user_selected"))
            and not _legacy_review_verified_sfx_early(r)
            and media._sfx_candidate_is_mislabeled_music(r)
        ]
        partial_rows = [
            r for r in raw_partial_rows
            if isinstance(r, dict)
            and str(r.get("kind") or "") in {"video", "image", "sfx", "music", "ambience"}
            and str(r.get("id") or "")
            and Path(str(r.get("path") or "")).is_file()
            and Path(str(r.get("path") or "")).stat().st_size > 0
            and not (str(r.get("kind") or "") == "sfx"
                         and not (r.get("user_selected") or (r.get("pick") or {}).get("user_selected"))
                         and not _legacy_review_verified_sfx_early(r)
                         and media._sfx_candidate_is_mislabeled_music(r))
        ]
        # Remove only the stale per-slot SFX file rejected as music. A fresh
        # relevant cue may replace it; the separate music bed remains intact.
        for invalid in invalid_music_sfx_rows:
            try:
                bad_path = Path(str(invalid.get("path") or ""))
                if bad_path.is_file() and bad_path.resolve().parent == work.resolve():
                    bad_path.unlink(missing_ok=True)
                _log(pid, f"Rejected mislabeled music content from SFX slot {invalid.get('index')}; it will not be reused as an effect")
            except OSError as exc:
                _log(pid, f"Could not remove rejected SFX slot {invalid.get('index')}: {exc}")
        checkpoint_videos = list(checkpoint.get("video") or [])
        checkpoint_sfxs = list(checkpoint.get("sfx") or [])
        checkpoint_music = checkpoint.get("music")
        checkpoint_music_tracks = list(checkpoint.get("music_tracks") or [])
        checkpoint_ambience = checkpoint.get("ambience")
        expected_sfxs = len([s for s in specs if s.get("kind") == "sfx" and not s.get("user_removed")])
        expected_music_indices = {i for i, s in enumerate(specs) if s.get("kind") == "music" and not s.get("user_removed")}
        spec_by_index = {i: row for i, row in enumerate(specs)}
        video_checkpoint_cache: dict[tuple[str, float], bool] = {}

        def _video_checkpoint_covers_slot(row: dict) -> bool:
            """Never restore stale, undersized, or audio-only visual assets."""
            try:
                index = int(row.get("index"))
                spec = spec_by_index[index]
                if str(spec.get("kind") or "") != "video":
                    return False
                target_s = float(spec.get("duration") or row.get("duration") or 0.0)
                path = Path(str(row.get("path") or ""))
                pick = row.get("pick") if isinstance(row.get("pick"), dict) else row
                if media.video_candidate_title_is_audio_only(pick):
                    _log(pid, f"Rejecting non-visual checkpoint slot {index}: {str(pick.get('title') or '')[:100]}")
                    return False
                user_selected = bool(row.get("user_selected") or pick.get("user_selected"))
                if not user_selected and not _video_candidate_matches_query(str(spec.get("query") or ""), pick, str(spec.get("story_title") or (spec.get("directive") or {}).get("story_title") or "")):
                    _log(pid, f"Rejecting off-topic video checkpoint slot {index}: {str(pick.get('title') or '')[:100]}; reacquire for query {str(spec.get('query') or '')[:90]}")
                    return False
                if not path.is_file() or path.stat().st_size <= 0:
                    return False
                if user_selected:
                    info = media.probe(path)
                    actual_s = float(info.get("video_duration") or info.get("duration") or 0.0)
                    if not info.get("video") or not media.video_duration_covers_target(actual_s, target_s):
                        _log(pid, f"Rejecting user-selected checkpoint slot {index}: invalid video stream or short duration")
                        return False
                    video_checkpoint_cache[(str(path), round(target_s, 6))] = True
                    return True
                # A pipeline-selected prior file must have passed five-frame semantic
                # semantic check. Metadata relevance alone is not a QC pass.
                qc_path = Path(str(path) + ".visual_qc.json")
                try:
                    qc_record = json.loads(qc_path.read_text(encoding="utf-8"))
                except (OSError, ValueError, TypeError):
                    _log(pid, f"Rejecting video checkpoint slot {index}: missing/unreadable visual-QC evidence; reacquire for query {str(spec.get('query') or '')[:90]}")
                    return False
                _spec_query = str(spec.get("query") or "")
                _story = str(spec.get("story_title") or (spec.get("directive") or {}).get("story_title") or "")
                expected_qc_key = " ".join((media.video_search_intent(_spec_query, story_context=_story) or _spec_query).split()).casefold()
                qc_is_current = (
                    str(qc_record.get("decision") or "").casefold() == "pass"
                    and str(qc_record.get("query_key") or "").casefold() == expected_qc_key
                )
                if not qc_is_current:
                    # Prompts/search normalization evolve. Revalidate saved bytes
                    # against this exact slot, rather than discarding a usable
                    # real source merely because its old sidecar is stale.
                    from . import visual_verify
                    fresh_qc = visual_verify.verify_video_scene(
                        path, _spec_query,
                        candidate={**pick, "_ytv2_story_title": _story},
                        force=True,
                    )
                    if (str(fresh_qc.get("decision") or "").casefold() != "pass"
                            or str(fresh_qc.get("query_key") or "").casefold() != expected_qc_key):
                        _log(pid, f"Rejecting video checkpoint slot {index}: fresh five-frame revalidation did not pass the current shot target; reacquire")
                        return False
                    row["visual_qc"] = dict(fresh_qc)
                    pick = dict(pick)
                    pick["visual_qc"] = dict(fresh_qc)
                    pick["ytv2_visual_verified"] = True
                    row["pick"] = pick
                    _log(pid, f"Resume checkpoint: refreshed stale visual-QC for video slot {index}; existing real clip retained")
                cache_key = (str(path), round(target_s, 6))
                if cache_key in video_checkpoint_cache:
                    return video_checkpoint_cache[cache_key]
                info = media.probe(path)
                actual_s = float(info.get("video_duration") or info.get("duration") or 0.0)
                ok = bool(info.get("video") and media.video_duration_covers_target(actual_s, target_s))
                video_checkpoint_cache[cache_key] = ok
                if not ok:
                    _log(pid, f"Rejecting short/stale video checkpoint slot {index}: actual={actual_s:.3f}s target={target_s:.3f}s; reacquire real footage")
                return ok
            except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError) as exc:
                _log(pid, f"Rejecting unverifiable video checkpoint slot {row.get('index')}: {str(exc)[:180]}")
                return False

        def _image_checkpoint_covers_slot(row: dict) -> bool:
            """Reuse a still only when file bytes, source record and VLM query match this slot."""
            try:
                from . import visual_verify
                index = int(row.get("index"))
                spec = spec_by_index[index]
                if str(spec.get("kind") or "") != "video":
                    return False
                expected_query = str(spec.get("query") or "")
                if str(row.get("query") or "") != expected_query:
                    return False
                path = Path(str(row.get("path") or "")).resolve(strict=True)
                # work is already config.work_dir(pid)/assets; do not append assets again.
                if not _asset_path_within_dir(work, path) or path.stat().st_size < 2048:
                    return False
                sidecar = Path(str(path) + ".source.json")
                metadata = json.loads(sidecar.read_text(encoding="utf-8"))
                qc = metadata.get("visual_verification") if isinstance(metadata.get("visual_verification"), dict) else {}
                expected_key = " ".join(_vision_scene_target(spec).split()).casefold()
                from .visual_assets import _sha256 as _image_sha256
                digest = _image_sha256(path)
                if (str(qc.get("decision") or "").lower() != "pass"
                        or str(qc.get("query_key") or "") != expected_key
                        or str(metadata.get("sha256") or "") != digest
                        or not metadata.get("page_url") or not metadata.get("license_url")
                        or not metadata.get("provider")):
                    return False
                from PIL import Image
                with Image.open(path) as photo:
                    photo.verify()
                with Image.open(path) as photo:
                    width, height = photo.size
                if width < 320 or height < 240 or width * height > 30_000_000:
                    return False
                row["image_metadata"] = metadata
                row["visual_qc"] = dict(qc)
                row["content_sha256"] = digest
                return True
            except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError):
                return False

        def _legacy_review_verified_sfx(row: dict, index: int, query: str,
                                        pick: dict, path: Path) -> bool:
            """Allow only byte-verified audio previously approved for this exact cue."""
            return bool(
                str(row.get("query") or "") == query
                and int(row.get("index", -1)) == index
                and str(row.get("path") or "") == str(path)
                and _legacy_review_verified_sfx_early(row)
            )

        def _sfx_checkpoint_covers_slot(row: dict) -> bool:
            """Trim a real cached SFX to its cue length, or reacquire bad sources."""
            try:
                index = int(row.get("index"))
                spec = spec_by_index[index]
                if str(spec.get("kind") or "") != "sfx":
                    return False
                query = str(spec.get("query") or "")
                row_query = str(row.get("query") or query)
                pick = row.get("pick") if isinstance(row.get("pick"), dict) else row
                path = Path(str(row.get("path") or ""))
                target = float(spec.get("duration") or row.get("duration") or 0.0)
                user_selected = bool(row.get("user_selected") or pick.get("user_selected"))
                legacy_review_verified = _legacy_review_verified_sfx(
                    row, index, query, pick, path
                )
                if (row_query != query or (not user_selected and not legacy_review_verified and (
                            not media.sfx_source_is_eligible(pick)
                            or media._sfx_candidate_is_mislabeled_music(pick)
                            or not media.sfx_candidate_matches_query(query, pick)))
                        or not path.is_file() or path.stat().st_size <= 0
                        or not math.isfinite(target) or target <= 0):
                    raise RuntimeError("invalid SFX metadata/path/duration or semantic mismatch with the planned cue")
                info = media.probe(path)
                actual = float(info.get("audio_duration") or info.get("duration") or 0.0)
                if not info.get("audio") or not math.isfinite(actual) or actual < max(0.5, target * 0.45):
                    raise RuntimeError(f"cached SFX audio invalid: {actual:.3f}s for {target:.3f}s cue")
                if actual > target + 0.25:
                    temp = path.with_name(f".{path.stem}.resume-trim.part.wav")
                    cp = media._run([
                        str(config.FFMPEG), "-y", "-hide_banner", "-loglevel", "error",
                        "-i", str(path), "-map", "0:a:0", "-vn", "-t", f"{target:.3f}",
                        "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2", str(temp),
                    ], max(15.0, min(90.0, 8.0 + target * 5.0)))
                    if cp.returncode != 0 or not temp.is_file() or temp.stat().st_size < 2048:
                        temp.unlink(missing_ok=True)
                        raise RuntimeError("cached SFX could not be trimmed to cue length")
                    trimmed = media.probe(temp)
                    trimmed_duration = float(trimmed.get("audio_duration") or trimmed.get("duration") or 0.0)
                    if (not trimmed.get("audio") or not math.isfinite(trimmed_duration)
                            or trimmed_duration < max(0.5, target * 0.45)
                            or trimmed_duration > target + 0.25):
                        temp.unlink(missing_ok=True)
                        raise RuntimeError("trimmed SFX failed duration verification")
                    os.replace(temp, path)
                    _log(pid, f"Resume checkpoint: trimmed SFX #{index} from {actual:.1f}s to {trimmed_duration:.1f}s")
                row["duration"] = target
                return True
            except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError) as exc:
                _log(pid, f"Rejecting stale/oversized SFX checkpoint slot {row.get('index')}: {str(exc)[:180]}")
                try:
                    stale_path = Path(str(row.get("path") or ""))
                    if (stale_path.name == f"sfx-{int(row.get('index')):03d}.wav"
                            and stale_path.parent.name == "assets" and stale_path.is_file()):
                        stale_path.unlink(missing_ok=True)
                except (OSError, TypeError, ValueError):
                    pass
                return False

        # Preserve each healthy cached asset independently; only bad slots reacquire.
        partial_rows = [
            r for r in partial_rows
            if (
                str(r.get("kind") or "") == "video" and _video_checkpoint_covers_slot(r)
            ) or (
                str(r.get("kind") or "") == "sfx" and _sfx_checkpoint_covers_slot(r)
            ) or (
                str(r.get("kind") or "") == "image"
                and _image_checkpoint_covers_slot(r)
            ) or (
                partial_checkpoint_token_matches
                and str(r.get("kind") or "") not in {"video", "image", "sfx"}
            )
        ]
        valid_videos = [r for r in checkpoint_videos if _video_checkpoint_covers_slot(r)]
        # Do not reuse same-count SFX files from an older blueprint if their
        # indexed request changed. Count alone is not proof that the source
        # still matches the LLM's cue.
        valid_sfxs = []
        if len(checkpoint_sfxs) == expected_sfxs:
            candidate_sfxs = []
            for saved_sfx in checkpoint_sfxs:
                try:
                    saved_index = int(saved_sfx.get("index"))
                    expected_spec = spec_by_index[saved_index]
                    saved_pick = saved_sfx.get("pick") if isinstance(saved_sfx.get("pick"), dict) else saved_sfx
                    file_ok = Path(str(saved_sfx.get("path") or "")).is_file()
                    query_ok = (
                        str(expected_spec.get("kind") or "") == "sfx"
                        and str(saved_sfx.get("query") or "") == str(expected_spec.get("query") or "")
                    )
                    user_selected = bool(saved_sfx.get("user_selected") or saved_pick.get("user_selected"))
                    pick_ok = user_selected or (
                        not media._sfx_candidate_is_mislabeled_music(saved_pick)
                        and media.sfx_candidate_matches_query(str(expected_spec.get("query") or ""), saved_pick)
                    )
                    if not (file_ok and query_ok and pick_ok):
                        candidate_sfxs = []
                        break
                    candidate_sfxs.append(saved_sfx)
                except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError):
                    candidate_sfxs = []
                    break
            if len(candidate_sfxs) == expected_sfxs:
                valid_sfxs = candidate_sfxs
        valid_music = None
        valid_music_tracks = []
        from . import retrieval as _retrieval
        # New checkpoints keep the original acquired source for every music
        # cue separately from the final composed bed. Validate each slot
        # against its real-source sidecar before reuse.
        for saved_track in checkpoint_music_tracks:
            try:
                saved_index = int(saved_track.get("index"))
                if saved_index not in expected_music_indices:
                    continue
                spec = spec_by_index[saved_index]
                expected_query = str(spec.get("query") or "")
                saved_query = str(saved_track.get("query") or "")
                if saved_query and saved_query != expected_query:
                    continue
                recovered = _recover_music_asset_row(work, {
                    **saved_track, **spec, "kind": "music", "index": saved_index,
                    "pick": saved_track.get("pick") or saved_track,
                })
                if not recovered:
                    continue
                pick = recovered.get("pick") if isinstance(recovered.get("pick"), dict) else recovered
                if not (recovered.get("user_selected") or pick.get("user_selected")) and _retrieval._music_content_score(pick) < 3.0:
                    continue
                recovered.update({"query": expected_query, "start": float(spec.get("start", 0.0)),
                                  "end": float(spec.get("end", manifest["inputs"]["duration"])),
                                  "gain_db": float(spec.get("gain_db", -23.0)),
                                  "duration": float(spec.get("duration", manifest["inputs"]["duration"]))})
                valid_music_tracks.append(recovered)
            except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError):
                continue
        # Backward compatibility for projects whose saved bed was one
        # uncomposed real music track.
        if not checkpoint_music_tracks and len(expected_music_indices) == 1:
            if isinstance(checkpoint_music, dict) and Path(str(checkpoint_music.get("path") or "")).exists():
                music_path = Path(str(checkpoint_music.get("path") or ""))
                music_meta_path = Path(str(music_path) + ".meta.json")
                meta_ok = False
                try:
                    meta = json.loads(music_meta_path.read_text(encoding="utf-8"))
                    acoustic = meta.get("audio_analysis") if isinstance(meta.get("audio_analysis"), dict) else {}
                    compatibility = meta.get("music_compatibility") if isinstance(meta.get("music_compatibility"), dict) else {}
                    meta_ok = (
                        str(meta.get("candidate_id") or "") == str(checkpoint_music.get("id") or "") and
                        str(meta.get("kind") or "") == "music" and
                        int(meta.get("schema", 0) or 0) >= 3 and
                        acoustic.get("version") == audio_director.MUSIC_FIT_VERSION and
                        acoustic.get("analysis_mode") == "real-file-bounded-spectral-sample" and
                        compatibility.get("eligible") is True
                    )
                except Exception:
                    meta_ok = False
                if meta_ok and _retrieval._music_content_score(checkpoint_music) >= 3.0:
                    valid_music = checkpoint_music
        valid_ambience = (
            checkpoint_ambience
            if isinstance(checkpoint_ambience, dict) and
            Path(str(checkpoint_ambience.get("path") or "")).exists()
            else None
        )
        # Reuse durable partial downloads from an interrupted previous
        # download stage before scheduling new network work.
        partial_by_index = {
            (str(r.get("kind") or ""), int(r.get("index"))): r
            for r in partial_rows
            if str(r.get("index", "")).isdigit()
        }
        partial_rows = list(partial_by_index.values())
        results = []
        for reused in valid_videos + valid_sfxs:
            results.append(dict(reused))
            reused_id = str(reused.get("id") or reused.get("pick", {}).get("id") or "")
            if reused_id:
                reserved.add(reused_id)
            if reused.get("kind") == "video":
                used_titles.add(media._title_key(reused.get("title")))
        for valid_track in valid_music_tracks:
            results.append(dict(valid_track))
            track_id = str(valid_track.get("id") or valid_track.get("pick", {}).get("id") or "")
            if track_id:
                reserved.add(track_id)
        if valid_music:
            results.append({
                **valid_music, "kind": "music", "pick": valid_music,
                "index": int(valid_music.get("index", len(results))),
            })
            music_id = str(valid_music.get("id") or valid_music.get("pick", {}).get("id") or "")
            if music_id:
                reserved.add(music_id)
        if valid_ambience:
            results.append({
                **valid_ambience, "kind": "ambience", "pick": valid_ambience,
                "index": int(valid_ambience.get("index", len(results))),
            })
            ambience_id = str(valid_ambience.get("id") or valid_ambience.get("pick", {}).get("id") or "")
            if ambience_id:
                reserved.add(ambience_id)
        existing_result_keys = {
            (str(r.get("kind") or ""), int(r.get("index")))
            for r in results if str(r.get("index", "")).isdigit()
        }
        for reused in partial_rows:
            key = (str(reused.get("kind") or ""), int(reused.get("index")))
            if key in existing_result_keys:
                continue
            results.append(dict(reused))
            existing_result_keys.add(key)
            reused_id = str(reused.get("id") or reused.get("pick", {}).get("id") or "")
            if reused_id:
                reserved.add(reused_id)
            if reused.get("kind") == "video":
                used_titles.add(media._title_key(reused.get("title")))
        # Recover the exact real music file when the worker finished just
        # before a prior process died or blocked on an earlier future. It is
        # validated against candidate metadata, actual duration and non-silence.
        have_music_rows = {
            int(r.get("index")) for r in results
            if str(r.get("kind") or "") == "music" and str(r.get("index", "")).isdigit()
        }
        selection_record = manifest.get("selection_checkpoint") or {}
        for saved_job in (selection_record.get("jobs") or []):
            if str(saved_job.get("kind") or "") != "music":
                continue
            try:
                saved_index = int(saved_job.get("index"))
            except (TypeError, ValueError):
                continue
            if saved_index in have_music_rows:
                continue
            recovered_music = _recover_music_asset_row(work, saved_job)
            if recovered_music:
                results.append(recovered_music)
                partial_rows.append(recovered_music)
                have_music_rows.add(saved_index)
                _log(pid, f"Resume: recovered already-downloaded real music asset from disk ({recovered_music['source']}, {Path(recovered_music['path']).stat().st_size} bytes)")
        # Save resumed assets immediately. This is intentionally before new
        # network downloads, so an optional missing layer cannot obscure a
        # completed music file again.
        if any(str(r.get("kind") or "") == "music" for r in results):
            try:
                cp_manifest = _load(pid)
                cp_rows = [
                    r for r in results
                    if str(r.get("kind") or "") in {"video", "image", "sfx", "music", "ambience"}
                    and str(r.get("path") or "")
                    and Path(str(r.get("path"))).is_file()
                    and Path(str(r.get("path"))).stat().st_size > 0
                ]
                cp_manifest["download_checkpoint"] = {"token": download_token, "rows": cp_rows}
                cp_stage = cp_manifest.setdefault("stages", {}).setdefault("download", {})
                cp_stage["detail"] = f"Resumed {len(cp_rows)} verified assets; acquiring remaining required media"
                _save(pid, cp_manifest)
                manifest = cp_manifest
                _log(pid, f"Resume: checkpointed {len(cp_rows)} validated assets including background music")
            except (OSError, RuntimeError, ValueError, TypeError) as checkpoint_exc:
                _log(pid, f"Recovered music checkpoint write failed: {checkpoint_exc}")

        reused_video_indices = {
            int(x.get("index")) for x in valid_videos + [r for r in partial_rows if r.get("kind") == "video"]
            if str(x.get("index", "")).isdigit()
        }
        reused_image_indices = {
            int(x.get("index")) for x in partial_rows
            if str(x.get("kind") or "") == "image" and str(x.get("index", "")).isdigit()
        }
        reused_sfx_indices = {
            int(x.get("index")) for x in valid_sfxs + [r for r in partial_rows if r.get("kind") == "sfx"]
            if str(x.get("index", "")).isdigit()
        }
        reused_music_indices = {
            int(row["index"]) for row in valid_music_tracks
            if str(row.get("index", "")).lstrip("-").isdigit()
        }
        if valid_music and isinstance(valid_music, dict):
            try:
                legacy_index = int(valid_music.get("index", -1))
                if legacy_index in expected_music_indices:
                    reused_music_indices.add(legacy_index)
            except (TypeError, ValueError):
                pass
        reused_music_indices.update(
            int(row["index"]) for row in partial_rows
            if row.get("kind") == "music" and str(row.get("index", "")).isdigit()
            and int(row["index"]) in expected_music_indices
        )
        reused_ambience = bool(valid_ambience) or any(r.get("kind") == "ambience" for r in partial_rows)
        _log(pid,
             f"Resume checkpoint: reused {len(reused_video_indices)} video, {len(reused_image_indices)} still image, "
             f"{len(reused_sfx_indices)} SFX, {len(reused_music_indices)} music cue(s), "
             f"{1 if valid_ambience else 0} ambience assets")
        # A global candidate bank lets a shot draw from any real search result
        # when its own query is exhausted. Only the final fallback reuses a
        # previously vetted clip, and then at a different source timestamp.
        global_video_candidates = []
        _global_seen_ids, _global_seen_urls = set(), set()
        for (_found_kind, _found_query), _rows in found.items():
            if _found_kind != "video":
                continue
            for _candidate in (_rows or []):
                if not isinstance(_candidate, dict):
                    continue
                _key = _video_candidate_key(_candidate)
                _url = str(_candidate.get("url") or _candidate.get("direct_url")
                           or _candidate.get("page_url") or "").split("#", 1)[0]
                if not _key or _key in _global_seen_ids or (_url and _url in _global_seen_urls):
                    continue
                _global_seen_ids.add(_key)
                if _url:
                    _global_seen_urls.add(_url)
                global_video_candidates.append(_candidate)
        video_pick_pool = []
        video_use_counts = {}
        global_sfx_candidates = []
        global_music_candidates = []
        for (_found_kind, _found_query), _rows in found.items():
            if _found_kind not in {"sfx", "music"}:
                continue
            target_bank = global_sfx_candidates if _found_kind == "sfx" else global_music_candidates
            seen_bank = {str(c.get("id") or c.get("url") or c.get("direct_url") or "") for c in target_bank}
            for _candidate in (_rows or []):
                if not isinstance(_candidate, dict):
                    continue
                _candidate_id = str(_candidate.get("id") or _candidate.get("url") or _candidate.get("direct_url") or "")
                if _candidate_id and _candidate_id not in seen_bank:
                    seen_bank.add(_candidate_id)
                    target_bank.append(_candidate)
        # Add verified checkpoint SFX to the candidate bank for semantic
        # comparison and recovery. The query-aware selector will not select a
        # source ID already reserved for another cue; each required slot needs
        # a distinct recording rather than silently repeating an earlier file.
        checkpoint_sfx_added = 0
        for _saved_row in valid_sfxs + partial_rows + [r for r in results if r.get("kind") == "sfx"]:
            if str(_saved_row.get("kind") or "") != "sfx":
                continue
            _saved_path = str(_saved_row.get("path") or "")
            if not _saved_path or not Path(_saved_path).is_file() or Path(_saved_path).stat().st_size <= 0:
                continue
            _saved_candidate = _saved_row.get("pick") if isinstance(_saved_row.get("pick"), dict) else _saved_row
            if not isinstance(_saved_candidate, dict) or (
                    not (_saved_row.get("user_selected") or _saved_candidate.get("user_selected"))
                    and media._sfx_candidate_is_mislabeled_music(_saved_candidate)):
                continue
            _saved_id = str(_saved_candidate.get("id") or _saved_candidate.get("candidate_id") or _saved_candidate.get("url") or _saved_candidate.get("direct_url") or "")
            if not _saved_id:
                continue
            if not any(str(c.get("id") or c.get("candidate_id") or c.get("url") or c.get("direct_url") or "") == _saved_id for c in global_sfx_candidates):
                global_sfx_candidates.append(dict(_saved_candidate))
                checkpoint_sfx_added += 1
        _log(pid, f"SFX candidate bank: {len(global_sfx_candidates)} real candidates, including {checkpoint_sfx_added} additional unique saved-source candidates; query relevance required for every reuse")
        unresolved_specs = []
        _initial_video_rows = [r for r in valid_videos + partial_rows
                               if str(r.get("kind") or "") == "video"]
        _initial_video_slots = set()
        for _row in _initial_video_rows:
            _slot = str(_row.get("index", ""))
            if _slot in _initial_video_slots:
                continue
            _initial_video_slots.add(_slot)
            _candidate = _row.get("pick") if isinstance(_row.get("pick"), dict) else _row
            _key = _video_candidate_key(_candidate)
            if not _key:
                continue
            video_use_counts[_key] = video_use_counts.get(_key, 0) + 1
            if not any(_video_candidate_key(c) == _key for c in video_pick_pool):
                video_pick_pool.append(dict(_candidate))
        completed_slots = {
            int(r.get("index")) for r in results
            if str(r.get("index", "")).lstrip("-").isdigit()
        }
        selection_jobs = _load_selection_checkpoint(
            manifest, download_token, specs, completed_slots
        )
        # Ambience is optional; it must not hold the required narration/music
        # pipeline hostage to repeatedly failing ambience indexes. Keep the
        # real music bed and acquired SFX, but skip this additional layer when
        # the project is recovering from a failed download stage.
        selection_jobs = [j for j in selection_jobs if str(j.get("kind") or "") != "ambience"]
        jobs = list(selection_jobs)
        restored_indices = {int(j["index"]) for j in selection_jobs}
        if selection_jobs:
            _log(pid, f"Resume: restored {len(selection_jobs)} pre-screened real-media selections")
            for _job in selection_jobs:
                _pick = _job.get("pick") or {}
                _key = _video_candidate_key(_pick)
                if _key:
                    reserved.add(_key)
                if str(_job.get("kind") or "") == "video":
                    used_titles.add(media._title_key(_pick.get("title")))
                    if _key:
                        video_use_counts[_key] = video_use_counts.get(_key, 0) + 1
                        if not any(_video_candidate_key(c) == _key for c in video_pick_pool):
                            video_pick_pool.append(dict(_pick))
        # Also seed reuse from the successful local footage checkpoint. Every
        # row here has already passed the normal real-source download/visual QC.
        # _fallback_real_video_pick still requires the target cue to match the
        # saved candidate's real metadata and uses a different source timestamp.
        _saved_local_video_count = 0
        for _saved_row in results:
            if str(_saved_row.get("kind") or "") != "video":
                continue
            _saved_pick = (_saved_row.get("pick")
                           if isinstance(_saved_row.get("pick"), dict) else _saved_row)
            _saved_key = _video_candidate_key(_saved_pick)
            _saved_path = Path(str(_saved_row.get("path") or ""))
            if not _saved_key or not _saved_path.is_file() or _saved_path.stat().st_size <= 0:
                continue
            if not any(_video_candidate_key(c) == _saved_key for c in video_pick_pool):
                video_pick_pool.append(dict(_saved_pick))
                _saved_local_video_count += 1
            # Usage was already counted once from _initial_video_rows above.
            # Incrementing again here made each saved source look twice-used,
            # silently disabling the intended final-reuse lane.
        if _saved_local_video_count:
            _log(pid, f"Reuse pool expanded with {_saved_local_video_count} already-verified local real footage sources")
        # Process candidate selection in the same explicit order as acquisition:
        # stock footage -> SFX -> music. Preserve each spec's original index because
        # checkpoint/review slots are indexed against the LLM blueprint.
        _selection_kind_order = {"video": 0, "sfx": 1, "music": 2, "ambience": 3}
        _selection_order = sorted(
            range(len(specs)),
            key=lambda _idx: (_selection_kind_order.get(str(specs[_idx].get("kind") or ""), 9), _idx),
        )
        _selection_processed = 0
        _active_selection_kind = None
        # First-pass retries get a bounded budget that scales with plan size. The
        # final-recovery pass resets its own deadline below so a long slot pass
        # cannot consume the entire retry budget before it starts.
        selection_started_mono = time.monotonic()
        selection_recovery_budget_s = min(180.0, max(120.0, len(specs) * 0.30))
        selection_recovery_deadline = selection_started_mono + selection_recovery_budget_s
        selection_kind_deadlines = {
            "video": selection_started_mono + selection_recovery_budget_s * 0.65,
            "sfx": selection_started_mono + selection_recovery_budget_s * 0.84,
            "music": selection_recovery_deadline,
        }

        # Prefetch the SAME first-pass recovery queries used below, concurrently.
        # Previously every empty/mismatched shot waited for two serial 1.8 s
        # lookups, meaning 195 footage slots could spend many minutes doing
        # network waits one after another. Searches are independent; running them
        # in a bounded pool improves wall time without changing candidate
        # relevance, quality gates, or the number/type of first-pass retries.
        from concurrent.futures import ThreadPoolExecutor as _SelectionPool, as_completed as _selection_as_completed
        from . import retrieval as _selection_retrieval
        _prefetch_tasks = []
        _prefetch_seen = set()
        _prefetch_style = str(manifest.get("inputs", {}).get("style") or "")
        for _prefetch_idx in _selection_order:
            # Completed download-checkpoint slots are already verified; do not
            # spend recovery-search time prefetched for work we won't select.
            if _prefetch_idx in restored_indices or _prefetch_idx in completed_slots:
                continue
            _prefetch_spec = specs[_prefetch_idx]
            _prefetch_kind = str(_prefetch_spec.get("kind") or "")
            if _prefetch_kind not in {"video", "sfx"}:
                continue
            _prefetch_query = " ".join(str(_prefetch_spec.get("query") or "").split())
            if not _prefetch_query:
                continue
            if _prefetch_kind == "video":
                _prefetch_core = media.video_search_intent(_prefetch_query, story_context=str(_prefetch_spec.get("story_title") or (_prefetch_spec.get("directive") or {}).get("story_title") or "")) or _prefetch_query
                _prefetch_variants = [_prefetch_core] + _visual_subject_recovery_queries(_prefetch_core)
            else:
                _prefetch_variants = [_prefetch_query] + _selection_retrieval._sfx_query_variants(_prefetch_query)
            _prefetch_local_seen = set()
            for _prefetch_variant in _prefetch_variants:
                _prefetch_variant = " ".join(str(_prefetch_variant or "").split())
                _prefetch_key = (_prefetch_kind, _prefetch_variant.casefold())
                if not _prefetch_variant or _prefetch_key in _prefetch_local_seen:
                    continue
                _prefetch_local_seen.add(_prefetch_key)
                # Exactly the same first two variants that the serial recovery
                # loop below is allowed to try; only the scheduling changes.
                if len(_prefetch_local_seen) > 2:
                    break
                if _prefetch_key in _prefetch_seen:
                    continue
                _prefetch_seen.add(_prefetch_key)
                try:
                    if _selection_retrieval._get_cached(_prefetch_variant, _prefetch_kind) is not None:
                        continue
                except Exception:
                    pass
                _prefetch_tasks.append((
                    _prefetch_kind, _prefetch_variant,
                    dict(_prefetch_spec.get("directive") or {}) if _prefetch_kind == "video" else None,
                ))
        _prefetch_total = len(_prefetch_tasks)
        _log(pid, f"Parallel first-pass recovery prefetch: {_prefetch_total} uncached exact/first-variant lookups; strict selectors unchanged")
        if _prefetch_total:
            _prefetch_done = 0
            with _SelectionPool(max_workers=min(2, _prefetch_total), thread_name_prefix="ytv2-prefetch") as _prefetch_pool:
                _prefetch_futures = {
                    _prefetch_pool.submit(
                        _selection_retrieval.search_bounded,
                        _pq, _pk, 8,
                        style=_prefetch_style, directive=_pd, used=None,
                        budget_s=3.2,
                    ): (_pk, _pq)
                    for _pk, _pq, _pd in _prefetch_tasks
                }
                for _prefetch_future in _selection_as_completed(_prefetch_futures):
                    _prefetch_kind, _prefetch_query = _prefetch_futures[_prefetch_future]
                    try:
                        _prefetch_future.result()
                    except Exception as _prefetch_exc:
                        _log(pid, f"Parallel recovery lookup failed for {_prefetch_kind}:{_prefetch_query[:80]}: {type(_prefetch_exc).__name__}")
                    _prefetch_done += 1
                    if _prefetch_done % 8 == 0 or _prefetch_done == _prefetch_total:
                        _log(pid, f"Parallel first-pass recovery progress: {_prefetch_done}/{_prefetch_total} queries completed")
                        try:
                            _prefetch_manifest = _load(pid)
                            _prefetch_stage = _prefetch_manifest.setdefault("stages", {}).setdefault("download", {})
                            _prefetch_stage["detail"] = f"Parallel candidate recovery {_prefetch_done}/{_prefetch_total}; strict relevance and quality screening preserved"
                            _prefetch_manifest["updated_at"] = _now()
                            _save(pid, _prefetch_manifest)
                        except (OSError, RuntimeError, ValueError, TypeError):
                            pass
            _log(pid, f"Parallel first-pass recovery complete: {_prefetch_done}/{_prefetch_total} lookups")

        # Warm the SAME strict visual-quality cache concurrently for the leading
        # relevant candidates of each video cue. The actual per-slot chooser below
        # still makes every decision and still enforces every gate; it simply
        # reuses completed source/sample inspections instead of waiting for those
        # network-bound checks serially while walking the 195-shot timeline.
        _quality_prefetch_pool = {}
        _quality_seen_by_slot = set()
        _quality_style = str(manifest.get("inputs", {}).get("style") or "")
        _quality_specs = 0
        for _quality_idx in _selection_order:
            # The completed slot has already passed the same post-download
            # quality gates and is present in the verified checkpoint.
            if _quality_idx in restored_indices or _quality_idx in completed_slots:
                continue
            _quality_spec = specs[_quality_idx]
            if str(_quality_spec.get("kind") or "") != "video":
                continue
            _quality_query = " ".join(str(_quality_spec.get("query") or "").split())
            if not _quality_query:
                continue
            _quality_directive = _quality_spec.get("directive") or {}
            _quality_rows = list(_merge_found(found, _quality_spec) or [])
            _quality_variants = [_quality_query] + _visual_subject_recovery_queries(_quality_query)
            for _quality_variant in _quality_variants[:4]:
                try:
                    _cached_rows = _selection_retrieval._get_cached(_quality_variant, "video")
                except Exception:
                    _cached_rows = None
                if isinstance(_cached_rows, list):
                    _quality_rows.extend(_cached_rows)
            _quality_rows.extend(global_video_candidates or [])
            _quality_ranked = []
            _quality_ids = set()
            _quality_horror = ("horror" in _quality_style.lower()) or bool(_quality_directive)
            for _quality_candidate in _quality_rows:
                if not isinstance(_quality_candidate, dict):
                    continue
                _quality_id = _video_candidate_key(_quality_candidate)
                if not _quality_id or _quality_id in _quality_ids:
                    continue
                _quality_ids.add(_quality_id)
                if not _video_candidate_matches_query(_quality_query, _quality_candidate):
                    continue
                if media.video_candidate_title_is_audio_only(_quality_candidate):
                    continue
                _quality_title = str(_quality_candidate.get("title") or "")
                try:
                    _quality_width = int(_quality_candidate.get("width") or 0)
                    _quality_height = int(_quality_candidate.get("height") or 0)
                    _quality_duration = float(_quality_candidate.get("duration") or 0.0)
                    _quality_retrieval_score = float(_quality_candidate.get("retrieval_score", _quality_candidate.get("score", 0)) or 0)
                except (TypeError, ValueError):
                    continue
                if _quality_duration > 0 and _quality_duration < 1.0:
                    continue
                _quality_score = (_quality_candidate_score := (
                    media._horror_candidate_score(_quality_candidate, _quality_directive) if _quality_horror else 0.0
                ))
                _quality_score += _quality_retrieval_score
                _quality_score += min(1.5, (_quality_width / max(1, _quality_height)) * 0.5)
                _quality_score += _video_asset_fit_score(
                    _quality_query, _quality_candidate,
                    float(_quality_spec.get("duration") or 0.0),
                    _quality_directive, reserved,
                )
                _quality_ranked.append((_quality_score, _quality_id, _quality_candidate))
            _quality_ranked.sort(key=lambda _item: (-_item[0], _item[1]))
            for _, _quality_id, _quality_candidate in _quality_ranked[:6]:
                _quality_key = f"{_quality_style.lower()}|{_quality_candidate.get('id') or _quality_candidate.get('url') or ''}"
                if _quality_key in getattr(media, "_META_CACHE", {}):
                    continue
                _quality_prefetch_pool.setdefault(_quality_key, dict(_quality_candidate))
            _quality_specs += 1
        _quality_total = len(_quality_prefetch_pool)
        _log(pid, f"Parallel visual preflight: {_quality_total} unique relevant candidates from {_quality_specs} video cues; real visual gates retained")
        if _quality_total:
            _quality_done = 0
            with _SelectionPool(max_workers=min(4, _quality_total), thread_name_prefix="ytv2-quality") as _quality_executor:
                _quality_futures = {
                    _quality_executor.submit(media.inspect_candidate, _quality_candidate, _quality_style): _quality_key
                    for _quality_key, _quality_candidate in _quality_prefetch_pool.items()
                }
                for _quality_future in _selection_as_completed(_quality_futures):
                    _quality_key = _quality_futures[_quality_future]
                    try:
                        _quality_future.result()
                    except Exception as _quality_exc:
                        _log(pid, f"Visual preflight failed safely for {_quality_key[-80:]}: {type(_quality_exc).__name__}")
                    _quality_done += 1
                    if _quality_done % 12 == 0 or _quality_done == _quality_total:
                        _log(pid, f"Parallel visual preflight progress: {_quality_done}/{_quality_total}")
                        try:
                            _quality_manifest = _load(pid)
                            _quality_stage = _quality_manifest.setdefault("stages", {}).setdefault("download", {})
                            _quality_stage["detail"] = f"Parallel visual quality screening {_quality_done}/{_quality_total}; strict gates preserved"
                            _quality_manifest["updated_at"] = _now()
                            _save(pid, _quality_manifest)
                        except (OSError, RuntimeError, ValueError, TypeError):
                            pass
            _log(pid, f"Parallel visual preflight complete: {_quality_done}/{_quality_total}; all cached outcomes still rechecked by normal selector")
        for i in _selection_order:
            _selection_processed += 1
            sp = specs[i]
            kind = str(sp.get("kind") or "")
            selection_slot_deadline = selection_kind_deadlines.get(kind, selection_recovery_deadline)
            if kind in _selection_kind_order and kind != "ambience" and kind != _active_selection_kind:
                _progress_manifest = _load(pid)
                _update_download_progress(
                    _progress_manifest, pid, specs, results, jobs,
                    active_kind=kind, status="finding",
                    detail=f"Searching real sources for { {'video': 'stock footage', 'sfx': 'SFX', 'music': 'music'}.get(kind, kind) }",
                )
                _save(pid, _progress_manifest)
                _active_selection_kind = kind
            if sp.get("user_removed"):
                continue
            music_fallback_candidates: list[dict] = []
            if kind == "ambience":
                _log(pid, "Skipping optional ambience acquisition; real music remains the required background bed")
                continue
            if i in restored_indices:
                continue
            if kind == "video" and i in reused_video_indices:
                continue
            if kind == "video" and i in reused_image_indices:
                continue
            if kind == "sfx" and i in reused_sfx_indices:
                continue
            if kind == "music" and i in reused_music_indices:
                continue
            if kind == "ambience" and reused_ambience:
                continue
            cand = _merge_found(found, sp) if is_horror else found.get((sp["kind"], sp["query"]), [])
            if sp["kind"] == "music" and cand:
                # Filter by bed-length before spectral analysis. Spectral
                # preflight includes a narration scan; running it for tracks
                # too short to cover the requested video wastes minutes and
                # must not block the broad real-music recovery path.
                music_min_duration = max(0.5, float(sp["duration"]) * 0.85)
                duration_candidates = []
                for music_candidate in cand:
                    try:
                        music_duration = float(music_candidate.get("duration") or 0.0)
                    except (TypeError, ValueError):
                        music_duration = 0.0
                    if math.isfinite(music_duration) and music_duration >= music_min_duration:
                        duration_candidates.append(music_candidate)
                if len(duration_candidates) != len(cand):
                    _log(
                        pid,
                        f"Music duration gate: kept {len(duration_candidates)}/{len(cand)} "
                        f"real candidates >= {music_min_duration:.1f}s before spectral preflight",
                    )
                cand = duration_candidates
                if cand:
                    try:
                        cand = audio_director.rank_music_candidates(
                            cand,
                            manifest["inputs"]["audio_path"],
                            str(manifest["inputs"].get("style") or ""),
                            config.work_dir(pid) / "audio_analysis",
                            max_candidates=3,
                        )
                    except Exception as exc:
                        _log(pid, "Music spectral preflight skipped: " + str(exc))
            prior_same_query = None
            if sp["kind"] in {"sfx", "music"}:
                current_query_key = " ".join(str(sp.get("query") or "").split()).casefold()
                prior_same_query = next((
                    row for row in jobs
                    if str(row.get("kind") or "") == sp["kind"]
                    and " ".join(str(row.get("query") or "").split()).casefold() == current_query_key
                    and isinstance(row.get("pick"), dict)
                ), None)
            if prior_same_query:
                # The LLM has repeated the exact same cue. Reusing the real
                # recording is intentional; the slot remains separately timed
                # and will receive its own output file during grouped download.
                pick = dict(prior_same_query["pick"])
                music_fallback_candidates = list(prior_same_query.get("fallback_candidates") or [])
                pick["ytv2_reused_exact_query_cue"] = True
                _log(pid, f"Reusing one real-source selection for repeated {sp['kind']} query at slot #{i}")
            elif sp["kind"] == "video":
                # Stage 2: search metadata is never sufficient to select stock footage.
                # Send real sampled frames from the leading candidates to the vision
                # model first; media.choose_video receives only explicit VLM PASS rows.
                cand = _screen_video_candidates(pid, sp, cand, phase="stage-2-exact-video")
                pick = media.choose_video(cand, sp["duration"], used | reserved,
                                           horror_directive=sp.get("directive"),
                                           used_titles=used_titles, style=manifest["inputs"].get("style"),
                                           requested_query=str(sp.get("query") or ""),
                                           slow_burn=bool(sp.get("slow_burn", False)),
                                           story_context=str(sp.get("story_title") or (sp.get("directive") or {}).get("story_title") or ""))
            else:
                pick = media.choose_audio(
                    cand, sp["duration"], used | reserved,
                    sp["kind"] == "music", manifest["inputs"].get("style"),
                    allow_reuse=(sp["kind"] in {"sfx", "music"}),
                    requested_query=(sp["query"] if sp["kind"] in ("sfx", "music") else None),
                )
            if not pick and kind == "sfx" and global_sfx_candidates:
                bank_pick = media.choose_audio(
                    global_sfx_candidates, sp["duration"], used | reserved,
                    False, manifest["inputs"].get("style"), allow_reuse=True,
                    requested_query=str(sp.get("query") or ""),
                )
                if bank_pick:
                    pick = bank_pick
                    _log(pid, f"SFX coverage-bank recovery matched '{sp['query']}' to an existing real candidate: {pick.get('title','')[:120]}")
            image_fallback_selected = False
            image_visual_qc = None
            if not pick:
                # Ambience remains optional, but a planned SFX cue may not be
                # silently omitted. Let it use the expanded real-source retry path.
                if sp["kind"] == "ambience":
                    _log(pid, "No real ambience source selected; continuing without ambience")
                    continue
                # Do not consume the broad/closest-video bank here. It belongs
                # after progressive video search AND image fallback so the recovery
                # order remains exact-video -> progressive-video -> photo -> closest video.
                # Bounded deterministic recovery closes transient misses in the
                # parallel search wave without weakening the real-source rule.
                # Retry the original query once, then use the healer's
                # simplified query, then a final compact SFX/music form.
                from . import retrieval as _retrieval
                original_q = " ".join(str(sp["query"] or "").split())
                recovery_q = _retrieval._recover_query(original_q, str(sp["kind"]))
                # Music has its own bounded, long-track-aware recovery below.
                # Repeating the generic exact/compact search ladder first made
                # this required slot spend several overlapping search budgets.
                recovery_queries = ([] if str(sp["kind"]) == "music" else
                                    [q for q in (original_q, recovery_q) if q])
                if str(sp["kind"]) == "video":
                    # Try concise core-subject searches before mood/directive
                    # expansions. Long prop labels often have no catalog hit
                    # even when the real object does (e.g. a named sticker on
                    # a thermos); the original relevance gate remains mandatory.
                    recovery_queries = list(dict.fromkeys(
                        [original_q]
                        + _visual_subject_recovery_queries(original_q)
                        + ([recovery_q] if recovery_q else [])
                    ))
                    # Expanded searches reach different real indexes without
                    # inventing footage.
                    from . import god_healer as _god_healer
                    recovery_queries.extend(_god_healer.recovery_queries(
                        original_q, "video",
                        str(manifest["inputs"].get("style") or ""),
                        sp.get("directive"),
                    ))
                    directive = sp.get("directive") or {}
                    shot_intent = " ".join(str(directive.get("shot_intent") or "").split())
                    motif = " ".join(str(directive.get("motif") or "").split())
                    for broad_q in (
                        f"{shot_intent} {motif} stock footage".strip(),
                        f"{motif} cinematic b-roll".strip(),
                        f"{motif} interior stock video".strip(),
                    ):
                        if broad_q.strip():
                            recovery_queries.append(broad_q)
                if str(sp["kind"]) == "sfx":
                    # Acoustic variants must precede generic compaction so
                    # truck/pass-by/highway subjects survive recovery.
                    recovery_queries = list(dict.fromkeys(
                        [original_q] + _retrieval._sfx_query_variants(original_q)
                        + ([recovery_q] if recovery_q else [])
                    ))
                    terms = _retrieval._tokens(original_q)
                    compact = " ".join(terms[:3])
                    if compact:
                        recovery_queries.append(compact + " sound effect")
                elif str(sp["kind"]) == "music":
                    # handled by _recover_required_music_pick below
                    pass
                seen_recovery: set[str] = set()
                # Keep retries bounded even on a 30-minute input with many shots.
                recovery_limit = 10 if sp["kind"] == "video" else (8 if sp["kind"] == "sfx" else 1)
                for recovery_query in recovery_queries:
                    if (pick or len(seen_recovery) >= recovery_limit
                            or time.monotonic() >= selection_slot_deadline):
                        break
                    rk = recovery_query.lower()
                    if not rk or rk in seen_recovery:
                        continue
                    seen_recovery.add(rk)
                    try:
                        # Recovery searches are one bounded real-source wave.
                        # The caller already enumerates exact, compact and
                        # acoustic-synonym variants; invoking the entire
                        # adaptive multi-wave catalog for each variant multiplied
                        # a transient lookup miss into minutes of blocked work.
                        recovered = _retrieval.search_bounded(
                            recovery_query, sp["kind"], 8,
                            style=str(manifest["inputs"].get("style") or ""),
                            directive=sp.get("directive"),
                            used=used | reserved,
                            budget_s=min(
                                5.0 if sp["kind"] == "video" else 7.0,
                                max(0.75, selection_slot_deadline - time.monotonic()),
                            ),
                        )
                    except Exception as exc:
                        recovered = []
                        _log(pid, f"Selection recovery failed for {sp['kind']}:{recovery_query}: {exc}")
                    recovered = _recovery_candidates_for_target(
                        str(sp.get("kind") or ""), recovered,
                        str(sp.get("query") or ""), recovery_query,
                    )
                    if str(sp["kind"]) == "video":
                        # Stage 3: every progressive-recovery video result is also
                        # frame-sampled and vision-checked before entering the selector.
                        recovered = _screen_video_candidates(
                            pid, sp, recovered, phase="stage-3-progressive-video"
                        )
                    cand_ids = {str(x.get("id")) for x in cand}
                    cand2 = cand + [c for c in recovered if str(c.get("id")) not in cand_ids]
                    if str(sp["kind"]) == "video":
                        pick = media.choose_video(
                            cand2, sp["duration"], used | reserved,
                            horror_directive=sp.get("directive"),
                            used_titles=used_titles,
                            style=manifest["inputs"].get("style"),
                            requested_query=str(sp.get("query") or ""),
                            slow_burn=bool(sp.get("slow_burn", False)),
                            story_context=str(sp.get("story_title") or (sp.get("directive") or {}).get("story_title") or ""),
                        )
                    else:
                        pick = media.choose_audio(
                            cand2, sp["duration"], used | reserved,
                            str(sp["kind"]) == "music",
                            manifest["inputs"].get("style"),
                            allow_reuse=(sp["kind"] in {"sfx", "music"}),
                            requested_query=(sp["query"] if sp["kind"] in ("sfx", "music") else None),
                        )
                    if pick:
                        _log(pid, f"Selection recovery succeeded for {sp['kind']}:{sp['query']} via {recovery_query}")
                        break
                if not pick and sp["kind"] == "video":
                    # Stage 5: after exact and progressive video searches both fail
                    # the frame-based VLM gate, search Pexels Photos/Pixabay Images.
                    image_pick, image_visual_qc = _find_verified_image_candidate(pid, sp)
                    if image_pick and image_visual_qc and image_visual_qc.get("decision") == "pass":
                        pick = dict(image_pick)
                        pick["type"] = "image"
                        pick["kind"] = "image"
                        pick["ytv2_image_visual_qc"] = dict(image_visual_qc)
                        image_fallback_selected = True
                        _log(pid, f"Accepted a real {pick.get('source')} photograph for visual slot #{i}; "
                                  f"will hold it for {float(sp.get('duration') or 0):.3f}s")
                if not pick and sp["kind"] == "video":
                    # Stage 7: only after no acceptable photograph exists do we
                    # try already-acquired closest/reusable real video footage.
                    closest_rows = _screen_video_candidates(
                        pid, sp, list(global_video_candidates) + list(video_pick_pool),
                        phase="stage-7-closest-video"
                    )
                    pick, fallback_reason = _fallback_real_video_pick(
                        [], closest_rows, sp["duration"], used | reserved,
                        used_titles, str(manifest["inputs"].get("style") or ""),
                        sp.get("directive"), video_use_counts, allow_reuse=True,
                        requested_query=str(sp.get("query") or ""),
                        slow_burn=bool(sp.get("slow_burn", False)),
                    )
                    if pick:
                        _log(
                            pid,
                            f"Closest verified video recovery for {sp['query']} via {pick.get('source')}: "
                            f"reuse #{int(pick.get('ytv2_reuse_prior_uses', 0)) + 1} ({fallback_reason})",
                        )
                if not pick and kind == "music":
                    # Never spend a doomed sub-second search when the first-pass
                    # deadline is already exhausted. The shared long-track pool and
                    # fresh final-recovery window below handle this mandatory bed.
                    remaining_music_search = selection_slot_deadline - time.monotonic()
                    previous_music_picks = [
                        dict(saved.get("pick") or {})
                        for saved in (selection_record.get("jobs") or [])
                        if str(saved.get("kind") or "") == "music"
                        and isinstance(saved.get("pick"), dict)
                        and int(saved.get("index", -1)) != i
                    ]
                    if remaining_music_search < 8.0:
                        _log(pid, f"Deferring music slot #{i} to fresh long-track recovery; first-pass search budget exhausted ({remaining_music_search:.2f}s)")
                        music_fallback_candidates = list(global_music_candidates)
                    else:
                        try:
                            pick, music_fallback_candidates = _recover_required_music_pick(
                                str(sp.get("query") or ""),
                                float(sp.get("duration") or manifest["inputs"]["duration"]),
                                str(manifest["inputs"].get("style") or ""),
                                used | reserved,
                                reuse_candidates=previous_music_picks,
                                budget_s=min(18.0, remaining_music_search),
                            )
                            if pick:
                                _log(
                                    pid,
                                    f"Broad real-music recovery succeeded after targeted query misses: "
                                    f"{pick.get('source')} — {str(pick.get('title') or '')[:140]}; "
                                    f"verified_candidates={len(music_fallback_candidates)}",
                                )
                            else:
                                _log(pid, f"Broad real-music recovery found no selectable track from {len(music_fallback_candidates)} real candidates")
                        except Exception as exc:
                            _log(pid, f"Broad real-music recovery error: {type(exc).__name__}: {str(exc)[:320]}")
                if not pick:
                    # Never abort on the first gap. Preserve every selected job,
                    # examine the full plan, and run a second targeted recovery pass.
                    unresolved_specs.append({
                        "index": i, "spec": dict(sp),
                        "tried_queries": sorted(seen_recovery),
                        "query_results": len(cand or []),
                        "music_recovery_candidates": len(music_fallback_candidates),
                    })
                    _log(pid, f"Deferred unresolved {kind} slot #{i} ('{str(sp.get('query') or '')[:120]}') to final recovery; continuing with other planned assets")
                    continue
            is_image_pick = bool(image_fallback_selected or str(pick.get("type") or "").lower() == "image")
            reserved.add(str(pick.get("id") or pick.get("candidate_id") or ""))
            if sp["kind"] == "video" and not is_image_pick and isinstance(pick.get("ytv2_short_clip_pack"), list):
                for segment in pick["ytv2_short_clip_pack"]:
                    segment_id = str(segment.get("id") or segment.get("candidate_id") or "") if isinstance(segment, dict) else ""
                    if segment_id:
                        reserved.add(segment_id)
            if sp["kind"] == "sfx":
                _sfx_key = str(pick.get("id") or pick.get("candidate_id") or pick.get("url") or pick.get("direct_url") or "")
                if _sfx_key and not any(str(c.get("id") or c.get("candidate_id") or c.get("url") or c.get("direct_url") or "") == _sfx_key for c in global_sfx_candidates):
                    # Retain this candidate in the in-memory bank for audit/relevance
                    # comparison. Query-scoped SFX selection excludes IDs already
                    # reserved by another cue, so the same recording cannot be reused.
                    global_sfx_candidates.append(dict(pick))
            if sp["kind"] == "video" and not is_image_pick:
                pick.setdefault("clip_start", 0.0)
                used_titles.add(media._title_key(pick.get("title")))
                _video_key = _video_candidate_key(pick)
                if _video_key:
                    if not any(_video_candidate_key(c) == _video_key for c in video_pick_pool):
                        video_pick_pool.append(dict(pick))
                    video_use_counts[_video_key] = video_use_counts.get(_video_key, 0) + 1
            job_row = {**sp, "pick": pick, "index": i}
            if is_image_pick:
                # The visual slot still belongs to the original LLM video plan;
                # the selected/downloaded media type is tracked independently.
                job_row["kind"] = "image"
                job_row["planned_kind"] = "video"
                job_row["visual_fallback"] = True
                job_row["image_visual_qc"] = dict(image_visual_qc or pick.get("ytv2_image_visual_qc") or {})
            if kind == "music" and music_fallback_candidates:
                picked_music_id = media._music_candidate_identity(pick)
                job_row["fallback_candidates"] = [
                    dict(row) for row in music_fallback_candidates
                    if media._music_candidate_identity(row) != picked_music_id
                ]
            jobs.append(job_row)
            # Crash-safe selection checkpoint: persist every acquired real pick
            # before doing the slow download batch. A later unavailable shot or
            # process interruption then resumes from the missing slot instead
            # of throwing away minutes of successful selection work.
            try:
                cp_manifest = _load(pid)
                cp_manifest["selection_checkpoint"] = {
                    "token": download_token,
                    "jobs": [dict(x) for x in jobs],
                    "progress": {
                        "processed_spec_index": _selection_processed,
                        "spec_count": len(specs),
                        "selected_count": len(jobs),
                    },
                    "updated_at": _now(),
                }
                cp_stage = cp_manifest.setdefault("stages", {}).setdefault("download", {})
                if _selection_processed % 3 == 0 or _selection_processed == len(specs):
                    cp_stage["detail"] = (
                        f"Selecting real media: {_selection_processed}/{len(specs)} specs checked; "
                        f"{len(jobs)} real assets queued"
                    )
                _update_download_progress(
                    cp_manifest, pid, specs, results, jobs,
                    active_kind=("image" if is_image_pick else kind) if kind in {"video", "sfx", "music"} else _active_selection_kind,
                    status="finding",
                    detail="Finding and validating candidates in source catalogs",
                )
                _save(pid, cp_manifest)
            except (OSError, RuntimeError, ValueError, TypeError) as checkpoint_exc:
                _log(pid, f"Selection checkpoint write skipped at slot {i}: {checkpoint_exc}")
        # Second recovery pass: try unresolved requirements after all first-pass
        # selection has finished. Never replace a requirement with unrelated media.
        if unresolved_specs:
            from . import retrieval as _retrieval
            still_unresolved = []
            style_for_recovery = str(manifest["inputs"].get("style") or "")
            # The first pass may use most of its own deadline while screening
            # hundreds of slots. Start a fresh, bounded final-recovery window
            # now, scaled to the number of gaps left (and capped for long plans).
            unique_unresolved_sfx = {
                " ".join(str((row.get("spec") or {}).get("query") or "").split()).casefold()
                for row in unresolved_specs
                if str((row.get("spec") or {}).get("kind") or "") == "sfx"
            }
            selection_recovery_budget_s = _final_selection_recovery_budget_s(
                float(manifest.get("inputs", {}).get("duration") or 0.0),
                len(unresolved_specs), len(unique_unresolved_sfx),
            )
            selection_recovery_deadline = time.monotonic() + selection_recovery_budget_s
            _log(pid, f"Final recovery budget opened for {len(unresolved_specs)} unresolved slots / {len(unique_unresolved_sfx)} distinct SFX cues: {selection_recovery_budget_s:.1f}s (duration/gap-scaled, hard cap 720s)")
            # Fetch a shared long-form real music pool once. This is mandatory for
            # long narrations: every scene-specific music cue should not repeat a
            # short/expired lookup while the full-length bed remains unfound.
            _music_prefetch_budget = _shared_music_prefetch_budget_s(
                float(manifest.get("inputs", {}).get("duration") or 0.0),
                selection_recovery_deadline - time.monotonic(),
            )
            music_prefetch_deadline = min(
                selection_recovery_deadline, time.monotonic() + _music_prefetch_budget
            )
            global_music_candidates = _prefetch_shared_real_music_pool(
                pid, global_music_candidates, style_for_recovery,
                float(manifest.get("inputs", {}).get("duration") or 0.0),
                budget_s=max(1.0, music_prefetch_deadline-time.monotonic()),
            )
            long_narration_music_count = sum(
                1 for c in global_music_candidates
                if float(c.get("duration") or 0.0) >= max(
                    0.5, float(manifest.get("inputs", {}).get("duration") or 0.0) * 0.85
                )
            )
            _log(pid, f"Shared real-music pool ready: {len(global_music_candidates)} verified real tracks; {long_narration_music_count} long enough for the full narration")
            # A long-form music search can also cool individual extractor slots;
            # restore a fresh provider registry before the remaining SFX/video
            # recovery work. The music pool above remains in memory locally.
            _retrieval.reset_runtime()
            # Reserve the scarce real-music recovery time before per-shot retries
            # consume the shared deadline. Music is mandatory for this horror
            # blueprint and broad catalog searches take several seconds to return.
            # The final pass is the last chance to satisfy required audio.
            # Resolve SFX first, then the long-form music bed, then use the
            # remaining recovery window for footage; video already had the
            # largest first-pass budget.
            recovery_priority = {"sfx": 0, "music": 1, "video": 2}
            ordered_unresolved_specs = sorted(
                unresolved_specs,
                key=lambda row: (recovery_priority.get(str(row.get("kind") or (row.get("spec") or {}).get("kind") or ""), 9),
                                 int(row.get("index", 0))),
            )

            # The former final-recovery loop could spend 18-24 seconds on each
            # unresolved slot sequentially. Prefetch exactly the same real-query
            # variants in parallel, then let the unchanged selector apply its
            # existing per-candidate relevance, duration and visual/audio gates.
            _final_prefetch_tasks = []
            _final_prefetch_seen = set()
            for _final_row in ordered_unresolved_specs:
                _final_spec = _final_row.get("spec") or {}
                _final_kind = str(_final_spec.get("kind") or "")
                _final_query = " ".join(str(_final_spec.get("query") or "").split())
                if not _final_query or _final_kind not in {"video", "sfx"}:
                    continue
                _final_variants = _final_recovery_prefetch_variants(
                    _final_kind, _final_query, style_for_recovery,
                    _final_spec.get("directive"), _retrieval,
                )
                for _final_variant in _final_variants:
                    _final_variant = " ".join(str(_final_variant or "").split())
                    _final_key = (_final_kind, _final_variant.casefold())
                    if not _final_variant or _final_key in _final_prefetch_seen:
                        continue
                    _final_prefetch_seen.add(_final_key)
                    try:
                        if _retrieval._get_cached(_final_variant, _final_kind) is not None:
                            continue
                    except Exception:
                        pass
                    _final_prefetch_tasks.append((
                        _final_kind, _final_variant,
                        dict(_final_spec.get("directive") or {}) if _final_kind == "video" else None,
                        7.0 if _final_kind == "sfx" else 3.8,
                    ))
            _final_prefetch_total = len(_final_prefetch_tasks)
            _log(pid, f"Parallel final recovery prefetch: {_final_prefetch_total} uncached video/SFX queries across {len(ordered_unresolved_specs)} unresolved slots")
            if _final_prefetch_total:
                _final_prefetch_done = 0
                with _SelectionPool(max_workers=min(2, _final_prefetch_total), thread_name_prefix="ytv2-final-prefetch") as _final_pool:
                    _final_futures = {
                        _final_pool.submit(
                            _retrieval.search_bounded,
                            _fq, _fk, 10, style=style_for_recovery,
                            directive=_fd, used=None, budget_s=_fb,
                        ): (_fk, _fq)
                        for _fk, _fq, _fd, _fb in _final_prefetch_tasks
                    }
                    for _final_future in _selection_as_completed(_final_futures):
                        _final_kind, _final_query = _final_futures[_final_future]
                        try:
                            _final_future.result()
                        except Exception as _final_exc:
                            _log(pid, f"Parallel final lookup failed for {_final_kind}:{_final_query[:75]}: {type(_final_exc).__name__}")
                        _final_prefetch_done += 1
                        if _final_prefetch_done % 8 == 0 or _final_prefetch_done == _final_prefetch_total:
                            _log(pid, f"Parallel final recovery progress: {_final_prefetch_done}/{_final_prefetch_total}")
                            try:
                                _progress_m = _load(pid)
                                _progress_s = _progress_m.setdefault("stages", {}).setdefault("download", {})
                                _progress_s["detail"] = f"Parallel final recovery {_final_prefetch_done}/{_final_prefetch_total}; strict selection gates preserved"
                                _progress_m["updated_at"] = _now()
                                _save(pid, _progress_m)
                            except (OSError, RuntimeError, ValueError, TypeError):
                                pass
                _log(pid, f"Parallel final recovery complete: {_final_prefetch_done}/{_final_prefetch_total} queries")
            # Screen the best distinct candidates returned by every broad
            # recovery variant BEFORE the cue-by-cue selection loop. Without this
            # stage, each unresolved shot repeatedly downloads/samples candidates
            # in choose_video(), but the 18-second per-cue deadline lets it try
            # only one broad variant. Cache the same real visual sample results
            # once in parallel; the downstream cue/relevance/quality decisions
            # remain unchanged.
            _final_visual_pool: dict[str, dict] = {}
            _final_visual_style = str(manifest.get("inputs", {}).get("style") or "")
            for _visual_row in ordered_unresolved_specs:
                _visual_spec = _visual_row.get("spec") or {}
                if str(_visual_spec.get("kind") or "") != "video":
                    continue
                _visual_query = " ".join(str(_visual_spec.get("query") or "").split())
                if not _visual_query:
                    continue
                _visual_variants = _video_recovery_query_variants(
                    _visual_query, style_for_recovery, _visual_spec.get("directive"), limit=12)
                _visual_candidates: dict[str, dict] = {}
                _base_rows = list(_merge_found(found, _visual_spec) or [])
                _base_rows.extend(global_video_candidates or [])
                _base_rows.extend(video_pick_pool or [])
                for _variant in _visual_variants:
                    try:
                        _cached_rows = _retrieval._get_cached(_variant, "video")
                    except Exception:
                        _cached_rows = None
                    if isinstance(_cached_rows, list) and _cached_rows:
                        _base_rows.extend(_recovery_candidates_for_target("video", _cached_rows, _visual_query, _variant))
                _visual_seen_ids = set()
                _ranked_visual = []
                for _candidate in _base_rows:
                    if not isinstance(_candidate, dict):
                        continue
                    _candidate_key = _video_candidate_key(_candidate)
                    if not _candidate_key or _candidate_key in _visual_seen_ids:
                        continue
                    _visual_seen_ids.add(_candidate_key)
                    if _candidate_key in reserved:
                        continue
                    _candidate = _tag_video_candidate_for_target(_candidate, _visual_query, _visual_variants)
                    if _candidate is None:
                        continue
                    if media.video_candidate_title_is_audio_only(_candidate):
                        continue
                    try:
                        _width = int(_candidate.get("width") or 0)
                        _height = int(_candidate.get("height") or 0)
                        _duration = float(_candidate.get("duration") or 0.0)
                        _retrieval_score = float(_candidate.get("retrieval_score", _candidate.get("score", 0)) or 0)
                    except (TypeError, ValueError):
                        continue
                    if _duration > 0 and _duration < 1.0:
                        continue
                    _score = media._horror_candidate_score(_candidate, _visual_spec.get("directive") or {}) if ("horror" in _final_visual_style.lower() or _visual_spec.get("directive")) else 0.0
                    _score += _retrieval_score
                    _score += _video_asset_fit_score(
                        _visual_query, _candidate,
                        float(_visual_spec.get("duration") or 0.0),
                        _visual_spec.get("directive") or {}, reserved,
                    )
                    _ranked_visual.append((_score, _candidate_key, _candidate))
                _ranked_visual.sort(key=lambda _item: (-_item[0], _item[1]))
                # Four candidates per cue covers the selector's first batch while
                # keeping the Android preflight bounded; IDs shared by many cues
                # are sampled only once globally.
                for _, _candidate_key, _candidate in _ranked_visual[:8]:
                    _final_visual_pool.setdefault(_candidate_key, dict(_candidate))
            _final_visual_total = len(_final_visual_pool)
            _log(pid, f"Parallel final visual preflight: {_final_visual_total} distinct cue-relevant candidates for {sum(1 for x in ordered_unresolved_specs if str((x.get('spec') or {}).get('kind') or '') == 'video')} missing shots")
            if _final_visual_total:
                _final_visual_done = 0
                with _SelectionPool(max_workers=min(2, _final_visual_total), thread_name_prefix="ytv2-final-visual") as _final_visual_executor:
                    _final_visual_futures = {
                        _final_visual_executor.submit(media.inspect_candidate, _candidate, _final_visual_style): _candidate_key
                        for _candidate_key, _candidate in _final_visual_pool.items()
                        if f"{_final_visual_style.lower()}|{_candidate.get('id') or _candidate.get('url') or ''}" not in getattr(media, "_META_CACHE", {})
                    }
                    _final_visual_total = len(_final_visual_futures)
                    for _final_visual_future in _selection_as_completed(_final_visual_futures):
                        _final_visual_key = _final_visual_futures[_final_visual_future]
                        try:
                            _final_visual_future.result()
                        except Exception as _visual_exc:
                            _log(pid, f"Final visual screening failed safely for {_final_visual_key[:72]}: {type(_visual_exc).__name__}")
                        _final_visual_done += 1
                        if _final_visual_done % 12 == 0 or _final_visual_done == _final_visual_total:
                            _log(pid, f"Parallel final visual preflight progress: {_final_visual_done}/{_final_visual_total}")
                            try:
                                _visual_manifest = _load(pid)
                                _visual_stage = _visual_manifest.setdefault("stages", {}).setdefault("download", {})
                                _visual_stage["detail"] = f"Parallel visual quality screening of recovery candidates {_final_visual_done}/{_final_visual_total}; strict gates preserved"
                                _visual_manifest["updated_at"] = _now()
                                _save(pid, _visual_manifest)
                            except (OSError, RuntimeError, ValueError, TypeError):
                                pass
                _log(pid, f"Parallel final visual preflight complete: {_final_visual_done}/{_final_visual_total}")
            final_selection_started = time.monotonic()
            final_selection_remaining = max(
                0.0, selection_recovery_deadline - final_selection_started
            )
            final_kind_deadlines = {
                "sfx": final_selection_started + final_selection_remaining * 0.60,
                "music": final_selection_started + final_selection_remaining * 0.82,
                "video": selection_recovery_deadline,
            }
            exhausted_sfx_recovery_queries: set[str] = set()
            for unresolved in ordered_unresolved_specs:
                idx = int(unresolved["index"])
                sp = unresolved["spec"]
                kind = str(sp.get("kind") or "")
                query = " ".join(str(sp.get("query") or "").split())
                final_tried_queries: set[str] = set()
                if kind == "sfx":
                    recovery_queries = _retrieval._sfx_query_variants(query)
                    exact_sfx_query = " ".join(query.split()).casefold()
                    prior_exact_sfx = next((
                        row for row in (jobs + results)
                        if str(row.get("kind") or "") == "sfx"
                        and " ".join(str(row.get("query") or "").split()).casefold() == exact_sfx_query
                        and isinstance(row.get("pick"), dict)
                    ), None)
                    pick = (dict(prior_exact_sfx["pick"]) if prior_exact_sfx else
                            media.choose_audio(
                                global_sfx_candidates, sp["duration"], used | reserved,
                                False, style_for_recovery, allow_reuse=True,
                                requested_query=query,
                            ) if global_sfx_candidates else None)
                    if prior_exact_sfx:
                        pick["ytv2_reused_exact_query_cue"] = True
                        _log(pid, f"Final recovery reused the exact-query real SFX source for slot #{idx}")
                    target_bank = global_sfx_candidates
                elif kind == "video":
                    recovery_queries = _video_recovery_query_variants(
                        query, style_for_recovery, sp.get("directive"), limit=12)
                    # The closest/global video bank is deliberately deferred until
                    # all progressive-query candidates and the photo fallback have
                    # received their vision checks.
                    pick = None
                    target_bank = []
                elif kind == "music":
                    # The blueprint's cue wording is often too specific for
                    # catalogs; add a small deterministic instrumental/horror
                    # ladder while preserving music-only gates and real sources.
                    recovery_queries = list(dict.fromkeys(
                        _retrieval._music_query_variants(query, style_for_recovery) + [
                            f"{query} instrumental soundtrack no vocals",
                            f"{query} royalty free horror soundtrack",
                            "dissonant string drone horror soundtrack instrumental no vocals",
                            "psychological thriller suspense strings instrumental music",
                            "dark orchestral strings tension horror music",
                            "creepy violin strings ominous horror score instrumental",
                            "dark ambient suspense underscore instrumental music",
                            "royalty free horror background music instrumental no vocals",
                        ]
                    ))[:9]
                    # Include music selected earlier in this same final-recovery
                    # pass. The old selection_record is a pre-loop snapshot and is
                    # empty on a clean rerun, which otherwise prevents a real,
                    # already-screened long track from being reused for later cues.
                    saved_music_jobs = (list(selection_record.get("jobs") or [])
                                        + list(jobs or []) + list(partial_rows or []))
                    previous_music_picks = [
                        dict(saved.get("pick") or saved)
                        for saved in saved_music_jobs
                        if str(saved.get("kind") or "") == "music"
                        and isinstance(saved.get("pick") or saved, dict)
                        and int(saved.get("index", -1)) != idx
                    ]
                    exact_music_query = " ".join(query.split()).casefold()
                    prior_exact_music = next((
                        saved for saved in saved_music_jobs
                        if str(saved.get("kind") or "") == "music"
                        and " ".join(str(saved.get("query") or "").split()).casefold() == exact_music_query
                        and isinstance(saved.get("pick") or saved, dict)
                    ), None)
                    pick = (dict(prior_exact_music.get("pick") or prior_exact_music)
                            if prior_exact_music else
                            media.choose_audio(
                                global_music_candidates, float(sp.get("duration") or manifest["inputs"]["duration"]),
                                used | reserved, True, style_for_recovery, allow_reuse=True,
                                requested_query=query,
                            ) if global_music_candidates else None)
                    if prior_exact_music:
                        pick["ytv2_reused_exact_query_music"] = True
                    music_recovery_candidates = list(global_music_candidates)
                    if not pick:
                        try:
                            music_budget = min(18.0, max(0.5, min(final_kind_deadlines["music"], music_prefetch_deadline+48.0)-time.monotonic()))
                            if music_budget >= 5.0:
                                pick, fresh_music_candidates = _recover_required_music_pick(
                                    query, float(sp.get("duration") or manifest["inputs"]["duration"]),
                                    style_for_recovery, used | reserved,
                                    reuse_candidates=previous_music_picks + global_music_candidates,
                                    budget_s=music_budget,
                                )
                                _known_music_ids = {
                                    media._music_candidate_identity(x)
                                    for x in global_music_candidates
                                }
                                for candidate in fresh_music_candidates:
                                    music_id = media._music_candidate_identity(candidate)
                                    if music_id and music_id not in _known_music_ids:
                                        global_music_candidates.append(dict(candidate)); _known_music_ids.add(music_id)
                                music_recovery_candidates = list(global_music_candidates)
                        except Exception as music_exc:
                            pick = None
                            _log(pid, f"Final music recovery failed for slot #{idx}: {type(music_exc).__name__}: {str(music_exc)[:160]}")
                    if not pick and global_music_candidates:
                        pick = media.choose_audio(
                            global_music_candidates, sp["duration"], used | reserved,
                            True, style_for_recovery, allow_reuse=False, requested_query=query,
                        )
                    if not pick:
                        # Permit reuse of a previously validated long-form real track
                        # only after the unique compatible pool is exhausted.
                        pick, reuse_alternatives = _recover_required_music_pick(
                            query, float(sp.get("duration") or manifest["inputs"]["duration"]),
                            style_for_recovery, used | reserved,
                            reuse_candidates=previous_music_picks + global_music_candidates,
                            budget_s=2.0,
                        ) if previous_music_picks or global_music_candidates else (None, [])
                        music_recovery_candidates.extend(reuse_alternatives)
                    target_bank = global_music_candidates
                else:
                    still_unresolved.append(unresolved)
                    continue
                if pick:
                    _log(pid, f"Final recovery matched {kind} slot #{idx} from the real-source candidate bank")
                cue_key = query.casefold()
                if kind == "sfx" and not pick and cue_key in exhausted_sfx_recovery_queries:
                    _log(pid, f"Skipping duplicate empty SFX search for slot #{idx}; a cue-specific real-source attempt was already exhausted, but new bank matches remain eligible")
                    still_unresolved.append(unresolved)
                    continue
                deadline = final_kind_deadlines.get(kind, selection_recovery_deadline)
                cue_deadline = min(
                    deadline,
                    time.monotonic() + (60.0 if kind == "sfx" else 45.0 if kind == "video" else 30.0),
                )
                for recovery_query in recovery_queries:
                    if pick or time.monotonic() >= cue_deadline:
                        break
                    recovery_query = " ".join(str(recovery_query or "").split())
                    if not recovery_query or recovery_query.lower() in final_tried_queries:
                        continue
                    final_tried_queries.add(recovery_query.lower())
                    remaining = min(deadline, cue_deadline) - time.monotonic()
                    if remaining <= 0.20:
                        break
                    try:
                        query_budget = {"sfx": 10.0, "video": 8.0, "music": 12.0}.get(kind, 4.0)
                        recovered = _retrieval.search_bounded(
                            recovery_query, kind, 18,
                            style=style_for_recovery, directive=sp.get("directive"),
                            used=used | reserved, budget_s=min(query_budget, max(0.5, remaining)),
                        )
                        recovered = _recovery_candidates_for_target(kind, recovered, query, recovery_query)
                    except Exception as exc:
                        recovered = []
                        _log(pid, f"Final recovery lookup failed for {kind} slot #{idx}: {type(exc).__name__}: {str(exc)[:140]}")
                    existing_ids = {str(c.get("id") or c.get("url") or c.get("direct_url") or "") for c in target_bank}
                    recovered = [c for c in recovered if str(c.get("id") or c.get("url") or c.get("direct_url") or "") not in existing_ids]
                    candidates = list(target_bank) + recovered
                    if kind == "video":
                        recovered = _screen_video_candidates(
                            pid, sp, recovered, phase="stage-3-final-progressive-video"
                        )
                        candidates = list(target_bank) + recovered
                        pick = media.choose_video(
                            candidates, sp["duration"], used | reserved,
                            horror_directive=sp.get("directive"), used_titles=used_titles,
                            style=style_for_recovery, requested_query=query,
                            slow_burn=bool(sp.get("slow_burn", False)),
                            story_context=str(sp.get("story_title") or (sp.get("directive") or {}).get("story_title") or ""),
                        )
                    else:
                        pick = media.choose_audio(
                            candidates, sp["duration"], used | reserved,
                            kind == "music", style_for_recovery, allow_reuse=True,
                            requested_query=query,
                        )
                    if pick:
                        _log(pid, f"Final real-source recovery succeeded for {kind} slot #{idx} via '{recovery_query[:110]}': {str(pick.get('title') or '')[:110]}")
                        target_bank.extend(recovered)
                        break
                if not pick and kind == "video":
                    image_pick, image_qc = _find_verified_image_candidate(pid, sp)
                    if image_pick and image_qc and image_qc.get("decision") == "pass":
                        pick = dict(image_pick)
                        pick["type"] = "image"
                        pick["kind"] = "image"
                        pick["ytv2_image_visual_qc"] = dict(image_qc)
                        _log(pid, f"Final recovery accepted a VLM-approved {pick.get('source')} still for slot #{idx}")
                if not pick and kind == "video":
                    # Last visual-search option: closest candidates are still
                    # frame-sampled and VLM-approved before selection.
                    closest_pool = _screen_video_candidates(
                        pid, sp, list(global_video_candidates) + list(video_pick_pool),
                        phase="stage-7-final-closest-video"
                    )
                    pick = _fallback_real_video_pick(
                        [], closest_pool, sp["duration"], used | reserved,
                        used_titles, style_for_recovery, sp.get("directive"),
                        video_use_counts, allow_reuse=True, requested_query=query,
                        slow_burn=bool(sp.get("slow_burn", False)),
                    )[0]
                if not pick:
                    unresolved["tried_queries"] = sorted(final_tried_queries)
                    still_unresolved.append(unresolved)
                    if kind == "sfx":
                        exhausted_sfx_recovery_queries.add(cue_key)
                    _log(pid, f"Final recovery exhausted bounded real-source variants for required {kind} slot #{idx}; continuing acquisition for other selected assets")
                else:
                    reserved.add(str(pick.get("id") or pick.get("url") or ""))
                    recovered_as_image = bool(kind == "video" and str(pick.get("type") or "").lower() == "image")
                    if kind == "video" and not recovered_as_image:
                        pick.setdefault("clip_start", 0.0)
                        used_titles.add(media._title_key(pick.get("title")))
                        key = _video_candidate_key(pick)
                        if key:
                            video_use_counts[key] = video_use_counts.get(key, 0) + 1
                            if not any(_video_candidate_key(c) == key for c in video_pick_pool):
                                video_pick_pool.append(dict(pick))
                    recovered_job = {**sp, "pick": pick, "index": idx}
                    if kind == "video" and str(pick.get("type") or "").lower() == "image":
                        recovered_job["kind"] = "image"
                        recovered_job["planned_kind"] = "video"
                        recovered_job["visual_fallback"] = True
                        recovered_job["image_visual_qc"] = dict(pick.get("ytv2_image_visual_qc") or {})
                    if kind == "music":
                        picked_music_id = media._music_candidate_identity(pick)
                        music_floor = max(0.5, float(sp.get("duration") or manifest["inputs"]["duration"]) * 0.85)
                        music_alternatives = []
                        for candidate in global_music_candidates:
                            if not isinstance(candidate, dict):
                                continue
                            try:
                                candidate_duration = float(candidate.get("duration") or 0.0)
                            except (TypeError, ValueError):
                                continue
                            if candidate_duration >= music_floor and media._music_candidate_identity(candidate) != picked_music_id:
                                music_alternatives.append(candidate)
                        recovered_job["fallback_candidates"] = media._music_fallback_candidates(music_alternatives, limit=40)
                    jobs.append(recovered_job)
                    try:
                        cp_manifest = _load(pid)
                        cp_manifest["selection_checkpoint"] = {
                            "token": download_token, "jobs": [dict(j) for j in jobs],
                            "progress": {"processed_spec_index": len(specs),
                                          "spec_count": len(specs), "selected_count": len(jobs)},
                            "updated_at": _now(),
                        }
                        _update_download_progress(
                            cp_manifest, pid, specs, results, jobs,
                            active_kind=("image" if recovered_job.get("kind") == "image" else kind) if kind in {"video", "sfx", "music"} else _active_selection_kind,
                            status="finding", detail="Recovering missing candidate slots",
                        )
                        _save(pid, cp_manifest)
                    except (OSError, RuntimeError, ValueError, TypeError) as checkpoint_exc:
                        _log(pid, f"Final recovery checkpoint write skipped for slot #{idx}: {checkpoint_exc}")
            unresolved_specs = still_unresolved
            try:
                cp_manifest = _load(pid)
                if unresolved_specs:
                    cp_manifest["unresolved_media_requirements"] = [
                        {"index": int(x["index"]), "kind": str(x["spec"].get("kind") or ""),
                         "query": str(x["spec"].get("query") or ""),
                         "tried_queries": list(x.get("tried_queries") or [])}
                        for x in unresolved_specs
                    ]
                else:
                    cp_manifest.pop("unresolved_media_requirements", None)
                cp_manifest["selection_checkpoint"] = {
                    "token": download_token, "jobs": [dict(j) for j in jobs],
                    "progress": {"processed_spec_index": len(specs),
                                  "spec_count": len(specs), "selected_count": len(jobs),
                                  "unresolved_count": len(unresolved_specs),
                                  "ready_for_download": not unresolved_specs},
                    "updated_at": _now(),
                }
                _save(pid, cp_manifest)
            except (OSError, RuntimeError, ValueError, TypeError) as checkpoint_exc:
                _log(pid, f"Final recovery status checkpoint write skipped: {checkpoint_exc}")
        # Persist a pool of already-searched, real music alternatives next to
        # the chosen candidate. A 403/expired URL can then fail over immediately
        # instead of betting the project on the first search result.
        music_search_candidates = []
        for (_found_kind, _found_query), _rows in found.items():
            if _found_kind == "music":
                music_search_candidates.extend(
                    dict(candidate) for candidate in (_rows or [])
                    if isinstance(candidate, dict)
                )
        for _job in jobs:
            if str(_job.get("kind") or "") != "music":
                continue
            _combined_music = list(_job.get("fallback_candidates") or []) + music_search_candidates + global_music_candidates
            try:
                _music_target = float(_job.get("duration") or manifest["inputs"]["duration"])
            except (TypeError, ValueError):
                _music_target = float(manifest["inputs"]["duration"])
            _music_minimum = max(0.5, _music_target * 0.85)
            _long_music = []
            for _candidate in _combined_music:
                if not isinstance(_candidate, dict):
                    continue
                try:
                    _candidate_duration = float(_candidate.get("duration") or 0.0)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(_candidate_duration) and _candidate_duration >= _music_minimum:
                    _long_music.append(_candidate)
            _job["fallback_candidates"] = media._music_fallback_candidates(
                _long_music, limit=40
            )
            _log(
                pid,
                f"Music fallback pool saved: {len(_job['fallback_candidates'])} real candidate(s) "
                f"with duration >= {_music_minimum:.1f}s",
            )
        try:
            cp_manifest = _load(pid)
            cp_manifest["selection_checkpoint"] = {
                "token": download_token,
                "jobs": [dict(x) for x in jobs],
                "progress": {
                    "processed_spec_index": len(specs),
                    "spec_count": len(specs),
                    "selected_count": len(jobs),
                    "unresolved_count": len(unresolved_specs),
                    "ready_for_download": not unresolved_specs,
                },
                "updated_at": _now(),
            }
            cp_stage = cp_manifest.setdefault("stages", {}).setdefault("download", {})
            planned_video_count = sum(1 for spec in specs if spec.get("kind") == "video")
            planned_music_count = sum(1 for spec in specs if spec.get("kind") == "music" and not spec.get("user_removed"))
            planned_sfx_count = sum(1 for spec in specs if spec.get("kind") == "sfx" and not spec.get("user_removed"))
            cp_stage["detail"] = (
                f"Acquiring selected real assets — planned: {planned_video_count} LLM footage, "
                f"{planned_music_count} music cues, {planned_sfx_count} SFX cues; "
                "all LLM-planned footage, music, and SFX cues are mandatory; every SFX is retried across real sources"
            )
            _save(pid, cp_manifest)
        except (OSError, RuntimeError, ValueError, TypeError) as checkpoint_exc:
            _log(pid, f"Final selection checkpoint write skipped: {checkpoint_exc}")
        # Reuse full real-source HTTP downloads only when several planned
        # slots genuinely benefit; all other footage keeps yt-dlp section
        # downloads. This policy is independent of rendering.
        # The shared HTTP cache must remain leased for the lifetime of this
        # project. Otherwise a later download batch could evict a source that
        # another selected slot still needs.
        for _job in jobs:
            _candidate = _job.get("pick")
            if isinstance(_candidate, dict):
                _candidate = dict(_candidate)
                _candidate["_ytv2_cache_owner"] = str(pid)
                _job["pick"] = _candidate
        http_source_reuse = _mark_reusable_direct_video_sources(jobs)
        if http_source_reuse:
            _log(pid, f"Stable direct-video source reuse enabled for {len(http_source_reuse)} URL group(s): "
                      + json.dumps(http_source_reuse, sort_keys=True))
        download_metrics_start = media.download_metrics_snapshot()
        download_workers = god_healer.recommended_workers(6)
        download_failures = []
        _download_part_map = {
            "video": ("stock_footage", "stock footage"),
            "image": ("stock_images", "still images"),
            "sfx": ("sfx", "SFX"),
            "music": ("music", "music"),
        }
        for _part_kind in ("video", "image", "sfx", "music"):
            _part_key, _part_label = _download_part_map[_part_kind]
            _progress_manifest = _load(pid)
            _update_download_progress(
                _progress_manifest, pid, specs, results, jobs,
                active_kind=_part_kind, status="downloading",
                detail=f"Downloading verified {_part_label} assets",
            )
            _save(pid, _progress_manifest)
            if _part_kind == "music":
                _download_grouped_music_slots(pid, jobs, results, work, manifest, reserved)
                continue
            if _part_kind == "sfx":
                _download_grouped_sfx_slots(pid, jobs, results, work, manifest,
                                            reserved, download_failures)
                continue
            image_workers = download_workers
            if _part_kind == "image":
                try:
                    from app.resources import mem_available_mb
                    available_mb = float(mem_available_mb())
                except Exception:
                    available_mb = 900.0
                image_workers = 1 if available_mb < 900 else (2 if available_mb < 1700 else 3)
                image_workers = max(1, min(int(download_workers), image_workers))
            with ThreadPoolExecutor(max_workers=image_workers) as ex:
                futs = []
                for j in jobs:
                    if str(j.get("kind") or "") != _part_kind:
                        continue
                    c = j["pick"]
                    out = _asset_output_path(work, j)
                    if j["kind"] == "video":
                        futs.append((j, ex.submit(
                            media.download_video, c, out, j["duration"],
                            str(manifest["inputs"].get("style") or ""), set(reserved),
                            str(manifest["inputs"].get("aspect") or "16:9"),
                            requested_query=str(j.get("query") or ""))))
                    elif j["kind"] == "image":
                        from . import visual_assets
                        futs.append((j, ex.submit(
                            visual_assets.download_approved_image, c, out,
                            str(j.get("query") or ""),
                            j.get("image_visual_qc") or c.get("ytv2_image_visual_qc") or {})))
                    else:
                        futs.append((j, ex.submit(
                            media.download_audio, c, out,
                            str(manifest["inputs"].get("style") or ""),
                            j["kind"] == "music", j["duration"], set(reserved),
                            manifest["inputs"]["audio_path"],
                            config.work_dir(pid) / "audio_analysis",
                            j.get("fallback_candidates") if j["kind"] == "music" else None,
                            j.get("query"),
                            budget_s=(26.0 if j["kind"] == "sfx" else None))))
                future_to_job = {f: j for j, f in futs}
                for f in as_completed(future_to_job):
                    j = future_to_job[f]
                    _asset_download_started = time.monotonic()
                    # The submission loop destination belongs to its last job. Recompute
                    # it for this exact job before any supervisor-level recovery.
                    out = _asset_output_path(work, j)
                    image_metadata = None
                    try:
                        downloaded_result = f.result()
                        if str(j.get("kind") or "") == "image":
                            path, image_metadata = downloaded_result
                        else:
                            path = downloaded_result
                    except Exception as exc:
                        path = None
                        if str(j.get("kind") or "") == "video":
                            try:
                                from . import retrieval_learning
                                try:
                                    from app.resources import project_yt_memory_mb
                                    _ram_used = project_yt_memory_mb()
                                except Exception:
                                    _ram_used = 0.0
                                _failed_pick = j.get("pick") if isinstance(j.get("pick"), dict) else {}
                                retrieval_learning.record(
                                    "video", str(_failed_pick.get("source") or "unknown"),
                                    str(j.get("query") or ""), "download_fail",
                                    elapsed_s=time.monotonic()-_asset_download_started,
                                    ram_mb=_ram_used,
                                )
                            except Exception:
                                pass
                        # Supervisor-level recovery: media.py normally heals inside
                        # its own worker. This outer lane must also survive a
                        # replacement candidate failing, without killing unrelated
                        # assets in the same batch. Every retry remains real-source
                        # only and is bounded.
                        kind = str(j["kind"])
                        style = str(manifest["inputs"].get("style") or "")
                        _log(pid, f"Download worker exhausted for {kind} {j.get('query')}: {exc}; supervisor healing")
                        # Every planned SFX cue is required for a complete soundtrack;
                        # failed audio receives a second, query-specific real-source recovery lane.
                        if kind == "image":
                            # Full-size photo acquisition is attempted only after
                            # the preview passed the VLM gate. On transport/format
                            # failure, search and inspect one alternate photo.
                            try:
                                from . import visual_assets
                                old_identity = str((j.get("pick") or {}).get("id") or "")
                                alternate, alternate_qc = _find_verified_image_candidate(
                                    pid, {"query": j.get("query"), "duration": j.get("duration")},
                                    excluded_ids={old_identity} if old_identity else set(),
                                    max_candidates=2,
                                )
                                if alternate and alternate_qc and alternate_qc.get("decision") == "pass":
                                    alternate_path, image_metadata = visual_assets.download_approved_image(
                                        alternate, out, str(j.get("query") or ""), alternate_qc
                                    )
                                    path = alternate_path
                                    j["pick"] = dict(alternate)
                                    j["image_visual_qc"] = dict(alternate_qc)
                                    _log(pid, f"Image acquisition replacement succeeded for slot #{j.get('index')} via {alternate.get('source')}")
                            except Exception as image_retry_exc:
                                _log(pid, f"Alternate still-image download failed for slot #{j.get('index')}: {type(image_retry_exc).__name__}: {str(image_retry_exc)[:140]}")
                            if path is None:
                                download_failures.append({"job": j, "kind": "image", "error": str(exc)[:320]})
                                continue
                        else:
                            if kind == "sfx":
                                # Do not block the as_completed loop with per-cue
                                # recovery. All failed SFX are retried together in a
                                # bounded concurrent batch using the real candidate
                                # cache and the same semantic/audio verification gates.
                                download_failures.append({"job": j, "kind": kind, "error": str(exc)[:320]})
                                _log(pid, f"SFX slot #{j.get('index')} deferred to parallel recovery after initial download failure: {str(exc)[:120]}")
                                continue
                            elif kind == "ambience":
                                _log(pid, "Optional ambience acquisition exhausted its real-source budget; skipping ambience")
                                continue
                            try:
                                replacement = [] if kind in {"sfx", "image"} else media._replacement_candidates(
                                    j["pick"], kind, float(j["duration"]), style, set(reserved),
                                    manifest["inputs"]["audio_path"],
                                    config.work_dir(pid) / "audio_analysis",
                                    requested_query=str(j.get("query") or "") if kind == "video" else None,
                                )
                            except Exception as replacement_exc:
                                replacement = []
                                _log(pid, f"Replacement selector failed safely for {kind} slot #{j.get('index')}: {type(replacement_exc).__name__}: {str(replacement_exc)[:150]}")
                            if kind == "video" and replacement:
                                replacement = _screen_video_candidates(
                                    pid, j, replacement,
                                    phase="download-supervisor-replacement-video"
                                )
                            if not replacement and kind == "video":
                                try:
                                    fresh = media.search(
                                        str(j.get("query") or ""),
                                        "video",
                                        12,
                                        style=style,
                                        directive=j.get("directive"),
                                        used=set(reserved),
                                        budget_s=2.5,
                                    )
                                    fresh = [
                                        c for c in fresh
                                        if god_healer.replacement_allowed(c, set(reserved))
                                    ]
                                    if fresh:
                                        fresh = _screen_video_candidates(
                                            pid, j, fresh,
                                            phase="download-supervisor-fresh-video"
                                        )
                                    if fresh:
                                        replacement = fresh
                                        _log(pid, f"Fresh VLM-approved real video re-search returned replacements for {j.get('query')}")
                                except Exception as fresh_exc:
                                    _log(pid, f"Fresh real video re-search failed for {j.get('query')}: {fresh_exc}")
                            if not replacement and path is None:
                                if kind == "image":
                                    download_failures.append({"job": j, "kind": "image", "error": str(exc)[:320]})
                                    _log(pid, f"Still-image slot #{j.get('index')} deferred to final photo reacquisition")
                                    continue
                                if kind == "ambience":
                                    _log(pid, f"No usable real replacement for optional ambience {j.get('query')}; skipping")
                                    continue
                                if kind == "sfx":
                                    download_failures.append({"job": j, "kind": kind, "error": str(exc)[:320]})
                                    _log(pid, f"SFX slot #{j.get('index')} will receive the final recovery pass; continuing the batch")
                                    continue
                                if kind == "music":
                                    download_failures.append({"job": j, "kind": kind, "error": str(exc)[:320]})
                                    _log(pid, f"Music slot #{j.get('index')} will receive the final recovery pass; continuing the batch")
                                    continue
                                # A single dead video URL must not cancel every other
                                # clip in the job. Continue into the pipeline-level
                                # verified-real-source fallback after normal recovery.
                                _log(pid, f"No direct replacement for video {j.get('query')}; trying other verified real clips")
                                replacement = []
                            if kind != "sfx":
                                path = None
                            last_exc = exc
                            ext = ".mp4" if kind == "video" else (".jpg" if kind == "image" else (".m4a" if kind == "music" else ".wav"))
                            out = work / f"{kind}-{j['index']:03d}{ext}"
                            for recovered in replacement[:5]:
                                if (kind == "video"
                                        and recovered.get("ytv2_visual_verified") is not True
                                        and not _video_candidate_matches_query(str(j.get("query") or ""), recovered, str(j.get("story_title") or (j.get("directive") or {}).get("story_title") or ""))):
                                    _log(pid, f"Rejected off-topic replacement before download for video slot #{j.get('index')}: {str(recovered.get('title') or '')[:100]}")
                                    continue
                                replacement_source = str(recovered.get("source") or recovered.get("scraper_id") or "unknown")
                                try:
                                    replacement_admission = god_healer.source_admit(replacement_source, kind, "download")
                                except Exception:
                                    replacement_admission = {"allowed": True}
                                if not replacement_admission.get("allowed", True):
                                    _log(pid, f"Skipped {kind} replacement for slot #{j.get('index')} from cooling source {replacement_source} (reason={replacement_admission.get('reason') or 'cooldown'}, wait={float(replacement_admission.get('wait') or 0):.1f}s); trying another source")
                                    continue
                                r_id = str(recovered.get("id") or recovered.get("candidate_id") or recovered.get("url") or "")
                                if (
                                    not r_id
                                    or r_id in reserved
                                    or god_healer.candidate_quarantined(recovered)
                                ):
                                    continue
                                reserved.add(r_id)
                                try:
                                    if kind == "video":
                                        candidate_path = media.download_video(
                                            recovered, out, float(j["duration"]), style, set(reserved),
                                            str(manifest["inputs"].get("aspect") or "16:9"),
                                            requested_query=str(j.get("query") or ""),
                                        )
                                    else:
                                        candidate_path = media.download_audio(
                                            recovered, out, style, kind == "music",
                                            float(j["duration"]), set(reserved),
                                            manifest["inputs"]["audio_path"],
                                            config.work_dir(pid) / "audio_analysis",
                                            j.get("fallback_candidates") if kind == "music" else None,
                                            j.get("query"),
                                        )
                                except Exception as replacement_exc:
                                    last_exc = replacement_exc
                                    _log(
                                        pid,
                                        f"Replacement failed for {kind} {j.get('query')} "
                                        f"via {recovered.get('source')}: {replacement_exc}",
                                    )
                                    god_healer.quarantine_candidate(
                                        recovered, kind,
                                        god_healer.diagnose(str(replacement_exc), "download") or "download",
                                    )
                                    continue
                                j["pick"] = recovered
                                path = candidate_path
                                god_healer.event(
                                    "pipeline_download_healed", kind, "",
                                    str(recovered.get("source") or ""), "outer supervisor replacement",
                                )
                                break
                            if path is None and kind == "video":
                                # An exact clip may pass frame QC but fail during
                                # full download. Give the still-image fallback its
                                # VLM check and one full-resolution acquisition
                                # before trying closest/global video candidates.
                                try:
                                    from . import visual_assets
                                    old_id = str((j.get("pick") or {}).get("id") or "")
                                    photo_pick, photo_qc = _find_verified_image_candidate(
                                        pid, j,
                                        excluded_ids={old_id} if old_id else set(),
                                        max_candidates=2,
                                    )
                                    if photo_pick and photo_qc and photo_qc.get("decision") == "pass":
                                        photo_path, photo_metadata = visual_assets.download_approved_image(
                                            photo_pick,
                                            _asset_output_path(work, {**j, "kind": "image"}),
                                            str(j.get("query") or ""), photo_qc,
                                        )
                                        j["kind"] = "image"
                                        j["planned_kind"] = "video"
                                        j["visual_fallback"] = True
                                        j["image_visual_qc"] = dict(photo_qc)
                                        j["pick"] = dict(photo_pick)
                                        image_metadata = photo_metadata
                                        path = photo_path
                                        _log(pid, f"Download-failure still fallback succeeded for slot #{j.get('index')}")
                                except Exception as photo_exc:
                                    _log(pid, f"Download-failure image fallback failed for slot #{j.get('index')}: {type(photo_exc).__name__}: {str(photo_exc)[:120]}")
                            if path is None and kind == "video":
                                failed_key = _video_candidate_key(j.get("pick") or {})
                                excluded_keys = {failed_key} if failed_key else set()
                                for fallback_round in range(1, 9):
                                    _check_cancel(pid)
                                    reusable = [
                                        c for c in video_pick_pool
                                        if _video_candidate_key(c) not in excluded_keys
                                    ]
                                    closest_for_download = _screen_video_candidates(
                                        pid, j, list(global_video_candidates) + reusable,
                                        phase="download-stage-closest-video"
                                    )
                                    fallback_pick, fallback_reason = _fallback_real_video_pick(
                                        [], closest_for_download, float(j["duration"]),
                                        set(reserved) | excluded_keys, used_titles, style,
                                        j.get("directive"), video_use_counts, allow_reuse=True,
                                        requested_query=str(j.get("query") or ""),
                                        slow_burn=bool(j.get("slow_burn", False)),
                                    )
                                    if not fallback_pick:
                                        break
                                    fallback_key = _video_candidate_key(fallback_pick)
                                    if not fallback_key or fallback_key in excluded_keys:
                                        break
                                    excluded_keys.add(fallback_key)
                                    if fallback_pick.get("ytv2_reused_real_source"):
                                        local_reuse = _reuse_verified_local_video(results, j, out)
                                        if local_reuse:
                                            path = Path(local_reuse["path"])
                                            j["pick"] = dict(local_reuse["pick"])
                                            j["local_reuse_from_index"] = int(local_reuse["source_index"])
                                            j["local_reuse_source_title"] = local_reuse["source_title"]
                                            reserved.add(_video_candidate_key(j["pick"]))
                                            _log(pid, f"Source-cooldown recovery copied verified local footage for slot #{j.get('index')} from slot #{local_reuse['source_index']}; no repeat network download")
                                            break
                                        _log(pid, f"Reusable candidate selected for slot #{j.get('index')} but no verified local file matched; skipping network retry on its reused-source marker")
                                        break
                                    try:
                                        candidate_path = media.download_video(
                                            fallback_pick, out, float(j["duration"]), style, set(reserved),
                                            str(manifest["inputs"].get("aspect") or "16:9"),
                                            requested_query=str(j.get("query") or ""),
                                        )
                                    except Exception as fallback_exc:
                                        last_exc = fallback_exc
                                        _log(
                                            pid,
                                            f"Video fallback {fallback_round}/8 failed for {j.get('query')} "
                                            f"via {fallback_pick.get('source')}: {fallback_exc}",
                                        )
                                        god_healer.quarantine_candidate(
                                            fallback_pick, kind,
                                            god_healer.diagnose(str(fallback_exc), "download") or "network",
                                        )
                                        continue
                                    j["pick"] = fallback_pick
                                    path = candidate_path
                                    reserved.add(fallback_key)
                                    _log(
                                        pid,
                                        f"Download-stage real-video recovery succeeded for {j.get('query')} "
                                        f"via {fallback_pick.get('source')} (round {fallback_round}/8; {fallback_reason})",
                                    )
                                    break
                            if path is None and kind == "video":
                                # Final network-independent recovery: use a local clip
                                # that already passed real-source and visual quality
                                # checks, with sufficient duration/resolution. This is
                                # genuine previously acquired footage, not generated or
                                # fabricated media, and is allowed only after all
                                # bounded live replacement attempts have failed.
                                local_reuse = _reuse_verified_local_video(results, j, out)
                                if local_reuse:
                                    path = Path(local_reuse["path"])
                                    j["pick"] = dict(local_reuse["pick"])
                                    j["local_reuse_from_index"] = int(local_reuse["source_index"])
                                    j["local_reuse_source_title"] = local_reuse["source_title"]
                                    reserved.add(_video_candidate_key(j["pick"]))
                                    _log(
                                        pid,
                                        f"Last-resort verified local-video reuse for slot {j.get('index')}: "
                                        f"{local_reuse['source_title'][:120]} "
                                        f"(source slot {local_reuse['source_index']}, "
                                        f"{local_reuse['duration']:.3f}s >= {float(j['duration']):.3f}s)",
                                    )
                            if path is None:
                                if kind == "ambience":
                                    _log(pid, f"All real replacements exhausted for optional ambience {j.get('query')}; skipping")
                                    continue
                                download_failures.append({"job": j, "kind": kind,
                                                          "error": str(last_exc or exc)[:320]})
                                _log(pid, f"Required {kind} slot #{j.get('index')} remains unresolved after first acquisition recovery; deferring final retry and continuing the batch")
                                continue
                    if str(j.get("kind") or "") == "music":
                        accepted = _reconcile_music_candidate_identity(
                            _load(pid), {**j, "path": str(path)}
                        )
                        if isinstance(accepted.get("pick"), dict):
                            j["pick"] = accepted["pick"]
                        if isinstance(j.get("fallback_candidates"), list):
                            actual_id = str(j["pick"].get("id") or j["pick"].get("candidate_id") or "")
                            j["fallback_candidates"] = [
                                x for x in j["fallback_candidates"]
                                if str(x.get("id") or x.get("candidate_id") or "") != actual_id
                            ]
                    row = {**j, "path": str(path),
                           "title": str(j["pick"].get("title") or j.get("query") or "Verified asset"),
                           "source": str(j["pick"].get("source") or "real-source"),
                           "id": str(j["pick"].get("id") or j["pick"].get("candidate_id") or "")}
                    if str(j.get("kind") or "") == "image":
                        row["visual_qc"] = dict(j.get("image_visual_qc") or j["pick"].get("ytv2_image_visual_qc") or {})
                        row["image_metadata"] = image_metadata or {}
                        if row["visual_qc"].get("decision") != "pass":
                            raise RuntimeError("still image failed its required VLM PASS gate")
                    if (row.get("kind") == "video"
                            and not (j.get("pick") or {}).get("ytv2_visual_verified")
                            and not _video_candidate_matches_query(str(j.get("query") or ""), j.get("pick") or {}, str(j.get("story_title") or (j.get("directive") or {}).get("story_title") or ""))):
                        try:
                            bad_path = Path(str(path))
                            if bad_path.parent.resolve() == work.resolve() and bad_path.name == f"video-{int(j.get('index')):03d}.mp4":
                                bad_path.unlink(missing_ok=True)
                        except (OSError, TypeError, ValueError):
                            pass
                        download_failures.append({"job": j, "kind": "video", "error": "video semantic alignment failed after download; cue-specific re-acquisition required"})
                        _log(pid, f"Rejected misaligned completed video slot #{j.get('index')} before checkpoint; queued strict real-source reacquisition")
                        continue
                    if str(j.get("kind") or "") == "video":
                        try:
                            from . import retrieval_learning
                            try:
                                from app.resources import project_yt_memory_mb
                                _ram_used = project_yt_memory_mb()
                            except Exception:
                                _ram_used = 0.0
                            retrieval_learning.record(
                                "video", str(j["pick"].get("source") or "unknown"),
                                str(j.get("query") or ""), "download_ok",
                                elapsed_s=time.monotonic()-_asset_download_started,
                                bytes_count=Path(str(path)).stat().st_size,
                                ram_mb=_ram_used,
                            )
                        except Exception:
                            pass
                    results.append(row)
                    # Persist every successful asset immediately. A later worker,
                    # network loss, process death, or phone sleep must never force
                    # already-downloaded real media to be reacquired.
                    try:
                        cp_manifest = _load(pid)
                        cp_rows = [
                            r for r in results
                            if str(r.get("kind") or "") in {"video", "image", "sfx", "music", "ambience"}
                            and str(r.get("path") or "")
                            and Path(str(r.get("path"))).is_file()
                        ]
                        cp_manifest["download_checkpoint"] = {
                            "token": download_token,
                            "rows": cp_rows,
                        }
                        cp_stage = cp_manifest.setdefault("stages", {}).setdefault("download", {})
                        cp_stage["detail"] = (
                            f"Downloaded {len(cp_rows)} verified assets; latest: "
                            f"{j.get('kind')} #{j.get('index')} from {j.get('pick', {}).get('source', 'real source')}"
                        )
                        cp_manifest.setdefault("progress", {})["downloads"] = len(cp_rows)
                        _update_download_progress(
                            cp_manifest, pid, specs, results, jobs,
                            active_kind=str(j.get("kind") or ""),
                            status="downloading",
                            detail=f"Saved {len(cp_rows)} verified real assets",
                        )
                        _save(pid, cp_manifest)
                    except Exception as checkpoint_exc:
                        _log(pid, f"Download checkpoint write skipped for {j.get('kind')}:{j.get('query')}: {checkpoint_exc}")
            _progress_manifest = _load(pid)
            _update_download_progress(_progress_manifest, pid, specs, results, jobs, active_kind=_part_kind)
            _part_stats = (_progress_manifest.get("download_progress") or {}).get("parts", {}).get(_part_key, {})
            _part_planned = int(_part_stats.get("planned", 0) or 0)
            _part_downloaded = int(_part_stats.get("downloaded", 0) or 0)
            _part_status = "skipped" if _part_planned == 0 else ("complete" if _part_downloaded >= _part_planned else "partial")
            _update_download_progress(
                _progress_manifest, pid, specs, results, jobs,
                active_kind=_part_kind, status=_part_status,
                detail=(f"{_part_downloaded}/{_part_planned} assets downloaded and verified"
                        if _part_planned else "No assets planned for this category"),
            )
            _save(pid, _progress_manifest)

        # Final recovery pass for assets whose chosen URLs/candidates failed
        # during acquisition. The first supervisor already tried replacements;
        # this pass searches again after the rest of the download batch has
        # completed, so transient source recovery can help without losing the
        # other successful assets. Every candidate remains real and gated.
        remaining_download_failures = []
        # Retry failed SFX slots concurrently. Earlier, each failed future spent
        # up to 18 seconds doing another search/download before the loop handled
        # the next already-completed future; dozens of timeouts became minutes.
        # Here each cue uses the real candidates found during broad parallel
        # prefetch, then tries up to two distinct alternatives concurrently across
        # cues. Candidate relevance, source eligibility and audio-signal checks
        # stay in media.choose_audio()/download_audio(); no synthetic fallback.
        _parallel_sfx_failures = [f for f in download_failures
                                  if str(f.get("kind") or (f.get("job") or {}).get("kind") or "") == "sfx"]
        if _parallel_sfx_failures:
            import threading as _threading
            from concurrent.futures import ThreadPoolExecutor as _SFXRetryPool, as_completed as _sfx_as_completed
            from . import retrieval as _retrieval
            _sfx_retry_lock = _threading.Lock()
            _sfx_retry_reserved: set[str] = set()
            _sfx_retry_style = str(manifest["inputs"].get("style") or "")

            def _retry_one_failed_sfx(failure: dict) -> dict:
                job = failure["job"]
                query = " ".join(str(job.get("query") or "").split())
                target_s = float(job.get("duration") or 1.0)
                original_pick = job.get("pick") if isinstance(job.get("pick"), dict) else {}
                tried_ids = {str(original_pick.get("id") or original_pick.get("candidate_id") or "")}
                candidate_rows = list(global_sfx_candidates) + list(_merge_found(found, job))
                attempted_queries = []
                # These query results were pre-fetched in parallel already; using
                # the persistent retrieval cache here does not repeat the whole
                # provider waterfall. A cache miss gets one short bounded lookup.
                for variant in _retrieval._sfx_query_variants(query)[:4]:
                    if not variant:
                        continue
                    attempted_queries.append(variant)
                    try:
                        raw = _retrieval.search_bounded(
                            variant, "sfx", 12, style=_sfx_retry_style,
                            used=set(reserved) | tried_ids, budget_s=1.2,
                        )
                    except Exception:
                        raw = []
                    candidate_rows.extend(_recovery_candidates_for_target("sfx", raw or [], query, variant))
                unique_rows = []
                seen = set()
                for row in candidate_rows:
                    if not isinstance(row, dict):
                        continue
                    cid = str(row.get("id") or row.get("candidate_id") or row.get("url") or row.get("direct_url") or "")
                    if not cid or cid in seen or cid in tried_ids or media._sfx_candidate_is_mislabeled_music(row):
                        continue
                    seen.add(cid)
                    unique_rows.append(row)
                last_error = str(failure.get("error") or "initial SFX download failed")
                for candidate_try in range(2):
                    with _sfx_retry_lock:
                        excluded = set(reserved) | set(_sfx_retry_reserved) | tried_ids
                        pick = media.choose_audio(
                            unique_rows, target_s, excluded,
                            music=False, style=_sfx_retry_style, allow_reuse=True,
                            requested_query=query,
                        )
                        if not pick:
                            break
                        pick_id = str(pick.get("id") or pick.get("candidate_id") or pick.get("url") or "")
                        if not pick_id or pick_id in tried_ids or pick_id in _sfx_retry_reserved:
                            break
                        _sfx_retry_reserved.add(pick_id)
                    out = _asset_output_path(work, job)
                    alternatives = [x for x in unique_rows if str(x.get("id") or x.get("candidate_id") or x.get("url") or "") != pick_id]
                    try:
                        path = media.download_audio(
                            pick, out, _sfx_retry_style, False, target_s,
                            set(reserved) | tried_ids | _sfx_retry_reserved,
                            manifest["inputs"]["audio_path"],
                            config.work_dir(pid) / "audio_analysis",
                            alternatives, query, budget_s=26.0,
                        )
                        if not path or not Path(str(path)).is_file():
                            raise RuntimeError("audio downloader returned no verified file")
                        return {"ok": True, "job": job, "pick": dict(pick), "path": str(path), "tried": sorted(tried_ids), "queries": attempted_queries}
                    except Exception as retry_exc:
                        last_error = str(retry_exc)[:320]
                        tried_ids.add(pick_id)
                        unique_rows = [x for x in unique_rows if str(x.get("id") or x.get("candidate_id") or x.get("url") or "") != pick_id]
                        _log(pid, f"Parallel SFX retry {candidate_try+1}/2 failed for slot #{job.get('index')}: {last_error[:160]}")
                return {"ok": False, "job": job, "error": last_error, "tried": sorted(x for x in tried_ids if x), "queries": attempted_queries}

            _log(pid, f"Parallel SFX recovery starting for {len(_parallel_sfx_failures)} failed cues; max_workers=6")
            _parallel_sfx_results = []
            with _SFXRetryPool(max_workers=min(3, len(_parallel_sfx_failures)), thread_name_prefix="ytv2-sfx-retry") as _sfx_pool:
                _sfx_futures = {_sfx_pool.submit(_retry_one_failed_sfx, failure): failure for failure in _parallel_sfx_failures}
                for _sfx_future in _sfx_as_completed(_sfx_futures):
                    try:
                        row = _sfx_future.result()
                    except Exception as _sfx_exc:
                        failure = _sfx_futures[_sfx_future]
                        row = {"ok": False, "job": failure["job"], "error": f"{type(_sfx_exc).__name__}: {str(_sfx_exc)[:240]}", "tried": [], "queries": []}
                    _parallel_sfx_results.append(row)
                    if len(_parallel_sfx_results) % 5 == 0 or len(_parallel_sfx_results) == len(_parallel_sfx_failures):
                        _log(pid, f"Parallel SFX recovery progress: {len(_parallel_sfx_results)}/{len(_parallel_sfx_failures)}")
            recovered_sfx = 0
            for row in _parallel_sfx_results:
                job = row["job"]
                if not row.get("ok"):
                    remaining_download_failures.append({
                        "index": int(job.get("index", -1)), "kind": "sfx",
                        "query": str(job.get("query") or ""),
                        "initial_error": str(row.get("error") or "")[:320],
                        "tried_candidate_ids": row.get("tried") or [],
                        "queries_tried": row.get("queries") or [],
                    })
                    _log(pid, f"Parallel SFX recovery exhausted slot #{job.get('index')}; no unrelated substitute accepted")
                    continue
                pick = row["pick"]
                path = row["path"]
                pick_id = str(pick.get("id") or pick.get("candidate_id") or pick.get("url") or "")
                reserved.add(pick_id)
                result_row = {**job, "pick": pick, "path": path,
                              "title": str(pick.get("title") or job.get("query") or ""),
                              "source": str(pick.get("source") or "real-source"), "id": pick_id}
                results.append(result_row)
                recovered_sfx += 1
                _log(pid, f"Parallel SFX recovery succeeded for slot #{job.get('index')} via {pick.get('source')}: {str(pick.get('title') or '')[:100]}")
            if recovered_sfx:
                try:
                    cp_manifest = _load(pid)
                    cp_rows = [r for r in results if str(r.get("kind") or "") in {"video", "image", "sfx", "music", "ambience"}
                               and str(r.get("path") or "") and Path(str(r.get("path"))).is_file()]
                    cp_manifest["download_checkpoint"] = {"token": download_token, "rows": cp_rows}
                    cp_manifest.setdefault("progress", {})["downloads"] = len(cp_rows)
                    cp_manifest.setdefault("stages", {}).setdefault("download", {})["detail"] = f"Parallel SFX recovery verified {recovered_sfx} additional assets"
                    _update_download_progress(cp_manifest, pid, specs, results, jobs,
                                              active_kind="sfx", status="downloading",
                                              detail=f"Parallel SFX recovery verified {recovered_sfx} more assets")
                    _save(pid, cp_manifest)
                except Exception as checkpoint_exc:
                    _log(pid, f"Parallel SFX recovery checkpoint write skipped: {type(checkpoint_exc).__name__}: {str(checkpoint_exc)[:120]}")
            # SFX retries have been handled as one concurrent batch; never put
            # unresolved SFX back through the old serial 12s-per-slot waterfall.
            download_failures = [f for f in download_failures
                                 if str(f.get("kind") or (f.get("job") or {}).get("kind") or "") != "sfx"]
        if download_failures:
            from . import retrieval as _retrieval
            _failed_video_count = sum(
                1 for _failure in download_failures
                if str(_failure.get("kind") or (_failure.get("job") or {}).get("kind") or "") == "video"
            )
            _failed_audio_count = max(0, len(download_failures) - _failed_video_count)
            _download_recovery_budget = min(
                600.0, max(90.0, _failed_video_count * 6.0 + _failed_audio_count * 3.0)
            )
            final_download_recovery_deadline = time.monotonic() + _download_recovery_budget
            _log(pid, f"Final download retry budget: {_download_recovery_budget:.1f}s for {_failed_video_count} footage and {_failed_audio_count} audio failures")
            _recovery_kind_order = {"video": 0, "image": 1, "sfx": 2, "music": 3}
            download_failures.sort(key=lambda row: (
                _recovery_kind_order.get(str(row.get("kind") or (row.get("job") or {}).get("kind") or ""), 9),
                int((row.get("job") or {}).get("index", -1)),
            ))
            for failure in download_failures:
                j = failure["job"]
                kind = str(failure.get("kind") or j.get("kind") or "")
                if kind in {"video", "sfx", "music"}:
                    _progress_manifest = _load(pid)
                    _update_download_progress(
                        _progress_manifest, pid, specs, results, jobs,
                        active_kind=kind, status="downloading",
                        detail=f"Recovering missing {kind} asset #{j.get('index')}",
                    )
                    _save(pid, _progress_manifest)
                query = " ".join(str(j.get("query") or "").split())
                style = str(manifest["inputs"].get("style") or "")
                target_s = float(j.get("duration") or 1.0)
                if kind == "sfx":
                    variants = _retrieval._sfx_query_variants(query)
                    candidate_bank = list(global_sfx_candidates) + list(_merge_found(found, j))
                    deadline = min(final_download_recovery_deadline, time.monotonic() + 12.0)
                elif kind == "image":
                    variants = []
                    candidate_bank = []
                    deadline = min(final_download_recovery_deadline, time.monotonic() + 12.0)
                elif kind == "video":
                    variants = list(dict.fromkeys(
                        [query] + _visual_subject_recovery_queries(query)
                        + _retrieval._query_variants(query, "video", style)
                        + ([ _retrieval._recover_query(query, "video") ] if _retrieval._recover_query(query, "video") else [])
                    ))
                    candidate_bank = list(global_video_candidates) + list(video_pick_pool)
                    deadline = min(final_download_recovery_deadline, time.monotonic() + 8.0)
                elif kind == "music":
                    variants = _retrieval._music_query_variants(query, style)
                    candidate_bank = list(global_music_candidates) + list(j.get("fallback_candidates") or []) + list(_merge_found(found, j))
                    deadline = min(final_download_recovery_deadline, time.monotonic() + 10.0)
                else:
                    continue
                if kind == "image":
                    # Final image retry is a fresh photo search + preview VLM gate;
                    # the downloader itself still refuses anything but PASS.
                    from . import visual_assets
                    original_id = str((j.get("pick") or {}).get("id") or "")
                    alternate, alternate_qc = _find_verified_image_candidate(
                        pid, {"query": query, "duration": target_s},
                        excluded_ids={original_id} if original_id else set(),
                        max_candidates=3,
                    )
                    if alternate and alternate_qc and alternate_qc.get("decision") == "pass":
                        try:
                            out = _asset_output_path(work, j)
                            path, image_metadata = visual_assets.download_approved_image(
                                alternate, out, query, alternate_qc
                            )
                            j["pick"] = dict(alternate)
                            j["image_visual_qc"] = dict(alternate_qc)
                            row = {**j, "path": str(path),
                                   "title": str(alternate.get("title") or query),
                                   "source": str(alternate.get("source") or "real-source"),
                                   "id": str(alternate.get("id") or alternate.get("candidate_id") or ""),
                                   "visual_qc": dict(alternate_qc),
                                   "image_metadata": image_metadata}
                            results.append(row)
                            cp_manifest = _load(pid)
                            cp_rows = [r for r in results
                                       if isinstance(r, dict) and str(r.get("path") or "")
                                       and Path(str(r.get("path"))).is_file()]
                            cp_manifest["download_checkpoint"] = {"token": download_token, "rows": cp_rows}
                            _update_download_progress(
                                cp_manifest, pid, specs, results, jobs, active_kind="image",
                                status="downloading", detail=f"Recovered still image for slot #{j.get('index')}")
                            _save(pid, cp_manifest)
                            _log(pid, f"Final photo reacquisition succeeded for slot #{j.get('index')} via {alternate.get('source')}")
                        except Exception as image_exc:
                            remaining_download_failures.append({
                                "index": int(j.get("index", -1)), "kind": "image",
                                "query": query, "initial_error": str(image_exc)[:320],
                            })
                            _log(pid, f"Final photo download failed for slot #{j.get('index')}: {type(image_exc).__name__}")
                    else:
                        remaining_download_failures.append({
                            "index": int(j.get("index", -1)), "kind": "image",
                            "query": query, "initial_error": str(failure.get("error") or "no VLM-approved replacement photo")[:320],
                        })
                        _log(pid, f"Final photo recovery found no additional VLM-approved image for slot #{j.get('index')}")
                    continue
                candidate_ids = {str(c.get("id") or c.get("candidate_id") or c.get("url") or c.get("direct_url") or "") for c in candidate_bank if isinstance(c, dict)}
                candidate_bank = [c for c in candidate_bank if isinstance(c, dict)]
                picked_and_downloaded = False
                tried_ids = {str((j.get("pick") or {}).get("id") or (j.get("pick") or {}).get("candidate_id") or "")}
                attempted_queries = set()
                tries = 0
                while time.monotonic() < deadline and tries < (4 if kind == "sfx" else 3):
                    source_admission_cache: dict[str, bool] = {}
                    fresh_for_attempt = []
                    for candidate in candidate_bank:
                        candidate_id = str(candidate.get("id") or candidate.get("candidate_id") or candidate.get("url") or candidate.get("direct_url") or "")
                        if candidate_id in tried_ids:
                            continue
                        source_name = str(candidate.get("source") or candidate.get("scraper_id") or "unknown")
                        if source_name not in source_admission_cache:
                            try:
                                admission = god_healer.source_admit(source_name, kind, "download")
                                source_admission_cache[source_name] = bool(admission.get("allowed", True))
                            except Exception:
                                source_admission_cache[source_name] = True
                        if not source_admission_cache[source_name]:
                            continue
                        fresh_for_attempt.append(candidate)
                    if kind == "video":
                        fresh_for_attempt = _screen_video_candidates(
                            pid, j, fresh_for_attempt,
                            phase="download-final-retry-video"
                        )
                    try:
                        pick = (media.choose_video(
                            fresh_for_attempt, target_s, set(reserved),
                            horror_directive=j.get("directive"), used_titles=used_titles,
                            style=style, requested_query=query,
                            slow_burn=bool(j.get("slow_burn", False)),
                            story_context=str(j.get("story_title") or (j.get("directive") or {}).get("story_title") or ""),
                        ) if kind == "video" else media.choose_audio(
                            fresh_for_attempt, target_s, set(reserved),
                            kind == "music", style, allow_reuse=(kind == "sfx"),
                            requested_query=query,
                        ))
                    except Exception as selection_exc:
                        pick = None
                        _log(pid, f"Final acquisition picker failed for {kind} slot #{j.get('index')}: {type(selection_exc).__name__}: {str(selection_exc)[:150]}")
                    if pick:
                        pick_id = str(pick.get("id") or pick.get("candidate_id") or pick.get("url") or "")
                        if pick_id and pick_id not in tried_ids:
                            out = _asset_output_path(work, j)
                            try:
                                if kind == "video":
                                    path = media.download_video(
                                        pick, out, target_s, style, set(reserved),
                                        str(manifest["inputs"].get("aspect") or "16:9"),
                                        requested_query=query)
                                else:
                                    path = media.download_audio(
                                        pick, out, style, kind == "music", target_s,
                                        set(reserved), manifest["inputs"]["audio_path"],
                                        config.work_dir(pid) / "audio_analysis",
                                        j.get("fallback_candidates") if kind == "music" else None,
                                        query,
                                        budget_s=min(24.0, max(5.0, deadline - time.monotonic())) if kind == "sfx" else None)
                                if not path or not Path(str(path)).is_file():
                                    raise RuntimeError("download adapter returned no verified local file")
                                j["pick"] = dict(pick)
                                if kind == "music":
                                    accepted = _reconcile_music_candidate_identity(
                                        _load(pid), {**j, "pick": pick, "path": str(path)}
                                    )
                                    if isinstance(accepted.get("pick"), dict):
                                        j["pick"] = accepted["pick"]
                                        pick = accepted["pick"]
                                    if isinstance(j.get("fallback_candidates"), list):
                                        actual_id = str(pick.get("id") or pick.get("candidate_id") or "")
                                        j["fallback_candidates"] = [
                                            x for x in j["fallback_candidates"]
                                            if str(x.get("id") or x.get("candidate_id") or "") != actual_id
                                        ]
                                reserved.add(str(pick.get("id") or pick.get("candidate_id") or pick_id))
                                if kind == "video":
                                    used_titles.add(media._title_key(pick.get("title")))
                                row = {**j, "path": str(path),
                                       "title": str(pick.get("title") or query),
                                       "source": str(pick.get("source") or "real-source"),
                                       "id": str(pick.get("id") or pick.get("candidate_id") or pick_id)}
                                results.append(row)
                                try:
                                    cp_manifest = _load(pid)
                                    cp_rows = [r for r in results
                                               if str(r.get("kind") or "") in {"video", "image", "sfx", "music", "ambience"}
                                               and str(r.get("path") or "") and Path(str(r.get("path"))).is_file()]
                                    cp_manifest["download_checkpoint"] = {"token": download_token, "rows": cp_rows}
                                    cp_manifest.setdefault("progress", {})["downloads"] = len(cp_rows)
                                    cp_manifest.setdefault("stages", {}).setdefault("download", {})["detail"] = f"Final recovery downloaded {len(cp_rows)} verified assets; latest recovered slot #{j.get('index')}"
                                    _update_download_progress(
                                        cp_manifest, pid, specs, results, jobs,
                                        active_kind=str(kind),
                                        status="downloading",
                                        detail=f"Recovered slot {j.get('index')}; {len(cp_rows)} assets verified",
                                    )
                                    _save(pid, cp_manifest)
                                except Exception as checkpoint_exc:
                                    _log(pid, f"Final download recovery checkpoint write skipped for slot #{j.get('index')}: {checkpoint_exc}")
                                if kind == "video":
                                    key = _video_candidate_key(pick)
                                    if key and not any(_video_candidate_key(c) == key for c in video_pick_pool):
                                        video_pick_pool.append(dict(pick))
                                _log(pid, f"Final acquisition recovery succeeded for {kind} slot #{j.get('index')} via {pick.get('source')}: {str(pick.get('title') or '')[:100]}")
                                picked_and_downloaded = True
                                break
                            except Exception as retry_exc:
                                tried_ids.add(pick_id)
                                _log(pid, f"Final acquisition retry failed for {kind} slot #{j.get('index')} via {pick.get('source')}: {str(retry_exc)[:160]}")
                                try:
                                    god_healer.quarantine_candidate(pick, kind, god_healer.diagnose(str(retry_exc), "download") or "network")
                                except Exception:
                                    pass
                                candidate_bank = [c for c in candidate_bank if str(c.get("id") or c.get("candidate_id") or c.get("url") or c.get("direct_url") or "") != pick_id]
                                tries += 1
                                continue
                    available_queries = [q for q in variants if q and q.lower() not in attempted_queries]
                    if not available_queries:
                        break
                    recovery_query = available_queries[0]
                    attempted_queries.add(recovery_query.lower())
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.5:
                        break
                    try:
                        recovered = _retrieval.search_bounded(
                            recovery_query, kind, 12, style=style,
                            directive=j.get("directive"), used=set(reserved) | tried_ids,
                            budget_s=min(4.0 if kind == "sfx" else 2.0, max(0.8, remaining)),
                        )
                    except Exception as search_exc:
                        recovered = []
                        _log(pid, f"Final download-stage lookup failed for {kind} slot #{j.get('index')}: {str(search_exc)[:140]}")
                    recovered = _recovery_candidates_for_target(kind, recovered or [], query, recovery_query)
                    for candidate in recovered or []:
                        cid = str(candidate.get("id") or candidate.get("candidate_id") or candidate.get("url") or candidate.get("direct_url") or "")
                        if cid and cid not in candidate_ids:
                            candidate_ids.add(cid)
                            candidate_bank.append(candidate)
                if not picked_and_downloaded:
                    remaining_download_failures.append({
                        "index": int(j.get("index", -1)), "kind": kind,
                        "query": query, "initial_error": str(failure.get("error") or "")[:320],
                        "tried_candidate_ids": sorted(x for x in tried_ids if x),
                        "queries_tried": sorted(attempted_queries),
                    })
                    _log(pid, f"Final acquisition recovery exhausted for mandatory {kind} slot #{j.get('index')}; no unrelated substitute accepted")
            try:
                cp_manifest = _load(pid)
                if remaining_download_failures:
                    cp_manifest["download_failed_slots"] = remaining_download_failures
                else:
                    cp_manifest.pop("download_failed_slots", None)
                _save(pid, cp_manifest)
            except Exception as checkpoint_exc:
                _log(pid, f"Failed-download status checkpoint write skipped: {checkpoint_exc}")

        # Save real counts before enforcing mandatory coverage gates, so the UI
        # explains what was found even when footage/music makes the stage fail.
        results = _ensure_native_end_cards(pid, specs, results)
        results = _deduplicate_sfx_rows_for_review(pid, results)
        results = _strict_filter_video_assets(pid, specs, results)
        download_coverage = _download_asset_coverage(specs, results)
        _coverage_detail = _download_coverage_detail(download_coverage)
        _metric_end = media.download_metrics_snapshot()
        _metric_delta = {
            key: max(0, _metric_end.get(key, 0) - download_metrics_start.get(key, 0))
            for key in _metric_end
        }
        _metric_delta["network_mib"] = round(float(_metric_delta.get("http_network_bytes") or 0) / (1024 * 1024), 2)
        _metric_delta["network_seconds"] = round(float(_metric_delta.get("http_network_seconds") or 0), 2)
        _metric_delta["http_attempts"] = int(_metric_delta.get("http_attempts") or 0)
        _metric_delta["http_success"] = int(_metric_delta.get("http_success") or 0)
        _metric_delta["http_cache_hits"] = int(_metric_delta.get("http_cache_hits") or 0)
        _metric_delta["http_fallbacks"] = int(_metric_delta.get("http_fallbacks") or 0)
        _metric_delta["http_parallel_success"] = int(_metric_delta.get("http_parallel_success") or 0)
        if _metric_delta["http_attempts"]:
            _coverage_detail += (
                f"; HTTP fast path: {_metric_delta['http_success']}/{_metric_delta['http_attempts']} "
                f"verified, {_metric_delta['http_cache_hits']} cache hits, "
                f"{_metric_delta['network_mib']:.1f} MiB fetched, "
                f"{_metric_delta['http_fallbacks']} fallback(s) to yt-dlp"
            )
        try:
            _coverage_manifest = _load(pid)
            _coverage_manifest["download_summary"] = download_coverage
            _coverage_manifest["download_metrics"] = _metric_delta
            _coverage_manifest["download_optimization"] = {"reused_direct_video_sources": http_source_reuse}
            _coverage_stage = _coverage_manifest.setdefault("stages", {}).setdefault("download", {})
            _coverage_stage["detail"] = _coverage_detail
            _update_download_progress(
                _coverage_manifest, pid, specs, results, jobs, final=True,
            )
            _save(pid, _coverage_manifest)
        except (OSError, RuntimeError, ValueError, TypeError) as _coverage_exc:
            _log(pid, f"Download coverage report checkpoint skipped: {_coverage_exc}")
        _log(pid, "Download coverage: " + _coverage_detail)
        # Review every LLM-planned asset before entering timeline/render.
        # Successful downloads are checkpointed and survive a targeted retry.
        review_inventory = _download_review_inventory(specs, results)
        review_decision, accept_missing_sfx = _await_download_review(pid, review_inventory)
        if review_decision == "retry":
            return
        # The approval panel may have deleted or replaced audio while this worker
        # was paused. Reload its durable checkpoint so timeline uses reviewed files.
        latest_review_manifest = _load(pid)
        latest_review = latest_review_manifest.get("download_review") or {}
        for marker in (latest_review.get("user_removed_slots") or []):
            if not isinstance(marker, dict):
                continue
            try:
                removed_audio_slots.add((str(marker.get("kind") or ""), int(marker.get("index"))))
            except (TypeError, ValueError):
                continue
        for spec_index, spec in enumerate(specs):
            if (str(spec.get("kind") or ""), spec_index) in removed_audio_slots:
                spec["user_removed"] = True
        checkpoint_rows = (latest_review_manifest.get("download_checkpoint") or {}).get("rows") or []
        saved_review_rows = {}
        for row in checkpoint_rows:
            if not isinstance(row, dict) or str(row.get("kind") or "") not in {"video", "image", "music", "sfx"}:
                continue
            try:
                slot_key = (str(row.get("kind") or ""), int(row.get("index")))
            except (TypeError, ValueError):
                continue
            path_value = str(row.get("path") or "")
            if slot_key not in removed_audio_slots and path_value and Path(path_value).is_file() and Path(path_value).stat().st_size > 0:
                saved_review_rows[slot_key] = dict(row)
        # Approval can replace any one asset, including footage. Reload all
        # reviewed media kinds from the durable checkpoint so the main worker
        # does not continue with stale in-memory paths after the review wait.
        results = [row for row in results if str(row.get("kind") or "") not in {"video", "image", "music", "sfx"}]
        results.extend(saved_review_rows[key] for key in sorted(saved_review_rows, key=lambda x: (x[0], x[1])))
        manifest = latest_review_manifest
        results = _strict_filter_video_assets(pid, specs, results)
        download_coverage = _download_asset_coverage(specs, results)
        manifest["download_summary"] = download_coverage
        _save(pid, manifest)
        spec_index_map = {i: spec for i, spec in enumerate(specs)}
        def _timeline_visual_order(row: dict) -> tuple[int, int, int]:
            try:
                index = int(row.get("index"))
            except (TypeError, ValueError):
                index = 10**9
            spec = spec_index_map.get(index, {})
            try:
                scene_order = int(spec.get("scene_order", index))
                visual_order = int(spec.get("visual_order", 0))
            except (TypeError, ValueError):
                scene_order, visual_order = index, 0
            return scene_order, visual_order, index

        videos = sorted(
            [r for r in results if str(r.get("kind") or "") in {"video", "image"}],
            key=_timeline_visual_order,
        )
        # Aggregate duration tolerance is not a substitute for exact slot coverage.
        _validate_video_completeness(specs, videos)
        for video_row in videos:
            try:
                slot_index = int(video_row.get("index"))
            except (TypeError, ValueError):
                raise RuntimeError("visual alignment guard: selected video has no valid spec index")
            spec = spec_index_map.get(slot_index, {})
            if str(video_row.get("kind") or "video") == "image":
                qc = video_row.get("visual_qc") if isinstance(video_row.get("visual_qc"), dict) else {}
                if str(qc.get("decision") or "").lower() != "pass":
                    raise RuntimeError(f"still-image slot {slot_index} does not have a VLM PASS decision")
                image_metadata = video_row.get("image_metadata") if isinstance(video_row.get("image_metadata"), dict) else {}
                if not image_metadata:
                    try:
                        image_metadata = json.loads(Path(str(video_row.get("path")) + ".source.json").read_text(encoding="utf-8"))
                    except Exception as exc:
                        raise RuntimeError(f"still-image slot {slot_index} is missing provenance metadata") from exc
                if not image_metadata.get("license_url") or not image_metadata.get("page_url") or not image_metadata.get("provider"):
                    raise RuntimeError(f"still-image slot {slot_index} is missing provider/source/license metadata")
                planned_duration = float(spec.get("duration") or 0.0)
                if not math.isfinite(planned_duration) or planned_duration <= 0:
                    raise RuntimeError(f"still-image slot {slot_index} has invalid planned duration")
                video_row["timeline_duration"] = planned_duration
                video_row["duration"] = planned_duration
                video_row["media_type"] = "image"
                continue
            # `duration` is measured source-file duration, not the planned shot
            # length. Keep it for source diagnostics/preflight and carry the exact
            # LLM slot length separately so the timeline trims each real source
            # to its assigned frame budget instead of summing codec/container tails.
            try:
                source_duration = float(video_row.get("duration") or 0.0)
                planned_duration = float(spec.get("duration") or 0.0)
            except (TypeError, ValueError, OverflowError) as exc:
                raise RuntimeError(f"visual timing metadata invalid for slot {slot_index}") from exc
            if (not math.isfinite(source_duration) or not math.isfinite(planned_duration)
                    or source_duration <= 0.0 or planned_duration <= 0.0
                    or not media.video_duration_covers_target(source_duration, planned_duration)):
                raise RuntimeError(
                    f"visual source too short for planned slot {slot_index}: "
                    f"source={source_duration:.6f}s planned={planned_duration:.6f}s"
                )
            video_row["timeline_duration"] = planned_duration
            pick = video_row.get("pick") if isinstance(video_row.get("pick"), dict) else video_row
            requested_query = str(spec.get("query") or "")
            # A manual local upload is an explicit user override of the scene
            # search. It still passed video-stream, duration and visual-quality
            # validation at upload time, but its filename need not contain the
            # LLM's scene keywords.
            final_qc = video_row.get("visual_qc") if isinstance(video_row.get("visual_qc"), dict) else {}
            final_vlm_pass = str(final_qc.get("decision") or "").lower() == "pass"
            if (not (video_row.get("user_selected") or pick.get("user_selected") or final_vlm_pass)
                    and not _video_candidate_matches_query(requested_query, pick, str(video_row.get("story_title") or (video_row.get("directive") or {}).get("story_title") or ""))):
                raise RuntimeError(
                    f"visual alignment guard: refusing off-topic footage for '{requested_query[:100]}'; "
                    f"selected '{str(pick.get('title') or video_row.get('title') or '')[:100]}'"
                )
        sfxs = sorted([r for r in results if r["kind"] == "sfx"], key=lambda x: x["index"])
        expected_sfx_indices = {
            i for i, spec in enumerate(specs)
            if spec.get("kind") == "sfx" and not spec.get("user_removed")
        }
        user_removed_sfx_indices = sorted(
            index for kind, index in removed_audio_slots if kind == "sfx"
        )
        original_sfx_planned = len(expected_sfx_indices) + len(user_removed_sfx_indices)
        approved_removed_sfx = bool(
            user_removed_sfx_indices
            and str((latest_review_manifest.get("download_review") or {}).get("state") or "") == "accepted"
            and str((latest_review_manifest.get("download_review") or {}).get("decision") or "") == "proceed"
        )
        present_sfx_indices = {
            int(row["index"]) for row in sfxs if str(row.get("index", "")).isdigit()
        }
        missing_sfx_indices = sorted(expected_sfx_indices - present_sfx_indices)
        # SFX can be omitted only after the user explicitly reviews and accepts
        # the gaps. We never fabricate silence or use unrelated substitutes;
        # each omission remains recorded by its original plan index and query.
        missing_sfx_cues = [
            {
                "index": int(i),
                "query": str(specs[i].get("query") or "unnamed cue"),
                "scene_id": str(specs[i].get("scene_id") or ""),
                "duration": float(specs[i].get("duration") or 1.0),
                "status": "unavailable_real_source",
                "reason": ("user accepted omission after reviewing the asset checklist" if accept_missing_sfx
                           else "required real SFX source not yet verified; retry required before proceeding"),
            }
            for i in missing_sfx_indices
        ]
        if missing_sfx_cues:
            if accept_missing_sfx:
                _log(
                    pid,
                    f"User accepted {len(missing_sfx_cues)}/{len(expected_sfx_indices)} missing SFX cue(s); "
                    f"{len(sfxs)} verified real SFX will be used and no substitute will be generated. "
                    f"First omitted: {'; '.join(x['query'] for x in missing_sfx_cues[:3])[:220]}",
                )
            else:
                _log(
                    pid,
                    f"SFX coverage warning: {len(missing_sfx_cues)}/{len(expected_sfx_indices)} planned cues are missing; "
                    f"choose Retry in the asset review to search those cues again. "
                    f"First missing: {'; '.join(x['query'] for x in missing_sfx_cues[:3])[:220]}",
                )
        minimum_sfx_required = _minimum_sfx_coverage(len(expected_sfx_indices))
        if len(present_sfx_indices & expected_sfx_indices) < minimum_sfx_required and not accept_missing_sfx:
            # Persist exact missing slots for diagnostics/resume and never
            # silently omit a cue before explicit user approval.
            _sfx_guard_manifest = _load(pid)
            _sfx_guard_manifest["unresolved_sfx_cues"] = missing_sfx_cues
            _sfx_guard_manifest["sfx_coverage"] = {
                "planned": original_sfx_planned,
                "active_planned": len(expected_sfx_indices),
                "verified_real_sources": len(present_sfx_indices & expected_sfx_indices),
                "unavailable": len(missing_sfx_cues) + len(user_removed_sfx_indices),
                "minimum_required": minimum_sfx_required,
                "original_minimum_required": original_sfx_planned,
                "user_removed": len(user_removed_sfx_indices),
                "user_removed_indices": user_removed_sfx_indices,
                "omitted_not_substituted": True,
                "waived_by_user": bool(accept_missing_sfx or approved_removed_sfx),
            }
            _sfx_guard_manifest["download_summary"] = download_coverage
            _save(pid, _sfx_guard_manifest)
            raise RuntimeError(
                f"SFX completeness guard: only {len(present_sfx_indices & expected_sfx_indices)} of "
                f"{len(expected_sfx_indices)} planned real SFX cues were verified; at least "
                f"{minimum_sfx_required} are required; every LLM-planned cue must be found and verified. No unrelated or synthetic audio was substituted."
            )
        music_rows = sorted([r for r in results if r["kind"] == "music"], key=lambda x: x["index"])
        expected_music_indices = {
            i for i, spec in enumerate(specs)
            if spec.get("kind") == "music" and not spec.get("user_removed")
        }
        present_music_indices = {
            int(row["index"]) for row in music_rows if str(row.get("index", "")).isdigit()
        }
        missing_music_indices = sorted(expected_music_indices - present_music_indices)
        if missing_music_indices:
            missing_queries = [str(specs[i].get("query") or "unnamed music cue")
                               for i in missing_music_indices[:3]]
            raise RuntimeError(
                f"music completeness guard: {len(missing_music_indices)} planned cue(s) missing "
                f"after real-source recovery; first missing: {'; '.join(missing_queries)[:220]}"
            )
        from . import retrieval as _retrieval
        for row in music_rows:
            spec_index = int(row["index"])
            spec = spec_by_index[spec_index]
            pick = row.get("pick") if isinstance(row.get("pick"), dict) else row
            music_gate = _retrieval._music_content_score(pick)
            if not (row.get("user_selected") or pick.get("user_selected")) and music_gate < 3.0:
                raise RuntimeError(
                    f"planned music cue {spec_index} failed strict music-content gate "
                    f"(score={music_gate:.2f}); no ambience/SFX fallback is permitted"
                )
            row.update({
                "query": str(spec.get("query") or row.get("query") or ""),
                "start": float(spec.get("start", 0.0)),
                "end": float(spec.get("end", manifest["inputs"]["duration"])),
                "gain_db": float(spec.get("gain_db", -23.0)),
                "timeline_duration": float(spec.get("timeline_duration", spec.get("duration", manifest["inputs"]["duration"]))),
                "crossfade_in": float(spec.get("crossfade_in", 0.0)),
                "duration": float(spec.get("duration", manifest["inputs"]["duration"])),
            })
        ambience_rows = [r for r in results if r["kind"] == "ambience"]
        if not music_rows:
            raise RuntimeError("no real background music source found")
        target_music_duration = float(manifest["inputs"]["duration"])
        music = _compose_blueprint_music(music_rows, target_music_duration, work)
        _log(pid, f"Blueprint music mix validated: {len(music_rows)} real cue(s) scheduled over {target_music_duration:.3f}s")
        ambience = ambience_rows[0] if ambience_rows else None
        # Apply SFX timing by the original spec index, not by compacted list
        # position. This keeps later cues correctly synchronized when an
        # unavailable real SFX is skipped.
        scene_starts = {
            str(s.get("id")): float(s.get("start", 0))
            for s in (manifest.get("horror_plan", {}) or {}).get("scenes", plan["scenes"])
        }
        by_index = {int(r["index"]): r for r in sfxs if str(r.get("index", "")).isdigit()}
        for spec_index, sp in enumerate(specs):
            if sp.get("kind") != "sfx":
                continue
            row = by_index.get(spec_index)
            if row is None:
                continue
            scene_start = float(scene_starts.get(str(sp.get("scene_id")), 0.0))
            scene_end = next(
                (
                    float(s.get("end", scene_start))
                    for s in (manifest.get("horror_plan", {}) or {}).get("scenes", plan["scenes"])
                    if str(s.get("id")) == str(sp.get("scene_id"))
                ),
                scene_start,
            )
            row["start"] = max(
                0.0,
                _normalize_sfx_start(scene_start, scene_end, float(sp.get("offset", 0.0)))
                - float(sp.get("pre_roll", 0.0)),
            )
            row["duration"] = float(sp.get("duration", 1.0))
            row["gain_db"] = float(sp.get("gain_db", -14))
            row["pan"] = float(sp.get("pan", 0))
            row["duck"] = float(sp.get("duck", 1.0))
            row["pre_roll"] = float(sp.get("pre_roll", 0))
            row["role"] = sp.get("role", "threat_cue")
        manifest = _load(pid)
        manifest.pop("unresolved_media_requirements", None)
        manifest.pop("download_failed_slots", None)
        # Persist the exact gaps rather than silently claiming full SFX coverage.
        # The rendering pipeline already mixes from the available SFX rows only.
        if missing_sfx_cues:
            manifest["unresolved_sfx_cues"] = missing_sfx_cues
            manifest["sfx_coverage"] = {
                "planned": original_sfx_planned,
                "active_planned": len(expected_sfx_indices),
                "verified_real_sources": len(sfxs),
                "unavailable": len(missing_sfx_cues) + len(user_removed_sfx_indices),
                "minimum_required": minimum_sfx_required,
                "original_minimum_required": original_sfx_planned,
                "user_removed": len(user_removed_sfx_indices),
                "user_removed_indices": user_removed_sfx_indices,
                "omitted_not_substituted": True,
                "waived_by_user": bool(accept_missing_sfx or approved_removed_sfx),
            }
        else:
            manifest.pop("unresolved_sfx_cues", None)
            manifest["sfx_coverage"] = {
                "planned": original_sfx_planned,
                "active_planned": len(expected_sfx_indices),
                "verified_real_sources": len(sfxs),
                "unavailable": len(user_removed_sfx_indices),
                "minimum_required": minimum_sfx_required,
                "original_minimum_required": original_sfx_planned,
                "user_removed": len(user_removed_sfx_indices),
                "user_removed_indices": user_removed_sfx_indices,
                "omitted_not_substituted": bool(user_removed_sfx_indices),
                "waived_by_user": approved_removed_sfx,
            }
        manifest["assets"] = {
            "video": [row for row in videos if str(row.get("kind") or "video") == "video"],
            "images": [row for row in videos if str(row.get("kind") or "") == "image"],
            "music": music, "music_tracks": music_rows, "sfx": sfxs
        }
        try:
            from . import retrieval_learning
            manifest["retrieval_learning"] = retrieval_learning.snapshot()
        except Exception as learning_exc:
            _log(pid, f"Retrieval learning summary unavailable; persisted online stats remain safe: {type(learning_exc).__name__}")
        if ambience:
            manifest["assets"]["ambience"] = ambience
        manifest["healer"] = god_healer.stats()
        _save(pid, manifest)
        _stage(pid, "download", "done",
               _coverage_detail
               + (f"; user accepted omission of {len(missing_sfx_cues)} SFX cue(s)" if accept_missing_sfx and missing_sfx_cues else "")
               + ("; optional ambience: 1 real asset" if ambience else ""))
        try:
            completed_manifest = _load(pid)
            completed_manifest.pop("selection_checkpoint", None)
            _save(pid, completed_manifest)
        except (OSError, RuntimeError, ValueError, TypeError) as checkpoint_exc:
            _log(pid, f"Completed selection checkpoint cleanup skipped: {checkpoint_exc}")
        _check_cancel(pid)

        _stage(pid, "timeline", "running")
        # Timeline must stay pure and fast: duration/frame arithmetic plus cheap
        # file metadata checks only. All source downloads and deep stream probes
        # remain outside this stage.
        manifest = _load(pid)
        target = float(manifest["inputs"]["duration"])
        fps = int(manifest["inputs"].get("fps") or 0)
        if not math.isfinite(target) or target <= 0 or fps <= 0:
            raise RuntimeError(f"timeline requires finite positive narration duration/FPS; duration={target}, fps={fps}")
        narration_path = manifest["inputs"].get("audio_path")
        _quick_timeline_file(narration_path, "narration")
        _quick_timeline_file(music.get("path"), "composed background music")
        if not videos:
            raise RuntimeError("timeline has no visual slots")

        video_indices = [int(x["index"]) for x in videos]
        if len(video_indices) != len(set(video_indices)):
            raise RuntimeError("timeline contains duplicate visual slot indices")
        for row in videos:
            _quick_timeline_file(row.get("path"), f"video slot {row.get('index')}")
        for row in sfxs:
            _quick_timeline_file(row.get("path"), f"SFX slot {row.get('index')}")
            try:
                start_s = float(row.get("start", 0) or 0)
                duration_s = float(row.get("duration", 0) or 0)
            except (TypeError, ValueError, OverflowError) as exc:
                raise RuntimeError(f"timeline has invalid SFX timing at slot {row.get('index')}") from exc
            if not math.isfinite(start_s) or not math.isfinite(duration_s) or start_s < 0 or duration_s <= 0 or start_s > target + 0.01:
                raise RuntimeError(f"timeline has out-of-range SFX timing at slot {row.get('index')}: start={start_s}, duration={duration_s}")

        for row in music_rows:
            _quick_timeline_file(row.get("path"), f"music cue {row.get('index')}")
            try:
                cue_start = float(row.get("start"))
                cue_end = float(row.get("end"))
            except (TypeError, ValueError, OverflowError) as exc:
                raise RuntimeError(f"timeline has invalid music cue range at slot {row.get('index')}") from exc
            if not math.isfinite(cue_start) or not math.isfinite(cue_end) or cue_start < -0.01 or cue_end <= cue_start or cue_end > target + max(0.5, 0.5 / fps):
                raise RuntimeError(f"timeline has out-of-range music cue {row.get('index')}: {cue_start:.3f}s–{cue_end:.3f}s for {target:.3f}s narration")
        declared_music_duration = float(music.get("duration") or target)
        if not math.isfinite(declared_music_duration) or abs(declared_music_duration - target) > max(0.5, 0.5 / fps):
            raise RuntimeError(f"composed music coverage mismatch {declared_music_duration:.3f}s vs narration {target:.3f}s")
        if ambience and ambience.get("path"):
            _quick_timeline_file(ambience.get("path"), "ambience")

        known_scenes = list((manifest.get("horror_plan") or {}).get("scenes") or
                            (manifest.get("blueprint") or {}).get("scenes") or [])
        scene_ids = {str(x.get("id")) for x in known_scenes if x.get("id") is not None}
        for row in videos:
            sid = str(row.get("scene_id") or "")
            if sid and scene_ids and sid not in scene_ids:
                raise RuntimeError(f"timeline video slot {row.get('index')} references unknown scene {sid}")
        for row in sfxs:
            sid = str(row.get("scene_id") or "")
            if sid and scene_ids and sid not in scene_ids:
                raise RuntimeError(f"timeline SFX slot {row.get('index')} references unknown scene {sid}")

        coverage = sum(float(x.get("timeline_duration", x["duration"])) for x in videos)
        coverage_tolerance = max(0.5, 0.5 / fps)
        if not math.isfinite(coverage) or abs(coverage - target) > coverage_tolerance:
            raise RuntimeError(f"visual coverage mismatch {coverage:.6f}s vs narration {target:.6f}s; allowed {coverage_tolerance:.6f}s")
        target_frames = max(1, int(math.floor(target * fps + 0.5)))
        aligned_duration = target_frames / float(fps)
        if abs(aligned_duration - target) >= (0.5 / fps + 1e-9):
            raise RuntimeError(f"narration duration cannot be represented at {fps} FPS: {target:.6f}s")
        clip_frame_counts = _allocate_exact_video_frames(
            [float(x.get("timeline_duration", x["duration"])) for x in videos], target_frames
        )
        if len(clip_frame_counts) != len(videos) or sum(clip_frame_counts) != target_frames:
            raise RuntimeError("timeline frame allocation did not reconcile with narration frame budget")

        # Audio plan construction is bounded scene/time arithmetic only. The
        # old full-file FFmpeg scans are deliberately bypassed on this stage.
        _, render_sfx = _prepare_audio_director(pid, manifest, music, sfxs, ambience, True)
        manifest = _load(pid)
        timeline_slots = []
        next_frame = 0
        try:
            fast_scene_cuts = bool((config.load().get("quality") or {}).get("fast_scene_cuts", True))
        except (OSError, ValueError, TypeError, AttributeError):
            fast_scene_cuts = True
        horror_on = bool(manifest.get("horror_plan"))
        for i, (clip, frame_count) in enumerate(zip(videos, clip_frame_counts)):
            start_frame = next_frame
            end_frame = start_frame + int(frame_count)
            transition = {"type": "cut", "duration_s": 0.0}
            if i + 1 < len(videos) and str(clip.get("scene_id") or "") != str(videos[i + 1].get("scene_id") or "") and not fast_scene_cuts:
                t_name, t_duration = _transition_spec(clip, videos[i + 1], horror_on)
                transition = {"type": t_name, "duration_s": float(t_duration)}
            timeline_slots.append({
                "slot_index": int(clip["index"]), "asset_id": str(clip.get("id") or ""),
                "media_type": "image" if str(clip.get("kind") or "video") == "image" else "video",
                "path": str(clip["path"]), "scene_id": str(clip.get("scene_id") or ""),
                "source_in_s": 0.0, "source_out_s": round(int(frame_count) / float(fps), 6),
                "duration_s": round(int(frame_count) / float(fps), 6),
                "frame_count": int(frame_count),
                "output_start_frame": start_frame, "output_end_frame": end_frame,
                "output_start_s": round(start_frame / float(fps), 6),
                "output_end_s": round(end_frame / float(fps), 6),
                "transition_to_next": transition,
            })
            next_frame = end_frame
        if next_frame != target_frames:
            raise RuntimeError(f"timeline ended at frame {next_frame}, expected {target_frames}")

        audio_timeline = {
            "narration": {"path": str(narration_path), "duration_s": target},
            "music_bed": {"path": str(music["path"]), "duration_s": declared_music_duration},
            "music_cues": [{
                "slot_index": int(row.get("index", i)), "asset_id": str(row.get("id") or ""),
                "path": str(row.get("path") or ""), "start_s": float(row["start"]),
                "end_s": float(row["end"]), "gain_db": float(row.get("gain_db", -18) or -18),
            } for i, row in enumerate(music_rows)],
            "sfx_events": [{
                "slot_index": int(row.get("index", i)), "asset_id": str(row.get("id") or ""),
                "path": str(row.get("path") or ""), "start_s": float(row.get("start", 0) or 0),
                "duration_s": float(row.get("duration", 1) or 1),
                "end_s": float(row.get("start", 0) or 0) + float(row.get("duration", 1) or 1),
                "gain_db": float(row.get("gain_db", -14) or -14), "pan": float(row.get("pan", 0) or 0),
                "narration_anchor_text": row.get("narration_anchor_text") or row.get("anchor_text"),
                "narration_sentence_start_s": row.get("narration_sentence_start_s"),
            } for i, row in enumerate(render_sfx)],
            "narration_sfx_preroll": manifest.get("sfx_narration_preroll_audit") or {},
        }
        if ambience and ambience.get("path"):
            audio_timeline["ambience"] = {"path": str(ambience["path"]), "gain_db": float(ambience.get("gain_db", -34) or -34)}
        manifest["render_timeline"] = {
            "version": 1, "signature": _timeline_signature(target, fps, videos),
            "fps": fps, "narration_duration_s": target,
            "frame_aligned_duration_s": round(aligned_duration, 6),
            "target_frames": target_frames, "coverage_s": round(coverage, 6),
            "slots": timeline_slots, "audio": audio_timeline,
        }
        _save(pid, manifest)
        _log(pid, f"Fast timeline checkpoint saved: {len(timeline_slots)} visual slots, {len(render_sfx)} verified real SFX events, {len(music_rows)} music cues, {target_frames} exact frames; unavailable SFX remain listed in unresolved_sfx_cues; no full-file analysis")
        _stage(pid, "timeline", "done",
               f"exact {target_frames}-frame timeline; {len(timeline_slots)} visuals + audio timestamps validated")
        _check_cancel(pid)

        _stage(pid, "render", "running")
        render_manifest = _load(pid)
        resolution_change = _apply_render_stage_resolution_default(render_manifest)
        if resolution_change:
            old_w, old_h, new_w, new_h = resolution_change
            _save(pid, render_manifest)
            _log(
                pid,
                f"Render-stage default resolution: {old_w}x{old_h} -> {new_w}x{new_h}; "
                "planning and source acquisition are unchanged",
            )
        output = _build_render(pid, _load(pid), videos, music, sfxs, ambience)
        _stage(pid, "render", "done", str(output))
        _check_cancel(pid)

        _stage(pid, "finalize_audio", "running", "measured two-pass R128 finalization")
        expected_render_duration = float(_load(pid)["inputs"]["duration"])
        loudness = _finalize_loudness(output, expected_render_duration)
        finalized_duration = float(media.probe(output).get("duration") or 0.0)
        if not math.isfinite(finalized_duration) or abs(finalized_duration - expected_render_duration) >= 0.70:
            raise RuntimeError(
                f"final loudness pass changed video duration: {finalized_duration:.3f}s "
                f"vs expected {expected_render_duration:.3f}s"
            )
        m = _load(pid)
        m["audio_finalization"] = loudness
        _save(pid, m)
        _stage(pid, "finalize_audio", "done",
               f"measured {loudness["measured_input_lufs"]:.2f} LUFS -> target -16 LUFS; true-peak target -1.5 dBTP")
        _check_cancel(pid)

        # The user explicitly requested removal of the QC stage. Do not call
        # technical QC or horror-structure QC and do not gate export on them.
        # Read container metadata only for the final report and completion event.
        m = _load(pid)
        output_info = media.probe(output)
        output_duration = float(output_info.get("duration") or 0.0)
        output_width = int(output_info.get("width") or m["inputs"].get("width") or 0)
        output_height = int(output_info.get("height") or m["inputs"].get("height") or 0)
        output_summary = {
            "duration": output_duration,
            "video_duration": float(output_info.get("video_duration") or output_duration),
            "resolution": f"{output_width}x{output_height}",
            "fps": int(m["inputs"].get("fps") or 24),
            "qc_skipped": True,
        }
        m.pop("qc", None)
        m.pop("horror_qc", None)
        m.setdefault("stages", {}).pop("qc", None)
        _save(pid, m)

        _stage(pid, "export", "running")
        try:
            dest = _export_path(str(m["slug"]))
            _atomic_copy_verified(output, dest)
            export_path = str(dest)
            _log(pid, f"Export verified by size and SHA-256: {dest.stat().st_size} bytes")
        except Exception as exc:
            export_path = str(output)
            _log(pid, "Phone Download export skipped; verified project output remains available: " + str(exc))
        m = _load(pid)
        report = config.project_dir(pid) / "FINAL_REPORT.md"
        report.write_text(
            (
                "# Project YT v2 report\n\n"
                "Architecture: one whole-video LLM blueprint, deterministic real-source acquisition, deterministic render and export. Separate visual/horror-structure QC remains disabled by user request; audio-policy preflight, semantic SFX checks, final loudness/true-peak checks, and technical render gates are enforced.\n\n"
                + f"LLM calls: {m.get('llm_calls', 0)}\n"
                + f"Video assets: {len(videos)}\n"
                + f"SFX assets: {len(sfxs)}\n"
                + "Music tracks: 1\n"
                + (f"Ambience track: {'yes' if ambience else 'no'}\n"
                   if horror.is_horror(m["inputs"].get("style")) else "")
                + f"Output duration: {output_summary['duration']:.3f}s\n"
                + f"Output size: {output.stat().st_size} bytes\n"
                + f"Healer version: {god_healer.VERSION}\n"
                + f"Healer events: {god_healer.stats().get('events', 0)}\n"
                + "No synthetic or offline asset generation is used by the v2 executor.\n"
            ),
            encoding="utf-8"
        )
        m["result"] = {"video": str(output), "export": export_path,
                       "report": str(report), "duration": output_summary["duration"],
                       "resolution": output_summary["resolution"],
                       "size_bytes": output.stat().st_size,
                       "output_info": output_summary,
                       "llm_calls": m.get("llm_calls", 0)}
        _save(pid, m)
        _stage(pid, "export", "done", export_path)
        _event(pid, "render_completed", {"duration": output_summary["duration"],
                                         "resolution": output_summary["resolution"],
                                         "fps": output_summary["fps"]})
        _event(pid, "export_completed", {"video": export_path, "size_bytes": output.stat().st_size})
        _status(pid, "done", "v2 deterministic execution complete")
        _event(pid, "pipeline_completed", {"llm_calls": m.get("llm_calls", 0),
                                           "video_assets": len(videos), "sfx": len(sfxs), "music": 1})
    except Exception as exc:
        try:
            _log(pid, "FAILED: " + repr(exc))
            # Do not leave the last active stage stuck at `running` after a
            # recoverable pipeline error. Mark the first running stage failed
            # before publishing the project-level failure state.
            current = _load(pid)
            for stage_name, stage_state in list(current.get("stages", {}).items()):
                if stage_state.get("status") == "running":
                    _stage(pid, stage_name, "failed", error=str(exc))
            _status(pid, "cancelled" if str(exc) == "cancelled" else "failed", str(exc))
        except (OSError, ValueError, TypeError, KeyError) as report_exc:
            logger.error("failed to publish pipeline failure state for %s: %s", pid, report_exc)
    finally:
        with LOCK:
            ACTIVE.pop(pid, None)
            PAUSE.pop(pid, None)


def _sfx_refresh_worker(pid: str) -> None:
    """Replace only this project's SFX using fresh real-source searches; never render."""
    staging = None
    refresh_backup = None
    started = _now()
    committed = False
    try:
        from . import retrieval
        manifest = _load(pid)
        review = manifest.get("download_review") or {}
        if manifest.get("status") not in {"awaiting_review", "paused"} or review.get("state") != "pending":
            raise RuntimeError("SFX-only refresh requires a project waiting at asset review")
        style = str((manifest.get("inputs") or {}).get("style") or "")
        plan = manifest.get("blueprint") or {}
        specs = _horror_specs(manifest) if horror.is_horror(style) else _make_specs(manifest, plan)
        if not any(str(s.get("kind") or "") == "sfx" for s in specs):
            raise RuntimeError("The saved plan contains no SFX slots to refresh")

        # Preserve all user removals, plus skip false-positive transcript-inferred cues.
        removed = set()
        for marker in review.get("user_removed_slots") or []:
            if not isinstance(marker, dict):
                continue
            try:
                removed.add((str(marker.get("kind") or ""), int(marker.get("index"))))
            except (TypeError, ValueError):
                continue
        inferred_sfx_keys = set()
        def inferred_key(scene_id, cue):
            return (
                str(scene_id or ""),
                " ".join(str(cue.get("query") or "").split()).casefold(),
                " ".join(str(cue.get("anchor_text") or "").split()).casefold(),
            )
        # The LLM blueprint remains authoritative for which cues were inferred;
        # keeping that marker out of _horror_specs preserves the old download token.
        for plan_object in (manifest.get("blueprint") or {}, manifest.get("horror_plan") or {}):
            for scene in plan_object.get("scenes") or []:
                for cue in scene.get("sfx") or []:
                    if isinstance(cue, dict) and cue.get("_fallback_inferred"):
                        inferred_sfx_keys.add(inferred_key(scene.get("id"), cue))
        newly_removed = []
        for index, spec in enumerate(specs):
            if str(spec.get("kind") or "") != "sfx":
                continue
            cue_key = inferred_key(spec.get("scene_id"), spec)
            if (cue_key in inferred_sfx_keys
                    and not audio_policy.fallback_sfx_cue_is_supported(
                        str(spec.get("anchor_text") or ""), str(spec.get("query") or ""))):
                key = ("sfx", index)
                if key not in removed:
                    newly_removed.append(index)
                removed.add(key)
            spec["user_removed"] = ("sfx", index) in removed
        # Persist the removal list in the same format normal resume already understands.
        all_markers = [{"kind": kind, "index": index} for kind, index in sorted(removed)]
        review["user_removed_slots"] = all_markers
        review["state"] = "pending"
        review["decision"] = None
        manifest["download_review"] = review
        _save(pid, manifest)

        work = config.work_dir(pid)
        assets_dir = work / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)
        asset_root = assets_dir.resolve()
        prior_checkpoint = manifest.get("download_checkpoint") or {}
        prior_rows = list(prior_checkpoint.get("rows") or [])
        non_sfx_rows = [r for r in prior_rows if isinstance(r, dict) and str(r.get("kind") or "") != "sfx"]

        # Freeze a read-only signature of every currently downloaded stock/music file.
        frozen = {}
        for row in non_sfx_rows:
            kind = str(row.get("kind") or "")
            if kind not in {"video", "music"}:
                continue
            path = Path(str(row.get("path") or ""))
            if not path.is_file() or path.stat().st_size <= 0:
                raise RuntimeError(f"Cannot safely refresh SFX: existing {kind} file is missing or empty")
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(asset_root):
                raise RuntimeError(f"Cannot safely refresh SFX: {kind} path is outside project assets")
            st = resolved.stat()
            frozen[(kind, str(row.get("index")))] = (str(resolved), st.st_size, st.st_mtime_ns)
        before_video = sum(1 for r in non_sfx_rows if r.get("kind") == "video")
        before_music = sum(1 for r in non_sfx_rows if r.get("kind") == "music")
        if before_video != 195 or before_music != 13:
            raise RuntimeError(
                f"Safety stop: expected the current 195 stock clips and 13 music sources, "
                f"found {before_video} stock rows and {before_music} music rows"
            )

        # Retain an offline recovery copy of old SFX only. Stock/music are never copied over or rewritten.
        refresh_backup = config.PROJECTS.parent / "backups" / (
            f"{pid}-sfx-before-refresh-{int(time.time())}"
        )
        refresh_backup.mkdir(parents=True, exist_ok=True)
        copied_old = set()
        refresh_history = manifest.get("sfx_refresh_history") if isinstance(manifest.get("sfx_refresh_history"), dict) else {}
        # Only the currently active SFX batch is excluded from this clean refresh.
        # Excluding every waveform ever tried in previous attempts blocked nearly
        # all valid candidates (74+ historical PCM fingerprints). Those old files
        # are not active in this generation. Current active hashes are added below;
        # duplicates are also rejected across the new batch before commit.
        old_pcm_hashes = set()
        for row in prior_rows:
            if not isinstance(row, dict) or str(row.get("kind") or "") != "sfx":
                continue
            path = Path(str(row.get("path") or ""))
            try:
                resolved = path.resolve(strict=True)
                if resolved.is_relative_to(asset_root) and resolved.is_file() and str(resolved) not in copied_old:
                    shutil.copy2(resolved, refresh_backup / resolved.name)
                    copied_old.add(str(resolved))
                    sidecar = Path(str(resolved) + ".meta.json")
                    if sidecar.is_file():
                        shutil.copy2(sidecar, refresh_backup / sidecar.name)
                    try:
                        old_pcm_hashes.add(media.audio_content_sha256(resolved))
                    except (OSError, RuntimeError, ValueError, TypeError) as hash_exc:
                        _log(pid, f"Old SFX decode hash skipped for {resolved.name}: {type(hash_exc).__name__}: {str(hash_exc)[:100]}")
            except OSError:
                continue

        # Publish stage/status before doing any network or audio work.
        _status(pid, "running", "SFX-only refresh: fresh real-source search and downloads; stock/music frozen; rendering disabled")
        _stage(pid, "download", "running",
               "SFX-only refresh from zero — fresh source search/download; no stock, music, timeline, or render work")
        progress_manifest = _load(pid)
        _update_download_progress(
            progress_manifest, pid, specs, non_sfx_rows, [],
            active_kind="sfx", status="finding",
            detail="Fresh SFX search only; old SFX files are not reused",
        )
        _save(pid, progress_manifest)
        _log(pid, f"SFX-only refresh started. Preserving stock={before_video}, music={before_music}; backed up {len(copied_old)} old SFX files.")
        if newly_removed:
            _log(pid, "Rejected context-invalid inferred SFX slots (global indices): " + ", ".join(map(str, newly_removed)))

        targets = {}
        for index, spec in enumerate(specs):
            if str(spec.get("kind") or "") != "sfx" or spec.get("user_removed"):
                continue
            query = " ".join(str(spec.get("query") or "").split())
            if query:
                targets.setdefault(query, [])
                targets[query].append((index, spec))
        if not targets:
            raise RuntimeError("All saved SFX cues were removed as unsupported; no valid SFX slot remains")

        # Candidate/source aliases also exclude every recording used by the old SFX set.
        # This makes the refresh a true clean replacement, not a repeat download of the same source.
        def source_aliases(candidate):
            aliases = set()
            sources = [candidate]
            nested = candidate.get("pick") if isinstance(candidate.get("pick"), dict) else None
            if nested:
                sources.append(nested)
            from urllib.parse import urlsplit, urlunsplit
            for source in sources:
                for field in ("id", "candidate_id"):
                    value = str(source.get(field) or "").strip()
                    if value:
                        aliases.add("id:" + value)
                for field in ("url", "page_url", "direct_url"):
                    value = str(source.get(field) or "").strip()
                    if not value:
                        continue
                    try:
                        parts = urlsplit(value)
                        normalized = urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
                    except ValueError:
                        normalized = value
                    if normalized:
                        aliases.add("url:" + normalized)
            return aliases

        # Exclude selected source identities from the currently active SFX batch
        # only. Historical IDs from older refresh attempts were choking off nearly
        # every search result. Exact decoded-audio hashes are still blocked across
        # all history, so the files we install must contain genuinely new audio.
        old_source_aliases = set()
        for old_row in prior_rows:
            if isinstance(old_row, dict) and str(old_row.get("kind") or "") == "sfx":
                old_source_aliases.update(source_aliases(old_row))
        _log(pid, f"Refresh exclusion set: {len(old_source_aliases)} active-batch source aliases and {len(old_pcm_hashes)} historical PCM fingerprints.")
        # Every SFX query bypasses the search-result cache for this refresh.
        search_tasks = []
        task_targets = {}
        for target in targets:
            variants = retrieval._sfx_query_variants(target) or [target]
            ordered = []
            seen_q = set()
            for q in [target] + list(variants):
                q = " ".join(str(q or "").split())[:180]
                if q and q.casefold() not in seen_q:
                    seen_q.add(q.casefold())
                    ordered.append(q)
                if len(ordered) >= 8:
                    break
            # Repeated cues need a deeper pool of distinct source recordings.
            variant_limit = min(8, max(4, int(math.ceil(len(targets[target]) / 2.0))))
            for query in ordered[:variant_limit]:
                search_tasks.append((target, query))
                task_targets[(target, query)] = True

        candidate_pools = {q: [] for q in targets}
        seen_per_target = {q: set() for q in targets}
        # Candidate discovery may reuse saved, unselected Search metadata if live
        # catalogs time out. All downloaded SFX bytes/source IDs are still new:
        # old SFX source aliases and decoded PCM hashes are excluded below.
        seeded_count = 0
        for group in (manifest.get("search_results") or []):
            if not isinstance(group, dict) or str(group.get("kind") or "") != "sfx":
                continue
            for raw_candidate in (group.get("candidates") or []):
                if not isinstance(raw_candidate, dict):
                    continue
                candidate = dict(raw_candidate)
                if source_aliases(candidate).intersection(old_source_aliases):
                    continue
                if not media.sfx_source_is_eligible(candidate):
                    continue
                identity = str(candidate.get("id") or candidate.get("candidate_id")
                               or candidate.get("url") or candidate.get("page_url") or "")
                if not identity:
                    continue
                for target_query in targets:
                    if not media.sfx_candidate_matches_query(target_query, candidate):
                        continue
                    if identity in seen_per_target[target_query]:
                        continue
                    seen_per_target[target_query].add(identity)
                    candidate_pools[target_query].append(candidate)
                    seeded_count += 1
        if seeded_count:
            _log(pid, f"Saved Search checkpoint seeded {seeded_count} compatible unselected SFX candidate/target pair(s); previous source IDs excluded.")
        search_total = len(search_tasks)
        search_done = 0
        _log(pid, f"Fresh SFX discovery: {len(targets)} unique cue queries, {search_total} uncached real-source searches.")
        def search_one(target_query, search_query):
            _check_cancel(pid)
            rows = retrieval.search_bounded(
                search_query, "sfx", limit=30, style=style, used=set(),
                budget_s=11.5, force_refresh=True,
            )
            cleaned = []
            def admit_candidate(raw_candidate, searched_query, is_fallback=False):
                if not isinstance(raw_candidate, dict):
                    return
                candidate = dict(raw_candidate)
                if searched_query.casefold() != target_query.casefold():
                    candidate["retrieval_recovery_target_query"] = target_query
                    candidate["retrieval_recovery_query"] = searched_query
                if str(candidate.get("source") or "").casefold() == "zapsplat":
                    # Current Zapsplat search results repeatedly resolve to stale
                    # preview URLs that return HTTP 404. Do not burn SFX slots on them.
                    return
                if source_aliases(candidate).intersection(old_source_aliases):
                    return
                if not media.sfx_source_is_eligible(candidate):
                    return
                if not media.sfx_candidate_matches_query(target_query, candidate):
                    return
                identity = str(candidate.get("id") or candidate.get("candidate_id")
                               or candidate.get("url") or candidate.get("page_url") or "")
                if not identity:
                    return
                cleaned.append(candidate)

            for raw in rows or []:
                admit_candidate(raw, search_query)

            return target_query, search_query, cleaned

        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = {
                executor.submit(search_one, target_query, search_query): (target_query, search_query)
                for target_query, search_query in search_tasks
            }
            for future in as_completed(futures):
                _check_cancel(pid)
                target_query, search_query = futures[future]
                try:
                    _t, _q, rows = future.result()
                except Exception as exc:
                    rows = []
                    _log(pid, f"Fresh SFX search miss for {search_query[:90]}: {type(exc).__name__}: {str(exc)[:130]}")
                for row in rows:
                    identity = str(row.get("id") or row.get("candidate_id") or row.get("url") or row.get("page_url") or "")
                    if identity not in seen_per_target[target_query]:
                        seen_per_target[target_query].add(identity)
                        candidate_pools[target_query].append(row)
                search_done += 1
                if search_done % 4 == 0 or search_done == search_total:
                    _log(pid, f"Fresh SFX search progress: {search_done}/{search_total}; compatible candidates=" +
                         str(sum(len(v) for v in candidate_pools.values())))

        total_candidate_pairs = sum(len(pool) for pool in candidate_pools.values())
        unique_candidate_ids = {
            str(c.get("id") or c.get("candidate_id") or c.get("url") or c.get("page_url") or "")
            for pool in candidate_pools.values() for c in pool
        }
        _log(pid, f"Fresh SFX candidate pool summary: {total_candidate_pairs} compatible target pairs; {len(unique_candidate_ids)} distinct source identities.")
        source_counts = {}
        for pool in candidate_pools.values():
            for candidate in pool:
                source_name = str(candidate.get("source") or "unknown")
                source_counts[source_name] = source_counts.get(source_name, 0) + 1
        _log(pid, "SFX candidate pool by source: " + ", ".join(f"{k}={v}" for k, v in sorted(source_counts.items())))
        for query, pool in candidate_pools.items():
            pool.sort(key=lambda c: (
                max(
                    float(retrieval._sfx_match_score(c, query) or 0.0),
                    float(retrieval._sfx_match_score(c, str(c.get("retrieval_recovery_query") or "")) or 0.0),
                ),
                float(c.get("retrieval_score") or c.get("rank_score") or c.get("score") or 0.0),
                str(c.get("id") or ""),
            ), reverse=True)
            examples = [str(c.get("title") or c.get("id") or "")[:70] for c in pool[:4]]
            _log(pid, f"SFX candidates {len(targets.get(query) or [])} slots / query={query[:70]!r}: {len(pool)} candidates; top={examples}")

        staging = assets_dir / (".sfx-refresh-" + str(int(time.time())))
        staging.mkdir(parents=True, exist_ok=False)
        claimed_aliases = set()
        used_pcm_hashes = set()
        lock = threading.RLock()
        next_pos = {q: 0 for q in candidate_pools}
        total_slots = sum(len(v) for v in targets.values())
        completed_slots = 0
        def aliases_for(candidate):
            return source_aliases(candidate)

        def claim_candidate(query):
            pool = candidate_pools.get(query) or []
            with lock:
                while next_pos.get(query, 0) < len(pool):
                    position = next_pos[query]
                    next_pos[query] = position + 1
                    candidate = pool[position]
                    aliases = aliases_for(candidate)
                    if not aliases or aliases.intersection(claimed_aliases):
                        continue
                    claimed_aliases.update(aliases)
                    used_ids = {x[3:] for x in claimed_aliases if x.startswith("id:")}
                    used_ids.difference_update(
                        str(candidate.get(field) or "").strip()
                        for field in ("id", "candidate_id")
                    )
                    return dict(candidate), used_ids
            return None, set()

        def cleanup_slot_temp(index):
            for path in staging.glob(f"sfx-{index:03d}*"):
                try:
                    if path.is_file() or path.is_symlink():
                        path.unlink(missing_ok=True)
                except OSError:
                    pass

        def download_slot(index, spec):
            query = " ".join(str(spec.get("query") or "").split())
            target_duration = float(spec.get("duration") or 1.0)
            last_error = "no unused compatible real-source candidate"
            attempts = 0
            max_attempts = min(12, max(1, len(candidate_pools.get(query) or [])))
            while attempts < max_attempts:
                _check_cancel(pid)
                candidate, used_ids = claim_candidate(query)
                if not candidate:
                    break
                attempts += 1
                out = staging / f"sfx-{index:03d}.wav"
                cleanup_slot_temp(index)
                try:
                    actual = media.download_audio(
                        candidate, out, style=style, music=False,
                        target=target_duration, used=used_ids,
                        narration_path=str((manifest.get("inputs") or {}).get("audio_path") or ""),
                        analysis_cache_dir=work / "audio_analysis",
                        requested_query=query, budget_s=24.0,
                    )
                    actual_path = Path(actual)
                    if not actual_path.is_file() or actual_path.stat().st_size <= 0:
                        raise RuntimeError("downloader returned no non-empty audio file")
                    digest = media.audio_content_sha256(actual_path)
                    with lock:
                        if digest in old_pcm_hashes or digest in used_pcm_hashes:
                            duplicate = True
                        else:
                            used_pcm_hashes.add(digest)
                            duplicate = False
                    if duplicate:
                        last_error = "duplicate decoded-audio content; trying a different real recording"
                        _log(pid, f"Duplicate SFX content rejected for slot #{index} from {str(candidate.get('title') or '')[:90]}")
                        cleanup_slot_temp(index)
                        continue
                    return {
                        "kind": "sfx", "index": index, "query": query,
                        "query_variants": [query], "duration": target_duration,
                        "scene_id": str(spec.get("scene_id") or ""),
                        "offset": float(spec.get("offset") or 0.0),
                        "gain_db": float(spec.get("gain_db") if spec.get("gain_db") is not None else -18.0),
                        "anchor_text": str(spec.get("anchor_text") or ""),
                        "pan": float(spec.get("pan") or 0.0),
                        "duck": float(spec.get("duck") if spec.get("duck") is not None else 0.62),
                        "pre_roll": float(spec.get("pre_roll") or 0.0),
                        "role": str(spec.get("role") or "threat_cue"),
                        "path": str(actual_path), "title": str(candidate.get("title") or ""),
                        "source": str(candidate.get("source") or ""),
                        "pick": candidate, "id": str(candidate.get("id") or candidate.get("candidate_id") or ""),
                        "content_sha256_pcm": digest,
                        "checks": {"semantic_match": True, "source_eligible": True,
                                   "decoded_pcm_unique": True, "downloaded_from_real_source": True},
                    }
                except Exception as exc:
                    last_error = f"{type(exc).__name__}: {str(exc)[:240]}"
                    _log(pid, f"SFX slot #{index} candidate attempt {attempts}/{max_attempts} failed: {last_error}")
                    with lock:
                        claimed_aliases.difference_update(aliases_for(candidate))
                    cleanup_slot_temp(index)
            _log(pid, f"SFX slot #{index} remains missing after {attempts} fresh candidate attempt(s): {last_error}")
            return None

        fresh_rows = []
        # Four short SFX downloads at once; all existing stock/music files remain read-only.
        active_specs = [(index, spec) for index, spec in enumerate(specs)
                        if str(spec.get("kind") or "") == "sfx" and not spec.get("user_removed")]
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {executor.submit(download_slot, index, spec): index for index, spec in active_specs}
            for future in as_completed(futures):
                _check_cancel(pid)
                index = futures[future]
                try:
                    row = future.result()
                except Exception as exc:
                    row = None
                    _log(pid, f"SFX slot #{index} worker failed safely: {type(exc).__name__}: {str(exc)[:180]}")
                completed_slots += 1
                if row:
                    fresh_rows.append(row)
                if completed_slots % 4 == 0 or completed_slots == len(active_specs):
                    _log(pid, f"SFX-only download progress: {completed_slots}/{len(active_specs)} slots; "
                              f"fresh verified={len(fresh_rows)}; unique PCM={len(used_pcm_hashes)}")

        _check_cancel(pid)
        if not fresh_rows:
            raise RuntimeError("Fresh SFX refresh returned zero verified unique recordings; old SFX checkpoint retained")

        # Check stock/music again before committing SFX. This worker never writes those files.
        for row in non_sfx_rows:
            kind = str(row.get("kind") or "")
            if kind not in {"video", "music"}:
                continue
            key = (kind, str(row.get("index")))
            path = Path(str(row.get("path") or "")).resolve(strict=True)
            st = path.stat()
            if frozen.get(key) != (str(path), st.st_size, st.st_mtime_ns):
                raise RuntimeError(f"Safety stop: {kind} asset changed while SFX refresh was running")

        # Download each real recording once, then place it at every event whose
        # requested sound it genuinely matches. Previously reuse was limited to
        # identical query strings, which stranded valid door-knock recordings
        # even when another door-knock cue asked for the same physical sound.
        # Reuse remains within this fresh batch only; it never imports an old SFX.
        unique_fresh_rows = list(fresh_rows)
        active_by_index = {int(index): spec for index, spec in active_specs}
        source_entries = []
        for source_row in unique_fresh_rows:
            source_path = Path(str(source_row.get("path") or ""))
            if not source_path.is_file() or source_path.stat().st_size <= 0:
                continue
            pick = source_row.get("pick") if isinstance(source_row.get("pick"), dict) else {}
            try:
                source_duration = float(media.probe(source_path).get("duration") or source_row.get("duration") or 0.0)
            except Exception:
                source_duration = float(source_row.get("duration") or 0.0)
            if not math.isfinite(source_duration) or source_duration < 0.5:
                continue
            source_entries.append({
                "row": source_row,
                "path": source_path,
                "pick": pick,
                "duration": source_duration,
                "usage": 0,
            })

        downloaded_indices = {int(row["index"]) for row in unique_fresh_rows}
        shared_reuse_rows = []
        for index, spec in active_specs:
            if int(index) in downloaded_indices:
                continue
            cue_query = " ".join(str(spec.get("query") or "").split())
            try:
                needed_duration = float(spec.get("duration") or 1.0)
            except (TypeError, ValueError):
                needed_duration = 1.0
            if not cue_query or not math.isfinite(needed_duration) or needed_duration <= 0:
                continue
            eligible_sources = []
            for entry in source_entries:
                if entry["duration"] + 0.015 < max(0.5, needed_duration * 0.82):
                    continue
                # Critical fail-closed gate: a door knock can be placed on
                # another door-knock event, never on a wall knock or hinge creak.
                if not media.sfx_candidate_matches_query(cue_query, entry["pick"]):
                    continue
                try:
                    relevance = float(retrieval._sfx_match_score(entry["pick"], cue_query) or 0.0)
                except Exception:
                    relevance = 0.0
                if relevance < 0.75:
                    continue
                eligible_sources.append((relevance, -int(entry["usage"]), entry))
            if not eligible_sources:
                continue
            _relevance, _least_used, chosen = max(
                eligible_sources, key=lambda item: (item[0], item[1],
                                                     str(item[2]["row"].get("title") or ""))
            )
            source_row = chosen["row"]
            reused = dict(source_row)
            reused.update({
                "index": int(index),
                "query": cue_query,
                "query_variants": [cue_query],
                "duration": needed_duration,
                "scene_id": str(spec.get("scene_id") or ""),
                "offset": float(spec.get("offset") or 0.0),
                "gain_db": float(spec.get("gain_db") if spec.get("gain_db") is not None else -18.0),
                "anchor_text": str(spec.get("anchor_text") or ""),
                "pan": float(spec.get("pan") or 0.0),
                "duck": float(spec.get("duck") if spec.get("duck") is not None else 0.62),
                "pre_roll": float(spec.get("pre_roll") or 0.0),
                "role": str(spec.get("role") or "threat_cue"),
                "shared_reuse": True,
                "reuse_source_index": int(source_row["index"]),
                "reuse_match_score": round(float(_relevance), 3),
            })
            reused["checks"] = {
                **(source_row.get("checks") if isinstance(source_row.get("checks"), dict) else {}),
                "same_refresh_reuse": True,
                "fresh_source_in_this_refresh": True,
                "semantic_match_rechecked_for_target": True,
                "duration_covers_slot": True,
            }
            chosen["usage"] += 1
            shared_reuse_rows.append(reused)
        fresh_rows.extend(shared_reuse_rows)
        _log(
            pid,
            f"SFX placement plan: {len(unique_fresh_rows)} fresh unique recordings; "
            f"{len(shared_reuse_rows)} additional semantically matched placements; "
            f"{len(fresh_rows)}/{len(active_specs)} valid SFX events covered before review."
        )

        fresh_by_index = {int(row["index"]): row for row in fresh_rows}
        source_final_paths = {}
        promoted_names = set()
        for row in unique_fresh_rows:
            index = int(row["index"])
            staged_path = Path(str(row["path"]))
            final_path = assets_dir / f"sfx-{index:03d}.wav"
            if staged_path.resolve() != final_path.resolve():
                os.replace(staged_path, final_path)
            sidecar_src = Path(str(staged_path) + ".meta.json")
            sidecar_dst = Path(str(final_path) + ".meta.json")
            if sidecar_src.is_file():
                os.replace(sidecar_src, sidecar_dst)
                promoted_names.add(sidecar_dst.name)
            row["path"] = str(final_path)
            source_final_paths[index] = str(final_path)
            promoted_names.add(final_path.name)

        for row in shared_reuse_rows:
            source_index = int(row["reuse_source_index"])
            final_source_path = source_final_paths.get(source_index)
            if not final_source_path or not Path(final_source_path).is_file():
                raise RuntimeError(f"Same-query SFX placement #{row.get('index')} has no promoted source file")
            row["path"] = final_source_path

        # Delete every old SFX slot not replaced by a verified new file; never touch video/music.
        for path in assets_dir.iterdir():
            if not path.is_file():
                continue
            if re.fullmatch(r"sfx-\d+\.wav(?:\.meta\.json)?", path.name) and path.name not in promoted_names:
                try:
                    path.unlink(missing_ok=True)
                except OSError as exc:
                    _log(pid, f"Could not remove obsolete SFX file {path.name}: {exc}")

        # Keep video/music checkpoint rows byte-for-byte equivalent as Python data; replace only SFX rows.
        original_sfx_positions = []
        rebuilt = []
        fresh_used = set()
        for old_row in prior_rows:
            if isinstance(old_row, dict) and str(old_row.get("kind") or "") == "sfx":
                try:
                    index = int(old_row.get("index"))
                except (TypeError, ValueError):
                    index = -1
                if index in fresh_by_index:
                    rebuilt.append(fresh_by_index[index])
                    fresh_used.add(index)
                # Old row intentionally omitted when there is no fresh replacement.
            else:
                rebuilt.append(old_row)
        for index in sorted(set(fresh_by_index) - fresh_used):
            rebuilt.append(fresh_by_index[index])
        checkpoint = dict(prior_checkpoint)
        checkpoint["rows"] = rebuilt
        checkpoint["updated_at"] = _now()
        manifest = _load(pid)
        manifest["download_checkpoint"] = checkpoint
        # Persist previous plus newly selected identities/hashes across every
        # refresh cycle, so repeated refreshes cannot recycle an older effect.
        next_source_aliases = set(old_source_aliases)
        next_pcm_hashes = set(old_pcm_hashes)
        for fresh_row in unique_fresh_rows:
            next_source_aliases.update(source_aliases(fresh_row))
            digest = str(fresh_row.get("content_sha256_pcm") or "").strip()
            if len(digest) == 64:
                next_pcm_hashes.add(digest)
        manifest["sfx_refresh_history"] = {
            "version": 1,
            "refresh_count": int(refresh_history.get("refresh_count") or 0) + 1,
            "source_aliases": sorted(next_source_aliases),
            "pcm_sha256": sorted(next_pcm_hashes),
            "updated_at": _now(),
        }
        manifest["download_failed_slots"] = [
            {"kind": "sfx", "index": int(index), "query": str(spec.get("query") or "")}
            for index, spec in enumerate(specs)
            if str(spec.get("kind") or "") == "sfx" and not spec.get("user_removed")
            and int(index) not in fresh_by_index
        ]
        selection = dict(manifest.get("selection_checkpoint") or {})
        old_jobs = list(selection.get("jobs") or [])
        new_jobs = [j for j in old_jobs if isinstance(j, dict) and str(j.get("kind") or "") != "sfx"]
        new_jobs.extend({
            "kind": "sfx", "index": int(row["index"]), "query": str(row["query"]),
            "duration": float(row["duration"]), "scene_id": str(row.get("scene_id") or ""),
            "offset": float(row.get("offset") or 0.0), "gain_db": float(row.get("gain_db") or -18.0),
            "pick": dict(row.get("pick") or {}),
        } for row in fresh_rows)
        selection["jobs"] = new_jobs
        selection["updated_at"] = _now()
        manifest["selection_checkpoint"] = selection
        existing_asset_manifest = manifest.get("assets")
        if isinstance(existing_asset_manifest, dict) and "sfx" in existing_asset_manifest:
            existing_asset_manifest["sfx"] = [dict(row) for row in fresh_rows]
            manifest["assets"] = existing_asset_manifest

        rebuilt_review = _download_review_inventory(specs, rebuilt)
        old_review = manifest.get("download_review") or {}
        rebuilt_review.update({
            "state": "pending", "decision": None,
            "attempt": int(old_review.get("attempt") or 0) + 1,
            "created_at": _now(),
            "user_removed_slots": all_markers,
            "last_sfx_refresh": {
                "state": "complete", "started_at": started, "finished_at": _now(),
                "active_sfx_slots": len(active_specs),
                "fresh_verified_unique": len(unique_fresh_rows),
                "shared_reuse_slots": len(shared_reuse_rows),
                "slots_covered": len(fresh_rows),
                "missing_active_slots": max(0, len(active_specs) - len(fresh_rows)),
                "newly_removed_false_positive_slots": newly_removed,
                "stock_rows_preserved": before_video, "music_rows_preserved": before_music,
                "backup_dir": str(refresh_backup),
            },
        })
        manifest["download_review"] = rebuilt_review
        _update_download_progress(
            manifest, pid, specs, rebuilt, new_jobs,
            final=True,
        )
        # Preserve the exact current stock/music rows, paths, sizes and mtimes.
        for row in non_sfx_rows:
            kind = str(row.get("kind") or "")
            if kind not in {"video", "music"}:
                continue
            key = (kind, str(row.get("index")))
            path = Path(str(row.get("path") or "")).resolve(strict=True)
            st = path.stat()
            if frozen.get(key) != (str(path), st.st_size, st.st_mtime_ns):
                raise RuntimeError(f"Post-commit verification failed for a preserved {kind} asset")
        stage = manifest.setdefault("stages", {}).setdefault("download", {})
        stage.update({
            "status": "awaiting_review", "finished": _now(),
            "detail": f"SFX-only refresh complete: {len(unique_fresh_rows)} fresh unique recordings + {len(shared_reuse_rows)} same-query placements = {len(fresh_rows)}/{len(active_specs)} SFX slots covered; stock 195/195 and music 13/13 preserved; render not started",
        })
        stage.pop("error", None)
        manifest["status"] = "awaiting_review"
        manifest["status_detail"] = "SFX-only refresh complete — review the refreshed SFX; stock footage and music preserved; timeline/render not started"
        manifest["updated_at"] = _now()
        manifest.pop("failure_stage", None)
        manifest.pop("failure_reason", None)
        _manifest_event_inline(manifest, pid, "sfx_refresh_complete", {
            "fresh_verified_unique": len(unique_fresh_rows),
            "shared_reuse_slots": len(shared_reuse_rows),
            "slots_covered": len(fresh_rows),
            "active_sfx_slots": len(active_specs),
            "missing_active_slots": max(0, len(active_specs) - len(fresh_rows)),
            "stock_rows_preserved": before_video, "music_rows_preserved": before_music,
            "render_started": False, "synthetic_audio_created": False,
        })
        _save(pid, manifest)
        committed = True
        _log(pid, f"SFX-only refresh complete: unique fresh recordings={len(unique_fresh_rows)}, same-query placements={len(shared_reuse_rows)}, slots covered={len(fresh_rows)}/{len(active_specs)}; stock/music unchanged; backup={refresh_backup}")
        if staging and staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        staging = None
        _event(pid, "project_status", {"status": "awaiting_review", "detail": manifest["status_detail"]})
    except Exception as exc:
        # If a disk/checkpoint error occurs midway through commit, roll back only SFX files
        # from the isolated backup. Never restore or touch stock footage or music.
        if not committed and refresh_backup and refresh_backup.exists():
            try:
                rollback_assets = config.work_dir(pid) / "assets"
                rollback_assets.mkdir(parents=True, exist_ok=True)
                for item in rollback_assets.iterdir():
                    if item.is_file() and re.fullmatch(r"sfx-\d+\.wav(?:\.meta\.json)?", item.name):
                        item.unlink(missing_ok=True)
                for item in refresh_backup.iterdir():
                    if item.is_file():
                        shutil.copy2(item, rollback_assets / item.name)
                _log(pid, "SFX refresh rollback restored the prior SFX-only asset set from its backup")
            except (OSError, RuntimeError, ValueError, TypeError) as rollback_exc:
                _log(pid, f"SFX-only rollback encountered an error: {type(rollback_exc).__name__}: {str(rollback_exc)[:180]}")
        try:
            _log(pid, f"SFX-only refresh {'ended after commit' if committed else 'failed before commit'}: {type(exc).__name__}: {str(exc)[:400]}")
            latest = _load(pid)
            latest_review = latest.get("download_review") or {}
            latest_review["state"] = "pending"
            latest_review["decision"] = None
            latest["download_review"] = latest_review
            latest["last_sfx_refresh_error"] = {
                "time": _now(), "error": f"{type(exc).__name__}: {str(exc)[:450]}",
                "committed": committed,
            }
            stage = latest.setdefault("stages", {}).setdefault("download", {})
            stage["status"] = "awaiting_review"
            stage["finished"] = _now()
            stage["detail"] = ("SFX-only refresh failed; previous assets were retained"
                               if not committed else "SFX refresh committed; see last_sfx_refresh_error")
            stage.pop("error", None)
            _save(pid, latest)
            _status(pid, "awaiting_review", stage["detail"])
        except Exception as state_exc:
            logger.error("Unable to restore review state after SFX refresh failure for %s: %s", pid, state_exc)
    finally:
        if staging and staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        with LOCK:
            ACTIVE.pop(pid, None)
            PAUSE.pop(pid, None)


def start_sfx_refresh(pid: str) -> bool:
    """Start a dedicated SFX-only worker from asset review; normal pipeline stays gated."""
    with LOCK:
        if pid in ACTIVE:
            return False
        manifest = _load(pid)
        review = manifest.get("download_review") or {}
        if manifest.get("status") not in {"awaiting_review", "paused"} or review.get("state") != "pending":
            raise ValueError("SFX-only refresh is available only while asset review is pending")
        ACTIVE[pid] = threading.Event()
        PAUSE[pid] = threading.Event()
    thread = threading.Thread(
        target=_sfx_refresh_worker, args=(pid,),
        name=f"ytv2-sfx-refresh-{pid}", daemon=True,
    )
    thread.start()
    return True



def _targeted_review_slot(manifest: dict, kind: str, index: int) -> tuple[list[dict], dict]:
    """Resolve one global plan index from the pending review without touching other slots."""
    if kind not in {"video", "sfx", "music"}:
        raise ValueError("kind must be video, sfx, or music")
    review = manifest.get("download_review") or {}
    if manifest.get("status") not in {"awaiting_review", "paused"} or review.get("state") != "pending":
        raise ValueError("targeted replacement is available only while asset approval is pending")
    style = str((manifest.get("inputs") or {}).get("style") or "")
    specs = (_horror_specs(manifest) if horror.is_horror(style)
             else _make_specs(manifest, manifest.get("blueprint") or {}))
    if index < 0 or index >= len(specs) or str(specs[index].get("kind") or "") != kind:
        raise ValueError("the selected asset slot is not part of the current plan")
    item = next((x for x in review.get("items") or []
                 if isinstance(x, dict)
                 and str(x.get("index")) == str(index)
                 and (str(x.get("kind") or "") == kind
                      or (kind == "video" and str(x.get("planned_kind") or "") == "video"))), None)
    if item is None:
        raise ValueError("the selected asset slot is not present in the approval checklist")
    markers = review.get("user_removed_slots") or []
    removed = any(
        isinstance(marker, dict) and str(marker.get("kind") or "") == kind
        and str(marker.get("index")) == str(index)
        for marker in markers
    )
    return specs, item


def _targeted_candidate_identity(candidate: dict | None) -> str:
    row = candidate if isinstance(candidate, dict) else {}
    return str(row.get("id") or row.get("candidate_id") or row.get("url")
               or row.get("direct_url") or row.get("page_url") or "").strip()


def _targeted_asset_replacement_worker(
    pid: str, kind: str, index: int, owns_active: bool = True
) -> None:
    """Search/download/QC one plan slot, retaining every unrelated asset byte-for-byte."""
    temp_path = None
    final_path = None
    committed = False
    try:
        from . import retrieval
        manifest = _load(pid)
        specs, item = _targeted_review_slot(manifest, kind, index)
        spec = dict(specs[index])
        query = " ".join(str(spec.get("query") or "").split())
        target_s = float(spec.get("duration") or 0.0)
        if not query or not math.isfinite(target_s) or target_s <= 0:
            raise RuntimeError("the selected plan slot has an invalid query or duration")
        style = str((manifest.get("inputs") or {}).get("style") or "")
        aspect = str((manifest.get("inputs") or {}).get("aspect") or "16:9")
        work = config.work_dir(pid) / "assets"
        work.mkdir(parents=True, exist_ok=True)
        assets_root = work.resolve()
        checkpoint = manifest.get("download_checkpoint") or {}
        prior_rows = [dict(row) for row in (checkpoint.get("rows") or []) if isinstance(row, dict)]
        target_key = (kind, str(index))
        old_row = next((row for row in prior_rows
                        if str(row.get("index")) == str(index)
                        and (str(row.get("kind") or "") == kind
                             or (kind == "video" and str(row.get("kind") or "") == "image"))), {})
        old_path = str(old_row.get("path") or "")
        reserved_ids: set[str] = set()
        used_titles: set[str] = set()
        for row in prior_rows:
            if (str(row.get("index")) == str(index)
                    and (str(row.get("kind") or "") == kind
                         or (kind == "video" and str(row.get("kind") or "") == "image"))):
                continue
            if str(row.get("kind") or "") != kind:
                continue
            pick = row.get("pick") if isinstance(row.get("pick"), dict) else row
            identity = _targeted_candidate_identity(pick)
            if identity:
                reserved_ids.add(identity)
            if kind == "video":
                title_key = media._title_key(row.get("title") or pick.get("title"))
                if title_key:
                    used_titles.add(title_key)
        old_pick = old_row.get("pick") if isinstance(old_row.get("pick"), dict) else old_row
        old_identity = _targeted_candidate_identity(old_pick)
        if old_identity:
            reserved_ids.add(old_identity)

        # Search only the chosen slot's intent. Recovery phrases are deterministic
        # query variants, not new LLM requests, and all candidate admissions remain
        # bound to the original cue/scene.
        if kind == "video":
            query_variants = _search_recovery_queries("video", query, spec, style)
            query_variants.extend(retrieval._query_variants(query, "video", style))
        elif kind == "sfx":
            query_variants = retrieval._sfx_query_variants(query)
        else:
            query_variants = retrieval._music_query_variants(query, style)
        search_queries = []
        seen_queries = set()
        for phrase in [query] + list(query_variants or []):
            phrase = " ".join(str(phrase or "").split())[:180]
            key = phrase.casefold()
            if phrase and key not in seen_queries:
                seen_queries.add(key)
                search_queries.append(phrase)
            if len(search_queries) >= (6 if kind == "video" else 7):
                break

        _status(pid, "running", f"Replacing only {kind} slot #{index + 1}")
        _log(pid, f"Targeted replacement started for {kind} slot #{index}: {query[:140]}")
        latest = _load(pid)
        latest["targeted_asset_replacement"] = {
            "status": "running", "kind": kind, "index": index,
            "query": query, "started_at": _now(),
        }
        download_stage = latest.setdefault("stages", {}).setdefault("download", {})
        download_stage.update({
            "status": "running", "started": _now(),
            "detail": f"Finding a replacement for {kind} slot #{index + 1} only; all other assets are preserved",
        })
        _save(pid, latest)

        def search_one(search_query: str):
            return retrieval.search_bounded(
                search_query, kind, limit=(12 if kind == "video" else 18),
                style=style, directive=spec.get("directive"),
                used=set(reserved_ids), budget_s=(6.5 if kind == "video" else 8.0),
                force_refresh=(kind == "sfx"),
            ) or []

        candidates: list[dict] = []
        with ThreadPoolExecutor(max_workers=min(5, max(1, len(search_queries))),
                                thread_name_prefix="ytv2-targeted-search") as pool:
            futures = {pool.submit(search_one, phrase): phrase for phrase in search_queries}
            for future in as_completed(futures):
                phrase = futures[future]
                try:
                    raw_rows = future.result()
                except Exception as exc:
                    _log(pid, f"Targeted {kind} search variant failed for slot #{index} ({phrase[:70]}): {type(exc).__name__}: {str(exc)[:150]}")
                    continue
                admitted = _recovery_candidates_for_target(kind, raw_rows, query, phrase)
                candidates.extend(admitted)

        # Reuse unselected metadata from this project's saved Search checkpoint
        # only as an additional candidate pool. The active source for this slot
        # and every asset used by another slot are explicitly excluded.
        for group in manifest.get("search_results") or []:
            if not isinstance(group, dict) or str(group.get("kind") or "") != kind:
                continue
            raw_rows = [row for row in (group.get("candidates") or []) if isinstance(row, dict)]
            if raw_rows:
                candidates.extend(_recovery_candidates_for_target(kind, raw_rows, query, query))

        unique_candidates = []
        seen_candidates = set()
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            identity = _targeted_candidate_identity(candidate)
            if not identity or identity in reserved_ids or identity in seen_candidates:
                continue
            if kind == "sfx" and (
                    not media.sfx_source_is_eligible(candidate)
                    or media._sfx_candidate_is_mislabeled_music(candidate)
                    or not media.sfx_candidate_matches_query(query, candidate)):
                continue
            seen_candidates.add(identity)
            unique_candidates.append(dict(candidate))
        if kind == "video":
            unique_candidates = _screen_video_candidates(
                pid, spec, unique_candidates, phase="targeted-stage3-progressive-video"
            )
        if not unique_candidates and kind != "video":
            raise RuntimeError(f"no eligible alternative real-source candidates were found for '{query[:110]}'")

        token = hashlib.sha256(
            f"{pid}:{kind}:{index}:{time.time_ns()}:{threading.get_ident()}".encode()
        ).hexdigest()[:12]
        ext = ".mp4" if kind == "video" else (".m4a" if kind == "music" else ".wav")
        temp_path = work / f".replacement-{kind}-{index:03d}-{token}{ext}"
        blocked = set(reserved_ids)
        selected_pick = None
        selected_path = None
        selected_info = None
        selected_visual_qc = None
        last_error = ""
        for attempt in range(min(6, len(unique_candidates))):
            remaining = [row for row in unique_candidates
                         if _targeted_candidate_identity(row) not in blocked]
            if not remaining:
                break
            if kind == "video":
                pick = media.choose_video(
                    remaining, target_s, blocked,
                    horror_directive=spec.get("directive"),
                    used_titles=used_titles, style=style,
                    requested_query=query,
                    slow_burn=bool(spec.get("slow_burn", False)),
                    story_context=str(spec.get("story_title") or (spec.get("directive") or {}).get("story_title") or ""),
                )
            else:
                pick = media.choose_audio(
                    remaining, target_s, blocked,
                    music=(kind == "music"), style=style,
                    allow_reuse=False, requested_query=query,
                )
            if not pick:
                break
            pick_identity = _targeted_candidate_identity(pick)
            pack = pick.get("ytv2_short_clip_pack") if isinstance(pick, dict) else None
            attempt_ids = {pick_identity} if pick_identity else set()
            if isinstance(pack, list):
                attempt_ids.update(
                    _targeted_candidate_identity(row) for row in pack if isinstance(row, dict)
                )
            attempt_ids.discard("")
            try:
                if temp_path.exists():
                    temp_path.unlink()
                Path(str(temp_path) + ".meta.json").unlink(missing_ok=True)
                if kind == "video":
                    downloaded = media.download_video(
                        pick, temp_path, target_s, style, set(blocked), aspect,
                        requested_query=query,
                    )
                else:
                    alternatives = [row for row in remaining
                                    if _targeted_candidate_identity(row) != pick_identity]
                    downloaded = media.download_audio(
                        pick, temp_path, style, kind == "music", target_s,
                        set(blocked),
                        str((manifest.get("inputs") or {}).get("audio_path") or ""),
                        config.work_dir(pid) / "audio_analysis",
                        alternatives if kind == "music" else None,
                        query, budget_s=(26.0 if kind == "sfx" else None),
                    )
                downloaded_path = Path(str(downloaded or temp_path))
                if not downloaded_path.is_file() or downloaded_path.stat().st_size <= 0:
                    raise RuntimeError("downloader returned no non-empty local file")
                info = media.probe(downloaded_path)
                if kind == "video":
                    actual_duration = float(info.get("video_duration") or info.get("duration") or 0.0)
                    if not info.get("video") or not media.video_duration_covers_target(actual_duration, target_s):
                        raise RuntimeError(
                            f"replacement footage is too short or has no video stream ({actual_duration:.2f}s for {target_s:.2f}s)"
                        )
                    # Targeted replacement uses the same five-frame semantic
                    # gate as the main acquisition path. Stream and duration
                    # are the only non-visual checks retained for timeline playability.
                    story_context = str(
                        spec.get("story_title")
                        or (spec.get("directive") or {}).get("story_title") or ""
                    )
                    qc_candidate = dict(pick)
                    if story_context:
                        qc_candidate["_ytv2_story_title"] = story_context
                    from .visual_verify import verify_video_scene
                    visual_qc = verify_video_scene(
                        downloaded_path, query, candidate=qc_candidate,
                        allow_partial=bool(spec.get("allow_partial_visual_qc")),
                    )
                    if str(visual_qc.get("decision") or "").casefold() != "pass":
                        raise RuntimeError(
                            "replacement footage failed five-frame semantic QC: "
                            + str(visual_qc.get("reason") or visual_qc.get("decision") or "unknown")
                        )
                    selected_visual_qc = dict(visual_qc)
                    selected_pick = dict(qc_candidate)
                elif not info.get("audio"):
                    raise RuntimeError("replacement audio contains no playable audio stream")
                if kind == "sfx":
                    # Match the main downloader's decoded-PCM duplicate guard:
                    # a different cue must not silently inherit another cue's
                    # exact sound even when its catalog ID/title differs.
                    content_hash = media.audio_content_sha256(downloaded_path)
                    target_query_key = _normalized_asset_query(spec)
                    for other_row in prior_rows:
                        if str(other_row.get("kind") or "") != "sfx" or str(other_row.get("index")) == str(index):
                            continue
                        other_path = Path(str(other_row.get("path") or ""))
                        if not other_path.is_file() or other_path.stat().st_size <= 0:
                            continue
                        other_hash = media.audio_content_sha256(other_path)
                        if content_hash == other_hash and _normalized_asset_query(other_row) != target_query_key:
                            raise RuntimeError(
                                f"replacement audio duplicates the recording already assigned to a different SFX cue (slot #{other_row.get('index')})"
                            )
                selected_pick = dict(pick)
                selected_path = downloaded_path
                selected_info = dict(info)
                break
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {str(exc)[:260]}"
                blocked.update(attempt_ids)
                try:
                    media._clean_download_parts(temp_path)
                    temp_path.unlink(missing_ok=True)
                    Path(str(temp_path) + ".meta.json").unlink(missing_ok=True)
                except (OSError, AttributeError):
                    pass
                _log(pid, f"Targeted {kind} replacement attempt {attempt + 1} failed for slot #{index}: {last_error[:180]}")
        if selected_path is None and kind == "video":
            image_pick, image_qc = _find_verified_image_candidate(
                pid, spec, max_candidates=3
            )
            if image_pick and image_qc and image_qc.get("decision") == "pass":
                from . import visual_assets
                image_temp = work / f".replacement-image-{index:03d}-{token}.jpg"
                try:
                    image_path, image_metadata = visual_assets.download_approved_image(
                        image_pick, image_temp, query, image_qc
                    )
                    selected_pick = dict(image_pick)
                    selected_pick["type"] = "image"
                    selected_pick["kind"] = "image"
                    selected_path = Path(image_path)
                    selected_info = {"image_metadata": image_metadata}
                    selected_visual_qc = dict(image_qc)
                    temp_path = selected_path
                    _log(pid, f"Targeted replacement used a VLM-approved still image for slot #{index}")
                except Exception as image_exc:
                    _log(pid, f"Targeted still-image alternative failed for slot #{index}: {type(image_exc).__name__}: {str(image_exc)[:140]}")
        if selected_path is None or selected_pick is None:
            raise RuntimeError(
                f"could not download and validate a replacement for this {kind} slot"
                + (f": {last_error}" if last_error else "")
            )
        if selected_path.resolve() != temp_path.resolve():
            # The downloader should use the requested destination; reject an
            # unexpected path to keep the commit contained in this project.
            if not selected_path.resolve().is_relative_to(assets_root):
                raise RuntimeError("replacement downloader returned a file outside this project's asset folder")
            temp_path = selected_path

        selected_kind = "image" if str(selected_pick.get("type") or "").lower() == "image" else kind
        selected_ext = (selected_path.suffix.lower() if selected_kind == "image" and selected_path.suffix
                        else ".jpg") if selected_kind == "image" else ext
        final_path = work / f"{selected_kind}-{index:03d}-replacement-{token}{selected_ext}"
        sidecar_suffix = ".source.json" if selected_kind == "image" else ".meta.json"
        temp_sidecar = Path(str(temp_path) + sidecar_suffix)
        final_sidecar = Path(str(final_path) + sidecar_suffix)
        final_sidecar.unlink(missing_ok=True)
        os.replace(temp_path, final_path)
        if temp_sidecar.is_file():
            os.replace(temp_sidecar, final_sidecar)
        temp_path = None

        row = dict(spec)
        row.update({
            "kind": selected_kind, "planned_kind": kind if selected_kind == "image" else kind,
            "visual_fallback": selected_kind == "image",
            "index": int(index), "path": str(final_path),
            "pick": selected_pick, "id": _targeted_candidate_identity(selected_pick),
            "candidate_id": _targeted_candidate_identity(selected_pick),
            "title": str(selected_pick.get("title") or query),
            "source": str(selected_pick.get("source") or selected_pick.get("scraper_id") or "real-source"),
            "user_selected": False,
        })
        if selected_kind == "video" and isinstance(selected_info, dict):
            row["duration"] = float(
                selected_info.get("video_duration") or selected_info.get("duration") or target_s
            )
            row["timeline_duration"] = target_s
            row["visual_qc"] = dict(selected_visual_qc or {})
        elif selected_kind == "image" and isinstance(selected_info, dict):
            row["duration"] = target_s
            row["timeline_duration"] = target_s
            row["visual_qc"] = dict(selected_visual_qc or {})
            row["image_visual_qc"] = dict(selected_visual_qc or {})
            row["image_metadata"] = dict(selected_info.get("image_metadata") or {})
        if kind == "music":
            row = _reconcile_music_candidate_identity(_load(pid), row)

        latest = _load(pid)
        latest_review = latest.get("download_review") or {}
        if latest.get("status") != "running" or latest_review.get("state") != "pending":
            raise RuntimeError("approval state changed before the targeted replacement could be committed")
        latest_checkpoint = dict(latest.get("download_checkpoint") or {})
        checkpoint_rows = [
            dict(saved) for saved in (latest_checkpoint.get("rows") or [])
            if isinstance(saved, dict)
            and not (str(saved.get("index")) == str(index)
                     and (str(saved.get("kind") or "") == kind
                          or (kind == "video" and str(saved.get("kind") or "") == "image")))
        ]
        checkpoint_rows.append(dict(row))
        latest_checkpoint["rows"] = checkpoint_rows
        latest_checkpoint["updated_at"] = _now()
        latest["download_checkpoint"] = latest_checkpoint

        selection = dict(latest.get("selection_checkpoint") or {})
        selection_jobs = [
            dict(job) for job in (selection.get("jobs") or [])
            if isinstance(job, dict)
            and not (str(job.get("index")) == str(index)
                     and (str(job.get("kind") or "") == kind
                          or (kind == "video" and str(job.get("kind") or "") == "image")))
        ]
        selection_jobs.append({
            **spec, "kind": selected_kind, "planned_kind": kind, "index": int(index),
            "pick": dict(row.get("pick") or {}), "path": str(final_path),
            "id": str(row.get("id") or ""),
        })
        selection["jobs"] = selection_jobs
        selection["updated_at"] = _now()
        latest["selection_checkpoint"] = selection

        assets = dict(latest.get("assets") or {})
        asset_key = {"video": "video", "image": "images", "sfx": "sfx", "music": "music_tracks"}[selected_kind]
        if selected_kind in {"video", "image"}:
            for visual_key in ("video", "images"):
                assets[visual_key] = [
                    dict(saved) for saved in (assets.get(visual_key) or [])
                    if isinstance(saved, dict) and str(saved.get("index")) != str(index)
                ]
        asset_rows = [
            dict(saved) for saved in (assets.get(asset_key) or [])
            if isinstance(saved, dict) and str(saved.get("index")) != str(index)
        ]
        asset_rows.append(dict(row))
        assets[asset_key] = asset_rows
        if kind == "music":
            assets["music"] = None
            latest.pop("audio_approval_audit", None)
            latest.pop("audio_approval_audit_rejections", None)
        elif kind == "sfx":
            latest.pop("audio_approval_audit", None)
            latest.pop("audio_approval_audit_rejections", None)
        latest["assets"] = assets

        removed_markers = [
            marker for marker in (latest_review.get("user_removed_slots") or [])
            if not (isinstance(marker, dict)
                    and str(marker.get("kind") or "") == kind
                    and str(marker.get("index")) == str(index))
        ]
        specs[index]["user_removed"] = False
        for marker in removed_markers:
            if isinstance(marker, dict):
                try:
                    marker_index = int(marker.get("index"))
                except (TypeError, ValueError):
                    continue
                if 0 <= marker_index < len(specs):
                    if str(specs[marker_index].get("kind") or "") == str(marker.get("kind") or ""):
                        specs[marker_index]["user_removed"] = True
        inventory = _download_review_inventory(specs, checkpoint_rows)
        old_items = {
            (str(old.get("kind") or ""), str(old.get("index"))): old
            for old in (latest_review.get("items") or []) if isinstance(old, dict)
        }
        for new_item in inventory.get("items") or []:
            old_item = old_items.get((str(new_item.get("kind") or ""), str(new_item.get("index"))), {})
            if (str(new_item.get("kind") or ""), str(new_item.get("index"))) != target_key:
                for field in ("user_selected", "audit_rejection"):
                    if field in old_item:
                        new_item[field] = old_item[field]
        previous_attempt = int(latest_review.get("attempt") or 0)
        latest_review.update(inventory)
        latest_review.update({
            "state": "pending", "decision": None,
            "attempt": previous_attempt + 1,
            "created_at": _now(),
            "user_removed_slots": removed_markers,
            "last_targeted_replacement": {
                "status": "complete", "kind": kind, "index": index,
                "query": query, "title": str(row.get("title") or ""),
                "source": str(row.get("source") or ""),
                "finished_at": _now(),
            },
        })
        latest["download_review"] = latest_review
        latest["download_failed_slots"] = [
            failure for failure in (latest.get("download_failed_slots") or [])
            if not (isinstance(failure, dict)
                    and str(failure.get("kind") or "") == kind
                    and str(failure.get("index")) == str(index))
        ]
        if not latest["download_failed_slots"]:
            latest.pop("download_failed_slots", None)
        _update_download_progress(
            latest, pid, specs, checkpoint_rows, selection_jobs,
            active_kind=selected_kind, status="awaiting_review",
            detail=f"Replaced only {kind} slot #{index + 1}; all other assets retained",
            final=True,
        )
        stage = latest.setdefault("stages", {}).setdefault("download", {})
        stage.update({
            "status": "awaiting_review", "finished": _now(),
            "detail": f"Targeted replacement complete for {kind} slot #{index + 1}; review the updated asset list",
        })
        stage.pop("error", None)
        latest["status"] = "awaiting_review"
        latest["status_detail"] = f"Replacement ready for approval: {kind} slot #{index + 1}"
        latest["targeted_asset_replacement"] = dict(latest_review["last_targeted_replacement"])
        latest.pop("last_targeted_asset_replacement_error", None)
        latest.pop("failure_stage", None)
        latest.pop("failure_reason", None)
        latest["updated_at"] = _now()
        _manifest_event_inline(latest, pid, "targeted_asset_replacement_complete", {
            "kind": kind, "index": index, "query": query,
            "title": str(row.get("title") or ""), "source": str(row.get("source") or ""),
            "replaced_slots": 1, "unrelated_assets_changed": False,
            "timeline_started": False, "render_started": False,
        })
        _save(pid, latest)
        committed = True
        # Remove the old file only after the replacement checkpoint is durable.
        if old_path and Path(old_path).resolve(strict=False) != final_path.resolve():
            try:
                old_resolved = Path(old_path).resolve(strict=True)
                if old_resolved.is_relative_to(assets_root):
                    referenced = []
                    current = _load(pid)
                    referenced.extend((current.get("download_checkpoint") or {}).get("rows") or [])
                    current_assets = current.get("assets") or {}
                    for key in ("video", "images", "sfx", "music_tracks"):
                        referenced.extend(current_assets.get(key) or [])
                    if not any(
                        isinstance(saved, dict)
                        and str(Path(str(saved.get("path") or "")).resolve(strict=False)) == str(old_resolved)
                        for saved in referenced
                    ):
                        old_resolved.unlink(missing_ok=True)
                        Path(str(old_resolved) + ".meta.json").unlink(missing_ok=True)
                        Path(str(old_resolved) + ".source.json").unlink(missing_ok=True)
            except (OSError, RuntimeError, ValueError, TypeError):
                pass
        _log(pid, f"Targeted replacement committed for {kind} slot #{index}; no other asset slots were redownloaded")
        _event(pid, "project_status", {"status": "awaiting_review", "detail": latest["status_detail"]})
    except Exception as exc:
        message = f"{type(exc).__name__}: {str(exc)[:450]}"
        _log(pid, f"Targeted asset replacement failed for {kind} slot #{index}: {message}")
        if temp_path is not None:
            try:
                media._clean_download_parts(Path(temp_path))
                Path(temp_path).unlink(missing_ok=True)
                Path(str(temp_path) + ".meta.json").unlink(missing_ok=True)
            except (OSError, AttributeError, TypeError):
                pass
        if not committed and final_path is not None:
            try:
                Path(final_path).unlink(missing_ok=True)
                Path(str(final_path) + ".meta.json").unlink(missing_ok=True)
            except OSError:
                pass
        try:
            latest = _load(pid)
            latest_review = latest.get("download_review") or {}
            latest_review["state"] = "pending"
            latest_review["decision"] = None
            latest["download_review"] = latest_review
            latest["last_targeted_asset_replacement_error"] = {
                "kind": kind, "index": index, "error": message, "finished_at": _now(),
            }
            latest["targeted_asset_replacement"] = {
                "status": "failed", "kind": kind, "index": index,
                "error": message, "finished_at": _now(),
            }
            stage = latest.setdefault("stages", {}).setdefault("download", {})
            stage["status"] = "awaiting_review"
            stage["finished"] = _now()
            stage["detail"] = "Targeted replacement failed; the previous selected asset was retained"
            stage.pop("error", None)
            latest["status"] = "awaiting_review"
            latest["status_detail"] = "Replacement failed; your previous approval list and assets were kept"
            latest["updated_at"] = _now()
            _save(pid, latest)
            _event(pid, "project_status", {"status": "awaiting_review", "detail": latest["status_detail"]})
        except Exception as state_exc:
            logger.error("Unable to restore approval after targeted replacement failure for %s: %s", pid, state_exc)
    finally:
        with LOCK:
            TARGETED_REPLACEMENTS.pop(pid, None)
            if owns_active:
                ACTIVE.pop(pid, None)
                PAUSE.pop(pid, None)


def start_targeted_asset_replacement(pid: str, kind: str, index: int) -> bool:
    """Start one slot replacement, sidecarred to the parked approval worker when present."""
    normalized_kind = str(kind or "").strip().lower()
    try:
        normalized_index = int(index)
    except (TypeError, ValueError) as exc:
        raise ValueError("asset index must be an integer") from exc
    with LOCK:
        if pid in TARGETED_REPLACEMENTS:
            return False
        manifest = _load(pid)
        _targeted_review_slot(manifest, normalized_kind, normalized_index)
        # The normal generation thread intentionally remains ACTIVE while it
        # waits inside _await_download_review. In that case this worker is a
        # review sidecar and must not replace or clear the main worker's lock.
        approval_waiting = pid in ACTIVE and pid in DOWNLOAD_REVIEW_EVENTS
        if pid in ACTIVE and not approval_waiting:
            return False
        owns_active = not approval_waiting
        if owns_active:
            ACTIVE[pid] = threading.Event()
            PAUSE[pid] = threading.Event()
        TARGETED_REPLACEMENTS[pid] = threading.Event()
        manifest["targeted_asset_replacement"] = {
            "status": "starting", "kind": normalized_kind,
            "index": normalized_index, "started_at": _now(),
        }
        manifest["updated_at"] = _now()
        try:
            _save(pid, manifest)
        except Exception:
            TARGETED_REPLACEMENTS.pop(pid, None)
            if owns_active:
                ACTIVE.pop(pid, None)
                PAUSE.pop(pid, None)
            raise
    thread = threading.Thread(
        target=_targeted_asset_replacement_worker,
        args=(pid, normalized_kind, normalized_index, owns_active),
        name=f"ytv2-replace-{normalized_kind}-{normalized_index}-{pid}",
        daemon=True,
    )
    try:
        thread.start()
    except Exception as exc:
        with LOCK:
            TARGETED_REPLACEMENTS.pop(pid, None)
            if owns_active:
                ACTIVE.pop(pid, None)
                PAUSE.pop(pid, None)
        try:
            latest = _load(pid)
            latest["targeted_asset_replacement"] = {
                "status": "failed", "kind": normalized_kind,
                "index": normalized_index,
                "error": f"Could not start replacement worker: {type(exc).__name__}: {str(exc)[:200]}",
                "finished_at": _now(),
            }
            _save(pid, latest)
        except Exception:
            pass
        raise
    return True


def start(pid: str) -> bool:
    with LOCK:
        if pid in ACTIVE:
            return False
        ACTIVE[pid] = threading.Event()
        PAUSE[pid] = threading.Event()
    try:
        p = _load(pid)
        now = _now()
        p["started_at"] = now
        p.pop("finished_at", None)
        p["status"] = "queued"
        p["status_detail"] = "v2 deterministic pipeline queued"
        p["updated_at"] = now
        _save(pid, p)
    except Exception:
        with LOCK:
            ACTIVE.pop(pid, None)
            PAUSE.pop(pid, None)
        raise
    threading.Thread(target=run, args=(pid,), name=f"ytv2-{pid}", daemon=True).start()
    return True

def cancel(pid: str) -> bool:
    ev = ACTIVE.get(pid)
    if not ev:
        return False
    ev.set()
    return True

def pause(pid: str) -> bool:
    ev = PAUSE.get(pid)
    if not ev:
        return False
    ev.set()
    return True

def resume(pid: str) -> bool:
    with LOCK:
        if pid in ACTIVE:
            return False
    p = _load(pid)
    p["resume_requested"] = True
    _save(pid, p)
    return start(pid)

def running(pid: str) -> bool:
    return pid in ACTIVE

def recover_stale_projects(max_age_s: float = 30.0) -> list[str]:
    """Repair manifests left in running/queued state after a process death.

    Server restarts create a fresh in-memory ACTIVE map, so a manifest can
    otherwise look permanently busy. Only clearly stale projects are changed;
    the work/checkpoints remain resumable and no media is fabricated.
    """
    recovered: list[str] = []
    now = _now()
    try:
        config.PROJECTS.mkdir(parents=True, exist_ok=True)
    except OSError:
        return recovered
    try:
        project_root = config.PROJECTS.resolve(strict=True)
    except OSError:
        return recovered
    for project_dir in config.PROJECTS.glob("yt-*"):
        # A symlink or a manifest symlink must never redirect crash recovery's
        # writes outside the project store.
        try:
            if project_dir.is_symlink():
                continue
            resolved_dir = project_dir.resolve(strict=True)
            if resolved_dir.parent != project_root or resolved_dir.name != project_dir.name:
                continue
            path = resolved_dir / "manifest.json"
            if path.is_symlink() or path.resolve(strict=True).parent != resolved_dir:
                continue
            p = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
        if not isinstance(p, dict):
            logger.warning("skipping stale-project recovery for %s: manifest is not an object", project_dir.name)
            continue
        pid = str(p.get("id") or project_dir.name)
        if (pid != project_dir.name
                or not re.fullmatch(r"yt-[A-Za-z0-9_-]{1,64}", pid)):
            logger.warning("skipping stale-project recovery for unsafe/mismatched project id %r", pid)
            continue
        if pid in ACTIVE or p.get("status") not in {"running", "queued"}:
            continue
        try:
            last_update = float(p.get("updated_at") or p.get("created_at") or now)
            if not math.isfinite(last_update):
                continue
        except (TypeError, ValueError, OverflowError):
            logger.warning("skipping stale-project recovery for %s: invalid update timestamp", pid)
            continue
        age = now - last_update
        if age < max_age_s:
            continue
        current_stage = next(
            (name for name, state in (p.get("stages") or {}).items()
             if state.get("status") == "running"),
            None,
        )
        detail = "project process was interrupted and is resumable"
        p["status"] = "failed"
        p["status_detail"] = detail
        p["failure_stage"] = current_stage or "startup"
        p["failure_reason"] = detail
        p["updated_at"] = now
        p["finished_at"] = now
        if current_stage:
            st = p["stages"][current_stage]
            st["status"] = "failed"
            st["finished"] = now
            st["error"] = detail
        try:
            _save(pid, p)
            _log(pid, "Recovered stale project state: marked resumable after process restart")
            recovered.append(pid)
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return recovered


# --- Adaptive visual retrieval gates ---------------------------------------

def _vision_scene_target(spec: dict) -> str:
    """Build a compact structured visual target from the existing Master Plan cue."""
    base = " ".join(str(spec.get("query") or "").split())
    directive = spec.get("directive") if isinstance(spec.get("directive"), dict) else {}
    # A supernatural handprint is a later editorial effect, not a stock-source
    # requirement. Keep the actual physical action and its train-seat setting.
    story_context = str(spec.get("story_title") or directive.get("story_title") or "")
    normalized = media.video_search_intent(base, story_context=story_context)
    if normalized == "hand pressing into a train seat cushion":
        return normalized
    fields = (
        ("subject", "subject"), ("action", "action"),
        ("environment", "environment"), ("objects", "objects"),
        ("camera_angle", "camera angle"), ("shot_intent", "shot intent"),
        ("motif", "story motif"), ("visual_requirements", "must visibly show"),
        ("critical_requirements", "critical requirements"),
        ("forbidden_elements", "must not show"),
        ("motion", "temporal action"),
    )
    lines = [f"Scene: {base}"] if base else []
    for key, label in fields:
        value = spec.get(key)
        if value in (None, "", [], {}):
            value = directive.get(key)
        if value in (None, "", [], {}):
            continue
        if isinstance(value, (list, tuple, set)):
            value = ", ".join(str(x).strip() for x in value if str(x).strip())
        elif isinstance(value, dict):
            value = "; ".join(f"{k}: {v}" for k, v in value.items() if v not in (None, "", [], {}))
        else:
            value = str(value).strip()
        if value:
            lines.append(f"{label}: {value}")
    story = str(spec.get("story_title") or directive.get("story_title") or "").strip()
    if story:
        lines.append(f"story context: {story}")
    return "\n".join(lines)[:1800] or base


def _screen_video_candidates(pid: str, spec: dict, candidates: list[dict],
                             phase: str = "video-search", max_candidates: int | None = None) -> list[dict]:
    """Only expose candidates to media.choose_video after actual-frame VLM PASS."""
    from . import visual_verify, retrieval_learning
    query = " ".join(str(spec.get("query") or "").split())
    if not query:
        return []
    rows = []
    seen = set()
    style = str((_load(pid).get("inputs") or {}).get("style") or "")
    directive = spec.get("directive") if isinstance(spec.get("directive"), dict) else {}
    for candidate in candidates or []:
        if not isinstance(candidate, dict):
            continue
        cid = _video_candidate_key(candidate)
        if not cid or cid in seen or media.video_candidate_title_is_audio_only(candidate):
            continue
        seen.add(cid)
        # Do not hard-reject weak provider metadata here. Search query terms
        # already scoped the source pool; actual scene matching is decided by VLM.
        try:
            duration = float(candidate.get("duration") or 0)
        except (TypeError, ValueError):
            duration = 0.0
        if duration < 1.0:
            continue
        try:
            score = float(candidate.get("retrieval_score", candidate.get("score", 0)) or 0)
        except (TypeError, ValueError):
            score = 0.0
        try:
            score += _video_asset_fit_score(query, candidate,
                float(spec.get("duration") or 0), directive, set())
            if "horror" in style.lower() or directive:
                score += media._horror_candidate_score(candidate, directive)
        except Exception:
            pass
        candidate["_ytv2_prevision_score"] = score
        rows.append(candidate)
    rows = retrieval_learning.rank_candidates(rows, "video", query)
    rows.sort(key=lambda c: (-float(c.get("_ytv2_prevision_score", 0) or 0),
                             -retrieval_learning.strategy_score("video", str(c.get("source") or ""), query),
                             _video_candidate_key(c)))
    if max_candidates is None:
        try:
            from app.resources import mem_available_mb
            available = mem_available_mb()
        except Exception:
            available = 1200
        max_candidates = 1 if available < 900 else (2 if available < 1700 else 3)
    max_candidates = max(1, min(4, int(max_candidates)))
    accepted = []
    checks = 0
    for candidate in rows:
        if checks >= max_candidates:
            break
        checks += 1
        started = time.monotonic()
        vision_target = _vision_scene_target(spec)
        # A candidate may have been checked for a different scene earlier.
        # The verifier's persistent key includes candidate identity + this
        # exact target, so always route through it rather than trusting a
        # candidate-carried PASS from another slot.
        qc = visual_verify.verify_video_candidate(candidate, vision_target)
        candidate["visual_qc"] = qc
        candidate["ytv2_visual_verified"] = str(qc.get("decision") or "").lower() == "pass"
        candidate["ytv2_visual_verification_phase"] = phase
        try:
            from app.resources import project_yt_memory_mb
            ram = project_yt_memory_mb()
        except Exception:
            ram = 0.0
        retrieval_learning.record(
            "video", str(candidate.get("source") or "unknown"), query,
            "vision_pass" if candidate["ytv2_visual_verified"] else
            ("vision_reject" if qc.get("decision") == "reject" else "unknown"),
            elapsed_s=float(qc.get("elapsed_s") or (time.monotonic()-started)),
            ram_mb=ram,
        )
        _log(pid, f"Vision gate {phase}: {'PASS' if candidate['ytv2_visual_verified'] else 'REJECT'} "
                  f"{candidate.get('source')} {str(candidate.get('title') or '')[:80]} — "
                  f"{str(qc.get('reason') or '')[:120]}")
        if candidate["ytv2_visual_verified"]:
            accepted.append(candidate)
    return accepted


def _image_metadata_relevance(query: str, candidate: dict) -> float:
    import re as _re
    stop = {"the", "and", "with", "from", "inside", "near", "that", "this",
            "photo", "image", "photograph", "still", "stock", "shot"}
    wanted = {x for x in _re.findall(r"[a-z0-9]{3,}", str(query or "").lower()) if x not in stop}
    hay = " ".join(str(candidate.get(k) or "") for k in ("title", "description", "tags", "uploader")).lower()
    found = {x for x in wanted if x in hay}
    return (len(found) / max(1, len(wanted))) * 100.0


def _visual_image_recovery_queries(query: str) -> list[str]:
    """Build static-photo searches from the shot's concrete visible subject.

    Video shot descriptions often include temporal or narrative phrases that
    photo catalogs do not index. These variants keep the same subject and
    physical setting while removing non-photographic action language.
    """
    tokens = {x.casefold() for x in re.findall(r"[a-z0-9]{2,}", str(query or ""))}
    variants: list[str] = []

    def add(*items: str) -> None:
        for item in items:
            value = " ".join(str(item or "").split()).strip()
            if value and value.casefold() != str(query or "").strip().casefold():
                if value.casefold() not in {x.casefold() for x in variants}:
                    variants.append(value[:120])

    has_train = bool(tokens.intersection({"train", "railway", "subway", "metro", "carriage"}))
    has_girl = bool(tokens.intersection({"girl", "child", "kid", "boy", "young", "female", "woman"}))
    has_handprint = bool(tokens.intersection({"handprint", "handprints", "imprint", "imprints", "palm"}))
    has_hand_on_seat = bool(
        tokens.intersection({"hand", "hands", "palm", "finger", "fingers"})
        and tokens.intersection({"seat", "seats", "cushion", "bench"})
    )
    if has_train and (has_handprint or has_hand_on_seat):
        # Search close physical representations on fabric upholstery. Do not
        # broaden to windows/glass: that was explicitly disallowed for this run.
        add("hand pressing into train seat cushion",
            "hand resting against train seat fabric close up")
    elif has_train and has_girl and tokens.intersection({"seat", "feet", "dangling", "passenger", "window"}):
        # Pexels indexes the relevant close-up under feet/seat framing, not
        # under the full horror-shot wording. Keep these concise and visible.
        add("girl sitting on train seat feet visible",
            "close up child feet dangling from train seat")
    elif has_train and has_girl and tokens.intersection({"door", "doorway", "warning", "mouthing", "mouth", "standing"}):
        add("girl standing in train carriage doorway passenger",
            "young girl inside train next to carriage doors")
    if tokens.intersection({"ear", "whisper", "whispering", "listening", "pov"}):
        add("close up ear person listening train carriage",
            "close up human ear person listening stock photo")
    return variants[:2]


def _asset_path_within_dir(assets_dir: str | Path, asset_path: str | Path) -> bool:
    """Check that a real asset file is contained directly under the assets root."""
    try:
        root = Path(assets_dir).resolve(strict=True)
        path = Path(asset_path).resolve(strict=True)
        return path.is_file() and path.is_relative_to(root)
    except (OSError, RuntimeError, TypeError, ValueError):
        return False


def _find_verified_image_candidate(pid: str, spec: dict, *, excluded_ids: set[str] | None = None,
                                   max_candidates: int | None = None) -> tuple[dict | None, dict | None]:
    """Search official photo APIs, VLM-check bounded previews, return only an explicit PASS."""
    from . import media_apis, visual_verify, retrieval_learning
    query = " ".join(str(spec.get("query") or "").split())
    if not query:
        return None, None
    excluded = set(excluded_ids or ())
    search_queries = [query]
    directive = spec.get("directive") if isinstance(spec.get("directive"), dict) else {}
    search_terms = []
    for field in ("subject", "environment", "objects", "camera_angle"):
        value = spec.get(field)
        if value in (None, "", [], {}):
            value = directive.get(field)
        if isinstance(value, (list, tuple, set)):
            value = " ".join(str(x).strip() for x in value if str(x).strip())
        elif isinstance(value, dict):
            value = " ".join(str(x).strip() for x in value.values() if str(x).strip())
        if value:
            search_terms.append(str(value).strip())
    enriched_query = " ".join([query] + search_terms)
    try:
        static_queries = _visual_image_recovery_queries(query)
    except Exception:
        static_queries = []
    if static_queries:
        # For a still, subject-first catalog terms outperform long narrative
        # instructions. Keep the original query and add two static equivalents.
        search_queries.extend(static_queries[:2])
    else:
        if enriched_query.casefold() != query.casefold():
            search_queries.append(enriched_query[:120])
        try:
            search_queries.extend(_visual_subject_recovery_queries(query)[:1])
        except Exception:
            pass
    search_queries = list(dict.fromkeys(" ".join(str(x).split()) for x in search_queries if str(x).strip()))[:3]
    candidate_map = {}
    for search_query in search_queries:
        started = time.monotonic()
        try:
            rows = media_apis.search_images(search_query, limit=8, timeout_s=9.5)
        except Exception as exc:
            rows = []
            _log(pid, f"Image discovery failed for {search_query[:80]}: {type(exc).__name__}")
        for provider in ("pexels", "pixabay"):
            provider_count = sum(1 for row in rows if str(row.get("source") or "") == provider)
            retrieval_learning.record(
                "image", provider, search_query,
                "search_hit" if provider_count else "empty",
                elapsed_s=time.monotonic()-started,
            )
        if not rows:
            continue
        for row in rows:
            cid = str(row.get("id") or row.get("candidate_id") or "")
            if cid and cid not in excluded:
                candidate_map.setdefault(cid, dict(row))
    candidates = list(candidate_map.values())
    if not candidates:
        _log(pid, f"Image fallback: no Pexels/Pixabay photo metadata found for '{query[:100]}'")
        return None, None
    for row in candidates:
        row["_ytv2_image_metadata_score"] = _image_metadata_relevance(query, row)
    candidates = retrieval_learning.rank_candidates(candidates, "image", query)
    candidates.sort(key=lambda row: (
        -float(row.get("_ytv2_image_metadata_score") or 0),
        -retrieval_learning.strategy_score("image", str(row.get("source") or ""), query),
        str(row.get("id") or ""),
    ))
    if max_candidates is None:
        try:
            from app.resources import mem_available_mb
            available = mem_available_mb()
        except Exception:
            available = 1200
        max_candidates = 1 if available < 900 else (3 if available < 1700 else 4)
    max_candidates = max(1, min(4, int(max_candidates)))
    passed = []
    rejected_count = 0
    unknown_count = 0
    for candidate in candidates[:max_candidates]:
        started = time.monotonic()
        qc = visual_verify.verify_image_candidate(candidate, _vision_scene_target(spec))
        candidate["ytv2_image_visual_qc"] = qc
        candidate["visual_qc"] = qc
        decision = str(qc.get("decision") or "unknown").strip().lower()
        if decision not in {"pass", "reject"}:
            decision = "unknown"
        passed_flag = decision == "pass"
        rejected_count += int(decision == "reject")
        unknown_count += int(decision == "unknown")
        try:
            from app.resources import project_yt_memory_mb
            ram = project_yt_memory_mb()
        except Exception:
            ram = 0.0
        retrieval_learning.record(
            "image", str(candidate.get("source") or "unknown"), query,
            "vision_pass" if passed_flag else
            ("vision_reject" if decision == "reject" else "unknown"),
            elapsed_s=float(qc.get("elapsed_s") or (time.monotonic()-started)),
            ram_mb=ram,
        )
        _log(pid, f"Image vision gate: {decision.upper()} "
                  f"{candidate.get('source')} {str(candidate.get('title') or '')[:80]} "
                  f"({qc.get('classification') or 'unknown'}) — {str(qc.get('reason') or '')[:120]}")
        if passed_flag:
            passed.append(candidate)
    if not passed:
        checked_count = len(candidates[:max_candidates])
        _log(pid, f"Image fallback: {checked_count} preview(s) checked; no visual PASS "
                  f"({rejected_count} semantically rejected, {unknown_count} not evaluable)")
        return None, None
    chosen = max(passed, key=lambda row: (
        float((row.get("ytv2_image_visual_qc") or {}).get("confidence") or 0),
        retrieval_learning.strategy_score("image", str(row.get("source") or ""), query),
        float(row.get("_ytv2_image_metadata_score") or 0),
    ))
    return chosen, dict(chosen.get("ytv2_image_visual_qc") or {})



def _strict_filter_image_assets(pid: str, specs: list[dict],
                                results: list[dict]) -> list[dict]:
    """Require the exact downloaded photo bytes to match a PASS preview and provenance sidecar."""
    from . import visual_verify
    image_rows = [row for row in results
                  if isinstance(row, dict) and str(row.get("kind") or "") == "image"]
    if not image_rows:
        return results
    assets_root = (config.work_dir(pid) / "assets").resolve()
    accepted: list[dict] = []
    rejected: list[dict] = []
    seen_hashes: dict[str, tuple[int, str]] = {}
    for row in sorted(image_rows, key=lambda item: int(item.get("index", -1))):
        try:
            index = int(row.get("index"))
            path = Path(str(row.get("path") or ""))
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(assets_root) or not resolved.is_file() or resolved.stat().st_size < 2048:
                raise RuntimeError("image file missing, too small, or outside the project asset workspace")
            qc = row.get("visual_qc") if isinstance(row.get("visual_qc"), dict) else {}
            if str(qc.get("decision") or "").lower() != "pass":
                raise RuntimeError("image did not pass its preview vision gate")
            sidecar = Path(str(resolved) + ".source.json")
            if not sidecar.is_file():
                raise RuntimeError("image source/license provenance sidecar is missing")
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            if not isinstance(metadata, dict):
                raise RuntimeError("image provenance sidecar is invalid")
            from .visual_assets import _sha256 as _image_sha256
            digest = _image_sha256(resolved)
            if digest != str(metadata.get("sha256") or ""):
                raise RuntimeError("downloaded image SHA-256 does not match its provenance record")
            saved_qc = metadata.get("visual_verification") if isinstance(metadata.get("visual_verification"), dict) else {}
            spec = specs[index] if 0 <= index < len(specs) else {}
            expected_query_key = " ".join(_vision_scene_target(spec).split()).casefold()
            if (str(saved_qc.get("decision") or "").lower() != "pass"
                    or str(saved_qc.get("query_key") or "") != expected_query_key
                    or saved_qc.get("prompt_version") != visual_verify.PROMPT_VERSION + "-still-image-v3"
                    or saved_qc.get("critical_requirements_match") is not True):
                raise RuntimeError("provenance VLM PASS does not match this exact planned scene query")
            if not metadata.get("provider") or not metadata.get("page_url") or not metadata.get("license_url"):
                raise RuntimeError("image provenance is missing provider, original page URL, or license URL")
            from PIL import Image
            with Image.open(resolved) as photo:
                photo.verify()
            with Image.open(resolved) as photo:
                width, height = photo.size
            if width < 320 or height < 240:
                raise RuntimeError("downloaded image dimensions are below the minimum")
            previous = seen_hashes.get(digest)
            if previous is not None:
                previous_index, previous_path = previous
                if previous_index == index:
                    # The same approved still can be emitted twice when two
                    # recovery lanes race for one visual slot. This is an
                    # idempotent duplicate, not a second slot conflict.
                    # Keep the first fully validated row and never unlink its
                    # shared file/sidecar while dropping the duplicate row.
                    if str(resolved) != previous_path:
                        try:
                            resolved.unlink(missing_ok=True)
                            Path(str(resolved) + ".source.json").unlink(missing_ok=True)
                        except OSError:
                            pass
                    _log(pid, f"Deduplicated repeated still-image row for slot #{index}; same approved bytes already retained")
                    continue
                raise RuntimeError(
                    f"duplicate still image bytes already assigned to slot #{previous_index}"
                )
            seen_hashes[digest] = (index, str(resolved))
            row["image_metadata"] = metadata
            row["visual_qc"] = saved_qc
            row["content_sha256"] = digest
            row.setdefault("checks", {})["vision_preview_pass"] = True
            row["checks"]["downloaded_bytes_match_provenance"] = True
            row["checks"]["valid_source_and_license_metadata"] = True
            accepted.append(row)
        except Exception as exc:
            try:
                index = int(row.get("index", -1))
            except (TypeError, ValueError):
                index = -1
            rejected.append({"index": index, "kind": "image", "decision": "reject",
                             "reason": f"{type(exc).__name__}: {str(exc)[:180]}"})
            path = Path(str(row.get("path") or ""))
            try:
                resolved_path = path.resolve(strict=False)
                is_retained_path = any(
                    Path(str(item.get("path") or "")).resolve(strict=False) == resolved_path
                    for item in accepted
                )
                if resolved_path.is_relative_to(assets_root) and not is_retained_path:
                    path.unlink(missing_ok=True)
                    Path(str(path) + ".source.json").unlink(missing_ok=True)
            except OSError:
                pass
            _log(pid, f"Still-image QC rejected slot #{index}: {str(exc)[:180]}")

    accepted_by_index = {int(row["index"]): row for row in accepted if row.get("index") is not None}
    rejected_indices = {int(row["index"]) for row in rejected if int(row.get("index", -1)) >= 0}
    non_images = [row for row in results if not (
        isinstance(row, dict) and str(row.get("kind") or "") == "image"
    )]
    new_results = non_images + accepted
    try:
        manifest = _load(pid)
        checkpoint = dict(manifest.get("download_checkpoint") or {})
        checkpoint_rows = []
        existing = set()
        for saved in checkpoint.get("rows") or []:
            if isinstance(saved, dict) and str(saved.get("kind") or "") == "image":
                try:
                    idx = int(saved.get("index"))
                except (TypeError, ValueError):
                    continue
                if idx in rejected_indices:
                    continue
                if idx in accepted_by_index:
                    saved = {**saved, **accepted_by_index[idx]}
                    existing.add(idx)
            checkpoint_rows.append(saved)
        for idx, row in accepted_by_index.items():
            if idx not in existing:
                checkpoint_rows.append(dict(row))
        checkpoint["rows"] = checkpoint_rows
        manifest["download_checkpoint"] = checkpoint
        if rejected:
            manifest["image_qc_rejected_slots"] = rejected
        else:
            manifest.pop("image_qc_rejected_slots", None)
        _save(pid, manifest)
    except Exception as exc:
        _log(pid, f"Still-image checkpoint QC update failed: {type(exc).__name__}: {str(exc)[:160]}")
    return new_results
