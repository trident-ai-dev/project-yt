"""Visual timeline: word-authoritative deterministic timestamps (spec §22/§23).

The LLM decides WHICH clip maps to WHICH words and the transitions; this
module computes the exact timestamps from the word-level transcript.

v1.1 (math & physics upgrade):
  • event boundaries land mid-PAUSE when the narrator breathes (speech
    rhythm), tight cuts otherwise — boundaries stay contiguous by
    construction, so total video duration == narration duration forever
  • transitions chosen by SEMANTIC DISTANCE (Jaccard similarity of scene
    keywords) when the LLM plan gives no explicit choice
  • emphasis ("hold"/"quick") scales the Ken Burns camera amplitude
  • shot types rotate wide→medium→close per chunk
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


from .. import logs
from ..ids import event_id
from . import easing

logger = logs.get_logger("pipeline.timeline")

X_IN_LEAD = 0.15       # s of video lead-in before the first word
X_OUT_TAIL = 0.35      # s of video hold after the last word

TRANSITIONS = ("cut", "crossfade", "fade", "fade_black", "none")


def transition_duration(name: str, style: str = "cinematic") -> float:
    return easing.transition_duration_for(name, style)


def chunk_audio_bounds(chunk: dict, words: list[dict],
                       total_duration: float | None = None
                       ) -> tuple[float, float]:
    """Audio span this chunk must cover.

    Reject malformed chunk word ranges explicitly. An out-of-range model
    plan must never surface as an opaque IndexError from the transcript;
    callers can then report a deterministic timeline-validation failure.

    total_duration is the real length of the narration file. When this
    chunk holds the final word, the bound runs to the end of the audio
    instead of relying on the last word's timestamp -- whisper's word-level
    end times land early, and trusting one clipped ~0.64s of speech off a
    delivered video.
    """
    try:
        ws = int(chunk["word_start"])
        we = int(chunk["word_end"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("chunk has invalid word_start/word_end") from exc
    if not words or ws < 0 or we < ws or we >= len(words):
        raise ValueError(
            f"chunk word range [{ws},{we}] outside transcript with "
            f"{len(words)} words")
    chunk = dict(chunk)
    chunk["word_start"], chunk["word_end"] = ws, we
    start = max(0.0, float(words[chunk["word_start"]]["start"]) - X_IN_LEAD)
    end = float(words[chunk["word_end"]]["end"]) + X_OUT_TAIL
    if total_duration:
        try:
            total = float(total_duration)
        except (TypeError, ValueError):
            total = 0.0
        if total > 0 and int(chunk.get("word_end", -1)) >= len(words) - 1:
            end = max(end, total)
    return round(start, 3), round(end, 3)


def _kb_amplitude(emphasis: str) -> float:
    """Emphasis scales the camera move: held shots breathe (+30%),
    quick shots stay tight (−30%)."""
    if emphasis == "hold":
        return 1.3
    if emphasis == "quick":
        return 0.7
    return 1.0


def build_visual_events(chunk: dict, scenes: list[dict], words: list[dict],
                        timeline_plan: dict | None = None,
                        candidates: dict[str, dict] | None = None,
                        silences: list | None = None,
                        total_duration: float | None = None) -> list[dict]:
    """Compute exact visual events from word timestamps.

    `candidates` maps scene_id -> {candidate_id, file, source, duration}.
    `silences` — optional [(start, end)] from silencedetect: boundaries
    land at the MIDPOINT of a REAL silence between the words when one
    exists (breath physics); word-gap math is the fallback.
    """
    style = str(chunk.get("style") or "cinematic")
    plan_by_scene: dict[str, dict] = {}
    if timeline_plan:
        for ev in timeline_plan.get("events", []):
            plan_by_scene[str(ev.get("scene_id"))] = ev

    audio_start, audio_end = chunk_audio_bounds(
        chunk, words, total_duration=total_duration)
    scenes = sorted(scenes, key=lambda s: s["word_start"])
    n = len(scenes)

    # -------- pause-aware contiguous boundaries ----------------------
    boundaries = [audio_start]
    for i in range(1, n):
        prev_word_end = float(words[scenes[i - 1]["word_end"]]["end"])
        next_word_start = float(words[scenes[i]["word_start"]]["start"])
        b = _silence_boundary(prev_word_end, next_word_start,
                              silences or [], boundaries[-1], audio_end)
        if b is None:
            b = easing.boundary_safe(prev_word_end, next_word_start,
                                     boundaries[-1], audio_end)
        boundaries.append(max(b, boundaries[-1] + 0.02))
    boundaries.append(audio_end)

    # -------- transitions: LLM plan > explicit > semantic distance ----
    chapter_start = chunk.get("index", 0) == 0 and chunk.get("chapter_index") in (1, None)
    transitions: list[str] = []
    for i, sc in enumerate(scenes):
        plan = plan_by_scene.get(str(sc.get("id")), {})
        planned = plan.get("transition")
        scene_explicit = sc.get("transition_in")
        if planned in TRANSITIONS:
            transitions.append(planned)
        elif scene_explicit and scene_explicit != "cut" and scene_explicit in TRANSITIONS:
            transitions.append(scene_explicit)
        else:
            prev = scenes[i - 1] if i > 0 else None
            transitions.append(easing.transition_for(
                prev, sc, style, is_chapter_start=(i == 0 and chapter_start)))
        if transitions[-1] not in TRANSITIONS:
            transitions[-1] = "cut"

    events: list[dict] = []
    for i, sc in enumerate(scenes):
        plan = plan_by_scene.get(str(sc.get("id")), {})
        cand = (candidates or {}).get(str(sc.get("id")), {})
        ws, we = sc["word_start"], sc["word_end"]
        start, end = boundaries[i], boundaries[i + 1]
        emphasis = plan.get("emphasis") or sc.get("emphasis") or "standard"
        x_prev = easing.transition_duration_for(transitions[i - 1], style) / 2 if i > 0 else 0.0
        x_next = easing.transition_duration_for(transitions[i], style) / 2 if i < n - 1 else 0.0
        seg_start = round(start - x_prev, 3)
        seg_end = round(end + x_next, 3)
        seg_dur = max(0.5, round(seg_end - seg_start, 3))
        measured = float(cand.get("duration") or 0)
        if measured > 0:
            clip_dur = measured
        else:
            # Unmeasurable length: plan for EXACTLY the segment, never more.
            # `... or seg_dur + 2` here assumed 35.95 s of footage existed for
            # a clip that had none, and shipped a 16.5 s video against 51.6 s
            # of narration. Assuming short is safe - the renderer pads with
            # tpad - while assuming long silently truncates the narration.
            clip_dur = seg_dur
            logger.warning("clip %s has no measurable duration; planning "
                           "for the segment only (%.2fs)", cand.get("clip_id")
                           or cand.get("candidate_id") or "?", seg_dur)
        planned_source_start = plan.get("source_start")
        src_start = float(planned_source_start) if planned_source_start is not None else 0.0
        if planned_source_start is None and clip_dur > seg_dur + 0.5:
            # the LLM rarely picks source_start (0.0 default = every event
            # shows the SAME opening seconds; reused clips were pixel-
            # identical → the "4 clips on repeat" look). Deterministic
            # varied offset: same inputs → same video, but every event
            # lands on a different segment of its clip.
            usable = clip_dur - seg_dur - 0.1
            seed = (int(chunk.get("index", 0)) * 13 + i * 37) % 97
            src_start = round(usable * seed / 97.0, 3)
        src_start = min(max(0.0, src_start), max(0.0, clip_dur - seg_dur - 0.05))
        src_end = min(clip_dur, src_start + seg_dur)
        kb = easing.ken_burns(i, max(seg_dur, 1.0), style,
                              seed=int(chunk.get("index", 0)))
        amp = _kb_amplitude(emphasis)
        # shot-scale physics: on WIDE shots the frame has more area to
        # travel (larger motion reads calmer); on CLOSE shots the same
        # travel feels dizzy — scale amplitude by shot type
        shot = str(sc.get("shot_type") or "medium").lower()
        amp *= {"wide": 1.15, "medium": 1.0, "close": 0.85}.get(shot, 1.0)
        kb["amp"] = round(kb["amp"] * amp, 4)
        events.append({
            "id": event_id(chunk["id"], i),
            "chunk_id": chunk["id"],
            "scene_id": sc.get("id"),
            "index": i,
            "clip_id": cand.get("candidate_id") or "",
            "clip_file": cand.get("file") or "",
            "clip_source": cand.get("source") or "",
            "source_fps": float(cand.get("fps")) if cand.get("fps") else None,
            "word_start": ws,
            "word_end": we,
            "timeline_start": round(start, 3),
            "timeline_end": round(end, 3),
            "seg_start": seg_start,
            "seg_end": seg_end,
            "seg_duration": seg_dur,
            "source_start": round(src_start, 3),
            "source_end": round(src_end, 3),
            "transition": transitions[i],
            "emphasis": emphasis,
            "shot_type": easing.shot_type(i, seed=int(chunk.get("index", 0))),
            "_kb": kb,
        })
    return events


def _silence_boundary(prev_word_end: float, next_word_start: float,
                      silences: list, lo: float, hi: float) -> float | None:
    """True-silence cut point: the midpoint of the first detected silence
    interval (>= 0.25s) inside the word gap. None = no usable silence —
    the caller falls back to the word-gap math. Deterministic: same
    audio + same transcript → same boundary forever."""
    gap_lo = prev_word_end - 0.03
    gap_hi = next_word_start + 0.03
    for (s, e) in silences:
        if s >= gap_lo and e <= gap_hi and (e - s) >= 0.25:
            mid = round((s + e) / 2.0, 3)
            if lo < mid < hi:
                return mid
        if s > gap_hi:
            break   # silences are sorted
    return None


def validate_timeline(chunk: dict, events: list[dict], words: list[dict]) -> list[str]:
    """Deterministic validation (spec §22): coverage, ranges, no gaps."""
    errors: list[str] = []
    if not events:
        return ["no events"]
    total = chunk["word_end"] - chunk["word_start"] + 1
    covered = [False] * max(1, total)
    for ev in events:
        ws, we = ev["word_start"], ev["word_end"]
        if we < ws:
            errors.append(f"{ev['id']}: word_end < word_start")
            continue
        if ws < chunk["word_start"] or we > chunk["word_end"]:
            errors.append(f"{ev['id']}: word range [{ws},{we}] outside chunk")
        lo = max(0, ws - chunk["word_start"])
        hi = min(total - 1, we - chunk["word_start"])
        for i in range(lo, hi + 1):
            covered[i] = True
        if ev["timeline_end"] <= ev["timeline_start"]:
            errors.append(f"{ev['id']}: non-positive duration")
        if ev["source_end"] <= ev["source_start"]:
            errors.append(f"{ev['id']}: invalid source range")
        if not ev.get("clip_file"):
            errors.append(f"{ev['id']}: missing asset")
    # contiguous base spans (transitions may overlap the seg spans)
    for i in range(1, len(events)):
        if events[i]["timeline_start"] < events[i - 1]["timeline_end"] - 0.05:
            errors.append(f"{events[i]['id']}: overlaps previous event")
    if not all(covered):
        missing = [i for i, c in enumerate(covered) if not c]
        errors.append(f"words uncovered by events: {missing[:8]}")
    return errors


def words_text(words: list[dict], lo: int, hi: int, limit: int = 80) -> str:
    text = " ".join(str(w.get("word", "")) for w in words[lo:hi + 1])
    if len(text) > limit * 12:
        text = text[: limit * 12] + "…"
    return text
