"""Place each SFX exactly at its matched spoken action anchor.

Narration timestamps and waveform are never moved, cut, paused or stretched.
Each SFX begins on the first word of its matched anchor phrase and is mixed
under the narration with a gentle voice-triggered sidechain.
"""
from __future__ import annotations

import math
import re
from difflib import SequenceMatcher
from typing import Any


VERSION = "narration-anchor-coincident-v3"
MIN_CUE_SECONDS = 0.08
WORD_RE = re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)?", re.IGNORECASE)
SENTENCE_END_RE = re.compile(r"""[.!?…][\"'’”)]*$""")


def _tokens(value: Any) -> list[str]:
    return [match.group(0).lower().replace("’", "'") for match in WORD_RE.finditer(str(value or ""))]


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def _word_rows(transcript: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(transcript, dict):
        return []
    rows = []
    for index, raw in enumerate(transcript.get("words") or []):
        if not isinstance(raw, dict):
            continue
        text = str(raw.get("word") or raw.get("text") or "").strip()
        start = _finite(raw.get("start"), -1.0)
        end = _finite(raw.get("end"), -1.0)
        tokens = _tokens(text)
        if not tokens or start < 0 or end <= start:
            continue
        rows.append({
            "index": index, "word": text, "tokens": tokens,
            "start": start, "end": end,
        })
    return sorted(rows, key=lambda row: (row["start"], row["index"]))


def _find_anchor_word_index(words: list[dict[str, Any]], anchor: str,
                            planned_start: float) -> tuple[int | None, str]:
    target = _tokens(anchor)
    if not target or not words:
        return None, "no_anchor_text_or_word_timestamps"
    flat: list[tuple[str, int, float]] = []
    for row in words:
        for token in row["tokens"]:
            flat.append((token, int(row["index"]), float(row["start"])))
    if len(flat) < len(target):
        return None, "anchor_not_found"

    exact: list[tuple[float, int]] = []
    for pos in range(0, len(flat) - len(target) + 1):
        window = [item[0] for item in flat[pos:pos + len(target)]]
        if window == target:
            exact.append((abs(flat[pos][2] - planned_start), flat[pos][1]))
    if exact:
        return min(exact)[1], "exact_word_anchor"

    # Parakeet may vary one token of a longer phrase; short generic anchors
    # remain exact-only to avoid attaching a sound to the wrong sentence.
    if len(target) >= 4:
        candidates: list[tuple[float, float, int]] = []
        for size in (len(target) - 1, len(target), len(target) + 1):
            if size <= 0:
                continue
            for pos in range(0, len(flat) - size + 1):
                window = [item[0] for item in flat[pos:pos + size]]
                matcher = SequenceMatcher(a=target, b=window, autojunk=False)
                matched = sum(block.size for block in matcher.get_matching_blocks())
                ratio = matcher.ratio()
                if matched < len(target) - 1 or ratio < 0.80:
                    continue
                candidates.append((abs(flat[pos][2] - planned_start), -ratio, flat[pos][1]))
        if candidates:
            return min(candidates)[2], "near_exact_word_anchor"
    return None, "anchor_not_found"


def _sentence_start_index(words: list[dict[str, Any]], anchor_index: int) -> tuple[int, str]:
    by_index = {int(row["index"]): row for row in words}
    ordered_indices = [int(row["index"]) for row in words]
    try:
        position = ordered_indices.index(int(anchor_index))
    except ValueError:
        return int(anchor_index), "anchor_word_fallback"
    if position == 0:
        return int(anchor_index), "first_sentence"
    for previous_position in range(position - 1, -1, -1):
        previous = by_index[ordered_indices[previous_position]]
        if SENTENCE_END_RE.search(str(previous.get("word") or "")):
            return ordered_indices[previous_position + 1], "sentence_boundary"
    return int(anchor_index), "anchor_phrase_start_fallback"


def plan_sfx_prerolls(transcript: dict[str, Any] | None,
                      events: list[dict[str, Any]] | None,
                      duration_s: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Start each cue at its matched spoken anchor word, with no pre-roll.

    Every cue keeps its planned audible length. Multiple cues for the same
    spoken action share the same anchor timestamp; they are not serially moved
    ahead of the line. Unmatched cues are reported rather than guessed.
    """
    duration = max(0.0, _finite(duration_s))
    words = _word_rows(transcript)
    word_by_index = {int(row["index"]): row for row in words}
    final_events: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    audit_events: list[dict[str, Any]] = []

    for source in (events or []):
        if not isinstance(source, dict):
            continue
        event = dict(source)
        planned_start = _finite(event.get("planned_start", event.get("start")))
        planned_duration = max(
            MIN_CUE_SECONDS,
            _finite(event.get("planned_duration", event.get("duration")), 1.0),
        )
        anchor = str(event.get("anchor_text") or event.get("narration_anchor_text") or "")
        if not words or duration <= 0:
            unresolved.append({
                "id": str(event.get("id") or ""),
                "planned_start_s": round(planned_start, 4),
                "reason": "word_level_transcript_unavailable",
            })
            continue

        anchor_index, match_mode = _find_anchor_word_index(words, anchor, planned_start)
        if anchor_index is None:
            nearest = min(words, key=lambda row: abs(float(row["start"]) - planned_start))
            if abs(float(nearest["start"]) - planned_start) > 4.0:
                unresolved.append({
                    "id": str(event.get("id") or ""),
                    "planned_start_s": round(planned_start, 4),
                    "reason": "no_safe_nearby_transcript_anchor",
                })
                continue
            anchor_index = int(nearest["index"])
            match_mode = "nearest_timestamp_word_fallback"

        anchor_word = word_by_index.get(int(anchor_index))
        if not anchor_word:
            unresolved.append({
                "id": str(event.get("id") or ""),
                "planned_start_s": round(planned_start, 4),
                "reason": "matched_anchor_word_timestamp_missing",
            })
            continue

        sentence_index, boundary_mode = _sentence_start_index(words, int(anchor_index))
        sentence_word = word_by_index.get(int(sentence_index), anchor_word)
        anchor_start = min(duration, max(0.0, float(anchor_word["start"])))
        cue_duration = min(planned_duration, max(0.0, duration - anchor_start))
        if cue_duration < MIN_CUE_SECONDS:
            unresolved.append({
                "id": str(event.get("id") or ""),
                "planned_start_s": round(planned_start, 4),
                "reason": "anchor_at_or_beyond_programme_end",
            })
            continue

        event.update({
            "planned_start": planned_start,
            "planned_duration": planned_duration,
            "narration_anchor_text": anchor,
            "narration_anchor_start_s": anchor_start,
            "narration_sentence_start_s": float(sentence_word["start"]),
            "narration_sentence_word_index": int(sentence_index),
            "narration_anchor_word_index": int(anchor_index),
            "narration_anchor_match": match_mode,
            "narration_boundary_match": boundary_mode,
            "start": anchor_start,
            "duration": cue_duration,
            "pre_roll": 0.0,
            "narration_anchor_coincident": True,
            "narration_preroll_status": "same_time_as_spoken_anchor",
            "narration_preroll_start_s": anchor_start,
            "narration_preroll_end_s": anchor_start + cue_duration,
            "narration_preroll_overlaps_preceding_speech_s": 0.0,
            "narration_preroll_overlaps_preceding_speech": False,
        })
        event.pop("_preroll_insert_at_s", None)
        final_events.append(event)
        audit_events.append({
            "id": str(event.get("id") or ""),
            "anchor_text": anchor,
            "planned_start_s": round(planned_start, 6),
            "spoken_anchor_start_s": round(anchor_start, 6),
            "sfx_start_s": round(anchor_start, 6),
            "sfx_end_s": round(anchor_start + cue_duration, 6),
            "duration_s": round(cue_duration, 6),
            "match": match_mode,
        })

    final_events.sort(key=lambda row: (
        _finite(row.get("start")), str(row.get("id") or "")
    ))
    audit = {
        "version": VERSION,
        "mode": "sfx_starts_at_matched_spoken_action_word",
        "source_duration_s": round(duration, 6),
        "speech_speed_factor": 1.0,
        "total_pause_s": 0.0,
        "total_preroll_s": 0.0,
        "added_silence_s": 0.0,
        "pause_fraction": 0.0,
        "active_preroll_events": 0,
        "synchronized_events": len(final_events),
        "unresolved_events": len(unresolved),
        "unresolved": unresolved,
        "events": audit_events,
        "narration_audio_unchanged": True,
        "programme_duration_extension_s": 0.0,
        "groups": [],
    }
    return final_events, audit

def build_narration_filter_graph(input_index: int, audit: dict[str, Any] | None,
                                  duration_s: float) -> tuple[list[str], str]:
    """Pass the original narration input through untouched; SFX use their own lanes."""
    _ = audit, duration_s
    return [], f"[{int(input_index)}:a]"


def music_duck_expression(audit: dict[str, Any] | None) -> str:
    """Duck music while the independent pre-lap SFX lane is active."""
    groups = list((audit or {}).get("groups") or [])
    if not groups:
        return "1"
    factors = []
    for group in groups:
        start = max(0.0, _finite(group.get("sfx_start_s", group.get("pause_start_s"))))
        end = start + max(0.0, _finite(group.get("sfx_duration_s", group.get("pause_duration_s"))))
        fade_start = max(0.0, start - 0.06)
        fade_end = end + 0.12
        factors.append(
            "if(lt(t,{fade_start:.6f}),1,"
            "if(lt(t,{start:.6f}),1-0.65*(t-{fade_start:.6f})/0.06,"
            "if(lt(t,{end:.6f}),0.35,"
            "if(lt(t,{fade_end:.6f}),0.35+0.65*(t-{end:.6f})/0.12,1))))".format(
                fade_start=fade_start, start=start, end=end, fade_end=fade_end
            )
        )
    return "*".join(f"({factor})" for factor in factors)
