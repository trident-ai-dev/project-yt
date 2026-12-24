"""Deterministic audio-quality policy for Project YT v2.

This module is deliberately independent of the renderer. It validates and
normalizes an LLM-authored blueprint before expensive real-media acquisition,
and exposes source-compatibility checks to the retriever.
"""
from __future__ import annotations

import math
import re
from difflib import SequenceMatcher
from collections import Counter
from typing import Any

STYLE_POLICIES = {
    # Only temporal spacing and music-section length remain style-dependent.
    # No SFX-per-minute, minimum-count, or per-scene count policy is defined.
    "horror":       {"gap_s": 0.65, "music_span_s": 360.0},
    "cinematic":    {"gap_s": 0.30, "music_span_s": 45.0},
    "documentary":  {"gap_s": 0.80, "music_span_s": 120.0},
    "tech":         {"gap_s": 0.55, "music_span_s": 90.0},
    "nature":       {"gap_s": 0.80, "music_span_s": 120.0},
    "vlog":         {"gap_s": 0.45, "music_span_s": 90.0},
    "motivation":   {"gap_s": 0.80, "music_span_s": 120.0},
    "default":      {"gap_s": 0.55, "music_span_s": 90.0},
}

_WORD_RE = re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)?", re.I)
_VOCAL_CUE = re.compile(
    r"\b(male voice|female voice|child voice|man speaking|woman speaking|"
    r"whisper(?:ing)?|spoken dialogue|dialogue|voice recording|"
    r"ghost voice|voice saying|muffled voice|vocal line|"
    r"someone says|person saying|human speech)\b", re.I
)
_BED_TERMS = (
    "ambient", "ambience", "drone", "underscore", "soundscape",
    "atmosphere", "atmospheric", "background score", "sustained",
    "minimal score", "low tension", "dark tonal bed",
)
_STING_TERMS = ("sting", "impact", "hit", "riser", "transition", "stinger", "drop", "jump scare")


def style_policy(style: str) -> dict[str, float]:
    s = str(style or "").strip().lower()
    for name in STYLE_POLICIES:
        if name != "default" and (s == name or name in s):
            return dict(STYLE_POLICIES[name])
    if any(x in s for x in ("scary", "spooky", "creepy", "thriller", "paranormal")):
        return dict(STYLE_POLICIES["horror"])
    return dict(STYLE_POLICIES["default"])


def _tokens(text: Any) -> list[str]:
    return [m.group(0).lower().replace("’", "'") for m in _WORD_RE.finditer(str(text or ""))]


_NEGATED_ACTION_WORDS = {
    "never", "not", "dont", "don't", "didnt", "didn't", "cannot", "can't", "cant",
    "couldnt", "couldn't", "wouldnt", "wouldn't", "shouldnt", "shouldn't",
    "wont", "won't", "without", "neither", "nor", "no",
}
_HYPOTHETICAL_ACTION_WORDS = {
    "if", "unless", "could", "would", "might", "may", "should", "maybe",
    "perhaps", "suppose", "supposed", "imagine", "imagined", "pretend", "wish",
}
_PERCEPTION_WORDS = {
    "hear", "hears", "heard", "hearing", "listen", "listened", "listening",
    "sound", "sounds", "sounded", "echo", "echoed", "echoing", "rang", "ringing",
    "reported", "noticed", "came", "comes", "followed",
}
_FOOTSTEP_ROUTE_WORDS = {
    "foot", "feet", "step", "steps", "footstep", "footsteps", "stair", "stairs",
    "staircase", "hall", "hallway", "corridor", "road", "street", "path", "trail",
    "ground", "floor", "yard", "driveway", "mile", "miles", "home", "outside",
    "upstairs", "downstairs", "toward", "towards", "away", "across", "through",
    "up", "down", "into", "out", "past", "approached", "approaching",
}


def _trigger_context_safe(words: list[str], trigger_index: int, category: str) -> bool:
    """Reject negated, hypothetical, figurative and context-free inferred actions."""
    left = words[max(0, trigger_index - 6):trigger_index]
    near = words[max(0, trigger_index - 4):min(len(words), trigger_index + 5)]
    if any(token in _NEGATED_ACTION_WORDS for token in left[-5:]):
        return False
    # Conditionals are not events, even when their clauses contain the word "hear".
    if any(token in {"if", "unless", "maybe", "perhaps", "suppose", "supposed",
                     "imagine", "imagined", "pretend", "wish"} for token in left[-5:]):
        return False
    if (any(token in _HYPOTHETICAL_ACTION_WORDS for token in left[-4:])
            and not any(token in _PERCEPTION_WORDS for token in near)):
        return False
    token = words[trigger_index] if 0 <= trigger_index < len(words) else ""
    if category == "footsteps" and token in {"ran", "running"}:
        # "A line ran across his forehead" is not evidence of audible running.
        # Require a route/foot/step object in the same short phrase.
        if not any(item in near for item in _FOOTSTEP_ROUTE_WORDS):
            return False
    if category == "footsteps" and token in {"walked", "walking"}:
        if any(item in left[-4:] for item in {"not", "never", "dont", "don't", "didnt", "didn't"}):
            return False
    return True


def fallback_sfx_cue_is_supported(anchor: str, query: str = "") -> bool:
    """Safely recheck saved inferred cues before a download-only refresh or retry."""
    words = _tokens(anchor)
    q = str(query or "").lower()
    if not words:
        return False
    if re.search(r"\b(footsteps?|footfalls?|walking|running steps|real footsteps)\b", q):
        category = "footsteps"
        triggers = {"footsteps", "footstep", "footfalls", "walking", "walked",
                    "ran", "running", "approached", "approaching"}
    elif re.search(r"\b(knock|knocking|tapping|tapped|raps?)\b", q):
        category = "knock"
        triggers = {"knock", "knocks", "knocked", "knocking", "tap", "taps",
                    "tapped", "tapping", "rap", "rapped", "rapping"}
    elif re.search(r"\b(creak|creaking|hinge|opened|opening|closed|closing)\b", q):
        category = "creak"
        triggers = {"crack", "cracked", "cracking", "creak", "creaked", "creaking",
                    "opened", "opening", "closed", "closing", "hinge", "handle",
                    "latch", "pressing", "outward", "bark", "trunk"}
    elif re.search(r"\b(thunder|lightning)\b", q):
        category = "impact"
        triggers = {"thunder", "thundered", "lightning"}
    elif re.search(r"\b(rain|rainfall|wind|gust)\b", q):
        category = "ambience"
        triggers = {"rain", "rainfall", "raining", "wind", "gust", "gusting"}
    else:
        return True
    return any(token in triggers and _trigger_context_safe(words, i, category)
               for i, token in enumerate(words))


def _transcript_segments(transcript: dict | None) -> list[dict]:
    if not isinstance(transcript, dict):
        return []
    rows = transcript.get("segments") or transcript.get("transcription") or []
    out = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            a, b = float(row.get("start", 0)), float(row.get("end", 0))
        except (TypeError, ValueError):
            continue
        text = str(row.get("text") or "").strip()
        if text and math.isfinite(a) and math.isfinite(b) and b > a:
            out.append({"start": a, "end": b, "text": text})
    return sorted(out, key=lambda x: x["start"])


def _anchor_time(anchor: str, segments: list[dict], scene_start: float, scene_end: float,
                preferred_time: float | None = None) -> float | None:
    """Map transcript anchors across ASR and visual cuts without guessing far away."""
    target = _tokens(anchor)
    if not target:
        return None
    timed_words: list[tuple[str, float, float]] = []
    for seg in segments:
        a, b = float(seg["start"]), float(seg["end"])
        if b <= scene_start - 2.0 or a >= scene_end + 2.0 or b <= a:
            continue
        words = _tokens(seg["text"])
        if not words:
            continue
        span = b - a
        for i, word in enumerate(words):
            wa = a + span * i / len(words)
            wb = a + span * (i + 1) / len(words)
            timed_words.append((word, wa, wb))
    timed_words.sort(key=lambda row: row[1])
    if len(timed_words) < len(target):
        return None
    # Exact sequence is always preferred. A one-word ASR/LLM variation may be
    # accepted only for anchors of at least four words, with at least n-1 words
    # matching in order; short generic anchors stay exact-only.
    sizes = {len(target)}
    if len(target) >= 4:
        sizes.update({len(target) - 1, len(target) + 1})
    candidates = []
    for i in range(len(timed_words)):
        for size in sizes:
            if size <= 0 or i + size > len(timed_words):
                continue
            window = [row[0] for row in timed_words[i:i + size]]
            window_rows = timed_words[i:i + size]
            if any(window_rows[j][1] - window_rows[j - 1][2] > 1.5 for j in range(1, size)):
                continue
            exact = window == target
            matcher = SequenceMatcher(a=target, b=window, autojunk=False)
            matched = sum(block.size for block in matcher.get_matching_blocks())
            ratio = matcher.ratio()
            if not exact and (len(target) < 4 or matched < len(target) - 1 or ratio < 0.72):
                continue
            midpoint = (window_rows[0][1] + window_rows[-1][2]) / 2
            if midpoint < scene_start - 1.25 or midpoint > scene_end + 1.25:
                continue
            distance = abs(midpoint - float(preferred_time)) if preferred_time is not None else 0.0
            candidates.append((int(exact), matched, ratio, -distance, midpoint))
    if candidates:
        # Prefer exact hits, then maximal ordered agreement, then the closest hit
        # to the plan's original scene-relative timestamp.
        midpoint = max(candidates)[-1]
        return max(scene_start + 0.03, min(scene_end - 0.03, midpoint))

    # Constrained local fallback for a semantically matching phrase when the
    # planner and ASR use different verbs (e.g. "creaking outward" vs
    # "pressing outward"). Require multiple informative anchor words in one
    # timed segment and keep the match close to the authored cue timestamp.
    stop = {"a", "an", "the", "and", "or", "to", "of", "in", "on", "at", "it", "is", "was", "were", "with", "from", "that", "this", "my", "our", "your", "his", "her", "their", "i", "me"}
    informative = {word for word in target if word not in stop and len(word) >= 3}
    if len(informative) < 3:
        return None
    best = None
    for seg in segments:
        a, b = float(seg["start"]), float(seg["end"])
        if b <= scene_start - 1.25 or a >= scene_end + 1.25 or b <= a:
            continue
        if preferred_time is not None and min(abs(a - preferred_time), abs(b - preferred_time)) > 3.0:
            continue
        words = _tokens(seg["text"])
        if not words:
            continue
        shared = informative.intersection(words)
        needed = max(2, math.ceil(len(informative) * 0.4))
        if len(shared) < needed:
            continue
        if preferred_time is not None:
            dist = abs((a + b) / 2 - preferred_time)
        else:
            dist = 0.0
        # Prefer several matching content words, then the closest local segment.
        score = (len(shared), -dist, (a + b) / 2)
        if best is None or score > best[0]:
            matched_times = []
            span = b - a
            for i, word in enumerate(words):
                if word in shared:
                    matched_times.append(a + span * (i + 0.5) / len(words))
            if matched_times:
                mid = sum(matched_times) / len(matched_times)
                best = (score, mid)
    if best is None:
        return None
    midpoint = best[1]
    return max(scene_start + 0.03, min(scene_end - 0.03, midpoint))


def _cue_category(query: str) -> str:
    q = str(query or "").lower()
    if re.search(r"\b(knock|knocking|knocks|tap|tapping|rapped|raps)\b", q):
        return "knock"
    if re.search(r"\b(door|gate|hatch)\b", q):
        return "door"
    if re.search(r"\b(creak|creaking|groan|squeak)\b", q):
        return "creak"
    if re.search(r"\b(engine|motor|driving|revving|accelerating)\b", q):
        return "engine"
    if re.search(r"\b(footsteps|footstep|footfall|walking|running steps)\b", q):
        return "footsteps"
    if re.search(r"\b(gasp|gasping|sharp inhale)\b", q):
        return "gasp"
    if re.search(r"\b(breath|breathing|exhale|sigh)\b", q):
        return "breath"
    if re.search(r"\b(rain|wind|forest ambience|night insects|crickets)\b", q):
        return "ambience"
    if re.search(r"\b(impact|hit|slam|crash|thud|bang|explosion)\b", q):
        return "impact"
    if re.search(r"\b(phone|ringing|ring tone)\b", q):
        return "phone"
    return "other"


def sfx_candidate_mismatch(query: str, candidate: dict | str) -> str:
    """Return an explicit incompatibility reason; empty means no hard contradiction found."""
    q = str(query or "").lower()
    if isinstance(candidate, dict):
        parts = []
        # Do not trust keywords as source evidence: retrieval may inject query
        # terms here. A query asking for a tree knock must not validate itself by
        # appearing in the candidate's own metadata.
        for key in ("title", "description", "tags", "genre", "categories"):
            val = candidate.get(key)
            parts.extend(map(str, val if isinstance(val, (list, tuple, set)) else [val]))
        nested = candidate.get("pick") if isinstance(candidate.get("pick"), dict) else {}
        for key in ("title", "description", "tags", "genre", "categories"):
            val = nested.get(key)
            parts.extend(map(str, val if isinstance(val, (list, tuple, set)) else [val]))
        text = " ".join(parts).lower()
    else:
        text = str(candidate or "").lower()
    if not q or not text:
        return ""
    if re.search(r"\b(8d|binaural|meme|troll|prank|jump[- ]?scare meme)\b", text) and not re.search(
        r"\b(8d|binaural|meme|troll|prank)\b", q
    ):
        return "stylized_or_meme_effect_not_requested"


    # Hard source/action constraints are evaluated against the ORIGINAL planned
    # cue, before any broad recovery-query synonym may be considered. Otherwise
    # a generic "knock on wood" search can be incorrectly reused for a specifically
    # requested tree-trunk knock, and a door recording can pass on the word wood.
    tree_requested = bool(re.search(r"\b(tree|trees|trunk|bark|branch|branches|limb|oak)\b", q))
    if tree_requested:
        tree_evidence = bool(re.search(r"\b(tree|trees|trunk|bark|branch|branches|limb|oak)\b", text))
        if not tree_evidence:
            return "tree_sound_requested_but_source_has_no_tree_metadata"
        if re.search(r"\b(knock|knocking|knocks|knocked|tap|tapping|tapped|rap|rapping)\b", q):
            if not re.search(r"\b(knock|knocking|knocks|knocked|tap|tapping|tapped|rap|rapping)\b", text):
                return "tree_knock_requested_but_source_has_no_knock_evidence"
        if re.search(r"\b(crack|cracked|cracking|splinter|splintering|split|splitting|pressing|outward)\b", q):
            if not re.search(r"\b(crack|cracked|cracking|splinter|splintering|split|splitting|creak|creaking|groan|groaning|strain|straining|bending|breaking)\b", text):
                return "tree_crack_requested_but_source_has_no_crack_or_creak_evidence"

    knock_requested = bool(re.search(r"\b(knock|knocking|knocks|knocked|tap|tapping|tapped|rap|rapped|rapping)\b", q))
    wall_requested = bool(re.search(r"\bwall(s)?\b", q) and knock_requested)
    if wall_requested:
        wall_evidence = bool(re.search(
            r"\b(wall|walls|drywall|plaster(?:board)?|gypsum board|wallboard|partition(?: wall)?|stud wall|panel|paneling|panelling|"
            r"behind[- ]?(?:the[- ]?)?wall|inside[- ]?(?:the[- ]?)?wall|through[- ]?(?:the[- ]?)?wall|wall cavity)\b",
            text))
        if not wall_evidence:
            return "wall_knock_requested_but_source_is_a_door_window_or_unlocated_knock"
        if not re.search(r"\b(knock|knocking|knocks|knocked|tap|tapping|tapped|rap|rapped)\b", text):
            return "wall_sound_requested_but_source_has_no_knock_action"

    wood_requested = bool(re.search(r"\b(wood|wooden|timber|hardwood|oak)\b", q))
    wood_evidence = bool(re.search(r"\b(wood|wooden|timber|hardwood|oak)\b", text))
    if wood_requested and not wood_evidence:
        # Missing material metadata is not itself proof of a mismatch. Explicit
        # contradictory material still fails closed, while an ordinary door-knock
        # result can be used when the catalog omits the door's construction.
        if re.search(r"\b(metal|steel|iron|aluminum|aluminium|glass|concrete|plastic|stone)\b", text):
            return "wooden_sound_requested_but_source_explicitly_uses_a_different_material"

    door_requested = bool(re.search(r"\b(door|doors|gate|hatch|hinge|latch|handle)\b", q))
    creak_requested = bool(re.search(r"\b(creak|creaking|creaked|hinge|squeak|squeaking|groan)\b", q))
    if door_requested and creak_requested:
        # Explicit chair/furniture/floor labels cannot pass because a title
        # appends the requested words "door opening" as unrelated keywords.
        if re.search(r"\b(chair|chairs|furniture|floorboard|floorboards|wooden floor|floor creak|table scrape|cabinet door)\b", text):
            return "door_hinge_creak_requested_but_source_explicitly_names_chair_furniture_or_floor"
        if not re.search(r"\b(door|doors|gate|hatch|hinge|latch|handle)\b", text):
            return "door_hinge_creak_requested_but_source_is_a_floor_or_unrelated_object"
        if not re.search(r"\b(creak|creaking|creaked|squeak|squeaking|groan|groaning|hinge)\b", text):
            return "door_hinge_creak_requested_but_source_has_no_creak_evidence"

    # A telephone bell is not a front-door chime. Generic shared terms such as
    # "bell" or "ringing" must not allow a rotary/landline phone recording to
    # satisfy a doorbell cue. Require positive door-entry evidence whenever the
    # candidate metadata explicitly identifies a telephone.
    doorbell_requested = bool(re.search(r"\b(doorbell|door\s+bell|door\s+chime|entrance\s+bell)\b", q))
    if doorbell_requested:
        telephone_source = bool(re.search(r"\b(phone|telephone|rotary|landline|handset|telephone bell)\b", text))
        doorbell_evidence = bool(re.search(r"\b(doorbell|door\s+bell|door\s+chime|entrance\s+bell|house\s+bell)\b", text))
        if telephone_source and not doorbell_evidence:
            return "doorbell_requested_but_source_is_telephone_ringing"

    if knock_requested:
        requested_extra = re.search(r"\b(footsteps?|footfalls?|running|walking|glass|window|bell|doorbell|metal scrape|scratching)\b", q)
        candidate_extra = re.search(r"\b(footsteps?|footfalls?|running footsteps|glass door|window knock|doorbell|bell ringing)\b", text)
        if candidate_extra and not requested_extra:
            return "combined_sfx_source_contains_an_unrequested_event"

    q_male = bool(re.search(r"\b(male|man|boy)\b", q))
    q_female = bool(re.search(r"\b(female|woman|girl)\b", q))
    t_male = bool(re.search(r"\b(male|man|boy)\b", text))
    t_female = bool(re.search(r"\b(female|woman|girl)\b", text))
    if q_male and t_female and not t_male:
        return "voice_gender_mismatch"
    if q_female and t_male and not t_female:
        return "voice_gender_mismatch"

    # Match action identity, not merely a shared object word.
    if re.search(r"\b(gasp|gasping|sharp inhale|startled inhale)\b", q):
        if not re.search(r"\b(gasp|gasping|sharp inhale|startled inhale)\b", text):
            return "gasp_requested_but_source_is_not_a_gasp"
    if re.search(r"\b(engine|motor|driving|revving|accelerating|idling)\b", q):
        if not re.search(r"\b(engine|motor|driving|drive away|revving|accelerating|idling|vehicle starts|car starts)\b", text):
            return "vehicle_motion_requested_but_source_is_not_engine_or_driving_audio"
    if re.search(r"\b(knock|knocking|knocks|tapping|wood tap|door tap)\b", q):
        if not re.search(r"\b(knock|knocking|knocks|tapping|tapped|raps?|woodpecker)\b", text):
            return "knock_requested_but_source_has_no_knock_evidence"
    if re.search(r"\b(creak|creaking|groan|squeak)\b", q):
        if not re.search(r"\b(creak|creaking|creaked|groan|groaning|squeak|squeaking)\b", text):
            return "creak_requested_but_source_has_no_creak_evidence"
    if re.search(r"\b(footsteps|footstep|footfall|walking steps)\b", q):
        if not re.search(r"\b(footsteps?|footfalls?|walking|running footsteps|steps on)\b", text):
            return "footsteps_requested_but_source_has_no_footstep_evidence"
    if re.search(r"\b(door knock|knock on (?:the )?door)\b", q):
        if not re.search(r"\b(door|gate|hatch)\b", text) or not re.search(r"\b(knock|knocking|tapping|rapped)\b", text):
            return "door_knock_requested_but_source_mismatch"
    if "woodpecker" in text and not re.search(r"\bwoodpecker\b", q):
        # Natural woodpecker calls are not a convincing replacement for a
        # person knocking on a tree, even if their metadata mentions "wood".
        return "woodpecker_recording_not_a_deliberate_wood_knock"
    return ""


def _bed_score(query: str) -> float:
    q = str(query or "").lower()
    score = sum(2.0 for term in _BED_TERMS if term in q)
    score -= sum(4.0 for term in _STING_TERMS if term in q)
    if re.search(r"\b(vocal|vocals|lyrics|singing|song|drums?|percussion)\b", q):
        score -= 6.0
    return score


def _is_horror_style(style: str) -> bool:
    low = str(style or "").strip().lower()
    return (
        low in {"horror", "scary", "spooky", "creepy", "thriller", "paranormal"}
        or "horror" in low
    )


def _long_form_music_cue_count(duration: float) -> int:
    """Use one distinct planned cue per roughly five minutes, bounded to 4–6."""
    try:
        value = float(duration)
    except (TypeError, ValueError):
        return 1
    if not math.isfinite(value) or value < 1200.0:
        return 1
    return max(4, min(6, int(value / 300.0 + 0.5)))


def _music_beat_transition_reason(value: Any) -> bool:
    """Accept a named major narrative-arc change, not an arbitrary visual cut."""
    low = re.sub(r"[^a-z0-9 ]+", " ", str(value or "").lower())
    low = re.sub(r"\s+", " ", low).strip()
    markers = (
        "major beat", "major story beat", "major reveal", "false release",
        "aftermath", "escalation", "turning point", "climax", "story arc",
        "narrative arc", "new phase",
    )
    actions = ("transition", "changes", "change", "shifts", "shift", "turns",
               "turn", "moves", "begins", "begins", "follows", "after")
    return bool(low and any(x in low for x in markers) and any(x in low for x in actions))


def _music_transition_boundaries_from_scenes(scenes: list[dict]) -> list[dict] | None:
    """Return story starts and major beat starts that may justify a music change."""
    if not scenes or not all(str(row.get("story_id") or "").strip() for row in scenes):
        return None
    major_beats = {"anomaly", "false_release", "escalation", "reveal", "aftermath"}
    out: list[dict] = []
    previous_story = None
    previous_beat = None
    for row in sorted(scenes, key=lambda item: float(item.get("start", 0))):
        story_id = str(row.get("story_id") or "").strip()
        beat = str(row.get("beat") or "neutral").strip().lower()
        start = round(float(row.get("start", 0)), 3)
        if story_id != previous_story:
            out.append({
                "story_id": story_id,
                "story_title": str(row.get("story_title") or ""),
                "start": start,
                "boundary_type": "story",
                "beat": beat,
            })
        elif beat != previous_beat and beat in major_beats:
            out.append({
                "story_id": story_id,
                "story_title": str(row.get("story_title") or ""),
                "start": start,
                "boundary_type": "beat",
                "beat": beat,
            })
        previous_story = story_id
        previous_beat = beat
    return out


def _story_transition_reason(value: Any) -> bool:
    """Only explicit story/chapter changes may introduce a new long-form bed."""
    low = re.sub(r"[^a-z0-9 ]+", " ", str(value or "").lower())
    low = re.sub(r"\s+", " ", low).strip()
    if not low:
        return False
    markers = (
        "new story", "next story", "story begins", "story start",
        "new narrator", "new submission", "viewer submitted story",
        "viewer submission", "chapter begins", "chapter break",
        "new chapter", "story transition", "next chapter",
    )
    if any(marker in low for marker in markers):
        return True
    # Accept natural variants such as "Story 2 begins" or "Chapter three starts"
    # without treating an ordinary visual-scene transition as a new score cue.
    has_story_unit = bool(re.search(r"\b(story|chapter|submission|narrator)\b", low))
    has_boundary_action = bool(re.search(
        r"\b(new|next|begin|begins|beginning|start|starts|starting|transition|break)\b",
        low,
    ))
    return has_story_unit and has_boundary_action


def _story_boundaries_from_scenes(scenes: list[dict]) -> list[dict] | None:
    """Return verified story starts; None means legacy scene plans have no story map."""
    if not scenes or not all(str(row.get("story_id") or "").strip() for row in scenes):
        return None
    out = []
    previous = None
    for row in sorted(scenes, key=lambda item: float(item.get("start", 0))):
        story_id = str(row.get("story_id") or "").strip()
        if story_id != previous:
            out.append({
                "story_id": story_id,
                "story_title": str(row.get("story_title") or ""),
                "start": round(float(row.get("start", 0)), 3),
            })
            previous = story_id
    return out


def _schedule_long_horror_music(valid: list[dict], duration: float,
                                report: dict[str, Any],
                                music_boundaries: list[dict] | None = None) -> list[dict]:
    """Keep a stable ambience bed per story; reject arbitrary periodic changes."""
    ordered = sorted(valid, key=lambda c: (float(c["start"]), float(c["end"])))
    first_rows = [c for c in ordered if float(c["start"]) <= 0.05]
    pool = first_rows or ordered
    first = max(
        pool,
        key=lambda c: (
            _bed_score(c.get("query")),
            float(c["end"]) - float(c["start"]),
            -float(c["start"]),
        ),
    )
    boundaries: list[tuple[float, dict]] = []
    dropped_non_story = 0
    last_start = 0.0
    # Keep changes well apart: four to six sections should feel like score arcs,
    # not a track change on every scene.
    min_story_gap_s = 180.0 if duration >= 1200.0 else 120.0
    for cue in ordered:
        start = float(cue["start"])
        if cue is first or start <= 0.05:
            continue
        reason = str(cue.get("transition_reason") or "")
        if not (_story_transition_reason(reason) or _music_beat_transition_reason(reason)):
            dropped_non_story += 1
            continue
        if music_boundaries is not None:
            requested_id = str(cue.get("story_id") or "").strip()
            candidates = [
                boundary for boundary in music_boundaries[1:]
                if (not requested_id or boundary["story_id"] == requested_id)
            ]
            if not candidates:
                dropped_non_story += 1
                continue
            boundary = min(candidates, key=lambda item: abs(float(item["start"]) - start))
            if abs(float(boundary["start"]) - start) > 8.0:
                dropped_non_story += 1
                continue
            boundary_type = str(boundary.get("boundary_type") or "story")
            if boundary_type == "story" and not _story_transition_reason(reason):
                dropped_non_story += 1
                continue
            if boundary_type == "beat" and not _music_beat_transition_reason(reason):
                dropped_non_story += 1
                continue
            if boundary_type not in {"story", "beat"}:
                dropped_non_story += 1
                continue
            start = float(boundary["start"])
            cue = {**cue, "story_id": boundary["story_id"]}
        if start - last_start < min_story_gap_s:
            dropped_non_story += 1
            continue
        if start >= duration - 0.5:
            dropped_non_story += 1
            continue
        if any(abs(start - old_start) < 2.0 for old_start, _ in boundaries):
            dropped_non_story += 1
            continue
        boundaries.append((start, cue))
        if duration >= 1200.0 and len(boundaries) >= _long_form_music_cue_count(duration) - 1:
            break
        last_start = start

    sections = [(0.0, first)] + boundaries
    out = []
    for i, (start, cue) in enumerate(sections):
        end = sections[i + 1][0] if i + 1 < len(sections) else duration
        if end <= start:
            continue
        out.append({
            **cue,
            "start": round(start, 3),
            "end": round(end, 3),
            "gain_db": max(-30.0, min(-18.0, float(cue.get("gain_db", -23.0)))),
        })
    if not out:
        out = [{
            **first, "start": 0.0, "end": round(duration, 3),
            "gain_db": max(-30.0, min(-18.0, float(first.get("gain_db", -23.0)))),
        }]
    report["music_policy"] = (
        "four-to-six distinct subdued horror beds for 20+ minute narration; "
        "transitions only at verified story starts or major narrated beat boundaries"
        if duration >= 1200.0 else
        "subdued horror bed changes only at verified story or major narrated beat boundaries"
    )
    report["music_expected_count"] = _long_form_music_cue_count(duration)
    report["music_input_count"] = len(valid)
    report["music_output_count"] = len(out)
    report["music_dropped_non_story_transitions"] = dropped_non_story
    report["music_removed_short_cues"] = max(0, len(valid) - len(out))
    return out


def _schedule_music(cues: list[dict], duration: float, style: str, report: dict,
                    music_boundaries: list[dict] | None = None) -> list[dict]:
    valid = []
    for cue in cues:
        if not isinstance(cue, dict) or not str(cue.get("query") or "").strip():
            continue
        try:
            start = float(cue.get("start", 0))
            end = float(cue.get("end", duration))
            gain = float(cue.get("gain_db", -23.0))
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (start, end, gain)) or end <= start:
            continue
        if gain < -80 or gain > 12:
            continue
        valid.append({**cue, "start": max(0.0, min(duration, start)),
                      "end": max(0.0, min(duration, end)), "gain_db": gain})
    valid = [c for c in valid if c["end"] > c["start"]]
    if not valid:
        valid = [{"start": 0.0, "end": duration,
                  "query": "dark ambient instrumental background score no vocals",
                  "gain_db": -23.0}]
        report["music_fallback_reason"] = "all provider music cues were invalid; using a real-source search query"
    valid.sort(key=lambda c: (c["start"], c["end"]))

    # A short narrated video gets one continuous bed. This prevents repeated
    # track changes at each visual scene and preserves a stable emotional floor.
    style_name = str(style or "").strip().lower()
    one_bed_only = duration <= 120.0
    if one_bed_only:
        chosen = max(valid, key=lambda c: (_bed_score(c.get("query")), c["end"] - c["start"], -c["start"]))
        out = [{**chosen, "start": 0.0, "end": round(duration, 3),
                "gain_db": max(-30.0, min(-18.0, float(chosen.get("gain_db", -23.0))))}]
        report["music_policy"] = "one cohesive full-duration bed; no short-form cue switching"
        report["music_input_count"] = len(valid)
        report["music_output_count"] = 1
        report["music_removed_short_cues"] = max(0, len(valid) - 1)
        return out

    if _is_horror_style(style):
        return _schedule_long_horror_music(valid, duration, report, music_boundaries)

    pol = style_policy(style)
    min_span = (
        duration / _long_form_music_cue_count(duration)
        if duration >= 1200.0 else float(pol["music_span_s"])
    )
    # Build fixed-duration sections instead of letting each short cue reset
    # the previous boundary. Choose the best bed-like query inside each section,
    # and make resulting intervals contiguous for crossfaded composition.
    out = []
    section_start = 0.0
    while section_start < duration - 0.001:
        section_end = min(duration, section_start + min_span)
        candidates = [
            c for c in valid
            if float(c["start"]) < section_end and float(c["end"]) > section_start
        ]
        if not candidates:
            candidates = valid
        chosen = max(candidates, key=lambda c: (
            _bed_score(c.get("query")),
            min(float(c["end"]), section_end) - max(float(c["start"]), section_start),
            -float(c["start"]),
        ))
        out.append({
            **chosen,
            "start": round(section_start, 3),
            "end": round(section_end, 3),
            "gain_db": max(-30.0, min(-18.0, float(chosen.get("gain_db", -23.0)))),
        })
        section_start = section_end
    report["music_policy"] = f"continuous music sections; minimum change spacing {min_span:.0f}s for style {style}"
    report["music_input_count"] = len(valid)
    report["music_output_count"] = len(out)
    report["music_removed_short_cues"] = max(0, len(valid) - len(out))
    return out


def _transcript_driven_sfx_candidates(segments: list[dict]) -> list[dict]:
    """Infer real sound-effect search cues from narrated physical actions.

    This adds retrieval queries only; it never creates audio. The download stage
    must still find and verify real compatible recordings for every cue.
    """
    out: list[dict] = []
    for seg in segments:
        text = str(seg.get("text") or "").strip()
        words = _tokens(text)
        if not words:
            continue
        try:
            a, b = float(seg.get("start", 0)), float(seg.get("end", 0))
        except (TypeError, ValueError):
            continue
        if b <= a or not all(math.isfinite(x) for x in (a, b)):
            continue
        word_set = set(words)
        # The trigger-level context gate below handles negation and hypotheticals.
        # Do not blacklist a whole segment merely because another clause says "without".
        query = ""
        triggers: set[str] = set()
        duration = 0.9
        gain = -10.0
        category = "other"
        # Prefer the most specific physical action in the phrase. Never turn
        # dialogue, whispers, voices, or quoted words into a duplicate voice SFX.
        if word_set & {"knock", "knocks", "knocked", "knocking", "tap", "taps", "tapped", "tapping", "rap", "rapped", "rapping"}:
            triggers = {"knock", "knocks", "knocked", "knocking", "tap", "taps", "tapped", "tapping", "rap", "rapped", "rapping"}
            if "wall" in word_set or "walls" in word_set:
                query = "knocking from inside a wall sound effect"
            elif word_set & {"tree", "trees", "oak", "trunk", "bark", "driveway"}:
                query = "deep wooden tree trunk knocking sound effect"
            elif word_set & {"door", "porch", "entrance", "house"}:
                query = "wooden front door knocking sound effect"
            else:
                query = "close wooden knocking and tapping sound effect"
            category = "knock"
            duration, gain = 0.85, -9.0
        elif (word_set & {"crack", "cracked", "cracking", "creak", "creaked", "creaking", "bark", "trunk"}
              and word_set & {"tree", "oak", "bark", "trunk", "hand", "print", "pressing", "outward"}):
            triggers = word_set & {"crack", "cracked", "cracking", "creak", "creaked", "creaking", "bark", "trunk", "pressing", "outward"}
            query = "tree bark cracking and wooden creaking sound effect"
            category = "creak"
            duration, gain = 1.2, -10.0
        elif word_set & {"footsteps", "footstep", "footfalls", "walking", "walked", "ran", "running", "approached", "approaching"}:
            triggers = word_set & {"footsteps", "footstep", "footfalls", "walking", "walked", "ran", "running", "approached", "approaching"}
            query = "real footsteps walking or running sound effect"
            category = "footsteps"
            duration, gain = 1.1, -10.0
        elif word_set & {"opened", "opening", "closed", "closing", "hinge", "handle", "latch", "creaked", "creaking"} and word_set & {"door", "doors", "gate", "latch", "handle", "hinge"}:
            triggers = word_set & {"opened", "opening", "closed", "closing", "hinge", "handle", "latch", "creaked", "creaking"}
            query = "wooden door hinge creak sound effect"
            category = "creak"
            duration, gain = 1.0, -10.0
        elif word_set & {"thunder", "thundered", "lightning"}:
            triggers = word_set & {"thunder", "thundered", "lightning"}
            query = "distant thunder rumble sound effect"
            category = "impact"
            duration, gain = 1.3, -11.0
        elif word_set & {"rain", "rainfall", "raining", "wind", "gust", "gusting"}:
            triggers = word_set & {"rain", "rainfall", "raining", "wind", "gust", "gusting"}
            query = "soft wind and rain atmospheric sound effect"
            category = "ambience"
            duration, gain = 1.5, -15.0
        else:
            continue
        # Select a short exact narration fragment and align it directly from the
        # real timestamped segment. We never invent a phrase or a project time.
        indexes = [i for i, token in enumerate(words) if token in triggers]
        indexes = [i for i in indexes if _trigger_context_safe(words, i, category)]
        if not indexes:
            continue
        wi = indexes[0]
        left, right = max(0, wi - 3), min(len(words), wi + 4)
        anchor = " ".join(words[left:right])
        t = a + (b - a) * (wi + 0.35) / len(words)
        t = max(a, min(b - 0.08, t - 0.10))
        out.append({
            "query": query, "anchor_text": anchor, "_absolute_time": round(t, 3),
            "duration": duration, "gain_db": gain, "_category": category,
            "_segment_text": text,
        })
    # Keep at most one automatically inferred cue per source phrase and avoid
    # duplicate generic variants of the same physical event.
    deduped: list[dict] = []
    for cue in sorted(out, key=lambda x: float(x["_absolute_time"])):
        if any(abs(float(cue["_absolute_time"]) - float(old["_absolute_time"])) < 1.1
               and cue["_category"] == old["_category"] for old in deduped):
            continue
        deduped.append(cue)
    return deduped


def apply_blueprint_audio_policy(plan: dict, duration: float, style: str,
                                 transcript: dict | None = None) -> dict:
    """Sanitize planned cues without imposing any total or per-scene SFX count limit."""
    result = dict(plan)
    scenes = [dict(s) for s in (plan.get("scenes") or []) if isinstance(s, dict)]
    if not scenes or not math.isfinite(float(duration)) or duration <= 0:
        result["audio_policy"] = {"version": 8, "status": "failed", "reason": "invalid scene timeline or duration"}
        return result
    pol = style_policy(style)
    segments = _transcript_segments(transcript)
    transcript_text = " ".join(s["text"] for s in segments)
    word_count = len(_tokens(transcript_text))
    has_narration = word_count >= 8
    report: dict[str, Any] = {
        "version": 8, "status": "passed",
        "style": str(style), "duration_s": round(duration, 3),
        "has_timed_narration": bool(has_narration), "transcript_words": word_count,
        "sfx_input_count": 0, "sfx_output_count": 0, "sfx_dropped": {},
        # Retained as null for compatibility with older report readers. Neither
        # a duration-based total cap nor a per-scene cue-count cap is enforced.
        "max_sfx_total": None, "min_sfx_target": None, "max_sfx_per_scene": None,
        "min_sfx_required": 0,
        "sfx_count_policy": "sparse LLM-selected salient events; no fixed count quota, cap or minimum",
        "min_sfx_spacing_s": float(pol["gap_s"]),
        "semantic_source_validation": "enabled in the real-source retriever",
    }
    dropped = Counter()
    ranked_by_scene: list[list[dict]] = []

    for si, scene in enumerate(scenes):
        try:
            ss, se = float(scene.get("start", 0)), float(scene.get("end", 0))
        except (TypeError, ValueError):
            ss, se = 0.0, 0.0
        span = se - ss
        candidates = []
        for idx, raw in enumerate(scene.get("sfx") or []):
            report["sfx_input_count"] += 1
            if not isinstance(raw, dict):
                dropped["invalid_event"] += 1
                continue
            query = " ".join(str(raw.get("query") or "").split())
            if not query:
                dropped["empty_query"] += 1
                continue
            if has_narration and _VOCAL_CUE.search(query):
                dropped["duplicated_or_competing_voice_sfx"] += 1
                continue
            try:
                offset = float(raw.get("offset", 0.0))
                cue_dur = float(raw.get("duration", 1.0))
                gain = float(raw.get("gain_db", -18.0))
            except (TypeError, ValueError):
                dropped["invalid_timing_or_gain"] += 1
                continue
            if not all(math.isfinite(v) for v in (offset, cue_dur, gain)) or span <= 0:
                dropped["non_finite_or_empty_timing"] += 1
                continue
            if gain < -50 or gain > -3:
                dropped["unsafe_sfx_gain"] += 1
                continue
            cue_dur = max(0.15, min(3.0, cue_dur, span))
            anchor = str(raw.get("anchor_text") or raw.get("anchor") or "").strip()
            if has_narration and not anchor:
                dropped["missing_narration_anchor"] += 1
                continue
            anchor_time = _anchor_time(anchor, segments, ss, se, preferred_time=ss + offset) if anchor and segments else None
            if anchor:
                if anchor_time is None:
                    # Transcript alignment is best-effort. Preserve the LLM's
                    # valid scene-relative timestamp when ASR wording differs.
                    # The strict scene/duration checks below still reject bad times.
                    dropped["anchor_phrase_not_found_offset_preserved"] += 1
                else:
                    offset = anchor_time - ss
            # Offsets are exclusively scene-relative. Never reinterpret an
            # overrun as an absolute timestamp or clamp many events together.
            absolute_start = ss + offset
            if (offset < -0.05 or offset > span + 0.05
                    or absolute_start + cue_dur > duration + 0.05):
                dropped["out_of_scene_offset"] += 1
                continue
            offset = max(0.0, min(span, offset))
            category = _cue_category(query)
            specificity = sum(1 for tok in _tokens(query) if tok not in {"sound", "effect", "effects", "audio", "real", "recording"})
            anchor_bonus = 5.0 if anchor else 0.0
            physical_bonus = 2.0 if category not in {"other", "ambience", "breath"} else 0.0
            candidates.append({
                **raw, "query": query, "offset": round(offset, 3),
                "duration": round(cue_dur, 3), "gain_db": gain,
                "anchor_text": anchor, "_category": category,
                "_priority": anchor_bonus + physical_bonus + min(2.0, specificity * 0.25),
                "_scene_index": si, "_input_index": idx,
            })
        # Dedupe same-sound hits that were placed essentially on top of each other.
        candidates.sort(key=lambda x: (-float(x["_priority"]), float(x["offset"])))
        scene_kept = []
        for cue in candidates:
            cat = cue["_category"]
            start = float(cue["offset"])
            end = start + float(cue["duration"])
            duplicate = False
            for old in scene_kept:
                old_start = float(old["offset"])
                old_end = old_start + float(old["duration"])
                same_cat = cat == old["_category"] or (cat in {"knock", "door"} and old["_category"] in {"knock", "door"})
                if same_cat and abs(start - old_start) < max(0.9, float(pol["gap_s"]) + 0.2):
                    duplicate = True
                    break
                if start < old_end + float(pol["gap_s"]) and end > old_start:
                    duplicate = True
                    break
            if duplicate:
                dropped["duplicate_or_overlapping_sfx"] += 1
                continue
            scene_kept.append(cue)
        ranked_by_scene.append(scene_kept)

    # Keep every valid, non-duplicative LLM-planned cue. There is deliberately
    # no duration-derived total target, no per-scene count cap, and no automatic
    # transcript-inferred fill: the master plan alone determines cue count.
    # Cross-scene spacing remains a quality guard against foreground collisions.
    chosen: list[tuple[int, dict]] = [
        (si, cue)
        for si, rows in enumerate(ranked_by_scene)
        for cue in rows
    ]
    chosen.sort(key=lambda pair: (
        float(scenes[pair[0]].get("start", 0)) + float(pair[1].get("offset", 0)),
        -float(pair[1].get("_priority", 0)),
    ))
    spaced: list[tuple[int, dict]] = []
    min_gap = float(pol["gap_s"])
    for si, cue in chosen:
        ss = float(scenes[si].get("start", 0))
        start = ss + float(cue.get("offset", 0))
        if spaced:
            prev_si, prev_cue = spaced[-1]
            prev_start = float(scenes[prev_si].get("start", 0)) + float(prev_cue.get("offset", 0))
            prev_end = prev_start + float(prev_cue.get("duration", 1))
            if start < prev_end + min_gap:
                if float(cue.get("_priority", 0)) > float(prev_cue.get("_priority", 0)):
                    spaced.pop()
                    spaced.append((si, cue))
                else:
                    dropped["cross_scene_spacing_cap"] += 1
                continue
        spaced.append((si, cue))
    selected_by_scene = [[] for _ in scenes]
    for si, cue in spaced:
        cue.pop("_priority", None)
        cue.pop("_scene_index", None)
        cue.pop("_input_index", None)
        cue.pop("_category", None)
        selected_by_scene[si].append(cue)
    selected_count = len(spaced)
    for si, scene in enumerate(scenes):
        # Keep audio-policy metadata out of the render's SFX properties.
        scene["sfx"] = sorted(selected_by_scene[si], key=lambda x: float(x.get("offset", 0)))
    report["sfx_output_count"] = selected_count
    report["sfx_fallback_inferred"] = 0
    report["sfx_transcript_candidates"] = 0
    report["min_sfx_required"] = 0
    report["sfx_dropped"] = dict(sorted(dropped.items()))
    report["status"] = "passed"
    report["notes"] = [
        "Narration is the primary audio layer.",
        "Speech/whisper/voice SFX are removed from narrated videos to avoid duplicated dialogue.",
        "SFX starts are validated as scene-relative; invalid offsets are dropped, never ambiguously clamped. Anchored cues can naturally cross a visual cut.",
        "No total or per-scene SFX count limit or minimum is applied; valid LLM-planned cues are preserved.",
        "No transcript-inferred SFX are added; the LLM master plan is the sole source of planned cue count.",
        "Short videos use one full-duration music bed; long videos retain only meaningful, spaced changes.",
    ]
    story_boundaries = _story_boundaries_from_scenes(scenes) if _is_horror_style(style) else None
    music_boundaries = _music_transition_boundaries_from_scenes(scenes) if _is_horror_style(style) else None
    music = _schedule_music(list(plan.get("music") or []), duration, style, report, music_boundaries)
    report["story_boundary_count"] = (len(story_boundaries) if story_boundaries is not None else None)
    report["music_transition_boundary_count"] = (len(music_boundaries) if music_boundaries is not None else None)
    result["scenes"] = scenes
    result["music"] = music
    result["audio_policy"] = report
    return result


def validate_audio_plan(plan: dict, duration: float, style: str) -> tuple[bool, list[str]]:
    """Final pre-render audit for cue timing/spacing and continuous music coverage."""
    issues = []
    scenes = [s for s in (plan.get("scenes") or []) if isinstance(s, dict)]
    if not scenes:
        issues.append("no scenes in audio plan")
    flat = []
    pol = style_policy(style)
    for scene in scenes:
        ss, se = float(scene.get("start", 0)), float(scene.get("end", 0))
        span = se - ss
        rows = scene.get("sfx") or []
        for event in rows:
            off, cue_dur = float(event.get("offset", 0)), float(event.get("duration", 1))
            if off < 0 or cue_dur <= 0 or off > span + 0.05 or ss + off + cue_dur > duration + 0.05:
                issues.append(f"scene {scene.get('id')} contains an out-of-range SFX event")
            if _VOCAL_CUE.search(str(event.get("query") or "")) and bool((plan.get("audio_policy") or {}).get("has_timed_narration")):
                issues.append(f"scene {scene.get('id')} contains a voice SFX over narration")
            flat.append((ss + off, ss + off + cue_dur))
    flat.sort()
    min_gap = float(pol["gap_s"])
    for left, right in zip(flat, flat[1:]):
        if right[0] < left[1] + min_gap - 0.05:
            issues.append("SFX intervals overlap or violate the style spacing policy")
            break
    cues = sorted((plan.get("music") or []), key=lambda c: float(c.get("start", 0)))
    music_boundaries = _music_transition_boundaries_from_scenes(scenes) if _is_horror_style(style) else None
    expected_music_count = _long_form_music_cue_count(duration)
    if not cues:
        issues.append("no music bed")
    else:
        if duration >= 1200.0 and len(cues) != expected_music_count:
            issues.append(
                f"long-form music requires exactly {expected_music_count} distinct cues; got {len(cues)}"
            )
        if duration >= 1200.0:
            query_keys = {
                re.sub(r"\s+", " ", str(cue.get("query") or "").strip().lower())
                for cue in cues
            }
            if len(query_keys) != len(cues):
                issues.append("long-form music cues must have distinct real-source queries")
        if float(cues[0].get("start", 0)) > 0.05:
            issues.append("music bed does not start at the beginning")
        if float(cues[-1].get("end", 0)) < duration - 0.1:
            issues.append("music bed does not cover the ending")
        for a, b in zip(cues, cues[1:]):
            if float(b.get("start", 0)) > float(a.get("end", 0)) + 0.1:
                issues.append("music schedule contains a gap")
                break
            if music_boundaries is not None:
                requested_id = str(b.get("story_id") or "").strip()
                candidates = [
                    row for row in music_boundaries[1:]
                    if (not requested_id or row["story_id"] == requested_id)
                ]
                if not candidates:
                    issues.append("horror music transition has no verified story/beat boundary")
                    break
                boundary = min(
                    candidates,
                    key=lambda row: abs(float(row["start"]) - float(b.get("start", 0))),
                )
                if abs(float(boundary["start"]) - float(b.get("start", 0))) > 8.0:
                    issues.append("horror music transition is not aligned to a verified story/beat boundary")
                    break
                reason = str(b.get("transition_reason") or "")
                boundary_type = str(boundary.get("boundary_type") or "story")
                if boundary_type == "story" and not _story_transition_reason(reason):
                    issues.append("horror story-boundary music change lacks a story transition reason")
                    break
                if boundary_type == "beat" and not _music_beat_transition_reason(reason):
                    issues.append("horror major-beat music change lacks a beat transition reason")
                    break
    return not issues, list(dict.fromkeys(issues))
