"""Per-style audio selection and rejection profiles.

The pipeline had one audio personality. `acquire_audio` fell back to the
ladder `[[mood], ["cinematic"], ["calm"]]` and the ranker scored every track
against the same tag vocabulary, so a horror narration video would happily
accept an uplifting ukulele track and a motivational video would accept a
dissonant drone — and when the first search rung came up empty, horror would
go and search for "calm".

Each style therefore gets a profile describing what to *search for*, what to
*prefer*, and what to *reject*. Selection and rejection are the same table
seen from two directions: the search terms and `want` tags pull candidates in,
the `avoid` and `reject` tags push them out.

`avoid` costs score; `reject` disqualifies outright. The difference matters
because a single incidental tag should not throw away an otherwise perfect
track, but "comedy ukulele" on a horror narration is never recoverable.

Tag vocabulary is kept to words real libraries (Pixabay, Pexels, Freesound,
Openverse, Jamendo) actually index — poetic descriptions match nothing.
"""
from __future__ import annotations

# Neutral profile: everything not listed below resolves here, so adding a
# style to the UI never silently produces an empty search.
_DEFAULT = {
    "music_terms": ["cinematic", "ambient", "instrumental"],
    "sfx_terms": ["whoosh", "impact", "ambient"],
    "ambience_terms": ["ambience", "room tone", "background noise"],
    "want": ["instrumental", "cinematic", "soundtrack", "underscore", "loop"],
    "avoid": ["vocals", "lyrics", "singing", "rap", "choir vocals"],
    "reject": [],
    "want_dynamics": False,
    "min_loudness_range": 0.0,
    "note": "neutral narration bed",
}

STYLE_AUDIO: dict[str, dict] = {
    # ---- horror -------------------------------------------------------
    # The point of horror narration is dynamic contrast: long quiet passages
    # that let the voice sit alone, then a hit. A brick-walled track at
    # -7 LUFS leaves no room for that, so this is the one style that gates on
    # measured loudness range rather than tags alone.
    "horror": {
        "music_terms": ["dark ambient", "horror", "tension", "drone",
                        "suspense", "eerie", "ominous"],
        "sfx_terms": ["creak", "whisper", "heartbeat", "breath", "door",
                      "footsteps", "wind", "insects", "static", "metal"],
        "ambience_terms": ["wind", "night", "insects", "static", "room tone"],
        "want": ["dark", "ambient", "drone", "tension", "suspense", "eerie",
                 "ominous", "haunting", "creepy", "dissonant", "minimal",
                 "atmospheric", "horror", "noir", "dread"],
        "avoid": ["upbeat", "happy", "cheerful", "bright", "playful", "fun",
                  "energetic", "dance", "edm", "funk", "groovy", "tropical"],
        "reject": ["comedy", "ukulele", "cartoon", "kids", "jingle",
                   "corporate", "wedding", "whistle", "happy"],
        "want_dynamics": True,
        "min_loudness_range": 6.0,
        "note": "quiet passages and dynamic hits; rejects cheerful material",
    },
    # ---- motivation ---------------------------------------------------
    # Needs a build. A flat ambient loop undercuts a motivational script, so
    # rising/epic vocabulary is required and static drone material is avoided.
    "motivation": {
        "music_terms": ["motivational", "inspiring", "uplifting", "epic",
                        "heroic", "rise"],
        "sfx_terms": ["whoosh", "impact", "riser", "crowd", "clap", "hit"],
        "ambience_terms": ["crowd", "city", "room tone"],
        "want": ["uplifting", "inspiring", "motivational", "epic", "heroic",
                 "build", "rise", "rising", "swell", "orchestral", "strings",
                 "piano", "triumphant", "hopeful", "powerful", "cinematic"],
        "avoid": ["dark", "horror", "dissonant", "dread", "eerie", "creepy",
                 "sad", "melancholy", "funeral", "somber"],
        # Deliberately NOT comedy/novelty: an upbeat ukulele bed is a normal
        # choice for motivational content. Only genuinely dark material is
        # disqualifying here.
        "reject": ["funeral", "dirge", "horror", "dread", "creepy"],
        "want_dynamics": True,
        "min_loudness_range": 4.0,
        "note": "needs a build and a climax; rejects dark or static material",
    },
    # ---- the styles already in the UI ---------------------------------
    "cinematic": {
        "music_terms": ["cinematic", "epic", "orchestral", "soundtrack"],
        "sfx_terms": ["whoosh", "impact", "riser", "ambience"],
        "ambience_terms": ["ambience", "room tone", "wind"],
        "want": ["cinematic", "orchestral", "epic", "soundtrack",
                 "underscore", "trailer", "strings", "instrumental"],
        "avoid": ["lofi", "lo-fi", "vlog", "ukulele", "comedy", "chiptune"],
        "reject": ["comedy", "cartoon", "kids"],
        "want_dynamics": False,
        "min_loudness_range": 0.0,
        "note": "orchestral trailer bed",
    },
    "documentary": {
        "music_terms": ["documentary", "minimal piano", "ambient",
                        "investigative"],
        "sfx_terms": ["room tone", "ambience", "paper", "crowd", "street"],
        "ambience_terms": ["room tone", "street", "crowd"],
        "want": ["minimal", "piano", "ambient", "subtle", "neutral",
                 "instrumental", "sparse", "underscore"],
        "avoid": ["epic", "trailer", "edm", "trap", "dubstep", "aggressive"],
        "reject": ["comedy", "cartoon", "kids"],
        "want_dynamics": False,
        "min_loudness_range": 0.0,
        "note": "sparse and unobtrusive under speech",
    },
    "tech": {
        "music_terms": ["electronic", "synthwave", "minimal techno", "future"],
        "sfx_terms": ["glitch", "beep", "ui", "servo", "digital", "whoosh"],
        "ambience_terms": ["room tone", "server", "hum"],
        "want": ["electronic", "synth", "digital", "glitch", "minimal",
                 "futuristic", "clean", "pulse"],
        "avoid": ["acoustic", "folk", "orchestral", "country", "ukulele"],
        "reject": ["comedy", "cartoon", "kids"],
        "want_dynamics": False,
        "min_loudness_range": 0.0,
        "note": "synthetic and precise",
    },
    "nature": {
        "music_terms": ["ambient nature", "calm piano", "peaceful", "ambient"],
        "sfx_terms": ["birds", "wind", "water", "forest", "rain", "ocean"],
        "ambience_terms": ["birds", "forest", "water", "rain", "ocean"],
        "want": ["calm", "peaceful", "ambient", "gentle", "acoustic",
                 "nature", "soft", "slow", "organic"],
        "avoid": ["edm", "trap", "aggressive", "distorted", "industrial"],
        "reject": ["comedy", "cartoon", "kids"],
        "want_dynamics": False,
        "min_loudness_range": 0.0,
        "note": "organic and unhurried",
    },
    "vlog": {
        "music_terms": ["upbeat", "lofi", "pop", "happy acoustic"],
        "sfx_terms": ["whoosh", "pop", "click", "camera", "crowd"],
        "ambience_terms": ["crowd", "street", "room tone"],
        "want": ["upbeat", "happy", "bright", "pop", "groovy", "lofi",
                 "playful", "energetic", "catchy"],
        "avoid": ["dark", "dread", "dissonant", "funeral", "dirge"],
        "reject": ["funeral", "dirge"],
        "want_dynamics": False,
        "min_loudness_range": 0.0,
        "note": "bright and forward",
    },
    "moody": {
        "music_terms": ["dark ambient", "melancholy", "minimal piano", "noir"],
        "sfx_terms": ["rain", "wind", "room tone", "footsteps", "thunder"],
        "ambience_terms": ["rain", "wind", "thunder", "room tone"],
        "want": ["dark", "melancholy", "ambient", "noir", "minimal", "slow",
                 "atmospheric", "somber", "introspective"],
        "avoid": ["upbeat", "happy", "cheerful", "dance", "edm", "funk"],
        "reject": ["comedy", "ukulele", "cartoon", "kids"],
        "want_dynamics": False,
        "min_loudness_range": 0.0,
        "note": "low-key and introspective",
    },
}

# Free-text style boxes produce phrases, not exact keys.
_ALIASES = {
    "horror": "horror", "scary": "horror", "creepy": "horror",
    "thriller": "horror", "spooky": "horror", "haunted": "horror",
    "true crime": "horror", "paranormal": "horror", "ghost": "horror",
    "motivation": "motivation", "motivational": "motivation",
    "inspiring": "motivation", "inspirational": "motivation",
    "self improvement": "motivation", "success": "motivation",
    "hustle": "motivation", "discipline": "motivation", "grind": "motivation",
    "epic": "cinematic", "trailer": "cinematic", "dramatic": "cinematic",
    "film": "cinematic",
    "documentary": "documentary", "factual": "documentary",
    "explainer": "documentary", "essay": "documentary",
    "tech": "tech", "technology": "tech", "futuristic": "tech",
    "review": "tech", "gadget": "tech",
    "nature": "nature", "travel": "nature", "wildlife": "nature",
    "relax": "nature", "meditation": "nature",
    "vlog": "vlog", "lifestyle": "vlog", "daily": "vlog",
    "moody": "moody", "dark": "moody", "noir": "moody", "sad": "moody",
    "melancholy": "moody",
}


def profile_for(style: str | None) -> dict:
    """Resolve a free-text style to an audio profile.

    Never returns an empty profile: an unrecognised style falls back to the
    neutral one, and an unrecognised style containing a known word ("dark
    horror narration") still resolves, because the UI has a free-text box and
    most real input arrives through it.
    """
    s = (style or "").strip().lower()
    if not s:
        return dict(_DEFAULT, style="")
    if s in STYLE_AUDIO:
        return dict(STYLE_AUDIO[s], style=s)
    if s in _ALIASES:
        key = _ALIASES[s]
        return dict(STYLE_AUDIO[key], style=key)
    # longest alias first so "true crime" wins over "crime"-style partials
    for phrase in sorted(_ALIASES, key=len, reverse=True):
        if phrase in s:
            key = _ALIASES[phrase]
            return dict(STYLE_AUDIO[key], style=key)
    return dict(_DEFAULT, style=s)


def default_mood(style: str | None) -> str:
    """The music mood to plan when nothing more specific is known.

    Every fallback in the audio planner used to hardcode "calm", so a horror
    video planned a calm piano bed and then went looking for calm tracks.
    The style profile already knows the right answer; ask it.
    """
    terms = profile_for(style).get("music_terms") or []
    return str(terms[0]) if terms else "calm"


def music_ladder(style: str | None, mood: str | None = None) -> list[list[str]]:
    """Search ladder for a music bed: the mood the scene asked for first,
    then the style's own vocabulary, most characteristic term first.

    The previous hardcoded fallback `[mood], ["cinematic"], ["calm"]` sent a
    horror project off searching for calm ambient when its first rung failed.
    """
    p = profile_for(style)
    rungs: list[list[str]] = []
    if mood:
        rungs.append([mood])
    for t in p["music_terms"]:
        if [t] not in rungs:
            rungs.append([t])
    # two-term rung as a last resort: narrower, but real libraries index them
    if len(p["music_terms"]) >= 2:
        rungs.append(p["music_terms"][:2])
    return rungs or [[_DEFAULT["music_terms"][0]]]


def ambience_ladder(style: str | None) -> list[list[str]]:
    """Search ladder for a room-tone / atmosphere bed.

    Previously always `[["ambience room tone"], ["ambience"], ["background
    noise"]]` — which for a horror video is exactly the wrong texture.
    """
    p = profile_for(style)
    rungs: list[list[str]] = []
    for t in p.get("ambience_terms") or _DEFAULT["ambience_terms"]:
        if [t] not in rungs:
            rungs.append([t])
    if ["ambience"] not in rungs:
        rungs.append(["ambience"])
    return rungs


def sfx_ladder(style: str | None, fallback: list[str] | None = None) -> list[list[str]]:
    """Search ladder for SFX, seeded by the caller's own guess and widened
    with the style palette rather than always degrading to "whoosh"."""
    p = profile_for(style)
    rungs: list[list[str]] = []
    if fallback:
        rungs.append(list(fallback))
        if fallback[:1] and fallback[:1] not in rungs:
            rungs.append(fallback[:1])
    for t in p["sfx_terms"]:
        if [t] not in rungs:
            rungs.append([t])
    return rungs or [["whoosh"]]


def tag_verdict(cand: dict, style: str | None) -> tuple[str, list[str]]:
    """Classify a candidate against the style: "reject", "avoid" or "".

    Returns (verdict, matched_terms) so the caller can log *why* a track was
    thrown out instead of silently dropping it.
    """
    p = profile_for(style)
    parts = [cand.get("title") or "", cand.get("description") or ""]
    parts += [str(x) for x in (cand.get("keywords") or [])]
    parts += [str(x) for x in (cand.get("tags") or [])]
    text = " ".join(parts).lower()
    hit_reject = [t for t in p["reject"] if _has(text, t)]
    if hit_reject:
        return "reject", hit_reject
    hit_avoid = [t for t in p["avoid"] if _has(text, t)]
    if hit_avoid:
        return "avoid", hit_avoid
    return "", []


def _has(text: str, term: str) -> bool:
    """Whole-word match, so "dark" does not fire inside "darkness-free"
    and "happy" does not fire inside "unhappy"."""
    import re
    return re.search(r"\b" + re.escape(term.lower()) + r"\b", text) is not None
