"""easing — the mathematics & physics of attractive video.

One module for every numeric decision that used to be a hard-coded guess:

  • easing curves (smoothstep, sine, cubic) — physically plausible motion
  • Ken Burns camera model — zoom amplitude grows with sqrt(duration)
    (perceptual scale), direction seeded deterministically per event
  • pause-aware cut placement — speech-rhythm physics: cuts land in the
    MIDDLE of a pause when the narrator breathes, tight cuts otherwise
  • transition choice by SEMANTIC DISTANCE — Jaccard similarity of scene
    keyword sets: similar scenes cut (continuity), different scenes
    crossfade (topic shift), chapter starts fade through black
  • shot-type rotation — wide/medium/close rhythm per chunk
  • color physics — palette names → RGB, white-balance-style grading
    deltas, cross-chapter interpolation
  • caption layout — word-balanced two-line wraps

Everything is deterministic: same inputs → same video, forever.
"""
from __future__ import annotations

import math


# ---------------------------------------------------------------- pacing

STYLE_PACING = {
    "cinematic":   {"pace": 0.22, "hold": 0.9, "zoom": 0.10, "transition_scale": 1.0,  "grain": 0.0,  "prefer": "crossfade", "saturation": 1.06, "contrast": 1.05},
    "documentary": {"pace": 0.30, "hold": 0.7, "zoom": 0.07, "transition_scale": 0.8,  "grain": 0.0,  "prefer": "cut",       "saturation": 1.02, "contrast": 1.03},
    # horror: long holds and hard cuts, so a scare lands on silence rather
    # than on a dissolve; grain and desaturation do the period-dread work.
    "horror":      {"pace": 0.18, "hold": 1.1, "zoom": 0.05, "transition_scale": 0.6,  "grain": 0.06, "prefer": "cut",       "saturation": 0.92, "contrast": 1.12},
    "motivation":  {"pace": 0.34, "hold": 0.6, "zoom": 0.12, "transition_scale": 1.1,  "grain": 0.0,  "prefer": "crossfade", "saturation": 1.10, "contrast": 1.08},
    "tech":        {"pace": 0.45, "hold": 0.5, "zoom": 0.06, "transition_scale": 0.7,  "grain": 0.0,  "prefer": "cut",       "saturation": 1.10, "contrast": 1.06},
    "nature":      {"pace": 0.18, "hold": 1.0, "zoom": 0.06, "transition_scale": 1.1,  "grain": 0.0,  "prefer": "crossfade", "saturation": 1.12, "contrast": 1.02},
    "vlog":        {"pace": 0.55, "hold": 0.4, "zoom": 0.05, "transition_scale": 0.6,  "grain": 0.0,  "prefer": "cut",       "saturation": 1.14, "contrast": 1.06},
    "moody":       {"pace": 0.16, "hold": 1.1, "zoom": 0.08, "transition_scale": 1.3,  "grain": 8.0,  "prefer": "fade",      "saturation": 0.90, "contrast": 1.08},
}


def pacing(style: str) -> dict:
    return STYLE_PACING.get((style or "cinematic").lower(), STYLE_PACING["cinematic"])


# ---------------------------------------------------------------- easing curves

def smoothstep(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


def sine_ease(t: float) -> float:
    """Smooth start AND end (cosine ease-in-out)."""
    return 0.5 - 0.5 * math.cos(math.pi * min(1.0, max(0.0, t)))


def ease_out_cubic(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return 1.0 - (1.0 - t) ** 3


# ---------------------------------------------------------------- Ken Burns camera

KB_MODES = ("zoom_in", "pan_right", "zoom_out", "pan_left", "diag")


def ken_burns(event_index: int, duration: float, style: str, seed: int = 0) -> dict:
    """Compute the camera move for one visual event.

    Physics: amplitude grows with sqrt(duration) — our perception of zoom
    is relative, so longer shots need geometrically more travel to read
    as 'moving'. Style scales the base amplitude; the direction cycles
    deterministically through 5 modes.
    """
    p = pacing(style)
    mode = KB_MODES[(event_index + seed) % len(KB_MODES)]
    base = 0.035 + 0.010 * math.sqrt(max(duration, 1.0) / 8.0)
    amp = min(0.16, base * (0.6 + p["zoom"] * 4.0))
    z_fixed = 1.12 + amp * 0.5
    # cosine ease: f(t) = 0.5 - 0.5*cos(pi * t / D)
    f = f"0.5-0.5*cos(PI*t/{max(duration, 0.5):.3f})"
    if mode == "zoom_in":
        return {"mode": mode, "amp": amp,
                "zoom": f"1.0+({amp:.4f})*({f})",
                "x": "(iw-ow)/2", "y": "(ih-oh)/2"}
    if mode == "zoom_out":
        return {"mode": mode, "amp": amp,
                "zoom": f"{1.0 + amp:.4f}-({amp:.4f})*({f})",
                "x": "(iw-ow)/2", "y": "(ih-oh)/2"}
    if mode == "pan_right":
        return {"mode": mode, "amp": amp, "zoom": f"{z_fixed:.4f}",
                "x": f"(iw-ow)*({f})", "y": "(ih-oh)/2"}
    if mode == "pan_left":
        return {"mode": mode, "amp": amp, "zoom": f"{z_fixed:.4f}",
                "x": f"(iw-ow)*(1.0-({f}))", "y": "(ih-oh)/2"}
    return {"mode": mode, "amp": amp, "zoom": f"{z_fixed:.4f}",
            "x": f"(iw-ow)*({f})",
            "y": f"(ih-oh)*min(0.35,{f})"}


# ---------------------------------------------------------------- pause-aware boundaries

PAUSE_LONG = 0.25     # s of silence → narrator is breathing: cut mid-pause
PAUSE_SHORT = 0.08    # s → tight rhythmic cut


def boundary(prev_word_end: float, next_word_start: float) -> float:
    """Where a cut between two phrases belongs (speech-rhythm physics).

    - long pause: land in the MIDDLE of the pause (room to breathe)
    - short pause: bisect the gap
    - no gap (overlapping words): midway between the word ends
    """
    gap = next_word_start - prev_word_end
    if gap >= PAUSE_LONG:
        return round(prev_word_end + min(0.5 * gap, 0.35), 3)
    if gap >= PAUSE_SHORT:
        return round((prev_word_end + next_word_start) / 2.0, 3)
    return round((prev_word_end + next_word_start) / 2.0, 3)


def boundary_safe(prev_word_end: float, next_word_start: float,
                  lo: float, hi: float) -> float:
    """Boundary clamped so the event spans stay strictly ordered."""
    b = boundary(prev_word_end, next_word_start)
    b = max(b, lo + 0.04, prev_word_end + 0.02)
    b = min(b, hi - 0.04, next_word_start + 0.02)
    return round(b, 3)


# ---------------------------------------------------------------- semantic transitions

def jaccard(a, b) -> float:
    sa = {str(x).lower() for x in (a or []) if str(x).strip()}
    sb = {str(x).lower() for x in (b or []) if str(x).strip()}
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0


def transition_for(prev_scene: dict | None, next_scene: dict, style: str,
                   is_chapter_start: bool = False) -> str:
    """Transition from semantic distance: continuity cuts, topic shifts
    crossfade, chapter starts fade through black. LLM plans still win."""
    if is_chapter_start:
        return "fade_black"
    p = pacing(style)
    if prev_scene is None:
        return "fade"
    j = jaccard(prev_scene.get("keywords"), next_scene.get("keywords"))
    if j >= 0.35:
        return "cut"
    if j >= 0.12:
        return "cut" if p["pace"] >= 0.40 else "crossfade"
    return "crossfade" if p["prefer"] == "crossfade" else "fade"


def transition_duration_for(name: str, style: str) -> float:
    p = pacing(style)
    scale = p["transition_scale"]
    if name in ("crossfade", "fade"):
        return round(0.6 * scale, 3)
    if name == "fade_black":
        return round(0.7 * scale, 3)
    return 0.04


# ---------------------------------------------------------------- shot rotation

SHOT_TYPES = ("wide", "medium", "close")


def shot_type(index: int, seed: int = 0) -> str:
    return SHOT_TYPES[(index + seed) % len(SHOT_TYPES)]


def advance_kb_mode(mode: str) -> str:
    """Next Ken Burns mode in the cycle (film grammar: a cut must never
    repeat the previous camera move)."""
    try:
        i = KB_MODES.index(mode)
    except ValueError:
        return KB_MODES[0]
    return KB_MODES[(i + 1) % len(KB_MODES)]


def suggested_scene_count(chunk_duration: float, keywords: list[str],
                          style: str = "cinematic") -> int:
    """Information-theoretic scene density: a chunk whose keywords are
    concentrated (low Shannon entropy) is a single-topic stretch → fewer,
    longer scenes; high entropy (many topics) → more, shorter scenes."""
    from collections import Counter
    counter = Counter(str(k).lower() for k in (keywords or []) if str(k).strip())
    total = sum(counter.values())
    if total < 3:
        return max(2, min(10, int(chunk_duration / 9)))
    probs = [c / total for c in counter.values()]
    import math
    entropy = -sum(pp * math.log2(pp) for pp in probs)
    max_entropy = math.log2(min(len(probs), 12)) or 1.0
    norm = min(1.0, entropy / max_entropy)          # 0 = one topic, 1 = many
    pace = pacing(style)["pace"]
    # base shot length 8s, shortened by entropy and style pace
    shot_s = 8.0 - 2.6 * norm - 2.2 * pace
    n = int(round(chunk_duration / max(shot_s, 3.2)))
    return max(2, min(12, n))


# ---------------------------------------------------------------- color physics

PALETTE_HEX = {
    "teal": "1d6fa5", "deep teal": "013a63", "amber": "ffb703", "charcoal": "333a45",
    "orange": "fb8500", "gold": "ffd166", "coral": "ff6b6b", "vivid coral": "ff6b6b",
    "yellow": "ffe066", "sunny yellow": "ffe066", "red": "d62828", "deep red": "9d0208",
    "blue": "2a6f97", "electric blue": "00b4d8", "sky blue": "90e0ef", "violet": "7b2cbf",
    "purple": "7b2cbf", "aqua": "48cae4", "green": "40916c", "forest green": "2d6a4f",
    "grey": "6c757d", "neutral grey": "6c757d", "gray": "6c757d", "sand": "e9c46a",
    "warm sand": "e9c46a", "smoke grey": "8d99ae", "midnight blue": "03045e",
    "near-black": "11151c", "pink": "ffb3c1", "cyan": "22d3ee", "white": "ffffff",
    "black": "000000",
}


def palette_hex(name: str) -> str:
    key = (name or "").strip().lower()
    if key in PALETTE_HEX:
        return PALETTE_HEX[key]
    for k, v in PALETTE_HEX.items():
        if key and (key in k or k in key):
            return v
    return "ffffff"


def _hex_rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def grade_deltas(palette: list[str] | None, strength: float = 0.22) -> dict:
    """White-balance-style color shift toward the chapter palette.

    Mixing the first two palette colors gives a tint; the shift is the
    distance of that tint from neutral gray, scaled by `strength`.
    """
    if not palette:
        return {"rs": 0.0, "gs": 0.0, "bs": 0.0}
    rgb = [_hex_rgb(palette_hex(p)) for p in palette[:2] if p]
    if not rgb:
        return {"rs": 0.0, "gs": 0.0, "bs": 0.0}
    r = sum(c[0] for c in rgb) / len(rgb)
    g = sum(c[1] for c in rgb) / len(rgb)
    b = sum(c[2] for c in rgb) / len(rgb)
    # normalize: warm/cool bias relative to gray 128
    return {"rs": round((r - 128.0) / 128.0 * strength, 3),
            "gs": round((g - 128.0) / 128.0 * strength * 0.5, 3),
            "bs": round((b - 128.0) / 128.0 * strength, 3)}


# ---------------------------------------------------------------- captions

def caption_lines(text: str, max_chars: int = 40) -> list[str]:
    """Word-balanced wrap to at most 2 lines."""
    words = (text or "").split()
    if not words:
        return []
    if len(" ".join(words)) <= max_chars:
        return [" ".join(words)]
    lines, cur = [], []
    for w in words:
        if cur and len(" ".join(cur + [w])) > max_chars:
            lines.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(" ".join(cur))
    if len(lines) > 2:
        head, tail = lines[0], " ".join(lines[1:])
        lines = [head, tail]
    return lines
