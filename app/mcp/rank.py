"""Centralized ranking engine (spec §15/§20).

Factors: semantic relevance, keyword match, visual intent, style,
duration fit, technical quality, novelty (previous usage), diversity.
Scrapers never invent their own ranking systems.

Model v2 — see research/SELECTION-RESEARCH.md for the evidence behind each
change. Versioned because a rubric change makes old scores incomparable.

  * keyword matching is word-boundary + lightly stemmed, so "car" no longer
    matches "scarf" and "waves" now matches "wave";
  * keyword weight is IDF-weighted from the candidate pool itself, so a tag
    every result carries ("ocean") counts less than a rare one;
  * term weight saturates BM25-style instead of adding 9.0 per hit forever;
  * band weights sum to exactly 100 and no band exceeds 50, so the old
    `min(100, score)` clip — which made every strong candidate read 100.0
    and handed the pick to the tie-break — can no longer fire;
  * the technical band is modality-aware (resolution + bits-per-pixel-frame
    for video, sample rate + bitrate for audio) instead of scoring a song
    on its pixel width;
  * checks that could not run because metadata was missing are reported as
    `unverified`, not silently treated as passed;
  * ties break on candidate_id, which is deterministic and carries no
    hidden preference (the old tie-break favoured the shortest clip, which
    meant the shortest song won every music tie).
"""
from __future__ import annotations

import math
import re

RANK_MODEL_VERSION = "2.0.0"

# Band weights. They sum to exactly 100.0 and none exceeds 50, which keeps the
# score interpretable as a percentage and stops any one signal from deciding
# the pick on its own.
from . import audio_styles

W_RELEVANCE = 34.0
W_INTENT    = 12.0
W_STYLE     =  6.0
W_DURATION  = 16.0
W_ATTRIBUTE =  8.0
W_TECHNICAL = 12.0
W_NOVELTY   =  7.0
W_DIVERSITY =  5.0
W_TOTAL     = (W_RELEVANCE + W_INTENT + W_STYLE + W_DURATION
               + W_ATTRIBUTE + W_TECHNICAL + W_NOVELTY + W_DIVERSITY)

# Used when IDF cannot be computed (single candidate, or no pool supplied).
_DEFAULT_IDF = 1.0

_TOKEN_RE = re.compile(r"[^a-z0-9]+")

# ---------------------------------------------------------------- vocabulary
#
# A small controlled vocabulary, not an ontology. Each group lists terms that
# stock libraries and the scene's own vocabulary use for the SAME thing, so a
# scene asking for "aerial" can match a clip tagged "drone".
_SYNONYM_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("aerial",    ("aerial", "drone", "birdseye", "overhead", "helicopter")),
    ("wide",      ("wide", "long", "establishing", "panorama", "vista")),
    ("closeup",   ("closeup", "close", "detail", "macro", "tight")),
    ("medium",    ("medium", "midshot", "waist")),
    ("timelapse", ("timelapse", "hyper", "speedramp")),
    ("slowmo",    ("slowmo", "slowmotion")),
    ("crowd",     ("crowd", "people", "audience", "group")),
    ("city",      ("city", "urban", "downtown", "skyline", "street")),
    ("car",       ("car", "automobile", "vehicle", "traffic")),
    ("night",     ("night", "nighttime", "dark", "evening")),
    ("rain",      ("rain", "rainy", "storm", "downpour")),
    ("money",     ("money", "cash", "currency", "finance", "coins")),
    ("happy",     ("happy", "joy", "cheerful", "smiling", "smile")),
    ("sad",       ("sad", "melancholy", "sorrow", "grief")),
    ("fast",      ("fast", "quick", "rapid", "speed")),
    # music vocabulary — libraries tag mood and genre inconsistently
    ("epic",      ("epic", "cinematic", "orchestral", "heroic", "trailer")),
    ("calm",      ("calm", "ambient", "chill", "relaxing", "mellow", "soft")),
    ("upbeat",    ("upbeat", "energetic", "uplifting", "positive", "happy")),
    ("corporate", ("corporate", "business", "commercial", "inspiring")),
    ("tense",     ("tense", "dark", "suspense", "ominous", "dramatic")),
)
def _stem(word: str) -> str:
    """Very light plural normalisation.

    Deliberately NOT a Porter stemmer: full stemming mangles short words
    (`us`→`u`, `less`→`les`) and trades precision for recall we do not need,
    because the synonym map already covers the vocabulary that matters here.
    """
    w = word
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("sses", "shes", "ches", "xes", "zes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


_VARIANT_TO_CANON: dict[str, set[str]] = {}
_CANON_TO_STEMS: dict[str, set[str]] = {}
for _canon, _variants in _SYNONYM_GROUPS:
    for _v in _variants:
        # A word can belong to several groups ("dark" = night + tense).
        # A single-valued map made later groups overwrite earlier ones.
        _VARIANT_TO_CANON.setdefault(_stem(_v), set()).add(_canon)
    _CANON_TO_STEMS[_canon] = {_stem(_v) for _v in _variants}

# A narration bed must not compete with the voice. Tags that say "this has
# singing in it" are a defect for a bed; tags that say "this is a bed" are not.
_VOCAL_TAGS = frozenset({"vocal", "vocals", "voice", "singing", "song", "lyric",
                         "lyrics", "choir", "rap", "rapping", "acapella"})
_BED_TAGS = frozenset({"instrumental", "ambient", "background", "bed", "loop",
                       "cinematic", "orchestral", "soundtrack", "underscore",
                       "atmosphere", "score"})


def _tokens(text: str) -> set[str]:
    if not text:
        return set()
    return {_stem(t) for t in _TOKEN_RE.split(str(text).lower()) if len(t) > 1}


_PATTERN_CACHE: dict[str, re.Pattern[str]] = {}


def _pattern(term: str) -> re.Pattern[str]:
    """Cached word-boundary pattern.

    Precompiled and held in a dict rather than passed to re.search: the module
    regex cache is 512 entries and clears wholesale when full, and looking a
    compiled pattern up in it costs more than the match itself at the volume
    _kw_match is called at (per keyword, per candidate, per scene).
    """
    p = _PATTERN_CACHE.get(term)
    if p is None:
        p = re.compile(r"(?<![a-z0-9])" + re.escape(term.lower()) + r"(?![a-z0-9])")
        _PATTERN_CACHE[term] = p
    return p


def _expand(term: str) -> set[str]:
    """The stemmed forms of `term` plus its synonyms."""
    t = _stem(term.lower())
    out = {t}
    for canon in _VARIANT_TO_CANON.get(t, set()):
        out |= _CANON_TO_STEMS.get(canon, set())
    return out


def _candidate_text(cand: dict) -> str:
    return " ".join([cand.get("title") or "",
                     " ".join(cand.get("keywords") or []),
                     " ".join(cand.get("tags") or []),
                     cand.get("description") or ""]).lower()


def _kw_match(needle: str, haystack: str) -> bool:
    """Word-boundary match.

    The old version was `needle.lower() in haystack.lower()`, so a scene
    keyword of "car" matched *scarf*, *card* and *cartoon*, and "sea" matched
    *search*. Substring matching is a known false-positive generator; the fix
    is a boundary on each side. Multi-word terms fall back to a phrase
    substring test, because "coral reef" will not survive tokenisation.
    """
    if not needle:
        return False
    n = str(needle).strip().lower()
    if len(n) < 3:
        return False
    if " " in n:
        return n in str(haystack).lower()
    return bool(_pattern(n).search(str(haystack).lower()))


# ------------------------------------------------------------------ pool IDF

def pool_idf(candidates: list[dict], terms: list[str]) -> dict[str, float]:
    """IDF for `terms` measured over the candidate pool in hand.

    IDF is the *global* half of TF-IDF — it needs a corpus, and at ranking
    time the returned candidate set is the corpus. No index to build, nothing
    to persist: `df` is just how many of these candidates mention the term.
    `log(1 + N/(1+df))` keeps it positive and bounded.
    """
    n = len(candidates)
    if not n:
        return {}
    texts = [_tokens(_candidate_text(c)) for c in candidates]
    out: dict[str, float] = {}
    for term in terms:
        key = str(term).strip().lower()
        if not key:
            continue
        if key in out:
            continue
        exp = _expand(key)
        df = sum(1 for tk in texts if exp & tk)
        out[key] = math.log(1.0 + n / (1.0 + df))
    return out


# ------------------------------------------------------------------- scoring

def _bpf(cand: dict) -> float | None:
    """Bits per pixel per frame, or None if it cannot be computed.

    The standard codec-independent quality proxy: ~0.1 is good, 0.2 very good,
    0.3 excellent for H.264-class sources. A 1080p file at 0.02 bpf is mush
    whatever its resolution claims, and this is computable from metadata we
    already have — before spending a download on it.
    """
    size = cand.get("file_size")
    w, h = cand.get("width"), cand.get("height")
    dur = cand.get("duration")
    fps = cand.get("fps") or 30.0
    if not size or not w or not h or not dur or float(dur) <= 0:
        return None
    frames = float(dur) * float(fps)
    if frames <= 0:
        return None
    return (float(size) * 8.0) / (float(w) * float(h) * frames)


def score_candidate(candidate: dict, scene: dict, used_sources: set[str] | None = None,
                    last_source: str | None = None,
                    idf: dict[str, float] | None = None) -> tuple[float, list[str]]:
    """Score 0-100 with human-readable reasons.

    `idf` maps lower-cased query term -> weight; pass `pool_idf()` output.
    Without it every term is weighted equally at `_DEFAULT_IDF`.
    """
    reasons: list[str] = []
    unverified: list[str] = []
    score = 0.0
    idf = idf or {}

    text = _candidate_text(candidate)
    toks = _tokens(text)
    ctype = str(candidate.get("type") or "video").lower()
    category = str(candidate.get("category") or "").lower()
    is_audio = ctype == "audio" or category in ("music", "sfx", "ambience")

    keywords = [str(k) for k in (scene.get("keywords") or []) if str(k).strip()]
    subject = str(scene.get("visual_subject") or "").strip().lower()
    intent = str(scene.get("intent") or "").lower()

    # ---- semantic relevance — up to 34, as IDF-weighted COVERAGE
    #
    # "What fraction of the query's informative content does this candidate
    # cover?", where each term is worth its IDF rather than 1. Matching only
    # the tag every result carries therefore scores far below matching the
    # rare term, and a candidate that matches everything reaches the band
    # maximum exactly.
    #
    # An earlier draft used BM25's saturation `raw/(raw+k1)` here instead.
    # That is right for ranking long documents against a huge corpus, but it
    # has an asymptote: the band could never approach 34, so a candidate that
    # matched every keyword still lost a third of the relevance band and the
    # 0-100 score stopped meaning anything. Coverage is bounded by
    # construction and reaches 1.0.
    total_w = 0.0
    got_w = 0.0
    matched_terms: list[str] = []
    for k in keywords:
        key = k.strip().lower()
        if len(key) < 3:
            continue
        w = float(idf.get(key, _DEFAULT_IDF))
        total_w += w
        if _expand(key) & toks or (" " in key and key in text):
            got_w += w
            matched_terms.append(k)
    if subject and len(subject) > 2:
        # the subject counts double: it is the one thing the scene is about
        w = 2.0 * float(idf.get(subject, _DEFAULT_IDF))
        total_w += w
        if _expand(subject) & toks or (" " in subject and subject in text):
            got_w += w
            matched_terms.append(subject)
            reasons.append("subject match")
    if total_w > 0.0 and got_w > 0.0:
        coverage = min(1.0, got_w / total_w)
        score += W_RELEVANCE * coverage
        rare = max(matched_terms, key=lambda t: float(idf.get(t.strip().lower(),
                                                             _DEFAULT_IDF)),
                   default=None)
        reasons.append(f"keyword coverage {coverage:.0%} of {len(keywords)} term(s)"
                       + (f" (rarest: '{rare}')" if rare and idf else ""))

    # ---- visual intent — up to 12 (3 tokens x 4)
    intent_hits = 0
    for token in intent.split():
        if intent_hits >= 3:
            break
        if len(token) > 3 and any(_kw_match(form, text) for form in _expand(token)):
            intent_hits += 1
            reasons.append(f"intent token '{token}'")
    score += 4.0 * intent_hits

    # ---- style — up to 6
    style = str(scene.get("style") or "").lower()
    if style and len(style) > 2 and any(_kw_match(form, text) for form in _expand(style)):
        score += W_STYLE
        reasons.append(f"style '{style}'")

    # ---- duration fit — up to 16 (13 fit + 3 headroom)
    dur = candidate.get("duration")
    try:
        dur = float(dur) if dur not in (None, "") else None
    except (TypeError, ValueError):
        dur = None
    if dur:
        lo = float(scene.get("min_duration") or 3)
        hi = float(scene.get("max_duration") or 20)
        fit = 13.0
        if dur < lo:
            fit = 13.0 * float(dur) / max(lo, 0.1)
            reasons.append("short clip penalty")
        elif dur > hi:
            # Gentle, not a cliff. The old linear `hi/dur * 0.8` drove a
            # 3-minute track to 0.5/20 for a 20s slot, which is why music
            # selection was broken: being long enough to cover a chapter is a
            # virtue for a bed, since the timeline trims it anyway.
            fit = 13.0 * (hi / float(dur)) ** 0.35
            reasons.append("long clip penalty")
        else:
            reasons.append(f"duration {float(dur):.1f}s in [{lo:.0f},{hi:.0f}]")
        score += fit
        # headroom means spare media past the MINIMUM while still in range —
        # a too-long clip trivially satisfies `dur >= lo + 3`, so it must not
        # collect this bonus for being the wrong length.
        if lo <= float(dur) <= hi and float(dur) >= lo + 3.0:
            score += 3.0
            reasons.append("duration headroom")
    else:
        unverified.append("duration")

    # ---- attribute band — up to 8, modality-specific
    if is_audio and category != "sfx":
        # Bed suitability. A narration bed that contains singing fights the
        # voice; a bed that is tagged instrumental/ambient/loop does not.
        bed = len(_BED_TAGS & toks)
        voc = len(_VOCAL_TAGS & toks)
        pts = 2.5 + min(2.5, 1.25 * bed)
        if voc:
            pts = max(0.0, pts - 4.0 * voc)
            reasons.append(f"vocal content ({voc} tag(s)) — poor narration bed")
        elif bed:
            reasons.append(f"instrumental bed cues ({bed})")
        # Style fit (up to 3, and it can go negative). Bed suitability alone
        # cannot tell an uplifting ukulele track from a dark drone — both are
        # perfectly good instrumental beds, and only one belongs under a
        # horror narration.
        prof = audio_styles.profile_for(scene.get("style"))
        w_hits = len({_stem(t) for t in prof["want"]} & toks)
        a_hits = len({_stem(t) for t in prof["avoid"]} & toks)
        fit = 3.0 * min(1.0, w_hits / 3.0) - min(3.0, 1.5 * a_hits)
        pts = max(0.0, min(W_ATTRIBUTE, pts + fit))
        if prof["style"]:
            if w_hits:
                reasons.append("style '%s' fit (%d tag(s))" % (prof["style"], w_hits))
            if a_hits:
                reasons.append("off-style tags for '%s' (%d)" % (prof["style"], a_hits))
        score += pts
    else:
        attr_terms: list[str] = []
        shot = str(scene.get("shot_type") or "").lower()
        if shot:
            attr_terms.append(shot)
        kind = str(scene.get("kind") or "").lower()
        if kind and is_audio:
            attr_terms.extend(t for t in _TOKEN_RE.split(kind) if len(t) > 2)
        if attr_terms:
            hits = sum(1 for t in attr_terms if _expand(t) & toks)
            if hits:
                reasons.append(f"attribute match {hits}/{len(attr_terms)}"
                               + (f" ('{shot}')" if shot and _expand(shot) & toks else ""))
            score += W_ATTRIBUTE * hits / len(attr_terms)

    # ---- technical quality — up to 12, modality-aware
    if is_audio:
        pts = 0.0
        sr = candidate.get("sample_rate") or (candidate.get("extra") or {}).get("sample_rate")
        try:
            sr = int(sr) if sr not in (None, "") else 0
        except (TypeError, ValueError):
            sr = 0
        if sr:
            if sr >= 44100:
                pts += 6.0
            elif sr >= 32000:
                pts += 3.0
                reasons.append(f"low sample rate {sr}Hz")
            else:
                reasons.append(f"very low sample rate {sr}Hz")
        else:
            unverified.append("sample_rate")
        size, adur = candidate.get("file_size"), candidate.get("duration")
        kbps = candidate.get("bitrate_kbps")
        try:
            if kbps is None and size and adur and float(adur) > 0:
                kbps = float(size) * 8.0 / (float(adur) * 1000.0)
            kbps = float(kbps) if kbps is not None else None
        except (TypeError, ValueError):
            kbps = None
        if kbps is not None:
            if kbps >= 192:
                pts += 6.0
            elif kbps >= 128:
                pts += 4.0
                reasons.append(f"{kbps:.0f}kbps audio")
            elif kbps >= 64:
                pts += 2.0
                reasons.append(f"low bitrate {kbps:.0f}kbps")
            else:
                reasons.append(f"very low bitrate {kbps:.0f}kbps")
        else:
            unverified.append("audio_bitrate")
        score += pts
    else:
        pts = 0.0
        try:
            w = int(candidate.get("width") or 0)
            h = int(candidate.get("height") or 0)
        except (TypeError, ValueError):
            w = h = 0
        # Orientation-aware: a 1080x1920 vertical clip is full HD too.
        long_edge = max(w, h)
        if long_edge >= 1920:
            pts += 7.0
        elif long_edge >= 1280:
            pts += 5.0
            reasons.append("HD")
        elif long_edge >= 640:
            pts += 2.0
            reasons.append("SD")
        elif long_edge:
            reasons.append(f"low resolution {long_edge}px")
        else:
            unverified.append("width")
        b = _bpf(candidate)
        if b is None:
            unverified.append("bits_per_pixel_frame")
        elif b >= 0.10:
            pts += 5.0
            reasons.append(f"good source bitrate ({b:.2f} bppf)")
        elif b >= 0.06:
            pts += 3.0
        elif b >= 0.03:
            pts += 1.0
            reasons.append(f"thin source bitrate ({b:.2f} bppf)")
        else:
            reasons.append(f"very thin source bitrate ({b:.2f} bppf)")
        score += pts

    # ---- novelty — up to 7 (never reuse the same source media in a project)
    ref = candidate.get("direct_url") or candidate.get("candidate_id") or ""
    used_sources = used_sources or set()
    if ref and ref not in used_sources:
        score += W_NOVELTY
        reasons.append("novel")
    else:
        reasons.append("already used")

    # ---- diversity — up to 5 for varying source site vs the last pick
    source = candidate.get("source") or candidate.get("scraper_id") or ""
    if last_source and source and source != last_source:
        score += W_DIVERSITY
        reasons.append("source diversity")
    elif not last_source:
        score += W_DIVERSITY

    # Band weights sum to exactly 100 and every band is capped at its own
    # weight, so the total cannot exceed 100 and no clipping is applied. The
    # old `min(100, score)` silently flattened every strong candidate onto
    # 100.0 and let the tie-break decide the pick.
    score = round(max(0.0, min(W_TOTAL, score)), 1)
    if unverified:
        reasons.append("unverified: " + ",".join(unverified))
    return score, reasons


# ------------------------------------------------------------------ ordering

def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def rank(candidates: list[dict], scene: dict, used_sources: set[str] | None = None,
         last_source: str | None = None, top_n: int = 5,
         diversity: bool = True, lambda_mult: float = 0.7) -> list[dict]:
    """Return candidates sorted by score, annotated with score/reasons.

    IDF is computed over the pool, then the list is diversified with MMR so a
    strong cluster of near-identical clips cannot occupy every slot.
    """
    terms = [str(k).strip().lower() for k in (scene.get("keywords") or [])]
    subj = str(scene.get("visual_subject") or "").strip().lower()
    if subj:
        terms.append(subj)
    idf = pool_idf(candidates, [t for t in terms if t])

    scored = []
    for cand in candidates:
        s, reasons = score_candidate(cand, scene, used_sources, last_source, idf)
        scored.append({**cand, "rank_score": s, "rank_reasons": reasons,
                       "rank_model": RANK_MODEL_VERSION})
    # Deterministic: score, then candidate_id. The previous tie-break was
    # ascending duration, which meant the SHORTEST clip won every tie — for a
    # music bed that is the shortest song, every time.
    scored.sort(key=lambda c: (-c["rank_score"], str(c.get("candidate_id") or "")))
    if top_n <= 0:
        return []
    if not diversity or len(scored) <= 2 or top_n == 1:
        return scored[:top_n]

    # MMR: relevance against the pool, penalised by similarity to what was
    # already picked. First pick is always the highest scorer, so this can
    # only diversify slots 2..n.
    token_sets = [_tokens(_candidate_text(c)) for c in scored]
    chosen: list[int] = [0]
    remaining = list(range(1, len(scored)))
    while remaining and len(chosen) < min(top_n, len(scored)):
        best_i, best_v = None, None
        for i in remaining:
            redundant = max(_jaccard(token_sets[i], token_sets[j]) for j in chosen)
            v = lambda_mult * scored[i]["rank_score"] - (1.0 - lambda_mult) * 100.0 * redundant
            if best_v is None or v > best_v:
                best_i, best_v = i, v
        if best_i is None:
            break
        chosen.append(best_i)
        remaining.remove(best_i)
    return [scored[i] for i in chosen]
