"""Candidate normalization, deduplication and technical filtering.

All scrapers output candidates that are normalized to ONE common schema;
ranking is centralized here — scrapers never invent their own ranking.
"""
from __future__ import annotations

import re
from typing import Any

from ..ids import clip_id, digest
from . import audio_styles
from .base import make_candidate

_KEY_STOP = set("""the a an of and or in on for with to by from at as is are was were
video videos free stock footage hd 4k clip clips""".split())


def normalize(raw: dict, scraper_id: str, category: str, source: str) -> dict:
    """Normalize a raw scraper result into the common candidate schema."""
    ref = raw.get("direct_url") or raw.get("page_url") or f"{scraper_id}:{raw.get('title', '')}"
    cid = raw.get("candidate_id") or clip_id(f"{scraper_id}|{ref}")
    cand = make_candidate(
        cid, scraper_id, category,
        source=source,
        title=str(raw.get("title") or "").strip(),
        description=str(raw.get("description") or "").strip(),
        keywords=[str(k) for k in (raw.get("keywords") or raw.get("tags") or [])],
        tags=[str(t) for t in (raw.get("tags") or [])],
        type=raw.get("type") or ("audio" if category in ("sfx", "music") else "video"),
        duration=raw.get("duration"),
        width=raw.get("width"), height=raw.get("height"),
        fps=raw.get("fps"), file_size=raw.get("file_size"),
        page_url=str(raw.get("page_url") or ""),
        direct_url=str(raw.get("direct_url") or ""),
        thumb_url=str(raw.get("thumb_url") or ""),
        author=str(raw.get("author") or ""),
        license=str(raw.get("license") or ""),
        format=str(raw.get("format") or ""),
        extra=raw.get("extra") or {},
    )
    # derive keywords from title words as a light fallback
    if not cand["keywords"] and cand["title"]:
        tokens = [t.lower() for t in re.split(r"[^a-zA-Z0-9]+", cand["title"])
                  if len(t) > 2 and t.lower() not in _KEY_STOP]
        cand["keywords"] = tokens[:8]
    return cand


def deduplicate(candidates: list[dict]) -> tuple[list[dict], list[dict]]:
    """Remove exact and near-duplicate candidates.

    Returns (kept, removed). Removed entries carry a `dedup_of` id.
    """
    seen_ids: set[str] = set()
    seen_sigs: dict[str, str] = {}
    seen_content: dict[str, str] = {}
    kept: list[dict] = []
    removed: list[dict] = []
    for cand in candidates:
        cid = cand.get("candidate_id") or clip_id(cand.get("direct_url") or cand.get("title") or "x")
        sig = _signature(cand)
        csig = _content_signature(cand)
        if cid in seen_ids:
            removed.append({**cand, "dedup_of": cid})
            continue
        if sig in seen_sigs:
            removed.append({**cand, "dedup_of": seen_sigs[sig]})
            continue
        if csig and csig in seen_content:
            removed.append({**cand, "dedup_of": seen_content[csig],
                            "dedup_reason": "same title+duration+size as another source"})
            continue
        seen_ids.add(cid)
        seen_sigs[sig] = cid
        if csig:
            seen_content[csig] = cid
        kept.append(cand)
    return kept, removed


def _signature(cand: dict) -> str:
    title = re.sub(r"[^a-z0-9]+", "", (cand.get("title") or "").lower())
    url = cand.get("direct_url") or ""
    if url:
        return "url:" + digest(url, 16)
    if title:
        return "title:" + title[:80]
    return "ref:" + digest(cand.get("page_url") or cand.get("candidate_id") or "x", 12)


def _content_signature(cand: dict) -> str | None:
    """A second, URL-independent signature.

    The primary signature keys on `direct_url`, so the same clip mirrored on
    two sites — different URL, same asset — sailed straight through dedup and
    both copies were ranked, and sometimes both were downloaded. Keying on
    normalised title + rounded duration + size bucket catches that without a
    perceptual hash: all three agreeing on two independent sources is very
    unlikely to be coincidence. Returns None when there is not enough
    information to say anything, so a thin record is never collapsed away.
    """
    title = re.sub(r"[^a-z0-9]+", "", (cand.get("title") or "").lower())
    dur = cand.get("duration")
    size = cand.get("file_size")
    if len(title) < 8 or not dur:
        return None
    bucket = ""
    if size:
        # round to 10 kB: a mirrored transcode differs slightly in byte count
        bucket = str(round(float(size), -4))
    return "content:" + digest(f"{title}|{round(float(dur), 1)}|{bucket}", 16)


def _bppf(cand: dict) -> float | None:
    """Bits per pixel per frame from metadata, or None."""
    size, w, h = cand.get("file_size"), cand.get("width"), cand.get("height")
    dur, fps = cand.get("duration"), cand.get("fps") or 30.0
    if not size or not w or not h or not dur or float(dur) <= 0:
        return None
    frames = float(dur) * float(fps)
    if frames <= 0:
        return None
    return (float(size) * 8.0) / (float(w) * float(h) * frames)


def technical_filter(candidates: list[dict], requirements: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Filter by technical requirements WITHOUT downloading anything.

    Returns (kept, rejected). Rejected entries carry a `reject_reason`.

    Two rules this function did not used to follow:

    * A check that could not run because the metadata is missing is recorded
      on the kept candidate as `unverified_checks`, not treated as passed.
      Several scrapers (coverr, nasa, vidsplay, wayback) publish no dimensions
      at all, and the old `if cand.get("width") and ...` guard silently turned
      the resolution floor off for exactly those sources. Generic imputation
      would be worse than admitting the gap.
    * Rejection is tiered. A hard failure (`hard: ` prefix) means the asset
      cannot be used at any setting. A soft one is recorded but the candidate
      is kept and left for the ranker to discount — so a slightly-short clip
      is no longer thrown out with the same verdict as a corrupt one.
    """
    req = requirements or {}
    min_dur = req.get("min_duration", 0.0)
    max_dur = req.get("max_duration", 120.0)
    min_w = req.get("min_width", 0)
    min_h = req.get("min_height", 0)
    aspect = req.get("aspect")            # e.g. 16/9
    aspect_tol = req.get("aspect_tolerance", 0.25)
    allow_photo = req.get("allow_photo", True)
    max_size_mb = req.get("max_size_mb", 0)
    # Source-bitrate floor. ~0.1 bppf is "good" for H.264-class material and
    # 0.2+ is "very good"; 0.02 catches only sources that are visibly mush.
    # Computed from metadata already in hand, so it costs no download.
    min_bppf = req.get("min_bppf", 0.02)
    min_sample_rate = req.get("min_sample_rate", 0)
    min_audio_kbps = req.get("min_audio_kbps", 0)
    soft_fail = req.get("soft_duration", False)

    kept, rejected = [], []
    for cand in candidates:
        reasons = []
        soft = []
        unverified = []
        is_audio = str(cand.get("type") or "").lower() == "audio" or \
            str(cand.get("category") or "").lower() in ("music", "sfx", "ambience")

        dur = cand.get("duration")
        if dur is None:
            unverified.append("duration")
        else:
            if dur < min_dur:
                msg = f"too short ({dur:.1f}s < {min_dur:.1f}s)"
                if soft_fail:
                    soft.append(msg)
                else:
                    reasons.append(msg)
            if dur > max_dur:
                reasons.append(f"too long ({dur:.1f}s > {max_dur:.1f}s)")
        if cand.get("type") == "photo" and not allow_photo:
            reasons.append("photos not allowed")

        if is_audio:
            # Style rejection, before any download. A "reject" tag means the
            # track is the wrong genre outright (comedy ukulele under a horror
            # narration is not recoverable by re-scoring); an "avoid" tag only
            # costs score later in the ranker.
            _verdict, _terms = audio_styles.tag_verdict(cand, req.get("audio_style"))
            if _verdict == "reject":
                reasons.append("hard: wrong genre for the '%s' style (%s)"
                               % (req.get("audio_style"), ", ".join(_terms[:4])))
            elif _verdict == "avoid":
                soft.append("off-style tags: " + ", ".join(_terms[:4]))
            sr = cand.get("sample_rate") or (cand.get("extra") or {}).get("sample_rate")
            if min_sample_rate and not sr:
                unverified.append("sample_rate")
            elif min_sample_rate and int(sr) < int(min_sample_rate):
                soft.append(f"sample rate {int(sr)}Hz < {int(min_sample_rate)}Hz")
            if min_audio_kbps:
                if cand.get("file_size") and dur:
                    kbps = float(cand["file_size"]) * 8.0 / (float(dur) * 1000.0)
                    if kbps < float(min_audio_kbps):
                        soft.append(f"audio bitrate {kbps:.0f}kbps < {min_audio_kbps}kbps")
                else:
                    unverified.append("audio_bitrate")
        else:
            if min_w and not cand.get("width"):
                unverified.append("width")
            elif min_w and cand["width"] < min_w:
                reasons.append(f"width {cand['width']} < {min_w}")
            if min_h and not cand.get("height"):
                unverified.append("height")
            elif min_h and cand["height"] < min_h:
                reasons.append(f"height {cand['height']} < {min_h}")
            if aspect and cand.get("aspect"):
                if abs(cand["aspect"] - aspect) / aspect > aspect_tol:
                    reasons.append(f"aspect {cand['aspect']:.2f} != {aspect:.2f}")
            if min_bppf:
                b = _bppf(cand)
                if b is None:
                    unverified.append("bits_per_pixel_frame")
                elif b < float(min_bppf):
                    reasons.append(f"hard: source bitrate {b:.3f} bppf < {min_bppf} "
                                   "(unwatchable at any resolution)")

        if max_size_mb and cand.get("file_size") and cand["file_size"] > max_size_mb * 1024 * 1024:
            reasons.append("file too large")

        if reasons:
            rejected.append({**cand, "reject_reason": "; ".join(reasons),
                             "reject_severity": "hard"})
        else:
            entry = dict(cand)
            if soft:
                entry["soft_warnings"] = soft
            if unverified:
                entry["unverified_checks"] = unverified
            kept.append(entry)
    return kept, rejected


def summary(candidates: list[dict]) -> dict[str, Any]:
    sources: dict[str, int] = {}
    for c in candidates:
        sources[c.get("source") or c.get("scraper_id") or "?"] = sources.get(c.get("source") or c.get("scraper_id") or "?", 0) + 1
    with_dur = [c for c in candidates if c.get("duration")]
    return {
        "count": len(candidates),
        "sources": sources,
        "min_duration": min((c["duration"] for c in with_dur), default=None),
        "max_duration": max((c["duration"] for c in with_dur), default=None),
    }
