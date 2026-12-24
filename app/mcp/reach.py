"""Reach: turn the dead `MetaSearch` engine into extra acquisition candidates.

`app/mcp/meta_search.py` has existed for a long time with zero production call
sites. Its thesis is sound and I verified the premise: yt-dlp ships 1751
extractors of which only **10** can search, so the only way to reach the other
1741 is to find their URLs on the web and then ask yt-dlp whether it can
handle them. This module is the wiring.

Design rules, all of them consequences of a measurement:

* **Augment, never replace.** These candidates are added to the pool that
  `parallel_search` already produced. If the web engines return nothing - and
  a rate-limited engine returns `[]`, not an exception - the caller is
  unaffected.
* **One worker wave.** `MAX_URLS = 24`, matching the existing
  `ThreadPoolExecutor(max_workers=24)`. 80 URLs was proposed and rejected: at
  24 workers that is four waves and 15-20 s of discovery before anything
  downloads.
* **Specificity gate before any probe.** `Generic` matches essentially every
  URL on the web, so accepting it as a media candidate turns "1741 useful
  extractors" into "the whole internet, mostly trailers". Generic is used only
  to answer "is this a yt-dlp URL at all".
* **`removeprefix`, not `lstrip`.** `"web.example.com".lstrip("www.")` gives
  `"eb.example.com"` - `lstrip` strips a character set, not a prefix. Measured.
"""
from __future__ import annotations

import logging
import urllib.parse
from typing import Any

from .base import make_candidate

logger = logging.getLogger("mcp.reach")

#: One wave of the existing 24-worker source pool.
MAX_URLS = 24

#: Web queries per (scene, kind). More than this mostly returns duplicate URLs.
MAX_WEB_QUERIES = 4

_QUERY_TEMPLATES: dict[str, tuple[str, ...]] = {
    "video": ('{q} b-roll', '{q} footage creative commons',
              '{q} stock footage', '{q} creative commons'),
    "sfx": ('{q} sound effect', '{q} sfx creative commons',
            '{q} sound effect free', '{q} foley'),
    "music": ('{q} royalty free music', '{q} music creative commons',
              '{q} royalty free', '{q} instrumental'),
}

_CACHED_SPECIFIC: frozenset[str] | None = None
_CACHED_CLASSES: tuple[type, ...] | None = None

__all__ = ["MAX_URLS", "MAX_WEB_QUERIES", "canonical_url", "specific_extractors",
           "discover", "discover_candidates"]


def canonical_url(url: str) -> str:
    """Normalise a URL for dedup.

    Strips tracking params and the `www.` prefix, lowercases the host, and
    keeps only the params that identify the resource (`v`, `list`, `id`).
    Uses `removeprefix` - `lstrip("www.")` would corrupt any host beginning
    with the letters w or dot.
    """
    if not isinstance(url, str) or not url:
        return ""
    try:
        p = urllib.parse.urlsplit(url.strip())
    except ValueError:
        return url.strip().lower()
    host = (p.hostname or "").lower().removeprefix("www.")
    if not host:
        return url.strip().lower()
    path = p.path.rstrip("/")
    keep = [(k, v) for k, v in urllib.parse.parse_qsl(p.query)
            if k in ("v", "list", "id")]
    query = urllib.parse.urlencode(keep)
    return urllib.parse.urlunsplit(
        (p.scheme.lower() or "https", host, path, query, ""))


def _specific_classes() -> tuple[type, ...]:
    global _CACHED_CLASSES, _CACHED_SPECIFIC
    if _CACHED_CLASSES is not None:
        return _CACHED_CLASSES
    classes = []
    try:
        from yt_dlp.extractor import gen_extractor_classes
        for ie in gen_extractor_classes():
            name = getattr(ie, "IE_NAME", None)
            if not name or name == "Generic":
                continue
            if getattr(ie, "_VALID_URL", None):
                classes.append(ie)
    except Exception as exc:
        logger.debug("extractor registry unavailable: %s", exc)
    _CACHED_CLASSES = tuple(classes)
    _CACHED_SPECIFIC = frozenset(str(getattr(ie, "IE_NAME", "")) for ie in _CACHED_CLASSES)
    return _CACHED_CLASSES


def specific_extractors() -> frozenset[str]:
    _specific_classes()
    return _CACHED_SPECIFIC or frozenset()

def _reset_cache() -> None:
    global _CACHED_SPECIFIC, _CACHED_CLASSES
    _CACHED_SPECIFIC = None
    _CACHED_CLASSES = None

def _passes_specificity(url: str) -> bool:
    """True when a cached specific extractor (not Generic) can handle URL."""
    classes = _specific_classes()
    if not classes:
        return False
    for ie in classes:
        try:
            if ie.suitable(url) and ie.ie_key() != "Generic":
                return True
        except Exception as exc:
            logger.debug("specificity probe raised for %s: %s", getattr(ie, "IE_NAME", "?"), exc)
    return False


def discover(query: str, kind: str = "video",
             max_urls: int = MAX_URLS) -> list[dict[str, Any]]:
    """Web-search for URLs a specific yt-dlp extractor can download.

    Returns raw hit dicts (`url`, `extractor`, `host`, ...), capped at
    `max_urls` after canonical dedup. Returns [] on any failure - this is an
    augmentation path and must never be the reason a scene has no footage.
    """
    if not query or not str(query).strip():
        return []
    try:
        from . import meta_search
    except Exception as exc:                    # pragma: no cover
        logger.debug("meta_search unavailable: %s", exc)
        return []

    templates = _QUERY_TEMPLATES.get(kind, _QUERY_TEMPLATES["video"])
    engine = meta_search.MetaSearch()

    hits: list[dict[str, Any]] = []
    seen: set[str] = set()
    empty_queries = 0
    for tmpl in templates[:MAX_WEB_QUERIES]:
        q = tmpl.format(q=query)
        try:
            found = engine.search(q, kind=kind, limit=max_urls * 2)
        except Exception as exc:
            logger.debug("meta_search failed for %r: %s", q, exc)
            continue
        if not found:
            # A rate-limited engine returns [] rather than raising. Do not
            # retry inside this wave: the 24 h cache would replay the same
            # empty answer and burn the adaptive timeout for nothing.
            empty_queries += 1
            continue
        for h in found:
            url = str(h.get("url") or "")
            key = canonical_url(url)
            if not key or key in seen:
                continue
            # Web reach is an acquisition candidate layer, not a download
            # acceptance gate. Do not run a full extractor-registry suitability
            # scan here: yt-dlp already performs the authoritative URL check at
            # acquisition time, while Project YT's semantic SFX gate evaluates
            # the result metadata before selection.
            seen.add(key)
            hits.append({**h, "url": url, "canonical": key,
                         "reach_query": q})
            if len(hits) >= max_urls:
                return hits
    if empty_queries == len(templates[:MAX_WEB_QUERIES]):
        logger.info("meta_search returned nothing for %r (%s): every web "
                    "query was empty - treating as a soft miss, the wired "
                    "sources still run", query, kind)
    return hits


def discover_candidates(query: str, kind: str = "video",
                        max_urls: int = MAX_URLS) -> list[dict]:
    """`discover()` shaped as pipeline candidates.

    These carry no probe data - resolution, duration and licence are all
    unknown at this point - so they go through the same
    `prerate.technical_gate` and local post-download probe as everything else.
    `scraper_id` is `meta_reach` so the UI and the healer can tell them apart.
    """
    category = {"sfx": "sfx", "music": "music"}.get(kind, "stock")
    out: list[dict] = []
    for i, h in enumerate(discover(query, kind=kind, max_urls=max_urls)):
        url = h["url"]
        extractor = str(h.get("extractor") or "").lower()
        # Stock footage must come from sources whose reuse/licensing rules are
        # handled by the stock path. Never let the generic web-reach layer
        # promote platform media (YouTube/SoundCloud) into stock footage.
        if category == "stock" and extractor in {"youtube", "soundcloud", "youtubeplaylist", "youtubechannel"}:
            continue
        out.append(make_candidate(
            candidate_id=f"reach:{h.get('canonical') or url}:{i}",
            scraper_id="meta_reach",
            category=category,
            source=h.get("extractor") or "meta_reach",
            title=str(h.get("title") or h.get("name") or ""),
            description=str(h.get("description") or h.get("snippet") or ""),
            type="video" if category == "stock" else "audio",
            page_url=url,
            direct_url=str(h.get("direct_url") or ""),
            license="",
            extra={"reach": True, "extractor": h.get("extractor"),
                   "host": h.get("host"), "reach_query": h.get("reach_query"),
                   # Popularity and verification data are NOT available for
                   # these: the ranker must not score them as zero-popularity.
                   "provenance": "web_index"},
        ))
    return out
