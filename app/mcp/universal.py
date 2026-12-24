"""Universal yt-dlp source, exposed as three registry scrapers.

One engine, three categories. Replaces the per-site stock scrapers: search
fans out across every licensed library and open archive in parallel, ranks,
and downloads from anywhere yt-dlp can reach.

    stock  -> UniversalStockScraper   (licensed libraries + archives only)
    sfx    -> UniversalSfxScraper     (+ platforms, per project rule)
    music  -> UniversalMusicScraper   (+ platforms, per project rule)
"""
from __future__ import annotations

import hashlib
import logging

from .base import BaseScraper, make_candidate
from .universal_source import UniversalSource

logger = logging.getLogger("mcp.universal")

_shared: UniversalSource | None = None


def engine() -> UniversalSource:
    """One shared engine - it is stateless and thread-safe."""
    global _shared
    if _shared is None:
        _shared = UniversalSource()
    return _shared


class UniversalBase(BaseScraper):
    """Adapts UniversalSource.find/acquire to the BaseScraper contract."""

    name = "Universal"
    category = "stock"
    id = "universal"
    kind = "video"

    def __init__(self) -> None:
        super().__init__()
        self._engine = engine()

    # ---- discovery ----
    def search_url(self, query: str) -> str | None:
        hits = self._engine.find(query, kind=self.kind, limit=1)
        return hits[0].url if hits else None

    def search(self, query: str, opts: dict | None = None) -> list[dict]:
        opts = opts or {}
        requested = max(1, int(opts.get("limit") or 8))
        # Acquisition asks the registry for a large candidate pool (24 by
        # default), but forwarding that whole number into UniversalSource
        # makes every real Pexels/Pixabay wave do much more metadata work than
        # the pre-download gate can use. On Android the extra breadth pushed
        # the universal scraper past the registry's ~30s pool deadline, so the
        # registry returned ZERO results even though Pexels had live matches.
        # Keep a rich but bounded discovery pool; the ranker/prerate stage only
        # needs alternatives, not dozens of fully-enriched results.
        limit = min(requested, 12)
        per_source = min(max(8, limit), 12)
        try:
            hits = self._engine.find(query, kind=self.kind, limit=limit,
                                     per_source=per_source)
        except Exception as exc:                    # never break a run
            logger.warning("%s search failed: %s", self.id, exc)
            return []
        out = []
        for i, h in enumerate(hits):
            cid = hashlib.sha256(h.url.encode("utf-8")).hexdigest()[:16]
            out.append(make_candidate(
                cid, self.id, self.category,
                url=h.url,
                page_url=h.url,
                # _download_candidate reads cand["direct_url"]; make_candidate
                # defaults it to "" and this adapter never set it, so every
                # candidate raised "has no direct URL" at download time even
                # though search and ranking had succeeded.
                direct_url=h.url,
                title=h.title or query,
                description=h.description,
                keywords=[query],
                tags=h.tags,
                duration=h.duration,
                width=h.width,
                height=h.height,
                sample_rate=h.sample_rate,
                channels=h.channels,
                bitrate_kbps=h.bitrate_kbps,
                file_size=None,
                source=h.source,
                uploader=h.uploader,
                license=h.license,
                rank=h.rank,
                query=query,
                position=i,
            ))
        return out

    # ---- acquisition ----
    def download(self, candidate: dict, dest: str,
                 opts: dict | None = None) -> dict:
        opts = opts or {}
        hit = {
            "url": candidate.get("url") or candidate.get("page_url") or "",
            "source": candidate.get("source") or self.id,
            "kind": self.kind,
            "title": candidate.get("title") or "",
            "origin": candidate.get("candidate_id") or "",
        }
        if not hit["url"]:
            return {"ok": False, "error": "no url on candidate"}
        path = self._engine.acquire(
            hit,
            dest,
            max_height=int(opts.get("max_height") or 1080),
            max_bytes=(int(opts["max_download_mb"]) * 1024 * 1024
                       if opts.get("max_download_mb") is not None else None),
            max_seconds=(float(opts["max_duration_s"])
                         if opts.get("max_duration_s") is not None else None))
        if not path:
            return {"ok": False, "error": "yt-dlp download failed"}
        if self.kind in ("sfx", "music") and opts.get("verify_audio", True):
            from ..media import ffmpeg
            check = ffmpeg.verify_audio_asset(
                str(path), analyse_seconds=float(opts.get("verify_audio_seconds") or 5.0))
            if not check.get("ok"):
                try:
                    from . import healer
                    healer.media_failure(candidate.get("source") or self.id,
                                         self.category,
                                         "audio playback check failed: " +
                                         "; ".join(check.get("reasons") or ["unknown"]),
                                         phase="download")
                except Exception as _heal_exc:
                    logger.debug("audio download healer failure: %s", _heal_exc)
                try:
                    import os
                    os.remove(path)
                except OSError:
                    pass
                return {"ok": False,
                        "error": "audio playback check failed: " +
                                 "; ".join(check.get("reasons") or ["unknown"])}
        return {"ok": True, "path": path}

    def describe(self) -> dict:
        return {"id": self.id, "name": self.name, "category": self.category,
                "engine": "yt-dlp", "kind": self.kind}


class UniversalStockScraper(UniversalBase):
    name = "Universal Stock"
    category = "stock"
    id = "universal_stock"
    kind = "video"


class UniversalSfxScraper(UniversalBase):
    name = "Universal SFX"
    category = "sfx"
    id = "universal_sfx"
    kind = "sfx"


class UniversalMusicScraper(UniversalBase):
    name = "Universal Music"
    category = "music"
    id = "universal_music"
    kind = "music"
