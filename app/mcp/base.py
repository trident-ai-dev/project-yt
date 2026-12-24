"""Scraper base class + candidate schema (spec §12/§18).

A scraper is a plugin implementing a small generic interface. Adding a
new scraper never requires touching the pipeline, ranking, dedup or
state code.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

CATEGORIES = ("stock", "sfx", "music")

HEALTH_STATUSES = ("unknown", "ok", "degraded", "broken")


def make_candidate(candidate_id: str, scraper_id: str, category: str, **fields) -> dict:
    base: dict[str, Any] = {
        "candidate_id": candidate_id,
        "scraper_id": scraper_id,
        "category": category,
        "source": "",
        "title": "",
        "description": "",
        "keywords": [],
        "tags": [],
        "type": "video",
        "duration": None,
        "width": None,
        "height": None,
        "aspect": None,
        "fps": None,
        "file_size": None,
        "page_url": "",
        "direct_url": "",
        "thumb_url": "",
        "author": "",
        "license": "",
        "format": "",
        "extra": {},
    }
    base.update(fields)
    if base["duration"] is not None:
        base["duration"] = round(float(base["duration"]), 3)
    if base["width"] and base["height"]:
        base["aspect"] = round(float(base["width"]) / float(base["height"]), 4)
    base["keywords"] = [str(k).strip().lower() for k in (base["keywords"] or []) if str(k).strip()]
    base["tags"] = [str(t).strip().lower() for t in (base["tags"] or []) if str(t).strip()]
    return base


# Fields whose absence makes a candidate much less useful. Ranked, because
# losing the download URL is fatal while losing a thumbnail is not.
_CORE_FIELDS = ("direct_url", "title", "duration")
_SOFT_FIELDS = ("keywords",)

# Plausible ranges, and deliberately loose at the bottom.

# The failure this exists to catch is a UNIT error, and a unit error makes a
# value 1000x too LARGE: Openverse reported milliseconds as seconds, so a
# 7-second gate became 7337 "seconds". That is what the upper bound catches.
# The lower bound only has to exclude outright garbage — a floor tight enough
# to be meaningful would raise false positives, because Openverse's audio
# endpoint does not separate music from sound effects and legitimately returns
# 3-second items to a music query.
_PLAUSIBLE = {
    "sfx":   (0.15, 600.0),
    "music": (0.15, 3600.0),
    "stock": (0.5, 3600.0),
}
_MAX_PIXEL_DIM = 8192


def audit_candidates(candidates: list[dict]) -> dict:
    """Measure how USABLE a result set is, not merely how long it is.

    Every HTML scraper's health check used to report "reachable, N parsed" by
    counting markup occurrences — freesound counted `class="bw-player"` and
    never ran its own parser. So a parser could silently stop extracting
    durations and titles, the health check would still say ok, and the healer
    would see nothing wrong. Both freesound and mixkit were in exactly that
    state.

    Returns {"n", "richness", "missing", "implausible"} where richness is the
    fraction of core+soft fields actually populated across the set. A scraper
    that returns 15 candidates with only URLs scores ~0.33, not 1.0.
    """
    n = len(candidates)
    if not n:
        return {"n": 0, "richness": 0.0, "missing": {}, "implausible": []}
    fields = _CORE_FIELDS + _SOFT_FIELDS
    missing = {f: 0 for f in fields}
    implausible: list[str] = []
    for c in candidates:
        for f in fields:
            v = c.get(f)
            if v is None or v == "" or v == []:
                missing[f] += 1
        cat = str(c.get("category") or "").lower()
        dur = c.get("duration")
        lo, hi = _PLAUSIBLE.get("music" if cat == "music" else cat,
                                _PLAUSIBLE["stock"])
        if dur is not None and not (lo <= float(dur) <= hi):
            implausible.append(
                "%s duration %.1fs outside %.2g-%.0fs" % (
                    c.get("candidate_id") or "?", float(dur), lo, hi))
        for dim in ("width", "height"):
            v = c.get(dim)
            if v and int(v) > _MAX_PIXEL_DIM:
                implausible.append("%s %s=%s" % (c.get("candidate_id") or "?", dim, v))
    filled = sum(n - missing[f] for f in fields)
    return {
        "n": n,
        "richness": round(filled / (n * len(fields)), 3),
        "missing": {k: v for k, v in missing.items() if v},
        "implausible": implausible[:8],
    }


class BaseScraper(ABC):
    """Generic media-discovery scraper interface."""

    # subclasses override:
    id: str = "scraper"
    name: str = "Scraper"
    category: str = "stock"          # stock | sfx | music
    is_synthetic: bool = False       # generates media locally (demo/testing)
    requires_network: bool = True

    def __init__(self) -> None:
        if self.category not in CATEGORIES:
            raise ValueError(f"bad scraper category {self.category}")

    @abstractmethod
    def search(self, query: str, opts: dict | None = None) -> list[dict]:
        """Return normalized candidate dicts for a query. Never raise for
        transient issues: return [] and report via health()."""

    def search_url(self, query: str) -> str | None:
        """The URL `search()` uses for a query. Optional — enables the
        self-healing engine's parser-drift rescue for this scraper."""
        return None

    def health(self) -> dict:
        """{status: ok|degraded|broken|unknown, message: str}"""
        return {"status": "unknown", "message": "not tested"}

    def parsed_health(self, query: str, label: str,
                      min_richness: float = 0.5) -> dict:
        """Health by actually running the parser, then auditing the output.

        Every HTML scraper used to report health by counting markup
        occurrences — freesound counted `class="bw-player"` and never invoked
        its own parser. So the health check said "reachable, 15 sounds parsed"
        while the parser was returning 15 candidates with empty titles and
        null durations, and the healer had nothing to act on. Running the real
        parser and measuring field completeness is the only check that can
        actually fail when parsing breaks.

        Costs one extra request per health probe, which is the point: a health
        check that cannot fail is not a health check.
        """
        try:
            items = self.search(query) or []
        except Exception as exc:                      # network, blocked, 5xx
            return {"status": "degraded", "message": str(exc)[:200],
                    "error": str(exc)[:200]}
        audit = audit_candidates(items)
        if not items:
            return {"status": "degraded",
                    "message": f"reachable, but 0 {label} parsed",
                    "error": "empty parse"}
        if audit["richness"] < min_richness:
            miss = ", ".join("%s missing in %d" % (k, v)
                             for k, v in sorted(audit["missing"].items()))
            return {"status": "degraded",
                    "message": ("reachable, %d %s parsed but only %.0f%% of "
                                "fields populated (%s)"
                                % (audit["n"], label,
                                   audit["richness"] * 100, miss)),
                    "error": "sparse parse"}
        if audit["implausible"]:
            return {"status": "degraded",
                    "message": ("reachable, %d %s parsed but %d have "
                                "implausible field values (%s)"
                                % (audit["n"], label,
                                   len(audit["implausible"]),
                                   audit["implausible"][0])),
                    "error": "implausible values"}
        return {"status": "ok",
                "message": ("reachable, %d %s parsed (%.0f%% fields populated)"
                            % (audit["n"], label, audit["richness"] * 100))}

    def download(self, candidate: dict, dest: str, opts: dict | None = None) -> dict:
        """Download/generate the selected asset into `dest`. Returns file info."""
        raise NotImplementedError(f"{self.id} cannot download candidates")

    def describe(self) -> dict:
        return {"id": self.id, "name": self.name, "category": self.category,
                "synthetic": self.is_synthetic, "network": self.requires_network}
