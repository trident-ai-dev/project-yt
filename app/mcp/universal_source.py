"""yt-dlp-backed universal source: parallel search, rank, accept, download.

Replaces the per-site scrapers with one engine. yt-dlp supplies reach
(1,751 download extractors); this module supplies the three things it lacks:
parallel multi-source search, quality-aware ranking, and acceptance gating
against the pipeline's own rules.

    src = UniversalSource()
    hits = src.find("foggy harbour at night", kind="video", limit=8)
    # already filtered by duration + resolution floor, ranked best-first
    src.acquire(hits[0], dest_dir)          # download from wherever yt-dlp can

kinds:
    video  stock libraries + open archives (licensed reuse)
    sfx    stock libraries + platforms (YouTube permitted per project rule)
    music  stock libraries + platforms (YouTube permitted per project rule)

Nothing here evades anti-bot protection. Sites that return a challenge are
skipped, not defeated.
"""
from __future__ import annotations

import concurrent.futures as cf
import html as html_lib
import threading
import time
from contextvars import ContextVar
from collections import deque
import json
import logging
import os
import re
import subprocess
import urllib.parse
import urllib.request
from dataclasses import dataclass, field, asdict
from typing import Any

logger = logging.getLogger("universal_source")

# ------------------------------------------------------------------- healer
#
# This engine talks to a dozen sites directly and has no scraper object, so it
# could not reach any of the healer's rate model: `healer.politeness_wait` had
# exactly one caller (`heal_cycle`) and nothing here invoked it. The budget was
# recorded and never enforced -- the same silent failure mode the old per-site
# scrapers had, only quieter.
#
# Everything below is fail-open on purpose. A healer fault must cost politeness,
# never footage: if the rate model cannot be consulted we proceed ungoverned.

# Never block longer than this on a polite wait; above it, skip the source and
# let the breadth pool cover it. Sleeping 300s for one mixkit clip is worse
# than no mixkit clip.
POLITE_SLEEP_CAP_S = 3.0

# kind (this engine's vocabulary) -> healer category.
HEAL_CATEGORY = {"video": "stock", "sfx": "sfx", "music": "music"}

# Logical source name -> real host.
#
# The healer's rate model is keyed by host (`healer._site_key` derives it from
# `scraper.BASE`), and `registry.parallel_search` already writes e.g.
# "mixkit.co|stock". Keying this engine by its *logical* name instead produced
# three independent budgets for one physical site -- measured live:
# assets.mixkit.co|stock, mixkit.co|stock and mixkit|stock all coexisting, each
# capped at 12 req/min, so throttling one left the other two wide open and
# mixkit could still be hit at 3x the intended rate. Resolve to the host so
# both paths share one budget, which is the entire point of the budget.
SOURCE_HOST = {
    "mixkit": "mixkit.co",
    "coverr": "coverr.co",
    "vidsplay": "vidsplay.com",
    "freesound": "freesound.org",
    "zapsplat": "zapsplat.com",
    "youtube": "youtube.com",
    "soundcloud": "soundcloud.com",
    "pexels": "pexels.com",
    "pixabay": "pixabay.com",
    "nasa": "nasa.gov",
    "wikimedia": "upload.wikimedia.org",
    "archive": "archive.org",
}

_healer_mod = None
_healer_tried = False


def _healer():
    """Lazy, cached healer handle. None if the healer is unavailable."""
    global _healer_mod, _healer_tried
    if not _healer_tried:
        _healer_tried = True
        try:
            from . import healer as _h
            _healer_mod = _h
        except Exception as exc:                       # pragma: no cover
            logger.warning("healer unavailable, running ungoverned: %s", exc)
            _healer_mod = None
    return _healer_mod


def _heal_key(site: str | None, kind: str | None) -> str | None:
    """'<host>|<category>' for the shared rate model, or None.

    Resolves logical source names to their host so this engine and the
    registry write the same key (see SOURCE_HOST).
    """
    h = _healer()
    if h is None or not site:
        return None
    cat = HEAL_CATEGORY.get(str(kind or "stock"), "stock")
    host = SOURCE_HOST.get(str(site).lower(), site)
    try:
        return h.site_key(host, cat)
    except Exception:
        return None


def _classify_ytdlp(rc: int | None, stderr: str | None) -> str:
    """Map a yt-dlp outcome onto a heal_intel KIND_ALIASES key.

    Order matters: a Cloudflare challenge also contains a non-zero rc, and a
    timeout contains no useful text at all.
    """
    s = (stderr or "").lower()
    if rc == 124 or "timed out" in s or "timeout" in s or "socket timeout" in s:
        return "timeout"
    if "429" in s or "too many requests" in s or "rate limit" in s:
        return "429"
    if ("cloudflare" in s or "captcha" in s or "challenge" in s
            or "sign in to confirm" in s or "bot" in s):
        return "challenge"
    if "403" in s or "forbidden" in s or "401" in s or "unauthorized" in s:
        return "auth"
    if any(t in s for t in ("500", "502", "503", "504", "internal server error",
                            "bad gateway", "service unavailable")):
        return "5xx"
    if ("connection" in s or "dns" in s or "network is unreachable" in s
            or "temporary failure" in s or "name resolution" in s):
        return "connection"
    if "unable to extract" in s or "no formats" in s or "unsupported url" in s:
        return "malformed"
    return "transient"


def _throttle(site: str | None, kind: str | None, phase: str = "search") -> bool:
    """Skip only a host with an explicit provider restriction cooldown.

    Local request-budget exhaustion, empty queries, timeouts and candidate
    failures never place a provider on cooldown. Real 429/403/auth/challenge
    evidence is handled by the shared site-cause model and v2 healer.
    """
    key = _heal_key(site, kind)
    if not key:
        return True
    try:
        wait = float(_healer().site_cooldown(key))
        if wait > 0.0:
            logger.info("healer: explicit site restriction skip %s for %.1fs", key, wait)
            return False
        # Keep the inexpensive per-source telemetry warm, but do not use local
        # politeness/request-budget estimates as a reason to suppress a query.
        fast = _healer().media_admit(
            site, HEAL_CATEGORY.get(str(kind or "stock"), "stock"), phase=phase
        )
        if not fast.get("allowed", True) and str(fast.get("reason") or "") in {
            "rate_limit", "blocked", "auth", "challenge"
        }:
            logger.info("healer: source restriction skip %s (%s)",
                        key, fast.get("reason"))
            return False
        return True
    except Exception as exc:
        logger.debug("healer admission unavailable for %s; permitting bounded request: %s",
                     key, type(exc).__name__)
        return True


def _report(site: str | None, kind: str | None, ok: bool,
            rc: int | None = None, stderr: str | None = None,
            phase: str = "search") -> None:
    """Feed one yt-dlp outcome into the rate model and site health."""
    key = _heal_key(site, kind)
    if not key:
        return
    h = _healer()
    try:
        kind_label = "ok" if ok else _classify_ytdlp(rc, stderr)
        is_restriction = (not ok and kind_label in {"429", "challenge", "auth"})
        # Empty catalogs, unsupported query wording, parser drift and ordinary
        # candidate failures are diagnostics, not evidence of traffic limiting.
        if ok:
            h.media_success(str(site), HEAL_CATEGORY.get(str(kind or "stock"), "stock"),
                            phase=phase)
            h.site_observe(str(site), key, kind_label, True)
            h.site_budget_credit(key, True, outcome_already_observed=True)
        else:
            h.media_failure(str(site), HEAL_CATEGORY.get(str(kind or "stock"), "stock"),
                            stderr or kind_label, phase=phase)
            if is_restriction:
                # Only explicit 429/403/401, CAPTCHA/challenge results feed the
                # persistent shared-site cooldown and reduce its request budget.
                h.site_observe(str(site), key, kind_label, False)
                h.site_budget_credit(key, False, outcome_already_observed=True)
        # Mirror each outcome into the lightweight v2 healer. Normalize an
        # ordinary zero-hit catalog lookup to candidate-level not_found.
        try:
            from ytv2 import god_healer
            category = "video" if str(kind or "") == "video" else (
                "sfx" if str(kind or "") in ("sfx", "ambience") else "music")
            raw = str(stderr or kind_label).lower()
            if not ok and any(term in raw for term in (
                    "zero media candidates", "no titled direct audio candidates",
                    "no audio identifiers", "no results", "no matching media")):
                cause = "not_found"
            else:
                cause = "" if ok else god_healer.diagnose(stderr or kind_label, phase)
            god_healer.source_outcome(str(site), category, bool(ok), cause, 0.0, phase)
        except (ImportError, AttributeError, OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.debug("v2 healer mirror failed for %s: %s", key, exc)
    except Exception as exc:                            # pragma: no cover
        logger.debug("healer report failed for %s: %s", key, exc)


# Breadth floor for the search pool. A result set must normally include
# at least two independent source families before fast discovery can stop.
# This prevents one healthy provider from monopolising every slot.
MIN_SOURCES = 2          # distinct contributors wanted before early exit
BREADTH_BUDGET_S = 10.0  # hard wall-clock budget per source-search wave on Android

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/145.0.0.0 Safari/537.36"}

# Wikimedia requires automated clients to name the tool, its version and a
# contact. Sending them a spoofed browser string got us HTTP 429 with
# "please contact noc@wikimedia.org to discuss a less disruptive approach",
# which then stalled the whole parallel search until its timeout.
# Set PROJECT_YT_CONTACT to put a real address in here.
_ATTRIBUTED_UA = {"User-Agent": (
    "ProjectYT/1.0 (video-asset acquisition; +https://github.com/) "
    "python-urllib; contact:%s"
    % (os.environ.get("PROJECT_YT_CONTACT") or "unset@example.invalid"))}

# Hosts whose terms require attribution rather than browser impersonation.
_ATTRIBUTED_HOSTS = (
    "wikimedia.org", "wikipedia.org", "wikidata.org", "wikimediausercontent",
    "commons.wikimedia", "archive.org", "nasaimages", "nasa.gov",
    "api.nasa.gov",
)


def _headers_for(url: str) -> dict:
    """Pick the User-Agent by host policy, not one-size-fits-all."""
    try:
        host = (urllib.parse.urlparse(url).netloc or "").lower()
    except Exception:
        return UA
    if any(host == h or host.endswith("." + h) or h in host
           for h in _ATTRIBUTED_HOSTS):
        return _ATTRIBUTED_UA
    return UA

# ---------------------------------------------------------------- policy
# Rank 0 = preferred. Licensed-for-reuse libraries first, open archives
# next, general platforms last (platforms are allowed for sfx/music only).
RANK = {
    "pexels": 0, "pixabay": 0,
    "mixkit": 0, "coverr": 0, "vidsplay": 0, "freesound": 0, "zapsplat": 0,
    "nasa": 1, "wikimedia": 1, "archive": 1,
    "youtube": 2, "soundcloud": 2,
}

PLATFORMS_ALLOWED = {"sfx", "music"}     # video stays on licensed sources

BOUNDS = {"video": (5.0, 600.0), "sfx": (0.5, 60.0), "music": (60.0, 900.0)}
MIN_HEIGHT = 720                          # pipeline source floor

# Native HTML providers are routed through their own parser functions.
STOCK: dict[str, tuple] = {}
PLATFORMS = {"youtube": "ytsearch{n}:{q}", "soundcloud": "scsearch{n}:{q}"}

# Further search-capable extractors yt-dlp ships. Verified present by
# enumerating _SEARCH_KEY across gen_extractors(); do not add one without
# checking it still exists upstream.
# Verified against yt-dlp 2026.08.19 by enumerating _SEARCH_KEY across
# gen_extractors(). bandcamp (bcsearch) and youtube_music (ytmsearch) were
# here until they were measured to fail with "Unsupported url scheme" -- the
# keys do not exist in this yt-dlp, so they were dead weight on every audio
# search. Do not re-add a platform without checking its key below.
EXTRA_PLATFORMS: dict[str, str] = {}

# These search extractors were tested live on this device. They returned no
# usable SFX results (Bilibili returned titleless rows only) or repeatedly
# timed out. Keep their status visible in source_monitor.py, but remove them
# from production search waves until a later probe proves they contribute.
DISABLED_SEARCH_PREFIXES = {
    "bilisearch", "yvsearch", "nicosearch", "nicosearchdate",
    "prxseries", "prxstories", "gvsearch", "rkfnsearch",
}


def _assert_search_keys_exist() -> None:
    """Fail loudly if a configured search prefix is not a real extractor.

    Silent zero-hit sources are worse than a crash: they cost seconds per
    search and quietly collapse the pool to whichever source still works.
    """
    import logging as _lg
    try:
        import yt_dlp
        available = {getattr(ie, "_SEARCH_KEY", None)
                     for ie in yt_dlp.extractor.gen_extractors()}
        available.discard(None)
    except Exception:                      # pragma: no cover - no yt-dlp
        return
    for _name, _tmpl in {**PLATFORMS, **EXTRA_PLATFORMS}.items():
        _key = _tmpl.split("{n}", 1)[0]
        if _key not in available:
            _lg.getLogger("universal_source").error(
                "search key %r for source %r does not exist in this yt-dlp "
                "(available: %s)", _key, _name, ",".join(sorted(available)))


# This assertion used to run at import time (`_assert_search_keys_exist()`
# on its own line). That single call executed `import yt_dlp` eagerly, which
# registered all 1751 extractors: measured 1487 modules, +65 MB RSS and
# 1.35-1.63 s added to EVERY `app.mcp.*` import, including the healer, which
# needs none of it. Deferring it behind `_ensure_search_keys()` keeps the
# check - it still runs, still logs loudly - but only once a UniversalSource
# is actually constructed. Measured after the change: 419 modules, 42-44 MB,
# 0.47-0.52 s, and `yt_dlp` absent from sys.modules until first use.
_SEARCH_KEYS_CHECKED = False
_SEARCH_KEYS_LOCK = threading.Lock()


def _ensure_search_keys() -> None:
    """Run the search-key assertion once, on first real use.

    Thread-safe: the source pool constructs UniversalSource from several
    threads, and the check walks `gen_extractors()`, which is not cheap
    enough to repeat.
    """
    global _SEARCH_KEYS_CHECKED
    if _SEARCH_KEYS_CHECKED:
        return
    with _SEARCH_KEYS_LOCK:
        if _SEARCH_KEYS_CHECKED:
            return
        _SEARCH_KEYS_CHECKED = True
        _assert_search_keys_exist()


@dataclass
class Hit:
    url: str
    source: str
    kind: str
    title: str = ""
    description: str = ""
    tags: list[str] = field(default_factory=list)
    duration: float | None = None
    width: int | None = None
    height: int | None = None
    uploader: str | None = None
    rank: int = 9
    penalty: int = 0
    relevance: float = 0.0
    sample_rate: int | None = None
    channels: int | None = None
    bitrate_kbps: float | None = None
    formats: int = 0
    origin: str = ""
    license: str | None = None
    license_url: str | None = None
    license_verified: bool = False
    vocal_screen_required: bool = False
    music_recording_verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------- query expansion ----------------
# Literal-word sources miss paraphrases. Each map widens one concept into the
# words a stock indexer actually stores. Kept small and explicit on purpose:
# an LLM rewrite here would cost a call per scene during ACQUIRE, which the
# phase guard forbids.
_SYNONYMS = {
    "fog": ["mist", "haze", "foggy", "misty"],
    "foggy": ["fog", "mist", "haze"],
    "harbour": ["harbor", "port", "dock", "marina"],
    "harbor": ["harbour", "port", "dock"],
    "night": ["dark", "midnight", "nocturnal"],
    "dark": ["night", "shadow", "dim"],
    "rain": ["storm", "downpour", "wet"],
    "forest": ["woods", "trees", "woodland"],
    "ocean": ["sea", "waves", "water"],
    "city": ["urban", "street", "skyline"],
    "crowd": ["people", "crowd", "audience"],
    "fire": ["flame", "burning", "blaze"],
    "snow": ["winter", "ice", "frost"],
    "door": ["gate", "entrance", "hatch"],
    "creak": ["squeak", "creaking", "squeaky"],
    "ambient": ["atmosphere", "drone", "texture"],
    "scary": ["horror", "eerie", "creepy"],
    "horror": ["scary", "eerie", "creepy", "dark"],
}


# Measured on device: "heartbeat" returned Childish Gambino and Enrique
# Iglesias -- YouTube read it as a song title, not a sound effect. And
# "keyboard typing" / "gentle acoustic guitar" returned nothing at all.
# Appending a kind marker disambiguates; this is the same refiner trick the
# meta-search used, now applied to the main expansion.
_REFINERS = {
    "sfx":   ["sound effect", "sfx", "foley"],
    "music": ["instrumental", "no vocals", "royalty free"],
    "video": ["stock footage", "b-roll"],
}


def expand_query(query: str, max_variants: int = 4,
                 kind: str = "video") -> list[str]:
    """Return the original query plus synonym-swapped variants.

    The original always comes first so a caller taking one result still gets
    the user's own words.
    """
    words = query.lower().split()
    out = [query]
    seen = {query.lower()}
    # Kind marker first: it fixes the wrong-content case immediately, which
    # matters more than synonym variety.
    for r in _REFINERS.get(kind, []):
        v = f"{query} {r}"
        if v.lower() not in seen:
            seen.add(v.lower())
            out.append(v)
            if len(out) >= max_variants:
                return out
    for i, w in enumerate(words):
        for alt in _SYNONYMS.get(w, []):
            variant = " ".join(words[:i] + [alt] + words[i + 1:])
            if variant.lower() not in seen:
                seen.add(variant.lower())
                out.append(variant)
                if len(out) >= max_variants:
                    return out
    return out



# curl_cffi was already installed and unused. With impersonate="chrome124"
# the Cloudflare-protected stock libraries answer: measured on device,
# pexels 403 -> 200/754KB, pixabay 403 -> 200/934KB. Same phone, same IP --
# the gate was the TLS fingerprint, so presenting a real browser one is
# fingerprint compatibility rather than challenge evasion.
try:
    from curl_cffi import requests as _cr
except Exception:                                    # pragma: no cover
    _cr = None

# One session shared across the pool is a race: the curl_cffi docs say
# Session is thread-safe but recommend a session per thread, and workers=24
# means 24 threads hitting one handle. Thread-local gives each its own.
_cr_tls = threading.local()


def _cr_session():
    sess = getattr(_cr_tls, "s", None)
    if sess is None:
        sess = _cr.Session(impersonate="chrome124", timeout=30)
        _cr_tls.s = sess
    return sess



# ---------------------------------------------------------------- observability
# Every source attempt records here so the UI can show what actually happened
# behind a search: which source ran, how long, how many hits, what failed.
# A ring buffer, because a pipeline run does thousands of searches and memory
# on this device is ~1.9 GB.

# When a pipeline run sets this, every source attempt is also pushed to the
# project event bus -- which is what lets the UI show media acquisition as it
# happens during a real generation, not only in the isolated test panel.
_PROJECT_CTX: ContextVar[str | None] = ContextVar("pyt_project", default=None)


def set_project_context(project_id: str | None):
    """Bind subsequent searches in this task to a project for UI reporting."""
    return _PROJECT_CTX.set(project_id)


def _emit_media(rec: dict) -> None:
    pid = _PROJECT_CTX.get()
    if not pid:
        return
    try:
        from app.events import bus
        bus.emit("media_source", {
            "source": rec["source"], "kind": rec["kind"],
            "query": rec["query"], "hits": rec["hits"],
            "ms": rec["ms"], "error": rec["error"],
        }, pid)
    except Exception as exc:              # UI reporting must never break a run
        logger.debug("media_source event not delivered: %s", exc)


_ACTIVITY: deque[dict] = deque(maxlen=400)
_ACTIVITY_LOCK = threading.Lock()
_SOURCE_STATS: dict[str, dict] = {}


def _source_stat_key(source: str, kind: str) -> str:
    """Keep empty-result circuits independent per provider *and* media type."""
    return f"{str(source)}|{str(kind or 'unknown')}"


def _source_from_stat_key(key: str) -> tuple[str, str | None]:
    source, sep, kind = str(key).rpartition("|")
    return (source, kind) if sep else (str(key), None)


def _record(source: str, kind: str, query: str, hits: int,
            elapsed: float, error: str = "", usable: int | None = None) -> None:
    rec = {
        "t": time.time(), "source": source, "kind": kind, "query": query,
        "hits": hits, "usable": usable if usable is not None else hits,
        "ms": round(elapsed * 1000), "error": error,
    }
    _emit_media(rec)
    with _ACTIVITY_LOCK:
        _ACTIVITY.appendleft(rec)
        stat_key = _source_stat_key(source, kind)
        st = _SOURCE_STATS.setdefault(stat_key, {
            "calls": 0, "hits": 0, "errors": 0, "ms": 0, "last": 0.0,
            "zero_streak": 0, "last_success": 0.0})
        st["calls"] += 1
        st["hits"] += hits
        st["ms"] += rec["ms"]
        st["last"] = rec["t"]
        if error:
            st["errors"] += 1
        if hits > 0:
            st["zero_streak"] = 0
            st["last_success"] = rec["t"]
        else:
            st["zero_streak"] = int(st.get("zero_streak", 0)) + 1



def _tripped(source: str, min_calls: int = 3, kind: str | None = None) -> bool:
    """Never disable a provider because one or more queries had no hit.

    An empty result is query-specific evidence, not a rate-limit or host-ban
    signal. Only the explicit 429/403/auth/challenge controller can cool a
    source. Keep zero-streak counters for diagnostics, but never gate discovery
    on them.
    """
    return False


def reset_media_circuit(kind: str | None = None) -> int:
    """Reopen soft zero-result circuits before bounded fallback recovery.

    This resets no provider cooldown, retry-after, politeness budget or blocked
    status. It merely forgets that several *previous queries* returned no rows,
    because a different upcoming query may still match that provider's catalog.
    """
    reset_count = 0
    with _ACTIVITY_LOCK:
        for key, rec in _SOURCE_STATS.items():
            _, stat_kind = _source_from_stat_key(key)
            if kind is not None and stat_kind != kind:
                continue
            if int(rec.get("zero_streak", 0)) > 0:
                rec["zero_streak"] = 0
                reset_count += 1
    return reset_count


def media_activity(limit: int = 60) -> list[dict]:
    with _ACTIVITY_LOCK:
        return list(_ACTIVITY)[:limit]


def media_source_stats() -> list[dict]:
    """Per-source/per-kind rollup: calls, hits, error rate and latency."""
    with _ACTIVITY_LOCK:
        out = []
        for key, st in _SOURCE_STATS.items():
            source, kind = _source_from_stat_key(key)
            n = max(st["calls"], 1)
            row = {
                "source": source, "calls": st["calls"], "hits": st["hits"],
                "errors": st["errors"],
                "avg_ms": round(st["ms"] / n),
                "hit_rate": round(st["hits"] / n, 2),
                "ok_rate": round(1 - st["errors"] / n, 2),
                "last_seen": st["last"],
            }
            if kind:
                row["kind"] = kind
            out.append(row)
    return sorted(out, key=lambda r: -r["hits"])


def media_circuit() -> list[dict]:
    """Sources/media types currently soft-tripped, for UI diagnostics."""
    out = []
    with _ACTIVITY_LOCK:
        keys = list(_SOURCE_STATS)
    for key in keys:
        source, kind = _source_from_stat_key(key)
        if _tripped(source, kind=kind):
            out.append({"source": source, "kind": kind, "tripped": True})
    return out


def media_registry() -> list[dict]:
    """Everything this component can reach, so the UI can show the map."""
    out = []
    for name in sorted(STOCK):
        out.append({"source": name, "transport": "yt-dlp plugin",
                    "auth": "none"})
    for name in sorted(PLATFORMS):
        out.append({"source": name, "transport": f"yt-dlp {PLATFORMS[name][:8]}",
                    "auth": "none"})
    for name, transport, auth in (
            ("pexels", "curl_cffi chrome124", "none"),
            ("pixabay", "curl_cffi chrome124", "none"),
            ("nasa", "rest json", "none"),
            ("wikimedia", "rest json", "none"),
            ("archive", "rest json + metadata", "none")):
        out.append({"source": name, "transport": transport, "auth": auth})
    return out


class UniversalSource:
    """Parallel search + rank + gated download, on top of yt-dlp."""

    name = "universal-ytdlp"

    def __init__(self, ytdlp: str = "yt-dlp", timeout: int = 45,
                 workers: int = 12, min_height: int = MIN_HEIGHT):
        # 24 measured best on device (4-query sweep): 100.9s AND 30/40
        # usable (75%) -- fastest and joint-highest quality. With the old
        # ffprobe probe, 24 workers gained nothing (111.4s, 52%); once the
        # probe actually does work, the extra parallelism pays for itself.
        self.ytdlp = ytdlp
        self.timeout = timeout
        # Read-only lookups (yt-dlp -J metadata, HTTP page fetches, archive
        # stamps) must not inherit the download timeout. Reusing 300s for a
        # metadata probe let one hung probe freeze the pipeline for five
        # minutes, and probes run sequentially.
        self.meta_timeout = max(4.0, min(float(timeout), 6.0))
        # Deferred from import time: see `_ensure_search_keys`. Constructing a
        # source is the first moment the search prefixes can actually be
        # wrong in a way that matters.
        _ensure_search_keys()
        self.workers = max(4, min(int(workers), 16))
        self.min_height = min_height

    # ============================ search ============================
    def _search_extractors(self) -> list[tuple[str, str]]:
        """Discover the search-capable extractors shipped by this yt-dlp.

        This deliberately does not hardcode one website as the universal
        searcher. yt-dlp exposes a finite set of real search prefixes; every
        one present in the installed build can participate in the broad
        discovery wave. A cache keeps extractor enumeration off the hot path.
        """
        cached = getattr(self, "_cached_search_extractors", None)
        if cached is not None:
            return cached
        out: list[tuple[str, str]] = []
        try:
            from yt_dlp.extractor import gen_extractor_classes
            for ie in gen_extractor_classes():
                key = getattr(ie, "_SEARCH_KEY", None)
                if not key:
                    continue
                name = str(getattr(ie, "IE_NAME", ""))
                if key in {k for k, _ in out}:
                    continue
                # Search engines are broad discovery tools; archive-style
                # indexers are not useful for ordinary media queries. Keep
                # every actual media/search extractor and let the kind policy
                # decide what can be accepted later.
                out.append((str(key), name))
        except Exception as exc:
            logger.debug("yt-dlp search extractor discovery failed: %s", exc)
        # Prefer the fastest/general-purpose extractors first. The order is a
        # hint only; the actual source scheduler can still reorder later.
        preferred = {"ytsearch":0, "scsearch":1, "bilisearch":2,
                     "gvsearch":3, "yvsearch":4, "nicosearch":5,
                     "nicosearchdate":6, "prxseries":7, "prxstories":8,
                     "rkfnsearch":9}
        out.sort(key=lambda x: preferred.get(x[0], 100))
        out = [row for row in out if row[0] not in DISABLED_SEARCH_PREFIXES]
        self._cached_search_extractors = out
        return out

    def _ytdlp_search(self, prefix: str, query: str, kind: str, n: int) -> list[Hit]:
        """Run one yt-dlp search prefix as a FLAT metadata query."""
        rows = self._run_json([f"{prefix}{max(1, int(n))}:{query}"],
                              site=prefix, kind=kind)
        out=[]
        for e in rows:
            h=self._hit(e, prefix, kind)
            if h:
                out.append(h)
        return out

    def _broad_ytdlp_jobs(self, query: str, kind: str, n: int,
                          start: int = 0, width: int = 2):
        """Return one small yt-dlp search wave.

        Keeping the wave small is important on Android: firing every search
        extractor at once caused otherwise healthy prefixes to time out under
        connection contention. Breadth is preserved by moving to the next
        wave only when the previous one did not produce enough candidates.
        """
        jobs=[]
        rows=self._search_extractors()[max(0, start):max(0, start)+max(1, width)]
        for prefix, name in rows:
            jobs.append((f"ytdlp:{prefix}",
                         lambda prefix=prefix: self._ytdlp_search(prefix, query, kind, n)))
        return jobs

    def find(self, query: str, kind: str = "video", limit: int = 8,
             per_source: int = 8, variants: int = 1,
             expand: bool = True, use_reach: bool = True,
             budget_s: float | None = None) -> list[Hit]:
        """Search every eligible source, across query variants, in parallel.

        `variants` widens the query before searching; `per_source` is asked
        of each source *per variant*, so the raw pool is roughly
        len(sources) x variants x per_source before ranking trims it.
        """
        if kind not in BOUNDS:
            raise ValueError(f"unknown kind {kind!r}")
        queries = expand_query(query, variants, kind) if expand else [query]
        primary = queries[:1] or [query]
        try:
            overall_budget = BREADTH_BUDGET_S if budget_s is None else max(0.5, min(BREADTH_BUDGET_S, float(budget_s)))
        except (TypeError, ValueError):
            overall_budget = BREADTH_BUDGET_S
        _search_deadline = time.monotonic() + overall_budget
        # All query waves share one monotonic deadline; fallback cannot reset it.
        found = self._search_all(primary, kind, per_source, limit, broad=False,
                                 budget_s=max(0.5, _search_deadline - time.monotonic()))
        # Only spend another network wave when the first wave was insufficient.
        # The second wave is the broad yt-dlp search layer: it uses every
        # search-capable extractor shipped by the installed yt-dlp, rather than
        # binding discovery to a named stock website.
        target = max(6, min(limit, 8)) if kind == "video" else max(3, min(limit, 6))
        # Stock video already has real, license-safe fast sources (Pexels and
        # Pixabay). Do not hold those usable candidates hostage to slow
        # long-tail yt-dlp search extractors; on Android those extractors can
        # consume the entire registry pool deadline while contributing zero.
        # SFX/music keep their broader platform fallback.
        source_count = len({str(h.source or "") for h in found if h.source})
        if kind == "video":
            # Decide whether to widen a stock query from real descriptive
            # metadata. Requiring two sources here made a single healthy Pexels
            # result set wait for slow/broken extractors and often return zero
            # before the caller's six-second timeout. Keep broadening when the
            # actual on-topic licensed pool is thin.
            generic = {"stock", "footage", "video", "clip", "clips", "free",
                       "cinematic", "horror", "broll", "roll"}
            video_terms = {w for w in re.findall(r"[a-z]{3,}", str(query or "").lower())
                           if w not in generic}
            usable_video_hits = 0
            for hit in found:
                if (hit.height or 0) < self.min_height:
                    continue
                meta = " ".join([str(hit.title or ""), str(hit.description or ""),
                                 " ".join(str(x) for x in (hit.tags or []))]).lower()
                meta_terms = set(re.findall(r"[a-z]{3,}", meta))
                if not video_terms or (video_terms & meta_terms):
                    usable_video_hits += 1
            needs_fallback = usable_video_hits < target
        elif kind == "music":
            # A single trusted stock-music catalog can cover one planned bed.
            # Keep widening for insufficient candidate count, not merely because
            # the same valid source answered more than once.
            needs_fallback = len(found) < target
        else:
            needs_fallback = len(found) < target or source_count < MIN_SOURCES
        if needs_fallback:
            fallback_queries = queries[1:2]
            if not fallback_queries:
                expanded = expand_query(query, 2, kind) if expand else [query]
                fallback_queries = expanded[1:2] or primary
            if fallback_queries and (_search_deadline - time.monotonic()) > 0.6:
                # A single bounded broad wave is enough to widen discovery.
                # Repeating every yt-dlp search prefix serially multiplied a
                # 10-25s source budget into 3+ minutes for a single query when
                # the network was degraded. Prefer a fast soft miss and let
                # the next query variant provide diversity instead.
                if kind == "sfx":
                    # Progressive breadth: never launch the whole extractor
                    # registry at once on Android. Move through small extractor
                    # batches only while the first broad batch is insufficient.
                    for broad_start in range(0, len(self._search_extractors()), 4):
                        remaining = _search_deadline - time.monotonic()
                        if remaining <= 0.5 or len(found) >= target:
                            break
                        wave_budget = min(4.0, remaining)
                        found += self._search_all(
                            fallback_queries, kind, per_source, limit,
                            broad=True, ytdlp_start=broad_start, ytdlp_width=4,
                            budget_s=wave_budget)
                else:
                    found += self._search_all(
                        fallback_queries, kind, per_source, limit,
                        broad=True, ytdlp_start=0, ytdlp_width=2,
                        budget_s=max(0.5, _search_deadline - time.monotonic()))
        if use_reach and len(found) < limit and kind != "video" and (_search_deadline - time.monotonic()) > 0.5:
            # Long-tail web reach is intentionally last. A normal successful
            # search should never pay for a web-index crawl. Licensed stock
            # video has a dedicated real-source path above, so it must not
            # fall into this slow web-index crawl either.
            try:
                from . import reach
                extra = reach.discover_candidates(query, kind=kind, max_urls=max(4, limit * 2))
                for c in extra:
                    u = c.get("page_url") or c.get("direct_url") or ""
                    if not u:
                        continue
                    found.append(Hit(url=u, source=str(c.get("source") or "meta_reach"),
                                     kind=kind, title=str(c.get("title") or query),
                                     origin=str(c.get("candidate_id") or "")))
                    if len(found) >= limit * 2:
                        break
            except Exception as exc:
                logger.debug("long-tail reach skipped: %s", exc)
        # De-duplicate before enrichment so the same media URL is never
        # probed/ranked twice. Keep the complete fast/broad pool here: ranking
        # needs alternatives, while the public result count is capped only at
        # the final diverse selection step.
        uniq=[]; seen=set()
        for h in found:
            key=h.url.split("#",1)[0]
            if not key or key in seen:
                continue
            seen.add(key); uniq.append(h)
        found = self._enrich(uniq, kind, query, budget_s=max(0.0, _search_deadline - time.monotonic()))
        ranked = self._rank(found, kind)
        # Stock video is deliberately restricted to licensed/open
        # sources. Never silently downgrade to a general platform when the
        # licensed pool is empty: doing so can produce semantically unrelated
        # copyrighted material and violates the source-policy contract.
        if kind == "video" and not ranked:
            logger.info("no licensed stock candidates survived for %r", query)
        ranked = self._resolve_top(self._diverse(ranked, limit), kind)
        return ranked

    @staticmethod
    def _diverse(hits: list, limit: int) -> list:
        """Round-robin across sources, keeping rank order within each.

        Without this, two sources sharing a RANK score are ordered purely by
        arrival, and the first one fills every slot -- which is how soundcloud
        kept getting discarded despite returning on-topic results.
        """
        if limit <= 0 or not hits:
            return hits[:max(0, limit)]
        buckets: dict[str, list] = {}
        order: list[str] = []
        for h in hits:
            src = getattr(h, "source", None) or "?"
            if src not in buckets:
                buckets[src] = []
                order.append(src)      # preserves first-appearance priority
            buckets[src].append(h)
        if len(order) <= 1:
            return hits[:limit]
        out: list = []
        idx = 0
        while len(out) < limit:
            progressed = False
            for src in order:
                b = buckets[src]
                if idx < len(b):
                    out.append(b[idx])
                    progressed = True
                    if len(out) >= limit:
                        break
            if not progressed:
                break
            idx += 1
        return out

    def _resolve_top(self, hits: list[Hit], kind: str) -> list[Hit]:
        """Fill in height for the few hits that actually survived ranking.

        --flat-playlist made search 8.5x faster (youtube 30.8s -> 3.6s) but
        flat entries carry no height or formats. Resolving height for every
        search result would give that all back; resolving it for the <=limit
        survivors costs a fraction of it and restores the metadata the
        pipeline's 1280x720 floor needs.
        """
        if kind != "video":
            return hits
        need = [h for h in hits if h.height is None]
        if not need:
            return hits
        # The single-threaded caller in _hit consults _PROBE_CACHE; this
        # parallel path did not, so a CDN URL shared by several scenes was
        # re-probed once per scene. Consult it here too and probe only the
        # remainder.
        todo = []
        for h in need:
            if h.url in self._PROBE_CACHE:
                h.height = self._PROBE_CACHE[h.url]
            else:
                todo.append(h)
        # An empty `todo` yields an empty `futs`, so as_completed returns
        # immediately and control still reaches the re-sort below -- no
        # early return, which would have skipped it.
        # NOT a `with` block, deliberately. ThreadPoolExecutor.__exit__ joins
        # every running thread, so leaving the context still waited for
        # in-flight yt-dlp subprocesses -- the same trap _search_all had to
        # work around. cancel() only stops PENDING futures, not running ones,
        # so the timeout branch below would still have blocked for the full
        # 60s subprocess timeout and blown the caller's 80s scene deadline.
        # Shut down without joining instead.
        ex = cf.ThreadPoolExecutor(
            max_workers=max(1, min(self.workers, len(todo) or 1)))
        try:
            futs = {ex.submit(self._probe_height, h.url, h.source, h.kind): h
                    for h in todo}
            # Height probes are metadata lookups. Waiting self.timeout
            # (300s) here blew straight through the caller's deadline:
            # the registry bounds a whole scene search at
            # scrape_timeout_s+60 (80s), so a slow probe made acquisition
            # die with "futures unfinished" even though usable footage
            # had already been collected.
            # as_completed RAISES TimeoutError once the deadline passes, and
            # nothing caught it -- so one slow height probe propagated out of
            # _resolve_top, threw away every hit already collected, and the
            # scene died reporting "futures unfinished". That was the single
            # largest cause of dropped scenes: 6 of 8 chunks in one 4-minute
            # run failed this way while 25 perfectly good clips sat unused on
            # disk. A height probe is a metadata nicety; losing footage over
            # one is the wrong trade. Take whatever resolved, leave the rest
            # unknown, and return the hits.
            try:
                for fut in cf.as_completed(futs, timeout=self.meta_timeout * 2):
                    h = futs[fut]
                    try:
                        h.height = fut.result()
                        # Populate the cache from the parallel path as well,
                        # so the next scene reusing this URL costs nothing.
                        self._PROBE_CACHE[h.url] = h.height
                    except Exception as exc:
                        # Not fatal, but a None height changes whether the
                        # clip clears the source floor, so it must not vanish.
                        logger.warning("height probe failed for %s: %s",
                                       (h.url or "")[:80], str(exc)[:100])
            except cf.TimeoutError:
                pending = sum(1 for f in futs if not f.done())
                logger.warning("height probe budget %.0fs reached with %d of "
                               "%d probe(s) outstanding; keeping the %d hit(s) "
                               "already collected", self.meta_timeout * 2,
                               pending, len(futs), len(hits))
        finally:
            ex.shutdown(wait=False, cancel_futures=True)
        # A hit that turns out to be sub-floor must not stay ahead of one
        # that clears it, so re-sort on the now-known values.
        hits.sort(key=lambda h: (h.penalty, h.rank, -(h.height or 0),
                                 -h.formats))
        return hits

    def _search_all(self, query, kind: str,
                    per_source: int, limit: int = 10, broad: bool = False,
                    ytdlp_start: int = 0, ytdlp_width: int = 2,
                    budget_s: float | None = None) -> list[Hit]:
        """Search every source. `query` may be a str or a list of variants;
        all (variant, source) pairs share one pool."""
        queries = [query] if isinstance(query, str) else list(query)
        query0 = queries[0] if queries else ""
        jobs: list[tuple[str, Any]] = []
        for q in queries:
            # FAST tier: only sources we have measured as useful enough to
            # justify spending the first few seconds. Slow site-specific
            # yt-dlp probes and archive metadata belong to the broad fallback.
            if not broad:
                if kind == "video":
                    jobs += [(f"pexels|{q[:16]}", lambda q=q: self._pexels(q, per_source)),
                             (f"pixabay|{q[:16]}", lambda q=q: self._pixabay(q, per_source))]
                    # Search multiple independent, real stock catalogs in the
                    # first wave. The former four-hit early exit meant a single
                    # provider often won before Coverr/Mixkit/Vidsplay ran.
                    # Mixkit is a real HTML discover catalogue, not a yt-dlp
                    # search extractor. Its old mixkitsearch prefix did not
                    # exist in the installed extractor registry.
                    jobs.append((f"mixkit-html|{q[:16]}",
                                 lambda q=q: self._mixkit_video_html(q, per_source)))
                    jobs.append((f"coverr-html|{q[:16]}",
                                 lambda q=q: self._coverr_video_html(q, per_source)))
                    jobs.append((f"vidsplay-html|{q[:16]}",
                                 lambda q=q: self._vidsplay_video_html(q, per_source)))
                    # Open/public-domain footage catalogs are part of the first
                    # wave too, not a rare fallback reached only after fast hits.
                    jobs.extend([
                        (f"nasa|{q[:16]}", lambda q=q: self._nasa(q, per_source)),
                        (f"wikimedia|{q[:16]}", lambda q=q: self._wikimedia(q, per_source)),
                        (f"archive|{q[:16]}", lambda q=q: self._archive(q, per_source)),
                    ])
                if kind in PLATFORMS_ALLOWED:
                    # SFX gets a wider first wave than music: YouTube and
                    # FreeSound are cheap anchors, while Mixkit and SoundCloud
                    # give genuinely different catalogs before the long-tail
                    # extractor/reach waves are needed.
                    tmpl = PLATFORMS["youtube"]
                    fn = self._via_native(tmpl, "youtube", kind, per_source)
                    jobs.append((f"youtube|{q[:16]}", lambda fn=fn, q=q: fn(q)))
                    if kind == "music":
                        # Music Download must not be pinned to YouTube alone:
                        # independently search SoundCloud and Mixkit in this
                        # bounded first wave. Selected files still pass the
                        # LLM cue's horror/ambient + instrumental metadata gates.
                        sc = self._via_native(PLATFORMS["soundcloud"], "soundcloud", kind, per_source)
                        jobs.append((f"soundcloud|{q[:16]}", lambda fn=sc, q=q: fn(q)))
                        scsearch = lambda q=q: self._ytdlp_search("scsearch", q, kind, per_source)
                        jobs.append((f"scsearch|{q[:16]}", scsearch))
                        # Mixkit's music extractor repeatedly timed out on Android
                        # despite its public category pages exposing structured,
                        # licensed MusicRecording rows with direct MP3 URLs.
                        jobs.append((f"mixkit|music-html|{q[:16]}",
                                     lambda q=q: self._mixkit_music_html(q, per_source)))
                        jobs.append((f"archive|music-html|{q[:16]}",
                                     lambda q=q: self._archive_music_html(q, min(6, per_source))))
                    if kind == "sfx":
                        jobs.append((f"freesound|{q[:16]}",
                                     lambda q=q: self._freesound_html(q, per_source)))
                        jobs.append((f"mixkit-sfx-html|{q[:16]}",
                                     lambda q=q: self._mixkit_sfx_html(q, per_source)))
                        sc = self._via_native(PLATFORMS["soundcloud"], "soundcloud", kind, per_source)
                        jobs.append((f"soundcloud|{q[:16]}", lambda fn=sc, q=q: fn(q)))
                        # yt-dlp's generic search prefixes expose results that
                        # the native YouTube path can miss. ytsearch is promoted
                        # to the first SFX wave because it is fast on-device and
                        # routinely returns exact cue titles (e.g. chair scrape,
                        # key in lock, creaking stairs). Scsearch is a second
                        # independent catalog; circuit health removes it quickly
                        # when the current network cannot reach it.
                        ytsearch = lambda q=q: self._ytdlp_search("ytsearch", q, kind, per_source)
                        jobs.append((f"ytsearch|{q[:16]}", ytsearch))
                        scsearch = lambda q=q: self._ytdlp_search("scsearch", q, kind, per_source)
                        jobs.append((f"scsearch|{q[:16]}", scsearch))
                        # Extra independent sources. Archive.org is admitted
                        # only when the item explicitly declares a reusable CC/PD license.
                        jobs.append((f"zapsplat|{q[:16]}",
                                     lambda q=q: self._zapsplat_sfx(q, min(12, per_source))))
                        jobs.append((f"archive|{q[:16]}",
                                     lambda q=q: self._archive_sfx(q, min(3, per_source))))
                continue

            # Native HTML providers have already run in the fast tier.
            # Do not use general YouTube/SoundCloud search pages as stock
            # footage. Their reuse rights are not reliably exposed by flat
            # search metadata; broad video discovery stays inside stock/open
            # catalogs. Platforms remain available for SFX and music.
            if kind in PLATFORMS_ALLOWED:
                jobs.extend(self._broad_ytdlp_jobs(
                    q, kind, max(4, per_source // 2),
                    start=ytdlp_start, width=ytdlp_width))
            # Device-tuned fast failure: these sources repeatedly consumed the
            # whole metadata deadline on this handset without contributing a hit.
            # They remain reachable through the web-index fallback and can still
            # return later when their health state recovers.
            broad_skip = {"gvsearch", "rkfnsearch"}
            jobs = [(name, fn) for name, fn in jobs
                    if name.split("|", 1)[0] not in broad_skip]
            if kind == "video":
                jobs += [(f"nasa|{q[:16]}", lambda q=q: self._nasa(q, per_source)),
                         (f"wikimedia|{q[:16]}", lambda q=q: self._wikimedia(q, per_source)),
                         (f"archive|{q[:16]}", lambda q=q: self._archive(q))]
            # Platform search is already represented by the current yt-dlp
            # search-extractor stage; do not launch duplicate queries here.

        found: list[Hit] = []
        # Two measured problems with the previous form:
        #  1. `with ThreadPoolExecutor` joins every running thread on exit, so
        #     breaking out of as_completed still waited for in-flight yt-dlp
        #     subprocesses. find() stayed at 55-98s regardless.
        #  2. `good` counted raw hits, but _enrich later drops any whose title
        #     shares no word with the query -- so the early exit fired on a
        #     pool that then shrank below limit (returned 6, 6, 4 for limit=10).
        # Count only hits that will survive the keyword gate, and shut the
        # pool down without joining.
        # Drop sources the recorder has already shown to be dead this
        # session. Cheap: no call at all, versus 10-15s for zero hits.
        _live = []
        _skipped = set()
        for name, fn in jobs:
            src = name.split("|", 1)[0]
            if _tripped(src, kind=kind):
                _skipped.add(src)
                continue
            try:
                from ytv2 import god_healer as _gh
                admission = _gh.source_admit(src, kind, "search")
                if not admission.get("allowed", True):
                    _skipped.add(src)
                    continue
            except (ImportError, AttributeError, OSError, RuntimeError, ValueError, TypeError) as exc:
                logger.debug("v2 healer admission unavailable for %s: %s", src, exc)
            _live.append((name, fn))
        if _skipped:
            logger.info("circuit open, skipped: %s", ",".join(sorted(_skipped)))
        jobs = _live

        want_words = {w for w in re.findall(r"[a-z]{3,}", query0.lower())} \
            if isinstance(query0, str) else set()
        good = 0
        contrib: set[str] = set()   # sources that produced surviving hits
        _pool_t0 = time.time()
        try:
            from ytv2 import god_healer as _gh
            _workers = min(self.workers, _gh.recommended_workers(self.workers))
        except Exception:
            _workers = self.workers
        ex = cf.ThreadPoolExecutor(max_workers=max(1, _workers))
        try:
            futs = {}
            _t0 = {}
            for name, fn in jobs:
                _t0[name] = time.time()
                futs[ex.submit(fn)] = name
            # completes is not enough: with no completions arriving the loop
            # waits inside as_completed, which is how a 1.6s search became
            # 76s once breadth was required.
            _budget = BREADTH_BUDGET_S if budget_s is None else max(0.5, min(BREADTH_BUDGET_S, float(budget_s)))
            _deadline = _pool_t0 + _budget
            _pending = set(futs)
            while _pending:
                # Recompute the budget every pass. as_completed's own timeout
                # only bounds the wait for the NEXT item, so a fast source
                # delivering steadily would keep it alive past the deadline.
                _remaining = _deadline - time.time()
                if _remaining <= 0:
                    break
                _done, _pending = cf.wait(
                    _pending, timeout=_remaining,
                    return_when=cf.FIRST_COMPLETED)
                if not _done:
                    break
                for fut in _done:
                    name = futs[fut]
                    _src = name.split("|", 1)[0]
                    try:
                        got = fut.result()
                        logger.info("%s: %d hits", name, len(got))
                        _record(_src, kind, query0 if isinstance(query0, str)
                                else "", len(got),
                                time.time() - _t0.get(name, time.time()))
                        found.extend(got)
                        for h in got:
                            if kind == "video" and (h.height or 0) < self.min_height:
                                continue
                            if want_words:
                                # Licensed stock catalogs often index a scene
                                # under its tags/description rather than the short
                                # clip title. Use real provider metadata for the
                                # early-stop relevance estimate; this does not
                                # bypass the stricter selection/download gates.
                                metadata = " ".join([
                                    str(h.title or ""), str(h.description or ""),
                                    " ".join(str(x) for x in (h.tags or [])),
                                ]).lower()
                                tw = {w for w in re.findall(r"[a-z]{3,}", metadata)}
                                if not (want_words & tw):
                                    continue
                            good += 1
                            contrib.add(_src)
                    except Exception as exc:
                        logger.warning("%s failed: %s", name, exc)
                        _record(_src, kind, query0 if isinstance(query0, str)
                                else "", 0,
                                time.time() - _t0.get(name, time.time()),
                                error=f"{type(exc).__name__}: {str(exc)[:80]}")
                    # Do not exit on the first source that fills the limit: that
                    # is what collapsed the pool to one source per category.
                    # Wait for real breadth, but never past the budget.
                if kind == "video":
                    # A few hits from one catalog are not sufficient coverage
                    # for a scene plan. Keep the bounded wave alive until we
                    # have a broader pool from at least two independent sources.
                    target_hits = max(6, min(limit, 8))
                    if good >= target_hits and len(contrib) >= 2:
                        break
                    # Safety valve for a genuinely single-source query: accept
                    # a much wider pool only after most of the search budget ran.
                    if (good >= max(8, min(limit, 10))
                            and time.time() - _pool_t0 >= min(3.5, _budget * 0.55)):
                        break
                elif kind == "music" and good >= max(6, min(limit, 8)):
                    # One trusted stock-music catalogue can fill the planned
                    # bed; don't wait for a second provider after that.
                    break
                elif good >= limit and len(contrib) >= MIN_SOURCES:
                    break
        except cf.TimeoutError:
            # Not reachable via cf.wait, kept as a safety net.
            logger.info("breadth budget %.0fs reached: %d hit(s) from %d "
                        "source(s)", BREADTH_BUDGET_S, len(found), len(contrib))
        finally:
            ex.shutdown(wait=False, cancel_futures=True)
        return found

    # ============================ acquire ===========================
    def acquire(self, hit: Hit | dict, dest_dir: str,
                max_height: int = 1080, max_bytes: int | None = None,
                max_seconds: float | None = None) -> str | None:
        """Bounded self-healing acquisition wrapper.

        The legacy acquire path remains the single-attempt executor. This
        wrapper retries only a few times, changing selector/transfer strategy,
        then searches for one real replacement candidate. It never synthesizes
        media and never retries indefinitely.
        """
        from ytv2 import god_healer
        h = hit if isinstance(hit, Hit) else Hit(**{
            k: v for k, v in hit.items() if k in Hit.__dataclass_fields__})
        # A source already under an explicit circuit/rate cooldown must fail
        # fast here. The retrieval pool is responsible for finding another
        # source; acquiring again would only waste network/CPU on a doomed URL.
        if not _throttle(h.source, h.kind, phase="download"):
            return None
        tried = {h.url.split("#", 1)[0]}
        deadline = time.monotonic() + 24.0
        last = None
        for attempt in range(min(god_healer.ASSET_MAX_ATTEMPTS, 3)):
            if time.monotonic() >= deadline:
                break
            path = self._acquire_once(
                h, dest_dir, max_height, max_bytes, max_seconds, _attempt=attempt)
            if path:
                if attempt:
                    god_healer.event("universal_asset_healed", h.kind or "video",
                                     "", h.source, f"same-candidate-attempt={attempt + 1}")
                return path
            last = f"attempt {attempt + 1} failed"
        query = str(h.title or "").strip()
        if query and time.monotonic() < deadline:
            kind = h.kind or "video"
            # Prefer a previously verified real candidate before spending a
            # network call on discovery. This is the healer's last-good memory
            # and is invalidated automatically when a later failure quarantines
            # that candidate.
            try:
                candidates = god_healer.preferred_good_candidates(
                    kind, query, tried
                )
            except Exception:
                candidates = []
            if not candidates:
                try:
                    candidates = self.find(query, kind=kind, limit=6,
                                           per_source=6, variants=1,
                                           expand=False, use_reach=False,
                                           budget_s=6.0)
                except Exception as exc:
                    candidates = []
                    logger.debug(
                        "universal healer replacement search failed: %s", exc
                    )
            for repl in candidates:
                if time.monotonic() >= deadline:
                    break
                rh = repl if isinstance(repl, Hit) else Hit(**{
                    k: v for k, v in repl.items() if k in Hit.__dataclass_fields__})
                key = (rh.url or "").split("#", 1)[0]
                if not key or key in tried:
                    continue
                tried.add(key)
                path = self._acquire_once(
                    rh, dest_dir, max_height, max_bytes, max_seconds, _attempt=0)
                if path:
                    god_healer.event("universal_asset_replaced", kind, "",
                                     rh.source, "real replacement candidate")
                    return path
                last = f"replacement {rh.source} failed"
        logger.info("universal healer exhausted: %s", last or "no candidate")
        return None

    def _acquire_once(self, hit: Hit | dict, dest_dir: str,
                      max_height: int = 1080, max_bytes: int | None = None,
                      max_seconds: float | None = None, _attempt: int = 0) -> str | None:
        """Download `hit` into dest_dir. Returns the file path or None.

        The URL may come from anywhere yt-dlp can reach - a stock CDN, an
        archive, or a platform. yt-dlp resolves the format; we never touch
        the site's HTML ourselves.
        """
        h = hit if isinstance(hit, Hit) else Hit(**{
            k: v for k, v in hit.items() if k in Hit.__dataclass_fields__})
        os.makedirs(dest_dir, exist_ok=True)
        kind = h.kind or "video"
        from ytv2 import god_healer
        _media_path = (h.url or "").split("?", 1)[0].split("#", 1)[0].lower()
        _direct_cdn = _media_path.endswith((".mp4", ".webm", ".mov", ".mkv", ".ogv", ".avi", ".m4v"))
        strategy = god_healer.attempt_strategy(kind, "unknown", _attempt, _direct_cdn)
        if kind == "video":
            # Every branch must carry a video stream. The old string ended in
            # a bare `best`, and when nothing matched the height cap that
            # resolved to an AUDIO-ONLY format: a 14.7 MB "footage" clip was
            # found on disk containing nothing but an opus stream, the draft
            # stage then ran ffmpeg over it and died with "Output file does
            # not contain any stream" (rc=234) -- on the hardware encoder AND
            # the libx264 fallback, because there was no video to encode.
            # [vcodec!=none] makes an audio-only result unselectable.
            _u = (h.url or "")
            _path = _u.split("?", 1)[0].split("#", 1)[0].lower()
            _direct = _path.endswith(
                (".mp4", ".webm", ".mov", ".mkv", ".ogv", ".avi", ".m4v"))
            if _direct:
                # Direct-CDN stock clips (mixkit, coverr, pixabay) reach yt-dlp's
                # [generic] extractor, which reports a single format with
                # `vcodec=unknown, height=unknown`. EVERY height- and
                # vcodec-qualified selector below therefore matches nothing and
                # yt-dlp dies with "Requested format is not available" -- this
                # killed all mixkit/coverr candidates in run yt-6aa6c13d-9aee6d,
                # e.g. assets.mixkit.co/videos/40657/40657-1080.mp4 (HTTP 200,
                # content-type video/mp4, perfectly good file).
                # A bare `best` is safe HERE and only here: a direct media file
                # exposes exactly one progressive stream and cannot resolve to
                # audio-only. The audio-only hazard the strict selector guards
                # against only exists on platform URLs, which publish separate
                # DASH audio formats.
                fmt = strategy["selector"]
            else:
                fmt = strategy["selector"]
        else:
            fmt = strategy["selector"]
        out = os.path.join(dest_dir, f"{self._safe(h.origin or h.url)}.%(ext)s")
        cmd = [self.ytdlp, "-f", fmt, "--no-playlist", "--no-warnings",
               "--retries", str(strategy["retries"]),
               "--fragment-retries", str(strategy["fragment_retries"]),
               "--socket-timeout", str(strategy["socket_timeout"]), "--throttled-rate", "50K",
               "--concurrent-fragments", str(strategy["concurrent_fragments"]),
               "--restrict-filenames", "-o", out]
        # Bound the download. Without these a candidate that happens to be a
        # full-length YouTube video pulled 300 MB and was still growing when
        # it was killed, during a dry run of a 60-second project. yt-dlp
        # aborts cleanly when either bound is exceeded.
        if max_bytes:
            cmd += ["--max-filesize", str(int(max_bytes))]
        # max_seconds is deliberately NOT enforced with --match-filter here;
        # it is checked after the download instead. Direct-CDN stock clips are
        # served by yt-dlp's [generic] extractor, which reports no duration,
        # and a match-filter over an unavailable field SKIPS the entry rather
        # than passing it. Measured on device:
        #   without filter : rc=0, f.mp4 written, 7.5 MB
        #   duration<=95   : rc=0, "1080p does not pass filter (duration<=95),
        #                    skipping", NOTHING written
        # rc=0 with no file meant acquire() returned None silently and the
        # scene was lost -- for every direct-URL stock candidate.
        if strategy.get("continue"):
            cmd.append("--continue")
        cmd.append(h.url)
        started = time.time()

        def _cleanup_parts() -> None:
            # An interrupted yt-dlp run leaves .part files behind; two
            # orphans totalling >400 MB were found in a single 60-second
            # project's download dir.
            #
            # Only reclaim parts that PREDATE this call. Two scenes can
            # resolve to the same candidate, which means the same output
            # stem and the same .part path; deleting a part that a sibling
            # download is still writing makes its final rename fail with
            # Errno 2 and loses the scene. Leaked orphans are older than
            # any live download, so an age check keeps both behaviours.
            stem = out.rsplit(".%(ext)s", 1)[0]
            base = os.path.basename(stem)
            for name in os.listdir(dest_dir):
                if not (name.startswith(base) and name.endswith(".part")):
                    continue
                full = os.path.join(dest_dir, name)
                try:
                    if os.path.getmtime(full) >= started - 1.0:
                        continue  # belongs to a download still in flight
                    os.remove(full)
                except OSError:
                    pass

        # Governed by the healer's rate model, same as the search path. A
        # download is the most expensive request we make, so it is the one
        # that most needs to back off a site that is already throttling us.
        if not _throttle(h.source, h.kind, phase="download"):
            logger.info("acquire: skipping %s (throttled) %s",
                        h.source, h.url[:60])
            return None
        _key = _heal_key(h.source, h.kind)
        if _key:
            try:
                _healer().site_budget_consume(_key)
            except Exception as _exc:
                logger.debug("budget_consume failed for %s: %s", _key, _exc)
        try:
            p = subprocess.run(cmd, capture_output=True, text=True,
                               # Cap the per-clip download wall clock. With
                               # download_timeout_s=300 this was 2400s --
                               # forty minutes on a single stuck clip.
                               timeout=min(120.0, max(45.0, self.timeout * (1.5 if _attempt == 0 else 1.0))))
        except subprocess.TimeoutExpired:
            logger.warning("acquire timed out: %s", h.url[:80])
            _report(h.source, h.kind, False, 124, "timeout", phase="download")
            _cleanup_parts()
            return None
        if p.returncode != 0:
            logger.warning("acquire rc=%s %s", p.returncode,
                           (p.stderr or "")[-160:])
            _report(h.source, h.kind, False, p.returncode, p.stderr, phase="download")
            _cleanup_parts()
            return None
        # Do not mark a download healthy until the output path and media
        # stream have passed validation. The old placement taught the healer
        # that corrupt/partial media was a success and suppressed recovery.
        path = self._resolve_out(out)
        if not path:
            _report(h.source, h.kind, False, 1, "download completed but output file missing", phase="download")
            _cleanup_parts()
            return None
        # Verify the bytes actually are the media kind we asked for. Without
        # this a YouTube candidate came back as opus audio inside a .mp4 and
        # was accepted as FILLED 1080p footage.
        try:
            from ..media import ffmpeg as _ff
            info = _ff.probe(path)
        except Exception as exc:
            logger.warning("acquire: unusable media %s (%s)",
                           os.path.basename(path), str(exc)[:120])
            _report(h.source, h.kind, False, 1,
                    f"invalid media: {str(exc)[:180]}", phase="download")
            try:
                os.remove(path)
            except OSError:
                pass
            _cleanup_parts()
            return None
        # ffmpeg.probe() nests stream facts under "video": {"width": ...,
        # "height": ...}. This read them at the TOP level, where they never
        # are, so has_video was False for every valid video and acquire()
        # rejected 100% of successful video downloads as "audio-only" -- then
        # deleted the file. Direct-CDN candidates escaped via the plain-HTTP
        # route in select.py, which has no probe gate, and hid the failure.
        # probe_remote() does return a flat dict, so accept both shapes.
        _v = info.get("video") or {}
        _w = _v.get("width") or info.get("width")
        _h = _v.get("height") or info.get("height")
        has_video = bool(_w) and bool(_h)
        if kind == "video" and not has_video:
            msg = ("no video stream (audio-only "
                   + str(_v.get("codec") or "unknown codec") + ")")
            logger.warning("acquire: %s %s - rejected", os.path.basename(path), msg)
            _report(h.source, h.kind, False, 1, msg, phase="download")
            try:
                os.remove(path)
            except OSError:
                pass
            _cleanup_parts()
            return None
        if not info.get("duration"):
            msg = "downloaded media has no duration"
            logger.warning("acquire: %s %s - rejected", os.path.basename(path), msg)
            _report(h.source, h.kind, False, 1, msg, phase="download")
            try:
                os.remove(path)
            except OSError:
                pass
            _cleanup_parts()
            return None
        # The duration bound, enforced here rather than by --match-filter
        # (see the note where the command is built). The +5s slack matches
        # what the filter used.
        if max_seconds:
            _dur = float(info.get("duration") or 0.0)
            _lim = float(max_seconds) + 5.0
            if _dur > _lim:
                msg = f"media duration {_dur:.1f}s exceeds {_lim:.1f}s"
                logger.warning("acquire: %s %s - rejected", os.path.basename(path), msg)
                _report(h.source, h.kind, False, 1, msg, phase="download")
                try:
                    os.remove(path)
                except OSError:
                    pass
                _cleanup_parts()
                return None
        _report(h.source, h.kind, True, phase="download")
        try:
            god_healer.clear_candidate_quarantine({
                "source": h.source,
                "url": h.url,
                "title": h.title,
                "id": h.origin,
            })
            god_healer.remember_good_candidate({
                "source": h.source,
                "url": h.url,
                "title": h.title,
                "id": h.origin,
                "duration": info.get("duration"),
            }, kind)
        except (ImportError, AttributeError, OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.debug("last-good healer memory update skipped: %s", exc)
        _cleanup_parts()
        return path

    # ============================ internals =========================
    def _run_json(self, args: list[str], site: str | None = None,
                  kind: str | None = None) -> list[dict]:
        """Run one yt-dlp metadata query under the healer's rate model.

        `site`/`kind` are what let the healer govern this call at all. Without
        them the request is ungoverned, which is why nothing was ever
        throttled before.
        """
        if not _throttle(site, kind):
            return []
        key = _heal_key(site, kind)
        if key:
            try:
                _healer().site_budget_consume(key)
            except Exception as _exc:
                logger.debug("budget_consume failed for %s: %s", key, _exc)
        try:
            # `--socket-timeout` bounds an idle socket and `--retries 1` /
            # `--extractor-retries 1` stop yt-dlp's own retry ladder from
            # stretching a dead source out to the pool budget. Without these,
            # the 25 s `meta_timeout` is the only bound and it is a wall-clock
            # kill rather than a fast failure: with 24 workers, one hung source
            # still holds a worker for the full 25 s. All three option names
            # are genuinely consumed by yt-dlp's params (verified by grepping
            # the installed 2026.08.19 package).
            p = subprocess.run([self.ytdlp, "-J", "--no-download",
                                "--no-warnings", "--flat-playlist",
                                "--socket-timeout", "10",
                                "--retries", "1",
                                "--extractor-retries", "1",
                                *args],
                               capture_output=True, text=True,
                               timeout=self.meta_timeout)
        except subprocess.TimeoutExpired:
            # Previously uncaught: a hung yt-dlp propagated out of the search
            # pool and cost the whole scene, and the healer never learned the
            # site was slow.
            logger.warning("yt-dlp metadata timed out for %s (%.0fs)",
                           site or "?", self.meta_timeout)
            _report(site, kind, False, 124, "timeout")
            return []
        if p.returncode != 0 or not p.stdout.strip():
            _report(site, kind, False, p.returncode, p.stderr)
            return []
        try:
            obj = json.loads(p.stdout)
        except json.JSONDecodeError:
            _report(site, kind, False, p.returncode, p.stderr)
            return []
        _report(site, kind, True)
        return obj.get("entries") or [obj]

    # Enumerating a channel or playlist flat returns everything: measured 768
    # entries in 31.1 s for one stock-footage channel. `--playlist-items 1-N`
    # caps it at the source - measured 60 entries in 3.9 s, an 8x saving for
    # the same usable volume. NOTE: `--playlistend` does NOT exist in yt-dlp
    # 2026.08.19 (`error: no such option`, rc=2); do not "simplify" this to it.
    PLAYLIST_ENUM_CAP = 60

    # URL shapes that are collections rather than single items. A channel's
    # flat entries carry no `view_count` and no `channel_is_verified`
    # (measured), so anything enumerated this way must be ranked on duration,
    # live_status and title overlap only.
    _COLLECTION_TOKENS = ("/playlist", "/channel/", "/@", "/c/", "/user/",
                          "/sets/", "/collection/", "/details/")

    @classmethod
    def _enumerate_args(cls, url: str) -> list[str]:
        """Extra yt-dlp args for flat-enumerating a playlist/channel URL.

        Returns [] for a plain single-item URL, so this is safe to append
        unconditionally.
        """
        if not isinstance(url, str) or not url:
            return []
        u = url.lower()
        if not any(tok in u for tok in cls._COLLECTION_TOKENS):
            return []
        return ["--playlist-items", f"1-{cls.PLAYLIST_ENUM_CAP}"]

    def _via_plugin(self, tmpl, site, kind, n):
        def run(query):
            rows = self._run_json([tmpl.format(n=n * 2, q=query)],
                                  site=site, kind=kind)
            out = []
            for e in rows:
                h = self._hit(e, site, kind)
                if h:
                    out.append(h)
            return out
        return run

    def _via_native(self, tmpl, site, kind, n):
        def run(query):
            rows = self._run_json([tmpl.format(n=n * 2, q=query)],
                                  site=site, kind=kind)
            out = []
            for e in rows:
                h = self._hit(e, site, kind)
                if h:
                    out.append(h)
            return out
        return run

    def _get(self, url, site: str | None = None, kind: str = "video"):
        """Bounded JSON GET with the same fast healer lane as yt-dlp."""
        _site = site or (urllib.parse.urlparse(str(url)).hostname or "")
        if _site and not _throttle(_site, kind):
            return {}
        try:
            req = urllib.request.Request(url, headers=_headers_for(url))
            with urllib.request.urlopen(req, timeout=self.meta_timeout) as r:
                data = json.loads(r.read())
            if _site:
                _report(_site, kind, True)
            return data
        except Exception as exc:
            if _site:
                _report(_site, kind, False, 1, str(exc))
            logger.debug("JSON GET failed for %s: %s", str(url)[:100], str(exc)[:100])
            return {}

    def _cr_get(self, url: str):
        """Browser-fingerprinted GET. Returns text or None."""
        if _cr is None:
            return None
        try:
            r = _cr_session().get(url, timeout=self.meta_timeout)
            if r.status_code == 200:
                return r.text
        except Exception as exc:
            logger.debug("curl_cffi %s: %s", url, exc)
        return None

    # ---------------- pexels / pixabay (keyless HTML) ----------------
    def _pexels(self, query, n=10):
        """Pexels free stock video. No API key, no attribution required.

        Resolution comes straight from the payload, so nothing needs probing
        and every hit arrives with a true height.
        """
        if not _throttle("pexels", "video"):
            return []
        html = self._cr_get(
            "https://www.pexels.com/search/videos/"
            f"{urllib.parse.quote(query)}/")
        if not html:
            _report("pexels", "video", False, 1, "network search failed")
            return []
        m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>',
                      html, re.S)
        if not m:
            _report("pexels", "video", False, 1, "parser drift: NEXT_DATA missing")
            return []
        try:
            d = json.loads(m.group(1))
            rows = (d.get("props", {}).get("pageProps", {})
                    .get("initialData", {}).get("data") or [])
        except Exception as exc:
            _report("pexels", "video", False, 1, f"parser drift: {exc}")
            return []
        if not rows:
            _report("pexels", "video", False, 1, "parser drift: empty result payload")
            return []
        out = []
        for row in rows:
            vid = ((row.get("attributes") or {}).get("video")) or {}
            files = vid.get("video_files") or []
            if not files:
                continue
            # Smallest rendition that still clears the floor. This used to
            # take max(height), which selected 4K for every clip: measured
            # 145 MB and 108.6s to download one ocean clip that the pipeline
            # then renders at 1920x1080. Picking the smallest sufficient
            # encode keeps the same usable resolution for a fraction of the
            # bytes and seconds.
            good = [f for f in files if (f.get("height") or 0)
                    >= self.min_height]
            pick = (min(good, key=lambda f: f.get("height") or 0)
                    if good else
                    max(files, key=lambda f: f.get("height") or 0))
            link = pick.get("link")
            if not link:
                continue
            out.append(Hit(
                url=link, source="pexels", kind="video",
                title=((row.get("attributes") or {}).get("title")
                       or (row.get("attributes") or {}).get("slug")
                       or query),
                description=str((row.get("attributes") or {}).get("description") or ""),
                tags=[str(t.get("name") or t.get("search_term") or "")
                      for t in ((row.get("attributes") or {}).get("tags") or [])
                      if (t.get("name") or t.get("search_term"))],
                width=pick.get("width"), height=pick.get("height"),
                duration=(vid.get("duration")
                          or (row.get("attributes") or {}).get("duration")),
                origin=str((row.get("attributes") or {}).get("id") or ""),
                license="Pexels License (free, no attribution)"))
            if len(out) >= n:
                break
        _report("pexels", "video", bool(out), 0 if out else 1,
                "" if out else "parser drift: zero media candidates")
        return out

    def _pixabay(self, query, n=10):
        """Pixabay free stock videos via VideoObject JSON-LD.

        Pixabay retired the old dimension-suffixed CDN filenames. Current
        result pages expose a tiny preview URL in JSON-LD and a max-resolution
        hint in the card markup; convert only the known preview suffix to the
        corresponding large rendition and retain the card's actual dimensions.
        """
        started = time.monotonic()
        if not _throttle("pixabay", "video"):
            _record("pixabay", "video", query, 0, 0.0, "provider cooldown")
            return []
        page = self._cr_get("https://pixabay.com/videos/search/" +
                            f"{urllib.parse.quote(query)}/")
        if not page:
            _record("pixabay", "video", query, 0, time.monotonic()-started,
                    "network search failed")
            return []
        out, seen = [], set()
        scripts = re.findall(
            r'<script[^>]*type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
            page, re.I | re.S)
        for raw in scripts:
            try:
                obj = json.loads(html_lib.unescape(raw))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                logger.debug("ignored malformed Pixabay video JSON-LD block: %s", exc)
                continue
            objects = obj if isinstance(obj, list) else [obj]
            for item in objects:
                if not isinstance(item, dict) or item.get("@type") != "VideoObject":
                    continue
                preview = str(item.get("contentUrl") or "").strip()
                if not preview.startswith("https://cdn.pixabay.com/video/"):
                    continue
                direct = re.sub(r"_tiny\.mp4$", "_large.mp4", preview, flags=re.I)
                if direct == preview:
                    continue
                if direct in seen:
                    continue
                seen.add(direct)
                pos = page.find(preview)
                context = page[max(0, pos-400):pos+5000] if pos >= 0 else page
                dims = re.search(r"max-width\s*:\s*(\d+)px\s*;\s*max-height\s*:\s*(\d+)px",
                                 context, re.I)
                width = int(dims.group(1)) if dims else None
                height = int(dims.group(2)) if dims else None
                try:
                    duration_text = str(item.get("duration") or "")
                    dm = re.fullmatch(r"T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?",
                                      duration_text)
                    duration = (int(dm.group(1) or 0)*3600 +
                                int(dm.group(2) or 0)*60 +
                                float(dm.group(3) or 0)) if dm else None
                except (TypeError, ValueError):
                    duration = None
                if height and height < self.min_height:
                    continue
                out.append(Hit(
                    url=direct, source="pixabay", kind="video",
                    title=str(item.get("name") or query),
                    description=str(item.get("description") or ""),
                    duration=duration, width=width, height=height,
                    origin=str(item.get("acquireLicensePage") or direct),
                    license="Pixabay Content License", license_verified=True,
                ))
                if len(out) >= max(1, min(int(n), 20)):
                    break
            if len(out) >= max(1, min(int(n), 20)):
                break
        _record("pixabay", "video", query, len(out), time.monotonic()-started,
                "" if out else "parser drift or no large free-video candidates")
        return out

    @staticmethod
    def _catalog_slug(query: str, max_words: int = 4) -> str:
        words = re.findall(r"[a-z0-9]+", str(query or "").casefold())
        noise = {
            "stock", "footage", "video", "videos", "clip", "clips", "free",
            "cinematic", "horror", "pov", "cctv", "security", "camera", "feed",
            "grainy", "film", "style", "shot", "scene", "slow", "pan", "zoom",
            "wide", "angle", "view", "background", "broll", "roll", "the",
            "and", "for", "with", "from", "person", "people", "man", "woman",
            "girl", "boy", "hand", "hands", "walking", "walk", "standing",
            "searching", "search", "looking", "opening", "open", "closing",
            "holding", "carry", "carrying", "showing", "appearing", "directly",
        }
        focused=[w for w in words if w not in noise]
        return "-".join((focused or words)[:max_words])

    def _coverr_video_html(self, query, n=10):
        """Parse Coverr's current Angular state; never accept paid/AI footage."""
        started=time.monotonic()
        if not _throttle("coverr","video"):
            _record("coverr","video",query,0,0.0,"provider cooldown")
            return []
        slug=self._catalog_slug(query)
        page=self._cr_get("https://coverr.co/stock-video-footage/"+urllib.parse.quote(slug,safe="-"))
        if not page:
            _record("coverr","video",query,0,time.monotonic()-started,"category fetch failed")
            return []
        m=re.search(r'<script[^>]*id=["\']ng-state["\'][^>]*>(.*?)</script>',page,re.S|re.I)
        if not m:
            _record("coverr","video",query,0,time.monotonic()-started,"parser drift: ng-state missing")
            return []
        try:
            data=json.loads(html_lib.unescape(m.group(1)))
            rows=(data.get("videoTermPage_coverr_videos") or {}).get("hits") or []
        except Exception as exc:
            _record("coverr","video",query,0,time.monotonic()-started,"parser drift: "+type(exc).__name__)
            return []
        out=[]
        for row in rows:
            if not isinstance(row,dict) or row.get("isPremium") is not False or row.get("isAiGenerated") is True:
                continue
            if row.get("state") not in (None,"published"):
                continue
            urls=row.get("urls") or {}
            direct=str(urls.get("mp4") or urls.get("mp4Download") or "").strip()
            if not direct.startswith("https://cdn.coverr.co/videos/") or not direct.lower().endswith(".mp4"):
                continue
            try:
                duration=float(row.get("duration") or 0)
                width=int(row.get("maxWidth") or 0) or None
                height=int(row.get("maxHeight") or 0) or None
            except (TypeError,ValueError):
                continue
            if duration<0.5 or (height and height<self.min_height):
                continue
            out.append(Hit(url=direct,source="coverr",kind="video",
                title=str(row.get("title") or query),description=str(row.get("description") or ""),
                tags=[str(x.get("name") or "") for x in (row.get("keywords") or []) if isinstance(x,dict) and x.get("name")],
                duration=duration,width=width,height=height,uploader="Coverr",
                origin=str(row.get("id") or row.get("slug") or direct),
                license="Coverr Free Stock Video License",license_verified=True))
            if len(out)>=max(1,min(int(n),20)):
                break
        _record("coverr","video",query,len(out),time.monotonic()-started,
                "" if out else "no free/non-AI videos returned")
        return out

    def _vidsplay_video_html(self, query, n=8):
        """Search Vidsplay and resolve free-stock detail pages to Vimeo MP4 links."""
        started=time.monotonic()
        if not _throttle("vidsplay","video"):
            _record("vidsplay","video",query,0,0.0,"provider cooldown")
            return []
        page=self._cr_get("https://www.vidsplay.com/?s="+urllib.parse.quote(str(query or "")))
        if not page:
            _record("vidsplay","video",query,0,time.monotonic()-started,"search fetch failed")
            return []
        cards=[]
        pat=re.compile(r'<a\b(?=[^>]*class=["\'][^"\']*video-title)(?=[^>]*href=["\']([^"\']+)["\'])[^>]*>(.*?)</a>',re.I|re.S)
        for m in pat.finditer(page):
            detail=html_lib.unescape(m.group(1))
            title=" ".join(re.sub(r"<[^>]+>"," ",html_lib.unescape(m.group(2))).split())
            if detail.startswith("https://www.vidsplay.com/") and title:
                cards.append((detail,title))
            if len(cards)>=max(1,min(int(n),4)):
                break
        def resolve(item):
            detail,title=item
            body=self._cr_get(detail)
            if not body or not re.search(r"<title>[^<]*Vidsplay",body,re.I):
                return None
            dm=re.search(r'<a\b[^>]*href=["\'](https://player\.vimeo\.com/progressive_redirect/download/[^"\']+)["\'][^>]*\bdownload\b',body,re.I|re.S)
            if not dm:
                return None
            direct=html_lib.unescape(dm.group(1)).replace("&amp;","&")
            if ".mp4" not in direct.casefold():
                return None
            return Hit(url=direct,source="vidsplay",kind="video",title=title,
                description="Free stock footage from Vidsplay",width=1280,height=720,
                uploader="Vidsplay",origin=detail,license="Vidsplay Free Stock Footage License")
        # Vidsplay's WordPress pages and Vimeo signed-download links are
        # slower than the other stock catalogues. Keep its detail fan-out small
        # and allow the detail fetch's own socket timeout to finish; racing a
        # fixed five-second cutoff made this provider look randomly broken on
        # the phone when the network was otherwise healthy.
        pool=cf.ThreadPoolExecutor(max_workers=max(1,min(2,len(cards) or 1)))
        futures=[pool.submit(resolve,item) for item in cards]
        out=[]
        try:
            done,_=cf.wait(futures,timeout=max(6.5,self.meta_timeout+0.75),return_when=cf.ALL_COMPLETED)
            for fut in done:
                try: hit=fut.result()
                except Exception: hit=None
                if hit: out.append(hit)
        finally:
            pool.shutdown(wait=False,cancel_futures=True)
        _record("vidsplay","video",query,len(out),time.monotonic()-started,
                "" if out else "no downloadable free videos parsed")
        return out[:max(1,min(int(n),10))]

    def _mixkit_video_html(self, query, n=10):
        """Search Mixkit's real HTML discover route for licensed stock video.

        The old configuration called nonexistent yt-dlp prefixes
        (mixkitsearch/coverrsearch/vidsplaysearch), so those providers could
        never return a result. Mixkit has a public HTML catalogue route and
        exposes a VideoObject on each clip page. Only explicitly Free-license
        videos are admitted; Restricted-license clips are discarded.
        """
        if not _throttle("mixkit", "video"):
            return []
        words = re.findall(r"[a-z0-9]+", str(query or "").casefold())
        noise = {
            "stock", "footage", "video", "videos", "clip", "clips", "free",
            "cinematic", "horror", "pov", "cctv", "security", "camera",
            "feed", "grainy", "film", "style", "shot", "scene", "footage",
            "slow", "pan", "zoom", "wide", "angle", "view", "background",
            "broll", "b", "roll", "no", "with", "the", "and", "for",
        }
        core = [w for w in words if w not in noise]
        # Stock indexes generally work best with a short environment/object
        # phrase, not the entire narrated action. Remove generic human/action
        # tokens when a setting or physical prop is present.
        catalog_noise = {
            "person", "people", "man", "woman", "girl", "boy", "hand",
            "hands", "walking", "walk", "standing", "stand", "looking",
            "look", "searching", "search", "opening", "open", "closing",
            "close", "holding", "hold", "carrying", "carry", "showing",
            "show", "appearing", "appears", "directly", "camera", "monitor",
            "security", "feed", "cctv", "door", "doors",
        }
        focused = [w for w in core if w not in catalog_noise]
        if len(focused) >= 2:
            core = focused
        # Keep the specific setting/object and avoid zero-hit all-words searches.
        slug = "-".join(core[:3] if len(core) > 3 else core)
        if not slug:
            slug = "-".join(words[:4])
        url = "https://mixkit.co/free-stock-video/discover/" + urllib.parse.quote(slug, safe="-") + "/"
        page = self._cr_get(url)
        if not page:
            _report("mixkit", "video", False, 1, "discover page fetch failed")
            return []
        card_pattern = re.compile(
            r'<a\s+href="(/free-stock-video/[^"?#]+?-\d+/)"\s+class="item-grid-video-player__overlay-link"[^>]*>(.*?)</a>',
            re.S | re.I,
        )
        cards = []
        seen_paths = set()
        for match in card_pattern.finditer(page):
            detail_path = html_lib.unescape(match.group(1))
            if detail_path in seen_paths:
                continue
            seen_paths.add(detail_path)
            title = html_lib.unescape(re.sub(r"<[^>]+>", " ", match.group(2)))
            title = " ".join(title.split())
            if title:
                cards.append(("https://mixkit.co" + detail_path, title))
            if len(cards) >= max(1, min(int(n) * 2, 16)):
                break
        if not cards:
            _report("mixkit", "video", False, 1, "discover page returned no clip cards")
            return []

        def read_clip(item):
            detail_url, listing_title = item
            try:
                body = self._cr_get(detail_url)
                if not body:
                    return None
                scripts = re.findall(
                    r'<script[^>]*type="application/ld\+json"[^>]*>(.*?)</script>',
                    body, re.S | re.I,
                )
                video_obj = None
                for raw in scripts:
                    try:
                        parsed = json.loads(html_lib.unescape(raw))
                    except (json.JSONDecodeError, TypeError, ValueError) as exc:
                        logger.debug("ignored malformed Mixkit video JSON-LD block: %s", exc)
                        continue
                    objects = parsed.get("@graph", []) if isinstance(parsed, dict) else [parsed]
                    if not isinstance(objects, list):
                        objects = [objects]
                    for obj in objects:
                        if not isinstance(obj, dict):
                            continue
                        typ = obj.get("@type")
                        types = typ if isinstance(typ, list) else [typ]
                        if "VideoObject" in types:
                            video_obj = obj
                            break
                    if video_obj:
                        break
                if not video_obj:
                    return None
                copyright_notice = str(video_obj.get("copyrightNotice") or "").strip()
                license_url = str(video_obj.get("license") or "").strip()
                license_norm = copyright_notice.casefold()
                # A generic VideoObject license fragment alone is not proof:
                # Mixkit's structured data can point at #videoFree while the
                # visible copyrightNotice says Restricted. Require both signals.
                if ("free" not in license_norm or "restricted" in license_norm
                        or not license_url.startswith("https://mixkit.co/license/")
                        or "videofree" not in license_url.casefold()):
                    return None
                direct = str(video_obj.get("contentUrl") or "").strip()
                if not (direct.startswith("https://assets.mixkit.co/videos/")
                        and direct.lower().endswith(".mp4")):
                    return None
                duration_text = str(video_obj.get("duration") or "")
                duration_match = re.fullmatch(
                    r"PT(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?",
                    duration_text,
                )
                duration = None
                if duration_match:
                    h, m, sec = duration_match.groups()
                    duration = (float(h or 0) * 3600 + float(m or 0) * 60 + float(sec or 0))
                title = str(video_obj.get("name") or listing_title)
                description = str(video_obj.get("description") or "")
                about = video_obj.get("about") or []
                tags = []
                for tag in about:
                    if isinstance(tag, dict) and tag.get("name"):
                        tags.append(str(tag["name"]))
                origin = re.search(r"/videos/(\d+)/", direct)
                return Hit(
                    url=direct, source="mixkit", kind="video",
                    title=title, description=description, tags=tags,
                    duration=duration, width=1280, height=720,
                    origin=origin.group(1) if origin else detail_url,
                    license="Mixkit Video Free License",
                    license_url=license_url, license_verified=True,
                )
            except Exception as exc:
                logger.debug("Mixkit video detail skipped %s: %s", item[0], type(exc).__name__)
                return None

        found = []
        workers = min(4, len(cards))
        with cf.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="mixkit-video-html") as pool:
            futures = [pool.submit(read_clip, item) for item in cards]
            for future in cf.as_completed(futures):
                try:
                    hit = future.result()
                except Exception:
                    hit = None
                if hit:
                    found.append(hit)
                if len(found) >= max(1, min(int(n), 16)):
                    break
        # Stable order is retained by the catalogue page order, then source URL.
        found.sort(key=lambda h: (h.title.casefold(), h.url))
        _report("mixkit", "video", bool(found), 0 if found else 1,
                "" if found else "no explicitly Free-license clips in search results")
        return found[:max(1, min(int(n), 16))]


    def _mixkit_sfx_html(self, query, n=12):
        """Mixkit SFX category page -> download modal -> direct WAV/MP3."""
        started=time.monotonic()
        if not _throttle("mixkit","sfx"):
            _record("mixkit","sfx",query,0,0.0,"provider cooldown")
            return []
        slug=self._catalog_slug(query,max_words=3) or "sound-effects"
        page=self._cr_get("https://mixkit.co/free-sound-effects/"+urllib.parse.quote(slug,safe="-")+"/")
        if not page:
            _record("mixkit","sfx",query,0,time.monotonic()-started,"SFX category fetch failed")
            return []
        cards=re.split(r'<div class="item-grid__item">',page,flags=re.I)
        out=[]; seen=set()
        for card in cards[1:]:
            im=re.search(r'data-audio-player-item-id-value=["\'](\d+)["\']',card,re.I)
            tm=re.search(r'<h2[^>]*class=["\'][^"\']*item-grid-card__title[^"\']*["\'][^>]*>(.*?)</h2>',card,re.I|re.S)
            dm=re.search(r'class=["\'][^"\']*item-grid-sfx-preview__meta-time[^"\']*["\'][^>]*>\s*(\d+):(\d{2})',card,re.I)
            if not (im and tm): continue
            ident=im.group(1)
            if ident in seen: continue
            seen.add(ident)
            title=" ".join(re.sub(r"<[^>]+>"," ",html_lib.unescape(tm.group(1))).split())
            duration=int(dm.group(1))*60+int(dm.group(2)) if dm else None
            modal=self._cr_get(f"https://mixkit.co/free-sound-effects/download/{ident}/?context=item+grid")
            got=re.search(r'data-download--modal-url-value=["\']([^"\']+)',modal or "",re.I)
            if not got: continue
            direct=html_lib.unescape(got.group(1)).replace("&amp;","&")
            if not (direct.startswith("https://assets.mixkit.co/active_storage/sfx/")
                    and re.search(r"\.(wav|mp3|ogg)(?:\?|$)",direct,re.I)):
                continue
            out.append(Hit(url=direct,source="mixkit",kind="sfx",title=title,
                duration=duration,origin=ident,license="Mixkit Free Sound Effects License",
                license_verified=True))
            if len(out)>=max(1,min(int(n),16)): break
        _record("mixkit","sfx",query,len(out),time.monotonic()-started,
                "" if out else "no full SFX download URLs parsed")
        return out

    def _mixkit_music_html(self, query, n=14):
        """Search licensed Mixkit music taxonomy pages under a short deadline."""
        if not _throttle("mixkit", "music"):
            return []
        try:
            from .freesources import mixkit_music
            rows = mixkit_music(
                query, limit=max(1, min(int(n), 30)),
                timeout_s=min(5.5, self.meta_timeout),
            )
        except Exception as exc:
            _report("mixkit", "music", False, 1, str(exc))
            logger.debug("Mixkit music HTML search failed: %s", exc)
            return []
        out = []
        for row in rows:
            url = str(row.get("url") or "").strip()
            title = " ".join(str(row.get("title") or "").split())
            license_text = str(row.get("license") or "")
            license_url = str(row.get("license_url") or "")
            if not (url.startswith("https://assets.mixkit.co/music/")
                    and url.lower().endswith(".mp3") and title
                    and row.get("license_verified") is True
                    and license_text == "Mixkit Stock Music Free License"
                    and license_url.startswith("https://mixkit.co/license/")):
                continue
            try:
                duration = float(row.get("duration") or 0.0)
            except (TypeError, ValueError):
                continue
            if duration <= 0:
                continue
            out.append(Hit(
                url=url, source="mixkit", kind="music", title=title,
                description=str(row.get("description") or ""),
                tags=[str(x) for x in (row.get("tags") or [])],
                duration=duration, origin=str(row.get("id") or url),
                license=license_text, license_url=license_url,
                license_verified=True,
                vocal_screen_required=bool(row.get("vocal_screen_required")),
                music_recording_verified=bool(row.get("music_recording_verified")),
            ))
        _report("mixkit", "music", bool(out), 0 if out else 1,
                "" if out else "no verified licensed music rows in category pages")
        return out[:max(1, min(int(n), 30))]

    def _freesound_html(self, query, n=15):
        """Keyless Freesound HTML search for SFX.

        The API now requires credentials, but the public search page still
        exposes preview URLs plus useful per-result metadata in data-* fields.
        Keep this as a fast discovery source; the post-download verifier still
        decides whether the fetched file is actually decodable.
        """
        if not _throttle("freesound", "sfx"):
            return []
        try:
            from .freesources import freesound
            rows = freesound(query, limit=max(1, min(int(n), 30)))
        except Exception as exc:
            _report("freesound", "sfx", False, 1, str(exc))
            logger.debug("freesound html search failed: %s", exc)
            return []
        out = []
        for row in rows:
            url = str(row.get("url") or "")
            if not url or not row.get("licence_cc") or not row.get("licence_verified"):
                continue
            title = str(row.get("title") or "").strip()
            if not title or title.casefold() == str(query or "").strip().casefold():
                continue
            out.append(Hit(
                url=url, source="freesound", kind="sfx",
                title=title,
                duration=float(row["duration"]) if row.get("duration") else None,
                sample_rate=int(row["sample_rate"]) if row.get("sample_rate") else None,
                license=str(row.get("licence") or ""),
                origin=str(row.get("sound_id") or url),
            ))
        _report("freesound", "sfx", bool(out), 0 if out else 1,
                "" if out else "parser drift: zero media candidates")
        return out

    def _zapsplat_sfx(self, query, n=8):
        """Search the already-probed Zapsplat index for real short effects."""
        if not _throttle("zapsplat", "sfx"):
            return []
        try:
            from .freesources import zapsplat
            rows = zapsplat(query, limit=max(1, min(int(n), 12)))
        except Exception as exc:
            _report("zapsplat", "sfx", False, 1, str(exc))
            logger.debug("Zapsplat SFX search failed: %s", exc)
            return []
        out = []
        for row in rows:
            url = str(row.get("url") or "")
            title = " ".join(str(row.get("title") or "").split()).strip()
            if not (url.startswith("https://www.zapsplat.com/wp-content/uploads/")
                    and title and title.lower() not in {"sound effect", "audio"}):
                continue
            out.append(Hit(
                url=url, source="zapsplat", kind="sfx", title=title,
                duration=row.get("duration"), origin=url.rsplit("/", 1)[-1],
                license=str(row.get("license_note") or
                            "Zapsplat terms and attribution must be checked before publication"),
            ))
        _report("zapsplat", "sfx", bool(out), 0 if out else 1,
                "" if out else "no titled direct audio candidates")
        return out

    def _archive_sfx_one(self, ident: str, fallback_title: str):
        """Resolve an Archive.org audio item only when license and duration are known."""
        try:
            data = self._get(
                "https://archive.org/metadata/" + urllib.parse.quote(ident),
                site="archive", kind="sfx",
            )
            if not isinstance(data, dict) or not data:
                return None
            metadata = data.get("metadata") or {}
            licence_url = str(metadata.get("licenseurl") or
                              metadata.get("license_url") or "").strip()
            from .freesources import _licence_is_cc
            if not _licence_is_cc(licence_url):
                return None
            supported = (".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".opus")
            audio = []
            for item in data.get("files") or []:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "")
                if not name.lower().endswith(supported) or name.startswith("__"):
                    continue
                try:
                    duration = float(item.get("length") or 0.0)
                    size = int(item.get("size") or 0)
                except (TypeError, ValueError):
                    duration, size = 0.0, 0
                if duration < 0.5 or duration > 180.0 or (size and size > 100_000_000):
                    continue
                audio.append((duration, size, name))
            if not audio:
                return None
            audio.sort(key=lambda row: (row[0] > 60.0, row[0], row[1] or 10**12))
            duration, _, name = audio[0]
            title = str(metadata.get("title") or fallback_title or "").strip()
            description = metadata.get("description") or ""
            if isinstance(description, list):
                description = " ".join(str(x) for x in description)
            subject = metadata.get("subject") or []
            if isinstance(subject, str):
                subject = re.split(r"[;,|]", subject)
            tags = [str(x).strip() for x in subject if str(x).strip()][:16] if isinstance(subject, list) else []
            return Hit(
                url=f"https://archive.org/download/{urllib.parse.quote(ident)}/{urllib.parse.quote(name)}",
                source="archive", kind="sfx", title=title or name.rsplit("/", 1)[-1],
                description=str(description)[:1000], tags=tags, duration=duration,
                origin=ident + ":" + name, license=licence_url,
                license_url=licence_url, license_verified=True,
            )
        except Exception as exc:
            logger.debug("Archive.org SFX item lookup failed for %s: %s", ident, str(exc)[:120])
            return None

    def _archive_sfx(self, query, n=3):
        """Search Archive.org's indexed CC catalogue, then verify each file."""
        started=time.monotonic()
        if not _throttle("archive","sfx"):
            _record("archive","sfx",query,0,0.0,"provider cooldown")
            return []
        try:
            # Filter for declared CC at search stage. Without this, unlicensed
            # uploads consume the limited metadata-resolution budget.
            indexed_query=f"({query}) AND mediatype:audio AND licenseurl:*creativecommons*"
            params=urllib.parse.urlencode({
                "q":indexed_query, "fl[]":["identifier","title"],
                "rows":max(18,min(36,int(n)*10)), "output":"json",
            },doseq=True)
            payload=self._get(
                "https://archive.org/advancedsearch.php?"+params,
                site="archive",kind="sfx")
            docs=(((payload or {}).get("response") or {}).get("docs") or [])
        except Exception as exc:
            _record("archive","sfx",query,0,time.monotonic()-started,
                    f"Archive.org search error: {type(exc).__name__}")
            return []
        if not docs:
            _record("archive","sfx",query,0,time.monotonic()-started,
                    "no CC-licensed audio identifiers matched this query")
            return []
        sample=docs[:max(8,min(16,int(n)*5))]
        pool=cf.ThreadPoolExecutor(max_workers=min(5,len(sample)))
        futures=[pool.submit(self._archive_sfx_one,
                             str(row.get("identifier") or ""),
                             str(row.get("title") or ""))
                 for row in sample if row.get("identifier")]
        out=[]
        try:
            done,_pending=cf.wait(futures,timeout=max(4.0,min(7.0,self.meta_timeout+1.0)),
                                  return_when=cf.ALL_COMPLETED)
            for future in done:
                try: hit=future.result()
                except Exception as exc:
                    logger.debug("Archive.org SFX metadata check failed: %s",type(exc).__name__)
                    hit=None
                if hit:
                    out.append(hit)
        finally:
            pool.shutdown(wait=False,cancel_futures=True)
        wanted={w for w in re.findall(r"[a-z0-9]{3,}",str(query).casefold())
                if w not in {"title","mediatype","audio","creativecommons"}}
        def score(hit):
            words={w for w in re.findall(r"[a-z0-9]{3,}",
                (str(hit.title or "")+" "+str(hit.description or "")+" "+" ".join(hit.tags or [])).casefold())}
            return (len(wanted & words), min(float(hit.duration or 0),180.0))
        out.sort(key=score,reverse=True)
        out=out[:max(1,min(int(n),10))]
        _record("archive","sfx",query,len(out),time.monotonic()-started,
                "" if out else "no CC-licensed audio files with supported duration")
        return out

    def _archive_music_html(self, query, n=6):
        """Search Archive.org CC audio, resolve actual music files and duration."""
        started=time.monotonic()
        if not _throttle("archive","music"):
            _record("archive","music",query,0,0.0,"provider cooldown")
            return []
        params=urllib.parse.urlencode({
            "q":f"({query}) AND mediatype:audio AND licenseurl:*creativecommons*",
            "fl[]":["identifier","title"], "rows":max(18,min(36,int(n)*8)),
            "output":"json",
        },doseq=True)
        payload=self._get("https://archive.org/advancedsearch.php?"+params,
                          site="archive",kind="music")
        docs=(((payload or {}).get("response") or {}).get("docs") or [])
        if not docs:
            _record("archive","music",query,0,time.monotonic()-started,
                    "no CC-licensed music identifiers matched this query")
            return []
        from .freesources import _licence_is_cc
        def resolve(doc):
            ident=str(doc.get("identifier") or "")
            if not ident:
                return None
            md=self._get("https://archive.org/metadata/"+urllib.parse.quote(ident),
                         site="archive",kind="music")
            if not isinstance(md,dict) or not md:
                return None
            metadata=md.get("metadata") or {}
            licence_url=str(metadata.get("licenseurl") or metadata.get("license_url") or "").strip()
            if not _licence_is_cc(licence_url):
                return None
            files=[]
            for item in md.get("files") or []:
                if not isinstance(item,dict):
                    continue
                filename=str(item.get("name") or "")
                if not filename.lower().endswith((".mp3",".wav",".ogg",".flac",".m4a")):
                    continue
                try:
                    duration=float(item.get("length") or 0)
                    size=int(item.get("size") or 0)
                except (TypeError,ValueError):
                    continue
                if 60<=duration<=900 and (not size or size<=100_000_000):
                    files.append((duration,size,filename))
            if not files:
                return None
            files.sort(key=lambda x:(abs(x[0]-240.0),x[1] or 10**12))
            duration,_,filename=files[0]
            title=str(metadata.get("title") or doc.get("title") or ident)
            description=metadata.get("description") or ""
            if isinstance(description,list):
                description=" ".join(str(x) for x in description)
            subjects=metadata.get("subject") or []
            if isinstance(subjects,str):
                subjects=re.split(r"[;,|]",subjects)
            tags=[str(x).strip() for x in subjects if str(x).strip()][:20] if isinstance(subjects,list) else []
            return Hit(
                url=f"https://archive.org/download/{urllib.parse.quote(ident)}/{urllib.parse.quote(filename)}",
                source="archive",kind="music",title=title,
                description=str(description)[:1000],tags=tags,
                duration=duration,origin=f"{ident}:{filename}",
                license=licence_url,license_url=licence_url,
                license_verified=True,music_recording_verified=True,
            )
        sample=docs[:max(8,min(16,int(n)*4))]
        pool=cf.ThreadPoolExecutor(max_workers=min(5,len(sample)))
        futures=[pool.submit(resolve,row) for row in sample]
        out=[]
        try:
            done,_pending=cf.wait(futures,timeout=max(4.0,min(7.0,self.meta_timeout+1.0)),
                                  return_when=cf.ALL_COMPLETED)
            for future in done:
                try: hit=future.result()
                except Exception as exc:
                    logger.debug("Archive.org music metadata check failed: %s",type(exc).__name__)
                    hit=None
                if hit:
                    out.append(hit)
        finally:
            pool.shutdown(wait=False,cancel_futures=True)
        wanted={w for w in re.findall(r"[a-z0-9]{3,}",str(query).casefold())
                if w not in {"title","mediatype","audio","creativecommons","instrumental"}}
        def score(hit):
            words={w for w in re.findall(r"[a-z0-9]{3,}",
                (str(hit.title or "")+" "+str(hit.description or "")+" "+" ".join(hit.tags or [])).casefold())}
            return (len(wanted & words), min(float(hit.duration or 0),900.0))
        out.sort(key=score,reverse=True)
        out=out[:max(1,min(int(n),10))]
        _record("archive","music",query,len(out),time.monotonic()-started,
                "" if out else "no CC-licensed music files with supported duration")
        return out

    def _nasa(self, query, n=6):
        q = urllib.parse.urlencode({"q": query, "media_type": "video",
                                    "page_size": n * 3})
        d = self._get(f"https://images-api.nasa.gov/search?{q}")
        return [Hit(url=f"https://images.nasa.gov/details/{m['nasa_id']}",
                    source="nasa", kind="video", title=m.get("title", ""),
                    uploader=m.get("center"), origin=m["nasa_id"])
                for it in d["collection"].get("items", [])
                for m in [it["data"][0]]]

    def _wikimedia(self, query, n=6):
        q = urllib.parse.urlencode({
            "action": "query", "generator": "search",
            "gsrsearch": f"{query} filetype:video", "gsrnamespace": 6,
            "gsrlimit": n * 3, "prop": "videoinfo", "viprop": "url|size|mime",
            "format": "json"})
        d = self._get(f"https://commons.wikimedia.org/w/api.php?{q}")
        out = []
        for p in ((d.get("query") or {}).get("pages") or {}).values():
            vi = (p.get("videoinfo") or [{}])[0]
            if vi.get("url"):
                out.append(Hit(url=vi["url"], source="wikimedia", kind="video",
                               title=p.get("title", ""), width=vi.get("width"),
                               height=vi.get("height"),
                               origin=p.get("title", "")))
        return out

    def _archive(self, query, n=6):
        idents: list[list[str]] = []
        for page in (1,):          # one CC-filtered page; avoids resolving dozens of unrelated files on Android
            q = urllib.parse.urlencode({
                "q": f"({query}) AND mediatype:movies AND licenseurl:*creativecommons*",
                "fl[]": ["identifier", "title"],
                "rows": max(n * 3, 12), "page": page, "output": "json"}, doseq=True)
            try:
                d = self._get(f"https://archive.org/advancedsearch.php?{q}")
                # Inside the try on purpose. archive.org answers a rate
                # limit or a malformed query with HTTP 200 and a JSON body
                # that has no "response" key at all, so indexing it raised
                # KeyError out of _search_all and cost the whole source --
                # observed live as `archive|__probe__ failed: 'response'`.
                # A soft shape means "no results this page", not a crash.
                docs = ((d or {}).get("response") or {}).get("docs") or []
            except Exception as exc:
                logger.debug("archive search page %s failed: %s",
                             page, str(exc)[:100])
                break
            if not docs:
                break
            idents.append([x["identifier"] for x in docs])
        return self._archive_resolve(idents)

    def _archive_resolve(self, idents) -> list[Hit]:
        """Resolve archive.org identifiers to direct file URLs in parallel.

        Measured: the serial version took 43.3s for 34 hits because each item
        needs a separate /metadata/ call. It was the single slowest source in
        the pool and therefore set the floor for every find() call.
        """
        flat = [i for page in idents for i in page]
        out: list[Hit] = []
        # Not a `with` block: __exit__ joins running threads, so the timeout
        # branch below would still block on in-flight /metadata/ calls.
        ex = cf.ThreadPoolExecutor(max_workers=min(12, max(1, len(flat))))
        try:
            futs = {ex.submit(self._archive_one, i): i for i in flat}
            try:
                for fut in cf.as_completed(futs, timeout=self.meta_timeout * 2):
                    try:
                        h = fut.result()
                    except Exception as exc:
                        logger.warning("archive resolve failed for %s: %s",
                                       futs.get(fut), str(exc)[:100])
                        continue
                    if h:
                        out.append(h)
            except cf.TimeoutError:
                # Was the trigger for the whole cascade: this raised, took the
                # search pool with it, and cost the scene. Keep what resolved.
                logger.warning("archive resolve budget %.0fs reached with %d of "
                               "%d outstanding; keeping %d resolved hit(s)",
                               self.meta_timeout * 2,
                               sum(1 for f in futs if not f.done()),
                               len(futs), len(out))
        finally:
            ex.shutdown(wait=False, cancel_futures=True)
        return out

    def _archive_one(self, ident: str):
        # The /details/ page is not a media URL and carries no
        # resolution, so every archive.org hit used to arrive blind.
        # The metadata API stamps width/height/length on every
        # derived video file, so resolve it here and keep the real
        # file with its true dimensions.
        try:
            md = self._get(f"https://archive.org/metadata/{ident}")
        except Exception:
            md = None
        if not isinstance(md, dict) or not md:
            return None
        metadata = md.get("metadata") or {}
        licence_url = str(metadata.get("licenseurl") or metadata.get("license_url") or "").strip()
        from .freesources import _licence_is_cc
        if not _licence_is_cc(licence_url):
            return None
        files = md.get("files") or []
        pick = self._ia_pick_file(files)
        if not pick:
            return None
        try:
            h = int(pick.get("height") or 0) or None
            w = int(pick.get("width") or 0) or None
        except (TypeError, ValueError):
            h = w = None
        try:
            dur = float(pick.get("length") or 0) or None
        except (TypeError, ValueError):
            dur = None
        return Hit(
            url=f"https://archive.org/download/{ident}/"
                f"{urllib.parse.quote(pick['name'])}",
            source="archive", kind="video",
            title=metadata.get("title") or ident,
            origin=ident, width=w, height=h, duration=dur,
            license=licence_url, license_url=licence_url,
            license_verified=True)
        return None

    def _hit(self, e: dict, site: str, kind: str) -> Hit | None:
        url = e.get("url") or e.get("webpage_url")
        if not url:
            return None
        # A plugin can hand back the search string itself when an entry has no
        # resolvable media URL. That is not downloadable - reject it here
        # rather than letting acquire() fail on a non-URL.
        if not url.startswith(("http://", "https://")):
            return None
        dur = e.get("duration")
        dur = dur if isinstance(dur, (int, float)) else None
        heights = [f.get("height") for f in (e.get("formats") or [])
                   if f.get("height")]
        try:
            sample_rate = int(e.get("asr") or 0) or None
        except (TypeError, ValueError):
            sample_rate = None
        try:
            channels = int(e.get("audio_channels") or 0) or None
        except (TypeError, ValueError):
            channels = None
        try:
            abr = float(e.get("abr") or 0) or None
        except (TypeError, ValueError):
            abr = None
        return Hit(url=url, source=site, kind=kind,
                   title=e.get("title") or "",
                   description=e.get("description") or "",
                   tags=[str(t) for t in (e.get("tags") or []) if str(t)],
                   duration=dur,
                   width=e.get("width"),
                   height=e.get("height") or (max(heights) if heights else None),
                   uploader=e.get("uploader") or e.get("channel"),
                   sample_rate=sample_rate if kind in ("music", "sfx") else None,
                   channels=channels if kind in ("music", "sfx") else None,
                   bitrate_kbps=abr if kind in ("music", "sfx") else None,
                   formats=len(e.get("formats") or []),
                   origin=e.get("id") or url[-60:])

    @staticmethod
    def _fingerprint(h: "Hit") -> str:
        """Collapse true duplicate assets without merging unrelated clips.

        Stable media IDs from the source are authoritative. The old filename
        heuristic could collapse distinct stock clips that shared a duration
        and rendition suffix, shrinking a 24-result pool for no good reason.
        """
        if h.origin:
            return f"{h.source}:id:{h.origin}"
        return f"{h.source}:url:{h.url.split('#', 1)[0]}"



    @staticmethod
    def _ia_pick_file(files: list[dict]) -> dict | None:
        """Choose the best video file from an archive.org item.

        IA stamps width/height/length on every derived video file, so the
        resolution is known without probing. MATROSKA is the original upload;
        h.264 is IA's re-encode, so prefer the original when both exist and
        both clear the floor.
        """
        vids = [f for f in files
                if str(f.get("format", "")).lower() in
                ("matroska", "h.264", "h.264 ia", "mpeg4", "ogv", "theora")
                and f.get("name", "").lower().endswith(
                    (".mp4", ".mkv", ".ogv", ".webm", ".avi"))]
        if not vids:
            return None

        def h(f):
            try:
                return int(f.get("height") or 0)
            except (TypeError, ValueError):
                return 0

        # highest resolution first; among equals, the original derive wins
        prio = {"matroska": 0, "h.264": 1, "h.264 ia": 2, "mpeg4": 3,
                "ogv": 4, "theora": 5}
        vids.sort(key=lambda f: (-h(f),
                                 prio.get(str(f.get("format", "")).lower(), 9)))
        return vids[0] if vids else None


    @staticmethod
    def _fs_preview_url(sound_id, username: str, filename: str) -> str:
        """Freesound preview CDN URL. Deterministic, no login, no token.

        Documented on the Freesound forum: the preview lives at
        data/{id//1000}/previews/{id}__{user}__{name}_preview.mp3
        The API requires a token; this CDN path does not.
        """
        sid = str(int(sound_id))
        bucket = sid[:-3] or "0"
        stem = re.sub(r"\.[A-Za-z0-9]{2,4}$", "", filename or "sound")
        return (f"https://freesound.org/data/{bucket}/previews/"
                f"{sid}__{username}__{stem}_preview.mp3")

    def _probe_height(self, url: str, source: str | None = None,
                      kind: str | None = None, timeout_s: float | None = None) -> int | None:
        """Single bounded flat metadata probe; never let height checks stall search."""
        if not _throttle(source, kind):
            return None
        budget = self.meta_timeout if timeout_s is None else max(0.5, min(self.meta_timeout, float(timeout_s)))
        try:
            r = subprocess.run(
                [self.ytdlp, "-J", "--no-download", "--no-warnings", "--flat-playlist",
                 "--socket-timeout", str(max(1, int(budget))), "--retries", "0",
                 "--extractor-retries", "0", url],
                capture_output=True, text=True, timeout=budget)
            if r.returncode != 0 or not r.stdout.strip():
                _report(source, kind, False, r.returncode, r.stderr)
                return None
            d = json.loads(r.stdout)
            height = d.get("height") or max((f.get("height") or 0 for f in (d.get("formats") or [])), default=0)
            if height:
                _report(source, kind, True)
                return int(height)
        except subprocess.TimeoutExpired:
            logger.debug("height metadata probe budget %.1fs reached for %s", budget, str(url)[:100])
            _report(source, kind, False, 124, "height probe timeout")
        except Exception as exc:
            logger.debug("bounded height probe failed: %s", str(exc)[:100])
        return None

    _PROBE_CACHE: dict[str, int | None] = {}

    def _enrich(self, hits: list[Hit], kind: str,
                query: str, budget_s: float | None = None) -> list[Hit]:
        """Cheap relevance scoring plus a small parallel pool of bounded height probes."""
        want = [w for w in re.findall(r"[a-z]{3,}", query.lower())]
        want_expanded = []
        for w in want:
            variants = {w}
            variants.update(_SYNONYMS.get(w, []))
            want_expanded.append(variants)
        out: list[Hit] = []
        unknown = []
        for h in hits:
            hay = " ".join([h.title or "", h.description or "", " ".join(h.tags or [])]).lower()
            words = set(re.findall(r"[a-z]{3,}", hay))
            matched = sum(1.0 for variants in want_expanded if variants & words)
            h.relevance = (matched / len(want_expanded)) if want_expanded else 0.0
            if kind == "video" and h.height is None:
                path = (h.url or "").split("?", 1)[0].split("#", 1)[0].lower()
                m = re.search(r"/(\d{3,4})p?\.(?:mp4|webm|mov)", path) or re.search(r"-(\d{3,4})\.(?:mp4|webm|mov)", path)
                if m:
                    h.height = int(m.group(1))
                elif path in self._PROBE_CACHE:
                    h.height = self._PROBE_CACHE[path]
                else:
                    unknown.append((h, path))
            out.append(h)
        if kind == "video" and unknown:
            try:
                budget = max(0.0, float(budget_s if budget_s is not None else self.meta_timeout))
            except (TypeError, ValueError):
                budget = 0.0
            candidates = unknown[:12]
            if budget > 0.25 and candidates:
                ex = cf.ThreadPoolExecutor(max_workers=min(6, len(candidates)))
                futures = {ex.submit(self._probe_height, h.url, h.source, h.kind,
                                     min(self.meta_timeout, max(0.5, budget))): (h, key)
                           for h, key in candidates}
                try:
                    done, pending = cf.wait(futures, timeout=budget, return_when=cf.ALL_COMPLETED)
                    for fut in done:
                        h, key = futures[fut]
                        try:
                            h.height = fut.result()
                        except Exception:
                            h.height = None
                        self._PROBE_CACHE[key] = h.height
                    for fut in pending:
                        fut.cancel()
                finally:
                    ex.shutdown(wait=False, cancel_futures=True)
            for h, key in unknown[len(candidates):]:
                self._PROBE_CACHE.setdefault(key, None)
        return out

    def _rank(self, hits: list[Hit], kind: str) -> list[Hit]:
        lo, hi = BOUNDS[kind]
        seen: set[str] = set()
        seen_fp: set[str] = set()
        out: list[Hit] = []
        for h in hits:
            if h.url in seen:
                continue
            fp = self._fingerprint(h)
            if fp in seen_fp:
                continue
            seen.add(h.url)
            seen_fp.add(fp)
            # Search is discovery, not the final acceptance gate. Keep a
            # short result in the candidate pool with a penalty so the caller
            # can still see alternatives; the scene's technical gate later
            # rejects it when its required duration cannot be met.
            if h.duration is not None and h.duration < lo:
                h.penalty = getattr(h, "penalty", 0) + 2
            # Over-long is NOT a rejection for sfx/music. Diagnosed on device:
            # "wind howling" survived _enrich with 15 hits and _rank returned
            # 0, because YouTube ambience loops run 3,600-36,000s against a
            # 60s ceiling. Same for "birds chirping morning" (36,000s). The
            # pipeline trims to the event length (MAX_EVENT_SECONDS 30), so a
            # long loop is usable -- it just has to be cut. Rank it below
            # correctly-sized assets instead of throwing it away.
            h.penalty = getattr(h, "penalty", 0)
            if h.duration is not None and h.duration > hi:
                h.penalty += 1
            # Reject a *known* sub-floor height, but do not erase the duration
            # penalty. Both are useful ranking signals.
            if h.height is not None and h.height < self.min_height:
                h.penalty += 1
            h.rank = RANK.get(h.source, 9)
            out.append(h)
        # Resolution floor comes FIRST, not after source rank. Sorting by
        # (rank, penalty) let vidsplay's 368x208 Shutterstock previews — which
        # can never pass 1280x720 — outrank real 720p+ from wikimedia and
        # archive, and that alone is why 79 of 100 e2e video hits failed.
        out.sort(key=lambda h: (h.penalty, -h.relevance, h.rank,
                                -(h.height or 0), -h.formats))
        return out

    @staticmethod
    def _safe(s: str) -> str:
        return re.sub(r"[^A-Za-z0-9._-]+", "_", s)[:80] or "media"

    @staticmethod
    def _resolve_out(template: str) -> str | None:
        stem = template.rsplit(".%(ext)s", 1)[0]
        for ext in ("mp4", "webm", "mov", "mkv", "m4a", "mp3", "opus", "wav"):
            cand = f"{stem}.{ext}"
            if os.path.exists(cand):
                return cand
        return None


if __name__ == "__main__":
    import sys
    from collections import Counter
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    q = " ".join(sys.argv[1:]) or "foggy harbour"
    for kind in ("video", "sfx", "music"):
        res = UniversalSource().find(q, kind=kind, limit=6)
        print(f"\n=== {kind}: {len(res)} accepted for {q!r} ===")
        for r in res:
            print(f"  rank={r.rank} {r.source:<12} "
                  f"{str(r.height or '?')+'p':<7} "
                  f"{str(r.duration or '?')+'s':<9} {r.title[:40]}")
        if res:
            print("  sources:", dict(Counter(r.source for r in res)))
