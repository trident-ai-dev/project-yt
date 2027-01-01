"""Scraper registry + parallel search engine (spec §13/§17/§21/§34).

- arbitrary number of scraper plugins per category
- SEARCH_ALL runs every enabled, eligible scraper in parallel
- bounded concurrency, per-scraper limits, global limits, timeouts
- failure isolation: one broken scraper never fails a project
- persistent health snapshots per scraper (green/yellow/red/gray)
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import (
    FIRST_COMPLETED,
    ThreadPoolExecutor, wait,
)
from typing import Any

from .. import config as app_config
from .. import logs
from ..events import bus
from .base import BaseScraper
# registry.py calls healer.* in 13 places but never imported it, so every
# search raised NameError and was swallowed per-scraper -- discovery
# returned 0 candidates for stock, sfx and music on every query.
from . import healer

logger = logs.get_logger("mcp.registry")

_REGISTRY: dict[str, BaseScraper] = {}
_LOCK = threading.RLock()
_RATE_LIMIT_RE = None


def _rate_limit_re():
    import re as _re
    global _RATE_LIMIT_RE
    if _RATE_LIMIT_RE is None:
        _RATE_LIMIT_RE = _re.compile(r"429|rate.?limit|too many requests|captcha|blocked", _re.I)
    return _RATE_LIMIT_RE


def register(scraper: BaseScraper) -> BaseScraper:
    with _LOCK:
        if scraper.id in _REGISTRY:
            raise ValueError(f"scraper '{scraper.id}' already registered")
        _REGISTRY[scraper.id] = scraper
        logger.info("registered scraper %s [%s]", scraper.id, scraper.category)
    return scraper


def unregister(scraper_id: str) -> None:
    with _LOCK:
        _REGISTRY.pop(scraper_id, None)


def list_scrapers(category: str | None = None) -> list[BaseScraper]:
    with _LOCK:
        items = list(_REGISTRY.values())
    if category:
        items = [s for s in items if s.category == category]
    return sorted(items, key=lambda s: (s.category, s.name))


def get(scraper_id: str) -> BaseScraper | None:
    with _LOCK:
        return _REGISTRY.get(scraper_id)


def is_enabled(scraper_id: str) -> bool:
    """Global on/off for a scraper.

    Synthetic generators (stock/sfx/music_synthetic) produce placeholder
    media locally. They used to default to enabled, so a real render could
    be quietly filled with generated footage instead of anything downloaded.
    They are opt-in now: name them explicitly, or turn them on in config.
    """
    cfg = app_config.load()
    cat = ""
    synth = False
    with _LOCK:
        scraper = _REGISTRY.get(scraper_id)
        if scraper:
            cat = scraper.category
            synth = bool(getattr(scraper, "is_synthetic", False))
    return bool(cfg["scrapers"][cat]["enabled"].get(scraper_id, not synth))


def set_enabled(scraper_id: str, enabled: bool) -> None:
    cfg = app_config.load()
    with _LOCK:
        scraper = _REGISTRY.get(scraper_id)
        if scraper is None:
            raise KeyError(scraper_id)
        cat = scraper.category
    cfg["scrapers"][cat]["enabled"][scraper_id] = bool(enabled)
    app_config.save(cfg)


# ---------------------------------------------------------------- health

def _health_slot(scraper: BaseScraper) -> dict:
    cfg = app_config.load()
    return cfg["scrapers"][scraper.category]["health"].setdefault(
        scraper.id, {"status": "unknown", "message": "not tested", "ts": 0,
                     "consecutive_failures": 0, "cooldown_until": 0,
                     "last_error": ""})


def record_health(scraper: BaseScraper, status: str, message: str = "",
                  error: str | None = None, cooldown_s: float = 0.0) -> None:
    cfg = app_config.load()
    slot = cfg["scrapers"][scraper.category]["health"].setdefault(
        scraper.id, {"status": "unknown", "message": "", "ts": 0,
                     "consecutive_failures": 0, "cooldown_until": 0, "last_error": ""})
    if status == "ok":
        slot.update({"status": "ok", "message": message or "ok",
                     "consecutive_failures": 0, "cooldown_until": 0,
                     "last_error": "", "ts": time.time()})
    else:
        slot["consecutive_failures"] = slot.get("consecutive_failures", 0) + 1
        slot["last_error"] = (error or message)[:300]
        slot["message"] = message[:300] or slot["message"]
        slot["ts"] = time.time()
        if cooldown_s:
            slot["cooldown_until"] = time.time() + cooldown_s
        slot["status"] = "broken" if slot["consecutive_failures"] >= 3 else status
    app_config.save(cfg)


def health_snapshot(category: str | None = None) -> dict:
    """UI-friendly health summary per category + per scraper."""
    cfg = app_config.load()
    out: dict[str, Any] = {}
    for scraper in list_scrapers(category):
        slot = cfg["scrapers"][scraper.category]["health"].get(scraper.id, {})
        rec = {
            "id": scraper.id, "name": scraper.name, "category": scraper.category,
            "synthetic": scraper.is_synthetic,
            "enabled": is_enabled(scraper.id),
            "status": slot.get("status", "unknown"),
            "message": slot.get("message", ""),
            "last_error": slot.get("last_error", ""),
            "ts": slot.get("ts", 0),
            "cooldown_until": slot.get("cooldown_until", 0),
        }
        out.setdefault(scraper.category, []).append(rec)
    return out


def check_health(scraper: BaseScraper) -> dict:
    """Run the scraper's own health probe and persist the result."""
    slot = _health_slot(scraper)
    if slot.get("cooldown_until", 0) > time.time():
        return {"status": slot["status"], "message": slot.get("message", "cooldown")}
    try:
        res = scraper.health()
        record_health(scraper, res.get("status", "unknown"), res.get("message", ""),
                      error=res.get("error"), cooldown_s=res.get("cooldown_s", 0))
        return res
    except Exception as exc:  # scraper bug — isolate
        record_health(scraper, "degraded", "health probe crashed", error=str(exc))
        return {"status": "degraded", "message": str(exc)}


def health_all(categories: tuple[str, ...] = ("stock", "sfx", "music"),
               project_id: str | None = None) -> dict:
    for scraper in list_scrapers():
        if scraper.category in categories:
            bus.emit("scraper_health_checked", {"scraper_id": scraper.id}, project_id)
            check_health(scraper)
    return health_snapshot()


# ---------------------------------------------------------------- parallel search

def _scraper_eligible(scraper: BaseScraper, allowlist: set[str] | None = None) -> bool:
    """Eligibility = user's global toggle AND the project's allowlist (when
    given) AND source state."""
    if allowlist is not None and scraper.id not in allowlist:
        return False
    if not is_enabled(scraper.id):
        return False
    slot = _health_slot(scraper)
    if slot.get("status") == "broken":
        return False
    if slot.get("cooldown_until", 0) > time.time():
        return False
    return True


def parallel_search(category: str, queries: list[str], opts: dict | None = None,
                    project_id: str | None = None, max_per_scraper: int = 10,
                    global_max: int = 60, timeout_s: float = 25.0,
                    workers: int = 4) -> dict:
    """Search all enabled/eligible scrapers of a category in parallel.

    Returns {candidates: [...], searched: [ids], failed: [{id, error}],
             skipped: [{id, reason}]}.
    """
    opts = opts or {}
    cfg = app_config.load()
    limits = cfg.get("limits", {})
    workers = opts.get("workers") or limits.get("workers", workers)
    max_per = opts.get("max_per_scraper") or limits.get("scrape_per_worker", max_per_scraper)
    gmax = opts.get("global_max") or limits.get("scrape_global_max", global_max)
    timeout_s = opts.get("timeout_s") or limits.get("scrape_timeout_s", timeout_s)

    # project-level source selection: opts["scrapers"] = allowed ids
    # (None → every globally-enabled scraper participates)
    allowlist = None
    if opts and isinstance(opts.get("scrapers"), list):
        allowlist = {str(x) for x in opts["scrapers"]}
        if not allowlist:
            # empty selection is treated as "use nothing" — caller mistake,
            # but honor it deterministically: no scrapers participate
            return {"candidates": [], "searched": [], "failed": [],
                    "skipped": [{"id": s.id, "reason": "not selected for this project"}
                                for s in list_scrapers(category)]}

    eligible = []
    skipped = []
    for s in list_scrapers(category):
        if not _scraper_eligible(s, allowlist):
            skipped.append({"id": s.id,
                            "reason": ("not selected for this project"
                                       if allowlist is not None and s.id not in allowlist
                                       else "scraper not eligible")})
            continue
        if not s.is_synthetic:
            # politeness/budgets apply to REAL sites only — offline
            # synthetic generators are free and must never be cooled down
            site_wait = healer.politeness_wait(s)
            if site_wait > 0:
                skipped.append({"id": s.id, "reason": f"site cooling (wait {site_wait:.0f}s)"})
                continue
        eligible.append(s)
    if not eligible:
        return {"candidates": [], "searched": [], "failed": [], "skipped": skipped}

    # one merged query string per scraper (bounded keyword set keeps it cheap)
    kw = _merged_keywords(queries, limit=8)
    tasks: list[tuple[BaseScraper, str]] = []
    for scraper in eligible:
        tasks.append((scraper, kw))

    candidates: list[dict] = []
    searched: list[str] = []
    failed: list[dict] = []

    def _run(task):
        scraper, query = task
        bus.emit("scraper_started", {"scraper_id": scraper.id, "category": category,
                                     "query": query[:120]}, project_id)
        healer.register_member(scraper)
        healer.budget_consume(scraper)
        # quarantine high-risk query tokens (learned from past failures)
        scrubbed, dropped = healer.scrub_queries(scraper.id, [query])
        query = scrubbed[0] if scrubbed else query
        if dropped:
            bus.emit("healer_query_scrubbed", {"scraper_id": scraper.id,
                                               "dropped": dropped}, project_id)
        import time as _time
        t0 = _time.time()
        # Per-scraper timeout from observed latency. A fixed 25 s is ~10x a
        # healthy engine and is paid in full by every query of every scene of
        # every retry attempt whenever one scraper is slow or dead.
        scraper_timeout = healer.latency_timeout_s(scraper.id, timeout_s)
        per_opts = dict(opts)
        per_opts["timeout_s"] = scraper_timeout
        try:
            results = scraper.search(query, per_opts) or []
            results = [r for r in results if isinstance(r, dict)]
            results = results[:max_per]
            healer.observe_latency(scraper.id, (_time.time() - t0) * 1000)
            healer.note_query_outcome(scraper.id, query, True)
            healer.observe(scraper.id, "search_ok", True)
            if results:
                healer.set_canary(scraper.id, results, query)
            rescued = False
            if not results:
                # empty-after-prior-success is a parser-drift signal
                healer.observe(scraper.id, "empty", False)
                recovered = healer.rescue_empty(scraper, query, opts)
                if recovered:
                    results = [r for r in recovered if isinstance(r, dict)][:max_per]
                    rescued = True
            elif len(results) < 3 and not scraper.is_synthetic:
                # THIN pool: the parser still works but yields too few —
                # top up with the generic extraction battery (bounded by
                # the per-scraper rescue guard; page fetches hit the cache)
                topped = healer.top_up(scraper, query, results, opts=opts)
                if topped:
                    results = topped[:max_per]
                    rescued = True
            if rescued:
                record_health(scraper, "ok",
                              f"self-healed: parser rescued ({len(results)} results)")
            else:
                record_health(scraper, "ok", f"{len(results)} results")
            healer.budget_credit(scraper, True)
            # Close the bandit loop: this search succeeded after whatever
            # treatment was last applied. Without this the Thompson bandit
            # never learns which arm worked.
            healer.close_treatment(scraper.id, True)
            bus.emit("scraper_completed", {"scraper_id": scraper.id, "results": len(results)},
                     project_id)
            return ("ok", scraper.id, results)
        except Exception as exc:
            healer.budget_credit(scraper, False)
            healer.observe_latency(scraper.id, (_time.time() - t0) * 1000)
            healer.note_query_outcome(scraper.id, query, False)
            msg = str(exc)[:300]
            kind = healer.classify_error(msg)
            healer.observe(scraper.id, kind, False)
            # Fast healer: one bounded recovery attempt before this scraper is
            # published as failed. No LLM, no long sleep, and no recursive retry.
            try:
                recovered_fast = healer.recover_search(scraper, query, msg, per_opts)
            except Exception as _heal_exc:
                logger.debug("fast search recovery failed for %s: %s",
                             scraper.id, str(_heal_exc)[:100])
                recovered_fast = []
            if recovered_fast:
                healer.media_success(scraper.id,
                                     getattr(scraper, "category", "stock"),
                                     phase="search")
                record_health(scraper, "ok", f"healed search: {len(recovered_fast)} results")
                bus.emit("scraper_completed", {
                    "scraper_id": scraper.id, "results": len(recovered_fast),
                    "healed": True,
                }, project_id)
                return ("ok", scraper.id, recovered_fast[:max_per])
            rate = bool(_rate_limit_re().search(msg))
            # network-classified errors (rate/blocked/transient/site_down)
            # are ALWAYS recoverable: record degraded and let the 3-strike
            # hysteresis in record_health escalate to broken. A scraper bug
            # fails every search and reaches broken after 3 failures too —
            # instant-broken here only punished one-off 503/timeout flakes.
            record_health(scraper, "degraded",
                          f"search failed: {msg}", error=msg,
                          cooldown_s=60 if rate else 0)
            bus.emit("scraper_failed", {"scraper_id": scraper.id, "error": msg}, project_id)
            # rate-limit/transient diagnoses trigger immediate treatment
            diagnosis, _ = healer.diagnose(scraper.id)
            if diagnosis in ("rate_limit", "transient"):
                healer.treat(scraper.id, diagnosis)
            else:
                # This search failed and no new treatment was applied, so the
                # previous arm did not fix the scraper. Credit it as a miss.
                healer.close_treatment(scraper.id, False)
            return ("fail", scraper.id, msg)

    # The old budget was `timeout_s + 60` for the pool and `timeout_s + 30`
    # per future - with the 25 s default that let a single hung scraper hold a
    # whole wave for 85 s. The per-scraper timeout is now adaptive and bounded
    # (see healer.latency_timeout_s), so the pool only needs a modest margin.
    pool_budget = timeout_s + 10
    ex = ThreadPoolExecutor(max_workers=min(workers, len(tasks)))
    futures = [ex.submit(_run, t) for t in tasks]
    pending = set(futures)
    deadline = time.monotonic() + pool_budget
    try:
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            done, pending = wait(pending, timeout=remaining,
                                 return_when=FIRST_COMPLETED)
            if not done:
                break
            for fut in done:
                try:
                    kind, sid, payload = fut.result()
                except Exception as exc:
                    kind, sid, payload = "fail", "?", str(exc)
                if kind == "ok":
                    searched.append(sid)
                    candidates.extend(payload)
                else:
                    failed.append({"id": sid, "error": payload})
            if len(candidates) >= gmax:
                break
    finally:
        # Never join slow scraper threads after the pool deadline. Individual
        # scraper calls are already bounded and any in-flight work is abandoned
        # from the pipeline's point of view; the completed results remain valid.
        if pending:
            logger.warning("parallel_search[%s]: deadline/limit reached with %d of %d "
                           "scraper(s) still running; returning %d candidate(s)",
                           category, len(pending), len(futures), len(candidates))
            for f in pending:
                f.cancel()
                failed.append({"id": "?", "error": "search deadline exceeded"})
        ex.shutdown(wait=False, cancel_futures=True)
    candidates = candidates[:gmax]
    logger.info("parallel_search[%s]: %d scrapers searched, %d candidates, %d failed",
                category, len(searched), len(candidates), len(failed))
    return {"candidates": candidates, "searched": searched, "failed": failed,
            "skipped": skipped}


def _merged_keywords(queries: list[str], limit: int = 8) -> str:
    """Keep complete query phrases (Unicode-safe, order-preserving).

    Tokenising and keeping only the first 8 ASCII words destroyed quoted
    phrases and turned non-Latin queries into an empty string. Searches take
    the phrases directly, bounded by count and length.
    """
    import re
    phrases: list[str] = []
    seen: set[str] = set()
    for q in queries or []:
        text = re.sub(r"\s+", " ", str(q or "")).strip()
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        phrases.append(text)
        if len(phrases) >= max(1, int(limit)):
            break
    return " ".join(phrases)[:240]
