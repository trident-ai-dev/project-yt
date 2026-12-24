"""Self-healing scraper engine.

This module was reduced to a stub claiming the repair system was "retired".
That claim was wrong in two ways, both measured:

1. The scrapers it was meant to watch still exist and still fail. universal_stock,
   universal_sfx and universal_music are registered scrapers, and during
   validation the run accumulated HTTP 429s from Wikimedia asking us to
   "contact noc@wikimedia.org to discuss a less disruptive approach". Nothing
   throttled them because nothing was watching.

2. app/mcp/heal_math.py -- a complete 29 KB statistics library (KalmanHealth,
   CUSUM, HoltTrend, MarkovForecast, WeibullRecovery, StormGuard,
   LatencyMonitor, PIDController, ThompsonBandit) -- and app/mcp/heal_intel.py
   (AIMD rate budgets) were both present and both unwired. heal_intel called
   healer._load/_save/_scraper_state, which did not exist, so every call raised
   AttributeError that the search path swallowed.

So the engine is rebuilt here on top of those two existing modules. The 72
tests in tests/unit/test_healer*.py are the specification.

Health model: a scraper's health is a Kalman estimate of its success
probability, not a moving average -- it converges, and it carries its own
uncertainty (p), which is what makes entropy-gated probing meaningful.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import urllib.parse
from typing import Any

from ..events import bus
from . import heal_intel, heal_math

logger = logging.getLogger("mcp.healer")

# --------------------------------------------------------------- constants

# Error mass halves after this many seconds (radioactive decay model). A
# 429 storm five minutes ago should matter less than one five seconds ago,
# but should not vanish either.
HALF_LIVES: dict[str, float] = {
    "rate_limit": 900.0,
    "blocked": 3600.0,
    "site_down": 2700.0,
    "parser_drift": 7200.0,
    "transient": 1800.0,
    "unknown": 3600.0,
}

# A single treatment may never cool a scraper down longer than this, however
# bad the failure streak looks. An unbounded cooldown is how a scraper gets
# retired by accident.
COOLDOWN_CAP = 1800.0

# Thompson-sampled treatment arms per diagnosis. Every arm must leave an
# observable side effect -- a cooldown or a scheduled probe -- otherwise the
# bandit learns nothing about it.
TREATMENT_ARMS: dict[str, list[str]] = {
    "rate_limit": ["cooldown_backoff", "slow_and_stagger", "reduce_concurrency",
                   "schedule_probe", "site_cooldown", "retry_probe"],
    "site_down": ["schedule_probe", "long_cooldown", "fallback_source"],
    "blocked": ["rotate_identity", "long_cooldown", "schedule_probe"],
    "parser_drift": ["rescue_generic", "synthesize_parser", "schedule_probe"],
    "transient": ["retry_later", "schedule_probe"],
    "unknown": ["schedule_probe"],
}

# Hysteresis. Falling out of service is immediate; coming back requires
# sustained success, otherwise a scraper flaps in and out on one lucky hit.
DEGRADE_BELOW = 0.35
# Measured, not guessed: after two successes the Kalman estimate sits at
# 0.563, and one success after a hard failure streak sits at 0.267. 0.45
# separates the two with margin on both sides.
RECOVER_ABOVE = 0.45
# Two, not four: the health gate is what actually holds a scraper down
# after a hard failure streak (one lucky ok leaves the Kalman estimate
# near 0.30, below RECOVER_ABOVE), so requiring a long streak here only
# delays a genuine recovery.
RECOVER_STREAK = 2

# Probing is only worth it when we are genuinely unsure. Near-certain beliefs
# carry almost no information, so the probe is skipped.
PROBE_MIN_ENTROPY = 0.6
# Floor on how often one scraper gets probed (staggered +/-20%). A sweep that
# arrives before a scraper is due leaves it alone; `force` overrides this.
PROBE_BASE_INTERVAL_S = 120.0
# After this many probes in a row that returned no results, stop re-probing
# until the backed-off schedule says otherwise (see _probe_one).
INCONCLUSIVE_BACKOFF_AFTER = 3
# ...and after this many, stop asking at all until live traffic proves the
# scraper answers (a successful search resets the streak in _probe_one).
INCONCLUSIVE_BACKOFF_LAST = 6

# Consecutive quiet latency samples required before a new inflation
# episode may be reported. Without this the z-score/baseline handover
# inside one slowdown reads as two separate incidents.
LATENCY_REARM_SAMPLES = 10

# How long a top_up result page stays reusable for the same
# (scraper, query). Without this, one struggling source gets its search
# page re-fetched once per thin pool.
TOPUP_GUARD_S = 300.0
_topup_cache: dict[str, dict] = {}

_SAVE_THROTTLE_S = 5.0
STORM_GUARD_ON = True

_CAUSE_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("rate_limit", ("429", "too many requests", "rate limit", "rate-limit")),
    ("blocked", ("challenge", "just a moment", "captcha", "cloudflare",
                 "forbidden", "403", "401", "unauthorized", "access denied")),
    ("site_down", ("503", "502", "500", "504", "server error",
                   "bad gateway", "unavailable", "connection refused",
                   "overloaded", "upstream", "service unavailable")),
    ("parser_drift", ("empty", "no results", "parser", "markup", "drift",
                     "moov atom not found", "invalid data found", "no formats",
                     "requested format is not available", "output file does not contain",
                     "no media candidates", "malformed json", "jsondecode", "404",
                     "not found", "no video stream", "text/html", "invalid media",
                     "content type")),
    # site_down is matched first, so "temporarily overloaded" reads as an
    # outage rather than a blip. Keeping "temporarily" here would shadow it.
    ("transient", ("timed out", "timeout", "reset", "errno",
                   "network", "dns", "connection", "unreachable", "ssl",
                   "handshake", "certificate", "http2", "redirect",
                   "broken pipe", "incomplete read")),
]

_OUTCOME_CAUSE: dict[str, str] = {
    "429": "rate_limit",
    "503": "site_down",
    "challenge": "blocked",
    "empty": "parser_drift",
    "timeout": "transient",
    "search_ok": "",
    "ok": "",
}

# The cause vocabulary itself. observe() is called both ways round: the
# acquisition path hands it a raw outcome ("challenge", "timeout") and a
# caller that has already diagnosed the scraper hands it the cause
# ("blocked", "rate_limit"). Only the first form was recognised, so the
# second fell through to classify_error(), which could not match a cause
# name either and returned "unknown" -- the beliefs, the half-life, the ETA
# and the site-level verdict were then all computed for a cause we did not
# actually believe in.
_CAUSES = frozenset(HALF_LIVES)

# --------------------------------------------------------------- runtime

_ENGINE: dict[str, Any] = {
    "running": False, "probed": 0, "healed": 0, "rescued": 0,
    "predictive_treatments": 0, "probes_skipped_entropy": 0,
    "latency_warnings": 0, "query_tokens_quarantined": 0,
    "loop_restarts": 0, "last_heartbeat": None, "started_at": None,
    "last_probe_at": None,
}

_bandit = heal_math.ThompsonBandit()
_weibull = heal_math.WeibullRecovery()
_hazard = heal_math.RecoveryHazard()
_pid = heal_math.PIDController()

# Estimator caches, keyed by scraper id. Plain dicts on purpose: the test
# fixtures reset the engine with _kalman.clear() and friends, and a long-lived
# server must not leak one object per scraper id it has ever seen.
_kalman: dict[str, Any] = {}
_cusum: dict[str, Any] = {}
_holt: dict[str, Any] = {}
_markov: dict[str, Any] = {}
_latency: dict[str, Any] = {}
_storm: dict[str, Any] = {}
_est: dict[str, dict[str, Any]] = {}
_LEDGER: list[dict] = []
_save_dirty: dict[str, float] = {"ts": 0.0}
_loop_restarts: dict[str, int] = {"n": 0}
_canaries: dict[str, dict] = {}
_query_outcomes: dict[str, dict[str, list[bool]]] = {}
_quarantined: dict[str, set[str]] = {}
_last_save = [0.0]

_STATE: dict | None = None
_STATE_LOCK = threading.Lock()
_BUDGET_LOCK = threading.Lock()
_budget: dict[str, float] = {"tokens": 0.0, "ts": 0.0}

_running = False

# ---------------------------------------------------------------- fast media lane
#
# The statistical healer remains available for diagnosis/reporting, but it is
# too expensive to consult on every healthy search/download request: it touches
# the persisted state and several estimators. Media acquisition therefore has
# a tiny in-memory circuit/token lane. Unknown keys fall through to the full
# healer once; after that, healthy traffic stays O(1) and failures immediately
# create a bounded recovery decision. No timers/threads/LLM calls are used.
_FAST_LOCK = threading.Lock()
_FAST_MEDIA: dict[str, dict[str, Any]] = {}
FAST_BUCKET_CAP = 12.0
FAST_BUCKET_WINDOW_S = 60.0
FAST_FAILURE_COOLDOWN = {
    "rate_limit": 20.0,
    "blocked": 180.0,
    "site_down": 30.0,
    "parser_drift": 5.0,
    "transient": 3.0,
    "unknown": 5.0,
}
FAST_RECOVERY_MAX = 2
FAST_RECOVERY_CONFIRM_S = 2.0
_FAST_SITE_ALIASES = {
    "pexels": "pexels.com", "pixabay": "pixabay.com", "freesound": "freesound.org",
    "mixkit": "mixkit.co", "coverr": "coverr.co", "vidsplay": "vidsplay.com",
    "youtube": "youtube.com", "soundcloud": "soundcloud.com",
    "nasa": "nasa.gov", "wikimedia": "wikimedia.org", "archive": "archive.org",
}


def _fast_key(source: str, category: str = "stock", phase: str = "search") -> str:
    src = str(source or "").strip().lower().replace("www.", "")
    src = _FAST_SITE_ALIASES.get(src, src)
    base = site_key(src, category) or f"{src}|{category}"
    # Search and download are separate fast lanes. A burst of metadata
    # searches must not exhaust the token bucket for the actual accepted
    # media download that follows.
    return f"{base}|{str(phase or 'search').strip().lower()}"


def _fast_rec(key: str, now: float | None = None) -> dict[str, Any]:
    now = time.time() if now is None else float(now)
    rec = _FAST_MEDIA.get(key)
    if rec is None:
        rec = {"tokens": FAST_BUCKET_CAP, "ts": now, "cooldown": 0.0,
               "fails": 0, "ok": 0, "last": now, "cause": "",
               "phase": "", "recoveries": 0}
        _FAST_MEDIA[key] = rec
    elapsed = max(0.0, now - float(rec.get("ts", now)))
    if elapsed >= FAST_BUCKET_WINDOW_S:
        steps = int(elapsed // FAST_BUCKET_WINDOW_S)
        rec["tokens"] = min(FAST_BUCKET_CAP,
                             float(rec.get("tokens", 0.0)) + steps * FAST_BUCKET_CAP)
        rec["ts"] = now
    return rec


def media_admit(source: str, category: str = "stock",
                phase: str = "search") -> dict[str, Any]:
    """Fast request admission for a media source.

    Returns {known, allowed, wait, reason}. Unknown sources are returned with
    known=False so the caller can perform its one legacy healer check and then
    seed this fast lane from the outcome.
    """
    key = _fast_key(source, category, phase)
    now = time.time()
    with _FAST_LOCK:
        rec = _FAST_MEDIA.get(key)
        if rec is None:
            rec = _fast_rec(key, now)
            rec["tokens"] = max(0.0, float(rec.get("tokens", FAST_BUCKET_CAP)) - 1.0)
            return {"known": False, "allowed": True, "wait": 0.0,
                    "reason": "first_observation", "key": key}
        rec = _fast_rec(key, now)
        cooldown = max(0.0, float(rec.get("cooldown", 0.0)) - now)
        if cooldown > 0.0:
            cause = str(rec.get("cause") or "")
            if cause in {"rate_limit", "blocked"}:
                return {"known": True, "allowed": False, "wait": cooldown,
                        "reason": cause, "key": key}
            # Clear legacy cooldowns from query misses, parser errors, and bad
            # candidate URLs. Those do not mean the host is restricting traffic.
            rec["cooldown"] = 0.0
            rec["cause"] = ""
        if float(rec.get("tokens", 0.0)) < 1.0:
            # A local request-budget estimate is not evidence of a host ban.
            # Keep counting it for diagnostics, but allow the bounded query.
            rec["tokens"] = max(-FAST_BUCKET_CAP, float(rec.get("tokens", 0.0)) - 0.25)
            rec["last"] = now
            return {"known": True, "allowed": True, "wait": 0.0,
                    "reason": "soft_budget_bypassed", "key": key}
        rec["tokens"] = float(rec.get("tokens", 0.0)) - 1.0
        rec["last"] = now
        return {"known": True, "allowed": True, "wait": 0.0,
                "reason": "ok", "key": key}


def media_outcome(source: str, category: str = "stock", ok: bool = True,
                  cause: str | None = None, phase: str = "search") -> dict[str, Any]:
    """Update the fast lane from one search/download outcome."""
    key = _fast_key(source, category, phase)
    now = time.time()
    c = str(cause or "")
    if c not in HALF_LIVES:
        c = classify_error(c) if c else ""
    with _FAST_LOCK:
        rec = _fast_rec(key, now)
        rec["last"] = now
        rec["phase"] = str(phase)
        if ok:
            rec["ok"] = int(rec.get("ok", 0)) + 1
            # A concurrent request can finish successfully after another
            # request has just received a 429/403/parse failure. Do not let
            # that in-flight success erase fresh protection; require a short
            # clean confirmation window first.
            last_fail = float(rec.get("last_fail", 0.0) or 0.0)
            fresh_failure = int(rec.get("fails", 0)) > 0 and now - last_fail < FAST_RECOVERY_CONFIRM_S
            if not fresh_failure:
                rec["fails"] = 0
                rec["cause"] = ""
                rec["cooldown"] = 0.0
            # Successful requests add a small amount of budget capacity; this
            # mirrors the production AIMD ceiling without touching the heavy
            # controller on every request.
            rec["tokens"] = min(FAST_BUCKET_CAP, float(rec.get("tokens", 0.0)) + 0.25)
            return {"key": key, "allowed": True, "recovered": rec["recoveries"]}
        rec["fails"] = int(rec.get("fails", 0)) + 1
        rec["last_fail"] = now
        previous_cause = str(rec.get("cause") or "")
        previous_until = float(rec.get("cooldown", 0.0) or 0.0)
        rec["cause"] = c or "unknown"
        if c in {"rate_limit", "blocked"}:
            # Only an explicit provider throttle or access restriction cools
            # this host and reduces the fast-lane concurrency budget.
            base = FAST_FAILURE_COOLDOWN.get(c, FAST_FAILURE_COOLDOWN["unknown"])
            delay = min(COOLDOWN_CAP, base * (2 ** min(max(rec["fails"] - 1, 0), 4)))
            rec["cooldown"] = max(previous_until, now + delay)
            rec["tokens"] = max(0.0, min(FAST_BUCKET_CAP, float(rec.get("tokens", 0.0)) * 0.5))
            _ENGINE["healed"] = int(_ENGINE.get("healed", 0))
            return {"key": key, "allowed": False, "wait": delay,
                    "cause": c, "phase": phase, "failures": rec["fails"]}
        if previous_until > now and previous_cause in {"rate_limit", "blocked"}:
            # Keep an actual concurrent provider restriction in place.
            rec["cause"] = previous_cause
            rec["cooldown"] = previous_until
        else:
            rec["cause"] = c or "unknown"
            rec["cooldown"] = 0.0
        # Other failures remain visible in diagnostics but do not throttle the
        # next query. A failed phrase or broken candidate is not a rate limit.
        return {"key": key, "allowed": True, "wait": 0.0,
                "cause": c or "unknown", "phase": phase,
                "failures": rec["fails"]}


def media_failure(source: str, category: str = "stock", message: str = "",
                  phase: str = "search") -> dict[str, Any]:
    """Record a failure and return the bounded fast recovery decision."""
    cause = classify_error(message)
    state = media_outcome(source, category, ok=False, cause=cause, phase=phase)
    failures = int(state.get("failures", 1))
    if cause in ("rate_limit", "blocked"):
        action = "skip_source"
    elif cause == "parser_drift":
        action = "rescue_search" if phase == "search" else "next_candidate"
    elif cause in ("transient", "site_down"):
        action = "retry_once" if failures <= FAST_RECOVERY_MAX else "next_candidate"
    elif cause == "unknown":
        action = "next_candidate"
    else:
        action = "next_candidate"
    state["action"] = action
    state["cause"] = cause
    return state


def media_success(source: str, category: str = "stock", phase: str = "search") -> None:
    """Cheap success hook used by search and download paths."""
    media_outcome(source, category, ok=True, phase=phase)


def recover_search(scraper: Any, query: str, message: str = "",
                   opts: dict | None = None) -> list:
    """One bounded, no-LLM search recovery attempt.

    Policy is deliberately simple: rate-limit/block means switch sources;
    parser/format errors mean try the scraper's generic rescue once; network
    and transient failures get one immediate retry with a shorter timeout.
    Every branch is capped so the healer itself can never become the slowest
    part of acquisition.
    """
    opts = dict(opts or {})
    sid = str(getattr(scraper, "id", "") or "")
    cat = str(getattr(scraper, "category", "stock") or "stock")
    cause = classify_error(message)
    decision = media_failure(sid or getattr(scraper, "name", "scraper"), cat,
                             message, phase="search")
    if decision.get("action") == "skip_source":
        return []
    if not sid or bool(opts.get("healer_retry")):
        return []
    # Universal* already contains its own multi-source engine. Calling its
    # generic rescue here would recursively invoke that engine, so only the
    # ordinary site scrapers use the page-rescue rung from this coordinator.
    is_universal = scraper.__class__.__module__.endswith(".universal")
    if cause == "parser_drift" and not is_universal:
        try:
            rescued = rescue_empty(scraper, query, opts)
            if rescued:
                return rescued
        except Exception as exc:
            logger.debug("search rescue failed for %s: %s", sid, str(exc)[:80])
        return []
    if cause in ("rate_limit", "blocked"):
        return []
    if cause in ("transient", "site_down", "unknown", "parser_drift"):
        # Never sleep the full site cooldown on the recovery path. The fast
        # lane cools future traffic while this one retry gets a tiny bounded
        # delay appropriate to the failure class.
        delay = {"transient": 0.25, "site_down": 1.0,
                 "unknown": 0.25, "parser_drift": 0.0}.get(cause, 0.25)
        if delay:
            time.sleep(delay)
        try:
            retry_opts = dict(opts)
            retry_opts["healer_retry"] = True
            retry_opts["timeout_s"] = min(float(opts.get("timeout_s") or 6.0), 4.0)
            # Drop the most brittle tail of a search phrase on the retry. This
            # often fixes provider-specific query parser failures without an
            # extra LLM call or a second network engine.
            words = str(query or "").split()
            retry_query = " ".join(words[:6]) if len(words) > 6 else str(query or "")
            if retry_query:
                return [r for r in (scraper.search(retry_query, retry_opts) or [])
                        if isinstance(r, dict)][:max(1, int(opts.get("max_per_scraper") or 12))]
        except Exception as exc:
            logger.debug("one-shot search retry failed for %s: %s", sid, str(exc)[:80])
    return []


def fast_media_status() -> list[dict[str, Any]]:
    """Compact runtime view of the hot-path media healer state."""
    now = time.time()
    with _FAST_LOCK:
        out = []
        for key, rec in _FAST_MEDIA.items():
            out.append({
                "key": key,
                "tokens": round(float(rec.get("tokens", 0.0)), 2),
                "cooldown_s": round(max(0.0, float(rec.get("cooldown", 0.0)) - now), 2),
                "failures": int(rec.get("fails", 0)),
                "successes": int(rec.get("ok", 0)),
                "cause": rec.get("cause") or None,
                "phase": rec.get("phase") or None,
            })
        return sorted(out, key=lambda x: x["key"])


def reset_fast_media() -> None:
    with _FAST_LOCK:
        _FAST_MEDIA.clear()


def reset_runtime() -> None:
    """Drop in-memory estimators and ledgers. State on disk is untouched."""
    for cache in (_kalman, _cusum, _holt, _markov, _latency, _storm, _est,
                  _LEDGER, _canaries, _query_outcomes, _quarantined,
                  _topup_cache):
        cache.clear()
    reset_fast_media()
    _save_dirty["ts"] = 0.0
    _loop_restarts["n"] = 0
    _last_save[0] = 0.0
    global _bandit, _weibull, _hazard, _pid
    _bandit = heal_math.ThompsonBandit()
    _weibull = heal_math.WeibullRecovery()
    _hazard = heal_math.RecoveryHazard()
    _pid = heal_math.PIDController()


# ------------------------------------------------------------------ state
# healer.json is shared with heal_intel, which reads and writes the same dict
# through _load/_save.

def _state_path():
    from ..paths import home
    return home() / "healer.json"


def _blank_state() -> dict:
    return {"engine": {}, "scrapers": {}, "sites": {}, "history": []}


def _load() -> dict:
    """Return the shared state dict, reading healer.json once."""
    global _STATE
    with _STATE_LOCK:
        if _STATE is not None:
            return _STATE
        st = _blank_state()
        try:
            raw = json.loads(_state_path().read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                st.update({k: v for k, v in raw.items()
                           if k in ("engine", "scrapers", "sites", "history")})
        except FileNotFoundError:
            pass
        except Exception as exc:
            # A corrupt file must not stop the pipeline; start clean and let
            # the next _save overwrite it.
            logger.warning("healer.json unreadable, starting fresh: %s", exc)
        for key, blank in (("engine", {}), ("scrapers", {}),
                           ("sites", {}), ("history", [])):
            if not isinstance(st.get(key), type(blank)):
                st[key] = blank
        _STATE = st
        for k, v in _ENGINE.items():
            st["engine"].setdefault(k, v)
        return _STATE


def _save() -> None:
    """Persist state atomically; a truncated file would lose all learned state."""
    with _STATE_LOCK:
        st = _STATE
        if st is None:
            return
        st["engine"].update({k: v for k, v in _ENGINE.items()
                             if k not in ("running",)})
        path = _state_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1),
                           encoding="utf-8")
            os.replace(tmp, path)
            _last_save[0] = time.time()
        except Exception as exc:
            logger.warning("could not persist healer.json: %s", exc)


def _persist() -> None:
    """Save at most once per _SAVE_THROTTLE_S unless forced by flush()."""
    if _SAVE_THROTTLE_S <= 0 or time.time() - _save_dirty["ts"] >= _SAVE_THROTTLE_S:
        _save()
        _save_dirty["ts"] = time.time()


def _scraper_state(scraper_id: str) -> dict:
    """Per-scraper record, created on first use."""
    st = _load()
    rec = st["scrapers"].get(scraper_id)
    if rec is None:
        rec = {}
        st["scrapers"][scraper_id] = rec
    rec.setdefault("scraper_id", scraper_id)
    # healer.json outlives any one revision of this module, so a field can come
    # back in an older shape. Slicing a dict raises KeyError(slice) -- which is
    # how a stale "events" value turned into a failed video download. Normalise
    # here, at the one place records are read, rather than per call site.
    for list_field in ("events", "markov", "recovery_samples", "latency",
                       "treatment_path", "predictive_flags"):
        if not isinstance(rec.get(list_field), list):
            rec[list_field] = []
    for dict_field in ("beliefs", "_masses", "_mass_t", "kalman", "canary"):
        cur = rec.get(dict_field)
        if cur is not None and not isinstance(cur, dict):
            rec[dict_field] = {} if dict_field != "kalman" else None
    for num_field in ("health", "cooldown_until", "cooldown_mult", "next_probe",
                      "ok_streak", "fail_streak", "consecutive_fails",
                      "heals_total", "rescues_total", "storm_skipped",
                      "_obs_n", "_latency_calm"):
        if not isinstance(rec.get(num_field), (int, float)):
            rec.pop(num_field, None)
    for k, v in (("health", 0.5), ("events", []), ("beliefs", {}),
                 ("top", None), ("ok_streak", 0), ("fail_streak", 0),
                 ("consecutive_fails", 0), ("cooldown_until", 0.0),
                 ("cooldown_mult", 1.0), ("next_probe", 0.0),
                 ("status", "ok"), ("heals_total", 0), ("rescues_total", 0),
                 ("rescue_strategy", None), ("treatment_path", []),
                 ("_masses", {}), ("_mass_t", {}), ("kalman", None),
                 ("holt", None), ("markov", []), ("recovery_samples", []),
                 ("latency", []), ("ever_ok", False), ("last_outcome", None),
                 ("predictive_flags", []), ("storm_skipped", 0),
                 ("canary", None), ("latency_warming", False),
                 ("_latency_calm", 0),
                 ("_obs_n", 0),
                 ("_last_trend_flag", -999),
                 ("last_seen", 0.0), ("degraded_at", None)):
        rec.setdefault(k, v)
    return rec


# ------------------------------------------------------------- estimators

def _kalman_of(scraper_id: str) -> heal_math.KalmanHealth:
    """Health estimator, restored from the persisted {x, p} pair."""
    k = _kalman.get(scraper_id)
    if k is None:
        saved = _scraper_state(scraper_id).get("kalman") or {}
        k = heal_math.KalmanHealth(x0=float(saved.get("x", 0.5)),
                                   p0=float(saved.get("p", 0.25)))
        _kalman[scraper_id] = k
    return k


def _holt_of(scraper_id: str) -> heal_math.HoltTrend:
    h = _holt.get(scraper_id)
    if h is None:
        h = heal_math.HoltTrend()
        _holt[scraper_id] = h
    return h


def _cusum_of(scraper_id: str) -> heal_math.CUSUM:
    c = _cusum.get(scraper_id)
    if c is None:
        c = heal_math.CUSUM()
        _cusum[scraper_id] = c
    return c


def _markov_history(rec: dict) -> list:
    """The persisted state history, coerced to a list.

    healer.json outlives any one revision of this module, so a field can come
    back in an older shape. Slicing a dict raises KeyError(slice), which used
    to take snapshot() -- and every caller of it -- down over stale state.
    """
    hist = rec.get("markov")
    if isinstance(hist, list):
        return hist[-400:]
    if isinstance(hist, dict):
        # Older shape: a mapping of state -> count. Replaying it in count
        # order preserves the transition counts without inventing an order.
        out: list[str] = []
        for state, count in sorted(hist.items(), key=lambda kv: str(kv[0])):
            try:
                out.extend([str(state)] * max(0, int(count)))
            except (TypeError, ValueError):
                out.append(str(state))
        return out[-400:]
    return []


def _markov_for(scraper_id: str) -> heal_math.MarkovForecast:
    m = _markov.get(scraper_id)
    if m is None:
        m = heal_math.MarkovForecast()
        for state in _markov_history(_scraper_state(scraper_id)):
            m.update(str(state))
        _markov[scraper_id] = m
    return m


def _latency_of(scraper_id: str) -> heal_math.LatencyMonitor:
    mon = _latency.get(scraper_id)
    if mon is None:
        mon = heal_math.LatencyMonitor()
        _latency[scraper_id] = mon
    return mon


def _storm_of(scraper_id: str) -> heal_math.StormGuard:
    g = _storm.get(scraper_id)
    if g is None:
        g = heal_math.StormGuard()
        _storm[scraper_id] = g
    return g


def _ledger(entry: dict) -> None:
    """Append one engine event to the history ledger.

    A function rather than a bare list so that every writer stamps the time
    and the ring bound in one place -- an unbounded ledger in a process that
    runs for days is a slow leak.
    """
    entry.setdefault("t", time.time())
    _LEDGER.append(entry)
    del _LEDGER[:-200]
    st = _load()
    st["history"] = (st.get("history") or [])[-199:] + [dict(entry)]


def belief_entropy(scraper_id: str) -> float:
    """Shannon entropy of the diagnosis beliefs, 0 when there is nothing to
    distinguish. High entropy means we genuinely do not know what is wrong,
    which is exactly when a probe is worth paying for."""
    beliefs = _scraper_state(scraper_id).get("beliefs") or {}
    if not beliefs:
        return 0.0
    return heal_math.shannon_entropy(beliefs)


def _recompute_beliefs(rec: dict) -> dict:
    """Decay every error mass by its half-life, then normalise to beliefs.

    Masses are counts stamped with the time they were last added, so the decay
    is continuous: a cause seen once an hour ago has faded almost to nothing
    while one seen a second ago still dominates.
    """
    now = time.time()
    masses = rec.setdefault("_masses", {})
    stamps = rec.setdefault("_mass_t", {})
    for cause in list(masses):
        half = HALF_LIVES.get(cause, 3600.0)
        t0 = float(stamps.get(cause, now))
        dt = max(0.0, now - t0)
        masses[cause] = float(masses[cause]) * (0.5 ** (dt / half))
        stamps[cause] = now
        if masses[cause] < 1e-4:
            masses.pop(cause, None)
            stamps.pop(cause, None)
    total = sum(masses.values())
    beliefs = {c: m / total for c, m in masses.items()} if total > 0 else {}
    rec["beliefs"] = beliefs
    return beliefs


# ------------------------------------------------------------ observation

def classify_error(message: str) -> str:
    """Map a failure message to a cause. Order matters: '429' must win over a
    generic 'error', and 'challenge' must win over 'forbidden'."""
    if not message:
        return "unknown"
    low = str(message).lower()
    for cause, needles in _CAUSE_PATTERNS:
        for needle in needles:
            if needle in low:
                return cause
    return "unknown"


def observe(scraper_id: str, outcome: str, ok: bool = True,
            weight: float = 1.0) -> None:
    """Feed one outcome into the health model.

    `weight` grades the evidence (0 < w <= 1; larger values are clamped).
    A heartbeat or probe result says less about a scraper than a real search
    outcome, and callers pass a lower weight to say so. The parameter did
    not exist, so passing one raised TypeError -- the only way to feed the
    model was to assert full confidence in every sample.
    """
    rec = _scraper_state(scraper_id)
    now = time.time()
    if STORM_GUARD_ON and not _storm_of(scraper_id).admit(now):
        # Same-second burst: the sample is redundant. Ingesting 200 identical
        # failures would swamp the belief model and flush the event ring, and
        # tells us nothing 20 samples did not.
        rec["storm_skipped"] = int(rec.get("storm_skipped", 0)) + 1
        return
    outcome_s = str(outcome)
    cause = _OUTCOME_CAUSE.get(outcome_s)
    if cause is None and outcome_s in _CAUSES:
        cause = outcome_s           # already a cause: accept it as given
    if cause is None:
        cause = "" if ok else classify_error(outcome_s)

    k = _kalman_of(scraper_id)
    k.update(bool(ok), weight)
    rec["health"] = round(k.x, 4)
    rec["kalman"] = k.as_dict()

    _cusum_of(scraper_id).update(bool(ok))
    _holt_of(scraper_id).update(k.x)
    rec["markov"] = _markov_history(rec)[-399:] + ["ok" if ok else "fail"]
    _markov_for(scraper_id).update("ok" if ok else "fail")

    if ok:
        rec["ok_streak"] = int(rec.get("ok_streak", 0)) + 1
        rec["fail_streak"] = 0
        rec["consecutive_fails"] = 0
        rec["ever_ok"] = True
    else:
        rec["ok_streak"] = 0
        rec["fail_streak"] = int(rec.get("fail_streak", 0)) + 1
        rec["consecutive_fails"] = int(rec.get("consecutive_fails", 0)) + 1
        if cause:
            rec["_masses"][cause] = float(rec["_masses"].get(cause, 0.0)) + 1.0
            rec["_mass_t"][cause] = now

    # Site-level cause. One scraper failing is a scraper problem; two or
    # more members of the same host failing inside SITE_WINDOW is the host,
    # and that deserves one shared cooldown instead of N per-scraper ones.
    # Nothing on this path fed the site model before, so observe_site() only
    # ever saw traffic routed through the separate site_observe() helper: a
    # caller reporting outcomes the obvious way could never produce a
    # site-level diagnosis.
    _site_cause_update(scraper_id, bool(ok), cause, weight)

    beliefs = _recompute_beliefs(rec)
    rec["top"] = max(beliefs, key=lambda c: beliefs[c]) if beliefs else None
    _apply_status(rec, now)
    _watch_trend(rec, scraper_id)

    rec["last_outcome"] = str(outcome)
    rec["last_seen"] = now
    rec["events"] = (rec.get("events") or [])[-49:] + [
        {"k": str(outcome), "t": now, "ok": bool(ok), "scraper": scraper_id}]
    _persist()


def _apply_status(rec: dict, now: float) -> None:
    """Hysteresis on the Kalman health.

    Dropping below DEGRADE_BELOW degrades immediately. Recovering needs the
    estimate back above RECOVER_ABOVE *and* a run of RECOVER_STREAK successes:
    one lucky hit after a hard failure streak is not recovery, and treating it
    as such makes the scraper flap.
    """
    health = float(rec.get("health", 0.5))
    prev = rec.get("status", "ok")
    if health < DEGRADE_BELOW:
        if prev != "degraded":
            rec["degraded_at"] = now
        rec["status"] = "degraded"
    elif (prev == "degraded" and health >= RECOVER_ABOVE
          and int(rec.get("ok_streak", 0)) >= RECOVER_STREAK):
        rec["status"] = "ok"
        rec["heals_total"] = int(rec.get("heals_total", 0)) + 1
        _ENGINE["healed"] = int(_ENGINE.get("healed", 0)) + 1
        # How long the outage lasted, filed under the cause that dominated it.
        # Per-cause on purpose: a rate-limit outage and a site-down outage
        # recover on completely different timescales, and one pooled "recovery"
        # distribution would schedule probes wrongly for both.
        started = rec.get("degraded_at")
        if started:
            elapsed = max(1.0, now - float(started))
            beliefs = rec.get("beliefs") or {}
            cause = max(beliefs, key=lambda c: beliefs[c]) if beliefs else "unknown"
            _hazard.record(cause, elapsed)
            rec["recovery_samples"] = (rec.get("recovery_samples") or [])[-19:] + [
                {"cause": cause, "seconds": round(elapsed, 1)}]
        rec["degraded_at"] = None
    elif prev != "degraded":
        rec["status"] = "ok"


# ----------------------------------------------------------- trend watching

# Holt trend below this means health is falling fast enough to act on before
# the scraper has actually broken.
TREND_ALARM = -0.02
TREND_COOLDOWN_OBS = 5


def _watch_trend(rec: dict, scraper_id: str) -> None:
    """Act on a falling health trend before it becomes an outage.

    Backoff alone is reactive: by the time a scraper is degraded, requests
    have already been wasted on it. The Holt trend estimates the slope, so a
    sustained negative slope is treated while the scraper still looks healthy.
    """
    trend = _holt_of(scraper_id).b
    rec["_obs_n"] = int(rec.get("_obs_n", 0)) + 1
    flags = rec.setdefault("predictive_flags", [])
    if trend >= TREND_ALARM:
        return
    last = int(rec.get("_last_trend_flag", -999))
    if rec["_obs_n"] - last < TREND_COOLDOWN_OBS:
        return
    rec["_last_trend_flag"] = rec["_obs_n"]
    flags.append({"trend": round(trend, 4), "health": rec.get("health"),
                  "obs": rec["_obs_n"]})
    del flags[:-20]
    _ENGINE["predictive_treatments"] = int(
        _ENGINE.get("predictive_treatments", 0)) + 1
    _ledger({"scraper": scraper_id, "diagnosis": "predictive",
             "treatment": "schedule_probe", "outcome": "flagged",
             "detail": f"holt trend {trend:.3f}"})


# -------------------------------------------------------------- diagnosis

def diagnose(scraper_id: str) -> tuple[str | None, dict]:
    """Return (most likely cause, beliefs). (None, beliefs) when healthy."""
    rec = _scraper_state(scraper_id)
    beliefs = _recompute_beliefs(rec)
    if not beliefs:
        return None, {}
    top = max(beliefs, key=lambda c: beliefs[c])
    # A healthy scraper that failed once is not broken; require either a
    # dominant belief or a degraded estimate before proposing a treatment.
    if beliefs[top] < 0.5 and float(rec.get("health", 0.5)) > DEGRADE_BELOW:
        return None, beliefs
    return top, beliefs


def treat(scraper_id: str, diagnosis: str | None) -> dict:
    """Apply one Thompson-sampled treatment arm for the diagnosis."""
    rec = _scraper_state(scraper_id)
    cause = diagnosis or "unknown"
    arms = TREATMENT_ARMS.get(cause, TREATMENT_ARMS["unknown"])
    arm = _bandit.sample(arms)
    now = time.time()
    fails = int(rec.get("consecutive_fails", 0))

    if arm in ("cooldown_backoff", "long_cooldown", "slow_and_stagger",
               "rotate_identity", "retry_later"):
        base = 30.0 if arm in ("retry_later", "slow_and_stagger") else 120.0
        want = base * (2.0 ** min(fails, 5)) * float(rec.get("cooldown_mult", 1.0))
        want = min(want, COOLDOWN_CAP)
        rec["cooldown_until"] = max(float(rec.get("cooldown_until", 0.0)),
                                    now + want)
    if arm == "reduce_concurrency":
        rec["cooldown_mult"] = min(4.0, float(rec.get("cooldown_mult", 1.0)) * 1.5)
        rec["cooldown_until"] = max(float(rec.get("cooldown_until", 0.0)),
                                    now + min(60.0, COOLDOWN_CAP))
    # Every arm schedules a probe: even the ones that cool down must come
    # back, or the scraper is retired by neglect.
    delay = heal_math.staggered_interval(scraper_id, 120.0)
    rec["next_probe"] = max(float(rec.get("next_probe", 0.0)), now + delay)

    entry = {"treatment": arm, "diagnosis": cause, "t": now,
             "scraper": scraper_id}
    rec["treatment_path"] = (rec.get("treatment_path") or [])[-19:] + [entry]
    _ledger({"scraper": scraper_id, "diagnosis": cause, "treatment": arm})
    _persist()
    return {"treatment": arm, "diagnosis": cause, "scraper": scraper_id,
            "cooldown_until": rec["cooldown_until"],
            "next_probe": rec["next_probe"]}


def record_treatment_outcome(scraper_id: str, treatment: str, ok: bool) -> None:
    """Close the loop: tell the bandit whether the arm it picked worked."""
    if not treatment:
        return
    _bandit.reward(treatment, bool(ok))
    _persist()


# Guard against double-crediting one treatment: a single arm must produce at
# most one reward, or a scraper that fails, is treated, then fails again would
# punish the same arm twice and collapse exploration.
_CREDITED: set[str] = set()
_CREDITED_LOCK = threading.Lock()


def close_treatment(scraper_id: str, ok: bool) -> bool:
    """Credit the most recent *uncredited* treatment for this scraper.

    `treat()` picks an arm; nothing reported the result, so the Thompson
    bandit sampled from an untrained prior for the life of the project. This
    is the missing half of that loop, called from the search path on both the
    success and the failure branch.

    Returns True when a treatment was credited. Idempotent per treatment
    entry, so calling it on every search cannot double-count.
    """
    rec = _scraper_state(scraper_id)
    path = rec.get("treatment_path") or []
    if not path:
        return False
    entry = path[-1]
    treatment = entry.get("treatment") or ""
    if not treatment:
        return False
    # A treatment only counts as an outcome if the observation came after it.
    if float(entry.get("t", 0.0)) > float(rec.get("last_seen", 0.0)):
        return False
    key = f"{scraper_id}|{entry.get('t')}|{treatment}"
    with _CREDITED_LOCK:
        if key in _CREDITED:
            return False
        _CREDITED.add(key)
        if len(_CREDITED) > 4096:      # bounded; oldest entries are stale
            _CREDITED.clear()
            _CREDITED.add(key)
    record_treatment_outcome(scraper_id, treatment, ok)
    return True


def _recovery_ci(scraper_id: str) -> dict | None:
    """Confidence interval on the recovery ETA, from the observed samples.

    A point estimate of "recovers in 90s" is not actionable on its own; the
    spread is what tells you whether to trust it.
    """
    samples = [smp["seconds"] for smp in
               (_scraper_state(scraper_id).get("recovery_samples") or [])
               if isinstance(smp, dict) and smp.get("seconds")]
    if len(samples) < 2:
        return None
    mean = sum(samples) / len(samples)
    var = sum((x - mean) ** 2 for x in samples) / max(1, len(samples) - 1)
    se = (var / len(samples)) ** 0.5
    return {"low": round(max(0.0, mean - 1.96 * se), 1),
            "high": round(mean + 1.96 * se, 1), "n": len(samples)}


def _weibull_report() -> dict:
    """Per-cause Weibull recovery fits, where there is enough data to fit."""
    out: dict[str, Any] = {}
    samples_by_cause = getattr(_hazard, "samples", {}) or {}
    for cause, samples in samples_by_cause.items():
        # RecoveryHazard.record appends plain floats, not records.
        values = [float(v) for v in samples
                  if isinstance(v, (int, float)) and v > 0]
        if len(values) < 3:
            continue
        try:
            # RecoveryHazard already owns these samples. Repeated snapshots
            # must not append the same observations again.
            key = str(cause)
            current_n = len(_weibull.samples.get(key, []))
            if current_n != len(values):
                _weibull.samples[key] = list(values)
                _weibull._fit_cache.pop(key, None)
            fit = _weibull.fit(key)
            if fit:
                out[str(cause)] = fit
        except Exception as exc:
            logger.debug("weibull fit failed for %s: %s", cause, str(exc)[:80])
    return out


def recovery_eta(scraper_id: str, fallback: float = 300.0) -> float:
    """Expected seconds until this scraper recovers, from its own fitted
    recovery times. Falls back to the global fit, then to the constant."""
    rec = _scraper_state(scraper_id)
    samples = rec.get("recovery_samples") or []
    causes = {smp["cause"] for smp in samples if isinstance(smp, dict)}         if samples else set()
    for cause in causes:
        if _hazard.fit(cause):
            return float(_hazard.optimal_probe_delay(cause, fallback=fallback))
    return float(fallback)


# ------------------------------------------------------------ retry budget

def _budget_rate() -> tuple[float, float]:
    """(tokens per second, burst capacity) from config."""
    try:
        from .. import config as app_config
        cfg = app_config.load()
        per_min = float((cfg.get("limits") or {}).get("retry_budget_per_min", 600))
    except Exception:
        per_min = 600.0
    if per_min <= 0:
        per_min = 600.0
    rate = per_min / 60.0
    return rate, rate * 10.0


def retry_budget_reset() -> None:
    with _BUDGET_LOCK:
        _budget["tokens"] = _budget_rate()[1]
        _budget["ts"] = time.time()


def retry_budget_allow() -> bool:
    """Take one whole token from the global retry bucket, refilling by rate.

    Per-scraper backoff cannot see several scrapers failing at once, which is
    the realistic outage mode; this is the global ceiling on retry traffic.
    """
    with _BUDGET_LOCK:
        rate, cap = _budget_rate()
        now = time.time()
        if _budget["ts"] <= 0:
            _budget["ts"] = now
            _budget["tokens"] = cap
        _budget["tokens"] = min(cap, _budget["tokens"] + (now - _budget["ts"]) * rate)
        _budget["ts"] = now
        if _budget["tokens"] >= 1.0:
            _budget["tokens"] -= 1.0
            return True
        return False


# ------------------------------------------------------------- engine loop

def start() -> None:
    global _running
    _running = True
    _ENGINE["running"] = True
    _ENGINE["started_at"] = time.time()
    logger.info("healer engine started")


def stop() -> None:
    global _running
    _running = False
    _ENGINE["running"] = False


def is_running() -> bool:
    return _running


def _tokens(query: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", str(query).lower()) if len(t) >= 4]


def note_query_outcome(scraper_id: str, query: str, ok: bool = True) -> None:
    """Track per-query success and quarantine the TOKENS that keep failing.

    Tokens, not whole query strings: the same bad token shows up inside many
    different queries, and quarantining the full string only ever catches the
    exact phrasing that already failed.
    """
    slot = _query_outcomes.setdefault(scraper_id, {})
    hist = slot.setdefault(str(query), [])
    hist.append(bool(ok))
    del hist[:-20]
    if len(hist) >= 4 and not any(hist[-4:]):
        toxic = _quarantined.setdefault(scraper_id, set())
        for tok in _tokens(query):
            if tok not in toxic:
                toxic.add(tok)
                _ENGINE["query_tokens_quarantined"] = int(
                    _ENGINE.get("query_tokens_quarantined", 0)) + 1


def scrub_queries(scraper_id: str, queries: list) -> tuple[list, list]:
    """Split queries into (usable, dropped) using the quarantined tokens.

    Returns the offending TOKENS in the second list, not the queries, so the
    caller can log what it was protecting itself from.
    """
    toxic = _quarantined.get(scraper_id, set())
    if not toxic:
        return list(queries), []
    keep, dropped = [], []
    for q in queries:
        hits = [t for t in _tokens(q) if t in toxic]
        if hits:
            dropped.extend(hits)
        else:
            keep.append(q)
    return keep, dropped


def latency_timeout_s(scraper_id: str, default_s: float = 6.0,
                      floor_s: float = 3.0,
                      ceil_s: float = 20.0) -> float:
    """Per-scraper search timeout derived from observed latency.

    A fixed 25 s timeout is ~10x a healthy engine's response time, and it is
    paid in full by every query string of every scene of every retry attempt
    whenever one scraper is slow or dead. The healer already records
    per-scraper latency samples via observe_latency(), so the budget can
    follow reality instead of a guess.

    P95 of the last samples + a 2 s margin, clamped to [floor, ceil]. With no
    history the caller's default is used.
    """
    try:
        rec = _load()["scrapers"].get(scraper_id) or {}
        samples = [float(x) for x in (rec.get("latency") or []) if x]
    except Exception:
        samples = []
    if not samples:
        return float(default_s)
    samples.sort()
    idx = max(0, min(len(samples) - 1, int(round(0.95 * (len(samples) - 1)))))
    p95_ms = samples[idx]
    return max(floor_s, min(ceil_s, p95_ms / 1000.0 + 2.0))


def observe_latency(scraper_id: str, ms: float) -> None:
    """Feed a latency sample; warn when a scraper inflates against its peers."""
    rec = _scraper_state(scraper_id)
    rec["latency"] = (rec.get("latency") or [])[-49:] + [float(ms)]
    verdict = _latency_of(scraper_id).feed(float(ms))
    warming = bool(verdict.get("warming"))
    # Edge-triggered. Inflation is an episode, not a per-sample property:
    # counting every slow sample would report a hundred warnings for one
    # incident and make the counter meaningless.
    # Do not re-arm the episode until the monitor has been quiet for a run of
    # samples. warm is (|z| > 2.5 OR baseline-inflated); during a slowdown the
    # z-score spikes first and then settles while the baseline comparison takes
    # over, so a naive edge sees two episodes where there was one.
    if warming:
        rec["_latency_calm"] = 0
    else:
        rec["_latency_calm"] = int(rec.get("_latency_calm", 0)) + 1
    armed = int(rec.get("_latency_calm", 0)) >= LATENCY_REARM_SAMPLES
    # The latch is its own flag, NOT the instantaneous warm value: warm dips
    # False mid-episode while the z-score settles under the baseline term, and
    # copying it across would clear the latch and let the same incident warn
    # again two samples later.
    latched = bool(rec.get("latency_warming"))
    if not warming and armed:
        latched = False
    rec["latency_warming"] = latched or warming
    if warming and not latched:
        _ENGINE["latency_warnings"] = int(_ENGINE.get("latency_warnings", 0)) + 1
        now = time.time()
        # Proactive cooling: a scraper that has merely got slow is heading for
        # timeouts, so back off and re-probe later rather than keep paying for
        # requests that are about to fail.
        rec["next_probe"] = max(float(rec.get("next_probe", 0.0)), now + 90.0)
        rec["cooldown_until"] = max(float(rec.get("cooldown_until", 0.0)),
                                    now + 15.0)
        rec["top"] = "transient"
        rec["_masses"]["transient"] = float(
            rec["_masses"].get("transient", 0.0)) + 0.5
        rec["_mass_t"]["transient"] = now
        _ledger({"scraper": scraper_id, "diagnosis": "latency_inflation",
                 "treatment": "proactive_cooling",
                 "detail": f"mu {verdict.get('mu_ms')}ms z {verdict.get('z')}"})


def _richness(results: list) -> float:
    """Mean fraction of informative fields populated, 0..1.

    This is the signal that caught nothing before: a parser can keep returning
    the right NUMBER of items while quietly stopping to fill them in.
    """
    if not results:
        return 0.0
    keys = ("direct_url", "title", "duration", "keywords", "category")
    total = 0
    for r in results[:10]:
        if not isinstance(r, dict):
            continue
        for k in keys:
            v = r.get(k)
            if v not in (None, "", [], {}, 0, 0.0):
                total += 1
    return total / (len(results[:10]) * len(keys))


def set_canary(scraper_id: str, results: list, query: str) -> None:
    """Store a result set as the reference for this (scraper, query) pair.

    Comparison is strictly like-for-like: the same query returning different
    results is drift, a DIFFERENT query returning different results is just
    ordinary traffic. Comparing unconditionally was the original false
    positive that made this useless.
    """
    now = time.time()
    rec = _scraper_state(scraper_id)
    prev = _canaries.get(scraper_id)
    same_query = bool(prev) and str(prev.get("query")) == str(query)

    if same_query:
        old_rich = float(prev.get("richness", 0.0))
        new_rich = _richness(results or [])
        old_titles = set(prev.get("titles") or [])
        new_titles = {str(r.get("title", "")) for r in (results or [])[:10]}
        detail = None
        if old_rich >= 0.5 and new_rich <= old_rich * 0.5:
            detail = (f"richness collapsed {old_rich:.2f} -> {new_rich:.2f}")
        elif old_titles and new_titles and not (old_titles & new_titles):
            detail = "result set changed completely"
        else:
            for r in (results or [])[:5]:
                if isinstance(r, dict):
                    d = r.get("duration")
                    try:
                        if d is not None and (float(d) <= 0 or float(d) > 43200):
                            detail = f"implausible duration {d}"
                            break
                    except (TypeError, ValueError):
                        pass
        if detail:
            rec["events"] = (rec.get("events") or [])[-49:] + [
                {"k": "parser_drift", "t": now, "ok": False,
                 "scraper": scraper_id, "detail": detail}]
            rec["_masses"]["parser_drift"] = float(
                rec["_masses"].get("parser_drift", 0.0)) + 1.0
            rec["_mass_t"]["parser_drift"] = now
            _recompute_beliefs(rec)
            _ledger({"scraper": scraper_id, "diagnosis": "parser_drift",
                     "treatment": "canary", "detail": detail})
    _canaries[scraper_id] = {
        "query": str(query), "fields": _field_shape(results or []),
        "richness": _richness(results or []),
        "titles": [str(r.get("title", "")) for r in (results or [])[:10]],
        "t": now}
    rec["canary"] = {"query": str(query), "t": now,
                     "richness": round(_canaries[scraper_id]["richness"], 3),
                     "n": len(results or [])}
    _persist()


def _field_shape(results: list) -> dict:
    shape: dict[str, int] = {}
    for r in results:
        if isinstance(r, dict):
            for k, v in r.items():
                if v not in (None, "", [], {}):
                    shape[k] = shape.get(k, 0) + 1
    return shape


def canary_drift(scraper_id: str, results: list, query: str) -> dict:
    """Compare a fresh result set against the stored canary for the SAME query."""
    can = _canaries.get(scraper_id)
    if not can or str(query) != str(can.get("query")):
        return {"drift": False, "reason": "no comparable canary"}
    reasons = []
    new_titles = [str(r.get("title", "")) for r in results[:10]] if results else []
    old_titles = can.get("titles") or []
    if old_titles and new_titles and not (set(old_titles) & set(new_titles)):
        reasons.append("result set changed completely")
    new_shape = _field_shape(results or [])
    old_shape = can.get("fields") or {}
    missing = [k for k in old_shape if old_shape[k] >= 3 and new_shape.get(k, 0) == 0]
    if missing:
        reasons.append("fields disappeared: " + ",".join(sorted(missing)[:4]))
    for r in (results or [])[:5]:
        if isinstance(r, dict):
            d = r.get("duration")
            if d is not None and (float(d) <= 0 or float(d) > 43200):
                reasons.append("implausible duration")
                break
    return {"drift": bool(reasons), "reason": "; ".join(reasons)}


def _site_key(scraper: Any) -> str | None:
    """Budget key: "<host>|<category>", or None if the scraper has no site.

    Category-qualified on purpose. Stock and music both hit mixkit.co; with a
    host-only key, stock searches exhausted the shared budget and every music
    search was skipped, silently dropping the soundtrack.
    """
    try:
        site = heal_intel.site_of(scraper)
    except Exception:
        site = None
    if not site:
        return None
    cat = str(getattr(scraper, "category", "") or "stock")
    return f"{site}|{cat}"


def politeness_wait(scraper: Any) -> float:
    """Seconds to wait before this scraper's next request (0.0 = go)."""
    key = _site_key(scraper)
    if not key:
        return 0.0
    try:
        return float(heal_intel.politeness_wait(key))
    except Exception as exc:
        logger.warning("politeness_wait failed for %s: %s", key, str(exc)[:100])
        return 0.0


def budget_credit(scraper: Any, ok: bool = True, *,
                  outcome_already_observed: bool | None = None) -> None:
    """Grow (ok) or halve (429) this site|category's request budget.

    If the normal observe() path just recorded a site-level event, do not count
    the same result again. Standalone callers still fold their result in.
    """
    key = _site_key(scraper)
    if not key:
        return
    try:
        observed = outcome_already_observed
        if observed is None:
            observed = bool(heal_intel.site_of(scraper))
        heal_intel.budget_credit(key, ok, outcome_already_observed=observed)
    except Exception as exc:
        logger.warning("budget_credit failed for %s: %s", key, str(exc)[:100])


def budget_consume(scraper: Any) -> None:
    """Record one request against this site|category's budget."""
    key = _site_key(scraper)
    if not key:
        return
    try:
        heal_intel.budget_consume(key)
    except Exception as exc:
        logger.warning("budget_consume failed for %s: %s", key, str(exc)[:100])


# ------------------------------------------------- site-keyed (no scraper)
#
# Everything above keys the rate model off a *scraper object*: `_site_key`
# reads `scraper.BASE` / `scraper.search_url()` and `scraper.category`.
# `UniversalSource` has no scraper object -- it fans out to a dozen sites
# directly from one engine -- so it could not reach any of it. That is the
# measured gap: the budget was faithfully recorded but `politeness_wait` had
# exactly one caller (`heal_cycle`) and nothing on the live acquisition path
# invoked it, so no request was ever actually throttled.
#
# These wrappers take the key directly. They are deliberately fail-open: a
# healer fault must cost politeness, never footage.


def site_key(source: str, category: str = "stock") -> str | None:
    """Compose the same '<site>|<category>' shape `_site_key` produces.

    `source` may be a hostname or a logical source name ("mixkit"); either
    works as long as callers are consistent. Category-qualified for the same
    reason `_site_key` is: stock and music share a host, and a host-only key
    let stock searches starve the soundtrack.
    """
    try:
        s = str(source or "").strip()
        if not s:
            return None
        if "://" in s:
            s = urllib.parse.urlparse(s).netloc or s
        s = s.lower().replace("www.", "").strip("/")
        cat = str(category or "stock").strip() or "stock"
        return f"{s}|{cat}" if s else None
    except Exception:
        return None


def site_politeness_wait(key: str | None) -> float:
    """Seconds to wait before the next request to `key` (0.0 = go now)."""
    if not key:
        return 0.0
    try:
        # Clean up stale persisted site cooldowns left by older builds that
        # treated query misses/parser drift as host-wide outages. Keep a site
        # cooldown only when its latched verdict is a real rate limit/access
        # restriction; the normal adaptive request budget remains in force.
        site = heal_intel._site_rec(key)
        until = float(site.get("cooldown_until", 0.0) or 0.0)
        cause = site.get("top")
        if not cause:
            last = site.get("last_cause")
            cause = last.get("kind") if isinstance(last, dict) else last
        cause = str(cause or "").lower()
        if until > time.time() and cause not in {"429", "rate_limit", "challenge", "auth", "blocked"}:
            site["cooldown_until"] = 0.0
            site["top"] = None
            _persist()
        return float(heal_intel.politeness_wait(key))
    except Exception as exc:
        logger.warning("site_politeness_wait failed for %s: %s", key, str(exc)[:100])
        return 0.0


def site_cooldown(key: str | None) -> float:
    """Seconds of *site-cause* cooldown left on `key` (0.0 = not cooling)."""
    if not key:
        return 0.0
    try:
        return float(heal_intel.site_cooldown_remaining(key))
    except Exception as exc:
        logger.warning("site_cooldown failed for %s: %s", key, str(exc)[:100])
        return 0.0


def site_budget_consume(key: str | None) -> None:
    """Record one outbound request against `key`."""
    if not key:
        return
    try:
        heal_intel.budget_consume(key)
    except Exception as exc:
        logger.warning("site_budget_consume failed for %s: %s", key, str(exc)[:100])


def site_budget_credit(key: str | None, ok: bool = True,
                      *, outcome_already_observed: bool = False) -> None:
    """Grow (ok) or halve (throttled) `key`'s request budget."""
    if not key:
        return
    try:
        heal_intel.budget_credit(key, ok, outcome_already_observed=outcome_already_observed)
    except Exception as exc:
        logger.warning("site_budget_credit failed for %s: %s", key, str(exc)[:100])


def _site_cause_update(scraper_id: str, ok: bool, cause: str,
                       weight: float) -> None:
    """Feed one observation into the site model for shared-cause detection.

    Never raises: a broken site lookup must not cost the caller the
    per-scraper health update, which has already happened by this point.
    """
    try:
        from . import registry
        scraper = registry.get(str(scraper_id))
        if scraper is None:
            return
        site = heal_intel.site_of(scraper)
        if not site:
            return
        # _OUTCOME_CAUSE turns a raw outcome ("challenge") into a cause
        # ("blocked"), which is the vocabulary the site model keys its ETAs
        # by; KIND_ALIASES passes an already-normalised name straight
        # through. Success has no cause, so it reports the healthy signal.
        heal_intel.observe_site(str(scraper_id), site, cause or "ok",
                                ok, weight)
    except Exception as exc:
        logger.debug("site cause update failed for %s: %s",
                     scraper_id, str(exc)[:100])


def site_observe(source: str, key: str | None, kind: str, ok: bool) -> None:
    """Feed one success/failure for `key` into the site model.

    `kind` must be a heal_intel KIND_ALIASES key ("429", "timeout",
    "parser_drift", ...); "ok" is accepted and mapped to a healthy signal.
    """
    if not key:
        return
    try:
        heal_intel.observe_site(str(source or "universal"), key,
                                "ok" if ok else str(kind or "transient"), bool(ok))
    except Exception as exc:
        logger.warning("site_observe failed for %s: %s", key, str(exc)[:100])


def register_member(*args: Any, **kwargs: Any) -> None:
    """Enrol a scraper in the site model (delegates to heal_intel)."""
    try:
        if args:
            heal_intel.register_member(args[0])
    except Exception as exc:
        logger.warning("register_member failed: %s", str(exc)[:100])


# ----------------------------------------------------------------- probing

def _probe_one(scraper: Any) -> dict:
    sid = str(getattr(scraper, "id", "")) or scraper.__class__.__name__
    out: dict[str, Any] = {"scraper_id": sid, "ok": False}
    try:
        res = scraper.search("health probe", {"limit": 3}) or []
        out["ok"] = bool(res)
        out["results"] = len(res)
        if res:
            rec = _scraper_state(sid)
            rec["inconclusive_streak"] = 0
            rec["last_inconclusive_at"] = 0.0
            rec["next_probe"] = max(
                float(rec.get("next_probe", 0.0)),
                time.time() + heal_math.staggered_interval(sid, PROBE_BASE_INTERVAL_S))
            observe(sid, "search_ok", True)
        else:
            # An empty page is NOT a failure. The search completed; the
            # query just matched nothing, which is an ordinary outcome for
            # a query as arbitrary as "health probe". Recording it as
            # "empty"/parser_drift taught the model that a perfectly healthy
            # scraper was broken -- one phantom failure per scraper per
            # sweep, forever -- and then cooldowns piled onto sites that
            # had done nothing wrong. Real parser drift is detected where
            # it actually happens, in _watch_trend on live searches.
            out["inconclusive"] = True
            rec = _scraper_state(sid)
            rec["inconclusive_streak"] = int(rec.get("inconclusive_streak", 0)) + 1
            rec["last_inconclusive_at"] = time.time()
            if rec["inconclusive_streak"] == INCONCLUSIVE_BACKOFF_AFTER:
                # Worth ONE attempt at fixing it. A scraper that answers a
                # plain query with nothing is either genuinely empty or its
                # page shape moved, and only a treatment can tell us which.
                # Once, at the point the backoff starts -- not on every
                # sweep, and not scored as a failure (see above), so a
                # healthy-but-niche scraper is not punished for it.
                try:
                    out["heal"] = heal_cycle(scraper)
                except Exception as exc:
                    out["heal_error"] = str(exc)[:120]
            # And it is not worth repeating, either. A probe that answered
            # "nothing" carries no information about health, so re-running
            # it on the next sweep buys nothing and costs the site a
            # request. Back off on the existing probe schedule instead.
            rec["next_probe"] = max(
                float(rec.get("next_probe", 0.0)),
                time.time() + heal_math.staggered_interval(
                    sid, min(COOLDOWN_CAP,
                             PROBE_BASE_INTERVAL_S
                             * 2.0 ** (rec["inconclusive_streak"] - 1))))
    except Exception as exc:
        out["error"] = str(exc)[:120]
        observe(sid, str(exc)[:80], False)
    _ENGINE["probed"] = int(_ENGINE.get("probed", 0)) + 1
    _ENGINE["last_probe_at"] = time.time()
    return out


def probe_all(force: bool = False) -> dict:
    """Probe every registered scraper, skipping ones we are already sure about.

    Emits start/done events: this runs in the background, so without them the
    caller has no way to tell a slow sweep from a dead one.
    """
    from . import registry
    results = []
    started = time.time()
    skipped_disabled = 0
    skipped_cooldown = 0
    skipped_inconclusive = 0
    skipped_not_due = 0
    bus.emit("healer_probe_started", {"force": bool(force)})
    for scraper in registry.list_scrapers():
        sid = str(getattr(scraper, "id", ""))
        # Disabled scrapers are not probed. `force` overrides the entropy
        # gate below, not the operator's on/off switch: a scraper the user
        # turned off gets no traffic from us at all. Probing it anyway spent
        # that site's rate limit for nothing, and on a site that had banned
        # us it was the one thing guaranteed to keep us banned. It also
        # meant a "hermetic" test suite did real network I/O on every
        # disabled scraper, once per probe sweep.
        if sid and not registry.is_enabled(sid):
            skipped_disabled += 1
            continue
        if sid and float(_scraper_state(sid).get("cooldown_until", 0.0)) > time.time():
            # Cooling down. treat() sets this precisely so we stop touching a
            # site that is rate-limiting or blocking us, and nothing on the
            # probe path honoured it: the engine would declare "back off for
            # eight minutes" and then hit the same host on the very next
            # sweep. That is the opposite of a backoff, and it is also what
            # keeps a banned site banned. `force` does not override it --
            # force overrides the entropy gate, which is a judgement about
            # information value, not a promise to a third party.
            skipped_cooldown += 1
            continue
        if sid:
            rec = _scraper_state(sid)
            streak = int(rec.get("inconclusive_streak", 0))
            # Timed off the last inconclusive PROBE, not off next_probe:
            # next_probe is shared with treat() and the latency watcher, so
            # keying the backoff off it let an unrelated writer shorten it,
            # and keying the streak reset off live search successes meant a
            # scraper answering real queries fine never earned any backoff
            # at all. The two questions are different -- "does this scraper
            # work?" (live traffic answers it) and "will this probe query
            # return anything?" (only a probe can answer it).
            since = time.time() - float(rec.get("last_inconclusive_at", 0.0) or 0.0)
            backoff = min(COOLDOWN_CAP,
                          120.0 * 2.0 ** max(0, streak - INCONCLUSIVE_BACKOFF_AFTER))
            if streak >= INCONCLUSIVE_BACKOFF_LAST and backoff >= COOLDOWN_CAP:
                # This probe query has never once returned a result, and we
                # have asked it enough times to be sure. Park it at the
                # longest backoff there is. `force` does not lift this: a
                # forced sweep is a request for coverage of the scrapers
                # that can answer, not a licence to keep spending a site's
                # quota on a query that provably returns nothing. Only a
                # live search that actually succeeds clears it.
                skipped_inconclusive += 1
                continue
            if streak >= INCONCLUSIVE_BACKOFF_AFTER and since < backoff:
                skipped_inconclusive += 1
                continue
        if not force and sid:
            rec = _scraper_state(sid)
            # Not due yet. treat() and the latency watcher both schedule
            # `next_probe` ~120s out, and probe_all() used to ignore it
            # outright -- so a caller that swept often (the probe loop does,
            # every tick) re-hit every scraper on every sweep regardless of
            # what the engine had just decided about that scraper's cadence.
            # The information-value gate below was the only brake, and it
            # only binds once beliefs have concentrated.
            if float(rec.get("next_probe", 0.0)) > time.time():
                skipped_not_due += 1
                continue
            # Information value: when beliefs are already concentrated,
            # another probe cannot change the diagnosis.
            if (belief_entropy(sid) < PROBE_MIN_ENTROPY
                    and rec.get("ever_ok")):
                _ENGINE["probes_skipped_entropy"] = int(
                    _ENGINE.get("probes_skipped_entropy", 0)) + 1
                continue
        res = _probe_one(scraper)
        results.append(res)
        if not res.get("ok") and res.get("error") and not res.get("inconclusive"):
            # A probe that raised is a diagnosed failure, and this is the one
            # place in the engine that both knows a scraper is broken and
            # holds the object. Nothing called heal_cycle() before -- start()
            # only flips a flag, there is no background loop -- so the engine
            # accumulated diagnoses it never acted on, the treatments were
            # never applied, and the Thompson bandit never got an outcome to
            # learn from. Bounded by MAX_LADDER_STEPS, and the cooldown the
            # treatment sets keeps the next sweeps away.
            try:
                res["heal"] = heal_cycle(scraper)
            except Exception as exc:
                res["heal_error"] = str(exc)[:120]
    _ENGINE["last_heartbeat"] = time.time()
    _persist()
    ok = sum(1 for r in results if r.get("ok"))
    bus.emit("healer_probe_done",
             {"probed": len(results), "ok": ok,
              "skipped": int(_ENGINE.get("probes_skipped_entropy", 0)),
              "skipped_disabled": skipped_disabled,
              "skipped_cooldown": skipped_cooldown,
              "skipped_inconclusive": skipped_inconclusive,
              "skipped_not_due": skipped_not_due,
              "elapsed_s": round(time.time() - started, 2)})
    return {"probed": len(results), "results": results,
            "skipped_disabled": skipped_disabled,
            "skipped_cooldown": skipped_cooldown,
            "skipped_inconclusive": skipped_inconclusive}


# How many treatment rungs to try before giving up on a scraper. Bounded so a
# persistently broken site cannot hold the search path open.
MAX_LADDER_STEPS = 4


def heal_cycle(scraper: Any = None, query: str = "",
               results: list | None = None) -> dict:
    """One full diagnose -> treat -> verify loop, escalating on failure.

    A single treatment is a guess. This applies one, checks whether the
    scraper actually answers, and escalates to the next rung if not -- which
    is what makes the Thompson arms comparable, since each gets credited only
    for the state it actually left the scraper in.
    """
    sid = str(getattr(scraper, "id", "")) if scraper is not None else ""
    if not sid:
        return {"diagnosis": None, "recovered": False, "steps": [],
                "reason": "no scraper"}
    from . import registry

    diagnosis, _beliefs = diagnose(sid)

    # Parser drift is not fixed by waiting: re-parse the page instead.
    if diagnosis == "parser_drift" and scraper is not None:
        rescued = rescue_empty(scraper, query)
        steps = [{"step": "rescue_generic", "candidates": len(rescued)}]
        recovered = len(rescued) >= 5
        if recovered:
            record_treatment_outcome(sid, "rescue_generic", True)
            observe(sid, "search_ok", True)
        return {"diagnosis": diagnosis, "recovered": recovered, "steps": steps,
                "rescue": {"candidates": len(rescued),
                           "strategy": _scraper_state(sid).get("rescue_strategy")}}

    steps: list[dict] = []
    for _ in range(MAX_LADDER_STEPS):
        action = treat(sid, diagnosis or "unknown")
        steps.append({"step": action["treatment"], "diagnosis": diagnosis,
                      "cooldown_until": action.get("cooldown_until")})
        wait = politeness_wait(scraper) if scraper is not None else 0.0
        if wait:
            time.sleep(min(wait, 5.0))
        try:
            health = registry.check_health(scraper)
        except Exception as exc:
            health = {"status": "unknown", "message": str(exc)[:80]}
        ok = str(health.get("status")) == "ok"
        record_treatment_outcome(sid, action["treatment"], ok)
        if ok:
            observe(sid, "search_ok", True)
            return {"diagnosis": diagnosis, "recovered": True, "steps": steps,
                    "health": health}
        observe(sid, str(health.get("message", "degraded"))[:80], False)
    return {"diagnosis": diagnosis, "recovered": False, "steps": steps}


def _drill_page() -> str:
    """A synthetic result page for the self-test.

    Deliberately not the scraper's real page: a self-test that needs the open
    internet will report the engine broken whenever the network is down, which
    is exactly when you least want a false alarm.
    """
    items = "".join(
        '<a href="https://cdn.example.com/videos/clip%d.mp4">Ocean clip %d</a>'
        % (i, i) for i in range(8))
    return "<html><body>%s</body></html>" % items


def _drill_one(scraper: Any, failure: str, query: str = "health probe") -> dict:
    """Inject one failure class into one scraper and verify the response."""
    sid = str(getattr(scraper, "id", ""))
    reset(sid)
    out: dict[str, Any] = {"scraper_id": sid, "failure": failure, "ok": False}
    if failure == "parser_drift":
        for _ in range(4):
            observe(sid, "search_ok", True)
        for _ in range(3):
            observe(sid, "empty", False)
        diagnosis = diagnose(sid)[0]
        rescued = rescue_empty(scraper, query, page=_drill_page())
        out.update({"diagnosis": diagnosis, "rescued": len(rescued),
                    "strategy": _scraper_state(sid).get("rescue_strategy"),
                    "ok": bool(diagnosis == "parser_drift" and len(rescued) >= 5)})
        return out
    for _ in range(4):
        observe(sid, failure, False)
    rec = _scraper_state(sid)
    diagnosis = diagnose(sid)[0]
    action = treat(sid, diagnosis or classify_error(failure))
    degraded = rec.get("status") == "degraded"
    scheduled = float(rec.get("next_probe", 0.0)) > time.time()
    cooled = float(rec.get("cooldown_until", 0.0)) > time.time()
    out.update({"diagnosis": diagnosis, "treatment": action.get("treatment"),
                "degraded": degraded, "scheduled": scheduled,
                "ok": bool(degraded and diagnosis and (scheduled or cooled))})
    return out


def drill(scraper: Any = None, scraper_id: str = "") -> dict:
    """Fault-injection self-test for the failure mode that costs footage.

    With no argument it walks the registered scrapers until one can actually
    exercise the rescue path: on a live box the first scraper is usually a
    synthetic one with no fetchable search page, and picking it would make the
    self-test report failure forever without anything being wrong.
    """
    from . import registry
    candidates = [scraper] if scraper is not None else list(registry.list_scrapers())
    if scraper_id:
        candidates = [registry.get(scraper_id)]
    last: dict[str, Any] = {"ok": False, "reason": "no scraper registered"}
    for cand in candidates:
        if cand is None:
            continue
        report = _drill_one(cand, "parser_drift")
        if report["ok"]:
            return report
        last = report
    return last


DRILL_CLASSES = ("parser_drift", "429", "timeout", "503")


def drill_all() -> dict:
    """Run the self-test across every failure class.

    Keyed by failure class rather than by scraper: the question this answers
    is "does the engine handle each kind of breakage", not "is scraper X ok".
    """
    from . import registry
    drills: dict[str, dict] = {}
    scrapers = list(registry.list_scrapers())
    for failure in DRILL_CLASSES:
        best: dict[str, Any] = {"ok": False, "reason": "no scraper registered"}
        for cand in scrapers:
            report = _drill_one(cand, failure)
            if report["ok"]:
                best = report
                break
            best = report
        drills[failure] = best
    return {"ok": all(d["ok"] for d in drills.values()), "drills": drills,
            "drilled": len(drills)}


def fetch_ladder(scraper: Any, query: str) -> tuple[str, str, list]:
    """Walk the fetch ladder and return (page, channel, candidates).

    Direct page first; if that is blocked or empty, fall back to the site's
    RSS feed. The feed rung is not decorative -- plenty of stock sites 403
    their search HTML to non-browser clients while leaving the feed open, and
    a feed carries titles and enclosure URLs, which is all the pipeline needs.
    """
    from .scrapers import web_helpers

    # Rung 1: the page the scraper would normally parse.
    try:
        page = web_helpers.fetch(scraper.search_url(query), timeout=20)
    except Exception as exc:
        logger.debug("ladder direct failed for %s: %s",
                     getattr(scraper, "id", "?"), str(exc)[:100])
        page = ""
    if page:
        return page, "direct", []

    # Rung 2: the RSS/Atom feed.
    feed_url = ""
    for attr in ("feed_url", "feed"):
        fn = getattr(scraper, attr, None)
        if callable(fn):
            try:
                feed_url = fn(query) or ""
                break
            except Exception:
                feed_url = ""
    if not feed_url:
        try:
            feed_url = _feed_url(scraper.search_url(query))
        except Exception:
            feed_url = ""
    if feed_url:
        try:
            text = web_helpers.fetch(feed_url, timeout=20)
        except Exception as exc:
            logger.debug("ladder feed failed: %s", str(exc)[:100])
            text = ""
        if text:
            cands = _parse_feed_candidates(scraper, text)
            if cands:
                return text, "feed", cands
    return "", "none", []


def _parse_feed_candidates(scraper: Any, text: str) -> list:
    """Parse a feed into candidates, preferring the shared feedparse module."""
    sid = str(getattr(scraper, "id", ""))
    name = str(getattr(scraper, "name", "Site"))
    cat = str(getattr(scraper, "category", "stock") or "stock")
    try:
        from . import feedparse
        return feedparse.parse_feed(text, sid, name, cat)
    except Exception as exc:
        logger.debug("feedparse unavailable, using local parser: %s",
                     str(exc)[:100])
    out = []
    for item in parse_feed(text):
        item["scraper_id"] = sid
        item.setdefault("extra", {})["rescue"] = True
        out.append(item)
    return out


def _feed_url(url: str) -> str:
    if not url:
        return ""
    for suffix in ("/feed", "/rss", "?format=rss"):
        if url.endswith(suffix):
            return url
    return url.split("?")[0].rstrip("/") + "/feed"


def parse_feed(text: str) -> list:
    """Minimal RSS/Atom item extraction, no external dependency."""
    import re
    items: list[dict] = []
    for block in re.findall(r"<item[\s>].*?</item>|<entry[\s>].*?</entry>",
                            text or "", re.S | re.I):
        def pick(tag: str) -> str:
            m = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", block, re.S | re.I)
            if not m:
                return ""
            val = m.group(1).strip()
            cd = re.search(r"<!\[CDATA\[(.*?)\]\]>", val, re.S)
            return (cd.group(1) if cd else val).strip()
        link = pick("link")
        if not link:
            m = re.search(r'<link[^>]*href="([^"]+)"', block, re.I)
            link = m.group(1) if m else ""
        items.append({"title": pick("title"), "direct_url": link,
                      "extra": {"feed": True}})
    return items


# ------------------------------------------------------------------ rescue

def rescue_empty(scraper: Any, query: str, opts: dict | None = None,
                 page: str | None = None) -> list:
    """Re-fetch an empty result page and extract from it generically.

    Only attempted for a scraper that HAS worked before: one that never
    returned anything is not "drifted", and hammering it is pointless.

    Two tiers. First a synthesized parser learned earlier for this scraper or
    site, which is nearly free. Otherwise the resilient strategy battery
    (JSON-LD, video tags, embedded JSON, CDN links) runs, and its evidence is
    fed to heal_synth so the NEXT drift on the same site costs nothing.
    """
    sid = str(getattr(scraper, "id", ""))
    rec = _scraper_state(sid)
    if not rec.get("ever_ok"):
        return []
    if page is None:
        try:
            url = scraper.search_url(query)
            from .scrapers import web_helpers
            page = web_helpers.fetch(url, timeout=20)
        except Exception as exc:
            logger.warning("rescue fetch failed for %s: %s", sid, str(exc)[:120])
            return []
    if not page:
        return []

    cat = str(getattr(scraper, "category", "stock") or "stock")
    site = _site_key(scraper) or str(getattr(scraper, "id", ""))
    site = site.split("|")[0]

    # Tier 1: a parser we already learned.
    parser = None
    try:
        from . import heal_synth
        parser = heal_synth.get(sid) or heal_synth.get_for_site(site)
        if isinstance(parser, tuple):
            parser = parser[1]
        if parser is not None:
            cands = parser.apply(page, cat, sid)
            if cands:
                return _finish_rescue(rec, sid, cands, "synth")
    except Exception as exc:
        logger.debug("synth parser unavailable: %s", str(exc)[:120])

    # Tier 2: the strategy battery, then learn from what it found.
    try:
        from . import heal_synth, resilient
        evidence = resilient.extract_media(page, cat, sid, site)
        if not evidence:
            return []
        learned = None
        if len(evidence) >= heal_synth.MIN_EVIDENCE:
            learned = heal_synth.learn(sid, site, page, evidence)
        strategy = "synth" if learned is not None else _dominant_strategy(evidence)
        return _finish_rescue(rec, sid, evidence, strategy)
    except Exception as exc:
        logger.warning("rescue extraction failed for %s: %s", sid, str(exc)[:120])
        return []


def _dominant_strategy(evidence: list) -> str:
    counts: dict[str, int] = {}
    for c in evidence:
        st = str((c.get("extra") or {}).get("rescue_strategy", "cdn_links"))
        counts[st] = counts.get(st, 0) + 1
    return max(counts, key=lambda k: counts[k]) if counts else "cdn_links"


def _finish_rescue(rec: dict, sid: str, cands: list, strategy: str) -> list:
    """Label, count and ledger a successful rescue."""
    out = []
    for c in cands:
        c = dict(c)
        c["scraper_id"] = sid
        extra = dict(c.get("extra") or {})
        extra["rescue"] = True
        extra["rescue_strategy"] = strategy
        c["extra"] = extra
        out.append(c)
    rec["rescues_total"] = int(rec.get("rescues_total", 0)) + 1
    rec["rescue_strategy"] = strategy
    _ENGINE["rescued"] = int(_ENGINE.get("rescued", 0)) + 1
    _ledger({"scraper": sid, "diagnosis": "parser_drift",
             "treatment": "rescue_" + strategy, "recovered": len(out)})
    observe(sid, "search_ok", True)
    _persist()
    return out


def top_up(scraper: Any, query: str, results: list,
           min_total: int = 6, opts: dict | None = None) -> list:
    """Pad a thin result pool from the same page the scraper already fetched.

    Walks the fetch ladder exactly once. A top-up that re-fetched per missing
    candidate would multiply request volume on precisely the sources that are
    already struggling to return a full set.
    """
    have = list(results or [])
    # registry.py passes its opts dict positionally here; accept either shape
    # rather than raising int() on a dict inside the search path.
    if isinstance(min_total, dict):
        opts = min_total
        min_total = 0
    want = int(min_total or (opts or {}).get("want", 6) or 6)
    if len(have) >= want:
        return have
    sid = str(getattr(scraper, "id", ""))
    # Re-fetch guard. top_up fires on every thin pool, and thin pools are what
    # a struggling source produces -- re-walking the ladder per call would
    # hammer exactly the source that is already failing.
    cache_key = f"{sid}|{query}"
    cached = _topup_cache.get(cache_key)
    now = time.time()
    if cached is not None and now - cached["t"] < TOPUP_GUARD_S:
        page, channel, feed_cands = cached["page"], cached["channel"], cached["cands"]
    else:
        try:
            page, channel, feed_cands = fetch_ladder(scraper, query)
        except Exception as exc:
            logger.debug("top_up ladder failed for %s: %s", sid, str(exc)[:120])
            return have
        _topup_cache[cache_key] = {"t": now, "page": page,
                                   "channel": channel, "cands": list(feed_cands or [])}
        if len(_topup_cache) > 512:
            oldest = sorted(_topup_cache, key=lambda k: _topup_cache[k]["t"])
            for k in oldest[: len(_topup_cache) - 512]:
                _topup_cache.pop(k, None)
    extra: list[dict] = list(feed_cands or [])
    if page and len(have) + len(extra) < want:
        extra += _extract_from_page(scraper, page)
    seen = {str(c.get("direct_url", "")) for c in have if c.get("direct_url")}
    merged = list(have)
    for cand in extra:
        if len(merged) >= want:
            break
        url = str(cand.get("direct_url", ""))
        if not url or url in seen:
            continue
        seen.add(url)
        cand = dict(cand)
        cand["scraper_id"] = sid
        extra_meta = dict(cand.get("extra") or {})
        extra_meta["rescue"] = True
        extra_meta["channel"] = channel
        cand["extra"] = extra_meta
        merged.append(cand)
    if len(merged) > len(have):
        _ledger({"scraper": sid, "diagnosis": "thin_results",
                 "treatment": "top_up", "recovered": len(merged) - len(have),
                 "detail": f"channel={channel}"})
    return merged


def _extract_from_page(scraper: Any, page: str) -> list:
    """Media candidates from a raw page, via the shared strategy battery."""
    sid = str(getattr(scraper, "id", ""))
    cat = str(getattr(scraper, "category", "stock") or "stock")
    try:
        from . import resilient
        return resilient.extract_media(page, cat, sid, sid)
    except Exception as exc:
        logger.debug("top_up extraction failed for %s: %s", sid, str(exc)[:120])
        return []


# ---------------------------------------------------------------- reporting

def belief(scraper_id: str) -> dict:
    rec = _scraper_state(scraper_id)
    return {"state": rec.get("status", "ok"),
            "health": float(rec.get("health", 0.5)),
            "beliefs": dict(rec.get("beliefs") or {}),
            "cooldown": max(0.0, float(rec.get("cooldown_until", 0.0)) - time.time()),
            "top": diagnose(scraper_id)[0]}


def engine_status() -> dict:
    _load()
    return dict(_ENGINE)


def snapshot() -> dict:
    """Full engine view: counters, per-scraper rows, ledger, sites, forecasts."""
    st = _load()
    rows = []
    for sid, rec in st.get("scrapers", {}).items():
        k = _scraper_state(sid).get("kalman") or {}
        ent = belief_entropy(sid)
        try:
            cusum_state = _cusum_of(sid).__dict__
        except Exception:
            cusum_state = {}
        rows.append({
            "scraper_id": sid,
            "health": float(rec.get("health", 0.5)),
            "status": rec.get("status", "ok"),
            "beliefs": dict(rec.get("beliefs") or {}),
            "entropy": round(ent, 4),
            "belief_entropy": round(ent, 4),
            "kalman_p": float(k.get("p", 0.25)),
            "kalman_gain": round(k.get("p", 0.25) /
                                 (k.get("p", 0.25) + 0.05), 4),
            "holt_trend": round(_holt_of(sid).b, 5),
            "holt_forecast": round(_holt_of(sid).forecast(3), 4),
            "cusum": {kk: round(float(vv), 4)
                      for kk, vv in cusum_state.items()
                      if isinstance(vv, (int, float))},
            # 30 minutes ahead, at the 5-minute probe cadence.
            "markov_30m": _markov_for(sid).predict(6),
            "markov": _markov_for(sid).predict(3),
            "recovery_eta_s": round(recovery_eta(sid), 1),
            "recovery_eta_ci": _recovery_ci(sid),
            "latency": list(rec.get("latency") or [])[-20:],
            "query_risk_tokens": sorted(_quarantined.get(sid, set())),
            "predictive_flags": list(rec.get("predictive_flags") or []),
            "storm_skipped": int(rec.get("storm_skipped", 0)),
            "canary": rec.get("canary"),
            "canary_age_s": (round(time.time() - float(rec["canary"]["t"]), 1)
                             if isinstance(rec.get("canary"), dict)
                             and rec["canary"].get("t") else None),
            "cooldown": max(0.0, float(rec.get("cooldown_until", 0.0)) - time.time()),
            "heals_total": int(rec.get("heals_total", 0)),
            "rescues_total": int(rec.get("rescues_total", 0)),
        })
    hazard = {}
    for cause in list(HALF_LIVES):
        fit = _hazard.fit(cause)
        if fit:
            hazard[cause] = fit
    forecasts = {}
    try:
        for site, srec in (st.get("sites") or {}).items():
            forecasts[site] = {
                "health": srec.get("health"),
                "budget": srec.get("budget"),
                "used": srec.get("budget_used"),
                # The shared-cause verdict. observe_site() computes it,
                # cools the whole site down over it and keys the ETA off it
                # -- and the snapshot dropped it, so the one thing a caller
                # most wants to know ("which host is down, and why") was
                # unreachable from the API and the UI.
                "top": srec.get("top"),
                "last_cause": srec.get("last_cause"),
                "causes_seen": dict(srec.get("causes_seen") or {}),
                "members": list(srec.get("members") or []),
                "cooldown": max(
                    0.0,
                    float(srec.get("cooldown_until", 0.0) or 0.0) - time.time()),
            }
    except Exception as exc:
        logger.warning("site forecast failed: %s", str(exc)[:100])
    return {"engine": dict(_ENGINE), "scrapers": rows,
            "history": list(reversed(_LEDGER or st.get("history", [])))[:50],
            "sites": forecasts,
            "fast_media": fast_media_status(),
            "hazard": hazard,
            "weibull": _weibull_report(),
            "bandit": _bandit.as_dict()}


def health_report_markdown() -> str:
    """Human-readable engine report."""
    snap = snapshot()
    lines = ["# Self-Healing Engine", "",
             f"- running: {_ENGINE.get('running')}",
             f"- probed: {_ENGINE.get('probed')}",
             f"- healed: {_ENGINE.get('healed')}",
             f"- rescued: {_ENGINE.get('rescued')}",
             f"- latency warnings: {_ENGINE.get('latency_warnings')}", "",
             "| scraper | health | status | top cause | entropy |",
             "|---|---|---|---|---|"]
    for row in snap["scrapers"]:
        top = row["beliefs"] and max(row["beliefs"], key=lambda c: row["beliefs"][c])
        lines.append(f"| {row['scraper_id']} | {row['health']:.2f} | "
                     f"{row['status']} | {top or '-'} | {row['entropy']:.2f} |")
    return "\n".join(lines) + "\n"


def flush() -> None:
    """Force state to disk regardless of the save throttle."""
    _save()


_FLUSH_HOOKED = False


def _install_flush_hooks() -> None:
    """Persist on clean shutdown so the save throttle cannot lose state.

    `_SAVE_THROTTLE_S` means up to that many seconds of learned state live
    only in memory. On a phone with an aggressive OOM killer that is a real
    window, so flush on exit and on SIGTERM.

    Honest limit: SIGKILL cannot be caught. When the kernel OOM-kills the
    process no handler runs and the throttle window is lost. This closes the
    clean-shutdown hole only; it is not a durability guarantee.
    """
    global _FLUSH_HOOKED
    if _FLUSH_HOOKED:
        return
    _FLUSH_HOOKED = True
    import atexit
    atexit.register(_atexit_flush)
    try:
        import signal
        for _sig in (getattr(signal, "SIGTERM", None),
                     getattr(signal, "SIGHUP", None)):
            if _sig is None:
                continue
            try:
                signal.signal(_sig, _signal_flush)
            except (ValueError, OSError, RuntimeError):
                # Not the main thread, or the platform refuses. The atexit
                # hook still covers normal shutdown.
                logger.debug("could not install flush handler for %s", _sig)
    except Exception as exc:                      # pragma: no cover
        logger.debug("signal flush hooks unavailable: %s", exc)


def _atexit_flush() -> None:
    try:
        _save()
    except Exception as exc:                      # pragma: no cover
        logger.debug("atexit flush failed: %s", exc)


def _signal_flush(signum, _frame) -> None:
    try:
        _save()
    except Exception as exc:                      # pragma: no cover
        logger.debug("flush on signal %s failed: %s", signum, exc)
    # Re-raise the default behaviour so the process still terminates.
    import signal as _sig_mod
    try:
        _sig_mod.signal(signum, _sig_mod.SIG_DFL)
        os.kill(os.getpid(), signum)
    except Exception:                             # pragma: no cover
        raise SystemExit(128 + int(signum))


_install_flush_hooks()


def reset(scraper_id: str | None = None) -> None:
    """Clear learned state.

    With a scraper_id, forgets just that scraper -- its persisted record and
    its in-memory estimators -- which is what a caller needs after replacing
    or re-registering one scraper. With no argument, clears everything.
    """
    if scraper_id:
        st = _load()
        st.get("scrapers", {}).pop(str(scraper_id), None)
        for cache in (_kalman, _cusum, _holt, _markov, _latency, _storm, _est):
            cache.pop(str(scraper_id), None)
        _canaries.pop(str(scraper_id), None)
        _query_outcomes.pop(str(scraper_id), None)
        _quarantined.pop(str(scraper_id), None)
        _save()
        return
    global _STATE
    with _STATE_LOCK:
        _STATE = _blank_state()
    reset_runtime()
    _save()
