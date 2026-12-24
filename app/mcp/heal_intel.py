"""heal_intel — the collective-intelligence layer of the self-healer.

Where the core healer models ONE scraper, this module models the SYSTEM:

1. SITE-LEVEL CORRELATION — failures of different scrapers on the same
   site within a time window usually share ONE cause (a challenge, an
   outage). Instead of hammering every scraper, the intel engine infers
   the shared cause once and propagates the belief to all members —
   polite to the site, faster diagnosis for us.

2. AIMD RATE BUDGETS — classic congestion control (additive increase /
   multiplicative decrease) applied per site: every site starts with a
   request budget; successes grow it (+0.25), 429s halve it. The healer
   and the search path both consult the budget, so Project YT literally
   cannot hammer a site into blocking us.

3. CANARY DRIFT DETECTION — every healthy search leaves a signature
   (result count, media-host, top-title hash, strategy). When a later
   search's signature diverges WITHOUT an error, that's parser drift —
   detected EARLY, before the pipeline ever sees an empty result.

4. RECOVERY FORECAST — expected time-to-recovery from cooldowns, backoff
   schedules and failure trend, so the UI can show "≈ 6 min to heal".
"""
from __future__ import annotations

import hashlib
import math
import time
from urllib.parse import urlparse

from .. import logs
from ..events import bus

logger = logs.get_logger("mcp.heal_intel")

# ---------------------------------------------------------------- constants

KIND_ALIASES = {"timeout": "transient", "connection": "transient", "server": "site_down",
               "5xx": "site_down", "malformed": "parser_drift", "empty": "parser_drift",
               "429": "rate_limit", "challenge": "blocked", "auth": "blocked"}

SITE_WINDOW = 180.0        # s — failures within this window are "simultaneous"
SITE_QUORUM = 0.6          # fraction of a site's scrapers failing = site cause
BUDGET_START = 4.0         # requests / window
BUDGET_FLOOR = 0.1
BUDGET_CAP = 12.0
BUDGET_WINDOW = 60.0       # s
BUDGET_GROW = 0.25
BUDGET_SHRINK = 0.5
ETA_BASE = {"rate_limit": 300.0, "blocked": 900.0, "site_down": 600.0,
            "transient": 120.0, "parser_drift": 240.0}


def site_of(scraper) -> str | None:
    """Derive a site hostname without invoking scraper network/search code.

    Calling ``search_url('__probe__')`` here was not side-effect free: the
    Universal scraper implements search_url by running an actual search, so
    healer bookkeeping could launch yt-dlp recursively. Only static BASE/SITE
    metadata is accepted; multi-source Universal scrapers intentionally return
    None because their individual provider calls are healed by source key.
    """
    module = str(getattr(scraper.__class__, "__module__", ""))
    if module.endswith(".universal"):
        return None
    base = getattr(scraper, "BASE", None) or getattr(scraper, "SITE", None)
    if not base:
        return None
    try:
        return urlparse(str(base)).netloc.lower().replace("www.", "") or None
    except Exception:
        return None


def _state() -> dict:
    """healer.json 'sites' section (owned by this module)."""
    from . import healer as healer_mod
    st = healer_mod._load()
    if "sites" not in st:
        st["sites"] = {}
    return st


def _blank_site(site: str) -> dict:
    return {
        "site": site,
        "members": [],              # scraper ids
        "health": 0.5,
        "events": [],               # bounded [{k, t, ok, scraper}]
        "top": None,
        "cooldown_until": 0.0,
        "budget": BUDGET_START,
        "budget_window_start": time.time(),
        "budget_used": 0.0,
        "last_cause": None,
    }


def _site_rec(site: str, members: list[str] | None = None) -> dict:
    st = _state()
    rec = st["sites"].get(site)
    if rec is None:
        rec = _blank_site(site)
        st["sites"][site] = rec
    for k, v in _blank_site(site).items():
        rec.setdefault(k, v)
    if members:
        merged = sorted(set(rec.get("members", [])) | set(members))
        rec["members"] = merged
    return rec


def register_member(scraper) -> None:
    """Register a scraper into its site's member list (called on search)."""
    site = site_of(scraper)
    if not site:
        return
    _site_rec(site, [scraper.id])
    from . import healer as healer_mod
    healer_mod._persist()


def observe_site(scraper_id: str, site: str, kind: str, ok: bool,
                 weight: float = 1.0) -> dict | None:
    """Feed one signal into the site model. Returns a site-cause dict when
    a shared cause is detected (else None)."""
    from . import healer as healer_mod
    now = time.time()
    kind = KIND_ALIASES.get(kind, kind)
    rec = _site_rec(site, [scraper_id])
    rec["events"].append({"k": kind, "t": now, "ok": ok, "scraper": scraper_id})
    if len(rec["events"]) > 300:
        rec["events"] = rec["events"][-300:]
    s = 1.0 if ok else 0.0
    # `weight` was accepted by the signature and then dropped on the floor:
    # every signal moved the site EMA by the same 0.35 whether it was a real
    # search outcome or a low-confidence inference. It now scales the blend,
    # so a graded sample moves the site less. weight=1.0 reproduces the
    # previous 0.35/0.65 blend exactly.
    a = 0.35 * max(0.0, min(1.0, 1.0 if weight is None else float(weight)))
    rec["health"] = a * s + (1.0 - a) * rec["health"]
    if ok:
        return None

    # shared-cause detection: within SITE_WINDOW, >= quorum of members failed
    members = [m for m in rec["members"] if m]
    window_events = [e for e in rec["events"]
                     if not e["ok"] and now - e["t"] <= SITE_WINDOW]
    failing_members = {e["scraper"] for e in window_events}
    if len(members) >= 2 and len(failing_members) >= max(2, int(len(members) * SITE_QUORUM)):
        kinds = {}
        for e in window_events:
            kinds[e["k"]] = kinds.get(e["k"], 0) + 1
        cause_kind = max(kinds, key=kinds.get)
        rec["last_cause"] = {"kind": cause_kind, "at": now,
                             "members": sorted(failing_members)}
        # one site-level cooldown instead of N per-scraper cooldowns
        eta = ETA_BASE.get(cause_kind, 300.0)
        cooled = float(rec.get("cooldown_until", 0.0) or 0.0) > now
        rec["cooldown_until"] = max(float(rec.get("cooldown_until", 0.0) or 0.0),
                                    now + eta)
        if not cooled:
            # Latch the verdict for as long as the cooldown it produced.
            # `top` used to be reassigned on every shared-cause detection, so
            # a "blocked" diagnosis -- the one that costs 15 minutes of
            # cooldown -- was silently replaced by the next "rate_limit"
            # that came along while we were still refusing to touch the
            # site. The reported cause and the cooldown in force were then
            # two unrelated facts about the same host.
            rec["top"] = cause_kind
        causes = rec.setdefault("causes_seen", {})
        causes[cause_kind] = int(causes.get(cause_kind, 0)) + 1
        # _persist(), not _save(): a shared cause is worth recording, but
        # this path runs on every observed event and _save() rewrites the
        # whole state file unconditionally. The caller (healer.observe)
        # already persists on its own throttled schedule.
        healer_mod._persist()
        bus.emit("healer_site_cause", {
            "site": site, "kind": cause_kind,
            "members": sorted(failing_members),
        })
        logger.warning("heal_intel: SITE CAUSE %s → %s (members: %s)",
                       site, cause_kind, sorted(failing_members))
        return {"site": site, "kind": cause_kind, "members": sorted(failing_members)}
    return None


def site_cooldown_remaining(site: str) -> float:
    rec = _site_rec(site)
    return max(0.0, rec["cooldown_until"] - time.time())


# ---------------------------------------------------------------- AIMD budget

def budget_state(site: str) -> dict:
    rec = _site_rec(site)
    now = time.time()
    if now - rec["budget_window_start"] > BUDGET_WINDOW:
        rec["budget_window_start"] = now
        rec["budget_used"] = 0.0
    pid = rec.get("_pid") or {}
    return {"site": site, "budget": round(rec["budget"], 2),
            "used": round(rec["budget_used"], 2),
            "window_start": rec["budget_window_start"],
            "cooling_s": site_cooldown_remaining(site),
            "pid_integral": round(pid.get("integral", 0.0), 2)}


def politeness_wait(site: str) -> float:
    """Seconds the caller should wait before its next request (0 = go)."""
    rec = _site_rec(site)
    cooldown = max(0.0, rec["cooldown_until"] - time.time())
    now = time.time()
    if now - rec["budget_window_start"] > BUDGET_WINDOW:
        rec["budget_window_start"] = now
        rec["budget_used"] = 0.0
    if rec["budget_used"] >= rec["budget"]:
        return max(cooldown, BUDGET_WINDOW - (now - rec["budget_window_start"]))
    return cooldown


def budget_consume(site: str) -> None:
    rec = _site_rec(site)
    now = time.time()
    if now - rec["budget_window_start"] > BUDGET_WINDOW:
        rec["budget_window_start"] = now
        rec["budget_used"] = 0.0
    rec["budget_used"] += 1.0


def budget_credit(site: str, ok: bool, *, outcome_already_observed: bool = False) -> None:
    """PID-regulated budget (v3): the controller drives the budget so the
    observed error rate tracks the target, with anti-windup.

    When the caller has just called observe_site(), its outcome is already in
    the event window and must not be folded in a second time. Callers that only
    have a result (without an event) keep the default and fold it in here."""
    from . import healer as healer_mod
    rec = _site_rec(site)
    pid = rec.setdefault("_pid", None)
    if pid is None or not isinstance(pid, dict):
        rec["_pid"] = {"kp": 1.2, "ki": 0.3, "kd": 0.4, "integral": 0.0,
                       "prev_e": 0.0, "output": (BUDGET_FLOOR + BUDGET_CAP) / 2}
    p = rec["_pid"]
    # track error rate over the current window
    now = time.time()
    window = []
    for row in rec.get("events") or []:
        if not isinstance(row, dict):
            continue
        try:
            event_time = float(row.get("t", 0))
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(event_time) and 0 <= now - event_time <= BUDGET_WINDOW:
            window.append(row)
    fails = sum(1 for row in window if not bool(row.get("ok", False)))
    n = len(window)
    latest = window[-1] if window else {}
    try:
        latest_age = now - float(latest.get("t", 0))
    except (TypeError, ValueError, OverflowError):
        latest_age = float("inf")
    already_recorded = (outcome_already_observed and math.isfinite(latest_age)
                        and 0 <= latest_age <= 2.0
                        and bool(latest.get("ok", False)) is bool(ok))
    # If observe_site just recorded this result, the window already includes
    # it. Otherwise fold the current call result in as a one-sample minimum.
    if not already_recorded:
        n += 1
        if not ok:
            fails += 1
    err_rate = fails / n if n else 0.0
    e = 0.12 - err_rate                      # setpoint: 12% error rate
    p["integral"] = max(-20.0, min(20.0, p["integral"] + e * BUDGET_WINDOW))
    d = (e - p["prev_e"]) / max(BUDGET_WINDOW, 1.0)
    p["prev_e"] = e
    u = p["kp"] * e + p["ki"] * p["integral"] + p["kd"] * d
    rec["budget"] = round(max(BUDGET_FLOOR, min(BUDGET_CAP, rec["budget"] + u)), 3)
    # Budget updates are hot-path telemetry. Keep them in memory and let the
    # healer's existing throttled persistence checkpoint write them every few
    # seconds instead of rewriting healer.json for every successful request.
    healer_mod._persist()


# ---------------------------------------------------------------- canary drift

def signature(scraper_id: str, candidates: list[dict],
              query: str | None = None) -> dict | None:
    """Fingerprint a search result set. None when there is nothing to sign.

    Carries two things the original did not, and both were why real parser
    breakage went unnoticed:

    * `richness` — how many of the fields that matter are actually populated.
      Freesound and Mixkit both degraded to returning candidates with empty
      titles and null durations; the old fingerprint (count, hosts, top-3
      titles) was byte-identical before and after, so nothing fired.
    * `query` — so titles are only compared like-for-like. Different queries
      legitimately return different titles, and treating that as drift made
      the signal fire on ordinary traffic.
    """
    if not candidates:
        return None
    hosts = set()
    titles: list[str] = []
    for c in candidates[:12]:
        try:
            hosts.add(urlparse(c.get("direct_url") or "").netloc or "?")
        except Exception as exc:
            logger.debug("heal_intel: unparseable candidate url (%s: %s)",
                         type(exc).__name__, exc)
        t = (c.get("title") or "").strip().lower()
        if t:
            titles.append(t)
    if not hosts and not titles:
        return None
    from .base import audit_candidates
    audit = audit_candidates(candidates)
    top3 = hashlib.sha256("|".join(sorted(titles)[:3]).encode()).hexdigest()[:12]
    return {"n": len(candidates), "hosts": sorted(hosts)[:6], "top3": top3,
            "richness": audit["richness"],
            "bad": len(audit["implausible"]),
            "query": (query or "").strip().lower() or None,
            "strategy": (candidates[0].get("extra") or {}).get("rescue_strategy")}


def drift_signal(old: dict | None, new: dict | None) -> bool:
    """True when the new signature diverges from the old without a hard
    error — the early parser-drift smell.

    The previous version compared top-3 titles unconditionally. Because the
    canary is set on every search regardless of query, that fired on ordinary
    query variety — measured: two different queries against an unchanged
    freesound parser returned True — while returning False for the failure
    that actually occurred, a parser silently ceasing to populate fields.
    """
    if not old or not new:
        return False
    # Fields going missing while items still arrive is real parser drift.
    o_r = old.get("richness", 1.0)
    n_r = new.get("richness", 1.0)
    if o_r >= 0.6 and n_r < o_r - 0.25:
        return True
    # Values becoming implausible (a unit change, say) is also drift.
    if new.get("bad", 0) > 0 and old.get("bad", 0) == 0:
        return True
    # Title churn only means something when the query is unchanged.
    q = old.get("query")
    if q and q == new.get("query") and old["top3"] != new["top3"]:
        return True
    if old.get("n", 1) > 4 and new.get("n", 0) == 0:
        return True
    return False


# ---------------------------------------------------------------- forecast

def recovery_eta(scraper_id: str) -> float:
    """Expected seconds until this scraper is likely usable again."""
    from . import healer as healer_mod
    rec = healer_mod._scraper_state(scraper_id)
    now = time.time()
    wait = max(0.0, rec.get("cooldown_until", 0) - now,
               rec.get("next_probe", 0) - now)
    if wait > 0:
        return round(wait, 1)
    top = rec.get("top")
    if top:
        return round(ETA_BASE.get(top, 120.0), 1)
    return 0.0


def intel_snapshot() -> dict:
    st = _state()
    out = {}
    for site, rec in st.get("sites", {}).items():
        out[site] = {
            "members": rec.get("members", []),
            "health": round(rec.get("health", 0.5), 2),
            "top": rec.get("top"),
            "cooldown_remaining_s": round(max(0.0, rec.get("cooldown_until", 0) - time.time()), 1),
            "budget": budget_state(site),
            "last_cause": rec.get("last_cause"),
            "causes_seen": dict(rec.get("causes_seen") or {}),
        }
    return out
