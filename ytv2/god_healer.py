"""Project YT deterministic media recovery orchestrator.

Fast, dependency-light recovery layer around retrieval/download/verification.
It never calls an LLM and never creates synthetic media. It diagnoses common
network, extractor, format, file, quality, and resource failures, then selects
a bounded recovery strategy. Persistent state is deliberately tiny.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger("ytv2.god_healer")
VERSION = "god-healer-1.2.0"
STATE_MAX = 512
ASSET_MAX_ATTEMPTS = 4
SEARCH_RECOVERY_MAX = 3
SEARCH_RECOVERY_BUDGET_S = 11.0
STATE_TTL_S = 7 * 24 * 3600

CAUSE_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("rate_limit", ("429", "too many requests", "rate limit", "rate-limit", "slow down")),
    ("blocked", ("403", "forbidden", "401", "unauthorized", "access denied",
                 "cloudflare", "captcha", "challenge", "just a moment",
                 "sign in to confirm", "bot detection")),
    ("corrupt", ("moov atom not found", "invalid data found", "invalid argument",
                 "truncated", "corrupt", "decode error", "end of file")),
    ("not_found", ("404", "not found", "no longer available", "removed", "deleted",
                    "zero media candidates", "no results", "no titled direct audio candidates",
                    "no audio identifiers", "no matching media", "empty result")),
    ("server", ("500", "502", "503", "504", "bad gateway", "service unavailable",
                "server error", "upstream error")),
    ("timeout", ("timed out", "timeout", "socket timeout", "read timeout")),
    ("network", ("connection reset", "connection refused", "network",
                 "dns", "name resolution", "unreachable", "broken pipe",
                 "incomplete read", "ssl", "handshake")),
    ("extractor", ("unable to extract", "unsupported url", "extractor",
                   "malformed json", "jsondecode", "parser", "markup")),
    ("format", ("no formats", "requested format is not available",
                "format is not available", "video stream", "audio stream",
                "codec", "merge failed", "ffmpeg error")),
    ("disk", ("no space left", "disk full", "not enough space", "enospc")),
    ("memory", ("out of memory", "cannot allocate memory", "oom", "killed")),
    ("quality", ("watermark", "watermarked", "too blurry", "blur",
                 "resolution too low", "low quality", "silent", "no signal",
                 "no duration", "too short", "near-silent", "bad audio")),
)

_COOLDOWN = {
    "rate_limit": 45.0,
    "blocked": 240.0,
    "not_found": 20.0,
    "server": 20.0,
    "timeout": 8.0,
    "network": 5.0,
    "extractor": 8.0,
    "format": 4.0,
    "corrupt": 2.0,
    "disk": 30.0,
    "memory": 30.0,
    "quality": 120.0,
    "unknown": 6.0,
}

# These errors describe one media item, not the health of its host. Quarantine
# the bad candidate, but keep trying other real tracks from the same provider.
# Source-level backoff is reserved for transport/access failures.
_CANDIDATE_SCOPED_FAILURES = frozenset({"quality", "corrupt", "not_found", "format"})

_lock = threading.RLock()
_state: dict[str, Any] | None = None
_last_save_mono = 0.0
_SAVE_MIN_INTERVAL_S = 2.0

def _state_path() -> Path:
    home = Path(os.environ.get(
        "PROJECT_YT_HOME", str(Path.home() / ".project-yt")
    )).expanduser()
    return home / "cache" / "god_healer_state.json"


def _now() -> float:
    return time.time()


def _load() -> dict[str, Any]:
    global _state
    with _lock:
        if _state is not None:
            return _state
        path = _state_path()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            raw = {}
        if not isinstance(raw, dict):
            raw = {}
        sources = raw.get("sources")
        candidates = raw.get("candidates")
        last_good = raw.get("last_good")
        raw_events = raw.get("events")
        _state = {
            "version": VERSION,
            "sources": dict(sources) if isinstance(sources, dict) else {},
            "candidates": dict(candidates) if isinstance(candidates, dict) else {},
            "last_good": dict(last_good) if isinstance(last_good, dict) else {},
            "events": [e for e in raw_events if isinstance(e, dict)][-200:] if isinstance(raw_events, list) else [],
        }
        _prune_locked()
        return _state


def _save_locked(force: bool = False) -> None:
    global _last_save_mono
    now = time.monotonic()
    # Healthy media can generate dozens of outcomes per video. Persisting
    # every success is needless flash I/O; failures/quarantines force a save,
    # while healthy telemetry is coalesced to one write per two seconds.
    if not force and now - _last_save_mono < _SAVE_MIN_INTERVAL_S:
        return
    path = _state_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(_state or {}, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp, path)
        _last_save_mono = now
    except OSError:
        pass


def _safe_state_number(value: Any) -> float | None:
    """Read untrusted persisted numbers without poisoning state recovery."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _prune_locked() -> None:
    st = _state or {}
    now = _now()
    sources = st.setdefault("sources", {})
    for key in list(sources):
        rec = sources[key]
        last = _safe_state_number(rec.get("last", now)) if isinstance(rec, dict) else None
        if last is None or now - last > STATE_TTL_S:
            sources.pop(key, None)
        else:
            rec["last"] = last
    if len(sources) > STATE_MAX:
        keep = sorted(sources.items(), key=lambda kv: kv[1]["last"], reverse=True)[:STATE_MAX]
        st["sources"] = dict(keep)
    last_good = st.setdefault("last_good", {})
    for key in list(last_good):
        rec = last_good[key]
        last = _safe_state_number(rec.get("last", now)) if isinstance(rec, dict) else None
        if last is None or now - last > STATE_TTL_S:
            last_good.pop(key, None)
        else:
            rec["last"] = last
    if len(last_good) > STATE_MAX:
        keep = sorted(last_good.items(), key=lambda kv: kv[1]["last"], reverse=True)[:STATE_MAX]
        st["last_good"] = dict(keep)
    candidates = st.setdefault("candidates", {})
    for key in list(candidates):
        rec = candidates[key]
        until = _safe_state_number(rec.get("until", 0)) if isinstance(rec, dict) else None
        if until is None or until <= now:
            candidates.pop(key, None)
        else:
            rec["until"] = until
    if len(candidates) > STATE_MAX:
        keep = sorted(candidates.items(), key=lambda kv: kv[1]["until"], reverse=True)[:STATE_MAX]
        st["candidates"] = dict(keep)
    events = st.get("events")
    st["events"] = [e for e in events if isinstance(e, dict)][-200:] if isinstance(events, list) else []

def diagnose(message: str, phase: str = "") -> str:
    text = str(message or "").lower()
    for cause, needles in CAUSE_PATTERNS:
        if any(n in text for n in needles):
            return cause
    phase = str(phase or "").lower()
    if "download" in phase and not text:
        return "network"
    return "unknown"


def source_key(source: str, kind: str) -> str:
    src = str(source or "unknown").strip().lower().replace("www.", "")
    kind = str(kind or "stock").strip().lower()
    aliases = {
        "pexels": "pexels.com",
        "pixabay": "pixabay.com",
        "mixkit": "mixkit.co",
        "coverr": "coverr.co",
        "vidsplay": "vidsplay.com",
        "freesound": "freesound.org",
        "youtube": "youtube.com",
        "soundcloud": "soundcloud.com",
        "nasa": "nasa.gov",
        "wikimedia": "wikimedia.org",
        "archive": "archive.org",
    }
    return f"{aliases.get(src, src)}|{kind}"


def candidate_key(candidate: dict[str, Any] | None) -> str:
    c = candidate or {}
    raw = "|".join(
        str(c.get(k) or "")
        for k in ("source", "url", "direct_url", "page_url", "id", "candidate_id")
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def candidate_quarantined(candidate: dict[str, Any] | None) -> bool:
    key = candidate_key(candidate)
    with _lock:
        rec = _load()["candidates"].get(key)
        return bool(rec and float(rec.get("until", 0)) > _now())


def clear_candidate_quarantine(candidate: dict[str, Any] | None) -> None:
    key = candidate_key(candidate)
    with _lock:
        st = _load()
        if key in st["candidates"]:
            st["candidates"].pop(key, None)
            st["events"].append({
                "t": _now(), "event": "candidate_recovered", "key": key,
            })
            _prune_locked()
            _save_locked(force=True)


def quarantine_candidate(
    candidate: dict[str, Any] | None,
    kind: str,
    cause: str,
    ttl: float | None = None,
) -> None:
    key = candidate_key(candidate)
    ttl = float(ttl if ttl is not None else _COOLDOWN.get(cause, 30.0) * 6)
    with _lock:
        st = _load()
        st["candidates"][key] = {
            "until": _now() + min(86400.0, max(5.0, ttl)),
            "kind": str(kind),
            "cause": str(cause),
            "source": str((candidate or {}).get("source") or ""),
            "url": str((candidate or {}).get("url") or (candidate or {}).get("direct_url") or "")[:220],
            "last": _now(),
        }
        st["events"].append({
            "t": _now(), "event": "candidate_quarantine",
            "kind": kind, "cause": cause, "key": key,
        })
        _prune_locked()
        _save_locked(force=True)

def source_admit(source: str, kind: str, phase: str = "search",
                 allow_timeout_probe: bool = False) -> dict[str, Any]:
    """Fast local admission gate.

    The legacy healer still governs the legacy universal_source path through
    _throttle(). Keeping this gate independent prevents two controllers from
    charging/sleeping the same request twice and makes the v2 controller safe
    to use for aggregate retrieval, direct media.py downloads, and tests.
    """
    key = source_key(source, "stock" if kind == "video" else kind)
    now = _now()
    with _lock:
        rec = _load()["sources"].setdefault(key, {
            "ok": 0, "fail": 0, "streak": 0, "cooldown_until": 0.0,
            "last": now, "last_cause": "", "latency_s": 0.0,
        })
        cooldown = max(0.0, float(rec.get("cooldown_until", 0)) - now)
        aggregate_source = str(source or "").strip().lower() in {"universal", "universal-ytdlp", "universal_stock", "universal_sfx", "universal_music"}
        if cooldown > 0:
            last_cause = str(rec.get("last_cause") or "")
            if aggregate_source or last_cause not in {"rate_limit", "blocked"}:
                # Legacy versions cooled an entire host for empty query results,
                # failed individual assets, timeouts and generic errors. They do
                # not indicate a provider-side restriction, so clear stale state.
                rec["cooldown_until"] = 0.0
                st = _load()
                st["events"].append({
                    "t": now, "event": "non_restrictive_cooldown_cleared",
                    "kind": kind, "cause": last_cause, "key": key,
                })
                _prune_locked()
                _save_locked(force=True)
            else:
                return {
                    "allowed": False, "wait": cooldown,
                    "reason": last_cause, "key": key,
                }
    return {"allowed": True, "wait": 0.0, "reason": "ok", "key": key}


def source_outcome(
    source: str,
    kind: str,
    ok: bool,
    cause: str = "",
    latency_s: float = 0.0,
    phase: str = "download",
) -> None:
    key = source_key(source, "stock" if kind == "video" else kind)
    c = str(cause or "")
    with _lock:
        st = _load()
        rec = st["sources"].setdefault(key, {
            "ok": 0, "fail": 0, "streak": 0, "cooldown_until": 0.0,
            "last": _now(), "last_cause": "", "latency_s": 0.0,
        })
        now = _now()
        rec["last"] = now
        rec["latency_s"] = (
            float(rec.get("latency_s", 0.0)) * 0.8 + max(0.0, float(latency_s)) * 0.2
        )
        previous_cause = str(rec.get("last_cause") or "")
        previous_until = float(rec.get("cooldown_until", 0.0) or 0.0)
        aggregate_source = str(source or "").strip().lower() in {
            "universal", "universal-ytdlp", "universal_stock", "universal_sfx", "universal_music"
        }
        if ok:
            rec["ok"] = int(rec.get("ok", 0)) + 1
            rec["streak"] = min(8, int(rec.get("streak", 0)) + 1)
            # An in-flight success cannot erase a concurrent 429/403 restriction.
            restriction_active = (
                not aggregate_source and previous_until > now
                and previous_cause in {"rate_limit", "blocked"}
            )
            if not restriction_active:
                rec["cooldown_until"] = 0.0
                rec["last_cause"] = ""
        else:
            rec["fail"] = int(rec.get("fail", 0)) + 1
            rec["streak"] = 0
            if aggregate_source:
                rec["last_cause"] = c or "unknown"
                rec["cooldown_until"] = 0.0
            elif c in {"rate_limit", "blocked"}:
                # Only an explicit provider restriction (HTTP 429/403/401,
                # challenge/CAPTCHA) creates a host-level cooldown. An aggregate
                # catalog router is never itself a host and must not be disabled.
                rec["last_cause"] = c
                base = _COOLDOWN[c]
                exponent = min(4, int(rec["fail"]) - 1)
                rec["cooldown_until"] = max(
                    float(rec.get("cooldown_until", 0.0)),
                    now + min(1800.0, base * (2 ** exponent)),
                )
            elif previous_until > now and previous_cause in {"rate_limit", "blocked"}:
                # Preserve a genuine concurrent restriction; unrelated requests
                # must not erase it or extend it.
                rec["last_cause"] = previous_cause
                rec["cooldown_until"] = previous_until
            else:
                # Query miss, bad URL, format/quality rejection, transient
                # network issue, timeout or unknown error is not a host ban.
                # Candidate-level quarantine and bounded retries handle it.
                rec["last_cause"] = c or "unknown"
                rec["cooldown_until"] = 0.0
        st["events"].append({
            "t": now, "event": "source_outcome", "source": source,
            "kind": kind, "phase": phase, "ok": bool(ok), "cause": c,
        })
        _prune_locked()
        _save_locked(force=not bool(ok))
    try:
        from app.mcp import healer as legacy
        cat = "stock" if kind == "video" else kind
        if ok:
            legacy.media_success(source, cat, phase=phase)
        else:
            legacy.media_failure(source, cat, c, phase=phase)
    except (ImportError, AttributeError, OSError, RuntimeError, ValueError, TypeError) as exc:
        logger.debug("legacy healer telemetry unavailable: %s", exc)

def recovery_queries(
    query: str,
    kind: str,
    style: str = "",
    directive: dict[str, Any] | None = None,
) -> list[str]:
    """Small deterministic mutation set; no LLM/network."""
    raw = " ".join(str(query or "").split())
    terms = [x for x in re.findall(r"[a-z0-9]+", raw.lower()) if len(x) > 2]
    d = directive or {}
    motif = str(d.get("motif") or "").strip()
    out: list[str] = []
    if raw:
        out.append(raw)
    if motif and motif.lower() not in raw.lower():
        out.append(f"{motif} {raw}".strip())
    if kind == "video":
        physical = (
            "door", "hallway", "corridor", "mirror", "stairs", "shadow",
            "window", "phone", "room", "basement", "bedroom", "kitchen",
        )
        for word in physical:
            if word in terms and f"{word} stock footage" not in out:
                out.append(f"{word} stock footage")
        if terms:
            out.append(" ".join(terms[:4]) + " stock footage")
        out.append(" ".join(terms[:2]) + " cinematic b-roll" if terms else "environment stock footage")
    elif kind == "sfx":
        if terms:
            base = " ".join(terms[:4])
            out += [
                f"{base} isolated sound effect",
                f"{base} foley",
                f"{base} one shot sound effect",
            ]
        else:
            out.append("isolated foley sound effect")
    else:
        base = " ".join(terms[:5])
        if kind == "music":
            out += [
                f"{base} instrumental no vocals",
                f"{base} dark ambient instrumental",
                f"{base} suspense underscore",
            ]
        else:
            out += [
                f"{base} natural room tone",
                f"{base} atmosphere ambience",
                f"{base} environmental background sound",
            ]
    seen: set[str] = set()
    clean: list[str] = []
    for q in out:
        q = re.sub(r"\s+", " ", str(q).strip())[:180]
        if q and q.lower() not in seen:
            seen.add(q.lower())
            clean.append(q)
    return clean[:SEARCH_RECOVERY_MAX + 2]

def attempt_strategy(
    kind: str,
    cause: str,
    attempt: int,
    direct_cdn: bool = False,
) -> dict[str, Any]:
    """Download selector strategy. Each rung changes behavior."""
    if kind == "video":
        selectors = [
            ("best/bestvideo+bestaudio" if direct_cdn else "bv*+ba/b"),
            ("best" if direct_cdn else
             "best[height<=1080]/bestvideo+bestaudio/best"),
            ("bestvideo+bestaudio/best" if not direct_cdn else "best"),
            ("worst" if cause in {"format", "extractor"} else
             ("best" if direct_cdn else "best/bestvideo+bestaudio")),
        ]
    else:
        selectors = [
            "bestaudio/best",
            "best/bestaudio",
            "worstaudio/best",
            "best",
        ]
    idx = min(max(0, int(attempt)), len(selectors) - 1)
    selector = selectors[idx]
    args = {
        "selector": selector,
        "continue": idx >= 1,
        "concurrent_fragments": 1 if cause in {"rate_limit", "timeout", "network"} else 3,
        "retries": 2 if idx == 0 else 1,
        "fragment_retries": 2 if idx == 0 else 1,
        "socket_timeout": 18 if cause in {"timeout", "network"} else 24,
    }
    if cause == "rate_limit":
        args["sleep"] = 0.4 * (idx + 1)
    return args


def replacement_allowed(candidate: dict[str, Any], used: set[str] | None = None) -> bool:
    cid = str(candidate.get("id") or candidate.get("candidate_id") or "")
    if used and cid in used:
        return False
    return not candidate_quarantined(candidate)


def remember_good_candidate(candidate: dict[str, Any] | None, kind: str) -> None:
    c = candidate or {}
    key = source_key(str(c.get("source") or "unknown"), kind)
    compact = {
        "id": str(c.get("id") or c.get("candidate_id") or ""),
        "candidate_id": str(c.get("candidate_id") or c.get("id") or ""),
        "source": str(c.get("source") or ""),
        "url": str(c.get("url") or c.get("direct_url") or ""),
        "direct_url": str(c.get("direct_url") or c.get("url") or ""),
        "page_url": str(c.get("page_url") or ""),
        "title": str(c.get("title") or ""),
        "duration": float(c.get("duration") or 0.0),
        "last": _now(),
    }
    if not compact["url"]:
        return
    with _lock:
        st = _load()
        st["last_good"][key] = compact
        st["events"].append({
            "t": _now(), "event": "last_good_saved", "kind": kind,
            "source": compact["source"],
        })
        _prune_locked()
        _save_locked()


def preferred_good_candidates(
    kind: str, query: str = "", used: set[str] | None = None
) -> list[dict[str, Any]]:
    q = {x for x in re.findall(r"[a-z0-9]+", str(query or "").lower()) if len(x) > 2}
    out = []
    with _lock:
        records = list(_load()["last_good"].values())
    for c in records:
        if not replacement_allowed(c, used):
            continue
        title_terms = {x for x in re.findall(r"[a-z0-9]+", c.get("title", "").lower()) if len(x) > 2}
        score = len(q & title_terms)
        out.append((score, float(c.get("last", 0.0)), c))
    out.sort(key=lambda x: (-x[0], -x[1], str(x[2].get("id") or "")))
    return [c for _, _, c in out[:4]]


def resource_snapshot() -> dict[str, float]:
    available_mb = 0.0
    try:
        mem = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, _, v = line.partition(":")
            if k in {"MemAvailable", "MemTotal"}:
                mem[k] = float(v.strip().split()[0]) / 1024.0
        available_mb = mem.get("MemAvailable", 0.0)
    except (OSError, ValueError, TypeError) as exc:
        logger.debug("memory snapshot unavailable: %s", exc)
    disk_free_mb = 0.0
    try:
        usage = shutil.disk_usage(str(_state_path().parent))
        disk_free_mb = usage.free / (1024.0 * 1024.0)
    except (OSError, ValueError, TypeError) as exc:
        logger.debug("disk snapshot unavailable: %s", exc)
    return {"mem_available_mb": available_mb, "disk_free_mb": disk_free_mb}

def recommended_workers(default: int = 4) -> int:
    r = resource_snapshot()
    workers = max(1, int(default))
    if r["mem_available_mb"] and r["mem_available_mb"] < 450:
        workers = 1
    elif r["mem_available_mb"] and r["mem_available_mb"] < 750:
        workers = min(workers, 2)
    if r["disk_free_mb"] and r["disk_free_mb"] < 600:
        workers = 1
    return workers


def event(
    action: str,
    kind: str,
    cause: str = "",
    source: str = "",
    detail: str = "",
) -> None:
    with _lock:
        st = _load()
        st["events"].append({
            "t": _now(),
            "event": action,
            "kind": kind,
            "cause": cause,
            "source": source,
            "detail": str(detail)[:300],
        })
        _prune_locked()
        _save_locked()


def stats() -> dict[str, Any]:
    with _lock:
        st = _load()
        now = _now()
        active = []
        for key, rec in st["sources"].items():
            if not isinstance(rec, dict):
                continue
            active.append({
                "key": key,
                "ok": int(rec.get("ok", 0)),
                "fail": int(rec.get("fail", 0)),
                "streak": int(rec.get("streak", 0)),
                "cooldown_s": round(max(0.0, float(rec.get("cooldown_until", 0)) - now), 2),
                "cause": rec.get("last_cause", ""),
                "latency_s": round(float(rec.get("latency_s", 0.0)), 3),
            })
        return {
            "version": VERSION,
            "sources": sorted(active, key=lambda x: (x["cooldown_s"] > 0, -x["ok"])),
            "candidate_quarantine": len(st["candidates"]),
            "last_good_candidates": len(st.get("last_good") or {}),
            "events": len(st["events"]),
            "resources": resource_snapshot(),
        }


def reset_runtime() -> None:
    global _state, _last_save_mono
    with _lock:
        _state = None
        _last_save_mono = 0.0
