"""Low-RAM online learning for Project YT retrieval decisions.

This is operational statistics only: no model is trained, no stock-media
content is retained, and no image/video pixels are used as training data.
"""
from __future__ import annotations
import json
import math
import re
import threading
import time
from pathlib import Path
from . import config

_LOCK = threading.RLock()
_STATE: dict | None = None
_MAX_KEYS = 320
_SAVE_INTERVAL = 3.0
_LAST_SAVE = 0.0
_SUCCESS = {"search_hit", "vision_pass", "download_ok", "accepted"}
_FAILURE = {"vision_reject", "download_fail", "api_error", "empty", "unknown"}
_API_OUTCOMES = {"api_hit", "api_empty", "api_error", "cache_hit"}
_KIND_ALIASES = {"image": "image", "photo": "image", "still": "image", "sfx": "sfx",
                 "music": "music", "audio": "sfx", "video": "video"}


def _norm_kind(kind: str) -> str:
    return _KIND_ALIASES.get(str(kind or "").lower(), "video")


def _path() -> Path:
    return config.HOME / "cache" / "visual_retrieval_learning.json"


def _family(query: str) -> str:
    tokens = [x for x in re.findall(r"[a-z0-9]{3,}", str(query or "").lower())
              if x not in {"the", "and", "with", "from", "that", "this", "into",
                           "near", "shot", "scene", "video", "photo", "image",
                           "footage", "stock", "cinematic"}]
    return " ".join(tokens[:5]) or "general"


def _load() -> dict:
    global _STATE
    with _LOCK:
        if _STATE is not None:
            return _STATE
        try:
            raw = json.loads(_path().read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raw = {}
        except Exception:
            raw = {}
        rows = raw.get("strategies") if isinstance(raw.get("strategies"), dict) else {}
        clean = {}
        for key, row in list(rows.items())[-_MAX_KEYS:]:
            if not isinstance(row, dict):
                continue
            clean[str(key)] = {
                "kind": str(row.get("kind") or "video"),
                "provider": str(row.get("provider") or "unknown"),
                "family": str(row.get("family") or "general"),
                "attempts": max(0, int(row.get("attempts") or 0)),
                "successes": max(0, int(row.get("successes") or 0)),
                "failures": max(0, int(row.get("failures") or 0)),
                "vision_pass": max(0, int(row.get("vision_pass") or 0)),
                "vision_reject": max(0, int(row.get("vision_reject") or 0)),
                "downloads": max(0, int(row.get("downloads") or 0)),
                "download_failures": max(0, int(row.get("download_failures") or 0)),
                "api_requests": max(0, int(row.get("api_requests") or 0)),
                "api_hits": max(0, int(row.get("api_hits") or 0)),
                "api_empty": max(0, int(row.get("api_empty") or 0)),
                "cache_hits": max(0, int(row.get("cache_hits") or 0)),
                "api_errors": max(0, int(row.get("api_errors") or 0)),
                "elapsed_ewma_s": max(0.0, float(row.get("elapsed_ewma_s") or 0)),
                "bytes_ewma": max(0.0, float(row.get("bytes_ewma") or 0)),
                "ram_ewma_mb": max(0.0, float(row.get("ram_ewma_mb") or 0)),
                "last": float(row.get("last") or 0),
            }
        _STATE = {"version": 1, "strategies": clean, "updated_at": float(raw.get("updated_at") or 0)}
        return _STATE


def _save(force: bool = False) -> None:
    global _LAST_SAVE
    now = time.monotonic()
    if not force and now - _LAST_SAVE < _SAVE_INTERVAL:
        return
    state = _STATE or {"version": 1, "strategies": {}}
    path = _path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        state["updated_at"] = time.time()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(path)
        _LAST_SAVE = now
    except OSError:
        pass


def record(kind: str, provider: str, query: str, outcome: str, *,
           elapsed_s: float = 0.0, bytes_count: int = 0,
           ram_mb: float = 0.0, phase: str = "") -> None:
    """Record a bounded aggregate outcome; never persist media or raw API results."""
    kind = _norm_kind(kind)
    provider = (str(provider or "unknown").lower()[:40])
    family = _family(query)
    key = f"{kind}|{provider}|{family}"
    outcome = str(outcome or "unknown").lower()
    try:
        elapsed = max(0.0, min(3600.0, float(elapsed_s)))
        byte_value = max(0, min(2**40, int(bytes_count)))
        ram = max(0.0, min(100000.0, float(ram_mb)))
    except (TypeError, ValueError, OverflowError):
        elapsed, byte_value, ram = 0.0, 0, 0.0
    with _LOCK:
        rows = _load()["strategies"]
        row = rows.setdefault(key, {
            "kind": kind, "provider": provider, "family": family,
            "attempts": 0, "successes": 0, "failures": 0,
            "vision_pass": 0, "vision_reject": 0, "downloads": 0,
            "download_failures": 0, "api_requests": 0,
            "api_hits": 0, "api_empty": 0, "cache_hits": 0,
            "api_errors": 0, "elapsed_ewma_s": 0.0, "bytes_ewma": 0.0,
            "ram_ewma_mb": 0.0, "last": 0.0,
        })
        row["attempts"] += 1
        if outcome in _SUCCESS:
            row["successes"] += 1
        elif outcome in _FAILURE:
            row["failures"] += 1
        if outcome == "vision_pass":
            row["vision_pass"] += 1
        elif outcome == "vision_reject":
            row["vision_reject"] += 1
        elif outcome == "download_ok":
            row["downloads"] += 1
        elif outcome == "download_fail":
            row["download_failures"] += 1
        elif outcome == "api_hit":
            row["api_requests"] += 1
            row["api_hits"] += 1
        elif outcome == "api_empty":
            row["api_requests"] += 1
            row["api_empty"] += 1
        elif outcome == "cache_hit":
            row["cache_hits"] += 1
        elif outcome == "api_error":
            row["api_requests"] += 1
            row["api_errors"] += 1
        alpha = 0.18
        row["elapsed_ewma_s"] = elapsed if not row["elapsed_ewma_s"] else (1-alpha)*row["elapsed_ewma_s"] + alpha*elapsed
        row["bytes_ewma"] = float(byte_value) if not row["bytes_ewma"] else (1-alpha)*row["bytes_ewma"] + alpha*byte_value
        row["ram_ewma_mb"] = ram if not row["ram_ewma_mb"] else (1-alpha)*row["ram_ewma_mb"] + alpha*ram
        row["last"] = time.time()
        if len(rows) > _MAX_KEYS:
            stale = sorted(rows.items(), key=lambda item: item[1].get("last", 0))[:len(rows)-_MAX_KEYS]
            for old_key, _ in stale:
                rows.pop(old_key, None)
        _save(force=outcome in {"vision_pass", "vision_reject", "download_fail", "api_error"})


def posterior(kind: str, provider: str, query: str) -> float:
    """Beta(1+s,1+f) success probability, used only for retrieval ordering."""
    key = f"{_norm_kind(kind)}|{str(provider or 'unknown').lower()}|{_family(query)}"
    row = _load()["strategies"].get(key) or {}
    s = max(0, int(row.get("successes") or 0))
    f = max(0, int(row.get("failures") or 0))
    return (1.0 + s) / (2.0 + s + f)


def strategy_score(kind: str, provider: str, query: str) -> float:
    row = _load()["strategies"].get(
        f"{_norm_kind(kind)}|{str(provider or 'unknown').lower()}|{_family(query)}"
    ) or {}
    p = posterior(kind, provider, query)
    latency = float(row.get("elapsed_ewma_s") or 0)
    mb = float(row.get("bytes_ewma") or 0) / (1024 * 1024)
    ram = float(row.get("ram_ewma_mb") or 0)
    # Conservative priors; successful vision checks matter more than raw API hits.
    return p / (1.0 + latency / 25.0 + mb / 24.0 + ram / 2048.0)


def rank_candidates(candidates: list[dict], kind: str, query: str) -> list[dict]:
    return sorted(candidates or [], key=lambda c: (
        -strategy_score(kind, str(c.get("source") or "unknown"), query),
        -float(c.get("retrieval_score", c.get("score", 0)) or 0),
        str(c.get("id") or c.get("url") or ""),
    ))


def snapshot() -> dict:
    with _LOCK:
        rows = [dict(x) for x in _load()["strategies"].values()]
    return {
        "version": 1,
        "model_training": False,
        "strategy_count": len(rows),
        "video": [x for x in rows if x.get("kind") == "video"],
        "image": [x for x in rows if x.get("kind") == "image"],
        "sfx": [x for x in rows if x.get("kind") == "sfx"],
        "music": [x for x in rows if x.get("kind") == "music"],
    }
