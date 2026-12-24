"""Deterministic LLM response cache (spec §11).

Cache key = op + model + prompt version + schema version + SHA-256 of the
canonicalized request context. If any relevant input changes the hash
changes, so stale responses are never returned.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

from .. import logs
from ..paths import llm_cache_dir

logger = logs.get_logger("llm.cache")


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def cache_key(op_id: str, model: str, prompt_version: str, schema_version: str,
              messages: list[dict], context: dict | None = None) -> str:
    payload = _canonical({"op": op_id, "model": model, "pv": prompt_version,
                          "sv": schema_version, "messages": messages,
                          "ctx": context or {}})
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return f"{op_id}-{digest}"


def get(key: str, max_age_s: float = 30 * 24 * 3600) -> dict | None:
    path = Path(llm_cache_dir()) / f"{key}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("value"), dict):
            return None
        ts = float(data.get("ts"))
        if not math.isfinite(ts) or ts <= 0 or ts > time.time() + 300:
            return None
        age = time.time() - ts
        if age < 0 or age > max(0.0, float(max_age_s)):
            return None
        return data
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError, OverflowError):
        return None


def put(key: str, value: dict) -> None:
    try:
        entry = {"ts": time.time(), "value": value}
        path = Path(llm_cache_dir()) / f"{key}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
    except OSError as exc:
        logger.warning("cache: %s", exc)
