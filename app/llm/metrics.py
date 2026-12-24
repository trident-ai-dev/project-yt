"""API usage metrics (spec §11).

Records every LLM request with request/operation/project/attempt ids,
provider, model, status, fallback, latency and token usage when the
provider actually reports it. Token counts are NEVER invented.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from .. import logs
from ..paths import logs_dir

logger = logs.get_logger("llm.metrics")
_LOCK = threading.Lock()
_seq = 0


def next_req_id() -> str:
    global _seq
    with _LOCK:
        _seq += 1
        return f"req-{_seq:06d}"


def record(entry: dict) -> None:
    entry.setdefault("ts", time.time())
    try:
        path = Path(logs_dir()) / "api_usage.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    except OSError as exc:
        logger.warning("metrics: %s", exc)


def recent(limit: int = 50) -> list[dict]:
    try:
        path = Path(logs_dir()) / "api_usage.jsonl"
        if not path.exists():
            return []
        with open(path, "r", encoding="utf-8") as fh:
            lines = fh.readlines()
        out = []
        for line in lines[-limit:]:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out
    except OSError:
        return []


def totals() -> dict:
    rows = recent(limit=5000)
    tokens_in = sum(r.get("tokens_in", 0) or 0 for r in rows)
    tokens_out = sum(r.get("tokens_out", 0) or 0 for r in rows)
    calls = len(rows)
    fallbacks = sum(1 for r in rows if r.get("fallback"))
    failures = sum(1 for r in rows if r.get("status") not in ("ok", "cache"))
    return {"calls": calls, "fallbacks": fallbacks, "failures": failures,
            "tokens_in": tokens_in, "tokens_out": tokens_out}
