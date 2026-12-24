"""Persistent project state store.

Each project is a directory containing:
  project.json   — authoritative manifest (atomic writes)
  events.jsonl   — activity journal
  pipeline.log   — per-project log
  result/        — final outputs

All pipeline stages write checkpoints here so any crash / Termux session
end leaves a resumable project.
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Any

from . import logs
from .paths import manifest_path, project_dir

logger = logs.get_logger("state")

PROJECT_STATUSES = (
    "created", "running", "paused", "cancelled", "failed", "done",
)

_LOCK = threading.RLock()
# Serialize disk commits independently of the in-memory state lock. This keeps
# readers responsive while preserving save order: a newer snapshot can never
# be written before an older in-flight snapshot and then overwritten by it.
_PERSIST_LOCK = threading.Lock()
_cache: dict[str, dict] = {}


def new_project(project_id: str, inputs: dict[str, Any]) -> dict:
    now = time.time()
    proj = {
        "id": project_id,
        "created_at": now,
        "updated_at": now,
        "status": "created",
        "status_detail": "",
        "resumable": True,
        "inputs": inputs,                    # audio path/name/duration, style, aspect, fps, resolution
        "stages": {},                        # stage_id -> checkpoint record
        "transcript": None,                  # full normalized transcript
        "blueprint": None,                   # global video blueprint
        "chapters": [],                      # [{id, index, title, start_s, end_s, words}]
        "chunks": [],                        # [{id, chapter, start_s, end_s, scenes, timeline, audio, ...}]
        "stats": {
            "api_calls": 0, "api_fallbacks": 0, "tokens_in": 0, "tokens_out": 0,
            "llm_calls_saved": 0, "saved_details": {},
            "estimated_cost_usd": 0.0, "downloads": 0, "downloads_bytes": 0,
            "scenes_total": 0, "scenes_done": 0, "rejected_assets": 0,
            # pre-download acceptance gate (app/mcp/prerate.py): what was
            # rated before a byte moved, and what that saved
            "prerated": 0, "prerate_approved": 0, "prerate_rejected": 0,
            "downloads_avoided": 0, "bytes_saved": 0,
            "probe_rejected": 0, "probe_errors": 0,
            "started_at": now, "finished_at": None,
        },
        "qc": {"issues": [], "repaired": []},
        "result": None,                      # {video, report, duration, size, checks}
        "cleanup": {"temp_deleted": 0, "temp_bytes_freed": 0, "done": False},
    }
    _cache[project_id] = proj
    _persist(proj)
    return proj


_persist_seq = 0


def _persist(proj: dict) -> None:
    global _persist_seq
    with _PERSIST_LOCK:
        path = manifest_path(proj["id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        _persist_seq += 1
        tmp = path.with_suffix(f".{os.getpid()}.{_persist_seq:x}.tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(proj, fh, ensure_ascii=False, indent=2, default=str)
            os.replace(tmp, path)
        finally:
            try:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            except OSError:
                pass


def save(proj: dict) -> dict:
    # Never hold the global state lock while JSON-serializing a large project.
    # Long-form manifests can contain thousands of words/scenes, and callers
    # such as the API/test status poller only need the in-memory cache. Holding
    # the lock across json.dump made a reader wait behind every full-manifest
    # write, producing a futex stall that looked like a hung pipeline. Snapshot
    # the project under the lock, then perform the atomic disk write outside it.
    import copy
    with _LOCK:
        proj["updated_at"] = time.time()
        _cache[proj["id"]] = proj
        snapshot = copy.deepcopy(proj)
    _persist(snapshot)
    return proj


def load(project_id: str) -> dict | None:
    with _LOCK:
        cached = _cache.get(project_id)
        if cached is not None:
            return cached
        path = manifest_path(project_id)
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as fh:
                proj = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            logger.error("cannot load project %s: %s", project_id, exc)
            return None
        _cache[project_id] = proj
        return proj


def list_projects() -> list[dict]:
    out: list[dict] = []
    base = project_dir("").parent / "projects"
    if not base.exists():
        return out
    for entry in sorted(base.iterdir(), key=lambda p: p.name, reverse=True):
        if not entry.is_dir():
            continue
        proj = load(entry.name)
        # A stray/corrupt directory must never surface as a real project.
        # The API's public projection requires the canonical timestamps/status,
        # so a legacy fragment such as projects/p/project.json must not crash
        # the whole Projects endpoint.
        required = ("id", "created_at", "updated_at", "status", "inputs", "stats")
        if proj and proj.get("id") == entry.name and all(k in proj for k in required):
            out.append(proj)
        elif proj:
            logger.warning("ignoring malformed project directory %s", entry.name)
    return out


def stage_mark(proj: dict, stage_id: str, status: str, detail: Any = None,
               error: str | None = None, **extra) -> dict:
    """Write a stage checkpoint. status: pending|running|done|failed|skipped|repairing"""
    rec = proj["stages"].get(stage_id, {"stage": stage_id})
    rec.update({"status": status, "ts": time.time()})
    if detail is not None:
        rec["detail"] = detail
    if error:
        rec["error"] = error
    elif status in ("done", "running"):
        # a stage that recovered from failure must not keep the stale error
        rec.pop("error", None)
    rec.update(extra)
    proj["stages"][stage_id] = rec
    return save(proj)


def stage_get(proj: dict, stage_id: str) -> dict | None:
    return proj["stages"].get(stage_id)


def stage_status(proj: dict, stage_id: str) -> str:
    rec = proj["stages"].get(stage_id)
    return rec.get("status", "pending") if rec else "pending"


def set_status(proj: dict, status: str, detail: str = "") -> dict:
    if status not in PROJECT_STATUSES:
        raise ValueError(f"bad status {status}")
    proj["status"] = status
    proj["status_detail"] = detail
    if status in ("done", "failed", "cancelled"):
        proj["stats"]["finished_at"] = time.time()
    return save(proj)


def progress(proj: dict) -> dict:
    """Compute honest progress from stage checkpoints (never fabricated)."""
    stages = proj.get("stages", {})
    total = len(stages)
    done = sum(1 for s in stages.values() if s.get("status") == "done")
    failed = sum(1 for s in stages.values() if s.get("status") == "failed")
    running = [k for k, s in stages.items() if s.get("status") == "running"]
    current = running[-1] if running else None
    pct = round(100.0 * done / total, 1) if total else 0.0
    stats = proj.get("stats", {})
    started = stats.get("started_at")
    elapsed = round(time.time() - started, 1) if started else 0.0
    actual_scene_total = sum(len(c.get("scenes") or [])
                             for c in (proj.get("chunks") or []))
    recorded_scene_total = int(stats.get("scenes_total", 0) or 0)
    scene_total = actual_scene_total if actual_scene_total > 0 else recorded_scene_total
    recorded_scene_done = int(stats.get("scenes_done", 0) or 0)
    scene_done = min(max(0, recorded_scene_done), scene_total)
    return {
        "status": proj.get("status"),
        "stage_total": total,
        "stage_done": done,
        "stage_failed": failed,
        "current_stage": current,
        "percent": pct,
        "elapsed_s": elapsed,
        "scenes_done": scene_done,
        "scenes_total": scene_total,
        "fallbacks": stats.get("api_fallbacks", 0),
        "downloads": stats.get("downloads", 0),
        "rejected": stats.get("rejected_assets", 0),
        "chunks_done": sum(1 for c in proj.get("chunks", []) if c.get("status") == "done"),
        "chunks_total": len(proj.get("chunks", [])),
    }


def find_stage_ids(proj: dict) -> list[str]:
    return list(proj.get("stages", {}).keys())


def touch_result(proj: dict, result: dict) -> dict:
    proj["result"] = result
    return save(proj)
