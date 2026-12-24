"""Compatibility façade for the v2 Project YT server.

The executable server remains ytv2.server. This module re-exports the small
API surface used by older integrations/tests without importing the removed
legacy stage engine.
"""
from __future__ import annotations

import asyncio
from app import config as app_config, ids as _ids, paths, state, storage
from app.mcp import healer
from ytv2 import god_healer, pipeline
from ytv2 import server as _v2

app = _v2.app
STYLES = _v2.STYLES
ffmpeg = _v2.media
# Compatibility exports retained for older direct-call integrations/tests.
HTTPException = _v2.HTTPException
new_project_id = _ids.new_project_id
slugify = _ids.slugify


class _OrchestratorFacade:
    @staticmethod
    def start(pid: str, resume: bool = False):
        return pipeline.resume(pid) if resume else pipeline.start(pid)

    @staticmethod
    def is_running(pid: str) -> bool:
        return pipeline.running(pid)


orchestrator = _OrchestratorFacade()


def create_app(exit_cb=None, start_healer=False):
    """Compatibility entry point; maintenance happens before app use."""
    storage.maintain_cache()
    return app


async def healer_reset_all():
    god_healer.reset_runtime()
    healer.reset()
    return {"ok": True}


async def create_project(*args, **kwargs):
    # Validate the geometry through this façade first so older callers receive
    # the same stable HTTP error even when their test configuration is sparse.
    aspect = kwargs.get("aspect", "16:9")
    resolution = kwargs.get("resolution", "")
    _v2._resolve_output_geometry(aspect, resolution, app_config.load())
    return await _v2.create_project(*args, **kwargs)


async def delete_project(pid: str):
    # Keep old direct-call integrations patchable while delegating normal work
    # to the hardened v2 deletion route when no compatibility override exists.
    project = state.load(pid)
    if orchestrator.is_running(pid) or pipeline.running(pid):
        pipeline.cancel(pid)
        deadline = _v2.time.time() + 15
        while (orchestrator.is_running(pid) or pipeline.running(pid)) and _v2.time.time() < deadline:
            await asyncio.sleep(0.2)
        if orchestrator.is_running(pid) or pipeline.running(pid):
            raise _v2.HTTPException(409, "cancellation is still in progress; project was not deleted")
    project_dir = paths.project_dir(pid)
    work = paths.work_dir(pid)
    output = paths.outputs_dir() / pid
    deleted_project = storage.delete_path(project_dir)
    deleted_work = storage.delete_path(work)
    deleted_output = storage.delete_path(output)
    def _removed(result, path):
        return bool(result and result[0] > 0) or not path.exists()
    if not (_removed(deleted_project, project_dir) and _removed(deleted_work, work)
            and _removed(deleted_output, output)):
        raise _v2.HTTPException(500, "project deletion did not complete")
    for f in app_config.UPLOADS.glob(pid + "-*"):
        try:
            f.unlink(missing_ok=True)
        except OSError as exc:
            raise _v2.HTTPException(500, f"project upload cleanup failed: {exc}") from exc
    return {
        "ok": True,
        "deleted": {
            "project": deleted_project[0],
            "work": deleted_work[0],
            "output": deleted_output[0],
        },
        "id": project.get("id", pid),
    }


def run_server():
    return _v2.run_server()


if __name__ == "__main__":
    run_server()
