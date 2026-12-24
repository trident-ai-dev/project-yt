"""Pipeline run context: bounded LLM contexts, event helpers, checkpointing."""
from __future__ import annotations

import time
from typing import Any

from .. import logs, state
from ..events import bus
from ..llm import LLMOperationError
from ..llm.manager import get_manager

logger = logs.get_logger("pipeline.context")


class RunContext:
    def __init__(self, project_id: str):
        self.project_id = project_id
        self.cancel_requested = False
        self.pause_requested = False

    # ------------------------------------------------------------ project access

    def proj(self) -> dict:
        proj = state.load(self.project_id)
        if proj is None:
            raise RuntimeError(f"project {self.project_id} vanished")
        return proj

    def save(self, proj: dict) -> dict:
        return state.save(proj)

    def emit(self, type_: str, data: dict | None = None) -> None:
        bus.emit(type_, data or {}, self.project_id)

    def checkpoint(self) -> None:
        self.proj()

    def check_interrupt(self) -> None:
        """Raise PipelineInterrupt if cancel/pause was requested."""
        if self.cancel_requested:
            raise PipelineInterrupt("cancelled")
        if self.pause_requested:
            raise PipelineInterrupt("paused")

    def stage(self, stage_id: str, status: str, detail: Any = None,
              error: str | None = None, **extra) -> None:
        proj = self.proj()
        state.stage_mark(proj, stage_id, status, detail, error, **extra)

    def stage_done(self, stage_id: str, detail: Any = None, **extra) -> None:
        self.stage(stage_id, "done", detail, **extra)

    # ------------------------------------------------------------ LLM

    def llm(self, op_id: str, context: dict, extra_instructions: str | None = None,
            required: bool = True) -> dict | None:
        """Run an LLM checkpoint op. Returns parsed output (or None when the
        op failed and required=False)."""
        manager = get_manager()
        proj = self.proj()
        provider_ids = _project_provider_ids(proj)
        try:
            value, meta = manager.run_operation(op_id, context,
                                                project_id=self.project_id,
                                                extra_instructions=extra_instructions,
                                                provider_ids=provider_ids)
        except LLMOperationError as exc:
            if required:
                raise
            logger.error("llm op %s failed (non-blocking): %s", op_id, exc)
            self.emit("api_fallback", {"op": op_id, "error": str(exc)[:200]})
            return None
        proj = self.proj()
        apply_llm_stats(proj, meta)
        self.emit("api_completed", {"op": op_id, "provider": meta.get("provider"),
                                    "model": meta.get("model"),
                                    "tokens_in": meta.get("tokens_in", 0),
                                    "tokens_out": meta.get("tokens_out", 0)})
        return value

    def elapsed(self) -> float:
        started = self.proj().get("stats", {}).get("started_at")
        return round(time.time() - started, 1) if started else 0.0


def apply_llm_stats(proj: dict, meta: dict) -> None:
    """Fold one LLM call's meta into the project stats (cache hits cost
    nothing — never inflated). Safe to call from the main thread for
    parallel-pre-planned ops too."""
    if not meta.get("cached"):
        proj["stats"]["api_calls"] = proj["stats"].get("api_calls", 0) + 1
        proj["stats"]["tokens_in"] = proj["stats"].get("tokens_in", 0) + meta.get("tokens_in", 0)
        proj["stats"]["tokens_out"] = proj["stats"].get("tokens_out", 0) + meta.get("tokens_out", 0)
    if meta.get("fallbacks"):
        proj["stats"]["api_fallbacks"] = proj["stats"].get("api_fallbacks", 0) + meta.get("fallbacks")
    state.save(proj)


def llm_gate(ctx: "RunContext", op_id: str) -> bool:
    """Always True.  There is no LLM budget any more.

    This used to be the four-way budget switch (minimal / fast / balanced /
    thorough) that turned eight semantic checkpoints off to save API calls.
    The key is unlimited, so the switch was only ever trading quality we
    wanted for cost we do not pay: every checkpoint now runs on every
    project, and the call sites that used to branch on this simply call the
    model.

    It is kept as a named no-op rather than deleted so that (a) the call
    sites still read as "this op is a gateable checkpoint", (b) a stage can
    be throttled again in one place if that ever becomes necessary, and
    (c) existing tests that stub it keep working.

    What still saves calls is deterministic, always on, and costs no
    quality:
      * app.mcp.prerate rates footage/music/SFX from metadata BEFORE they
        are downloaded, so a rejection never costs a download;
      * rank_score >= quality.review_gate_score auto-approves a clip the
        model could not improve on (select._auto_approve_footage);
    """
    return True


def _project_provider_ids(proj: dict) -> list[str] | None:
    """The project's LLM provider selection (None = all enabled providers)."""
    sel = (proj.get("inputs") or {}).get("llm_providers")
    if isinstance(sel, list) and sel:
        return [str(x) for x in sel]
    return None


class PipelineInterrupt(Exception):
    """Raised when the user pauses/cancels the pipeline."""
