"""Deterministic pipeline orchestrator (spec §2/§4).

The pipeline owns the workflow — explicit, predetermined stage order with
checkpoints, targeted repairs and resume. NOT a free-form agent loop.

Stage sequence:
  ingest → transcribe → normalize → blueprint → chapters → chunking
  → per chunk: plan → footage → timeline → sync → audio_plan →
               audio_exec → draft → qc
  → merge → 4× global QC → final QC → render → export → cleanup
"""
from __future__ import annotations

import threading
import time
from typing import Callable

from .. import config as app_config
from .. import logs, state, storage
from ..events import bus
from .context import PipelineInterrupt, RunContext
from ..llm import phase as llm_phase
from . import stages

logger = logs.get_logger("pipeline.orchestrator")

ACTIVE: dict[str, RunContext] = {}
_LOCK = threading.RLock()
_THREADS: dict[str, threading.Thread] = {}


def is_running(project_id: str) -> bool:
    with _LOCK:
        return project_id in ACTIVE


def request_cancel(project_id: str) -> bool:
    with _LOCK:
        ctx = ACTIVE.get(project_id)
        if ctx:
            ctx.cancel_requested = True
            return True
    return False


def request_pause(project_id: str) -> bool:
    with _LOCK:
        ctx = ACTIVE.get(project_id)
        if ctx:
            ctx.pause_requested = True
            return True
    return False


def start(project_id: str, resume: bool = False) -> bool:
    """Start (or resume) the pipeline in a race-free background thread."""
    proj = state.load(project_id)
    if proj is None:
        raise KeyError(project_id)
    if proj["status"] in ("done",):
        return False

    # Reserve the run BEFORE starting the thread. Previously the worker added
    # itself to ACTIVE only after it began executing, leaving a race where two
    # callers could both pass the check and start duplicate pipelines.
    ctx = RunContext(project_id)
    with _LOCK:
        if project_id in ACTIVE or project_id in _THREADS:
            return False
        ACTIVE[project_id] = ctx

    try:
        state.set_status(proj, "running", "pipeline started")
        bus.emit("project_status", {"status": "running"}, project_id)
    except Exception:
        with _LOCK:
            ACTIVE.pop(project_id, None)
        raise

    def runner() -> None:
        _attach_project_log(project_id)
        try:
            _run(project_id, ctx)
        except Exception as exc:  # noqa: BLE001 — top-level safety net
            logger.exception("pipeline %s crashed", project_id)
            proj2 = state.load(project_id)
            if proj2 and proj2.get("status") != "cancelled":
                state.set_status(proj2, "failed", f"internal error: {str(exc)[:200]}")
                bus.emit("project_status", {"status": "failed",
                                            "detail": str(exc)[:200]}, project_id)
        finally:
            _finish(project_id)

    t = threading.Thread(target=runner, name=f"pipeline-{project_id}", daemon=True)
    with _LOCK:
        _THREADS[project_id] = t
    try:
        t.start()
    except Exception:
        with _LOCK:
            _THREADS.pop(project_id, None)
            ACTIVE.pop(project_id, None)
        raise
    return True


def offload_memory() -> None:
    """Return everything a run held to the OS.

    A run leaves the LLM manager, its pooled HTTP connections, the phase
    guard's counters and general heap fragmentation behind. On a phone with
    ~2.5 GB available and an LMK that kills background processes, leaving that
    resident across idle time is how the server gets reaped mid-run.

    malloc_trim matters as much as gc here: bionic keeps freed heap arenas
    reserved in RSS, so collecting alone does not shrink the process.
    """
    import ctypes
    import gc

    from ..llm import phase as llm_phase
    llm_phase.reset()
    gc.collect()
    try:
        from ..transcription import release_transcription_resources
        release_transcription_resources()
    except Exception as exc:            # noqa: BLE001 - offload is best-effort
        logger.debug("model release skipped: %s", exc)
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:                   # noqa: BLE001 - not every libc has it
        try:
            ctypes.CDLL("libc.so").malloc_trim(0)
        except Exception as exc:        # noqa: BLE001
            logger.debug("malloc_trim unavailable: %s", exc)


def _finish(project_id: str) -> None:
    _detach_project_log(project_id)
    with _LOCK:
        ACTIVE.pop(project_id, None)
        _THREADS.pop(project_id, None)
    # Only offload once the last active run is gone, so a second concurrent
    # project is not stripped of state it is still using.
    with _LOCK:
        still_active = bool(ACTIVE)
    if not still_active:
        _flush_acquisition_caches()
        offload_memory()


def _flush_acquisition_caches() -> None:
    """Persist the search and probe caches a run accumulated.

    Both caches amortise their disk write (every 20th / 25th entry), so the
    tail of a run is only in memory. Without this flush the last few entries
    - and everything from a run that ended early - are lost.

    Failures are swallowed deliberately: a cache is an optimisation, and a
    full or read-only disk must never fail a finished render.
    """
    for fn in ("app.mcp.meta_search.search_cache_flush",
               "app.mcp.select.probe_cache_flush"):
        mod_name, _, attr = fn.rpartition(".")
        try:
            import importlib
            getattr(importlib.import_module(mod_name), attr)()
        except Exception as exc:  # noqa: BLE001
            logger.debug("cache flush %s failed: %s", fn, exc)


def _attach_project_log(project_id: str) -> None:
    import logging
    from ..paths import project_log_path
    from ..logs import RedactingFormatter
    root = logs.get_logger("pipeline")
    try:
        path = project_log_path(project_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(path, encoding="utf-8")
        fh.setFormatter(RedactingFormatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
        root.addHandler(fh)
    except OSError:
        pass


def _detach_project_log(project_id: str) -> None:

    from ..paths import project_log_path
    root = logs.get_logger("pipeline")
    path = project_log_path(project_id)
    for h in list(root.handlers):
        try:
            if getattr(h, "baseFilename", None) == str(path):
                h.close()
                root.removeHandler(h)
        except (OSError, AttributeError):
            pass


def _run(project_id: str, ctx: RunContext | None = None) -> None:
    ctx = ctx or RunContext(project_id)
    with _LOCK:
        ACTIVE.setdefault(project_id, ctx)
    proj = state.load(project_id)
    logger.info("pipeline start: %s (style=%s aspect=%s)",
                project_id, proj["inputs"].get("style"), proj["inputs"].get("aspect"))

    # The sequence is re-derived after EVERY stage: chunking creates chunks
    # mid-run, so the per-chunk stages only exist after it completes.
    # A hard iteration cap guarantees the orchestrator itself can never
    # loop forever on a buggy stage.
    max_iterations = 2000
    completed = False
    for _iteration in range(max_iterations):
        proj = state.load(project_id)
        seq = _sequence(proj)
        pending = [(sid, fn, ph) for sid, fn, ph in seq
                   if proj["stages"].get(sid, {}).get("status") != "done"]
        if not pending:
            completed = True
            break
        stage_id, fn, stage_phase = pending[0]
        ctx.check_interrupt()
        started = time.time()
        proj = state.load(project_id)
        state.stage_mark(proj, stage_id, "running", started=started)
        bus.emit("stage_started", {"stage": stage_id}, project_id)
        logger.info("stage %s started", stage_id)
        try:
            # The phase decides whether this stage may call the model at all.
            # Footage acquisition runs in ACQUIRE, where run_operation raises.
            with llm_phase.phase(stage_phase):
                fn(ctx, proj)
            proj = state.load(project_id)
            # defensive: a stage that returns normally IS done. Stages record
            # their own detail/extra fields before returning.
            rec = proj["stages"].get(stage_id, {})
            rec["started"] = rec.get("started", started)
            rec["finished"] = time.time()
            state.stage_mark(proj, stage_id, "done",
                             rec.get("detail"), started=rec["started"],
                             finished=rec["finished"])
            bus.emit("stage_done", {"stage": stage_id,
                                    "elapsed_s": round(time.time() - started, 1)},
                     project_id)
            logger.info("stage %s done (%.1fs)", stage_id, time.time() - started)
        except PipelineInterrupt:
            proj = state.load(project_id)
            if ctx.cancel_requested:
                state.set_status(proj, "cancelled", f"cancelled at {stage_id}")
                storage.clean_project_temp(proj)
                state.save(proj)
                bus.emit("project_status", {"status": "cancelled"}, project_id)
                logger.info("pipeline %s cancelled at %s", project_id, stage_id)
            else:
                state.set_status(proj, "paused", f"paused at {stage_id}")
                bus.emit("project_status", {"status": "paused"}, project_id)
            return
        except Exception as exc:
            proj = state.load(project_id)
            state.stage_mark(proj, stage_id, "failed", error=str(exc)[:400])
            state.set_status(proj, "failed", f"{stage_id}: {str(exc)[:200]}")
            bus.emit("stage_failed", {"stage": stage_id, "error": str(exc)[:300]},
                     project_id)
            bus.emit("project_status", {"status": "failed",
                                        "detail": str(exc)[:200]}, project_id)
            logger.error("stage %s failed: %s", stage_id, exc)
            return

    if not completed:
        proj = state.load(project_id)
        pending_ids = [
            sid for sid, _fn, _ph in _sequence(proj)
            if proj["stages"].get(sid, {}).get("status") != "done"
        ]
        detail = (
            f"pipeline safety limit reached after {max_iterations} stages; "
            f"incomplete stages remain: {', '.join(pending_ids[:8])}"
        )
        state.set_status(proj, "failed", detail)
        bus.emit("project_status", {"status": "failed", "detail": detail}, project_id)
        logger.error("pipeline %s stopped by iteration safety limit", project_id)
        return

    proj = state.load(project_id)
    # Report what was actually delivered. "video complete" on its own hid
    # runs where whole scenes had been skipped for lack of footage.
    _planned = _filled = 0
    _skipped: list[str] = []
    for _c in proj.get("chunks") or []:
        for _sc in _c.get("scenes") or []:
            _planned += 1
            if (_sc.get("candidate") or {}).get("file"):
                _filled += 1
            else:
                _skipped.append(str(_sc.get("id")))
    if _planned and _filled < _planned:
        _detail = ("video complete with gaps: %d/%d scenes filled, %d skipped "
                   "(%s)" % (_filled, _planned, len(_skipped),
                             ",".join(_skipped[:6])))
    else:
        _detail = "video complete: %d/%d scenes filled" % (_filled, _planned)
    proj.setdefault("qc", {})["delivery"] = {
        "scenes_planned": _planned, "scenes_filled": _filled,
        "scenes_skipped": _skipped, "complete": _planned > 0
        and _filled == _planned,
    }
    state.set_status(proj, "done", _detail)
    proj["stats"]["finished_at"] = time.time()
    state.save(proj)
    bus.emit("project_status", {"status": "done", "detail": _detail,
                                "scenes_planned": _planned,
                                "scenes_filled": _filled,
                                "scenes_skipped": _skipped}, project_id)
    bus.emit("pipeline_completed", {"duration": proj["result"].get("duration")
                                    if proj.get("result") else None}, project_id)
    logger.info("pipeline %s COMPLETE", project_id)


def _dry_run(proj: dict) -> bool:
    """True when the run should stop after verification (no encoding)."""
    if (proj.get("inputs") or {}).get("dry_run"):
        return True
    return bool((app_config.load().get("pipeline") or {}).get("dry_run"))


def _sequence(proj: dict) -> list[tuple[str, Callable, str]]:
    """Stage order, each tagged with the LLM phase it runs in.

    Manifest-first: everything the model has to say about the PLAN is said
    BEFORE the first download (PLAN) or AFTER the last one (VERIFY). The
    ACQUIRE window in the middle hunts with that frozen plan, and
    app.llm.phase refuses any model call there — with exactly one narrow
    exception, the pre-download acceptance gate, which rates a shortlist of
    footage/music/SFX from metadata before a byte is fetched so that a
    rejection never costs a download. That gate runs in its own PRERATE phase
    against a two-op allowlist and can only accept or reject; it has no way to
    change the plan. See app/llm/phase.py.
    """
    P, A, V, R = (llm_phase.PLAN, llm_phase.ACQUIRE,
                  llm_phase.VERIFY, llm_phase.RENDER)
    seq: list[tuple[str, Callable, str]] = [
        ("ingest", stages.stage_ingest, P),
        ("transcribe", stages.stage_transcribe, P),
        ("normalize", stages.stage_normalize, P),
        ("global_blueprint", stages.stage_blueprint, P),
        ("chapters", stages.stage_chapters, P),
        ("chunking", stages.stage_chunking, P),
        ("plans_parallel", stages.stage_plans_parallel, P),
    ]
    chunks = proj.get("chunks", [])
    # ---- PLAN: every chunk is fully planned before a single asset is fetched
    for chunk in chunks:
        cid = chunk["id"]
        seq.append((stages.chunk_stage_id(cid, "plan"),
                    lambda c, _p=None, k=cid: stages.stage_chunk_plan(c, proj, k), P))
    seq.append(("audio_plans_parallel", stages.stage_audio_plans_parallel, P))
    for chunk in chunks:
        cid = chunk["id"]
        seq.append((stages.chunk_stage_id(cid, "audio_plan"),
                    lambda c, _p=None, k=cid: stages.stage_chunk_audio_plan(c, proj, k), P))
    # ---- ACQUIRE: EVERY asset, footage and audio alike. Zero LLM calls.
    # Music/SFX used to be fetched after verification; they are assets exactly
    # like clips, so they are hunted in the same phase, against the same plan.
    for chunk in chunks:
        cid = chunk["id"]
        seq.append((stages.chunk_stage_id(cid, "footage"),
                    lambda c, _p=None, k=cid: stages.stage_chunk_footage(c, proj, k), A))
    for chunk in chunks:
        cid = chunk["id"]
        seq.append((stages.chunk_stage_id(cid, "audio_exec"),
                    lambda c, _p=None, k=cid: stages.stage_chunk_audio_exec(c, proj, k), A))
    # ---- VERIFY: all independent asset review calls fan out first; the
    # following stage applies their decisions and performs replacements on the
    # real manifest in deterministic order.
    seq.append(("verify_reviews_parallel", stages.stage_verify_reviews_parallel, V))
    seq.append(("verify_assets", stages.stage_verify_assets, V))
    # Dry run: plan -> find -> verify, then stop. Nothing is encoded, so the
    # whole acquisition contract can be exercised in minutes instead of the
    # ~75 min a real render costs. Set pipeline.dry_run in config, or pass
    # inputs.dry_run on the project.
    if _dry_run(proj):
        seq.append(("dry_run_report", stages.stage_dry_run_report, V))
        return seq
    # timeline_planning is the second biggest serial LLM cost; every chunk's
    # call is independent, so they all run concurrently here. It only creates
    # the plan; the actual deterministic timeline must exist before sync_review.
    seq.append(("timelines_parallel", stages.stage_timelines_parallel, V))
    for chunk in chunks:
        cid = chunk["id"]
        seq.append((stages.chunk_stage_id(cid, "timeline"),
                    lambda c, _p=None, k=cid: stages.stage_chunk_timeline(c, proj, k), V))
    # sync_review needs each chunk's actual timeline to exist. Run the reviews
    # concurrently after those timelines are built so the parallel stage is
    # effective on fresh projects instead of silently doing zero work.
    seq.append(("sync_parallel", stages.stage_sync_parallel, V))
    # P2-1: chunk drafts rendered concurrently (cap 2, 1800 MB free-RAM guard).
    # This must follow sync_parallel because sync repairs can change transitions.
    seq.append(("drafts_parallel", stages.stage_drafts_parallel, V))
    for chunk in chunks:
        cid = chunk["id"]
        for name, fn in (
            ("sync", stages.stage_chunk_sync),
            ("draft", stages.stage_chunk_draft),
            ("qc", stages.stage_chunk_qc),
        ):
            seq.append((stages.chunk_stage_id(cid, name),
                        (lambda c, _p=None, _f=fn, k=cid: _f(c, proj, k)), V))
    seq += [
        ("merge", stages.stage_merge, V),
        ("global_reviews_parallel", stages.stage_global_reviews_parallel, V),
        ("qc_global", stages.stage_qc_global, V),
        ("qc_final", stages.stage_final_qc, V),
        ("render", stages.stage_render, R),
        ("export", stages.stage_export, R),
        ("cleanup", stages.stage_cleanup, R),
    ]
    return seq


def resume_interrupted() -> int:
    """On server start: resume projects whose session was interrupted."""
    resumed = 0
    for proj in state.list_projects():
        if proj.get("status") == "running":
            start(proj["id"], resume=True)
            resumed += 1
    return resumed
