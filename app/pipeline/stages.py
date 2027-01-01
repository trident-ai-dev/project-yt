"""Pipeline stages — deterministic execution units (spec §2/§3).

Each stage: preconditions → run → postconditions → checkpoint → events.
LLM checkpoints are explicit; everything else is deterministic code.
"""
from __future__ import annotations


import os
import shutil
import time
from pathlib import Path
from typing import Any

from .. import config as app_config
from .. import logs, state, storage
from ..ids import scene_id, slugify
from ..media import ffmpeg
from ..paths import downloads_dir, project_dir, render_dir
from . import easing as easing_mod
from . import plans, timeline as timeline_mod
from .context import PipelineInterrupt, RunContext
from . import context as context_mod

logger = logs.get_logger("pipeline.stages")

MAX_SCENE_WORDS_CTX = 160
MAX_CHUNK_REPAIRS = 2


def _refresh_scene_progress(proj: dict) -> None:
    """Derive scene progress from the authoritative scene manifest."""
    total = sum(len(chunk.get("scenes") or [])
                for chunk in (proj.get("chunks") or []))
    done = 0
    for chunk in proj.get("chunks") or []:
        for scene in chunk.get("scenes") or []:
            candidate = scene.get("candidate") or {}
            if candidate.get("file") or scene.get("status") == "failed":
                done += 1
    # Scene planning determines the real total; duration-based estimates must
    # never survive once the actual scene records exist.
    proj["stats"]["scenes_total"] = total
    proj["stats"]["scenes_done"] = min(done, total)


def _source_floor(inp: dict) -> tuple[int, int]:
    """Resolution floor for SOURCE footage, taken from config - never from the
    output size.

    Decoupling these is deliberate. Tying the floor to the output resolution
    meant a 1080p project demanded 1920x1080 sources; free stock libraries
    rarely carry that for a niche query, so searches exhausted their budget and
    whole chunks came back empty (run yt-6a9a9ca9: all four scenes of ck03-00
    died on `futures unfinished`, and the chunk then failed at timeline).
    720p sources upscaled onto a 1080p canvas is a normal delivery path.

    Oriented to the project aspect, so a 9:16 vertical video asks for 720x1280
    instead of a landscape floor no vertical clip can satisfy.
    """
    cfg = app_config.load().get("video") or {}
    w = int(cfg.get("source_min_width") or 1280)
    h = int(cfg.get("source_min_height") or 720)
    try:
        vertical = float(inp.get("aspect_num") or (16 / 9)) < 1.0
    except (TypeError, ValueError):
        vertical = False
    return (h, w) if vertical else (w, h)


def _opts(proj: dict) -> dict:
    inp = proj.get("inputs", {})
    opts = {"width": inp.get("width"), "height": inp.get("height"),
            "fps": inp.get("fps", 30), "aspect": inp.get("aspect_num"),
            # Source floor comes from config, NOT from the output size - see
            # _source_floor. select.py holds this floor for every retry: it no
            # longer halves the bar when a query comes up empty, so the number
            # here is the real floor for the whole run.
            "min_width": _source_floor(inp)[0],
            "min_height": _source_floor(inp)[1],
            # 120 MB, not 400: the cap is checked against Content-Length
            # BEFORE the body is read, so an oversized candidate fails fast
            # and the next one is tried instead of streaming 200 MB+ to disk.
            # Measured on the phone: a NASA ~orig rendition is 4.6 GB and a
            # typical 1080p stock clip is 20-50 MB, so 120 MB rejects the
            # pathological cases and keeps every normal one.
            "max_download_mb": 120,
            # larger candidate pools per search → novelty-first ordering
            # has real choices (small pools caused clip repetition);
            # Keep a rich metadata pool (not downloaded files). This gives
            # deterministic ranking/style gating real choices without raising
            # the LLM shortlist size or downloading more assets.
            "max_per_scraper": 24, "global_max": 100,
            "verify_audio": True, "verify_audio_seconds": 5.0,
            # Web-index reach is production-enabled explicitly here. Direct
            # selector/unit callers stay deterministic and never unexpectedly
            # hit the public search engines.
            "enable_reach": False, "style": inp.get("style", "cinematic")}
    # project-level scraper selection (absent → every enabled scraper)
    sel = inp.get("scrapers")
    if isinstance(sel, list):
        opts["scrapers"] = [str(x) for x in sel]
    return opts


def _chunk_words(proj: dict, chunk: dict, cap: int = MAX_SCENE_WORDS_CTX) -> list[dict]:
    words = proj["transcript"]["words"]
    span = words[chunk["word_start"]:chunk["word_end"] + 1]
    return span[:cap]


def _scene_candidates(chunk: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for sc in chunk.get("scenes", []):
        if sc.get("candidate"):
            out[str(sc["id"])] = sc["candidate"]
    return out


# ================================================================ top-level stages

def stage_ingest(ctx: RunContext, proj: dict) -> None:
    """Validate inputs, copy narration into the project, probe duration."""
    ctx.stage("ingest", "running")
    inp = proj["inputs"]
    src = inp.get("audio_path")
    if not src or not os.path.exists(src):
        raise RuntimeError("narration audio file is missing")
    pdir = project_dir(proj["id"])
    dest_dir = pdir / "source"
    dest_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(src).suffix or ".mp3"
    dest = dest_dir / f"narration{ext}"
    shutil.copy2(src, dest)
    info = ffmpeg.probe(str(dest))
    duration = info.get("duration") or 0
    if not duration or info.get("audio") is None:
        raise RuntimeError("uploaded file is not valid audio")
    inp["audio_path"] = str(dest)
    inp["audio_name"] = inp.get("audio_name") or Path(src).name
    inp["duration"] = round(duration, 3)
    # EBU R128 loudness measurement (one fast pass) → uniform narration gain
    from .render import measure_loudness
    from .. import config as app_config
    target = float(app_config.load().get("quality", {}).get("loudness_target", -16.0))
    gain_db = 0.0
    try:
        loud = measure_loudness(str(dest))
        if loud and loud.get("integrated") is not None:
            gain_db = round(min(9.0, max(-9.0, target - loud["integrated"])), 1)
            inp["loudness"] = loud
    except Exception as exc:
        logger.warning("ingest: loudness measurement skipped (%s)", exc)
    inp["loudness_gain_db"] = gain_db
    # one-pass silence detection (-30dB / 0.3s) → scene cuts land at TRUE
    # silences (breath physics) instead of word-gap midpoints.  [] on any
    # failure = honest fallback to the word-gap math.
    if app_config.load().get("quality", {}).get("silence_aware_cuts", True):
        try:
            silences = ffmpeg.detect_silences(str(dest))
            inp["silences"] = silences
            if silences:
                logger.info("ingest: %d silence intervals detected", len(silences))
        except Exception as exc:
            logger.warning("ingest: silence detection skipped (%s)", exc)
            inp["silences"] = []
    else:
        inp["silences"] = []
    ctx.emit("stage_completed", {"stage": "ingest",
                                 "detail": f"audio {duration:.1f}s"
                                           + (f", loudness {gain_db:+.1f} dB gain" if gain_db else "")})
    ctx.stage_done("ingest", {"duration": duration, "loudness_gain_db": gain_db})


def stage_transcribe(ctx: RunContext, proj: dict) -> None:
    """Word-level NVIDIA Parakeet CTC ASR; the Master Plan model is unrelated."""
    ctx.stage("transcribe", "running")
    from .. import transcription
    audio = proj["inputs"]["audio_path"]
    transcript = transcription.transcribe_auto(
        audio,
        progress=lambda msg, p: ctx.emit(
            "stage_progress",
            {"stage": "transcribe", "message": msg, "percent": p},
        ),
    )
    if not transcript["words"]:
        raise RuntimeError("transcription produced no words")
    proj["transcript"] = transcript
    ctx.save(proj)
    ctx.emit("stage_completed", {"stage": "transcribe",
                                 "detail": f"{transcript['word_count']} words, "
                                           f"{len(transcript['segments'])} segments "
                                           f"({transcript['model']})"})
    ctx.stage_done("transcribe",
                   {"words": transcript["word_count"], "model": transcript["model"],
                    "duration": transcript["duration"],
                    "validation": transcript.get("validation", {})})


def stage_normalize(ctx: RunContext, proj: dict) -> None:
    ctx.stage("normalize", "running")
    tr = proj["transcript"]
    summary = plans.transcript_summary(tr)
    tr["summary"] = summary
    tr["normalized"] = True
    ctx.save(proj)
    ctx.stage_done("normalize", {"word_count": summary["word_count"]})
    ctx.emit("stage_completed", {"stage": "normalize",
                                 "detail": f"top keywords: {', '.join(summary['top_keywords'][:8])}"})


def stage_blueprint(ctx: RunContext, proj: dict) -> None:
    ctx.stage("global_blueprint", "running")
    tr = proj["transcript"]
    context = {
        "audio_duration": tr["duration"],
        "style": proj["inputs"].get("style", "cinematic"),
        "word_count": tr["summary"]["word_count"],
        "top_keywords": tr["summary"]["top_keywords"][:20],
        "sentences": tr["summary"]["sentences"][:60],
        "words": tr["words"][:200],
    }
    blueprint = ctx.llm("global_blueprint", context)
    proj["blueprint"] = blueprint
    ctx.save(proj)
    ctx.emit("stage_completed", {"stage": "global_blueprint",
                                 "detail": f"'{blueprint.get('project_title', '')}' — "
                                           f"{len(blueprint.get('chapter_arc') or [])} chapters planned"})
    ctx.stage_done("global_blueprint", {"title": blueprint.get("project_title")})


def stage_chapters(ctx: RunContext, proj: dict) -> None:
    ctx.stage("chapters", "running")
    proj["chapters"] = plans.build_chapters(proj, proj["blueprint"], proj["transcript"])
    ctx.save(proj)
    ctx.stage_done("chapters", {"count": len(proj["chapters"])})
    ctx.emit("stage_completed", {"stage": "chapters",
                                 "detail": f"{len(proj['chapters'])} chapters"})


def stage_chunking(ctx: RunContext, proj: dict) -> None:
    ctx.stage("chunking", "running")
    proj["chunks"] = plans.build_chunks(proj["chapters"], proj["transcript"])
    total_scenes_est = 0
    for c in proj["chunks"]:
        total_scenes_est += max(2, int((c["end_s"] - c["start_s"]) / 8))
    proj["stats"]["scenes_total"] = total_scenes_est
    proj["stats"]["scenes_done"] = 0
    ctx.save(proj)
    ctx.stage_done("chunking", {"chunks": len(proj["chunks"])})
    ctx.emit("stage_completed", {"stage": "chunking",
                                 "detail": f"{len(proj['chunks'])} chunks across "
                                           f"{len(proj['chapters'])} chapters"})


# ================================================================ per-chunk stages

def stage_plans_parallel(ctx: RunContext, proj: dict) -> None:
    """Pre-plan EVERY chunk's scenes in parallel LLM calls.

    chunk_planning is the dominant serial LLM cost (~20-65s per chunk
    with reasoning models): 8 chunks = ~4-8 serial minutes.  The calls
    are independent, so they run concurrently — total wall time becomes
    ~one call's latency.  Same number of API calls (zero waste), same
    deterministic per-chunk context, same cache keys.

    Workers ONLY call the LLM; all state merging and stat bumps happen
    here in the main thread (thread-safe by construction).  A failed
    chunk simply has no `_plan` and stage_chunk_plan does its own call
    later (graceful degradation, resume-safe).
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    ctx.stage("plans_parallel", "running")
    pending = [c for c in proj.get("chunks", []) if not c.get("_plan")]
    if not pending:
        ctx.stage_done("plans_parallel", {"pre_planned": 0})
        return

    from ..llm.manager import get_manager
    from ..llm import LLMOperationError
    manager = get_manager()
    provider_ids = context_mod._project_provider_ids(proj)
    proj_id = proj["id"]

    def _plan_one(chunk: dict) -> tuple[str, dict | None, dict | None]:
        words = _chunk_words(proj, chunk)
        cctx = {
            "chunk_id": chunk["id"],
            "chunk_duration": round(chunk["end_s"] - chunk["start_s"], 2),
            "style": proj["inputs"].get("style", "cinematic"),
            "chapter_title": chunk["chapter_title"],
            "chapter_mood": next((c["mood"] for c in proj["chapters"]
                                  if c["id"] == chunk["chapter_id"]), ""),
            "words": words,
            "word_index_base": chunk["word_start"],
            "total_chunk_words": chunk["word_end"] - chunk["word_start"] + 1,
            "theme": chunk.get("theme", ""),
        }
        try:
            value, meta = manager.run_operation("chunk_planning", cctx,
                                                project_id=proj_id,
                                                provider_ids=provider_ids)
            return chunk["id"], value, meta
        except LLMOperationError as exc:
            logger.warning("parallel chunk plan %s failed: %s",
                           chunk["id"], str(exc)[:140])
            return chunk["id"], None, None

    results: dict[str, dict] = {}
    metas: list[dict] = []
    workers = min(4, len(pending))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_plan_one, c) for c in pending]
            try:
                for fut in as_completed(futures):
                    ctx.check_interrupt()
                    cid, value, meta = fut.result()
                    if value is not None:
                        results[cid] = value
                    if meta:
                        metas.append(meta)
            except PipelineInterrupt:
                for f in futures:
                    f.cancel()
                raise
    else:
        for c in pending:
            ctx.check_interrupt()
            cid, value, meta = _plan_one(c)
            if value is not None:
                results[cid] = value
            if meta:
                metas.append(meta)

    proj = ctx.proj()
    for c in proj["chunks"]:
        if c["id"] in results:
            c["_plan"] = results[c["id"]]
    for meta in metas:
        context_mod.apply_llm_stats(proj, meta)
    ctx.save(proj)
    ctx.emit("stage_completed", {"stage": "plans_parallel",
                                 "detail": f"{len(results)}/{len(pending)} chunks pre-planned"})
    ctx.stage_done("plans_parallel", {"pre_planned": len(results)})


def stage_audio_plans_parallel(ctx: RunContext, proj: dict) -> None:
    """Pre-plan every chunk's audio blueprint concurrently.

    Audio planning is independent per chunk and is network-bound, so serial
    calls add their latencies together for no benefit. Workers only call the
    LLM; the resulting `_audio_plan` values are merged into project state by
    the main thread. `stage_chunk_audio_plan` reuses these values, so a
    successful pre-plan never causes a second identical request.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    ctx.stage("audio_plans_parallel", "running")
    pending = [c for c in proj.get("chunks", []) if not c.get("_audio_plan")]
    if not pending:
        ctx.stage_done("audio_plans_parallel", {"pre_planned": 0})
        return

    from ..llm.manager import get_manager
    from ..llm import LLMOperationError

    manager = get_manager()
    provider_ids = context_mod._project_provider_ids(proj)
    project_id = proj["id"]

    def _audio_context(chunk: dict) -> dict:
        words = _chunk_words(proj, chunk)
        scene_kws: list[str] = []
        for scene in chunk.get("scenes", []):
            scene_kws.extend(scene.get("keywords") or [])
        mood = next((c.get("mood", "") for c in proj.get("chapters", [])
                     if c.get("id") == chunk.get("chapter_id")), "")
        return {
            "chunk_id": chunk["id"],
            "chunk_duration": round(chunk["end_s"] - chunk["start_s"], 2),
            "chapter_mood": mood,
            "style": proj["inputs"].get("style", "cinematic"),
            "scene_keywords": list(dict.fromkeys(scene_kws))[:16],
            "words": words,
            "word_index_base": chunk["word_start"],
        }

    def _plan_one(chunk: dict) -> tuple[str, dict | None, dict | None]:
        try:
            value, meta = manager.run_operation(
                "audio_planning", _audio_context(chunk),
                project_id=project_id, provider_ids=provider_ids)
            return chunk["id"], value, meta
        except LLMOperationError as exc:
            logger.warning("parallel audio plan %s failed: %s", chunk["id"], exc)
            return chunk["id"], None, None

    results: dict[str, dict] = {}
    metas: list[dict] = []
    workers = min(4, len(pending))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers,
                                thread_name_prefix="preaudio") as pool:
            futs = [pool.submit(_plan_one, chunk) for chunk in pending]
            for fut in as_completed(futs):
                ctx.check_interrupt()
                cid, value, meta = fut.result()
                if value is not None:
                    results[cid] = value
                if meta:
                    metas.append(meta)
    else:
        cid, value, meta = _plan_one(pending[0])
        if value is not None:
            results[cid] = value
        if meta:
            metas.append(meta)

    proj = ctx.proj()
    for chunk in proj.get("chunks", []):
        if chunk["id"] in results:
            chunk["_audio_plan"] = results[chunk["id"]]
    for meta in metas:
        context_mod.apply_llm_stats(proj, meta)
    ctx.save(proj)
    ctx.stage_done("audio_plans_parallel", {
        "pre_planned": len(results), "workers": workers})
    ctx.emit("stage_completed", {
        "stage": "audio_plans_parallel",
        "detail": f"{len(results)}/{len(pending)} chunks pre-planned in parallel"})


def _chunk(proj: dict, chunk_id: str) -> dict:
    for c in proj["chunks"]:
        if c["id"] == chunk_id:
            return c
    raise KeyError(chunk_id)


def chunk_stage_id(chunk_id: str, sub: str) -> str:
    return f"chunk_{chunk_id}_{sub}"


def stage_chunk_plan(ctx: RunContext, proj: dict, chunk_id: str) -> None:
    chunk = _chunk(proj, chunk_id)
    sid = chunk_stage_id(chunk_id, "plan")
    ctx.stage(sid, "running")
    words = _chunk_words(proj, chunk)
    context = {
        "chunk_id": chunk["id"],
        "chunk_duration": round(chunk["end_s"] - chunk["start_s"], 2),
        "style": proj["inputs"].get("style", "cinematic"),
        "chapter_title": chunk["chapter_title"],
        "chapter_mood": next((c["mood"] for c in proj["chapters"]
                              if c["id"] == chunk["chapter_id"]), ""),
        "words": words,
        "word_index_base": chunk["word_start"],
        "total_chunk_words": chunk["word_end"] - chunk["word_start"] + 1,
        "theme": chunk.get("theme", ""),
    }
    # the parallel pre-planning stage ran this op already (same context,
    # same deterministic cache key) — reuse it; fall back to a direct
    # call only when no pre-plan exists (resume from older projects or a
    # failed parallel attempt)
    plan = (chunk["_plan"] if "_plan" in chunk else ctx.llm("chunk_planning", context))
    # style must live ON the chunk: the timeline's transitions and the Ken
    # Burns camera pacing read it (a missing key silently degraded every
    # non-cinematic project to cinematic defaults)
    chunk["style"] = proj["inputs"].get("style", "cinematic")
    chunk["theme"] = plan.get("theme") or chunk.get("theme") or ""
    raw_scenes = plan.get("scenes") or []
    scenes = []
    for i, sc in enumerate(raw_scenes):
        ws = int(sc.get("word_start", 0) or 0) + chunk["word_start"]
        we = int(sc.get("word_end", ws - chunk["word_start"]) or 0) + chunk["word_start"]
        ws = min(max(ws, chunk["word_start"]), chunk["word_end"])
        we = min(max(we, ws), chunk["word_end"])
        scenes.append({
            "id": scene_id(chunk["id"], i),
            "chunk_id": chunk["id"],
            "index": i,
            "intent": str(sc.get("intent") or ""),
            "visual_subject": str(sc.get("visual_subject") or ""),
            "keywords": [str(k) for k in (sc.get("keywords") or [])][:8],
            "style": str(sc.get("style") or proj["inputs"].get("style", "cinematic")),
            # deterministic shot rhythm (wide→medium→close per chunk) —
            # also feeds the ranking bonus: clips whose text mentions the
            # shot type (aerial/close/macro…) rank higher for that scene
            "shot_type": easing_mod.shot_type(i, seed=int(chunk.get("index", 0))),
            "min_duration": float(sc.get("min_duration") or 3),
            "max_duration": float(sc.get("max_duration") or 16),
            "word_start": ws,
            "word_end": we,
            "transition_in": sc.get("transition_in") or "cut",
            "notes": str(sc.get("notes") or "")[:400],
        })
    scenes = plans.fill_scene_gaps(chunk, scenes)
    chunk["scenes"] = scenes
    _refresh_scene_progress(proj)
    ctx.save(proj)
    ctx.stage_done(sid, {"scenes": len(scenes)})
    ctx.emit("stage_completed", {"stage": sid,
                                 "detail": f"chunk {chunk_id}: {len(scenes)} scenes planned"})


def stage_chunk_footage(ctx: RunContext, proj: dict, chunk_id: str) -> None:
    """Acquire candidates for every scene (no per-scene LLM), then run ONE
    batched footage review for the whole chunk; only rejected scenes get
    targeted replacement searches."""
    from ..mcp import select as mcp_select
    chunk = _chunk(proj, chunk_id)
    sid = chunk_stage_id(chunk_id, "footage")
    ctx.stage(sid, "running")
    opts = _opts(proj)
    used_sources = mcp_select.SyncSourceSet(_used_clip_refs(proj))
    pending: list[dict] = []          # scenes needing acquisition
    entries: list[tuple] = []         # (scene, candidate, file) for batch review
    for i, sc in enumerate(chunk["scenes"]):
        ctx.check_interrupt()
        proj = ctx.proj()
        chunk = _chunk(proj, chunk_id)
        sc = chunk["scenes"][i]
        if sc.get("candidate"):
            continue  # already acquired (resume)
        pending.append(sc)
    # ---- phase 1: acquire without review (PARALLEL downloads) ----
    # NOTE: `pending` holds only scenes WITHOUT candidates (resume can leave
    # a partially-acquired chunk) — the scene must be looked up BY ID in the
    # freshly loaded chunk, never by list position.
    def _find_scene(chunk_: dict, scene_id: str):
        for sc_ in chunk_["scenes"]:
            if sc_["id"] == scene_id:
                return sc_
        return None

    from concurrent.futures import ThreadPoolExecutor, as_completed
    from .. import config as app_config
    from ..resources import adaptive_download_workers
    # Cap concurrent downloads by free RAM so a 7 GiB phone does not thrash.
    cfg_workers = int((app_config.load().get("limits") or {})
                      .get("download_workers", 12) or 12)
    download_workers = adaptive_download_workers(cfg_workers)
    for sc in pending:
        ctx.emit("scene_started", {"chunk_id": chunk_id, "scene_id": sc["id"],
                                   "scene_index": sc.get("index", 0),
                                   "scenes_total": len(chunk["scenes"]),
                                   "intent": (sc.get("intent") or "")[:80]})

    def _acquire_one(sc: dict) -> dict:
        # Tag this worker's searches with the project so every source attempt
        # reaches the UI as it happens. ContextVar is per-task, so the thread
        # pool gets its own copy and workers cannot cross-tag.
        try:
            from ..mcp.universal_source import set_project_context
            set_project_context(ctx.project_id)
        except Exception as exc:
            # Not fatal, but media_source events then carry no project tag
            # and the UI silently shows nothing for this scene.
            logger.debug("set_project_context failed: %s", exc)
        try:
            cand, file_info, stats = mcp_select.acquire_footage_candidate(
                proj, sc, opts, used_sources=used_sources)
            return {"ok": True, "scene_id": sc["id"], "cand": cand,
                    "file_info": file_info, "stats": stats}
        except Exception as exc:  # noqa: BLE001 — per-scene isolation
            return {"ok": False, "scene_id": sc["id"], "exc": exc}

    results: list[dict] = []
    workers = max(1, min(download_workers, len(pending)))
    if workers > 1 and len(pending) > 1:
        # concurrent downloads: `used_sources` is a SyncSourceSet (workers
        # reserve refs before downloading — no duplicate clips in a wave);
        # project stats are serialized via select._bump_download_stats.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_acquire_one, sc) for sc in pending]
            try:
                for fut in as_completed(futures):
                    ctx.check_interrupt()
                    results.append(fut.result())
            except PipelineInterrupt:
                for f in futures:
                    f.cancel()
                raise
    else:
        for sc in pending:
            ctx.check_interrupt()
            results.append(_acquire_one(sc))

    # ---- merge results in the MAIN thread (deterministic state) ----
    proj = ctx.proj()
    chunk = _chunk(proj, chunk_id)
    for res in results:
        sc = _find_scene(chunk, res["scene_id"])
        if sc is None or sc.get("candidate"):
            continue   # scene vanished or was acquired meanwhile
        if not res["ok"]:
            logger.error("scene %s acquisition failed: %s",
                         res["scene_id"], res["exc"])
            _apply_fallback(proj, ctx, sc, res["exc"], opts)
            continue
        cand, file_info, stats = res["cand"], res["file_info"], res["stats"]
        sc["candidate"] = _candidate_record(cand, file_info)
        sc["status"] = "acquired"
        sc["_pending_review"] = False
        used_sources.add(cand.get("direct_url") or cand.get("candidate_id", ""))
        sc["_last_source"] = cand.get("source", "")
        entries.append((sc, cand, file_info))
        proj = ctx.proj()
        _refresh_scene_progress(proj)
        ctx.save(proj)
        ctx.emit("scene_completed", {"chunk_id": chunk_id, "scene_id": sc["id"],
                                     "candidate_id": cand["candidate_id"],
                                     "source": cand.get("source"),
                                     "stats": stats})

    # Reviews do NOT happen here. The manifest-first contract puts every LLM
    # call at the front (planning) or the end (verification); this stage only
    # acquires. Scenes stay flagged and stage_verify_assets reviews them once
    # every chunk is in hand - so a rejection can be re-hunted without the
    # pipeline ever asking the model what to do mid-acquisition.
    chunk["_pending_footage_review"] = False
    ctx.stage_done(sid, {"scenes": len(chunk["scenes"]),
                         "pending_review": 0, "pre_download_only": True})


def _candidate_record(cand: dict, file_info: dict) -> dict:
    path = file_info["path"]
    # Measure the clip, do not trust the scraper's claim. Several stock
    # sources publish no duration at all, so this field was None and the
    # timeline assumed the clip could cover the planned segment: a real run
    # planned a 33.95s event from a far shorter clip, ffmpeg emitted only
    # what existed, and a 51.6s narration produced a 16.5s video.
    measured = 0.0
    m_width = m_height = None
    m_fps = None
    try:
        _vi = ffmpeg.probe(path).get("video") or {}
        measured = float(_vi.get("duration") or 0.0)
        try:
            m_fps = float(_vi.get("fps")) if _vi.get("fps") else None
        except (TypeError, ValueError):
            m_fps = None
        # Dimensions come from the same probe. Two coverr candidates were
        # recorded as width=None, height=1080 while the file on disk was
        # actually 1920x1080 -- the scraper's claim is as unreliable for
        # geometry as it is for duration.
        m_width = int(_vi.get("width") or 0) or None
        m_height = int(_vi.get("height") or 0) or None
    except Exception as exc:            # noqa: BLE001 - fall back to the claim
        logger.warning("could not measure %s: %s", path, exc)
    claimed = cand.get("duration")
    try:
        claimed = float(claimed) if claimed is not None else 0.0
    except (TypeError, ValueError):
        claimed = 0.0
    rec = {
        "candidate_id": cand["candidate_id"],
        "file": path,
        "source": cand.get("source", ""),
        "title": cand.get("title", ""),
        "duration": round(measured or claimed, 3) or None,
        "duration_source": "measured" if measured else ("claimed" if claimed else "unknown"),
        "width": m_width or cand.get("width"),
        "height": m_height or cand.get("height"),
        "fps": round(m_fps, 3) if m_fps else cand.get("fps"),
        "dimensions_source": "measured" if (m_width and m_height) else "claimed",
    }
    # Carry the pre-download acceptance decision and the remote measurement
    # into the project record. Two reasons: the VERIFY phase uses it to avoid
    # re-reviewing metadata the reviewer already accepted, and the run report
    # can then show what was measured before a byte was fetched.
    if isinstance(cand.get("prerate"), dict):
        rec["prerate"] = cand["prerate"]
    if isinstance(cand.get("probe"), dict) and cand["probe"]:
        rec["probe"] = cand["probe"]
    return rec


def _apply_fallback(proj: dict, ctx: RunContext, sc: dict, exc: Exception,
                    opts: dict) -> None:
    fallback = _fallback_clip(proj, sc, opts)
    if fallback is None:
        # synthetic is disabled, so there is nothing to fall back to. Mark the
        # scene as failed instead of writing a None candidate, which would
        # crash the timeline on `fallback["candidate_id"]`.
        sc["status"] = "failed"
        sc["fallback"] = False
        proj = ctx.proj()
        # Recompute rather than increment: a replacement failure may happen
        # after this scene was already counted when its first candidate arrived.
        _refresh_scene_progress(proj)
        proj["qc"]["repaired"].append({
            "scope": "stock", "id": sc["id"], "action": "scene skipped",
            "detail": f"no real footage and synthetic disabled: {str(exc)[:160]}"})
        ctx.save(proj)
        ctx.emit("footage_rejected", {
            "scene_id": sc["id"],
            "reason": f"acquisition failed and synthetic fallback disabled: {str(exc)[:100]}"})
        return
    sc["candidate"] = fallback
    sc["status"] = "fallback"
    sc["fallback"] = True
    proj = ctx.proj()
    _refresh_scene_progress(proj)
    proj["qc"]["repaired"].append({"scope": "stock", "id": sc["id"],
                                   "action": "fallback visual",
                                   "detail": str(exc)[:200]})
    ctx.save(proj)
    ctx.emit("footage_rejected", {"scene_id": sc["id"],
                                  "reason": f"acquisition failed → fallback: {str(exc)[:120]}"})
    ctx.emit("scene_completed", {"chunk_id": sc.get("chunk_id"), "scene_id": sc["id"],
                                 "candidate_id": fallback["candidate_id"],
                                 "source": "fallback"})


def _replace_scene(ctx: RunContext, proj: dict, chunk_id: str, sc: dict,
                   opts: dict, used_sources: set, last_source) -> None:
    from ..mcp import select as mcp_select
    try:
        got = mcp_select.acquire_footage(proj, sc, opts,
                                         used_sources=used_sources,
                                         last_source=last_source,
                                         review_rounds=1)
        cand = got["candidate"]
        sc["candidate"] = _candidate_record(cand, {"path": got["file"]})
        sc["status"] = "acquired"
        sc["fallback"] = False
        proj = ctx.proj()
        ctx.save(proj)
        ctx.emit("scene_completed", {"chunk_id": chunk_id, "scene_id": sc["id"],
                                     "candidate_id": cand["candidate_id"],
                                     "source": cand.get("source"),
                                     "replacement": True})
    except Exception as exc:
        logger.error("replacement for scene %s failed: %s", sc["id"], exc)
        _apply_fallback(proj, ctx, sc, exc, opts)


def _retile_words(chunk: dict, scenes: list[dict]) -> list[dict]:
    """Re-tile the chunk's word range across the scenes that have footage.

    A scene dropped for lack of footage leaves its words with no event, but the
    narration still plays over that time - so a surviving neighbour's clip has
    to run longer to cover it. build_visual_events takes word_start/word_end
    straight from each scene, so a gap in the scene list became a gap in event
    coverage and timeline validation rejected the whole chunk
    ("words uncovered by events: [0, 1, 2, 3, 4, 5, 6, 7]") - killing a run
    after ~40 minutes because free stock could not supply a 1080p source.

    Returns COPIES: the recorded scene boundaries in project state are left
    alone, since audio planning and the blueprint still refer to them.
    """
    if not scenes:
        return scenes
    lo = int(chunk["word_start"])
    hi = int(chunk["word_end"])
    ordered = sorted(scenes, key=lambda s: int(s["word_start"]))
    starts = [int(s["word_start"]) for s in ordered]
    ends = [int(s["word_end"]) for s in ordered]
    out: list[dict] = []
    prev_end = lo - 1
    for i, sc in enumerate(ordered):
        next_start = starts[i + 1] if i + 1 < len(ordered) else hi + 1
        new_start = min(starts[i], prev_end + 1)
        new_end = max(ends[i], next_start - 1)
        new_start = max(lo, min(new_start, hi))
        new_end = max(new_start, min(new_end, hi))
        out.append({**sc, "word_start": new_start, "word_end": new_end})
        prev_end = new_end
    return out


def stage_chunk_timeline(ctx: RunContext, proj: dict, chunk_id: str) -> None:
    chunk = _chunk(proj, chunk_id)
    sid = chunk_stage_id(chunk_id, "timeline")
    ctx.stage(sid, "running")
    words = proj["transcript"]["words"]
    candidates = _scene_candidates(chunk)
    # A scene whose synthetic fallback was declined carries candidate=None.
    # Reading sc["candidate"].get(...) on it raised
    # "'NoneType' object has no attribute 'get'" and killed the whole run at
    # 97% after 75 minutes. Such a scene simply has no footage, so it is
    # dropped from the timeline rather than crashing it.
    drawable, context = _timeline_llm_input(proj, chunk)
    # No budget gate: every semantic checkpoint runs on every project.
    # stage_timelines_parallel normally supplies this plan up front; the LLM
    # call here is the fallback for a chunk that failed or predates it.
    plan = (chunk["_timeline_plan"] if "_timeline_plan" in chunk else ctx.llm("timeline_planning", context))
    events = timeline_mod.build_visual_events(
        chunk, drawable, words,
        timeline_plan=plan, candidates=candidates,
        silences=(proj.get("inputs") or {}).get("silences") or [],
        total_duration=(proj.get("transcript") or {}).get("duration"))
    errors = timeline_mod.validate_timeline(chunk, events, words)
    if errors:
        raise RuntimeError("timeline validation failed: " + "; ".join(errors[:5]))
    chunk["timeline"] = {"plan": plan, "events": events}
    chunk["_audio_bounds"] = list(timeline_mod.chunk_audio_bounds(
            chunk, words,
            total_duration=(proj.get("transcript") or {}).get("duration")))
    ctx.save(proj)
    ctx.stage_done(sid, {"events": len(events)})
    ctx.emit("stage_completed", {"stage": sid,
                                 "detail": f"chunk {chunk_id}: {len(events)} visual events "
                                           f"synced to words"})


def _timeline_llm_input(proj: dict, chunk: dict) -> tuple[list[dict], dict]:
    """Build (drawable scenes, timeline_planning context) for one chunk.

    Shared by stage_chunk_timeline and stage_timelines_parallel so the parallel
    pre-plan asks exactly the question the serial stage would have asked - a
    divergent context would produce a plan that validation then rejects.
    _retile_words is pure and returns copies, so this is thread-safe.
    """
    drawable = [sc for sc in chunk["scenes"] if sc.get("candidate")]
    dropped = len(chunk["scenes"]) - len(drawable)
    if dropped:
        logger.warning("chunk %s: %d scene(s) have no footage and are dropped "
                       "from the timeline", chunk["id"], dropped)
    if not drawable:
        raise RuntimeError(
            f"chunk {chunk['id']} has no usable footage in any scene; cannot "
            f"build a timeline (synthetic fallback is disabled)")
    drawable = _retile_words(chunk, drawable)
    context = {
        "chunk_id": chunk["id"],
        "chunk_duration": round(chunk["end_s"] - chunk["start_s"], 2),
        "style": proj["inputs"].get("style", "cinematic"),
        "scenes": [{
            "id": sc["id"], "index": sc["index"], "intent": sc["intent"],
            "visual_subject": sc["visual_subject"], "keywords": sc["keywords"],
            "min_duration": sc["min_duration"], "max_duration": sc["max_duration"],
            "duration": round(float(sc["candidate"].get("duration") or 8), 2),
        } for sc in drawable],
        "candidates": {sc["id"]: {
            "candidate_id": sc["candidate"].get("candidate_id"),
            "title": sc["candidate"].get("title"),
            "source": sc["candidate"].get("source"),
            "duration": sc["candidate"].get("duration"),
        } for sc in drawable},
    }
    return drawable, context


def stage_timelines_parallel(ctx: RunContext, proj: dict) -> None:
    """Pre-plan EVERY chunk's timeline in parallel LLM calls.

    timeline_planning is the second dominant serial LLM cost after
    chunk_planning, and stage_plans_parallel already proved the pattern: the
    calls are independent per chunk, so wall time collapses to roughly one
    call's latency instead of one per chunk. Same number of API calls, same
    deterministic per-chunk context (built by the shared helper above), same
    cache keys.

    Workers ONLY call the LLM; `_timeline_plan` is attached in the main thread.
    A chunk that fails here simply has no pre-plan and stage_chunk_timeline
    makes its own call later - graceful degradation, resume-safe.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    ctx.stage("timelines_parallel", "running")
    pending = [c for c in proj.get("chunks", [])
               if not c.get("_timeline_plan")
               and not (c.get("timeline") or {}).get("plan")]
    if not pending:
        ctx.stage_done("timelines_parallel", {"pre_planned": 0})
        return

    from ..llm.manager import get_manager
    from ..llm import LLMOperationError
    manager = get_manager()
    provider_ids = context_mod._project_provider_ids(proj)
    proj_id = proj["id"]

    def _timeline_one(chunk: dict) -> tuple[str, dict | None, dict | None]:
        try:
            _drawable, tctx = _timeline_llm_input(proj, chunk)
        except Exception:                            # noqa: BLE001
            # No usable footage: the serial stage will raise the real error.
            return chunk["id"], None, None
        try:
            value, meta = manager.run_operation("timeline_planning", tctx,
                                                project_id=proj_id,
                                                provider_ids=provider_ids)
        except LLMOperationError as e:
            logger.warning("pre-timeline for chunk %s failed: %s",
                           chunk["id"], e)
            return chunk["id"], None, None
        return chunk["id"], value, meta

    done = 0
    max_workers = _plan_parallelism(len(pending))
    with ThreadPoolExecutor(max_workers=max_workers,
                            thread_name_prefix="pretime") as ex:
        futs = {ex.submit(_timeline_one, c): c["id"] for c in pending}
        for fut in as_completed(futs):
            cid, value, meta = fut.result()
            if value is None:
                continue
            chunk = _chunk(proj, cid)
            chunk["_timeline_plan"] = value
            done += 1
    ctx.save(proj)
    ctx.stage_done("timelines_parallel", {"pre_planned": done,
                                          "workers": max_workers})
    ctx.emit("stage_completed", {
        "stage": "timelines_parallel",
        "detail": f"{done}/{len(pending)} chunk timelines pre-planned "
                  f"in parallel"})


def _plan_parallelism(n: int) -> int:
    """Worker count for the parallel LLM pre-plan stages.

    Bounded by the configured LLM concurrency and the number of chunks; the
    phone's uplink and the provider rate limit are the real ceiling, not CPU.
    """
    from .. import config as app_config
    cap = int(getattr(app_config, "LLM_PARALLEL", 0) or 0) or 4
    return max(1, min(n, cap))


def stage_drafts_parallel(ctx: RunContext, proj: dict) -> None:
    """P2-1: render every chunk draft concurrently, capped and RAM-guarded.

    Same shape as the other pre-plan stages: workers do the work and return
    their result, and ALL project-state writes happen here in the main thread,
    so nothing mutates `proj` from a worker. A chunk that fails is simply left
    without a draft and stage_chunk_draft renders it later.

    Encoder safety is the whole design constraint. Two concurrent drafts would
    each open up to encoder_slots() segment encoders, and Android dies at four
    concurrent 1080p MediaCodec instances (rc=245, recorded in render.py).
    render._encode_semaphore bounds the process-wide total, so two drafts share
    the same encoder budget instead of doubling it - what parallelises is the
    probing, filter setup, muxing and I/O around the encodes.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from .render import parallel_draft_workers, render_chunk_draft

    ctx.stage("drafts_parallel", "running")
    pending = [c for c in proj.get("chunks", [])
               if (c.get("timeline") or {}).get("events")
               and not (c.get("draft") or {}).get("path")]
    if not pending:
        ctx.stage_done("drafts_parallel", {"parallel_drafts": 0})
        return

    workers = parallel_draft_workers()
    if workers < 2 or len(pending) < 2:
        # Nothing to gain from a pool; let the serial stage do it so failures
        # surface with the normal per-chunk stage id.
        ctx.stage_done("drafts_parallel", {"parallel_drafts": 0,
                                           "workers": workers,
                                           "reason": "cap or single chunk"})
        return

    def _draft_one(chunk: dict) -> tuple[str, dict | None, str]:
        import copy as _copy
        try:
            # Workers get their own chunk copy; the live project is never
            # mutated from a worker thread.
            local_chunk = _copy.deepcopy(chunk)
            return chunk["id"], render_chunk_draft(proj, local_chunk), ""
        except Exception as e:                          # noqa: BLE001
            logger.warning("parallel draft for chunk %s failed: %s",
                           chunk["id"], e)
            return chunk["id"], None, str(e)

    done = 0
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=workers,
                            thread_name_prefix="draft") as ex:
        futs = {ex.submit(_draft_one, c): c["id"] for c in pending}
        for fut in as_completed(futs):
            cid, draft, err = fut.result()
            if draft is None:
                failures.append(f"{cid}: {err[:120]}")
                continue
            # state write in the main thread only
            _chunk(proj, cid)["draft"] = draft
            done += 1
    ctx.save(proj)
    ctx.stage_done("drafts_parallel", {"parallel_drafts": done,
                                       "workers": workers,
                                       "failed": len(failures)})
    ctx.emit("stage_completed", {
        "stage": "drafts_parallel",
        "detail": f"{done}/{len(pending)} chunk drafts rendered with "
                  f"{workers} workers"
                  + (f"; deferred to serial stage: {'; '.join(failures)}"
                     if failures else "")})


def _sync_context(proj: dict, chunk: dict, events: list[dict]) -> dict:
    """sync_review payload for a given event list. Shared by the serial stage
    and the parallel pre-review so the two cannot drift."""
    words = proj["transcript"]["words"]
    return {
        "chunk_id": chunk["id"],
        "events": [{
            "event_id": ev["id"], "scene_id": ev["scene_id"],
            "words": timeline_mod.words_text(words, ev["word_start"], ev["word_end"], 40),
            "clip_title": next(((s.get("candidate") or {}).get("title", "")
                                for s in chunk["scenes"]
                                if s["id"] == ev["scene_id"]), ""),
            "clip_source": ev.get("clip_source"),
            "duration": round(ev["timeline_end"] - ev["timeline_start"], 2),
        } for ev in events],
    }


def _apply_sync_repairs(events: list[dict], review: dict) -> list[str]:
    """Apply a sync_review's repairs in place; returns the touched event ids.

    Only `retransition` changes anything - boundaries are deterministic, so
    semantic retiming is ignored exactly as the serial stage does.
    """
    touched: list[str] = []
    for repair in (review.get("repairs") or []):
        ev_id, action = repair.get("event_id"), repair.get("action")
        ev = next((e for e in events if e["id"] == ev_id), None)
        if ev is None:
            continue
        if action == "retransition":
            ev["transition"] = "crossfade"
            touched.append(ev_id)
    return touched


def stage_sync_parallel(ctx: RunContext, proj: dict) -> None:
    """Run every chunk's sync_review repair loop concurrently.

    sync_review is network-bound, so parallelising it costs no encoder
    concurrency - unlike parallel chunk drafts, which the render module
    documents as failing on Android at 4-wide 1080p MediaCodec (rc=245).

    Each worker runs the whole approve/repair loop on a DEEP COPY of its
    chunk's events and returns the final review plus the event ids it
    retransitioned. The main thread applies those to the real events, so no
    worker ever touches shared state. A chunk that fails here is simply
    re-reviewed by stage_chunk_sync later.
    """
    import copy as _copy
    from concurrent.futures import ThreadPoolExecutor, as_completed

    ctx.stage("sync_parallel", "running")
    pending = [c for c in proj.get("chunks", [])
               if (c.get("timeline") or {}).get("events")
               and "sync_review" not in (c.get("timeline") or {})]
    if not pending:
        ctx.stage_done("sync_parallel", {"pre_reviewed": 0})
        return

    from ..llm.manager import get_manager
    from ..llm import LLMOperationError
    manager = get_manager()
    provider_ids = context_mod._project_provider_ids(proj)
    proj_id = proj["id"]

    def _sync_one(chunk: dict) -> tuple[str, dict | None, list[str]]:
        events = _copy.deepcopy(chunk["timeline"]["events"])
        review: dict | None = None
        touched: list[str] = []
        try:
            for _round in range(MAX_CHUNK_REPAIRS):
                value, _meta = manager.run_operation(
                    "sync_review", _sync_context(proj, chunk, events),
                    project_id=proj_id, provider_ids=provider_ids)
                review = value
                if review.get("approved"):
                    break
                touched += _apply_sync_repairs(events, review)
        except LLMOperationError as e:
            logger.warning("pre-sync for chunk %s failed: %s", chunk["id"], e)
            return chunk["id"], None, []
        return chunk["id"], review, touched

    done = 0
    workers = _plan_parallelism(len(pending))
    with ThreadPoolExecutor(max_workers=workers,
                            thread_name_prefix="presync") as ex:
        futs = {ex.submit(_sync_one, c): c["id"] for c in pending}
        for fut in as_completed(futs):
            cid, review, touched = fut.result()
            if review is None:
                continue
            chunk = _chunk(proj, cid)
            evs = chunk["timeline"]["events"]
            if touched:
                ids = set(touched)
                for ev in evs:
                    if ev["id"] in ids:
                        ev["transition"] = "crossfade"
                ctx.emit("sync_repaired", {"chunk_id": cid, "event_ids": touched})
            chunk["timeline"]["sync_review"] = review
            done += 1
    ctx.save(proj)
    ctx.stage_done("sync_parallel", {"pre_reviewed": done, "workers": workers})
    ctx.emit("stage_completed", {
        "stage": "sync_parallel",
        "detail": f"{done}/{len(pending)} chunk sync reviews pre-run in parallel"})


def stage_chunk_sync(ctx: RunContext, proj: dict, chunk_id: str) -> None:
    chunk = _chunk(proj, chunk_id)
    sid = chunk_stage_id(chunk_id, "sync")
    ctx.stage(sid, "running")
    events = chunk["timeline"]["events"]
    # stage_sync_parallel normally supplies this; skip the whole repair loop
    # when it already ran for this chunk.
    existing = (chunk.get("timeline") or {}).get("sync_review")
    if existing is not None:
        ctx.stage_done(sid, {"events": len(events), "pre_reviewed": True})
        return
    review: dict | None = None
    for round_i in range(MAX_CHUNK_REPAIRS):
        context = _sync_context(proj, chunk, events)
        review = ctx.llm("sync_review", context)
        if review.get("approved"):
            break
        _apply_sync_repairs(events, review)
        ctx.emit("sync_repaired", {"chunk_id": chunk_id,
                                   "repairs": review.get("repairs") or []})
    chunk["timeline"]["sync_review"] = review or {"approved": True}
    ctx.save(proj)
    ctx.stage_done(sid, {"events": len(events)})


# One emphasis SFX per this many seconds is the floor. Below it a two-minute
# video ships with a single effect, which reads as an unedited slideshow.
SFX_MIN_SPACING_S = 14.0


def _emphasis_sfx(proj: dict, chunk: dict) -> list[dict]:
    """Deterministic emphasis SFX from the narration words.

    Zero LLM cost and always available. Used both as the plan when the LLM is
    skipped and as a FLOOR when it is not: the LLM planned zero SFX for three
    of four chunks in a real run, so a finished horror video carried a single
    "ding" across two minutes.
    """
    from ..llm.tables import EMPHASIS_KINDS
    out: list[dict] = []
    for i, w in enumerate(_chunk_words(proj, chunk)):
        word = str(w.get("word", "")).lower().strip(".,!?;:")
        kind = EMPHASIS_KINDS.get(word)
        if not kind:
            continue
        conf = w.get("conf")
        vol = 0.5 * (0.85 + 0.3 * float(conf)) if conf is not None else 0.5
        out.append({"kind": kind,
                    "word_start": chunk["word_start"] + i,
                    "word_end": chunk["word_start"] + i,
                    "volume": round(min(2.0, vol), 3),
                    "timing": "at_word_start"})
    return out


# Closest two effects may sit. Scene cuts are placed by WORD count, not
# time, so on dense narration they cluster: a real chunk had cuts at 11.8,
# 15.1 and 18.4 s and then 33 s with none. A fixed 14 s minimum rejected
# every one of them, so this floor is small and a fill pass covers the gaps.
EFFECT_MIN_GAP_S = 4.0


def _boundary_sfx(proj: dict, chunk: dict) -> list[dict]:
    """Transition SFX at scene cuts, plus a fill pass over quiet stretches.

    _emphasis_sfx only fires on narration words present in a 24-entry map;
    in a real horror run that matched nothing, so the finished video carried
    no effects at all and the sfx axis read 0.00. Scene cuts always exist,
    so density no longer depends on vocabulary - but cuts are placed by word
    count, so they cluster on dense narration and leave long gaps. Pass 1
    takes the cuts and drops clustered duplicates; pass 2 drops evenly
    spaced hits into any stretch longer than the target interval.
    Kinds come from the style's own sfx ladder, not a global default.
    """
    words = _chunk_words(proj, chunk)
    if not words:
        return []
    from ..mcp.audio_styles import sfx_ladder
    style = (proj.get("inputs") or {}).get("style", "cinematic")
    try:
        ladder = sfx_ladder(style) or []
    except Exception:
        ladder = []
    rungs = [t for rung in ladder for t in (rung or [])] or ["whoosh"]
    base = int(chunk.get("word_start") or 0)
    chunk_start = float(chunk.get("start_s") or 0.0)
    dur = float(chunk.get("end_s") or 0.0) - chunk_start
    if dur <= 0:
        return []

    def _t_of(wi: int) -> float | None:
        j = wi - base
        if 0 <= j < len(words):
            return float(words[j].get("start") or 0.0) - chunk_start
        return None

    def _wi_at(t: float) -> int | None:
        best, bd = None, None
        for j, w in enumerate(words):
            dt = abs(float(w.get("start") or 0.0) - chunk_start - t)
            if bd is None or dt < bd:
                best, bd = base + j, dt
        return best

    # ---- pass 1: scene cuts, de-clustered ---------------------------
    picks: list[float] = []
    for i, sc in enumerate(chunk.get("scenes") or []):
        if i == 0:
            continue  # nothing transitions INTO the first shot
        wi = sc.get("word_start")
        if wi is None:
            continue
        t = _t_of(int(wi))
        if t is None or t <= 0:
            continue
        if any(abs(t - p) < EFFECT_MIN_GAP_S for p in picks):
            continue
        picks.append(t)

    # ---- pass 2: fill so the density target is actually met ---------
    target = max(1, int(dur // SFX_MIN_SPACING_S))
    if len(picks) < target:
        step = dur / (target + 1)
        for k in range(1, target + 1):
            t = k * step
            if any(abs(t - p) < EFFECT_MIN_GAP_S for p in picks):
                continue
            if len(picks) >= target:
                break
            picks.append(t)

    picks.sort()
    out: list[dict] = []
    for t in picks[:12]:
        wi = _wi_at(t)
        if wi is None:
            continue
        out.append({"kind": rungs[len(out) % len(rungs)],
                    "word_start": wi, "word_end": wi,
                    "volume": 0.45, "timing": "at_word_start"})
    return out


def _merged_sfx(proj: dict, chunk: dict, existing: list[dict] | None = None,
                cap: int = 12) -> list[dict]:
    """Scene-cut effects plus any keyword-emphasis effects, spacing enforced."""
    picks: list[dict] = []
    seen: set[tuple[int, int]] = set()
    for e in list(_boundary_sfx(proj, chunk)) + list(existing or []):
        key = (int(e.get("word_start", -1)), str(e.get("kind", "")))
        if key in seen:
            continue
        seen.add(key)
        picks.append(e)
    picks.sort(key=lambda e: int(e.get("word_start", 0)))
    return picks[:cap]


def stage_chunk_audio_plan(ctx: RunContext, proj: dict, chunk_id: str) -> None:
    chunk = _chunk(proj, chunk_id)
    sid = chunk_stage_id(chunk_id, "audio_plan")
    ctx.stage(sid, "running")
    words = _chunk_words(proj, chunk)
    scene_kws: list[str] = []
    for sc in chunk["scenes"]:
        scene_kws += sc.get("keywords", [])
    context = {
        "chunk_id": chunk["id"],
        "chunk_duration": round(chunk["end_s"] - chunk["start_s"], 2),
        "chapter_mood": chunk.get("_chapter_mood", ""),
        "style": proj["inputs"].get("style", "cinematic"),
        "scene_keywords": list(dict.fromkeys(scene_kws))[:16],
        "words": words,
        "word_index_base": chunk["word_start"],
    }
    # No budget gate: the audio blueprint is always planned by the model.
    # The parallel pre-planning stage uses the exact same context/cache key.
    # Older/resumed projects without `_audio_plan` transparently fall back to
    # the normal synchronous call.
    plan = (chunk["_audio_plan"] if "_audio_plan" in chunk
            else ctx.llm("audio_planning", context))
    from .audio import plan_defaults
    from ..mcp.audio_styles import default_mood
    _style = proj["inputs"].get("style")
    merged = plan_defaults(chunk["end_s"] - chunk["start_s"], style=_style)
    if plan:
        for key in ("music", "ambience", "notes", "silent_sections"):
            if key in plan and plan[key] is not None:
                merged[key] = {**(merged[key] if isinstance(merged[key], dict) else {}),
                               **(plan[key] if isinstance(plan[key], dict) else {})}
        merged["sfx"] = plan.get("sfx") or []
        # Floor the LLM plan with the deterministic scan. An empty
        # list from the model is an omission, not a design decision.
        planned = merged["sfx"]
        taken = {(e.get("kind"), e.get("word_start")) for e in planned}
        # Floor with scene-cut effects first, then keyword emphasis. The
        # keyword map alone matched 1 of 4 plausible words in a real run,
        # so the floor came back empty and the video shipped with no
        # effects at all - an empty floor cannot enforce a density target.
        floor = [e for e in _boundary_sfx(proj, chunk) + _emphasis_sfx(proj, chunk)
                 if (e.get("kind"), e.get("word_start")) not in taken]
        want = int((chunk["end_s"] - chunk["start_s"]) // SFX_MIN_SPACING_S)
        if len(planned) < want:
            merged["sfx"] = (planned + floor)[:max(want, len(planned), 1)]
    else:
        # deterministic emphasis detection (same vocabulary the heuristic
        # planner uses — zero LLM cost, always available)
        chapter_mood = chunk.get("_chapter_mood", "")
        from ..llm.tables import MOOD_MUSIC
        mood = MOOD_MUSIC.get(chapter_mood.lower()) or default_mood(_style)
        merged["music"]["mood"] = mood
        merged["notes"] = "deterministic audio plan (planner unavailable)"
        merged["sfx"] = _merged_sfx(proj, chunk, _emphasis_sfx(proj, chunk))
    # the music bed is a product requirement (rich video): the narration
    # stays primary via sidechain ducking, so the bed is always on —
    # the LLM may set use=False for some chunks, which produced a video
    # with a soundtrack that randomly stops. Enforce + give a default mood.
    merged["music"]["use"] = True
    if not merged["music"].get("mood"):
        merged["music"]["mood"] = default_mood(_style)
    merged["music"]["keep_track"] = True
    chunk["audio_blueprint"] = merged
    ctx.save(proj)
    ctx.stage_done(sid, {"sfx": len(merged.get("sfx", [])),
                         "music": bool(merged.get("music", {}).get("use"))})


def stage_chunk_audio_exec(ctx: RunContext, proj: dict, chunk_id: str) -> None:
    from ..mcp import select as mcp_select
    from .audio import extract_narration, sfx_placements
    chunk = _chunk(proj, chunk_id)
    sid = chunk_stage_id(chunk_id, "audio_exec")
    ctx.stage(sid, "running")
    opts = _opts(proj)
    words = proj["transcript"]["words"]
    plan = chunk.get("audio_blueprint") or {}
    # Computed here, not inherited from stage_chunk_timeline. Audio is now
    # acquired in the FIND phase alongside footage, which runs BEFORE the
    # timeline exists - depending on it raised KeyError: '_audio_bounds'.
    if "_audio_bounds" not in chunk:
        chunk["_audio_bounds"] = list(
            timeline_mod.chunk_audio_bounds(
                chunk, words,
                total_duration=(proj.get("transcript") or {}).get("duration")))
    audio_start, audio_end = chunk["_audio_bounds"]
    chunk["_audio_duration"] = round(audio_end - audio_start, 3)
    chunk["_chapter_mood"] = chunk.get("_chapter_mood") or \
        next((c["mood"] for c in proj["chapters"] if c["id"] == chunk["chapter_id"]), "")
    rdir = render_dir(proj["id"])
    os.makedirs(rdir, exist_ok=True)
    nar_path = os.path.join(rdir, f"{chunk['id']}-narration.wav")
    extract_narration(proj["inputs"]["audio_path"], audio_start,
                      chunk["_audio_duration"], nar_path)

    assets: dict[str, Any] = {"music": None, "ambience": None, "sfx": []}
    used = _used_clip_refs(proj)
    review_entries: list[dict] = []

    def _acquire(spec: dict, key: str) -> dict | None:
        """Download an audio asset that has ALREADY been accepted.

        `skip_review=True` only suppresses the post-download review; the
        pre-download acceptance gate inside acquire_audio still runs, so the
        file below was rated from metadata before a byte was fetched. Assets
        it accepted are answered from that decision in the VERIFY batch
        instead of being reviewed a second time."""
        try:
            got = mcp_select.acquire_audio(proj, spec, opts, used_sources=used,
                                           skip_review=True)
            review_entries.append({"key": key, "category": spec["category"],
                                   "spec": spec, "candidate": got["candidate"],
                                   "file": got["file"]})
            return {"file": got["file"],
                    "candidate_id": got["candidate"]["candidate_id"]}
        except Exception as exc:
            logger.warning("%s acquisition failed for %s: %s", key, chunk_id, exc)
            ctx.emit("footage_rejected", {"kind": key,
                                          "reason": f"unavailable: {str(exc)[:120]}"})
            return None

    # music — CANONICAL-mood cache: the LLM's poetic mood sentences
    # ("Deep, cinematic ambient with slow swells…") must not each trigger
    # a new search (which starves the real music scrapers via the healer's
    # politeness budgets, and the site tags never match the sentences).
    # All chunks share one track per SIMPLE mood → continuous bed.
    mplan = plan.get("music") or {}
    if mplan.get("use"):
        mood = mcp_select._simple_mood(mplan.get("mood") or "calm")
        proj.setdefault("_music_tracks", {})
        track = proj["_music_tracks"].get(mood)
        if track and os.path.exists(track.get("file", "")):
            assets["music"] = track
        else:
            got = _acquire({"category": "music", "mood": mood,
                            "keywords": [mood], "min_duration": 30,
                            "max_duration": 400, "style": proj["inputs"].get("style")},
                           "music")
            if got is None:
                # one fallback rung: a second simple mood (the ladder in
                # acquire_audio already retries within a mood)
                got = _acquire({"category": "music", "mood": "calm",
                                "keywords": ["calm"], "min_duration": 30,
                                "max_duration": 400,
                                "style": proj["inputs"].get("style")},
                               "music")
                mood = "calm"
            if got:
                assets["music"] = got
                proj["_music_tracks"][mood] = got
    # ambience — ONE project-level bed (generic by design; the same
    # ambience loops under every chapter, mixed at breathing volume)
    aplan = plan.get("ambience") or {}
    if aplan.get("use") and aplan.get("mood"):
        proj.setdefault("_ambience_track", None)
        cached = proj["_ambience_track"]
        if cached and os.path.exists(cached.get("file", "")):
            assets["ambience"] = cached
        else:
            got = _acquire({
                "category": "ambience", "mood": aplan["mood"],
                "keywords": ["ambience"], "min_duration": 10,
                "max_duration": 120, "style": proj["inputs"].get("style")},
                "ambience")
            if got:
                assets["ambience"] = got
                proj["_ambience_track"] = got
    # sfx — CANONICAL-kind cache: poetic kinds map to the real
    # vocabulary; one acquisition per canonical kind for the whole
    # project (no starvation, no repeated searches)
    proj.setdefault("_sfx_cache", {})
    for spec in sfx_placements(plan, chunk, words, audio_start):
        kind = spec["kind"]
        kind_key = mcp_select._sfx_fallback_queries({"kind": kind})[0]
        entry = proj["_sfx_cache"].get(kind_key)
        if entry and os.path.exists(entry.get("file", "")):
            assets["sfx"].append({**spec, "file": entry["file"]})
            continue
        got = _acquire({"category": "sfx", "kind": kind_key,
                        "keywords": [kind_key], "min_duration": 0.5,
                        "max_duration": 30,
                                    "style": proj["inputs"].get("style")},
                           f"sfx:{kind_key}")
        if got:
            proj["_sfx_cache"][kind_key] = got
            assets["sfx"].append({**spec, "file": got["file"]})

    # The batched review is DEFERRED to stage_verify_assets. This stage runs
    # in the ACQUIRE phase, where LLM calls are forbidden -- calling
    # review_audio_batch here raised LLMPhaseViolation and failed the project
    # as soon as an audio candidate was actually found. Footage already uses
    # this marker pattern; audio now matches it.
    chunk["_pending_audio_review"] = []
    ctx.save(proj)

    info = _build_chunk_mix(ctx, proj, chunk, words, plan, nar_path,
                            audio_start, assets, rdir)
    ctx.stage_done(sid, {"duration": info["duration"],
                         "sfx": len(assets["sfx"]),
                         "music": bool(assets["music"])})


def _build_chunk_mix(ctx: RunContext, proj: dict, chunk: dict,
                     words: list, plan: dict, nar_path: str,
                     audio_start: float, assets: dict, rdir: str) -> dict:
    """Assemble the chunk's audio mix.

    Called once from stage_chunk_audio_exec, and again from
    stage_verify_assets whenever a review replaced an asset -- the mix must
    reflect what actually survived review.
    """
    from .audio import build_chunk_audio
    chunk["_nar_gain_db"] = proj["inputs"].get("loudness_gain_db", 0.0)

    # final sweep: a file deleted by a sibling's rejection/replacement
    # must never reach ffmpeg as an input path
    pruned = _prune_missing_audio_assets(assets)
    if pruned:
        logger.warning("audio assets pruned before mix (missing files): %s",
                       ", ".join(pruned))

    chunk["_words"] = words  # transient: words needed by the audio executor
    mix_path = os.path.join(rdir, f"{chunk['id']}-audio.m4a")
    info = build_chunk_audio(chunk, plan, nar_path, audio_start, assets, mix_path)
    chunk["audio"] = {
        "path": mix_path, "duration": info["duration"],
        "blueprint": plan,
        "assets": {k: (v if isinstance(v, dict) else [dict(a) for a in v])
                   for k, v in assets.items() if v},
    }
    ctx.save(proj)
    return info


def stage_chunk_draft(ctx: RunContext, proj: dict, chunk_id: str) -> None:
    from .render import render_chunk_draft
    chunk = _chunk(proj, chunk_id)
    sid = chunk_stage_id(chunk_id, "draft")
    ctx.stage(sid, "running")
    # stage_drafts_parallel normally renders this already. Reuse it only if the
    # file is still on disk - a wiped work dir must fall back to a real render.
    existing = (chunk.get("draft") or {}).get("path")
    if existing and os.path.exists(existing) \
            and os.path.getsize(existing) > 0:
        ctx.stage_done(sid, {**chunk["draft"], "parallel": True})
        ctx.emit("stage_completed", {
            "stage": sid,
            "detail": f"chunk {chunk_id} draft reused from parallel stage"})
        return
    draft = render_chunk_draft(proj, chunk)
    chunk["draft"] = draft
    ctx.save(proj)
    ctx.emit("stage_completed", {"stage": sid,
                                 "detail": f"chunk {chunk_id} draft: {draft['duration']}s"})
    ctx.stage_done(sid, draft)


def stage_chunk_qc(ctx: RunContext, proj: dict, chunk_id: str) -> None:
    from . import qc as qcmod
    chunk = _chunk(proj, chunk_id)
    sid = chunk_stage_id(chunk_id, "qc")
    ctx.stage(sid, "running")
    inp = proj["inputs"]
    words = proj["transcript"]["words"]
    for round_i in range(MAX_CHUNK_REPAIRS):
        ctx.check_interrupt()
        issues = qcmod.check_chunk_draft(chunk, chunk["draft"]["path"],
                                         chunk["_audio_duration"],
                                         inp["width"], inp["height"], inp["fps"])
        issues += qcmod.check_chunk_references(proj, chunk, words)
        if app_config.load().get("quality", {}).get("strict_qc"):
            issues += qcmod.check_draft_anomalies(
                chunk["draft"]["path"], plan=chunk.get("audio_blueprint") or {})
        if not issues:
            break
        logger.warning("chunk %s QC issues (round %d): %s", chunk_id, round_i,
                       [i["detail"] for i in issues])
        proj = ctx.proj()
        chunk = _chunk(proj, chunk_id)
        qcmod.route_repair(proj, issues, ctx)
        ctx.save(proj)
    if issues:
        raise RuntimeError(f"chunk {chunk_id} failed QC after repairs: "
                           + "; ".join(i["detail"] for i in issues[:3]))
    # semantic LLM QC
    context = {
        "chunk_id": chunk["id"],
        "style": proj["inputs"].get("style"),
        "duration": chunk["_audio_duration"],
        "scenes": [{"id": s["id"], "intent": s["intent"],
                    "clip_title": (s.get("candidate") or {}).get("title"),
                    "clip_source": (s.get("candidate") or {}).get("source")}
                   for s in chunk["scenes"]],
    }
    # No budget gate: the semantic chunk review always runs.
    review = ctx.llm("chunk_review", context, required=False)
    if review is None:
        # non-blocking op failed (provider hiccup) — deterministic QC
        # already passed; the semantic review must never crash the chunk
        review = {"pass": True, "skipped": "reviewer unavailable"}
    chunk["qc"] = {"deterministic_ok": True, "review": review}
    chunk["status"] = "done"
    ctx.save(proj)
    ctx.stage_done(sid, {"rounds": round_i + 1, "review_pass": review.get("pass")})


# ================================================================ assembly stages
def _merge_review_worker_stats(proj: dict, worker: dict, base: dict) -> None:
    """Merge only stats produced by a parallel review worker."""
    for key in ("api_calls", "tokens_in", "tokens_out", "api_fallbacks",
                "llm_calls_saved"):
        delta = int(worker.get("stats", {}).get(key, 0)) - int(base.get(key, 0))
        if delta:
            proj["stats"][key] = int(proj["stats"].get(key, 0)) + delta
    base_saved = base.get("saved_details") or {}
    worker_saved = worker.get("stats", {}).get("saved_details") or {}
    dst = proj["stats"].setdefault("saved_details", {})
    for key, value in worker_saved.items():
        delta = int(value) - int(base_saved.get(key, 0))
        if delta:
            dst[key] = int(dst.get(key, 0)) + delta


def stage_verify_reviews_parallel(ctx: RunContext, proj: dict) -> None:
    """Compatibility stage: media semantic review is pre-download only.

    The old implementation scheduled post-download footage/audio reviews here.
    That path is intentionally gone; acquisition already made the acceptance
    decision before fetching bytes.
    """
    ctx.stage("verify_reviews_parallel", "running")
    pending=0
    for chunk in proj.get("chunks") or []:
        chunk["_pending_footage_review"] = False
        chunk["_pending_audio_review"] = []
    ctx.save(proj)
    ctx.stage_done("verify_reviews_parallel", {"pre_reviewed": 0,
                                                "post_download_review": False,
                                                "pending": pending})
    ctx.emit("stage_completed", {"stage":"verify_reviews_parallel",
                                  "detail":"post-download media review disabled; all acceptance is pre-download"})


def stage_verify_assets(ctx: RunContext, proj: dict) -> None:
    """VERIFY bookkeeping stage. No media acceptance/rejection occurs here.

    Assets have already passed the deterministic + style + optional LLM gate
    before download. This stage only clears legacy pending flags and confirms
    the manifest contains the acquired files.
    """
    sid="verify_assets"
    ctx.stage(sid,"running")
    checked=missing=0
    for chunk in proj.get("chunks") or []:
        chunk["_pending_footage_review"]=False
        chunk["_pending_audio_review"]=[]
        for sc in chunk.get("scenes") or []:
            cand=sc.get("candidate")
            if not cand:
                continue
            checked += 1
            path=cand.get("file")
            if path and os.path.exists(path):
                sc["_pending_review"]=False
            else:
                missing += 1
                sc["status"]="failed"
                sc["_pending_review"]=False
    _refresh_scene_progress(proj)
    ctx.save(proj)
    ctx.stage_done(sid,{"checked":checked,"missing":missing,"post_download_review":False})
    ctx.emit("stage_completed",{"stage":sid,
                                 "detail":f"verified {checked} acquired assets; no post-download accept/reject"})


def stage_dry_run_report(ctx: RunContext, proj: dict) -> None:
    """Dry run only: summarise plan -> find -> verify and stop.

    Nothing is encoded, so this is how the acquisition contract gets checked
    in minutes instead of the ~75 min a real render costs. The report is the
    video in text form: every planned slot, what was found for it, and what
    is still empty.
    """
    sid = "dry_run_report"
    ctx.stage(sid, "running")
    filled = empty = 0
    lines = []
    for chunk in proj.get("chunks") or []:
        lines.append("chunk %s" % chunk.get("id"))
        for sc in chunk.get("scenes") or []:
            cand = sc.get("candidate") or {}
            dur = sc.get("max_duration") or sc.get("min_duration") or 0
            if cand.get("candidate_id"):
                filled += 1
                lines.append("  FILLED %-14s %5.1fs  %sx%-5s %6.1fs  %-9s %s" % (
                    sc.get("id"), float(dur), cand.get("width") or 0,
                    cand.get("height") or 0, float(cand.get("duration") or 0),
                    (cand.get("source") or "?")[:9],
                    (cand.get("title") or "")[:34]))
            else:
                empty += 1
                lines.append("  EMPTY  %-14s %5.1fs  kw=%s" % (
                    sc.get("id"), float(dur),
                    ",".join((sc.get("keywords") or [])[:3])[:44]))
    st = proj.get("stats") or {}
    summary = {
        "mode": "dry_run",
        "scenes_planned": filled + empty,
        "scenes_filled": filled,
        "scenes_empty": empty,
        "api_calls": st.get("api_calls"),
        "downloads": st.get("downloads"),
        "rejected_assets": st.get("rejected_assets"),
        "downloads_mb": round((st.get("downloads_bytes") or 0) / 1048576.0, 1),
    }
    for line in lines:
        logger.info("dry-run | %s", line)
    logger.info("dry-run | SUMMARY %s", summary)
    proj.setdefault("qc", {})["dry_run"] = summary
    ctx.save(proj)
    ctx.stage_done(sid, summary)


def stage_merge(ctx: RunContext, proj: dict) -> None:
    from .render import merge_chunks
    ctx.stage("merge", "running")
    rdir = render_dir(proj["id"])
    os.makedirs(rdir, exist_ok=True)
    merged = os.path.join(rdir, "merged.mp4")
    info = merge_chunks(proj, merged)
    proj["merged"] = info
    ctx.save(proj)
    ctx.stage_done("merge", info)
    ctx.emit("stage_completed", {"stage": "merge",
                                 "detail": f"merged {len(proj['chunks'])} chunks → "
                                           f"{info['duration']}s"})


def _global_qc_context(proj: dict) -> dict:
    inp = proj["inputs"]
    return {
        "style": inp.get("style"),
        "title": (proj.get("blueprint") or {}).get("project_title"),
        "chapters": [{"title": c["title"], "start_s": c["start_s"], "end_s": c["end_s"],
                      "keywords": c["keywords"]} for c in proj["chapters"]],
        "chunks": [{"id": c["id"], "chapter": c["chapter_title"],
                    "duration": round(c["end_s"] - c["start_s"], 2),
                    "scenes": [{"intent": s["intent"],
                                "clip_title": (s.get("candidate") or {}).get("title"),
                                "clip_source": (s.get("candidate") or {}).get("source")}
                               for s in c["scenes"]]}
                   for c in proj["chunks"]],
    }


def stage_global_reviews_parallel(ctx: RunContext, proj: dict) -> None:
    """Run the four independent global semantic QCs concurrently in VERIFY."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from ..llm.manager import get_manager
    from ..llm import LLMOperationError

    checks = [
        ("qc_consistency", "global_consistency"),
        ("qc_narrative", "narrative_review"),
        ("qc_timeline", "timeline_review"),
        ("qc_audio", "audio_global_review"),
    ]
    ctx.stage("global_reviews_parallel", "running")
    context = _global_qc_context(proj)
    manager = get_manager()
    provider_ids = context_mod._project_provider_ids(proj)
    project_id = proj["id"]

    def _one(pair):
        _stage_id, op = pair
        try:
            value, meta = manager.run_operation(
                op, context, project_id=project_id, provider_ids=provider_ids)
            return op, value or {"pass": True, "issues": []}, meta
        except LLMOperationError as exc:
            logger.warning("parallel global review %s failed: %s", op, exc)
            return op, {"pass": True, "issues": [],
                        "skipped": "reviewer unavailable"}, None

    results = {}
    metas = []
    workers = min(_plan_parallelism(len(checks)), len(checks))
    with ThreadPoolExecutor(max_workers=workers,
                            thread_name_prefix="preglobal") as pool:
        futs = [pool.submit(_one, pair) for pair in checks]
        for fut in as_completed(futs):
            ctx.check_interrupt()
            op, review, meta = fut.result()
            results[op] = review
            if meta:
                metas.append(meta)
    proj = ctx.proj()
    proj["_global_qc_reviews"] = results
    for meta in metas:
        context_mod.apply_llm_stats(proj, meta)
    ctx.save(proj)
    ctx.stage_done("global_reviews_parallel",
                   {"pre_reviewed": len(results), "workers": workers})
    ctx.emit("stage_completed", {
        "stage": "global_reviews_parallel",
        "detail": f"{len(results)}/{len(checks)} global semantic reviews "
                  f"pre-run in parallel"})



def stage_qc_global(ctx: RunContext, proj: dict) -> None:
    from . import qc as qcmod
    from .render import merge_chunks
    _ = proj["transcript"]["words"]
    inp = proj["inputs"]
    checks = [
        ("qc_consistency", "global_consistency"),
        ("qc_narrative", "narrative_review"),
        ("qc_timeline", "timeline_review"),
        ("qc_audio", "audio_global_review"),
    ]
    global_notes = _global_qc_context(proj)
    # No budget gate: all four global semantic QCs always run.
    for stage_id, op in checks:
        ctx.stage(stage_id, "running")
        stored = proj.get("_global_qc_reviews", {}).pop(op, None)
        review = stored if stored is not None else (
            ctx.llm(op, global_notes, required=False) or {"pass": True, "issues": []})
        proj = ctx.proj()
        issues = review.get("issues") or []
        deterministic = qcmod.check_global(proj, proj.get("merged", {}).get("path"),
                                           proj["transcript"]["duration"],
                                           inp["width"], inp["height"], inp["fps"])
        issues = issues + [i for i in deterministic if i["severity"] == "high"]
        if issues and not review.get("pass"):
            logger.warning("%s found %d issues", op, len(issues))
            repairs = qcmod.route_repair(proj, issues, ctx)
            if repairs:
                from .render import drafts_are_stale
                if drafts_are_stale(proj, proj["merged"]["path"]):
                    info = merge_chunks(proj, proj["merged"]["path"])
                    proj["merged"] = info
                else:
                    logger.info("%s repaired without touching any chunk draft; "
                                "skipping re-merge", op)
            proj["qc"]["issues"] += issues
        proj["qc"][op] = {"pass": review.get("pass"), "issues": issues}
        ctx.save(proj)
        ctx.stage_done(stage_id, {"issues": len(issues), "pass": review.get("pass")})
    proj = ctx.proj()
    proj.pop("_global_qc_reviews", None)
    ctx.save(proj)
    ctx.stage_done("qc_global", {"checks": len(checks)})
    ctx.emit("stage_completed", {"stage": "qc_global",
                                 "detail": "global consistency / narrative / "
                                           "timeline / audio QC complete"})


def stage_final_qc(ctx: RunContext, proj: dict) -> None:
    from . import qc as qcmod
    from .render import drafts_are_stale, merge_chunks
    ctx.stage("qc_final", "running")
    inp = proj["inputs"]
    issues = qcmod.check_global(proj, proj["merged"]["path"],
                                proj["transcript"]["duration"],
                                inp["width"], inp["height"], inp["fps"])
    review = ctx.llm("final_qc", {
        "style": inp.get("style"),
        "duration": proj["transcript"]["duration"],
        "chunks_done": sum(1 for c in proj["chunks"] if c.get("status") == "done"),
        "total_chunks": len(proj["chunks"]),
        "notes": proj["qc"],
    }, required=False) or {"pass": True, "issues": []}
    sem = review.get("issues") or []
    if issues or sem:
        repairs = qcmod.route_repair(proj, issues + sem, ctx)
        if repairs:
            if drafts_are_stale(proj, proj["merged"]["path"]):
                info = merge_chunks(proj, proj["merged"]["path"])
                proj["merged"] = info
            else:
                logger.info("final_qc repaired without touching any chunk "
                            "draft; skipping re-merge")
    proj["qc"]["final"] = {"deterministic_issues": issues,
                           "semantic": review, "pass": review.get("pass") and not issues}
    # Final QC is the last stage that can legitimately request a source-media
    # repair. From here onward render consumes only the merged video. Release
    # all original clips/music/SFX AND render intermediates before the expensive
    # final render starts, so long-form projects do not carry duplicate media
    # through the last stage.
    released_render_files, released_render_bytes = storage.release_render_cache(proj)
    released_files, released_bytes = storage.release_project_media(proj)
    proj = ctx.proj()
    proj.setdefault("cleanup", {}).setdefault("media_released", 0)
    proj["cleanup"]["media_released"] += released_files
    proj["cleanup"]["media_bytes_freed"] = (
        proj["cleanup"].get("media_bytes_freed", 0) + released_bytes)
    ctx.save(proj)
    ctx.stage_done("qc_final", {"issues": len(issues) + len(sem),
                                 "render_cache_released": released_render_files,
                                 "render_cache_bytes_freed": released_render_bytes,
                                 "media_released": released_files,
                                 "media_bytes_freed": released_bytes})
    ctx.emit("stage_completed", {"stage": "qc_final",
                                 "detail": f"{len(issues) + len(sem)} issues → "
                                           f"targeted repairs applied"})


def stage_render(ctx: RunContext, proj: dict) -> None:
    from .render import final_render, verify_output
    ctx.stage("render", "running")
    inp = proj["inputs"]
    res_dir = project_dir(proj["id"]) / "result"
    res_dir.mkdir(parents=True, exist_ok=True)
    out = res_dir / "final.mp4"
    info = final_render(
        proj["merged"]["path"], str(out),
        inp["width"], inp["height"], inp["fps"],
        chapters=proj.get("chapters") or [],
    )
    checks = verify_output(str(out), {
        "width": inp["width"], "height": inp["height"], "fps": inp["fps"],
        "duration": info["duration"],
    })
    proj["result_file"] = str(out)
    proj["result_checks"] = checks
    proj["render"] = {
        "chapters_embedded": bool(info.get("chapters_embedded")),
    }
    ctx.save(proj)
    ctx.stage_done("render", {"path": str(out), "checks": checks})
    ctx.emit("render_completed", {"path": str(out),
                                  "duration": info["duration"],
                                  "resolution": checks["resolution"]})
    ctx.emit("stage_completed", {"stage": "render",
                                 "detail": f"{checks['resolution']} @ {checks['fps']}fps, "
                                           f"{info['duration']}s"})


def stage_export(ctx: RunContext, proj: dict) -> None:
    from ..paths import outputs_dir
    ctx.stage("export", "running")
    src = proj["result_file"]
    out_dir = outputs_dir() / proj["id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{slugify(proj['inputs'].get('audio_name', 'video'))}-final.mp4"
    shutil.copy2(src, dest)

    # Chapters are embedded during final_render; export is now a plain copy.
    proj["result_meta"] = {
        "chapters_embedded": bool((proj.get("render") or {}).get("chapters_embedded"))
    }

    # poster thumbnail (one representative frame)
    try:
        from .render import extract_poster
        poster = extract_poster(str(dest), str(out_dir / "poster.jpg"))
        if poster:
            proj["result_meta"]["poster"] = poster
    except Exception as exc:
        logger.warning("poster extraction skipped: %s", exc)

    size = os.path.getsize(dest)
    proj["result"] = {
        "video": str(dest),
        "poster": (proj.get("result_meta") or {}).get("poster"),
        "report": "",   # filled below after the stage checkpoints complete
        "duration": proj["result_checks"].get("duration"),
        "size_bytes": size,
        "checks": proj["result_checks"],
    }
    ctx.stage_done("export", {"video": str(dest), "size_bytes": size})

    # Keep recent shared acquisition caches warm across projects/restarts, but
    # trim expired/LRU entries so the phone never accumulates unbounded media.
    # This runs only after delivery, so the final output is already independent
    # of every cache entry.
    try:
        n, freed = storage.maintain_cache()
        ctx.emit("cache_maintained", {"files": n, "bytes": freed})
        logger.info("post-delivery cache maintenance: %d files, %.1f MB", n, freed / 1048576.0)
    except Exception as exc:            # noqa: BLE001 - never fail a delivered video
        logger.warning("post-delivery cache maintenance failed: %s", exc)
    report = _project_report(proj, dest)
    report_path = out_dir / "FINAL_REPORT.md"
    report_path.write_text(report, encoding="utf-8")
    proj["result"]["report"] = str(report_path)
    state.touch_result(proj, proj["result"])
    ctx.emit("export_completed", {"video": str(dest), "report": str(report_path),
                                  "size_bytes": size})


def stage_cleanup(ctx: RunContext, proj: dict) -> None:
    ctx.stage("cleanup", "running")
    files, size = storage.clean_project_temp(proj)
    ctx.save(proj)
    if not proj.get("cleanup", {}).get("done"):
        errors = ", ".join(proj.get("cleanup", {}).get("errors") or [])
        raise RuntimeError("temporary cleanup incomplete"
                           + (f": {errors}" if errors else ""))
    ctx.stage_done("cleanup", {"files": files, "bytes": size})
    ctx.emit("stage_completed", {"stage": "cleanup",
                                 "detail": f"deleted {files} temporary files "
                                           f"({size / 1e6:.1f} MB freed)"})


# ================================================================ helpers

def _swap_audio_asset(assets: dict, entry: dict, got: dict) -> None:
    """Replace the rejected asset in-place with the replacement."""
    if entry["category"] == "music":
        assets["music"] = {"file": got["file"],
                           "candidate_id": got["candidate"]["candidate_id"]}
    elif entry["category"] == "ambience":
        assets["ambience"] = {"file": got["file"],
                              "candidate_id": got["candidate"]["candidate_id"]}
    else:  # sfx
        kind = entry["spec"].get("kind", "")
        for sfx in assets["sfx"]:
            if sfx.get("kind") == kind:
                sfx["file"] = got["file"]


def _prune_missing_audio_assets(assets: dict) -> list[str]:
    """Drop every asset whose file vanished during the rejection/
    replacement dance (shared files can be deleted by a sibling entry's
    internal review). Narration is the primary signal — a missing
    optional layer must never become a dead ffmpeg input path.
    Returns the names of the pruned keys ([] = nothing pruned)."""
    import os
    pruned: list[str] = []
    for key in ("music", "ambience"):
        a = assets.get(key)
        if isinstance(a, dict) and a.get("file") and not os.path.exists(a["file"]):
            assets[key] = None
            pruned.append(key)
    if assets.get("sfx"):
        keep = [s for s in assets["sfx"]
                if not isinstance(s, dict) or not s.get("file")
                or os.path.exists(s.get("file", ""))]
        if len(keep) != len(assets["sfx"]):
            pruned.append(f"sfx:{len(assets['sfx']) - len(keep)}")
            assets["sfx"] = keep
    return pruned


def _entry_file_shared(entry: dict, entries: list[dict]) -> bool:
    """True when another pending audio entry references the same file."""
    f = entry.get("file")
    if not f:
        return False
    return any(e is not entry and e.get("file") == f for e in entries)


def _drop_audio_asset(assets: dict, entry: dict) -> None:
    """Remove an optional audio layer whose file was rejected+deleted and
    could not be replaced — narration is the primary signal; a missing
    optional layer must never produce a dead ffmpeg input path."""
    if entry["category"] == "music":
        assets["music"] = None
    elif entry["category"] == "ambience":
        assets["ambience"] = None
    else:  # sfx
        kind = entry["spec"].get("kind", "")
        assets["sfx"] = [s for s in assets["sfx"] if s.get("kind") != kind]


def _used_clip_refs(proj: dict) -> set[str]:
    used: set[str] = set()
    for c in proj.get("chunks", []):
        for sc in c.get("scenes", []):
            if (sc.get("candidate") or {}).get("candidate_id"):
                used.add(sc["candidate"]["candidate_id"])
    return used


def _fallback_clip(proj: dict, scene: dict, opts: dict) -> dict:
    """Last-resort: locally generate an abstract visual so the project survives."""
    from ..ids import digest
    # This path instantiated the synthetic scraper DIRECTLY, bypassing the
    # registry toggle - so a user who disabled stock_synthetic still got
    # synthetic clips labelled "fallback-synthetic". Honour the switch.
    from ..mcp import registry as _registry
    from ..mcp.scrapers.stock_synthetic import SyntheticStockScraper, THEMES
    try:
        allowed = _registry.is_enabled("stock_synthetic", proj)
    except Exception:
        allowed = False
    if not allowed:
        logger.warning("scene %s has no real footage and the synthetic "
                       "fallback is disabled; skipping the scene rather than "
                       "silently substituting synthetic media", scene.get("id"))
        return None
    scraper = SyntheticStockScraper()
    theme_name = scene.get("visual_subject") or (scene.get("keywords") or ["abstract"])[0]
    _ = THEMES.get(theme_name, THEMES["abstract"])
    cand = scraper.search(theme_name)[0]
    cand["candidate_id"] = digest(f"fallback:{scene['id']}")
    cand["title"] = f"Abstract {theme_name} (fallback)"
    cand["duration"] = max(8.0, scene.get("min_duration", 8))
    dest = downloads_dir(proj["id"]) / f"{cand['candidate_id']}.mp4"
    scraper.download(cand, str(dest), {
        "width": opts.get("width") or 1280, "height": opts.get("height") or 720,
        "fps": opts.get("fps", 30),
    })
    return {"candidate_id": cand["candidate_id"], "file": str(dest),
            "source": "fallback-synthetic", "title": cand["title"],
            "duration": cand["duration"],
            "width": opts.get("width"), "height": opts.get("height")}


def _project_report(proj: dict, video_path: str) -> str:
    lines = [
        f"# {proj['inputs'].get('audio_name', 'Project')} — Final Report",
        "",
        f"- **Project:** `{proj['id']}`",
        f"- **Created:** {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(proj['created_at']))}",
        f"- **Style:** {proj['inputs'].get('style')}",
        f"- **Aspect:** {proj['inputs'].get('aspect')} "
        f"({proj['inputs'].get('width')}x{proj['inputs'].get('height')} @ {proj['inputs'].get('fps')}fps)",
        f"- **Narration:** {proj['transcript']['duration']}s, "
        f"{proj['transcript']['word_count']} words "
        f"(engine: {proj['transcript']['engine']}, model: {proj['transcript']['model']})",
        f"- **Output:** `{video_path}` "
        f"({proj['result_checks'].get('resolution')}, {proj['result_checks'].get('duration')}s)",
        "",
        "## Structure",
        f"- Chapters: {len(proj['chapters'])}",
        f"- Chunks: {len(proj['chunks'])}",
        f"- Scenes: {sum(len(c['scenes']) for c in proj['chunks'])}",
        "",
        "## Chapters",
    ]
    for c in proj["chapters"]:
        lines.append(f"- {c['index']}. **{c['title']}** ({c['start_s']}s–{c['end_s']}s)")
    lines += ["", "## Statistics"]
    stats = proj["stats"]
    lines += [
        f"- LLM calls: {stats.get('api_calls')} (fallbacks: {stats.get('api_fallbacks')})",
        f"- Tokens: {stats.get('tokens_in')} in / {stats.get('tokens_out')} out",
        f"- Downloads: {stats.get('downloads')} "
        f"({stats.get('downloads_bytes', 0) / 1e6:.1f} MB total)",
        f"- Rejected assets: {stats.get('rejected_assets')}",
        f"- QC issues: {len(proj['qc'].get('issues', []))}, "
        f"repairs: {len(proj['qc'].get('repaired', []))}",
        "",
        "## Storage cleanup",
        f"- Temporary files deleted: {proj['cleanup'].get('temp_deleted', 0)} "
        f"({proj['cleanup'].get('temp_bytes_freed', 0) / 1e6:.1f} MB)",
        "",
        "## Pipeline stages",
    ]
    for sid, rec in proj["stages"].items():
        dur = ""
        if rec.get("started") and rec.get("finished"):
            dur = f" ({(rec['finished'] - rec['started']):.1f}s)"
        lines.append(f"- {sid}: **{rec.get('status')}**{dur}")
    return "\n".join(lines) + "\n"
