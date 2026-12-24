"""Full pipeline integration: interrupted run → resume → completed video
(scripted test provider + synthetic scrapers + REAL ffmpeg renders)."""
from __future__ import annotations

import os
import time

import pytest

from app import state
from app.pipeline import orchestrator
from app.pipeline import stages as pipeline_stages
from tests.conftest import make_narration_wav, make_transcript, seeded_project

pytestmark = pytest.mark.slow


def wait_for_status(pid: str, statuses: tuple, timeout: float = 90) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        proj = state.load(pid)
        if proj and proj["status"] in statuses:
            # Terminal state is written slightly before the runner's finally
            # removes ACTIVE/_THREADS. Wait for that in-memory reservation to
            # clear too, otherwise an immediate resume can race and return False.
            if not orchestrator.is_running(pid):
                return proj
        time.sleep(0.001)
    raise TimeoutError(f"project {pid} never reached {statuses}; "
                       f"last: {state.load(pid) and state.load(pid)['status']}")


class TestPipelineEndToEnd:
    def test_fresh_project_full_flow(self, home, offline_llm, fast_pipeline, monkeypatch):
        """The TRUE user flow: a brand-new project with NO pre-seeded stages.
        Chunking creates chunks mid-run and the orchestrator must pick them up.
        (Transcription is monkeypatched to inject a fixture transcript; every
        other stage runs for real: LLM checkpoints, footage, timeline, audio,
        renders, QC, merge, export, cleanup.)"""
        from app.ids import new_project_id
        from app.pipeline import plans, stages as pipeline_stages
        tr = make_transcript(80, wps=2.0)
        wav = make_narration_wav(str(home / "fresh.wav"), tr["duration"] + 1)
        width, height = 640, 360
        proj = state.new_project(new_project_id(), {
            "audio_path": wav, "audio_name": "fresh-flow.wav",
            "duration": tr["duration"], "style": "cinematic", "aspect": "16:9",
            "aspect_num": round(width / height, 4), "width": width,
            "height": height, "resolution": f"{width}x{height}", "fps": 24,
            "custom": False,
        })

        def fake_transcribe(ctx, proj_):
            proj_["transcript"] = tr
            proj_["transcript"]["summary"] = plans.transcript_summary(tr)
            proj_["transcript"]["normalized"] = True
            ctx.save(proj_)
            ctx.stage_done("transcribe", {"words": tr["word_count"]})
            ctx.emit("stage_completed", {"stage": "transcribe",
                                         "detail": "fixture transcript"})

        monkeypatch.setattr(pipeline_stages, "stage_transcribe", fake_transcribe)
        assert orchestrator.start(proj["id"])
        proj2 = wait_for_status(proj["id"], ("done", "failed"), timeout=90)
        assert proj2["status"] == "done", proj2.get("status_detail")
        assert len(proj2["chunks"]) >= 1
        assert all(c["status"] == "done" for c in proj2["chunks"])
        assert os.path.exists(proj2["result"]["video"])
        assert proj2["result"]["checks"]["decode_ok"]
        # ---- API efficiency: batched reviews, no per-scene approval calls ----
        from app.paths import logs_dir
        import json as _json
        usage = logs_dir() / "api_usage.jsonl"
        ops = []
        for line in usage.read_text(encoding="utf-8").splitlines():
            try:
                rec = _json.loads(line)
            except _json.JSONDecodeError:
                continue
            if rec.get("project") == proj2["id"]:
                ops.append((rec.get("op"), rec.get("phase")))
        n_chunks = len(proj2["chunks"])
        n_scenes = sum(len(c.get("scenes") or []) for c in proj2["chunks"])

        def count(op: str, phase: str | None = None) -> int:
            return sum(1 for o, ph in ops
                       if o == op and (phase is None or ph == phase))

        # The VERIFY-phase reviewer must stay batched: one call per chunk,
        # not one per scene. `footage_review_batch` is also the op the
        # pre-download gate uses, but that one legitimately runs per scene --
        # it is what stops a rejected clip being downloaded -- so the two are
        # counted separately by phase rather than lumped together.
        batch_calls = count("footage_review_batch", "verify")
        per_scene_calls = count("footage_review")
        audio_batch = count("audio_review_batch", "verify")
        gate_footage = count("footage_review_batch", "prerate")
        gate_audio = count("audio_review_batch", "prerate")
        assert batch_calls <= n_chunks + 1, \
            f"footage batch review used {batch_calls} calls for {n_chunks} chunks"
        assert per_scene_calls == 0, \
            f"per-scene footage review must be 0 when all approvals pass (got {per_scene_calls})"
        assert audio_batch <= n_chunks + 1
        # the gate is bounded by the number of scenes it screened, and it
        # must never exceed one call per scene
        assert gate_footage <= max(1, n_scenes), \
            f"pre-download footage gate used {gate_footage} calls for {n_scenes} scenes"
        assert gate_audio <= max(1, n_scenes * 3), \
            f"pre-download audio gate used {gate_audio} calls"

    def test_every_semantic_checkpoint_runs(self, home, offline_llm, fast_pipeline, monkeypatch):
        """No LLM budget any more: a full run must exercise EVERY semantic
        checkpoint, including the ones the old `minimal`/`fast` budgets used
        to skip. A stale `llm_budget` key in the project inputs must not be
        able to switch one off."""
        from app.ids import new_project_id
        from app.pipeline import plans, stages as pipeline_stages
        tr = make_transcript(80, wps=2.0)
        wav = make_narration_wav(str(home / "min.wav"), tr["duration"] + 1)
        width, height = 640, 360
        proj = state.new_project(new_project_id(), {
            "audio_path": wav, "audio_name": "all-checkpoints.wav",
            "duration": tr["duration"], "style": "cinematic", "aspect": "16:9",
            "aspect_num": round(width / height, 4), "width": width,
            "height": height, "resolution": f"{width}x{height}", "fps": 24,
            "custom": False, "llm_budget": "minimal",   # must be ignored
        })

        def fake_transcribe(ctx, proj_):
            proj_["transcript"] = tr
            proj_["transcript"]["summary"] = plans.transcript_summary(tr)
            proj_["transcript"]["normalized"] = True
            ctx.save(proj_)
            ctx.stage_done("transcribe", {"words": tr["word_count"]})

        monkeypatch.setattr(pipeline_stages, "stage_transcribe", fake_transcribe)
        assert orchestrator.start(proj["id"])
        proj2 = wait_for_status(proj["id"], ("done", "failed"), timeout=90)
        assert proj2["status"] == "done", proj2.get("status_detail")
        assert os.path.exists(proj2["result"]["video"])
        # nothing was skipped by a budget: the counter stays at whatever the
        # deterministic gates saved, never at a budget skip
        saved_details = proj2["stats"].get("saved_details") or {}
        for key in saved_details:
            assert not key.startswith("budget_"), \
                f"a budget skip was recorded: {key}"
        from app.paths import logs_dir
        ops = []
        for line in (logs_dir() / "api_usage.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                rec = __import__("json").loads(line)
            except Exception:
                continue
            if rec.get("project") == proj2["id"]:
                ops.append(rec.get("op"))
        for op in ("global_blueprint", "timeline_planning", "sync_review",
                   "chunk_review", "global_consistency", "final_qc"):
            assert op in ops, f"{op} must run — there is no budget to skip it"

    def test_interrupt_then_resume_to_final_video(self, home, offline_llm, fast_pipeline):
        """Real end-to-end: everything from chunk planning to final render,
        with a mid-pipeline crash and a resume that does not redo work."""
        proj = seeded_project(home, word_count=60, wps=2.0)
        pid = proj["id"]

        # crash once during the first chunk's footage stage
        original = pipeline_stages.stage_chunk_footage
        state_box = {"crashed": False}

        def crashing(ctx, proj_, chunk_id):
            if not state_box["crashed"]:
                state_box["crashed"] = True
                raise RuntimeError("simulated crash (session ended)")
            return original(ctx, proj_, chunk_id)

        pipeline_stages.stage_chunk_footage = crashing
        try:
            assert orchestrator.start(pid)
            proj1 = wait_for_status(pid, ("failed", "done", "cancelled"))
            assert proj1["status"] == "failed"
            assert any(s["status"] == "failed" for s in proj1["stages"].values())
        finally:
            pipeline_stages.stage_chunk_footage = original

        # resume — must continue from the failed stage, not from scratch
        assert orchestrator.start(pid, resume=True)
        proj2 = wait_for_status(pid, ("done", "failed"), timeout=90)
        assert proj2["status"] == "done", proj2.get("status_detail")
        result = proj2.get("result") or {}
        assert os.path.exists(result.get("video", ""))
        assert result.get("checks", {}).get("decode_ok")
        # temp media cleaned after delivery
        from app.paths import work_dir
        wd = work_dir(pid)
        assert not (wd / "downloads").exists() or not os.listdir(wd / "downloads")
        assert not (wd / "render").exists() or not os.listdir(wd / "render")
        # project state preserved
        assert proj2["chapters"] and proj2["chunks"]
        assert proj2["stages"]["cleanup"]["status"] == "done"

    def test_full_run_without_interruption(self, home, offline_llm, fast_pipeline):
        proj = seeded_project(home, word_count=50, wps=2.0)
        pid = proj["id"]
        assert orchestrator.start(pid)
        proj2 = wait_for_status(pid, ("done", "failed"), timeout=90)
        assert proj2["status"] == "done", proj2.get("status_detail")
        # every chunk has scenes + timeline + audio + draft and passed QC
        for chunk in proj2["chunks"]:
            assert chunk["status"] == "done"
            assert chunk["scenes"] and chunk["timeline"]["events"]
            assert chunk["audio"]["path"]
        assert proj2["result"]["size_bytes"] > 1000
        # report exists
        assert os.path.exists(proj2["result"]["report"])
