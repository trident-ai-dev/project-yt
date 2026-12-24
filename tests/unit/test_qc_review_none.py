"""Chunk-QC reviewer-unavailable regression (found by the 4-min E2E).

`ctx.llm(..., required=False)` returns None when the provider fails
non-blocking — the chunk QC stage then crashed with
'NoneType' object has no attribute 'get' and KILLED the whole project.
Deterministic QC had already passed; the semantic review must degrade
to "reviewer unavailable", never crash.
"""
from __future__ import annotations

import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app import state  # noqa: E402
from app.pipeline import stages  # noqa: E402
from app.pipeline import context as context_mod  # noqa: E402
from app.pipeline.context import RunContext  # noqa: E402


class _FakeCtx(RunContext):
    def __init__(self, project_id: str):
        super().__init__(project_id)
        self.llm_calls: list = []

    def llm(self, op_id, context, extra_instructions=None, required=True):
        self.llm_calls.append((op_id, required))
        if op_id == "chunk_review":
            return None               # provider failed, non-blocking
        raise AssertionError(f"unexpected op {op_id}")

    def stage(self, *a, **kw):
        pass

    def stage_done(self, *a, **kw):
        pass

    def emit(self, *a, **kw):
        pass

    def check_interrupt(self):
        pass

    def save(self, proj):
        return state.save(proj)

    def proj(self):
        return state.load(self.project_id)


class TestChunkQcReviewerNone:
    def test_none_review_degrades_instead_of_crashing(self, home, monkeypatch):
        from app.pipeline import qc as qcmod
        monkeypatch.setattr(qcmod, "check_chunk_draft",
                            lambda *a, **k: [])
        monkeypatch.setattr(qcmod, "check_chunk_references",
                            lambda *a, **k: [])
        monkeypatch.setattr(context_mod, "llm_gate", lambda ctx, op: True)

        proj = state.new_project("yt-test-qc", {
            "audio_path": "/x", "audio_name": "t", "duration": 10.0,
            "style": "cinematic", "aspect": "16:9", "aspect_num": 16 / 9,
            "width": 640, "height": 360, "resolution": "640x360", "fps": 24,
            "custom": False, "scrapers": None, "llm_providers": None,
            "llm_budget": "balanced",
        })
        proj["transcript"] = {"words": [{"i": i, "word": f"w{i}",
                                         "start": i * 0.5, "end": i * 0.5 + 0.4}
                                        for i in range(20)],
                              "duration": 10.0}
        proj["chunks"] = [{
            "id": "ck01-00", "chapter_id": "ch001", "chapter_index": 1,
            "index": 0, "chapter_title": "One",
            "word_start": 0, "word_end": 19, "start_s": 0.0, "end_s": 10.0,
            "scenes": [], "timeline": {"events": []},
            "draft": {"path": "/nonexistent-draft.mp4"},
            "_audio_duration": 10.0, "audio": {"path": "/nonexistent-a.m4a"},
            "status": "running",
        }]
        state.save(proj)

        ctx = _FakeCtx("yt-test-qc")
        stages.stage_chunk_qc(ctx, proj, "ck01-00")

        proj2 = state.load("yt-test-qc")
        review = proj2["chunks"][0]["qc"]["review"]
        assert review["pass"] is True
        assert review["skipped"] == "reviewer unavailable"
        assert proj2["chunks"][0]["status"] == "done"
        assert ("chunk_review", False) in ctx.llm_calls

    def test_a_stale_budget_in_the_project_cannot_skip_the_review(self, home,
                                                                   monkeypatch):
        """The LLM budget selector was removed. A project created before the
        change still carries `llm_budget` in its inputs; it must have no
        effect — the semantic chunk review is always requested."""
        from app.pipeline import qc as qcmod
        monkeypatch.setattr(qcmod, "check_chunk_draft",
                            lambda *a, **k: [])
        monkeypatch.setattr(qcmod, "check_chunk_references",
                            lambda *a, **k: [])

        proj = state.new_project("yt-test-qc2", {
            "audio_path": "/x", "audio_name": "t", "duration": 10.0,
            "style": "cinematic", "aspect": "16:9", "aspect_num": 16 / 9,
            "width": 640, "height": 360, "resolution": "640x360", "fps": 24,
            "custom": False, "scrapers": None, "llm_providers": None,
            "llm_budget": "minimal",       # stale key: must be ignored
        })
        proj["transcript"] = {"words": [], "duration": 10.0}
        proj["chunks"] = [{
            "id": "ck01-00", "chapter_id": "ch001", "chapter_index": 1,
            "index": 0, "chapter_title": "One",
            "word_start": 0, "word_end": 0, "start_s": 0.0, "end_s": 10.0,
            "scenes": [], "timeline": {"events": []},
            "draft": {"path": "/nonexistent-draft.mp4"},
            "_audio_duration": 10.0, "audio": {"path": "/nonexistent-a.m4a"},
            "status": "running",
        }]
        state.save(proj)

        ctx = _FakeCtx("yt-test-qc2")
        stages.stage_chunk_qc(ctx, proj, "ck01-00")
        assert ("chunk_review", False) in ctx.llm_calls, \
            "the chunk review must be requested regardless of any budget key"
        proj2 = state.load("yt-test-qc2")
        review = proj2["chunks"][0]["qc"]["review"]
        assert review.get("skipped") != "budget"
        assert review["pass"] is True

    def test_the_gate_helper_no_longer_skips_anything(self, home):
        state.new_project("yt-test-qc3", {"style": "cinematic"})
        ctx = RunContext("yt-test-qc3")
        for op in ("chunk_review", "sync_review", "timeline_planning",
                   "audio_planning", "global_consistency"):
            assert context_mod.llm_gate(ctx, op) is True
        assert state.load("yt-test-qc3")["stats"]["llm_calls_saved"] == 0
