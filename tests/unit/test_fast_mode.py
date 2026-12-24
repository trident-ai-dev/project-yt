"""Fast-mode (lever 1) + parallel-download (lever 3) regression tests.

The current pipeline keeps every configured semantic checkpoint active;
call savings come from deterministic pre-download gating, cache hits,
batched review, and confidence-based auto-approval.

Footage scenes download in PARALLEL (limits.download_workers, default 6)
with a thread-safe used-sources set — reservation before download means no
duplicate clips within a wave.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app import config as app_config  # noqa: E402
from app import state  # noqa: E402
from app.pipeline import context as context_mod  # noqa: E402
from app.pipeline import stages
from app.mcp import select as sel  # noqa: E402
from app.pipeline.context import RunContext  # noqa: E402


class TestFastMode:
    def test_there_is_no_llm_budget_any_more(self, home):
        """The budget selector is gone: the key is unlimited, so every
        semantic checkpoint runs on every project."""
        cfg = app_config.load()
        assert "llm_budget" not in cfg["quality"], \
            "quality.llm_budget must not come back — every checkpoint runs now"

    def test_the_pre_download_gate_is_on_by_default(self, home):
        """What DOES save cost now is deterministic: rate before download."""
        pr = app_config.load()["quality"]["prerate"]
        assert pr["enabled"] is True
        assert pr["remote_probe"] is True
        assert pr["candidates_per_call"] >= 1
        assert pr["shortlist"] >= 1

    def test_default_gate_score_is_85(self, home):
        assert app_config.load()["quality"]["review_gate_score"] == 85.0

    def test_download_workers_default(self, home):
        workers = app_config.load()["limits"]["download_workers"]
        # 3 left the link idle whenever a chunk's candidates spanned several
        # sites. The default is capped well above the per-host limit but well
        # below 12: on a 7.8 GB handset with ~117 MB free, twelve concurrent
        # yt-dlp processes were the largest single RAM spike in a run. 6 keeps
        # the link busy (downloads are latency-bound) at half the peak.
        assert workers == 6
        assert workers > sel.PER_HOST_CONCURRENCY, (
            "a global worker count at or below the per-host cap gains nothing")
        assert 2 <= sel.PER_HOST_CONCURRENCY <= 5

    def test_every_checkpoint_runs_no_matter_the_project(self, home):
        """No budget, no skipping.  A stale `llm_budget` left in an old
        project's inputs must not be able to switch a checkpoint off."""
        for inputs in ({"style": "cinematic"},
                       {"style": "cinematic", "llm_budget": "fast"},
                       {"style": "cinematic", "llm_budget": "minimal"},
                       {"style": "cinematic", "llm_budget": "nonsense"}):
            pid = f"yt-gate-{abs(hash(str(inputs))) % 10**8:x}"
            state.new_project(pid, inputs)
            ctx = RunContext(pid)
            for op in ("sync_review", "chunk_review", "timeline_planning",
                       "audio_planning", "global_consistency",
                       "narrative_review", "timeline_review",
                       "audio_global_review", "global_blueprint",
                       "chunk_planning", "final_qc", "footage_review_batch",
                       "audio_review_batch"):
                assert context_mod.llm_gate(ctx, op) is True, \
                    f"{op} must run for inputs {inputs}"
            proj2 = state.load(pid)
            assert proj2["stats"]["llm_calls_saved"] == 0, \
                "the gate no longer saves calls by skipping checkpoints"

    def test_no_budget_function_is_exposed(self, home):
        assert not hasattr(context_mod, "llm_budget"), \
            "context.llm_budget was removed with the budget selector"


class _FakeCtx(RunContext):
    def __init__(self, project_id: str):
        super().__init__(project_id)
        self.emitted: list = []
        self.llm_calls: list = []

    def llm(self, op_id, context, extra_instructions=None, required=True):
        self.llm_calls.append(op_id)
        return {"pass": True, "issues": []}

    def stage(self, *a, **kw):
        pass

    def stage_done(self, *a, **kw):
        pass

    def emit(self, type_, data=None):
        self.emitted.append((type_, data or {}))

    def save(self, proj):
        return state.save(proj)

    def proj(self):
        return state.load(self.project_id)

    def check_interrupt(self):
        pass


def _mk_proj_with_scenes(n: int) -> dict:
    pid = f"yt-par-{time.time_ns():x}"
    proj = state.new_project(pid, {
        "audio_path": "/x", "audio_name": "t", "duration": 60.0,
        "style": "cinematic", "aspect": "16:9", "aspect_num": 16 / 9,
        "width": 640, "height": 360, "resolution": "640x360", "fps": 24,
        "custom": False, "scrapers": None, "llm_providers": None,
    })
    scenes = [{
        "id": f"ck01-00-s{i:03d}", "chunk_id": "ck01-00", "index": i,
        "intent": f"intent {i}", "visual_subject": "subject",
        "keywords": ["k1", "k2"], "style": "cinematic",
        "min_duration": 3, "max_duration": 12,
        "word_start": i * 10, "word_end": i * 10 + 9,
        "transition_in": "cut", "notes": "",
    } for i in range(n)]
    proj["chunks"] = [{
        "id": "ck01-00", "chapter_id": "ch001", "chapter_index": 1,
        "index": 0, "chapter_title": "One", "word_start": 0,
        "word_end": n * 10 - 1, "start_s": 0.0, "end_s": 60.0,
        "scenes": scenes, "timeline": {}, "status": "running",
    }]
    state.save(proj)
    return pid


class TestParallelFootage:
    def test_scenes_acquire_in_parallel(self, home, monkeypatch):
        """N scenes with a slow acquisition each: the parallel path must
        finish in ~one acquisition's time, not N times it."""
        from app.mcp import select as mcp_select
        pid = _mk_proj_with_scenes(4)
        proj = state.load(pid)

        sleep_s = {"s": 0.45}

        def fake_acquire(proj_, sc, opts, used_sources=None, **kw):
            time.sleep(sleep_s["s"])
            cand = {"candidate_id": f"c_{sc['id']}", "source": "coverr.co",
                    "title": "t", "duration": 10.0, "width": 1280,
                    "height": 720, "direct_url": f"http://x/{sc['id']}.mp4"}
            info = {"path": f"/tmp/{sc['id']}.mp4", "size_bytes": 100}
            stats = {"searched": 1, "candidates": 1, "downloads": 1}
            return cand, info, stats

        monkeypatch.setattr(mcp_select, "acquire_footage_candidate",
                            fake_acquire)
        monkeypatch.setattr(mcp_select, "review_footage_batch",
                            lambda proj_, entries: {str(s["id"]): {"approved": True}
                                                    for s, _c, _f in entries})

        ctx = _FakeCtx(pid)
        t0 = time.time()
        stages.stage_chunk_footage(ctx, proj, "ck01-00")
        elapsed = time.time() - t0

        proj2 = state.load(pid)
        acquired = [sc for sc in proj2["chunks"][0]["scenes"]
                    if sc.get("candidate")]
        assert len(acquired) == 4, "all scenes must be acquired"
        # 4 × 0.45s sequential would be ~1.8s; parallel ~0.45-0.9s
        assert elapsed < 1.6, f"acquisition was serial ({elapsed:.2f}s)"
        assert proj2["stats"]["scenes_done"] == 4

    def test_failed_scene_falls_back_in_main_thread(self, home, monkeypatch):
        from app.mcp import select as mcp_select
        pid = _mk_proj_with_scenes(3)
        proj = state.load(pid)

        def fake_acquire(proj_, sc, opts, used_sources=None, **kw):
            if sc["id"].endswith("s001"):
                raise RuntimeError("no usable stock candidates")
            cand = {"candidate_id": f"c_{sc['id']}", "source": "coverr.co",
                    "title": "t", "duration": 10.0, "width": 1280,
                    "height": 720, "direct_url": f"http://x/{sc['id']}.mp4"}
            return cand, {"path": f"/tmp/{sc['id']}.mp4",
                          "size_bytes": 100}, {"downloads": 1}

        monkeypatch.setattr(mcp_select, "acquire_footage_candidate",
                            fake_acquire)
        monkeypatch.setattr(mcp_select, "review_footage_batch",
                            lambda proj_, entries: {str(s["id"]): {"approved": True}
                                                    for s, _c, _f in entries})

        # fallback path must not crash: _apply_fallback runs in main thread
        ctx = _FakeCtx(pid)
        stages.stage_chunk_footage(ctx, proj, "ck01-00")
        proj2 = state.load(pid)
        statuses = {sc["id"]: sc.get("status") for sc in proj2["chunks"][0]["scenes"]}
        # The contract this test guards is "must not crash". The resulting
        # status depends on whether the synthetic fallback is allowed:
        # enabled -> "fallback", disabled -> "failed" (the user's explicit
        # "synthetic off" must not be silently overridden).
        assert statuses["ck01-00-s001"] in ("fallback", "failed"), statuses
        assert all(v in ("acquired", "fallback", "failed")
                   for v in statuses.values()), statuses
        assert proj2["stats"]["scenes_done"] == 3

    def test_reservation_released_on_failed_download(self, monkeypatch, home):
        from app.mcp import select as mcp_select
        used = mcp_select.SyncSourceSet()

        cands = [{"candidate_id": "clipA", "source": "s", "title": "a",
                  "keywords": ["x"], "tags": [], "duration": 10.0,
                  "width": 1280, "height": 720, "page_url": "",
                  "direct_url": "http://x/a.mp4", "author": "",
                  "license": "", "type": "video", "format": "mp4",
                  "extra": {}},
                 {"candidate_id": "clipB", "source": "s", "title": "b",
                  "keywords": ["x"], "tags": [], "duration": 10.0,
                  "width": 1280, "height": 720, "page_url": "",
                  "direct_url": "http://x/b.mp4", "author": "",
                  "license": "", "type": "video", "format": "mp4",
                  "extra": {}}]

        def fake_search(cat, queries, opts, pid):
            return {"candidates": [dict(c) for c in cands],
                    "searched": ["s1"], "failed": [], "skipped": []}

        calls = {"n": 0}

        def fake_download(proj, c, opts, requirements=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("network flake")
            return {"path": "/tmp/ok.mp4", "size_bytes": 10}

        monkeypatch.setattr(mcp_select, "parallel_search", fake_search)
        monkeypatch.setattr(mcp_select, "_download_candidate", fake_download)
        scene = {"id": "s0", "min_duration": 3, "max_duration": 20,
                 "keywords": ["x"], "visual_subject": "x", "style": "c"}
        proj = {"id": "p1",
                "stats": {"downloads": 0, "downloads_bytes": 0}}
        got, info, stats = mcp_select.acquire_footage_candidate(
            proj, scene, {"min_width": 640, "min_height": 360},
            used_sources=used)
        assert got["candidate_id"] == "clipB"
        # clipA's reservation was released after the failed download
        assert "http://x/a.mp4" not in used
        assert "http://x/b.mp4" in used

    def test_sync_source_set_thread_safety(self):
        from app.mcp import select as mcp_select
        used = mcp_select.SyncSourceSet()
        errors: list = []

        def worker(base):
            try:
                for i in range(200):
                    used.add(f"{base}-{i}")
                    _ = f"{base}-{i}" in used
                    used.discard(f"{base}-{i}")
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(t,))
                   for t in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        assert len(used) == 0
