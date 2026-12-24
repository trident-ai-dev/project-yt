"""Final-upgrade regression tests: healer progress events + top-up,
parallel chunk pre-planning, ranking maths, scraper caps."""
from __future__ import annotations

import sys
import time
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app import state  # noqa: E402
from app.pipeline import stages  # noqa: E402


def _words(n, wps=2.5):
    return [{"i": i, "word": f"w{i}", "start": i / wps,
             "end": i / wps + 1 / wps} for i in range(n)]


def _mk_proj(pid, n_chunks=2):
    proj = state.new_project(pid, {
        "audio_path": "/x", "audio_name": "t", "duration": 60.0,
        "style": "cinematic", "aspect": "16:9", "aspect_num": 16 / 9,
        "width": 640, "height": 360, "resolution": "640x360", "fps": 24,
        "custom": False, "scrapers": None, "llm_providers": None,
        "llm_budget": "fast",
    })
    words = _words(n_chunks * 40)
    proj["transcript"] = {"words": words, "duration": 60.0}
    proj["chapters"] = [{"id": f"ch{i+1:03d}", "index": i + 1,
                         "title": f"C{i}", "start_s": i * 30,
                         "end_s": i * 30 + 30, "mood": "calm",
                         "keywords": ["k"], "word_start": i * 40,
                         "word_end": i * 40 + 39}
                        for i in range(n_chunks)]
    proj["chunks"] = [{
        "id": f"ck{i+1:02d}-00", "chapter_id": f"ch{i+1:03d}",
        "chapter_index": i + 1, "index": i, "chapter_title": f"C{i}",
        "word_start": i * 40, "word_end": i * 40 + 39,
        "start_s": i * 30.0, "end_s": i * 30.0 + 30.0,
        "scenes": [], "timeline": {}, "status": "running",
    } for i in range(n_chunks)]
    state.save(proj)
    return proj


class _Ctx:
    def __init__(self, pid):
        self.project_id = pid
        self.saved = []
        self.emitted = []
        self.llm_calls = []

    def proj(self):
        return state.load(self.project_id)

    def save(self, proj):
        self.saved.append(1)
        return state.save(proj)

    def emit(self, type_, data=None):
        self.emitted.append((type_, data or {}))

    def stage(self, *a, **kw):
        pass

    def stage_done(self, *a, **kw):
        pass

    def check_interrupt(self):
        pass

    def llm(self, op_id, context, **kw):
        self.llm_calls.append(op_id)
        return {"theme": "t", "scenes": [
            {"index": i, "intent": f"i{i}", "keywords": ["k1", "k2"],
             "min_duration": 3, "max_duration": 12,
             "word_start": i * 10, "word_end": i * 10 + 9}
            for i in range(4)]}


class TestParallelPrePlan:
    def test_pre_plan_runs_and_chunk_plan_reuses(self, home, monkeypatch):
        pid = "yt-pp1"
        proj = _mk_proj(pid, n_chunks=2)
        from app.llm import manager as llm_manager
        sleeps = {"n": 0}
        calls = []

        def fake_run_operation(op_id, context, **kw):
            calls.append(op_id)
            sleeps["n"] += 0.3
            return {"theme": "pre", "scenes": [
                {"index": i, "intent": f"p{i}", "keywords": ["a", "b"],
                 "min_duration": 3, "max_duration": 10,
                 "word_start": i * 8, "word_end": i * 8 + 7}
                for i in range(5)]}, {"cached": False, "tokens_in": 10,
                                       "tokens_out": 20, "fallbacks": 0}

        monkeypatch.setattr(llm_manager.get_manager(),
                            "run_operation", fake_run_operation)
        ctx = _Ctx(pid)
        t0 = time.time()
        stages.stage_plans_parallel(ctx, proj)
        elapsed = time.time() - t0
        assert len(calls) == 2
        # parallel: 2×0.3s serial would be ~0.6s; concurrent < 0.55s
        assert elapsed < 0.55, f"pre-planning was serial ({elapsed:.2f}s)"
        proj2 = state.load(pid)
        assert proj2["chunks"][0].get("_plan")
        assert proj2["chunks"][1].get("_plan")
        # stats folded once per call in the main thread
        assert proj2["stats"]["api_calls"] == 2
        assert proj2["stats"]["tokens_in"] == 20

    def test_chunk_plan_uses_pre_plan_without_extra_call(self, home,
                                                        monkeypatch):
        pid = "yt-pp2"
        proj = _mk_proj(pid, n_chunks=1)
        proj["chunks"][0]["_plan"] = {
            "theme": "pre", "scenes": [
                {"index": i, "intent": f"p{i}", "keywords": ["a", "b"],
                 "min_duration": 3, "max_duration": 10,
                 "word_start": i * 8, "word_end": i * 8 + 7}
                for i in range(3)]}
        state.save(proj)
        ctx = _Ctx(pid)
        stages.stage_chunk_plan(ctx, state.load(pid), "ck01-00")
        assert ctx.llm_calls == [], "pre-plan must be reused (no new call)"
        proj2 = state.load(pid)
        intents = [sc["intent"] for sc in proj2["chunks"][0]["scenes"]]
        # the 3 planned scenes survive; fill_scene_gaps may add a bridge
        assert all(f"p{i}" in intents for i in range(3))
        # shot_type assigned deterministically (ranking bonus feed)
        assert proj2["chunks"][0]["scenes"][0].get("shot_type")

    def test_failed_pre_plan_falls_back_to_direct_call(self, home,
                                                       monkeypatch):
        pid = "yt-pp3"
        proj = _mk_proj(pid, n_chunks=1)
        from app.llm import LLMOperationError
        from app.llm import manager as llm_manager

        def failing(op_id, context, **kw):
            raise LLMOperationError(op_id, "down")

        monkeypatch.setattr(llm_manager.get_manager(),
                            "run_operation", failing)
        ctx = _Ctx(pid)
        stages.stage_plans_parallel(ctx, proj)
        proj2 = state.load(pid)
        assert not proj2["chunks"][0].get("_plan")
        # graceful: stage_chunk_plan then does its own call
        stages.stage_chunk_plan(ctx, proj2, "ck01-00")
        assert ctx.llm_calls == ["chunk_planning"]


class TestHealerTopUp:
    def test_top_up_merges_battery_results(self, home, monkeypatch):
        from app.mcp import healer
        class S:
            id = "sfx_test"
            is_synthetic = False
            category = "sfx"
            name = "Test SFX"

            def search_url(self, q):
                return "https://example.test/?q=" + q

        monkeypatch.setattr(healer, "fetch_ladder",
                            lambda scraper, q: ("<html>https://cdn.freesound.org/previews/170/a-lq.mp3 "
                                                "https://cdn.freesound.org/previews/170/b-lq.mp3</html>",
                                                "direct", []))
        existing = [{"candidate_id": "c1", "direct_url": "https://x/1.mp3"}]
        out = healer.top_up(S(), "whoosh", existing, min_total=3)
        assert len(out) >= 3, out
        refs = [c.get("direct_url") for c in out]
        assert "https://cdn.freesound.org/previews/170/a-lq.mp3" in refs

    def test_top_up_respects_rescue_guard(self, home, monkeypatch):
        from app.mcp import healer
        class S:
            id = "sfx_guard"
            is_synthetic = False
            category = "sfx"
            name = "G"

            def search_url(self, q):
                return "https://g.example/?q=" + q

        calls = {"n": 0}

        def fake_ladder(scraper, q):
            calls["n"] += 1
            return "<html>x.mp3</html>", "direct", []

        monkeypatch.setattr(healer, "fetch_ladder", fake_ladder)
        healer.top_up(S(), "q", [{"candidate_id": "c1"}], min_total=3)
        assert calls["n"] == 1
        # second call inside the 300s guard → no fetch
        healer.top_up(S(), "q", [{"candidate_id": "c1"}], min_total=3)
        assert calls["n"] == 1

    def test_thin_pool_triggers_top_up_in_search(self, home, monkeypatch):
        from app.mcp import registry
        from app.mcp import healer
        class S:
            id = "thin_test"
            is_synthetic = False
            category = "sfx"
            name = "Thin"
            requires_network = True

            def search(self, query, opts=None):
                return [{"candidate_id": "c1", "direct_url": "https://x/1.mp3"}]

            def search_url(self, q):
                return "https://t.example/?q=" + q

        monkeypatch.setattr(healer, "politeness_wait", lambda s: 0)
        monkeypatch.setattr(healer, "budget_consume", lambda s: None)
        monkeypatch.setattr(healer, "budget_credit", lambda s, ok: None)
        monkeypatch.setattr(healer, "register_member", lambda s: None)
        monkeypatch.setattr(healer, "scrub_queries",
                            lambda sid, qs: (qs, []))
        monkeypatch.setattr(healer, "observe_latency", lambda *a, **k: None)
        monkeypatch.setattr(healer, "note_query_outcome", lambda *a, **k: None)
        monkeypatch.setattr(healer, "observe", lambda *a, **k: None)
        monkeypatch.setattr(healer, "set_canary", lambda *a, **k: None)
        monkeypatch.setattr(healer, "rescue_empty", lambda *a, **k: [])
        monkeypatch.setattr(registry, "list_scrapers",
                            lambda cat=None: [S()])
        monkeypatch.setattr(registry, "is_enabled", lambda sid: True)
        monkeypatch.setattr(registry, "_health_slot",
                            lambda s: {"status": "unknown",
                                       "cooldown_until": 0})
        monkeypatch.setattr(registry, "record_health",
                            lambda *a, **k: None)
        monkeypatch.setattr(registry.bus, "emit", lambda *a, **k: None)
        topped = {"n": 0}

        def fake_top_up(scraper, q, results, opts=None):
            topped["n"] += 1
            return results + [{"candidate_id": "c2",
                               "direct_url": "https://x/2.mp3"}]

        monkeypatch.setattr(healer, "top_up", fake_top_up)
        res = registry.parallel_search("sfx", ["whoosh"], {}, "t")
        assert topped["n"] == 1, "thin pool must trigger top-up"
        assert len(res["candidates"]) == 2


class TestRankingMaths:
    def test_shot_type_and_headroom_bonuses(self):
        from app.mcp.rank import score_candidate
        cand = {"title": "Wide aerial city skyline",
                "keywords": ["wide", "aerial"], "tags": [],
                "description": "", "duration": 12.0,
                "width": 1920, "direct_url": "https://x/c.mp4",
                "source": "coverr.co"}
        scene = {"keywords": ["city"], "visual_subject": "city",
                 "intent": "show skyline", "style": "cinematic",
                 "shot_type": "wide", "min_duration": 3,
                 "max_duration": 16}
        s1, reasons1 = score_candidate(cand, scene, used_sources=set())
        scene2 = dict(scene, shot_type="close")
        s2, _ = score_candidate(cand, scene2, used_sources=set())
        assert s1 > s2, "wide-shot scene must rank aerial/wide clips higher"
        assert any("headroom" in r for r in reasons1)
        # duration headroom only when clip outlives the min by 3s
        cand2 = dict(cand, duration=4.0)
        s3, reasons3 = score_candidate(cand2, scene, used_sources=set())
        assert not any("headroom" in r for r in reasons3)
        assert s1 > s3


class TestHealerProgressEvents:
    def test_probe_all_emits_progress(self, home, monkeypatch):
        from app.mcp import healer
        from app.mcp import registry
        class S:
            id = "probe_test"
            is_synthetic = False
            category = "stock"
            name = "Probe"
            requires_network = True

            def search_url(self, q):
                return "https://p.example/?q=" + q

        monkeypatch.setattr(registry, "list_scrapers", lambda cat=None: [S()])
        monkeypatch.setattr(registry, "is_enabled", lambda sid: True)
        monkeypatch.setattr(registry, "check_health",
                            lambda s: {"status": "ok", "message": "fine"})
        monkeypatch.setattr(healer, "politeness_wait", lambda s: 0)
        emitted = []

        monkeypatch.setattr(healer.bus, "emit", lambda t, d=None, p=None: emitted.append((t, d)))
        res = healer.probe_all(force=True)
        types = [t for t, _ in emitted]
        assert "healer_probe_started" in types
        assert "healer_probe_done" in types
        assert res["probed"] == 1

    def test_probe_workers_default_4(self, home):
        from app import config as app_config
        assert app_config.load()["limits"]["healer"]["workers"] == 4

class TestParallelReviewStages:
    def test_audio_plan_parallel_reuses_without_second_call(self, home, monkeypatch):
        pid = "yt-audio-parallel"
        proj = _mk_proj(pid, n_chunks=2)
        from app.llm import manager as llm_manager

        calls = []
        def fake_run(op_id, context, **kw):
            calls.append(op_id)
            time.sleep(0.2)
            return {"music": {"use": True, "mood": "calm"},
                    "ambience": {"use": False}, "sfx": [], "notes": ""}, {
                        "cached": False, "tokens_in": 5, "tokens_out": 8, "fallbacks": 0
                    }

        monkeypatch.setattr(llm_manager.get_manager(), "run_operation", fake_run)
        ctx = _Ctx(pid)
        t0 = time.perf_counter()
        stages.stage_audio_plans_parallel(ctx, proj)
        elapsed = time.perf_counter() - t0
        assert calls == ["audio_planning", "audio_planning"]
        assert elapsed < 0.36, f"audio planning remained serial: {elapsed:.2f}s"

        saved = state.load(pid)
        assert all("_audio_plan" in c for c in saved["chunks"])
        ctx.llm_calls.clear()
        for c in saved["chunks"]:
            stages.stage_chunk_audio_plan(ctx, saved, c["id"])
        assert ctx.llm_calls == []

    def test_asset_reviews_are_not_run_after_download(self, home, monkeypatch):
        pid = "yt-verify-preonly"
        proj = _mk_proj(pid, n_chunks=2)
        import app.mcp.select as sel

        for c in proj["chunks"]:
            c["_pending_footage_review"] = True
            c["_pending_audio_review"] = [{
                "key": c["id"] + "-a", "category": "music",
                "spec": {"category": "music"},
                "candidate": {"candidate_id": c["id"] + "-cand", "title": "x"},
                "file": "/tmp/a"
            }]
        state.save(proj)

        def _must_not_run(*args, **kwargs):
            raise AssertionError("post-download media review must never run")

        monkeypatch.setattr(sel, "review_footage_batch", _must_not_run)
        monkeypatch.setattr(sel, "review_audio_batch", _must_not_run)
        ctx = _Ctx(pid)
        stages.stage_verify_reviews_parallel(ctx, state.load(pid))
        saved = state.load(pid)
        for c in saved["chunks"]:
            assert c.get("_pending_footage_review") is False
            assert c.get("_pending_audio_review") == []
            assert "_footage_review_decisions" not in c
            assert "_audio_review_decisions" not in c

    def test_global_qc_reviews_parallelize(self, home, monkeypatch):
        pid = "yt-global-parallel"
        proj = _mk_proj(pid, n_chunks=2)
        state.save(proj)
        from app.llm import manager as llm_manager

        calls = []
        def fake_run(op_id, context, **kw):
            calls.append(op_id)
            time.sleep(0.2)
            return {"pass": True, "issues": []}, {
                "cached": False, "tokens_in": 3, "tokens_out": 4, "fallbacks": 0
            }

        monkeypatch.setattr(llm_manager.get_manager(), "run_operation", fake_run)
        ctx = _Ctx(pid)
        t0 = time.perf_counter()
        stages.stage_global_reviews_parallel(ctx, state.load(pid))
        elapsed = time.perf_counter() - t0
        assert len(calls) == 4
        assert elapsed < 0.38, f"global QC remained serial: {elapsed:.2f}s"
        saved = state.load(pid)
        assert set(saved["_global_qc_reviews"]) == {
            "global_consistency", "narrative_review",
            "timeline_review", "audio_global_review"
        }
