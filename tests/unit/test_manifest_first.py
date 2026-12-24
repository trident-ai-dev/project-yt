"""Manifest-first contract: every LLM call is at the front or the end.

The pipeline decides what it wants from the transcript, then hunts for exactly
that. It does not reshape the plan around what the internet offers, and it does
not ask the model what to do next mid-acquisition.

These tests pin the three things that make that true:
  1. the phase guard actually refuses a call during ACQUIRE
  2. media acceptance/rejection happens before download
  3. VERIFY never semantically reviews or rejects an already-downloaded asset
"""
from __future__ import annotations

import pytest

from app.llm import phase
from app.pipeline import orchestrator


@pytest.fixture(autouse=True)
def clean_phase():
    phase.reset()
    yield
    phase.reset()


@pytest.fixture(autouse=True)
def dry_run_off(monkeypatch):
    """Stage-order assertions must not depend on ambient config.

    Found on the device, not in the sandbox: pipeline.dry_run was left true in
    config.json, so _sequence() returned the truncated dry-run sequence and
    every test asserting a full pipeline failed there while passing locally.
    Tests that want dry run set it themselves, which overrides this.
    """
    from app.pipeline import orchestrator as _o
    monkeypatch.setattr(_o.app_config, "load", lambda: {})


def _proj(n_chunks=3):
    return {"chunks": [{"id": f"ck{i:02d}-00"} for i in range(1, n_chunks + 1)]}


class TestPhaseGuard:
    def test_plan_and_verify_allow_llm(self):
        for name in (phase.PLAN, phase.VERIFY):
            with phase.phase(name):
                assert phase.is_llm_allowed(), f"{name} must permit LLM calls"
                phase.check("global_blueprint")   # must not raise

    def test_acquire_refuses_llm(self):
        with phase.phase(phase.ACQUIRE):
            assert not phase.is_llm_allowed()
            with pytest.raises(phase.LLMPhaseViolation) as exc:
                phase.check("chunk_planning")
            assert "acquire" in str(exc.value)

    def test_the_guard_sits_in_the_real_manager(self):
        """The choke point every op passes through must enforce it, not just
        the helper - otherwise a direct manager call sails straight through."""
        from app.llm.manager import get_manager
        with phase.phase(phase.ACQUIRE):
            with pytest.raises(phase.LLMPhaseViolation):
                get_manager().run_operation("global_blueprint", {"words": []})

    def test_render_refuses_llm(self):
        with phase.phase(phase.RENDER):
            with pytest.raises(phase.LLMPhaseViolation):
                phase.check("final_qc")

    def test_nested_phase_restores_outer(self):
        with phase.phase(phase.PLAN):
            with phase.phase(phase.VERIFY):
                assert phase.current() == phase.VERIFY
            assert phase.current() == phase.PLAN, "inner phase leaked"

    def test_phase_restores_even_when_the_stage_raises(self):
        with pytest.raises(RuntimeError):
            with phase.phase(phase.ACQUIRE):
                raise RuntimeError("stage blew up")
        assert phase.current() == phase.PLAN

    def test_violations_are_recorded_for_the_run_report(self):
        with phase.phase(phase.ACQUIRE):
            for op in ("chunk_planning", "footage_review_batch"):
                with pytest.raises(phase.LLMPhaseViolation):
                    phase.check(op)
        assert phase.blocked_attempts() == ["acquire:chunk_planning",
                                            "acquire:footage_review_batch"]

    def test_unknown_phase_rejected(self):
        with pytest.raises(ValueError):
            with phase.phase("vibe"):
                pass


class TestStageOrdering:
    def test_the_acquire_window_holds_every_asset_and_nothing_else(self):
        """Footage AND audio are both assets, so both are hunted here. Nothing
        that reviews or encodes may be in this window - the phase guard raises
        on any LLM call made inside it."""
        seq = orchestrator._sequence(_proj(3))
        acquire = [sid for sid, _, ph in seq if ph == phase.ACQUIRE]
        assert acquire == [
            "chunk_ck01-00_footage", "chunk_ck02-00_footage",
            "chunk_ck03-00_footage", "chunk_ck01-00_audio_exec",
            "chunk_ck02-00_audio_exec", "chunk_ck03-00_audio_exec"]
        for sid in acquire:
            assert "footage" in sid or "audio_exec" in sid, sid
            for forbidden in ("review", "qc", "draft", "timeline", "render"):
                assert forbidden not in sid, sid

    def test_every_plan_runs_before_the_first_download(self):
        seq = orchestrator._sequence(_proj(3))
        first_acq = min(i for i, (_, _, ph) in enumerate(seq) if ph == phase.ACQUIRE)
        for i, (sid, _, ph) in enumerate(seq):
            if sid.endswith("_plan") or sid.endswith("_audio_plan"):
                assert i < first_acq, f"{sid} plans after acquisition started"

    def test_verification_runs_after_every_acquisition(self):
        seq = orchestrator._sequence(_proj(2))
        order = [sid for sid, _, _ in seq]
        assert "verify_assets" in order
        vi = order.index("verify_assets")
        for i, (sid, _, ph) in enumerate(seq):
            if ph == phase.ACQUIRE:
                assert i < vi, f"{sid} acquires after verification"

    def test_nothing_renders_before_verification(self):
        seq = orchestrator._sequence(_proj(2))
        order = [sid for sid, _, _ in seq]
        vi = order.index("verify_assets")
        for name in ("draft", "render", "merge"):
            hits = [i for i, s in enumerate(order) if name in s]
            assert hits and min(hits) > vi, f"{name} happens before review"

    def test_review_stages_are_not_in_the_acquire_window(self):
        seq = orchestrator._sequence(_proj(2))
        for sid, _, ph in seq:
            if ph == phase.ACQUIRE:
                assert "review" not in sid and "qc" not in sid, sid

    def test_single_chunk_project_still_orders_correctly(self):
        seq = orchestrator._sequence(_proj(1))
        phases = [ph for _, _, ph in seq]
        assert phases.index(phase.ACQUIRE) > phases.index(phase.PLAN)
        assert phase.RENDER in phases


class TestSpecNeverDegrades:
    def test_resolution_floor_is_held_across_every_retry(self):
        """The old code halved min_width/min_height when nothing matched, which
        is how a 1080p project silently shipped 360p clips. The plan fixes the
        floor; retries may rotate queries but not lower the bar."""
        from app.mcp import select as sel

        seen = []

        def fake_search(category, queries, opts, project_id):
            return {"searched": list(queries), "candidates": []}

        def fake_filter(cands, requirements):
            seen.append(dict(requirements))
            return [], []

        class _Boom(Exception):
            pass

        import app.mcp.select as m
        orig = (m.parallel_search, m.norm.technical_filter)
        m.parallel_search = fake_search
        m.norm.technical_filter = fake_filter
        try:
            proj = {"id": "p1", "inputs": {}}
            scene = {"id": "s1", "keywords": ["fog", "harbour"],
                     "min_duration": 3, "max_duration": 16}
            with pytest.raises(Exception):
                sel.acquire_footage_candidate(
                    proj, scene, {"min_width": 1920, "min_height": 1080})
        finally:
            m.parallel_search, m.norm.technical_filter = orig

        assert len(seen) >= 2, "expected the retry loop to run more than once"
        widths = {r["min_width"] for r in seen}
        heights = {r["min_height"] for r in seen}
        assert widths == {1920}, f"min_width degraded across retries: {widths}"
        assert heights == {1080}, f"min_height degraded across retries: {heights}"


class _StubCtx:
    """Minimal RunContext stand-in: records what the stage asked for."""

    def __init__(self, proj):
        self._proj = proj
        self.events = []
        self.done = None

    def stage(self, stage_id, status, detail=None, **kw):
        self.events.append(("stage", stage_id, status))

    def stage_done(self, stage_id, detail=None, **extra):
        self.done = (stage_id, detail)

    def emit(self, type_, data=None):
        self.events.append((type_, data))

    def proj(self):
        return self._proj

    def save(self, proj):
        self._proj = proj
        return proj


def _proj_with_pending():
    return {
        "id": "p-verify", "inputs": {"width": 1920, "height": 1080, "style": "horror"},
        "stats": {"rejected_assets": 0, "scenes_done": 0},
        "qc": {"repaired": []},
        "chunks": [{
            "id": "ck01-00", "_pending_footage_review": True,
            "scenes": [{
                "id": "ck01-00-s000", "chunk_id": "ck01-00", "index": 0,
                "intent": "fog", "visual_subject": "harbour", "keywords": ["fog"],
                "style": "horror", "min_duration": 3, "max_duration": 16,
                "word_start": 0, "word_end": 5, "_pending_review": True,
                "candidate": {"candidate_id": "c1", "file": "/tmp/x.mp4",
                              "source": "mixkit", "title": "Fog", "duration": 8.0,
                              "width": 1920, "height": 1080},
            }],
        }],
    }


class TestVerifyStageActuallyRuns:
    """VERIFY is bookkeeping only; media acceptance/rejection is pre-download."""

    def test_verify_does_not_call_post_download_review(self, monkeypatch):
        from app.pipeline import stages
        from app.mcp import select as sel

        def _boom(*a, **k):
            raise AssertionError("post-download review must not run")

        monkeypatch.setattr(sel, "review_footage_batch", _boom)
        monkeypatch.setattr(sel, "review_audio_batch", _boom)
        proj = _proj_with_pending()
        ctx = _StubCtx(proj)
        stages.stage_verify_assets(ctx, proj)

        assert ctx.done and ctx.done[0] == "verify_assets"
        assert ctx.done[1]["post_download_review"] is False
        chunk = ctx._proj["chunks"][0]
        assert chunk["_pending_footage_review"] is False
        assert chunk["scenes"][0]["_pending_review"] is False

    def test_rejected_clip_is_not_dropped_or_rehunted(self, monkeypatch):
        from app.pipeline import stages

        rehunted = []
        monkeypatch.setattr(stages, "_replace_scene",
                            lambda *a, **k: rehunted.append(a))
        proj = _proj_with_pending()
        proj["chunks"][0]["_pending_footage_review"] = False
        proj["chunks"][0]["scenes"][0]["_pending_review"] = False
        ctx = _StubCtx(proj)
        stages.stage_verify_assets(ctx, proj)

        assert rehunted == []
        assert ctx._proj["stats"]["rejected_assets"] == 0

    def test_chunks_with_nothing_pending_are_cleared_without_review(self, monkeypatch):
        from app.pipeline import stages
        from app.mcp import select as sel

        def _boom(*a, **k):
            raise AssertionError("review called after download")

        monkeypatch.setattr(sel, "review_footage_batch", _boom)
        monkeypatch.setattr(sel, "review_audio_batch", _boom)
        proj = _proj_with_pending()
        proj["chunks"][0]["_pending_footage_review"] = False
        ctx = _StubCtx(proj)
        stages.stage_verify_assets(ctx, proj)

        assert ctx.done[0] == "verify_assets"
        assert ctx.done[1]["post_download_review"] is False

class TestStageDataDependencies:
    """Reordering stages broke a real run with KeyError: '_audio_bounds'.
    These pin the producer-before-consumer relationships."""

    def test_audio_is_acquired_in_the_find_phase(self):
        """Music and SFX are assets exactly like clips, so they are hunted in
        the same phase - not after verification."""
        seq = orchestrator._sequence(_proj(3))
        acq = [sid for sid, _, ph in seq if ph == "acquire"]
        for cid in ("ck01-00", "ck02-00", "ck03-00"):
            assert f"chunk_{cid}_footage" in acq
            assert f"chunk_{cid}_audio_exec" in acq, (
                f"{cid}: audio is not acquired in the FIND phase")
        assert not any("audio_exec" in sid for sid, _, ph in seq
                       if ph != "acquire"), "audio_exec also runs later"

    def test_audio_exec_computes_its_own_bounds(self):
        """It used to read chunk['_audio_bounds'] written by the timeline, which
        no longer runs first. It must derive them itself."""
        import inspect
        from app.pipeline import stages
        src = inspect.getsource(stages.stage_chunk_audio_exec)
        assert 'if "_audio_bounds" not in chunk' in src
        assert "chunk_audio_bounds" in src

    def test_no_stage_reads_a_key_only_a_later_stage_sets(self):
        """Static check over the real stage functions, so a future reorder
        that breaks a data dependency fails here instead of mid-run."""
        import ast
        src = open("app/pipeline/stages.py").read()
        tree = ast.parse(src)
        fns = {n.name: n for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef)}
        seq = orchestrator._sequence(_proj(1))
        order = []
        for sid, fn, _ph in seq:
            name = getattr(fn, "__name__", "")
            if not name:                       # the per-chunk lambdas
                import inspect
                srctext = inspect.getsource(fn)
                for cand in fns:
                    if f"stages.{cand}" in srctext:
                        name = cand
                        break
            if name in fns and name not in order:
                order.append(name)

        def keys(fn):
            s, r = set(), set()
            for n in ast.walk(fn):
                if (isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)
                        and n.value.id == "chunk"
                        and isinstance(n.slice, ast.Constant)):
                    (s if isinstance(n.ctx, ast.Store) else r).add(n.slice.value)
            return s, r

        info = {n: keys(f) for n, f in fns.items()}
        broken = []
        for i, consumer in enumerate(order):
            for key in sorted(info.get(consumer, (set(), set()))[1]):
                earlier = [p for p in order[:i] if key in info.get(p, (set(), set()))[0]]
                later = [p for p in order[i+1:] if key in info.get(p, (set(), set()))[0]]
                if not earlier and later:
                    broken.append(f"{consumer} reads {key!r}, set only by {later}")
        assert not broken, "stage order violates data dependencies:\n" + "\n".join(broken)


class TestSourceFloorDecoupledFromOutput:
    """The floor for SOURCE footage comes from config, never from the output
    resolution. Tying them together is what emptied chunk ck03-00: a 1080p
    project demanded 1920x1080 sources, free stock had none for the query,
    every scene timed out, and the chunk failed at timeline."""

    def test_1080p_project_does_not_demand_1080p_sources(self):
        from app.pipeline.stages import _source_floor
        w, h = _source_floor({"width": 1920, "height": 1080, "aspect_num": 16 / 9})
        assert (w, h) == (1280, 720)

    def test_4k_project_gets_the_same_source_floor(self):
        from app.pipeline.stages import _source_floor
        w, h = _source_floor({"width": 3840, "height": 2160, "aspect_num": 16 / 9})
        assert (w, h) == (1280, 720), "output size must not move the floor"

    def test_vertical_project_flips_the_floor(self):
        from app.pipeline.stages import _source_floor
        w, h = _source_floor({"width": 1080, "height": 1920, "aspect_num": 9 / 16})
        assert (w, h) == (720, 1280), "a vertical video needs a vertical floor"

    def test_missing_aspect_falls_back_to_landscape(self):
        from app.pipeline.stages import _source_floor
        assert _source_floor({}) == (1280, 720)

    def test_opts_keeps_output_size_and_source_floor_separate(self):
        from app.pipeline.stages import _opts
        o = _opts({"inputs": {"width": 1920, "height": 1080,
                              "aspect_num": 16 / 9, "fps": 30}})
        assert (o["width"], o["height"]) == (1920, 1080), "output unchanged"
        assert (o["min_width"], o["min_height"]) == (1280, 720), "floor from config"

    def test_config_override_is_honoured(self, monkeypatch):
        from app.pipeline import stages
        monkeypatch.setattr(stages.app_config, "load",
                            lambda: {"video": {"source_min_width": 854,
                                               "source_min_height": 480}})
        assert stages._source_floor({"aspect_num": 16 / 9}) == (854, 480)

    def test_select_and_pipeline_agree_on_the_floor(self):
        """Two hard-coded defaults drifting apart is how a soft clip sneaks
        through a direct call, so they must read the same config."""
        from app.mcp.select import _default_source_floor
        from app.pipeline.stages import _source_floor
        assert _default_source_floor() == _source_floor({"aspect_num": 16 / 9})

    def test_floor_is_actually_applied_to_a_search(self, monkeypatch):
        """End to end through the real function: the requirement handed to the
        filter must carry the config floor, not the output resolution."""
        from app.mcp import select as sel
        seen = []
        monkeypatch.setattr(sel, "parallel_search",
                            lambda c, q, o, p: {"searched": list(q), "candidates": []})
        monkeypatch.setattr(sel.norm, "technical_filter",
                            lambda cands, req: (seen.append(dict(req)) or ([], []))[1:])
        with pytest.raises(Exception):
            sel.acquire_footage_candidate(
                {"id": "p", "inputs": {}},
                {"id": "s", "keywords": ["fog"], "min_duration": 3, "max_duration": 16},
                {"min_width": 1280, "min_height": 720})
        assert seen and all(r["min_width"] == 1280 for r in seen)


class TestDryRunStopsBeforeEncoding:
    """The whole point: exercise plan -> find -> verify without paying for a
    ~75 min render."""

    def test_dry_run_contains_no_encoding_stage(self):
        seq = orchestrator._sequence(
            {"chunks": [{"id": "ck01-00"}, {"id": "ck02-00"}],
             "inputs": {"dry_run": True}})
        names = [sid for sid, _, _ in seq]
        # audio_exec is acquisition, not encoding, so it belongs in a dry run
        for bad in ("draft", "render", "merge", "export", "cleanup",
                    "timeline", "sync", "qc"):
            assert not any(bad in n for n in names), f"{bad} runs in a dry run"
        assert any("audio_exec" in n for n in names), \
            "a dry run must still acquire the audio it is meant to verify"

    def test_dry_run_still_covers_plan_find_verify(self):
        seq = orchestrator._sequence(
            {"chunks": [{"id": "ck01-00"}], "inputs": {"dry_run": True}})
        names = [sid for sid, _, _ in seq]
        assert "chunk_ck01-00_plan" in names, "must still plan"
        assert "chunk_ck01-00_audio_plan" in names, "must still plan audio"
        assert "chunk_ck01-00_footage" in names, "must still find"
        assert "verify_assets" in names, "must still verify"
        assert names[-1] == "dry_run_report"

    def test_planning_still_precedes_acquisition_in_a_dry_run(self):
        seq = orchestrator._sequence(
            {"chunks": [{"id": "ck01-00"}], "inputs": {"dry_run": True}})
        names = [sid for sid, _, _ in seq]
        assert names.index("chunk_ck01-00_plan") < names.index("chunk_ck01-00_footage")
        assert names.index("chunk_ck01-00_footage") < names.index("verify_assets")

    def test_normal_run_is_unchanged(self):
        seq = orchestrator._sequence({"chunks": [{"id": "ck01-00"}]})
        names = [sid for sid, _, _ in seq]
        assert "render" in names and "export" in names
        assert "dry_run_report" not in names

    def test_config_flag_also_enables_it(self, monkeypatch):
        from app.pipeline import orchestrator as o
        monkeypatch.setattr(o.app_config, "load",
                            lambda: {"pipeline": {"dry_run": True}})
        names = [sid for sid, _, _ in o._sequence({"chunks": [{"id": "c1"}]})]
        assert names[-1] == "dry_run_report"

    def test_report_counts_filled_and_empty_slots(self, monkeypatch):
        from app.pipeline import stages
        proj = {"id": "p", "stats": {"api_calls": 3, "downloads": 2,
                                     "rejected_assets": 1, "downloads_bytes": 5242880},
                "qc": {},
                "chunks": [{"id": "ck01-00", "scenes": [
                    {"id": "s0", "max_duration": 6, "keywords": ["fog"],
                     "candidate": {"candidate_id": "c1", "width": 1280, "height": 720,
                                   "duration": 9.0, "source": "mixkit", "title": "Fog"}},
                    {"id": "s1", "max_duration": 5, "keywords": ["train"]},
                ]}]}
        ctx = _StubCtx(proj)
        stages.stage_dry_run_report(ctx, proj)
        got = ctx.done[1]
        assert got["scenes_planned"] == 2
        assert got["scenes_filled"] == 1 and got["scenes_empty"] == 1
        assert got["downloads_mb"] == 5.0


class TestMusicSitsUnderNarration:
    """Reported defect: the song was too loud in finished videos. The bed level
    is model-written, so it needs a ceiling, not just a lower default."""

    def test_default_music_volume_is_a_bed_not_a_lead(self):
        from app.pipeline.audio import MUSIC_VOLUME
        # 0.16 measured inaudible (-33.9 dB), 0.34 reported too loud once the
        # arc envelope started multiplying on top. The fix lives between.
        assert 0.16 < MUSIC_VOLUME < 0.34, (
            f"{MUSIC_VOLUME} is outside the two measured endpoints")

    def test_ceiling_exists_and_is_above_the_default(self):
        from app.pipeline.audio import MUSIC_VOLUME, MUSIC_VOLUME_MAX
        assert MUSIC_VOLUME < MUSIC_VOLUME_MAX <= 0.34

    def test_a_loud_plan_value_is_clamped(self):
        """The model can emit any number; the mix must not obey it blindly."""
        import inspect
        from app.pipeline import audio
        src = inspect.getsource(audio.build_chunk_audio)
        assert "MUSIC_VOLUME_MAX" in src, "the ceiling is not applied in the mix"
        assert "min(" in src and "max(" in src, "volume is not clamped both ways"

    def test_plan_template_does_not_reintroduce_the_old_level(self):
        from app.pipeline.audio import MUSIC_VOLUME
        assert MUSIC_VOLUME != 0.34, "reverted to the reported too-loud level"
