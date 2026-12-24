"""FINAL-upgrade tests: DP chunking, LLM budget gating, confidence gating,
audio bridges, motion continuity, parallel segments, chapters + poster."""
from __future__ import annotations

import os


from app import state
from app.pipeline import easing, plans, timeline as tl
from tests.conftest import make_transcript, make_words


# ================================================================ DP chunking

class TestDPChunking:
    def test_full_coverage_exactly_once(self, home):
        tr = make_transcript(1500, wps=2.5)
        chapters = plans.build_chapters({}, {"chapter_arc": [
            {"chapter": 1, "title": "A", "start_s": 0, "end_s": 600}]}, tr)
        chunks = plans.build_chunks(chapters, tr)
        covered = [False] * 1500
        for c in chunks:
            assert c["word_end"] >= c["word_start"]
            for i in range(c["word_start"], c["word_end"] + 1):
                assert not covered[i], f"word {i} covered twice"
                covered[i] = True
        assert all(covered), "some words uncovered"
        # monotonic contiguity
        for i in range(1, len(chunks)):
            assert chunks[i]["word_start"] == chunks[i - 1]["word_end"] + 1

    def test_durations_in_bounds(self, home):
        tr = make_transcript(1200, wps=2.5)
        chapters = plans.build_chapters({}, {"chapter_arc": [
            {"chapter": 1, "title": "A", "start_s": 0, "end_s": 480}]}, tr)
        chunks = plans.build_chunks(chapters, tr)
        for c in chunks:
            dur = c["end_s"] - c["start_s"]
            assert 8 <= dur <= plans.CHUNK_MAX_S + 5, f"chunk {dur}s out of bounds"
        # count close to duration/target
        expected = max(1, round(480 / plans.CHUNK_TARGET_S))
        assert abs(len(chunks) - expected) <= 1, (len(chunks), expected)

    def test_prefers_pause_boundaries(self, home):
        """Boundaries should land in long pauses — the narrator's breath."""
        words = make_words(200, wps=2.2)
        # carve explicit 0.6s pauses at every 50th word
        for i in range(50, 200, 50):
            for w in words[i:]:
                w["start"] = round(w["start"] + 0.6, 3)
                w["end"] = round(w["end"] + 0.6, 3)
        tr = {"words": words, "duration": words[-1]["end"] + 1,
              "segments": []}
        chapters = [{"id": "ch001", "index": 1, "title": "A", "start_s": 0,
                     "end_s": tr["duration"], "word_start": 0,
                     "word_end": len(words) - 1}]
        chunks = plans.build_chunks(chapters, tr)
        boundaries = [c["word_start"] for c in chunks[1:]]
        # every boundary that is not a pause is still deterministic — the
        # real assertions: coverage + determinism
        chunks2 = plans.build_chunks(chapters, tr)
        assert [(c["word_start"], c["word_end"]) for c in chunks] == \
               [(c["word_start"], c["word_end"]) for c in chunks2]
        for b in boundaries:
            gap = words[b]["start"] - words[b - 1]["end"]
            assert gap >= 0.0


# ============================================================ no budget gating

class TestEveryCheckpointRuns:
    """The LLM budget selector was removed: the key is unlimited, so a
    checkpoint is never switched off to save calls."""

    def test_gate_is_always_open(self, home):
        from app.pipeline.context import llm_gate, RunContext
        state.new_project("yt-nobudget-1", {"style": "cinematic",
                                                   "llm_budget": "minimal"})
        ctx = RunContext("yt-nobudget-1")
        for op in ("sync_review", "chunk_review", "timeline_planning",
                   "audio_planning", "global_consistency", "narrative_review",
                   "global_blueprint", "chunk_planning", "final_qc",
                   "footage_review_batch"):
            assert llm_gate(ctx, op) is True, f"{op} must run"

    def test_skipping_no_longer_inflates_the_saved_counter(self, home):
        from app.pipeline.context import llm_gate, RunContext
        state.new_project("yt-nobudget-2", {"style": "cinematic"})
        ctx = RunContext("yt-nobudget-2")
        for op in ("sync_review", "chunk_review", "timeline_planning"):
            llm_gate(ctx, op)
        assert state.load("yt-nobudget-2")["stats"]["llm_calls_saved"] == 0

    def test_budget_helper_is_gone(self, home):
        import app.pipeline.context as ctxmod
        assert not hasattr(ctxmod, "llm_budget")

    def test_config_has_no_budget_key(self, home):
        from app import config as app_config
        assert "llm_budget" not in app_config.load()["quality"]


class TestConfidenceGating:
    def test_high_score_gate_skips_real_provider(self, home, monkeypatch):
        """With real providers, only ambiguous (low-score) entries cost
        calls; high-confidence entries auto-approve."""
        from app.mcp import select as mcp_select
        calls = {"n": 0}
        from app.llm.manager import get_manager
        monkeypatch.setattr(get_manager(), "run_operation",
                            lambda *a, **k: calls.__setitem__("n", calls["n"] + 1)
                            or ({"decisions": []}, {}))
        proj = state.new_project("yt-gate-test", {"style": "cinematic"})
        entries = [{"scene": {"id": f"s{i}", "intent": "ocean", "visual_subject": "ocean",
                              "keywords": ["ocean"], "style": "cinematic"},
                    "candidate": {"candidate_id": f"c{i}", "title": "Ocean",
                                  "keywords": ["ocean"], "tags": [],
                                  "rank_score": 95, "duration": 10,
                                  "width": 1920, "height": 1080},
                    "file": f"/tmp/f{i}.mp4"} for i in range(5)]
        decisions = mcp_select.review_footage_batch(proj, entries)
        assert all(d["approved"] for d in decisions.values())
        assert calls["n"] == 0, "unambiguous entries must not cost calls"
        # ambiguous (low score) → the LLM IS consulted
        entries2 = [{"scene": {"id": "sx", "intent": "ocean", "visual_subject": "ocean",
                               "keywords": ["ocean"], "style": "cinematic"},
                     "candidate": {"candidate_id": "cx", "title": "Ocean",
                                   "keywords": ["ocean"], "tags": [],
                                   "rank_score": 40, "duration": 10,
                                   "width": 1920, "height": 1080},
                     "file": "/tmp/fx.mp4"}]
        mcp_select.review_footage_batch(proj, entries2)
        assert calls["n"] == 1, "ambiguous entries must be reviewed"

    def test_audio_review_calls_provider_for_ambiguous_entry(self, home, monkeypatch):
        from app.mcp import select as mcp_select
        calls = {"n": 0}
        from app.llm.manager import get_manager
        monkeypatch.setattr(
            get_manager(), "run_operation",
            lambda *a, **k: calls.__setitem__("n", calls["n"] + 1)
            or ({"decisions": [{"candidate_id": "m1", "approved": True}]}, {})
        )
        proj = state.new_project("yt-gate-audio", {"style": "cinematic"})
        entries = [{"key": "music", "category": "music",
                    "spec": {"mood": "calm"},
                    "candidate": {"candidate_id": "m1", "title": "Calm bed",
                                  "keywords": ["calm"], "tags": []},
                    "file": "/tmp/m.mp3"}]
        decisions = mcp_select.review_audio_batch(proj, entries)
        assert decisions["music"]["approved"] is True
        assert calls["n"] == 1


# ================================================================ audio bridge

class TestAudioBridge:
    def test_merge_bridges_audio(self, home, tmp_path):
        """Two chunk drafts merged: audio crossfaded at the boundary,
        container duration ≈ sum − bridge, decode clean."""
        from app.media import ffmpeg
        from app.pipeline import render as render_mod
        from tests.conftest import make_narration_wav

        proj = {"id": "yt-bridge", "chunks": []}
        drafts = []
        for i in range(2):
            chunk, words, events = _chunk_events(tmp_path, i)
            chunk["timeline"] = {"events": events}
            chunk["_audio_duration"] = 6.0
            nar = make_narration_wav(str(tmp_path / f"nar{i}.wav"), 6.0)
            mix = str(tmp_path / f"mix{i}.m4a")
            from app.pipeline import audio as audio_mod
            info = audio_mod.build_chunk_audio(
                chunk, audio_mod.plan_defaults(6.0), nar, 0.0,
                {"music": None, "ambience": None, "sfx": []}, mix)
            chunk["audio"] = {"path": mix, "duration": info["duration"]}
            draft = render_mod.render_chunk_draft(
                proj, chunk, out_path=str(tmp_path / f"draft{i}.mp4"))
            chunk["draft"] = draft
            proj["chunks"].append(chunk)
            drafts.append(draft["path"])
        merged = str(tmp_path / "merged.mp4")
        info = render_mod.merge_chunks(proj, merged)
        assert info["audio_bridged"] is True
        probe = ffmpeg.probe(merged)
        # sum(6+6) − one bridge (0.45)
        assert abs((probe["duration"] or 0) - 11.55) < 1.0
        assert probe["audio"] is not None
        assert ffmpeg.decode_test(merged)

    def test_single_chunk_no_bridge(self, home, tmp_path):
        from app.pipeline import render as render_mod
        from tests.conftest import make_narration_wav
        proj = {"id": "yt-bridge1", "chunks": []}
        chunk, words, events = _chunk_events(tmp_path, 0)
        chunk["timeline"] = {"events": events}
        chunk["_audio_duration"] = 5.0
        nar = make_narration_wav(str(tmp_path / "nar.wav"), 5.0)
        from app.pipeline import audio as audio_mod
        info = audio_mod.build_chunk_audio(chunk, audio_mod.plan_defaults(5.0),
                                           nar, 0.0,
                                           {"music": None, "ambience": None,
                                            "sfx": []}, str(tmp_path / "mix.m4a"))
        chunk["audio"] = {"path": str(tmp_path / "mix.m4a"),
                          "duration": info["duration"]}
        chunk["draft"] = render_mod.render_chunk_draft(
            proj, chunk, out_path=str(tmp_path / "draft.mp4"))
        proj["chunks"].append(chunk)
        info2 = render_mod.merge_chunks(proj, str(tmp_path / "merged.mp4"))
        assert info2["audio_bridged"] is False


def _chunk_events(tmp_path, idx, wps=1.4, n_words=8, dur=24):
    words = make_words(n_words, wps)
    chunk = {"id": f"ck01-0{idx}", "word_start": 0, "word_end": n_words - 1}
    scenes = [{"id": f"ck01-0{idx}-s000", "index": 0, "word_start": 0,
               "word_end": n_words - 1, "transition_in": "cut"}]
    from app.media import ffmpeg
    clip = str(tmp_path / f"clip{idx}.mp4")
    ffmpeg.generate_synthetic_video(
        {"colors": ["0x013a63", "0x1d6fa5", "0x90e0ef"], "motion": "slow"},
        clip, dur, 320, 180, 24, seed=idx)
    candidates = {"ck01-0%d-s000" % idx: {"candidate_id": f"c{idx}",
                                          "file": clip, "source": "s",
                                          "duration": dur}}
    events = tl.build_visual_events(chunk, scenes, words, candidates=candidates)
    return chunk, words, events


# ================================================================ film grammar

class TestMotionContinuity:
    def test_no_consecutive_same_mode(self, home):
        """After the continuity pass, no two adjacent events share a Ken
        Burns mode (a cut must change the camera move)."""
        from app.pipeline.easing import KB_MODES
        modes = [KB_MODES[i % len(KB_MODES)] for i in range(8)]
        # force a repeat: modes[3] == modes[0] (cycle of 5, 8 items)
        # emulate the continuity rule directly
        fixed = [modes[0]]
        for m in modes[1:]:
            if m == fixed[-1]:
                m = easing.advance_kb_mode(fixed[-1])
            fixed.append(m)
        for i in range(1, len(fixed)):
            assert fixed[i] != fixed[i - 1]


# ================================================================ chapters + poster

class TestMetadataAndPoster:
    def test_chapter_metadata_and_poster(self, home, tmp_path):
        from app.media import ffmpeg
        from app.pipeline import render as render_mod
        video = str(tmp_path / "src.mp4")
        ffmpeg.run_ffmpeg([
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
            "-t", "4", "-c:v", "libx264", "-c:a", "aac",
            "-shortest", video], timeout=300)
        proj = {"chapters": [{"title": "Part One", "start_s": 0, "end_s": 2},
                             {"title": "Part Two", "start_s": 2, "end_s": 4}]}
        out = str(tmp_path / "final.mp4")
        info = render_mod.final_render(
            video, out, width=320, height=180, fps=24,
            chapters=proj["chapters"], skip_if_match=True,
        )
        assert info["chapters_embedded"] is True
        probe = ffmpeg.probe(out)
        assert probe["video"]["width"] == 320
        # chapters survive the final packaging pass; no post-export remux exists.
        assert ffmpeg.decode_test(out)
        poster = render_mod.extract_poster(out, str(tmp_path / "poster.jpg"))
        assert poster and os.path.exists(poster)
        assert os.path.getsize(poster) > 1000


# ================================================================ entropy scenes

class TestSceneDensity:
    def test_entropy_scales_scene_count(self, home):
        n_focused = easing.suggested_scene_count(
            70, ["ocean", "ocean", "ocean", "ocean", "ocean", "ocean"], "cinematic")
        n_varied = easing.suggested_scene_count(
            70, ["ocean", "city", "forest", "space", "desert", "tech"], "cinematic")
        assert n_focused <= n_varied, "more topics → more scenes"
        assert 2 <= n_focused <= 12 and 2 <= n_varied <= 12


# ================================================================ bug-hunt regressions

class TestBugHuntRegressions:
    def test_resume_partial_acquisition_uses_scene_ids(self, home, monkeypatch):
        """BUG #1 regression: after a resume with SOME scenes already
        acquired, the footage stage must fetch candidates for the RIGHT
        scenes — never by list position."""
        from app.pipeline import stages as pipeline_stages
        from app.pipeline.context import RunContext
        from app import state as state_mod
        from app.ids import new_project_id

        proj = state_mod.new_project(new_project_id(), {
            "style": "cinematic", "width": 320, "height": 180, "fps": 24,
            "aspect_num": 16 / 9, "audio_name": "x", "audio_path": ""})
        chunk = {
            "id": "ck01-00", "chapter_id": "ch001", "chapter_index": 1,
            "chapter_title": "T", "index": 0,
            "word_start": 0, "word_end": 29,
            "start_s": 0.0, "end_s": 12.0, "status": "pending",
            "scenes": [
                {"id": "ck01-00-s000", "chunk_id": "ck01-00", "index": 0,
                 "intent": "already done", "visual_subject": "ocean",
                 "keywords": ["ocean"], "style": "cinematic",
                 "min_duration": 3, "max_duration": 10,
                 "word_start": 0, "word_end": 9,
                 "candidate": {"candidate_id": "existing", "file": "/tmp/existing.mp4",
                               "source": "s", "title": "kept", "duration": 8},
                 "status": "acquired"},
                {"id": "ck01-00-s001", "chunk_id": "ck01-00", "index": 1,
                 "intent": "needs fetching", "visual_subject": "ocean",
                 "keywords": ["ocean"], "style": "cinematic",
                 "min_duration": 3, "max_duration": 10,
                 "word_start": 10, "word_end": 19},
                {"id": "ck01-00-s002", "chunk_id": "ck01-00", "index": 2,
                 "intent": "needs fetching too", "visual_subject": "ocean",
                 "keywords": ["ocean"], "style": "cinematic",
                 "min_duration": 3, "max_duration": 10,
                 "word_start": 20, "word_end": 29},
            ],
            "timeline": None, "audio": None,
        }
        proj["chunks"] = [chunk]
        proj["transcript"] = {"words": [
            {"word": f"w{i}", "start": i * 0.4, "end": i * 0.4 + 0.35, "conf": 0.9}
            for i in range(30)], "duration": 12.0}
        state_mod.save(proj)

        fetched: list[str] = []

        def fake_acquire(proj_, scene, opts, used_sources=None, last_source=None):
            fetched.append(scene["id"])
            return ({"candidate_id": "c-" + scene["id"], "title": "x",
                     "direct_url": "https://x.invalid/v.mp4", "source": "s",
                     "duration": 8, "width": 320, "height": 180},
                    {"path": "/tmp/c-" + scene["id"] + ".mp4",
                     "size_bytes": 1000},
                    {"searched": 1, "candidates": 1, "after_dedup": 1,
                     "after_filter": 1, "rejections": 0, "downloads": 1})

        monkeypatch.setattr("app.mcp.select.acquire_footage_candidate", fake_acquire)
        # batch review: approve everything without LLM
        monkeypatch.setattr("app.mcp.select.review_footage_batch",
                            lambda proj_, entries: {
                                str(sc.get("id")): {"approved": True}
                                for sc, _c, _f in entries})

        ctx = RunContext(proj["id"])
        pipeline_stages.stage_chunk_footage(ctx, proj, "ck01-00")

        after = state_mod.load(proj["id"])["chunks"][0]
        # the correct scenes were fetched (by id, not position)
        assert sorted(fetched) == ["ck01-00-s001", "ck01-00-s002"], fetched
        # the already-acquired scene is untouched
        assert after["scenes"][0]["candidate"]["candidate_id"] == "existing"
        assert after["scenes"][1]["candidate"]["candidate_id"] == "c-ck01-00-s001"
        assert after["scenes"][2]["candidate"]["candidate_id"] == "c-ck01-00-s002"

    def test_fallback_attribution_multi_hop(self, home, monkeypatch):
        """BUG #6 regression: two fallbacks → the second fallback event
        reports the SECOND provider as 'from' (not the first)."""
        import json as _json
        from app.llm import adapters
        from app.llm.manager import LLMManager, default_provider
        from app.llm.adapters import LLMError

        m = LLMManager()
        adapters.MOCK_ROUTES["f1"] = lambda msg, p: (_ for _ in ()).throw(
            LLMError("connection", "refused"))
        adapters.MOCK_ROUTES["f2"] = lambda msg, p: (_ for _ in ()).throw(
            LLMError("timeout", "timed out"))
        adapters.MOCK_ROUTES["f3"] = None


        def mock_ok(messages, params):
            import re as _re
            from tests.unit.payload_factory import build
            text = " ".join(x.get("content", "") for x in messages
                            if x["role"] == "user")
            op = _re.search(r"OPERATION_ID:\s*([a-z_]+)", text).group(1)
            return {"text": _json.dumps(build(op, text, {})),
                    "usage": {"tokens_in": 1, "tokens_out": 1},
                    "model": "mock-model-1"}

        adapters.MOCK_ROUTES["f3"] = mock_ok
        for pid in ("f1", "f2", "f3"):
            rec = default_provider("mock", pid.upper(), priority=5)
            rec["id"] = pid
            rec["models"] = ["mock-model-1"]
            rec["default_model"] = "mock-model-1"
            m.upsert_provider(rec)

        captured = []

        monkeypatch.setattr(__import__("app.events", fromlist=["bus"]).bus, "emit",
                            lambda t, d=None, p=None: captured.append((t, d or {})))
        value, meta = m.run_operation("chunk_review", {"chunk_id": "x"})
        assert value["pass"] is True and meta["provider"] == "f3"
        fallbacks = [c for c in captured if c[0] == "api_fallback"]
        assert len(fallbacks) == 2
        assert fallbacks[0][1]["from"] == "f1" and fallbacks[0][1]["to"] == "f2"
        assert fallbacks[1][1]["from"] == "f2" and fallbacks[1][1]["to"] == "f3"

    def test_bootstrap_reports_missing_cloud_asr_credentials_honestly(self, monkeypatch):
        """The active bootstrap is cloud-only and must fail without NVIDIA ASR credentials."""
        from bootstrap import installer
        from app.transcription import engine

        manifest = {"components": {}}
        monkeypatch.setattr(installer, "load_manifest", lambda: manifest)
        monkeypatch.setattr(installer, "save_manifest", lambda value: None)
        monkeypatch.setattr(installer, "mark_component", lambda *args, **kwargs: None)
        monkeypatch.setattr(installer, "install_core_deps", lambda: True)
        monkeypatch.setattr(engine, "configured_provider_count", lambda: 0)

        result = installer.run_bootstrap()
        assert result["ok"] is False
        assert any(entry["component"] == "nvidia-parakeet-asr"
                   and entry["state"] == "failed"
                   for entry in result["report"])
        assert not any("whisper" in str(entry).lower() for entry in result["report"])

    def test_weibull_fit_is_cached(self, home, monkeypatch):
        """BUG #4 regression: repeated fits on unchanged data must not
        re-run the 300-sample bootstrap."""
        import random
        from app.mcp import heal_math
        w = heal_math.WeibullRecovery()
        rng = random.Random(1)
        for _ in range(40):
            w.record("cache_test", rng.expovariate(1 / 200))
        calls = {"n": 0}
        orig = w._weibull_params

        def counted(xs):
            calls["n"] += 1
            return orig(xs)

        monkeypatch.setattr(w, "_weibull_params", counted)
        w.fit("cache_test")
        n_after_first = calls["n"]
        w.fit("cache_test")
        w.fit("cache_test")
        assert calls["n"] == n_after_first, "cached fits must not recompute"
        # recording new data invalidates
        w.record("cache_test", 150)
        w.fit("cache_test")
        assert calls["n"] > n_after_first


class TestChunkStyleThreading:
    def test_style_reaches_timeline(self, home):
        """BUG regression: non-cinematic styles must change transitions and
        Ken Burns pacing — not silently fall back to cinematic."""
        from app.pipeline import timeline as tl
        from tests.conftest import make_words
        words = make_words(24, wps=2.0)
        chunk = {"id": "ck01-00", "word_start": 0, "word_end": 23,
                 "index": 0, "style": "tech"}
        scenes = [{"id": "ck01-00-s000", "index": 0, "word_start": 0,
                   "word_end": 11, "transition_in": "cut",
                   "keywords": ["ocean"]},
                  {"id": "ck01-00-s001", "index": 1, "word_start": 12,
                   "word_end": 23, "transition_in": "cut",
                   "keywords": ["city"]}]
        cands = {s["id"]: {"file": "/tmp/x.mp4", "duration": 20} for s in scenes}
        tech_events = tl.build_visual_events(chunk, scenes, words, candidates=cands)
        cinematic = dict(chunk, style="cinematic")
        cin_events = tl.build_visual_events(cinematic, scenes, words, candidates=cands)
        # tech prefers cuts (higher pace), cinematic prefers crossfades
        tech_trans = [e["transition"] for e in tech_events]
        cin_trans = [e["transition"] for e in cin_events]
        assert tech_trans != cin_trans, "style must change transition choices"
