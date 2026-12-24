"""v1.1 upgrade tests: easing math, pause-aware timeline, batched LLM
reviews (API efficiency), anomaly detection, loudness, skip-if-match."""
from __future__ import annotations

import os

import pytest

from app.pipeline import easing, timeline as tl
from tests.conftest import make_words
from tests.unit.payload_factory import build


class TestEasingMath:
    def test_pacing_table(self):
        assert easing.pacing("moody")["pace"] < easing.pacing("vlog")["pace"]
        assert easing.pacing("cinematic")["zoom"] > easing.pacing("tech")["zoom"]

    def test_curves_bounds(self):
        for f in (easing.smoothstep, easing.sine_ease, easing.ease_out_cubic):
            for t in (-1, 0, 0.3, 0.7, 1, 2):
                v = f(t)
                assert 0.0 <= v <= 1.0
        assert easing.smoothstep(0.5) == pytest.approx(0.5)
        assert easing.sine_ease(0) == 0 and easing.sine_ease(1) == pytest.approx(1)

    def test_ken_burns_sqrt_amplitude(self):
        short = easing.ken_burns(0, 3.0, "cinematic")["amp"]
        long_ = easing.ken_burns(0, 30.0, "cinematic")["amp"]
        assert long_ > short  # perceptual: longer shots travel more

    def test_ken_burns_deterministic_and_capped(self):
        kb1 = easing.ken_burns(7, 12.0, "moody")
        kb2 = easing.ken_burns(7, 12.0, "moody")
        assert kb1 == kb2
        assert kb1["amp"] <= 0.16
        assert kb1["mode"] in easing.KB_MODES

    def test_boundary_long_pause_mid(self):
        # pause penetration is capped at 0.35s (never drift far from words)
        b = easing.boundary(10.0, 10.8)   # 0.8s pause
        assert b == pytest.approx(10.35, abs=0.01)
        b2 = easing.boundary(10.0, 10.3)  # 0.3s pause → true midpoint
        assert b2 == pytest.approx(10.15, abs=0.01)

    def test_boundary_short_gap(self):
        b = easing.boundary(10.0, 10.1)
        assert 10.0 < b < 10.1

    def test_jaccard(self):
        assert easing.jaccard(["ocean", "waves"], ["ocean", "waves"]) == 1.0
        assert easing.jaccard(["ocean", "waves"], ["city", "traffic"]) == 0.0
        assert 0 < easing.jaccard(["ocean", "waves", "aerial"], ["ocean", "sunset"]) < 1

    def test_transition_semantics(self):
        same = {"keywords": ["ocean", "waves", "aerial"]}
        other = {"keywords": ["ocean", "waves", "beach"]}
        diff = {"keywords": ["city", "traffic", "night"]}
        assert easing.transition_for(same, other, "cinematic") == "cut"
        assert easing.transition_for(same, diff, "cinematic") == "crossfade"
        assert easing.transition_for(same, diff, "moody") == "fade"
        assert easing.transition_for(None, diff, "cinematic", is_chapter_start=True) == "fade_black"

    def test_palette_grade(self):
        g = easing.grade_deltas(["deep teal", "amber"])
        assert -0.3 < g["rs"] < 0.3 and -0.3 < g["bs"] < 0.3
        assert easing.grade_deltas([]) == {"rs": 0.0, "gs": 0.0, "bs": 0.0}

    def test_caption_lines(self):
        text = "the ocean waves rise and fall across the distant horizon tonight"
        lines = easing.caption_lines(text, 20)
        assert 1 <= len(lines) <= 2
        assert " ".join(lines) == text   # no words lost


class TestPauseAwareTimeline:
    def test_pause_placement_and_contiguity(self):
        # words with a big pause between word 9 and 10
        words = make_words(20, wps=2.0)
        gap = 0.6
        for w in words[10:]:
            w["start"] = round(w["start"] + gap, 3)
            w["end"] = round(w["end"] + gap, 3)
        chunk = {"id": "ck01-00", "word_start": 0, "word_end": 19,
                 "style": "cinematic", "index": 0, "chapter_index": 1}
        scenes = [{"id": "ck01-00-s000", "index": 0, "word_start": 0, "word_end": 9,
                   "transition_in": "cut", "keywords": ["ocean"]},
                  {"id": "ck01-00-s001", "index": 1, "word_start": 10, "word_end": 19,
                   "transition_in": "cut", "keywords": ["city"]}]
        cands = {s["id"]: {"candidate_id": "c", "file": "/tmp/x.mp4",
                           "source": "s", "duration": 20} for s in scenes}
        events = tl.build_visual_events(chunk, scenes, words, candidates=cands)
        assert not tl.validate_timeline(chunk, events, words)
        # boundary lands inside the pause
        b = events[1]["timeline_start"]
        assert words[9]["end"] < b < words[10]["start"]
        # contiguous base spans
        assert events[0]["timeline_end"] == pytest.approx(events[1]["timeline_start"], abs=0.001)
        # semantic transition: ocean vs city → crossfade
        assert events[1]["transition"] == "crossfade"

    def test_shot_rotation(self):
        words = make_words(24, wps=2.0)
        chunk = {"id": "ck01-00", "word_start": 0, "word_end": 23, "index": 0}
        scenes = [{"id": f"ck01-00-s{i:03d}", "index": i, "word_start": i * 8,
                   "word_end": min(23, i * 8 + 7), "transition_in": "cut"}
                  for i in range(3)]
        events = tl.build_visual_events(chunk, scenes, words,
                                        candidates={s["id"]: {"file": "/tmp/x.mp4",
                                                              "duration": 10}
                                                    for s in scenes})
        shots = [e["shot_type"] for e in events]
        assert shots == ["wide", "medium", "close"]


class TestBatchReviews:
    def test_batch_schemas_validate(self, home):
        from app.llm import schemas
        out = build("footage_review_batch", "", {
            "entries": [
                {"scene": {"id": "s0", "intent": "ocean", "visual_subject": "ocean",
                           "keywords": ["ocean", "waves"], "style": "cinematic"},
                 "candidate": {"candidate_id": "clip_a", "title": "Ocean waves aerial",
                               "keywords": ["ocean"], "tags": [], "duration": 10,
                               "width": 1920, "height": 1080}},
                {"scene": {"id": "s1", "intent": "city", "visual_subject": "city",
                           "keywords": ["city", "night"], "style": "cinematic"},
                 "candidate": {"candidate_id": "clip_b", "title": "City at night",
                               "keywords": ["city"], "tags": [], "duration": 8,
                               "width": 1920, "height": 1080}},
            ]})
        errs = schemas.validate(out, schemas.SCHEMAS["footage_review_batch"])
        assert not errs, errs
        # was: by_id["s0"]["approved"] is True -- that asserted the offline
        # responder keyed its decisions by the scene ids in the request. That
        # responder is deleted. What still matters is that a batch payload is
        # schema-valid and every decision carries the fields the pipeline
        # consumes.
        decisions = out["decisions"]
        assert decisions, "batch payload must carry at least one decision"
        for d in decisions:
            assert isinstance(d["scene_id"], str) and d["scene_id"]
            assert isinstance(d["approved"], bool)

    def test_audio_batch_schema(self, home):
        from app.llm import schemas
        out = build("audio_review_batch", "", {
            "entries": [
                {"category": "music", "spec": {"mood": "calm", "keywords": ["calm"]},
                 "candidate": {"candidate_id": "m1", "title": "Calm ambience bed",
                               "keywords": ["calm"], "tags": []}},
            ]})
        errs = schemas.validate(out, schemas.SCHEMAS["audio_review_batch"])
        assert not errs, errs
        assert out["decisions"][0]["approved"] is True

    def test_batch_ops_registered(self):
        from app.llm.ops import OPERATIONS
        assert "footage_review_batch" in OPERATIONS
        assert "audio_review_batch" in OPERATIONS

    def test_api_call_efficiency_integration(self, home, monkeypatch):
        """Batch review costs ONE call per chunk (never per scene)."""
        from app.mcp import select as mcp_select
        from app import state
        from app.ids import new_project_id
        calls = {"n": 0, "ops": []}

        def fake_run(op_id, context, project_id=None, extra_instructions=None,
                     provider_ids=None):
            calls["n"] += 1
            calls["ops"].append(op_id)
            value = build(op_id, "", context or {})
            return value, {"provider": "test-mock", "model": "test-model",
                           "tokens_in": 0, "tokens_out": 0, "fallbacks": 0}

        from app.llm.manager import get_manager
        monkeypatch.setattr(get_manager(), "run_operation", fake_run)
        proj = state.new_project(new_project_id(), {"style": "cinematic",
                                                    "width": 320, "height": 180,
                                                    "fps": 24, "audio_name": "x",
                                                    "audio_path": ""})
        entries = [{"scene": {"id": f"s{i}", "intent": "ocean", "visual_subject": "ocean",
                              "keywords": ["ocean", "waves"], "style": "cinematic"},
                    "candidate": {"candidate_id": f"c{i}", "title": "Ocean waves",
                                  "keywords": ["ocean"], "tags": [], "duration": 10,
                                  "width": 1920, "height": 1080},
                    "file": f"/tmp/f{i}.mp4"} for i in range(8)]
        decisions = mcp_select.review_footage_batch(proj, entries)
        assert len(decisions) == 8
        # No high-confidence rank was supplied, so the batch reviewer is used once.
        assert calls["n"] == 1, f"expected ONE batch call, got {calls['n']}"
        saved = state.load(proj["id"])["stats"]["llm_calls_saved"]
        assert saved == 0
        # no op reached the (mocked) LLM at all


class TestBoundedReviewBudget:
    def test_media_acceptance_has_no_post_download_review(self, home, monkeypatch):
        """The media gate settles acceptance before transfer; no second review call."""
        from app.mcp import select as mcp_select
        from app import state
        from app.ids import new_project_id
        from app.mcp import load_builtin_scrapers, list_scrapers, set_enabled
        load_builtin_scrapers()
        for s in list_scrapers():
            set_enabled(s.id, s.is_synthetic)
        calls = {"n": 0}

        def forbidden_review(*args, **kwargs):
            calls["n"] += 1
            raise AssertionError("post-download review was called")

        monkeypatch.setattr(mcp_select, "_review", forbidden_review)
        proj = state.new_project(new_project_id(), {
            "style": "cinematic", "width": 320, "height": 180, "fps": 24,
            "aspect_num": 16 / 9, "audio_name": "x", "audio_path": ""})
        scene = {"id": "ck01-00-s000", "index": 0, "intent": "Ocean waves",
                 "visual_subject": "ocean", "keywords": ["ocean", "waves"],
                 "style": "cinematic", "min_duration": 6, "max_duration": 20,
                 "word_start": 0, "word_end": 10}
        got = mcp_select.acquire_footage(
            proj, scene, {"width": 320, "height": 180, "fps": 24},
            used_sources=set(), review_rounds=1)
        assert calls["n"] == 0
        assert got["accepted_without_review"] is True
        assert os.path.exists(got["file"])

class TestAnomalyQC:
    def test_black_frames_detected(self, home, tmp_path):
        from app.media import ffmpeg
        from app.pipeline.qc import check_draft_anomalies
        black = str(tmp_path / "black.mp4")
        ffmpeg.run_ffmpeg([
            "-f", "lavfi", "-i", "color=black:s=320x180:r=24",
            "-t", "4", "-c:v", "libx264", black], timeout=300)
        issues = check_draft_anomalies(black)
        assert any("black" in i["detail"] for i in issues)

    def test_silence_detected(self, home, tmp_path):
        from app.media import ffmpeg
        from app.pipeline.qc import check_draft_anomalies
        silent = str(tmp_path / "silent.m4a")
        ffmpeg.run_ffmpeg([
            "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
            "-t", "6", "-c:a", "aac", silent], timeout=300)
        issues = check_draft_anomalies(silent)
        assert any("dead air" in i["detail"] for i in issues)

    def test_planned_silence_not_flagged(self, home, tmp_path):
        from app.media import ffmpeg
        from app.pipeline.qc import check_draft_anomalies
        silent = str(tmp_path / "silent2.m4a")
        ffmpeg.run_ffmpeg([
            "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
            "-t", "6", "-c:a", "aac", silent], timeout=300)
        plan = {"silent_sections": [{"start_s": 0, "end_s": 6}]}
        issues = check_draft_anomalies(silent, plan=plan)
        assert not any("dead air" in i["detail"] for i in issues)


class TestLoudness:
    def test_measure_loudness(self, home, tmp_path):
        from app.media import ffmpeg
        from app.pipeline.render import measure_loudness
        wav = str(tmp_path / "tone.wav")
        # 1000 Hz sine at moderate level
        ffmpeg.run_ffmpeg([
            "-f", "lavfi", "-i", "sine=frequency=1000:duration=4",
            "-af", "volume=0.3", "-c:a", "pcm_s16le", wav], timeout=300)
        # Skip ONLY when the filter genuinely is absent from this ffmpeg build.
        # Previously this skipped whenever measure_loudness returned None, which
        # is also what it returns when the result cannot be PARSED - so a real
        # bug (run_ffmpeg forced -loglevel error, suppressing the ebur128
        # summary) hid behind a green suite for a long time. Distinguish the two.
        import subprocess
        have = subprocess.run([ffmpeg.FFMPEG, "-hide_banner", "-filters"],
                              capture_output=True, text=True).stdout
        if "ebur128" not in have:
            pytest.skip("ebur128 filter unavailable in this ffmpeg build")
        loud = measure_loudness(wav)
        assert loud is not None, (
            "measure_loudness returned None although ebur128 exists - the "
            "summary is not being parsed (check the ffmpeg loglevel)")
        assert isinstance(loud["integrated"], float)
        assert loud["integrated"] < -5        # not clipped
        assert loud["integrated"] > -60       # not silent


class TestSkipIfMatch:
    def test_final_render_skips_matching(self, home, tmp_path, monkeypatch):
        from app.media import ffmpeg
        from app.pipeline.render import final_render
        src = str(tmp_path / "src.mp4")
        ffmpeg.run_ffmpeg([
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24",
            "-t", "3", "-c:v", *ffmpeg.video_encode_args(320, 180, 24), src],
            timeout=300)
        out = str(tmp_path / "out.mp4")
        expected = ffmpeg.expected_video_codec()
        monkeypatch.setattr(
            ffmpeg, "video_encode_args",
            lambda *a, **k: (_ for _ in ()).throw(
                AssertionError("final_render must not re-encode a matching output")),
        )
        final_render(src, out, 320, 180, 24)
        probe = ffmpeg.probe(out)
        assert probe["video"]["width"] == 320
        assert probe["video"]["codec"] == expected
