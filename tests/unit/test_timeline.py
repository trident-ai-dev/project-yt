"""Plan building, chunking and visual timeline tests (spec §22/§23)."""
from __future__ import annotations

from app.pipeline import plans, timeline as tl
from tests.conftest import make_transcript, make_words


class TestChapters:
    def test_build_chapters_from_blueprint(self, home):
        tr = make_transcript(120, wps=2.5)
        blueprint = {"chapter_arc": [
            {"chapter": 1, "title": "Intro", "start_s": 0, "end_s": 20},
            {"chapter": 2, "title": "Body", "start_s": 20, "end_s": 40},
        ]}
        chapters = plans.build_chapters({}, blueprint, tr)
        assert len(chapters) == 2
        assert chapters[0]["word_start"] == 0
        assert chapters[1]["word_end"] == 119  # trailing gap filled
        # word-aligned boundaries: chapter times may overlap by < 1 word
        assert chapters[1]["start_s"] >= chapters[0]["start_s"]
        assert chapters[0]["end_s"] <= chapters[1]["start_s"] + 0.5

    def test_fallback_single_chapter(self, home):
        tr = make_transcript(20)
        chapters = plans.build_chapters({}, {"chapter_arc": []}, tr)
        assert len(chapters) == 1
        assert chapters[0]["word_end"] == 19


class TestChunking:
    def test_chunks_cover_every_word_exactly_once(self, home):
        tr = make_transcript(400, wps=2.5)
        chapters = plans.build_chapters({}, {"chapter_arc": [
            {"chapter": 1, "title": "A", "start_s": 0, "end_s": 160}]}, tr)
        chunks = plans.build_chunks(chapters, tr)
        covered = [False] * 400
        for c in chunks:
            for i in range(c["word_start"], c["word_end"] + 1):
                covered[i] = True
        assert all(covered)
        assert len(chunks) >= 2  # 160s → multiple chunks
        # monotonic
        for i in range(1, len(chunks)):
            assert chunks[i]["word_start"] == chunks[i - 1]["word_end"] + 1


class TestSceneGapFill:
    def test_gaps_filled(self, home):
        chunk = {"id": "ck01-00", "word_start": 0, "word_end": 9, "theme": "ocean"}
        scenes = [{"id": "ck01-00-s000", "index": 0, "word_start": 0, "word_end": 2,
                   "keywords": ["ocean"]}]
        filled = plans.fill_scene_gaps(chunk, scenes)
        assert len(filled) >= 2
        errs = plans.validate_scenes(chunk, filled, 10)
        assert not errs


class TestTimeline:
    def _setup(self, n_words=40, n_scenes=4, wps=2.5):
        words = make_words(n_words, wps)
        chunk = {"id": "ck01-00", "word_start": 0, "word_end": n_words - 1}
        per = n_words // n_scenes
        scenes = []
        for i in range(n_scenes):
            ws = i * per
            we = (n_scenes - 1 - i) and min(n_words - 1, (i + 1) * per - 1) or n_words - 1
            scenes.append({"id": f"ck01-00-s{i:03d}", "index": i, "word_start": ws,
                           "word_end": we, "transition_in": "cut",
                           "min_duration": 3, "max_duration": 12})
        candidates = {s["id"]: {"candidate_id": f"clip{i}", "file": f"/tmp/clip{i}.mp4",
                                "source": "x", "duration": 15} for i, s in enumerate(scenes)}
        return chunk, scenes, words, candidates

    def test_total_duration_equals_narration(self, home):
        chunk, scenes, words, candidates = self._setup()
        events = tl.build_visual_events(chunk, scenes, words, candidates=candidates)
        start, end = tl.chunk_audio_bounds(chunk, words)
        # video duration == audio duration by construction
        video_dur = sum(e["seg_duration"] for e in events)
        import math
        xfade_total = sum(tl.transition_duration(events[i - 1]["transition"])
                          for i in range(1, len(events)))
        assert math.isclose(video_dur - xfade_total, end - start, abs_tol=0.05)

    def test_full_word_coverage(self, home):
        chunk, scenes, words, candidates = self._setup()
        events = tl.build_visual_events(chunk, scenes, words, candidates=candidates)
        errs = tl.validate_timeline(chunk, events, words)
        assert not errs, errs

    def test_validation_catches_gaps(self, home):
        chunk, scenes, words, candidates = self._setup()
        events = tl.build_visual_events(chunk, scenes, words, candidates=candidates)
        events[0]["word_end"] = events[0]["word_start"]  # create coverage hole
        errs = tl.validate_timeline(chunk, events, words)
        assert any("uncovered" in e for e in errs)

    def test_validation_catches_missing_asset(self, home):
        chunk, scenes, words, candidates = self._setup()
        events = tl.build_visual_events(chunk, scenes, words, candidates=candidates)
        events[1]["clip_file"] = ""
        errs = tl.validate_timeline(chunk, events, words)
        assert any("missing asset" in e for e in errs)

    def test_validation_catches_bad_ranges(self, home):
        chunk, scenes, words, candidates = self._setup()
        events = tl.build_visual_events(chunk, scenes, words, candidates=candidates)
        events[0]["source_end"] = events[0]["source_start"] - 1
        errs = tl.validate_timeline(chunk, events, words)
        assert any("source range" in e for e in errs)

    def test_monotonic_boundaries(self, home):
        chunk, scenes, words, candidates = self._setup(n_words=100, n_scenes=10)
        events = tl.build_visual_events(chunk, scenes, words, candidates=candidates)
        for i in range(1, len(events)):
            assert events[i]["timeline_start"] >= events[i - 1]["timeline_end"] - 0.05
