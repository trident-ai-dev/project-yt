"""Regression tests for the NVIDIA-demo-found bugs:

1. audio replacement failure left a DELETED file path in the mix →
   ffmpeg "No such file or directory" → whole project failed.
   (narration is the primary signal: drop the optional layer instead)
2. stock widen pass only relaxed resolution, not duration → clips
   trivially usable via timeline-trim were rejected → needless fallback
3. replacement loops re-reviewed the SAME rejected candidate (wasted
   LLM calls) → rejected ids now excluded
4. LLM made 7 tiny chapters out of a 33s narration → ~42 LLM calls;
   tiny chapters now merge (deterministic)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.pipeline import stages  # noqa: E402
from app.pipeline import plans  # noqa: E402


def _words(n: int, wps: float = 2.5) -> list[dict]:
    return [{"i": i, "word": f"w{i}", "start": i / wps,
             "end": i / wps + 1.0 / wps} for i in range(n)]


class TestDropAudioAsset:
    def test_music_dropped(self):
        assets = {"music": {"file": "/gone.mp3", "candidate_id": "m1"},
                  "ambience": None, "sfx": []}
        stages._drop_audio_asset(assets, {"category": "music",
                                          "spec": {"mood": "calm"}})
        assert assets["music"] is None

    def test_ambience_dropped(self):
        assets = {"music": None,
                  "ambience": {"file": "/gone.mp3"}, "sfx": []}
        stages._drop_audio_asset(assets, {"category": "ambience",
                                          "spec": {}})
        assert assets["ambience"] is None

    def test_sfx_dropped_by_kind_keeps_others(self):
        assets = {"music": None, "ambience": None,
                  "sfx": [{"kind": "whoosh", "file": "/gone.mp3"},
                          {"kind": "boom", "file": "/ok.mp3"}]}
        stages._drop_audio_asset(assets, {"category": "sfx",
                                          "spec": {"kind": "whoosh"}})
        assert [s["kind"] for s in assets["sfx"]] == ["boom"]


class TestPruneMissingAssets:
    def test_missing_music_ambience_dropped(self):
        assets = {"music": {"file": "/nope-music.mp3", "candidate_id": "m"},
                  "ambience": {"file": "/nope-amb.mp3", "candidate_id": "a"},
                  "sfx": []}
        pruned = stages._prune_missing_audio_assets(assets)
        assert assets["music"] is None and assets["ambience"] is None
        assert set(pruned) == {"music", "ambience"}

    def test_missing_sfx_dropped_existing_kept(self, tmp_path):
        ok = tmp_path / "ok.mp3"
        ok.write_bytes(b"x")
        assets = {"music": None, "ambience": None,
                  "sfx": [{"kind": "boom", "file": str(ok)},
                          {"kind": "whoosh", "file": "/nope-w.mp3"}]}
        pruned = stages._prune_missing_audio_assets(assets)
        assert [s["kind"] for s in assets["sfx"]] == ["boom"]
        assert any(p.startswith("sfx:") for p in pruned)

    def test_all_present_no_prune(self, tmp_path):
        ok = tmp_path / "ok.mp3"
        ok.write_bytes(b"x")
        assets = {"music": {"file": str(ok)}, "ambience": None,
                  "sfx": [{"kind": "boom", "file": str(ok)}]}
        assert stages._prune_missing_audio_assets(assets) == []


class TestSharedAudioFile:
    def test_shared_detected(self):
        entries = [{"key": "ambience", "file": "/x/760.mp3"},
                   {"key": "sfx:a", "file": "/x/760.mp3"},
                   {"key": "sfx:b", "file": "/x/other.mp3"}]
        assert stages._entry_file_shared(entries[0], entries) is True
        assert stages._entry_file_shared(entries[1], entries) is True
        assert stages._entry_file_shared(entries[2], entries) is False

    def test_no_file_not_shared(self):
        assert stages._entry_file_shared({"key": "x", "file": ""}, []) is False
        assert stages._entry_file_shared({"key": "x", "file": None}, []) is False


class TestChapterTinyMerge:
    def test_tiny_chapters_merge(self):
        words = _words(78)
        duration = float(words[-1]["end"])
        # 7 tiny chapters ~4.7s apart — like the nemotron output on 33s
        arc = [{"title": f"Part {i}", "start_s": i * 4.7,
                "end_s": min(i * 4.7 + 4.7, duration),
                "mood": "calm", "keywords": ["city"]}
               for i in range(7)]
        blueprint = {"chapter_arc": arc}
        chapters = plans.build_chapters({"inputs": {}}, blueprint,
                                        {"words": words, "duration": duration})
        assert len(chapters) < 3, f"expected merge, got {len(chapters)}"
        assert chapters[0]["index"] == 1
        assert chapters[0]["word_start"] == 0
        assert chapters[-1]["word_end"] == len(words) - 1
        # ids reindexed deterministically
        assert [c["id"] for c in chapters] == [f"ch{i + 1:03d}"
                                               for i in range(len(chapters))]

    def test_wide_chapters_untouched(self):
        words = _words(200)
        duration = float(words[-1]["end"])
        arc = [{"title": "A", "start_s": 0, "end_s": 30,
                "mood": "", "keywords": []},
               {"title": "B", "start_s": 40, "end_s": 70,
                "mood": "", "keywords": []}]
        chapters = plans.build_chapters({"inputs": {}}, {"chapter_arc": arc},
                                        {"words": words, "duration": duration})
        assert len(chapters) == 2

    def test_short_pause_between_long_chapters_preserved(self):
        """A 5s pause between two 30s chapters is normal structure —
        only PATHOLOGICALLY TINY chapters merge."""
        words = _words(200)
        duration = float(words[-1]["end"])
        arc = [{"title": "A", "start_s": 0, "end_s": 30,
                "mood": "", "keywords": []},
               {"title": "B", "start_s": 35, "end_s": 65,
                "mood": "", "keywords": []}]
        chapters = plans.build_chapters({"inputs": {}}, {"chapter_arc": arc},
                                        {"words": words, "duration": duration})
        assert len(chapters) == 2


class TestAudioNoReReview:
    def test_ambience_queries_carry_category_hint(self, monkeypatch, home):
        """Ambience mood texts must not resolve to a 2.5s whoosh SFX —
        the ambience category hint keeps the right candidates in the mix."""
        from app.mcp import select as mcp_select
        seen_queries: list[list] = []

        def fake_search(cat, queries, opts, pid):
            seen_queries.append(list(queries))
            raise RuntimeError("stop after first search")  # short-circuit

        monkeypatch.setattr(mcp_select, "parallel_search", fake_search)
        spec = {"category": "ambience",
                "mood": "wind between buildings at night",
                "keywords": ["city"], "min_duration": 10,
                "max_duration": 120}
        proj = {"id": "p1",
                "stats": {"downloads": 0, "downloads_bytes": 0,
                          "rejected_assets": 0}}
        with pytest.raises(RuntimeError, match="stop after"):
            mcp_select.acquire_audio(proj, spec, {}, skip_review=True)
        assert any("ambience" in q for q in seen_queries[0]), seen_queries

    def test_rejected_candidate_not_reviewed_twice(self, monkeypatch, home):
        """The SAME rejected candidate must never cost another LLM call."""
        from app.mcp import select as mcp_select
        cand = {"candidate_id": "clip_A", "source": "s", "title": "t",
                "keywords": ["x"], "tags": [], "duration": 5.0,
                "width": None, "height": None, "page_url": "",
                "direct_url": "", "author": "", "license": "",
                "type": "audio", "format": "mp3", "extra": {}}
        reviews = {"n": 0}

        def fake_search(cat, queries, opts, pid):
            return {"candidates": [dict(cand)], "searched": ["s1"],
                    "failed": [], "skipped": []}

        monkeypatch.setattr(mcp_select, "parallel_search", fake_search)

        def fake_download(proj, c, opts, requirements=None):
            return {"path": "/tmp/audio.mp3", "size_bytes": 10}

        monkeypatch.setattr(mcp_select, "_download_candidate", fake_download)

        def fake_review(proj, op_id, context):
            reviews["n"] += 1
            return {"approved": False, "reason": "does not fit"}

        monkeypatch.setattr(mcp_select, "_review", fake_review)

        spec = {"category": "sfx", "kind": "whoosh", "min_duration": 0.5,
                "max_duration": 30, "mood": None, "keywords": ["whoosh"]}
        proj = {"id": "p1",
                "stats": {"downloads": 0, "downloads_bytes": 0,
                          "rejected_assets": 0, "api_calls": 0,
                          "api_fallbacks": 0, "tokens_in": 0,
                          "tokens_out": 0, "llm_calls_saved": 0,
                          "saved_details": {}},
                "cleanup": {"temp_deleted": 0, "temp_bytes_freed": 0}}
        with pytest.raises(RuntimeError, match="no sfx candidates"):
            mcp_select.acquire_audio(proj, spec, {})
        assert reviews["n"] == 1, (
            f"same candidate reviewed {reviews['n']} times — wasted LLM calls")


class TestWidenRelaxesDuration:
    def test_long_clip_usable_after_widen(self, monkeypatch, home):
        """A clip longer than the scene's max_duration passes after widen
        (the timeline trims it) — no fallback needed."""
        from app.mcp import select as mcp_select
        cand = {"candidate_id": "clip_long", "source": "s", "title": "t",
                "keywords": ["city"], "tags": [], "duration": 40.0,
                "width": 1280, "height": 720, "page_url": "",
                "direct_url": "http://x/clip.mp4", "author": "",
                "license": "", "type": "video", "format": "mp4", "extra": {}}
        searches = {"n": 0}

        def fake_search(cat, queries, opts, pid):
            searches["n"] += 1
            return {"candidates": [dict(cand)], "searched": ["s1"],
                    "failed": [], "skipped": []}

        monkeypatch.setattr(mcp_select, "parallel_search", fake_search)
        downloads = {"n": 0}

        def fake_download(proj, c, opts, requirements=None):
            downloads["n"] += 1
            return {"path": "/tmp/clip.mp4", "size_bytes": 10}

        monkeypatch.setattr(mcp_select, "_download_candidate", fake_download)

        scene = {"id": "s0", "min_duration": 3, "max_duration": 8,
                 "keywords": ["city"], "visual_subject": "city",
                 "style": "cinematic"}
        proj = {"id": "p1",
                "stats": {"downloads": 0, "downloads_bytes": 0}}
        got, info, stats = mcp_select.acquire_footage_candidate(
            proj, scene, {"min_width": 640, "min_height": 360})
        assert got["candidate_id"] == "clip_long"
        assert downloads["n"] == 1
        # 8 → 20 → 44: the duration-widen pass accepts the 40s clip on the
        # third search instead of giving up (bounded, deterministic)
        assert searches["n"] == 3
