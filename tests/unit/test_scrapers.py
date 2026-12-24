"""Scraper architecture tests: registry, parallel search, failure isolation,
normalization, dedup, ranking, selection + targeted replacement (spec §12-§17)."""
from __future__ import annotations

import os

from app.ids import new_project_id
from app import state
from app.mcp import (health_snapshot, list_scrapers, load_builtin_scrapers,
                     parallel_search)
from app.mcp import normalize as norm
from app.mcp import rank as rankmod
from app.mcp.base import BaseScraper, make_candidate
from app.mcp.registry import register
from app.media import ffmpeg


class BrokenScraper(BaseScraper):
    id = "test_broken"
    name = "Test Broken"
    category = "stock"

    def search(self, query, opts=None):
        raise RuntimeError("429 rate limited — simulated")


class EmptyScraper(BaseScraper):
    id = "test_empty"
    name = "Test Empty"
    category = "stock"

    def search(self, query, opts=None):
        return []


class TestRegistry:
    def test_register_and_list(self, home):
        load_builtin_scrapers()
        ids = {s.id for s in list_scrapers()}
        assert "stock_synthetic" in ids
        assert "sfx_synthetic" in ids
        assert "music_synthetic" in ids

    def test_duplicate_registration_raises(self, home):
        load_builtin_scrapers()
        try:
            register(list_scrapers("stock")[0])
            assert False, "should have raised"
        except ValueError:
            pass

    def test_health_snapshot_shape(self, home):
        load_builtin_scrapers()
        snap = health_snapshot()
        for cat in ("stock", "sfx", "music"):
            assert cat in snap
            for item in snap[cat]:
                assert item["status"] in ("unknown", "ok", "degraded", "broken")


class TestParallelSearch:
    def test_failure_isolation(self, home):
        load_builtin_scrapers()
        register(BrokenScraper())
        res = parallel_search("stock", ["ocean waves"], {"timeout_s": 15},
                              max_per_scraper=4, global_max=20)
        # synthetic scraper keeps working; broken one is recorded, not fatal
        assert "stock_synthetic" in res["searched"]
        assert len(res["candidates"]) > 0
        assert any(f["id"] == "test_broken" for f in res["failed"])
        snap = health_snapshot("stock")
        broken = [s for s in snap["stock"] if s["id"] == "test_broken"][0]
        assert broken["status"] in ("degraded", "broken")

    def test_parallel_returns_bounded(self, home):
        load_builtin_scrapers()
        res = parallel_search("stock", ["ocean"], {"timeout_s": 15},
                              max_per_scraper=3, global_max=5)
        assert len(res["candidates"]) <= 5


class TestNormalizeDedupFilter:
    def test_normalize_common_schema(self, home):
        raw = {"title": "Ocean Waves", "duration": 12.5, "width": 1920,
               "height": 1080, "direct_url": "https://x/y.mp4"}
        cand = norm.normalize(raw, "s", "stock", "x.com")
        for key in ("candidate_id", "scraper_id", "category", "title", "duration",
                    "width", "height", "aspect", "direct_url"):
            assert key in cand
        assert cand["aspect"] == round(1920 / 1080, 4)

    def test_dedup_identical_urls(self, home):
        a = make_candidate("c1", "s1", "stock", title="A", direct_url="https://x/a.mp4")
        b = make_candidate("c2", "s2", "stock", title="A", direct_url="https://x/a.mp4")
        c = make_candidate("c3", "s3", "stock", title="B", direct_url="https://x/b.mp4")
        kept, removed = norm.deduplicate([a, b, c])
        assert len(kept) == 2 and len(removed) == 1

    def test_dedup_same_title(self, home):
        a = make_candidate("c1", "s1", "stock", title="Ocean waves at dawn")
        b = make_candidate("c2", "s2", "stock", title="ocean waves at dawn")
        kept, removed = norm.deduplicate([a, b])
        assert len(kept) == 1 and len(removed) == 1

    def test_technical_filter(self, home):
        good = make_candidate("c1", "s", "stock", duration=10, width=1920,
                              height=1080, aspect=1920 / 1080)
        short = make_candidate("c2", "s", "stock", duration=1, width=1920, height=1080)
        small = make_candidate("c3", "s", "stock", duration=10, width=320, height=240)
        req = {"min_duration": 3, "max_duration": 30, "min_width": 640,
               "aspect": 16 / 9, "aspect_tolerance": 0.3}
        kept, rejected = norm.technical_filter([good, short, small], req)
        assert [c["candidate_id"] for c in kept] == ["c1"]
        assert len(rejected) == 2
        assert all("reject_reason" in r for r in rejected)


class TestRanking:
    def test_keyword_match_scores_higher(self, home):
        hit = make_candidate("c1", "s", "stock", title="Aerial ocean waves",
                             keywords=["ocean", "waves"], duration=10,
                             width=1920, height=1080)
        miss = make_candidate("c2", "s", "stock", title="City traffic at night",
                              keywords=["city", "traffic"], duration=10,
                              width=1920, height=1080)
        scene = {"keywords": ["ocean", "waves"], "visual_subject": "ocean",
                 "style": "cinematic", "min_duration": 5, "max_duration": 20}
        ranked = rankmod.rank([miss, hit], scene, top_n=2)
        assert ranked[0]["candidate_id"] == "c1"
        assert ranked[0]["rank_score"] > ranked[1]["rank_score"]

    def test_novelty_bonus(self, home):
        a = make_candidate("c1", "s", "stock", title="Ocean", keywords=["ocean"],
                           duration=10, width=1920, height=1080, direct_url="u1")
        b = make_candidate("c2", "s", "stock", title="Ocean 2", keywords=["ocean"],
                           duration=10, width=1920, height=1080, direct_url="u2")
        scene = {"keywords": ["ocean"], "visual_subject": "ocean", "style": "x",
                 "min_duration": 5, "max_duration": 20}
        ranked = rankmod.rank([a, b], scene, used_sources={"u1"}, top_n=2)
        assert ranked[0]["candidate_id"] == "c2"  # unused wins


class TestSelection:
    def test_acquire_and_download_only_selected(self, home):
        """Selection downloads exactly ONE file per scene."""
        load_builtin_scrapers()
        proj = state.new_project(new_project_id(), {
            "style": "cinematic", "width": 320, "height": 180, "fps": 24,
            "aspect_num": 16 / 9, "audio_name": "x", "audio_path": ""})
        from app.mcp import select as mcp_select
        scene = {"id": "ck01-00-s000", "index": 0, "intent": "Ocean waves",
                 "visual_subject": "ocean", "keywords": ["ocean", "waves"],
                 "style": "cinematic", "min_duration": 6, "max_duration": 20,
                 "word_start": 0, "word_end": 10}
        got = mcp_select.acquire_footage(proj, scene,
                                         {"width": 320, "height": 180, "fps": 24},
                                         used_sources=set())
        assert os.path.exists(got["file"])
        info = ffmpeg.probe(got["file"])
        assert info["video"] is not None
        assert got["stats"]["downloads"] == 1
        # only one file downloaded
        from app.paths import downloads_dir
        files = os.listdir(downloads_dir(proj["id"]))
        assert len(files) == 1

    def test_acquire_footage_has_no_post_download_review(self, home, monkeypatch):
        """Acceptance is complete before download; no second semantic review."""
        load_builtin_scrapers()
        proj = state.new_project(new_project_id(), {
            "style": "cinematic", "width": 320, "height": 180, "fps": 24,
            "aspect_num": 16 / 9, "audio_name": "x", "audio_path": ""})
        from app.mcp import select as mcp_select
        calls = {"n": 0}

        def forbidden_review(*args, **kwargs):
            calls["n"] += 1
            raise AssertionError("post-download review was called")

        monkeypatch.setattr(mcp_select, "_review", forbidden_review)
        scene = {"id": "ck01-00-s000", "index": 0, "intent": "City traffic",
                 "visual_subject": "city", "keywords": ["city", "traffic"],
                 "style": "cinematic", "min_duration": 6, "max_duration": 20,
                 "word_start": 0, "word_end": 10}
        got = mcp_select.acquire_footage(
            proj, scene, {"width": 320, "height": 180, "fps": 24},
            used_sources=set())
        assert calls["n"] == 0
        assert got["accepted_without_review"] is True
        assert os.path.exists(got["file"])

class TestAudioMCP:
    def test_sfx_and_music_acquire(self, home):
        load_builtin_scrapers()
        proj = state.new_project(new_project_id(), {
            "style": "cinematic", "width": 320, "height": 180, "fps": 24,
            "aspect_num": 16 / 9, "audio_name": "x", "audio_path": ""})
        from app.mcp import select as mcp_select
        sfx = mcp_select.acquire_audio(proj, {"category": "sfx", "kind": "boom",
                                              "keywords": ["boom"], "min_duration": 0.5,
                                              "max_duration": 10}, used_sources=set())
        assert os.path.exists(sfx["file"])
        info = ffmpeg.probe(sfx["file"])
        assert info["audio"] is not None
        music = mcp_select.acquire_audio(proj, {"category": "music", "mood": "epic",
                                                "keywords": ["epic"], "min_duration": 20,
                                                "max_duration": 120}, used_sources=set())
        assert os.path.exists(music["file"])
