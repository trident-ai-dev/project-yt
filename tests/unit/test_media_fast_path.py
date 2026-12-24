from __future__ import annotations

from app import config
from app.mcp import prerate
from app.mcp import select as sel
from app.mcp.universal_source import Hit, UniversalSource


def test_real_universal_sources_are_default_enabled():
    cfg = config.load()
    assert cfg["scrapers"]["stock"]["enabled"]["universal_stock"] is True
    assert cfg["scrapers"]["sfx"]["enabled"]["universal_sfx"] is True
    assert cfg["scrapers"]["music"]["enabled"]["universal_music"] is True
    assert cfg["scrapers"]["stock"]["enabled"].get("stock_synthetic", False) is False
    assert cfg["scrapers"]["sfx"]["enabled"].get("sfx_synthetic", False) is False
    assert cfg["scrapers"]["music"]["enabled"].get("music_synthetic", False) is False


def test_visual_style_gate_rejects_explicit_horror_mismatch():
    good = {"candidate_id": "good", "title": "dark eerie abandoned house at night",
            "description": "", "keywords": [], "tags": []}
    bad = {"candidate_id": "bad", "title": "happy kids comedy cartoon party",
           "description": "", "keywords": [], "tags": []}
    kept, rejected = prerate.visual_style_gate([good, bad], "horror")
    assert [c["candidate_id"] for c in kept] == ["good"]
    assert [c["candidate_id"] for c in rejected] == ["bad"]


def test_scene_queries_are_style_aware():
    q = sel._scene_queries({
        "visual_subject": "abandoned house",
        "keywords": ["door", "night", "fog"],
        "style": "horror",
    })
    assert q
    assert any("dark" in x and "eerie" in x for x in q)


def test_acquire_footage_does_not_call_post_download_review(monkeypatch):
    candidate = {
        "candidate": {
            "candidate_id": "c1",
            "direct_url": "https://example.test/c1.mp4",
            "source": "pexels",
            "prerate": {"approved": True, "reason": "pre-download"},
        },
        "file": "/tmp/c1.mp4",
        "stats": {},
    }
    monkeypatch.setattr(sel, "acquire_footage_candidate",
                        lambda *a, **k: (candidate["candidate"], {"path": candidate["file"]}, {}))
    monkeypatch.setattr(sel, "review_footage_batch",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("post-download review")))
    out = sel.acquire_footage({"id": "p"}, {"id": "s"}, {})
    assert out["prerated"] is True
    assert out["accepted_without_review"] is True


def test_find_uses_fast_then_broad_then_reach(monkeypatch):
    calls = []
    hit = Hit(url="https://example.test/a", source="fast", kind="video", title="a",
              width=1280, height=720, duration=8)
    src = UniversalSource.__new__(UniversalSource)
    src.workers = 4
    src.min_height = 720

    def fake_search_all(queries, kind, per_source, limit, broad=False, **kwargs):
        calls.append(("search", broad, tuple(queries)))
        return [hit] if not broad else [hit, Hit(
            url="https://example.test/b", source="broad", kind="video", title="b",
            width=1280, height=720, duration=8)]

    monkeypatch.setattr(src, "_search_all", fake_search_all)
    monkeypatch.setattr("app.mcp.reach.discover_candidates", lambda *a, **k: [])
    got = src.find("ocean waves", "video", limit=2, per_source=3, variants=1, expand=False)
    assert len(got) == 2
    assert calls[0][1] is False
    assert calls[1][1] is True


def test_search_extractor_discovery_includes_youtube(monkeypatch):
    class FakeIE:
        IE_NAME = "youtube:search"
        _SEARCH_KEY = "ytsearch"

    src = UniversalSource.__new__(UniversalSource)
    src._cached_search_extractors = None
    monkeypatch.setattr("yt_dlp.extractor.gen_extractor_classes",
                        lambda: [FakeIE])
    got = src._search_extractors()
    assert ("ytsearch", "youtube:search") in got
