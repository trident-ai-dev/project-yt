from app.mcp import universal_source as us


def test_empty_query_streak_does_not_disable_any_media_kind(monkeypatch):
    # A query miss only means that phrase was absent from that catalog; it is
    # never proof of a host restriction, for stock footage, SFX, or music.
    record = {"calls": 4, "hits": 0, "errors": 0, "ms": 100,
              "zero_streak": 4, "last": 0.0, "last_success": 0.0}
    for source, kind in (("pexels", "video"), ("mixkit", "video"),
                         ("freesound", "sfx"), ("soundcloud", "music")):
        monkeypatch.setitem(us._SOURCE_STATS, f"{source}|{kind}", dict(record))
        assert us._tripped(source, kind=kind) is False


def test_one_healthy_licensed_video_source_does_not_force_slow_broad_wave(monkeypatch):
    engine = us.UniversalSource(timeout=5, workers=4, min_height=720)
    rows = [us.Hit(
        url=f"https://videos.pexels.com/video-files/{i}/clip.mp4",
        source="pexels", kind="video",
        title=f"Dark woods cabin night shot {i}",
        description="A cabin among trees at night", tags=["dark woods", "cabin", "night"],
        width=1280, height=720, duration=8,
        license="Pexels License (free, no attribution)", origin=str(i),
    ) for i in range(8)]
    calls = []
    def fake_search_all(query, kind, per_source, limit, broad=False, **kwargs):
        calls.append(bool(broad))
        return list(rows)
    monkeypatch.setattr(engine, "_search_all", fake_search_all)
    monkeypatch.setattr(engine, "_enrich", lambda hits, kind, query, budget_s=None: hits)
    monkeypatch.setattr(engine, "_rank", lambda hits, kind: hits)
    monkeypatch.setattr(engine, "_resolve_top", lambda hits, kind: hits)
    monkeypatch.setattr(engine, "_search_extractors", lambda: [("ytsearch", "YouTube")])
    found = engine.find(
        "dark woods cabin night stock footage", kind="video", limit=10,
        variants=1, expand=False, use_reach=False, budget_s=5.0,
    )
    assert len(found) == 8
    assert calls == [False]
