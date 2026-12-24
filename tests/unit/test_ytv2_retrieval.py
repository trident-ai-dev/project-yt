
import time

from ytv2 import retrieval
from ytv2 import media
from ytv2 import pipeline


def _cand(cid, title, source="pexels", kind="video", duration=8, width=1920, height=1080):
    return {
        "id": cid, "candidate_id": cid, "source": source,
        "scraper_id": "universal_stock", "category": "stock" if kind == "video" else kind,
        "type": "video" if kind == "video" else "audio",
        "title": title, "description": "", "keywords": [title],
        "tags": [], "duration": duration, "width": width, "height": height,
        "fps": 30, "sample_rate": 48000 if kind != "video" else None,
        "channels": 2 if kind != "video" else None,
        "bitrate_kbps": 192 if kind != "video" else None,
        "file_size": 8_000_000 if kind == "video" else None,
        "page_url": "https://example.com/" + cid,
        "direct_url": "https://example.com/" + cid,
        "rank": 0, "license": "test", "extra": {},
    }


def test_query_variants_are_bounded_and_style_aware():
    rows = retrieval._query_variants("old house hallway", "video", "cinematic")
    assert 1 <= len(rows) <= retrieval.VARIANT_LIMIT
    assert any("cinematic" in q.lower() for q in rows)
    assert len({q.lower() for q in rows}) == len(rows)


def test_audio_bonus_penalizes_vocals_and_rewards_instrumental_horror():
    vocal = _cand("v", "Dark Horror Song Vocals", kind="music")
    drone = _cand("d", "Dark Ambient Horror Drone Instrumental", kind="music")
    assert retrieval._audio_bonus(drone, "music", "horror") > retrieval._audio_bonus(vocal, "music", "horror")


def test_video_bonus_uses_horror_directive():
    a = _cand("a", "Empty hallway shadow silhouette", source="pexels")
    b = _cand("b", "Sunny travel vlog street", source="pexels")
    d = {"motif": "hallway", "threat_visibility": "hidden"}
    assert retrieval._video_bonus(a, "horror", d) > retrieval._video_bonus(b, "horror", d)


def test_merge_unique_removes_url_duplicates():
    a = _cand("a", "Door creak")
    b = dict(a)
    b["candidate_id"] = "b"
    b["id"] = "b"
    out = retrieval._merge_unique([a, b])
    assert [x["id"] for x in out] == ["a"]


def test_near_title_duplicate_filter_keeps_distinct_assets():
    a = _cand("a", "Dark hallway at night", source="pexels", duration=8)
    b = _cand("b", "Dark hallway at night", source="pexels", duration=8.4)
    c = _cand("c", "Basement door at night", source="pexels", duration=8)
    out = retrieval._drop_near_title_duplicates([a, b, c])
    assert [x["id"] for x in out] == ["a", "c"]


def test_director_uses_bounded_media_api_results_without_external_network(monkeypatch):
    retrieval.reset_runtime()
    calls = []
    def fake_variant(query, kind, budget_s=None, force_refresh=False):
        calls.append((query, kind, budget_s))
        return [{
            **_cand("api-" + str(len(calls)), query + " stock footage", source="pexels"),
            "url": f"https://videos.pexels.com/video-files/{len(calls)}/clip.mp4",
            "direct_url": f"https://videos.pexels.com/video-files/{len(calls)}/clip.mp4",
        }]
    monkeypatch.setattr(retrieval, "_search_variant", fake_variant)
    monkeypatch.setattr(retrieval, "_rank_rows", lambda rows, *a, **k: [
        {**row, "retrieval_model": "director-v1"} for row in rows
    ])
    monkeypatch.setattr(media, "video_search_intent", lambda query, **kwargs: query)
    monkeypatch.setattr(retrieval.god_healer, "recovery_queries",
                        lambda *a, **k: ["old house hallway stock footage"])
    rows = retrieval.search("old house hallway", "video", 5, style="horror")
    assert rows
    assert 1 <= len(calls) <= 2
    assert all(row.get("retrieval_model") == "director-v1" for row in rows)
    assert all(row.get("source") == "pexels" for row in rows)
    assert all(row.get("url", "").startswith("https://videos.pexels.com/") for row in rows)


def test_director_performs_only_one_bounded_recovery_api_query(monkeypatch):
    retrieval.reset_runtime()
    seen = []
    def fake_variant(query, kind, budget_s=None, force_refresh=False):
        seen.append((query, kind, budget_s))
        if query == "fallback house stock footage":
            return [{
                **_cand("fallback-house", "Fallback house stock footage", source="pixabay"),
                "url": "https://cdn.pixabay.com/video/house.mp4",
                "direct_url": "https://cdn.pixabay.com/video/house.mp4",
            }]
        return []
    monkeypatch.setattr(retrieval, "_search_variant", fake_variant)
    monkeypatch.setattr(retrieval, "_rank_rows", lambda rows, *a, **k: list(rows))
    monkeypatch.setattr(media, "video_search_intent", lambda query, **kwargs: query)
    monkeypatch.setattr(retrieval.god_healer, "recovery_queries",
                        lambda *a, **k: ["fallback house stock footage", "ignored second recovery"])
    rows = retrieval.search("extremely unusual impossible scene", "video", 5)
    assert rows and rows[0]["id"] == "fallback-house"
    assert len(seen) == 2
    assert seen[1][0] == "fallback house stock footage"


def test_media_search_is_facade(monkeypatch):
    called = {}

    def fake_search(q, kind, limit, **kwargs):
        called.update(q=q, kind=kind, limit=limit, kwargs=kwargs)
        return [{"id": "1"}]

    monkeypatch.setattr(retrieval, "search", fake_search)
    assert media.search("door", "video", 4, style="horror") == [{"id": "1"}]
    assert called["q"] == "door"
    assert called["kind"] == "video"
    assert called["limit"] == 4
    assert called["kwargs"]["style"] == "horror"


def test_retrieval_reset_clears_process_state(monkeypatch):
    retrieval._query_health["x"] = {"ok": 1, "empty": 2, "latency": 1}
    retrieval._memory_cache["x"] = (0, [])
    retrieval.reset_runtime()
    assert retrieval._query_health == {}
    assert retrieval._memory_cache == {}


def test_universal_source_zero_streak_recovers_after_success():
    from app.mcp import universal_source as us
    with us._ACTIVITY_LOCK:
        us._SOURCE_STATS["recover-test"] = {
            "calls": 3, "hits": 0, "errors": 3, "ms": 3000, "last": 0.0,
            "zero_streak": 3, "last_success": 0.0,
        }
    # Query-specific empty results are never a provider circuit signal.
    assert us._tripped("recover-test") is False
    with us._ACTIVITY_LOCK:
        us._SOURCE_STATS["recover-test"].update(
            {"calls": 4, "hits": 1, "zero_streak": 0, "last_success": 1.0})
    assert us._tripped("recover-test") is False
    with us._ACTIVITY_LOCK:
        us._SOURCE_STATS.pop("recover-test", None)


def test_universal_source_empty_result_circuit_is_scoped_by_media_kind():
    from app.mcp import universal_source as us
    with us._ACTIVITY_LOCK:
        us._SOURCE_STATS.pop("mixed-provider|music", None)
        us._SOURCE_STATS.pop("mixed-provider|sfx", None)
    for _ in range(3):
        us._record("mixed-provider", "music", "nonmatching music query", 0, 0.01)
    # Three empty phrases must not disable a catalog for music or other kinds.
    assert us._tripped("mixed-provider", kind="music") is False
    assert us._tripped("mixed-provider", kind="sfx") is False
    # Reopening a soft circuit does not erase hit/error totals or rate-limit data.
    cleared = us.reset_media_circuit("music")
    assert cleared >= 1
    assert us._tripped("mixed-provider", kind="music") is False
    assert us._SOURCE_STATS["mixed-provider|music"]["calls"] == 3
    with us._ACTIVITY_LOCK:
        us._SOURCE_STATS.pop("mixed-provider|music", None)
        us._SOURCE_STATS.pop("mixed-provider|sfx", None)


def test_universal_source_records_separate_stats_per_kind():
    from app.mcp import universal_source as us
    with us._ACTIVITY_LOCK:
        us._SOURCE_STATS.pop("shared-provider|music", None)
        us._SOURCE_STATS.pop("shared-provider|sfx", None)
    us._record("shared-provider", "music", "music query", 1, 0.02)
    us._record("shared-provider", "sfx", "sfx query", 0, 0.03)
    with us._ACTIVITY_LOCK:
        assert us._SOURCE_STATS["shared-provider|music"]["hits"] == 1
        assert us._SOURCE_STATS["shared-provider|sfx"]["hits"] == 0
    with us._ACTIVITY_LOCK:
        us._SOURCE_STATS.pop("shared-provider|music", None)
        us._SOURCE_STATS.pop("shared-provider|sfx", None)


def test_cached_rows_repair_legacy_url_schema(monkeypatch):
    retrieval.reset_runtime()
    monkeypatch.setattr(retrieval, "_memory_cache", {"k": (time.time(), [{"direct_url": "https://x.test/a", "page_url": "", "id": "a"}] )})
    monkeypatch.setattr(retrieval, "_load_cache", lambda: None)
    monkeypatch.setattr(retrieval, "_cache_key", lambda q, k: "k")
    rows = retrieval._get_cached("q", "video")
    assert rows[0]["url"] == "https://x.test/a"


def test_audio_selection_handles_unknown_duration_metadata():
    from ytv2.media import choose_audio
    cands = [
        {"id": "u", "source": "freesound", "title": "Dark Horror Ambient Drone Instrumental Background Music No Vocals", "duration": None, "retrieval_score": 20},
        {"id": "k", "source": "freesound", "title": "Dark Horror Ambient Drone Instrumental Background Music No Vocals", "duration": 180, "retrieval_score": 19},
    ]
    assert choose_audio(cands, 60, set(), True, "horror")["id"] == "k"


def test_pipeline_horror_search_key_order_matches_merge():
    spec = {"kind": "video", "query": "door", "query_variants": ["door", "door stock footage"]}
    rows = _cand("x", "Door stock footage")
    found = {("video", "door"): [rows], ("video", "door stock footage"): [rows]}
    merged = pipeline._merge_found(found, spec)
    assert [x["id"] for x in merged] == ["x"]


def test_truck_highway_passby_search_keeps_acoustic_subject_specific():
    query = "truck passing distant highway"
    variants = retrieval._sfx_query_variants(query)
    assert variants[0] == query
    assert any("semi truck passing on highway" in q for q in variants)
    assert any("truck pass by" in q or "truck whoosh" in q or "truck tire whoosh" in q for q in variants)
    assert pipeline._compact_search_key({"kind": "sfx", "query": query}) == ("sfx", "truck sound effect")


def test_search_timeout_has_strict_under_five_minute_cap():
    assert pipeline._adaptive_search_timeout(1379.08, 127, 300) == 182
    for duration, count, configured in ((877.584, 88, 300), (1800, 300, 900), (20, 4, 120)):
        timeout = pipeline._adaptive_search_timeout(duration, count, configured)
        assert 0 <= timeout <= 240


def test_query_scoped_sfx_is_not_reused_after_unique_pool_is_exhausted():
    candidate = {
        "id": "verified-truck-passby", "candidate_id": "verified-truck-passby",
        "source": "ytsearch", "title": "Semi Truck Passing Highway Sound Effect",
        "description": "Real field recording of a truck passing in the distance",
        "tags": ["truck", "highway", "passing", "sound effect"],
        "duration": 18.0,
        "url": "https://www.youtube.com/watch?v=realTruckPassby",
        "page_url": "https://www.youtube.com/watch?v=realTruckPassby",
    }
    assert media.choose_audio(
        [candidate], 2.0, {"verified-truck-passby"}, music=False,
        style="horror", allow_reuse=True,
        requested_query="truck passing distant highway",
    ) is None
    assert media.choose_audio(
        [candidate], 2.0, {"verified-truck-passby"}, music=True,
        style="horror", allow_reuse=True,
        requested_query="dark horror music instrumental",
    ) is None


def test_media_search_passes_explicit_budget_to_single_bounded_retrieval(monkeypatch):
    called = {}
    def full_search(*args, **kwargs):
        raise AssertionError("full multi-wave search must not be used when budget_s is provided")
    def bounded_search(query, kind, limit=8, **kwargs):
        called.update(query=query, kind=kind, limit=limit, kwargs=kwargs)
        return [{"id": "bounded-real-hit"}]
    monkeypatch.setattr(retrieval, "search", full_search)
    monkeypatch.setattr(retrieval, "search_bounded", bounded_search)
    rows = media.search("truck passing distant highway", "sfx", 10,
                        style="horror", budget_s=6.0)
    assert rows == [{"id": "bounded-real-hit"}]
    assert called["query"] == "truck passing distant highway"
    assert called["kwargs"]["budget_s"] == 6.0
    assert called["kwargs"]["style"] == "horror"


def test_sfx_match_score_rejects_generic_sound_effect_false_positive():
    from ytv2 import retrieval
    unrelated = {
        "id": "wrong-pneumatic-source", "source": "freesound",
        "title": "Garbage Truck Machine Compressed Air Pneumatic Sound Effect",
        "description": "Machine air brake and compressed air recording",
        "tags": ["truck", "air", "pneumatic", "machine"],
        "duration": 20.0, "url": "https://example.invalid/wrong-pneumatic.wav",
    }
    assert retrieval._sfx_match_score(unrelated, "spray cleaner sound") < 0.75
    assert media.choose_audio(
        [unrelated], 1.0, set(), music=False,
        requested_query="spray cleaner sound",
    ) is None


def test_sfx_match_score_requires_subject_and_action_for_highway_truck_passby():
    from ytv2 import retrieval
    correct = {
        "id": "real-truck-passby", "source": "freesound",
        "title": "Street Highway Trucks Cars Passing Distant",
        "description": "Field recording of heavy trucks passing on a highway",
        "tags": ["truck", "highway", "passing", "traffic"],
        "duration": 80.0, "url": "https://example.invalid/truck-passby.wav",
    }
    wrong_subject = {
        **correct, "id": "cars-passby-only",
        "title": "Cars Passing on Highway Distant Traffic",
        "description": "Cars and traffic passing by on a highway",
        "tags": ["cars", "highway", "passing", "traffic"],
    }
    query = "truck passing distant highway"
    assert retrieval._sfx_match_score(correct, query) >= 2.0
    assert retrieval._sfx_match_score(wrong_subject, query) < 0.75
    assert media.choose_audio([correct], 1.0, set(), music=False,
                              requested_query=query) is not None
    assert media.choose_audio([wrong_subject], 1.0, set(), music=False,
                              requested_query=query) is None


def test_search_recovery_queries_add_original_subject_and_bounded_catalog_variants():
    truck = pipeline._search_recovery_queries(
        "sfx", "truck sound effect",
        {"kind": "sfx", "query": "truck passing distant highway"}, "horror",
    )
    assert truck[0] == "truck passing distant highway"
    assert any("semi truck passing on highway" in q for q in truck)
    assert len(truck) <= 4
    spray = pipeline._search_recovery_queries(
        "sfx", "spray sound effect",
        {"kind": "sfx", "query": "spray cleaner sound"}, "horror",
    )
    assert spray[0] == "spray cleaner sound"
    assert any("spray bottle" in q or "spray" in q for q in spray)
    assert len(spray) <= 4


def test_search_recovery_queries_skip_optional_ambience_and_keep_music_real_queries():
    assert pipeline._search_recovery_queries(
        "ambience", "dark room tone ambience", {"kind": "ambience", "query": "dark room tone"}, "horror"
    ) == []
    music = pipeline._search_recovery_queries(
        "music", "dark ambient horror music soundtrack instrumental no vocals",
        {"kind": "music", "query": "dark ambient horror drone low tension", "duration": 1379.08}, "horror",
    )
    assert music and len(music) <= 4
    assert music[0] == "1 hour royalty free horror music instrumental no vocals"
    assert any("horror" in q or "ambient" in q or "drone" in q for q in music)
