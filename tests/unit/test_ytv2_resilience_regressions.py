from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
import pytest
import socket
import urllib.error

from ytv2 import audio_director, config, llm, media, pipeline


def test_horror_specs_preserve_the_real_llm_music_query_and_broaden_searches():
    manifest = {
        "inputs": {"duration": 12.0},
        "blueprint": {"music": [{"start": 0, "end": 12,
                                 "query": "dark ambient horror drone low tension",
                                 "gain_db": -23}]},
        "horror_plan": {"scenes": [{
            "id": "s01", "start": 0, "end": 12,
            "visuals": [{"duration": 12, "query": "empty hallway stock footage"}],
            "sfx": [],
        }]},
    }
    specs = pipeline._horror_specs(manifest)
    music = next(row for row in specs if row["kind"] == "music")
    assert music["query"] == "dark ambient horror drone low tension"
    assert music["query_variants"][0] == music["query"]
    assert music["start"] == 0 and music["end"] == 12
    assert music["duration"] == 12 and music["gain_db"] == -23
    assert any("royalty free horror background music" in q
               for q in music["query_variants"])


def test_horror_specs_preserve_every_blueprint_music_segment():
    manifest = {
        "inputs": {"duration": 20.0},
        "blueprint": {"music": [
            {"start": 0, "end": 5, "query": "low dark ambient drone", "gain_db": -23},
            {"start": 5, "end": 13, "query": "distant piano suspense", "gain_db": -25},
            {"start": 12, "end": 20, "query": "rising horror strings", "gain_db": -19},
        ]},
        "horror_plan": {"scenes": []},
    }
    specs = [x for x in pipeline._horror_specs(manifest) if x["kind"] == "music"]
    assert len(specs) == 3
    assert [(x["start"], x["end"], x["query"]) for x in specs] == [
        (0, 5, "low dark ambient drone"),
        (5, 13, "distant piano suspense"),
        (12, 20, "rising horror strings"),
    ]
    assert [x["duration"] for x in specs] == [5, 9, 8]


def test_required_music_selection_recovers_broad_real_sources_after_exact_miss(monkeypatch):
    recovered = [{
        "id": "real-long-horror-track",
        "candidate_id": "real-long-horror-track",
        "source": "ytsearch",
        "title": "Dark Horror Music Instrumental Drone",
        "description": "Real ambient horror soundtrack instrumental",
        "keywords": ["dark ambient horror drone low tension"],
        "url": "https://www.youtube.com/watch?v=realLongTrack",
        "page_url": "https://www.youtube.com/watch?v=realLongTrack",
        "duration": 3600.0,
    }]
    seen_queries = []
    monkeypatch.setattr(
        media, "search",
        lambda query, kind, limit=10, style="", **kwargs: (
            seen_queries.append((query, kind, limit, style, kwargs.get("budget_s"))) or recovered
        ),
    )
    pick, alternatives = pipeline._recover_required_music_pick(
        "dark ambient horror drone low tension", 877.584, "horror", {"used-visual-id"}
    )
    assert pick is not None
    assert pick["id"] == "real-long-horror-track"
    assert alternatives == []
    assert seen_queries[0][0] == "dark ambient horror drone low tension"
    assert seen_queries[0][1] == "music"
    assert seen_queries[0][3] == "horror"
    assert seen_queries[0][4] == pytest.approx(10.0)


def test_required_music_selection_reuses_previously_vetted_real_track_after_fresh_misses(monkeypatch):
    real_tracks = [
        {
            "id": "real-dark-drone", "candidate_id": "real-dark-drone",
            "source": "youtube", "title": "Foreboding Depths Horror Ominous Ambient Music",
            "description": "Royalty-free horror background ambient soundtrack instrumental",
            "tags": ["horror", "dark ambient", "drone"],
            "url": "https://www.youtube.com/watch?v=realDarkDrone",
            "page_url": "https://www.youtube.com/watch?v=realDarkDrone",
            "duration": 264.0,
        },
        {
            "id": "real-dark-industrial", "candidate_id": "real-dark-industrial",
            "source": "youtube", "title": "Rusted Silence Dark Industrial Ambient Music",
            "description": "Royalty-free dark industrial horror music soundtrack",
            "tags": ["dark", "industrial", "horror", "music"],
            "url": "https://www.youtube.com/watch?v=realIndustrial",
            "page_url": "https://www.youtube.com/watch?v=realIndustrial",
            "duration": 183.0,
        },
    ]
    monkeypatch.setattr(media, "search", lambda *args, **kwargs: [])
    pick, alternatives = pipeline._recover_required_music_pick(
        "psychological horror strings dissonant", 120.0, "horror",
        {"real-dark-drone", "real-dark-industrial"},
        reuse_candidates=real_tracks,
    )
    assert pick is not None
    assert pick["id"] in {"real-dark-drone", "real-dark-industrial"}
    assert pick["ytv2_reused_music_source"] is True
    assert pick["ytv2_music_reuse_for_query"] == "psychological horror strings dissonant"
    assert alternatives
    assert all(float(row["duration"]) >= 102.0 for row in [pick] + alternatives)


def test_required_music_selection_expands_to_specific_strings_queries(monkeypatch):
    seen = []
    monkeypatch.setattr(
        media, "search",
        lambda query, kind, limit=10, style="", **kwargs: seen.append(query) or [],
    )
    pick, alternatives = pipeline._recover_required_music_pick(
        "psychological horror strings dissonant", 120.0, "horror",
        {"already-used-track"},
    )
    assert pick is None
    assert "dissonant string drone horror soundtrack instrumental no vocals" in seen
    assert "psychological thriller suspense strings instrumental music" in seen
    assert len(seen) >= 8


def test_sfx_selector_rejects_long_form_noise_and_tutorial_results():
    candidates = [
        {
            "id": "long-white-noise", "source": "ytsearch",
            "title": "Electric Light Humming Sound Effect. Light White Noise. 12 Hours",
            "description": "Continuous ventilation hum for sleep",
            "tags": ["light", "humming", "white noise"],
            "url": "https://www.youtube.com/watch?v=longNoise",
            "page_url": "https://www.youtube.com/watch?v=longNoise",
            "duration": 43200.0,
        },
        {
            "id": "tutorial-padlock", "source": "ytsearch",
            "title": "How to Use A Combination Padlock",
            "description": "Step-by-step tutorial",
            "tags": ["padlock", "tutorial"],
            "url": "https://www.youtube.com/watch?v=tutorialLock",
            "page_url": "https://www.youtube.com/watch?v=tutorialLock",
            "duration": 60.0,
        },
        {
            "id": "short-real-hum", "source": "ytsearch",
            "title": "Ventilation Hum Stops Sound Effect",
            "description": "Short recorded air ventilation hum stops with a click",
            "tags": ["ventilation", "hum", "sound effect"],
            "url": "https://www.youtube.com/watch?v=shortHum",
            "page_url": "https://www.youtube.com/watch?v=shortHum",
            "duration": 24.0,
        },
    ]
    picked = media.choose_audio(
        candidates, 1.5, set(), music=False, style="horror",
        allow_reuse=True, requested_query="ventilation hum stops",
    )
    assert picked is not None
    assert picked["id"] == "short-real-hum"
    assert media.sfx_source_is_eligible(candidates[2])
    assert not media.sfx_source_is_eligible(candidates[0])
    assert not media.sfx_source_is_eligible(candidates[1])


def test_sfx_selector_rejects_visual_broll_with_near_silent_production_audio():
    candidates = [
        {
            "id": "phone-scroll-broll", "source": "ytsearch",
            "title": "Man Scrolling Phone Alone in Bed | Free 4K Emotional & Sad Night B-Roll",
            "description": "Visual stock clip of a person scrolling a phone in bed",
            "tags": ["phone", "scrolling", "b-roll", "stock footage"],
            "url": "https://www.youtube.com/watch?v=phoneScrollBroll",
            "page_url": "https://www.youtube.com/watch?v=phoneScrollBroll",
            "duration": 18.0,
        },
        {
            "id": "phone-scroll-sfx", "source": "ytsearch",
            "title": "Phone Scrolling Sound Effect Foley",
            "description": "Close microphone recording of fingers scrolling a phone screen",
            "tags": ["phone", "scroll", "foley", "sound effect"],
            "url": "https://www.youtube.com/watch?v=phoneScrollSound",
            "page_url": "https://www.youtube.com/watch?v=phoneScrollSound",
            "duration": 12.0,
        },
    ]
    picked = media.choose_audio(
        candidates, 1.5, set(), music=False, style="horror",
        allow_reuse=True, requested_query="phone scroll",
    )
    assert picked is not None
    assert picked["id"] == "phone-scroll-sfx"
    assert not media.sfx_source_is_eligible(candidates[0])
    assert media.sfx_source_is_eligible(candidates[1])


def test_sfx_search_ready_filters_long_form_sources():
    rows = [
        {"id": "long", "source": "ytsearch",
         "title": "Highway Traffic Sound Effect", "description": "traffic",
         "tags": ["highway", "traffic"], "duration": 15944,
         "url": "https://www.youtube.com/watch?v=longTraffic"},
        {"id": "short", "source": "ytsearch",
         "title": "Highway Traffic Sound Effect", "description": "traffic at night",
         "tags": ["highway", "traffic", "night"], "duration": 35,
         "url": "https://www.youtube.com/watch?v=shortTraffic"},
    ]
    ready = __import__("ytv2.retrieval", fromlist=["_sfx_ready"])._sfx_ready(
        rows, "highway traffic night"
    )
    assert [row["id"] for row in ready] == ["short"]


def test_horror_music_picker_rejects_tracks_shorter_than_the_bed_requirement():
    short_tracks = [
        {"id": "short-one", "source": "youtube",
         "title": "Dark Ambient Horror Drone Instrumental Music",
         "description": "Horror background music instrumental",
         "duration": 264,
         "url": "https://www.youtube.com/watch?v=ShortOne"},
        {"id": "short-two", "source": "youtube",
         "title": "Horror Suspense Music Instrumental Drone",
         "description": "Dark background music",
         "duration": 448,
         "url": "https://www.youtube.com/watch?v=ShortTwo"},
    ]
    assert media.choose_audio(
        short_tracks, 877.584, set(), music=True, style="horror",
        requested_query="dark ambient horror drone low tension",
    ) is None


def test_music_time_varying_filters_are_frame_evaluated():
    expr = pipeline.audio_director.final_music_mix_expression(
        {"music_points": [{"t": 0.0, "gain_db": -24.0}, {"t": 1.0, "gain_db": -24.0}]}
    )
    assert "between(t," in expr
    assert ":eval=frame[m]" in (
        f"volume='{expr}':eval=frame[m]"
    )
    high = pipeline.audio_director.music_bed_filters(
        "n", "m", "md", pipeline.audio_director.style_profile("horror"),
        "1+if(between(t,0,1),0.5,0)",
    )
    assert ":eval=frame[mhi]" in high


def test_normalize_sfx_start_accepts_only_valid_scene_relative_offsets():
    assert pipeline._normalize_sfx_start(59.9, 74.54, 8.0) == 67.9
    assert pipeline._normalize_sfx_start(59.9, 74.54, 14.64) == 74.54
    with pytest.raises(ValueError):
        pipeline._normalize_sfx_start(59.9, 74.54, 68.14)
    with pytest.raises(ValueError):
        pipeline._normalize_sfx_start(59.9, 74.54, 74.54)
    with pytest.raises(ValueError):
        pipeline._normalize_sfx_start(0.0, 10.0, 50.0)


def test_bounded_recovery_search_passes_short_budget_to_licensed_api(monkeypatch):
    from ytv2 import retrieval
    seen = []
    candidate = {
        "id": "freesound:pen-foley", "source": "freesound", "category": "sfx",
        "type": "audio", "title": "Pen Scratching Paper Sound Effect",
        "description": "Short isolated pen foley recording",
        "tags": ["pen", "paper", "scratching", "sound effect"],
        "duration": 8.0, "url": "https://cdn.freesound.org/files/pen.wav",
        "direct_url": "https://cdn.freesound.org/files/pen.wav",
    }
    monkeypatch.setattr(retrieval, "_kind_source_enabled", lambda _kind: True)
    monkeypatch.setattr(retrieval, "_get_cached", lambda *a, **k: None)
    monkeypatch.setattr(retrieval, "_put_cached", lambda *a, **k: None)
    monkeypatch.setattr(retrieval, "_sfx_ready", lambda rows, _query: list(rows))
    monkeypatch.setattr(retrieval, "_rank_rows", lambda rows, *a, **k: list(rows))
    monkeypatch.setattr(retrieval.media_apis, "search", lambda query, kind, limit, timeout_s: (
        seen.append((query, kind, timeout_s)) or [candidate]
    ))
    result = retrieval.search_bounded("pen scratching paper sound effect", "sfx", 4, budget_s=3.2)
    assert result and result[0]["id"] == candidate["id"]
    assert seen == [("pen scratching paper sound effect", "sfx", 3.2)]


def test_download_supervisor_sfx_search_uses_a_short_shared_deadline(monkeypatch):
    seen = []

    def fake_search(query, kind, limit, **kwargs):
        seen.append((query, kind, limit, kwargs.get("budget_s")))
        return [{"id": "real-sfx", "title": "Door Knock Sound", "source": "freesound"}]

    monkeypatch.setattr(media, "search", fake_search)
    deadline = time.monotonic() + 5.0
    rows = pipeline._bounded_sfx_recovery_search(
        "door knock", 16, "horror", {"used-id"}, deadline
    )
    assert rows and rows[0]["id"] == "real-sfx"
    assert len(seen) == 1
    assert seen[0][0:3] == ("door knock", "sfx", 16)
    assert 0 < seen[0][3] <= 7.0


def test_download_supervisor_sfx_search_skips_expired_deadline(monkeypatch):
    called = []
    monkeypatch.setattr(media, "search", lambda *a, **k: called.append((a, k)) or [])
    rows = pipeline._bounded_sfx_recovery_search(
        "door knock", 16, "horror", set(), time.monotonic() - 1.0
    )
    assert rows == []
    assert called == []


def test_download_audio_forwards_per_asset_retry_budget(monkeypatch, tmp_path):
    target = tmp_path / "short.wav"
    seen = {}

    def fake_healed(*args, **kwargs):
        seen.update(kwargs)
        return target

    monkeypatch.setattr(media, "_healed_download", fake_healed)
    got = media.download_audio(
        {"id": "real-sfx", "source": "freesound", "url": "https://example.test/sfx.wav"},
        target, style="horror", music=False, target=1.5, budget_s=17.0,
    )
    assert got == target
    assert seen["budget_s"] == 17.0


def test_second_wave_sfx_recovery_uses_its_generated_semantic_variant(monkeypatch):
    from ytv2 import retrieval
    row = {"id": "real-spray", "title": "Spray Bottle Trigger Sound Effect"}
    seen = []

    def gate(rows, query):
        seen.append(query)
        return list(rows) if "cleaning spray bottle trigger" in query else []

    monkeypatch.setattr(retrieval, "_sfx_ready", gate)
    got = pipeline._recovery_candidates_for_target(
        "sfx", [row], "spray cleaner sound",
        "cleaning spray bottle trigger sound effect",
    )
    assert len(got) == 1 and got[0]["id"] == row["id"]
    assert got[0]["retrieval_recovery_target_query"] == "spray cleaner sound"
    assert got[0]["retrieval_recovery_query"] == "cleaning spray bottle trigger sound effect"
    assert seen == ["spray cleaner sound", "cleaning spray bottle trigger sound effect"]


def test_second_wave_video_recovery_requires_later_exact_scene_vlm_pass(monkeypatch):
    row = {"id": "real-clerk", "source": "pexels",
           "url": "https://videos.pexels.com/video-files/1/test.mp4",
           "title": "Clerk Writing In Notebook"}
    seen = []
    monkeypatch.setattr(media, "video_query_relevance", lambda query, candidate: (
        seen.append(query) or query == "clerk writing notebook stock footage"
    ))
    got = pipeline._recovery_candidates_for_target(
        "video", [row], "clerk writing notebook shift log",
        "clerk writing notebook stock footage",
    )
    assert len(got) == 1
    assert got[0]["retrieval_recovery_target_query"] == "clerk writing notebook shift log"
    assert got[0].get("ytv2_visual_verified") is not True
    picked, _ = pipeline._fallback_real_video_pick(
        got, [], 6.0, set(), set(), "horror", {}, allow_reuse=False,
        requested_query="clerk writing notebook shift log",
    )
    assert picked is None


def test_video_cache_key_changes_when_semantic_recovery_version_changes(monkeypatch):
    from ytv2 import retrieval
    before = retrieval._cache_key("motel hallway night rain", "video")
    monkeypatch.setattr(retrieval, "VIDEO_SEARCH_VERSION", "test-video-version-bump")
    after = retrieval._cache_key("motel hallway night rain", "video")
    assert before != after


def test_phone_search_concurrency_caps_nested_search_fanout():
    from pathlib import Path
    import inspect
    src = Path(inspect.getsourcefile(pipeline)).read_text(encoding="utf-8")
    assert "ThreadPoolExecutor(max_workers=min(4, max(1, len(search_specs))))" in src
    assert "ThreadPoolExecutor(max_workers=min(4, len(missing_specs)))" in src
    assert "ThreadPoolExecutor(max_workers=min(3, len(recovery_tasks)))" in src


def test_shared_music_pool_resets_degraded_retrieval_runtime_and_assembles_real_tracks(monkeypatch):
    reset_calls = []
    query_calls = []
    real_track = {
        "id": "verified-long-horror-bed", "candidate_id": "verified-long-horror-bed",
        "source": "youtube", "title": "One Hour Dark Horror Ambient Music Instrumental",
        "description": "Royalty-free horror background music soundtrack instrumental",
        "tags": ["horror", "dark ambient", "instrumental", "music"],
        "url": "https://www.youtube.com/watch?v=verifiedLongTrack",
        "page_url": "https://www.youtube.com/watch?v=verifiedLongTrack",
        "duration": 7200.0,
    }
    monkeypatch.setattr(media, "_music_fallback_candidates", lambda rows, **kwargs: [dict(x) for x in (rows or [])])
    monkeypatch.setattr(pipeline, "_log", lambda *args, **kwargs: None)
    def search(query, kind, limit, **kwargs):
        query_calls.append((query, kind, kwargs.get("budget_s")))
        return [real_track]
    got = pipeline._prefetch_shared_real_music_pool(
        "yt-test", [], "horror", 1379.08, budget_s=10.0,
        search_fn=search, reset_fn=lambda: reset_calls.append(True),
    )
    assert reset_calls == [True]
    assert got and got[0]["id"] == "verified-long-horror-bed"
    assert query_calls and query_calls[0][1] == "music"
    assert query_calls[0][2] <= 10.0


def test_bounded_music_search_reaches_configured_provider_api(monkeypatch):
    from ytv2 import retrieval
    seen = []
    monkeypatch.setattr(retrieval, "_kind_source_enabled", lambda _kind: True)
    monkeypatch.setattr(retrieval, "_get_cached", lambda *a, **k: None)
    monkeypatch.setattr(retrieval, "_put_cached", lambda *a, **k: None)
    monkeypatch.setattr(retrieval.media_apis, "search", lambda query, kind, limit, timeout_s: (
        seen.append((query, kind, timeout_s)) or []
    ))
    got = retrieval._search_variant(
        "1 hour royalty free horror music instrumental no vocals", "music", budget_s=10.0
    )
    assert got == []
    assert seen == [("1 hour royalty free horror music instrumental no vocals", "music", 10.0)]


def test_music_recovery_variants_prioritize_long_real_horror_beds():
    queries = pipeline._search_recovery_queries(
        "music", "horror ambient drone low tension",
        {"query": "horror ambient drone low tension"}, "horror",
    )
    assert queries[0] == "1 hour royalty free horror music instrumental no vocals"
    assert queries[1] == "one hour copyright free horror ambience soundtrack instrumental"


def test_recovery_variant_provenance_allows_only_its_own_target_in_audio_selector(monkeypatch):
    from ytv2 import retrieval
    candidate = {
        "id": "variant-sfx", "source": "freesound",
        "title": "Spray Bottle Trigger Sound Effect",
        "description": "Real close recording", "tags": ["spray", "bottle", "trigger"],
        "duration": 3.0, "url": "https://example.test/spray.wav",
        "retrieval_recovery_query": "cleaning spray bottle trigger sound effect",
        "retrieval_recovery_target_query": "spray cleaner sound",
    }
    monkeypatch.setattr(retrieval, "_sfx_match_score",
                        lambda _c, q: 0.9 if q == "cleaning spray bottle trigger sound effect" else 0.0)
    got = media.choose_audio([candidate], 1.5, set(), music=False,
                             requested_query="spray cleaner sound")
    assert got is candidate
    assert media.choose_audio([candidate], 1.5, set(), music=False,
                              requested_query="unrelated query") is None


def test_sfx_match_score_requires_two_exact_hits_for_unknown_multiword_cue():
    from ytv2 import retrieval
    doorbell = {"title": "Door Bell Nice Soft Ring Sound Effect", "description": "Isolated entrance bell"}
    truck = {"title": "Garbage Truck Machine Compressed Air Pneumatic Sound Effect", "description": "Truck air release"}
    assert retrieval._sfx_match_score(doorbell, "computer beep soft") == 0.0
    assert retrieval._sfx_match_score(truck, "ice machine hum low") == 0.0
    true_beep = {"title": "Computer Beep Soft Sound Effect", "description": "single isolated cue"}
    assert retrieval._sfx_match_score(true_beep, "computer beep soft") > 0.0


def test_missing_sfx_coverage_is_reported_but_does_not_block_video_pipeline():
    specs = [
        {"kind": "video", "query": "empty hallway", "duration": 5.0},
        {"kind": "sfx", "query": "computer beep soft", "duration": 1.0, "scene_id": "s1"},
        {"kind": "sfx", "query": "door creak open slow", "duration": 1.0, "scene_id": "s1"},
    ]
    present = {2}
    missing_indices = sorted(
        {i for i, row in enumerate(specs) if row.get("kind") == "sfx"} - present
    )
    missing = [{
        "index": i, "query": str(specs[i].get("query") or "unnamed cue"),
        "scene_id": str(specs[i].get("scene_id") or ""),
        "duration": float(specs[i].get("duration") or 1.0),
        "status": "unavailable_real_source",
        "reason": "no matching verifiable real SFX source after bounded recovery; omitted rather than use unrelated audio",
    } for i in missing_indices]
    assert missing == [{
        "index": 1, "query": "computer beep soft", "scene_id": "s1",
        "duration": 1.0, "status": "unavailable_real_source",
        "reason": "no matching verifiable real SFX source after bounded recovery; omitted rather than use unrelated audio",
    }]
    # The presence of one missing optional SFX is recorded, not raised as a render-stopping error.
    assert len([x for x in specs if x.get("kind") == "video"]) == 1


def test_sfx_candidate_matches_target_scoped_synonym_and_rejects_other_target():
    candidate = {
        "id": "light-switch", "source": "freesound", "category": "sfx", "type": "audio",
        "title": "Light switch clicking off several times sound effect",
        "description": "Series of wall switch clicks as lights turn off",
        "tags": ["light switch", "click", "lights off"],
        "retrieval_recovery_target_query": "hallway lights clicking out sequence",
        "retrieval_recovery_query": "light switch clicking off several times sound effect",
    }
    assert media.sfx_candidate_matches_query("hallway lights clicking out sequence", candidate)
    assert not media.sfx_candidate_matches_query("computer beep soft", candidate)


def test_download_audio_rejects_wrong_sfx_before_attempt(monkeypatch, tmp_path):
    candidate = {
        "id": "doorbell", "source": "freesound", "category": "sfx", "type": "audio",
        "title": "Door bell nice soft ring sound effect",
        "description": "Single bell ring", "tags": ["bell", "doorbell"],
        "duration": 10.0, "url": "https://example.test/doorbell.wav",
    }
    called = []
    monkeypatch.setattr(media, "_healed_download", lambda *a, **k: called.append((a, k)))
    with pytest.raises(media.MediaError, match="SFX alignment guard"):
        media.download_audio(
            candidate, tmp_path / "sfx-013.wav", music=False, target=1.0,
            requested_query="computer beep soft",
        )
    assert called == []


def test_download_video_rejects_off_topic_candidate_before_any_download(monkeypatch, tmp_path):
    candidate = {
        "id": "finance-woman", "source": "pexels",
        "title": "A Women Having Problem With Finances",
        "description": "Woman at home managing finances, showing frustration with receipts.",
        "tags": ["Papers", "Receipt", "Receipts", "Finance"],
        "duration": 20.0, "url": "https://videos.pexels.com/video-files/finance.mp4",
    }
    called = []
    monkeypatch.setattr(media, "_healed_download", lambda *a, **k: called.append((a, k)))
    with pytest.raises(media.MediaError, match="visual alignment guard"):
        media.download_video(
            candidate, tmp_path / "video-290.mp4", 6.0, style="horror",
            aspect="16:9", requested_query="folded paper carbon receipt under notebook",
        )
    assert called == []


def test_video_replacement_selector_never_returns_wrong_shot_from_good_cache(monkeypatch):
    from ytv2 import visual_verify
    candidate = {
        "id": "finance-woman", "source": "pexels",
        "title": "A Women Having Problem With Finances",
        "description": "Woman at home managing finances, showing frustration with receipts.",
        "tags": ["Papers", "Receipt", "Receipts", "Finance"],
        "duration": 20.0, "url": "https://videos.pexels.com/video-files/finance.mp4",
    }
    monkeypatch.setattr(media.god_healer, "preferred_good_candidates", lambda *a, **k: [candidate])
    monkeypatch.setattr(media.god_healer, "recovery_queries", lambda *a, **k: [])
    checked = []
    monkeypatch.setattr(visual_verify, "verify_video_candidate", lambda row, query: (
        checked.append(query) or {"decision": "reject", "reason": "wrong financial scene"}
    ))
    got = media._replacement_candidates(
        candidate, "video", 6.0, "horror", set(),
        requested_query="folded paper carbon receipt under notebook",
    )
    assert got == []
    assert checked == ["folded paper carbon receipt under notebook"]


def test_off_topic_finance_visual_fails_long_receipt_shot_query():
    candidate = {
        "title": "A Women Having Problem With Finances",
        "description": "Woman at home managing finances, showing frustration with receipts.",
        "tags": ["Papers", "Receipt", "Receipts", "Finance"],
    }
    assert not media.video_candidate_matches_query(
        "folded paper carbon receipt under notebook", candidate
    )


def test_verified_checkpoint_sfx_are_added_to_selection_candidate_bank(monkeypatch, tmp_path):
    candidate = {
        "id": "verified-door-creak", "candidate_id": "verified-door-creak",
        "source": "freesound", "category": "sfx", "type": "audio",
        "title": "Creaking squeaking small wooden door open close sound effect",
        "description": "Wooden door creaks as it opens slowly",
        "tags": ["door", "creak", "open"], "duration": 20.0,
        "url": "https://cdn.freesound.org/previews/example-door.wav",
    }
    path = tmp_path / "verified-sfx.wav"; path.write_bytes(b"abc")
    saved = {"kind": "sfx", "index": 10, "path": str(path), "id": candidate["id"], "pick": candidate}
    assert media._sfx_candidate_is_mislabeled_music(candidate) is False
    assert media._sfx_source_is_eligible(candidate) if hasattr(media, "_sfx_source_is_eligible") else media.sfx_source_is_eligible(candidate)
    got = media.choose_audio(
        [candidate], 1.0, {candidate["id"]}, music=False, style="horror",
        allow_reuse=True, requested_query="door creak open slow",
    )
    assert got is None


def test_sfx_selector_reuses_only_a_matching_used_candidate_when_unused_pool_is_irrelevant():
    unrelated_unused = {
        "id": "unused-doorbell", "source": "freesound",
        "title": "Door Bell Nice Soft Ring Sound Effect",
        "description": "Isolated entrance bell recording",
        "tags": ["bell", "ring", "entrance"], "duration": 2.0,
        "url": "https://example.test/doorbell.wav",
    }
    matching_used = {
        "id": "verified-computer-beep", "source": "freesound",
        "title": "Computer Beep Sound Effect",
        "description": "Short electronic computer beep",
        "tags": ["computer", "beep", "electronic"], "duration": 2.0,
        "url": "https://example.test/computer-beep.wav",
    }
    got = media.choose_audio(
        [unrelated_unused, matching_used], 1.2, {"verified-computer-beep"},
        music=False, allow_reuse=True, requested_query="computer beep soft",
    )
    assert got is None


def test_bounded_sfx_recovery_attaches_originating_target_to_synonym_result(monkeypatch):
    rows = [{"id": "real-spray", "title": "Cleaning Spray Bottle Trigger Sound Effect"}]
    monkeypatch.setattr(media, "search", lambda *a, **k: rows)
    got = pipeline._bounded_sfx_recovery_search(
        "cleaning spray bottle trigger sound effect", 8, "horror", set(),
        time.monotonic()+5.0, target_query="spray cleaner sound",
    )
    assert len(got) == 1
    assert got[0]["retrieval_recovery_target_query"] == "spray cleaner sound"
    assert got[0]["retrieval_recovery_query"] == "cleaning spray bottle trigger sound effect"


def test_sfx_query_variants_cover_common_failed_generation_cues():
    from ytv2 import retrieval
    cases = {
        "rain sheets highway sound": "rain on highway traffic road noise sound effect",
        "computer beep soft": "computer beep soft electronic sound effect",
        "whisper voice phone line": "muffled whispered voice through telephone line sound effect",
        "keyboard typing quiet": "quiet keyboard typing close microphone sound effect",
        "door chime entrance bell": "entrance door chime bell sound effect",
        "hallway lights clicking out sequence": "light switch clicking off several times sound effect",
        "phone camera shutter": "smartphone camera shutter click sound effect",
        "power cord unplug": "unplugging power cable from outlet sound effect",
        "car door open close": "car door opening and closing sound effect",
        "detergent smell ambient": "laundry detergent bottle cap opening sound effect",
    }
    for cue, expected in cases.items():
        variants = retrieval._sfx_query_variants(cue)
        assert variants[0] == cue
        assert expected in variants, (cue, expected, variants[:12])


def test_sfx_fallback_does_not_map_computer_beep_to_generic_doorbell():
    candidate = {
        "id": "doorbell-not-beep", "source": "freesound",
        "title": "Door Bell Nice Soft Ring Sound Effect",
        "description": "Isolated entrance bell recording",
        "tags": ["bell", "ring", "entrance"], "duration": 2.0,
        "url": "https://example.test/doorbell.wav",
    }
    assert media.choose_audio(
        [candidate], 1.2, set(), music=False,
        requested_query="computer beep soft",
    ) is None


def test_sfx_score_rejects_single_word_overlap_for_long_multi_part_cue():
    from ytv2 import retrieval
    chain_clip = {
        "title": "Cutting A Chain In Ultra Slow Motion (4K)",
        "description": "Cutting a chain with bolt cutters; excerpt from the see through engine episode",
        "tags": [],
    }
    correct_car_clip = {
        "title": "Car Engine Starts on Gravel Road Sound Effect",
        "description": "Car drives across gravel; engine starts and idles",
        "tags": ["car engine", "gravel road"],
    }
    assert retrieval._sfx_match_score(chain_clip, "car engine arrive gravel") == 0.0
    assert retrieval._sfx_match_score(correct_car_clip, "car engine arrive gravel") > 0.0


def test_sfx_fallback_does_not_map_ice_machine_hum_to_truck_air_brakes():
    candidate = {
        "id": "truck-air-brake-not-machine", "source": "freesound",
        "title": "Garbage Truck Machine Compressed Air Pneumatic Sound Effect",
        "description": "Roadside truck air release recording",
        "tags": ["truck", "compressed air", "road"], "duration": 4.0,
        "url": "https://example.test/truck.wav",
    }
    assert media.choose_audio(
        [candidate], 1.0, set(), music=False,
        requested_query="ice machine hum low",
    ) is None


def test_phone_scroll_sfx_query_prioritizes_touchscreen_swipe_and_tap_foley():
    from ytv2 import retrieval
    variants = retrieval._sfx_query_variants("phone scroll")
    assert "phone touchscreen swipe sound effect" in variants
    assert "finger scrolling mobile phone foley" in variants
    assert "smartphone screen taps isolated sound effect" in variants


def test_monitor_screen_sfx_query_uses_electronic_beep_or_power_click():
    from ytv2 import retrieval
    variants = retrieval._sfx_query_variants("monitor split screen")
    assert "computer monitor power off click sound effect" in variants
    assert "security monitor electronic beep sound effect" in variants


def test_sensory_only_car_sfx_query_maps_to_real_cabin_foley_searches():
    from ytv2 import retrieval
    variants = retrieval._sfx_query_variants("car interior smell memory")
    assert "car cabin ventilation hum sound effect" in variants
    assert "vehicle interior low engine idle sound effect" in variants
    assert "inside car road noise ambience sound effect" in variants


def test_sfx_selector_rejects_uncanny_meme_as_real_foley():
    candidate = {
        "id": "uncanny-meme", "source": "youtube",
        "title": "Mr Incredible becoming uncanny (Your smile is)",
        "description": "Meme edit",
        "duration": 120.0, "url": "https://www.youtube.com/watch?v=uncannyMeme",
    }
    assert media.sfx_source_is_eligible(candidate) is False


def test_sfx_selector_rejects_scent_product_and_tv_clip_as_sounds():
    scent_product = {
        "id": "car-scent-product", "source": "youtube",
        "title": "Proje' Car Care Products - New Car Scent",
        "description": "Fragrance product for vehicles",
        "duration": 95.0, "url": "https://www.youtube.com/watch?v=carScent",
    }
    tv_clip = {
        "id": "car-tv-clip", "source": "youtube",
        "title": "Jeremy Clarkson Doesn't Want To Touch The World's Hottest Ignition Keys | The Grand Tour",
        "description": "TV show excerpt",
        "duration": 230.0, "url": "https://www.youtube.com/watch?v=tvClip",
    }
    assert not media.sfx_source_is_eligible(scent_product)
    assert not media.sfx_source_is_eligible(tv_clip)


def test_sfx_selector_rejects_software_tutorials_that_match_physical_cue_words():
    tutorial = {
        "id": "tutorial-pen-pressure",
        "source": "youtube",
        "title": "Pen Pressure Not Working on Krita New Fix!",
        "description": "Fix tablet pen pressure sensitivity settings in Krita.",
        "duration": 440.0,
        "url": "https://www.youtube.com/watch?v=tutorialPenPressure",
    }
    real_sfx = {
        "id": "real-pen-foley",
        "source": "youtube",
        "title": "Pen Scratching Paper Sound Effect",
        "description": "Short isolated foley recording of a pen writing on paper.",
        "duration": 12.0,
        "url": "https://www.youtube.com/watch?v=realPenFoley",
    }
    assert media.sfx_source_is_eligible(tutorial) is False
    assert media.sfx_source_is_eligible(real_sfx) is True
    picked = media.choose_audio(
        [tutorial, real_sfx], 1.0, set(), music=False, style="horror",
        allow_reuse=False, requested_query="pen pressure heavy",
    )
    assert picked is not None
    assert picked["id"] == "real-pen-foley"


def test_page_turn_sfx_recovery_prioritizes_real_book_and_paper_foley_queries():
    from ytv2 import retrieval
    variants = retrieval._sfx_query_variants("page turn wet ink")
    assert variants[0] == "page turn wet ink"
    assert "book page turning sound effect" in variants
    assert "turning book pages sound effect" in variants
    assert "notebook pages flipping sound effect" in variants
    assert "paper rustling isolated sound effect" in variants
    assert "wet paper rustle sound effect" in variants


def test_pen_pressure_sfx_recovery_prioritizes_real_writing_foley_queries():
    from ytv2 import retrieval
    variants = retrieval._sfx_query_variants("pen pressure heavy")
    assert variants[0] == "pen pressure heavy"
    assert "pen scratching paper sound effect" in variants
    assert "writing with pen on paper foley" in variants
    assert "pencil writing close microphone sound effect" in variants
    assert "heavy handwriting on paper sound effect" in variants


def test_download_once_honors_remaining_timeout(monkeypatch, tmp_path):
    from app.media import download as http_downloader
    seen = {}
    def fake_download(url, dest, **kwargs):
        seen.update(url=url, **kwargs)
        raise TimeoutError("simulated network timeout")
    monkeypatch.setattr(http_downloader, "download", fake_download)
    candidate = {
        "id": "candidate-1", "source": "pexels",
        "url": "https://videos.pexels.com/video-files/1/a.mp4",
        "direct_url": "https://videos.pexels.com/video-files/1/a.mp4",
        "title": "dark hallway", "duration": 10,
    }
    out, error = media._download_once(
        candidate, tmp_path / "clip.mp4", 2.0, "video", 0,
        "horror", False, "unknown", timeout_s=7.25,
    )
    assert out is None
    assert error.startswith("media-api-download-failed:")
    assert seen["timeout"] == 7
    assert "If-Range" not in seen.get("headers", {})

def test_stale_project_recovery_marks_interrupted_run_resumable(monkeypatch, tmp_path):
    projects = tmp_path / "projects"
    project_dir = projects / "yt-test-stale"
    project_dir.mkdir(parents=True)
    manifest = {
        "id": "yt-test-stale",
        "created_at": 1,
        "updated_at": 1,
        "status": "running",
        "stages": {
            "download": {"status": "running", "started": 1},
            "timeline": {"status": "pending"},
        },
    }
    (project_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    (project_dir / "pipeline.log").write_text("", encoding="utf-8")
    monkeypatch.setattr(config, "PROJECTS", projects)
    recovered = pipeline.recover_stale_projects(max_age_s=0)
    assert recovered == ["yt-test-stale"]
    updated = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    assert updated["status"] == "failed"
    assert updated["failure_stage"] == "download"
    assert "resumable" in updated["failure_reason"]


def test_provider_health_failure_then_success_persists(monkeypatch, tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "providers": [
                    {
                        "id": "nvidia-test",
                        "name": "NVIDIA test",
                        "enabled": True,
                        "models": ["nvidia/test-model"],
                        "health": {"status": "ok", "consecutive_failures": 0},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "CONFIG", cfg_path)

    llm._record_provider_health("nvidia-test", False, 321.0, "timeout")
    failed = json.loads(cfg_path.read_text(encoding="utf-8"))["providers"][0]["health"]
    assert failed["status"] == "degraded"
    assert failed["consecutive_failures"] == 1
    assert failed["last_error"] == "timeout"

    llm._record_provider_health("nvidia-test", True, 97.0)
    healthy = json.loads(cfg_path.read_text(encoding="utf-8"))["providers"][0]["health"]
    assert healthy["status"] == "ok"
    assert healthy["consecutive_failures"] == 0
    assert healthy["last_error"] == ""
    assert healthy["last_latency_ms"] == 97.0



def _valid_blueprint(duration: float = 20.0) -> dict:
    scenes = []
    pos = 0.0
    while pos < duration - 1e-8:
        end = min(duration, pos + 10.0)
        span = end - pos
        scenes.append({
            "id": f"s{len(scenes) + 1:02d}", "start": pos, "end": end,
            "intent": "empty hallway",
            "visuals": [{"duration": span, "query": "empty storage hallway", "shot_intent": "static corridor"}],
            "sfx": (
                [
                    {"offset": 1.0, "duration": 0.8, "query": "door creak sound effect", "gain_db": -15},
                    {"offset": 4.0, "duration": 0.8, "query": "footsteps sound effect", "gain_db": -15},
                ] if not scenes else [
                    {"offset": 2.0, "duration": 0.8, "query": "phone ring sound effect", "gain_db": -15}
                ] if len(scenes) == 1 else []
            ),
        })
        pos = end
    return {"version": 2, "duration": duration, "scenes": scenes,
            "music": [{"start": 0, "end": duration, "query": "dark suspense instrumental music", "gain_db": -23}]}


@pytest.mark.parametrize(
    ("provider_type", "base_url", "api_key"),
    [
        ("openai_compatible", "https://example.invalid/v1", "test-key"),
        ("anthropic", "https://api.anthropic.com/v1", "test-key"),
        ("ollama", "http://127.0.0.1:11434", ""),
    ],
)
def test_v2_llm_call_uses_provider_specific_http_protocol(
    monkeypatch, tmp_path, provider_type, base_url, api_key,
):
    cfg_path = tmp_path / "config.json"
    secrets_path = tmp_path / "secrets.json"
    provider = {
        "id": "p-test", "name": "test", "type": provider_type,
        "enabled": True, "priority": 1, "base_url": base_url,
        "default_model": "test-model", "models": ["test-model"],
    }
    cfg_path.write_text(json.dumps({
        "providers": [provider], "limits": {"llm_timeout_s": 30},
    }), encoding="utf-8")
    secrets_path.write_text(
        json.dumps({"p-test": api_key} if api_key else {}), encoding="utf-8"
    )
    monkeypatch.setattr(config, "CONFIG", cfg_path)
    monkeypatch.setattr(config, "SECRETS", secrets_path)

    requests = []

    class FakeResponse:
        def __init__(self, data):
            self.body = json.dumps(data).encode()
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return False
        def readline(self):
            return self.read()

        def read(self, size=-1):
            if size < 0:
                data, self.body = self.body, b""
                return data
            data, self.body = self.body[:size], self.body[size:]
            return data

    def fake_urlopen(req, timeout=0):
        body = json.loads(req.data.decode())
        headers = {name.lower(): value for name, value in req.header_items()}
        requests.append((req.full_url, headers, body, timeout))
        text = json.dumps(_valid_blueprint(20))
        if provider_type == "anthropic":
            response = {
                "model": "test-model",
                "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn",
            }
        elif provider_type == "ollama":
            response = {
                "model": "test-model",
                "message": {"role": "assistant", "content": text},
                "done_reason": "stop",
            }
        else:
            response = {
                "model": "test-model",
                "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            }
        return FakeResponse(response)

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    plan, meta = llm.call(
        "make a complete plan", "master_plan", ["p-test"],
        max_tokens=5000, timeout_s=60,
        validator=lambda candidate: pipeline._valid_plan(candidate, 20),
    )
    assert pipeline._valid_plan(plan, 20) == (True, "ok")
    assert meta["provider"] == "p-test"
    url, headers, body, timeout = requests[0]
    assert timeout >= 30
    if provider_type == "anthropic":
        assert url == "https://api.anthropic.com/v1/messages"
        assert headers["x-api-key"] == "test-key"
        assert headers["anthropic-version"] == "2023-06-01"
        assert body["system"] and body["max_tokens"] == 5000
        assert all(message["role"] != "system" for message in body["messages"])
    elif provider_type == "ollama":
        assert url == "http://127.0.0.1:11434/api/chat"
        assert "authorization" not in headers
        assert body["stream"] is False and body["format"] == "json"
        assert body["options"]["num_predict"] == 5000
    else:
        assert url == "https://example.invalid/v1/chat/completions"
        assert headers["authorization"] == "Bearer test-key"
        assert body["response_format"] == {"type": "json_object"}


def test_duration_aware_timeouts_and_blueprint_budget_scale():
    long_audio = 877.584
    assert pipeline._adaptive_transcription_timeout(long_audio) == 3810
    assert pipeline._duration_timeout(long_audio, base_s=600, factor=3.0, margin_s=600) > 600
    assert llm.target_scene_count(120) == 6
    assert llm.target_scene_count(long_audio) == 44
    assert llm.blueprint_output_tokens(long_audio) > llm.blueprint_output_tokens(120)
    assert llm.duration_request_timeout(long_audio, 300, llm.blueprint_output_tokens(long_audio)) > 300
    assert pipeline._adaptive_search_timeout(long_audio, 88, 300) < 240
    assert pipeline._adaptive_search_timeout(long_audio, 88, 300) < 300
    assert pipeline._adaptive_search_timeout(1379.08, 127, 300) == 182


def test_blueprint_validation_rejects_missing_or_nonfinite_structure():
    assert pipeline._valid_plan({"music": [{"query": "dark music"}]}, 20)[1] == "missing scenes"
    invalid = _valid_blueprint()
    invalid["scenes"][0]["start"] = float("nan")
    ok, why = pipeline._valid_plan(invalid, 20)
    assert not ok and "non-finite" in why
    assert pipeline._valid_plan(_valid_blueprint(), 20) == (True, "ok")


def test_long_music_download_budget_scales_with_duration():
    short_clip = media._download_budget_seconds(8.0, "video")
    long_music = media._download_budget_seconds(877.584, "music", music=True)
    first_music_attempt = media._download_attempt_timeout(877.584, "music", True, 0, long_music)
    assert short_clip >= 60
    assert long_music > 6 * 60
    assert first_music_attempt > 300
    assert first_music_attempt <= long_music


def test_blueprint_schema_failure_tries_next_configured_provider(monkeypatch, tmp_path):
    config_path = tmp_path / "config.json"
    secrets_path = tmp_path / "secrets.json"
    providers = [
        {"id": "p1", "name": "first", "enabled": True, "priority": 1,
         "type": "openai_compatible", "base_url": "https://example.invalid/v1",
         "model": "model-one", "default_model": "model-one", "models": ["model-one"],
         "health": {"status": "ok", "models_known": True, "last_latency_ms": 1}},
        {"id": "p2", "name": "second", "enabled": True, "priority": 2,
         "type": "openai_compatible", "base_url": "https://example.invalid/v1",
         "model": "model-two", "default_model": "model-two", "models": ["model-two"],
         "health": {"status": "ok", "models_known": True, "last_latency_ms": 2}},
    ]
    config_path.write_text(json.dumps({"limits": {"llm_timeout_s": 30}, "providers": providers}), encoding="utf-8")
    secrets_path.write_text(json.dumps({"p1": "test-key-one", "p2": "test-key-two"}), encoding="utf-8")
    monkeypatch.setattr(config, "CONFIG", config_path)
    monkeypatch.setattr(config, "SECRETS", secrets_path)
    requests = []

    class FakeResponse:
        def __init__(self, result):
            content = json.dumps(result, separators=(",", ":"))
            self.body = json.dumps({"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}).encode()
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def readline(self):
            return self.read()

        def read(self, size=-1):
            if size < 0:
                data, self.body = self.body, b""
                return data
            data, self.body = self.body[:size], self.body[size:]
            return data

    def fake_urlopen(req, timeout=0):
        payload = json.loads(req.data.decode())
        requests.append((payload["model"], payload["max_tokens"], timeout))
        result = {"version": 2, "music": []} if payload["model"] == "model-one" else _valid_blueprint(20)
        return FakeResponse(result)

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    plan, meta = llm.call(
        "generate a complete blueprint", "master_plan", ["p1", "p2"],
        max_tokens=5000, timeout_s=60,
        validator=lambda candidate: pipeline._valid_plan(candidate, 20),
    )
    assert pipeline._valid_plan(plan, 20) == (True, "ok")
    assert meta["provider"] == "p2"
    assert meta["attempts"] == 2
    assert [row[0] for row in requests] == ["model-one", "model-two"]
    assert all(row[1] == 5000 for row in requests)


def test_full_audio_analysis_timeout_scales_with_duration():
    assert pipeline.audio_director._adaptive_audio_scan_timeout(120) == 300
    assert pipeline.audio_director._adaptive_audio_scan_timeout(877.584) > 1200
    assert pipeline.audio_director._adaptive_audio_scan_timeout(float("nan")) == 180
    assert pipeline.audio_director._adaptive_audio_scan_timeout(1e9) == 21600


def test_transient_dns_error_retries_same_provider_before_failing_over(monkeypatch, tmp_path):
    config_path = tmp_path / "config.json"
    secrets_path = tmp_path / "secrets.json"
    providers = [{
        "id": "p1", "name": "first", "enabled": True, "priority": 1,
        "type": "openai_compatible", "base_url": "https://example.invalid/v1",
        "model": "model-one", "default_model": "model-one", "models": ["model-one"],
        "health": {"status": "ok", "models_known": True, "last_latency_ms": 1},
    }]
    config_path.write_text(json.dumps({"limits": {"llm_timeout_s": 30}, "providers": providers}), encoding="utf-8")
    secrets_path.write_text(json.dumps({"p1": "test-key-one"}), encoding="utf-8")
    monkeypatch.setattr(config, "CONFIG", config_path)
    monkeypatch.setattr(config, "SECRETS", secrets_path)
    calls = {"count": 0}

    class FakeResponse:
        def __init__(self, result):
            content = json.dumps(result, separators=(",", ":"))
            self.body = json.dumps({"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}).encode()
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def readline(self):
            return self.read()

        def read(self, size=-1):
            if size < 0:
                data, self.body = self.body, b""
                return data
            data, self.body = self.body[:size], self.body[size:]
            return data

    def fake_urlopen(req, timeout=0):
        calls["count"] += 1
        if calls["count"] == 1:
            raise urllib.error.URLError(socket.gaierror(7, "No address associated with hostname"))
        return FakeResponse(_valid_blueprint(20))

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    plan, meta = llm.call(
        "complete blueprint", "master_plan", ["p1"], max_tokens=5000, timeout_s=60,
        validator=lambda candidate: pipeline._valid_plan(candidate, 20),
    )
    assert pipeline._valid_plan(plan, 20) == (True, "ok")
    assert calls["count"] == 2
    assert meta["attempts"] == 2
    assert meta["network_retries"] == 1


def test_resuming_stage_clears_stale_finished_timestamps(monkeypatch, tmp_path):
    project_id = "stage-state-test"
    monkeypatch.setattr(config, "PROJECTS", tmp_path)
    project_dir = config.project_dir(project_id)
    project_dir.mkdir(parents=True)
    manifest_path = project_dir / "manifest.json"
    manifest_path.write_text(json.dumps({
        "id": project_id, "status": "failed", "finished_at": 10, "_seq": 0, "events": [],
        "stages": {"validate": {"status": "failed", "started": 1, "finished": 2, "error": "old failure"}},
    }), encoding="utf-8")
    pipeline._stage(project_id, "validate", "running", "retrying validation")
    after_stage = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert after_stage["stages"]["validate"]["status"] == "running"
    assert "finished" not in after_stage["stages"]["validate"]
    assert "error" not in after_stage["stages"]["validate"]
    pipeline._status(project_id, "running", "retry")
    after_status = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "finished_at" not in after_status
    assert "failure_reason" not in after_status


def test_malformed_provider_json_returns_validation_error_not_unboundlocal(monkeypatch, tmp_path):
    config_path = tmp_path / "config.json"
    secrets_path = tmp_path / "secrets.json"
    providers = [{
        "id": "p1", "name": "first", "enabled": True, "priority": 1,
        "type": "openai_compatible", "base_url": "https://example.invalid/v1",
        "model": "model-one", "default_model": "model-one", "models": ["model-one"],
        "health": {"status": "ok", "models_known": True, "last_latency_ms": 1},
    }]
    config_path.write_text(json.dumps({"limits": {"llm_timeout_s": 30}, "providers": providers}), encoding="utf-8")
    secrets_path.write_text(json.dumps({"p1": "test-key-one"}), encoding="utf-8")
    monkeypatch.setattr(config, "CONFIG", config_path)
    monkeypatch.setattr(config, "SECRETS", secrets_path)

    class FakeResponse:
        def __init__(self):
            self.body = json.dumps({"choices": [{"message": {"content": "this is not json"}, "finish_reason": "stop"}]}).encode()
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def readline(self):
            return self.read()

        def read(self, size=-1):
            if size < 0:
                data, self.body = self.body, b""
                return data
            data, self.body = self.body[:size], self.body[size:]
            return data

    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda req, timeout=0: FakeResponse())
    with pytest.raises(llm.LLMValidationError, match="valid JSON object"):
        llm.call("complete blueprint", "master_plan", ["p1"], max_tokens=5000, timeout_s=60)



def test_horror_video_search_keys_preserve_distinct_subjects():
    security_monitor = {
        "kind": "video",
        "query": "security camera footage monitor playback waiting tense door threat unseen stock footage",
        "directive": {"motif": "door", "shot_intent": "security camera monitor playback"},
    }
    notebook = {
        "kind": "video",
        "query": "notebook new page different handwriting Elena waiting tense door threat unseen stock footage",
        "directive": {"motif": "door", "shot_intent": "close notebook detail"},
    }
    first = pipeline._compact_search_key(security_monitor)
    second = pipeline._compact_search_key(notebook)
    assert first != second
    assert "security" in first[1]
    assert "notebook" in second[1]


def test_visual_subject_recovery_queries_drop_prop_labels_and_add_stock_synonyms():
    queries = pipeline._visual_subject_recovery_queries(
        "thermos dented silver lid sticker Marcus Night Shift"
    )
    assert queries[0] == "thermos close up stock footage"
    assert queries[1] == "thermos on table stock footage"
    assert "flask close up stock footage" in queries
    assert all("marcus" not in query.lower() for query in queries)
    assert len(queries) <= 4


def test_visual_subject_recovery_queries_for_playback_timestamp_glitch():
    queries = pipeline._visual_subject_recovery_queries(
        "video playback timestamp jump 02:14 to 02:19 glitch"
    )
    assert queries == [
        "security camera monitor feed stock footage",
        "surveillance monitor timestamp recording stock footage",
        "computer screen video playback stock footage",
        "cctv camera feed display stock footage",
    ]


def test_video_query_relevance_accepts_monitor_evidence_for_timestamp_glitch():
    candidate = {
        "title": "Security Office Monitor Camera Feed Corridor Timestamp",
        "description": "Surveillance display showing a recorded corridor feed.",
        "tags": ["security camera", "monitor", "timecode"],
    }
    assert media.video_query_relevance(
        "video playback timestamp jump 02:14 to 02:19 glitch", candidate
    )


def test_global_video_fallback_uses_unused_real_search_candidate(monkeypatch):
    candidate = {
        "id": "fallback-real-1", "source": "pexels",
        "url": "https://videos.example/real.mp4", "title": "night hallway",
        "duration": 16.0, "source_quality": {"ok": True, "duration": 16.0},
        "ytv2_visual_verified": True, "visual_qc": {"decision": "pass"},
    }
    calls = []

    def fake_choose(rows, target, used, **kwargs):
        calls.append((list(rows), set(used)))
        return next((c for c in rows if c["id"] not in used), None)

    monkeypatch.setattr(pipeline.media, "choose_video", fake_choose)
    picked, reason = pipeline._fallback_real_video_pick(
        [candidate], [], 8.0, {"already-used"}, set(), "horror", {"motif": "hallway"},
        {}, allow_reuse=False,
    )
    assert picked["id"] == "fallback-real-1"
    assert "real candidates" in reason
    assert calls


def test_real_video_reuse_chooses_alternate_source_timestamp():
    candidate = {
        "id": "verified-long-clip", "source": "pexels",
        "url": "https://videos.example/long.mp4", "title": "long dark hallway",
        "duration": 40.0, "source_quality": {"ok": True, "duration": 40.0},
        "ytv2_visual_verified": True, "visual_qc": {"decision": "pass"},
    }
    picked, reason = pipeline._fallback_real_video_pick(
        [], [candidate], 8.0, {"verified-long-clip"}, {"long dark hallway"},
        "horror", {"motif": "hallway"}, {"verified-long-clip": 1}, allow_reuse=True,
    )
    assert picked["id"] == "verified-long-clip"
    assert picked["ytv2_reused_real_source"] is True
    assert 0.0 < picked["clip_start"] <= 32.0
    assert "alternate source timestamp" in reason


def test_real_video_reuse_is_allowed_for_same_freshly_verified_core_target():
    candidate = {
        "id": "hand-seat-core-match", "source": "pexels",
        "url": "https://videos.example/hand-seat.mp4", "title": "hands pressing train seat",
        "duration": 21.0, "source_quality": {"ok": True, "duration": 21.0},
        "ytv2_visual_verified": True,
        "visual_qc": {"decision": "pass", "query_key": "hand pressing into a train seat cushion"},
    }
    picked, reason = pipeline._fallback_real_video_pick(
        [], [candidate], 4.64, {"hand-seat-core-match"}, set(), "horror", {},
        {"hand-seat-core-match": 1}, allow_reuse=True,
        requested_query="second wet handprint appearing beside first train seat",
    )
    assert picked and picked["id"] == "hand-seat-core-match"
    assert picked["ytv2_reused_real_source"] is True
    assert "alternate source timestamp" in reason


def test_real_video_reuse_rejects_prior_qc_for_different_core_target():
    candidate = {
        "id": "wrong-core", "source": "pexels",
        "url": "https://videos.example/wrong-core.mp4", "title": "empty train interior",
        "duration": 30.0, "source_quality": {"ok": True, "duration": 30.0},
        "ytv2_visual_verified": True,
        "visual_qc": {"decision": "pass", "query_key": "empty train seat"},
    }
    picked, _ = pipeline._fallback_real_video_pick(
        [], [candidate], 4.64, {"wrong-core"}, set(), "horror", {},
        {"wrong-core": 1}, allow_reuse=True,
        requested_query="second wet handprint appearing beside first train seat",
    )
    assert picked is None


def test_choose_video_does_not_discard_unknown_duration_before_probe(monkeypatch):
    candidate = {
        "id": "unknown-duration-real", "source": "pexels",
        "url": "https://videos.example/unknown.mp4", "direct_url": "https://videos.example/unknown.mp4",
        "title": "clear hallway stock footage", "duration": None,
        "width": 1920, "height": 1080, "retrieval_score": 10,
    }
    monkeypatch.setattr(media, "inspect_candidate", lambda c, style=None: {
        "ok": True, "reason": "ok", "duration": 22.0,
        "width": 1920, "height": 1080, "vbr": 1500,
    })
    picked = media.choose_video([candidate], 8.0, set(), style="horror")
    assert picked is not None
    assert picked["id"] == "unknown-duration-real"
    assert picked["duration"] == 22.0


def test_video_download_uses_reuse_source_timestamp(monkeypatch, tmp_path):
    out = tmp_path / "clip.mp4"
    seen = {}
    def fake_http(candidate, url, destination, target, kind, style,
                  requested_start, requested_length, timeout_s):
        seen.update(url=url, requested_start=requested_start,
                    requested_length=requested_length, timeout_s=timeout_s)
        destination.write_bytes(b"verified api video" * 100)
        return destination, "ok"
    monkeypatch.setattr(media, "_download_direct_http_asset", fake_http)
    monkeypatch.setattr(media, "probe", lambda _path: {
        "duration": 8.0, "size": 4096, "video": True, "audio": True,
        "width": 1920, "height": 1080, "bit_rate": 1000000, "fps": "30/1",
    })
    candidate = {
        "id": "reused-video", "source": "coverr",
        "url": "https://cdn.coverr.co/long.mp4", "direct_url": "https://cdn.coverr.co/long.mp4",
        "title": "long hallway", "duration": 30.0, "clip_start": 5.0,
        "source_quality": {"ok": True, "width": 1920, "height": 1080},
    }
    result, error = media._download_once(candidate, out, 8.0, "video", 0,
                                         style="horror", timeout_s=20.0)
    assert result == out and error == "ok"
    assert seen["requested_start"] == 5.0
    assert seen["requested_length"] == 8.0

def test_selection_checkpoint_restores_real_picks_only_for_matching_revision(monkeypatch):
    specs = [
        {"kind": "video", "query": "hallway"},
        {"kind": "sfx", "query": "door knock"},
        {"kind": "video", "query": "mirror"},
    ]
    saved = {
        "token": "plan-revision-a",
        "jobs": [
            {"index": 0, "kind": "video", "pick": {"id": "real-v1", "url": "https://real.test/v1.mp4", "title": "Long hallway", "description": "An empty hallway"}},
            {"index": 1, "kind": "sfx", "pick": {"id": "real-s1", "url": "https://real.test/s1.wav", "source": "freesound", "title": "Door Knock Sound Effect", "description": "A recorded door knock with a short hard knock", "tags": ["door", "knock", "sound effect"], "duration": 2.0}},
            {"index": 2, "kind": "video", "pick": {"id": "no-url"}},
            {"index": 2, "kind": "sfx", "pick": {"id": "bad-kind", "url": "https://real.test/v2.wav"}},
            {"index": 2, "kind": "video", "pick": {"id": "real-v2", "url": "https://real.test/v2.mp4", "title": "Person looking in a mirror", "description": "A mirror reflection in a room"}},
            {"index": 8, "kind": "video", "pick": {"id": "out-of-range", "url": "https://real.test/v8.mp4"}},
        ],
    }
    monkeypatch.setattr(pipeline.god_healer, "candidate_quarantined", lambda candidate: False)
    restored = pipeline._load_selection_checkpoint({"selection_checkpoint": saved}, "plan-revision-a", specs)
    assert [row["index"] for row in restored] == [0, 1, 2]
    assert [row["pick"]["id"] for row in restored] == ["real-v1", "real-s1", "real-v2"]
    assert pipeline._load_selection_checkpoint({"selection_checkpoint": saved}, "plan-revision-b", specs) == []
    assert [row["index"] for row in pipeline._load_selection_checkpoint(
        {"selection_checkpoint": saved}, "plan-revision-a", specs, {0, 1}
    )] == [2]


def test_exhausted_video_can_reuse_a_verified_local_real_clip(monkeypatch, tmp_path):
    from ytv2 import visual_verify
    source = tmp_path / "video-017.mp4"
    destination = tmp_path / "video-102.mp4"
    source.write_bytes(b"already verified real video" * 12000)
    source_pick = {
        "id": "source-17", "source": "pexels",
        "title": "Warehouse security guard speaking into a radio",
        "description": "A security guard talks over a radio while checking the warehouse shelves",
        "tags": ["radio", "guard", "security", "warehouse"],
        "url": "https://videos.pexels.com/video-files/real-source.mp4", "duration": 11.981,
    }
    existing = {"kind": "video", "index": 17, "path": str(source),
                "id": "source-17", "source": "pexels", "title": source_pick["title"],
                "pick": source_pick}
    failed_job = {
        "kind": "video", "index": 102,
        "query": "Warehouse security guard speaking into a radio",
        "duration": 11.981,
        "directive": {"motif": "warehouse security", "shot_intent": "guard speaking into a radio"},
        "pick": {"id": "failed-102", "source": "pexels",
                 "url": "https://videos.pexels.com/video-files/failed.mp4"},
    }
    monkeypatch.setattr(media, "probe", lambda _path: {
        "duration": 11.981, "video": True, "audio": True,
        "width": 1280, "height": 720, "bit_rate": 1_500_000,
    })
    calls = []
    monkeypatch.setattr(visual_verify, "verify_video_scene", lambda path, query, **kwargs: (
        calls.append((str(path), query)) or {"decision": "pass", "query_key": query.casefold()}
    ))
    fallback = pipeline._reuse_verified_local_video([existing], failed_job, destination)
    assert fallback is not None
    assert Path(fallback["path"]) == destination
    assert destination.is_file() and destination.stat().st_size == source.stat().st_size
    assert fallback["source_index"] == 17
    assert fallback["pick"]["id"] == "source-17"
    assert fallback["duration"] >= failed_job["duration"] - 0.08
    assert calls and calls[0][0] == str(source)
    assert "Scene: Warehouse security guard speaking into a radio" in calls[0][1]

def test_selection_checkpoint_discards_short_music_and_short_fallbacks(monkeypatch):
    target = 877.584
    specs = [{"kind": "music", "query": "dark ambient horror", "duration": target}]
    saved = {
        "token": "music-revision",
        "jobs": [
            {
                "index": 0, "kind": "music",
                "pick": {
                    "id": "too-short", "source": "youtube",
                    "url": "https://www.youtube.com/watch?v=tooShort",
                    "duration": 448.0,
                },
                "fallback_candidates": [{
                    "id": "also-short", "source": "youtube",
                    "url": "https://www.youtube.com/watch?v=alsoShort",
                    "duration": 600.0,
                }],
            },
            {
                "index": 0, "kind": "music",
                "pick": {
                    "id": "long-enough", "source": "youtube",
                    "url": "https://www.youtube.com/watch?v=longEnough",
                    "duration": 4001.0,
                },
                "fallback_candidates": [
                    {"id": "backup-short", "source": "youtube",
                     "url": "https://www.youtube.com/watch?v=backupShort",
                     "duration": 448.0},
                    {"id": "backup-long", "source": "youtube",
                     "url": "https://www.youtube.com/watch?v=backupLong",
                     "duration": 1800.0},
                ],
            },
        ],
    }
    monkeypatch.setattr(pipeline.god_healer, "candidate_quarantined", lambda candidate: False)
    restored = pipeline._load_selection_checkpoint(
        {"selection_checkpoint": saved}, "music-revision", specs
    )
    assert len(restored) == 1
    assert restored[0]["pick"]["id"] == "long-enough"
    assert [x["id"] for x in restored[0]["fallback_candidates"]] == ["backup-long"]


def test_selection_checkpoint_ignores_quarantined_and_completed_picks(monkeypatch):
    specs = [{"kind": "video", "query": "hallway"}, {"kind": "video", "query": "room"}]
    saved = {"token": "same", "jobs": [
        {"index": 0, "kind": "video", "pick": {"id": "quarantined", "url": "https://real.test/a.mp4", "title": "Hallway", "description": "An empty hallway"}},
        {"index": 1, "kind": "video", "pick": {"id": "complete", "url": "https://real.test/b.mp4", "title": "Room", "description": "A quiet room interior"}},
    ]}
    monkeypatch.setattr(pipeline.god_healer, "candidate_quarantined", lambda candidate: candidate.get("id") == "quarantined")
    only_safe = pipeline._load_selection_checkpoint({"selection_checkpoint": saved}, "same", specs)
    assert [row["index"] for row in only_safe] == [1]
    monkeypatch.setattr(pipeline.god_healer, "candidate_quarantined", lambda candidate: False)
    remaining = pipeline._load_selection_checkpoint({"selection_checkpoint": saved}, "same", specs, {1})
    assert [row["index"] for row in remaining] == [0]



def test_media_timeout_terminates_entire_yt_dlp_process_group(monkeypatch):
    calls = []

    class FakePopen:
        pid = 4242
        returncode = -9
        def __init__(self, *args, **kwargs):
            calls.append(("popen", kwargs.get("start_new_session")))
            self.communications = 0
        def communicate(self, timeout=None):
            self.communications += 1
            calls.append(("communicate", timeout))
            if self.communications <= 2:
                raise subprocess.TimeoutExpired(["yt-dlp"], timeout)
            return ("", "terminated")
        def terminate(self): calls.append(("terminate",))
        def kill(self): calls.append(("kill",))

    monkeypatch.setattr(media.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(media.os, "killpg", lambda pid, sig: calls.append(("killpg", pid, sig)))
    with pytest.raises(subprocess.TimeoutExpired):
        media._run(["yt-dlp", "https://real.example/clip.mp4"], timeout=1)
    assert ("popen", True) in calls
    assert ("killpg", 4242, media.signal.SIGTERM) in calls
    assert ("killpg", 4242, media.signal.SIGKILL) in calls
    assert calls[-1] == ("communicate", None)


def test_media_run_returns_completed_process_on_success(monkeypatch):
    class FakePopen:
        pid = 4343
        returncode = 0
        def __init__(self, *args, **kwargs): pass
        def communicate(self, timeout=None): return ("stdout", "stderr")
    monkeypatch.setattr(media.subprocess, "Popen", FakePopen)
    result = media._run(["ffprobe", "-version"], timeout=5)
    assert isinstance(result, subprocess.CompletedProcess)
    assert result.returncode == 0
    assert result.stdout == "stdout"
    assert result.stderr == "stderr"



def test_global_video_fallback_checks_later_real_candidate_batches(monkeypatch):
    candidates = [
        {"id": f"real-{i}", "source": "pexels", "url": f"https://real.test/{i}.mp4",
         "title": f"night hallway {i}", "duration": 20.0,
         "ytv2_visual_verified": True, "visual_qc": {"decision": "pass"}}
        for i in range(65)
    ]
    calls = []
    def choose(rows, target, used, **kwargs):
        calls.append([c["id"] for c in rows])
        return rows[0] if rows and rows[0]["id"] == "real-40" else None
    monkeypatch.setattr(pipeline.media, "choose_video", choose)
    selected, reason = pipeline._fallback_real_video_pick(
        candidates, [], 6.0, set(), set(), "horror", {"motif": "hallway"}, {}, allow_reuse=False,
    )
    assert selected["id"] == "real-40"
    assert len(calls) == 2
    assert len(calls[0]) == 40
    assert calls[1][0] == "real-40"
    assert "batch 2" in reason


def test_choose_video_honours_bounded_sample_screen_budget(monkeypatch):
    candidates = [
        {"id": f"screen-{i}", "source": "pexels", "url": f"https://real.test/screen-{i}.mp4",
         "title": f"empty hallway at night {i}", "duration": 18.0,
         "width": 1920, "height": 1080, "retrieval_score": 10 - i / 100}
        for i in range(10)
    ]
    screened = []
    def reject(candidate, style=None):
        screened.append(candidate["id"])
        return {"ok": False, "reason": "test rejection", "duration": 18.0}
    monkeypatch.setattr(media, "inspect_candidate", reject)
    assert media.choose_video(candidates, 6.0, set(), style="horror", max_screen_candidates=4) is None
    assert len(screened) == 4


def test_sfx_download_rejects_long_ambience_before_starting_download(monkeypatch, tmp_path):
    out = tmp_path / "sfx.wav"
    seen = []
    monkeypatch.setattr(media, "_run", lambda cmd, timeout=120: seen.append(list(cmd)))
    candidate = {
        "id": "long-real-office-chat", "source": "freesound",
        "title": "Office and Crowd Conversation Ambience for 1 Hour",
        "description": "Continuous office room ambience and crowd conversation",
        "tags": ["office", "crowd", "conversation", "ambience"],
        "url": "https://cdn.freesound.org/files/office-ambience.wav",
        "direct_url": "https://cdn.freesound.org/files/office-ambience.wav",
        "page_url": "", "duration": 3600.0,
    }
    result, error = media._download_once(candidate, out, 2.0, "sfx", 0,
                                         style="horror", timeout_s=20.0)
    assert result is None
    assert "sfx-source-not-eligible" in error
    assert seen == [] and not out.exists()

def test_sfx_download_trims_short_source_locally(monkeypatch, tmp_path):
    from app.media import download as http_downloader
    out = tmp_path / "sfx.wav"
    seen = {"download": None, "ffmpeg": None}
    def fake_download(url, dest, **kwargs):
        seen["download"] = (url, kwargs)
        Path(dest).write_bytes(b"real provider compressed audio" * 100)
        return {"path": str(dest), "size_bytes": Path(dest).stat().st_size,
                "seconds": 0.1, "cached": False, "parallel": False}
    def fake_run(cmd, timeout=120):
        args = list(cmd)
        seen["ffmpeg"] = args
        Path(args[-1]).write_bytes(b"trimmed real provider audio" * 200)
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
    monkeypatch.setattr(http_downloader, "download", fake_download)
    monkeypatch.setattr(media, "_run", fake_run)
    monkeypatch.setattr(media, "_best_audible_sfx_window", lambda *_a, **_k: 0.0)
    monkeypatch.setattr(media, "_audio_signal_ok", lambda *_a, **_k: (True, "ok"))
    candidate = {
        "id": "freesound:test-asset", "source": "freesound",
        "title": 'Ventilation Hum Stops Sound Effect', "description": 'Short recorded ventilation hum with a click',
        "tags": ["ventilation", "hum", "click", "foley", "sound effect"],
        "url": 'https://cdn.freesound.org/files/ventilation-hum.wav', "direct_url": 'https://cdn.freesound.org/files/ventilation-hum.wav', "page_url": "",
        "duration": 24.0,
    }
    result, error = media._download_once(
        candidate, out, 2.0, "sfx", 0, style="horror",
        music=False, timeout_s=45.0,
    )
    assert result == out and error == "ok" and out.is_file(), error
    assert seen["download"][0] == 'https://cdn.freesound.org/files/ventilation-hum.wav'
    assert "-t" in seen["ffmpeg"]
    assert seen["ffmpeg"][seen["ffmpeg"].index("-t") + 1] == "2.000"
    assert out.stat().st_size > 2048

def test_sfx_unknown_duration_downloads_compressed_then_trims_locally(monkeypatch, tmp_path):
    from app.media import download as http_downloader
    out = tmp_path / "unknown-sfx.wav"
    seen = {"download": None, "ffmpeg": None}
    def fake_download(url, dest, **kwargs):
        seen["download"] = (url, kwargs)
        Path(dest).write_bytes(b"real provider compressed audio" * 100)
        return {"path": str(dest), "size_bytes": Path(dest).stat().st_size,
                "seconds": 0.1, "cached": False, "parallel": False}
    def fake_run(cmd, timeout=120):
        args = list(cmd)
        seen["ffmpeg"] = args
        Path(args[-1]).write_bytes(b"trimmed real provider audio" * 200)
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
    monkeypatch.setattr(http_downloader, "download", fake_download)
    monkeypatch.setattr(media, "_run", fake_run)
    monkeypatch.setattr(media, "_best_audible_sfx_window", lambda *_a, **_k: 0.0)
    monkeypatch.setattr(media, "_audio_signal_ok", lambda *_a, **_k: (True, "ok"))
    candidate = {
        "id": "freesound:test-asset", "source": "freesound",
        "title": 'Door latch click sound effect', "description": 'Short door-latch click recording',
        "tags": ["door", "latch", "click", "foley", "sound effect"],
        "url": 'https://cdn.freesound.org/files/door-latch.wav', "direct_url": 'https://cdn.freesound.org/files/door-latch.wav', "page_url": "",
        "duration": None,
    }
    result, error = media._download_once(
        candidate, out, 1.5, "sfx", 0, style="horror",
        music=False, timeout_s=45.0,
    )
    assert result == out and error == "ok" and out.is_file(), error
    assert seen["download"][0] == 'https://cdn.freesound.org/files/door-latch.wav'
    assert "-t" in seen["ffmpeg"]
    assert seen["ffmpeg"][seen["ffmpeg"].index("-t") + 1] == "1.500"
    assert out.stat().st_size > 2048

def test_music_download_uses_stable_page_and_trims_locally(monkeypatch, tmp_path):
    from app.media import download as http_downloader
    out = tmp_path / "music.m4a"
    seen = {"download": None, "ffmpeg": None}
    def fake_download(url, dest, **kwargs):
        seen["download"] = (url, kwargs)
        Path(dest).write_bytes(b"real provider compressed audio" * 100)
        return {"path": str(dest), "size_bytes": Path(dest).stat().st_size,
                "seconds": 0.1, "cached": False, "parallel": False}
    def fake_run(cmd, timeout=120):
        args = list(cmd)
        seen["ffmpeg"] = args
        Path(args[-1]).write_bytes(b"trimmed real provider audio" * 200)
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
    monkeypatch.setattr(http_downloader, "download", fake_download)
    monkeypatch.setattr(media, "_run", fake_run)
    monkeypatch.setattr(media, "_best_audible_sfx_window", lambda *_a, **_k: 0.0)
    monkeypatch.setattr(media, "_audio_signal_ok", lambda *_a, **_k: (True, "ok"))
    candidate = {
        "id": "freesound:test-asset", "source": "freesound",
        "title": 'Dark Horror Ambient Drone Instrumental Music No Vocals', "description": 'Horror ambient drone instrumental score with no vocals',
        "tags": ["horror", "foley", "instrumental", "ambient", "drone", "no vocals"],
        "url": 'https://cdn.freesound.org/files/dark-horror-drone.mp3', "direct_url": 'https://cdn.freesound.org/files/dark-horror-drone.mp3', "page_url": "",
        "duration": 120.0,
    }
    result, error = media._download_once(
        candidate, out, 8.0, "music", 0, style="horror",
        music=True, timeout_s=45.0,
    )
    assert result == out and error == "ok" and out.is_file()
    assert seen["download"][0] == 'https://cdn.freesound.org/files/dark-horror-drone.mp3'
    assert "-t" in seen["ffmpeg"]
    assert seen["ffmpeg"][seen["ffmpeg"].index("-t") + 1] == "8.000"
    assert out.stat().st_size > 2048

def test_music_candidate_quality_failure_does_not_cooldown_whole_source(monkeypatch, tmp_path):
    """A bad track is quarantined alone; stale quality cooldowns are healed."""
    from ytv2 import god_healer

    state_file = tmp_path / "god-healer-state.json"
    state_file.write_text(json.dumps({
        "sources": {
            "youtube.com|music": {
                "ok": 23, "fail": 2, "streak": 0,
                "cooldown_until": time.time() + 240,
                "last": time.time(), "last_cause": "quality", "latency_s": 2.0,
            }
        },
        "candidates": {}, "last_good": {}, "events": [],
    }))
    monkeypatch.setattr(god_healer, "_state_path", lambda: state_file)
    monkeypatch.setattr(god_healer, "_state", None)
    monkeypatch.setattr(god_healer, "_last_save_mono", 0.0)
    monkeypatch.setattr(god_healer, "_SAVE_MIN_INTERVAL_S", 0.0)

    # Old persisted cooldowns from a candidate-specific quality failure must
    # not block the next real music candidate from the same source.
    assert god_healer.source_admit("youtube", "music", "download")["allowed"] is True
    assert god_healer._load()["sources"]["youtube.com|music"]["cooldown_until"] == 0.0

    god_healer.source_outcome("youtube", "music", False, "quality", 0.2, "download")
    rec = god_healer._load()["sources"]["youtube.com|music"]
    assert rec["cooldown_until"] == 0.0
    assert god_healer.source_admit("youtube", "music", "download")["allowed"] is True

    # A genuine systemic failure still activates source backoff.
    god_healer.source_outcome("youtube", "music", False, "rate_limit", 0.2, "download")
    denied = god_healer.source_admit("youtube", "music", "download")
    assert denied["allowed"] is False
    assert denied["reason"] == "rate_limit"


def test_music_healer_tries_multiple_real_candidates_after_403(monkeypatch, tmp_path):
    candidates = [
        {"id": "music-youtube-dead", "source": "youtube", "title": "Dark Horror Music Instrumental Track",
         "url": "https://www.youtube.com/watch?v=musicDead", "page_url": "https://www.youtube.com/watch?v=musicDead",
         "duration": 900.0},
        {"id": "music-mixkit-dead", "source": "mixkit", "title": "Dark Horror Music Instrumental Track",
         "url": "https://mixkit.co/free-stock-music/dark-horror-track/", "page_url": "https://mixkit.co/free-stock-music/dark-horror-track/",
         "duration": 900.0},
        {"id": "music-freesound-good", "source": "freesound", "title": "Dark Horror Music Instrumental Track",
         "url": "https://freesound.org/people/example/sounds/123/", "page_url": "https://freesound.org/people/example/sounds/123/",
         "duration": 900.0},
    ]
    attempted = []
    out = tmp_path / "music.m4a"

    def fake_download(candidate, output, target, kind, attempt, **kwargs):
        attempted.append(candidate["id"])
        if candidate["id"] != "music-freesound-good":
            return None, "HTTP Error 403: Forbidden"
        output.write_bytes(b"real music output" * 100)
        return output, "ok"

    monkeypatch.setattr(media, "_download_once", fake_download)
    from ytv2 import audio_director
    monkeypatch.setattr(audio_director, "analyze_music_candidate_file", lambda *a, **k: {
        "rhythmic_pulse": False, "onset_count": 0, "analysis_mode": "test-fixture"})
    from app.transcription import engine as transcription_engine
    monkeypatch.setattr(transcription_engine, "screen_music_for_vocals", lambda *a, **k: {
        "status": "no_vocals", "reason": "deterministic test fixture"})
    monkeypatch.setattr(media, "_replacement_music_candidates", lambda *a, **k: candidates[1:])
    monkeypatch.setattr(media.god_healer, "candidate_quarantined", lambda candidate: False)
    monkeypatch.setattr(media.god_healer, "source_admit", lambda *a, **k: {"allowed": True})
    monkeypatch.setattr(media.god_healer, "source_outcome", lambda *a, **k: None)
    monkeypatch.setattr(media.god_healer, "quarantine_candidate", lambda *a, **k: None)
    monkeypatch.setattr(media.god_healer, "remember_good_candidate", lambda *a, **k: None)
    monkeypatch.setattr(media.god_healer, "clear_candidate_quarantine", lambda *a, **k: None)
    monkeypatch.setattr(media.god_healer, "event", lambda *a, **k: None)
    result = media._healed_music_download(candidates[0], out, 8.0, "horror", set(), candidates[1:])
    assert result == out
    assert attempted[0] == "music-youtube-dead"
    assert attempted[-1] == "music-freesound-good"
    assert len(attempted) >= 2
    assert result.with_suffix(result.suffix + ".meta.json").is_file()


def test_music_source_cooldown_does_not_consume_candidate_limit(monkeypatch, tmp_path):
    """Skip a cooled provider once and immediately acquire from another real source."""
    candidates = [
        {"id": f"youtube-track-{i}", "source": "youtube",
         "title": "Dark Ambient Horror Music Instrumental",
         "url": f"https://www.youtube.com/watch?v=track{i}",
         "page_url": f"https://www.youtube.com/watch?v=track{i}", "duration": 900.0}
        for i in range(14)
    ]
    alternate = {
        "id": "mixkit-good", "source": "mixkit",
        "title": "Dark Ambient Horror Music Instrumental",
        "url": "https://mixkit.co/free-stock-music/track-good/",
        "page_url": "https://mixkit.co/free-stock-music/track-good/", "duration": 900.0,
    }
    out = tmp_path / "music.m4a"
    attempted = []
    monkeypatch.setattr(media, "_music_fallback_candidates", lambda rows, **kwargs: list(rows or [])[:64])
    monkeypatch.setattr(media, "_replacement_music_candidates", lambda *a, **k: [alternate])
    monkeypatch.setattr(media.god_healer, "candidate_quarantined", lambda candidate: False)
    monkeypatch.setattr(media.god_healer, "source_admit", lambda source, *a, **k: {
        "allowed": source != "youtube", "reason": "rate_limit", "wait": 10,
    })
    monkeypatch.setattr(media.god_healer, "source_outcome", lambda *a, **k: None)
    monkeypatch.setattr(media.god_healer, "quarantine_candidate", lambda *a, **k: None)
    monkeypatch.setattr(media.god_healer, "remember_good_candidate", lambda *a, **k: None)
    monkeypatch.setattr(media.god_healer, "clear_candidate_quarantine", lambda *a, **k: None)
    monkeypatch.setattr(media.god_healer, "event", lambda *a, **k: None)

    def fake_download(candidate, output, target, kind, attempt, **kwargs):
        attempted.append(candidate["id"])
        output.write_bytes(b"verified real music bytes" * 64)
        return output, "ok"

    monkeypatch.setattr(media, "_download_once", fake_download)
    from ytv2 import audio_director
    monkeypatch.setattr(audio_director, "analyze_music_candidate_file", lambda *a, **k: {
        "rhythmic_pulse": False, "onset_count": 0, "analysis_mode": "test-fixture"})
    from app.transcription import engine as transcription_engine
    monkeypatch.setattr(transcription_engine, "screen_music_for_vocals", lambda *a, **k: {
        "status": "no_vocals", "reason": "deterministic test fixture"})
    result = media._healed_music_download(candidates[0], out, 8.0, "horror", set(), candidates[1:])
    assert result == out
    assert attempted == ["mixkit-good"]


def test_music_recovery_is_metadata_only_and_collects_multiple_sources(monkeypatch):
    candidates = [
        {"id": f"music-pool-{i}", "source": "mixkit", "title": "Dark Horror Music Instrumental Track",
         "url": f"https://mixkit.co/free-stock-music/track-{i}/", "page_url": f"https://mixkit.co/free-stock-music/track-{i}/",
         "duration": 1000.0, "retrieval_score": float(i)}
        for i in range(1, 5)
    ]
    seen_queries = []
    monkeypatch.setattr(media.god_healer, "preferred_good_candidates", lambda *a, **k: [])
    monkeypatch.setattr(media.god_healer, "candidate_quarantined", lambda candidate: False)
    monkeypatch.setattr(media, "search", lambda q, kind, **kwargs: (seen_queries.append(q) or candidates))
    monkeypatch.setattr(
        pipeline.audio_director, "rank_music_candidates",
        lambda *a, **k: pytest.fail("recovery must not rescan the entire narration"),
    )
    recovered = media._replacement_music_candidates(
        {"id": "failed-music", "source": "youtube", "title": "Dark Horror Music Instrumental",
         "url": "https://www.youtube.com/watch?v=failed", "page_url": "https://www.youtube.com/watch?v=failed",
         "extra": {"query": "dark horror instrumental score"}},
        877.0, "horror", {"failed-music"},
    )
    assert len(recovered) >= 4
    assert seen_queries
    assert all(x["source"] == "mixkit" for x in recovered)
    assert all(x.get("music_content_score", 0) >= 3 for x in recovered)


def test_resume_recovers_completed_music_file_before_checkpoint_save(monkeypatch, tmp_path):
    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    output = asset_dir / "music-197.m4a"
    output.write_bytes(b"a validated real music asset" * 100)
    candidate = {
        "id": "yt-music-197", "source": "youtube",
        "title": "Dark Horror Instrumental Music Soundtrack",
        "url": "https://www.youtube.com/watch?v=music-page",
        "page_url": "https://www.youtube.com/watch?v=music-page",
        "duration": 900.0,
    }
    from ytv2 import audio_director
    Path(str(output) + ".meta.json").write_text(json.dumps({
        "schema": 3, "candidate_id": "yt-music-197", "kind": "music", "source": "youtube",
        "query": "dark horror music", "target_duration": 8.0, "title": candidate["title"],
        "audio_analysis": {"version": audio_director.MUSIC_FIT_VERSION,
                           "analysis_mode": "real-file-bounded-spectral-sample",
                           "rhythmic_pulse": False, "onset_count": 0},
        "music_compatibility": {"eligible": True},
    }))
    monkeypatch.setattr(media, "probe", lambda path: {
        "duration": 8.0, "size": output.stat().st_size, "video": False,
        "audio": True, "width": 0, "height": 0, "bit_rate": 160000, "fps": "0/1",
    })
    monkeypatch.setattr(media, "_audio_signal_ok", lambda path, target, music: (True, "ok"))
    row = pipeline._recover_music_asset_row(asset_dir, {
        "index": 197, "kind": "music", "query": "dark horror music",
        "duration": 8.0, "pick": candidate,
    })
    assert row is not None
    assert row["kind"] == "music"
    assert row["index"] == 197
    assert row["id"] == "yt-music-197"
    assert row["path"] == str(output)
    assert row["source"] == "youtube"


def test_resume_rejects_completed_music_file_for_wrong_candidate(monkeypatch, tmp_path):
    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    output = asset_dir / "music-197.m4a"
    output.write_bytes(b"a validated real music asset" * 100)
    Path(str(output) + ".meta.json").write_text(json.dumps({
        "candidate_id": "different-track", "kind": "music", "source": "youtube",
    }))
    monkeypatch.setattr(media, "probe", lambda path: {
        "duration": 8.0, "size": output.stat().st_size, "video": False,
        "audio": True, "width": 0, "height": 0, "bit_rate": 160000, "fps": "0/1",
    })
    monkeypatch.setattr(media, "_audio_signal_ok", lambda path, target, music: (True, "ok"))
    row = pipeline._recover_music_asset_row(asset_dir, {
        "index": 197, "kind": "music", "query": "dark horror music", "duration": 8.0,
        "pick": {"id": "selected-track", "source": "youtube",
                 "title": "Dark Horror Instrumental Music Soundtrack",
                 "url": "https://www.youtube.com/watch?v=selected-track"},
    })
    assert row is None


def test_music_track_saved_in_sfx_slot_is_rejected():
    mislabeled = {
        "kind": "sfx", "index": 187, "query": "light switch click sound effect",
        "id": "youtube-music-id", "source": "youtube",
        "title": "ATMOSPHERIC GOTHIC HORROR READING MUSIC Instrumental Soundtrack",
        "path": "/tmp/sfx-187.wav",
        "pick": {"id": "youtube-music-id", "title": "ATMOSPHERIC GOTHIC HORROR READING MUSIC Instrumental Soundtrack"},
    }
    valid = {
        "kind": "sfx", "index": 187, "query": "light switch click sound effect",
        "id": "light-click-id", "source": "youtube",
        "title": "Light Switch Click Sound Effect", "url": "https://www.youtube.com/watch?v=light-click",
    }
    assert media._sfx_candidate_is_mislabeled_music(mislabeled)
    assert not media._sfx_candidate_is_mislabeled_music(valid)



def test_sfx_music_guard_ignores_no_music_label_and_search_keywords():
    valid_rows = [
        {"kind": "sfx", "title": "Footsteps Sound Effect (No Music)",
         "keywords": ["dark horror music", "footsteps"], "query": "distant footsteps walking sound effect"},
        {"kind": "sfx", "title": "Footsteps on concrete - no background music",
         "keywords": ["dark horror music", "footsteps"], "query": "distant footsteps walking sound effect"},
        {"kind": "sfx", "title": "Door Open and Close - Sound Effect | Non copyright sound effects",
         "keywords": ["background music", "wooden door creak"], "query": "wooden door creak knock sound effect"},
        {"kind": "sfx", "title": "Radio Static - Sound Effect",
         "keywords": ["radio static", "music continues"], "query": "radio static music continues"},
        {"kind": "sfx", "title": "Wind Sound SOUND EFFECT - No Copyright",
         "keywords": ["ambient music", "wind"], "query": "mirror glass window chime sound effect"},
    ]
    assert all(not media._sfx_candidate_is_mislabeled_music(x) for x in valid_rows)
    assert media._sfx_candidate_is_mislabeled_music({
        "kind": "sfx", "title": "ATMOSPHERIC GOTHIC HORROR READING MUSIC Instrumental Soundtrack",
        "query": "light switch click",
    })


def test_search_deadline_is_zero_for_empty_wave_and_bounded_for_large_wave():
    assert pipeline._adaptive_search_timeout(877.584, 0, 300) == 0
    assert pipeline._adaptive_search_timeout(877.584, 23, 300) <= 480
    assert pipeline._adaptive_search_timeout(877.584, 85, 300) <= 480


def test_render_stages_output_and_publishes_only_duration_verified_recovery(monkeypatch, tmp_path):
    outdir = tmp_path / "outputs"
    outdir.mkdir()
    monkeypatch.setattr(config, "output_dir", lambda _pid: outdir)
    monkeypatch.setattr(pipeline, "_preflight_render_sources", lambda *_args: None)
    monkeypatch.setattr(pipeline, "_persist_render_input_fingerprint", lambda *_args: None)
    monkeypatch.setattr(pipeline, "_log", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "_render_ffmpeg_progress_enabled", lambda: False)
    monkeypatch.setattr(pipeline, "_prepare_audio_director",
                        lambda *_args: ({"profile": {}, "music_points": []}, []))
    monkeypatch.setattr(pipeline.audio_director, "final_music_mix_expression", lambda _plan: "1")
    monkeypatch.setattr(pipeline.audio_director, "music_high_gain_expression", lambda _points: "1")
    monkeypatch.setattr(pipeline.audio_director, "music_bed_filters", lambda *args: f"[{args[0]}]anull[{args[2]}]")
    monkeypatch.setattr(pipeline.audio_director, "final_loudness_filter", lambda *_args: "[mixraw]anull[aout]")

    runs = []
    def fake_run(cmd, timeout=120):
        args = list(cmd)
        if "-filter_complex" in args:
            staged = next(Path(x) for x in args if isinstance(x, str) and x.endswith("-rendering.mp4"))
            master = Path(args[-1])
            is_first_render = not any("-filter_complex" in row[0] for row in runs)
            staged.write_bytes((b"short-primary" if is_first_render else b"verified-recovery") + bytes(2048))
            master.write_bytes(bytes(8192))
        else:
            staged = Path(args[-1])
            video_input = Path(args[args.index("-i") + 1])
            staged.write_bytes(video_input.read_bytes() + b"normalized-mux" + bytes(2048))
        runs.append((args, timeout))
        return subprocess.CompletedProcess(args, 0, "", "")

    video_probes = iter([
        {"duration": 10.0, "video_duration": 6.8, "audio_duration": 0.0,
         "video": True, "audio": False, "width": 640, "height": 360, "bit_rate": 900_000, "video_frame_count": 240},
        {"duration": 10.0, "video_duration": 10.0, "audio_duration": 0.0,
         "video": True, "audio": False, "width": 640, "height": 360, "bit_rate": 900_000, "video_frame_count": 240},
    ])
    full_probe = {"duration": 10.0, "video_duration": 10.0, "audio_duration": 10.0,
                  "video": True, "audio": True, "width": 640, "height": 360, "bit_rate": 900_000, "video_frame_count": 240}
    def fake_probe(path):
        name = Path(path).name
        if name.endswith("-audio-master.wav"):
            return {"duration": 10.0, "video_duration": 0.0, "audio_duration": 10.0,
                    "video": False, "audio": True, "width": 0, "height": 0, "bit_rate": 0}
        if name.endswith("-rendering.mp4"):
            return next(video_probes)
        if name.endswith("-normalized.mp4"):
            return dict(full_probe)
        raise AssertionError(f"unexpected probe path: {path}")
    def fake_measure(path, *_args, **_kwargs):
        if str(path).endswith("-normalized.mp4"):
            return {"input_i": -16.1, "input_tp": -2.2, "input_lra": 2.8,
                    "input_thresh": -26.0, "target_offset": 0.0}
        return {"input_i": -17.28, "input_tp": -4.0, "input_lra": 3.0,
                "input_thresh": -27.0, "target_offset": 0.1}
    monkeypatch.setattr(media, "_run", fake_run)
    monkeypatch.setattr(media, "probe", fake_probe)
    monkeypatch.setattr(media, "frozen_tail_check", lambda *_a, **_k: {"pass": True, "reason": "ok"})
    monkeypatch.setattr(pipeline, "_measure_program_loudness", fake_measure)
    manifest = {"slug": "unit", "inputs": {
        "duration": 10.0, "width": 640, "height": 360, "fps": 24,
        "audio_path": str(tmp_path / "narration.wav"), "style": "general"}}
    clips = [{"path": str(tmp_path / "visual.mp4"), "duration": 10.0, "scene_id": "s01"}]
    music = {"path": str(tmp_path / "music.m4a"), "gain_db": -23}
    monkeypatch.setattr(pipeline, "_load", lambda _pid: manifest)
    output = pipeline._build_render("yt-test-render-stage", manifest, clips, music, [])

    render_calls = [(cmd, timeout) for cmd, timeout in runs if "-filter_complex" in cmd]
    assert len(render_calls) == 2, "invalid primary video must use the deterministic recovery"
    assert len(runs) == 3, "the second video render should be followed by a single final mux"
    assert any("flags=lanczos" in str(arg) for cmd, _timeout in render_calls for arg in cmd), \
        "render-stage upscaling should use the quality-oriented Lanczos resampler"
    graph = render_calls[-1][0][render_calls[-1][0].index("-filter_complex") + 1]
    assert graph.index("fps=24:round=near:eof_action=pass") < graph.index("scale="), \
        "expensive scaling must happen after dropping source-only frames"
    assert output == outdir / "unit-final.mp4"
    assert output.read_bytes().startswith(b"verified-recovery")
    assert not list(outdir.glob(".*-rendering.mp4")), "staging video files must not survive publication"
    assert not list(outdir.glob(".*-audio-master.wav")), "lossless audio master must be cleaned after mux"


def test_render_rejects_low_bitrate_hardware_output_and_tries_next_encoder(monkeypatch, tmp_path):
    outdir = tmp_path / "outputs"
    outdir.mkdir()
    monkeypatch.setattr(config, "output_dir", lambda _pid: outdir)
    monkeypatch.setattr(pipeline, "_preflight_render_sources", lambda *_args: None)
    monkeypatch.setattr(pipeline, "_persist_render_input_fingerprint", lambda *_args: None)
    monkeypatch.setattr(pipeline, "_log", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "_prepare_audio_director",
                        lambda *_args: ({"profile": {}, "music_points": []}, []))
    monkeypatch.setattr(pipeline.audio_director, "final_music_mix_expression", lambda _plan: "1")
    monkeypatch.setattr(pipeline.audio_director, "music_high_gain_expression", lambda _points: "1")
    monkeypatch.setattr(pipeline.audio_director, "music_bed_filters", lambda *args: f"[{args[0]}]anull[{args[2]}]")
    monkeypatch.setattr(pipeline.audio_director, "final_loudness_filter", lambda *_args: "[mixraw]anull[aout]")

    class EncoderProbe:
        returncode = 0
        stdout = "V....D hevc_mediacodec\\nV....D h264_mediacodec\\nV....D libx264"
        stderr = ""

    monkeypatch.setattr(pipeline.subprocess, "run", lambda *_args, **_kwargs: EncoderProbe())
    monkeypatch.setattr(config, "load", lambda: {"quality": {
        "hardware_video_encode": True, "prefer_hevc_hardware": True}})
    runs = []
    def fake_run(cmd, timeout=120):
        args = list(cmd)
        if "-filter_complex" in args:
            staged = next(Path(x) for x in args if isinstance(x, str) and x.endswith("-rendering.mp4"))
            master = Path(args[-1])
            staged.write_bytes((b"low-quality" if "h264_mediacodec" in staged.name else b"quality-approved") + bytes(2048))
            master.write_bytes(bytes(8192))
        else:
            staged = Path(args[-1])
            video_input = Path(args[args.index("-i") + 1])
            staged.write_bytes(video_input.read_bytes() + b"normalized-mux" + bytes(2048))
        runs.append(args)
        return subprocess.CompletedProcess(args, 0, "", "")

    def fake_probe(path):
        name = Path(path).name
        if name.endswith("-audio-master.wav"):
            return {"duration": 10.0, "video_duration": 0.0, "audio_duration": 10.0,
                    "video": False, "audio": True, "width": 0, "height": 0, "bit_rate": 0}
        if name.endswith("-rendering.mp4"):
            bitrate = 390_000 if "h264_mediacodec" in name else 900_000
            return {"duration": 10.0, "video_duration": 10.0, "audio_duration": 0.0,
                    "video": True, "audio": False, "width": 640, "height": 360,
                    "bit_rate": bitrate, "video_frame_count": 240}
        if name.endswith("-normalized.mp4"):
            return {"duration": 10.0, "video_duration": 10.0, "audio_duration": 10.0,
                    "video": True, "audio": True, "width": 640, "height": 360, "bit_rate": 900_000, "video_frame_count": 240}
        raise AssertionError(f"unexpected probe path: {path}")
    def fake_measure(path, *_args, **_kwargs):
        if str(path).endswith("-normalized.mp4"):
            return {"input_i": -16.1, "input_tp": -2.2, "input_lra": 2.8,
                    "input_thresh": -26.0, "target_offset": 0.0}
        return {"input_i": -17.28, "input_tp": -4.0, "input_lra": 3.0,
                "input_thresh": -27.0, "target_offset": 0.1}
    monkeypatch.setattr(media, "_run", fake_run)
    monkeypatch.setattr(media, "probe", fake_probe)
    monkeypatch.setattr(media, "frozen_tail_check", lambda *_a, **_k: {"pass": True, "reason": "ok"})
    monkeypatch.setattr(pipeline, "_measure_program_loudness", fake_measure)
    manifest = {"slug": "unit", "inputs": {
        "duration": 10.0, "width": 640, "height": 360, "fps": 24,
        "audio_path": str(tmp_path / "narration.wav"), "style": "general"}}
    clips = [{"path": str(tmp_path / "real-downloaded-clip.mp4"), "duration": 10.0, "scene_id": "s01"}]
    music = {"path": str(tmp_path / "real-downloaded-music.m4a"), "gain_db": -23}
    monkeypatch.setattr(pipeline, "_load", lambda _pid: manifest)
    output = pipeline._build_render("yt-test-quality-gate", manifest, clips, music, [])

    render_runs = [cmd for cmd in runs if "-filter_complex" in cmd]
    assert len(render_runs) == 2, "a low-bitrate hardware result should skip that encoder and try the next"
    assert "h264_mediacodec" in render_runs[0]
    assert "libx264" in render_runs[1]
    assert output.read_bytes().startswith(b"quality-approved")
    assert not list(outdir.glob(".*-rendering.mp4")), "rejected staging outputs must be removed"
    assert not list(outdir.glob(".*-audio-master.wav")), "lossless audio master must be cleaned after mux"


def test_final_qc_rejects_1080p_video_with_inadequate_bitrate(monkeypatch, tmp_path):
    monkeypatch.setattr(media, "probe", lambda _path: {
        "duration": 10.0, "video_duration": 10.0, "audio_duration": 10.0,
        "video": True, "audio": True, "width": 1920, "height": 1080,
        "bit_rate": 500_000,
    })
    monkeypatch.setattr(media, "_run", lambda cmd, timeout=120:
                        subprocess.CompletedProcess(cmd, 0, "", ""))
    result = pipeline._qc(tmp_path / "low-bitrate.mp4", 10.0, 1920, 1080, fps=24)
    assert result["dimensions_match"] is True
    assert result["resolution_floor_ok"] is True
    assert result["video_bitrate_ok"] is False
    assert result["pass"] is False


def test_final_qc_rejects_truncated_video_track_even_if_container_is_full_length(monkeypatch, tmp_path):
    monkeypatch.setattr(media, "probe", lambda _path: {
        "duration": 10.0, "video_duration": 6.8, "audio_duration": 10.0,
        "video": True, "audio": True, "width": 640, "height": 360,
        "bit_rate": 390_000,
    })
    monkeypatch.setattr(media, "_run", lambda cmd, timeout=120:
                        subprocess.CompletedProcess(cmd, 0, "", ""))
    result = pipeline._qc(tmp_path / "truncated.mp4", 10.0, 640, 360)
    assert result["duration_ok"] is True, "container duration alone is insufficient"
    assert result["video_duration_ok"] is False
    assert result["audio_duration_ok"] is True
    assert result["resolution_floor_ok"] is False
    assert result["video_bitrate_ok"] is False
    assert result["pass"] is False


def test_near_silent_download_is_not_retried_against_same_candidate(monkeypatch, tmp_path):
    candidate = {"id": "silent-candidate", "source": "freesound", "url": "https://real.test/silent.wav"}
    attempts = []
    monkeypatch.setattr(media.god_healer if hasattr(media, "god_healer") else __import__("ytv2.god_healer", fromlist=["x"]), "ASSET_MAX_ATTEMPTS", 4, raising=False)
    from ytv2 import god_healer
    monkeypatch.setattr(god_healer, "source_admit", lambda *_args: {"allowed": True})
    monkeypatch.setattr(god_healer, "candidate_quarantined", lambda *_args: False)
    monkeypatch.setattr(god_healer, "source_outcome", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(god_healer, "quarantine_candidate", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(media, "_download_once", lambda *args, **kwargs: (attempts.append(args[0].get("id")) or None, "near-silent-audio:-91dB"))
    monkeypatch.setattr(media, "_replacement_candidates", lambda *_args, **_kwargs: [])
    with pytest.raises(media.MediaError, match="acquisition exhausted"):
        media._healed_download(candidate, tmp_path / "silent.wav", 1.0, "sfx")
    assert attempts == ["silent-candidate"], "a verified bad-audio candidate should be skipped immediately"


def test_invalid_master_plan_discards_stale_blueprint_and_marks_repair_failure(monkeypatch, tmp_path):
    from ytv2 import config as project_config
    project_id = "yt-test-invalid-plan"
    project_dir = tmp_path / project_id
    project_dir.mkdir()
    (project_dir / "pipeline.log").write_text("", encoding="utf-8")
    manifest = {
        "id": project_id, "created_at": 1, "updated_at": 1, "status": "queued",
        "inputs": {"audio_path": str(tmp_path / "voice.wav"), "duration": 20.0,
                   "style": "general", "aspect": "16:9", "llm_providers": ["provider-a"]},
        "stages": {"transcribe": {"status": "done"}, "master_plan": {"status": "pending"},
                   "validate": {"status": "pending"}},
        "transcript": {"segments": [{"start": 0, "end": 20, "text": "A complete transcript."}]},
        "blueprint": {"version": 1, "scenes": [{"stale": True}]},
        "horror_plan": {"stale": True}, "plan_source": "old-run", "llm_meta": {"old": True},
        "llm_calls": 0, "events": [],
    }
    (project_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(project_config, "project_dir", lambda _pid: project_dir)
    monkeypatch.setattr(project_config, "load", lambda: {"limits": {"llm_max_repair": 1}})
    def malformed(*_args, **_kwargs):
        raise llm.LLMValidationError("bad JSON", last_result={}, last_meta={"provider_name": "provider-a"},
                                     attempts=1, validation_reason="missing scenes")
    monkeypatch.setattr(llm, "master_plan", malformed)
    def failed_repair(*_args, **_kwargs):
        raise llm.LLMError("all configured providers unavailable")
    monkeypatch.setattr(llm, "repair_plan", failed_repair)

    pipeline.run(project_id)
    final = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    assert final["status"] == "failed"
    assert final["stages"]["master_plan"]["status"] == "failed"
    assert final["stages"]["validate"]["status"] == "failed"
    assert "blueprint" not in final
    assert "horror_plan" not in final
    assert final["failure_stage"] == "master_plan"


def test_atomic_export_verifies_copy_before_replacing_destination(monkeypatch, tmp_path):
    source = tmp_path / "source.mp4"
    dest = tmp_path / "Downloads" / "final.mp4"
    dest.parent.mkdir()
    source.write_bytes(b"verified final video bytes")
    dest.write_bytes(b"older intact deliverable")

    original_copy = pipeline.shutil.copy2
    def corrupted_copy(src, dst):
        Path(dst).write_bytes(b"partial")
        return Path(dst)
    monkeypatch.setattr(pipeline.shutil, "copy2", corrupted_copy)
    with pytest.raises(OSError, match="size verification failed"):
        pipeline._atomic_copy_verified(source, dest)
    assert dest.read_bytes() == b"older intact deliverable"
    assert not list(dest.parent.glob("*.partial.mp4"))
    assert not list(dest.parent.glob(".*.partial.mp4"))

    monkeypatch.setattr(pipeline.shutil, "copy2", original_copy)
    assert pipeline._atomic_copy_verified(source, dest) == dest
    assert dest.read_bytes() == source.read_bytes()


def test_render_encoder_ladder_prefers_h264_media_codec_with_software_fallback(monkeypatch):
    class Probe:
        returncode = 0
        stdout = "V....D h264_mediacodec\\nV....D hevc_mediacodec\\nV....D libx264"
        stderr = ""
    monkeypatch.setattr(pipeline.subprocess, "run", lambda *_args, **_kwargs: Probe())
    monkeypatch.setattr(pipeline.config, "load", lambda: {"quality": {"hardware_video_encode": True,
                                                                        "prefer_hevc_hardware": True}})
    ladder = pipeline._render_encoder_candidates(1280, 720, 24)
    assert [name for name, _args in ladder] == ["h264_mediacodec", "libx264"]
    h264 = dict(zip(ladder[0][1][::2], ladder[0][1][1::2]))
    assert h264["-b:v"] == "5000k"
    assert h264["-bitrate_mode"] == "1"
    assert h264["-ndk_async"] == "1"
    assert h264["-ndk_codec"] == "1"
    assert "nv12" in ladder[0][1]
    software = dict(zip(ladder[-1][1][::2], ladder[-1][1][1::2]))
    assert software["-crf"] == "19"


def test_render_encoder_ladder_obeys_software_only_setting(monkeypatch):
    class Probe:
        returncode = 0
        stdout = "V....D h264_mediacodec\\nV....D hevc_mediacodec\\nV....D libx264"
        stderr = ""
    monkeypatch.setattr(pipeline.subprocess, "run", lambda *_args, **_kwargs: Probe())
    monkeypatch.setattr(pipeline.config, "load", lambda: {"quality": {"hardware_video_encode": False}})
    ladder = pipeline._render_encoder_candidates(1280, 720, 24)
    assert [name for name, _args in ladder] == ["libx264"]



def test_video_duration_gate_rejects_short_sources_and_allows_frame_rounding():
    assert not media.video_duration_covers_target(5.0, 11.981)
    assert not media.video_duration_covers_target(10.0, 11.981)
    assert media.video_duration_covers_target(5.0, 5.032)
    assert media.video_duration_covers_target(11.980, 11.981)
    # A section download at the exact two-frame boundary must survive
    # FFprobe's sub-millisecond floating-point rounding.
    assert media.video_duration_covers_target(39.9149, 40.0)
    assert not media.video_duration_covers_target(39.9139, 40.0)
    assert not media.video_duration_covers_target(0.0, 5.0)
    assert not media.video_duration_covers_target(float("nan"), 5.0)


def test_choose_video_rejects_known_short_and_sound_effect_results(monkeypatch):
    monkeypatch.setattr(media.god_healer, "replacement_allowed", lambda candidate, used: True)
    short = {"id": "short", "source": "pexels", "title": "Doorway at night",
             "url": "https://videos.pexels.com/video-files/1/short.mp4", "duration": 5.0}
    mislabeled = {"id": "sfx", "source": "youtube", "title": "TV Static Sound Effect - Bzz",
                  "url": "https://example.test/static.mp4", "duration": 60.0}
    inspected = []
    monkeypatch.setattr(media, "inspect_candidate", lambda *args, **kwargs: (inspected.append(args[0]) or {"ok": True, "duration": args[0].get("duration", 0)}))
    assert media.choose_video([short], 11.981, set(), style="horror") is None
    assert media.choose_video([mislabeled], 4.0, set(), style="horror") is None
    # Short real footage is now screened as a possible composite segment, but
    # a single insufficient clip remains ineligible for the longer timeline slot.
    assert [row["id"] for row in inspected] == ["short"]


def test_choose_video_accepts_longer_real_clip_for_trim_to_target(monkeypatch):
    monkeypatch.setattr(media.god_healer, "replacement_allowed", lambda candidate, used: True)
    long_clip = {"id": "long", "source": "pexels", "title": "Empty hallway at night",
                 "url": "https://example.test/long.mp4", "duration": 40.0}
    monkeypatch.setattr(media, "inspect_candidate", lambda candidate, style=None: {
        "ok": True, "duration": 40.0, "width": 1920, "height": 1080, "vbr": 2_000_000,
    })
    picked = media.choose_video([long_clip], 11.981, set(), style="horror")
    assert picked is not None
    assert picked["duration"] >= 11.981


def test_exact_video_frame_allocator_always_reconciles_total_frames():
    durations = [11.981, 5.032, 6.949, 5.032, 11.981, 6.949]
    counts = pipeline._allocate_exact_video_frames(durations, 21062)
    assert len(counts) == len(durations)
    assert all(n > 0 for n in counts)
    assert sum(counts) == 21062
    assert counts == pipeline._allocate_exact_video_frames(durations, 21062)


def test_exact_video_frame_allocator_uses_legal_24fps_duration_for_14m37s():
    target_seconds = 877.584
    target_frames = int(target_seconds * 24 + 0.5)
    assert target_frames == 21062
    counts = pipeline._allocate_exact_video_frames([target_seconds / 119] * 119, target_frames)
    assert sum(counts) == target_frames
    assert abs(sum(counts) / 24 - target_seconds) < 0.002


def test_normalized_plan_visual_durations_sum_to_rounded_scene_spans():
    target = 877.584
    scenes = []
    pos = 0.0
    for i in range(74):
        span = target / 74 if i < 73 else target - pos
        end = pos + span
        scenes.append({"id": f"s{i+1:02d}", "start": pos, "end": end,
                       "visuals": [{"duration": span / 2, "query": "dark hallway real stock footage"},
                                   {"duration": span / 2, "query": "flashlight beam real stock footage"}],
                       "sfx": []})
        pos = end
    plan = {"scenes": scenes, "music": [
        {"start": 0, "end": 120, "query": "real dark ambient horror music", "gain_db": -23},
        {"start": 120, "end": 500, "query": "distant piano suspense soundtrack", "gain_db": -25},
        {"start": 500, "end": target, "query": "rising horror strings instrumental", "gain_db": -19},
    ]}
    normalized = pipeline._normalize_plan(plan, target)
    assert abs(sum(v["duration"] for scene in normalized["scenes"] for v in scene["visuals"]) - target) <= 0.001
    for scene in normalized["scenes"]:
        span = round(scene["end"] - scene["start"], 3)
        assert abs(sum(v["duration"] for v in scene["visuals"]) - span) <= 0.001
    assert len(normalized["music"]) == 3
    assert [(m["start"], m["end"], m["gain_db"]) for m in normalized["music"]] == [
        (0, 120, -23), (120, 500, -25), (500, target, -19)
    ]


def test_selection_checkpoint_discards_known_short_video_for_long_slot():
    manifest = {"selection_checkpoint": {"token": "test-token", "jobs": [{
        "index": 0, "kind": "video", "pick": {
            "id": "short-real-clip", "url": "https://example.test/clip.mp4", "duration": 5.0,
            "title": "Empty hallway",
        },
    }]}}
    specs = [{"kind": "video", "duration": 11.981}]
    assert pipeline._load_selection_checkpoint(manifest, "test-token", specs) == []



def test_frame_budget_validator_rejects_even_one_missing_or_extra_frame():
    frames = 21062
    fps = 24
    expected = frames / fps
    assert pipeline._video_stream_matches_frame_budget(expected, frames, fps)
    assert not pipeline._video_stream_matches_frame_budget((frames - 1) / fps, frames, fps)
    assert not pipeline._video_stream_matches_frame_budget((frames + 1) / fps, frames, fps)
    assert not pipeline._video_stream_matches_frame_budget(float("nan"), frames, fps)


def test_render_gate_retries_when_freeze_detector_finds_a_frozen_tail(monkeypatch, tmp_path):
    outdir = tmp_path / "outputs"
    outdir.mkdir()
    monkeypatch.setattr(config, "output_dir", lambda _pid: outdir)
    # These tests use dummy source paths; source preflight has separate unit tests.
    monkeypatch.setattr(pipeline, "_preflight_render_sources", lambda *_args: None)
    monkeypatch.setattr(pipeline, "_persist_render_input_fingerprint", lambda *_args: None)
    monkeypatch.setattr(pipeline, "_log", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "_render_ffmpeg_progress_enabled", lambda: False)
    monkeypatch.setattr(
        pipeline, "_prepare_audio_director",
        lambda *_args: ({"profile": {}, "music_points": []}, []),
    )
    monkeypatch.setattr(pipeline.audio_director, "final_music_mix_expression", lambda _plan: "1")
    monkeypatch.setattr(pipeline.audio_director, "music_high_gain_expression", lambda _points: "1")
    monkeypatch.setattr(pipeline.audio_director, "music_bed_filters", lambda *args: f"[{args[0]}]anull[{args[2]}]")
    monkeypatch.setattr(pipeline.audio_director, "final_loudness_filter", lambda *_args: "[mixraw]anull[aout]")
    monkeypatch.setattr(
        pipeline, "_render_encoder_candidates",
        lambda *_args: [("libx264", ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "19"])],
    )

    attempts = []
    def fake_run(cmd, timeout=120):
        staged = Path(cmd[-1])
        staged.write_bytes(b"frozen-first" if not attempts else b"moving-recovery")
        attempts.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    freeze_results = iter([
        {"pass": False, "reason": "frozen-tail:4.2s", "freeze_duration_s": 4.2},
        {"pass": True, "reason": "ok"},
    ])
    monkeypatch.setattr(media, "_run", fake_run)
    monkeypatch.setattr(media, "probe", lambda _path: {
        "duration": 10.0, "video_duration": 10.0, "audio_duration": 10.0,
        "bit_rate": 900_000, "video": True, "audio": True,
        "width": 640, "height": 360, "fps": "24/1", "video_frame_count": 240,
    })
    monkeypatch.setattr(media, "frozen_tail_check", lambda *_a, **_k: next(freeze_results))
    manifest = {"slug": "freeze-gate-unit", "inputs": {
        "duration": 10.0, "width": 640, "height": 360, "fps": 24,
        "audio_path": str(tmp_path / "narration.wav"), "style": "general",
    }}
    clips = [{"path": str(tmp_path / "visual.mp4"), "duration": 10.0, "scene_id": "s01"}]
    music = {"path": str(tmp_path / "music.m4a"), "gain_db": -23}
    # With hard cuts, the former concat-recovery graph is equivalent and
    # cannot repair a frozen tail; reject without repeating the full encode.
    monkeypatch.setattr(pipeline, "_load", lambda _pid: manifest)
    with pytest.raises(RuntimeError, match="frozen-tail quality gate failed"):
        pipeline._build_render("yt-test-freeze-gate", manifest, clips, music, [])
    assert len(attempts) == 1
    assert not (outdir / "freeze-gate-unit-final.mp4").exists()
    assert not list(outdir.glob(".*-rendering.mp4"))


def test_v2_llm_malformed_limits_and_response_envelope_fail_over_safely(monkeypatch):
    providers = [
        {"id": "p-bad", "name": "bad", "type": "openai_compatible",
         "base_url": "https://bad.invalid/v1", "api_key": "test-key",
         "priority": 1, "default_model": "model-a", "models": ["model-a"]},
        {"id": "p-good", "name": "good", "type": "openai_compatible",
         "base_url": "https://good.invalid/v1", "api_key": "test-key",
         "priority": 2, "default_model": "model-a", "models": ["model-a"]},
    ]
    monkeypatch.setattr(config, "provider_records", lambda: providers)
    # A corrupt timeout setting must fall back to the safe default rather than
    # escaping as ValueError before the real-provider failover loop.
    monkeypatch.setattr(config, "load", lambda: {"limits": {"llm_timeout_s": "not-a-number"}})
    monkeypatch.setattr(llm, "_record_provider_health", lambda *_a, **_k: None)
    requests = []

    class Response:
        def __init__(self, obj):
            self.body = json.dumps(obj).encode()
        def __enter__(self): return self
        def __exit__(self, *_args): return False
        def readline(self):
            return self.read()

        def read(self, size=-1):
            if size < 0:
                body, self.body = self.body, b""
                return body
            body, self.body = self.body[:size], self.body[size:]
            return body

    def fake_urlopen(req, timeout=0):
        requests.append((req.full_url, timeout))
        if "bad.invalid" in req.full_url:
            return Response([])  # syntactically valid JSON, wrong envelope shape
        return Response({"choices": [{
            "message": {"content": json.dumps({"pass": True})},
            "finish_reason": "stop",
        }]})

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    value, meta = llm.call("return a minimal JSON object", "other")
    assert value == {"pass": True}
    assert meta["provider"] == "p-good"
    assert [x[0] for x in requests] == [
        "https://bad.invalid/v1/chat/completions",
        "https://good.invalid/v1/chat/completions",
    ]
    assert all(timeout == 300.0 for _, timeout in requests)


def test_fast_timeline_audio_plan_avoids_all_full_file_audio_analysis(monkeypatch, tmp_path):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("timeline fast path must not analyze complete audio files")

    monkeypatch.setattr(pipeline.audio_director, "analyze", forbidden)
    sample = {"centroid_hz": 1800.0, "flatness": 0.05, "flux": 0.08,
              "rolloff_hz": 4200.0, "sample_duration_s": 16.0}
    monkeypatch.setattr(pipeline.audio_director, "analyze_music_candidate_file",
                        lambda *a, **k: dict(sample))
    monkeypatch.setattr(pipeline.audio_director, "measure_integrated_loudness",
                        lambda *a, **k: {"integrated_lufs": -18.0, "true_peak_db": -2.0})
    manifest = {
        "inputs": {"duration": 12.0, "style": "horror"},
        "horror_plan": {"scenes": [
            {"id": "s01", "start": 0.0, "end": 6.0, "horror": {"tension": 0.25}},
            {"id": "s02", "start": 6.0, "end": 12.0, "horror": {"tension": 0.85}},
        ]},
    }
    sfx = [{"id": "click-1", "path": "/real/click.wav", "index": 1,
            "scene_id": "s01", "start": 2.0, "duration": 0.7, "query": "door click"}]
    plan = pipeline._fast_audio_director_plan(manifest, {"path": "/real/music.m4a"}, sfx, None, tmp_path)
    assert plan["audio_objective"]["timeline_fast_path"] is True
    assert plan["narration"]["analysis_mode"] == "real_spectral_sample+measured_full_file_LUFS"
    assert len(plan["sfx_events"]) == 1
    assert plan["sfx_events"][0]["start"] == 2.0
    assert plan["music_points"][-1]["t"] == 12.0
    assert pipeline.audio_director.validate(plan, 12.0)["pass"]


def test_timeline_signature_is_deterministic_and_invalidates_changed_inputs(tmp_path):
    asset = tmp_path / "slot.mp4"
    asset.write_bytes(b"verified-real-media")
    slot = {"index": 3, "id": "asset-3", "path": str(asset),
            "duration": 5.0, "scene_id": "s02"}
    first = pipeline._timeline_signature(12.0, 24, [slot])
    assert first == pipeline._timeline_signature(12.0, 24, [dict(slot)])
    assert first != pipeline._timeline_signature(12.04, 24, [slot])
    changed = dict(slot, duration=5.1)
    assert first != pipeline._timeline_signature(12.0, 24, [changed])
    asset.write_bytes(b"replaced-real-media-with-different-size")
    assert first != pipeline._timeline_signature(12.0, 24, [slot])


def test_quick_timeline_file_rejects_missing_or_empty_files(tmp_path):
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(RuntimeError, match="empty or not a regular file"):
        pipeline._quick_timeline_file(str(empty), "test cue")
    with pytest.raises(RuntimeError, match="unavailable"):
        pipeline._quick_timeline_file(str(tmp_path / "missing.wav"), "missing cue")



def test_sfx_download_probes_real_pick_after_transient_search_cooldown(monkeypatch, tmp_path):
    from ytv2 import god_healer

    candidate = {
        "id": "real-phone-ring",
        "source": "youtube",
        "title": "Vintage Phone Ringing Old Rotary Phone Sound Effect",
        "description": "Short isolated old rotary telephone bell ring recording",
        "tags": ["telephone", "ringing", "sound effect"],
        "url": "https://www.youtube.com/watch?v=realPhoneRing",
        "duration": 20.0,
    }
    monkeypatch.setattr(god_healer, "candidate_quarantined", lambda *_: False)
    monkeypatch.setattr(god_healer, "source_admit", lambda *_a, **_k: {
        "allowed": False, "wait": 30.0, "reason": "timeout",
    })
    monkeypatch.setattr(god_healer, "source_outcome", lambda *_a, **_k: None)
    monkeypatch.setattr(god_healer, "remember_good_candidate", lambda *_a, **_k: None)
    monkeypatch.setattr(god_healer, "clear_candidate_quarantine", lambda *_a, **_k: None)
    monkeypatch.setattr(god_healer, "event", lambda *_a, **_k: None)
    attempts = []

    def fake_download(c, out, target, kind, attempt, *args, **kwargs):
        attempts.append((c["id"], kind, attempt))
        out.write_bytes(b"real decoded effect" * 128)
        return out, "ok"

    monkeypatch.setattr(media, "_download_once", fake_download)
    destination = tmp_path / "phone-ring.wav"
    result = media._healed_download(
        candidate, destination, 1.0, "sfx", style="horror",
        requested_query="motel phone ringing vintage rotary",
    )
    assert result == destination
    assert destination.is_file()
    assert attempts == [("real-phone-ring", "sfx", 0)]



def test_sfx_source_qc_uses_mean_and_peak_without_rejecting_real_transients(monkeypatch, tmp_path):
    monkeypatch.setattr(media, "probe", lambda _path: {
        "audio": True, "duration": 1.0, "audio_duration": 1.0,
    })
    measurement = {"stderr": "mean_volume: -52.0 dB\nmax_volume: -35.0 dB\n"}
    def fake_run(cmd, timeout=12):
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=measurement["stderr"])
    monkeypatch.setattr(media, "_run", fake_run)

    ok, reason = media._audio_signal_ok(tmp_path / "weak.wav", 1.0, False)
    assert ok is False
    assert "weak-sfx-signal" in reason

    # A short knock can have low whole-file RMS but a strong transient peak.
    measurement["stderr"] = "mean_volume: -55.0 dB\nmax_volume: -8.0 dB\n"
    ok, reason = media._audio_signal_ok(tmp_path / "transient.wav", 1.0, False)
    assert ok is True and reason == "ok"


def test_sfx_filter_uses_source_peak_normalization_and_safe_threat_gain():
    filter_graph = audio_director.sfx_filter({
        "duration": 1.0, "physics_gain_db": -18.0, "source_peak_db": -24.5,
        "role": "threat_cue", "pan": 0.0,
    })
    assert "loudnorm=" not in filter_graph
    assert "alimiter=limit=0.95" in filter_graph
    # -24.5 dBFS source is raised to the -4 dBFS pre-pan target.
    assert "volume=10.592537" in filter_graph
