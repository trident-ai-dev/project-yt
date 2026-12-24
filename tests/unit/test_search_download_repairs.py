from __future__ import annotations

from ytv2 import media, pipeline, god_healer


def test_recovery_synonym_cannot_replace_original_visual_subject():
    query = "silver dish candy pieces"
    wrong = {
        "id": "wrong-drawer", "source": "pexels",
        "title": "Paper drawer box much popular for online selling",
        "description": "A packaging drawer for an online product.",
        "tags": ["paper", "box", "packaging"],
    }
    tagged = pipeline._tag_video_candidate_for_target(
        wrong, query,
        ["open wooden drawer close up stock footage", "hand placing paper inside drawer"],
    )
    assert tagged is None
    assert not media.video_candidate_matches_query(query, {
        **wrong, "retrieval_recovery_target_query": query,
        "retrieval_recovery_query": "open wooden drawer close up stock footage",
    })


def test_relevant_visual_source_still_matches_original_subject():
    query = "field notebook rules handwritten"
    candidate = {
        "id": "notebook-writing", "source": "pexels",
        "title": "Person Writing Rules in a Field Notebook",
        "description": "Close view of handwritten instructions on notebook pages.",
        "tags": ["notebook", "writing", "handwriting", "paper"],
    }
    assert media.video_candidate_matches_query(query, candidate)
    tagged = pipeline._tag_video_candidate_for_target(
        candidate, query, ["ranger station desk paperwork stock footage"],
    )
    assert tagged is not None
    assert tagged["retrieval_recovery_target_query"] == query


def test_unlicensed_general_platform_video_is_not_stock_footage():
    candidate = {
        "id": "yt-search-result", "source": "ytsearch",
        "title": "A dark hallway stock footage",
        "url": "https://www.youtube.com/watch?v=abcdefghijk",
        "duration": 30,
    }
    assert not media.video_source_is_eligible(candidate)
    assert media.video_source_is_eligible({
        **candidate, "license": "https://creativecommons.org/licenses/by/4.0/"
    })


def test_visual_reuse_stops_after_one_alternate_cut(monkeypatch):
    candidate = {
        "id": "same-clip", "source": "pexels",
        "url": "https://videos.pexels.com/video-files/123/clip.mp4",
        "title": "Dark empty hallway corridor",
        "description": "An empty dark hallway corridor.",
        "tags": ["hallway", "corridor"],
        "duration": 50.0,
        "source_quality": {"ok": True, "duration": 50.0},
    }
    monkeypatch.setattr(god_healer, "candidate_quarantined", lambda _c: False)
    monkeypatch.setattr(god_healer, "source_admit", lambda *_a, **_k: {"allowed": True})
    too_many, _ = pipeline._fallback_real_video_pick(
        [], [candidate], 8.0, {"same-clip"}, {"Dark empty hallway corridor"},
        "horror", {"motif": "hallway"}, {"same-clip": 2},
        allow_reuse=True, requested_query="dark hallway corridor",
    )
    assert too_many is None


def test_aggregate_universal_router_never_cools_every_provider(tmp_path, monkeypatch):
    monkeypatch.setattr(god_healer, "_state_path", lambda: tmp_path / "healer.json")
    god_healer.reset_runtime()
    try:
        god_healer.source_outcome("universal", "video", False, "rate_limit", phase="search")
        state = god_healer.source_admit("universal", "video", "search")
        assert state["allowed"] is True
        assert god_healer._load()["sources"]["universal|stock"]["cooldown_until"] == 0
    finally:
        god_healer.reset_runtime()



def test_legacy_fast_healer_never_disables_source_for_local_budget(monkeypatch):
    from app.mcp import healer as legacy
    key = "budget-test.example|stock|search"
    monkeypatch.setattr(legacy, "_FAST_MEDIA", {
        key: {
            "tokens": 0.0, "ts": 0.0, "last": 0.0, "cooldown": 0.0,
            "cause": "", "fails": 0, "ok": 4, "recoveries": 0,
        }
    })
    result = legacy.media_admit("budget-test.example", "stock", "search")
    assert result["allowed"] is True
    assert result["reason"] in {"ok", "soft_budget_bypassed"}


def test_transient_failure_does_not_create_provider_cooldown(tmp_path, monkeypatch):
    monkeypatch.setattr(god_healer, "_state_path", lambda: tmp_path / "healer.json")
    god_healer.reset_runtime()
    try:
        god_healer.source_outcome("pexels", "video", False, "timeout", 1.0, "search")
        state = god_healer._load()["sources"]["pexels.com|stock"]
        assert state["cooldown_until"] == 0
        admitted = god_healer.source_admit("pexels", "video", "search")
        assert admitted["allowed"] is True
    finally:
        god_healer.reset_runtime()



def test_stock_tags_can_confirm_secondary_subject_without_query_echo():
    candidate = {
        "id": "hallway-door",
        "source": "pexels",
        "title": "A dark hallway with a light on the wall",
        "description": "Empty interior corridor with a closed door at the far end.",
        "tags": ["hallway", "corridor", "door", "doorway", "interior"],
        # Provider keywords are deliberately not consulted by the matcher.
        "keywords": ["silver dish candy pieces"],
    }
    assert media.video_candidate_matches_query("dark hallway door close up", candidate)


def test_stock_tags_cannot_turn_packaging_into_candy_dish():
    candidate = {
        "id": "drawer-box",
        "source": "pexels",
        "title": "Paper drawer box much popular for online selling",
        "description": "Packaging drawer for an online store.",
        "tags": ["paper", "box", "packaging", "drawer"],
    }
    assert not media.video_candidate_matches_query("silver dish candy pieces", candidate)


def test_final_recovery_budget_is_short_for_a_single_gap():
    budget = pipeline._final_selection_recovery_budget_s(14.0, 1, 0)
    assert budget == 60.0
    assert budget < 1200.0


def test_final_recovery_budget_scales_with_long_narrations_and_audio_cues():
    budget = pipeline._final_selection_recovery_budget_s(1140.0, 10, 4)
    assert budget == 164.0


def test_final_recovery_budget_has_a_hard_upper_bound():
    budget = pipeline._final_selection_recovery_budget_s(20_000.0, 500, 100)
    assert budget == 720.0


def test_music_prefetch_budget_scales_and_respects_remaining_time():
    assert pipeline._shared_music_prefetch_budget_s(14.0, 40.0) == 10.0
    assert pipeline._shared_music_prefetch_budget_s(1140.0, 40.0) == 23.0
    assert pipeline._shared_music_prefetch_budget_s(10_000.0, 4.0) == 4.0
    assert pipeline._shared_music_prefetch_budget_s(30.0, 0.0) == 0.0


def _mixkit_music_fixture(*, license_ok=True, track_id="615", tags=None):
    import json
    from app.mcp.freesources import _parse_mixkit_music_page

    tags = tags or ["Mysterious", "Atmospheric", "Synth", "Cinematic", "Instrumental"]
    record = {
        "@type": "MusicRecording",
        "name": "Tapis",
        "genre": "Film Score",
        "byArtist": "Test artist",
        "duration": "PT2M43S",
        "url": f"https://assets.mixkit.co/music/{track_id}/{track_id}.mp3",
        "copyrightNotice": "Mixkit Stock Music Free License" if license_ok else "Unknown",
        "encodingFormat": "audio/mpeg",
        "isAccessibleForFree": True,
        "license": "https://mixkit.co/license/#musicFree" if license_ok else "https://example.invalid/license",
    }
    card_tags = "".join(
        f'<a class="meta-links__link" href="/free-stock-music/tag/{x.lower()}/">{x}</a>'
        for x in tags
    )
    page = (
        '<script type="application/ld+json">'
        + json.dumps({"@context": "https://schema.org", "@type": "ItemList",
                      "itemListElement": [record]})
        + '</script>'
        + '<div class="item-grid__item"><div '
        + f'data-audio-player-item-id-value="{track_id}" '
        + f'data-audio-player-preview-url-value="{record["url"]}"></div>'
        + '<h2 class="item-grid-card__title">Tapis</h2>'
        + '<p class="item-grid-music-preview__author">by Test artist</p>'
        + f'<div data-test-id="duration">2:43</div>{card_tags}</div>'
    )
    return _parse_mixkit_music_page(
        page.encode(), "/free-stock-music/tag/instrumental/"
    )


def test_mixkit_music_category_paths_expand_to_real_taxonomy_pages():
    from app.mcp.freesources import _mixkit_music_page_paths

    paths = _mixkit_music_page_paths("dark ambient horror drone instrumental no vocals")
    assert "/free-stock-music/tag/horror/" in paths
    assert "/free-stock-music/tag/drone-music/" in paths
    assert "/free-stock-music/tag/instrumental/" in paths
    assert "/free-stock-music/ambient/" in paths
    assert len(paths) <= 5


def test_mixkit_parser_requires_explicit_free_license_and_real_track_card():
    from app.mcp.freesources import _parse_mixkit_music_page

    accepted = _mixkit_music_fixture()
    assert len(accepted) == 1
    row = accepted[0]
    assert row["source"] == "mixkit"
    assert row["title"] == "Tapis"
    assert row["duration"] == 163.0
    assert row["license_verified"] is True
    assert row["license"] == "Mixkit Stock Music Free License"
    assert row["license_url"] == "https://mixkit.co/license/#musicFree"
    assert row["vocal_screen_required"] is False
    rejected = _mixkit_music_fixture(license_ok=False)
    assert rejected == []


def test_mixkit_metadata_vocal_deferral_is_narrow_and_still_requires_classifier():
    from ytv2 import retrieval

    trusted = {
        "id": "mixkit-music-188", "source": "mixkit", "title": "Echoes",
        "description": "Mixkit free stock music recording. Genre: Atmospheres.",
        "tags": ["Horror", "Drone Music", "Eerie"],
        "license": "Mixkit Stock Music Free License",
        "license_url": "https://mixkit.co/license/#musicFree",
        "license_verified": True, "music_recording_verified": True,
        "vocal_screen_required": True,
    }
    ok, reason = retrieval._music_vocal_metadata_guard(trusted)
    assert ok is True
    assert "mandatory real-audio vocal classifier" in reason
    wrong_source = {**trusted, "source": "youtube"}
    assert retrieval._music_vocal_metadata_guard(wrong_source)[0] is False
    wrong_license = {**trusted, "license_verified": False}
    assert retrieval._music_vocal_metadata_guard(wrong_license)[0] is False


def test_mixkit_horror_drone_candidate_matches_cue_but_vocal_gate_is_deferred():
    from ytv2 import retrieval

    candidate = {
        "id": "mixkit-music-188", "source": "mixkit", "title": "Echoes",
        "description": "Mixkit free stock music recording. Genre: Atmospheres.",
        "tags": ["Horror", "Drone Music", "Eerie", "Atmospheric", "Synth", "Thriller"],
        "duration": 226.0,
        "url": "https://assets.mixkit.co/music/188/188.mp3",
        "license": "Mixkit Stock Music Free License",
        "license_url": "https://mixkit.co/license/#musicFree",
        "license_verified": True, "music_recording_verified": True,
        "vocal_screen_required": True,
    }
    fit = retrieval._music_candidate_compatibility(
        candidate, "dark ambient horror drone instrumental no vocals", "horror"
    )
    assert fit["eligible"] is True
    assert {"mood", "texture"}.issubset(set(fit["matched_cue_groups"]))
    assert retrieval._music_vocal_metadata_guard(candidate)[0] is True


def test_hit_to_candidate_preserves_verified_mixkit_license_and_vocal_flag():
    from app.mcp.universal_source import Hit
    from ytv2.retrieval import _from_hit

    hit = Hit(
        url="https://assets.mixkit.co/music/615/615.mp3",
        source="mixkit", kind="music", title="Tapis",
        description="horror mysterious atmospheric synth instrumental",
        tags=["Horror", "Mysterious", "Atmospheric", "Synth", "Instrumental"],
        duration=163.0, origin="mixkit-music-615",
        license="Mixkit Stock Music Free License",
        license_url="https://mixkit.co/license/#musicFree",
        license_verified=True, vocal_screen_required=False,
        music_recording_verified=True,
    )
    row = _from_hit(hit, "music", "horror mysterious atmospheric synth instrumental")
    assert row["license_verified"] is True
    assert row["license_url"] == "https://mixkit.co/license/#musicFree"
    assert row["vocal_screen_required"] is False


def test_music_search_can_finish_from_one_trusted_catalog(monkeypatch):
    from app.mcp.universal_source import Hit, UniversalSource

    src = UniversalSource(timeout=45, workers=4)
    calls = []

    def one_catalog(query, kind, per_source, limit, **kwargs):
        calls.append((query, kind, kwargs.get("broad", False)))
        return [
            Hit(
                url=f"https://assets.mixkit.co/music/{i}/{i}.mp3",
                source="mixkit", kind="music", title=f"Horror drone {i}",
                description="licensed horror drone score instrumental",
                duration=180.0, origin=f"mixkit-{i}",
                license="Mixkit Stock Music Free License",
                license_verified=True,
            )
            for i in range(8)
        ]

    monkeypatch.setattr(src, "_search_all", one_catalog)
    monkeypatch.setattr(src, "_enrich", lambda rows, kind, query, budget_s=None: rows)
    monkeypatch.setattr(src, "_rank", lambda rows, kind: rows)
    results = src.find(
        "horror drone instrumental", kind="music", limit=8,
        per_source=8, variants=1, expand=False, use_reach=False, budget_s=3.0,
    )
    assert len(results) == 8
    assert calls == [(["horror drone instrumental"], "music", False)]



def test_grouped_sfx_download_materializes_master_as_a_final_asset_slot(tmp_path, monkeypatch):
    from pathlib import Path

    pid = "test-sfx-final-slot-materialization"
    project_root = tmp_path / "project"
    work = project_root / "assets"
    work.mkdir(parents=True)
    monkeypatch.setattr(pipeline.config, "work_dir", lambda _pid: project_root)
    monkeypatch.setattr(pipeline, "_checkpoint_download_rows", lambda *_a, **_k: None)
    monkeypatch.setattr(pipeline, "_log", lambda *_a, **_k: None)
    monkeypatch.setattr(pipeline.media, "audio_content_sha256", lambda _path: "a" * 64)

    def fake_download_audio(_pick, output_path, *_args, **_kwargs):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"verified-real-source-audio")
        return output_path

    monkeypatch.setattr(pipeline.media, "download_audio", fake_download_audio)
    monkeypatch.setattr(pipeline.media, "_audio_signal_ok", lambda path, target, music: (True, "ok"))
    monkeypatch.setattr(pipeline.media, "search", lambda *args, **kwargs: [])
    pick = {
        "id": "real-freesound-door-knock",
        "candidate_id": "real-freesound-door-knock",
        "source": "freesound",
        "title": "Three wooden door knocks sound effect",
        "description": "A close recording of three wooden door knocks",
        "tags": ["wooden", "door", "knock", "sound effect"],
        "duration": 4.0,
        "url": "https://freesound.org/people/example/sounds/door-knock/",
        "page_url": "https://freesound.org/people/example/sounds/door-knock/",
        "license": "https://creativecommons.org/licenses/by/4.0/",
    }
    job = {
        "kind": "sfx", "index": 1,
        "query": "wooden door knock three times",
        "duration": 0.8, "pick": pick,
    }
    manifest = {
        "inputs": {
            "style": "horror",
            "audio_path": str(tmp_path / "narration.wav"),
        }
    }
    results = []
    failures = []

    pipeline._download_grouped_sfx_slots(
        pid, [job], results, work, manifest, set(), failures
    )

    assert failures == []
    assert len(results) == 1
    final_path = Path(results[0]["path"])
    assert final_path == work / "sfx-001.wav"
    assert final_path.is_file() and final_path.stat().st_size > 0
    assert results[0]["source"] == "freesound"
    assert results[0]["id"] == pick["id"]
    assert not results[0].get("temporary_source_bed")

    # Run the exact path/uniqueness gate that rejected the original E2E result.
    accepted = pipeline._deduplicate_sfx_rows_for_review(pid, results)
    assert len(accepted) == 1
    assert accepted[0]["checks"]["downloaded_from_real_source"] is True



def test_grouped_sfx_download_retries_a_query_matched_fallback_after_weak_primary(tmp_path, monkeypatch):
    from pathlib import Path

    pid = "test-sfx-audibility-fallback"
    project_root = tmp_path / "project"
    work = project_root / "assets"
    work.mkdir(parents=True)
    monkeypatch.setattr(pipeline.config, "work_dir", lambda _pid: project_root)
    monkeypatch.setattr(pipeline, "_checkpoint_download_rows", lambda *_a, **_k: None)
    monkeypatch.setattr(pipeline, "_log", lambda *_a, **_k: None)
    monkeypatch.setattr(pipeline.media, "_audio_signal_ok", lambda path, target, music: (True, "ok"))
    attempted = []

    primary = {
        "id": "weak-door-knock-preview", "candidate_id": "weak-door-knock-preview",
        "source": "freesound", "title": "Wooden door knock single sound effect",
        "description": "Short recording of one wooden door knock",
        "tags": ["wooden", "door", "knock", "sound effect"], "duration": 5.0,
        "url": "https://freesound.org/people/example/sounds/weak/",
        "page_url": "https://freesound.org/people/example/sounds/weak/",
    }
    fallback = {
        "id": "clear-door-knock-recording", "candidate_id": "clear-door-knock-recording",
        "source": "freesound", "title": "Clear wooden door knock sound effect",
        "description": "Clean close-mic recording of a single wooden door knock",
        "tags": ["wooden", "door", "knock", "foley", "sound effect"], "duration": 4.0,
        "url": "https://freesound.org/people/example/sounds/clear/",
        "page_url": "https://freesound.org/people/example/sounds/clear/",
    }

    def fake_download_audio(candidate, output_path, *_args, **_kwargs):
        attempted.append(candidate["id"])
        if candidate["id"] == primary["id"]:
            raise RuntimeError("near-silent-audio: weak primary preview")
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"clean decoded SFX source")
        return output_path

    monkeypatch.setattr(pipeline.media, "download_audio", fake_download_audio)
    job = {
        "kind": "sfx", "index": 4, "query": "wooden door knock single",
        "duration": 0.8, "pick": primary, "fallback_candidates": [fallback],
    }
    manifest = {"inputs": {"style": "horror", "audio_path": str(tmp_path / "narration.wav")}}
    results = []
    failures = []

    pipeline._download_grouped_sfx_slots(
        pid, [job], results, work, manifest, set(), failures
    )

    assert attempted == [primary["id"], fallback["id"]]
    assert failures == []
    assert len(results) == 1
    assert results[0]["id"] == fallback["id"]
    assert results[0]["pick"]["title"] == fallback["title"]
    assert Path(results[0]["path"]).is_file()



def test_music_sidecar_snapshot_preserves_verified_catalog_license():
    candidate = {
        "id": "mixkit-feedback-dreams",
        "source": "mixkit",
        "title": "Feedback Dreams",
        "url": "https://assets.mixkit.co/music/588/588.mp3",
        "license": "Mixkit Stock Music Free License",
        "license_url": "https://mixkit.co/license/#musicFree",
        "license_verified": True,
        "vocal_screen_required": True,
    }
    snapshot = media._music_candidate_snapshot(candidate)
    assert snapshot["license"] == "Mixkit Stock Music Free License"
    assert snapshot["license_url"] == "https://mixkit.co/license/#musicFree"
    assert snapshot["license_verified"] is True
    assert snapshot["vocal_screen_required"] is True



def test_verified_mixkit_musicrecording_tags_do_not_masquerade_as_sfx():
    from ytv2 import retrieval

    candidate = {
        "id": "mixkit-echoes",
        "source": "mixkit",
        "title": "Echoes",
        "description": "Mixkit free stock music recording. Genre: Atmospheres.",
        "tags": ["Horror", "Atmospheres", "Drone Music", "Eerie", "Sound Effects", "Synth"],
        "license": "Mixkit Stock Music Free License",
        "license_url": "https://mixkit.co/license/#musicFree",
        "license_verified": True,
        "music_recording_verified": True,
        "vocal_screen_required": True,
        "duration": 226.0,
    }
    assert retrieval._music_content_score(candidate) >= 3.0
    assert retrieval._music_ready([candidate]) == [candidate]
    fit = retrieval._music_candidate_compatibility(
        candidate, "dark ambient horror drone instrumental no vocals", "horror"
    )
    assert fit["eligible"] is True

    # The same category words from an unverified source remain rejected.
    unverified = {**candidate, "source": "unknown-site", "license_verified": False}
    assert retrieval._music_content_score(unverified) < 3.0
    assert retrieval._music_ready([unverified]) == []


def test_verified_mixkit_music_recording_is_not_rejected_by_generic_sound_effect_tag():
    from ytv2 import retrieval

    candidate = {
        "id": "mixkit-echoes", "source": "mixkit",
        "title": "Echoes",
        "description": "Mixkit free stock music recording. Genre: Atmospheres.",
        "tags": ["Horror", "Drone Music", "Atmospheres", "Eerie", "Sound Effects", "Synth"],
        "duration": 226.0,
        "url": "https://assets.mixkit.co/music/615/615.mp3",
        "license": "Mixkit Stock Music Free License",
        "license_url": "https://mixkit.co/license/#musicFree",
        "license_verified": True,
        "music_recording_verified": True,
        "vocal_screen_required": True,
    }
    assert retrieval._music_content_score(candidate) >= 3.0
    assert retrieval._music_ready([candidate]) == [candidate]
    ok, reason = retrieval._music_vocal_metadata_guard(candidate)
    assert ok is True
    assert "mandatory real-audio vocal classifier" in reason


def test_untyped_or_unlicensed_mixkit_result_does_not_get_music_recording_exception():
    from ytv2 import retrieval

    base = {
        "id": "mixkit-echoes", "source": "mixkit",
        "title": "Echoes", "description": "Mixkit free stock music recording.",
        "tags": ["Horror", "Drone Music", "Sound Effects"],
        "duration": 226.0,
        "url": "https://assets.mixkit.co/music/615/615.mp3",
        "license": "Mixkit Stock Music Free License",
        "license_url": "https://mixkit.co/license/#musicFree",
        "license_verified": True, "vocal_screen_required": True,
    }
    untyped = {**base, "music_recording_verified": False}
    assert retrieval._music_content_score(untyped) < 3.0
    assert retrieval._music_vocal_metadata_guard(untyped)[0] is False
    unlicensed = {**base, "license_verified": False, "music_recording_verified": True}
    assert retrieval._music_content_score(unlicensed) < 3.0
    assert retrieval._music_vocal_metadata_guard(unlicensed)[0] is False


def test_stock_catalog_sparse_metadata_accepts_core_of_multianchor_visual():
    # This is the exact kind of stock result Project YT was losing: the title
    # proves the central action/subject while provider tags can omit incidental
    # details such as the hand or camera framing. Final five-frame QC remains.
    candidate = {
        "id": "notebook-writing", "source": "pexels",
        "url": "https://videos.pexels.com/video-files/1/test.mp4",
        "title": "Clerk Writing In Notebook",
        "description": "A clerk writes notes on notebook pages at a desk.",
        "tags": ["notebook", "writing", "desk", "paper"],
        "duration": 45.0, "width": 1280, "height": 720,
    }
    assert media.video_candidate_matches_query(
        "clerk writing notebook shift log",
        candidate,
    )


def test_sparse_stock_tags_still_reject_unrelated_candidate():
    candidate = {
        "id": "paper-box", "source": "pexels",
        "url": "https://videos.pexels.com/video-files/2/test.mp4",
        "title": "Paper drawer box for online selling",
        "description": "Packaging for an online product.",
        "tags": ["paper", "box", "packaging"],
        "duration": 45.0, "width": 1280, "height": 720,
    }
    assert not media.video_candidate_matches_query("silver dish candy pieces", candidate)
