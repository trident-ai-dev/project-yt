"""Regressions for download recovery correctness and cache freshness."""
from __future__ import annotations

import json
import time

import pytest

from ytv2 import god_healer, media, pipeline, retrieval


def test_legacy_empty_retrieval_cache_entry_is_treated_as_miss(monkeypatch, tmp_path):
    """An old negative result must not suppress a real search for six hours."""
    home = tmp_path / ".project-yt"
    cache_dir = home / "cache"
    cache_dir.mkdir(parents=True)
    monkeypatch.setattr(retrieval.config, "HOME", home)
    monkeypatch.setattr(retrieval, "_cache_loaded", False)
    monkeypatch.setattr(retrieval, "_cache_home", None)
    monkeypatch.setattr(retrieval, "_memory_cache", {})
    now = time.time()
    negative_key = retrieval._cache_key("old unavailable query", "video")
    positive_key = retrieval._cache_key("known working query", "video")
    (cache_dir / "retrieval_cache.json").write_text(json.dumps({
        negative_key: [now - 20, []],
        positive_key: [now - 20, [{"id": "clip-1", "url": "https://example.invalid/clip.mp4"}]],
    }), encoding="utf-8")

    assert retrieval._get_cached("old unavailable query", "video") is None
    positive = retrieval._get_cached("known working query", "video")
    assert positive and positive[0]["id"] == "clip-1"
    assert negative_key not in retrieval._memory_cache


def test_video_recovery_variants_mix_subject_synonyms_and_retrievers():
    query = "old newspaper clipping fire headline"
    variants = pipeline._video_recovery_query_variants(query, "horror", {}, limit=12)
    assert variants[0] == query
    assert len(variants) >= 6
    assert len({v.casefold() for v in variants}) == len(variants)
    assert any("newspaper" in v.lower() for v in variants[1:])


def test_existing_real_candidate_is_not_selected_without_current_scene_vlm_pass():
    query = "old newspaper clipping fire headline"
    variants = pipeline._video_recovery_query_variants(query, "horror", {}, limit=12)
    relevant = {
        "id": "newspaper-clip", "title": "Old Newspaper Clipping With Fire Headline",
        "description": "Yellowed newspaper clipping with a fire headline on a wooden desk",
        "tags": ["old newspaper", "clipping", "fire", "headline"], "source": "pexels",
        "width": 1280, "height": 720, "duration": 8,
        "url": "https://videos.pexels.com/video-files/newspaper.mp4",
    }
    tagged = pipeline._tag_video_candidate_for_target(relevant, query, variants)
    # Metadata does not establish that the image sequence contains a fire headline.
    # Reject it before vision rather than treating a loose newspaper title as a match.
    assert tagged is None
    picked, _reason = pipeline._fallback_real_video_pick(
        [relevant], [], 6.0, set(), set(), "horror", {}, allow_reuse=False,
        requested_query=query,
    )
    assert picked is None

def test_sfx_download_failure_does_not_raise_undefined_music_flag(monkeypatch, tmp_path):
    candidate = {"id": "fake-test-id", "source": "unit-test", "url": "https://example.invalid/effect.wav",
                 "title": "wooden door knock", "duration": 5, "license": "test-only"}
    monkeypatch.setattr(media, "sfx_source_is_eligible", lambda _c: True)
    monkeypatch.setattr(god_healer, "source_admit", lambda *_a, **_k: {"allowed": True})
    monkeypatch.setattr(god_healer, "candidate_quarantined", lambda _c: False)
    monkeypatch.setattr(god_healer, "source_outcome", lambda *_a, **_k: None)
    monkeypatch.setattr(god_healer, "quarantine_candidate", lambda *_a, **_k: None)
    monkeypatch.setattr(god_healer, "clear_candidate_quarantine", lambda *_a, **_k: None)
    monkeypatch.setattr(god_healer, "ASSET_MAX_ATTEMPTS", 1)
    monkeypatch.setattr(media, "_download_budget_seconds", lambda *_a, **_k: 12.0)
    monkeypatch.setattr(media, "_download_attempt_timeout", lambda *_a, **_k: 5.0)
    monkeypatch.setattr(media, "_download_once", lambda *_a, **_k: (None, "timeout"))
    monkeypatch.setattr(media, "_replacement_candidates", lambda *_a, **_k: [])

    with pytest.raises(media.MediaError, match="timeout") as exc:
        media._healed_download(candidate, tmp_path / "cue.wav", 2.0, "sfx", used=set())
    assert "is_music" not in str(exc.value)


@pytest.mark.parametrize(("query", "required_variant"), [
    ("elderly woman porch immaculate", "elderly woman sitting on front porch stock footage"),
    ("arthur tenant story flashback eighties", "1980s apartment interior stock footage"),
    ("voice sounding like narrator daniel", "man recording narration at microphone stock footage"),
    ("mrs bell staring brass key arthur", "elderly woman examining an old brass key stock footage"),
    ("power blink lights flicker", "flickering lights in dark room stock footage"),
])
def test_recovery_query_ladder_translates_story_text_to_visible_shots(query, required_variant):
    variants = pipeline._video_recovery_query_variants(query, "horror", {}, limit=20)
    assert variants[0] == query
    assert required_variant in variants
    assert len({row.casefold() for row in variants}) == len(variants)



def test_sfx_recovery_uses_only_current_licensed_provider_api(monkeypatch):
    from ytv2 import retrieval
    candidate = {
        "id": "freesound:door-knock", "source": "freesound", "category": "sfx",
        "type": "audio", "title": "Wooden Door Knock Three Times Isolated Foley",
        "description": "Three close microphone knocks on a wooden door",
        "tags": ["wooden", "door", "knock", "foley"], "duration": 4.0,
        "url": "https://cdn.freesound.org/files/door-knock.wav",
        "direct_url": "https://cdn.freesound.org/files/door-knock.wav",
    }
    calls = []
    monkeypatch.setattr(retrieval, "_kind_source_enabled", lambda kind: True)
    monkeypatch.setattr(retrieval, "_get_cached", lambda *a, **k: None)
    monkeypatch.setattr(retrieval, "_put_cached", lambda *a, **k: None)
    monkeypatch.setattr(retrieval.media_apis, "search", lambda query, kind, limit, timeout_s: (
        calls.append((query, kind)) or [candidate]
    ))
    rows = retrieval.search_bounded("wooden door knock three times", "sfx", 8,
                                    style="horror", budget_s=5.0)
    assert rows and rows[0]["id"] == "freesound:door-knock"
    assert calls == [("wooden door knock three times", "sfx")]
    assert all(row.get("source") in {"freesound", "soundza"} for row in rows)

def test_irrelevant_api_metadata_is_rejected_without_legacy_extractor_fallback(monkeypatch):
    from ytv2 import retrieval
    irrelevant = {
        "id": "freesound:unrelated", "source": "freesound", "category": "sfx",
        "type": "audio", "title": "A cheerful orchestral song",
        "description": "Happy music with lyrics", "tags": ["song", "music"],
        "duration": 180.0, "url": "https://cdn.freesound.org/files/song.mp3",
        "direct_url": "https://cdn.freesound.org/files/song.mp3",
    }
    calls = []
    monkeypatch.setattr(retrieval, "_kind_source_enabled", lambda kind: True)
    monkeypatch.setattr(retrieval, "_get_cached", lambda *a, **k: None)
    monkeypatch.setattr(retrieval, "_put_cached", lambda *a, **k: None)
    monkeypatch.setattr(retrieval.media_apis, "search", lambda query, kind, limit, timeout_s: (
        calls.append((query, kind)) or [irrelevant]
    ))
    rows = retrieval.search_bounded("wooden door knock three times", "sfx", 8,
                                    style="horror", budget_s=5.0)
    assert rows == []
    assert calls == [("wooden door knock three times", "sfx")]
