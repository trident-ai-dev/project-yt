from __future__ import annotations

from pathlib import Path
import threading
import time

import pytest

from ytv2 import media, retrieval, pipeline
from ytv2.pipeline import (
    _download_asset_coverage,
    _download_coverage_detail,
    _download_review_inventory,
    _mark_reusable_direct_video_sources,
    _minimum_sfx_coverage,
)


def _asset(tmp_path: Path, name: str) -> str:
    p = tmp_path / name
    p.write_bytes(b"verified real asset")
    return str(p)


def test_download_summary_counts_only_real_existing_files_and_unique_slots(tmp_path):
    specs = [
        {"kind": "video", "query": "hallway"},
        {"kind": "video", "query": "front door"},
        {"kind": "music", "query": "dark drone"},
        {"kind": "sfx", "query": "footsteps"},
        {"kind": "sfx", "query": "door creak"},
    ]
    results = [
        {"kind": "video", "index": 0, "path": _asset(tmp_path, "v0.mp4"),
         "visual_qc": {"decision": "pass"}},
        {"kind": "video", "index": 0, "path": _asset(tmp_path, "duplicate.mp4"),
         "visual_qc": {"decision": "pass"}},
        {"kind": "music", "index": 2, "path": _asset(tmp_path, "music.m4a")},
        {"kind": "sfx", "index": 3, "path": _asset(tmp_path, "sfx.wav")},
        {"kind": "sfx", "index": 4, "path": str(tmp_path / "missing.wav")},
    ]

    coverage = _download_asset_coverage(specs, results)

    assert coverage["stock_footage"]["planned"] == 2
    assert coverage["stock_footage"]["found_and_verified"] == 1
    assert coverage["stock_footage"]["missing_indices"] == [1]
    assert coverage["music"]["planned"] == 1
    assert coverage["music"]["found_and_verified"] == 1
    assert coverage["sfx"]["planned"] == 2
    assert coverage["sfx"]["found_and_verified"] == 1
    detail = _download_coverage_detail(coverage)
    assert "Visual coverage: 1/2 slots verified (1 videos + 0 still images)" in detail
    assert "Music: 1/1 required cues found and verified" in detail
    assert "SFX: 1/2 real cues found and verified" in detail


def test_download_review_inventory_lists_each_planned_slot_and_real_found_state(tmp_path):
    specs = [
        {"kind": "video", "query": "empty hallway"},
        {"kind": "sfx", "query": "three hollow knocks"},
        {"kind": "sfx", "query": "woman whispering"},
        {"kind": "music", "query": "low ominous drone"},
    ]
    results = [
        {"kind": "video", "index": 0, "path": _asset(tmp_path, "hallway.mp4"),
         "title": "Empty Hallway Stock Footage", "source": "youtube",
         "visual_qc": {"decision": "pass"}},
        # Wrong category/index must not mark the planned video slot as found.
        {"kind": "sfx", "index": 0, "path": _asset(tmp_path, "wrong-slot.wav"),
         "title": "Knocking", "source": "youtube"},
        {"kind": "sfx", "index": 1, "path": _asset(tmp_path, "knocks.wav"),
         "title": "Three Hollow Knocks", "source": "freesound"},
        {"kind": "sfx", "index": 2, "path": str(tmp_path / "missing-whisper.wav"),
         "title": "Never downloaded", "source": "youtube"},
        {"kind": "music", "index": 3, "path": _asset(tmp_path, "music.wav"),
         "title": "Low Ominous Drone", "source": "youtube"},
    ]

    review = _download_review_inventory(specs, results)

    assert review["coverage"]["stock_footage"] == {
        "planned": 1, "found_and_verified": 1, "missing": 0, "missing_indices": []
    }
    assert review["coverage"]["sfx"]["planned"] == 2
    assert review["coverage"]["sfx"]["found_and_verified"] == 1
    assert review["coverage"]["sfx"]["missing_indices"] == [2]
    assert review["coverage"]["music"]["found_and_verified"] == 1
    assert [(x["index"], x["found"]) for x in review["items"]] == [
        (0, True), (1, True), (2, False), (3, True)
    ]
    assert review["items"][2]["query"] == "woman whispering"
    assert review["items"][2]["title"] == ""


def test_download_review_inventory_excludes_user_removed_audio_from_active_coverage(tmp_path):
    specs = [
        {"kind": "video", "query": "empty hallway"},
        {"kind": "sfx", "query": "three hollow knocks", "user_removed": True},
        {"kind": "sfx", "query": "door creak"},
        {"kind": "music", "query": "low ominous drone"},
    ]
    results = [
        {"kind": "video", "index": 0, "path": _asset(tmp_path, "hallway.mp4"),
         "visual_qc": {"decision": "pass"}},
        {"kind": "sfx", "index": 2, "path": _asset(tmp_path, "creak.wav")},
        {"kind": "music", "index": 3, "path": _asset(tmp_path, "music.wav")},
    ]
    review = _download_review_inventory(specs, results)
    removed = next(x for x in review["items"] if x["kind"] == "sfx" and x["index"] == 1)
    assert removed["user_removed"] is True
    assert removed["found"] is False
    assert review["coverage"]["sfx"]["planned"] == 1
    assert review["coverage"]["sfx"]["found_and_verified"] == 1
    assert review["coverage"]["sfx"]["missing"] == 0


def test_download_review_waits_for_user_and_rejects_missing_sfx(monkeypatch):
    pid = "yt-review-test"
    store = {
        pid: {
            "id": pid,
            "status": "running",
            "status_detail": "",
            "stages": {"download": {"status": "running", "started": 1}},
        }
    }

    def load(project_id):
        return store[project_id]

    def save(project_id, value):
        store[project_id] = value

    def status(project_id, value, detail=""):
        store[project_id]["status"] = value
        store[project_id]["status_detail"] = detail

    monkeypatch.setattr(pipeline, "_load", load)
    monkeypatch.setattr(pipeline, "_save", save)
    monkeypatch.setattr(pipeline, "_status", status)
    monkeypatch.setattr(pipeline, "_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "_log", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "_check_cancel", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "DOWNLOAD_REVIEW_EVENTS", {})

    inventory = {
        "coverage": {
            "stock_footage": {"planned": 2, "found_and_verified": 2, "missing": 0, "missing_indices": []},
            "music": {"planned": 1, "found_and_verified": 1, "missing": 0, "missing_indices": []},
            "sfx": {"planned": 2, "found_and_verified": 1, "missing": 1, "missing_indices": [4]},
        },
        "items": [],
    }
    outcome = {}
    def worker():
        try:
            outcome["result"] = pipeline._await_download_review(pid, inventory)
        except BaseException as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    deadline = time.monotonic() + 2.0
    while store[pid]["status"] != "awaiting_review" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert store[pid]["status"] == "awaiting_review"
    # Proceed is explicit user approval: do not block on missing media counts
    # or require a separate audio-audit signature at this point.
    store[pid]["download_review"]["coverage"]["music"]["missing"] = 1
    assert pipeline.decide_download_review(pid, "proceed") is True
    thread.join(2.0)
    assert not thread.is_alive()
    assert outcome.get("result") == ("proceed", True)
    assert store[pid]["download_review"]["state"] == "accepted"
    assert store[pid]["download_review"]["accepted_missing_sfx"] is True
    assert "error" not in outcome


def test_sfx_coverage_requires_every_llm_planned_real_effect():
    assert _minimum_sfx_coverage(0) == 0
    assert _minimum_sfx_coverage(1) == 1
    assert _minimum_sfx_coverage(4) == 4
    assert _minimum_sfx_coverage(6) == 6
    assert _minimum_sfx_coverage(228) == 228


def test_http_fast_path_only_selects_stable_direct_media():
    assert media.stable_direct_media_url(
        "https://videos.pexels.com/video-files/123/clip-hd.mp4?auto=compress&cs=tinysrgb",
        "video",
    )
    assert not media.stable_direct_media_url(
        "https://cdn.example/clip.mp4?X-Amz-Signature=abc&X-Amz-Expires=50",
        "video",
    )
    assert not media.stable_direct_media_url("https://example.com/watch?id=1", "video")
    assert media.stable_direct_media_url("https://cdn.example/sfx.wav", "sfx")
    assert not media.stable_direct_media_url("https://cdn.example/sfx.wav?token=secret", "sfx")


def test_repeated_source_reuse_only_enables_economical_sources():
    url = "https://videos.pexels.com/video-files/123/clip-hd.mp4"
    jobs = [
        {"kind": "video", "duration": 6.0, "pick": {"url": url, "duration": 20.0, "source": "pexels"}},
        {"kind": "video", "duration": 6.0, "pick": {"url": url, "duration": 20.0, "source": "pexels"}},
        {"kind": "video", "duration": 3.0, "pick": {"url": "https://videos.pexels.com/video-files/456/other.mp4", "duration": 80.0}},
    ]
    groups = _mark_reusable_direct_video_sources(jobs)
    assert len(groups) == 1
    assert jobs[0]["pick"]["_ytv2_allow_http_source"] is True
    assert jobs[1]["pick"]["_ytv2_allow_http_source"] is True
    assert "_ytv2_allow_http_source" not in jobs[2]["pick"]


def test_horror_sfx_search_ladder_covers_all_planned_cue_families():
    cue_queries = {
        "ominous low hum ambient horror": "low electrical hum sound effect",
        "motel phone ringing vintage rotary": "rotary telephone ringing sound effect",
        "phone receiver pickup click": "telephone handset pickup click sound effect",
        "woman whispering close microphone horror": "female whispering voice close microphone",
        "creepy child crying muffled through wall horror": "muffled child crying behind wall",
        "security monitor static buzz electronic hum": "security monitor static noise sound effect",
        "heavy breathing tension horror": "heavy breathing close microphone sound effect",
        "electronic buzz tension rising": "rising electronic buzz sound effect",
        "knocking on wall three times hollow wood horror": "three knocks on hollow wooden wall sound effect",
        "phone ringing sudden loud vintage": "loud vintage telephone ringing sound",
        "phone cord unplug snap click": "telephone cord unplug click sound effect",
        "electronic beep screen activation": "electronic device startup beep sound effect",
        "deep silence ringing ears horror": "tinnitus ringing in ears sound effect",
        "ominous drone fade out horror ending": "low ominous drone fade out sound effect",
    }
    for query, needed_variant in cue_queries.items():
        assert needed_variant in retrieval._sfx_query_variants(query), query


def test_sfx_matcher_accepts_provider_metadata_for_exact_relevant_cue_and_rejects_unrelated():
    candidate = {
        "title": "Telephone Handset Pickup Hangup Plastic Clicking Sound Effect",
        "description": "",
        "tags": [],
        "source": "youtube",
        "duration": 13.0,
        "url": "https://www.youtube.com/watch?v=example",
    }
    assert retrieval._sfx_match_score(candidate, "telephone handset pickup click sound effect") >= 0.75
    assert retrieval._sfx_ready([candidate], "telephone handset pickup click sound effect")
    unrelated = dict(candidate, title="Doorbell Chime Sound Effect")
    assert retrieval._sfx_match_score(unrelated, "telephone handset pickup click sound effect") < 0.75



def test_sfx_context_guard_rejects_related_but_wrong_real_sources():
    phone_ring = {
        "title": "Phone Dial and Ring Sound",
        "description": "",
        "tags": [],
        "source": "youtube",
        "duration": 14,
        "url": "https://www.youtube.com/watch?v=Fk9Uw22cbrU",
    }
    assert retrieval._sfx_match_score(phone_ring, "deep silence ringing ears horror") == 0.0

    phone_pickup = {
        "title": "Clicking Phone Receiver Put Down Pick Up Sound Effect",
        "description": "",
        "tags": [],
        "source": "youtube",
        "duration": 18,
        "url": "https://www.youtube.com/watch?v=lI2iJ2RrB4w",
    }
    assert retrieval._sfx_match_score(phone_pickup, "phone cord unplug snap click") == 0.0

    cctv_mic = {
        "title": "Round Dome Shape Mic Microphone for CCTV, Low Noise High Qualilty Mic for CCTV",
        "description": "",
        "tags": [],
        "source": "youtube",
        "duration": 63,
        "url": "https://www.youtube.com/watch?v=C9f6QGF6Yxo",
    }
    assert not media.sfx_source_is_eligible(cctv_mic)
    assert retrieval._sfx_match_score(cctv_mic, "security monitor static buzz electronic hum") < 0.75

    charging_tutorial = {
        "title": "Samsung Mobile Charging Issue Solved Warning Unplug Charger Immediately",
        "description": "",
        "tags": [],
        "source": "youtube",
        "duration": 154,
        "url": "https://www.youtube.com/watch?v=KOFTKXd7gIU",
    }
    assert not media.sfx_source_is_eligible(charging_tutorial)
    assert retrieval._sfx_match_score(charging_tutorial, "phone cord unplug snap click") < 0.75


def test_horror_cue_priority_uses_static_tinnitus_unplug_and_drone_queries():
    static = retrieval._sfx_query_variants("security monitor static buzz electronic hum")
    tinnitus = retrieval._sfx_query_variants("deep silence ringing ears horror")
    unplug = retrieval._sfx_query_variants("phone cord unplug snap click")
    drone = retrieval._sfx_query_variants("ominous drone fade out horror ending")
    assert static[1] == "security monitor static buzz electronic hum" or static[1].startswith("security monitor static")
    assert any("tinnitus" in x or "ear ringing" in x for x in tinnitus[:8])
    assert any("plugging in unplugging cord sound effect" == x for x in unplug[1:8])
    assert any(("drone" in x and "fade" in x) for x in drone[1:8])
    whisper = retrieval._sfx_query_variants("woman whispering close microphone horror")
    assert "female whisper sound effect no music" in whisper[1:8]


def test_sfx_retrieval_uses_bounded_licensed_provider_api_results(monkeypatch):
    calls = []
    candidate = {
        "id": "freesound:whisper-1", "candidate_id": "freesound:whisper-1",
        "source": "freesound", "category": "sfx", "type": "audio",
        "title": "Female Whisper Isolated Sound Effect",
        "description": "Isolated female whisper recording",
        "tags": ["female", "whisper", "foley", "sound effect"],
        "duration": 12.0, "url": "https://cdn.freesound.org/files/whisper.wav",
        "direct_url": "https://cdn.freesound.org/files/whisper.wav",
    }
    monkeypatch.setattr(retrieval, "_kind_source_enabled", lambda kind: True)
    monkeypatch.setattr(retrieval, "_get_cached", lambda *a, **k: None)
    monkeypatch.setattr(retrieval, "_put_cached", lambda *a, **k: None)
    monkeypatch.setattr(retrieval, "_sfx_ready", lambda rows, _query: list(rows))
    monkeypatch.setattr(retrieval, "_rank_rows", lambda rows, *a, **k: list(rows))
    monkeypatch.setattr(retrieval.media_apis, "search", lambda query, kind, limit, timeout_s: (
        calls.append((query, kind, limit, timeout_s)) or [candidate]
    ))
    rows = retrieval.search_bounded("female whisper sound effect", "sfx", 8, budget_s=3.2)
    assert rows and rows[0]["id"] == "freesound:whisper-1"
    assert calls == [("female whisper sound effect", "sfx", 20, 3.2)]
    assert rows[0]["source"] == "freesound"
    assert not hasattr(retrieval, "_direct_ytdlp_sfx_search")


def test_empty_provider_result_does_not_poison_next_bounded_sfx_query(monkeypatch):
    calls = []
    candidate = {
        "id": "freesound:telephone-1", "source": "freesound", "category": "sfx",
        "type": "audio", "title": "Telephone Ring Isolated Sound Effect",
        "description": "Single telephone ring recording", "tags": ["telephone", "ring"],
        "duration": 3.0, "url": "https://cdn.freesound.org/files/ring.wav",
        "direct_url": "https://cdn.freesound.org/files/ring.wav",
    }
    def api(query, kind, limit, timeout_s):
        calls.append(query)
        return [] if len(calls) == 1 else [candidate]
    monkeypatch.setattr(retrieval, "_kind_source_enabled", lambda kind: True)
    monkeypatch.setattr(retrieval, "_get_cached", lambda *a, **k: None)
    monkeypatch.setattr(retrieval, "_put_cached", lambda *a, **k: None)
    monkeypatch.setattr(retrieval, "_sfx_ready", lambda rows, _query: list(rows))
    monkeypatch.setattr(retrieval, "_rank_rows", lambda rows, *a, **k: list(rows))
    monkeypatch.setattr(retrieval.media_apis, "search", api)
    first = retrieval.search_bounded("telephone ring", "sfx", 8, budget_s=4.0, force_refresh=True)
    second = retrieval.search_bounded("telephone ring", "sfx", 8, budget_s=4.0, force_refresh=True)
    assert first == []
    assert second and second[0]["id"] == "freesound:telephone-1"
    assert calls == ["telephone ring", "telephone ring"]


def test_sfx_context_match_accepts_exact_static_unplug_beep_and_tinnitus_events():
    samples = [
        ("security monitor static buzz electronic hum", "TV Static Sound Effect - Bzz", True),
        ("phone cord unplug snap click", "Plugging In/Unplugging Cord HQ Sound Effects", True),
        ("electronic beep screen activation", "System Startup Beep Sound Effect", True),
        ("deep silence ringing ears horror", "Flashbang Ringing In Ears Sound Effect", True),
        ("deep silence ringing ears horror", "Phone Dial and Ring Sound", False),
        ("phone cord unplug snap click", "Clicking Phone Receiver Put Down Pick Up Sound Effect", False),
        ("security monitor static buzz electronic hum", "Dome Shape Mic Microphone for CCTV", False),
        ("electronic beep screen activation", "Telephone Ringing Sound Effect", False),
    ]
    for query, title, expected in samples:
        candidate = {
            "title": title,
            "description": "",
            "tags": [],
            "source": "ytsearch",
            "duration": 12.0,
            "url": "https://www.youtube.com/watch?v=cue-test",
        }
        ready = retrieval._sfx_ready([candidate], query)
        assert bool(ready) is expected, (query, title, retrieval._sfx_match_score(candidate, query))
