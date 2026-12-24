from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ytv2 import pipeline  # noqa: E402


def test_global_video_fallback_skips_source_in_download_cooldown(monkeypatch):
    candidates = [
        {"id": "p1", "candidate_id": "p1", "source": "pexels", "title": "A dark hallway", "duration": 20, "ytv2_visual_verified": True, "visual_qc": {"decision": "pass"}},
        {"id": "m1", "candidate_id": "m1", "source": "mixkit", "title": "A dark hallway", "duration": 20, "ytv2_visual_verified": True, "visual_qc": {"decision": "pass"}},
    ]
    monkeypatch.setattr(pipeline.god_healer, "candidate_quarantined", lambda _c: False)
    monkeypatch.setattr(
        pipeline.god_healer, "source_admit",
        lambda source, kind, phase: {"allowed": source != "pexels", "reason": "unknown", "wait": 90},
    )
    monkeypatch.setattr(pipeline.media, "choose_video", lambda batch, *a, **k: batch[0] if batch else None)
    selected, reason = pipeline._fallback_real_video_pick(
        candidates, [], 6.0, set(), set(), "horror", None,
        allow_reuse=False, requested_query="",
    )
    assert selected is not None
    assert selected["source"] == "mixkit"
    assert "batch" in reason


def test_global_video_fallback_does_not_pick_any_network_source_on_cooldown(monkeypatch):
    candidates = [
        {"id": "p1", "candidate_id": "p1", "source": "pexels", "title": "A dark hallway", "duration": 20, "ytv2_visual_verified": True, "visual_qc": {"decision": "pass"}},
        {"id": "m1", "candidate_id": "m1", "source": "mixkit", "title": "A dark hallway", "duration": 20, "ytv2_visual_verified": True, "visual_qc": {"decision": "pass"}},
    ]
    monkeypatch.setattr(pipeline.god_healer, "candidate_quarantined", lambda _c: False)
    monkeypatch.setattr(
        pipeline.god_healer, "source_admit",
        lambda source, kind, phase: {"allowed": False, "reason": "network", "wait": 90},
    )
    monkeypatch.setattr(pipeline.media, "choose_video", lambda batch, *a, **k: batch[0] if batch else None)
    selected, reason = pipeline._fallback_real_video_pick(
        candidates, [], 6.0, set(), set(), "horror", None,
        allow_reuse=False, requested_query="",
    )
    assert selected is None
    assert reason == ""


def test_query_miss_does_not_cool_provider_but_rate_limit_does(tmp_path, monkeypatch):
    from ytv2 import god_healer
    from app.mcp import healer as legacy

    state_file = tmp_path / "god-healer-state.json"
    monkeypatch.setattr(god_healer, "_state_path", lambda: state_file)
    god_healer.reset_runtime()
    with legacy._FAST_LOCK:
        legacy._FAST_MEDIA.clear()

    try:
        god_healer.source_outcome("freesound", "sfx", False, "not_found", phase="search")
        miss = god_healer.source_admit("freesound", "sfx", "search")
        assert miss["allowed"] is True
        source_row = next(x for x in god_healer.stats()["sources"] if x["key"] == "freesound.org|sfx")
        assert source_row["cooldown_s"] == 0

        god_healer.source_outcome("freesound", "sfx", False, "rate_limit", phase="search")
        limited = god_healer.source_admit("freesound", "sfx", "search")
        assert limited["allowed"] is False
        assert limited["reason"] == "rate_limit"
    finally:
        god_healer.reset_runtime()


def test_legacy_fast_lane_does_not_cool_on_empty_search_result():
    from app.mcp import healer as legacy

    with legacy._FAST_LOCK:
        legacy._FAST_MEDIA.clear()
    legacy.media_failure("mixkit", "stock", "parser drift: zero media candidates", phase="search")
    result = legacy.media_admit("mixkit", "stock", phase="search")
    assert result["allowed"] is True
    assert result.get("wait", 0) == 0


def test_download_progress_tracks_found_and_verified_per_part(tmp_path):
    specs = [
        {"kind": "video", "query": "dark hallway"},
        {"kind": "video", "query": "old house"},
        {"kind": "sfx", "query": "door knock"},
        {"kind": "music", "query": "dark drone"},
    ]
    jobs = [
        {"kind": "video", "index": 0, "pick": {"id": "v0", "url": "https://example.test/v0.mp4", "ytv2_visual_verified": True, "visual_qc": {"decision": "pass"}}},
        {"kind": "sfx", "index": 2, "pick": {"id": "s0", "url": "https://example.test/s0.mp3"}},
    ]
    manifest = {}
    pipeline._update_download_progress(
        manifest, "yt-progress-test", specs, [], jobs,
        active_kind="video", status="finding", detail="Finding footage",
    )
    parts = manifest["download_progress"]["parts"]
    assert (parts["stock_footage"]["found"], parts["stock_footage"]["planned"]) == (1, 2)
    assert (parts["sfx"]["found"], parts["sfx"]["planned"]) == (1, 1)
    assert (parts["music"]["found"], parts["music"]["planned"]) == (0, 1)

    verified = tmp_path / "footage.mp4"
    verified.write_bytes(b"video bytes")
    pipeline._update_download_progress(
        manifest, "yt-progress-test", specs,
        [{"kind": "video", "index": 0, "path": str(verified), "visual_qc": {"decision": "pass"}}], jobs,
        active_kind="video", status="downloading",
    )
    parts = manifest["download_progress"]["parts"]
    assert (parts["stock_footage"]["found"], parts["stock_footage"]["downloaded"], parts["stock_footage"]["planned"]) == (1, 1, 2)
    assert any(e["type"] == "download_part_progress" for e in manifest["events"])
    pipeline._update_download_progress(manifest, "yt-progress-test", specs,
                                       [{"kind": "video", "index": 0, "path": str(verified), "visual_qc": {"decision": "pass"}}],
                                       jobs, final=True)
    assert manifest["download_progress"]["active_part"] is None
    assert manifest["download_progress"]["parts"]["stock_footage"]["status"] == "partial"



def test_zero_planned_sfx_stays_skipped_when_downloader_visits_sfx_stage():
    specs = [
        {"kind": "video", "query": "dark hallway"},
        {"kind": "music", "query": "dark ambient drone"},
    ]
    manifest = {}

    pipeline._update_download_progress(
        manifest,
        "yt-empty-sfx-plan",
        specs,
        [],
        [],
        active_kind="sfx",
        status="downloading",
        detail="Downloading verified SFX assets",
    )

    sfx = manifest["download_progress"]["parts"]["sfx"]
    assert sfx["planned"] == 0
    assert sfx["found"] == 0
    assert sfx["downloaded"] == 0
    assert sfx["status"] == "skipped"
    assert sfx["detail"] == "No assets planned for this category"
