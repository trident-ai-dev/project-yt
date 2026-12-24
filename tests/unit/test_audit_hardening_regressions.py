from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

import pytest


def test_v2_config_rejects_valid_non_object_json(monkeypatch, tmp_path):
    from ytv2 import config
    path = tmp_path / "config.json"
    path.write_text("[1]", encoding="utf-8")
    monkeypatch.setattr(config, "CONFIG", path)
    with pytest.raises(ValueError, match="JSON object"):
        config.load()


def test_god_healer_drops_corrupt_timestamp_and_non_list_events(monkeypatch, tmp_path):
    from ytv2 import god_healer
    path = tmp_path / "god_healer_state.json"
    path.write_text(json.dumps({
        "sources": {"bad|music": {"last": "not-a-number"}},
        "last_good": {"bad": {"last": float("nan")}},
        "candidates": {},
        "events": 7,
    }), encoding="utf-8")
    monkeypatch.setattr(god_healer, "_state_path", lambda: path)
    monkeypatch.setattr(god_healer, "_state", None)
    try:
        result = god_healer.stats()
        assert result["sources"] == []
        assert result["last_good_candidates"] == 0
        assert result["events"] == 0
    finally:
        monkeypatch.setattr(god_healer, "_state", None)


def test_heal_synth_ignores_malformed_root_and_records(monkeypatch, tmp_path):
    from app.mcp import heal_synth
    path = tmp_path / "synth_parsers.json"
    monkeypatch.setattr(heal_synth, "_path", lambda: path)
    path.write_text("[]", encoding="utf-8")
    assert heal_synth.load_all() == {}
    path.write_text(json.dumps({
        "missing": {"site": "mixkit.co"},
        "valid": {"site": "x.test", "url_pattern": "(", "score": 0.9, "samples": 10},
    }), encoding="utf-8")
    assert heal_synth.load_all() == {}


def test_llm_cache_treats_partial_and_bad_timestamp_entries_as_misses(monkeypatch, tmp_path):
    from app.llm import cache
    monkeypatch.setattr(cache, "llm_cache_dir", lambda: str(tmp_path))
    (tmp_path / "partial.json").write_text(json.dumps({"ts": 1}), encoding="utf-8")
    (tmp_path / "bad-ts.json").write_text(json.dumps({"ts": "not-a-number", "value": {}}), encoding="utf-8")
    (tmp_path / "bad-root.json").write_text("[]", encoding="utf-8")
    assert cache.get("partial") is None
    assert cache.get("bad-ts") is None
    assert cache.get("bad-root") is None


def test_stock_candidate_inspection_does_not_run_technical_quality_screening(monkeypatch):
    from ytv2 import media
    monkeypatch.setattr(media, "_META_CACHE", {})
    monkeypatch.setattr(media, "_run", lambda *_a, **_k: pytest.fail("technical screening must not run"))
    result = media.inspect_candidate({
        "id": "audit-no-technical-screen",
        "url": "https://example.invalid/clip.mp4",
        "title": "watermarked dark blurry hallway footage",
        "width": 320, "height": 240, "duration": 20, "bitrate_kbps": 20,
    }, style="horror")
    assert result["ok"] is True
    assert result["technical_screening"] == "disabled_by_user"


def test_video_file_validation_checks_playability_only_not_visual_technical_metrics(monkeypatch, tmp_path):
    from ytv2 import media
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"fixture")
    monkeypatch.setattr(media, "probe", lambda _p: {
        "video": True, "audio": True, "width": 320, "height": 240,
        "duration": 10.0, "video_duration": 10.0, "audio_duration": 10.0,
    })
    monkeypatch.setattr(media, "_run", lambda *_a, **_k:
                        pytest.fail("blur/exposure/overlay scans must not run"))
    ok, reason, _ = media.assess_video_file(path, style="horror", require_source_floor=True)
    assert ok
    assert reason == "technical-screening-disabled"


def test_audio_signal_gate_fails_closed_when_ffmpeg_fails_or_has_no_measurement(monkeypatch, tmp_path):
    from ytv2 import media, config
    path = tmp_path / "clip.m4a"
    path.write_bytes(b"fixture")
    monkeypatch.setattr(media, "probe", lambda _p: {
        "audio": True, "duration": 10.0, "audio_duration": 10.0,
        "video": False, "size": 1000,
    })
    monkeypatch.setattr(media, "_run", lambda *_a, **_k:
                        subprocess.CompletedProcess([], 1, "", "decode failed"))
    ok, reason = media._audio_signal_ok(path, 5.0, True)
    assert not ok and reason.startswith("audio-analysis-failed")
    monkeypatch.setattr(media, "_run", lambda *_a, **_k:
                        subprocess.CompletedProcess([], 0, "", "no mean volume here"))
    ok, reason = media._audio_signal_ok(path, 5.0, True)
    assert not ok and reason == "audio-analysis-unavailable"


def test_frozen_tail_checker_rejects_a_tail_that_freezedetect_identifies(monkeypatch, tmp_path):
    from ytv2 import media
    path = tmp_path / "frozen.mp4"
    path.write_bytes(b"fixture")
    monkeypatch.setattr(media, "probe", lambda _p: {"duration": 10.0, "video_duration": 10.0})
    monkeypatch.setattr(media, "_run", lambda *_a, **_k:
                        subprocess.CompletedProcess([], 0, "",
                            "[freezedetect] lavfi.freezedetect.freeze_start: 5.0"))
    result = media.frozen_tail_check(path, min_freeze_s=3, tail_window_s=10,
                                     video_duration_s=10)
    assert result["pass"] is False
    assert result["reason"].startswith("frozen-tail")


def test_frozen_tail_checker_fails_closed_on_detector_error(monkeypatch, tmp_path):
    from ytv2 import media
    path = tmp_path / "bad.mp4"
    path.write_bytes(b"fixture")
    monkeypatch.setattr(media, "probe", lambda _p: {"duration": 10.0, "video_duration": 10.0})
    monkeypatch.setattr(media, "_run", lambda *_a, **_k:
                        subprocess.CompletedProcess([], 1, "", "filter failed"))
    result = media.frozen_tail_check(path, video_duration_s=10)
    assert result["pass"] is False
    assert result["reason"] == "freeze-analysis-failed"


def test_quality_score_resolves_active_v2_manifest_and_output(monkeypatch, tmp_path, capsys):
    from tools import quality_score
    root = tmp_path / "runtime"
    project = root / "projects" / "yt-audit-test"
    output = root / "outputs" / "yt-audit-test" / "final.mp4"
    project.mkdir(parents=True)
    output.parent.mkdir(parents=True)
    output.write_bytes(b"fixture video")
    (project / "manifest.json").write_text(json.dumps({
        "id": "yt-audit-test",
        "inputs": {"style": "horror"},
        "result": {"video": str(output)},
    }), encoding="utf-8")
    monkeypatch.setenv("PROJECT_YT_HOME", str(root))
    scored = {}
    monkeypatch.setattr(quality_score, "score", lambda video, proj=None:
                        (scored.update(video=video, proj=proj) or {
                            "video": video, "duration_s": 1.0, "score": 8.0,
                            "axes": {"loudness": (0.8, "ok")},
                        }))
    assert quality_score.main(["quality_score.py", "yt-audit-test"]) == 0
    assert scored["video"] == str(output)
    assert scored["proj"]["id"] == "yt-audit-test"


def test_disabled_media_category_blocks_even_a_cached_search(monkeypatch):
    from ytv2 import retrieval
    monkeypatch.setattr(retrieval, "_kind_source_enabled", lambda _kind: False)
    monkeypatch.setattr(retrieval, "_get_cached",
                        lambda *_a, **_k: pytest.fail("disabled category must not serve cached results"))
    monkeypatch.setattr(retrieval, "_note_query", lambda *_a, **_k: None)
    assert retrieval._search_variant("dark music", "music") == []


def test_site_budget_does_not_double_count_already_observed_outcome(monkeypatch):
    from app.mcp import heal_intel
    site = "audit-budget-double-count.invalid|stock"
    monkeypatch.setattr(heal_intel.time, "time", lambda: 10_000.0)
    rec = heal_intel._site_rec(site)
    rec.update({
        "events": [], "budget": 4.0, "budget_window_start": 10_000.0,
        "budget_used": 0.0, "_pid": None,
    })
    heal_intel.observe_site("audit-a", site, "search_ok", True)
    heal_intel.observe_site("audit-a", site, "429", False)
    heal_intel.budget_credit(site, False, outcome_already_observed=True)
    # The window has one success and one failure: error rate is 0.5, not
    # 2/3 from counting the just-recorded failure a second time.
    assert rec["_pid"]["prev_e"] == pytest.approx(0.12 - 0.5)


def test_output_geometry_is_bounded_for_android_memory(monkeypatch):
    from fastapi import HTTPException
    from ytv2 import server
    assert server._resolve_output_geometry("16:9", "1920x1080", {}) == (1920, 1080)
    assert server._resolve_output_geometry("9:16", "1080x1920", {}) == (1080, 1920)
    with pytest.raises(HTTPException, match="1080p delivery budget"):
        server._resolve_output_geometry("16:9", "16000x9000", {})


def test_regex_guard_rejects_quantified_ambiguous_alternation():
    from app.mcp.heal_math import guarded_finditer, regex_suspect
    assert regex_suspect(r"(a|aa)+$") is not None
    assert regex_suspect(r"(a|a?)+$") is not None
    assert list(guarded_finditer(r"(a|aa)+$", "a" * 200_000, budget_s=0.1)) == []
    assert list(guarded_finditer(r"door\s+creak", "a door creak is heard"))


def test_choose_video_builds_a_short_real_clip_pack_only_when_aggregate_covers_slot(monkeypatch):
    from ytv2 import media
    candidates = [
        {"id": "short-hallway-a", "source": "pexels",
         "title": "Empty hallway camera angle one",
         "description": "A quiet empty hallway at night", "url": "https://real.test/a.mp4",
         "duration": 5.0, "width": 1920, "height": 1080, "retrieval_score": 4.0},
        {"id": "short-hallway-b", "source": "coverr",
         "title": "Empty hallway camera angle two",
         "description": "An empty hallway in a building", "url": "https://real.test/b.mp4",
         "duration": 5.0, "width": 1920, "height": 1080, "retrieval_score": 3.0},
    ]
    monkeypatch.setattr(media.god_healer, "replacement_allowed", lambda *_a, **_k: True)
    monkeypatch.setattr(media, "inspect_candidate", lambda c, style=None: {
        "ok": True, "reason": "ok", "duration": c["duration"],
        "width": c["width"], "height": c["height"], "vbr": 1800,
    })
    picked = media.choose_video(
        candidates, 8.0, set(), style="cinematic",
        requested_query="empty hallway stock footage",
    )
    assert picked is not None
    pack = picked.get("ytv2_short_clip_pack")
    assert isinstance(pack, list) and len(pack) == 2
    assert sum(x["segment_duration"] for x in pack) >= 8.0 - 1e-6
    assert len({x["url"] for x in pack}) == 2
    assert all(x["duration"] >= x["segment_duration"] + 0.12 for x in pack)


def test_short_clip_pack_does_not_restore_when_duration_or_identity_is_invalid(monkeypatch):
    from ytv2 import media, pipeline
    candidates = [
        {"id": "short-hallway-a", "source": "pexels",
         "title": "Empty hallway camera angle one",
         "description": "A quiet empty hallway at night", "url": "https://real.test/a.mp4",
         "duration": 5.0, "segment_duration": 4.0},
        {"id": "short-hallway-b", "source": "coverr",
         "title": "Empty hallway camera angle two",
         "description": "An empty hallway in a building", "url": "https://real.test/b.mp4",
         "duration": 5.0, "segment_duration": 4.0},
    ]
    pick = dict(candidates[0])
    pick["ytv2_short_clip_pack"] = candidates
    pick["url"] = candidates[0]["url"]
    specs = [{"kind": "video", "duration": 8.0, "query": "empty hallway stock footage"}]
    manifest = {"selection_checkpoint": {"token": "same", "jobs": [
        {"index": 0, "kind": "video", "pick": pick}
    ]}}
    monkeypatch.setattr(pipeline.god_healer, "candidate_quarantined", lambda *_a, **_k: False)
    restored = pipeline._load_selection_checkpoint(manifest, "same", specs)
    assert len(restored) == 1
    damaged = dict(pick)
    damaged["ytv2_short_clip_pack"] = [candidates[0], dict(candidates[0])]
    manifest["selection_checkpoint"]["jobs"][0]["pick"] = damaged
    assert pipeline._load_selection_checkpoint(manifest, "same", specs) == []


def test_real_short_clip_composite_concatenates_and_verifies_actual_footage(monkeypatch, tmp_path):
    import subprocess
    from pathlib import Path
    from ytv2 import config, media

    out = tmp_path / "video-001.mp4"
    candidates = [
        {"id": "actual-segment-a", "source": "pexels", "title": "Empty hallway moving camera",
         "url": "https://real.test/a.mp4", "duration": 2.5, "segment_duration": 1.55},
        {"id": "actual-segment-b", "source": "coverr", "title": "Empty hallway moving light",
         "url": "https://real.test/b.mp4", "duration": 2.5, "segment_duration": 1.45},
    ]
    pick = dict(candidates[0])
    pick["ytv2_short_clip_pack"] = candidates
    pick["ytv2_composite_target_s"] = 3.0
    requested = []

    def fake_real_download(candidate, path, target, kind, style, used, music):
        assert kind == "video" and music is False
        requested.append(float(target))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # A motion pattern serves as a test fixture only; production still
        # downloads each real candidate URL through the normal yt-dlp worker.
        src_duration = min(float(candidate["duration"]), float(target) + 0.05)
        cp = subprocess.run([
            str(config.FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"testsrc2=duration={src_duration:.3f}:size=1280x720:rate=24",
            "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "25", str(path),
        ], capture_output=True, text=True, timeout=30)
        assert cp.returncode == 0, cp.stderr
        return path

    monkeypatch.setattr(media, "_healed_download", fake_real_download)
    result = media.download_video(pick, out, 3.0, style="cinematic", used=set(), aspect="16:9")
    info = media.probe(result)
    assert result == out and out.is_file() and out.stat().st_size > 1024
    assert len(requested) == 2
    assert media.video_duration_covers_target(info.get("video_duration") or info["duration"], 3.0)
    assert (info["width"], info["height"]) == (1280, 720)
    assert not list(tmp_path.glob(".*-segment-*.mp4"))
    assert not list(tmp_path.glob(".*-composite.part.mp4"))


def test_video_completeness_guard_rejects_missing_and_duplicate_slots():
    from ytv2.pipeline import _validate_video_completeness
    specs = [
        {"kind": "video", "query": "doorway at night"},
        {"kind": "sfx", "query": "door creak"},
        {"kind": "video", "query": "empty hallway"},
    ]
    with pytest.raises(RuntimeError, match="visual completeness guard.*VLM PASS"):
        _validate_video_completeness(specs, [{"kind": "video", "index": 0}])
    with pytest.raises(RuntimeError, match="visual completeness guard.*missing"):
        _validate_video_completeness(specs, [
            {"kind": "video", "index": 0, "visual_qc": {"decision": "pass"}}
        ])
    with pytest.raises(RuntimeError, match="duplicate video slot"):
        _validate_video_completeness(specs, [
            {"kind": "video", "index": 0, "visual_qc": {"decision": "pass"}},
            {"kind": "video", "index": 0, "visual_qc": {"decision": "pass"}},
            {"kind": "video", "index": 2, "visual_qc": {"decision": "pass"}},
        ])
    _validate_video_completeness(specs, [
        {"kind": "video", "index": 0, "visual_qc": {"decision": "pass"}},
        {"kind": "video", "index": 2, "visual_qc": {"decision": "pass"}},
    ])
