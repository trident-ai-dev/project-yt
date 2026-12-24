from pathlib import Path

import pytest

from ytv2 import pipeline


def _music_review_manifest(tmp_path: Path):
    assets_dir = tmp_path / "project" / "work" / "assets"
    assets_dir.mkdir(parents=True)
    first = assets_dir / "music-000.m4a"
    second = assets_dir / "music-001.m4a"
    first.write_bytes(b"old music cue one")
    second.write_bytes(b"untouched music cue two")
    rows = [
        {
            "kind": "music", "index": 0, "query": "dark ambient drone",
            "duration": 7.0, "start": 0.0, "end": 7.0,
            "path": str(first), "title": "Old cue one", "source": "old-source",
            "id": "old-music-one", "pick": {"id": "old-music-one", "title": "Old cue one"},
        },
        {
            "kind": "music", "index": 1, "query": "low tension underscore",
            "duration": 7.0, "start": 7.0, "end": 14.0,
            "path": str(second), "title": "Old cue two", "source": "old-source",
            "id": "old-music-two", "pick": {"id": "old-music-two", "title": "Old cue two"},
        },
    ]
    blueprint = {
        "scenes": [],
        "music": [
            {"query": "dark ambient drone", "start": 0.0, "end": 7.0, "gain_db": -22.0},
            {"query": "low tension underscore", "start": 7.0, "end": 14.0, "gain_db": -24.0},
        ],
    }
    manifest = {
        "id": "yt-targeted-test",
        "status": "awaiting_review",
        "inputs": {
            "style": "cinematic", "duration": 14.0, "aspect": "16:9",
            "audio_path": str(tmp_path / "narration.wav"),
        },
        "blueprint": blueprint,
        "download_checkpoint": {"rows": rows},
        "selection_checkpoint": {
            "jobs": [
                {"kind": "music", "index": 0, "pick": {"id": "old-music-one"}},
                {"kind": "music", "index": 1, "pick": {"id": "old-music-two"}},
            ]
        },
        "assets": {"music_tracks": rows, "music": {"path": "old-mix"}},
        "stages": {"download": {"status": "awaiting_review"}},
    }
    specs = pipeline._make_specs(manifest, blueprint)
    manifest["download_review"] = {
        **pipeline._download_review_inventory(specs, rows),
        "state": "pending", "decision": None, "attempt": 1,
        "user_removed_slots": [],
    }
    return manifest, assets_dir, first, second


def test_targeted_review_slot_rejects_wrong_kind_or_nonexistent_plan_index(tmp_path, monkeypatch):
    manifest, _assets, _first, _second = _music_review_manifest(tmp_path)
    monkeypatch.setattr(pipeline.horror, "is_horror", lambda _style: False)
    with pytest.raises(ValueError, match="not part of the current plan"):
        pipeline._targeted_review_slot(manifest, "sfx", 0)
    with pytest.raises(ValueError, match="not part of the current plan"):
        pipeline._targeted_review_slot(manifest, "music", 9)
    with pytest.raises(ValueError, match="kind must be"):
        pipeline._targeted_review_slot(manifest, "ambience", 0)
    with pytest.raises(ValueError, match="not part of the current plan"):
        pipeline._targeted_review_slot(manifest, "music", -1)


def test_targeted_replacement_changes_only_requested_music_slot(tmp_path, monkeypatch):
    manifest, assets_dir, old_first, untouched_second = _music_review_manifest(tmp_path)
    store = {manifest["id"]: manifest}

    monkeypatch.setattr(pipeline.horror, "is_horror", lambda _style: False)
    monkeypatch.setattr(pipeline.config, "work_dir", lambda _pid: assets_dir.parent)
    monkeypatch.setattr(pipeline, "_load", lambda _pid: store[_pid])

    def save(_pid, value):
        store[_pid] = value

    def status(_pid, value, detail=""):
        store[_pid]["status"] = value
        store[_pid]["status_detail"] = detail

    monkeypatch.setattr(pipeline, "_save", save)
    monkeypatch.setattr(pipeline, "_status", status)
    monkeypatch.setattr(pipeline, "_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "_log", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "_recovery_candidates_for_target",
                        lambda _kind, rows, _target, _variant: list(rows))

    candidate = {
        "id": "fresh-music-candidate", "candidate_id": "fresh-music-candidate",
        "title": "Fresh dark ambience", "source": "mock-real-catalog",
        "url": "https://example.invalid/fresh.m4a", "duration": 14.0,
    }

    # Use the real retrieval module import path used by the worker.
    from ytv2 import retrieval
    monkeypatch.setattr(retrieval, "search_bounded",
                        lambda *_args, **_kwargs: [dict(candidate)])
    monkeypatch.setattr(retrieval, "_music_query_variants", lambda *_args, **_kwargs: [])

    def choose_audio(rows, _target, used, **_kwargs):
        return next((dict(row) for row in rows
                     if str(row.get("id")) not in used), None)

    def download_audio(_pick, out, *_args, **_kwargs):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"new selected music cue")
        return out

    monkeypatch.setattr(pipeline.media, "choose_audio", choose_audio)
    monkeypatch.setattr(pipeline.media, "download_audio", download_audio)
    monkeypatch.setattr(pipeline.media, "probe",
                        lambda _path: {"audio": True, "duration": 14.0})
    monkeypatch.setattr(pipeline, "_reconcile_music_candidate_identity",
                        lambda _manifest, row: row)

    pipeline._targeted_asset_replacement_worker(manifest["id"], "music", 0)

    latest = store[manifest["id"]]
    checkpoint_rows = latest["download_checkpoint"]["rows"]
    replaced = next(row for row in checkpoint_rows
                    if row["kind"] == "music" and int(row["index"]) == 0)
    untouched = next(row for row in checkpoint_rows
                     if row["kind"] == "music" and int(row["index"]) == 1)

    assert latest["status"] == "awaiting_review"
    assert latest["download_review"]["state"] == "pending"
    assert latest["download_review"]["attempt"] == 2
    assert latest["targeted_asset_replacement"]["status"] == "complete", latest["targeted_asset_replacement"].get("error")
    assert replaced["id"] == "fresh-music-candidate"
    assert Path(replaced["path"]).read_bytes() == b"new selected music cue"
    assert untouched["path"] == str(untouched_second)
    assert untouched_second.read_bytes() == b"untouched music cue two"
    assert not old_first.exists()
    assert [job["index"] for job in latest["selection_checkpoint"]["jobs"]] == [1, 0]
    assert len(latest["assets"]["music_tracks"]) == 2
    assert latest["assets"]["music"] is None
    assert latest["download_review"]["coverage"]["music"]["found_and_verified"] == 2
    assert latest["download_review"]["items"][0]["found"] is True
    assert latest["download_review"]["items"][0]["title"] == "Fresh dark ambience"


def _single_kind_manifest(tmp_path: Path, kind: str):
    assets_dir = tmp_path / "project" / "work" / "assets"
    assets_dir.mkdir(parents=True)
    ext = ".mp4" if kind == "video" else ".wav"
    specs = []
    if kind == "video":
        blueprint = {
            "scenes": [
                {"id": "scene-a", "visuals": [{"query": "empty hallway", "duration": 4.0}]},
                {"id": "scene-b", "visuals": [{"query": "rain on window", "duration": 4.0}]},
            ],
            "music": [],
        }
        rows = []
        for index, query in enumerate(("empty hallway", "rain on window")):
            path = assets_dir / f"video-{index:03d}.mp4"
            path.write_bytes(f"original video {index}".encode())
            rows.append({
                "kind": "video", "index": index, "query": query, "duration": 4.0,
                "path": str(path), "title": f"Old video {index}", "source": "old-source",
                "id": f"old-video-{index}", "pick": {"id": f"old-video-{index}", "title": f"Old video {index}"},
                "visual_qc": {"decision": "pass", "reason": "fixture: pre-verified original video"},
            })
    else:
        blueprint = {
            "scenes": [
                {"id": "scene-a", "visuals": [], "sfx": [{"query": "door creak", "duration": 1.0}]},
                {"id": "scene-b", "visuals": [], "sfx": [{"query": "three hollow knocks", "duration": 1.0}]},
            ],
            "music": [],
        }
        rows = []
        for index, query in enumerate(("door creak", "three hollow knocks")):
            path = assets_dir / f"sfx-{index:03d}.wav"
            path.write_bytes(f"original SFX {index}".encode())
            rows.append({
                "kind": "sfx", "index": index, "query": query, "duration": 1.0,
                "path": str(path), "title": f"Old SFX {index}", "source": "old-source",
                "id": f"old-sfx-{index}", "pick": {"id": f"old-sfx-{index}", "title": f"Old SFX {index}"},
            })
    manifest = {
        "id": f"yt-targeted-{kind}",
        "status": "awaiting_review",
        "inputs": {
            "style": "cinematic", "duration": 8.0, "aspect": "16:9",
            "audio_path": str(tmp_path / "narration.wav"),
        },
        "blueprint": blueprint,
        "download_checkpoint": {"rows": rows},
        "selection_checkpoint": {
            "jobs": [{"kind": kind, "index": row["index"], "pick": row["pick"]} for row in rows]
        },
        "assets": {"video": rows} if kind == "video" else {"sfx": rows},
        "stages": {"download": {"status": "awaiting_review"}},
    }
    specs = pipeline._make_specs(manifest, blueprint)
    manifest["download_review"] = {
        **pipeline._download_review_inventory(specs, rows),
        "state": "pending", "decision": None, "attempt": 1,
        "user_removed_slots": [],
    }
    return manifest, assets_dir, rows


@pytest.mark.parametrize("kind", ["video", "sfx"])
def test_targeted_replacement_isolated_for_footage_and_sfx(tmp_path, monkeypatch, kind):
    manifest, assets_dir, original_rows = _single_kind_manifest(tmp_path, kind)
    pid = manifest["id"]
    store = {pid: manifest}

    monkeypatch.setattr(pipeline.horror, "is_horror", lambda _style: False)
    monkeypatch.setattr(pipeline.config, "work_dir", lambda _pid: assets_dir.parent)
    monkeypatch.setattr(pipeline, "_load", lambda _pid: store[_pid])

    def save(_pid, value):
        store[_pid] = value

    def status(_pid, value, detail=""):
        store[_pid]["status"] = value
        store[_pid]["status_detail"] = detail

    monkeypatch.setattr(pipeline, "_save", save)
    monkeypatch.setattr(pipeline, "_status", status)
    monkeypatch.setattr(pipeline, "_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "_log", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "_search_recovery_queries", lambda *_args, **_kwargs: [])
    from ytv2 import retrieval
    if kind == "video":
        monkeypatch.setattr(retrieval, "_query_variants", lambda *_args, **_kwargs: [])
        monkeypatch.setattr(pipeline, "_video_candidate_matches_query", lambda *_args, **_kwargs: True)
    else:
        monkeypatch.setattr(retrieval, "_sfx_query_variants", lambda *_args, **_kwargs: [])
        monkeypatch.setattr(pipeline.media, "sfx_source_is_eligible", lambda _candidate: True)
        monkeypatch.setattr(pipeline.media, "_sfx_candidate_is_mislabeled_music", lambda _candidate: False)
        monkeypatch.setattr(pipeline.media, "sfx_candidate_matches_query", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(pipeline, "_recovery_candidates_for_target",
                        lambda _kind, rows, _target, _variant: list(rows))
    if kind == "video":
        monkeypatch.setattr(pipeline, "_screen_video_candidates",
                            lambda _pid, _spec, rows, **_kwargs: list(rows))

    fresh = {
        "id": f"fresh-{kind}-candidate", "candidate_id": f"fresh-{kind}-candidate",
        "title": f"Fresh {kind} alternative", "source": "mock-real-catalog",
        "url": f"https://example.invalid/fresh-{kind}", "duration": 8.0,
    }
    monkeypatch.setattr(retrieval, "search_bounded",
                        lambda *_args, **_kwargs: [dict(fresh)])

    if kind == "video":
        def choose_video(rows, _target, used, **_kwargs):
            return next((dict(row) for row in rows if str(row.get("id")) not in used), None)

        def download_video(_pick, out, *_args, **_kwargs):
            out.write_bytes(b"new verified video")
            return out

        monkeypatch.setattr(pipeline.media, "choose_video", choose_video)
        monkeypatch.setattr(pipeline.media, "download_video", download_video)
        monkeypatch.setattr(pipeline.media, "assess_video_file",
                            lambda *_args, **_kwargs: (True, "ok", {}))
        monkeypatch.setattr(pipeline.media, "probe", lambda _path: {
            "video": True, "audio": False, "video_duration": 4.0, "duration": 4.0,
        })
        from ytv2 import visual_verify
        monkeypatch.setattr(visual_verify, "verify_video_scene", lambda *_args, **_kwargs: {
            "decision": "pass", "confidence": 1.0,
            "reason": "fixture: replacement passed five-frame semantic QC",
            "query_key": "empty hallway",
        })
    else:
        def choose_audio(rows, _target, used, **_kwargs):
            return next((dict(row) for row in rows if str(row.get("id")) not in used), None)

        def download_audio(_pick, out, *_args, **_kwargs):
            out.write_bytes(b"new verified SFX")
            return out

        monkeypatch.setattr(pipeline.media, "choose_audio", choose_audio)
        monkeypatch.setattr(pipeline.media, "download_audio", download_audio)
        monkeypatch.setattr(pipeline.media, "probe", lambda _path: {
            "video": False, "audio": True, "duration": 1.0,
        })
        monkeypatch.setattr(
            pipeline.media, "audio_content_sha256",
            lambda path: __import__("hashlib").sha256(Path(path).read_bytes()).hexdigest(),
        )

    pipeline._targeted_asset_replacement_worker(pid, kind, 0)

    latest = store[pid]
    saved_rows = latest["download_checkpoint"]["rows"]
    replacement = next(row for row in saved_rows
                       if row["kind"] == kind and int(row["index"]) == 0)
    untouched = next(row for row in saved_rows
                     if row["kind"] == kind and int(row["index"]) == 1)
    assert latest["status"] == "awaiting_review"
    assert latest["download_review"]["state"] == "pending"
    assert latest["targeted_asset_replacement"]["status"] == "complete", latest["targeted_asset_replacement"].get("error")
    assert replacement["id"] == f"fresh-{kind}-candidate"
    assert Path(replacement["path"]).is_file()
    assert untouched["path"] == original_rows[1]["path"]
    assert Path(untouched["path"]).read_bytes() == f"original {'video' if kind == 'video' else 'SFX'} 1".encode()
    assert latest["download_review"]["coverage"]["stock_footage" if kind == "video" else "sfx"]["found_and_verified"] == 2


def test_targeted_replacement_runs_as_sidecar_when_main_worker_waits_for_review(tmp_path, monkeypatch):
    manifest, _assets_dir, _first, _second = _music_review_manifest(tmp_path)
    pid = manifest["id"]
    active_marker = object()
    pause_marker = object()
    review_event = pipeline.threading.Event()
    monkeypatch.setattr(pipeline, "_load", lambda _pid: manifest)
    monkeypatch.setattr(pipeline, "_save", lambda _pid, value: manifest.update(value))
    monkeypatch.setattr(pipeline, "ACTIVE", {pid: active_marker})
    monkeypatch.setattr(pipeline, "PAUSE", {pid: pause_marker})
    monkeypatch.setattr(pipeline, "DOWNLOAD_REVIEW_EVENTS", {pid: review_event})
    monkeypatch.setattr(pipeline, "TARGETED_REPLACEMENTS", {})

    started = {}

    class FakeThread:
        def __init__(self, *, target, args, name, daemon):
            started.update(target=target, args=args, name=name, daemon=daemon)

        def start(self):
            started["did_start"] = True

    monkeypatch.setattr(pipeline.threading, "Thread", FakeThread)
    assert pipeline.start_targeted_asset_replacement(pid, "music", 0) is True
    assert started["did_start"] is True
    assert started["args"] == (pid, "music", 0, False)
    assert pipeline.ACTIVE[pid] is active_marker
    assert pipeline.PAUSE[pid] is pause_marker
    assert pid in pipeline.TARGETED_REPLACEMENTS
    assert manifest["targeted_asset_replacement"]["status"] == "starting"


def test_targeted_replacement_rejects_other_active_pipeline_work(tmp_path, monkeypatch):
    manifest, _assets_dir, _first, _second = _music_review_manifest(tmp_path)
    pid = manifest["id"]
    monkeypatch.setattr(pipeline, "_load", lambda _pid: manifest)
    monkeypatch.setattr(pipeline, "ACTIVE", {pid: object()})
    monkeypatch.setattr(pipeline, "PAUSE", {pid: object()})
    monkeypatch.setattr(pipeline, "DOWNLOAD_REVIEW_EVENTS", {})
    monkeypatch.setattr(pipeline, "TARGETED_REPLACEMENTS", {})
    assert pipeline.start_targeted_asset_replacement(pid, "music", 0) is False
