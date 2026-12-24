from __future__ import annotations

import threading
import time

from ytv2 import pipeline


def test_completed_search_checkpoint_is_reused_only_for_resume(monkeypatch):
    manifest = {"stages": {"search": {"status": "done"}}, "search_results": [{"kind": "sfx", "query": "cue", "candidates": []}]}
    saved = ([{"kind": "sfx", "query": "cue"}], {("sfx", "cue"): [{"id": "real-1"}]})
    calls = []
    monkeypatch.setattr(pipeline, "_load_search_checkpoint", lambda m, p: calls.append((m, p)) or saved)

    assert pipeline._completed_search_checkpoint_for_resume(manifest, {"plan": 1}, True) == saved
    assert len(calls) == 1
    assert pipeline._completed_search_checkpoint_for_resume(manifest, {"plan": 1}, False) is None
    assert pipeline._completed_search_checkpoint_for_resume(
        {"stages": {"search": {"status": "running"}}}, {"plan": 1}, True
    ) is None
    assert len(calls) == 1, "fresh or incomplete search must not use the completed-stage shortcut"


def test_retry_decision_preserves_verified_download_checkpoint(monkeypatch):
    pid = "yt-review-retry-preserve-test"
    saved_rows = [
        {"kind": "video", "index": 0, "id": "clip-0", "path": "/assets/clip-0.mp4"},
        {"kind": "sfx", "index": 1, "id": "sfx-1", "path": "/assets/sfx-1.wav"},
    ]
    store = {
        pid: {
            "id": pid,
            "status": "running",
            "status_detail": "",
            "stages": {"search": {"status": "done"}, "download": {"status": "running", "started": 1}},
            "search_results": [{"kind": "sfx", "query": "missing cue", "candidates": []}],
            "download_checkpoint": {"token": "stable-plan-token", "rows": saved_rows},
        }
    }

    monkeypatch.setattr(pipeline, "_load", lambda project_id: store[project_id])
    monkeypatch.setattr(pipeline, "_save", lambda project_id, value: store.__setitem__(project_id, value))
    def set_status(project_id, value, detail=""):
        store[project_id]["status"] = value
        store[project_id]["status_detail"] = detail
    monkeypatch.setattr(pipeline, "_status", set_status)
    monkeypatch.setattr(pipeline, "_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "_log", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "_check_cancel", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "DOWNLOAD_REVIEW_EVENTS", {})

    inventory = {
        "coverage": {
            "stock_footage": {"planned": 1, "found_and_verified": 1, "missing": 0, "missing_indices": []},
            "music": {"planned": 1, "found_and_verified": 1, "missing": 0, "missing_indices": []},
            "sfx": {"planned": 2, "found_and_verified": 1, "missing": 1, "missing_indices": [2]},
        },
        "items": [],
    }
    outcome = {}
    thread = threading.Thread(
        target=lambda: outcome.setdefault("result", pipeline._await_download_review(pid, inventory)),
        daemon=True,
    )
    thread.start()
    deadline = time.monotonic() + 2.0
    while store[pid]["status"] != "awaiting_review" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert store[pid]["status"] == "awaiting_review"

    assert pipeline.decide_download_review(pid, "retry") is True
    thread.join(2.0)
    assert not thread.is_alive()
    assert outcome["result"] == ("retry", False)
    assert store[pid]["download_checkpoint"] == {"token": "stable-plan-token", "rows": saved_rows}
    assert store[pid]["search_results"] == [{"kind": "sfx", "query": "missing cue", "candidates": []}]
    assert store[pid]["stages"]["search"]["status"] == "done"
    assert store[pid]["stages"]["download"]["status"] == "pending"
    assert store[pid]["download_review"]["state"] == "retrying"
