"""Core unit tests: ids, state checkpoints, events, storage lifecycle."""
from __future__ import annotations

import os

from app import ids, state, storage
from app.events import bus, read_journal


class TestIds:
    def test_slugify(self):
        assert ids.slugify("Hello, World! & Beyond") == "hello-world-and-beyond"
        assert ids.slugify("") == "item"

    def test_digest_stable(self):
        assert ids.digest("abc") == ids.digest("abc")
        assert ids.digest("abc") != ids.digest("abd")

    def test_project_id_unique(self):
        assert ids.new_project_id() != ids.new_project_id()

    def test_scene_ids_deterministic(self):
        assert ids.scene_id("ck01-00", 3) == "ck01-00-s003"
        assert ids.event_id("ck01-00", 0) == "ck01-00-e000"


class TestState:
    def test_new_and_load(self, home):
        proj = state.new_project(ids.new_project_id(), {"style": "cinematic"})
        loaded = state.load(proj["id"])
        assert loaded["id"] == proj["id"]
        assert loaded["inputs"]["style"] == "cinematic"

    def test_checkpoints_persist(self, home):
        proj = state.new_project(ids.new_project_id(), {})
        state.stage_mark(proj, "transcribe", "done", {"words": 100})
        loaded = state.load(proj["id"])
        assert loaded["stages"]["transcribe"]["status"] == "done"
        assert loaded["stages"]["transcribe"]["detail"]["words"] == 100
        # re-load from disk (bypass cache)
        state._cache.clear()
        loaded2 = state.load(proj["id"])
        assert loaded2["stages"]["transcribe"]["status"] == "done"

    def test_progress_honest(self, home):
        proj = state.new_project(ids.new_project_id(), {})
        for i, sid in enumerate("abcdef"):
            state.stage_mark(proj, sid, "done")
        p = state.progress(proj)
        assert p["stage_total"] == 6 and p["stage_done"] == 6 and p["percent"] == 100.0

    def test_status_transitions(self, home):
        proj = state.new_project(ids.new_project_id(), {})
        state.set_status(proj, "running")
        assert state.load(proj["id"])["status"] == "running"
        state.set_status(proj, "done")
        assert state.load(proj["id"])["stats"]["finished_at"] is not None

    def test_progress_clamps_and_discovers_actual_scene_total(self, home):
        proj = state.new_project(ids.new_project_id(), {})
        proj["chunks"] = [{"id": "c1", "scenes": [
            {"id": "s0", "candidate": {"file": "a.mp4"}},
            {"id": "s1", "candidate": {"file": "b.mp4"}},
            {"id": "s2", "candidate": {"file": "c.mp4"}},
        ]}]
        proj["stats"]["scenes_total"] = 2
        proj["stats"]["scenes_done"] = 9
        p = state.progress(proj)
        assert p["scenes_total"] == 3
        assert p["scenes_done"] == 3

    def test_orchestrator_start_reserves_before_worker_runs(self, home, monkeypatch):
        import threading
        import time
        from app.pipeline import orchestrator

        pid = ids.new_project_id()
        state.new_project(pid, {"style": "cinematic"})
        entered = threading.Event()
        release = threading.Event()

        def fake_run(project_id, ctx=None):
            entered.set()
            release.wait(2)

        monkeypatch.setattr(orchestrator, "_run", fake_run)
        try:
            assert orchestrator.start(pid) is True
            assert entered.wait(1)
            assert orchestrator.is_running(pid) is True
            assert orchestrator.start(pid) is False
            assert orchestrator.request_cancel(pid) is True
            release.set()
            deadline = time.time() + 2
            while orchestrator.is_running(pid) and time.time() < deadline:
                time.sleep(0.01)
            assert not orchestrator.is_running(pid)
        finally:
            release.set()

    def test_list_projects_ignores_malformed_directory(self, home):
        from app.paths import manifest_path, project_dir
        bad = project_dir("bad-project")
        bad.mkdir(parents=True)
        manifest_path("bad-project").write_text('{"id":"different"}')
        assert all(p.get("id") != "bad-project" for p in state.list_projects())


class TestEvents:
    def test_journal_roundtrip(self, home):
        pid = ids.new_project_id()
        state.new_project(pid, {})
        bus.emit("stage_started", {"stage": "x"}, pid)
        bus.emit("stage_done", {"stage": "x"}, pid)
        journal = read_journal(pid)
        assert len(journal) == 2
        assert journal[0]["type"] == "stage_started"

    def test_subscriber_receives(self, home):
        q = bus.subscribe()
        bus.emit("test_event", {"a": 1})
        payload = q.get(timeout=2)
        assert '"test_event"' in payload
        bus.unsubscribe(q)


class TestStorage:
    def test_shared_asset_never_deleted(self, home):
        """A rejected scene must never delete a file another scene uses
        (shared candidates download to the same path)."""
        proj = state.new_project(ids.new_project_id(), {})
        from app.paths import work_dir
        d = work_dir(proj["id"]) / "downloads"
        d.mkdir(parents=True)
        shared = d / "shared.mp4"
        shared.write_bytes(b"x" * 1000)
        proj["chunks"] = [{"id": "ck01-00", "scenes": [
            {"id": "s0", "candidate": {"file": str(shared)}},
            {"id": "s1", "candidate": {"file": str(shared)}},
        ], "audio": None}]
        # s1 rejects the shared clip → file must survive (s0 still uses it)
        storage.delete_rejected_asset(proj, str(shared), "rejected",
                                      ignore_scene="s1")
        assert shared.exists()
        # s1 receives its replacement (realistic flow)
        proj["chunks"][0]["scenes"][1]["candidate"]["file"] = str(d / "other.mp4")
        # s0 also rejects → now unreferenced → deleted
        storage.delete_rejected_asset(proj, str(shared), "rejected",
                                      ignore_scene="s0")
        assert not shared.exists()

    def test_clean_project_temp(self, home):
        proj = state.new_project(ids.new_project_id(), {})
        from app.paths import work_dir
        d = work_dir(proj["id"]) / "downloads"
        d.mkdir(parents=True)
        (d / "junk.mp4").write_bytes(b"x" * 5000)
        (d / "junk2.mp4").write_bytes(b"y" * 7000)
        files, size = storage.clean_project_temp(proj)
        assert files == 2 and size == 12000
        assert not d.exists()
        # manifests must survive
        assert state.load(proj["id"]) is not None

    def test_delete_rejected_asset_outside_guard(self, home):
        proj = state.new_project(ids.new_project_id(), {})
        outside = str(home / "outside.bin")
        with open(outside, "wb") as fh:
            fh.write(b"data")
        storage.delete_rejected_asset(proj, outside, "rejected")
        assert os.path.exists(outside)  # never delete outside the work tree

    def test_usage_report(self, home):
        report = storage.usage_report()
        assert "permanent_total" in report and "temporary_total" in report
