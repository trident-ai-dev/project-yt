"""Cache lifetime and post-run memory offload.

Shared caches persist across runs for speed, with TTL/LRU maintenance keeping
the phone bounded. The finished video remains the permanent deliverable.
"""
from __future__ import annotations

import pytest

from app import storage


@pytest.fixture
def fake_cache(tmp_path, monkeypatch):
    """A realistic cache tree with managed media sidecars."""
    root = tmp_path / "cache"
    (root / "clips").mkdir(parents=True)
    (root / "llm").mkdir()
    (root / "wayback_pages").mkdir()
    (root / "clips" / ("a" * 40)).write_bytes(b"x" * 5000)
    (root / "clips" / ("a" * 40)).with_suffix(".json").write_text("{}")
    (root / "clips" / ("b" * 40)).write_bytes(b"y" * 3000)
    (root / "clips" / ("b" * 40)).with_suffix(".json").write_text("{}")
    (root / "llm" / "k1.json").write_text("{}")
    (root / "wayback_pages" / "p.html").write_text("<html>")
    (root / "wayback.json").write_text("{}")
    from app import paths
    monkeypatch.setattr(paths, "cache_dir", lambda: root)
    monkeypatch.setattr(paths, "clip_cache_dir", lambda: root / "clips")
    monkeypatch.setattr(paths, "media_cache_lease_dir", lambda: root / ".media_leases")
    (root / ".media_leases").mkdir()
    return root


class TestCacheMaintenance:
    def test_maintenance_reclaims_unleased_media_cache(self, fake_cache):
        files, freed = storage.maintain_cache()
        assert files >= 2
        assert freed >= 8000
        assert not (fake_cache / "clips" / ("a" * 40)).exists()
        assert not (fake_cache / "clips" / ("b" * 40)).exists()
        assert (fake_cache / "llm" / "k1.json").exists()

    def test_maintenance_trims_old_entries(self, fake_cache):
        import os, time
        old = fake_cache / "clips" / ("a" * 40)
        old_time = time.time() - 40 * 24 * 3600
        os.utime(old, (old_time, old_time))
        files, freed = storage.maintain_cache()
        assert files >= 2
        assert freed >= 8000
        assert not old.exists()

    def test_maintenance_keeps_cache_directories_usable(self, fake_cache):
        storage.maintain_cache()
        for sub in ("clips", "llm", "wayback_pages"):
            assert (fake_cache / sub).is_dir()

    def test_explicit_purge_is_still_available(self, fake_cache):
        files, freed = storage.purge_cache()
        assert files == 7
        assert freed == 8000 + len("{}") * 4 + len("<html>")

    def test_finished_video_is_not_in_cache(self, fake_cache, tmp_path):
        out = tmp_path / "outputs" / "proj"
        out.mkdir(parents=True)
        final = out / "video-final.mp4"
        final.write_bytes(b"v" * 999)
        storage.maintain_cache()
        assert final.read_bytes() == b"v" * 999


class TestMaintenanceIsWiredIn:
    def test_export_maintains_after_delivery(self):
        import inspect
        from app.pipeline import stages
        src = inspect.getsource(stages.stage_export)
        assert "maintain_cache" in src
        assert src.index("maintain_cache") > src.index('ctx.stage_done("export"')

    def test_maintenance_failure_cannot_fail_delivered_video(self):
        import inspect
        from app.pipeline import stages
        src = inspect.getsource(stages.stage_export)
        i = src.index("maintain_cache")
        assert "try:" in src[:i]

    def test_server_boot_maintains_before_resuming(self):
        import inspect
        import server.main as m
        src = inspect.getsource(m.create_app)
        assert "maintain_cache" in src


class TestMemoryOffload:
    def test_offload_resets_the_phase_guard(self):
        from app.llm import phase
        from app.pipeline.orchestrator import offload_memory
        with phase.phase(phase.ACQUIRE):
            pass
        phase.record_call("global_blueprint")
        offload_memory()
        assert phase.current() == phase.PLAN
        assert phase.calls_by_phase()[phase.PLAN] == 0, "counters not cleared"
        assert phase.blocked_attempts() == []

    def test_offload_never_raises(self):
        from app.pipeline.orchestrator import offload_memory
        offload_memory()          # must complete on any platform

    def test_finish_is_hooked_to_offload(self):
        import inspect
        from app.pipeline import orchestrator as o
        assert "offload_memory" in inspect.getsource(o._finish)

    def test_offload_waits_for_concurrent_runs(self):
        """Stripping memory while a second project is still running would pull
        state out from under it."""
        import inspect
        from app.pipeline import orchestrator as o
        src = inspect.getsource(o._finish)
        assert "ACTIVE" in src and "still_active" in src, \
            "_finish offloads without checking for concurrent runs"
