from pathlib import Path


def test_resource_snapshot_caches_storage_but_keeps_ram_live(monkeypatch, tmp_path):
    import app.resources as resources
    import app.paths as paths
    import app.storage as storage

    resources._STORAGE_CACHE = {}
    resources._STORAGE_CACHE_TS = 0.0
    monkeypatch.setattr(paths, "home", lambda: tmp_path)
    calls = []
    monkeypatch.setattr(storage, "dir_size", lambda p: calls.append(1) or 1234)
    monkeypatch.setattr(resources, "project_yt_memory_mb", lambda: 7.5)
    monkeypatch.setattr(resources.os, "statvfs", lambda p: type("S", (), {
        "f_bavail": 100, "f_blocks": 200, "f_frsize": 4096})())

    first = resources.resource_snapshot()
    second = resources.resource_snapshot()
    assert first["ram"]["project_yt_mb"] == 7.5
    assert first["storage"]["project_yt_bytes"] == 1234
    assert second["storage"] == first["storage"]
    assert len(calls) == 1


def test_ui_resource_monitor_is_present_and_media_poll_is_manual():
    html = Path("server/static/index.html").read_text(encoding="utf-8")
    assert 'id="resourcePill"' in html
    assert 'id="ramValue"' in html
    assert 'id="storageValue"' in html
    assert "/api/system/resources" in html
    assert "setInterval(meLoad, 15000)" not in html
