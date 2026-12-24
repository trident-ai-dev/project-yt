from __future__ import annotations

import hashlib
import json


def json_keys(path):
    return set(json.loads(path.read_text(encoding="utf-8")).get("keys") or [])


def test_active_media_cache_is_protected_by_lease(tmp_path, monkeypatch):
    from app.media import download as d
    from app import paths

    cache = tmp_path / "cache" / "clips"
    cache.mkdir(parents=True)
    lease = tmp_path / "cache" / ".media_leases"
    lease.mkdir(parents=True)
    monkeypatch.setattr(paths, "clip_cache_dir", lambda: cache)
    monkeypatch.setattr(paths, "media_cache_lease_dir", lambda: lease)
    src = tmp_path / "work.mp4"
    src.write_bytes(b"x" * 8192)
    url = "https://example.test/clip.mp4"
    d._CACHE_SIZE_ESTIMATE = None
    d.clip_cache_put(url, str(src), hashlib.sha256(src.read_bytes()).hexdigest(),
                      cache_owner="project-1")
    cp = d.clip_cache_path(url)
    assert cp.exists()
    # Android/Termux may copy instead of hardlinking; the project lease is the
    # authoritative protection in that case.
    assert d._lease_path("project-1").exists()
    removed, freed = d.reap_unreferenced_media_cache()
    assert (removed, freed) == (0, 0)
    assert cp.exists()


def test_media_cache_is_reclaimed_when_work_link_is_released(tmp_path, monkeypatch):
    from app.media import download as d
    from app import paths

    cache = tmp_path / "cache" / "clips"
    cache.mkdir(parents=True)
    lease = tmp_path / "cache" / ".media_leases"
    lease.mkdir(parents=True)
    monkeypatch.setattr(paths, "clip_cache_dir", lambda: cache)
    monkeypatch.setattr(paths, "media_cache_lease_dir", lambda: lease)
    src = tmp_path / "work.mp4"
    payload = b"media" * 2048
    src.write_bytes(payload)
    url = "https://example.test/reclaim.mp4"
    d._CACHE_SIZE_ESTIMATE = None
    d.clip_cache_put(url, str(src), hashlib.sha256(payload).hexdigest(),
                      cache_owner="project-1")
    cp = d.clip_cache_path(url)
    meta = cp.with_suffix(".json")
    src.unlink()
    assert d._cache_key(url) in json_keys(d._lease_path("project-1"))
    d.release_media_cache_owner("project-1")
    removed, freed = d.reap_unreferenced_media_cache()
    assert removed == 1
    assert freed == len(payload)
    assert not cp.exists()
    assert not meta.exists()


def test_release_one_cache_url_keeps_other_project_url(tmp_path, monkeypatch):
    from app.media import download as d
    from app import paths

    cache = tmp_path / "cache" / "clips"
    lease = tmp_path / "cache" / ".media_leases"
    cache.mkdir(parents=True)
    lease.mkdir(parents=True)
    monkeypatch.setattr(paths, "clip_cache_dir", lambda: cache)
    monkeypatch.setattr(paths, "media_cache_lease_dir", lambda: lease)
    src = tmp_path / "work.mp4"
    src.write_bytes(b"z" * 100)
    url1 = "https://example.test/one.mp4"
    url2 = "https://example.test/two.mp4"
    d.clip_cache_put(url1, str(src), hashlib.sha256(src.read_bytes()).hexdigest(), cache_owner="p1")
    d.clip_cache_put(url2, str(src), hashlib.sha256(src.read_bytes()).hexdigest(), cache_owner="p1")
    d.release_media_cache_url("p1", url1)
    assert d._cache_key(url2) in json_keys(d._lease_path("p1"))
    assert d._cache_key(url1) not in json_keys(d._lease_path("p1"))


def test_leased_media_without_sidecar_survives_concurrent_gc(tmp_path, monkeypatch):
    from app.media import download as d
    from app import paths

    cache = tmp_path / "cache" / "clips"
    lease = tmp_path / "cache" / ".media_leases"
    cache.mkdir(parents=True)
    lease.mkdir(parents=True)
    monkeypatch.setattr(paths, "clip_cache_dir", lambda: cache)
    monkeypatch.setattr(paths, "media_cache_lease_dir", lambda: lease)
    media = cache / ("q" * 40)
    media.write_bytes(b"new-cache")
    d._lease_cache_entry("https://example.test/race.mp4", "race-project")
    # Simulate the writer's tiny sidecar-publication window: the lease exists
    # but the verification sidecar does not yet.
    media_key = d._cache_key("https://example.test/race.mp4")
    media.rename(cache / media_key)
    leased_path = cache / media_key
    removed, freed = d.reap_unreferenced_media_cache()
    assert (removed, freed) == (0, 0)
    assert leased_path.exists()
    d.release_media_cache_owner("race-project")
    removed, freed = d.reap_unreferenced_media_cache()
    assert removed == 1
    assert freed == len(b"new-cache")


def test_legacy_media_without_sidecar_is_reclaimed(tmp_path, monkeypatch):
    from app.media import download as d
    from app import paths

    cache = tmp_path / "cache" / "clips"
    cache.mkdir(parents=True)
    monkeypatch.setattr(paths, "clip_cache_dir", lambda: cache)
    legacy = cache / ("l" * 40)
    legacy.write_bytes(b"legacy-media")
    removed, freed = d.reap_unreferenced_media_cache()
    assert (removed, freed) == (1, len(b"legacy-media"))
    assert not legacy.exists()


def test_cache_eviction_does_not_delete_leased_media(tmp_path, monkeypatch):
    from app.media import download as d
    from app import paths

    cache = tmp_path / "cache" / "clips"
    lease = tmp_path / "cache" / ".media_leases"
    cache.mkdir(parents=True)
    lease.mkdir(parents=True)
    monkeypatch.setattr(paths, "clip_cache_dir", lambda: cache)
    monkeypatch.setattr(paths, "media_cache_lease_dir", lambda: lease)
    monkeypatch.setattr(d, "CLIP_CACHE_MAX_BYTES", 1)
    src = tmp_path / "work.mp4"
    src.write_bytes(b"leased-media")
    url = "https://example.test/leased.mp4"
    d.clip_cache_put(url, str(src), hashlib.sha256(src.read_bytes()).hexdigest(), cache_owner="p1")
    d._cache_evict()
    cp = d.clip_cache_path(url)
    assert cp.exists()
    d.release_media_cache_owner("p1")
    d.reap_unreferenced_media_cache()
    assert not cp.exists()


def test_cache_eviction_removes_media_and_sidecar_together(tmp_path, monkeypatch):
    from app.media import download as d
    from app import paths

    cache = tmp_path / "cache" / "clips"
    cache.mkdir(parents=True)
    monkeypatch.setattr(paths, "clip_cache_dir", lambda: cache)
    monkeypatch.setattr(d, "CLIP_CACHE_MAX_BYTES", 1)
    monkeypatch.setattr(d, "reap_unreferenced_media_cache", lambda: (0, 0))
    media = cache / ("a" * 40)
    media.write_bytes(b"12345")
    media.with_suffix(".json").write_text("{}")
    d._cache_evict()
    assert not media.exists()
    assert not media.with_suffix(".json").exists()


def test_failed_project_cleanup_keeps_lease(tmp_path, monkeypatch):
    from app import storage, paths
    from app.media import download as d

    root = tmp_path / "home"
    work = root / "work" / "p1"
    (work / "downloads").mkdir(parents=True)
    (work / "downloads" / "live.mp4").write_bytes(b"live")
    lease = root / "cache" / ".media_leases"
    lease.mkdir(parents=True)
    monkeypatch.setattr(paths, "media_cache_lease_dir", lambda: lease)
    monkeypatch.setattr(storage, "work_dir", lambda pid=None: root / "work" if pid is None else root / "work" / pid)
    d._lease_cache_entry("https://example.test/live.mp4", "p1")
    monkeypatch.setattr(storage, "delete_path", lambda path: (0, 0))
    proj = {"id":"p1", "cleanup":{"temp_deleted":0,"temp_bytes_freed":0}}
    files, size = storage.clean_project_temp(proj)
    assert (files, size) == (0, 0)
    assert proj["cleanup"]["done"] is False
    assert d._lease_path("p1").exists()
    d.release_media_cache_owner("p1")


def test_render_cache_release_keeps_merged_video(tmp_path, monkeypatch):
    from app import storage

    home = tmp_path / "home"
    rdir = home / "work" / "p1" / "render"
    rdir.mkdir(parents=True)
    merged = rdir / "merged.mp4"
    merged.write_bytes(b"merged")
    (rdir / "segment.mp4").write_bytes(b"segment" * 100)
    (rdir / "captions").mkdir()
    (rdir / "captions" / "captions.ass").write_text("captions")
    work_fn = lambda pid=None: home / "work" if pid is None else home / "work" / pid
    monkeypatch.setattr(storage, "work_dir", work_fn)
    files, size = storage.release_render_cache({"id": "p1"})
    assert files == 2
    assert size == len(b"segment" * 100) + len("captions")
    assert merged.exists()
    assert not (rdir / "segment.mp4").exists()


def test_project_media_release_handles_shared_source_once(tmp_path, monkeypatch):
    from app import storage, paths

    home = tmp_path / "home"
    work = home / "work" / "p1" / "downloads"
    work.mkdir(parents=True)
    work_fn = lambda pid=None: home / "work" if pid is None else home / "work" / pid
    monkeypatch.setattr(paths, "work_dir", work_fn)
    monkeypatch.setattr(storage, "work_dir", work_fn)
    src = work / "shared.mp4"
    src.write_bytes(b"x" * 100)
    proj = {
        "id": "p1",
        "chunks": [
            {"id": "c1", "scenes": [{"candidate": {"file": str(src)}}]},
            {"id": "c2", "scenes": [{"candidate": {"file": str(src)}}]},
        ],
    }
    files, size = storage.release_project_media(proj)
    assert (files, size) == (1, 100)
    assert not src.exists()
