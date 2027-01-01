"""Media storage lifecycle.

Policy (spec §14/§19/§27):
  - never download every candidate; only selected assets become files
  - downloaded media is TEMPORARY working data
  - rejected assets are deleted immediately when no longer referenced
  - after final delivery all temporary media is deleted
  - permanent data: config, manifests/checkpoints, models, final outputs, logs

The manager records every deletion so it is visible in logs/UI.
"""
from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from . import logs, paths
from .paths import work_dir

logger = logs.get_logger("storage")

_LOCK = threading.RLock()


def _allowed_work_dirs(project_id: str) -> set[Path]:
    """Accept both legacy HOME/work/<id> and v2 projects/<id>/work layouts."""
    dirs = {work_dir(project_id).resolve()}
    try:
        dirs.add((paths.project_dir(project_id) / "work").resolve())
    except OSError:
        pass
    return dirs


def _inside_project_work(path: Path, project_id: str) -> bool:
    resolved = path.resolve()
    return any(resolved.is_relative_to(d) for d in _allowed_work_dirs(project_id))


def _cleanup_record(proj: dict) -> dict:
    cleanup = proj.get("cleanup")
    if not isinstance(cleanup, dict):
        cleanup = {"temp_deleted": 0, "temp_bytes_freed": 0}
        proj["cleanup"] = cleanup
    cleanup.setdefault("temp_deleted", 0)
    cleanup.setdefault("temp_bytes_freed", 0)
    return cleanup


def dir_size(path: Path) -> int:
    total = 0
    try:
        for root, _dirs, files in os.walk(path):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:
                    pass
    except OSError:
        pass
    return total


def delete_path(path: Path, missing_ok: bool = True) -> tuple[int, int]:
    """Delete a file or directory; returns (files_deleted, bytes_freed)."""
    if path is None:
        return 0, 0
    path = Path(path)
    if not path.exists():
        return 0, 0
    try:
        if path.is_dir():
            size = dir_size(path)
            files = sum(len(fs) for _, _, fs in os.walk(path))
            shutil.rmtree(path)
            if path.exists():
                raise OSError(f"directory deletion did not complete: {path}")
        else:
            size = path.stat().st_size
            files = 1
            path.unlink(missing_ok=missing_ok)
        logger.info("storage: deleted %s (%d files, %s bytes)",
                    path, files, size)
        return files, size
    except OSError as exc:
        logger.warning("storage: could not delete %s: %s", path, exc)
        return 0, 0


def is_referenced(proj: dict, asset_path: str, ignore_scene: str | None = None) -> bool:
    """True when any scene/audio record in the project still references
    this file (shared candidates are downloaded once — a rejected scene
    must never delete an approved scene's asset). `ignore_scene` excludes
    the rejecting scene's own reference."""
    try:
        target = Path(asset_path).resolve()
    except OSError:
        return False
    refs: set[str] = set()
    for c in proj.get("chunks", []):
        for sc in c.get("scenes", []):
            if ignore_scene and sc.get("id") == ignore_scene:
                continue
            f = (sc.get("candidate") or {}).get("file")
            if f:
                refs.add(str(f))
        audio = c.get("audio") or {}
        assets = audio.get("assets") if isinstance(audio, dict) else None
        if isinstance(assets, dict):
            for entry in assets.values():
                if isinstance(entry, dict):
                    f = entry.get("file")
                    if f:
                        refs.add(str(f))
                elif isinstance(entry, list):
                    for item in entry:
                        if isinstance(item, dict) and item.get("file"):
                            refs.add(str(item["file"]))
    for f in refs:
        try:
            if Path(f).resolve() == target:
                return True
        except OSError:
            continue
    return False


def _chunk_asset_paths(chunk: dict) -> set[str]:
    """Collect optional media files owned by one completed chunk."""
    out: set[str] = set()
    for scene in chunk.get("scenes", []):
        path = (scene.get("candidate") or {}).get("file")
        if path:
            out.add(str(path))
    audio = chunk.get("audio") or {}
    assets = audio.get("assets") if isinstance(audio, dict) else None
    if isinstance(assets, dict):
        for entry in assets.values():
            if isinstance(entry, dict):
                if entry.get("file"):
                    out.add(str(entry["file"]))
            elif isinstance(entry, list):
                for item in entry:
                    if isinstance(item, dict) and item.get("file"):
                        out.add(str(item["file"]))
    return out


def release_render_cache(proj: dict) -> tuple[int, int]:
    """Delete render intermediates while keeping the merged video."""
    rdir = work_dir(proj["id"]) / "render"
    keep = rdir / "merged.mp4"
    files = size = 0
    if not rdir.exists():
        return 0, 0
    try:
        for entry in list(rdir.iterdir()):
            if entry == keep:
                continue
            f, s = delete_path(entry)
            files += f
            size += s
    except OSError as exc:
        logger.debug("storage: render-cache release skipped: %s", exc)
    return files, size


def release_project_media(proj: dict) -> tuple[int, int]:
    """Release the whole project's source media after final QC."""
    paths_to_release: set[str] = set()
    for chunk in proj.get("chunks", []):
        paths_to_release.update(_chunk_asset_paths(chunk))
    files = size = 0
    with _LOCK:
        for raw in paths_to_release:
            try:
                path = Path(raw).resolve()
                if not _inside_project_work(path, proj["id"]):
                    continue
                f, s = delete_path(path)
                files += f
                size += s
            except OSError:
                continue
    try:
        from .media.download import (reap_unreferenced_media_cache,
                                     release_media_cache_owner)
        release_media_cache_owner(proj.get("id"))
        reap_unreferenced_media_cache()
    except Exception as exc:  # noqa: BLE001 - cache is disposable
        logger.debug("storage: project media-cache reap skipped: %s", exc)
    return files, size


def release_chunk_media(proj: dict, chunk_id: str) -> tuple[int, int]:
    """Release source clips/audio after a chunk has passed its QC.

    The chunk draft is already the durable input for merge, so its downloaded
    source media is no longer needed. Shared paths are retained when another
    chunk still references them. Cache hardlinks are reaped separately after
    these work links disappear.
    """
    chunk = next((c for c in proj.get("chunks", []) if c.get("id") == chunk_id), None)
    if chunk is None:
        return 0, 0
    own = _chunk_asset_paths(chunk)
    if not own:
        return 0, 0
    other: set[str] = set()
    for c in proj.get("chunks", []):
        if c is chunk:
            continue
        other.update(_chunk_asset_paths(c))
    files = size = 0
    with _LOCK:
        for raw in own - other:
            try:
                path = Path(raw).resolve()
                if not _inside_project_work(path, proj["id"]):
                    continue
                f, s = delete_path(path)
                files += f
                size += s
            except OSError:
                continue
    try:
        from .media.download import reap_unreferenced_media_cache
        cn, cb = reap_unreferenced_media_cache()
        if cn or cb:
            logger.info("storage: reclaimed %d unreferenced media-cache files (%s bytes) after chunk %s",
                        cn, cb, chunk_id)
    except Exception as exc:  # noqa: BLE001 - cache is disposable
        logger.debug("storage: media-cache reap after chunk %s skipped: %s", chunk_id, exc)
    return files, size


def _project_uses_cache_url(proj: dict, url: str | None) -> bool:
    if not url:
        return False
    target = str(url)
    for chunk in proj.get("chunks", []):
        for scene in chunk.get("scenes", []):
            if (scene.get("candidate") or {}).get("cache_url") == target:
                return True
        audio = chunk.get("audio") or {}
        assets = audio.get("assets") if isinstance(audio, dict) else None
        if isinstance(assets, dict):
            for entry in assets.values():
                if isinstance(entry, dict) and entry.get("cache_url") == target:
                    return True
                if isinstance(entry, list) and any(
                        isinstance(item, dict) and item.get("cache_url") == target
                        for item in entry):
                    return True
    return False


def delete_rejected_asset(proj: dict, asset_path: str, reason: str,
                          ignore_scene: str | None = None,
                          cache_url: str | None = None) -> None:
    """Delete a downloaded candidate that was rejected / no longer referenced.
    NEVER deletes a file that another scene still references."""
    with _LOCK:
        if is_referenced(proj, asset_path, ignore_scene=ignore_scene):
            logger.info("storage: keeping %s — still referenced by another scene "
                        "(rejected with: %s)", asset_path, reason[:120])
            return
        path = Path(asset_path)
        if not path.exists():
            return
        try:
            # only delete inside the project work tree (legacy or v2 layout)
            if _inside_project_work(path, proj["id"]):
                files, size = delete_path(path)
                cleanup = _cleanup_record(proj)
                cleanup["temp_deleted"] += files
                cleanup["temp_bytes_freed"] += size
                if cache_url and not _project_uses_cache_url(proj, cache_url):
                    from .media.download import release_media_cache_url, reap_unreferenced_media_cache
                    release_media_cache_url(proj.get("id"), cache_url)
                    reap_unreferenced_media_cache()
        except OSError:
            pass


def clean_project_temp(proj: dict, keep_manifest: bool = True) -> tuple[int, int]:
    """Remove ALL temporary working media for a project.

    Keeps manifests/state. Called after delivery, cancel or failure.
    """
    files, size = 0, 0
    failed: list[str] = []
    for wd in _allowed_work_dirs(proj["id"]):
        for sub in ("downloads", "render"):
            target = wd / sub
            if not target.exists():
                continue
            f, s = delete_path(target)
            files += f
            size += s
            if target.exists():
                failed.append(str(target))
    cleanup = _cleanup_record(proj)
    cleanup["temp_deleted"] += files
    cleanup["temp_bytes_freed"] += size
    # Downloads/render files are the authoritative active references for the
    # media cache. Once they are gone, an unleased cache entry is disposable.
    try:
        from .media.download import (reap_unreferenced_media_cache,
                                     release_media_cache_owner)
        # Keep the lease while cleanup is incomplete so a resumable/failed
        # project cannot lose its warm media cache underneath it.
        if not failed:
            release_media_cache_owner(proj.get("id"))
        cn, cb = reap_unreferenced_media_cache()
        if cn or cb:
            logger.info("storage: post-cleanup media-cache GC removed %d files (%s bytes)", cn, cb)
    except Exception as exc:  # noqa: BLE001 - cache must never block cleanup
        logger.debug("storage: post-cleanup media-cache GC skipped: %s", exc)
    cleanup["done"] = not failed
    cleanup["ts"] = time.time()
    if failed:
        cleanup["errors"] = failed
        logger.warning("storage: temporary cleanup incomplete for %s: %s",
                       proj["id"], ", ".join(failed))
    else:
        cleanup.pop("errors", None)
    return files, size


def usage_report(proj_id: str | None = None) -> dict[str, Any]:
    """Current disk footprint of runtime data (permanent vs temporary)."""
    from . import paths
    _ = paths.home()
    perm_dirs = [paths.projects_dir(), paths.models_dir(), paths.outputs_dir()]
    temp_dirs = [paths.work_dir(proj_id)] if proj_id else [paths.work_dir()]
    perm = {str(d): dir_size(d) for d in perm_dirs}
    temp = {str(d): dir_size(d) for d in temp_dirs}
    return {
        "permanent": perm,
        "permanent_total": sum(perm.values()),
        "temporary": temp,
        "temporary_total": sum(temp.values()),
    }


CACHE_POLICY = {
    # Shared clip cache: big enough to materially help repeat runs, bounded so
    # the phone never accumulates an unbounded media archive.
    "clips": {"max_bytes": 3 * 1024 * 1024 * 1024, "ttl_s": 30 * 24 * 3600},
    "llm": {"max_bytes": 256 * 1024 * 1024, "ttl_s": 30 * 24 * 3600},
    # Search/probe metadata are tiny but become stale quickly.
    "metadata": {"max_bytes": 32 * 1024 * 1024, "ttl_s": 48 * 3600},
}


def _cache_entries(root: Path):
    try:
        return [p for p in root.rglob("*") if p.is_file()]
    except OSError:
        return []


def _trim_directory(root: Path, max_bytes: int, ttl_s: float,
                    now: float) -> tuple[int, int]:
    removed = freed = 0
    entries = _cache_entries(root)
    total = 0
    live: list[tuple[float, Path, int]] = []
    for p in entries:
        try:
            st = p.stat()
            age = now - st.st_mtime
            size = st.st_size
            if age > ttl_s:
                p.unlink()
                removed += 1
                freed += size
                continue
            total += size
            live.append((st.st_mtime, p, size))
        except OSError:
            continue
    # LRU eviction: oldest first, with a hard byte ceiling.
    if total > max_bytes:
        for _mtime, p, size in sorted(live, key=lambda x: x[0]):
            if total <= max_bytes:
                break
            try:
                p.unlink()
                total -= size
                removed += 1
                freed += size
            except OSError:
                pass
    return removed, freed


def maintain_cache() -> tuple[int, int]:
    """Bound persistent caches without destroying their warm state.

    Cache data is an optimization, not project state. Small metadata/LLM
    caches survive restart under TTL/LRU rules; large media cache entries are
    kept only while a live work-file hardlink proves they are still in use.
    This makes storage reclaim happen from the pipeline lifecycle, not from a
    blind time-based purge.
    """
    from . import paths
    root = paths.cache_dir()
    if not root.exists():
        return 0, 0
    now = time.time()
    try:
        from .media.download import reap_unreferenced_media_cache
        media_removed, media_freed = reap_unreferenced_media_cache()
    except Exception as exc:  # noqa: BLE001 - cache maintenance is best-effort
        logger.debug("cache: media-cache reap skipped: %s", exc)
        media_removed = media_freed = 0
    removed = media_removed
    freed = media_freed
    for name, policy in CACHE_POLICY.items():
        # Managed media is lifecycle-bound to work-file hardlinks and is
        # reaped above. Do not let the generic TTL/LRU code split media files
        # from their JSON sidecars.
        if name == "clips":
            continue
        sub = root / name
        if sub.exists():
            n, b = _trim_directory(sub, policy["max_bytes"],
                                    policy["ttl_s"], now)
            removed += n
            freed += b
    # Root-level JSON caches are managed by their own loaders/TTLs. Remove
    # old disposable metadata, but keep durable learning and provider-health
    # state: deleting those resets learned provider order and retries bad keys.
    durable = {"visual_retrieval_learning.json", "media_api_health.json"}
    for p in _cache_entries(root):
        if p.parent != root or p.name in durable:
            continue
        try:
            st = p.stat()
            if now - st.st_mtime > CACHE_POLICY["metadata"]["ttl_s"]:
                p.unlink()
                removed += 1
                freed += st.st_size
        except OSError:
            pass
    logger.info("cache maintained: %d files, %.1f MB freed",
                removed, freed / 1048576.0)
    return removed, freed


def purge_cache() -> tuple[int, int]:
    """Explicit destructive cache purge for manual/admin use only.

    Normal startup/export paths use maintain_cache() so warm caches survive.
    """
    from . import paths
    root = paths.cache_dir()
    files = freed = 0
    if not root.exists():
        return 0, 0
    for entry in root.iterdir():
        try:
            if entry.is_dir():
                entry_freed = entry_files = 0
                for r, _dirs, names in os.walk(entry):
                    for n in names:
                        try:
                            fp = os.path.join(r, n)
                            entry_freed += os.path.getsize(fp)
                            entry_files += 1
                        except OSError:
                            pass
                shutil.rmtree(entry)
                if entry.exists():
                    raise OSError(f"cache directory deletion did not complete: {entry}")
                entry.mkdir(parents=True, exist_ok=True)
                freed += entry_freed
                files += entry_files
            else:
                entry_size = entry.stat().st_size
                entry.unlink()
                if entry.exists():
                    raise OSError(f"cache file deletion did not complete: {entry}")
                freed += entry_size
                files += 1
        except OSError as exc:
            logger.warning("could not purge cache entry %s: %s", entry, exc)
    logger.info("cache purged: %d files, %.1f MB freed", files, freed / 1048576.0)
    return files, freed
