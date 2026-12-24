"""Lightweight resource helpers for phone-aware concurrency on Android/Termux.

These helpers read real device state so the pipeline can scale workers
down under memory pressure instead of thrashing or OOM-killing itself.
"""
from __future__ import annotations

import os
import threading
import time

# Thresholds tuned for a ~7.4 GiB device (Infinix X6711 class).
# Below these free-RAM levels we deliberately reduce concurrency.
_LOW_RAM_MB = 1200
_MED_RAM_MB = 2000
_HIGH_RAM_MB = 3000
_PARALLEL_MIN_MB = 1800


def mem_available_mb() -> int:
    """Return approximate MemAvailable in MiB.

    Falls back to a conservative 1500 when /proc/meminfo is unreadable
    (rare under Termux, but keeps callers safe).
    """
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return 1500


def adaptive_download_workers(default: int = 6) -> int:
    """Cap parallel footage downloads by free RAM.

    Downloads are latency-bound, not CPU-bound, but each concurrent
    ffmpeg/probe + Python worker still holds buffers. On a 7 GiB phone
    we must not open 12 simultaneous transfers when free RAM is low.
    """
    avail = mem_available_mb()
    if avail < _LOW_RAM_MB:
        return 2
    if avail < _MED_RAM_MB:
        return 4
    if avail < _HIGH_RAM_MB:
        return min(default, 6)
    return min(default, 10)


def adaptive_parallel_segments(default: bool = True) -> bool:
    """Whether parallel segment encoding is safe right now.

    MediaCodec instances and x264 workers both consume significant RAM.
    When free memory is tight we force sequential encodes.
    """
    return bool(default) and mem_available_mb() >= _PARALLEL_MIN_MB


_RESOURCE_CACHE_LOCK = threading.Lock()
_STORAGE_CACHE_TS = 0.0
_STORAGE_CACHE: dict[str, float] = {}
_STORAGE_CACHE_TTL_S = 30.0


def _proc_rss_mb(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        pass
    return 0.0


def _children_map() -> dict[int, list[int]]:
    children: dict[int, list[int]] = {}
    try:
        for entry in os.scandir("/proc"):
            if not entry.name.isdigit():
                continue
            try:
                with open(f"/proc/{entry.name}/stat", encoding="utf-8") as fh:
                    raw = fh.read()
                tail = raw.rsplit(")", 1)[1].split()
                ppid = int(tail[1])
                children.setdefault(ppid, []).append(int(entry.name))
            except (OSError, ValueError, IndexError):
                continue
    except OSError:
        return {}
    return children


def project_yt_memory_mb() -> float:
    """RSS of the server plus live child processes, in MiB."""
    root = os.getpid()
    children = _children_map()
    seen = {root}
    stack = [root]
    total = 0.0
    while stack:
        pid = stack.pop()
        total += _proc_rss_mb(pid)
        for child in children.get(pid, ()):
            if child not in seen:
                seen.add(child)
                stack.append(child)
    return round(total, 1)


def memory_stats() -> dict[str, float]:
    total = available = 0
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) // 1024
                elif line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    used = max(0, total - available) if total else 0
    return {"total_mb": total, "available_mb": available,
            "used_mb": used,
            "used_percent": round((used / total) * 100, 1) if total else 0.0}


def resource_snapshot() -> dict:
    """Return live RAM plus lightly cached storage for the UI."""
    global _STORAGE_CACHE_TS, _STORAGE_CACHE
    now = time.monotonic()
    from . import paths, storage
    mem = memory_stats()
    ram = {**mem, "project_yt_mb": project_yt_memory_mb()}
    with _RESOURCE_CACHE_LOCK:
        if now - _STORAGE_CACHE_TS >= _STORAGE_CACHE_TTL_S or not _STORAGE_CACHE:
            disk = os.statvfs(str(paths.home()))
            disk_free = disk.f_bavail * disk.f_frsize
            disk_total = disk.f_blocks * disk.f_frsize
            _STORAGE_CACHE = {
                "project_yt_bytes": storage.dir_size(paths.home()),
                "disk_free_bytes": float(disk_free),
                "disk_total_bytes": float(disk_total),
                "disk_used_percent": round(
                    ((disk_total - disk_free) / disk_total) * 100, 1)
                    if disk_total else 0.0,
            }
            _STORAGE_CACHE_TS = now
        storage_snap = dict(_STORAGE_CACHE)
    return {"ram": ram, "storage": storage_snap}


def adaptive_range_connections(default: int = 4) -> int:
    """Choose HTTP range fan-out from live free RAM.

    A multi-range download is network-bound, but each connection can buffer a
    completed range before it is committed. Keep the fast four-way path on a
    healthy phone while preventing large simultaneous buffers during memory
    pressure.
    """
    avail = mem_available_mb()
    if avail < _LOW_RAM_MB:
        return 1
    if avail < _PARALLEL_MIN_MB:
        return min(default, 2)
    return min(default, 4)
