"""Bounded media downloader.

- streams to a temp file then atomically renames
- enforces size caps and timeouts
- validates media on demand
- only selected assets are ever downloaded (spec §14/§19)
"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import threading
import time
import urllib.parse
from pathlib import Path

import requests

from .. import logs, paths
from ..media import ffmpeg

logger = logs.get_logger("media.download")

USER_AGENT = ("Mozilla/5.0 (Linux; Android 13; Mobile) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0 Mobile Safari/537.36")


# ONE shared HTTPAdapter for the whole process.
#
# Every http_session() call used to build a fresh requests.Session, and
# download() is called without a session argument, so every search request and
# every clip download paid a full TCP + TLS handshake. A Session gives
# connection reuse; throwing one away per request defeats most of it.
#
# The fix is to share the ADAPTER, not the Session. requests.Session is not
# thread-safe (psf/requests#1871; a maintainer recommends one Session per
# thread) and this codebase downloads footage 3-wide in threads. HTTPAdapter is
# the object that actually owns the urllib3 PoolManager, so mounting one shared
# adapter on per-call Sessions gives full connection reuse with no shared
# mutable Session state.
#
# pool_maxsize must be >= the download_workers limit or the pool throttles the
# very concurrency it is meant to serve.
_ADAPTER = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
atexit.register(_ADAPTER.close)


_SIGNED_QUERY_KEYS = {
    "sig", "signature", "token", "access_token", "auth", "authorization",
    "expires", "expiry", "policy", "key-pair-id", "awsaccesskeyid",
    "hdnea", "hdntl", "jwt", "hmac",
}


def _url_is_signed(url: str) -> bool:
    """Identify URLs whose query may be short-lived credentials."""
    try:
        for key, _value in urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query, keep_blank_values=False):
            k = key.lower().replace("_", "-")
            if k in _SIGNED_QUERY_KEYS or k.startswith(("x-amz-", "x-goog-", "x-ms-token", "x-ms-signature")):
                return True
    except (TypeError, ValueError):
        return True
    return False


def _safe_url_display(url: str) -> str:
    """Log a URL without its query string or fragment."""
    try:
        u = urllib.parse.urlsplit(url)
        return f"{u.scheme}://{u.netloc}{u.path}"[:140]
    except (TypeError, ValueError):
        return "<invalid-url>"


def http_session(timeout: float = 20) -> requests.Session:
    s = requests.Session()
    s.mount("https://", _ADAPTER)
    s.mount("http://", _ADAPTER)
    s.headers.update({
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/json;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        # media bytes must arrive EXACTLY as stored — a transparent proxy
        # or a mismatched Content-Encoding header must never trigger
        # requests' automatic (de)compression on binary payloads
        "Accept-Encoding": "identity",
    })
    return s


# ------------------------------------------------------------- persistent clip cache
# Stock footage is the dominant cost in a run (~615 s of ~1500 s). Measured
# across 5 projects on the phone: 64.6% mean pairwise overlap of candidate ids -
# the same queries reliably return the same clips. select.py is novelty-first
# WITHIN a run, so nothing was reused ACROSS runs.
#
# Keyed by URL, not content: the bytes do not exist until after the fetch, so a
# content hash cannot decide whether to download. The hash is used afterwards to
# detect a changed asset behind a stable URL.
CLIP_CACHE_MAX_BYTES = 3 * 1024 * 1024 * 1024   # ~3 GB

_CACHE_SIZE_LOCK = threading.RLock()
_CACHE_SIZE_ESTIMATE: tuple[int, int] | None = None
_CACHE_SAMPLE_BYTES = 64 * 1024


def _sample_fingerprint(path: str) -> str:
    """Hash only the first/last 64 KiB for cheap cache-hit integrity checks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        first = fh.read(_CACHE_SAMPLE_BYTES)
        h.update(first)
        try:
            fh.seek(max(0, os.fstat(fh.fileno()).st_size - _CACHE_SAMPLE_BYTES))
            h.update(fh.read(_CACHE_SAMPLE_BYTES))
        except OSError:
            pass
    return h.hexdigest()


def clip_cache_path(url: str) -> Path:
    return paths.clip_cache_dir() / hashlib.sha256(url.encode()).hexdigest()[:40]


# Eviction is gated behind a SOFT limit rather than run on every put.
#
# _cache_evict() lists the whole cache directory and stat()s every entry. On a
# full 3 GB cache holding ~110 clips that is ~220 syscalls on slow phone flash,
# paid on EVERY download, ~99% of the time for nothing. Measured cost of the
# full scan is ~0.3-0.5 s per clip.
#
# The soft limit lets the cache overshoot the hard cap by at most one clip
# before a scan happens. One 27.9 MB clip over a 3 GB cap is not a problem;
# 220 syscalls per download is.
CACHE_EVICT_SOFT_BYTES = int(CLIP_CACHE_MAX_BYTES * 0.98)
MEDIA_CACHE_LEASE_TTL_S = 2 * 60 * 60
_LEASE_LOCK = threading.RLock()


def _cache_media_entries() -> list[Path]:
    """Return managed media cache files, excluding JSON sidecars."""
    try:
        return [p for p in paths.clip_cache_dir().iterdir()
                if p.is_file() and not p.name.endswith(".json")]
    except OSError:
        return []


def _lease_path(owner: str) -> Path:
    key = hashlib.sha256(str(owner).encode()).hexdigest()[:32]
    return paths.media_cache_lease_dir() / f"{key}.json"


def _cache_key(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()[:40]


def _lease_cache_entry(url: str, owner: str | None) -> None:
    if not owner:
        return
    try:
        lease_dir = paths.media_cache_lease_dir()
        lease_dir.mkdir(parents=True, exist_ok=True)
        path = _lease_path(owner)
        key = _cache_key(url)
        with _LEASE_LOCK:
            data = {"project_id": str(owner), "keys": [], "updated": time.time()}
            if path.exists():
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        data.update(raw)
                except (OSError, ValueError, TypeError):
                    pass
            keys = {str(k) for k in (data.get("keys") or [])}
            keys.add(key)
            data["keys"] = sorted(keys)
            data["updated"] = time.time()
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp, path)
    except OSError:
        pass


def release_media_cache_url(owner: str | None, url: str | None) -> None:
    """Release one URL from a project's disposable media-cache lease."""
    if not owner or not url:
        return
    try:
        path = _lease_path(owner)
        key = _cache_key(url)
        with _LEASE_LOCK:
            if not path.exists():
                return
            raw = json.loads(path.read_text(encoding="utf-8"))
            keys = {str(k) for k in (raw.get("keys") or [])}
            keys.discard(key)
            if not keys:
                path.unlink(missing_ok=True)
                return
            raw["keys"] = sorted(keys)
            raw["updated"] = time.time()
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(raw), encoding="utf-8")
            os.replace(tmp, path)
    except (OSError, ValueError, TypeError):
        pass


def release_media_cache_owner(owner: str | None) -> None:
    """Release every media-cache lease owned by one project."""
    if not owner:
        return
    try:
        path = _lease_path(owner)
        with _LEASE_LOCK:
            path.unlink(missing_ok=True)
    except OSError:
        pass


def _leased_media_keys() -> set[str]:
    """Read live project leases once; remove expired crash leftovers."""
    leased: set[str] = set()
    now = time.time()
    try:
        lease_dir = paths.media_cache_lease_dir()
        for path in lease_dir.glob("*.json"):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                updated = float(raw.get("updated") or path.stat().st_mtime)
                if now - updated > MEDIA_CACHE_LEASE_TTL_S:
                    path.unlink(missing_ok=True)
                    continue
                leased.update(str(k) for k in (raw.get("keys") or []))
            except (OSError, ValueError, TypeError):
                continue
    except OSError:
        pass
    return leased


def reap_unreferenced_media_cache() -> tuple[int, int]:
    """Delete disposable media cache entries with neither a lease nor a live link.

    A lease is required on Android/Termux where the cache may be a copied file
    rather than a hardlink. Hardlink count remains a second protection on
    platforms that support it. Expired leases are crash-safe garbage.
    """
    removed = freed = 0
    changed = False
    leased = _leased_media_keys()
    for media in _cache_media_entries():
        meta = media.with_suffix(".json")
        key = media.name
        # Protect an actively leased file even during the tiny write window
        # before its sidecar is atomically published. Without this ordering,
        # concurrent maintenance could delete a just-downloaded cache object.
        if key in leased:
            continue
        if not meta.exists():
            # Legacy/unmanaged media has no verification metadata and cannot
            # satisfy clip_cache_get(); reclaim it immediately.
            try:
                size = media.stat().st_size
                media.unlink()
                removed += 1
                freed += size
                changed = True
            except OSError:
                pass
            continue
        key = media.name
        try:
            st = media.stat()
            if key in leased:
                continue
            # Removing an UNLEASED cache link is safe even when a live work
            # file hardlinks the same inode: that work file keeps its bytes.
            # Keeping the cache link forever leaked every released clip.
            size = st.st_size
            media.unlink()
            removed += 1
            freed += size
            changed = True
            try:
                meta.unlink()
            except OSError:
                pass
        except OSError:
            continue
    try:
        for meta in paths.clip_cache_dir().glob("*.json"):
            media = meta.with_suffix("")
            if not media.exists():
                try:
                    meta.unlink()
                    changed = True
                except OSError:
                    pass
    except OSError:
        pass
    if changed:
        global _CACHE_SIZE_ESTIMATE
        with _CACHE_SIZE_LOCK:
            _CACHE_SIZE_ESTIMATE = None
    return removed, freed


def _cache_size_bytes() -> tuple[int, int] | None:
    """(total_media_bytes, media_entry_count), scanning once per process."""
    global _CACHE_SIZE_ESTIMATE
    with _CACHE_SIZE_LOCK:
        if _CACHE_SIZE_ESTIMATE is not None:
            return _CACHE_SIZE_ESTIMATE
    try:
        total = 0
        n = 0
        for e in _cache_media_entries():
            try:
                st = e.stat()
            except OSError:
                continue
            if st.st_size:
                total += st.st_size
                n += 1
        with _CACHE_SIZE_LOCK:
            _CACHE_SIZE_ESTIMATE = (total, n)
        return total, n
    except OSError:
        return None


def _cache_evict() -> None:
    """Drop oldest disposable entries until under the cap.

    Active hardlinked cache entries are protected; their work-file link is the
    authoritative proof that another pipeline may still need the bytes.
    """
    reap_unreferenced_media_cache()
    entries = _cache_media_entries()
    leased = _leased_media_keys()
    rows = []
    total = 0
    for media in entries:
        try:
            st = media.stat()
        except OSError:
            continue
        total += st.st_size
        rows.append((st.st_mtime, media, st.st_size, st.st_nlink,
                     media.name in leased))
    for _mtime, media, size, nlink, is_leased in sorted(rows, key=lambda x: x[0]):
        if total <= CLIP_CACHE_MAX_BYTES:
            break
        if is_leased or nlink > 1:
            continue
        try:
            media.unlink()
            try:
                media.with_suffix(".json").unlink()
            except OSError:
                pass
            total -= size
        except OSError:
            pass


def clip_cache_get(url: str, dest: str, cache_owner: str | None = None) -> dict | None:
    """Serve dest from cache, or None. Signed URLs are never cache keys."""
    if _url_is_signed(url):
        return None
    cp = clip_cache_path(url)
    try:
        if not cp.exists() or cp.stat().st_size == 0:
            return None
        meta = cp.with_suffix(".json")
        import json as _json
        try:
            data = _json.loads(meta.read_text()) if meta.exists() else {}
            want = data.get("sha256")
            size = int(data.get("size_bytes") or 0)
            sample = str(data.get("sample_sha256") or "")
        except (OSError, ValueError, TypeError):
            # A torn or corrupt sidecar is simply a cache miss.
            cp.unlink(missing_ok=True)
            meta.unlink(missing_ok=True)
            return None
        actual_size = cp.stat().st_size
        # Normal hit: metadata + two 64 KiB samples, never a full video read.
        # A full checksum is only paid when this cheap fingerprint disagrees.
        if size <= 0 or actual_size != size or not want or not sample:
            cp.unlink(missing_ok=True)
            meta.unlink(missing_ok=True)
            return None
        try:
            if _sample_fingerprint(str(cp)) != sample:
                cp.unlink(missing_ok=True)
                meta.unlink(missing_ok=True)
                return None
        except OSError:
            return None
        import shutil as _sh
        dest_p = Path(dest)
        dest_p.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(cp, dest_p)                # same filesystem: instant
        except (OSError, AttributeError, NotImplementedError):
            # AttributeError matters: Android/Termux Python does not expose
            # os.link at all, so the hardlink path raises before any OSError
            # could. Caught too narrowly this silently broke every cache hit
            # on the phone while passing on Linux.
            _sh.copy2(cp, dest_p)
        cp.touch()                             # LRU: mark just used
        _lease_cache_entry(url, cache_owner)
        return {"path": str(dest_p), "size_bytes": dest_p.stat().st_size,
                "seconds": 0.0, "cached": True, "cache_url": url}
    except OSError:
        return None


def clip_cache_put(url: str, src: str, sha256_hash: str | None = None,
                    cache_owner: str | None = None) -> None:
    """Add `src` to the cache without moving it or re-reading the full file.

    Two invariants matter:

    1. `src` is the clip at its FINAL destination. `download()` already
       returned that path to the caller and the renderer reads it. Any
       implementation that renames or removes `src` (e.g. moving it into the
       cache to avoid a copy) breaks the pipeline and renders black frames.
       The cache must HARDLINK, and only ever copy as a last resort.

    2. The sha256 must not be recomputed by reading the file back. Reading
       27.9 MB off phone flash costs ~1 s per clip; `download()` now hashes
       the bytes as they stream in and passes the digest here.

    On Termux builds where `os.link` does not exist at all it raises
    AttributeError, not OSError. That distinction already broke every cache
    hit on this device once, so both are caught.
    """
    if _url_is_signed(url):
        # Do not persist time-limited credentials in cache keys, leases, or JSON.
        return
    try:
        import json as _json
        import shutil as _sh
        paths.clip_cache_dir().mkdir(parents=True, exist_ok=True)
        cp = clip_cache_path(url)
        meta_path = cp.with_suffix(".json")
        src_path = Path(src)
        if not src_path.is_file() or src_path.stat().st_size <= 0:
            return
        size_bytes = src_path.stat().st_size
        if sha256_hash is None:
            sha256_hash = checksum_sha256(str(src_path))
        sample_sha256 = _sample_fingerprint(str(src_path))
        _cache_had_entry = cp.exists() and cp.stat().st_size > 0
        _same_entry = False
        if _cache_had_entry:
            try:
                _same_entry = (
                    cp.stat().st_size == size_bytes
                    and _sample_fingerprint(str(cp)) == sample_sha256
                    and checksum_sha256(str(cp)) == sha256_hash
                )
            except OSError:
                _same_entry = False
        replaced_entry = False
        if not _same_entry:
            # Replace stale bytes behind a stable URL instead of publishing
            # metadata for new bytes while retaining an old cached object.
            temp_cp = cp.with_name(cp.name + f".{os.getpid()}.{threading.get_ident()}.replace")
            temp_cp.unlink(missing_ok=True)
            try:
                os.link(src_path, temp_cp)
            except (OSError, AttributeError, NotImplementedError):
                _sh.copy2(src_path, temp_cp)
            os.replace(temp_cp, cp)
            replaced_entry = _cache_had_entry
        actual_size = cp.stat().st_size
        actual_sample = _sample_fingerprint(str(cp))
        if actual_size != size_bytes or actual_sample != sample_sha256:
            return
        meta_tmp = meta_path.with_name(meta_path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
        meta_tmp.write_text(
            _json.dumps({"schema": 2, "sha256": sha256_hash,
                         "sample_sha256": actual_sample, "size_bytes": actual_size,
                         "url_sha256": _cache_key(url)}), encoding="utf-8")
        os.replace(meta_tmp, meta_path)
        cp.touch()
        _lease_cache_entry(url, cache_owner)
        # Maintain an in-process size estimate; only the first put scans the
        # directory. When eviction runs, reset the estimate because multiple
        # old entries may have been removed at once. A fresh directory scan
        # already includes the just-written entry, so never add it twice.
        global _CACHE_SIZE_ESTIMATE
        with _CACHE_SIZE_LOCK:
            current = _CACHE_SIZE_ESTIMATE
        if current is None:
            current = _cache_size_bytes()
            scanned = current is not None
        else:
            scanned = False
        if current is not None:
            with _CACHE_SIZE_LOCK:
                if scanned or replaced_entry:
                    _CACHE_SIZE_ESTIMATE = None if replaced_entry else current
                else:
                    _CACHE_SIZE_ESTIMATE = (
                        current[0] + (size_bytes if not _cache_had_entry else 0),
                        current[1] + (0 if _cache_had_entry else 1))
        size = _cache_size_bytes()
        if size is not None and size[0] > CACHE_EVICT_SOFT_BYTES:
            _cache_evict()
            reap_unreferenced_media_cache()
            with _CACHE_SIZE_LOCK:
                _CACHE_SIZE_ESTIMATE = None
    except OSError:
        pass


# ------------------------------------------------------------- multi-range fetch
#
# A single TCP stream under-utilises a mobile radio. Carriers routinely cap
# PER-CONNECTION throughput well below link capacity, so a 27.9 MB clip pulled
# on one connection takes ~5.6 s at 5 MB/s while the same link would carry
# ~15 MB/s across four. Splitting the file into byte ranges over K connections
# is the standard download-manager fix and needs no new protocol support:
# download() already speaks Range/206 for resume.
#
# Two things make this safe:
#   - A server that answers 200 instead of 206 gets the old single-stream path
#     (detected by the probe below, before any chunk is issued).
#   - A `.part` file with holes cannot be resumed by st_size alone, so the
#     completion state lives in a sidecar `.part.meta` JSON, not the file size.
#
# Politeness: select.py caps concurrent CLIPS per host at 3, so 4 sub-
# connections each could put 12 sockets on one site. _HOST_CONN_SEMS caps
# total sockets per host regardless of how many clips are in flight.
PARALLEL_RANGE_CONNECTIONS = 4
PARALLEL_RANGE_MIN_BYTES = 2 * 1024 * 1024   # splitting below this loses to RTT
# Public compatibility alias used by download regression tests and diagnostics.
PARALLEL_RANGE_CHUNK_BYTES = PARALLEL_RANGE_MIN_BYTES
HOST_CONNECTION_CAP = 8
_RANGE_CHUNK = 1 << 16

_HOST_CONN_SEMS: dict[str, threading.Semaphore] = {}
_HOST_CONN_LOCK = threading.Lock()


def _host_conn_sem(url: str) -> threading.Semaphore:
    host = urllib.parse.urlsplit(url).netloc.lower() or url
    with _HOST_CONN_LOCK:
        sem = _HOST_CONN_SEMS.get(host)
        if sem is None:
            sem = threading.Semaphore(HOST_CONNECTION_CAP)
            _HOST_CONN_SEMS[host] = sem
        return sem


def _source_validator(headers) -> dict:
    """Return a validator suitable for If-Range; weak ETags are not accepted."""
    headers = headers or {}
    etag = str(headers.get("ETag") or "").strip()
    if etag and not etag.lower().startswith("w/"):
        return {"validator_key": "etag", "validator_value": etag}
    modified = str(headers.get("Last-Modified") or "").strip()
    if modified:
        return {"validator_key": "last_modified", "validator_value": modified}
    return {"validator_key": "", "validator_value": ""}


def _write_resume_identity(path: Path, url: str, identity: dict, total: int | None) -> None:
    """Atomically record the entity validator for a serial partial."""
    key = str((identity or {}).get("validator_key") or "")
    value = str((identity or {}).get("validator_value") or "")
    if not key or not value or not total or int(total) <= 0:
        path.unlink(missing_ok=True)
        return
    record = {
        "url_sha256": hashlib.sha256(url.encode("utf-8")).hexdigest(),
        "validator_key": key, "validator_value": value, "total": int(total),
    }
    tmp = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(record), encoding="utf-8")
    os.replace(tmp, path)


def _read_resume_identity(path: Path, url: str) -> dict | None:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record.get("url_sha256") != hashlib.sha256(url.encode("utf-8")).hexdigest()
                or not record.get("validator_key") or not record.get("validator_value")
                or int(record.get("total") or 0) <= 0):
            return None
        return record
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _probe_range_support(s, url, headers, timeout):
    """Return (supports_ranges, total_bytes, entity_validator) using a 1-byte range GET.

    A GET with `Range: bytes=0-0` is more reliable than HEAD: plenty of media
    servers answer HEAD with 405 or omit Content-Length entirely.
    """
    try:
        h = dict(headers or {})
        h["Range"] = "bytes=0-0"
        with s.get(url, headers=h, timeout=min(timeout, 30), stream=True) as r:
            r.raise_for_status()
            identity = _source_validator(r.headers)
            if r.status_code != 206:
                cl = r.headers.get("Content-Length")
                return False, (int(cl) if cl and cl.isdigit() else None), identity
            cr = r.headers.get("Content-Range", "")
            m = re.search(r"/(\d+)\s*$", cr)
            total = int(m.group(1)) if m else None
            return total is not None, total, identity
    except Exception as exc:
        logger.debug("range probe failed for %s: %s", _safe_url_display(url), str(exc).replace(url, _safe_url_display(url))[:120])
        return False, None, {"validator_key": "", "validator_value": ""}


def _download_parallel(s, url, tmp, total, headers, timeout, max_bytes,
                       hash_obj, connections: int | None = None,
                       source_identity: dict | None = None) -> None:
    """Fetch `url` into `tmp` over K range connections. Raises on failure.

    `hash_obj` is updated with the bytes in FILE ORDER by hashing each
    completed chunk as it lands and flushing out-of-order chunks from a
    small buffer, so the caller still gets a true sha256 of the file without
    a second read pass.
    """
    import concurrent.futures as _cf
    import json as _json

    if total > max_bytes:
        raise RuntimeError(f"download exceeds cap of {max_bytes} bytes")

    meta_p = tmp.with_suffix(tmp.suffix + ".meta")
    url_id = hashlib.sha256(url.encode("utf-8")).hexdigest()
    if connections is None:
        from ..resources import adaptive_range_connections
        connections = adaptive_range_connections(PARALLEL_RANGE_CONNECTIONS)
    k = max(1, int(connections))
    if k <= 1:
        raise RuntimeError("parallel range mode disabled by memory policy")
    bounds = []
    step = (total + k - 1) // k
    for i in range(k):
        start = i * step
        if start >= total:
            break
        bounds.append((start, min(start + step, total) - 1))

    done = [False] * len(bounds)
    meta = None
    source_identity = source_identity or {}
    validator_key = str(source_identity.get("validator_key") or "")
    validator_value = str(source_identity.get("validator_value") or "")
    if meta_p.exists():
        try:
            meta = _json.loads(meta_p.read_text())
            if (validator_key and validator_value
                    and meta.get("url_sha256") == url_id and meta.get("total") == total
                    and meta.get("validator_key") == validator_key
                    and meta.get("validator_value") == validator_value
                    and len(meta.get("chunks") or []) == len(bounds)):
                done = [bool(c[2]) for c in meta["chunks"]]
            else:
                meta = None
        except Exception:
            meta = None
    if meta is None:
        # fresh or incompatible sidecar: start clean
        try:
            tmp.unlink()
        except OSError:
            pass
        done = [False] * len(bounds)

    with open(tmp, "r+b" if tmp.exists() else "w+b") as fh:
        fh.truncate(total)

        pending: dict[int, bytes] = {}   # chunk index -> payload
        next_to_hash = 0
        hash_lock = threading.Lock()
        sidecar_lock = threading.Lock()

        def _flush_in_order(idx: int, payload: bytes) -> None:
            nonlocal next_to_hash
            with hash_lock:
                pending[idx] = payload
                while next_to_hash in pending:
                    hash_obj.update(pending.pop(next_to_hash))
                    next_to_hash += 1

        def _fetch(idx: int) -> int:
            start, end = bounds[idx]
            h = dict(headers or {})
            h["Range"] = f"bytes={start}-{end}"
            if validator_key and validator_value:
                h["If-Range"] = validator_value
            sem = _host_conn_sem(url)
            with sem:
                with s.get(url, headers=h, timeout=timeout, stream=True) as r:
                    if r.status_code != 206:
                        raise RuntimeError(
                            f"server ignored Range for chunk {idx} "
                            f"(HTTP {r.status_code})")
                    cr_match = re.match(
                        r"bytes\s+(\d+)-(\d+)/(\d+)",
                        str(r.headers.get("Content-Range") or ""), re.I)
                    if (cr_match is None or int(cr_match.group(1)) != start
                            or int(cr_match.group(2)) != end
                            or int(cr_match.group(3)) != total):
                        raise RuntimeError(f"server returned inconsistent Content-Range for chunk {idx}")
                    received_identity = _source_validator(r.headers)
                    if (received_identity.get("validator_key") == validator_key
                            and received_identity.get("validator_value")
                            and received_identity.get("validator_value") != validator_value):
                        raise RuntimeError(f"source validator changed during parallel chunk {idx}")
                    buf = bytearray()
                    for chunk in r.iter_content(chunk_size=_RANGE_CHUNK):
                        if chunk:
                            buf.extend(chunk)
                    if len(buf) != end - start + 1:
                        raise RuntimeError(
                            f"chunk {idx} truncated: {len(buf)} of "
                            f"{end - start + 1} bytes")
            with open(tmp, "r+b") as out:
                out.seek(start)
                out.write(bytes(buf))
            _flush_in_order(idx, bytes(buf))
            # Mark the chunk durable from the worker itself. Waiting until the
            # main thread consumes its Future loses completed chunks whenever
            # another Future raises first.
            with sidecar_lock:
                next_done = list(done)
                next_done[idx] = True
                meta_tmp = meta_p.with_name(meta_p.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
                meta_tmp.write_text(_json.dumps({
                    "url_sha256": url_id, "total": total,
                    "validator_key": validator_key, "validator_value": validator_value,
                    "chunks": [[b[0], b[1], next_done[i]]
                               for i, b in enumerate(bounds)]}), encoding="utf-8")
                os.replace(meta_tmp, meta_p)
                done[idx] = True
            return idx

        todo = [i for i, d in enumerate(done) if not d]
        try:
            with _cf.ThreadPoolExecutor(
                    max_workers=min(k, max(1, len(todo)))) as ex:
                futs = {ex.submit(_fetch, i): i for i in todo}
                for fut in _cf.as_completed(futs):
                    fut.result()      # propagates worker exceptions
        except Exception:
            # If nothing completed there is no sidecar, and a .part left at
            # full size with no sidecar is a trap: the serial path would read
            # st_size == total and ask for `Range: bytes=<total>-`, which a
            # well-behaved server answers with 416. Discard the husk so the
            # next attempt starts clean.
            if not any(done):
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise

    try:
        meta_p.unlink()
    except OSError:
        pass


def _download_impl(url: str, dest: str, max_bytes: int = 400 * 1024 * 1024,
                   timeout: int = 300, session: requests.Session | None = None,
                   verify_media: bool = False, expect: dict | None = None,
                   headers: dict | None = None,
                   use_cache: bool = True, parallel: bool = True,
                   cache_owner: str | None = None,
                   parallel_fallback: bool = False) -> dict:
    """Download `url` into `dest`. Returns file info. Raises on failure.

    RESUMABLE: an interrupted run leaves `<dest>.part`; the next attempt
    sends `Range: bytes=<have>-` and appends (HTTP 206).  Servers that
    ignore Range (HTTP 200) restart from zero automatically.  Mobile
    connections drop all the time — this halves re-downloaded bytes.

    MULTI-RANGE: for files above PARALLEL_RANGE_MIN_BYTES on a server that
    honours Range, the body is pulled over PARALLEL_RANGE_CONNECTIONS
    connections at once.  Resume state for that path lives in a
    `.part.meta` sidecar because a file with holes has no meaningful size.

    The sha256 is computed while the bytes stream in, so caching the clip
    never re-reads it from flash.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if _url_is_signed(url):
        use_cache = False
    if use_cache:
        hit = clip_cache_get(url, str(dest), cache_owner=cache_owner)
        if hit is not None:
            if verify_media:
                ffmpeg.validate_media(str(dest), expect)
            return hit
    tmp = dest.with_suffix(dest.suffix + ".part")
    resume_meta_path = tmp.with_suffix(tmp.suffix + ".resume.json")
    s = session or http_session(timeout=min(timeout, 60))
    started = time.time()
    try:
        h = hashlib.sha256()
        used_parallel = False
        # Resumed data must be included in the final digest.
        needs_full_hash = False
        total = None
        probe_identity = {"validator_key": "", "validator_value": ""}
        if parallel:
            supports, total, probe_identity = _probe_range_support(
                s, url, headers, timeout)
            if supports and total and total >= PARALLEL_RANGE_MIN_BYTES:
                sidecar = tmp.with_suffix(tmp.suffix + ".meta")
                resumed_parallel = tmp.exists() and sidecar.exists()
                from ..resources import adaptive_range_connections
                range_connections = adaptive_range_connections(
                    PARALLEL_RANGE_CONNECTIONS)
                if (range_connections > 1
                        and probe_identity.get("validator_key")
                        and probe_identity.get("validator_value")
                        and not (tmp.exists() and resume_meta_path.exists())):
                    try:
                        _download_parallel(s, url, tmp, total, headers, timeout,
                                           max_bytes, h, range_connections,
                                           source_identity=probe_identity)
                        used_parallel = True
                        needs_full_hash = resumed_parallel
                        resume_meta_path.unlink(missing_ok=True)
                    except Exception as parallel_exc:
                        if not parallel_fallback:
                            raise
                        logger.warning(
                            "parallel range failed for %s; retrying serially: %s",
                            _safe_url_display(url), str(parallel_exc)[:180])
                        # A sparse ranged partial cannot safely be resumed by byte count.
                        try:
                            tmp.unlink(missing_ok=True)
                            tmp.with_suffix(tmp.suffix + ".meta").unlink(missing_ok=True)
                        except OSError:
                            pass
                        h = hashlib.sha256()
                        used_parallel = False
                        needs_full_hash = False
        if not used_parallel:
            # A sparse multi-range partial is not serial-resumable. Keep only
            # validator-backed serial partials; untrusted/mismatched parts are
            # discarded rather than concatenated with changed CDN bytes.
            parallel_sidecar = tmp.with_suffix(tmp.suffix + ".meta")
            if parallel_sidecar.exists():
                tmp.unlink(missing_ok=True)
                parallel_sidecar.unlink(missing_ok=True)
                resume_meta_path.unlink(missing_ok=True)
            resume_identity = _read_resume_identity(resume_meta_path, url) if tmp.exists() else None
            if tmp.exists():
                partial_size = tmp.stat().st_size
                identity_matches_probe = True
                if probe_identity.get("validator_value"):
                    identity_matches_probe = (
                        resume_identity is not None
                        and resume_identity.get("validator_key") == probe_identity.get("validator_key")
                        and resume_identity.get("validator_value") == probe_identity.get("validator_value")
                    )
                total_matches_probe = True
                if resume_identity is not None and total:
                    total_matches_probe = int(resume_identity.get("total") or 0) == int(total)
                if (resume_identity is None or partial_size <= 0
                        or partial_size >= int(resume_identity.get("total") or 0)
                        or not identity_matches_probe or not total_matches_probe):
                    tmp.unlink(missing_ok=True)
                    resume_meta_path.unlink(missing_ok=True)
                    resume_identity = None
        if not used_parallel:
            # Serial path: also used when the probe says the server ignores
            # Range, when the file is too small to benefit, and as the
            # recovery path if the parallel fetch raised.
            resume_at = tmp.stat().st_size if tmp.exists() else 0
            req_headers = dict(headers or {})
            if resume_at > 0:
                req_headers["Range"] = f"bytes={resume_at}-"
                req_headers["If-Range"] = str(resume_identity["validator_value"])
            else:
                h = hashlib.sha256()     # discard partial hash state
            with s.get(url, stream=True, timeout=timeout,
                       headers=req_headers or None) as resp:
                if resp.status_code == 416 and resume_at > 0:
                    # A .part at or beyond the object size cannot be resumed.
                    # Drop its identity too, then restart with a fresh response.
                    resp.close()
                    tmp.unlink(missing_ok=True)
                    resume_meta_path.unlink(missing_ok=True)
                    tmp.with_suffix(tmp.suffix + ".meta").unlink(missing_ok=True)
                    h = hashlib.sha256()
                    with s.get(url, stream=True, timeout=timeout,
                               headers=headers or None) as r2:
                        r2.raise_for_status()
                        total_header = r2.headers.get("Content-Length", "")
                        restart_total = int(total_header) if total_header.isdigit() else None
                        _write_resume_identity(resume_meta_path, url, _source_validator(r2.headers), restart_total)
                        n = 0
                        with open(tmp, "wb") as fh:
                            for chunk in r2.iter_content(chunk_size=1 << 16):
                                if not chunk:
                                    continue
                                n += len(chunk)
                                if n > max_bytes:
                                    raise RuntimeError(
                                        f"download exceeds cap of "
                                        f"{max_bytes} bytes")
                                fh.write(chunk)
                                h.update(chunk)
                        if restart_total is not None and n != restart_total:
                            tmp.unlink(missing_ok=True)
                            resume_meta_path.unlink(missing_ok=True)
                            raise RuntimeError(f"restarted download size mismatch: got {n} of {restart_total} bytes")
                    resume_meta_path.unlink(missing_ok=True)
                    os.replace(tmp, dest)
                    size = dest.stat().st_size
                    if size == 0:
                        raise RuntimeError("downloaded file is empty")
                    if verify_media:
                        ffmpeg.validate_media(str(dest), expect)
                    logger.info("downloaded %s -> %s (%.1f MB in %.1fs "
                                "[restarted after 416])", _safe_url_display(url), dest,
                                size / 1e6, time.time() - started)
                    if use_cache and size > 0:
                        digest = checksum_sha256(str(dest)) if needs_full_hash else h.hexdigest()
                        clip_cache_put(url, str(dest), sha256_hash=digest,
                                        cache_owner=cache_owner)
                    return {"path": str(dest), "size_bytes": size,
                            "cached": False, "parallel": False, "cache_url": url,
                            "seconds": round(time.time() - started, 2)}
                resp.raise_for_status()
                hdrs = getattr(resp, "headers", None) or {}
                content_range = str(hdrs.get("Content-Range") or "")
                range_match = re.match(r"bytes\s+(\d+)-(\d+)/(\d+)", content_range, re.I)
                if resp.status_code == 206:
                    if resume_at <= 0 or range_match is None or int(range_match.group(1)) != resume_at:
                        tmp.unlink(missing_ok=True)
                        resume_meta_path.unlink(missing_ok=True)
                        raise RuntimeError("server returned an inconsistent Content-Range for resumed download")
                    expected = int(range_match.group(3))
                    response_identity = _source_validator(hdrs)
                    if (resume_identity
                            and response_identity.get("validator_key") == resume_identity.get("validator_key")
                            and response_identity.get("validator_value")
                            and response_identity.get("validator_value") != resume_identity.get("validator_value")):
                        tmp.unlink(missing_ok=True)
                        resume_meta_path.unlink(missing_ok=True)
                        raise RuntimeError("source validator changed during resumed download")
                    if resume_identity and int(resume_identity.get("total") or 0) != expected:
                        tmp.unlink(missing_ok=True)
                        resume_meta_path.unlink(missing_ok=True)
                        raise RuntimeError("source length changed during resumed download")
                    identity_to_save = (
                        response_identity if response_identity.get("validator_value")
                        else resume_identity or {}
                    )
                    mode = "ab"
                    total_bytes = resume_at
                    # The existing prefix isn't in this attempt's hash object.
                    needs_full_hash = True
                else:
                    # HTTP 200 means full response: Range was ignored or If-Range
                    # detected a changed object, so overwrite the stale prefix.
                    mode = "wb"
                    total_bytes = 0
                    h = hashlib.sha256()
                    expected_header = str(hdrs.get("Content-Length") or "")
                    expected = int(expected_header) if expected_header.isdigit() else None
                    identity_to_save = _source_validator(hdrs)
                _write_resume_identity(resume_meta_path, url, identity_to_save, expected)
                with open(tmp, mode) as fh:
                    for chunk in resp.iter_content(chunk_size=1 << 16):
                        if not chunk:
                            continue
                        total_bytes += len(chunk)
                        if total_bytes > max_bytes:
                            raise RuntimeError(
                                f"download exceeds cap of {max_bytes} bytes")
                        fh.write(chunk)
                        h.update(chunk)
                if expected is not None and total_bytes != expected:
                    # Discard the partial so the NEXT attempt starts from zero
                    # instead of repeating the same mismatch forever.
                    try:
                        tmp.unlink()
                        resume_meta_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise RuntimeError(
                        f"resumed download size mismatch: got {total_bytes} "
                        f"of {expected} bytes; discarded partial file")
        os.replace(tmp, dest)
        resume_meta_path.unlink(missing_ok=True)
        size = dest.stat().st_size
        if size == 0:
            raise RuntimeError("downloaded file is empty")
        if verify_media:
            ffmpeg.validate_media(str(dest), expect)
        logger.info("downloaded %s -> %s (%.1f MB in %.1fs%s)",
                    _safe_url_display(url), dest, size / 1e6, time.time() - started,
                    " [parallel]" if used_parallel else "")
        if use_cache and size > 0:
            digest = checksum_sha256(str(dest)) if needs_full_hash else h.hexdigest()
            clip_cache_put(url, str(dest), sha256_hash=digest,
                            cache_owner=cache_owner)
        return {"path": str(dest), "size_bytes": size, "cached": False,
                "seconds": round(time.time() - started, 2), "cache_url": url,
                "parallel": used_parallel}
    except Exception:
        # keep the partial file — the NEXT attempt resumes from it
        raise


_URL_LOCK_GUARD = threading.Lock()
_URL_LOCKS: dict[str, threading.Lock] = {}


def _url_download_lock(url: str) -> threading.Lock:
    """Single-flight identical URL transfers so repeated slots share cache fills."""
    key = hashlib.sha256(url.encode("utf-8")).hexdigest()
    with _URL_LOCK_GUARD:
        lock = _URL_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _URL_LOCKS[key] = lock
        if len(_URL_LOCKS) > 512:
            for old_key, old_lock in list(_URL_LOCKS.items()):
                if old_key != key and not old_lock.locked():
                    _URL_LOCKS.pop(old_key, None)
                if len(_URL_LOCKS) <= 384:
                    break
        return lock


def download(url: str, dest: str, max_bytes: int = 400 * 1024 * 1024,
             timeout: int = 300, session: requests.Session | None = None,
             verify_media: bool = False, expect: dict | None = None,
             headers: dict | None = None,
             use_cache: bool = True, parallel: bool = True,
             cache_owner: str | None = None,
             parallel_fallback: bool = False) -> dict:
    """Download safely; identical URLs share one cache fill."""
    with _url_download_lock(url):
        return _download_impl(
            url, dest, max_bytes=max_bytes, timeout=timeout, session=session,
            verify_media=verify_media, expect=expect, headers=headers,
            use_cache=use_cache, parallel=parallel, cache_owner=cache_owner,
            parallel_fallback=parallel_fallback,
        )


def checksum_sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            data = fh.read(chunk)
            if not data:
                break
            h.update(data)
    return h.hexdigest()
