"""Multi-range download, zero-copy cache put, and gated eviction.

These tests run a real HTTP server on 127.0.0.1 so the range logic is
exercised against actual 206 responses rather than mocks.
"""
from __future__ import annotations

import hashlib
import http.server
import json
import threading

import pytest

from app.media import download as D


class _RangeHandler(http.server.BaseHTTPRequestHandler):
    """Serves PAYLOAD with correct 206 handling; can be told to ignore Range."""

    payload = b""
    ignore_range = False
    fail_after = None          # raise mid-body after this many bytes
    requests_seen: list = []

    def log_message(self, *a):
        pass

    def _send(self, code, body, extra=None):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.send_header("ETag", '"' + hashlib.sha256(type(self).payload).hexdigest() + '"')
        self.send_header("Last-Modified", "Wed, 21 Oct 2015 07:28:00 GMT")
        self.end_headers()
        try:
            if self.fail_after is not None and len(body) > self.fail_after:
                self.wfile.write(body[:self.fail_after])
                self.wfile.flush()
                raise ConnectionError("simulated drop")
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionError):
            pass

    def do_GET(self):
        rng = self.headers.get("Range")
        type(self).requests_seen.append(rng or "full")
        if rng and not type(self).ignore_range:
            spec = rng.replace("bytes=", "")
            start_s, _, end_s = spec.partition("-")
            start = int(start_s)
            if start >= len(type(self).payload):
                self.send_response(416)
                self.send_header("Content-Range",
                                 f"bytes */{len(type(self).payload)}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            end = int(end_s) if end_s else len(type(self).payload) - 1
            end = min(end, len(type(self).payload) - 1)
            body = type(self).payload[start:end + 1]
            self._send(206, body, {
                "Content-Range":
                    f"bytes {start}-{end}/{len(type(self).payload)}",
                "Accept-Ranges": "bytes"})
        else:
            self._send(200, type(self).payload, {"Accept-Ranges": "bytes"})


@pytest.fixture
def range_server():
    """Yield (base_url, handler_class) with the handler reset."""
    _RangeHandler.payload = b""
    _RangeHandler.ignore_range = False
    _RangeHandler.fail_after = None
    _RangeHandler.requests_seen = []
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{port}", _RangeHandler
    finally:
        srv.shutdown()
        srv.server_close()


def _mkpayload(n: int) -> bytes:
    """Deterministic non-trivial bytes so a mis-ordered write is caught."""
    return bytes((i * 7 + 13) % 251 for i in range(n))


# ------------------------------------------------------------- multi-range


class TestParallelRange:
    def test_bytes_and_hash_are_exact(self, range_server, home, tmp_path):
        base, H = range_server
        H.payload = _mkpayload(6 * 1024 * 1024)
        info = D.download(f"{base}/clip.mp4", str(tmp_path / "c.mp4"),
                          use_cache=False, parallel=True)
        assert info["parallel"] is True
        assert (tmp_path / "c.mp4").read_bytes() == H.payload, \
            "chunk offsets or ordering are wrong"
        assert info["size_bytes"] == len(H.payload)

    def test_uses_multiple_connections(self, range_server, home, tmp_path):
        base, H = range_server
        H.payload = _mkpayload(4 * 1024 * 1024)
        D.download(f"{base}/clip.mp4", str(tmp_path / "c.mp4"),
                   use_cache=False, parallel=True)
        ranged = [r for r in H.requests_seen if r and r != "full"]
        # 1 probe + min(configured connections, actual range chunks).
        # A 4 MiB payload with a 2 MiB range size can only yield two chunks;
        # demanding four connections would test an impossible transport shape.
        expected_chunks = min(
            D.PARALLEL_RANGE_CONNECTIONS,
            (len(H.payload) + D.PARALLEL_RANGE_CHUNK_BYTES - 1)
            // D.PARALLEL_RANGE_CHUNK_BYTES,
        )
        assert len(ranged) >= expected_chunks, H.requests_seen

    def test_small_file_stays_serial(self, range_server, home, tmp_path):
        base, H = range_server
        H.payload = _mkpayload(64 * 1024)
        info = D.download(f"{base}/clip.mp4", str(tmp_path / "c.mp4"),
                          use_cache=False, parallel=True)
        assert info["parallel"] is False
        assert (tmp_path / "c.mp4").read_bytes() == H.payload

    def test_server_ignoring_range_falls_back(self, range_server, home,
                                              tmp_path):
        base, H = range_server
        H.payload = _mkpayload(3 * 1024 * 1024)
        H.ignore_range = True
        info = D.download(f"{base}/clip.mp4", str(tmp_path / "c.mp4"),
                          use_cache=False, parallel=True)
        assert info["parallel"] is False
        assert (tmp_path / "c.mp4").read_bytes() == H.payload

    def test_resume_uses_sidecar_and_finishes(self, range_server, home,
                                              tmp_path):
        """A .part with holes must resume from the sidecar, not from st_size."""
        base, H = range_server
        H.payload = _mkpayload(4 * 1024 * 1024)
        # Chunks are total/4 = 1 MB each, so fail_after must be strictly less
        # than a chunk or the handler's len(body) > fail_after test never fires.
        H.fail_after = 512 * 1024           # first attempt drops mid-chunk
        dest = tmp_path / "c.mp4"
        with pytest.raises(Exception):
            D.download(f"{base}/clip.mp4", str(dest), use_cache=False,
                       parallel=True)
        # Nothing completed, so there is no sidecar AND the full-size husk
        # must be gone - otherwise the serial path would ask for
        # `Range: bytes=<total>-` and get a 416.
        assert not dest.with_suffix(".mp4.part").exists(), \
            "a failed parallel fetch left a full-size .part husk"
        H.fail_after = None                 # second attempt succeeds
        H.requests_seen = []
        D.download(f"{base}/clip.mp4", str(dest), use_cache=False,
                   parallel=True)
        assert dest.read_bytes() == H.payload

    def test_partial_progress_is_kept_in_sidecar(self, range_server, home,
                                                 tmp_path):
        """When SOME chunks land, the sidecar must record them."""
        base, H = range_server
        H.payload = _mkpayload(4 * 1024 * 1024)
        dest = tmp_path / "c.mp4"
        real = _RangeHandler._send

        def flaky(self_, code, body, extra=None):
            # fail only the last range so the others complete
            rng = self_.headers.get("Range") or ""
            if rng.endswith(f"-{len(H.payload) - 1}"):
                raise ConnectionError("drop last chunk")
            return real(self_, code, body, extra)

        _RangeHandler._send = flaky
        try:
            with pytest.raises(Exception):
                D.download(f"{base}/clip.mp4", str(dest), use_cache=False,
                           parallel=True)
        finally:
            _RangeHandler._send = real
        meta = dest.with_suffix(".mp4.part.meta")
        assert meta.exists(), "completed chunks were not recorded"
        chunks = json.loads(meta.read_text())["chunks"]
        assert sum(1 for c in chunks if c[2]) >= 1
        H.requests_seen = []
        D.download(f"{base}/clip.mp4", str(dest), use_cache=False,
                   parallel=True)
        assert dest.read_bytes() == H.payload
        assert not meta.exists()

    def test_416_on_bogus_part_recovers(self, range_server, home, tmp_path):
        """A .part at full size with no sidecar must not kill the download."""
        base, H = range_server
        H.payload = _mkpayload(64 * 1024)
        dest = tmp_path / "c.mp4"
        dest.with_suffix(".mp4.part").write_bytes(b"x" * len(H.payload))
        info = D.download(f"{base}/clip.mp4", str(dest), use_cache=False,
                          parallel=False)
        assert dest.read_bytes() == H.payload
        assert info["size_bytes"] == len(H.payload)

    def test_truncated_206_is_not_shipped(self, range_server, home, tmp_path):
        """A 206 that ends short of Content-Range must not be renamed into place.

        Without the size check the short .part becomes the "finished" clip and
        the renderer gets a truncated file.
        """
        base, H = range_server
        H.payload = _mkpayload(64 * 1024)
        dest = tmp_path / "c.mp4"
        url = f"{base}/clip.mp4"
        dest.with_suffix(".mp4.part").write_bytes(b"x" * 1024)
        dest.with_suffix(".mp4.part.resume.json").write_text(json.dumps({
            "url_sha256": hashlib.sha256(url.encode("utf-8")).hexdigest(),
            "validator_key": "etag",
            "validator_value": '"' + hashlib.sha256(H.payload).hexdigest() + '"',
            "total": len(H.payload),
        }))
        real = _RangeHandler._send

        def truncated(self_, code, body, extra=None):
            if code == 206:
                return real(self_, code, body[:len(body) // 2], extra)
            return real(self_, code, body, extra)

        _RangeHandler._send = truncated
        try:
            with pytest.raises(RuntimeError, match="size mismatch"):
                D.download(f"{base}/clip.mp4", str(dest), use_cache=False,
                           parallel=False)
        finally:
            _RangeHandler._send = real
        assert not dest.with_suffix(".mp4.part").exists(), \
            "the truncated partial must be discarded, not left to repeat"
        # and a clean retry now succeeds
        D.download(f"{base}/clip.mp4", str(dest), use_cache=False,
                   parallel=False)
        assert dest.read_bytes() == H.payload

# ------------------------------------------------------------- zero-copy put


class TestZeroCopyCachePut:
    def test_source_file_survives(self, home, tmp_path):
        """The bug this guards: never move or delete the renderer's input."""
        src = tmp_path / "dest.mp4"
        src.write_bytes(_mkpayload(200_000))
        before = src.read_bytes()
        D.clip_cache_put("http://x/y.mp4", str(src),
                         sha256_hash=hashlib.sha256(before).hexdigest())
        assert src.exists(), "clip_cache_put removed the renderer's file"
        assert src.read_bytes() == before

    def test_cache_entry_verifies_on_get(self, home, tmp_path):
        src = tmp_path / "d1.mp4"
        payload = _mkpayload(120_000)
        src.write_bytes(payload)
        D.clip_cache_put("http://x/z.mp4", str(src),
                         sha256_hash=hashlib.sha256(payload).hexdigest())
        out = tmp_path / "out.mp4"
        hit = D.clip_cache_get("http://x/z.mp4", str(out))
        assert hit and hit["cached"] is True
        assert out.read_bytes() == payload

    def test_corrupted_entry_is_rejected(self, home, tmp_path):
        src = tmp_path / "d2.mp4"
        src.write_bytes(_mkpayload(200_000))
        url = "http://x/w.mp4"
        D.clip_cache_put(url, str(src),
                         sha256_hash=hashlib.sha256(src.read_bytes()).hexdigest())
        cp = D.clip_cache_path(url)
        with open(cp, "r+b") as fh:
            fh.seek(0)
            fh.write(b"CORRUPTED")
        assert D.clip_cache_get(url, str(tmp_path / "o.mp4")) is None

    def test_cache_hit_does_not_full_hash(self, home, tmp_path, monkeypatch):
        src = tmp_path / "fingerprint.mp4"
        src.write_bytes(_mkpayload(2 * 1024 * 1024))
        url = "http://x/fingerprint.mp4"
        D.clip_cache_put(url, str(src),
                         sha256_hash=hashlib.sha256(src.read_bytes()).hexdigest())
        real = D.checksum_sha256
        calls = []
        monkeypatch.setattr(D, "checksum_sha256", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
        hit = D.clip_cache_get(url, str(tmp_path / "fingerprint-out.mp4"))
        assert hit and hit["cached"]
        assert calls == [], "normal cache hits must not hash the whole clip"

    def test_hash_is_not_reread_when_supplied(self, home, tmp_path,
                                              monkeypatch):
        calls = []
        real = D.checksum_sha256

        def spy(p, chunk=1 << 20):
            calls.append(p)
            return real(p, chunk)

        monkeypatch.setattr(D, "checksum_sha256", spy)
        src = tmp_path / "d3.mp4"
        src.write_bytes(_mkpayload(30_000))
        D.clip_cache_put("http://x/v.mp4", str(src),
                         sha256_hash="a" * 64)
        assert calls == [], "file was re-read despite a supplied hash"


# ------------------------------------------------------------- eviction gate


class TestEvictionGate:
    def test_evict_not_called_when_under_soft_limit(self, home, tmp_path,
                                                    monkeypatch):
        called = []
        monkeypatch.setattr(D, "_cache_evict", lambda: called.append(1))
        monkeypatch.setattr(D, "_cache_size_bytes", lambda: (1024, 1))
        src = tmp_path / "d4.mp4"
        src.write_bytes(_mkpayload(10_000))
        D.clip_cache_put("http://x/u.mp4", str(src), sha256_hash="b" * 64)
        assert called == []

    def test_evict_called_when_over_soft_limit(self, home, tmp_path,
                                               monkeypatch):
        called = []
        monkeypatch.setattr(D, "_cache_evict", lambda: called.append(1))
        monkeypatch.setattr(D, "_cache_size_bytes",
                            lambda: (D.CLIP_CACHE_MAX_BYTES + 1, 500))
        src = tmp_path / "d5.mp4"
        src.write_bytes(_mkpayload(10_000))
        D.clip_cache_put("http://x/t.mp4", str(src), sha256_hash="c" * 64)
        assert called == [1]

    def test_soft_limit_is_below_hard_cap(self):
        assert 0 < D.CACHE_EVICT_SOFT_BYTES < D.CLIP_CACHE_MAX_BYTES


class TestResumeHashIntegrity:
    def test_serial_resume_caches_full_object_hash(self, range_server, home, tmp_path):
        base, H = range_server
        H.payload = _mkpayload(128 * 1024)
        url = f"{base}/clip.mp4"
        dest = tmp_path / "resume.mp4"
        partial = dest.with_suffix(".mp4.part")
        partial.write_bytes(H.payload[:20_000])
        D.download(url, str(dest), use_cache=True, parallel=False)
        meta = D.clip_cache_path(url).with_suffix(".json")
        recorded = json.loads(meta.read_text())["sha256"]
        assert recorded == hashlib.sha256(H.payload).hexdigest()

    def test_parallel_resume_caches_full_object_hash(self, range_server, home, tmp_path):
        base, H = range_server
        H.payload = _mkpayload(4 * 1024 * 1024)
        url = f"{base}/clip.mp4"
        dest = tmp_path / "resume_parallel.mp4"
        partial = dest.with_suffix(".mp4.part")
        total = len(H.payload)
        step = (total + D.PARALLEL_RANGE_CONNECTIONS - 1) // D.PARALLEL_RANGE_CONNECTIONS
        partial.write_bytes(H.payload[:step] + b"\0" * (total - step))
        chunks = []
        for i in range(D.PARALLEL_RANGE_CONNECTIONS):
            start = i * step
            if start >= total: break
            end = min(start + step, total) - 1
            chunks.append([start, end, i == 0])
        partial.with_suffix(partial.suffix + ".meta").write_text(json.dumps({
            "url_sha256": hashlib.sha256(url.encode("utf-8")).hexdigest(),
            "validator_key": "etag",
            "validator_value": '"' + hashlib.sha256(H.payload).hexdigest() + '"',
            "total": total, "chunks": chunks,
        }))
        D.download(url, str(dest), use_cache=True, parallel=True)
        meta = D.clip_cache_path(url).with_suffix(".json")
        assert json.loads(meta.read_text())["sha256"] == hashlib.sha256(H.payload).hexdigest()

    def test_corrupt_cache_sidecar_is_a_miss(self, home, tmp_path):
        src = tmp_path / "source.bin"
        src.write_bytes(_mkpayload(80_000))
        url = "http://x/corrupt.mp4"
        D.clip_cache_put(url, str(src), sha256_hash=hashlib.sha256(src.read_bytes()).hexdigest())
        D.clip_cache_path(url).with_suffix(".json").write_text("{not-json")
        assert D.clip_cache_get(url, str(tmp_path / "miss.mp4")) is None


class TestAdaptiveRangePolicy:
    def test_low_memory_disables_range_fanout(self, monkeypatch):
        from app import resources
        monkeypatch.setattr(resources, "mem_available_mb", lambda: 900)
        assert resources.adaptive_range_connections(4) == 1

    def test_medium_memory_uses_two_ranges(self, monkeypatch):
        from app import resources
        monkeypatch.setattr(resources, "mem_available_mb", lambda: 1500)
        assert resources.adaptive_range_connections(4) == 2

    def test_healthy_memory_uses_full_range_fanout(self, monkeypatch):
        from app import resources
        monkeypatch.setattr(resources, "mem_available_mb", lambda: 3000)
        assert resources.adaptive_range_connections(4) == 4


class TestDownloadSafetyUpgrade:
    def test_parallel_failure_can_cleanly_fall_back_to_serial(self, range_server, home, tmp_path, monkeypatch):
        base, H = range_server
        H.payload = _mkpayload(4 * 1024 * 1024)

        def fail_parallel(*args, **kwargs):
            raise RuntimeError("simulated parallel range worker failure")

        monkeypatch.setattr(D, "_download_parallel", fail_parallel)
        dest = tmp_path / "fallback.mp4"
        info = D.download(
            f"{base}/fallback.mp4", str(dest), use_cache=False,
            parallel=True, parallel_fallback=True,
        )
        assert info["parallel"] is False
        assert dest.read_bytes() == H.payload
        assert not dest.with_suffix(".mp4.part.meta").exists()

    def test_signed_urls_never_enter_persistent_cache(self, home, tmp_path):
        url = "https://cdn.example.test/clip.mp4?token=SECRET_TEST_VALUE&expires=99999"
        src = tmp_path / "signed-source.mp4"
        src.write_bytes(_mkpayload(120_000))
        cache = D.clip_cache_path(url)
        cache.unlink(missing_ok=True)
        cache.with_suffix(".json").unlink(missing_ok=True)
        D.clip_cache_put(url, str(src), sha256_hash=hashlib.sha256(src.read_bytes()).hexdigest())
        assert D.clip_cache_get(url, str(tmp_path / "signed-hit.mp4")) is None
        assert not cache.exists()
        assert not cache.with_suffix(".json").exists()

    def test_changed_bytes_at_stable_url_replace_cached_object(self, home, tmp_path):
        url = "https://cdn.example.test/stable-asset.mp4"
        first = _mkpayload(160_000)
        second = bytes((b + 17) % 251 for b in first)
        src1, src2 = tmp_path / "first.mp4", tmp_path / "second.mp4"
        src1.write_bytes(first)
        src2.write_bytes(second)
        D.clip_cache_put(url, str(src1), sha256_hash=hashlib.sha256(first).hexdigest())
        D.clip_cache_put(url, str(src2), sha256_hash=hashlib.sha256(second).hexdigest())
        dest = tmp_path / "stable-hit.mp4"
        hit = D.clip_cache_get(url, str(dest))
        assert hit and hit["cached"] is True
        assert dest.read_bytes() == second

    def test_serial_partial_resumes_only_with_matching_validator(self, range_server, home, tmp_path):
        base, H = range_server
        H.payload = _mkpayload(2 * 1024 * 1024)
        H.fail_after = 256 * 1024
        dest = tmp_path / "serial-resume.mp4"
        url = f"{base}/serial-resume.mp4"
        with pytest.raises(Exception):
            D.download(url, str(dest), use_cache=False, parallel=False)
        partial = dest.with_suffix(".mp4.part")
        identity_path = partial.with_suffix(partial.suffix + ".resume.json")
        assert partial.exists() and 0 < partial.stat().st_size < len(H.payload)
        identity = json.loads(identity_path.read_text())
        resume_size = partial.stat().st_size
        assert identity["url_sha256"] == hashlib.sha256(url.encode("utf-8")).hexdigest()
        assert identity["validator_key"] == "etag"
        assert identity["total"] == len(H.payload)
        H.fail_after = None
        H.requests_seen = []
        info = D.download(url, str(dest), use_cache=False, parallel=False)
        assert dest.read_bytes() == H.payload
        assert info["size_bytes"] == len(H.payload)
        assert H.requests_seen and H.requests_seen[0] == f"bytes={resume_size}-"
        assert not identity_path.exists()
