#!/usr/bin/env python3
"""Measure how many bytes a remote probe costs against a full download.

Serves a local file over an HTTP server that supports Range requests and
counts every byte it hands out, then runs app.media.ffmpeg.probe_remote
against it. This is the only honest way to size the optimisation: assuming
"a header probe is a few KB" is exactly how a probe that silently pulls the
whole file ships.

    python3 tools/probe_bench.py FILE.mp4 [FILE2.mp4 ...]

Exit code 1 if any probe reads more than 10% of the file.
"""
from __future__ import annotations

import http.server
import os
import socketserver
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.media import ffmpeg  # noqa: E402

SERVED = {"bytes": 0, "requests": 0, "ranges": []}


def _make_handler(path: str, size: int):
    class RangeHandler(http.server.BaseHTTPRequestHandler):
        # HTTP/1.0: keep-alive on a single-threaded server pins the only
        # connection and every later request hangs.
        protocol_version = "HTTP/1.0"

        def log_message(self, *a):
            pass

        def _body(self, start: int, end: int, code: int):
            length = end - start + 1
            self.send_response(code)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with open(path, "rb") as fh:
                fh.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fh.read(min(65536, remaining))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    SERVED["bytes"] += len(chunk)
                    remaining -= len(chunk)

        def do_HEAD(self):
            SERVED["requests"] += 1
            self.send_response(200)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size))
            self.send_header("Content-Type", "video/mp4")
            self.end_headers()

        def do_GET(self):
            SERVED["requests"] += 1
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                a, _, b = rng[6:].partition("-")
                start = int(a) if a else 0
                end = int(b) if b else size - 1
                SERVED["ranges"].append((start, end))
                self._body(start, min(end, size - 1), 206)
            else:
                self._body(0, size - 1, 200)

    return RangeHandler


def bench(path: str) -> dict:
    size = os.path.getsize(path)
    handler = _make_handler(path, size)
    class _Srv(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = _Srv(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}/{os.path.basename(path)}"
    try:
        SERVED.update(bytes=0, requests=0, ranges=[])
        t = time.time()
        info = ffmpeg.probe_remote(url, timeout=20)
        probe_s = time.time() - t
        probe_bytes = SERVED["bytes"]
        probe_reqs = SERVED["requests"]

        SERVED.update(bytes=0, requests=0, ranges=[])
        with urllib.request.urlopen(url, timeout=60) as r:
            r.read()
        full_bytes = SERVED["bytes"]
    finally:
        srv.shutdown()
    return {"file": os.path.basename(path), "size": size, "info": info,
            "probe_bytes": probe_bytes, "probe_reqs": probe_reqs,
            "probe_s": probe_s, "full_bytes": full_bytes}


def main(argv: list[str]) -> int:
    files = argv[1:] or []
    if not files:
        print(__doc__)
        return 2
    worst = 0.0
    for f in files:
        r = bench(f)
        frac = 100.0 * r["probe_bytes"] / max(1, r["size"])
        worst = max(worst, frac)
        saving = r["full_bytes"] / max(1, r["probe_bytes"])
        print(f"\n{r['file']}  ({r['size']:,} bytes)")
        print(f"  probe -> {r['info']}")
        print(f"  bytes served to probe : {r['probe_bytes']:,} "
              f"({frac:.2f}% of file, {r['probe_reqs']} request(s), "
              f"{r['probe_s']:.2f}s)")
        print(f"  bytes for full read   : {r['full_bytes']:,}")
        print(f"  saving                : {saving:.0f}x less data")
    print(f"\nworst case: probe read {worst:.2f}% of a file")
    return 1 if worst > 10.0 else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
