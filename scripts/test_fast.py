#!/usr/bin/env python3
"""Run the full pytest suite in isolated local shards.

No third-party runner is required: each shard is a normal pytest process,
which gives test-level global-state isolation and uses multiple CPU cores.
The exact collected node-id set is partitioned, so the test count and
assertions are unchanged.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKERS = max(2, min(8, (os.cpu_count() or 2)))


def collect() -> list[str]:
    cmd = [sys.executable, "-m", "pytest", "--collect-only", "-q"]
    out = subprocess.check_output(cmd, cwd=ROOT, text=True, stderr=subprocess.STDOUT)
    nodes = [line.strip() for line in out.splitlines()
             if line.startswith("tests/") and "::" in line]
    if not nodes:
        raise RuntimeError("pytest collection returned no test node IDs")
    return nodes


def run_shard(index: int, nodes: list[str]) -> tuple[int, int, float, str]:
    with tempfile.NamedTemporaryFile("w", suffix=f".shard{index}.txt", dir=ROOT,
                                     delete=False, encoding="utf-8") as f:
        for node in nodes:
            f.write(node + "\n")
        node_file = Path(f.name)
    log = ROOT / ".audit" / f"fast_shard_{index + 1}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    try:
        cmd = [sys.executable, "-m", "pytest", "-q", "--disable-warnings",
               "@" + str(node_file)]
        env = os.environ.copy()
        env["PROJECT_YT_TEST_FAST"] = "1"
        try:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  timeout=float(os.environ.get("PROJECT_YT_TEST_SHARD_TIMEOUT", "90")))
            text = proc.stdout or ""
            rc = proc.returncode
        except subprocess.TimeoutExpired as exc:
            partial = exc.stdout or ""
            if isinstance(partial, bytes):
                partial = partial.decode("utf-8", "replace")
            text = partial + "\nFAST-SUITE TIMEOUT: shard exceeded 90 seconds.\n"
            rc = 124
        log.write_text(text, encoding="utf-8")
        return index, rc, time.perf_counter() - started, text
    finally:
        node_file.unlink(missing_ok=True)


def main() -> int:
    workers = int(os.environ.get("PROJECT_YT_TEST_WORKERS", DEFAULT_WORKERS))
    if workers < 1:
        workers = 1
    nodes = collect()
    shards = [nodes[i::workers] for i in range(workers)]
    shards = [s for s in shards if s]
    print(f"Collected {len(nodes)} tests; running {len(shards)} isolated shards.", flush=True)
    started = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=len(shards)) as pool:
        futures = [pool.submit(run_shard, i, shard)
                   for i, shard in enumerate(shards)]
        for fut in as_completed(futures):
            result = fut.result()
            results.append(result)
            i, rc, elapsed, text = result
            status = "PASS" if rc == 0 else "FAIL"
            summary = next((line.strip() for line in reversed(text.splitlines())
                            if "passed" in line or "failed" in line), "no summary")
            print(f"Shard {i + 1}: {status} ({elapsed:.2f}s) — {summary}", flush=True)
    results.sort()
    elapsed = time.perf_counter() - started
    failed = [r for r in results if r[1] != 0]
    print(f"FULL SUITE: {len(nodes)} tests across {len(shards)} shards in {elapsed:.2f}s")
    if failed:
        print(f"FAILED SHARDS: {[r[0] + 1 for r in failed]}")
        for i, rc, _, _ in failed:
            print(f"  see .audit/fast_shard_{i + 1}.log (exit {rc})")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
