"""Footage-acquisition speed: reject on the remote header, not after download.

Measured with tools/probe_bench.py: an MP4 header costs <=786 KB against a
27.9 MB clip (37x less data). The old path downloaded every candidate in rank
order and only then found a 640x360 source against a 1080p timeline, throwing
20-50 MB away each time - the bulk of the ~90 minute runtime.
"""
from __future__ import annotations

import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.mcp import prerate  # noqa: E402
from app.mcp import select as sel  # noqa: E402


def _cand(cid, url, title="foggy harbour at dawn"):
    return {"candidate_id": cid, "direct_url": url, "source": "coverr.co",
            "title": title, "duration": 20.0}


class TestPrescreenResolution:
    def setup_method(self):
        # The probe cache moved to prerate (the module the production
        # pre-screen actually reads); clearing a stale select-side dict
        # would leave entries leaking between tests.
        prerate._clear_probe_cache()
        # This class intentionally controls probe_remote with monkeypatch. Do not
        # reload an old persistent probe-cache entry from a previous test/run.
        prerate._probe_cache_loaded = True
        prerate._probe_cache_home = str(prerate._probe_cache_file())

    def test_too_small_is_dropped_on_the_header(self, monkeypatch):
        monkeypatch.setattr(sel.ffmpeg, "probe_remote",
                            lambda u, **k: {"width": 640, "height": 360})
        kept, dropped = sel.prescreen_resolution(
            [_cand("c1", "https://e/1.mp4")], 1920, 1080)
        assert kept == [] and dropped == 1

    def test_large_enough_is_kept(self, monkeypatch):
        monkeypatch.setattr(sel.ffmpeg, "probe_remote",
                            lambda u, **k: {"width": 1920, "height": 1080})
        kept, dropped = sel.prescreen_resolution(
            [_cand("c1", "https://e/1.mp4")], 1920, 1080)
        assert len(kept) == 1 and dropped == 0

    def test_unknown_is_kept_not_rejected(self, monkeypatch):
        """probe_remote returns None for hosts with no range support or a
        non-MP4 container. Guessing "too small" from silence would drop
        usable footage, so unknown must survive to the download gate."""
        monkeypatch.setattr(sel.ffmpeg, "probe_remote", lambda u, **k: None)
        kept, dropped = sel.prescreen_resolution(
            [_cand("c1", "https://e/1.mp4")], 1920, 1080)
        assert len(kept) == 1 and dropped == 0

    def test_only_the_failing_one_goes(self, monkeypatch):
        dims = {"https://e/small.mp4": {"width": 1280, "height": 720},
                "https://e/big.mp4": {"width": 1920, "height": 1080},
                "https://e/unknown.mp4": None}
        monkeypatch.setattr(sel.ffmpeg, "probe_remote",
                            lambda u, **k: dims.get(u))
        cands = [_cand("s", "https://e/small.mp4"),
                 _cand("b", "https://e/big.mp4"),
                 _cand("u", "https://e/unknown.mp4")]
        kept, dropped = sel.prescreen_resolution(cands, 1920, 1080)
        assert dropped == 1
        assert [c["candidate_id"] for c in kept] == ["b", "u"]

    def test_no_gate_means_no_work(self, monkeypatch):
        called = []
        monkeypatch.setattr(sel.ffmpeg, "probe_remote",
                            lambda u, **k: called.append(u))
        kept, dropped = sel.prescreen_resolution(
            [_cand("c1", "https://e/1.mp4")], 0, 0)
        assert len(kept) == 1 and dropped == 0 and called == []

    def test_result_is_cached_per_url(self, monkeypatch):
        n = []
        monkeypatch.setattr(sel.ffmpeg, "probe_remote",
                            lambda u, **k: (n.append(u),
                                            {"width": 1920, "height": 1080})[1])
        sel.prescreen_resolution([_cand("c1", "https://e/1.mp4")], 1920, 1080)
        sel.prescreen_resolution([_cand("c2", "https://e/1.mp4")], 1920, 1080)
        assert len(n) == 1, "the same URL must not be probed twice"


class TestNoDownloadForRejectedCandidate:
    """The point of the whole change: a candidate that fails the header check
    must never reach the downloader."""

    def setup_method(self):
        # The probe cache moved to prerate (the module the production
        # pre-screen actually reads); clearing a stale select-side dict
        # would leave entries leaking between tests.
        prerate._clear_probe_cache()

    def test_rejected_candidate_is_never_downloaded(self, monkeypatch, tmp_path):
        downloaded = []
        monkeypatch.setattr(sel, "parallel_search", lambda *a, **k: {
            "searched": ["q"],
            "candidates": [_cand("small", "https://e/small.mp4"),
                           _cand("big", "https://e/big.mp4")]})
        monkeypatch.setattr(sel.norm, "deduplicate", lambda c: (list(c), 0))
        monkeypatch.setattr(sel.norm, "technical_filter",
                            lambda c, r: (list(c), []))
        monkeypatch.setattr(sel.rankmod, "rank",
                            lambda c, *a, **k: list(c))
        monkeypatch.setattr(sel, "_bump_download_stats", lambda *a, **k: None)
        monkeypatch.setattr(sel.ffmpeg, "probe_remote", lambda u, **k: (
            {"width": 640, "height": 360} if "small" in u
            else {"width": 1920, "height": 1080}))

        def fake_download(proj, cand, opts=None, requirements=None):
            downloaded.append(cand["candidate_id"])
            return {"path": str(tmp_path / "x.mp4"), "size_bytes": 10}

        monkeypatch.setattr(sel, "_download_candidate", fake_download)
        scene = {"id": "s1", "visual_subject": "foggy harbour",
                 "intent": "open", "keywords": ["fog"],
                 "min_duration": 3, "max_duration": 30}
        cand, _info, _stats = sel.acquire_footage_candidate(
            {"id": "p", "stats": {}}, scene,
            opts={"min_width": 1920, "min_height": 1080})
        assert cand["candidate_id"] == "big"
        assert downloaded == ["big"], (
            f"the 640x360 clip was downloaded and thrown away: {downloaded}")


class TestPerHostConcurrencyCap:
    """The global worker count went UP (3 -> 12), which is only safe because
    each host is separately capped. This proves the cap is enforced."""

    def setup_method(self):
        sel._HOST_SEMS.clear()

    def test_same_host_never_exceeds_the_cap(self):
        import threading
        import time
        live = 0
        peak = 0
        lock = threading.Lock()

        def work(i):
            nonlocal live, peak
            with sel._host_sem("https://cdn.example.com/clip.mp4"):
                with lock:
                    live += 1
                    peak = max(peak, live)
                time.sleep(0.02)
                with lock:
                    live -= 1

        threads = [threading.Thread(target=work, args=(i,)) for i in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert peak <= sel.PER_HOST_CONCURRENCY, (
            f"{peak} concurrent requests to one host, cap is "
            f"{sel.PER_HOST_CONCURRENCY}")
        assert peak == sel.PER_HOST_CONCURRENCY, (
            f"only {peak} ran concurrently - the cap is under-used, so the "
            f"global worker increase buys nothing")

    def test_different_hosts_run_in_parallel(self):
        import threading
        import time
        live = 0
        peak = 0
        lock = threading.Lock()

        def work(host):
            nonlocal live, peak
            with sel._host_sem(f"https://{host}/clip.mp4"):
                with lock:
                    live += 1
                    peak = max(peak, live)
                time.sleep(0.03)
                with lock:
                    live -= 1

        hosts = [f"site{i}.com" for i in range(6)]
        threads = [threading.Thread(target=work, args=(h,)) for h in hosts]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert peak > sel.PER_HOST_CONCURRENCY, (
            f"6 distinct hosts only reached {peak} concurrent - spreading "
            f"across sites must raise total parallelism")

    def test_cap_value_is_polite(self):
        assert 2 <= sel.PER_HOST_CONCURRENCY <= 5, (
            "per-host concurrency should stay in the 2-5 range a stock site "
            "tolerates")
