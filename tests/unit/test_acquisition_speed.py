"""Adaptive search timeout, size gate, search cache, probe cache.

Covers items 2, 3, 7 and 8 of yt/FOOTAGE_SPEED_PLAN.md.
"""
from __future__ import annotations

import time

import pytest

from app.mcp import healer, meta_search, prerate
from app.mcp import select as sel


# ------------------------------------------------- item 2: adaptive timeout


class TestAdaptiveTimeout:
    def test_no_history_uses_default(self, home):
        assert healer.latency_timeout_s("never-seen") == 6.0

    def test_fast_scraper_gets_a_short_budget(self, home):
        for _ in range(10):
            healer.observe_latency("fast", 800.0)      # 0.8 s
        got = healer.latency_timeout_s("fast")
        assert got < 4.0, got
        assert got >= 3.0

    def test_slow_scraper_gets_more_but_is_capped(self, home):
        for _ in range(10):
            healer.observe_latency("slow", 40_000.0)   # 40 s
        got = healer.latency_timeout_s("slow")
        assert got <= 20.0, "ceiling must bound a pathological scraper"

    def test_floor_protects_a_jittery_sample(self, home):
        healer.observe_latency("jitter", 10.0)         # 10 ms
        assert healer.latency_timeout_s("jitter") >= 3.0

    def test_default_timeout_is_not_25s(self):
        assert meta_search.SEARCH_TIMEOUT_S <= 8, \
            "the old 25 s default cost 75 s per query across 3 serial engines"


class TestEnginesRunConcurrently:
    def test_hung_engines_do_not_serialise(self, home, monkeypatch):
        """Two 1.0 s hangs must cost ~1.0 s total, not ~2.0 s."""
        def fake_get(url, timeout):
            if "marginalia" in url:
                return b'<cite>https://example.com/clip.mp4</cite>'
            time.sleep(1.0)                     # bing AND the slow one hang
            raise OSError("hang")

        monkeypatch.setattr(meta_search, "_get", fake_get)
        monkeypatch.setattr(meta_search, "_post",
                            lambda *a, **k: (time.sleep(1.0),
                                             (_ for _ in ()).throw(OSError()))[1])
        t0 = time.perf_counter()
        out = meta_search.web_search("harbour fog", use_cache=False)
        dt = time.perf_counter() - t0
        assert out, "the healthy engine's result was lost"
        # Serial: 1.0 + 1.0 + 1.0 = 3.0 s. Concurrent: bounded by the slowest
        # single engine, ~1.0 s.
        assert dt < 2.0, f"engines still serial: {dt:.2f}s"


# ------------------------------------------------- item 3: size gate


class TestSizeGate:
    # technical_gate() calls measure(), which OVERWRITES c["probe"] with a
    # fresh remote probe. So the probe has to be injected at the probe layer.
    @pytest.fixture
    def probe(self, monkeypatch):
        def _set(info):
            monkeypatch.setattr(prerate, "_probe_cached", lambda u: info)
        return _set

    def test_error_page_is_rejected_before_download(self, probe):
        probe({"size_bytes": 2048, "width": 1920, "height": 1080})
        cands = [{"candidate_id": "c1", "direct_url": "https://e/1.mp4"}]
        kept, rej = prerate.technical_gate(cands, "video", {})
        assert kept == []
        assert len(rej) == 1

    def test_normal_clip_passes(self, probe):
        probe({"size_bytes": 28_000_000, "width": 1920, "height": 1080})
        cands = [{"candidate_id": "c2", "direct_url": "https://e/2.mp4"}]
        kept, rej = prerate.technical_gate(cands, "video", {})
        assert len(kept) == 1 and rej == []

    def test_unknown_size_is_not_rejected(self, probe):
        """Silence must never be read as 'too small' - that throws away
        usable footage from hosts that do not report Content-Length."""
        probe({"width": 1920, "height": 1080})
        cands = [{"candidate_id": "c3", "direct_url": "https://e/3.mp4"}]
        kept, _ = prerate.technical_gate(cands, "video", {})
        assert len(kept) == 1

    def test_audio_also_gated(self, probe):
        probe({"size_bytes": 1024, "duration": 30})
        cands = [{"candidate_id": "a1", "direct_url": "https://e/a.mp3"}]
        kept, rej = prerate.technical_gate(cands, "music", {})
        assert kept == [] and len(rej) == 1

    def test_prescreen_size_gate(self, monkeypatch):
        monkeypatch.setattr(sel, "_probe_cached",
                            lambda u: {"width": 1920, "height": 1080,
                                       "size_bytes": 512})
        kept, dropped = sel.prescreen_resolution(
            [{"candidate_id": "x", "direct_url": "https://e/1.mp4"}],
            1920, 1080)
        assert kept == [] and dropped == 1


# ------------------------------------------------- item 7: search cache


class TestSearchCache:
    def test_second_call_does_not_hit_the_network(self, home, monkeypatch):
        hits = []

        def fake_get(url, timeout):
            hits.append(url)
            return b'<cite>https://example.com/a.mp4</cite>'

        monkeypatch.setattr(meta_search, "_get", fake_get)
        monkeypatch.setattr(meta_search, "_post",
                            lambda *a, **k: (_ for _ in ()).throw(OSError()))
        meta_search._search_cache.clear()
        meta_search._search_cache_loaded = True

        first = meta_search.web_search("foggy harbour")
        n_after_first = len(hits)
        second = meta_search.web_search("foggy harbour")
        assert second == first
        assert len(hits) == n_after_first, "cache miss repeated the search"

    def test_key_is_query_insensitive_to_case_and_space(self, home,
                                                        monkeypatch):
        hits = []
        monkeypatch.setattr(
            meta_search, "_get",
            lambda u, t: (hits.append(u),
                          b'<cite>https://example.com/a.mp4</cite>')[1])
        monkeypatch.setattr(meta_search, "_post",
                            lambda *a, **k: (_ for _ in ()).throw(OSError()))
        meta_search._search_cache.clear()
        meta_search._search_cache_loaded = True
        meta_search.web_search("Foggy  Harbour")
        n = len(hits)
        meta_search.web_search("  foggy harbour ")
        assert len(hits) == n

    def test_empty_results_are_not_cached(self, home, monkeypatch):
        meta_search._search_cache.clear()
        meta_search._search_cache_loaded = True
        monkeypatch.setattr(meta_search, "_get", lambda u, t: b"")
        monkeypatch.setattr(meta_search, "_post",
                            lambda *a, **k: (_ for _ in ()).throw(OSError()))
        meta_search.web_search("nothing here at all")
        assert meta_search._search_cache == {}

    def test_cache_survives_a_reload(self, home, monkeypatch):
        monkeypatch.setattr(meta_search, "_get",
                            lambda u, t: b'<cite>https://example.com/b.mp4</cite>')
        monkeypatch.setattr(meta_search, "_post",
                            lambda *a, **k: (_ for _ in ()).throw(OSError()))
        meta_search._search_cache.clear()
        meta_search._search_cache_loaded = True
        meta_search.web_search("persist me")
        meta_search.search_cache_flush()
        assert meta_search._search_cache_file().exists()
        # simulate a new process
        meta_search._search_cache.clear()
        meta_search._search_cache_loaded = False
        hits = []
        monkeypatch.setattr(meta_search, "_get",
                            lambda u, t: (hits.append(u), b"")[1])
        out = meta_search.web_search("persist me")
        assert out and hits == [], "persisted cache was not reloaded"

    def test_expired_entry_is_dropped(self, home, monkeypatch):
        meta_search._search_cache.clear()
        meta_search._search_cache_loaded = True
        meta_search._search_cache["k"] = (
            time.time() - meta_search.SEARCH_CACHE_TTL_S - 1, [("u", "u")])
        assert meta_search._search_cache_get("k") is None


# ------------------------------------------------- item 8: probe cache


class TestProbeCache:
    """The persistent probe cache lives in prerate - that is the module the
    production pre-screen (technical_gate -> measure) actually reads."""

    def _reset(self, monkeypatch, ret):
        calls = []
        monkeypatch.setattr(prerate.ffmpeg, "probe_remote",
                            lambda u: (calls.append(u), ret)[1])
        prerate._clear_probe_cache()
        return calls

    def test_probe_is_cached_in_memory(self, home, monkeypatch):
        calls = self._reset(monkeypatch, {"width": 1920, "height": 1080})
        prerate._probe_cached("https://e/1.mp4")
        prerate._probe_cached("https://e/1.mp4")
        assert len(calls) == 1

    def test_probe_survives_a_reload(self, home, monkeypatch):
        calls = self._reset(monkeypatch, {"width": 1280, "height": 720})
        prerate._probe_cached("https://e/persist.mp4")
        prerate.probe_cache_flush()
        assert prerate._probe_cache_file().exists()
        # simulate a new process
        prerate._PROBE_CACHE.clear()
        prerate._probe_cache_loaded = False
        prerate._probe_cache_dirty = False
        got = prerate._probe_cached("https://e/persist.mp4")
        assert got == {"width": 1280, "height": 720}
        assert calls == ["https://e/persist.mp4"], \
            "the persisted probe was not reused"

    def test_unmeasurable_host_is_cached_too(self, home, monkeypatch):
        """A host with no range support returns None; re-probing it every run
        would repeat a pointless mobile round trip."""
        calls = self._reset(monkeypatch, None)
        prerate._probe_cached("https://noranges/x.mp4")
        prerate._probe_cached("https://noranges/x.mp4")
        assert len(calls) == 1

    def test_select_delegates_to_the_same_cache(self, home, monkeypatch):
        """One cache, not two: a URL probed via select must not be probed
        again via prerate."""
        calls = self._reset(monkeypatch, {"width": 1920, "height": 1080})
        sel._probe_cached("https://e/shared.mp4")
        prerate._probe_cached("https://e/shared.mp4")
        assert len(calls) == 1

    def test_flush_is_idempotent(self, home, monkeypatch):
        self._reset(monkeypatch, {"width": 640, "height": 360})
        prerate._probe_cached("https://e/idem.mp4")
        prerate.probe_cache_flush()
        first = prerate._probe_cache_file().read_text()
        prerate.probe_cache_flush()
        assert prerate._probe_cache_file().read_text() == first

    def test_expired_entry_is_not_loaded(self, home, monkeypatch):
        import json as _json
        f = prerate._probe_cache_file()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(_json.dumps({
            "https://e/old.mp4": [time.time() - prerate.PROBE_CACHE_TTL_S - 10,
                                  {"width": 10, "height": 10}]}))
        calls = self._reset(monkeypatch, {"width": 1920, "height": 1080})
        got = prerate._probe_cached("https://e/old.mp4")
        assert got == {"width": 1920, "height": 1080}, "stale entry was trusted"
        assert len(calls) == 1


class TestOrchestratorFlush:
    def test_finish_flushes_both_caches(self, home, monkeypatch):
        from app.pipeline import orchestrator
        called = []
        monkeypatch.setattr(meta_search, "search_cache_flush",
                            lambda: called.append("search"))
        monkeypatch.setattr(sel, "probe_cache_flush",
                            lambda: called.append("probe"))
        monkeypatch.setattr(orchestrator, "offload_memory", lambda: None)
        orchestrator._finish("does-not-exist")
        assert called == ["search", "probe"]

    def test_a_failing_flush_does_not_break_finish(self, home, monkeypatch):
        from app.pipeline import orchestrator

        def boom():
            raise OSError("disk full")

        monkeypatch.setattr(meta_search, "search_cache_flush", boom)
        monkeypatch.setattr(sel, "probe_cache_flush", boom)
        monkeypatch.setattr(orchestrator, "offload_memory", lambda: None)
        orchestrator._finish("does-not-exist")   # must not raise
