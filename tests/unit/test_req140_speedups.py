"""Tests for request 140: the import-chain fix, the healer bandit loop, the
reach augmentation, the licence filter and the keyless SFX/music sources.

Every assertion here corresponds to a measurement recorded in
yt/INCREDIBLE_PLAN.md. Where a test encodes a number, the comment says where
the number came from.
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

from app.mcp import freesources as fs
from app.mcp import licence as lic
from app.mcp import reach

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))


# ---------------------------------------------------------------- import cost
class TestImportChain:
    """The healer must not pay for yt-dlp.

    Before: `import app.mcp.healer` = 2.370 s, RSS 12 -> 80 MB, 1487 modules,
    because `universal_source.py` called `_assert_search_keys_exist()` at
    module level and that function does `import yt_dlp`.
    """

    @staticmethod
    def _probe(module: str) -> dict:
        code = (
            "import sys, resource, time;"
            f"sys.path.insert(0, {PROJECT_ROOT!r});"
            "t=time.perf_counter();"
            f"import {module};"
            "dt=time.perf_counter()-t;"
            "print(repr({'yt_dlp': 'yt_dlp' in sys.modules,"
            " 'modules': len(sys.modules),"
            " 'seconds': round(dt, 4),"
            " 'rss_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024}))"
        )
        out = subprocess.run([sys.executable, "-c", code],
                             capture_output=True, text=True, timeout=300,
                             cwd=PROJECT_ROOT)
        assert out.returncode == 0, out.stderr[-500:]
        return eval(out.stdout.strip())          # noqa: S307 - our own literal

    @pytest.mark.parametrize("module", [
        "app.mcp.heal_math", "app.mcp.healer", "app.mcp.universal_source",
        "app.mcp.meta_search",
    ])
    def test_yt_dlp_is_not_imported(self, module):
        """yt-dlp registers 1751 extractors; none of these modules need it."""
        assert self._probe(module)["yt_dlp"] is False

    def test_healer_import_is_cheap(self):
        r = self._probe("app.mcp.healer")
        # Measured 0.061 s / 129 modules after the fix, from 2.370 s / 1487
        # modules.
        #
        # Neither wall clock nor RSS is asserted: both flaked. Wall clock
        # flaked under a loaded full-suite run; RSS flaked because the
        # interpreter's baseline differs per environment (97 MB observed in one
        # sandbox with the chain provably broken). The load- and
        # environment-independent invariant is the MODULE COUNT - yt-dlp alone
        # registers ~1350 modules, so 400 is a safe ceiling that still fails
        # loudly if the chain comes back.
        assert r["modules"] < 400, r
        assert r["yt_dlp"] is False, r

    def test_search_key_check_is_deferred_not_deleted(self):
        """The assertion still runs - just on first construction, not import."""
        from app.mcp import universal_source as us
        assert callable(us._assert_search_keys_exist)
        assert callable(us._ensure_search_keys)
        us._SEARCH_KEYS_CHECKED = False
        us._ensure_search_keys()
        assert us._SEARCH_KEYS_CHECKED is True
        # Idempotent: a second call must not re-walk gen_extractors().
        calls = []
        orig = us._assert_search_keys_exist
        us._assert_search_keys_exist = lambda: calls.append(1)
        try:
            us._ensure_search_keys()
            us._ensure_search_keys()
        finally:
            us._assert_search_keys_exist = orig
        assert calls == []


class TestLazyPackage:
    """`app/mcp/__init__.py` is PEP 562 lazy."""

    def test_every_public_name_resolves(self):
        import app.mcp as m
        names = [
            "BaseScraper", "CATEGORIES", "make_candidate", "check_health",
            "get", "health_all", "health_snapshot", "is_enabled",
            "list_scrapers", "parallel_search", "register", "set_enabled",
            "normalize", "rank", "select", "registry", "base",
            "SyntheticStockScraper", "SyntheticSfxScraper",
            "SyntheticMusicScraper", "UniversalMusicScraper",
            "UniversalStockScraper", "UniversalSfxScraper", "healer",
            "heal_math", "heal_intel", "heal_synth", "meta_search", "prerate",
            "resilient", "audio_styles", "feedparse", "universal_source",
            "universal", "load_builtin_scrapers",
        ]
        missing = [n for n in names if not hasattr(m, n)]
        assert missing == []

    def test_unknown_name_raises_without_importing_everything(self):
        """A typo must not trigger an O(N) submodule scan (which would load
        yt-dlp and defeat the whole point of the lazy __init__)."""
        import app.mcp as m
        before = set(sys.modules)
        with pytest.raises(AttributeError):
            m.this_name_does_not_exist
        newly = set(sys.modules) - before
        assert not any(n.startswith("yt_dlp") for n in newly)

    def test_load_builtin_scrapers_still_works(self):
        """PEP 562 __getattr__ does not fire for bare names inside the module,
        so load_builtin_scrapers must resolve through sys.modules."""
        import app.mcp as m
        m.load_builtin_scrapers()
        assert len(m.list_scrapers()) >= 1


# ------------------------------------------------------------- healer bandit
class TestTreatmentFeedback:
    def test_close_treatment_credits_the_bandit(self):
        from app.mcp import healer
        healer.reset_runtime()
        rec = healer._scraper_state("probe_scraper")
        rec["treatment_path"] = [{"treatment": "cooldown_backoff",
                                  "diagnosis": "rate_limit",
                                  "t": 1.0, "scraper": "probe_scraper"}]
        rec["last_seen"] = 2.0
        rewards = []
        orig = healer.record_treatment_outcome
        healer.record_treatment_outcome = lambda s, t, ok: rewards.append((t, ok))
        try:
            assert healer.close_treatment("probe_scraper", True) is True
        finally:
            healer.record_treatment_outcome = orig
        assert rewards == [("cooldown_backoff", True)]

    def test_close_treatment_is_idempotent(self):
        """One arm must produce at most one reward, or a scraper that fails
        twice punishes the same arm twice and exploration collapses."""
        from app.mcp import healer
        healer.reset_runtime()
        rec = healer._scraper_state("idem_scraper")
        rec["treatment_path"] = [{"treatment": "retry_later", "diagnosis": "x",
                                  "t": 5.0, "scraper": "idem_scraper"}]
        rec["last_seen"] = 6.0
        rewards = []
        orig = healer.record_treatment_outcome
        healer.record_treatment_outcome = lambda s, t, ok: rewards.append(t)
        try:
            assert healer.close_treatment("idem_scraper", False) is True
            assert healer.close_treatment("idem_scraper", False) is False
            assert healer.close_treatment("idem_scraper", True) is False
        finally:
            healer.record_treatment_outcome = orig
        assert rewards == ["retry_later"]

    def test_no_treatment_is_not_an_outcome(self):
        from app.mcp import healer
        healer.reset_runtime()
        healer._scraper_state("clean_scraper")
        assert healer.close_treatment("clean_scraper", True) is False

    def test_treatment_newer_than_observation_is_not_credited(self):
        """A treatment applied after the last observation has not been tested
        yet; crediting it would reward an arm for an unrelated outcome."""
        from app.mcp import healer
        healer.reset_runtime()
        rec = healer._scraper_state("future_scraper")
        rec["treatment_path"] = [{"treatment": "retry_later", "diagnosis": "x",
                                  "t": 100.0, "scraper": "future_scraper"}]
        rec["last_seen"] = 50.0
        assert healer.close_treatment("future_scraper", True) is False

    def test_flush_hooks_are_installed(self):
        from app.mcp import healer
        assert healer._FLUSH_HOOKED is True


# ------------------------------------------------------------------- licence
class TestLicence:
    def test_exact_reusable_string(self):
        assert lic.is_reusable(
            "Creative Commons Attribution license (reuse allowed)") is True

    def test_standard_youtube_licence_is_rejected(self):
        assert lic.licence_verdict("Standard YouTube License") == "rejected"

    @pytest.mark.parametrize("value", [
        None, "", "   ", "Creative Commons Attribution 4.0",
        "Some Licence Invented In 2027", 42,
    ])
    def test_unknown_values_are_unknown_not_accepted(self, value):
        """An unrecognised string means the extractor changed. Guessing
        'probably fine' is how an unusable clip reaches a published video."""
        assert lic.licence_verdict(value) == "unknown"
        assert lic.is_reusable(value) is False

    def test_filter_fails_closed_per_video_not_per_batch(self):
        kept, dropped = lic.filter_by_licence([
            {"url": "a", "license":
                "Creative Commons Attribution license (reuse allowed)"},
            {"url": "b", "license": "Standard YouTube License"},
            {"url": "c"},
            {"url": "d", "license": "Brand New String"},
        ])
        assert [c["url"] for c in kept] == ["a"]
        assert [c["url"] for c in dropped] == ["b", "c", "d"]

    def test_require_known_false_keeps_unlicensed_sources(self):
        """archive.org items frequently have no licence field at all; dropping
        all of them would empty the music pool."""
        kept, _ = lic.filter_by_licence([{"url": "x"}], require_known=False)
        assert [c["url"] for c in kept] == ["x"]


# -------------------------------------------------------------------- reach
class TestCanonicalUrl:
    @pytest.mark.parametrize("url,expected", [
        ("https://WWW.Vimeo.com/12345/?utm_source=x&v=abc",
         "https://vimeo.com/12345?v=abc"),
        ("https://web.example.com/a/", "https://web.example.com/a"),
        ("https://youtube.com/watch?v=XY&list=PL&t=9",
         "https://youtube.com/watch?v=XY&list=PL"),
    ])
    def test_canonicalises(self, url, expected):
        assert reach.canonical_url(url) == expected

    def test_does_not_corrupt_hosts_starting_with_w(self):
        """`lstrip('www.')` strips a CHARACTER SET: 'web.example.com' becomes
        'eb.example.com'. Measured. `removeprefix` is the correct call."""
        assert reach.canonical_url("https://web.example.com/a") \
            == "https://web.example.com/a"
        assert reach.canonical_url("https://wwww.x.com/a") \
            == "https://wwww.x.com/a"

    @pytest.mark.parametrize("bad", ["", None, 123])
    def test_garbage_does_not_raise(self, bad):
        assert isinstance(reach.canonical_url(bad), str)


@pytest.mark.skipif(
    not os.environ.get("RUN_NETWORK_TESTS"),
    reason="specificity gate needs the real yt-dlp extractor registry")
class TestSpecificityGate:
    def test_generic_is_excluded(self):
        assert "Generic" not in reach.specific_extractors()

    def test_known_sites_pass_and_unknown_fails(self):
        assert reach._passes_specificity(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ") is True
        assert reach._passes_specificity(
            "https://totally-unknown-xyz.example/v.mp4") is False


class TestReachAugmentation:
    def test_empty_query_is_a_noop(self):
        assert reach.discover("", kind="video") == []
        assert reach.discover_candidates("   ", kind="video") == []

    def test_discover_candidates_shape(self, monkeypatch):
        monkeypatch.setattr(reach, "discover", lambda q, kind="video",
                            max_urls=24: [
                                {"url": "https://vimeo.com/1",
                                 "canonical": "https://vimeo.com/1",
                                 "extractor": "Vimeo", "host": "vimeo.com",
                                 "reach_query": "fog b-roll"},
                            ])
        out = reach.discover_candidates("fog", kind="video")
        assert len(out) == 1
        c = out[0]
        assert c["scraper_id"] == "meta_reach"
        assert c["page_url"] == "https://vimeo.com/1"
        assert c["extra"]["provenance"] == "web_index"
        # These carry no probe data; the ranker must not read that as zero.
        assert c["width"] is None and c["height"] is None
        assert c["license"] == ""

    def test_one_worker_wave_cap(self):
        assert reach.MAX_URLS == 24


# ------------------------------------------------------------ free sources
class TestFreeSources:
    def test_rejected_sites_are_documented(self):
        assert set(fs.REJECTED) == {
            "freesound_apiv2", "soundbible", "incompetech",
            "pixabay_sound_effects"}

    @pytest.mark.parametrize("url,expected", [
        ("https://creativecommons.org/publicdomain/zero/1.0/", True),
        ("https://creativecommons.org/licenses/by/4.0/", True),
        ("https://creativecommons.org/licenses/by-nc/4.0/", False),
        ("https://creativecommons.org/licenses/by-nc-nd/3.0/", False),
        ("", False), (None, False), (42, False),
    ])
    def test_cc_url_classification(self, url, expected):
        assert fs._licence_is_cc(url) is expected


@pytest.mark.skipif(
    not os.environ.get("RUN_NETWORK_TESTS"),
    reason="probes live sites")
class TestFreeSourcesLive:
    def test_smoke(self):
        report = fs.smoke_test()
        assert report["freesound"]["ok"], report
        assert report["zapsplat"]["ok"], report


# --------------------------------------------------------- playlist cap
class TestPlaylistEnumeration:
    def test_collection_urls_get_a_cap(self):
        from app.mcp.universal_source import UniversalSource as U
        for url in ("https://www.youtube.com/channel/UCabc/videos",
                    "https://www.youtube.com/@somebody",
                    "https://soundcloud.com/a/sets/mix",
                    "https://archive.org/details/Item"):
            assert U._enumerate_args(url) == [
                "--playlist-items", f"1-{U.PLAYLIST_ENUM_CAP}"]

    def test_single_item_urls_get_nothing(self):
        from app.mcp.universal_source import UniversalSource as U
        for url in ("https://vimeo.com/12345", "https://x.example/a.mp4",
                    "", None):
            assert U._enumerate_args(url) == []

    def test_the_cap_flag_actually_exists(self):
        """`--playlistend` does NOT exist in yt-dlp 2026.08.19 (rc=2, 'no such
        option'). If this test fails, yt-dlp changed and the flag must be
        re-verified before trusting the cap."""
        import shutil
        if not shutil.which("yt-dlp"):
            pytest.skip("yt-dlp binary not on PATH")
        out = subprocess.run(["yt-dlp", "--help"], capture_output=True,
                             text=True, timeout=120)
        assert "--playlist-items" in out.stdout


class TestUniversalMediaPolicy:
    def test_stock_reach_rejects_platform_extractors(self, monkeypatch):
        monkeypatch.setattr(reach, "discover", lambda q, kind="video", max_urls=24: [
            {"url": "https://www.youtube.com/watch?v=bad", "canonical": "https://youtube.com/watch?v=bad",
             "extractor": "Youtube", "host": "youtube.com", "reach_query": q},
            {"url": "https://vimeo.com/ok", "canonical": "https://vimeo.com/ok",
             "extractor": "Vimeo", "host": "vimeo.com", "reach_query": q},
        ])
        out = reach.discover_candidates("fog", kind="video")
        assert len(out) == 1
        assert out[0]["source"] == "Vimeo"

    def test_universal_adapter_preserves_license_metadata(self, monkeypatch):
        from app.mcp import universal
        from app.mcp.universal_source import Hit
        hit = Hit(url="https://cdn.example/v.mp4", source="pexels",
                            kind="video", title="Fog", width=1280, height=720,
                            duration=8.0, license="Pexels License")
        class E:
            def find(self, *args, **kwargs): return [hit]
        monkeypatch.setattr(universal, "engine", lambda: E())
        s = universal.UniversalStockScraper()
        got = s.search("fog", {"limit": 1})
        assert got[0]["license"] == "Pexels License"
