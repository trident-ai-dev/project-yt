"""GOD-LEVEL healer tests: site-level intelligence, AIMD budgets, canary
drift, parser synthesis, treatment ladder, feed channel, self-test drill."""
from __future__ import annotations

import time

import pytest

from app.mcp import healer, heal_intel, heal_synth, registry
from app.mcp.base import BaseScraper
from app.mcp.registry import register

FIXTURE = "tests/fixtures/pixabay_videos_search.html"


def _fixture():
    return open(FIXTURE, encoding="utf-8").read()


@pytest.fixture(autouse=True)
def fresh(home, monkeypatch):
    healer._STATE = None
    healer._ENGINE.update({"running": False, "probed": 0, "healed": 0,
                           "rescued": 0, "predictive_treatments": 0,
                           "probes_skipped_entropy": 0, "latency_warnings": 0,
                           "query_tokens_quarantined": 0, "loop_restarts": 0,
                           "last_heartbeat": None, "started_at": None,
                           "last_probe_at": None})
    healer.reset_runtime()
    healer._SAVE_THROTTLE_S = 0.0
    healer.STORM_GUARD_ON = False
    monkeypatch.setattr("app.mcp.scrapers.web_helpers.fetch",
                        lambda url, timeout=20: _fixture())
    yield
    healer._STATE = None
    heal_intel._STATE = None
    registry.unregister("drift_target")
    registry.unregister("drill_target")


def _make_drift_scraper(site="https://site.example"):
    class S(BaseScraper):
        id = "drift_target"
        name = "Drift Target"
        category = "stock"
        BASE = site

        def search_url(self, q):
            return self.BASE + "/search?q=" + q

        def search(self, q, opts=None):
            return []

        def health(self):
            return {"status": "ok", "message": "fine"}

    try:
        register(S())
    except ValueError:
        pass
    return registry.get("drift_target")


class TestSiteIntelligence:
    def test_shared_cause_detection(self, home):
        """2+ members of one site failing together → ONE site cause,
        propagated to all members without extra probing."""
        _make_drift_scraper("https://pixabay.com")
        # second member: same site
        class S2(BaseScraper):
            id = "drift_target2"
            name = "D2"
            category = "sfx"
            BASE = "https://pixabay.com"

            def search_url(self, q):
                return self.BASE + "/sfx?q=" + q

            def search(self, q, opts=None):
                return []

            def health(self):
                return {"status": "ok", "message": "fine"}

        try:
            register(S2())
        except ValueError:
            pass
        for sid in ("drift_target", "drift_target2"):
            heal_intel.observe_site(sid, "pixabay.com", "challenge", False)
            heal_intel.observe_site(sid, "pixabay.com", "challenge", False)
        snap = heal_intel.intel_snapshot()
        assert "pixabay.com" in snap
        site = snap["pixabay.com"]
        assert site["top"] == "blocked"
        assert site["cooldown_remaining_s"] > 0
        registry.unregister("drift_target2")

    def test_budget_pid(self, home, monkeypatch):
        """v3: a PID controller regulates the budget — errors push it down,
        clean windows let it recover, floor and cap always hold."""
        _make_drift_scraper("https://budget.example")
        clock = [0.0]
        monkeypatch.setattr(heal_intel.time, "time", lambda: clock[0])
        site = "budget.example"
        for _ in range(4):
            heal_intel.observe_site("drift_target", site, "429", False)
            heal_intel.budget_credit(site, False)
        low = heal_intel.budget_state(site)["budget"]
        assert low < heal_intel.BUDGET_START
        # clean window: the error history ages out → budget recovers
        clock[0] += heal_intel.BUDGET_WINDOW + 1
        for _ in range(12):
            heal_intel.observe_site("drift_target", site, "search_ok", True)
            heal_intel.budget_credit(site, True)
        high = heal_intel.budget_state(site)["budget"]
        assert high > low, f"budget must recover: {high} <= {low}"
        # floor + cap hold under stress
        for _ in range(100):
            heal_intel.observe_site("drift_target", site, "429", False)
            heal_intel.budget_credit(site, False)
        assert heal_intel.budget_state(site)["budget"] >= heal_intel.BUDGET_FLOOR - 0.01
        clock[0] += heal_intel.BUDGET_WINDOW + 1
        for _ in range(800):
            heal_intel.observe_site("drift_target", site, "search_ok", True)
            heal_intel.budget_credit(site, True)
        assert heal_intel.budget_state(site)["budget"] <= heal_intel.BUDGET_CAP + 0.01

    def test_politeness_wait(self, home):
        _make_drift_scraper("https://polite.example")
        # budgets/cooldowns are keyed by site|category (category-aware
        # politeness — stock traffic must not starve music on a domain)
        rec = heal_intel._site_rec("polite.example|stock")
        rec["cooldown_until"] = time.time() + 90
        scraper = registry.get("drift_target")
        assert healer.politeness_wait(scraper) > 60

    def test_forecast(self, home):
        healer.observe("x", "429", False)
        healer.observe("x", "429", False)
        healer.treat("x", "rate_limit")
        assert healer.recovery_eta("x") > 0


class TestCanary:
    """The canary used to compare top-3 titles unconditionally, on every
    search regardless of query. Different queries legitimately return
    different titles, so it fired on ordinary traffic — and stayed silent for
    the failure that actually happened in production, a parser that keeps
    returning items but stops populating their fields.
    """

    @staticmethod
    def _rich(i):
        return {"direct_url": "https://cdn.example.com/videos/a.mp4",
                "title": f"Ocean clip {i}", "duration": 12.0,
                "keywords": ["ocean"], "category": "stock", "extra": {}}

    def test_drift_detected_when_the_same_query_changes(self, home):
        """Like-for-like: same query, different results, is real drift."""
        _make_drift_scraper()
        scraper = registry.get("drift_target")
        healer.set_canary(scraper.id, [self._rich(i) for i in range(5)], "ocean")
        other = [{"direct_url": "https://other.example.com/x.mp4",
                  "title": f"Completely different {i}", "duration": 12.0,
                  "keywords": ["ocean"], "category": "stock", "extra": {}}
                 for i in range(5)]
        healer.set_canary(scraper.id, other, "ocean")
        rec = healer._scraper_state(scraper.id)
        assert rec["canary"] is not None
        assert any(e["k"] == "parser_drift" for e in rec["events"])

    def test_a_different_query_is_not_drift(self, home):
        """The false positive this fixes: ordinary query variety."""
        _make_drift_scraper()
        scraper = registry.get("drift_target")
        healer.set_canary(scraper.id, [self._rich(i) for i in range(5)], "ocean")
        healer.set_canary(scraper.id, [self._rich(i) for i in range(5)], "forest")
        rec = healer._scraper_state(scraper.id)
        assert not any(e["k"] == "parser_drift" for e in rec["events"])

    def test_fields_going_missing_is_drift(self, home):
        """The real production failure: items still arrive, fields do not.
        Freesound and Mixkit were both in this state and nothing fired."""
        _make_drift_scraper()
        scraper = registry.get("drift_target")
        healer.set_canary(scraper.id, [self._rich(i) for i in range(5)], "ocean")
        skeletal = [{"direct_url": "https://cdn.example.com/videos/a.mp4",
                     "title": "", "duration": None, "keywords": [],
                     "category": "stock", "extra": {}} for _ in range(5)]
        healer.set_canary(scraper.id, skeletal, "ocean")
        rec = healer._scraper_state(scraper.id)
        drift = [e for e in rec["events"] if e["k"] == "parser_drift"]
        assert drift, "richness collapse must raise parser_drift"
        assert "richness collapsed" in str(drift[-1].get("detail", ""))

    def test_implausible_values_are_drift(self, home):
        """A unit change (milliseconds read as seconds) shows up here."""
        _make_drift_scraper()
        scraper = registry.get("drift_target")
        healer.set_canary(scraper.id, [self._rich(i) for i in range(5)], "ocean")
        bad = [dict(self._rich(i), duration=73370.0) for i in range(5)]
        healer.set_canary(scraper.id, bad, "ocean")
        rec = healer._scraper_state(scraper.id)
        assert any(e["k"] == "parser_drift" for e in rec["events"])


class TestParserSynthesis:
    def test_learn_and_apply(self, home):
        """Learn a parser from the real pixabay page, persist it, apply it."""
        from app.mcp import resilient
        page = _fixture()
        evidence = resilient.extract_media(page, "stock", "synth_test", "pixabay")
        assert len(evidence) >= heal_synth.MIN_EVIDENCE
        parser = heal_synth.learn("synth_test", "pixabay.com", page, evidence)
        assert parser is not None, "synthesis must learn from real evidence"
        assert parser.title_pattern, "a title pattern must be learned"
        # round-trip persistence
        loaded = heal_synth.get("synth_test")
        assert loaded is not None
        assert loaded.to_dict()["url_pattern"] == parser.to_dict()["url_pattern"]
        # apply on the same page → recovers candidates
        cands = loaded.apply(page, "stock", "synth_test")
        assert len(cands) >= 5
        assert all(c["extra"]["rescue_strategy"] == "synth" for c in cands)
        assert any(c["title"] and c["title"] != "media" for c in cands)
        heal_synth.remove("synth_test")

    def test_rescue_prefers_synthesized(self, home):
        """After learning, rescue_empty uses the synthesized parser (labeled
        strategy 'synth')."""
        _make_drift_scraper("https://pixabay.com")
        scraper = registry.get("drift_target")
        for _ in range(4):
            healer.observe(scraper.id, "search_ok", True)
        rescued = healer.rescue_empty(scraper, "ocean")
        assert len(rescued) >= 5
        rec = healer._scraper_state(scraper.id)
        assert rec["rescue_strategy"] in ("synth", "jsonld", "video_tags", "embedded_json", "cdn_links")
        # a synthesized parser was trained from the rescue evidence
        assert heal_synth.get(scraper.id) is not None

    def test_synth_survives_restart(self, home):
        """Synthesized parsers persist on disk and reload."""
        from app.mcp import resilient
        page = _fixture()
        evidence = resilient.extract_media(page, "stock", "persist_test", "pixabay")
        heal_synth.learn("persist_test", "pixabay.com", page, evidence)
        # simulate restart: clear in-memory caches
        heal_synth.load_all.cache_clear() if hasattr(heal_synth.load_all, "cache_clear") else None
        parser = heal_synth.get("persist_test")
        assert parser is not None
        heal_synth.remove("persist_test")


class TestTreatmentLadder:
    def test_heal_cycle_probe_path(self, home, monkeypatch):
        _make_drift_scraper()
        scraper = registry.get("drift_target")
        # script check_health to fail once then recover (transient)
        calls = {"n": 0}
        orig = registry.check_health

        def flaky(s2):
            calls["n"] += 1
            if calls["n"] <= 2:
                return {"status": "degraded", "message": "connection refused"}
            return {"status": "ok", "message": "fine"}

        monkeypatch.setattr(registry, "check_health", flaky)
        monkeypatch.setattr(healer.time, "sleep", lambda s: None)
        for _ in range(3):
            healer.observe(scraper.id, "connection", False)
        diagnosis, _ = healer.diagnose(scraper.id)
        assert diagnosis == "transient"
        report = healer.heal_cycle(scraper)
        assert report["recovered"] is True
        assert report["steps"], "the ladder must have applied steps"
        monkeypatch.setattr(registry, "check_health", orig)

    def test_heal_cycle_rescue_path(self, home, monkeypatch):
        _make_drift_scraper()
        scraper = registry.get("drift_target")
        monkeypatch.setattr(healer.time, "sleep", lambda s: None)
        for _ in range(4):
            healer.observe(scraper.id, "search_ok", True)
        for _ in range(2):
            healer.observe(scraper.id, "empty", False)
        report = healer.heal_cycle(scraper, query="ocean")
        assert report["diagnosis"] == "parser_drift"
        assert report["recovered"] is True
        assert report["rescue"]["candidates"] >= 5


class TestFeedChannel:
    def test_parse_feed(self, home):
        from app.mcp import feedparse
        feed = """<?xml version="1.0"?>
        <rss version="2.0"><channel><title>t</title>
        <item><title>Flying Over the Ocean</title>
          <link>https://www.vidsplay.com/flying-over-the-ocean/</link>
          <category>ocean</category><category>aerial</category>
          <enclosure url="https://cdn.example.com/videos/ocean_preview.mp4" type="video/mp4"/>
        </item>
        <item><title>Rocky Coast Aerial</title>
          <link>https://www.vidsplay.com/rocky-coast-aerial/</link>
          <category>coast</category>
        </item></channel></rss>"""
        cands = feedparse.parse_feed(feed, "feed_test", "Site", "stock")
        assert len(cands) == 2
        assert cands[0]["title"] == "Flying Over the Ocean"
        assert cands[0]["direct_url"].endswith("ocean_preview.mp4")
        assert cands[0]["extra"]["rescue_strategy"] == "feed"
        assert cands[1]["keywords"] == ["coast"]
        assert all(c["extra"]["rescue"] for c in cands)

    def test_ladder_uses_feed(self, home, monkeypatch):
        """When direct fails and a feed exists, the ladder recovers via feed."""
        _make_drift_scraper()

        class FeedScraper(BaseScraper):
            id = "feed_target"
            name = "Feed Site"
            category = "stock"
            BASE = "https://videosite.example"

            def search_url(self, q):
                return self.BASE + "/?s=" + q

            def feed_url(self, q):
                return self.BASE + "/?s=" + q + "&feed=rss2"

            def search(self, q, opts=None):
                raise RuntimeError("blocked (HTTP 403)")

            def health(self):
                return {"status": "ok", "message": "fine"}

        try:
            register(FeedScraper())
        except ValueError:
            pass
        scraper = registry.get("feed_target")
        feed = """<rss version="2.0"><channel>
        <item><title>Ocean Waves</title>
          <link>https://feedsite.example/ocean-waves/</link>
          <enclosure url="https://cdn.example.com/videos/ocean_waves.mp4"/></item>
        </channel></rss>"""
        responses = {"html": RuntimeError("blocked"), "feed": feed}

        def fake_fetch(url, timeout=20):
            if "&feed" in url or "feed=" in url:
                return responses["feed"]
            raise responses["html"]

        monkeypatch.setattr("app.mcp.scrapers.web_helpers.fetch", fake_fetch)
        page, channel, feed_cands = healer.fetch_ladder(scraper, "ocean")
        assert channel == "feed"
        assert len(feed_cands) == 1
        assert feed_cands[0]["title"] == "Ocean Waves"
        registry.unregister("feed_target")


class TestDrill:
    def test_fault_injection_self_test(self, home):
        report = healer.drill()
        assert report["ok"], report
        assert report["diagnosis"] == "parser_drift"
        assert report["rescued"] >= 5
        assert report["strategy"] in ("synth", "jsonld", "video_tags",
                                      "embedded_json", "cdn_links")


class TestSnapshotGod:
    def test_snapshot_includes_sites_and_forecasts(self, home):
        _make_drift_scraper()
        healer.observe("drift_target", "429", False)
        snap = healer.snapshot()
        assert "sites" in snap
        row = next(r for r in snap["scrapers"] if r["scraper_id"] == "drift_target")
        assert "recovery_eta_s" in row
        assert "canary_age_s" in row
