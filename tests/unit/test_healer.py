"""Self-Healing Engine tests — the mathematics, the diagnosis model and
the full heal cycle (spec: healer must act ABOVE all scrapers)."""
from __future__ import annotations

import time

import pytest

from app.mcp import healer
from app.mcp import registry
from app.mcp.base import BaseScraper
from app.mcp.registry import register


def _ensure_registered(scraper) -> None:
    try:
        register(scraper)
    except ValueError:
        pass  # already registered from an earlier test — reuse it


@pytest.fixture(autouse=True)
def fresh_healer(home, monkeypatch):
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
    yield
    healer._STATE = None
    registry.unregister("heal_test_drift")


class TestHealthMath:
    def test_kalman_converges(self, home):
        """v3: health is a Kalman estimate — rises on success, converges."""
        healer.observe("s", "search_ok", True)
        assert healer._scraper_state("s")["health"] > 0.5
        for _ in range(20):
            healer.observe("s", "search_ok", True)
        assert healer._scraper_state("s")["health"] > 0.95
        # uncertainty shrank (persisted)
        assert healer._scraper_state("s")["kalman"]["p"] < 0.05

    def test_ema_drops_on_failure(self, home):
        for _ in range(10):
            healer.observe("s", "search_ok", True)
        before = healer._scraper_state("s")["health"]
        healer.observe("s", "timeout", False)
        after = healer._scraper_state("s")["health"]
        assert after < before

    def test_half_life_decay(self, home, monkeypatch):
        """Error mass halves after one half-life (radioactive model)."""
        fake_now = [1000.0]
        monkeypatch.setattr(healer.time, "time", lambda: fake_now[0])
        healer.observe("s", "timeout", False)      # mass = 1 at t=1000
        rec = healer._scraper_state("s")
        assert rec["_masses"]["transient"] == pytest.approx(1.0, abs=0.01)
        fake_now[0] += healer.HALF_LIVES["transient"]
        healer._recompute_beliefs(rec)
        assert rec["_masses"]["transient"] == pytest.approx(0.5, abs=0.02)

    def test_beliefs_normalize_to_one(self, home):
        healer.observe("s", "timeout", False)
        healer.observe("s", "429", False)
        healer.observe("s", "empty", False)
        beliefs = healer._scraper_state("s")["beliefs"]
        assert beliefs
        assert sum(beliefs.values()) == pytest.approx(1.0, abs=0.01)


class TestDiagnosis:
    def test_rate_limit_diagnosis(self, home):
        for _ in range(3):
            healer.observe("s", "429", False)
        top, beliefs = healer.diagnose("s")
        assert top == "rate_limit"
        assert beliefs["rate_limit"] == max(beliefs.values())

    def test_parser_drift_diagnosis(self, home):
        # healthy history first, then empties
        for _ in range(5):
            healer.observe("s", "search_ok", True)
        for _ in range(3):
            healer.observe("s", "empty", False)
        top, _ = healer.diagnose("s")
        assert top == "parser_drift"

    def test_blocked_diagnosis(self, home):
        for _ in range(3):
            healer.observe("s", "challenge", False)
        top, _ = healer.diagnose("s")
        assert top == "blocked"

    def test_no_diagnosis_when_healthy(self, home):
        for _ in range(6):
            healer.observe("s", "search_ok", True)
        assert healer.diagnose("s")[0] is None

    def test_classify_error_kinds(self, home):
        assert healer.classify_error("429 Too Many Requests") == "rate_limit"
        assert healer.classify_error("Just a moment… challenge") == "blocked"
        assert healer.classify_error("timed out after 20s") == "transient"
        assert healer.classify_error("server error (HTTP 503)") == "site_down"


class TestTreatments:
    def test_rate_limit_treatment_schedules_work(self, home):
        """v3: treatments are Thompson-sampled arms — EVERY rate-limit arm
        must either set a cooldown or schedule a future probe."""
        for _ in range(3):
            healer.observe("s", "429", False)
        rec = healer._scraper_state("s")
        action = healer.treat("s", "rate_limit")
        now = time.time()
        assert action["treatment"] in healer.TREATMENT_ARMS["rate_limit"]
        assert rec["cooldown_until"] > now or rec["next_probe"] > now
        assert rec["treatment_path"][-1]["treatment"] == action["treatment"]

    def test_cooldown_capped(self, home):
        """When the bandit picks the cooldown arm, the cap holds."""
        healer._bandit.reward("cooldown_backoff", True)
        healer._bandit.reward("cooldown_backoff", True)
        healer._bandit.reward("cooldown_backoff", True)
        rec = healer._scraper_state("s")
        rec["consecutive_fails"] = 40
        for _ in range(10):
            action = healer.treat("s", "rate_limit")
            if action["treatment"] == "cooldown_backoff":
                break
        assert rec["cooldown_until"] <= time.time() + healer.COOLDOWN_CAP + 5

    def test_site_down_schedules_reprobe(self, home):
        """v3: every site_down arm schedules a future probe."""
        for _ in range(3):
            healer.observe("s", "503", False)
        for _ in range(5):
            action = healer.treat("s", "site_down")
            assert action["treatment"] in healer.TREATMENT_ARMS["site_down"]
            rec = healer._scraper_state("s")
            assert rec["next_probe"] > time.time()

    def test_hysteresis_requires_sustained_oks(self, home):
        """v3: recovery needs the Kalman health back above threshold —
        a couple of oks is not enough after a hard failure streak."""
        for _ in range(4):
            healer.observe("s", "challenge", False)
        rec = healer._scraper_state("s")
        assert rec["status"] == "degraded"
        healer.observe("s", "search_ok", True)         # only 1 ok → still degraded
        assert rec["status"] == "degraded"
        for _ in range(8):                             # sustained recovery
            healer.observe("s", "search_ok", True)
        assert rec["status"] == "ok"
        assert rec["heals_total"] >= 1

    def test_ledger_records_history(self, home):
        healer.treat("s", "site_down")
        hist = healer.snapshot()["history"]
        assert hist and hist[0]["scraper"] == "s"


class _BrokenThenEmptyScraper(BaseScraper):
    id = "heal_test_drift"
    name = "Heal Test Drift"
    category = "stock"
    mode = "empty"

    def search_url(self, query):
        return "https://example.invalid/search?q=" + query

    def search(self, query, opts=None):
        if self.mode == "results":
            return [{"candidate_id": "ok1", "title": "working",
                     "direct_url": "https://example.invalid/v.mp4",
                     "type": "video", "duration": 5}]
        return []

    def health(self):
        return {"status": "ok", "message": "fine"}


class TestRescueCycle:
    def test_parser_rescue_full_cycle(self, home, monkeypatch):
        """Drift → diagnosis → generic-extraction rescue → candidates recovered,
        with a REAL captured page (pixabay fixture) standing in for the site."""
        _ensure_registered(_BrokenThenEmptyScraper())
        fixture = open("tests/fixtures/pixabay_videos_search.html",
                       encoding="utf-8").read()

        def fake_fetch(url, timeout=20):
            return fixture

        monkeypatch.setattr("app.mcp.scrapers.web_helpers.fetch", fake_fetch)
        scraper = registry.get("heal_test_drift")

        # healthy history
        scraper.mode = "results"
        for _ in range(4):
            healer.observe(scraper.id, "search_ok", True)
        # site markup changes → parser now returns empty
        scraper.mode = "empty"
        for _ in range(2):
            healer.observe(scraper.id, "empty", False)
        assert healer.diagnose(scraper.id)[0] == "parser_drift"

        # the rescue path used by the registry search wrapper
        rescued = healer.rescue_empty(scraper, "ocean")
        assert len(rescued) >= 5
        assert all(r["extra"]["rescue"] for r in rescued)
        assert all(r["scraper_id"] == "heal_test_drift" for r in rescued)
        rec = healer._scraper_state(scraper.id)
        assert rec["rescues_total"] == 1
        assert rec["rescue_strategy"] is not None
        snap = healer.snapshot()
        assert snap["engine"]["rescued"] >= 1
        assert any(h["diagnosis"] == "parser_drift" for h in snap["history"])

    def test_rescue_needs_prior_success(self, home, monkeypatch):
        """A scraper that NEVER worked is not 'drifted' — no rescue hammering."""
        _ensure_registered(_BrokenThenEmptyScraper())
        scraper = registry.get("heal_test_drift")
        scraper.mode = "empty"
        assert healer.rescue_empty(scraper, "x") == []

    def test_parallel_search_rescues_via_registry(self, home, monkeypatch):
        """The REAL integration: registry.parallel_search heals mid-search."""
        _ensure_registered(_BrokenThenEmptyScraper())
        fixture = open("tests/fixtures/pixabay_videos_search.html",
                       encoding="utf-8").read()
        monkeypatch.setattr("app.mcp.scrapers.web_helpers.fetch",
                            lambda url, timeout=20: fixture)
        scraper = registry.get("heal_test_drift")
        for _ in range(4):
            healer.observe(scraper.id, "search_ok", True)
        scraper.mode = "empty"
        res = registry.parallel_search("stock", ["ocean waves"],
                                       {"timeout_s": 15}, max_per_scraper=12)
        assert "heal_test_drift" in res["searched"]
        assert len(res["candidates"]) >= 5
        assert any(c.get("extra", {}).get("rescue") for c in res["candidates"])
        # scraper health reflects the heal
        from app.config import load
        slot = load()["scrapers"]["stock"]["health"].get("heal_test_drift", {})
        assert "self-healed" in slot.get("message", "")


class TestEngine:
    def test_probe_all_with_registered_scrapers(self, home, monkeypatch):
        _ensure_registered(_BrokenThenEmptyScraper())
        monkeypatch.setattr("app.mcp.scrapers.web_helpers.fetch",
                            lambda url, timeout=20:
                            open("tests/fixtures/pixabay_videos_search.html",
                                 encoding="utf-8").read())
        result = healer.probe_all(force=True)
        assert result["probed"] >= 1
        assert any(r["scraper_id"] == "heal_test_drift" for r in result["results"])

    def test_snapshot_shape(self, home):
        healer.observe("s", "search_ok", True)
        snap = healer.snapshot()
        assert {"engine", "scrapers", "history"} <= set(snap)
        row = next(r for r in snap["scrapers"] if r["scraper_id"] == "s")
        assert 0 <= row["health"] <= 1

    def test_reset_clears_state(self, home):
        healer.observe("s", "timeout", False)
        healer.reset("s")
        assert "s" not in healer.snapshot()["scrapers"]
