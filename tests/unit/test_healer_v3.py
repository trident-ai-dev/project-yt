"""v3 predictive healer — integration of the estimation stack."""
from __future__ import annotations

import random

import pytest

from app.mcp import healer, registry
from app.mcp.base import BaseScraper
from app.mcp.registry import register


@pytest.fixture(autouse=True)
def fresh(home, monkeypatch):
    healer._STATE = None
    healer._ENGINE.update({"running": False, "probed": 0, "healed": 0,
                           "rescued": 0, "predictive_treatments": 0,
                           "probes_skipped_entropy": 0, "started_at": None,
                           "last_probe_at": None})
    healer._kalman.clear(); healer._cusum.clear(); healer._holt.clear()
    healer._markov.clear(); healer._latency.clear(); healer._storm.clear()
    healer._weibull = healer.heal_math.WeibullRecovery()
    healer._save_dirty["ts"] = 0.0
    healer._SAVE_THROTTLE_S = 0.0
    healer.STORM_GUARD_ON = False
    yield
    healer._STATE = None
    registry.unregister("v3_target")


def _make_target():
    class S(BaseScraper):
        id = "v3_target"
        name = "V3 Target"
        category = "stock"
        BASE = "https://v3site.example"

        def search_url(self, q):
            return self.BASE + "/?q=" + q

        def search(self, q, opts=None):
            return [{"candidate_id": "c1", "title": "ok",
                     "direct_url": "https://v3site.example/v.mp4",
                     "type": "video", "duration": 5}]

        def health(self):
            return {"status": "ok", "message": "fine"}

    try:
        register(S())
    except ValueError:
        pass
    return registry.get("v3_target")


class TestKalmanHealth:
    def test_health_is_kalman_estimate(self, home):
        _make_target()
        for _ in range(20):
            healer.observe("v3_target", "search_ok", True)
        rec = healer._scraper_state("v3_target")
        assert rec["health"] > 0.9
        assert rec["kalman"]["p"] < 0.25        # uncertainty shrank
        # failure burst moves the Kalman estimate
        for _ in range(8):
            healer.observe("v3_target", "timeout", False)
        rec = healer._scraper_state("v3_target")
        assert rec["health"] < 0.5

    def test_kalman_persists_across_restart(self, home):
        _make_target()
        for _ in range(15):
            healer.observe("v3_target", "search_ok", True)
        before = healer._scraper_state("v3_target")["health"]
        # simulated restart: wipe runtime estimators, reload from disk
        healer.flush()                      # crash-safe checkpoint
        healer._kalman.clear()
        healer._STATE = None
        rec = healer._scraper_state("v3_target")
        assert rec["health"] == pytest.approx(before, abs=0.01)


class TestPredictiveTreatment:
    def test_holt_trend_triggers_predictive_flag(self, home, monkeypatch):
        """A rising failure-rate trend must trigger PRE-failure treatment
        even while the scraper still counts as healthy."""
        _make_target()
        for _ in range(6):
            healer.observe("v3_target", "search_ok", True)
        # accelerating failures (healthy status not yet degraded)
        for _ in range(6):
            healer.observe("v3_target", "timeout", False)
        rec = healer._scraper_state("v3_target")
        assert rec["predictive_flags"], "rising trend must flag pre-failure"
        assert healer._ENGINE["predictive_treatments"] >= 1
        assert any(h["diagnosis"] == "predictive" for h in healer.snapshot()["history"])


class TestEntropyGating:
    def test_skips_probes_when_certain(self, home, monkeypatch):
        _make_target()
        # make the healer very certain about parser_drift
        for _ in range(6):
            healer.observe("v3_target", "search_ok", True)
        for _ in range(5):
            healer.observe("v3_target", "empty", False)
        rec = healer._scraper_state("v3_target")
        assert rec["top"] == "parser_drift"
        assert healer.belief_entropy("v3_target") < 0.6
        # probe_all with the scraper due → entropy gate skips it
        rec["next_probe"] = 0
        healer._save()
        # enable the scraper so it is eligible
        from app.mcp import set_enabled
        set_enabled("v3_target", True)
        before = healer._ENGINE["probes_skipped_entropy"]
        healer.probe_all(force=False)
        assert healer._ENGINE["probes_skipped_entropy"] >= before + 1

    def test_probes_when_uncertain(self, home, monkeypatch):
        _make_target()
        # mixed signals → high entropy
        for kind in ("timeout", "empty", "challenge"):
            healer.observe("v3_target", kind, False)
        ent = healer.belief_entropy("v3_target")
        assert ent >= 0.6
        from app.mcp import set_enabled
        set_enabled("v3_target", True)
        rec = healer._scraper_state("v3_target")
        rec["next_probe"] = 0
        healer._save()
        monkeypatch.setattr(registry, "check_health",
                            lambda s: {"status": "ok", "message": "fine"})
        result = healer.probe_all(force=False)
        assert result["probed"] >= 1


class TestBanditLearning:
    def test_treatment_win_rates_learned(self, home):
        _make_target()
        healer.record_treatment_outcome("v3_target", "cooldown_backoff", True)
        healer.record_treatment_outcome("v3_target", "cooldown_backoff", True)
        healer.record_treatment_outcome("v3_target", "cooldown_backoff", False)
        healer.record_treatment_outcome("v3_target", "retry_probe", False)
        snap = healer.snapshot()
        bandit = snap["bandit"]
        assert bandit["cooldown_backoff"]["win_rate"] > bandit["retry_probe"]["win_rate"]

    def test_thompson_picks_learned_winner(self, home):
        _make_target()
        rng = random.Random(9)
        for _ in range(20):
            healer._bandit.reward("site_cooldown", rng.random() < 0.7)
            healer._bandit.reward("retry_probe", rng.random() < 0.3)
        for _ in range(5):
            healer.observe("v3_target", "429", False)
        actions = []
        for _ in range(40):
            actions.append(healer.treat("v3_target", "rate_limit")["treatment"])
        assert actions.count("site_cooldown") > actions.count("retry_probe")


class TestHazardETA:
    def test_recovery_samples_recorded_and_used(self, home, monkeypatch):
        _make_target()
        # simulate known recovery: fails, then recovers after ~90s
        t0 = 1000.0
        clock = [t0]
        monkeypatch.setattr(healer.time, "time", lambda: clock[0])
        healer.observe("v3_target", "429", False)
        healer.observe("v3_target", "429", False)
        clock[0] += 90                     # 90s outage…
        healer.observe("v3_target", "search_ok", True)   # …then recovery
        healer.observe("v3_target", "search_ok", True)   # (hysteresis: 2 oks)
        healer.observe("v3_target", "429", False)
        clock[0] += 95
        healer.observe("v3_target", "search_ok", True)
        healer.observe("v3_target", "search_ok", True)
        snap = healer.snapshot()
        hazard = snap.get("hazard", {})
        assert "rate_limit" in hazard, "recovery times must be learned"
        fit = hazard["rate_limit"]
        assert 60 <= fit["median_s"] <= 120
        eta = healer.recovery_eta("v3_target")
        assert eta > 0


class TestMarkovForecast:
    def test_forecast_reflects_state_history(self, home):
        m_good = healer._markov_for("hist_good")
        for _ in range(30):
            m_good.update("ok")
        p_good = m_good.predict(5)["p_fail"]
        m_bad = healer._markov_for("hist_bad")
        for _ in range(30):
            m_bad.update("broken")
        p_bad = m_bad.predict(5)["p_fail"]
        assert p_bad > p_good
        _make_target()
        healer.observe("v3_target", "search_ok", True)
        snap = healer.snapshot()
        row = next(r for r in snap["scrapers"] if r["scraper_id"] == "v3_target")
        assert row["markov_30m"] is not None


class TestSnapshotV3:
    def test_snapshot_exposes_estimators(self, home):
        _make_target()
        healer.observe("v3_target", "search_ok", True)
        healer.observe("v3_target", "timeout", False)
        snap = healer.snapshot()
        row = next(r for r in snap["scrapers"] if r["scraper_id"] == "v3_target")
        for key in ("health", "belief_entropy", "holt_trend", "cusum",
                    "markov_30m", "recovery_eta_s", "kalman_gain"):
            assert key in row, f"missing {key}"
        assert "bandit" in snap and "hazard" in snap
        assert snap["engine"]["predictive_treatments"] >= 0
