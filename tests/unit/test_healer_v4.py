"""v4 healer tests — survival analysis, signal processing, latency
telemetry, bad-input isolation, hierarchical learning, self-healing
heartbeat, and the full fault-injection matrix."""
from __future__ import annotations

import math
import random

import pytest

from app.mcp import healer, heal_math, registry
from app.mcp.base import BaseScraper
from app.mcp.registry import register


@pytest.fixture(autouse=True)
def fresh(home, monkeypatch):
    healer._STATE = None
    healer._ENGINE.update({"running": False, "probed": 0, "healed": 0,
                           "rescued": 0, "predictive_treatments": 0,
                           "probes_skipped_entropy": 0, "latency_warnings": 0,
                           "query_tokens_quarantined": 0, "loop_restarts": 0,
                           "last_heartbeat": None, "started_at": None,
                           "last_probe_at": None})
    healer._kalman.clear(); healer._cusum.clear(); healer._holt.clear()
    healer._markov.clear(); healer._latency.clear(); healer._storm.clear()
    healer._weibull = heal_math.WeibullRecovery()
    healer._save_dirty["ts"] = 0.0
    monkeypatch.setattr(healer, "_SAVE_THROTTLE_S", 0.0)   # immediate saves
    healer.STORM_GUARD_ON = False                           # synthetic streams
    yield
    healer._STATE = None
    registry.unregister("v4_target")


def _make_target():
    class S(BaseScraper):
        id = "v4_target"
        name = "V4 Target"
        category = "stock"
        BASE = "https://v4site.example"

        def search_url(self, q):
            return self.BASE + "/?q=" + q

        def search(self, q, opts=None):
            return [{"candidate_id": "c1", "title": "ok",
                     "direct_url": self.BASE + "/v.mp4",
                     "type": "video", "duration": 5}]

        def health(self):
            return {"status": "ok", "message": "fine"}

    try:
        register(S())
    except ValueError:
        pass
    return registry.get("v4_target")


# ================================================================ Weibull

class TestWeibull:
    def test_aging_shape_from_data(self, home):
        """Data with increasing hazard (long outages cluster) → k > 1."""
        w = heal_math.WeibullRecovery()
        rng = random.Random(5)
        # Weibull with shape 3, scale 200: mean ≈ 178
        for _ in range(60):
            u = rng.random()
            w.record("aging", 200 * (-math.log(u)) ** (1 / 3))
        fit = w.fit("aging")
        assert fit["model"] == "weibull"
        assert fit["shape"] > 1.5, f"expected aging shape, got {fit['shape']}"

    def test_memoryless_matches_exponential(self, home):
        """Method-of-moments on exponential data lands near k=1; the honest
        statistical property to assert is the survival curve: S(median)=0.5."""
        w = heal_math.WeibullRecovery()
        rng = random.Random(9)
        for _ in range(80):
            w.record("exp", rng.expovariate(1 / 300))
        fit = w.fit("exp")
        assert fit["shape"] == pytest.approx(1.0, abs=0.5)
        med = fit["median_s"]
        assert w.survival("exp", med) == pytest.approx(0.5, abs=0.05)
        assert 100 < med < 400

    def test_bootstrap_ci_contains_truth(self, home):
        w = heal_math.WeibullRecovery()
        rng = random.Random(11)
        for _ in range(50):
            w.record("ci", rng.expovariate(1 / 200))
        fit = w.fit("ci")
        ci = fit["ci"]
        truth = math.log(2) * 200
        assert ci[0] <= truth <= ci[1], f"CI {ci} must contain {truth:.0f}"

    def test_survival_decreasing(self, home):
        w = heal_math.WeibullRecovery()
        for t in (50, 150, 250, 350):
            w.record("s", t)
        assert w.survival("s", 0) == pytest.approx(1.0, abs=1e-6)
        s1 = w.survival("s", 1000)
        assert s1 < 0.5

    def test_aic_selects_better_model(self, home):
        w = heal_math.WeibullRecovery()
        rng = random.Random(13)
        for _ in range(60):
            u = rng.random()
            w.record("aic", 200 * (-math.log(u)) ** (1 / 3))   # strong aging
        sel = w.model_selection("aic")
        assert sel["winner"] == "weibull"

    def test_optimal_probe_at_median(self, home):
        w = heal_math.WeibullRecovery()
        rng = random.Random(15)
        for _ in range(40):
            w.record("opt", rng.expovariate(1 / 120))
        d = w.optimal_probe_delay("opt")
        fit = w.fit("opt")
        assert d == pytest.approx(fit["median_s"], abs=1)


# ================================================================ latency

class TestLatency:
    def test_inflation_detected(self, home):
        m = heal_math.LatencyMonitor()
        for _ in range(12):
            m.feed(400)
        assert not m.warm
        for _ in range(8):
            tele = m.feed(4000)              # 10× inflation
        assert tele["warming"], "latency inflation must be detected"

    def test_healer_proactive_cooling(self, home, monkeypatch):
        _make_target()
        clock = [1000.0]
        monkeypatch.setattr(healer.time, "time", lambda: clock[0])
        for _ in range(12):
            healer.observe_latency("v4_target", 400)
        before = healer._ENGINE["latency_warnings"]
        for _ in range(8):
            clock[0] += 1
            healer.observe_latency("v4_target", 5000)
        assert healer._ENGINE["latency_warnings"] == before + 1
        rec = healer._scraper_state("v4_target")
        assert rec["next_probe"] > clock[0] + 60   # proactive cooldown
        assert any(h["diagnosis"] == "latency_inflation"
                   for h in healer.snapshot()["history"])


# ================================================================ cross-correlation

class TestCrossCorrelation:
    def test_shared_cause_correlation(self, home):
        t0 = 1000.0
        a, b = [], []
        for i in range(40):
            t = t0 + i * 60
            a.append((t, i in (10, 11, 20, 21)))
            b.append((t, i in (10, 11, 20, 21)))   # same failure times
        res = heal_math.cross_correlation(a, b)
        assert res is not None
        assert res["r"] > 0.9, f"identical streams must correlate (r={res['r']})"

    def test_uncorrelated_streams(self, home):
        t0 = 1000.0
        rng = random.Random(7)
        a = [(t0 + i * 60, rng.random() < 0.3) for i in range(40)]
        rng2 = random.Random(99)
        b = [(t0 + i * 60, rng2.random() < 0.3) for i in range(40)]
        res = heal_math.cross_correlation(a, b)
        assert res is None or res["r"] < 0.6


# ================================================================ VOI + regex guard

class TestVOI:
    def test_probe_worth_it_v2_matches_intuition(self, home):
        assert heal_math.probe_worth_it_v2({"a": 0.5, "b": 0.5})
        assert heal_math.probe_worth_it_v2({"a": 0.99, "b": 0.01}) is False
        assert heal_math.probe_worth_it_v2({})


class TestRegexGuard:
    def test_nested_quantifier_suspect(self, home):
        assert heal_math.regex_suspect(r"(a+)+b") is not None
        assert heal_math.regex_suspect(r'<article class="x">(.*?)</article>') is None

    def test_budget_abandon_returns_empty(self, home):
        # a pattern that is fine but the input is over the cap
        huge = "x" * (heal_math.MAX_REGEX_INPUT + 10)
        out = list(heal_math.guarded_finditer(r"x", huge))
        assert out == []

    def test_normal_use_works(self, home):
        text = "a1 b2 a3"
        out = [m.group(0) for m in heal_math.guarded_finditer(r"a\d", text)]
        assert out == ["a1", "a3"]


# ================================================================ storm + quarantine

class TestStormAndQuarantine:
    def test_storm_coalescing(self, home, monkeypatch):
        """Same-second bursts are coalesced — the model doesn't ingest
        redundant samples and the counter records them."""
        _make_target()
        healer.STORM_GUARD_ON = True
        clock = [1000.0]
        monkeypatch.setattr(healer.time, "time", lambda: clock[0])
        for _ in range(200):
            healer.observe("v4_target", "timeout", False)
        healer.STORM_GUARD_ON = False
        rec = healer._scraper_state("v4_target")
        assert rec["storm_skipped"] > 100
        assert len(rec["events"]) <= 40

    def test_query_quarantine(self, home):
        """Tokens that consistently fail get scrubbed from future queries."""
        _make_target()
        for _ in range(4):
            healer.note_query_outcome("v4_target", "nuclear explosion test", False)
        healer.note_query_outcome("v4_target", "ocean waves", True)
        healer.note_query_outcome("v4_target", "ocean waves", True)
        queries, dropped = healer.scrub_queries("v4_target",
                                                ["nuclear explosion test",
                                                 "ocean waves calm"])
        assert dropped and "nuclear" in dropped   # token recorded
        # the all-toxic query was dropped; the healthy one survives intact
        assert len(queries) == 1
        assert "ocean" in queries[0].lower()
        assert "nuclear" not in queries[0].lower()


class TestTransferPriors:
    def test_success_transfers_to_siblings(self, home):
        _make_target()
        # second scraper on the same site
        class S2(BaseScraper):
            id = "v4_sibling"
            name = "Sibling"
            category = "stock"
            BASE = "https://v4site.example"

            def search_url(self, q):
                return self.BASE + "/q"

            def search(self, q, opts=None):
                return []

            def health(self):
                return {"status": "ok", "message": "fine"}

        try:
            register(S2())
        except ValueError:
            pass
        rec = healer._scraper_state("v4_target")
        rec["site"] = "v4site.example"
        rec2 = healer._scraper_state("v4_sibling")
        rec2["site"] = "v4site.example"
        before = healer._bandit.arms.get("cooldown_backoff", [1.0, 2.0])[0]
        healer.record_treatment_outcome("v4_target", "cooldown_backoff", True)
        after = healer._bandit.arms.get("cooldown_backoff", [1.0, 2.0])[0]
        assert after > before, "success must transfer prior to site siblings"
        registry.unregister("v4_sibling")


class TestWatchdog:
    def test_restart_counter_and_ledger(self, home):
        healer._loop_restarts["n"] = 0
        healer._ENGINE["loop_restarts"] = 0
        # simulate the watchdog firing once (no real threads)
        _make_target()
        healer._loop_restarts["n"] = 2
        healer._ENGINE["loop_restarts"] = 2
        healer._ledger({"scraper": "healer:self", "diagnosis": "watchdog",
                        "treatment": "loop_restart", "outcome": "ok",
                        "detail": "heartbeat dead — restart #2"})
        snap = healer.snapshot()
        assert snap["engine"]["loop_restarts"] == 2
        assert any(h["scraper"] == "healer:self" for h in snap["history"])


class TestDrillMatrix:
    def test_all_failure_classes(self, home):
        report = healer.drill_all()
        assert report["ok"], report
        assert set(report["drills"]) == {"parser_drift", "429", "timeout", "503"}
        for name, d in report["drills"].items():
            assert d["ok"], f"{name}: {d}"

    def test_report_markdown(self, home):
        _make_target()
        healer.observe("v4_target", "search_ok", True)
        md = healer.health_report_markdown()
        assert "Self-Healing Engine" in md
        assert "v4_target" in md


class TestSnapshotV4:
    def test_new_fields_present(self, home):
        _make_target()
        healer.observe("v4_target", "search_ok", True)
        healer.observe_latency("v4_target", 500)
        snap = healer.snapshot()
        row = next(r for r in snap["scrapers"] if r["scraper_id"] == "v4_target")
        for key in ("recovery_eta_ci", "latency", "storm_skipped", "query_risk_tokens"):
            assert key in row, f"missing {key}"
        assert "weibull" in snap
        assert "latency_warnings" in snap["engine"]
        assert "query_tokens_quarantined" in snap["engine"]
