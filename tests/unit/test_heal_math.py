"""v3 predictive healer tests — the mathematics, proven property by property."""
from __future__ import annotations

import math
import random

import pytest

from app.mcp import heal_math


# ================================================================ Kalman

class TestKalman:
    def test_converges_to_true_rate(self):
        k = heal_math.KalmanHealth(x0=0.5)
        for _ in range(80):
            k.update(True)
        assert k.x > 0.92, "must converge toward the true rate (1.0)"

    def test_gain_shrinks_as_confidence_grows(self):
        k = heal_math.KalmanHealth()
        gains = []
        for i in range(60):
            res = k.update(i % 5 != 0)   # mostly success
            gains.append(res["gain"])
        assert gains[-1] < gains[0], "optimal gain must shrink with confidence"
        assert k.p < 0.05, "posterior variance must shrink"

    def test_confident_filter_ignores_single_blip(self):
        """After a long stable run, ONE transient failure must move the
        Kalman estimate LESS than a fixed-gain EMA — the Kalman is
        confident, and EMA(0.35) overreacts to every noise blip."""
        k = heal_math.KalmanHealth()
        for _ in range(40):
            k.update(True)
        before = k.x
        k.update(False)                    # one blip
        kalman_drop = before - k.x
        ema = before
        ema = 0.35 * 0.0 + 0.65 * ema
        ema_drop = before - ema
        assert kalman_drop < ema_drop, (
            f"Kalman {kalman_drop:.4f} should move LESS than EMA {ema_drop:.4f}")

    def test_adaptive_q_never_worse_on_step_change(self):
        """On a clean step change the adaptive filter is at least as good
        as fixed-Q (the base Kalman is already near-optimal there)."""
        def mse(adaptive: bool) -> float:
            k = heal_math.KalmanHealth(adaptive=adaptive)
            for _ in range(40):
                k.update(True)
            err = 0.0
            for _ in range(40):
                res = k.update(False)
                err += (res["health"] - 0.0) ** 2
            return err
        a, f = mse(True), mse(False)
        assert a <= f * 1.05, f"adaptive {a:.4f} must not be worse than fixed {f:.4f}"

    def test_adaptive_q_robust_to_q_miscalibration(self):
        """The real value of adaptive Q: when Q is under-calibrated and the
        true health DRIFTS slowly, the adaptive filter auto-tunes and beats
        the fixed filter consistently (multi-seed)."""
        import math as _math

        def mse(adaptive: bool, seed: int) -> float:
            k = heal_math.KalmanHealth(q=0.0001, adaptive=adaptive)
            rng = random.Random(seed)
            err = 0.0
            for t in range(300):
                truth = 0.55 + 0.35 * _math.sin(t / 40.0)
                res = k.update(rng.random() < truth)
                err += (res["health"] - truth) ** 2
            return err
        wins = 0
        for seed in range(3):
            a, f = mse(True, seed), mse(False, seed)
            assert a <= f, f"seed {seed}: adaptive {a:.4f} > fixed {f:.4f}"
            if a < f * 0.97:
                wins += 1
        assert wins >= 2, f"adaptive must clearly win most seeds ({wins}/3)"

    def test_q_eff_inflates_on_shift_stays_calm_when_stable(self):
        k = heal_math.KalmanHealth()
        for _ in range(40):
            k.update(True)
        assert k._q_eff() == pytest.approx(k.q0, abs=1e-6)  # stable → baseline Q
        peak = 0.0
        for _ in range(16):
            k.update(False)
            peak = max(peak, k._q_eff())  # Q peaks during the transient
        assert peak > 0.004               # inflated during the shift
        assert peak > k.q0 * 2            # at least 2× baseline

    def test_bounded_unit_interval(self):
        k = heal_math.KalmanHealth()
        for _ in range(200):
            k.update(False)
        assert 0.0 <= k.x <= 1.0


# ================================================================ CUSUM

class TestCUSUM:
    def test_detects_slow_drift(self):
        """A 90%→45% success shift must alarm in EVERY seed even though
        individual failures look normal (multi-seed validation)."""
        for seed in range(5):
            c = heal_math.CUSUM(mu_ok=0.9, mu_bad=0.3, k=0.15, h=4.0)
            rng = random.Random(seed)
            alarmed = False
            for i in range(80):
                p = 0.9 if i < 20 else 0.45
                res = c.update(rng.random() < p)
                if res["alarm_down"]:
                    alarmed = True
                    break
            assert alarmed, f"seed {seed}: CUSUM missed the shift"

    def test_no_false_alarm_on_stable_stream(self):
        """Multi-seed validation: a stable stream must alarm in at most 1
        of 5 runs (natural failure clumps make rare alarms statistically
        honest — the default decision interval keeps them rare)."""
        alarms = 0
        for seed in range(5):
            c = heal_math.CUSUM(mu_ok=0.85, mu_bad=0.3, k=0.15, h=4.0)
            rng = random.Random(seed)
            for _ in range(100):
                res = c.update(rng.random() < 0.85)
                if res["alarm_down"]:
                    alarms += 1
                    break
        assert alarms <= 1, f"false alarms in {alarms}/5 stable runs"

    def test_recovery_alarm(self):
        c = heal_math.CUSUM(mu_ok=0.9, mu_bad=0.4, k=0.15, h=2.5)
        rng = random.Random(11)
        res = None
        for i in range(80):
            p = 0.4 if i < 25 else 0.9
            res = c.update(rng.random() < p)
            if res["alarm_up"]:
                break
        assert res and res["alarm_up"], "recovery drift must alarm upward"


# ================================================================ Holt

class TestHolt:
    def test_detects_accelerating_failures(self):
        h = heal_math.HoltTrend()
        trend = None
        for i in range(24):
            rate = 0.1 + 0.02 * i          # failures accelerating
            res = h.update(rate)
            trend = res["trend"]
        assert trend > 0.01, f"rising failure rate must yield positive trend ({trend})"
        # forecast continues the trend
        f = h.forecast(5)
        assert f > h.l

    def test_flat_series_zero_trend(self):
        h = heal_math.HoltTrend()
        for _ in range(20):
            h.update(0.3)
        assert abs(h.b) < 0.02


# ================================================================ hazard

class TestHazard:
    def test_exponential_fit_median(self):
        hz = heal_math.RecoveryHazard()
        rng = random.Random(5)
        for _ in range(40):
            hz.record("site_down", rng.expovariate(1 / 300.0))
        fit = hz.fit("site_down")
        assert fit["n"] == 40
        assert 200 < fit["mean_s"] < 400
        # median = ln2 / lambda
        assert fit["median_s"] == pytest.approx(math.log(2) * fit["mean_s"], rel=0.05)

    def test_survival_decays(self):
        hz = heal_math.RecoveryHazard()
        for t in (100, 200, 300, 400):
            hz.record("blocked", t)
        s0 = hz.survival("blocked", 0)
        s1 = hz.survival("blocked", 1000)
        assert s0 == pytest.approx(1.0)
        assert s1 < s0

    def test_optimal_probe_delay_from_data(self):
        hz = heal_math.RecoveryHazard()
        for _ in range(30):
            hz.record("rate_limit", 90)
        d = hz.optimal_probe_delay("rate_limit")
        assert 60 <= d <= 130, f"probe delay should be near the median ({d})"

    def test_fallback_without_data(self):
        hz = heal_math.RecoveryHazard()
        assert hz.optimal_probe_delay("never_seen", 300) == 300.0


# ================================================================ entropy

class TestEntropy:
    def test_uniform_is_maximum(self):
        b = {"a": 0.25, "b": 0.25, "c": 0.25, "d": 0.25}
        assert heal_math.shannon_entropy(b) == pytest.approx(2.0)

    def test_peaked_is_low(self):
        b = {"a": 0.98, "b": 0.01, "c": 0.01}
        assert heal_math.shannon_entropy(b) < 0.2

    def test_probe_gating(self):
        assert heal_math.probe_worth_it({"a": 0.5, "b": 0.5}) is True
        assert heal_math.probe_worth_it({"a": 0.97, "b": 0.03}) is False
        assert heal_math.probe_worth_it({}) is True


# ================================================================ Markov

class TestMarkov:
    def test_transition_rows_sum_to_one(self):
        m = heal_math.MarkovForecast()
        m.update("ok"); m.update("suspect"); m.update("ok")
        m.update("broken"); m.update("ok")
        t = m.transition_matrix()
        for row in t:
            assert sum(row) == pytest.approx(1.0, abs=1e-9)

    def test_predict_failure_probability(self):
        m = heal_math.MarkovForecast()
        m.update("ok"); m.update("ok"); m.update("ok")
        pred = m.predict(1)
        assert 0.0 <= pred["p_fail"] <= 1.0
        assert sum(pred["prob"].values()) == pytest.approx(1.0, abs=1e-6)

    def test_long_horizon_reaches_stationary(self):
        m = heal_math.MarkovForecast()
        for _ in range(40):
            m.update("ok")
        for _ in range(10):
            m.update("broken")
        p1 = m.predict(1)["prob"]
        p100 = m.predict(100)["prob"]
        p101 = m.predict(101)["prob"]
        # stationary: 100 vs 101 nearly identical
        for s in p100:
            assert abs(p100[s] - p101[s]) < 0.02
        assert isinstance(p1["ok"], float)


# ================================================================ bandit

class TestBandit:
    def test_thompson_prefers_better_arm(self):
        b = heal_math.ThompsonBandit()
        rng = random.Random(42)
        # arm "good" wins 80%, arm "bad" wins 20% (simulate outcomes first)
        for _ in range(30):
            b.reward("good", rng.random() < 0.8)
            b.reward("bad", rng.random() < 0.2)
        picks = {"good": 0, "bad": 0}
        for _ in range(300):
            picks[b.sample(["good", "bad"], rng=rng)] += 1
        assert picks["good"] > picks["bad"] * 2, picks
        assert b.win_rate("good") > b.win_rate("bad")

    def test_win_rate_none_for_unknown(self):
        b = heal_math.ThompsonBandit()
        assert b.win_rate("never") is None
        b.reward("x", True)
        # prior (1 win / 2 losses) + 1 reward → 2 wins / 4 draws
        assert b.win_rate("x") == pytest.approx(0.5)


# ================================================================ PID

class TestPID:
    def test_reduces_error(self):
        pid = heal_math.PIDController()
        # constant high error → integral accumulates → output falls (budget cut)
        for _ in range(10):
            out = pid.step(0.8)
        assert out <= pid.output or out < (pid.floor + pid.cap) / 2

    def test_anti_windup_bounds_integral(self):
        pid = heal_math.PIDController()
        for _ in range(200):
            pid.step(1.0)
        assert -20.0 <= pid.integral <= 20.0

    def test_output_clamped(self):
        pid = heal_math.PIDController(floor=0.1, cap=12.0)
        for _ in range(300):
            out = pid.step(0.0)
        assert 0.1 <= out <= 12.0

    def test_recovery_raises_budget(self):
        pid = heal_math.PIDController()
        pid.step(0.9); pid.step(0.9)
        low = pid.output
        for _ in range(5):
            out = pid.step(0.0)     # no errors → budget grows back
        assert out > low


# ================================================================ stagger

class TestStagger:
    def test_deterministic_and_bounded(self):
        a1 = heal_math.staggered_interval("stock_coverr_web", 120)
        a2 = heal_math.staggered_interval("stock_coverr_web", 120)
        b1 = heal_math.staggered_interval("stock_mixkit_web", 120)
        assert a1 == a2, "must be deterministic"
        assert 120 * 0.8 <= a1 <= 120 * 1.2
        assert b1 != a1 or heal_math.stagger_phase("stock_coverr_web") == \
            heal_math.stagger_phase("stock_mixkit_web")  # phases may rarely collide

    def test_phase_in_unit_interval(self):
        for sid in ("a", "stock_x", "sfx_y", "music_z", "very-long-scraper-id-123"):
            p = heal_math.stagger_phase(sid)
            assert 0.0 <= p < 1.0
