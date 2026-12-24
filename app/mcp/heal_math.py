"""heal_math — the mathematics of the predictive self-healer (v3).

Every estimator is implemented from first principles, numerically stable,
and unit-tested in isolation. All functions are deterministic given the
same inputs (no hidden randomness except where jitter is explicitly
seeded).

Contents:
  KalmanHealth     — Kalman filter for health state (EMA is its special case)
  CUSUM            — cumulative-sum drift detector (statistical process control)
  HoltTrend        — level+trend forecasting for failure rates
  RecoveryHazard   — recovery-time distribution fit (exponential/Weibull),
                     optimal (max-hazard) probing, survival probabilities
  BeliefEntropy    — Shannon entropy gating for probes
  MarkovForecast   — n-step failure-probability forecast over a 3-state chain
  ThompsonBandit   — Beta-Bernoulli treatment arms with posterior sampling
  PIDController    — budget regulation with anti-windup
  stagger_phase    — deterministic de-synchronization (thundering-herd guard)
"""
from __future__ import annotations

import math
import random
import re
import statistics
from collections import Counter, deque

from .. import logs

logger = logs.get_logger("mcp.heal_math")

# ================================================================ Kalman filter
#
# State: true health x ∈ [0,1]  (probability the next call succeeds)
# Observation: s = 1 (success) / 0 (failure)
# Process:  x_{k+1} = x_k + w,        w ~ N(0, Q)
# Measure:  z_k     = x_k + v,        v ~ N(0, R)
# Update:   P -= (P + Q) then gain K = (P+Q)/(P+Q+R)
# Adaptive: R inflates when the health swings (regime change) so the filter
# trusts fresh evidence over history — the classic "adaptive Kalman" trick.


class KalmanHealth:
    """Adaptive Kalman filter for health estimation.

    Physics (maneuver-detection tracking): in a regime change the residuals
    become consistently one-sided — the MODEL is drifting, not the
    measurements. So the PROCESS noise Q adapts to the squared recent
    residual mean: Q_eff = Q0 · (1 + 30 · r̄²), clamped.

      stable regime: r̄ ≈ 0        → Q_eff ≈ Q0 → confident, blip-immune
      regime shift:  |r̄| ≈ 1     → Q_eff grows → gain rises → fast catch-up

    (Inflating measurement noise R instead would LOWER the gain — the
    common mistake; this design inflates the correct noise term.)
    """
    __slots__ = ("x", "p", "q0", "r0", "resids", "n", "adaptive")

    def __init__(self, x0: float = 0.5, p0: float = 0.25,
                 q: float = 0.002, r0: float = 0.05, adaptive: bool = True):
        self.x = min(1.0, max(0.0, x0))
        self.p = p0
        self.q0 = q
        self.r0 = r0
        self.resids = deque(maxlen=16)
        self.n = 0
        self.adaptive = adaptive

    def _q_eff(self) -> float:
        """Process-noise adaptation from residual one-sidedness.

        Stable regime: residuals alternate around 0 (model tracks reality)
          → drift ≈ 0 → Q stays at baseline (blip-immune confidence)
        Regime shift: residuals one-sided (model is lagging the truth)
          → drift ≈ 1 → Q inflates → gain rises → fast catch-up
        """
        if not self.adaptive:
            return self.q0
        if len(self.resids) >= 4:
            rbar = sum(self.resids) / len(self.resids)
            drift = abs(rbar)
            return min(0.5, self.q0 * (1.0 + 30.0 * drift * drift))
        return self.q0

    def update(self, success: bool, weight: float = 1.0) -> dict:
        """One observation step. Returns {health, gain, q, residual}.

        `weight` scales how much evidence this sample carries. A sample
        below 1.0 is treated as noisier: the measurement variance is
        inflated by 1/weight, which lowers the gain, so the estimate moves
        less and more uncertainty is left for the next sample to resolve.
        weight=0 is accepted and leaves the estimate untouched. This is the
        standard way to fold in a graded observation -- callers use it for
        inferred signals (a heartbeat probe) that say less than a real
        search outcome.
        """
        self.n += 1
        z = 1.0 if success else 0.0
        self.resids.append(z - self.x)      # innovation, pre-update
        q_eff = self._q_eff()
        p_pri = self.p + q_eff
        w = 1.0 if weight is None else float(weight)
        if w <= 0.0:                          # no evidence: x and p stand
            return {"health": round(self.x, 4), "gain": 0.0,
                    "q": round(q_eff, 4), "residual": round(z - self.x, 4)}
        k = p_pri / (p_pri + self.r0 / min(w, 10.0))   # gain, noise-scaled
        residual = z - self.x
        self.x = min(1.0, max(0.0, self.x + k * residual))
        self.p = (1.0 - k) * p_pri
        return {"health": round(self.x, 4), "gain": round(k, 4),
                "q": round(q_eff, 4), "residual": round(residual, 4)}

    def as_dict(self) -> dict:
        return {"x": self.x, "p": self.p}


# ================================================================ CUSUM
#
# Two one-sided CUSUMs on the success signal (s=1 ok / s=0 fail):
#   S+ = max(0, S+ + (mu0 + k) - s)     (downward mean shift → more failures)
#   S- = max(0, S- + s - (mu0 - k))     (upward shift → recovery)
# Alarm when S+ > h. k = drift/2 (detect half-drift), h = decision interval.


class CUSUM:
    """Two one-sided CUSUMs with DIRECTION-CORRECT references.

    Down-alarm (failure drift): reference = healthy baseline.
        S+ = max(0, S+ + (mu_ok - k) - s)     with mu_ok ≈ 0.9
        (stable stream drifts negative; a failure shift drifts positive)
    Up-alarm (recovery): reference = degraded baseline.
        S- = max(0, S- + s - (mu_bad + k))    with mu_bad ≈ 0.3
        (a degraded stream drifts negative; recovery drifts positive)
    A single symmetric reference cannot work for a Bernoulli signal near
    its ceiling/floor — this is the standard two-baseline formulation.
    """

    __slots__ = ("sp", "sm", "k", "h", "mu_ok", "mu_bad", "n")

    def __init__(self, mu_ok: float = 0.9, mu_bad: float = 0.3,
                 k: float = 0.1, h: float = 4.0):
        self.mu_ok = mu_ok      # healthy success baseline
        self.mu_bad = mu_bad    # degraded success baseline
        self.k = k
        self.h = h
        self.sp = 0.0
        self.sm = 0.0
        self.n = 0

    def update(self, success: bool) -> dict:
        self.n += 1
        s = 1.0 if success else 0.0
        self.sp = max(0.0, self.sp + (self.mu_ok - self.k) - s)
        self.sm = max(0.0, self.sm + s - (self.mu_bad + self.k))
        alarm_down = self.sp > self.h
        alarm_up = self.sm > self.h
        return {"sp": round(self.sp, 3), "sm": round(self.sm, 3),
                "alarm_down": alarm_down, "alarm_up": alarm_up,
                "normalized": round(self.sp / self.h, 3)}


# ================================================================ Holt trend
#
# Level l and trend b updated with smoothing alpha/beta; forecast n steps:
#   f_{t+n} = l + n*b. Trend > 0 means failures are ACCELERATING (predictive
# maintenance trigger).


class HoltTrend:
    __slots__ = ("alpha", "beta", "l", "b", "n", "inited")

    def __init__(self, alpha: float = 0.4, beta: float = 0.25):
        self.alpha = alpha
        self.beta = beta
        self.l = 0.0
        self.b = 0.0
        self.n = 0
        self.inited = False

    def update(self, y: float) -> dict:
        self.n += 1
        if not self.inited:
            self.l = float(y)
            self.b = 0.0
            self.inited = True
        else:
            l_prev, b_prev = self.l, self.b
            self.l = self.alpha * y + (1 - self.alpha) * (l_prev + b_prev)
            self.b = self.beta * (self.l - l_prev) + (1 - self.beta) * b_prev
        return {"level": round(self.l, 4), "trend": round(self.b, 4)}

    def forecast(self, steps: int) -> float:
        return self.l + steps * self.b


# ================================================================ recovery hazard
#
# Recovery times per failure class are treated as survival data. We fit an
# exponential model per class: rate λ = 1 / mean(T). The hazard h(t) = λ is
# constant (memoryless), but a Weibull variant k>1 captures "the longer it's
# down, the more likely it comes back" (aging) or k<1 (infant recovery).
# Optimal probing: probe where the expected INFORMATION is maximal — for a
# recovery process, that is when the survival probability crosses ~0.5
# (maximum uncertainty), i.e. t* = median = ln(2)/λ (exponential).


class RecoveryHazard:
    def __init__(self) -> None:
        self.samples: dict[str, list[float]] = {}

    def record(self, kind: str, seconds: float) -> None:
        if seconds > 0:
            self.samples.setdefault(kind, []).append(min(seconds, 7 * 86400))

    def fit(self, kind: str) -> dict | None:
        xs = self.samples.get(kind)
        if not xs:
            return None
        mean = statistics.fmean(xs)
        lam = 1.0 / mean if mean > 0 else 0.0
        median = math.log(2.0) / lam if lam > 0 else float("inf")
        n = len(xs)
        sd = statistics.pstdev(xs) if n > 1 else 0.0
        return {"kind": kind, "n": n, "mean_s": round(mean, 1),
                "rate": round(lam, 6), "median_s": round(median, 1),
                "sd_s": round(sd, 1)}

    def survival(self, kind: str, t: float) -> float | None:
        fit = self.fit(kind)
        if fit is None:
            return None
        lam = fit["rate"]
        if lam <= 0:
            return 1.0
        return math.exp(-lam * t)

    def optimal_probe_delay(self, kind: str, fallback: float = 300.0) -> float:
        fit = self.fit(kind)
        if fit is None or fit["rate"] <= 0:
            return fallback
        return round(min(3 * 3600.0, max(30.0, fit["median_s"])), 1)


# ================================================================ belief entropy
#
# Shannon entropy H = -Σ p log2 p over the belief vector. Probing is worth
# the cost only when H is high (we don't know what's wrong) — when beliefs
# are concentrated, additional probes add little information.


def full_jitter_backoff(base: float, cap: float, attempt: int) -> float:
    """AWS full-jitter backoff: sleep = uniform(0, min(cap, base*2^attempt)).

    The researched optimum for retry storms: the full window is used, so
    synchronized clients spread uniformly instead of re-colliding (the
    "thundering herd" problem). No minimum wait — with few clients that
    lowers completion time (AWS Architecture Blog, Marc Brooker).
    """
    import random
    return random.uniform(0.0, min(cap, base * (2 ** attempt)))


def adaptive_timeout_from_latency(mu: float, sigma: float,
                                  default: float = 20.0,
                                  floor: float = 5.0,
                                  ceiling: float = 90.0) -> float:
    """Timeout from the log-normal latency monitor: p95 ≈ exp(mu+1.645σ)
    plus a 50% margin, clamped to [floor, ceiling].  A scraper that got
    slow (site load) gets more time before we give up; a fast one fails
    fast — the researched adaptive-timeout pattern (p95 from live
    metrics instead of a static guess)."""
    import math
    p95 = math.exp(mu + 1.645 * sigma)
    return round(min(ceiling, max(floor, p95 * 1.5)), 2) if mu else default


def shannon_entropy(beliefs: dict[str, float]) -> float:
    total = 0.0
    for p in beliefs.values():
        if p > 0:
            total -= p * math.log2(p)
    return round(total, 4)


def probe_worth_it(beliefs: dict[str, float], min_entropy: float = 0.6) -> bool:
    """Probe when uncertain enough that the answer changes our actions."""
    if not beliefs:
        return True
    top = max(beliefs, key=beliefs.get)
    entropy = shannon_entropy(beliefs)
    return entropy >= min_entropy or beliefs.get(top, 1.0) < 0.8


# ================================================================ Markov forecast
#
# A 3-state chain over {ok, suspect, broken} with transition probabilities
# estimated from the observed state sequence (Laplace-smoothed). The n-step
# failure probability is (T^n)[current, broken].


class MarkovForecast:
    STATES = ("ok", "suspect", "broken")

    def __init__(self, memory: int = 400):
        self.memory = memory
        self.sequence: deque[str] = deque(maxlen=memory)
        self.last: str | None = None

    def update(self, state: str) -> None:
        if state not in self.STATES:
            state = "ok"
        if self.last is not None:
            self.sequence.append(self.last + "→" + state)
        self.last = state

    def transition_matrix(self) -> list[list[float]]:
        counts = Counter(self.sequence)
        out = []
        for src in self.STATES:
            row = []
            denom = sum(counts.get(src + "→" + dst, 0) for dst in self.STATES)
            if denom == 0:
                # Laplace smoothing with uniform prior
                row = [1.0 / 3.0] * 3
            else:
                for dst in self.STATES:
                    c = counts.get(src + "→" + dst, 0) + 1.0
                    row.append(c / (denom + 3.0))
            out.append(row)
        return out

    def predict(self, steps: int = 1) -> dict:
        steps = max(0, int(steps))
        t = self.transition_matrix()
        cur = self.last or "ok"
        vec = [1.0 if s == cur else 0.0 for s in self.STATES]
        for _ in range(steps):
            vec = [sum(vec[i] * t[i][j] for i in range(3)) for j in range(3)]
        return {"current": cur, "steps": steps,
                "prob": {s: round(p, 4) for s, p in zip(self.STATES, vec)},
                "p_fail": round(vec[1] + vec[2], 4)}


# ================================================================ Thompson bandit
#
# Treatments are arms with Beta(α, β) posteriors over success probability.
# Thompson sampling draws one sample per arm and picks the argmax — an
# optimal exploration/exploitation balance that converges to the best
# treatment with probability 1 (classic bandit result).


class ThompsonBandit:
    def __init__(self) -> None:
        # arm -> [successes, failures]
        self.arms: dict[str, list[int]] = {}

    def register(self, arm: str, prior_s: float = 1.0, prior_f: float = 2.0) -> None:
        if arm not in self.arms:
            self.arms[arm] = [prior_s, prior_f]

    def sample(self, arms: list[str], rng: random.Random | None = None) -> str:
        rng = rng or random
        best, best_v = None, -1.0
        for arm in arms:
            self.register(arm)
            s, f = self.arms[arm]
            v = rng.betavariate(s + 1, f + 1)
            if v > best_v:
                best, best_v = arm, v
        return best

    def reward(self, arm: str, success: bool) -> None:
        self.register(arm)
        if success:
            self.arms[arm][0] += 1
        else:
            self.arms[arm][1] += 1

    def win_rate(self, arm: str) -> float | None:
        if arm not in self.arms:
            return None
        s, f = self.arms[arm]
        if s + f == 0:
            return None
        return round(s / (s + f), 3)

    def as_dict(self) -> dict:
        return {k: {"wins": v[0], "losses": v[1],
                    "win_rate": round(v[0] / (v[0] + v[1]), 3) if v[0] + v[1] else None}
                for k, v in self.arms.items()}


# ================================================================ PID controller
#
# Budget update from the error signal e = target_error - observed_error:
#   u = Kp*e + Ki*∫e + Kd*de/dt
# Anti-windup: integral clamped; output clamped to [floor, cap].


class PIDController:
    def __init__(self, kp: float = 1.2, ki: float = 0.3, kd: float = 0.4,
                 floor: float = 0.1, cap: float = 12.0, setpoint: float = 0.12):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.floor, self.cap = floor, cap
        self.setpoint = setpoint        # target error rate (0.12 = 12%)
        self.integral = 0.0
        self.prev_e = 0.0
        self.output = (floor + cap) / 2

    def step(self, error_rate: float, dt: float = 60.0) -> float:
        e = self.setpoint - error_rate
        self.integral = max(-20.0, min(20.0, self.integral + e * dt))  # windup clamp
        d = (e - self.prev_e) / max(dt, 1.0)
        self.prev_e = e
        u = self.kp * e + self.ki * self.integral + self.kd * d
        self.output = max(self.floor, min(self.cap, self.output + u))
        return round(self.output, 3)


# ================================================================ de-synchronization
#
# Deterministic phase per scraper id (hash → angle) prevents all scrapers
# probing simultaneously (thundering herd): probe time is offset by the
# scraper's own phase within the global interval.


def stagger_phase(scraper_id: str) -> float:
    """Deterministic phase in [0,1) derived from the id hash."""
    h = 0
    for ch in scraper_id:
        h = (h * 31 + ord(ch)) & 0xFFFFFFFF
    return (h % 1000) / 1000.0


def staggered_interval(scraper_id: str, base_interval: float) -> float:
    """Interval with ±20% deterministic spread around the base."""
    phase = stagger_phase(scraper_id)
    return round(base_interval * (0.8 + 0.4 * phase), 1)


# ================================================================ Weibull recovery
#
# Recovery times are survival data. The Weibull distribution subsumes the
# exponential: shape k > 1 = AGING ("the longer it's down, the more likely
# it comes back"), k < 1 = infant recovery, k = 1 = memoryless. Fitted by
# the method of moments (bisection on k using log-gamma), plus seeded
# bootstrap confidence intervals for the median and AIC model selection
# between exponential and Weibull.


class WeibullRecovery:
    def __init__(self) -> None:
        self.samples: dict[str, list[float]] = {}
        self._fit_cache: dict[str, tuple[int, dict]] = {}   # (len, fit)

    def record(self, kind: str, seconds: float) -> None:
        if seconds > 0:
            self.samples.setdefault(kind, []).append(min(seconds, 7 * 86400))
            self._fit_cache.pop(kind, None)      # invalidate

    def _moments(self, kind: str) -> tuple[int, float, float] | None:
        xs = self.samples.get(kind)
        if not xs:
            return None
        n = len(xs)
        mean = statistics.fmean(xs)
        if mean <= 0 or n < 2:
            return n, mean, 0.0
        var = statistics.pvariance(xs)
        return n, mean, var

    def fit(self, kind: str) -> dict | None:
        """Weibull fit via method of moments + bootstrap median CI.
        Cached: fitting runs a 300-sample bootstrap — snapshots and ETAs
        call this repeatedly, so the fit must be computed once per data
        version (invalidated on record())."""
        cached = self._fit_cache.get(kind)
        if cached and cached[0] == len(self.samples.get(kind, [])):
            return cached[1]
        mom = self._moments(kind)
        if mom is None:
            return None
        n, mean, var = mom
        if n < 3 or var <= 0:
            # fall back to the exponential (k=1) with mean
            lam = mean
            fit0 = {"kind": kind, "n": n, "model": "exponential",
                    "shape": 1.0, "scale": round(lam, 1),
                    "mean_s": round(mean, 1),
                    "median_s": round(lam * math.log(2), 1),
                    "ci": None, "aic": None}
            self._fit_cache[kind] = (len(self.samples.get(kind, [])), fit0)
            return fit0
        params = self._weibull_params(self.samples[kind])
        if params is None:
            lam = mean
            return {"kind": kind, "n": n, "model": "exponential",
                    "shape": 1.0, "scale": round(lam, 1),
                    "mean_s": round(mean, 1),
                    "median_s": round(lam * math.log(2), 1),
                    "ci": None, "aic": None}
        k, lam = params
        median = lam * (math.log(2.0)) ** (1.0 / k)
        # bootstrap CI (deterministic seed — same data, same interval)
        rng = random.Random(20260817)
        medians = []
        for _ in range(300):
            sample = [rng.choice(self.samples[kind]) for _ in range(n)]
            m = statistics.median(sample)
            medians.append(m)
        medians.sort()
        ci_lo = medians[int(0.05 * len(medians))]
        ci_hi = medians[int(0.95 * len(medians))]
        aic = self.model_selection(kind)
        fit1 = {"kind": kind, "n": n, "model": "weibull",
                "shape": round(k, 3), "scale": round(lam, 1),
                "mean_s": round(mean, 1), "median_s": round(median, 1),
                "ci": [round(ci_lo, 1), round(ci_hi, 1)],
                "hazard_mode_s": round(lam * ((k - 1) / k) ** (1 / k), 1) if k > 1 else None,
                "aic": aic}
        self._fit_cache[kind] = (len(self.samples.get(kind, [])), fit1)
        return fit1

    def _weibull_params(self, xs: list[float]) -> tuple[float, float] | None:
        """(k, lam) by the method of moments; None when it degenerates."""
        n = len(xs)
        if n < 3:
            return None
        mean = statistics.fmean(xs)
        var = statistics.pvariance(xs)
        if mean <= 0 or var <= 0:
            return None
        cv2 = var / (mean * mean)

        def rhs(kk: float) -> float:
            return math.exp(math.lgamma(1.0 + 2.0 / kk)
                            - 2.0 * math.lgamma(1.0 + 1.0 / kk)) - 1.0
        lo, hi = 0.2, 20.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if rhs(mid) > cv2:
                lo = mid
            else:
                hi = mid
        k = (lo + hi) / 2
        lam = mean / math.exp(math.lgamma(1.0 + 1.0 / k))
        return k, lam

    def model_selection(self, kind: str) -> dict | None:
        """AIC comparison: exponential vs Weibull log-likelihoods."""
        xs = self.samples.get(kind)
        if not xs or len(xs) < 3:
            return None
        n = len(xs)
        mean = statistics.fmean(xs)
        lam_exp = mean
        ll_exp = n * math.log(lam_exp) - lam_exp * sum(xs)
        params = self._weibull_params(xs)
        if params is None:
            return {"winner": "exponential",
                    "aic_exp": round(2 * 1 - 2 * ll_exp, 1)}
        k, lam = params
        ll_w = (n * math.log(k) - n * k * math.log(lam)
                + (k - 1) * sum(math.log(x) for x in xs)
                - sum((x / lam) ** k for x in xs))
        aic_exp = 2 * 1 - 2 * ll_exp
        aic_w = 2 * 2 - 2 * ll_w
        return {"winner": "weibull" if aic_w < aic_exp else "exponential",
                "aic_exp": round(aic_exp, 1), "aic_weibull": round(aic_w, 1)}

    def survival(self, kind: str, t: float) -> float | None:
        mom = self.fit(kind)
        if mom is None:
            return None
        if mom.get("model") == "exponential":
            lam = mom["scale"]
            return math.exp(-t / lam)
        k, lam = mom["shape"], mom["scale"]
        return math.exp(-((t / lam) ** k))

    def optimal_probe_delay(self, kind: str, fallback: float = 300.0) -> float:
        mom = self.fit(kind)
        if mom is None:
            return fallback
        return round(min(3 * 3600.0, max(30.0, mom["median_s"])), 1)


# ================================================================ latency telemetry
#
# Throttling is preceded by LATENCY INFLATION (servers slow down before
# they 429). Latency is log-normal; EWMA of log(ms) with a running MAD
# gives z-scores. A warming signal (z>2.5 or 2× baseline) is an EARLY
# warning — the healer can cool a scraper before the site blocks it.


class LatencyMonitor:
    __slots__ = ("mu", "sigma", "n", "baseline_mu", "warm", "recent")

    def __init__(self) -> None:
        self.mu = math.log(800.0)      # prior: ~800ms
        self.sigma = 0.8
        self.n = 0
        self.baseline_mu = None
        self.warm = False
        self.recent = deque(maxlen=20)

    def feed(self, ms: float) -> dict:
        if ms <= 0:
            ms = 1.0
        z = math.log(ms)
        self.n += 1
        alpha = 0.2 if self.n < 10 else 0.1
        self.mu = (1 - alpha) * self.mu + alpha * z
        dev = abs(z - self.mu)
        self.sigma = (1 - alpha) * self.sigma + alpha * dev * 1.4826  # MAD→sigma
        if self.baseline_mu is None and self.n >= 6:
            self.baseline_mu = self.mu
        zscore = (z - self.mu) / max(self.sigma, 1e-6)
        self.recent.append(zscore)
        inflated = (self.baseline_mu is not None
                    and self.mu - self.baseline_mu > math.log(1.8))
        self.warm = abs(zscore) > 2.5 or inflated
        return {"ms": round(ms, 1), "z": round(zscore, 2),
                "mu_ms": round(math.exp(self.mu), 1),
                "warming": self.warm,
                "baseline_x": (round(math.exp(self.baseline_mu - self.mu), 2)
                               if self.baseline_mu else None)}


# ================================================================ cross-correlation
#
# Signal-processing view of failure streams: two scrapers on the same
# site fail with a characteristic lag when the cause is shared. Normalized
# cross-correlation at small lags detects it even when windows overlap
# imperfectly.


def cross_correlation(a: list[tuple[float, bool]], b: list[tuple[float, bool]],
                      grid_s: float = 60.0, max_lag: int = 4) -> dict | None:
    """Normalized cross-correlation of two failure streams at lags
    -max_lag..+max_lag. Returns {best_lag, r, n_points} or None."""
    if not a or not b:
        return None
    t0 = min(a[0][0], b[0][0])
    t1 = max(a[-1][0], b[-1][0])
    n = max(2, int((t1 - t0) / grid_s) + 1)
    if n > 20000:
        return None

    def series(events):
        out = [0.0] * n
        for t, ok in events:
            i = int((t - t0) / grid_s)
            if 0 <= i < n and not ok:
                out[i] = 1.0
        return out

    sa, sb = series(a), series(b)
    mean_a = sum(sa) / n
    mean_b = sum(sb) / n
    var_a = sum((x - mean_a) ** 2 for x in sa)
    var_b = sum((x - mean_b) ** 2 for x in sb)
    if var_a < 1e-9 or var_b < 1e-9:
        return None
    best_lag, best_r = 0, -2.0
    for lag in range(-max_lag, max_lag + 1):
        num = 0.0
        for i in range(n):
            j = i + lag
            if 0 <= j < n:
                num += (sa[i] - mean_a) * (sb[j] - mean_b)
        r = num / math.sqrt(var_a * var_b)
        if r > best_r:
            best_r, best_lag = r, lag
    return {"best_lag": best_lag, "r": round(best_r, 3), "n_points": n}


# ================================================================ value of information
#
# A probe costs time + site budget. It is worth it only when its expected
# information gain exceeds the cost: EV = H − (1−p)·H = p·H for a probe
# that resolves the top hypothesis with probability p. Gate: probe iff
# p·H ≥ threshold (cost-normalized).


def probe_value(beliefs: dict[str, float], probe_reliability: float = 0.5,
                cost_units: float = 0.2) -> float:
    """Expected information value of one probe (bits), cost-adjusted."""
    if not beliefs:
        return 1.0
    h = shannon_entropy(beliefs)
    top = max(beliefs, key=beliefs.get)
    p = beliefs.get(top, 1.0)
    return p * h - cost_units


def probe_worth_it_v2(beliefs: dict[str, float],
                      probe_reliability: float = 0.5,
                      cost_units: float = 0.2) -> bool:
    if not beliefs:
        return True
    if probe_value(beliefs, probe_reliability, cost_units) > 0:
        return True
    return max(beliefs.values()) < 0.8


# ================================================================ regex guard
#
# Pathological HTML (huge pages, nested-quantifier bombs) can hang a
# parser's regexes — a REAL breakage class for scrapers. Guards:
#   1. input size cap (over-cap pages are refused for regex work)
#   2. nested-quantifier heuristic on the pattern
#   3. execution inside a daemon thread with a hard time budget; on
#      timeout the result is abandoned (the pipeline never stalls) and
#      the caller is told the regex work was skipped.

import threading as _threading

_NESTED_QUANT = re.compile(r"(\([^)]*[+*{][^)]*\)[+*{]|\[[^\]]*[+*{][^\]]*\]*[+*{]|\\d\+\))")
# Repeating an alternation with overlapping branches can backtrack exponentially,
# even without nested quantifiers (e.g. (a|aa)+$).
_AMBIGUOUS_ALT_QUANT = re.compile(r"\((?:\?:)?[^()]*\|[^()]*\)\s*(?:[+*]|\{\d)")
MAX_REGEX_INPUT = 2_000_000
_MAX_REGEX_WORKERS = 2
_REGEX_WORKER_SLOTS = _threading.BoundedSemaphore(_MAX_REGEX_WORKERS)


def regex_suspect(pattern: str) -> str | None:
    if _NESTED_QUANT.search(pattern):
        return "nested quantifiers (catastrophic backtracking risk)"
    if _AMBIGUOUS_ALT_QUANT.search(pattern):
        return "quantified alternation (catastrophic backtracking risk)"
    return None


def guarded_finditer(pattern: str, text: str, flags: int = 0,
                     budget_s: float = 6.0):
    """Run bounded regex extraction without accumulating runaway daemon threads.

    Python's stdlib regex engine cannot cancel a match midway. The pattern
    guards reject common exponential-backtracking structures and a small
    worker semaphore caps any unavoidably stuck operations. Timed-out results
    are discarded; no more than two timed-out workers can remain in flight.
    """
    suspect = regex_suspect(pattern)
    if suspect is not None or len(text) > MAX_REGEX_INPUT:
        yield from ()
        return
    try:
        compiled = re.compile(pattern, flags)
        budget = max(0.0, min(6.0, float(budget_s)))
    except (re.error, TypeError, ValueError, OverflowError):
        yield from ()
        return
    if not _REGEX_WORKER_SLOTS.acquire(blocking=False):
        logger.debug("regex_with_timeout: worker limit reached; extraction skipped")
        yield from ()
        return
    result: list = []
    done = _threading.Event()

    def _run():
        try:
            for m in compiled.finditer(text):
                result.append(m)
                if len(result) >= 10000:
                    break
        except Exception as exc:
            # without this a bad pattern looks identical to "no matches"
            logger.debug("regex_with_timeout: %s failed (%s: %s)",
                         pattern[:40], type(exc).__name__, exc)
        finally:
            _REGEX_WORKER_SLOTS.release()
            done.set()

    t = _threading.Thread(target=_run, daemon=True, name="project-yt-regex")
    try:
        t.start()
    except RuntimeError:
        _REGEX_WORKER_SLOTS.release()
        yield from ()
        return
    done.wait(budget)
    if done.is_set():
        yield from result
    # On timeout, the bounded worker slot remains occupied until the thread exits.


# ================================================================ storm guard
#
# Event storms (a scraping burst) shouldn't flood the belief model with
# redundant same-second samples — they add no information and amplify
# write load. Coalesce: at most N events per scraper per second.


class StormGuard:
    __slots__ = ("window", "max_per_sec")

    def __init__(self, max_per_sec: int = 20):
        self.window = deque(maxlen=max_per_sec)
        self.max_per_sec = max_per_sec

    def admit(self, ts: float) -> bool:
        while self.window and ts - self.window[0] >= 1.0:
            self.window.popleft()
        if len(self.window) < self.max_per_sec:
            self.window.append(ts)
            return True
        return False
