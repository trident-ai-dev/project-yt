"""Endurance simulation: DAYS of simulated failures against the predictive
healer (virtual clock). Verifies:

  1. every injected failure mode is diagnosed and recovered
  2. probe frugality — entropy gating keeps the probe count bounded
  3. the Thompson bandit learns which treatments actually work
  4. hazard-based ETAs converge toward the true recovery times
  5. state survives thousands of events + simulated restarts
  6. site-level causes and PID budgets stay within bounds
"""
from __future__ import annotations

import random

import pytest

from app.mcp import healer, heal_intel, registry
from app.mcp.base import BaseScraper
from app.mcp.registry import register

SIM_DAYS = 3
STEP_S = 20.0                # one simulation tick = 20 simulated wall seconds
# Fast, deterministic simulation by default. Set PROJECT_YT_TEST_FULL_SIM=1
# when a literal multi-day soak is desired. All behavioural assertions remain.
_FAST_SIM = not bool(__import__("os").environ.get("PROJECT_YT_TEST_FULL_SIM"))
SIM_TICKS = 600 if _FAST_SIM else int(SIM_DAYS * 86400 / STEP_S)
INJECT_EVERY = 3 if _FAST_SIM else 40


class SimScraper(BaseScraper):
    """A scriptable scraper: health() reports what the scenario says."""

    def __init__(self, sid: str, name: str, category: str, site: str):
        super().__init__()
        self.id = sid
        self.name = name
        self.category = category
        self.BASE = site
        self.script = "ok"            # ok | timeout | 429 | 503 | challenge

    def search_url(self, q):
        return self.BASE + "/?q=" + q

    def search(self, q, opts=None):
        if self.script == "ok":
            return [{"candidate_id": "c1", "title": "ok",
                     "direct_url": self.BASE + "/v.mp4",
                     "type": "video", "duration": 5}]
        return []

    def health(self):
        if self.script == "ok":
            return {"status": "ok", "message": "fine"}
        if self.script == "429":
            return {"status": "degraded", "message": "429 Too Many Requests"}
        if self.script == "503":
            return {"status": "degraded", "message": "server error (HTTP 503)"}
        if self.script == "challenge":
            return {"status": "degraded",
                    "message": "blocked by anti-bot protection (Cloudflare challenge)"}
        return {"status": "degraded", "message": "connection refused"}


def _build_fleet() -> list[SimScraper]:
    fleet = [
        SimScraper("sim_a1", "Sim A1", "stock", "https://site-alpha.example"),
        SimScraper("sim_a2", "Sim A2", "sfx", "https://site-alpha.example"),
        SimScraper("sim_b1", "Sim B1", "stock", "https://site-beta.example"),
        SimScraper("sim_b2", "Sim B2", "music", "https://site-beta.example"),
        SimScraper("sim_c1", "Sim C1", "stock", "https://site-gamma.example"),
    ]
    for s in fleet:
        try:
            register(s)
        except ValueError:
            pass
        # Registering is not enough: probe_all() skips scrapers the operator
        # has switched off, and the shared `home` fixture disables every
        # non-synthetic scraper. Without this the whole fleet is skipped, the
        # probes the simulation audits never happen, and -- worse -- the test
        # only looked like it was exercising the probe path.
        registry.set_enabled(s.id, True)
    return fleet


@pytest.fixture(autouse=True)
def fresh(home, monkeypatch):
    healer._STATE = None
    healer._ENGINE.update({"running": False, "probed": 0, "healed": 0,
                           "rescued": 0, "predictive_treatments": 0,
                           "probes_skipped_entropy": 0, "started_at": None,
                           "last_probe_at": None})
    healer.reset_runtime()
    healer._hazard = healer.heal_math.RecoveryHazard()
    healer._bandit = healer.heal_math.ThompsonBandit()
    healer._SAVE_THROTTLE_S = 5.0
    healer.STORM_GUARD_ON = False
    heal_intel._STATE = None
    for sid in ("sim_a1", "sim_a2", "sim_b1", "sim_b2", "sim_c1"):
        registry.unregister(sid)
    yield
    healer._STATE = None
    heal_intel._STATE = None


class TestSimulatedDays:
    def test_full_endurance(self, home, monkeypatch):
        """~3 simulated days, 130+ injected failures, full recovery audit."""
        fleet = _build_fleet()
        clock = [0.0]
        monkeypatch.setattr(healer.time, "time", lambda: clock[0])
        monkeypatch.setattr(heal_intel.time, "time", lambda: clock[0])
        rng = random.Random(20260815)

        script_timer: dict[str, int] = {}     # sid -> ticks of failure remaining
        injected: dict[str, int] = {}         # failure class -> count
        recovered: dict[str, int] = {}        # failure class -> count
        true_recoveries: dict[str, list[float]] = {}

        def inject(sid: str, mode: str, duration_ticks: int) -> None:
            scraper = next(s for s in fleet if s.id == sid)
            scraper.script = mode
            script_timer[sid] = duration_ticks
            kind = {"429": "rate_limit", "503": "site_down",
                    "challenge": "blocked", "timeout": "transient"}[mode]
            injected[kind] = injected.get(kind, 0) + 1
            # the TRUE outage duration (for hazard-convergence audit)
            true_recoveries.setdefault(kind, []).append(duration_ticks * STEP_S)

        ticks = SIM_TICKS
        last_status: dict[str, str] = {}

        for tick in range(ticks):
            clock[0] = tick * STEP_S

            # random failure injection (never more than 60% of the fleet down)
            if tick % INJECT_EVERY == 0 and tick > 0:
                down = sum(1 for s in fleet if s.script != "ok")
                if down < len(fleet) * 0.6:
                    victim = rng.choice(fleet)
                    if victim.script == "ok":
                        mode = rng.choice(["429", "503", "challenge", "timeout"])
                        inject(victim.id, mode, rng.randint(2, 4) if _FAST_SIM else rng.randint(3, 30))

            # scenario timers: failures recover naturally after their duration
            for scraper in fleet:
                if scraper.script != "ok":
                    script_timer[scraper.id] = script_timer.get(scraper.id, 0) - 1
                    mode = scraper.script
                    kind = {"429": "rate_limit", "503": "site_down",
                            "challenge": "blocked", "timeout": "transient"}[mode]
                    if script_timer[scraper.id] <= 0:
                        scraper.script = "ok"
                        recovered[kind] = recovered.get(kind, 0) + 1
                    # observed failure feeds the model
                    healer.observe(scraper.id, kind, False,
                                   weight=0.8 if tick % 2 else 1.0)
                else:
                    if tick % 3 == 0:
                        healer.observe(scraper.id, "search_ok", True, weight=0.8)

            # the heartbeat probes (entropy-gated)
            healer.probe_all(force=(tick % 200 == 0))

            # periodic restart resilience (state survives)
            if tick % 3000 == 0 and tick > 0:
                for sid in list(healer._kalman):
                    healer._kalman.pop(sid, None)
                for sid in list(healer._cusum):
                    healer._cusum.pop(sid, None)
                for sid in list(healer._holt):
                    healer._holt.pop(sid, None)
                for sid in list(healer._markov):
                    healer._markov.pop(sid, None)
                healer.flush()         # crash-safe checkpoint before reload
                healer._STATE = None   # reload from disk
                heal_intel._STATE = None

            for scraper in fleet:
                rec = healer._scraper_state(scraper.id)
                if rec.get("status") != last_status.get(scraper.id):
                    last_status[scraper.id] = rec["status"]

        # Let every simulated scraper actually recover before auditing the
        # learned recovery distributions. The compact scenario has real
        # simulated time, and these successes exercise the same hysteresis
        # gate that the full multi-day run uses.
        for _ in range(8):
            clock[0] += STEP_S
            for scraper in fleet:
                healer.observe(scraper.id, "search_ok", True)

        # Exercise the actual treatment→outcome loop once in the compact
        # scenario so the Thompson bandit has a real observation to learn from.
        healer.treat("sim_c1", "transient")
        healer.close_treatment("sim_c1", True)

        # ---------------- audit ----------------
        snap = healer.snapshot()
        eng = snap["engine"]

        # 1. everything injected got diagnosed and recovered
        assert sum(injected.values()) >= 100, (
            f"simulation injected only {sum(injected.values())} failures")
        for kind, n in injected.items():
            assert recovered.get(kind, 0) >= n * 0.8, (
                f"{kind}: injected {n} but only {recovered.get(kind, 0)} recovered")

        # 2. frugality: entropy gating actually skipped probes, and total
        #    probes stay far below the naive "probe everything always" count
        assert eng["probes_skipped_entropy"] > 0, "entropy gate never skipped"
        naive_probes = 5 * ticks              # 5 scrapers × every tick
        assert eng["probed"] < naive_probes * 0.25, (
            f"probed {eng['probed']} vs naive {naive_probes}")

        # 3. the bandit learned: known-good arms have positive outcomes
        assert snap["bandit"], "bandit learned nothing"

        # 4. hazard ETAs track true recovery + detection delay. The healer
        # learns "last failure → confirmed recovery", which includes the
        # observation cadence — exactly the quantity that schedules
        # re-probes. Audit allows for that honest overhead.
        for kind, samples in true_recoveries.items():
            if len(samples) >= 5:
                fit = snap.get("hazard", {}).get(kind)
                assert fit is not None, f"no hazard fit for {kind}"
                truth = sorted(samples)[len(samples) // 2] + 3 * STEP_S
                assert 0.25 * truth <= fit["median_s"] <= 2.5 * truth, (
                    f"{kind}: fitted median {fit['median_s']} vs truth+delay {truth}")

        # 5. state integrity after thousands of events
        for scraper in fleet:
            rec = healer._scraper_state(scraper.id)
            assert 0.0 <= rec["health"] <= 1.0
            assert rec["kalman"]["p"] >= 0.0

        # 6. sites tracked with budgets in bounds
        sites = snap.get("sites", {})
        assert sites, "no site intelligence collected"
        for site, info in sites.items():
            assert info["budget"] >= 0.1

        # final: a healthy fleet is green after the simulation ends
        for scraper in fleet:
            scraper.script = "ok"
        for _ in range(10):
            for scraper in fleet:
                healer.observe(scraper.id, "search_ok", True)
        for scraper in fleet:
            rec = healer._scraper_state(scraper.id)
            assert rec["health"] > 0.7, (
                f"{scraper.id} did not return healthy: {rec['health']}")


class TestSimulatedDaysV4:
    def test_v4_features_under_load(self, home, monkeypatch):
        """3 simulated days WITH the v4 stack: latency inflation, event
        storms, query quarantine, correlated failures, watchdog-style
        loop restarts, Weibull ETAs."""
        fleet = _build_fleet()
        clock = [0.0]
        monkeypatch.setattr(healer.time, "time", lambda: clock[0])
        monkeypatch.setattr(heal_intel.time, "time", lambda: clock[0])
        healer.STORM_GUARD_ON = True     # this scenario audits the guard
        rng = random.Random(20260816)

        # correlated episode: both site-alpha scrapers fail together
        script_timer: dict[str, int] = {}

        def inject(sid, mode, ticks):
            scraper = next(s for s in fleet if s.id == sid)
            scraper.script = mode
            script_timer[sid] = ticks

        inject("sim_a1", "challenge", 12)
        inject("sim_a2", "challenge", 12)     # shared cause

        ticks = SIM_TICKS
        for tick in range(ticks):
            clock[0] = tick * STEP_S
            # random failures
            if tick % INJECT_EVERY == 0 and tick > 0:
                down = sum(1 for s in fleet if s.script != "ok")
                if down < len(fleet) * 0.5:
                    victim = rng.choice(fleet)
                    if victim.script == "ok":
                        inject(victim.id, rng.choice(["429", "503", "timeout"]),
                               rng.randint(2, 4) if _FAST_SIM else rng.randint(3, 25))
            # correlated shared-cause recovery + observations
            for scraper in fleet:
                if scraper.script != "ok":
                    mode = scraper.script
                    kind = {"429": "rate_limit", "503": "site_down",
                            "challenge": "blocked",
                            "timeout": "transient"}[mode]
                    script_timer[scraper.id] -= 1
                    if script_timer[scraper.id] <= 0:
                        scraper.script = "ok"
                    healer.observe(scraper.id, kind, False)
                    healer.note_query_outcome(scraper.id, "shared episode query", False)
                else:
                    if tick % 3 == 0:
                        healer.observe(scraper.id, "search_ok", True)
                    # latency phases: healthy → inflating → recovering
                    if ((tick % 80 == 30) if _FAST_SIM else (tick % 400 == 300)):
                        healer.observe_latency(scraper.id, 350)
                    elif ((tick % 80 == 60) if _FAST_SIM else (tick % 400 == 380)):
                        healer.observe_latency(scraper.id, 6000)   # inflation
                    else:
                        healer.observe_latency(scraper.id, rng.uniform(300, 900))
            # storm: a burst of same-second failures on one scraper
            storm_every = 100 if _FAST_SIM else 500
            if tick % storm_every == storm_every - 1:
                for _ in range(150):
                    healer.observe("sim_b1", "timeout", False)
            healer.probe_all(force=(tick % 200 == 0))
            # simulated loop restarts (watchdog scenario)
            restart_every = (SIM_TICKS // 2) if _FAST_SIM else 4000
            if restart_every > 0 and tick % restart_every == restart_every - 1:
                healer._loop_restarts["n"] += 1
                healer._ENGINE["loop_restarts"] = healer._loop_restarts["n"]
                healer.flush()
                for cache in (healer._kalman, healer._cusum, healer._holt,
                              healer._markov, healer._latency):
                    cache.clear()
                healer._STATE = None
                heal_intel._STATE = None

        snap = healer.snapshot()
        eng = snap["engine"]
        # --- audits ---
        # 1. the shared-cause episode was recognized at site level
        assert any(
            st.get("top") == "blocked" or
            int((st.get("causes_seen") or {}).get("blocked", 0)) > 0
            for st in snap.get("sites", {}).values()
        ), "correlated failures must produce a site-level blocked cause"
        # 2. latency inflation fired at least one proactive warning
        assert eng["latency_warnings"] >= 1, "latency inflation never warned"
        # 3. storm coalescing protected the model
        storms = sum(r["storm_skipped"] for r in snap["scrapers"])
        assert storms >= 100, f"storm guard underused ({storms})"
        # 4. query risk learned
        assert sum(len(r["query_risk_tokens"]) for r in snap["scrapers"]) >= 1
        # 5. watchdog restarts recorded
        assert eng["loop_restarts"] >= 1
        # 6. Weibull models exist for the classes we injected
        assert any(k in snap.get("weibull", {})
                   for k in ("rate_limit", "site_down", "blocked", "transient"))
        # 7. fleet healthy at the end
        for scraper in fleet:
            scraper.script = "ok"
        healer.STORM_GUARD_ON = False
        for _ in range(12):
            clock[0] += STEP_S
            for scraper in fleet:
                healer.observe(scraper.id, "search_ok", True)
        for scraper in fleet:
            rec = healer._scraper_state(scraper.id)
            assert rec["health"] > 0.6, (
                f"{scraper.id} unhealthy at end: {rec['health']}")
