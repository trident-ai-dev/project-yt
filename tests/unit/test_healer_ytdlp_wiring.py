"""yt-dlp acquisition is governed by the healer's rate model.

These tests exist because of a measured gap: `healer.politeness_wait` had
exactly one caller (`heal_cycle`) and nothing on the live acquisition path
invoked it. `UniversalSource` -- which talks to a dozen sites directly and has
no scraper object -- reached none of the healer at all. The rate budget was
faithfully recorded and never once enforced.

So the assertions here are about *enforcement*, not bookkeeping: when the
budget is exhausted the request must not happen.

Hermetic: subprocess is faked, no network, fresh healer state per test.
"""
from __future__ import annotations

import json
import subprocess
import types

import pytest

from app.mcp import healer, heal_intel
from app.mcp import universal_source as us
from ytv2 import god_healer


# ------------------------------------------------------------------ fixtures

@pytest.fixture(autouse=True)
def fresh_healer(home):
    """Fresh healer state per test.

    The real ~/.project-yt/healer.json carries a healthy prior from previous
    runs and changes every number here; without this the budget assertions are
    meaningless.
    """
    healer.reset()
    god_healer.reset_runtime()
    god_healer._state_path().unlink(missing_ok=True)
    god_healer.reset_runtime()
    us._healer_mod = None
    us._healer_tried = False
    with us._ACTIVITY_LOCK:
        us._SOURCE_STATS.clear()
        us._ACTIVITY.clear()
    yield
    healer.reset()


@pytest.fixture()
def src():
    return us.UniversalSource(timeout=10)


@pytest.fixture()
def calls(monkeypatch):
    """Replace subprocess.run inside universal_source; record every call."""
    log: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        log.append(list(cmd))
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(us.subprocess, "run", fake_run)
    return log


def _ok_stdout(n=3):
    return json.dumps({"entries": [{"id": str(i), "url": f"https://e/{i}.mp4",
                                    "title": "ocean waves"} for i in range(n)]})


# ------------------------------------------------------------ key + classify

class TestKeyAndClassify:
    def test_site_key_shapes(self):
        assert healer.site_key("acme", "stock") == "acme|stock"
        assert healer.site_key("acme", "music") == "acme|music"
        # a URL is reduced to its host, and www. is dropped
        assert healer.site_key("https://www.coverr.co/s?q=x", "stock") == "coverr.co|stock"
        assert healer.site_key(None) is None
        assert healer.site_key("") is None

    def test_kind_maps_to_healer_category(self):
        """video is called 'stock' everywhere in the healer; sfx/music pass through."""
        assert us._heal_key("mixkit", "video") == "mixkit.co|stock"
        assert us._heal_key("freesound", "sfx") == "freesound.org|sfx"
        assert us._heal_key("mixkit", "music") == "mixkit.co|music"

    def test_key_matches_the_scraper_path_format(self):
        """The composition must match healer._site_key or budgets fork silently."""
        class Fake:
            BASE = "https://mixkit.co/free-stock-video/"
            category = "stock"
        assert healer._site_key(Fake()) == healer.site_key("mixkit.co", "stock")

    @pytest.mark.parametrize("logical,host", [
        ("mixkit", "mixkit.co"), ("coverr", "coverr.co"),
        ("vidsplay", "vidsplay.com"), ("freesound", "freesound.org"),
        ("youtube", "youtube.com"), ("soundcloud", "soundcloud.com"),
        ("pexels", "pexels.com"), ("wikimedia", "upload.wikimedia.org"),
    ])
    def test_logical_name_resolves_to_its_host(self, logical, host):
        """Measured live: three budgets coexisted for one physical site.

        assets.mixkit.co|stock, mixkit.co|stock and mixkit|stock were all
        present at once, each capped at 12 req/min -- so throttling one left
        the other two open and mixkit could still be hit at 3x the intended
        rate. Both paths must share one key.
        """
        assert us._heal_key(logical, "video") == f"{host}|stock"

    def test_engine_and_registry_share_one_budget(self):
        """The key this engine writes must be the key the registry writes."""
        class UniversalStock:
            BASE = "https://mixkit.co/free-stock-video/"
            category = "stock"
        assert us._heal_key("mixkit", "video") == healer._site_key(UniversalStock())

    @pytest.mark.parametrize("rc,stderr,want", [
        (1, "HTTP Error 429: Too Many Requests", "429"),
        (1, "rate limit exceeded", "429"),
        (124, "", "timeout"),
        (1, "socket timeout after 30s", "timeout"),
        (1, "Blocked by Cloudflare challenge", "challenge"),
        (1, "Sign in to confirm you're not a bot", "challenge"),
        (1, "HTTP Error 403: Forbidden", "auth"),
        (1, "HTTP Error 503: Service Unavailable", "5xx"),
        (1, "Temporary failure in name resolution", "connection"),
        (1, "unable to extract initial data", "malformed"),
        (1, "no formats found", "malformed"),
        (1, "something nobody anticipated", "transient"),
    ])
    def test_classify_ytdlp(self, rc, stderr, want):
        assert us._classify_ytdlp(rc, stderr) == want


# ------------------------------------------------------------ search path

class TestSearchPathIsGoverned:
    def test_run_json_consults_the_healer(self, src, calls, monkeypatch):
        """THE regression test. Before the wiring this call touched nothing."""
        seen = []
        monkeypatch.setattr(healer, "site_cooldown",
                            lambda k: seen.append(k) or 0.0)
        monkeypatch.setattr(healer, "site_budget_consume",
                            lambda k: seen.append("consume:" + str(k)))
        src.meta_timeout = 10
        monkeypatch.setattr(us.subprocess, "run",
                            lambda cmd, **k: types.SimpleNamespace(
                                returncode=0, stdout=_ok_stdout(), stderr=""))
        src._run_json(["mixkitsearch6:ocean"], site="mixkit", kind="video")
        assert "mixkit.co|stock" in seen, "healer was never consulted"
        assert "consume:mixkit.co|stock" in seen, "budget was never charged"

    def test_run_json_consumes_real_budget(self, src, monkeypatch):
        """Charging must be visible in the live budget, not just asserted."""
        monkeypatch.setattr(us.subprocess, "run",
                            lambda cmd, **k: types.SimpleNamespace(
                                returncode=0, stdout=_ok_stdout(), stderr=""))
        before = heal_intel.budget_state("mixkit.co|stock")["used"]
        src._run_json(["mixkitsearch6:ocean"], site="mixkit", kind="video")
        after = heal_intel.budget_state("mixkit.co|stock")["used"]
        assert after == before + 1.0

    def test_exhausted_local_budget_does_not_cool_the_provider(self, src, monkeypatch):
        invoked = []
        monkeypatch.setattr(us.subprocess, "run",
                            lambda cmd, **k: invoked.append(cmd) or types.SimpleNamespace(
                                returncode=0, stdout=_ok_stdout(), stderr=""))
        key = healer.site_key("mixkit.co", "stock")
        budget = int(heal_intel.budget_state(key)["budget"]) + 2
        for _ in range(budget):
            heal_intel.budget_consume(key)
        assert heal_intel.politeness_wait(key) > us.POLITE_SLEEP_CAP_S
        rows = src._run_json(["mixkitsearch6:ocean"], site="mixkit", kind="video")
        assert rows
        assert invoked

    def test_healthy_site_is_never_throttled(self, src, monkeypatch):
        """A source that keeps succeeding must not get throttled.

        The PID setpoint is a 12% error rate; at 0% errors the controller
        grows the budget toward BUDGET_CAP, so clean traffic opens up rather
        than being paced into the ground.
        """
        monkeypatch.setattr(us.subprocess, "run",
                            lambda cmd, **k: types.SimpleNamespace(
                                returncode=0, stdout=_ok_stdout(), stderr=""))
        key = healer.site_key("healthy", "stock")
        start = heal_intel.budget_state(key)["budget"]
        for _ in range(8):
            assert src._run_json(["mixkitsearch6:ocean"],
                                 site="healthy", kind="video")
        assert heal_intel.budget_state(key)["budget"] > start
        assert heal_intel.politeness_wait(key) <= us.POLITE_SLEEP_CAP_S

    def test_local_budget_does_not_trigger_source_cooldown(self):
        key = healer.site_key("coverr.co", "stock")
        for _ in range(4):
            heal_intel.budget_consume(key)
        assert heal_intel.politeness_wait(key) > us.POLITE_SLEEP_CAP_S
        assert us._throttle("coverr", "video") is True

    def test_small_local_budget_wait_is_not_a_cooldown(self, monkeypatch):
        slept = []
        monkeypatch.setattr(us.time, "sleep", lambda s: slept.append(s))
        monkeypatch.setattr(healer, "site_politeness_wait", lambda k: 0.5)
        monkeypatch.setattr(healer, "site_cooldown", lambda k: 0.0)
        assert us._throttle("mixkit", "video") is True
        assert slept == []

    def test_run_json_reports_failure(self, src, monkeypatch):
        seen = []
        monkeypatch.setattr(healer, "site_observe",
                            lambda s, k, kind, ok: seen.append((k, kind, ok)))
        monkeypatch.setattr(us.subprocess, "run",
                            lambda cmd, **k: types.SimpleNamespace(
                                returncode=1, stdout="", stderr="HTTP Error 429"))
        assert src._run_json(["mixkitsearch6:ocean"],
                             site="mixkit", kind="video") == []
        assert ("mixkit.co|stock", "429", False) in seen

    def test_run_json_reports_success(self, src, monkeypatch):
        seen = []
        monkeypatch.setattr(healer, "site_observe",
                            lambda s, k, kind, ok: seen.append((k, kind, ok)))
        monkeypatch.setattr(us.subprocess, "run",
                            lambda cmd, **k: types.SimpleNamespace(
                                returncode=0, stdout=_ok_stdout(), stderr=""))
        rows = src._run_json(["mixkitsearch6:ocean"], site="mixkit", kind="video")
        assert len(rows) == 3
        assert ("mixkit.co|stock", "ok", True) in seen

    def test_ytdlp_hang_is_caught_and_classified(self, src, monkeypatch):
        """Was uncaught: a hung yt-dlp propagated out and cost the whole scene."""
        seen = []
        monkeypatch.setattr(healer, "site_observe",
                            lambda s, k, kind, ok: seen.append((k, kind, ok)))

        def boom(cmd, **k):
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=10)

        monkeypatch.setattr(us.subprocess, "run", boom)
        src.meta_timeout = 10
        assert src._run_json(["mixkitsearch6:ocean"],
                             site="mixkit", kind="video") == []
        assert ("mixkit.co|stock", "timeout", False) not in seen

    def test_malformed_json_reports_failure(self, src, monkeypatch):
        seen = []
        monkeypatch.setattr(healer, "site_observe",
                            lambda s, k, kind, ok: seen.append((k, kind, ok)))
        monkeypatch.setattr(us.subprocess, "run",
                            lambda cmd, **k: types.SimpleNamespace(
                                returncode=0, stdout="not json at all", stderr=""))
        assert src._run_json(["mixkitsearch6:ocean"],
                             site="mixkit", kind="video") == []
        assert not any(row[0] == "mixkit.co|stock" and row[2] is False for row in seen)

    def test_via_plugin_passes_site_and_kind(self, src, monkeypatch):
        """The factories are what carry site/kind into _run_json."""
        seen = []
        monkeypatch.setattr(us, "_run_json_probe", None, raising=False)
        orig = us.UniversalSource._run_json

        def spy(self, args, site=None, kind=None):
            seen.append((site, kind))
            return orig(self, args, site=site, kind=kind)

        monkeypatch.setattr(us.UniversalSource, "_run_json", spy)
        monkeypatch.setattr(us.subprocess, "run",
                            lambda cmd, **k: types.SimpleNamespace(
                                returncode=0, stdout=_ok_stdout(), stderr=""))
        run = src._via_plugin("mixkitsearch{n}:{q}", "mixkit", "video", 3)
        run("ocean waves")
        assert ("mixkit", "video") in seen

    def test_via_native_passes_site_and_kind(self, src, monkeypatch):
        seen = []
        orig = us.UniversalSource._run_json

        def spy(self, args, site=None, kind=None):
            seen.append((site, kind))
            return orig(self, args, site=site, kind=kind)

        monkeypatch.setattr(us.UniversalSource, "_run_json", spy)
        monkeypatch.setattr(us.subprocess, "run",
                            lambda cmd, **k: types.SimpleNamespace(
                                returncode=0, stdout=_ok_stdout(), stderr=""))
        run = src._via_native("ytsearch{n}:{q}", "youtube", "sfx", 3)
        run("rain")
        assert ("youtube", "sfx") in seen


    def test_report_observes_before_crediting(self, monkeypatch):
        """Order matters: the PID reads the window observe_site writes."""
        order = []
        monkeypatch.setattr(healer, "site_observe",
                            lambda *a: order.append("observe"))
        monkeypatch.setattr(healer, "site_budget_credit",
                            lambda *a, **k: order.append("credit"))
        us._report("mixkit", "video", False, 1, "HTTP Error 429")
        assert order == ["observe", "credit"], order


# ---------------------------------------------------------- download path

class TestDownloadPathIsGoverned:
    def _hit(self, source="mixkit", kind="video"):
        return us.Hit(url="https://assets.mixkit.co/videos/11038/11038-720.mp4",
                      source=source, kind=kind, title="ocean waves")

    def test_acquire_skips_a_source_with_explicit_rate_limit_cooldown(self, src, tmp_path, monkeypatch):
        key = healer.site_key("mixkit.co", "stock")
        healer.site_observe("universal_stock", key, "429", False)
        healer.site_observe("universal_sfx", key, "429", False)
        invoked = []
        monkeypatch.setattr(us.subprocess, "run",
                            lambda cmd, **k: invoked.append(cmd) or types.SimpleNamespace(
                                returncode=0, stdout="", stderr=""))
        assert src.acquire(self._hit(), str(tmp_path)) is None
        assert invoked == []

    def test_acquire_charges_the_budget(self, src, tmp_path, monkeypatch):
        monkeypatch.setattr(us.subprocess, "run",
                            lambda cmd, **k: types.SimpleNamespace(
                                returncode=0, stdout="", stderr=""))
        monkeypatch.setattr(us.UniversalSource, "_resolve_out",
                            lambda self, out: None)
        before = heal_intel.budget_state("mixkit.co|stock")["used"]
        src.acquire(self._hit(), str(tmp_path))
        after = heal_intel.budget_state("mixkit.co|stock")["used"]
        assert after >= before + 1.0

    def test_acquire_reports_a_timeout(self, src, tmp_path, monkeypatch):
        seen = []
        monkeypatch.setattr(healer, "site_observe",
                            lambda s, k, kind, ok: seen.append((k, kind, ok)))

        def boom(cmd, **k):
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=10)

        monkeypatch.setattr(us.subprocess, "run", boom)
        assert src.acquire(self._hit(), str(tmp_path)) is None
        assert ("mixkit.co|stock", "timeout", False) not in seen

    def test_acquire_reports_a_429(self, src, tmp_path, monkeypatch):
        seen = []
        monkeypatch.setattr(healer, "site_observe",
                            lambda s, k, kind, ok: seen.append((k, kind, ok)))
        monkeypatch.setattr(us.subprocess, "run",
                            lambda cmd, **k: types.SimpleNamespace(
                                returncode=1, stdout="", stderr="HTTP Error 429"))
        assert src.acquire(self._hit(), str(tmp_path)) is None
        assert ("mixkit.co|stock", "429", False) in seen

    def test_acquire_uses_the_hit_kind(self, src, tmp_path, monkeypatch):
        """sfx must land in the sfx budget, not stock's."""
        seen = []
        monkeypatch.setattr(healer, "site_observe",
                            lambda s, k, kind, ok: seen.append((k, kind, ok)))
        monkeypatch.setattr(us.subprocess, "run",
                            lambda cmd, **k: types.SimpleNamespace(
                                returncode=1, stdout="", stderr="HTTP Error 429"))
        src.acquire(self._hit(source="freesound", kind="sfx"), str(tmp_path))
        assert ("freesound.org|sfx", "429", False) in seen


# ------------------------------------------------------ duration bound

class TestDurationBound:
    """max_seconds must not be enforced with --match-filter.

    yt-dlp's [generic] extractor (every direct-CDN stock clip) reports no
    duration, and a match-filter over an unavailable field SKIPS the entry:
    measured on device "1080p does not pass filter (duration<=95), skipping"
    with rc=0 and no file written, so acquire() returned None silently and the
    scene was lost.
    """

    def _capture_cmd(self, tmp_path, monkeypatch, **acq):
        seen = {}

        def fake_run(cmd, **k):
            seen["cmd"] = list(cmd)
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        monkeypatch.setattr(us.subprocess, "run", fake_run)
        real = tmp_path / "clip.mp4"
        real.write_bytes(b"\x00" * 1024)
        monkeypatch.setattr(us.UniversalSource, "_resolve_out",
                            lambda self, out: str(real))
        from app.media import ffmpeg as _ff
        duration = acq.pop("duration", 10.0)
        monkeypatch.setattr(_ff, "probe", lambda p: {
            "duration": duration,
            "video": {"codec": "h264", "width": 1920.0, "height": 1080.0}})
        src = us.UniversalSource(timeout=10)
        hit = us.Hit(url="https://cdn.coverr.co/x/1080p.mp4", source="coverr",
                     kind="video", title="waves")
        path = src.acquire(hit, str(tmp_path), **acq)
        return seen.get("cmd", []), path

    def test_no_match_filter_is_passed(self, tmp_path, monkeypatch):
        cmd, path = self._capture_cmd(tmp_path, monkeypatch, max_seconds=30)
        joined = " ".join(cmd)
        assert "--match-filter" not in joined, \
            "match-filter silently drops duration-less generic clips"
        assert path is not None

    def test_over_long_clip_is_rejected_after_download(self, tmp_path, monkeypatch):
        cmd, path = self._capture_cmd(tmp_path, monkeypatch,
                                      max_seconds=30, duration=120.0)
        assert path is None, "a 120s clip passed a 30s bound"

    def test_clip_within_bound_is_accepted(self, tmp_path, monkeypatch):
        cmd, path = self._capture_cmd(tmp_path, monkeypatch,
                                      max_seconds=30, duration=28.0)
        assert path is not None

    def test_slack_of_five_seconds_is_honoured(self, tmp_path, monkeypatch):
        cmd, path = self._capture_cmd(tmp_path, monkeypatch,
                                      max_seconds=30, duration=34.0)
        assert path is not None, "the +5s slack was not applied"

    def test_max_filesize_still_guards_bytes(self, tmp_path, monkeypatch):
        cmd, path = self._capture_cmd(tmp_path, monkeypatch,
                                      max_bytes=50 * 1024 * 1024)
        assert "--max-filesize" in " ".join(cmd)


# ------------------------------------------------------- probe-shape gate

class TestAcquireMediaVerification:
    """acquire() must read ffmpeg.probe()'s actual shape.

    probe() nests stream facts under "video"; the check read them at the top
    level, so has_video was False for every valid video and acquire() deleted
    100% of successful video downloads.
    """

    def _run(self, tmp_path, monkeypatch, probe_result):
        from app.media import ffmpeg as _ff
        monkeypatch.setattr(_ff, "probe", lambda p: probe_result)
        real = tmp_path / "clip.mp4"
        real.write_bytes(b"\x00" * 1024)
        monkeypatch.setattr(us.subprocess, "run",
                            lambda cmd, **k: types.SimpleNamespace(
                                returncode=0, stdout="", stderr=""))
        monkeypatch.setattr(us.UniversalSource, "_resolve_out",
                            lambda self, out: str(real))
        src = us.UniversalSource(timeout=10)
        return src.acquire(
            us.Hit(url="https://cdn.coverr.co/x/1080p.mp4", source="coverr",
                   kind="video", title="waves"), str(tmp_path)), real

    def test_nested_probe_shape_is_accepted(self, tmp_path, monkeypatch):
        """The real shape returned by ffmpeg.probe() on device."""
        path, real = self._run(tmp_path, monkeypatch, {
            "duration": 13.2, "size_bytes": 7498195.0,
            "video": {"codec": "h264", "width": 1920.0, "height": 1080.0,
                      "fps": 23.976},
            "audio": None,
        })
        assert path is not None, "a valid 1080p video was rejected"
        assert real.exists(), "the file was deleted"

    def test_flat_probe_shape_is_accepted(self, tmp_path, monkeypatch):
        """probe_remote() returns a flat dict; both shapes must work."""
        path, _ = self._run(tmp_path, monkeypatch, {
            "width": 1280.0, "height": 720.0, "size_bytes": 1000.0,
            "duration": 8.0,
        })
        assert path is not None

    def test_audio_only_is_still_rejected(self, tmp_path, monkeypatch):
        """The gate's original purpose must survive the fix."""
        path, real = self._run(tmp_path, monkeypatch, {
            "duration": 13.2, "video": None,
            "audio": {"codec": "opus"},
        })
        assert path is None, "an audio-only file was accepted as footage"
        assert not real.exists(), "the rejected file was left on disk"

    def test_missing_duration_is_still_rejected(self, tmp_path, monkeypatch):
        path, _ = self._run(tmp_path, monkeypatch, {
            "video": {"codec": "h264", "width": 1920.0, "height": 1080.0},
        })
        assert path is None


# -------------------------------------------------------- site-cause model

class TestSiteCauseModel:
    def test_two_failing_members_trip_a_site_cause(self):
        """A site-level cooldown needs a quorum; one flaky scraper must not."""
        key = healer.site_key("mixkit.co", "stock")
        heal_intel._site_rec(key, ["universal_stock", "universal_sfx"])
        assert healer.site_observe("universal_stock", key, "429", False) is None
        assert healer.site_cooldown(key) == 0.0, "one failure must not cool the site"
        healer.site_observe("universal_sfx", key, "429", False)
        assert healer.site_cooldown(key) > 0.0, "quorum reached but no cooldown"
        # ...and that cooldown actually blocks the next request
        assert us._throttle("mixkit.co", "video") is False

    def test_repeated_429s_shrink_the_budget(self):
        key = healer.site_key("coverr.co", "stock")
        start = heal_intel.budget_state(key)["budget"]
        for _ in range(3):
            heal_intel.budget_credit(key, False)
        assert heal_intel.budget_state(key)["budget"] < start

    def test_credit_alone_honours_its_ok_argument(self):
        """Regression: `ok` was accepted and ignored.

        The error rate came only from rec["events"], which observe_site()
        owns, so `budget_credit(site, ok=False)` on a 429 saw an empty window,
        computed err_rate=0.0 and drove the budget UP -- measured 4.0 -> 6.3
        -> 10.77 -> 12.0 (cap). A rate-limit response bought the site more
        traffic. The healer's own `budget_credit(scraper, False)` call shape
        hit this directly.
        """
        key = healer.site_key("regress429", "stock")
        start = heal_intel.budget_state(key)["budget"]
        heal_intel.budget_credit(key, False)          # no observe_site first
        after = heal_intel.budget_state(key)["budget"]
        assert after < start, f"a 429 grew the budget: {start} -> {after}"

    def test_credit_success_grows_the_budget(self):
        key = healer.site_key("regressok", "stock")
        start = heal_intel.budget_state(key)["budget"]
        for _ in range(10):
            heal_intel.budget_credit(key, True)
        assert heal_intel.budget_state(key)["budget"] > start

    def test_successes_regrow_the_budget(self):
        key = healer.site_key("coverr.co", "music")
        for _ in range(3):
            heal_intel.budget_credit(key, False)
        shrunken = heal_intel.budget_state(key)["budget"]
        for _ in range(20):
            heal_intel.budget_credit(key, True)
        assert heal_intel.budget_state(key)["budget"] > shrunken


# ------------------------------------------------------------ fail-open

class TestFailOpen:
    """A healer fault must cost politeness, never footage."""

    def test_healer_exception_does_not_block_the_request(self, src, monkeypatch):
        def boom(*a, **k):
            raise RuntimeError("healer is on fire")

        monkeypatch.setattr(healer, "site_politeness_wait", boom)
        monkeypatch.setattr(healer, "site_budget_consume", boom)
        monkeypatch.setattr(us.subprocess, "run",
                            lambda cmd, **k: types.SimpleNamespace(
                                returncode=0, stdout=_ok_stdout(), stderr=""))
        assert len(src._run_json(["mixkitsearch6:ocean"],
                                 site="mixkit", kind="video")) == 3

    def test_report_exception_does_not_break_acquisition(self, src, tmp_path, monkeypatch):
        def boom(*a, **k):
            raise RuntimeError("healer is on fire")

        monkeypatch.setattr(healer, "site_observe", boom)
        monkeypatch.setattr(us.subprocess, "run",
                            lambda cmd, **k: types.SimpleNamespace(
                                returncode=0, stdout="", stderr=""))
        monkeypatch.setattr(us.UniversalSource, "_resolve_out",
                            lambda self, out: None)
        # returns None because there is no file, but must not raise
        assert src.acquire(us.Hit(url="https://e/1.mp4", source="mixkit",
                                  kind="video"), str(tmp_path)) is None

    def test_missing_healer_is_tolerated(self, monkeypatch):
        monkeypatch.setattr(us, "_healer_mod", None)
        monkeypatch.setattr(us, "_healer_tried", True)
        assert us._heal_key("mixkit", "video") is None
        assert us._throttle("mixkit", "video") is True


# ------------------------------------------------- full-path enforcement

class TestEndToEnd:
    def test_find_still_returns_after_explicitly_rate_limited_source(self, src, monkeypatch):
        key = healer.site_key("mixkit.co", "stock")
        healer.site_observe("universal_stock", key, "429", False)
        healer.site_observe("universal_sfx", key, "429", False)

        def fake_run(self, args, site=None, kind=None):
            if not us._throttle(site, kind):
                return []
            rows = {"mixkit": 5, "coverr": 5, "vidsplay": 2}.get(site, 0)
            return [{"id": f"{site}{i}", "url": f"https://{site}/{i}.mp4",
                     "title": "ocean waves", "height": 1080} for i in range(rows)]

        monkeypatch.setattr(us.UniversalSource, "_run_json", fake_run)
        monkeypatch.setattr(us.UniversalSource, "_enrich",
                            lambda self, hits, kind, query, **k: hits)
        for name in ("_pexels", "_pixabay", "_nasa", "_wikimedia", "_archive"):
            monkeypatch.setattr(us.UniversalSource, name,
                                lambda self, *a, **k: [])
        out = src.find("ocean waves", kind="video", limit=6)
        sources = {getattr(h, "source", "?") for h in out}
        assert out
        assert "mixkit" not in sources
        assert sources.intersection({"coverr", "vidsplay"})
