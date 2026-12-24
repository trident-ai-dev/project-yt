"""Pre-download acceptance gate — rate before a byte is fetched.

These tests are the contract for app/mcp/prerate.py.  Every assertion here is
about something that USED to cost a download and now does not:

  * a candidate the reviewer rejects is never downloaded at all;
  * a candidate whose remote header proves it too small / too quiet is
    rejected without transferring the payload;
  * a candidate that cannot be measured is never rejected for being
    unmeasurable;
  * the gate runs during acquisition, in its own phase, against a two-op
    allowlist — and can only accept or reject.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app import config as app_config  # noqa: E402
from app import state  # noqa: E402
from app.llm import phase  # noqa: E402
from app.media import ffmpeg  # noqa: E402
from app.mcp import prerate  # noqa: E402


# ------------------------------------------------------------------ helpers

def _proj(pid: str = "yt-prerate") -> dict:
    return state.new_project(pid, {"style": "cinematic"})


def _cand(cid: str, **kw) -> dict:
    base = {"candidate_id": cid, "source": "test", "title": f"clip {cid}",
            "direct_url": f"https://example.test/{cid}.mp4",
            "duration": 10.0, "keywords": ["ocean"], "type": "video"}
    base.update(kw)
    return base


@pytest.fixture(autouse=True)
def _clean_probe_cache():
    prerate._clear_probe_cache()
    yield
    prerate._clear_probe_cache()


def _fake_probe(monkeypatch, table: dict):
    """Replace the remote measurement with a lookup table keyed by URL."""
    monkeypatch.setattr(ffmpeg, "probe_remote",
                        lambda url, **kw: table.get(str(url)))
    prerate._clear_probe_cache()


# ================================================================ phase guard

class TestPreRatePhase:
    def test_prerate_is_a_real_phase(self):
        assert phase.PRERATE in phase.PHASES
        assert phase.PRERATE in phase.LLM_ALLOWED

    def test_the_gate_ops_are_legal_in_prerate(self):
        with phase.phase(phase.PRERATE):
            phase.check("footage_review_batch")   # must not raise
            phase.check("audio_review_batch")     # must not raise

    def test_prerate_is_not_a_general_llm_window(self):
        """The gate can accept or reject an asset.  It cannot plan one."""
        with phase.phase(phase.PRERATE):
            for op in ("chunk_planning", "global_blueprint", "scene_planning",
                       "timeline_planning", "final_qc", "footage_review"):
                with pytest.raises(phase.LLMPhaseViolation):
                    phase.check(op)

    def test_acquire_still_refuses_everything(self):
        """Adding the gate must not have opened the acquisition window."""
        with phase.phase(phase.ACQUIRE):
            for op in ("footage_review_batch", "audio_review_batch",
                       "chunk_planning"):
                with pytest.raises(phase.LLMPhaseViolation):
                    phase.check(op)

    def test_the_real_manager_enforces_the_allowlist(self):
        from app.llm.manager import get_manager
        with phase.phase(phase.PRERATE):
            with pytest.raises(phase.LLMPhaseViolation):
                get_manager().run_operation("chunk_planning", {"words": []})

    def test_violations_inside_prerate_are_recorded(self):
        phase.reset()
        with phase.phase(phase.PRERATE):
            with pytest.raises(phase.LLMPhaseViolation):
                phase.check("timeline_planning")
        assert "prerate:timeline_planning" in phase.blocked_attempts()


# ================================================================ header parsing

def _mk_moov(timescale: int, duration: int, w: int = 0, h: int = 0) -> bytes:
    """A minimal moov/mvhd(+tkhd) so the parser has something real to read."""
    mvhd_body = bytes(4)                       # version + flags
    mvhd_body += (0).to_bytes(4, "big") * 2     # ctime, mtime
    mvhd_body += timescale.to_bytes(4, "big")
    mvhd_body += duration.to_bytes(4, "big")
    mvhd = (len(mvhd_body) + 8).to_bytes(4, "big") + b"mvhd" + mvhd_body
    body = mvhd
    if w and h:
        tkhd_body = bytes(4) + (0).to_bytes(4, "big") * 2 + (1).to_bytes(4, "big")
        tkhd_body += bytes(4)                   # reserved
        tkhd_body += (0).to_bytes(2, "big")     # layer
        tkhd_body += (0).to_bytes(2, "big")     # alt group
        tkhd_body += (0).to_bytes(2, "big")     # volume
        tkhd_body += bytes(10)                  # reserved
        tkhd_body += bytes(36)                  # matrix
        tkhd_body += (w << 16).to_bytes(4, "big")
        tkhd_body += (h << 16).to_bytes(4, "big")
        tkhd = (len(tkhd_body) + 8).to_bytes(4, "big") + b"tkhd" + tkhd_body
        trak = (len(tkhd) + 8).to_bytes(4, "big") + b"trak" + tkhd
        body += trak
    return (len(body) + 8).to_bytes(4, "big") + b"moov" + body


class TestHeaderMeasurement:
    def test_mvhd_duration_is_read_from_the_header(self):
        buf = _mk_moov(1000, 12500)
        assert ffmpeg._parse_mvhd_duration(buf) == pytest.approx(12.5)

    def test_mvhd_ignores_a_buffer_without_moov(self):
        assert ffmpeg._parse_mvhd_duration(b"mdat" + b"\x00" * 64) is None

    def test_bitrate_is_size_over_duration(self):
        """The audio gate's whole basis: a 32 kbps rip is caught from a HEAD
        and two range reads, never from a download."""
        import app.media.download as dl

        class _Resp:
            def __init__(self, status=200, headers=None, content=b""):
                self.status_code = status
                self.headers = headers or {}
                self.content = content

        class _Sess:
            def __init__(self, total, buf):
                self.total, self.buf = total, buf

            def head(self, url, **kw):
                return _Resp(200, {"Accept-Ranges": "bytes",
                                   "Content-Length": str(self.total)})

            def get(self, url, headers=None, **kw):
                return _Resp(206, {}, self.buf)

        # 48000 bytes over 12 s = 32 kbps: exactly the rip the gate exists to catch
        total = 48000
        monkey_buf = _mk_moov(1000, 12000)
        orig = dl.http_session
        dl.http_session = lambda timeout: _Sess(total, monkey_buf)
        try:
            info = ffmpeg.probe_remote("https://example.test/a.m4a")
        finally:
            dl.http_session = orig
        assert info is not None
        assert info["duration"] == pytest.approx(12.0)
        assert info["bitrate_kbps"] == pytest.approx(32.0, abs=0.2)
        assert info["size_bytes"] == float(total)

    def test_a_host_without_ranges_yields_nothing_and_rejects_nothing(self):
        import app.media.download as dl

        class _Resp:
            status_code = 200
            headers = {"Accept-Ranges": "none", "Content-Length": "999999"}
            content = b""

        class _Sess:
            def head(self, url, **kw):
                return _Resp()

            def get(self, url, **kw):
                return _Resp()

        orig = dl.http_session
        dl.http_session = lambda timeout: _Sess()
        try:
            assert ffmpeg.probe_remote("https://example.test/b.mp4") is None
        finally:
            dl.http_session = orig


# ================================================================ technical gate

class TestTechnicalGate:
    def test_video_below_the_resolution_floor_is_rejected_without_download(self, home, monkeypatch):
        _fake_probe(monkeypatch, {
            "https://example.test/small.mp4": {"width": 640, "height": 360,
                                               "size_bytes": 3.0e7},
            "https://example.test/big.mp4": {"width": 1920, "height": 1080,
                                             "size_bytes": 4.0e7},
        })
        kept, rej = prerate.technical_gate(
            [_cand("small"), _cand("big", direct_url="https://example.test/big.mp4")],
            "video", {"min_width": 1280, "min_height": 720})
        assert [c["candidate_id"] for c in kept] == ["big"]
        assert [c["candidate_id"] for c in rej] == ["small"]
        assert any("below" in r for r in rej[0]["prerate_technical"])

    def test_an_unmeasurable_candidate_is_never_rejected(self, home, monkeypatch):
        """Silence is not evidence. A host with no range support says nothing
        about whether the clip is usable."""
        _fake_probe(monkeypatch, {"https://example.test/x.mp4": None})
        kept, rej = prerate.technical_gate([_cand("x")], "video",
                                          {"min_width": 1920, "min_height": 1080})
        assert len(kept) == 1 and not rej

    def test_a_quiet_audio_file_is_rejected_before_download(self, home, monkeypatch):
        _fake_probe(monkeypatch, {
            "https://example.test/rip.mp3": {"duration": 200.0,
                                             "bitrate_kbps": 32.0,
                                             "size_bytes": 8.0e5},
            "https://example.test/good.mp3": {"duration": 200.0,
                                              "bitrate_kbps": 256.0,
                                              "size_bytes": 6.4e6},
        })
        kept, rej = prerate.technical_gate(
            [_cand("rip", direct_url="https://example.test/rip.mp3"),
             _cand("good", direct_url="https://example.test/good.mp3")],
            "music", {"min_duration": 2, "max_duration": 600})
        assert [c["candidate_id"] for c in kept] == ["good"]
        assert "32 kbps < 96 kbps" in rej[0]["prerate_technical"]

    def test_short_audio_is_rejected_on_measured_duration(self, home, monkeypatch):
        _fake_probe(monkeypatch, {"https://example.test/t.mp4":
                                  {"duration": 0.4, "bitrate_kbps": 192.0}})
        kept, rej = prerate.technical_gate([_cand("t")], "sfx",
                                           {"min_duration": 2.0})
        assert not kept and len(rej) == 1
        assert "0.4s < min 2.0s" in rej[0]["prerate_technical"]

    def test_dimensions_are_never_applied_to_audio(self, home, monkeypatch):
        """Embedded cover art reports as a video stream; a 400x400 JPEG on an
        MP3 must not be read as 'this song is 400 pixels wide'."""
        _fake_probe(monkeypatch, {"https://example.test/m.mp3":
                                  {"width": 400, "height": 400,
                                   "duration": 180.0, "bitrate_kbps": 192.0}})
        kept, rej = prerate.technical_gate([_cand("m")], "music",
                                           {"min_width": 1280, "min_height": 720})
        assert len(kept) == 1 and not rej

    def test_measurement_is_parallel_and_cached(self, home, monkeypatch):
        calls = []

        def _slow(url, **kw):
            calls.append(url)
            return {"width": 1920, "height": 1080}

        monkeypatch.setattr(ffmpeg, "probe_remote", _slow)
        prerate._clear_probe_cache()
        cands = [_cand(f"c{i}", direct_url=f"https://example.test/{i}.mp4")
                 for i in range(6)]
        out = prerate.measure(cands, "video")
        assert all(c["probe"].get("width") == 1920 for c in out)
        assert len(calls) == 6
        prerate.measure(cands, "video")           # second pass hits the cache
        assert len(calls) == 6


# ================================================================ semantic gate

class TestSemanticGate:
    def test_a_rejected_candidate_never_reaches_the_download(self, home, monkeypatch):
        """The headline behaviour: the reviewer says no, so nothing is fetched."""
        proj = _proj()
        monkeypatch.setattr(prerate, "_run_batch", lambda p, op, ctx, n: [
            {"candidate_id": ctx["entries"][i]["candidate"]["candidate_id"],
             "approved": (i != 0), "reason": "wrong subject"}
            for i in range(len(ctx["entries"]))])
        _fake_probe(monkeypatch, {})
        viable, info = prerate.gate_footage(
            proj, {"id": "s1", "intent": "ocean waves", "keywords": ["ocean"]},
            [_cand("a"), _cand("b"), _cand("c")])
        assert [c["candidate_id"] for c in viable] == ["b", "c"]
        assert info["semantic_rejected"] == 1
        assert info["hard_rejected"] == 1
        assert state.load("yt-prerate")["stats"]["downloads_avoided"] == 1

    def test_one_call_covers_the_whole_shortlist(self, home, monkeypatch):
        """Batching is the point: a shortlist must not cost one call each."""
        proj = _proj("yt-prerate-batch")
        calls = []

        def _batch(p, op, ctx, n):
            calls.append(op)
            return [{"approved": True} for _ in ctx["entries"]]

        monkeypatch.setattr(prerate, "_run_batch", _batch)
        _fake_probe(monkeypatch, {})
        prerate.gate_footage(proj, {"id": "s1"}, [_cand(f"c{i}") for i in range(8)])
        assert len(calls) == 1, "eight candidates must be rated in ONE call"
        assert calls[0] == prerate.OP_FOOTAGE

    def test_shortlist_deeper_than_the_batch_size_splits_into_blocks(self, home, monkeypatch):
        proj = _proj("yt-prerate-split")
        cfg = app_config.load()
        cfg["quality"]["prerate"]["candidates_per_call"] = 4
        cfg["quality"]["prerate"]["shortlist"] = 8
        app_config.save(cfg)
        calls = []
        monkeypatch.setattr(prerate, "_run_batch",
                            lambda p, op, ctx, n: (calls.append(len(ctx["entries"])),
                                                   [{"approved": True}
                                                    for _ in ctx["entries"]])[1])
        _fake_probe(monkeypatch, {})
        prerate.gate_footage(proj, {"id": "s1"}, [_cand(f"c{i}") for i in range(12)])
        assert calls == [4, 4], "only the shortlist is rated, in batch-sized blocks"

    def test_decisions_without_ids_are_recovered_by_position(self, home, monkeypatch):
        """Small models omit candidate_id; the entries went out in order."""
        proj = _proj("yt-prerate-pos")
        monkeypatch.setattr(prerate, "_run_batch",
                            lambda p, op, ctx, n: [{"approved": False},
                                                   {"approved": True}])
        _fake_probe(monkeypatch, {})
        viable, info = prerate.gate_footage(proj, {"id": "s1"},
                                            [_cand("first"), _cand("second")])
        assert [c["candidate_id"] for c in viable] == ["second"]
        assert info["semantic_rejected"] == 1

    def test_an_unavailable_reviewer_fails_open(self, home, monkeypatch):
        """A missing pre-rate degrades to the old order, never to no footage."""
        proj = _proj("yt-prerate-open")
        monkeypatch.setattr(prerate, "_run_batch", lambda p, op, ctx, n: None)
        _fake_probe(monkeypatch, {})
        viable, info = prerate.gate_footage(proj, {"id": "s1"},
                                            [_cand("a"), _cand("b")])
        assert len(viable) == 2
        assert info["skipped"] == "reviewer unavailable"

    def test_a_disabled_gate_changes_nothing(self, home, monkeypatch):
        proj = _proj("yt-prerate-off")
        cfg = app_config.load()
        cfg["quality"]["prerate"]["enabled"] = False
        app_config.save(cfg)
        called = []
        monkeypatch.setattr(prerate, "_run_batch",
                            lambda *a, **k: called.append(1) or [])
        viable, info = prerate.gate_footage(proj, {"id": "s1"}, [_cand("a")])
        assert len(viable) == 1 and not called
        assert info["skipped"] == "prerate disabled"

    def test_audio_uses_the_audio_op_and_the_spec(self, home, monkeypatch):
        proj = _proj("yt-prerate-audio")
        seen = {}

        def _batch(p, op, ctx, n):
            seen["op"] = op
            seen["entry"] = ctx["entries"][0]
            return [{"approved": True} for _ in ctx["entries"]]

        monkeypatch.setattr(prerate, "_run_batch", _batch)
        monkeypatch.setattr(prerate, "probe_enabled", lambda: False)
        prerate.gate_audio(proj, {"category": "music", "mood": "epic",
                                  "keywords": ["orchestra"]},
                           [_cand("m1")])
        assert seen["op"] == prerate.OP_AUDIO
        assert seen["entry"]["category"] == "music"
        assert seen["entry"]["spec"]["mood"] == "epic"

    def test_sfx_and_music_are_both_gated(self, home, monkeypatch):
        for cat in ("sfx", "music", "ambience"):
            proj = _proj(f"yt-prerate-{cat}")
            monkeypatch.setattr(prerate, "_run_batch",
                                lambda p, op, ctx, n: [{"approved": True}])
            monkeypatch.setattr(prerate, "probe_enabled", lambda: False)
            viable, info = prerate.gate_audio(
                proj, {"category": cat, "kind": "whoosh"}, [_cand("x")])
            assert len(viable) == 1, cat
            assert info["calls"] == 1, cat

    def test_the_reviewer_only_sees_metadata(self, home, monkeypatch):
        """No file paths, no bytes on disk — that is what makes rating
        possible before download."""
        proj = _proj("yt-prerate-meta")
        captured = {}

        def _batch(p, op, ctx, n):
            captured["ctx"] = ctx
            return [{"approved": True} for _ in ctx["entries"]]

        monkeypatch.setattr(prerate, "_run_batch", _batch)
        monkeypatch.setattr(prerate, "probe_enabled", lambda: False)
        cand = _cand("m1", file="/data/data/secret/local.mp4",
                     local_path="/tmp/nope.mp4")
        prerate.gate_footage(proj, {"id": "s1"}, [cand])
        sent = str(captured["ctx"])
        assert "/data/data/secret" not in sent
        assert "/tmp/nope.mp4" not in sent
        assert "clip m1" in sent           # the title IS sent


# ================================================================ accounting

class TestAccounting:
    def test_rejections_are_counted_and_bytes_are_attributed(self, home, monkeypatch):
        proj = _proj("yt-prerate-stats")
        _fake_probe(monkeypatch, {
            "https://example.test/a.mp4": {"width": 1920, "height": 1080,
                                           "size_bytes": 30_000_000},
            "https://example.test/b.mp4": {"width": 1920, "height": 1080,
                                           "size_bytes": 45_000_000},
        })
        monkeypatch.setattr(prerate, "_run_batch",
                            lambda p, op, ctx, n: [{"approved": True},
                                                   {"approved": False}])
        prerate.gate_footage(proj, {"id": "s1"},
                             [_cand("a"), _cand("b",
                                                direct_url="https://example.test/b.mp4")])
        st = state.load("yt-prerate-stats")["stats"]
        assert st["prerated"] == 2
        assert st["prerate_approved"] == 1
        assert st["prerate_rejected"] == 1
        assert st["downloads_avoided"] == 1
        assert st["bytes_saved"] == 45_000_000

    def test_summary_reports_an_accept_rate(self, home, monkeypatch):
        proj = _proj("yt-prerate-sum")
        proj["stats"].update({"prerated": 10, "prerate_approved": 6,
                              "prerate_rejected": 4, "downloads_avoided": 4,
                              "bytes_saved": 1024})
        s = prerate.summary(proj)
        assert s["accept_rate"] == pytest.approx(0.6)
        assert s["bytes_saved"] == 1024

    def test_bump_is_serialised_across_threads(self, home):
        import threading
        proj = _proj("yt-prerate-threads")
        threads = [threading.Thread(target=prerate.bump, args=(proj, "prerated", 1))
                   for _ in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert state.load("yt-prerate-threads")["stats"]["prerated"] == 50

    def test_unknown_stat_keys_are_ignored(self, home):
        proj = _proj("yt-prerate-unknown")
        prerate.bump(proj, "not_a_real_key", 5)
        assert "not_a_real_key" not in state.load("yt-prerate-unknown")["stats"]


# ==================================================== the batch reviewers honour it

class TestVerifyPhaseDoesNotReAsk:
    def _entries(self, approved: bool):
        cand = _cand("c1")
        cand["prerate"] = {"approved": approved, "reason": "fits the scene"}
        return [({"id": "s1"}, cand, {"path": "/x/c1.mp4"})]

    def test_a_prerated_clip_is_not_reviewed_again(self, home, monkeypatch):
        proj = _proj("yt-prerate-verify")
        from app.mcp import select as sel
        called = []
        monkeypatch.setattr(sel, "get_manager",
                            lambda: called.append(1) or None)
        out = sel.review_footage_batch(proj, self._entries(True))
        assert out["s1"]["approved"] is True
        assert out["s1"]["prerated"] is True
        assert not called, "a pre-accepted clip must not cost a second call"
        assert state.load("yt-prerate-verify")["stats"]["saved_details"] \
            .get("footage_batch_prerated") == 1

    def test_a_clip_the_gate_never_saw_still_gets_reviewed(self, home, monkeypatch):
        proj = _proj("yt-prerate-verify2")
        from app.mcp import select as sel
        cand = _cand("c2")                    # no prerate key at all
        entries = [({"id": "s1"}, cand, {"path": "/x/c2.mp4"})]
        monkeypatch.setattr(sel, "_auto_approve_footage", lambda p, e: None)

        class _Mgr:
            def run_operation(self, op, ctx, **kw):
                return ({"decisions": [{"scene_id": "s1", "approved": False,
                                        "reason": "no"}]},
                        {"tokens_in": 1, "tokens_out": 1})

        monkeypatch.setattr(sel, "get_manager", lambda: _Mgr())
        out = sel.review_footage_batch(proj, entries)
        assert out["s1"]["approved"] is False

    def test_audio_assets_prerated_are_settled_without_a_call(self, home, monkeypatch):
        proj = _proj("yt-prerate-verify3")
        from app.mcp import select as sel
        cand = _cand("a1", type="audio")
        cand["prerate"] = {"approved": True, "reason": "fits"}
        entries = [{"key": "music:epic", "category": "music",
                    "spec": {"category": "music", "mood": "epic"},
                    "candidate": cand, "file": "/x/a1.mp3"}]
        called = []
        monkeypatch.setattr(sel, "get_manager", lambda: called.append(1) or None)
        out = sel.review_audio_batch(proj, entries)
        assert out["music:epic"]["approved"] is True
        assert not called


# ================================================================ wiring

class TestAcquisitionUsesTheGate:
    def test_footage_acquisition_calls_the_gate_before_downloading(self, home, monkeypatch):
        """Proof of ORDER, which is the entire request: gate first, bytes second."""
        from app.mcp import select as sel
        order = []
        proj = _proj("yt-prerate-wire")

        monkeypatch.setattr(sel, "parallel_search",
                            lambda cat, q, o, pid: {
                                "searched": ["s1"],
                                "candidates": [_cand("c1"), _cand("c2")]})
        monkeypatch.setattr(sel.norm, "deduplicate", lambda c: (list(c), 0))
        monkeypatch.setattr(sel.norm, "technical_filter", lambda c, r: (list(c), 0))
        monkeypatch.setattr(sel.rankmod, "rank",
                            lambda c, s, u=None, l=None, top_n=None: list(c))
        monkeypatch.setattr(prerate, "probe_enabled", lambda: False)

        def _gate(p, scene, cands, req=None):
            order.append("gate")
            return cands[:1], {"technical_rejected": 0, "semantic_rejected": 0,
                               "hard_rejected": 0, "skipped": None, "calls": 1}

        monkeypatch.setattr(sel.prerate, "gate_footage", _gate)

        def _dl(p, c, o=None, r=None):
            order.append("download")
            return {"path": "/x/c1.mp4", "size_bytes": 100}

        monkeypatch.setattr(sel, "_download_candidate", _dl)
        monkeypatch.setattr(sel, "_bump_download_stats", lambda p, n: None)
        cand, info, stats = sel.acquire_footage_candidate(
            proj, {"id": "s1", "intent": "ocean", "keywords": ["ocean"],
                   "min_duration": 3, "max_duration": 20}, {})
        assert order.index("gate") < order.index("download"), \
            "the gate must run BEFORE any transfer"
        assert cand["candidate_id"] == "c1"

    def test_a_wholly_rejected_shortlist_downloads_nothing(self, home, monkeypatch):
        from app.mcp import select as sel
        proj = _proj("yt-prerate-wire2")
        downloaded = []
        monkeypatch.setattr(sel, "parallel_search",
                            lambda cat, q, o, pid: {
                                "searched": ["s1"],
                                "candidates": [_cand("c1"), _cand("c2")]})
        monkeypatch.setattr(sel.norm, "deduplicate", lambda c: (list(c), 0))
        monkeypatch.setattr(sel.norm, "technical_filter", lambda c, r: (list(c), 0))
        monkeypatch.setattr(sel.rankmod, "rank",
                            lambda c, s, u=None, l=None, top_n=None: list(c))
        monkeypatch.setattr(sel.prerate, "gate_footage",
                            lambda p, s, c, r=None: ([], {
                                "technical_rejected": 0, "semantic_rejected": 2,
                                "hard_rejected": 2, "skipped": None, "calls": 1}))
        monkeypatch.setattr(sel, "_download_candidate",
                            lambda *a, **k: downloaded.append(1) or {})
        from app.mcp import healer
        monkeypatch.setattr(healer, "retry_budget_allow", lambda: False)
        with pytest.raises(RuntimeError):
            sel.acquire_footage_candidate(
                proj, {"id": "s1", "intent": "ocean", "keywords": ["ocean"]}, {})
        assert not downloaded, "a rejected candidate must never be fetched"

    def test_audio_acquisition_downloads_only_an_accepted_candidate(self, home, monkeypatch):
        from app.mcp import select as sel
        proj = _proj("yt-prerate-wire3")
        downloaded = []
        monkeypatch.setattr(sel, "parallel_search",
                            lambda cat, q, o, pid: {
                                "searched": ["s1"],
                                "candidates": [_cand("m1", type="audio"),
                                               _cand("m2", type="audio"),
                                               _cand("m3", type="audio")]})
        monkeypatch.setattr(sel.norm, "deduplicate", lambda c: (list(c), 0))
        monkeypatch.setattr(sel.norm, "technical_filter", lambda c, r: (list(c), 0))
        monkeypatch.setattr(sel.rankmod, "rank",
                            lambda c, s, u=None, top_n=None: list(c))

        # the gate rejects the first two candidates and accepts only the third
        def _gate(p, spec, c, r=None):
            kept = [x for x in c if x["candidate_id"] == "m3"]
            for k in kept:
                k["prerate"] = {"approved": True}
            return kept, {"technical_rejected": 0, "semantic_rejected": 2,
                          "hard_rejected": 2, "skipped": None, "calls": 1}

        monkeypatch.setattr(sel.prerate, "gate_audio", _gate)

        def _dl(p, c, o=None, r=None):
            downloaded.append(c["candidate_id"])
            return {"path": f"/x/{c['candidate_id']}.mp3", "size_bytes": 100}

        monkeypatch.setattr(sel, "_download_candidate", _dl)
        monkeypatch.setattr(sel, "_bump_download_stats", lambda p, n: None)
        got = sel.acquire_audio(proj, {"category": "music", "mood": "epic",
                                       "keywords": ["orchestra"]}, {})
        assert downloaded == ["m3"], \
            f"only the accepted candidate may be fetched, got {downloaded}"
        assert got["prerated"] is True
