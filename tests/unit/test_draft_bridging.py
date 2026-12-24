"""P2-2 (boundary fades in the draft) and P2-1 (parallel chunk drafts).

P2-2: each chunk draft bakes an equal-power fade into its own audio encode, so
merge_chunks becomes a stream copy instead of re-encoding the whole track.
P2-1: chunk drafts may render concurrently, capped at 2 behind a 1800 MB
free-RAM guard, with a PROCESS-WIDE encoder semaphore so two drafts share one
encoder budget instead of opening four MediaCodec instances (rc=245).
"""
from __future__ import annotations

import subprocess
import time

import pytest

from app.media import ffmpeg
from app.pipeline import render as render_mod


# ---------------------------------------------------------------- P2-2


class TestBoundaryFade:
    def test_mid_chunk_fades_both_ends(self):
        f = render_mod._boundary_fade_filter(False, False, 30.0, 0.45)
        assert "t=in:st=0:d=0.450" in f
        assert "t=out:st=29.550:d=0.450" in f
        assert f.count("afade") == 2

    def test_first_chunk_only_fades_out(self):
        f = render_mod._boundary_fade_filter(True, False, 30.0, 0.45)
        assert "t=in" not in f and "t=out" in f

    def test_last_chunk_only_fades_in(self):
        f = render_mod._boundary_fade_filter(False, True, 30.0, 0.45)
        assert "t=in" in f and "t=out" not in f

    def test_single_chunk_needs_no_fade(self):
        assert render_mod._boundary_fade_filter(True, True, 30.0, 0.45) is None

    def test_too_short_to_fade(self):
        """A chunk shorter than two bridges must not be faded into silence."""
        assert render_mod._boundary_fade_filter(False, False, 0.5, 0.45) is None
        assert render_mod._boundary_fade_filter(False, False, 0.9, 0.45) is None

    def test_zero_bridge_disables(self):
        assert render_mod._boundary_fade_filter(False, False, 30.0, 0.0) is None

    def test_equal_power_curve(self):
        assert "curve=qsin" in render_mod._boundary_fade_filter(
            False, False, 30.0, 0.45)

    def test_bridge_mode_defaults_to_draft_fade(self):
        assert render_mod._bridge_mode() == "draft_fade"


class TestMergeFastPath:
    """The merge must stream-copy when every draft carries its own fades."""

    def _drafts(self, tmp_path, n=3, dur=4.0, bridged=True):
        paths = []
        for i in range(n):
            p = str(tmp_path / f"d{i}.mp4")
            af = ["-af", f"afade=t=in:st=0:d=0.45:curve=qsin,"
                         f"afade=t=out:st={dur - 0.45:.3f}:d=0.45:curve=qsin"] \
                if bridged else []
            subprocess.run(
                [ffmpeg.FFMPEG, "-y", "-f", "lavfi", "-i",
                 f"color=c=black:s=320x180:r=24:d={dur}",
                 "-f", "lavfi", "-i", f"sine=frequency=220:duration={dur}",
                 "-pix_fmt", "yuv420p", "-c:v", "libx264",
                 "-preset", "ultrafast", *af,
                 "-c:a", "aac", "-b:a", "128k", "-shortest", p],
                capture_output=True, check=True)
            paths.append(p)
        return paths

    def _proj(self, paths, bridged):
        return {"id": "yt-test-merge",
                "chunks": [{"id": f"c{i}",
                            "draft": {"path": p, "duration": 4.0,
                                      "audio_bridged": bridged,
                                      "bridge_s": 0.45 if bridged else 0.0}}
                           for i, p in enumerate(paths)]}

    def test_fast_path_used_when_bridged(self, home, tmp_path):
        paths = self._drafts(tmp_path)
        out = str(tmp_path / "merged.mp4")
        info = render_mod.merge_chunks(self._proj(paths, True), out)
        assert info["bridge_mode"] == "draft_fade"
        assert info["audio_bridged"] is True
        assert ffmpeg.decode_test(out)
        # stream copy preserves the summed duration: no overlap shortening
        total = sum(ffmpeg.probe(p)["duration"] for p in paths)
        assert info["duration"] == pytest.approx(total, abs=0.6)

    def test_fast_path_is_much_faster(self, home, tmp_path):
        """The claim being bought: no audio re-encode at merge time."""
        fdir = tmp_path / "f"
        sdir = tmp_path / "s"
        fdir.mkdir()
        sdir.mkdir()
        fast = self._drafts(fdir)
        slow = self._drafts(sdir)
        t0 = time.perf_counter()
        render_mod.merge_chunks(self._proj(fast, True), str(fdir / "m.mp4"))
        t_fast = time.perf_counter() - t0
        t0 = time.perf_counter()
        render_mod.merge_chunks(self._proj(slow, False), str(sdir / "m.mp4"))
        t_slow = time.perf_counter() - t0
        assert t_fast < t_slow, f"copy {t_fast:.2f}s vs crossfade {t_slow:.2f}s"

    def test_unbridged_drafts_fall_back_to_crossfade(self, home, tmp_path):
        paths = self._drafts(tmp_path, bridged=False)
        out = str(tmp_path / "merged.mp4")
        info = render_mod.merge_chunks(self._proj(paths, False), out)
        assert info.get("bridge_mode") != "draft_fade"
        assert ffmpeg.decode_test(out)

    def test_partially_bridged_falls_back(self, home, tmp_path):
        """One stale draft without fades must not take the copy path."""
        paths = self._drafts(tmp_path)
        proj = self._proj(paths, True)
        proj["chunks"][1]["draft"]["audio_bridged"] = False
        info = render_mod.merge_chunks(proj, str(tmp_path / "m.mp4"))
        assert info.get("bridge_mode") != "draft_fade"


# ---------------------------------------------------------------- P2-1


class TestEncoderConcurrency:
    def test_slots_are_bounded(self):
        assert 1 <= render_mod.encoder_slots() <= 4

    def test_semaphore_is_a_singleton(self):
        a = render_mod._encode_semaphore()
        b = render_mod._encode_semaphore()
        assert a is b, "a second semaphore would defeat the cap"

    def test_semaphore_blocks_at_the_cap(self):
        """The whole point: more threads than slots must queue, not run."""
        import threading
        sem = render_mod._encode_semaphore()
        cap = render_mod.encoder_slots()
        running = 0
        peak = 0
        lock = threading.Lock()

        def work():
            nonlocal running, peak
            with sem:
                with lock:
                    running += 1
                    peak = max(peak, running)
                time.sleep(0.05)
                with lock:
                    running -= 1

        threads = [threading.Thread(target=work) for _ in range(cap * 3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert peak <= cap, f"peak {peak} exceeded cap {cap}"

    def test_parallel_draft_workers_respects_spec(self):
        from app.resources import mem_available_mb
        w = render_mod.parallel_draft_workers()
        if mem_available_mb() <= 1800:
            assert w == 1
        else:
            assert w == 2, "spec caps parallel drafts at 2"


class TestDraftStageSkipsParallelResult:
    def test_serial_stage_reuses_an_existing_draft(self, home, tmp_path,
                                                   monkeypatch):
        from app.pipeline import stages

        fake = str(tmp_path / "draft.mp4")
        open(fake, "wb").write(b"x" * 100)
        proj = {"id": "p", "chunks": [{"id": "c0",
                                       "draft": {"path": fake,
                                                 "duration": 3.0}}]}
        rendered = []

        def _fake(pj, ch, out_path=None):
            rendered.append(ch["id"])
            return {"path": "new.mp4", "duration": 3.0}

        monkeypatch.setattr("app.pipeline.render.render_chunk_draft", _fake)
        ctx = _FakeCtx(proj, [])
        stages.stage_chunk_draft(ctx, proj, "c0")
        assert rendered == [], "must not re-render a draft already on disk"
        assert proj["chunks"][0]["draft"]["path"] == fake

    def test_serial_stage_renders_when_file_is_gone(self, home, tmp_path,
                                                    monkeypatch):
        from app.pipeline import stages

        proj = {"id": "p", "chunks": [{"id": "c0",
                                       "draft": {"path": str(tmp_path / "no.mp4"),
                                                 "duration": 3.0}}]}
        rendered = []

        def _fake(pj, ch, out_path=None):
            rendered.append(ch["id"])
            return {"path": "new.mp4", "duration": 3.0}

        monkeypatch.setattr("app.pipeline.render.render_chunk_draft", _fake)
        ctx = _FakeCtx(proj, [])
        stages.stage_chunk_draft(ctx, proj, "c0")
        assert rendered == ["c0"], "a wiped work dir must trigger a real render"


class _FakeCtx:
    def __init__(self, proj, calls):
        self.proj, self.calls = proj, calls

    def stage(self, sid, status):
        self.calls.append((sid, status))

    def stage_done(self, sid, extra=None):
        pass

    def emit(self, kind, payload):
        pass

    def save(self, proj):
        pass

    def llm(self, op, ctx, required=True):
        return None
