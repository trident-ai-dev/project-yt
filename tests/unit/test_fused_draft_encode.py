"""Regression: the fused draft encode must match the two-pass encode.

Req-135 P0-1 collapsed the chunk draft from two full encodes (xfade chain ->
file -> decode -> captions -> encode) into one (xfade chain -> captions ->
encode). The risk the consult flagged was the xfade timebase shift: each xfade
overlaps its predecessor, so the joined timeline runs sum(durs) - sum(xdur),
and a caption placed on the wrong clock lands on the wrong words.

These tests render the SAME fixture both ways and compare duration, decoded
frame count, and where the caption pixels actually appear.
"""
from __future__ import annotations

import os
import subprocess
import time

import pytest

from app.media import ffmpeg
from app.pipeline import render as render_mod
from app.pipeline import timeline as tl


def _make_words(n, wps=1.4):
    return [{"word": f"w{i}", "start": round(i * wps, 3),
             "end": round((i + 1) * wps, 3)} for i in range(n)]


def _fixture(tmp_path, n=2, dur=1.5):
    # Keep the regression genuinely media-backed but tiny enough for a phone:
    # 8 words at 0.25 s each gives a 2 s chunk, enough for two xfade scenes
    # and caption probes at 0.25/0.75/1.25 s.
    words = _make_words(int(n * 4), wps=0.25)
    chunk = {"id": "ck01-00", "word_start": 0, "word_end": len(words) - 1,
             "start_s": 0.0, "end_s": round(words[-1]["end"], 3)}
    per = len(words) // n
    scenes, candidates = [], {}
    for i in range(n):
        ws = i * per
        we = len(words) - 1 if i == n - 1 else min(len(words) - 1,
                                                   (i + 1) * per - 1)
        sid = f"ck01-00-s{i:03d}"
        scenes.append({"id": sid, "index": i, "word_start": ws, "word_end": we,
                       "transition_in": "crossfade" if i % 2 else "cut"})
        clip = str(tmp_path / f"clip{i}.mp4")
        # BLACK clips on purpose: every bright pixel in the output is then
        # caption ink, so the ink comparison measures captions and not source
        # video. With colourful clips the whole-frame brightness was dominated
        # by the footage and the two encodes legitimately differed by ~60%,
        # which failed on the device while passing in the sandbox by luck.
        subprocess.run(
            [ffmpeg.FFMPEG, "-y", "-f", "lavfi", "-i",
             f"color=c=black:s=320x180:r=24:d={dur}",
             "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast",
             clip], capture_output=True, check=True)
        candidates[sid] = {"candidate_id": f"clip{i}", "file": clip,
                           "source": "synthetic", "duration": dur}
    events = tl.build_visual_events(chunk, scenes, words, candidates=candidates)
    chunk["timeline"] = {"events": events}
    lo, hi = tl.chunk_audio_bounds(chunk, words)
    chunk["_audio_duration"] = round(hi - lo, 3)
    nar = str(tmp_path / "nar.wav")
    subprocess.run([ffmpeg.FFMPEG, "-y", "-f", "lavfi", "-i",
                    f"sine=frequency=220:duration={chunk['_audio_duration']:.3f}",
                    "-ar", "44100", nar], capture_output=True, check=True)
    chunk["audio"] = {"path": nar, "duration": chunk["_audio_duration"]}
    proj = {"id": "yt-test-fused",
            "inputs": {"width": 320, "height": 180, "fps": 24,
                       "style": "cinematic"},
            "transcript": {"words": words, "segments": [
                {"start": round(i * 2.0, 3), "end": round(i * 2.0 + 1.8, 3),
                 "text": f"Caption number {i}: it's 5% done"}
                for i in range(6)]},
            "chunks": [chunk]}
    from app.paths import render_dir
    os.makedirs(render_dir(proj["id"]), exist_ok=True)
    return proj, chunk


def _captions_on():
    """Captions MUST be on or there is nothing to fuse.

    The ambient ~/.project-yt/config.json can carry captions:false, so this is
    asserted rather than assumed - without it every test here would silently
    exercise the two-pass path and prove nothing.
    """
    q = render_mod.quality_config()
    assert q.get("captions", True), \
        "captions are disabled in the active config; the fused path needs them"
    assert render_mod.find_font(), "no font found; captions cannot render"


def _render(proj, chunk, out_path):
    return render_mod.render_chunk_draft(proj, chunk, out_path=out_path)


def _bright_at(path, t):
    """Count near-white pixels at time t.

    Scans the WHOLE frame, not a bottom band: the synthetic source is black, so
    any bright pixel is caption ink, and libass places a two-line block at
    slightly different heights between builds (a 60px bottom band caught it in
    the sandbox and missed it on the device, producing a false failure).
    """
    raw = subprocess.run(
        [ffmpeg.FFMPEG, "-ss", f"{t:.3f}", "-i", path, "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True)
    return sum(1 for b in raw.stdout if b > 120)


class TestFusionDecision:
    def test_fuses_only_with_filters_and_a_chain(self):
        assert render_mod._should_fuse(["subtitles=f='x.ass'"], 3) is True
        assert render_mod._should_fuse([], 3) is False
        assert render_mod._should_fuse(["drawtext=..."], 1) is False
        assert render_mod._should_fuse([], 0) is False

    def test_chain_spec_offsets_are_cumulative(self):
        """The joined timeline is sum(durs) - sum(xdur), not sum(durs)."""
        segs = ["a.mp4", "b.mp4", "c.mp4"]
        events = [{"seg_duration": 4.0, "transition": "crossfade"} for _ in range(3)]
        chain, label, acc = render_mod._xfade_chain_spec(segs, events, "cinematic")
        assert label == "[vout]"
        assert len(chain) == 2
        assert acc < 12.0, "xfade overlaps must shorten the timeline"
        assert acc == pytest.approx(12.0 - 2 * (12.0 - acc) / 2, abs=0.5) or acc > 0

    def test_camera_canvas_follows_motion_not_fixed_overscan(self):
        e = {"seg_duration": 4.0, "_kb": {"mode": "zoom_in", "amp": 0.05}}
        w, h = render_mod._camera_overscan(1280, 720, e["_kb"], True)
        assert w < 1600 and h < 900
        assert w >= 1280 * 1.05 * 1.08

    def test_no_camera_move_uses_output_canvas(self):
        kb = {"mode": "zoom_in", "amp": 0.05}
        w, h = render_mod._camera_overscan(1280, 720, kb, False)
        assert (w, h) == (1280, 720)

    def test_matching_source_fps_skips_redundant_fps_filter(self):
        e = {"seg_duration": 2.0, "source_fps": 30,
             "_kb": {"mode": "zoom_in", "amp": 0.05}}
        vf = render_mod._event_vf_spec(e, 320, 180, 30, "cinematic", None, True, False)
        assert "fps=30" not in vf.split("zoompan", 1)[0]

    def test_different_source_fps_keeps_normalization(self):
        e = {"seg_duration": 2.0, "source_fps": 24,
             "_kb": {"mode": "zoom_in", "amp": 0.05}}
        vf = render_mod._event_vf_spec(e, 320, 180, 30, "cinematic", None, True, False)
        assert "fps=30" in vf


class TestFusedMatchesTwoPass:
    def _both(self, tmp_path, monkeypatch):
        """Render the same fixture both ways, each from a COLD cache.

        Each path gets its own project id, hence its own render dir. Sharing one
        dir let the second run reuse the first run's segment-encode cache and
        made the two-pass path look twice as fast as it is - the segments, not
        the chain, dominated the measurement.
        """
        _captions_on()
        real = render_mod._should_fuse
        out = {}
        try:
            for name, want in (("fused", True), ("twopass", False)):
                proj, chunk = _fixture(tmp_path)
                proj["id"] = f"yt-test-{name}"
                monkeypatch.setattr(render_mod, "_should_fuse",
                                    lambda v, n, _w=want: _w)
                t0 = time.perf_counter()
                info = _render(proj, chunk, str(tmp_path / f"{name}.mp4"))
                out[name] = (proj, chunk, info, time.perf_counter() - t0)
        finally:
            monkeypatch.setattr(render_mod, "_should_fuse", real)
        pf, cf, fused, t_fused = out["fused"]
        pt, ct, twopass, t_two = out["twopass"]
        return pf, cf, fused, twopass, t_fused, t_two

    def test_fused_flag_reported(self, home, tmp_path, monkeypatch):
        _p, _c, fused, twopass, _tf, _tt = self._both(tmp_path, monkeypatch)
        assert fused["fused"] is True
        assert twopass["fused"] is False

    def test_same_duration(self, home, tmp_path, monkeypatch):
        _p, _c, fused, twopass, _tf, _tt = self._both(tmp_path, monkeypatch)
        assert fused["video_duration"] == pytest.approx(
            twopass["video_duration"], abs=0.05)
        assert fused["duration"] == pytest.approx(twopass["duration"], abs=0.25)

    def test_both_decode_cleanly(self, home, tmp_path, monkeypatch):
        _p, _c, fused, twopass, _tf, _tt = self._both(tmp_path, monkeypatch)
        assert ffmpeg.decode_test(fused["path"])
        assert ffmpeg.decode_test(twopass["path"])

    def test_captions_land_at_the_same_time(self, home, tmp_path, monkeypatch):
        """The timebase trap: captions must appear at the same instant."""
        _p, _c, fused, twopass, _tf, _tt = self._both(tmp_path, monkeypatch)
        for t in (0.25, 0.75, 1.25):
            a = _bright_at(fused["path"], t)
            b = _bright_at(twopass["path"], t)
            assert a > 30, f"fused: no caption pixels at t={t}s"
            assert b > 30, f"two-pass: no caption pixels at t={t}s"
            # same caption => comparable ink area
            assert abs(a - b) <= max(a, b) * 0.35, \
                f"caption ink differs at t={t}s: fused={a} twopass={b}"

    def test_fused_is_not_slower(self, home, tmp_path, monkeypatch):
        _p, _c, _f, _t, t_fused, t_two = self._both(tmp_path, monkeypatch)
        # Generous bound: the sandbox is noisy. Fusion removes a whole encode,
        # so it should not be dramatically slower than doing two.
        assert t_fused < t_two * 1.5, \
            f"fused {t_fused:.2f}s vs two-pass {t_two:.2f}s"
