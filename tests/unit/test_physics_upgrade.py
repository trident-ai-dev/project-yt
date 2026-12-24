"""Physics/maths upgrade regression tests (research-backed pass).

Covered: smoothstep Ken Burns ease, film-physics grade (unsharp +
cos4 vignette), shot-type camera amplitude, silence-aware cut points,
full-jitter backoff, adaptive timeouts, enriched error classification,
download resume (Range), segment encode cache, pixabay size ladder,
parser transfer between sibling scrapers.
"""

# NOTE: classes that imported app.mcp.scrapers.{stock_pexels,stock_pixabay,
# audio_mixkit,sfx_freesound} were removed here. Those modules do not exist;
# the per-site scraper layer was replaced by app/mcp/universal_source.py, the
# yt-dlp stocksearch plugin and app/mcp/resilient.py. The tests could not
# import, so they asserted nothing while inflating apparent coverage. The live
# replacements are covered by test_source_selection.py and test_bugscan_detectors.py.
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app import config as app_config  # noqa: E402
from app.mcp import heal_math  # noqa: E402
from app.mcp import healer  # noqa: E402
from app.media import ffmpeg as ff  # noqa: E402
from app.pipeline import render as R  # noqa: E402
from app.pipeline import timeline as tl  # noqa: E402


def _words(n, wps=2.5):
    return [{"i": i, "word": f"w{i}", "start": i / wps,
             "end": i / wps + 1 / wps} for i in range(n)]


class TestSmoothstepEase:
    def test_zoompan_uses_smoothstep(self):
        kb = {"mode": "zoom_in", "amp": 0.05}
        spec = R.kb_zoompan(kb, 4.0, 24.0, 640, 360)
        assert "min(1,max(0,on/" in spec
        assert "3-2*" in spec              # e^2(3-2e)
        assert "cos(PI" not in spec        # old cosine ease gone

    def test_smoothstep_zoompan_renders(self, tmp_path):
        """Real ffmpeg: the nested min/max expression must parse and
        produce a valid frame."""
        src = str(tmp_path / "src.mp4")
        ff.generate_synthetic_video(
            {"colors": ["0x013a63", "0x1d6fa5", "0x90e0ef"], "motion": "slow"},
            src, 3.0, 640, 360, seed=1)
        event = {"clip_file": src, "seg_duration": 2.5,
                 "source_start": 0.0, "source_end": 2.5,
                 "id": "e0", "_kb": {"mode": "zoom_in", "amp": 0.05}}
        out = str(tmp_path / "seg.mp4")
        R.render_event_segment(event, 640, 360, 24.0, out)
        assert os.path.exists(out)
        assert ff.probe(out)["video"] is not None


class TestFilmPhysicsGrade:
    def test_grade_includes_unsharp_and_vignette(self, home):
        q = app_config.load()["quality"]
        assert q["sharpen"] is True and q["vignette"] is True
        filters = R._grade_filters({}, "cinematic", ["blue"])
        assert any(f.startswith("unsharp=5:5:0.5") for f in filters)
        assert any(f == "vignette=PI/6" for f in filters)

    def test_grade_flags_disable(self, home, monkeypatch):
        import app.pipeline.render as RM
        monkeypatch.setattr(RM, "quality_config",
                            lambda: {"sharpen": False, "vignette": False})
        filters = R._grade_filters({}, "cinematic", None)
        assert not any("unsharp" in f for f in filters)
        assert not any("vignette" in f for f in filters)

    def test_grade_renders_with_new_filters(self, tmp_path):
        src = str(tmp_path / "src.mp4")
        ff.generate_synthetic_video(
            {"colors": ["0x013a63", "0x1d6fa5", "0x90e0ef"], "motion": "slow"},
            src, 2.0, 640, 360, seed=2)
        event = {"clip_file": src, "seg_duration": 1.5,
                 "source_start": 0.0, "source_end": 1.5,
                 "id": "e0", "_kb": {}}
        out = str(tmp_path / "seg2.mp4")
        R.render_event_segment(event, 640, 360, 24.0, out,
                               style="cinematic", palette=["blue"])
        assert ff.probe(out)["video"] is not None


class TestShotTypeAmplitude:
    def test_close_shots_travel_less(self):
        words = _words(30)
        chunk = {"id": "ck01-00", "word_start": 0, "word_end": 29,
                 "index": 0, "chapter_index": 1, "style": "cinematic",
                 "start_s": 0.0, "end_s": 12.0}
        base = {"id": "s0", "word_start": 0, "word_end": 29,
                "min_duration": 3, "max_duration": 10,
                "transition_in": "cut", "shot_type": "wide"}
        close = dict(base, id="s1", shot_type="close")
        cands = {s["id"]: {"candidate_id": s["id"], "file": "/x.mp4",
                           "duration": 30.0} for s in (base, close)}
        ev_w = tl.build_visual_events(chunk, [base], words, candidates=cands)[0]
        ev_c = tl.build_visual_events(chunk, [close], words, candidates=cands)[0]
        assert ev_w["_kb"]["amp"] > ev_c["_kb"]["amp"], (
            "wide shots travel more than close shots")


class TestSilenceAwareCuts:
    def test_silence_boundary_prefers_true_silence(self):
        # word gap 2.0→3.0; a detected silence 2.2–2.7 → midpoint 2.45
        b = tl._silence_boundary(2.0, 3.0, [(2.2, 2.7)], 0.0, 10.0)
        assert b == pytest.approx(2.45, abs=0.01)

    def test_silence_boundary_ignores_short_or_outside(self):
        assert tl._silence_boundary(2.0, 3.0, [(2.2, 2.3)], 0.0, 10.0) is None
        assert tl._silence_boundary(2.0, 3.0, [(5.0, 5.6)], 0.0, 10.0) is None

    def test_silences_feed_events(self):
        words = _words(30)
        chunk = {"id": "ck01-00", "word_start": 0, "word_end": 29,
                 "index": 0, "chapter_index": 1, "style": "cinematic",
                 "start_s": 0.0, "end_s": 12.0}
        scenes = [
            {"id": "s0", "word_start": 0, "word_end": 14,
             "min_duration": 3, "max_duration": 10, "transition_in": "cut"},
            {"id": "s1", "word_start": 15, "word_end": 29,
             "min_duration": 3, "max_duration": 10, "transition_in": "cut"},
        ]
        cands = {s["id"]: {"candidate_id": s["id"], "file": "/x.mp4",
                           "duration": 30.0} for s in scenes}
        # words 14 ends at ~5.96s; word 15 starts at 6.0s → tiny gap; use
        # a silence spanning it
        gap_lo = words[14]["end"]
        gap_hi = words[15]["start"]
        mid = (gap_lo + gap_hi) / 2
        sil = [(max(0.0, mid - 0.15), mid + 0.15)]
        evs = tl.build_visual_events(chunk, scenes, words,
                                     candidates=cands, silences=sil)
        assert len(evs) == 2
        # boundary between events must equal the silence midpoint
        assert evs[1]["timeline_start"] == pytest.approx(mid, abs=0.05)

    def test_detect_silences_on_real_audio(self, tmp_path):
        """Real ffmpeg pass: generated audio with a true silent gap."""
        import subprocess
        src = str(tmp_path / "s.mp3")
        subprocess.run(
            [ff.FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
             "-f", "lavfi",
             "-i", ("sine=frequency=440:duration=2,"
                    "volume='if(between(t\\,1.0\\,1.6)\\,0\\,1)':eval=frame"),
             "-c:a", "libmp3lame", src], check=True)
        sils = ff.detect_silences(src)
        assert any(abs(e - s) >= 0.4 for s, e in sils), sils


class TestJitterAndAdaptiveTimeout:
    def test_full_jitter_bounds(self):
        for i in range(20):
            d = heal_math.full_jitter_backoff(1.0, 30.0, 3)
            assert 0.0 <= d <= 8.0   # min(cap=30, 1*2^3=8)

    def test_adaptive_timeout_math(self):
        # p95 of log-normal(mu=2, sigma=0.5) ≈ exp(2+0.82)=16.8 → *1.5=25
        t = heal_math.adaptive_timeout_from_latency(2.0, 0.5)
        assert 20 <= t <= 30
        # slow site: mu=4, sigma=0.6 → clamped to ceiling 90
        t2 = heal_math.adaptive_timeout_from_latency(4.0, 0.6)
        assert t2 == 90.0
        # floor respected
        t3 = heal_math.adaptive_timeout_from_latency(0.2, 0.1)
        assert t3 == 5.0


class TestErrorClassification:
    def test_provider_outage_classes(self):
        assert healer.classify_error("Service temporarily overloaded") == "site_down"
        assert healer.classify_error("Model is unavailable") == "site_down"
        assert healer.classify_error("Upstream request failed") == "site_down"

    def test_tls_classes_transient(self):
        assert healer.classify_error("SSL handshake failed") == "transient"
        assert healer.classify_error("http2 error") == "transient"
        assert healer.classify_error("too many redirects") == "transient"

    def test_blocked_still_blocked(self):
        assert healer.classify_error("403 challenge anti-bot") == "blocked"


class TestDownloadResume:
    def test_resume_appends_with_206(self, tmp_path, monkeypatch):
        from app.media import download as dl
        import hashlib, json
        url = "http://x/f.mp4"
        part = tmp_path / "f.mp4.part"
        part.write_bytes(b"A" * 10)   # 10 bytes already downloaded
        resume_meta = part.with_suffix(part.suffix + ".resume.json")
        resume_meta.write_text(json.dumps({
            "url_sha256": hashlib.sha256(url.encode("utf-8")).hexdigest(),
            "validator_key": "etag", "validator_value": '"stable-v1"', "total": 20,
        }), encoding="utf-8")

        class Resp:
            status_code = 206
            headers = {"Content-Range": "bytes 10-19/20", "ETag": '"stable-v1"'}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

            def raise_for_status(self):
                pass

            def iter_content(self, chunk_size):
                yield b"B" * 10

        class Session:
            def __init__(self, timeout=None):
                pass

            def get(self, url, stream=True, timeout=300, headers=None):
                assert headers and headers.get("Range") == "bytes=10-"
                assert headers.get("If-Range") == '"stable-v1"'
                return Resp()

        monkeypatch.setattr(dl, "http_session", lambda **k: Session())
        monkeypatch.setattr(dl.ffmpeg, "validate_media", lambda *a, **k: {})
        info = dl.download(url, str(tmp_path / "f.mp4"),
                           verify_media=False, parallel=False)
        assert info["size_bytes"] == 20
        assert (tmp_path / "f.mp4").read_bytes() == b"A" * 10 + b"B" * 10

    def test_restarts_when_server_ignores_range(self, tmp_path, monkeypatch):
        from app.media import download as dl
        part = tmp_path / "f2.mp4.part"
        part.write_bytes(b"STALE")

        class Resp:
            status_code = 200

            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

            def raise_for_status(self):
                pass

            def iter_content(self, chunk_size):
                yield b"FRESH"

        class Session:
            def __init__(self, timeout=None):
                pass

            def get(self, url, stream=True, timeout=300, headers=None):
                return Resp()

        monkeypatch.setattr(dl, "http_session", lambda **k: Session())
        monkeypatch.setattr(dl.ffmpeg, "validate_media", lambda *a, **k: {})
        dl.download("http://x/f2.mp4", str(tmp_path / "f2.mp4"),
                    verify_media=False)
        assert (tmp_path / "f2.mp4").read_bytes() == b"FRESH"

    def test_part_kept_on_failure_for_resume(self, tmp_path, monkeypatch):
        from app.media import download as dl

        class Resp:
            status_code = 200

            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

            def raise_for_status(self):
                pass

            def iter_content(self, chunk_size):
                yield b"PARTIAL"
                raise RuntimeError("connection dropped mid-stream")

        class Session:
            def __init__(self, timeout=None):
                pass

            def get(self, url, stream=True, timeout=300, headers=None):
                return Resp()

        monkeypatch.setattr(dl, "http_session", lambda **k: Session())
        with pytest.raises(RuntimeError):
            dl.download("http://x/f3.mp4", str(tmp_path / "f3.mp4"),
                        verify_media=False)
        # the partial bytes survive → the next attempt resumes from here
        assert (tmp_path / "f3.mp4.part").read_bytes() == b"PARTIAL"


class TestSegmentCache:
    def test_unchanged_segment_skips_encode(self, tmp_path, monkeypatch):
        src = str(tmp_path / "clip.mp4")
        ff.generate_synthetic_video(
            {"colors": ["0x013a63", "0x1d6fa5", "0x90e0ef"], "motion": "slow"},
            src, 3.0, 640, 360, seed=3)
        event = {"id": "e0", "clip_file": src, "seg_duration": 2.0,
                 "source_start": 0.0, "source_end": 2.0,
                 "_kb": {"mode": "zoom_in", "amp": 0.05},
                 "seg_start": 0.0, "seg_end": 2.0,
                 "timeline_start": 0.0, "timeline_end": 2.0,
                 "transition": "cut", "emphasis": "standard",
                 "shot_type": "wide", "scene_id": "s0",
                 "word_start": 0, "word_end": 0,
                 "clip_id": "c", "clip_source": "s", "index": 0}

        calls = {"n": 0}
        orig = R.render_event_segment

        def counting(*a, **k):
            calls["n"] += 1
            return orig(*a, **k)

        monkeypatch.setattr(R, "render_event_segment", counting)
        # monkeypatch rdir via chunk render path is heavy; call the
        # cache helpers directly through a mini-render using
        # render_chunk_draft twice
        import app.paths as paths_mod
        monkeypatch.setattr(paths_mod, "render_dir", lambda pid: tmp_path)

        proj = {
            "id": "yt-segc", "inputs": {"width": 640, "height": 360,
                                        "fps": 24, "style": "cinematic",
                                        "audio_name": "t"},
            "blueprint": {"project_title": "T",
                          "visual_language": {"palette": ["blue"]}},
            "transcript": {"segments": []},
            "chunks": [{"id": "ck01-00"}],
        }
        chunk = {
            "id": "ck01-00", "chapter_index": 1, "index": 0,
            "start_s": 0.0, "end_s": 2.0,
            "timeline": {"events": [event]},
            "_audio_bounds": [0.0, 2.0], "_audio_duration": 2.0,
            "audio": {"path": str(tmp_path / "a.m4a"), "assets": {}},
        }
        import subprocess
        subprocess.run([ff.FFMPEG, "-hide_banner", "-loglevel", "error",
                        "-y", "-f", "lavfi", "-i",
                        "sine=frequency=440:duration=2", "-c:a", "aac",
                        chunk["audio"]["path"]], check=True)
        # config: captions/title off → no font needed
        import app.config as cfgmod
        cfg = cfgmod.load()
        cfg["quality"]["captions"] = False
        cfg["quality"]["title_overlay"] = False
        cfgmod.save(cfg)

        out1 = R.render_chunk_draft(proj, chunk)
        n1 = calls["n"]
        assert out1["path"] and os.path.exists(out1["path"])
        out2 = R.render_chunk_draft(proj, chunk)
        assert os.path.exists(out2["path"])
        assert calls["n"] == n1, "second render must reuse cached segments"



class TestParserTransfer:
    def test_get_for_site_finds_sibling_parser(self, tmp_path, monkeypatch):
        from app.mcp import heal_synth
        monkeypatch.setattr(heal_synth, "_path",
                            lambda: tmp_path / "synth_parsers.json")
        parsers = {}
        p1 = heal_synth.SynthesizedParser(
            site="mixkit.co", url_pattern=r"x", title_pattern=None,
            title_group=1, duration_pattern=None, duration_group=1,
            score=0.8, samples=5)
        p2 = heal_synth.SynthesizedParser(
            site="coverr.co", url_pattern=r"y", title_pattern=None,
            title_group=1, duration_pattern=None, duration_group=1,
            score=0.8, samples=5)
        heal_synth.store(parsers, "stock_mixkit_web", p1)
        heal_synth.store(parsers, "stock_coverr_web", p2)
        got = heal_synth.get_for_site("mixkit.co")
        assert got is not None and got[0] == "stock_mixkit_web"
        assert heal_synth.get_for_site("nowhere.co") is None
