"""Regression guards for the audio-quality and default-source fixes.

Every test here pins a bug found by reading a real 49-minute project's event
log and output file:

  * a horror video planned music mood "calm"
  * the music bed measured +0.0 dB on the whole mix - i.e. inaudible
  * downloaded stock clips kept their own audio track
  * synthetic placeholder scrapers were enabled by default
"""
import os
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))


# ------------------------------------------------------- style-aware music mood

class TestMusicMoodFollowsStyle:
    def test_default_mood_is_not_calm_for_every_style(self):
        from app.mcp.audio_styles import default_mood
        got = {s: default_mood(s) for s in
               ("horror", "motivation", "tech", "nature", "cinematic")}
        assert got["horror"] != "calm"
        assert len(set(got.values())) > 1, f"all styles collapse to one mood: {got}"

    def test_horror_plans_a_horror_bed(self):
        from app.mcp.audio_styles import default_mood
        assert default_mood("horror") in ("dark ambient", "horror", "drone",
                                          "tension", "suspense")

    def test_unknown_style_falls_back_without_raising(self):
        from app.mcp.audio_styles import default_mood
        assert isinstance(default_mood("nonsense"), str)
        assert default_mood(None)

    def test_plan_defaults_uses_the_style(self):
        from app.pipeline.audio import plan_defaults
        h = plan_defaults(30.0, style="horror")["music"]["mood"]
        m = plan_defaults(30.0, style="motivation")["music"]["mood"]
        assert h != m
        assert h != "calm"


# ------------------------------------------------------------ music bed audibility

class TestMusicBedIsAudible:
    def test_volume_raised_off_the_inaudible_floor(self):
        from app.pipeline.audio import MUSIC_VOLUME
        # Intent: never go back to the inaudible floor. 0.16 measured +0.0 dB
        # on the whole mix - literally no contribution - so the floor is the
        # thing being guarded, not the specific value 0.30.
        #
        # This used to assert >= 0.30, which pinned the constant at 0.34. That
        # was correct before music_arc_filter existed; the arc now MULTIPLIES
        # the value and peaks above 1.0, so 0.34 reached ~0.4+ and covered the
        # narration (the reported "song too loud" defect). The upper bound is
        # owned by TestMusicSitsUnderNarration in test_manifest_first.py.
        assert MUSIC_VOLUME > 0.16, f"{MUSIC_VOLUME} is back on the inaudible floor"

    def test_no_ducking_at_all(self):
        """Ducking removed on request: the mix is flat, so what the constant
        says is what you hear. A sidechain would reintroduce a level that
        depends on the narration's instantaneous loudness."""
        import inspect
        from app.pipeline import audio
        assert "sidechaincompress" not in inspect.getsource(audio.build_chunk_audio)

    def test_segment_encode_strips_source_audio(self):
        """Stock clips ship with audio; the segment must be video-only.

        Both encode paths (hardware and the libx264 fallback) live in
        `_encode_once` since the long-event split was added; inspect there so
        this keeps tracking the code rather than a function name.
        """
        import inspect
        from app.pipeline import render
        src = inspect.getsource(render._encode_once)
        fallback = inspect.getsource(render.render_event_segment)
        assert '"-an"' in src, "the shared segment encode path must strip source audio"
        assert 'libx264' in fallback and 'INTER_CRF' in fallback, \
            "the MediaCodec fallback must remain the software x264 path"

    @pytest.mark.skipif(shutil.which("ffmpeg") is None,
                        reason="ffmpeg not available")
    def test_real_segment_has_no_audio_stream(self, tmp_path):
        from app.pipeline.render import render_event_segment
        src = tmp_path / "clip.mp4"
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-f", "lavfi", "-i", "testsrc=duration=4:size=320x180:rate=30",
             "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
             "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
             "-shortest", str(src)], check=True)
        out = tmp_path / "seg.mp4"
        ev = {"id": "e1", "clip_file": str(src), "source_start": 0.0,
              "seg_duration": 2.0,
              "kb": {"zoom_from": 1.0, "zoom_to": 1.1, "x": 0.5, "y": 0.5}}
        render_event_segment(ev, 320, 180, 30.0, str(out),
                             ken_burns=False, grade=False)
        p = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
             "-of", "csv=p=0", str(out)], capture_output=True, text=True)
        assert "audio" not in p.stdout, f"clip audio survived: {p.stdout!r}"
        assert "video" in p.stdout


# ------------------------------------------------------- synthetic off by default

class TestSyntheticOffByDefault:
    def test_synthetic_scrapers_default_disabled(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PROJECT_YT_HOME", str(tmp_path))
        from app.mcp import registry
        from app.mcp import load_builtin_scrapers
        load_builtin_scrapers()
        synth = [s for s in registry.list_scrapers() if s.is_synthetic]
        assert synth, "expected synthetic scrapers to be registered"
        for s in synth:
            assert registry.is_enabled(s.id) is False, \
                f"{s.id} is synthetic but enabled by default"

    def test_real_scrapers_still_default_enabled(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PROJECT_YT_HOME", str(tmp_path))
        from app.mcp import registry
        from app.mcp import load_builtin_scrapers
        load_builtin_scrapers()
        real = [s for s in registry.list_scrapers() if not s.is_synthetic]
        assert real
        for s in real:
            assert registry.is_enabled(s.id) is True, \
                f"{s.id} is a real scraper but disabled by default"

    def test_global_toggle_remains_a_kill_switch(self, tmp_path, monkeypatch):
        """Naming a scraper must NOT override an explicit disable - the healer
        uses that toggle to quarantine broken scrapers."""
        monkeypatch.setenv("PROJECT_YT_HOME", str(tmp_path))
        from app.mcp import registry
        from app.mcp import load_builtin_scrapers
        load_builtin_scrapers()
        sid = "stock_synthetic"
        registry.set_enabled(sid, True)
        assert registry.is_enabled(sid) is True
        registry.set_enabled(sid, False)
        assert registry.is_enabled(sid) is False


# --------------------------------------------------- chunk audio codec/container

class TestChunkAudioContainer:
    def test_codec_follows_the_container(self):
        import inspect
        from app.pipeline import audio
        src = inspect.getsource(audio.build_chunk_audio)
        # a hardcoded aac meant a .wav caller got an unreadable AAC-in-WAV file
        assert "pcm_s16le" in src
        assert ".m4a" in src or "m4a" in src


# ------------------------------------------------------- video/audio stream sync

class TestMergeKeepsStreamsInSync:
    """A 106.9s video shipped inside a 124.1s container: the last 17s played
    over a frozen frame. `ffmpeg.probe` reports the container duration, which
    follows the longest stream, so no check could see it."""

    def test_stream_duration_does_not_fall_back_to_container(self, tmp_path):
        import subprocess
        from app.pipeline.render import _stream_duration
        p = tmp_path / "short_v.mp4"
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-f", "lavfi", "-i", "testsrc=duration=3:size=320x180:rate=30",
             "-f", "lavfi", "-i", "sine=frequency=220:duration=6",
             "-map", "0:v", "-map", "1:a",
             "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(p)],
            check=True)
        v = _stream_duration(str(p), "video")
        a = _stream_duration(str(p), "audio")
        assert v < 4.0, f"video stream should be ~3s, got {v}"
        assert a > 5.0, f"audio stream should be ~6s, got {a}"
        # the container would report ~6s for both
        assert abs(v - a) > 1.5, "streams must be measured separately"

    def test_merge_holds_the_last_frame_across_a_deficit(self, tmp_path):
        import subprocess
        from app.pipeline.render import _stream_duration, merge_chunks
        drafts = []
        for i, name in enumerate(("a", "b")):
            p = tmp_path / f"{name}.mp4"
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                 "-f", "lavfi", "-i", "testsrc=duration=5:size=320x180:rate=30",
                 "-f", "lavfi", "-i", f"sine=frequency={220 + 110 * i}:duration=8",
                 "-map", "0:v", "-map", "1:a",
                 "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(p)],
                check=True)
            drafts.append(str(p))
        proj = {"id": "t", "chunks": [{"draft": {"path": d}} for d in drafts]}
        out = tmp_path / "merged.mp4"
        merge_chunks(proj, str(out))
        v = _stream_duration(str(out), "video")
        a = _stream_duration(str(out), "audio")
        assert a > 10.0
        assert abs(v - a) <= 0.6, \
            f"video {v:.2f}s vs audio {a:.2f}s - narration would play over a freeze"


# ------------------------------------------- audio must not face a video gate

class TestAudioIsNotJudgedAsVideo:
    """An MP3 with embedded cover art probes as a 400x400 video stream, so the
    real-size gate rejected valid music with "source 400x400 below required
    1920x1080" and the run quietly lost its soundtrack candidates."""

    def test_cover_art_probes_as_a_video_stream(self, tmp_path):
        """The premise of the bug - if this stops being true the guard is
        unnecessary, but today it is exactly why the gate misfired."""
        import subprocess
        from app.media import ffmpeg
        art = tmp_path / "art.jpg"
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-f", "lavfi", "-i", "color=c=black:s=400x400:d=0.1",
             "-frames:v", "1", str(art)], check=True)
        mp3 = tmp_path / "track.mp3"
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-f", "lavfi", "-i", "sine=frequency=220:duration=3",
             "-i", str(art), "-map", "0:a", "-map", "1:v",
             "-c:v", "mjpeg", "-disposition:v", "attached_pic",
             "-c:a", "libmp3lame", str(mp3)], check=True)
        info = ffmpeg.probe(str(mp3))
        v = info.get("video") or {}
        assert info.get("audio"), "expected an audio stream"
        assert v.get("width") and v.get("width") < 1920, \
            f"cover art should probe as a small video stream, got {v}"

    def test_download_gate_skips_audio_candidates(self):
        import inspect
        from app.mcp import select
        src = inspect.getsource(select._download_candidate)
        assert "_is_audio" in src
        # both visual gates must consult it
        assert "and not _is_audio" in src
        assert src.count("not _is_audio") >= 2

    def test_audio_detection_matches_the_technical_filter(self):
        """Two places decide 'is this audio' - they must agree."""
        import inspect
        from app.mcp import normalize, select
        assert '"music", "sfx", "ambience"' in inspect.getsource(
            normalize.technical_filter)
        assert '"music", "sfx", "ambience"' in inspect.getsource(
            select._download_candidate)

    @pytest.mark.skipif(shutil.which("ffmpeg") is None,
                        reason="ffmpeg not available")
    def test_audio_playback_check_accepts_real_audio(self):
        from app.media.ffmpeg import verify_audio_asset
        fixture = os.path.join(os.path.dirname(__file__), "..", "..",
                               "assets", "smoke_test.mp3")
        result = verify_audio_asset(fixture, analyse_seconds=2.0)
        assert result["ok"] is True
        assert result["sample_rate"] >= 16000
        assert result["max_volume_db"] > -60.0

    def test_style_gate_rejects_explicitly_incompatible_audio(self):
        from app.mcp.audio_styles import tag_verdict
        verdict, matches = tag_verdict(
            {"title": "Happy Comedy Ukulele Wedding Jingle",
             "description": "bright playful music", "tags": []}, "horror")
        assert verdict == "reject"
        assert matches


# ------------------------------------------------------- loudness normalisation

class TestFinalLoudnessNormalisation:
    """The finished video measured -20.1 LUFS: nothing normalised it. Every
    platform a viewer uses sits at -14, so the video read as quiet."""

    def test_target_is_the_streaming_reference(self):
        from app.pipeline.render import TARGET_LUFS, TARGET_TRUE_PEAK
        assert TARGET_LUFS == -14.0
        assert TARGET_TRUE_PEAK <= -1.0

    def test_filter_carries_measured_values(self, tmp_path):
        """Two-pass: the measured numbers must be in the filter, otherwise
        loudnorm re-measures while adjusting and pumps on narration."""
        import subprocess
        from app.pipeline.render import loudnorm_filter
        src = str(tmp_path / "_ln_test.mp4")
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-f", "lavfi", "-i", "sine=frequency=220:duration=4",
             "-af", "volume=0.10", "-c:a", "aac", src], check=True)
        f = loudnorm_filter(src)
        assert f, "expected a filter string"
        for key in ("measured_I=", "measured_TP=", "linear=true"):
            assert key in f, f"missing {key} in {f}"

    def test_normalisation_reaches_the_target(self, tmp_path):
        import subprocess
        from app.pipeline.render import loudnorm_filter, measure_loudness
        src = str(tmp_path / "_ln_src.mp4")
        out = str(tmp_path / "_ln_out.mp4")
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-f", "lavfi", "-i", "anoisesrc=duration=10:color=pink:seed=42",
             "-af", "volume=0.11", "-c:a", "aac", src], check=True)
        before = measure_loudness(src)
        assert before["integrated"] < -25, "fixture should start quiet"
        # Same codec settings as final_render: 192k AAC in mp4. A lower
        # bitrate overshoots the true peak far more, so testing with the
        # ffmpeg default would not measure the shipped encode path.
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", src,
             "-af", loudnorm_filter(src), "-c:a", "aac", "-b:a", "192k",
             out], check=True)
        after = measure_loudness(out)
        assert abs(after["integrated"] + 14.0) <= 1.0, \
            f"landed at {after['integrated']} LUFS, expected -14 +/- 1"
        assert after["peak"] <= -1.0, f"true peak {after['peak']} exceeds ceiling"

    def test_final_render_applies_the_filter(self):
        import inspect
        from app.pipeline import render
        src = inspect.getsource(render.final_render)
        assert "loudnorm_filter" in src
        assert '"-af"' in src

    def test_fast_path_does_not_skip_normalisation(self):
        """Regression: final_render has a "-c copy" shortcut for video that
        already matches. It copied the audio too, so a run that took the
        shortcut shipped -18.8 LUFS with no loudness pass at all."""
        import inspect
        from app.pipeline import render
        src = inspect.getsource(render.final_render)
        fast = src.split("except RuntimeError")[0]
        assert '"-c", "copy"' in fast, "expected the copy shortcut"
        assert "loudnorm_filter" in fast, \
            "the copy shortcut must normalise audio, not skip it"
        assert '"-c:v", "copy"' in fast, \
            "video should still be stream-copied; only audio is re-encoded"

    def test_fast_path_reaches_target_on_matching_input(self, tmp_path):
        import subprocess
        from app.pipeline.render import final_render, measure_loudness
        merged = str(tmp_path / "_fr_merged.mp4")
        out = str(tmp_path / "_fr_out.mp4")
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-f", "lavfi", "-i", "testsrc=duration=8:size=640x360:rate=30",
             "-f", "lavfi", "-i", "anoisesrc=duration=8:color=pink:seed=7",
             "-map", "0:v", "-map", "1:a",
             "-af", "highpass=f=250,lowpass=f=3200,volume=0.10",
             "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
             merged], check=True)
        assert measure_loudness(merged)["integrated"] < -25
        final_render(merged, out, width=640, height=360, fps=30,
                     skip_if_match=True)
        after = measure_loudness(out)
        assert abs(after["integrated"] + 14.0) <= 1.0, \
            f"fast path landed at {after['integrated']} LUFS"
        assert after["peak"] <= -1.0, f"true peak {after['peak']}"


# --------------------------------------------------------------- scene-cut sfx

def _proj_with_scenes(n_scenes=4, dur=51.8, style="horror"):
    """A minimal project/chunk shaped like a real one: scenes carry
    word_start/word_end, and words carry start/end/conf."""
    n_words = 117
    words = [{"i": i, "word": "word%d" % i,
              "start": round(i * (dur / n_words), 3),
              "end": round(i * (dur / n_words) + 0.3, 3), "conf": 0.9}
             for i in range(n_words)]
    scenes = []
    per = n_words // n_scenes
    for i in range(n_scenes):
        scenes.append({"id": "s%03d" % i, "index": i,
                       "word_start": i * per,
                       "word_end": min(n_words - 1, (i + 1) * per)})
    chunk = {"id": "ck01-00", "word_start": 0, "word_end": n_words - 1,
             "start_s": 0.0, "end_s": dur, "scenes": scenes}
    proj = {"inputs": {"style": style},
            "transcript": {"words": words}, "chunks": [chunk]}
    return proj, chunk


class TestSceneCutSfx:
    """The keyword map matched nothing in a real run, so the finished video
    had zero effects. Density must not depend on vocabulary."""

    def test_produces_effects_when_no_keyword_matches(self):
        from app.pipeline.stages import _boundary_sfx, _emphasis_sfx
        proj, chunk = _proj_with_scenes()
        assert _emphasis_sfx(proj, chunk) == [], \
            "fixture must have no keyword matches to prove the point"
        assert len(_boundary_sfx(proj, chunk)) > 0

    def test_meets_the_density_target(self):
        from app.pipeline.stages import (SFX_MIN_SPACING_S, _merged_sfx, _emphasis_sfx)
        proj, chunk = _proj_with_scenes()
        want = int((chunk["end_s"] - chunk["start_s"]) // SFX_MIN_SPACING_S)
        got = _merged_sfx(proj, chunk, _emphasis_sfx(proj, chunk))
        assert len(got) >= want, f"target {want}, got {len(got)}"

    def test_effects_are_not_clustered(self):
        from app.pipeline.stages import EFFECT_MIN_GAP_S, _boundary_sfx
        proj, chunk = _proj_with_scenes(n_scenes=8)
        got = _boundary_sfx(proj, chunk)
        ws = sorted(e["word_start"] for e in got)
        words = proj["transcript"]["words"]
        ts = [words[i]["start"] for i in ws]
        for a, b in zip(ts, ts[1:]):
            assert b - a >= EFFECT_MIN_GAP_S - 1e-6, \
                f"effects at {a:.1f} and {b:.1f} are clustered"

    def test_kinds_follow_the_style(self):
        from app.pipeline.stages import _boundary_sfx
        from app.mcp.audio_styles import sfx_ladder
        proj, chunk = _proj_with_scenes(style="horror")
        allowed = {t for rung in sfx_ladder("horror") for t in rung}
        kinds = {e["kind"] for e in _boundary_sfx(proj, chunk)}
        assert kinds and kinds <= allowed, f"{kinds} not in {allowed}"

    def test_word_indices_are_inside_the_chunk(self):
        """sfx_placements drops anything outside word_start..word_end, so an
        out-of-range index would silently vanish again."""
        from app.pipeline.stages import _boundary_sfx
        proj, chunk = _proj_with_scenes()
        for e in _boundary_sfx(proj, chunk):
            assert chunk["word_start"] <= e["word_start"] <= chunk["word_end"]

    def test_single_scene_chunk_still_gets_effects(self):
        from app.pipeline.stages import _boundary_sfx
        proj, chunk = _proj_with_scenes(n_scenes=1, dur=60.0)
        assert len(_boundary_sfx(proj, chunk)) > 0, \
            "no cuts exist, so the fill pass must carry it"


# ------------------------------------------------------------- music bed arc

class TestMusicBedArc:
    """The bed was a constant level, so the mix had no loudness range:
    measured LRA 1.4-2.2 LU on a real 52 s horror video. Styles declaring
    want_dynamics got nothing that acted on it."""

    def test_styles_that_want_dynamics_get_an_arc(self):
        from app.pipeline.audio import music_arc_filter
        f = music_arc_filter(52.0, "horror")
        assert f.startswith("volume=")
        assert "eval=frame" in f, "the envelope must be time-varying"

    def test_styles_that_do_not_want_dynamics_stay_flat(self):
        from app.pipeline.audio import music_arc_filter
        from app.mcp.audio_styles import profile_for
        assert not profile_for("vlog").get("want_dynamics")
        assert music_arc_filter(52.0, "vlog") == ""

    def test_depth_scales_with_the_declared_range(self):
        """A deeper declared range must produce a wider envelope."""
        import re
        from app.pipeline.audio import music_arc_filter
        def span(style):
            f = music_arc_filter(52.0, style)
            nums = [float(x) for x in re.findall(r"(?<![\w.])(\d\.\d{3})(?![\w.])", f)]
            return max(nums) / min(nums)
        assert span("horror") > span("motivation"), \
            "horror declares 6.0 LU, motivation 4.0"

    def test_no_arc_for_short_or_missing_chunks(self):
        from app.pipeline.audio import music_arc_filter
        assert music_arc_filter(0.8, "horror") == ""
        assert music_arc_filter(None, "horror") == ""

    def test_no_arc_envelope_in_the_mix(self):
        """The arc MULTIPLIED MUSIC_VOLUME and peaked above 1.0, which is how a
        bed tuned to sit 10 dB under the voice ended up covering it. Removed."""
        import inspect
        from app.pipeline import audio
        src = inspect.getsource(audio.build_chunk_audio)
        assert "music_arc_filter" not in src
        assert "sin(2*PI" not in src, "an LFO is back in the mix"

    def test_mix_has_no_fades_and_no_per_layer_gain(self):
        import inspect
        from app.pipeline import audio
        src = inspect.getsource(audio.build_chunk_audio)
        assert "afade" not in src, "fades are back"
        # SFX use one constant, not a model-supplied per-hit volume
        assert "SFX_VOLUME" in src

    def test_every_layer_level_is_bounded(self):
        import inspect
        from app.pipeline import audio
        src = inspect.getsource(audio.build_chunk_audio)
        assert src.count("min(max(float(") >= 2, \
            "music and ambience must both clamp a model-written volume"

    def test_segment_loops_a_short_source_instead_of_freezing(self):
        import subprocess, re
        from app.pipeline.render import render_event_segment
        d = os.path.expanduser("~/.frztest"); os.makedirs(d, exist_ok=True)
        short = d + "/short.mp4"
        if not os.path.exists(short):
            subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-y",
              "-f","lavfi","-i","testsrc=duration=3:size=640x360:rate=30",
              "-c:v","libx264","-preset","ultrafast",short],check=True)
        out = d + "/seg.mp4"
        render_event_segment(
            {"id":"e1","clip_file":short,"source_start":0.0,
             "seg_duration":20.0,"scene_id":"s1","chunk_id":"c1"},
            640, 360, 30.0, out, style="horror", ken_burns=True, grade=True)
        dur = subprocess.run(["ffprobe","-v","error","-show_entries",
            "format=duration","-of","csv=p=0",out],
            capture_output=True,text=True).stdout.strip()
        assert abs(float(dur) - 20.0) < 0.5, f"segment is {dur}s, expected 20"
        e = subprocess.run(["ffmpeg","-hide_banner","-i",out,
            "-vf","freezedetect=n=-55dB:d=2","-f","null","-"],
            capture_output=True,text=True).stderr
        freezes = re.findall(r"freeze_duration:\s*([\d.]+)", e)
        assert not freezes, f"segment froze: {freezes}"

    def test_qc_detects_a_frozen_draft(self):
        import subprocess
        from app.pipeline.qc import check_draft_anomalies
        d = os.path.expanduser("~/.frztest"); os.makedirs(d, exist_ok=True)
        frozen = d + "/frozen.mp4"
        # A genuinely frozen frame. NOTE: tpad=stop_mode=clone on a 1s
        # testsrc rendered as BLACK, not as a held frame, so freezedetect
        # correctly reported nothing - the fixture was wrong, not the check.
        # A solid colour held for 8s is an unambiguous freeze.
        subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-y",
          "-f","lavfi","-i","color=c=0x336699:s=320x180:d=8:r=30",
          "-c:v","libx264","-preset","ultrafast",frozen],check=True)
        issues = check_draft_anomalies(frozen)
        assert any("frozen" in (i.get("detail") or "") for i in issues), \
            f"QC missed an 8s freeze; issues={issues}"

    def test_qc_does_not_flag_normal_motion(self):
        import subprocess
        from app.pipeline.qc import check_draft_anomalies
        d = os.path.expanduser("~/.frztest"); os.makedirs(d, exist_ok=True)
        good = d + "/motion.mp4"
        subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-y",
          "-f","lavfi","-i","testsrc=duration=6:size=320x180:rate=30",
          "-c:v","libx264","-preset","ultrafast",good],check=True)
        issues = [i for i in check_draft_anomalies(good)
                  if "frozen" in (i.get("detail") or "")]
        assert not issues, f"false positive on moving footage: {issues}"

    def test_synthetic_fallback_honours_the_toggle(self):
        import inspect
        from app.pipeline import stages
        src = inspect.getsource(stages._fallback_clip)
        assert "is_enabled" in src, "fallback must consult the registry toggle"
        assert "return None" in src, "fallback must be able to decline"

    def test_apply_fallback_survives_a_declined_fallback(self):
        import inspect
        from app.pipeline import stages
        src = inspect.getsource(stages._apply_fallback)
        assert "if fallback is None" in src, \
            "a None candidate would crash on fallback['candidate_id']"


class TestSceneWithoutFootageDoesNotCrash:
    """Regression: a 4-minute run died at 97% after 75 minutes with
    'NoneType' object has no attribute 'get'. A scene whose synthetic
    fallback was declined carries candidate=None, and the timeline read
    sc["candidate"].get(...) unguarded."""

    def test_timeline_context_skips_candidate_less_scenes(self):
        """Behavioural: a scene with candidate=None is dropped, not crashed on.

        This used to assert on the source text of stage_chunk_timeline. The
        context build now lives in _timeline_llm_input (shared with the
        parallel pre-plan), so the guard is exercised for real instead of by
        pattern-matching a line that moved.
        """
        import inspect
        from app.pipeline import stages

        # The filter still exists, and stage_chunk_timeline still routes
        # through the helper that owns it.
        helper_src = inspect.getsource(stages._timeline_llm_input)
        assert 'if sc.get("candidate")' in helper_src, \
            "timeline must filter scenes that have no footage"
        assert "_timeline_llm_input(proj, chunk)" in \
            inspect.getsource(stages.stage_chunk_timeline), \
            "stage_chunk_timeline must build its context via the shared helper"

        def _scene(i, candidate):
            return {"id": f"s{i}", "index": i, "intent": "show",
                    "visual_subject": "x", "keywords": ["k"],
                    "min_duration": 2.0, "max_duration": 6.0,
                    "word_start": i * 4, "word_end": i * 4 + 3,
                    "candidate": candidate}

        chunk = {"id": "c0", "start_s": 0.0, "end_s": 12.0,
                 "word_start": 0, "word_end": 11,
                 "scenes": [
                     _scene(0, {"candidate_id": "a", "title": "t",
                                "source": "s", "duration": 8}),
                     _scene(1, None),                    # declined fallback
                     _scene(2, {"candidate_id": "c", "title": "t",
                                "source": "s", "duration": 8}),
                 ]}
        proj = {"inputs": {"style": "cinematic"}}

        drawable, context = stages._timeline_llm_input(proj, chunk)
        assert [s["id"] for s in drawable] == ["s0", "s2"], \
            "the candidate-less scene must be dropped"
        assert [s["id"] for s in context["scenes"]] == ["s0", "s2"]
        assert set(context["candidates"]) == {"s0", "s2"}

        # And a chunk where EVERY scene lost its footage raises the real error
        # instead of AttributeError on None.
        empty = dict(chunk, scenes=[_scene(0, None)])
        try:
            stages._timeline_llm_input(proj, empty)
        except RuntimeError as e:
            assert "no usable footage" in str(e)
        else:
            raise AssertionError("a chunk with no footage must raise RuntimeError")

    def test_no_unguarded_candidate_read_remains(self):
        """Every sc["candidate"].get(...) must sit behind a filter."""
        import re
        raw = open("app/pipeline/stages.py", encoding="utf-8").read().splitlines()
        # comments must be stripped: the explanatory comment about this very
        # bug contains the pattern and produced a false positive.
        src = "\n".join(l.split("#")[0] for l in raw)
        bad = []
        for m in re.finditer(r'sc\["candidate"\]\.get', src):
            # the guard may be a filter at the head of a long comprehension
            head = src[max(0, m.start() - 900):m.start()]
            if 'if sc.get("candidate")' not in head and "drawable" not in head:
                bad.append(src[:m.start()].count("\n") + 1)
        assert not bad, f"unguarded sc[\"candidate\"].get at lines {bad}"

    def test_clip_title_lookup_is_none_safe(self):
        """Behavioural: a scene with candidate=None yields "" , not a crash.

        Was a source-text match on stage_chunk_sync; the lookup now lives in
        _sync_context (shared with the parallel pre-review), so exercise it.
        """
        import inspect
        from app.pipeline import stages

        assert '(s.get("candidate") or {}).get("title"' in \
            inspect.getsource(stages._sync_context), \
            "the candidate lookup must stay None-safe"
        assert "_sync_context(proj, chunk, events)" in \
            inspect.getsource(stages.stage_chunk_sync), \
            "stage_chunk_sync must build its context via the shared helper"

        proj = {"transcript": {"words": [
            {"word": "hello", "start": 0.0, "end": 0.4},
            {"word": "world", "start": 0.4, "end": 0.8}]}}
        chunk = {"id": "c0",
                 "scenes": [{"id": "s0", "candidate": None},          # declined
                            {"id": "s1", "candidate": {"title": "Sunset"}}]}
        events = [{"id": "e0", "scene_id": "s0", "word_start": 0, "word_end": 0,
                   "timeline_start": 0.0, "timeline_end": 0.4,
                   "clip_source": None},
                  {"id": "e1", "scene_id": "s1", "word_start": 1, "word_end": 1,
                   "timeline_start": 0.4, "timeline_end": 0.8,
                   "clip_source": "pexels"}]

        ctx = stages._sync_context(proj, chunk, events)      # must not raise
        titles = {e["event_id"]: e["clip_title"] for e in ctx["events"]}
        assert titles == {"e0": "", "e1": "Sunset"}, titles
        assert [e["duration"] for e in ctx["events"]] == [0.4, 0.4]

    def test_sync_repairs_only_retransition(self):
        """_apply_sync_repairs changes only `transition`, and only for known ids."""
        from app.pipeline import stages
        events = [{"id": "e0", "transition": "cut"},
                  {"id": "e1", "transition": "cut"}]
        review = {"approved": False, "repairs": [
            {"event_id": "e0", "action": "retransition"},
            {"event_id": "e9", "action": "retransition"},   # unknown id
            {"event_id": "e1", "action": "retime"}]}        # ignored by design
        touched = stages._apply_sync_repairs(events, review)
        assert touched == ["e0"]
        assert events[0]["transition"] == "crossfade"
        assert events[1]["transition"] == "cut", "retime must not alter boundaries"


class TestRepetitionAndRelevance:
    """Three defects a viewer reported on a real 4-minute video: one sound
    effect repeating, one clip repeating, and clips not matching narration."""

    def test_every_sfx_kind_searches_its_own_term(self):
        from app.mcp.select import _sfx_fallback_queries
        for kind in ("creak", "whisper", "heartbeat", "breath", "door"):
            q = _sfx_fallback_queries({"kind": kind})
            assert q[0] == kind, \
                f"{kind} searched {q}; the cache key is q[0] so kinds collide"

    def test_distinct_kinds_produce_distinct_cache_keys(self):
        """17 events resolved to 2 files because every kind collapsed to the
        'whoosh' default."""
        from app.mcp.select import _sfx_fallback_queries
        keys = {_sfx_fallback_queries({"kind": k})[0]
                for k in ("creak", "whisper", "heartbeat", "breath", "door")}
        assert len(keys) == 5, f"kinds collapsed to {keys}"

    def test_fallback_queries_have_no_duplicates(self):
        from app.mcp.select import _sfx_fallback_queries
        for kind in ("creak", "heartbeat", "whoosh", "boom", ""):
            q = _sfx_fallback_queries({"kind": kind})
            assert len(q) == len(set(q)), f"{kind} -> {q}"
            assert q, f"{kind} produced no query"

    def test_used_clips_are_excluded_before_ranking(self):
        import inspect
        from app.mcp import select
        src = inspect.getsource(select)
        assert "not in used" in src and "fresh" in src, \
            "used clips must be hard-excluded, not merely penalised"

    def test_relevance_gate_present(self):
        import inspect
        from app.mcp import select
        src = inspect.getsource(select)
        assert "ttoks & toks" in src, "title/subject overlap gate missing"
        assert "if relevant:" in src, \
            "gate must only apply when alternatives exist"
