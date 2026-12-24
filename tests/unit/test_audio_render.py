"""Audio executor + renderer tests with real ffmpeg (spec §24/§29)."""
from __future__ import annotations

import os

from app.media import ffmpeg
from app.pipeline import audio as audio_mod
from app.pipeline import render as render_mod
from app.pipeline import timeline as tl
from tests.conftest import make_narration_wav, make_words


class TestAudioExecutor:
    def test_chunk_mix_with_sfx_music_ducking(self, home, tmp_path):
        dur = 2.0
        nar = make_narration_wav(str(tmp_path / "nar.wav"), dur)
        sfx = str(tmp_path / "sfx.mp3")
        ffmpeg.generate_synthetic_sfx("boom", sfx, 1.0)
        music = str(tmp_path / "music.mp3")
        ffmpeg.generate_synthetic_music("epic", music, 4.0)
        words = make_words(12, wps=6.0)
        chunk = {"id": "ck01-00", "word_start": 0, "word_end": 11,
                 "_words": words, "_audio_duration": dur}
        plan = {"music": {"use": True, "mood": "epic", "volume": 0.18, "duck": True,
                          "fade_in": 2.0, "fade_out": 3.0},
                "ambience": {"use": False, "mood": "", "volume": 0.06},
                "sfx": [{"kind": "boom", "word_start": 10, "word_end": 10,
                         "volume": 0.6, "timing": "at_word_start"}],
                "silent_sections": []}
        assets = {"music": {"file": music, "candidate_id": "m1"},
                  "ambience": None,
                  "sfx": [{"file": sfx, "t_start": float(words[10]["start"]), "volume": 0.6}]}
        out = str(tmp_path / "mix.m4a")
        audio_mod.build_chunk_audio(chunk, plan, nar, 0.0, assets, out)
        assert os.path.exists(out)
        probe = ffmpeg.probe(out)
        assert probe["audio"] is not None
        assert abs((probe["duration"] or 0) - dur) < 0.5

    def test_sfx_placements_from_words(self, home):
        words = make_words(30, wps=2.0)
        chunk = {"id": "ck01-00", "word_start": 0, "word_end": 29}
        plan = {"sfx": [{"kind": "whoosh", "word_start": 5, "word_end": 5,
                         "volume": 0.5, "timing": "at_word_start"}]}
        out = audio_mod.sfx_placements(plan, chunk, words, 0.0)
        assert len(out) == 1
        assert abs(out[0]["t_start"] - words[5]["start"]) < 0.01


class TestRender:
    def _events(self, tmp_path, n=2, wps=4.0, dur=2.0):
        words = make_words(int(n * 4), wps)
        chunk = {"id": "ck01-00", "word_start": 0, "word_end": len(words) - 1}
        per = len(words) // n
        scenes = []
        candidates = {}
        for i in range(n):
            ws = i * per
            we = (n - 1 - i) and min(len(words) - 1, (i + 1) * per - 1) or len(words) - 1
            sid = f"ck01-00-s{i:03d}"
            scenes.append({"id": sid, "index": i, "word_start": ws, "word_end": we,
                           "transition_in": "crossfade" if i % 2 else "cut"})
            clip = str(tmp_path / f"clip{i}.mp4")
            ffmpeg.generate_synthetic_video(
                {"colors": ["0x013a63", "0x1d6fa5", "0x90e0ef"], "motion": "slow"},
                clip, dur, 320, 180, 24, seed=i)
            candidates[sid] = {"candidate_id": f"clip{i}", "file": clip,
                               "source": "synthetic", "duration": dur}
        events = tl.build_visual_events(chunk, scenes, words, candidates=candidates)
        return chunk, words, events

    def test_chunk_draft_render(self, home, tmp_path):
        chunk, words, events = self._render_fixture(tmp_path)
        chunk["timeline"] = {"events": events}
        chunk["_audio_duration"] = round(
            tl.chunk_audio_bounds(chunk, words)[1] - tl.chunk_audio_bounds(chunk, words)[0], 3)
        # make chunk audio
        nar = make_narration_wav(str(tmp_path / "nar.wav"), chunk["_audio_duration"])
        mix = str(tmp_path / "mix.m4a")
        info = audio_mod.build_chunk_audio(
            chunk, audio_mod.plan_defaults(chunk["_audio_duration"]), nar, 0.0,
            {"music": None, "ambience": None, "sfx": []}, mix)
        chunk["audio"] = {"path": mix, "duration": info["duration"]}
        proj = {"id": "yt-test-render", "inputs": {"width": 320, "height": 180, "fps": 24},
                "chunks": [chunk]}
        from app.paths import render_dir
        rdir = render_dir(proj["id"])
        os.makedirs(rdir, exist_ok=True)
        draft = render_mod.render_chunk_draft(proj, chunk,
                                              out_path=str(tmp_path / "draft.mp4"))
        assert os.path.exists(draft["path"])
        probe = ffmpeg.probe(draft["path"])
        assert probe["video"]["width"] == 320 and probe["video"]["height"] == 180
        assert abs(probe["video"]["fps"] - 24) < 0.5
        assert abs((probe["duration"] or 0) - chunk["_audio_duration"]) < 1.0
        assert ffmpeg.decode_test(draft["path"])

    def _render_fixture(self, tmp_path):
        from app.paths import render_dir
        rdir = render_dir("yt-test-render")
        os.makedirs(rdir, exist_ok=True)
        return self._events(tmp_path)

    def test_final_render_and_verify(self, home, tmp_path):
        chunk, words, events = self._render_fixture(tmp_path)
        chunk["timeline"] = {"events": events}
        chunk["_audio_duration"] = 2.0
        nar = make_narration_wav(str(tmp_path / "nar.wav"), 2.0)
        mix = str(tmp_path / "mix.m4a")
        info = audio_mod.build_chunk_audio(
            chunk, audio_mod.plan_defaults(2.0), nar, 0.0,
            {"music": None, "ambience": None, "sfx": []}, mix)
        chunk["audio"] = {"path": mix, "duration": info["duration"]}
        proj = {"id": "yt-test-render", "inputs": {"width": 320, "height": 180, "fps": 24}}
        draft = render_mod.render_chunk_draft(proj, chunk,
                                              out_path=str(tmp_path / "draft.mp4"))
        final = str(tmp_path / "final.mp4")
        probe = render_mod.final_render(draft["path"], final, 320, 180, 24)
        checks = render_mod.verify_output(final, {"width": 320, "height": 180,
                                                  "fps": 24,
                                                  "duration": probe["duration"]})
        assert checks["decode_ok"] is True
        assert checks["resolution"] == "320x180"

    def test_merge_chunks(self, home, tmp_path):
        from app.paths import render_dir
        rdir = render_dir("yt-test-merge")
        os.makedirs(rdir, exist_ok=True)
        proj = {"id": "yt-test-merge", "chunks": []}
        drafts = []
        for i in range(2):
            chunk, words, events = self._events(tmp_path, n=2, dur=2)
            chunk["timeline"] = {"events": events}
            chunk["_audio_duration"] = 2.0
            nar = make_narration_wav(str(tmp_path / f"nar{i}.wav"), 2.0)
            mix = str(tmp_path / f"mix{i}.m4a")
            info = audio_mod.build_chunk_audio(
                chunk, audio_mod.plan_defaults(2.0), nar, 0.0,
                {"music": None, "ambience": None, "sfx": []}, mix)
            chunk["audio"] = {"path": mix, "duration": info["duration"]}
            draft = render_mod.render_chunk_draft(proj, chunk,
                                                  out_path=str(tmp_path / f"draft{i}.mp4"))
            chunk["draft"] = draft
            proj["chunks"].append(chunk)
            drafts.append(draft["path"])
        merged = str(tmp_path / "merged.mp4")
        info = render_mod.merge_chunks(proj, merged)
        probe = ffmpeg.probe(merged)
        assert abs((probe["duration"] or 0) - 4.0) < 1.0
        assert ffmpeg.decode_test(merged)
