"""drawtext escaping regression tests (found by the 4-minute real-scrapers E2E).

Two REAL ffmpeg 7.x failures reproduced and fixed:
  1. text "Earth's Connected Story: From Ocean Depths…" → old '\\'' escaping
     derailed the filtergraph → "Error parsing global options: Invalid
     argument" (rc=234) → the whole chunk draft failed
  2. text "less than 5% of its depths…" → old '\\%' reached drawtext as a
     bare % → "Stray %" → same failure

Both are now verified against the REAL ffmpeg binary (not mocks).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.media import ffmpeg  # noqa: E402
from app.pipeline import render as R  # noqa: E402

FONT = R.find_font()
FONT_OPT = f"fontfile='{FONT}'" if FONT else "font=Sans"


def _render_one(filter_spec: str, out: str) -> int:
    res = subprocess.run(
        [ffmpeg.FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "color=c=black:s=320x180:d=2",
         "-vf", filter_spec, "-frames:v", "1", out],
        capture_output=True, text=True, timeout=120)
    return res.returncode


class TestDrawtextEscaping:
    def test_apostrophe_title_renders(self, tmp_path):
        """The exact title that killed the 4-min run."""
        spec = R._drawtext(
            "Earth's Connected Story: From Ocean Depths to Cosmic Horizons",
            FONT, 22, "white", "0.92", "(w-text_w)/2", "(h-text_h)/2-90",
            enable="between(t,0.4,3.20)")
        rc = _render_one(spec, str(tmp_path / "a.png"))
        assert rc == 0, "apostrophe title must render"

    def test_percent_caption_renders(self, tmp_path):
        """The exact caption that died with 'Stray %'."""
        spec = R._drawtext(
            "we have explored less than 5% of its depths, hidden beneath",
            FONT, 13, "white", "0.92", "(w-text_w)/2", "(h-text_h-14)",
            enable="between(t,0.0,1.9)")
        rc = _render_one(spec, str(tmp_path / "b.png"))
        assert rc == 0, "percent caption must render"

    def test_apostrophe_percent_commas_combined(self, tmp_path):
        spec = R._drawtext(
            "It's 100% clear: cities, oceans, and forests",
            FONT, 14, "white", "0.9", "10", "10")
        rc = _render_one(spec, str(tmp_path / "c.png"))
        assert rc == 0

    def test_spec_uses_textfile_not_inline_text(self):
        spec = R._drawtext(
            "Earth's Story: 5% of it, hidden",
            FONT, 13, "white", "0.92", "x", "y")
        assert "textfile=" in spec
        assert "expansion=none" in spec
        assert "text='" not in spec   # text NEVER enters the filtergraph

    @pytest.mark.skipif(FONT is None, reason="no font on this machine")
    def test_caption_files_cleaned_after_draft(self, tmp_path):
        """render_chunk_draft must remove the temp caption files it wrote."""
        from app.pipeline.render import render_chunk_draft
        # build a minimal project fixture with real synthetic assets
        from app.media import ffmpeg
        clip = str(tmp_path / "clip.mp4")
        ffmpeg.generate_synthetic_video(
            {"colors": ["0x013a63", "0x1d6fa5", "0x90e0ef"],
             "motion": "slow"}, clip, 4.0, 320, 180, seed=1)
        import subprocess as sp
        nar = str(tmp_path / "nar.wav")
        sp.run([ffmpeg.FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
                "-c:a", "pcm_s16le", nar], check=True)
        proj = {
            "id": "yt-test-cap", "inputs": {"width": 320, "height": 180,
                                            "fps": 24, "style": "cinematic",
                                            "audio_name": "Cap Test"},
            "blueprint": {"project_title": "It's 100%: Real",
                          "visual_language": {"palette": ["blue"]}},
            "transcript": {"segments": [
                {"start": 0.2, "end": 3.4,
                 "text": "It's 100%: real captions with colons"}]},
            "chunks": [{"id": "ck01-00"}],
        }
        chunk = {
            "id": "ck01-00", "chapter_index": 1, "index": 0,
            "start_s": 0.0, "end_s": 4.0,
            "timeline": {"events": [{
                "id": "ck01-00-e000", "scene_id": "s0",
                "clip_file": clip, "seg_duration": 4.0,
                "source_start": 0.0, "source_end": 4.0,
                "transition": "cut", "seg_start": 0.0, "seg_end": 4.0,
                "timeline_start": 0.0, "timeline_end": 4.0,
                "word_start": 0, "word_end": 0, "emphasis": "standard",
                "shot_type": "wide", "_kb": {"mode": "zoom_in", "amp": 0.05},
            }]},
            "_audio_bounds": [0.0, 4.0], "_audio_duration": 4.0,
            "audio": {"path": str(tmp_path / "chunk-audio.m4a"),
                      "assets": {}},
        }
        sp.run([ffmpeg.FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                "-i", nar, "-c:a", "aac", "-b:a", "192k",
                chunk["audio"]["path"]], check=True)
        # route the render dir into tmp_path via monkeypatched render_dir
        import app.pipeline.render as RM
        import os as _os
        real_rdir = RM.render_dir

        def fake_rdir(pid):
            return tmp_path

        import app.paths as paths_mod
        orig = paths_mod.render_dir
        paths_mod.render_dir = fake_rdir
        RM.render_dir = fake_rdir
        try:
            out = render_chunk_draft(proj, chunk,
                                     out_path=str(tmp_path / "draft.mp4"))
        finally:
            paths_mod.render_dir = orig
            RM.render_dir = real_rdir
        assert _os.path.exists(out["path"])
        capdir = tmp_path / "captions"
        assert not capdir.exists() or not any(capdir.iterdir()), \
            "caption temp files must be cleaned"

    @pytest.mark.skipif(FONT is None, reason="no font on this machine")
    def test_full_chunk_caption_graph_renders(self, tmp_path):
        """A 7-filter graph (captions + title) in ONE filter_complex —
        the exact shape of the failed chunk draft mux."""
        filters = [
            R._drawtext("The ocean is the oldest storyteller on Earth",
                        FONT, 13, "white", "0.92", "(w-text_w)/2",
                        "(h-text_h-52)", enable="between(t,0.0,4.0)"),
            R._drawtext("we have explored less than 5% of its depths",
                        FONT, 13, "white", "0.92", "(w-text_w)/2",
                        "(h-text_h-14)", enable="between(t,0.0,4.0)"),
            R._drawtext("Earth's Connected Story: From Ocean Depths "
                        "to Cosmic Horizons", FONT, 22, "white",
                        "0.92", "(w-text_w)/2", "(h-text_h)/2-90",
                        enable="between(t,0.2,1.8)"),
        ]
        res = subprocess.run(
            [ffmpeg.FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
             "-f", "lavfi", "-i", "color=c=black:s=320x180:d=2",
             "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
             "-filter_complex", f"[0:v]{','.join(filters)}[v]",
             "-map", "[v]", "-map", "1:a",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
             "-c:a", "aac", str(tmp_path / "mux.mp4")],
            capture_output=True, text=True, timeout=300)
        assert res.returncode == 0, res.stderr[-800:]
