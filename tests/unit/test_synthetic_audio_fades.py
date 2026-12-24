"""Synthetic audio fade regression tests (real ffmpeg, spec §24).

Regressed bug: `generate_synthetic_music` faded OUT at st=2 regardless of
duration (60-90s beds were silent after 4.5s) and `generate_synthetic_sfx`
faded out at st=0.05 (2-20s SFX were silent after 0.45s).

These tests measure the ACTUAL audio energy in the middle/tail windows of
generated files — silence there fails, sound passes.
"""
from __future__ import annotations

import re
import subprocess

from app.media import ffmpeg


def _mean_volume_db(path: str, start: float, dur: float) -> float | None:
    res = subprocess.run(
        [ffmpeg.FFMPEG, "-hide_banner", "-loglevel", "info",
         "-ss", f"{start:.2f}", "-i", path, "-t", f"{dur:.2f}",
         "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True, text=True, timeout=180)
    m = re.search(r"mean_volume:\s*(-?[\d.]+)\s*dB", res.stderr or "")
    return float(m.group(1)) if m else None


class TestSyntheticMusicFades:
    def test_music_bed_audible_until_the_end(self, tmp_path):
        """A 10s bed must NOT be silent in its second half (old bug:
        fade-out at st=2 killed everything after ~4.5s)."""
        out = str(tmp_path / "bed.mp3")
        ffmpeg.generate_synthetic_music("calm", out, 10.0)
        mid = _mean_volume_db(out, 5.0, 3.0)      # t=5..8: audible
        tail = _mean_volume_db(out, 8.0, 1.0)     # t=8..9: pre-fade, audible
        assert mid is not None and mid > -50, f"music silent mid-bed: {mid} dB"
        assert tail is not None and tail > -50, f"music silent near end: {tail} dB"


class TestSyntheticSfxFades:
    def test_boom_audible_beyond_half_second(self, tmp_path):
        """A 3.5s boom must not die at 0.45s (old bug: st=0.05 fade)."""
        out = str(tmp_path / "boom.mp3")
        ffmpeg.generate_synthetic_sfx("boom", out, 3.5)
        mid = _mean_volume_db(out, 1.0, 1.8)
        assert mid is not None and mid > -50, f"boom silent after fade: {mid} dB"

    def test_riser_audible_through_its_build(self, tmp_path):
        """A 6s riser builds tension to the end — no early fade-out."""
        out = str(tmp_path / "riser.mp3")
        ffmpeg.generate_synthetic_sfx("riser", out, 6.0)
        late = _mean_volume_db(out, 4.0, 1.4)
        assert late is not None and late > -50, f"riser silent late: {late} dB"
