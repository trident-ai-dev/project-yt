"""FPS tolerance regression (found by the 4-minute real-scrapers E2E).

A 4-minute 24fps video probes as 23.995 (frame-count rounding over
long durations) — the final-render verification demanded an EXACT fps
match and failed the whole project AFTER the render succeeded.
Real encodes drift by 0.005-0.02; 0.1 tolerance is honest.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

class TestFpsTolerance:
    def test_23995_accepts_24(self):
        """The exact 4-minute failure: 23.995 vs 24."""
        import app.media.ffmpeg as fmod
        orig = fmod.probe

        class Info:
            duration = 240.5

            def __init__(self):
                self.video = {"width": 960, "height": 540, "fps": 23.995,
                              "codec": "h264"}
                self.audio = {"codec": "aac"}
                self.format_name = "mov"
                self.size_bytes = 1

            def __getitem__(self, k):
                return getattr(self, k)

            def get(self, k, d=None):
                return getattr(self, k, d)

        fmod.probe = lambda p: Info()
        try:
            out = fmod.validate_media("/x.mp4", {
                "video": {"width": 960, "height": 540, "fps": 24.0},
                "audio": True, "min_duration": 235})
        finally:
            fmod.probe = orig
        assert out is not None

    def test_24_accepts_24(self):
        import app.media.ffmpeg as fmod
        orig = fmod.probe

        class Info:
            duration = 240.5

            def __init__(self):
                self.video = {"width": 960, "height": 540, "fps": 24.0,
                              "codec": "h264"}
                self.audio = {"codec": "aac"}
                self.format_name = "mov"
                self.size_bytes = 1

            def __getitem__(self, k):
                return getattr(self, k)

            def get(self, k, d=None):
                return getattr(self, k, d)

        fmod.probe = lambda p: Info()
        try:
            out = fmod.validate_media("/x.mp4", {
                "video": {"width": 960, "height": 540, "fps": 24.0},
                "audio": True, "min_duration": 235})
        finally:
            fmod.probe = orig
        assert out is not None

    def test_30_rejects_24(self):
        import app.media.ffmpeg as fmod
        orig = fmod.probe

        class Info:
            duration = 240.5

            def __init__(self):
                self.video = {"width": 960, "height": 540, "fps": 30.0,
                              "codec": "h264"}
                self.audio = {"codec": "aac"}
                self.format_name = "mov"
                self.size_bytes = 1

            def __getitem__(self, k):
                return getattr(self, k)

            def get(self, k, d=None):
                return getattr(self, k, d)

        fmod.probe = lambda p: Info()
        try:
            with pytest.raises(RuntimeError, match="fps"):
                fmod.validate_media("/x.mp4", {
                    "video": {"width": 960, "height": 540, "fps": 24.0},
                    "audio": True, "min_duration": 235})
        finally:
            fmod.probe = orig
