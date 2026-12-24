"""The 900s-per-invocation encode cap must not be reachable.

Run yt-6a9a4c64-114d19 failed at `chunk_ck04-00_draft` because one event was
handed seg_duration=76.8s. At the 8.7-18.5 s-of-CPU-per-output-second this SoC
measured, that single ffmpeg call needed 670-1420 s against a hard 900 s cap:
the hardware encoder timed out, the libx264 fallback timed out, and the stage
died. These tests pin the split so no invocation can be handed more than
MAX_EVENT_SECONDS.
"""
from __future__ import annotations

import pytest

from app.pipeline import render


def _event(dur: float, start: float = 0.0) -> dict:
    return {"id": "ck04-00-e000", "clip_file": "", "source_start": start,
            "seg_duration": dur}


@pytest.fixture
def wired(tmp_path, monkeypatch):
    """Stub the encode + concat + filtergraph so only the splitting is real."""
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"\x00" * 64)
    calls: list[list[str]] = []
    concats: list[list[str]] = []

    def fake_run(args, timeout=None):
        calls.append([str(a) for a in args])
        # honour -t by creating the requested output, like the real binary
        out = args[-1]
        with open(out, "wb") as fh:
            fh.write(b"\x00" * 32)
        return 0

    monkeypatch.setattr(render.ffmpeg, "run_ffmpeg", fake_run)
    monkeypatch.setattr(render.ffmpeg, "concat_video",
                        lambda inputs, out, copy=True: concats.append(list(inputs)))
    monkeypatch.setattr(render.ffmpeg, "video_encode_args",
                        lambda *a, **k: ["libx264", "-preset", "veryfast"])
    monkeypatch.setattr(render, "_event_vf_spec", lambda *a, **k: "null")
    ev = _event(0.0)
    ev["clip_file"] = str(src)
    return ev, calls, concats, tmp_path


def _t_values(calls):
    out = []
    for c in calls:
        i = c.index("-t")
        out.append(float(c[i + 1]))
    return out


class TestLongEventIsSplit:
    def test_76s_event_never_reaches_the_cap(self, wired):
        ev, calls, concats, tmp = wired
        ev["seg_duration"] = 76.8          # the exact value that killed the run
        out = str(tmp / "seg.mp4")
        render.render_event_segment(ev, 1920, 1080, 30.0, out)

        assert len(calls) == 3, f"expected 3 parts, got {len(calls)}"
        for t in _t_values(calls):
            assert t <= render.MAX_EVENT_SECONDS, (
                f"a single ffmpeg call was handed -t {t}, over the "
                f"{render.MAX_EVENT_SECONDS}s cap")
        assert sum(_t_values(calls)) == pytest.approx(76.8, abs=0.01), (
            "splitting must preserve total duration")
        assert len(concats) == 1 and len(concats[0]) == 3
        assert not list(tmp.glob("*.part*.mp4")), "part files must be cleaned up"

    def test_source_start_advances_across_parts(self, wired):
        ev, calls, concats, tmp = wired
        ev["seg_duration"] = 76.8
        ev["source_start"] = 5.0
        render.render_event_segment(ev, 1920, 1080, 30.0, str(tmp / "s.mp4"))
        starts = [float(c[c.index("-ss") + 1]) for c in calls]
        assert starts == pytest.approx([5.0, 5.0 + 25.6, 5.0 + 51.2], abs=0.01)

    def test_short_event_is_a_single_call(self, wired):
        ev, calls, concats, tmp = wired
        ev["seg_duration"] = 11.9          # the largest value chunk 1 produced
        render.render_event_segment(ev, 1920, 1080, 30.0, str(tmp / "s.mp4"))
        assert len(calls) == 1
        assert concats == [], "a short event must not be concat'd"
        assert _t_values(calls) == [11.9]

    def test_cap_is_inside_the_measured_encode_budget(self):
        # 900 s / worst measured 18.5 s-per-output-second = 48.6 s of output.
        worst_rate = 18.5
        assert render.MAX_EVENT_SECONDS * worst_rate < render.ENCODE_TIMEOUT, (
            "MAX_EVENT_SECONDS is too large to encode inside ENCODE_TIMEOUT")
