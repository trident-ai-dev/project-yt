from __future__ import annotations

from pathlib import Path

from ytv2 import config, pipeline


def _source(width=1280, height=720, **extra):
    row = {
        "width": width,
        "height": height,
        "sample_aspect_ratio": "1:1",
        "rotation": 0,
        "codec_name": "h264",
    }
    row.update(extra)
    return row


def test_opencl_filter_is_restricted_to_720p_class_landscape_upscales(monkeypatch):
    monkeypatch.setattr(config, "load", lambda: {"quality": {"opencl_video_filters": True}})
    monkeypatch.setattr(pipeline, "_render_opencl_video_probe", lambda: (True, "Mali-G57 ok"))

    vf = pipeline._render_opencl_horror_filter(1920, 1080, 24, _source())
    assert vf is not None
    assert "program_opencl=" in vf
    assert "scale_fill_grade_bilinear" in vf
    assert "size=1920x1080" in vf
    assert "hwdownload,format=nv12" in vf

    assert pipeline._render_opencl_horror_filter(
        1920, 1080, 24, _source(3840, 2160)
    ) is None
    assert pipeline._render_opencl_horror_filter(
        1920, 1080, 24, _source(1920, 1080)
    ) is None
    assert pipeline._render_opencl_horror_filter(
        1080, 1920, 24, _source()
    ) is None
    assert pipeline._render_opencl_horror_filter(
        1920, 1080, 30, _source()
    ) is None


def test_opencl_filter_keeps_unsafe_geometry_and_processing_on_cpu(monkeypatch):
    monkeypatch.setattr(config, "load", lambda: {"quality": {"opencl_video_filters": True}})
    monkeypatch.setattr(pipeline, "_render_opencl_video_probe", lambda: (True, "Mali-G57 ok"))

    assert pipeline._render_opencl_horror_filter(
        1920, 1080, 24, _source(rotation=90)
    ) is None
    assert pipeline._render_opencl_horror_filter(
        1920, 1080, 24, _source(sample_aspect_ratio="4:3")
    ) is None
    assert pipeline._render_opencl_horror_filter(
        1920, 1080, 24, _source(), stabilize=True
    ) is None
    assert pipeline._render_opencl_horror_filter(
        1920, 1080, 24, _source(), hardware_decoder=True
    ) is None
    assert pipeline._render_opencl_horror_filter(
        1920, 1080, 24, _source(), crop_position=(0.0, 0.5)
    ) is None


def test_opencl_filter_respects_runtime_probe_and_config(monkeypatch):
    monkeypatch.setattr(config, "load", lambda: {"quality": {"opencl_video_filters": True}})
    monkeypatch.setattr(pipeline, "_render_opencl_video_probe", lambda: (False, "driver unavailable"))
    assert pipeline._render_opencl_horror_filter(1920, 1080, 24, _source()) is None

    monkeypatch.setattr(config, "load", lambda: {"quality": {"opencl_video_filters": False}})
    monkeypatch.setattr(pipeline, "_render_opencl_video_probe", lambda: (_ for _ in ()).throw(
        AssertionError("probe must not run when the feature is disabled")
    ))
    assert pipeline._render_opencl_horror_filter(1920, 1080, 24, _source()) is None


def test_opencl_video_cache_profile_changes_when_toggle_changes(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "_render_toolchain_signature", lambda: "test-ffmpeg")
    current = {"quality": {"opencl_video_filters": True}}
    monkeypatch.setattr(config, "load", lambda: current)
    first = pipeline._render_video_cache_profile_fingerprint(
        {"inputs": {"duration": 3.0, "aspect": "16:9", "style": "horror"}},
        [], 72, 24, 1920, 1080, True, False, True, 6,
        "h264_mediacodec", ["-c:v", "h264_mediacodec"], set(),
    )
    current = {"quality": {"opencl_video_filters": False}}
    monkeypatch.setattr(config, "load", lambda: current)
    second = pipeline._render_video_cache_profile_fingerprint(
        {"inputs": {"duration": 3.0, "aspect": "16:9", "style": "horror"}},
        [], 72, 24, 1920, 1080, True, False, True, 6,
        "h264_mediacodec", ["-c:v", "h264_mediacodec"], set(),
    )
    assert first != second


def test_bundled_opencl_kernel_exists_and_has_expected_entrypoint():
    kernel = pipeline._render_opencl_kernel_path()
    assert kernel.is_file()
    text = kernel.read_text(encoding="utf-8")
    assert "__kernel void scale_fill_grade_bilinear" in text
    assert "CLK_FILTER_LINEAR" in text
    assert "write_imagef(dst, p, value)" in text
