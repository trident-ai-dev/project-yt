"""Hardware acceleration regression coverage for the phone render path."""
from app.media import ffmpeg
from app.pipeline import render


def test_vulkan_filter_capability_is_runtime_gated():
    status = ffmpeg.vulkan_status()
    assert {"scale_vulkan", "xfade_vulkan"} <= ffmpeg.vulkan_filters()
    assert status["available"] == (status["scale_probe"] and status["xfade_probe"])
    # A listed filter is only a build capability. Production selection must
    # remain false when the native runtime probe fails.
    assert ffmpeg.video_processing_tag() in {"cpu", "vulkan"}
    if not status["available"]:
        assert ffmpeg.video_processing_tag() == "cpu"


def test_vulkan_probe_reports_loader_and_failure_reason():
    status = ffmpeg.vulkan_status()
    assert status["loader"] in {"termux", "android-system-vulkan-shim"}
    if not status["available"]:
        assert status["reason"]


def test_real_phone_hardware_selection():
    assert ffmpeg.video_encoder_tag() == "h264_hw"
    assert ffmpeg.expected_video_codec() == "h264"
    assert ffmpeg.video_encode_args(1920, 1080, 30)[0] == "h264_mediacodec"


def test_video_decoder_selection_for_hevc(monkeypatch, tmp_path):
    source = tmp_path / "source.mp4"
    monkeypatch.setattr(ffmpeg, "probe", lambda _p: {"video": {"codec": "hevc"}})
    monkeypatch.setattr(ffmpeg, "_available_decoders",
                        lambda audio=False: {"hevc_mediacodec"})
    monkeypatch.setitem(ffmpeg._HW_DECODER_STATUS, "hevc_mediacodec", True)
    from app import config as app_config
    monkeypatch.setattr(app_config, "load", lambda: {"quality": {"hardware_video_decode": True}})
    assert ffmpeg.video_decoder_args(str(source)) == ["-c:v", "hevc_mediacodec"]


def test_audio_decoder_selection_for_mp3(monkeypatch, tmp_path):
    source = tmp_path / "smoke_test.mp3"
    source.write_bytes(b"test fixture")
    monkeypatch.setattr(ffmpeg, "probe", lambda _p: {"audio": {"codec": "mp3"}})
    monkeypatch.setattr(
        ffmpeg, "_available_decoders",
        lambda audio=False: {"mp3_mediacodec"} if audio else set(),
    )
    monkeypatch.setitem(ffmpeg._HW_AUDIO_DECODER_STATUS, "mp3_mediacodec", True)
    from app import config as app_config
    monkeypatch.setattr(app_config, "load",
                        lambda: {"quality": {"hardware_audio_decode": True}})
    assert ffmpeg.audio_decoder_args(str(source)) == ["-c:a", "mp3_mediacodec"]


def test_event_filter_uses_vulkan_when_forced():
    spec = render._event_vf_spec(
        {"source_fps": 30, "seg_duration": 1.0,
         "_kb": {"amp": 0.03, "mode": "zoom_in"}},
        320, 180, 30, "cinematic", None, True, True, force_vulkan=True)
    assert "hwupload=derive_device=vulkan" in spec
    assert "libplacebo=" in spec
    assert "hwdownload" in spec
    assert "zoompan=" in spec


def test_vulkan_xfade_chain_is_hardware():
    events = [
        {"seg_duration": 1.0, "transition": "fade"},
        {"seg_duration": 1.0, "transition": "fade"},
    ]
    chain, label, duration = render._vulkan_xfade_chain_spec(
        ["a.mp4", "b.mp4"], events, "cinematic")
    joined = ";".join(chain)
    assert "xfade_vulkan" in joined
    assert "hwupload=derive_device=vulkan" in joined
    assert label == "[vhout]"
    assert duration > 0


def test_final_filter_can_use_vulkan(monkeypatch):
    monkeypatch.setattr(render, "_use_vulkan_video_filters", lambda: True)
    spec = render._final_video_filter_spec(320, 180, 30)
    assert "libplacebo=" in spec
    assert "hwupload=derive_device=vulkan" in spec
