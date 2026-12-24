"""Production hardware-encoder selection regressions."""

from app.media import ffmpeg


def test_h264_is_preferred_when_both_hardware_encoders_exist(monkeypatch):
    monkeypatch.setattr(ffmpeg, "_HW_ENCODERS",
                        {"hevc_mediacodec", "h264_mediacodec"})
    args = ffmpeg.video_encode_args(1920, 1080, 30)
    assert args[:3] == ["h264_mediacodec", "-b:v", "4M"]
    assert ffmpeg.video_encoder_tag() == "h264_hw"
    assert ffmpeg.expected_video_codec() == "h264"


def test_h264_hardware_is_selected_when_available(monkeypatch):
    monkeypatch.setattr(ffmpeg, "_HW_ENCODERS", {"h264_mediacodec"})
    args = ffmpeg.video_encode_args(1920, 1080, 30)
    assert args[:3] == ["h264_mediacodec", "-b:v", "4M"]
    assert ffmpeg.video_encoder_tag() == "h264_hw"
    assert ffmpeg.expected_video_codec() == "h264"


def test_x264_is_final_fallback(monkeypatch):
    monkeypatch.setattr(ffmpeg, "_HW_ENCODERS", set())
    args = ffmpeg.video_encode_args(1280, 720, 30, crf="21")
    assert args == ["libx264", "-preset", "veryfast", "-crf", "21"]
    assert ffmpeg.video_encoder_tag() == "h264_sw"
    assert ffmpeg.expected_video_codec() == "h264"


def test_hevc_only_capability_does_not_override_h264_production_policy(monkeypatch):
    monkeypatch.setattr(ffmpeg, "_HW_ENCODERS", {"hevc_mediacodec"})
    assert ffmpeg.video_encode_args(1920, 1080, 30)[0] == "libx264"
    assert ffmpeg.video_encoder_tag() == "h264_sw"
    assert ffmpeg.expected_video_codec() == "h264"


def test_real_phone_encoder_selection_is_h264_mediacodec():
    assert ffmpeg.hardware_h264_available() is True
    assert ffmpeg.video_encode_args(1920, 1080, 30)[0] == "h264_mediacodec"
