from ytv2.pipeline import (
    _apply_render_stage_resolution_default,
    _minimum_delivery_dimensions,
    _minimum_render_video_bitrate,
)


def test_landscape_default_is_upgraded_only_at_render_stage():
    manifest = {"inputs": {"aspect": "16:9", "width": 1280, "height": 720,
                            "resolution": "1280x720"}}
    assert _apply_render_stage_resolution_default(manifest) == (1280, 720, 1920, 1080)
    assert manifest["inputs"]["width"] == 1920
    assert manifest["inputs"]["height"] == 1080
    assert manifest["inputs"]["resolution"] == "1920x1080"


def test_portrait_and_square_defaults_keep_their_aspect_ratio():
    portrait = {"inputs": {"aspect": "9:16", "width": 720, "height": 1280}}
    square = {"inputs": {"aspect": "1:1", "width": 720, "height": 720}}
    assert _apply_render_stage_resolution_default(portrait) == (720, 1280, 1080, 1920)
    assert (portrait["inputs"]["width"], portrait["inputs"]["height"]) == (1080, 1920)
    assert _apply_render_stage_resolution_default(square) == (720, 720, 1080, 1080)
    assert (square["inputs"]["width"], square["inputs"]["height"]) == (1080, 1080)


def test_legacy_360p_project_is_promoted_but_full_hd_and_4k_are_preserved():
    old_project = {"inputs": {"aspect": "16:9", "width": 640, "height": 360,
                              "resolution": "640x360"}}
    full_hd = {"inputs": {"aspect": "16:9", "width": 1920, "height": 1080,
                           "resolution": "1920x1080"}}
    four_k = {"inputs": {"aspect": "16:9", "width": 3840, "height": 2160,
                          "resolution": "3840x2160"}}
    assert _apply_render_stage_resolution_default(old_project) == (640, 360, 1920, 1080)
    assert (old_project["inputs"]["width"], old_project["inputs"]["height"]) == (1920, 1080)
    assert _apply_render_stage_resolution_default(full_hd) is None
    assert _apply_render_stage_resolution_default(four_k) is None
    assert (four_k["inputs"]["width"], four_k["inputs"]["height"]) == (3840, 2160)


def test_sub_full_hd_landscape_sizes_are_promoted_and_unknown_aspects_are_not_guessed():
    lower = {"inputs": {"aspect": "16:9", "width": 1600, "height": 900}}
    unsupported = {"inputs": {"aspect": "4:3", "width": 640, "height": 480}}
    assert _apply_render_stage_resolution_default(lower) == (1600, 900, 1920, 1080)
    assert _apply_render_stage_resolution_default(unsupported) is None


def test_render_quality_guard_uses_resolution_and_codec_budget():
    assert _minimum_delivery_dimensions(640, 360) == (1920, 1080)
    assert _minimum_delivery_dimensions(720, 1280) == (1080, 1920)
    assert _minimum_delivery_dimensions(1080, 1080) == (1080, 1080)
    assert _minimum_render_video_bitrate(1920, 1080, 24, "hevc_mediacodec") >= 3_000_000
    assert _minimum_render_video_bitrate(1920, 1080, 24, "h264_mediacodec") >= 3_800_000
    assert _minimum_render_video_bitrate(1920, 1080, 24, "libx264") >= 2_000_000


def test_missing_aspect_is_inferred_only_from_a_supported_canvas_ratio():
    legacy = {"inputs": {"width": 640, "height": 360, "resolution": "640x360"}}
    unsupported = {"inputs": {"width": 640, "height": 480}}
    assert _apply_render_stage_resolution_default(legacy) == (640, 360, 1920, 1080)
    assert _apply_render_stage_resolution_default(unsupported) is None
