from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from ytv2 import config, pipeline


def _test_source_files(tmp_path: Path, count: int = 24) -> list[dict]:
    rows = []
    for i in range(count):
        path = tmp_path / f"clip-{i:03d}.mp4"
        path.write_bytes(b"real-test-source" * 100)
        rows.append({"path": str(path), "duration": 1.0, "scene_id": f"s{i // 2:02d}"})
    return rows


def test_segment_render_settings_are_bounded(monkeypatch):
    monkeypatch.setattr(config, "load", lambda: {"quality": {
        "segmented_render_enabled": True,
        "render_segment_clip_count": 1000,
        "render_segment_workers": 99,
    }})
    assert pipeline._segmented_render_settings() == (True, 12, 1)


def test_segment_render_not_used_for_transitions_or_small_projects(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "load", lambda: {"quality": {"segmented_render_enabled": True}})
    monkeypatch.setattr(pipeline, "_log", lambda *_a, **_kw: None)
    clips = _test_source_files(tmp_path, 4)
    kwargs = dict(
        pid="segment-skip", manifest={"inputs": {"duration": 4, "width": 640, "height": 360,
                                                    "fps": 24, "audio_path": ""}},
        clips=clips, clip_frame_counts=[24] * 4, music={}, render_sfx=[], ambience=None,
        audio_graph=[], output=tmp_path / "final.mp4", target_video_frames=96,
        fps=24, width=640, height=360, horror_on=False, stabilize_shots=False,
        fast_scene_cuts=False, render_token="test", render_fingerprint="fingerprint",
        encoder_name="h264_mediacodec", encoder_args=["-c:v", "h264_mediacodec"],
    )
    assert pipeline._try_segmented_hardcut_render(**kwargs) is None


@pytest.mark.parametrize(
    "encoder_name,encoder_args",
    [
        ("h264_mediacodec", ["-c:v", "h264_mediacodec", "-b:v", "5000k"]),
        ("libx264", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-threads", "4", "-pix_fmt", "yuv420p"]),
    ],
)
def test_segmented_render_validates_chunks_rebases_audio_and_publishes_atomically(
    monkeypatch, tmp_path, encoder_name, encoder_args
):
    monkeypatch.setattr(config, "load", lambda: {"quality": {
        "segmented_render_enabled": True,
        "render_segment_clip_count": 6,
        "render_segment_workers": 2,
        "render_filter_threads": 2,
    }})
    logs = []
    monkeypatch.setattr(pipeline, "_log", lambda _pid, message: logs.append(message))
    monkeypatch.setattr(pipeline, "_persist_render_input_fingerprint", lambda *_a: None)
    monkeypatch.setattr(pipeline.media, "frozen_tail_check", lambda *_a, **_kw: {
        "pass": True, "reason": "ok"})

    clips = _test_source_files(tmp_path, 24)
    narration = tmp_path / "narration.mp3"
    music_path = tmp_path / "music.m4a"
    narration.write_bytes(b"narration" * 100)
    music_path.write_bytes(b"music" * 100)
    out = tmp_path / "publish.mp4"
    out.write_bytes(b"previous-good-output" * 100)
    mux_commands = []
    audio_commands = []
    sfx_window_commands = []
    video_segment_commands = []

    def fake_run(command, timeout=120):
        staged = Path(command[-1])
        if "-f" in command and "f32le" in command and staged.suffix == ".f32le":
            audio_commands.append(list(command))
            sfx_window_commands.append(list(command))
            graph = command[command.index("-filter_complex") + 1]
            import re
            match = re.search(r"atrim=end_sample=(\d+)", graph)
            assert match, graph
            staged.write_bytes(b"\0" * (int(match.group(1)) * 8))
        else:
            staged.write_bytes(b"validated-staged-output" * 3000)
            if "pcm_f32le" in command:
                audio_commands.append(list(command))
        if "-f" in command and "concat" in command:
            mux_commands.append(list(command))
        elif "-c:v" in command:
            video_segment_commands.append(list(command))
        return subprocess.CompletedProcess(command, 0, "", "")

    def fake_probe(path):
        name = Path(path).name
        if "segmented-rendering" in name:
            return {
                "duration": 24.0, "video_duration": 24.0, "audio_duration": 24.0,
                "video": True, "audio": True, "width": 640, "height": 360,
                "bit_rate": 5_000_000, "fps": "24/1", "video_frame_count": 576,
            }
        if "audio-stem" in name:
            return {
                "duration": 24.0, "video_duration": 0.0, "audio_duration": 24.0,
                "video": False, "audio": True, "width": 0, "height": 0,
                "bit_rate": 1_500_000, "fps": "0/0",
            }
        return {
            "duration": 6.0, "video_duration": 6.0, "audio_duration": 0.0,
            "video": True, "audio": False, "width": 640, "height": 360,
            "bit_rate": 5_000_000, "fps": "24/1", "video_frame_count": 144,
        }

    monkeypatch.setattr(pipeline.media, "_run", fake_run)
    monkeypatch.setattr(pipeline.media, "probe", fake_probe)
    def fake_measure(path, *_args, **_kwargs):
        if "segmented-rendering" in Path(path).name:
            return {"input_i": -16.1, "input_tp": -2.2, "input_lra": 2.8,
                    "input_thresh": -26.0, "target_offset": 0.0}
        return {"input_i": -17.2, "input_tp": -4.0, "input_lra": 3.0,
                "input_thresh": -27.0, "target_offset": 0.2}
    monkeypatch.setattr(pipeline, "_measure_program_loudness", fake_measure)
    manifest = {"inputs": {
        "duration": 24.0, "width": 640, "height": 360, "fps": 24,
        "audio_path": str(narration), "style": "cinematic",
    }}
    sfx_path = tmp_path / "sfx.wav"
    sfx_path.write_bytes(b"a real effect" * 100)
    starts = [0.5, 2.0, 3.5, 5.0, 6.5, 8.0, 9.5, 11.0, 12.5, 14.0]
    sfx = [{"path": str(sfx_path), "start": t, "duration": 0.5, "physics_gain_db": -6.0}
           for t in starts]
    graph = ["[24:a]anull[narr]", "[25:a]anull[music]"]
    # Match the production audio graph: each SFX has a numeric source-input
    # node ending in [spreN], followed by a label-only node ending in [sN].
    # The segmented renderer must remove both before remapping audio inputs.
    for i in range(len(sfx)):
        graph.append(f"[{26+i}:a]volume=1,asetpts=PTS-STARTPTS,adelay=500|500[spre{i}]")
        graph.append(f"[spre{i}]anull[s{i}]")
    graph += ["[narr][music]" + "".join(f"[s{i}]" for i in range(len(sfx)))
              + f"amix=inputs={2+len(sfx)}:duration=first:dropout_transition=0:normalize=0[mixraw]",
              "[mixraw]anull[aout]"]
    result = pipeline._try_segmented_hardcut_render(
        pid="segment-unit", manifest=manifest, clips=clips,
        clip_frame_counts=[24] * 24, music={"path": str(music_path)},
        render_sfx=sfx, ambience=None, audio_graph=graph, output=out,
        target_video_frames=576, fps=24, width=640, height=360,
        horror_on=False, stabilize_shots=False, fast_scene_cuts=True,
        render_token="unit-token", render_fingerprint="fingerprint-123",
        encoder_name=encoder_name,
        encoder_args=encoder_args,
    )

    assert result == out, "\n".join(logs)
    assert out.read_bytes().startswith(b"validated-staged-output")
    assert len(mux_commands) == 1
    assert len(sfx_window_commands) == 2, "ten events should be split at a safe timing gap, not dropped"
    assert len(audio_commands) == 3, "two windowed SFX mixes plus one full programme mix"
    assert len(video_segment_commands) == 4
    # CFR conversion should discard excess source frames before expensive 1080p scaling.
    for command in video_segment_commands:
        graph_text = command[command.index("-filter_complex") + 1]
        assert graph_text.index("fps=24:round=near:eof_action=pass") < graph_text.index("scale=")
    assert sum(cmd.count(str(sfx_path)) for cmd in sfx_window_commands) == len(sfx), \
        "all SFX sources must be included exactly once in the windowed stem"
    mux = mux_commands[0]
    assert "-filter_complex" not in mux, "final mux should not re-run the audio graph"
    assert "-map" in mux and [mux[i + 1] for i, value in enumerate(mux[:-1]) if value == "-map"] == ["0:v:0", "1:a:0"]
    assert "-c:v" in mux and mux[mux.index("-c:v") + 1] == "copy"
    assert "-c:a" in mux and mux[mux.index("-c:a") + 1] == "aac"
    assert "-af" in mux and "measured_I=-17.20" in mux[mux.index("-af") + 1],         "measured loudness correction must happen during the one final AAC mux"
    audio_cmd = audio_commands[-1]
    audio_graph_index = audio_cmd.index("-filter_complex") + 1
    assert "[0:a]anull[narr]" in audio_cmd[audio_graph_index]
    assert "[1:a]anull[music]" in audio_cmd[audio_graph_index]
    assert "[2:a]" in audio_cmd[audio_graph_index], "the pre-mixed full SFX stem must be one mixer input"
    assert "[s0]" not in audio_cmd[audio_graph_index], "individual delayed SFX branches must not return to the full-length graph"
    assert str(sfx_path) not in audio_cmd, "individual cue files should be consumed by the local window mixer only"
    assert "-c:a" in audio_cmd and audio_cmd[audio_cmd.index("-c:a") + 1] == "pcm_f32le"
    assert all("+faststart" not in cmd for cmd in video_segment_commands)
    assert not list(tmp_path.glob(".unit-token-seg-*.mp4"))
    assert not list(tmp_path.glob(".unit-token-segments.ffconcat"))
    assert not list(tmp_path.glob(".unit-token-segmented-rendering.mp4"))
    assert not list(tmp_path.glob(".audio-stem-fingerprint-123.wav"))
    assert not list(tmp_path.glob(".sfx-stem-fingerprint-123.f32le"))
    assert not list(tmp_path.glob(".sfx-window-fingerprint-*.f32le"))

    # Simulate an audio-only revision: a new whole-render fingerprint rebuilds
    # audio stems/final AAC, but must reuse every verified video segment.
    video_segment_commands.clear()
    mux_commands.clear()
    logs.clear()
    result_again = pipeline._try_segmented_hardcut_render(
        pid="segment-unit-audio-revision", manifest=manifest, clips=clips,
        clip_frame_counts=[24] * 24, music={"path": str(music_path)},
        render_sfx=sfx, ambience=None, audio_graph=graph, output=out,
        target_video_frames=576, fps=24, width=640, height=360,
        horror_on=False, stabilize_shots=False, fast_scene_cuts=True,
        render_token="unit-token-audio-revision", render_fingerprint="fingerprint-audio-revision",
        encoder_name=encoder_name,
        encoder_args=encoder_args,
    )
    assert result_again == out
    assert not video_segment_commands, "audio-only revision must not re-encode cached video segments"
    assert len(mux_commands) == 1
    assert sum("reused from validated cache" in line for line in logs) == 4


def test_render_input_fingerprint_changes_when_source_metadata_changes(monkeypatch, tmp_path):
    source = tmp_path / "source.mp4"
    audio = tmp_path / "voice.mp3"
    source.write_bytes(b"clip-a")
    audio.write_bytes(b"voice-a")
    monkeypatch.setattr(config, "load", lambda: {"quality": {
        "segmented_render_enabled": True, "render_segment_clip_count": 6,
        "render_segment_workers": 2, "render_filter_threads": 2,
    }})
    manifest = {
        "inputs": {"duration": 1, "width": 640, "height": 360, "fps": 24,
                    "style": "cinematic", "audio_path": str(audio)},
        "assets": {"video": [{"path": str(source), "duration": 1.0, "id": "clip"}],
                    "music": {"path": str(source), "id": "music"}, "sfx": []},
    }
    first = pipeline._render_input_fingerprint(manifest)
    source.write_bytes(b"clip-b-with-new-size")
    second = pipeline._render_input_fingerprint(manifest)
    assert first != second



def test_source_aware_scale_skips_only_verified_noop_crop():
    same_ratio = pipeline._render_basic_video_filter(1920, 1080, {
        "width": 1280, "height": 720, "sample_aspect_ratio": "1:1",
    })
    assert "scale=1920:1080:flags=lanczos" in same_ratio
    assert "crop=" not in same_ratio
    non_square_pixels = pipeline._render_basic_video_filter(1920, 1080, {
        "width": 1280, "height": 720, "sample_aspect_ratio": "4:3",
    })
    assert "force_original_aspect_ratio=increase" in non_square_pixels
    assert "crop=1920:1080" in non_square_pixels
    unknown_sar = pipeline._render_basic_video_filter(1920, 1080, {
        "width": 1280, "height": 720,
    })
    assert "crop=1920:1080" in unknown_sar
    rotated = pipeline._render_basic_video_filter(1920, 1080, {
        "width": 1920, "height": 1080, "sample_aspect_ratio": "1:1", "rotation": 90,
    })
    assert "crop=1920:1080" in rotated


def test_crop_before_scale_avoids_oversized_portrait_intermediate_without_losing_lanczos():
    portrait = pipeline._render_basic_video_filter(1080, 1920, {
        "width": 1280, "height": 720, "sample_aspect_ratio": "1:1", "rotation": 0,
    }, crop_position=(0.5, 0.5))
    assert "crop=405:720:437:0:exact=1" in portrait
    assert "scale=1080:1920:flags=lanczos" in portrait
    assert "force_original_aspect_ratio=increase" not in portrait

    landscape = pipeline._render_basic_video_filter(1920, 1080, {
        "width": 720, "height": 1280, "sample_aspect_ratio": "1:1", "rotation": 0,
    }, crop_position=(0.25, 0.75))
    assert "crop=720:405:" in landscape
    assert "scale=1920:1080:flags=lanczos" in landscape

    # Ambiguous pixel aspect or display rotation keep the conservative path.
    unknown_sar = pipeline._render_basic_video_filter(1080, 1920, {
        "width": 1280, "height": 720, "rotation": 0,
    })
    assert "force_original_aspect_ratio=increase" in unknown_sar


def test_horror_portrait_filter_crops_before_lanczos_resize_when_geometry_is_known():
    horror_vf = pipeline._horror_vf
    f = {"duration": 4.0, "horror": {"motion": "locked", "transition": "cut"}}
    vf = horror_vf(f, 1080, 1920, 24, 0, False,
                   source_info={"width": 1280, "height": 720, "sample_aspect_ratio": "1:1", "rotation": 0})
    assert vf.index("crop=405:720:") < vf.index("scale=1080:1920:flags=lanczos")
    assert "vignette=PI/5" in vf
    assert "eq=contrast=1.08:saturation=0.88:brightness=-0.01" in vf
    assert "format=yuv420p" in vf


def test_renderer_tuning_values_are_bounded(monkeypatch):
    monkeypatch.setattr(config, "load", lambda: {"quality": {
        "render_h264_gop": 9999, "render_final_faststart": False,
        "render_ffmpeg_benchmark": True,
    }})
    assert pipeline._render_h264_gop(24) == 120
    assert pipeline._render_faststart_args() == []
    assert pipeline._render_benchmark_args() == ["-benchmark"]


def test_hardware_decoder_is_never_selected_without_runtime_verification():
    assert pipeline._render_decoder_name("h264", set()) is None
    assert pipeline._render_decoder_name("hevc", {"h264_mediacodec"}) is None
    assert pipeline._render_decoder_name("h264", {"h264_mediacodec"}) == "h264_mediacodec"


def test_render_fingerprint_changes_when_ffmpeg_build_changes(monkeypatch, tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"same-source")
    monkeypatch.setattr(config, "load", lambda: {"quality": {}})
    manifest = {"inputs": {"duration": 1, "width": 640, "height": 360,
                            "fps": 24, "audio_path": ""},
                "assets": {"video": [{"path": str(source), "duration": 1.0}]}}
    run_state = {"version": "ffmpeg fake-build-a"}
    def fake_run(*_args, **_kwargs):
        return subprocess.CompletedProcess([], 0, run_state["version"] + "\nCopyright\nbuildconf", "")
    monkeypatch.setattr(pipeline.subprocess, "run", fake_run)
    first = pipeline._render_input_fingerprint(manifest)
    run_state["version"] = "ffmpeg fake-build-b"
    second = pipeline._render_input_fingerprint(manifest)
    assert first != second


def test_hardware_decode_probe_failure_falls_back_to_software(monkeypatch, tmp_path):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"source")
    monkeypatch.setattr(config, "load", lambda: {"quality": {"render_hardware_decode": True}})
    monkeypatch.setattr(pipeline.subprocess, "run", lambda *_a, **_kw:
                        subprocess.CompletedProcess([], 1, "", "No Java virtual machine has been registered"))
    logs = []
    monkeypatch.setattr(pipeline, "_log", lambda _pid, msg: logs.append(msg))
    enabled = pipeline._render_hardware_decode_codecs(
        "decode-probe-test", [{"path": str(source)}], [{"codec_name": "h264"}])
    assert enabled == set()
    assert any("using software decode" in line for line in logs)


def test_hardware_decode_probe_requires_successful_ndk_mediacodec_start(monkeypatch, tmp_path):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"source")
    monkeypatch.setattr(config, "load", lambda: {"quality": {"hardware_video_decode": True}})
    seen = []
    def fake_run(command, **kwargs):
        seen.append(command)
        assert kwargs.get("timeout") == 12
        return subprocess.CompletedProcess(
            command, 0, "",
            "[h264_mediacodec] MediaCodec started successfully: codec = c2.mtk.avc.decoder"
        )
    monkeypatch.setattr(pipeline.subprocess, "run", fake_run)
    logs = []
    monkeypatch.setattr(pipeline, "_log", lambda _pid, msg: logs.append(msg))
    enabled = pipeline._render_hardware_decode_codecs(
        "decode-probe-success", [{"path": str(source)}], [{"codec_name": "h264"}])
    assert enabled == {"h264_mediacodec"}
    assert seen and seen[0][seen[0].index("-ndk_codec") + 1] == "1"
    assert seen[0][seen[0].index("-loglevel") + 1] == "info"
    assert any("NDK MediaCodec startup" in line for line in logs)


def test_hardware_decode_probe_does_not_trust_success_exit_without_codec_start(monkeypatch, tmp_path):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"source")
    monkeypatch.setattr(config, "load", lambda: {"quality": {"render_hardware_decode": True}})
    monkeypatch.setattr(pipeline.subprocess, "run", lambda *_a, **_kw:
                        subprocess.CompletedProcess([], 0, "", "No Java virtual machine has been registered"))
    logs = []
    monkeypatch.setattr(pipeline, "_log", lambda _pid, msg: logs.append(msg))
    enabled = pipeline._render_hardware_decode_codecs(
        "decode-probe-no-start", [{"path": str(source)}], [{"codec_name": "h264"}])
    assert enabled == set()
    assert any("using software decode" in line for line in logs)


def test_video_cache_profile_ignores_audio_only_changes(monkeypatch, tmp_path):
    video = tmp_path / "video.mp4"
    voice = tmp_path / "voice.mp3"
    music = tmp_path / "music.mp3"
    video.write_bytes(b"video-source")
    voice.write_bytes(b"voice-one")
    music.write_bytes(b"music-one")
    monkeypatch.setattr(config, "load", lambda: {"quality": {
        "render_h264_gop": 12, "render_filter_threads": 2,
    }})
    monkeypatch.setattr(pipeline.subprocess, "run", lambda *_a, **_kw:
                        subprocess.CompletedProcess([], 0, "ffmpeg same-build\nbanner\nconfig", ""))
    clips = [{"path": str(video), "duration": 4.0, "scene_id": "s1", "id": "v1"}]
    manifest = {"inputs": {"duration": 4.0, "width": 1920, "height": 1080,
                            "fps": 24, "audio_path": str(voice), "aspect": "16:9",
                            "style": "horror"}, "assets": {
        "video": clips, "music": {"path": str(music)}, "sfx": []}}
    args = dict(manifest=manifest, clips=clips, target_video_frames=96, fps=24,
                width=1920, height=1080, horror_on=True, stabilize_shots=False,
                fast_scene_cuts=True, clips_per_segment=6, encoder_name="h264_mediacodec",
                encoder_args=["-c:v", "h264_mediacodec", "-b:v", "14000k"],
                hardware_decode_codecs=set())
    video_profile_before = pipeline._render_video_cache_profile_fingerprint(**args)
    full_before = pipeline._render_input_fingerprint(manifest)
    voice.write_bytes(b"voice-two-with-a-different-size")
    music.write_bytes(b"music-two-with-different-size")
    video_profile_after = pipeline._render_video_cache_profile_fingerprint(**args)
    full_after = pipeline._render_input_fingerprint(manifest)
    assert video_profile_before == video_profile_after
    assert full_before != full_after


def test_segment_fingerprint_invalidates_only_segment_with_changed_source(tmp_path):
    clips = _test_source_files(tmp_path, 4)
    frame_counts = [24, 24, 24, 24]
    profile = "fixed-video-profile"
    first_before = pipeline._render_segment_cache_fingerprint(
        profile, 0, 0, 2, clips, frame_counts, None)
    second_before = pipeline._render_segment_cache_fingerprint(
        profile, 1, 2, 4, clips, frame_counts, None)
    Path(clips[3]["path"]).write_bytes(b"replacement source with changed size")
    first_after = pipeline._render_segment_cache_fingerprint(
        profile, 0, 0, 2, clips, frame_counts, None)
    second_after = pipeline._render_segment_cache_fingerprint(
        profile, 1, 2, 4, clips, frame_counts, None)
    assert first_before == first_after
    assert second_before != second_after


def test_segment_cache_sidecar_rejects_tampered_or_changed_file(tmp_path):
    cache_path = tmp_path / "seg-000.mp4"
    cache_path.write_bytes(b"validated encoded segment" * 100)
    pipeline._write_render_segment_cache_sidecar(
        cache_path, "segment-fingerprint", 0, 0, 6, 144, 24, 1920, 1080)
    assert pipeline._render_segment_cache_matches(cache_path, "segment-fingerprint")
    cache_path.write_bytes(cache_path.read_bytes() + b"changed")
    assert not pipeline._render_segment_cache_matches(cache_path, "segment-fingerprint")


def test_adaptive_worker_policy_reduces_concurrency_under_memory_pressure(monkeypatch):
    monkeypatch.setattr(pipeline, "_log", lambda *_a, **_kw: None)
    monkeypatch.setattr(config, "load", lambda: {"quality": {"render_adaptive_workers": True}})
    monkeypatch.setattr(pipeline, "_render_runtime_resource_snapshot", lambda: {
        "cpu_count": 8, "memory_available_bytes": 900 * 1024 * 1024,
        "relevant_thermal_c": 45.0,
    })
    assert pipeline._render_adaptive_worker_count("worker-test-low-mem", 2, 1920, 1080) == 1


def test_adaptive_worker_policy_reduces_concurrency_when_hot(monkeypatch):
    monkeypatch.setattr(pipeline, "_log", lambda *_a, **_kw: None)
    monkeypatch.setattr(config, "load", lambda: {"quality": {"render_adaptive_workers": True}})
    monkeypatch.setattr(pipeline, "_render_runtime_resource_snapshot", lambda: {
        "cpu_count": 8, "memory_available_bytes": 4 * 1024 * 1024 * 1024,
        "relevant_thermal_c": 81.0,
    })
    assert pipeline._render_adaptive_worker_count("worker-test-hot", 2, 1920, 1080) == 1


def test_adaptive_worker_policy_keeps_tested_parallelism_when_resources_are_safe(monkeypatch):
    monkeypatch.setattr(pipeline, "_log", lambda *_a, **_kw: None)
    monkeypatch.setattr(config, "load", lambda: {"quality": {"render_adaptive_workers": True}})
    monkeypatch.setattr(pipeline, "_render_runtime_resource_snapshot", lambda: {
        "cpu_count": 8, "memory_available_bytes": 4 * 1024 * 1024 * 1024,
        "relevant_thermal_c": 54.0,
    })
    assert pipeline._render_adaptive_worker_count("worker-test-safe", 2, 1920, 1080) == 2


def test_render_ffmpeg_run_adds_and_parses_machine_readable_progress(monkeypatch):
    seen = []
    logs = []
    monkeypatch.setattr(config, "load", lambda: {"quality": {"render_ffmpeg_progress": True}})
    monkeypatch.setattr(pipeline, "_log", lambda _pid, message: logs.append(message))
    def fake_run_with_progress(command, timeout=120, progress_callback=None):
        assert command[1:5] == ["-progress", "pipe:1", "-stats_period", "5"]
        progress_callback({"progress": "continue", "out_time": "00:00:05.000000",
                           "frame": "120", "speed": "2.0x"})
        progress_callback({"progress": "end", "out_time": "00:00:10.000000",
                           "frame": "240", "speed": "2.0x"})
        return subprocess.CompletedProcess(command, 0, "", "")
    monkeypatch.setattr(pipeline.media, "_run_with_progress", fake_run_with_progress)
    result = pipeline._render_ffmpeg_run("render-progress-test", ["ffmpeg", "-i", "in.mp4", "out.mp4"],
                                         60, "segment 1", 10.0)
    assert result.returncode == 0
    progress_logs = [line for line in logs if "FFmpeg progress" in line]
    assert len(progress_logs) == 2
    assert "50.0%" in progress_logs[0]
    assert "100.0%" in progress_logs[1]
    assert any("resource sample" in line for line in logs)


def test_render_progress_event_is_safe_without_persisted_manifest(monkeypatch):
    captured = []
    monkeypatch.setattr(pipeline, "_event", lambda pid, typ, data: captured.append((pid, typ, data)))
    pipeline._emit_render_stage_progress("render-event-test", 45.0, "halfway")
    assert captured == [("render-event-test", "stage_progress", {
        "stage": "render", "percent": 45.0, "message": "halfway",
    })]


def test_exact_clip_frame_filter_sets_timebase_before_frame_numbering():
    graph = pipeline._render_exact_clip_frames_filter(864, 24)
    assert "trim=end_frame=864,settb=expr=1/24,setpts=N" in graph
    assert graph.index("settb=expr=1/24") < graph.index("setpts=N")
    assert "setpts=N,settb=" not in graph


def test_large_timeline_refuses_unsafe_monolithic_render():
    with pytest.raises(RuntimeError, match="Refusing unsafe monolithic render"):
        pipeline._validate_large_render_mode(230, True, False, True)
    with pytest.raises(RuntimeError, match="segmented rendering is disabled"):
        pipeline._validate_large_render_mode(230, False, True, True)
    with pytest.raises(RuntimeError, match="counts do not match"):
        pipeline._validate_large_render_mode(230, True, True, False)
    pipeline._validate_large_render_mode(23, False, False, True)


def test_segment_failure_never_falls_back_to_monolithic():
    with pytest.raises(RuntimeError, match="monolithic large-input fallback was intentionally not started"):
        pipeline._require_segmented_success_for_large_render(230)
    pipeline._require_segmented_success_for_large_render(23)


def test_segment_frame_validator_uses_metadata_then_decode_count(monkeypatch, tmp_path):
    target = tmp_path / "six-seconds.mp4"
    target.write_bytes(b"test")
    calls = []
    monkeypatch.setattr(pipeline.media, "probe", lambda _p: {"video_frame_count": 144})
    assert pipeline._render_video_frame_count(target) == 144
    monkeypatch.setattr(pipeline.media, "probe", lambda _p: {"video_frame_count": None})
    class Cp:
        returncode = 0
        stdout = "144\n"
        stderr = ""
    monkeypatch.setattr(pipeline.subprocess, "run", lambda *a, **k: (calls.append((a, k)) or Cp()))
    assert pipeline._render_video_frame_count(target) == 144
    assert calls and "-count_frames" in calls[0][0][0]


def test_render_resource_guard_pauses_before_low_memory_or_high_thermal_work(monkeypatch):
    mib = 1024 * 1024
    logs = []
    monkeypatch.setattr(pipeline, "_log", lambda _pid, message: logs.append(message))
    monkeypatch.setattr(pipeline.config, "load", lambda: {"quality": {
        "render_min_available_memory_mib_1080p": 1200,
        "render_min_available_memory_mib_other": 800,
    }})
    snapshot = {
        "effective_memory_available_bytes": 1199 * mib,
        "process_rss_bytes": 40 * mib,
        "ffmpeg_rss_bytes": 0,
        "ffmpeg_process_count": 0,
        "memory_limit_bytes": None,
        "relevant_thermal_c": None,
    }
    monkeypatch.setattr(pipeline, "_render_runtime_resource_snapshot", lambda: dict(snapshot))
    with pytest.raises(RuntimeError, match="below the 1200MiB reserve"):
        pipeline._render_resource_guard("unit", 1920, 1080, "next segment")
    snapshot["effective_memory_available_bytes"] = 3000 * mib
    snapshot["relevant_thermal_c"] = 82.5
    with pytest.raises(RuntimeError, match="82.5°C"):
        pipeline._render_resource_guard("unit", 1920, 1080, "next segment")
    assert len(logs) == 2


def test_large_render_fail_closed_guard_precedes_monolithic_encoder_loop():
    import inspect
    source = inspect.getsource(pipeline._build_render)
    guard = source.index("_require_segmented_success_for_large_render(len(clips))")
    monolithic = source.index("for encoder_name, encoder_args in encoder_candidates:")
    assert guard < monolithic
