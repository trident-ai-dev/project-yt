from __future__ import annotations

import json
import subprocess
from pathlib import Path

from ytv2 import pipeline


def test_final_loudness_analysis_maps_audio_only_and_preserves_video(monkeypatch, tmp_path):
    output = tmp_path / "render.mp4"
    output.write_bytes(b"original-render")
    calls: list[list[str]] = []

    measured = {
        "input_i": "-17.28",
        "input_tp": "-2.0",
        "input_lra": "5.0",
        "input_thresh": "-27.0",
        "target_offset": "0.15",
    }

    def fake_run(args: list[str], timeout: int = 120):
        calls.append(list(args))
        if "-f" in args and args[args.index("-f") + 1] == "null":
            assert args[args.index("-map") + 1] == "0:a:0"
            assert "-vn" in args
            assert "-af" in args and "loudnorm=I=-16:TP=-1.5:LRA=8:print_format=json" in args
            source_path = Path(args[args.index("-i") + 1])
            output_measured = dict(measured)
            if source_path.name.endswith(".loudnorm.mp4"):
                output_measured.update({"input_i": "-16.1", "input_tp": "-2.2"})
            return subprocess.CompletedProcess(args, 0, "", json.dumps(output_measured, indent=2))
        temp = Path(args[-1])
        assert "-c:v" in args and args[args.index("-c:v") + 1] == "copy"
        assert "-c:a" in args and args[args.index("-c:a") + 1] == "aac"
        audio_filter = args[args.index("-af") + 1]
        assert "alimiter=limit=0.55" in audio_filter
        assert "linear=true" in audio_filter
        temp.write_bytes(b"finalized-video-with-normalized-audio" + bytes(2048))
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(pipeline.media, "_run", fake_run)
    result = pipeline._finalize_loudness(output, duration_s=877.584)

    assert len(calls) == 3  # measure, corrected encode, verify delivered AAC
    assert result["measured_input_lufs"] == -17.28
    assert result["target_lufs"] == -16.0
    assert result["final_output_lufs"] == -16.1
    assert result["final_output_verified"] is True
    assert output.read_bytes().startswith(b"finalized-video-with-normalized-audio")
    assert output.stat().st_size > 1024


def test_prevalidated_audio_marker_skips_redundant_reencode(monkeypatch, tmp_path):
    output = tmp_path / "verified.mp4"
    output.write_bytes(b"mp4-with-already-normalized-audio")
    source = {
        "input_i": -17.2, "input_tp": -4.0, "input_lra": 3.0,
        "input_thresh": -27.0, "target_offset": 0.2,
    }
    delivered = {"input_i": -16.1, "input_tp": -2.1, "input_lra": 2.8,
                 "input_thresh": -26.0, "target_offset": 0.0}
    assert pipeline._write_audio_finalization_marker(output, 877.584, source, delivered)

    def must_not_run(*_args, **_kwargs):
        raise AssertionError("prevalidated output should not be measured or re-encoded again")

    monkeypatch.setattr(pipeline, "_measure_program_loudness", must_not_run)
    result = pipeline._finalize_loudness(output, duration_s=877.584)
    assert result["final_output_verified"] is True
    assert result["finalization_method"] == "measured-normalization-during-final-mux-v1"
    assert not pipeline._audio_finalization_marker(output).exists()


def test_loudness_marker_is_invalidated_when_output_changes(tmp_path):
    output = tmp_path / "changed.mp4"
    output.write_bytes(b"first-version")
    source = {
        "input_i": -17.2, "input_tp": -4.0, "input_lra": 3.0,
        "input_thresh": -27.0, "target_offset": 0.2,
    }
    delivered = {"input_i": -16.1, "input_tp": -2.1, "input_lra": 2.8,
                 "input_thresh": -26.0, "target_offset": 0.0}
    assert pipeline._write_audio_finalization_marker(output, 60.0, source, delivered)
    output.write_bytes(b"different-output")
    assert pipeline._consume_audio_finalization_marker(output, 60.0) is None
    assert not pipeline._audio_finalization_marker(output).exists()


def test_output_loudness_gate_rejects_over_limit_true_peak_and_wrong_integrated_level():
    assert pipeline._loudness_output_passes({"input_i": -16.2, "input_tp": -1.6})
    assert not pipeline._loudness_output_passes({"input_i": -16.2, "input_tp": -1.4})
    assert pipeline._loudness_output_passes({"input_i": -17.0, "input_tp": -2.0})
    assert not pipeline._loudness_output_passes({"input_i": -18.0, "input_tp": -2.0})


def test_measured_loudness_filter_reserves_aac_inter_sample_peak_headroom():
    filt = pipeline._measured_loudness_filter({
        "input_i": -16.34, "input_tp": -0.98, "input_lra": 6.2,
        "input_thresh": -26.61, "target_offset": 0.66,
    })
    assert "I=-16:TP=-1.5" in filt
    assert "alimiter=limit=0.55" in filt
    assert "level=false" in filt
    assert "latency=true" in filt


def test_finalize_only_resume_reuses_a_saved_render_without_rebuilding_video(monkeypatch, tmp_path):
    output = tmp_path / "saved-render.mp4"
    output.write_bytes(b"saved validated render" * 128)
    stages = {
        name: {"status": "done", "detail": str(output) if name == "render" else "done"}
        for name in ("transcribe", "master_plan", "validate", "search", "download", "timeline", "render")
    }
    stages["finalize_audio"] = {"status": "failed", "detail": "peak failed"}
    stages["export"] = {"status": "pending"}
    manifest = {
        "id": "project", "inputs": {"duration": 12.0},
        "stages": stages, "render_fingerprint": "same-inputs",
    }
    saved = {"value": None}
    final = {"measured_input_lufs": -16.2, "measured_input_true_peak_db": -1.8,
             "target_lufs": -16.0, "target_true_peak_db": -1.5,
             "final_output_lufs": -16.5, "final_output_true_peak_db": -2.4,
             "final_output_verified": True, "finalization_method": "measured-test"}
    monkeypatch.setattr(pipeline, "_render_input_fingerprint", lambda _m: "same-inputs")
    monkeypatch.setattr(pipeline.media, "probe", lambda _p: {
        "video": True, "audio": True, "duration": 12.0,
    })
    monkeypatch.setattr(pipeline, "_finalize_loudness", lambda path, duration: final)
    monkeypatch.setattr(pipeline, "_load", lambda _pid: manifest)
    monkeypatch.setattr(pipeline, "_save", lambda _pid, value: saved.update(value=value.copy()))
    monkeypatch.setattr(pipeline, "_status", lambda *_a, **_k: None)
    monkeypatch.setattr(pipeline, "_log", lambda *_a, **_k: None)
    monkeypatch.setattr(pipeline, "_check_cancel", lambda *_a, **_k: None)
    monkeypatch.setattr(pipeline, "_stage", lambda _pid, name, status, detail="", error=None: stages[name].update({"status": status, "detail": detail}))
    exported = {"called": False}
    def fake_export(_pid, _manifest):
        exported["called"] = True
        return True
    monkeypatch.setattr(pipeline, "_export_saved_render_if_ready", fake_export)
    monkeypatch.setattr(pipeline, "_build_render", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("video render must not run again")))

    assert pipeline._resume_finalize_audio_only("project", manifest) is True
    assert saved["value"]["audio_finalization"] == final
    assert stages["finalize_audio"]["status"] == "done"
    assert exported["called"] is True
