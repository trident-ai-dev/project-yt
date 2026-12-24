""""Regression tests for horror music compatibility and cue crossfades."""
import subprocess
from pathlib import Path
from ytv2 import audio_director, media, pipeline, retrieval


def candidate(cid, title, description="", tags=(), score=0):
    return {"id": cid, "candidate_id": cid, "source": "youtube",
            "url": f"https://www.youtube.com/watch?v={cid}",
            "page_url": f"https://www.youtube.com/watch?v={cid}",
            "type": "audio", "category": "music", "title": title,
            "description": description, "tags": list(tags),
            "duration": 240.0, "retrieval_score": score}


def test_music_job_interval_uses_duration_when_selection_checkpoint_omits_bounds():
    start, end = pipeline._music_job_interval({
        "kind": "music", "index": 13, "duration": 52.249,
        "query": "dark ambient horror drone instrumental no vocals",
    })
    assert start == 0.0
    assert end == 52.249
    assert end - start == 52.249


def test_music_job_interval_prefers_explicit_bounds_and_crossfade_is_added_separately():
    start, end = pipeline._music_job_interval({
        "kind": "music", "index": 4, "start": 18.0, "end": 42.0,
        "duration": 24.0,
    })
    assert (start, end) == (18.0, 42.0)


def test_music_job_interval_rejects_missing_duration_instead_of_fabricating_half_second():
    try:
        pipeline._music_job_interval({"kind": "music", "index": 9})
    except RuntimeError as exc:
        assert "positive duration" in str(exc)
    else:
        raise AssertionError("a music job without timing must not silently become a 0.5s bed")


def test_materialized_music_slot_binds_no_vocals_result_to_exact_output_bytes(tmp_path):
    from app.transcription.engine import AUDIO_VOCAL_CLASSIFIER_VERSION

    audio = tmp_path / "music-slot.m4a"
    audio.write_bytes(b"materialized screened music bytes")
    screen = {
        "schema": 5,
        "classifier_version": AUDIO_VOCAL_CLASSIFIER_VERSION,
        "status": "no_vocals",
        "human_voice": "NO",
        "singing_or_humming": "NO",
        "check_count": 2,
        "view_statuses": ["no_vocals", "no_vocals"],
        "sampled_audio_s": 33.0,
    }
    fingerprint = pipeline._music_vocal_screen_fingerprint(audio, screen, 2)
    assert fingerprint
    assert pipeline._music_vocal_screen_fingerprint_matches(audio, screen, fingerprint, 2)

    # Any byte replacement invalidates the saved classifier attestation.
    audio.write_bytes(b"replacement music bytes")
    assert not pipeline._music_vocal_screen_fingerprint_matches(audio, screen, fingerprint, 2)


def test_music_vocal_fingerprint_refuses_uncertain_or_single_view_results(tmp_path):
    from app.transcription.engine import AUDIO_VOCAL_CLASSIFIER_VERSION

    audio = tmp_path / "music-slot.m4a"
    audio.write_bytes(b"music bytes")
    uncertain = {
        "schema": 5, "classifier_version": AUDIO_VOCAL_CLASSIFIER_VERSION,
        "status": "uncertain", "human_voice": "UNKNOWN",
        "singing_or_humming": "UNKNOWN", "check_count": 2,
        "view_statuses": ["no_vocals", "uncertain"],
    }
    one_view = {
        **uncertain, "status": "no_vocals", "human_voice": "NO",
        "singing_or_humming": "NO", "check_count": 1,
        "view_statuses": ["no_vocals"],
    }
    assert pipeline._music_vocal_screen_fingerprint(audio, uncertain, 2) is None
    assert pipeline._music_vocal_screen_fingerprint(audio, one_view, 2) is None


def test_melodic_metal_is_rejected_for_ambient_horror_query():
    c = candidate("metal", "Dark Ambient/Melodic Metal Instrumental Horror Music",
                  "Horror atmospheric instrumental music", ["horror", "ambient"], 999)
    fit = retrieval._music_candidate_compatibility(c, "final horror resolution fade out", "horror")
    assert not fit["eligible"]
    assert "genre_mismatch:metal" in fit["reasons"]


def test_industrial_ambient_is_not_mistaken_for_metal_genre():
    c = candidate("industrial", "Rusted Silence | Dark Industrial Ambient Music Instrumental No Vocals",
                  "Dark industrial horror soundscape, instrumental score without singing or lyrics",
                  ["ambient", "industrial", "instrumental", "no vocals"])
    assert retrieval._music_candidate_compatibility(c, "industrial horror soundscape metallic", "horror")["eligible"]


def test_real_audio_pulse_rejects_ambient_cue():
    c = candidate("ambient", "Foreboding Depths Horror Ominous Low Background Ambient Music",
                  "Dark drone horror underscore", ["ambient", "drone", "horror"])
    fit = retrieval._music_candidate_compatibility(c, "final horror resolution fade out", "horror",
                                                   acoustic={"rhythmic_pulse": True, "onset_count": 18})
    assert not fit["eligible"]
    assert "measured_regular_pulse_conflicts_with_ambient_cue" in fit["reasons"]


def test_choose_audio_does_not_let_retrieval_score_override_genre(monkeypatch):
    monkeypatch.setattr(media.god_healer, "replacement_allowed", lambda c, used: True)
    bad = candidate("metal", "Dark Ambient Melodic Metal Instrumental Horror Music",
                    "Melodic metal soundtrack", ["ambient", "horror", "instrumental"], 999)
    good = candidate("good", "Foreboding Depths Horror Ominous Low Background Ambient Music",
                     "Dark drone horror underscore", ["ambient", "drone", "horror", "instrumental"], 10)
    chosen = media.choose_audio([bad, good], 60, set(), music=True, style="horror",
                                allow_reuse=True, requested_query="final horror resolution fade out")
    assert chosen and chosen["id"] == "good"


def test_music_search_variants_include_no_percussion_horror_query():
    variants = retrieval._query_variants("final horror resolution fade out", "music", "horror")
    assert len(variants) <= retrieval.VARIANT_LIMIT
    assert any("no drums" in q and "no metal" in q for q in variants), variants


def test_horror_specs_request_real_headroom_only_for_contiguous_cues():
    manifest = {"inputs": {"duration": 150, "style": "horror"}, "horror_plan": {"scenes": []},
                "blueprint": {"music": [
                    {"start": 0, "end": 60, "query": "dark ambient horror drone", "gain_db": -20},
                    {"start": 60, "end": 120, "query": "final horror resolution fade out", "gain_db": -22},
                    {"start": 125, "end": 150, "query": "horror piano melody ending", "gain_db": -20}]}}
    specs = [x for x in pipeline._horror_specs(manifest) if x["kind"] == "music"]
    assert specs[0]["crossfade_in"] == 0
    assert specs[1]["crossfade_in"] == audio_director.MUSIC_CROSSFADE_SECONDS
    assert specs[1]["duration"] == 60 + audio_director.MUSIC_CROSSFADE_SECONDS
    assert specs[2]["crossfade_in"] == 0


def test_composer_crossfades_without_changing_total_duration(tmp_path, monkeypatch):
    a, b = tmp_path / "a.m4a", tmp_path / "b.m4a"
    a.write_bytes(b"source-a")
    b.write_bytes(b"source-b")
    captured = {}
    def fake_run(cmd, **kwargs):
        captured["filter"] = cmd[cmd.index("-filter_complex") + 1]
        Path(cmd[-1]).write_bytes(b"encoded")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(pipeline.subprocess, "run", fake_run)
    monkeypatch.setattr(pipeline.media, "probe", lambda path: {"audio": True, "audio_duration": 120, "duration": 120})
    result = pipeline._compose_blueprint_music([
        {"index": 0, "path": str(a), "start": 0, "end": 60, "duration": 60, "crossfade_in": 0, "gain_db": -23},
        {"index": 1, "path": str(b), "start": 60, "end": 120, "duration": 61.25, "crossfade_in": 1.25, "gain_db": -23},
    ], 120, tmp_path)
    graph = captured["filter"]
    assert "afade=t=out:st=58.750:d=1.250" in graph
    assert "afade=t=in:st=0:d=1.250" in graph
    assert "adelay=58750:all=1" in graph
    assert "atrim=duration=120.000" in graph
    assert result["duration"] == 120
    assert Path(result["path"]).read_bytes() == b"encoded"


def test_music_analyzer_detects_a_regular_pulse_in_the_real_audio_sample(tmp_path):
    import math
    import shutil
    import struct
    import wave
    import pytest

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Project YT audio analyzer requires ffmpeg and ffprobe")

    path = tmp_path / "pulsed.wav"
    sample_rate = 24000
    duration = 8.0
    frames = bytearray()
    for i in range(int(sample_rate * duration)):
        t = i / sample_rate
        # This is an analysis fixture, not an audio fallback/source for Project YT.
        value = 0.55 * math.sin(2 * math.pi * 880 * t) if (t % 0.5) < 0.07 else 0.0
        frames.extend(struct.pack("<h", int(max(-1, min(1, value)) * 32767)))
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(frames)

    result = audio_director.analyze_music_candidate_file(
        path, tmp_path / "cache", sample_seconds=4.0
    )
    assert result["analysis_mode"] == "real-file-bounded-spectral-sample"
    assert result["onset_count"] >= 7
    assert 0.40 <= result["onset_median_interval_s"] <= 0.60
    assert result["rhythmic_pulse"] is True



def test_music_analyzer_rejects_empty_candidate(tmp_path):
    path = tmp_path / "empty.m4a"
    path.write_bytes(b"")
    try:
        audio_director.analyze_music_candidate_file(path, tmp_path / "cache")
    except RuntimeError as exc:
        assert "real non-empty audio file" in str(exc)
    else:
        raise AssertionError("empty audio must be rejected")
