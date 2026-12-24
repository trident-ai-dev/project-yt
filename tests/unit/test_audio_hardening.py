"""Focused regressions for vocal-free music selection and audible SFX."""
from __future__ import annotations
import math
import re
from pathlib import Path

from app.transcription import engine
from ytv2 import audio_director, audio_policy, media, retrieval


def test_music_picker_requires_positive_instrumental_metadata():
    ambiguous = {
        "title": "FORGOTTEN - Dark Ambient Music | Atmospheric Drone",
        "description": "An atmospheric soundscape with deep layers and distant tones.",
    }
    ok = {
        "title": "Dark Ambient Horror Instrumentals — No Vocals",
        "description": "Instrumental horror score; no singing, vocals, or lyrics.",
    }
    assert not retrieval._music_candidate_compatibility(ambiguous, "dark ambient horror drone", "horror")["eligible"]
    assert retrieval._music_candidate_compatibility(ok, "dark ambient horror drone", "horror")["eligible"]


def test_music_picker_rejects_explicit_singers_even_if_label_says_instrumental():
    candidate = {
        "title": "Dark Horror Instrumental Music",
        "description": "Female singer humming the melody over a dark ambient instrumental.",
        "tags": ["no lyrics"],
    }
    result = retrieval._music_candidate_compatibility(candidate, "dark ambient horror drone", "horror")
    assert not result["eligible"]
    assert any("vocal" in reason or "singing" in reason for reason in result["reasons"])


def test_music_vocal_screen_fails_closed_on_wordless_vocal_uncertainty(monkeypatch, tmp_path):
    source = tmp_path / "track.m4a"
    source.write_bytes(b"test audio bytes")
    cache = tmp_path / "cache"
    monkeypatch.setattr(engine.ffmpeg, "audio_duration", lambda _path: 70.0)

    def fake_ffmpeg(args, timeout=None):
        Path(args[-1]).write_bytes(b"\0" * 200)
        return None

    monkeypatch.setattr(engine.ffmpeg, "run_ffmpeg", fake_ffmpeg)
    monkeypatch.setattr(engine, "_audio_flamingo_vocal_decision", lambda _path: {
        "status": "uncertain", "human_voice": "NO", "singing_or_humming": "UNCERTAIN",
        "reason": "audio_flamingo_classifier",
    })
    result = engine.screen_music_for_vocals(str(source), cache, "test-vocal-track")
    assert result["status"] == "uncertain"
    assert result["singing_or_humming"] == "UNCERTAIN"


def test_music_vocal_screen_is_cached(monkeypatch, tmp_path):
    source = tmp_path / "track.m4a"
    source.write_bytes(b"test audio bytes")
    cache = tmp_path / "cache"
    monkeypatch.setattr(engine.ffmpeg, "audio_duration", lambda _path: 3.0)
    calls = {"classifier": 0}

    def fake_ffmpeg(args, timeout=None):
        Path(args[-1]).write_bytes(b"\0" * 200)
        return None

    def fake_classifier(_path):
        calls["classifier"] += 1
        return {"status": "no_vocals", "human_voice": "NO",
                "singing_or_humming": "NO", "reason": "audio_flamingo_classifier"}

    monkeypatch.setattr(engine.ffmpeg, "run_ffmpeg", fake_ffmpeg)
    monkeypatch.setattr(engine, "_audio_flamingo_vocal_decision", fake_classifier)
    first = engine.screen_music_for_vocals(str(source), cache, "test-no-vocals")
    second = engine.screen_music_for_vocals(str(source), cache, "test-no-vocals")
    assert first["status"] == "no_vocals"
    assert second == first
    assert calls["classifier"] == 1


def test_audio_flamingo_classifier_rejects_singing(monkeypatch, tmp_path):
    sample = tmp_path / "sample.wav"
    sample.write_bytes(b"audio sample")
    class Response:
        def __init__(self, status_code, payload=None, lines=None):
            self.status_code = status_code
            self._payload = payload
            self._lines = lines or []
        def json(self):
            return self._payload
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def iter_lines(self, decode_unicode=True):
            yield from self._lines
    posts = [
        Response(200, ["/tmp/gradio/sample.wav"]),
        Response(200, {"event_id": "test-event"}),
    ]
    monkeypatch.setattr(engine.requests, "post", lambda *a, **k: posts.pop(0))
    monkeypatch.setattr(engine.requests, "get", lambda *a, **k: Response(200, lines=[
        'data: ["HUMAN_VOICE: YES (female voice present)\\nSINGING_OR_HUMMING: YES\\nEVIDENCE: sung vowel tones over a drone"]'
    ]))
    result = engine._audio_flamingo_vocal_decision(sample)
    assert result["status"] == "vocal_detected"
    assert result["human_voice"] == "YES"
    assert result["singing_or_humming"] == "YES"


def test_audio_flamingo_classifier_requires_explicit_no_for_both_fields(monkeypatch, tmp_path):
    sample = tmp_path / "sample.wav"
    sample.write_bytes(b"audio sample")
    class Response:
        def __init__(self, status_code, payload=None, lines=None):
            self.status_code = status_code
            self._payload = payload
            self._lines = lines or []
        def json(self):
            return self._payload
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def iter_lines(self, decode_unicode=True):
            yield from self._lines
    posts = [Response(200, ["/tmp/gradio/sample.wav"]), Response(200, {"event_id": "test-event"})]
    monkeypatch.setattr(engine.requests, "post", lambda *a, **k: posts.pop(0))
    monkeypatch.setattr(engine.requests, "get", lambda *a, **k: Response(200, lines=[
        'data: ["HUMAN_VOICE: NO\\nSINGING_OR_HUMMING: UNCERTAIN (faint vowel tone possible)"]'
    ]))
    result = engine._audio_flamingo_vocal_decision(sample)
    assert result["status"] == "uncertain"


def test_audio_policy_does_not_add_sfx_when_the_llm_plan_is_empty():
    scenes = [
        {"id": "s1", "start": 0, "end": 12, "sfx": []},
        {"id": "s2", "start": 12, "end": 24, "sfx": []},
        {"id": "s3", "start": 24, "end": 36, "sfx": []},
        {"id": "s4", "start": 36, "end": 48, "sfx": []},
        {"id": "s5", "start": 48, "end": 60, "sfx": []},
    ]
    transcript = {"segments": [
        {"start": 2, "end": 5, "text": "The woods were quiet."},
        {"start": 10, "end": 12, "text": "I tapped the trunk three times."},
        {"start": 14, "end": 16, "text": "The trunk answered with three taps."},
        {"start": 26, "end": 29, "text": "Three knocks came from the front door."},
        {"start": 38, "end": 41, "text": "Something knocked from inside the wall."},
        {"start": 44, "end": 47, "text": "The tree bark began cracking outward."},
        {"start": 50, "end": 53, "text": "Every tree along the driveway began knocking."},
    ]}
    plan = {"scenes": scenes, "music": [{"start": 0, "end": 60,
            "query": "dark ambient horror instrumental music no vocals", "gain_db": -23}]}
    fixed = audio_policy.apply_blueprint_audio_policy(plan, 60, "horror", transcript)
    report = fixed["audio_policy"]
    assert report["version"] == 8
    assert report["sfx_input_count"] == 0
    assert report["sfx_output_count"] == 0
    assert report["min_sfx_required"] == 0
    assert report["max_sfx_total"] is None
    assert report["max_sfx_per_scene"] is None
    assert all(not scene["sfx"] for scene in fixed["scenes"])
    inferred_queries = [c["query"] for c in audio_policy._transcript_driven_sfx_candidates(
        audio_policy._transcript_segments(transcript)
    )]
    assert any("front door" in q for q in inferred_queries)
    assert any("wall" in q for q in inferred_queries)
    assert audio_policy.validate_audio_plan(fixed, 60, "horror")[0]


def test_long_horror_audio_preserves_43_planned_cues_without_total_or_scene_cap():
    duration = 1140.522
    scene_count = 22
    scene_span = duration / scene_count
    scenes = []
    remaining = 43
    for i in range(scene_count):
        start = i * scene_span
        end = (i + 1) * scene_span if i < scene_count - 1 else duration
        count = min(3, remaining)
        events = [
            {"query": f"distinct physical event sound {j + 1} scene {i + 1}",
             "offset": 5.0 + j * 14.0, "duration": 0.8, "gain_db": -12.0}
            for j in range(count)
        ]
        scenes.append({"id": f"s{i+1}", "start": start, "end": end, "sfx": events})
        remaining -= count
    assert remaining == 0
    plan = {"scenes": scenes, "music": [{"start": 0, "end": duration,
            "query": "dark ambient horror instrumental music no vocals", "gain_db": -23}]}
    fixed = audio_policy.apply_blueprint_audio_policy(plan, duration, "horror")
    report = fixed["audio_policy"]
    assert report["version"] == 8
    assert report["sfx_input_count"] == 43
    assert report["sfx_output_count"] == 43
    assert report["max_sfx_total"] is None
    assert report["max_sfx_per_scene"] is None
    assert report["min_sfx_required"] == 0
    assert audio_policy.validate_audio_plan(fixed, duration, "horror") == (True, [])


def test_one_llm_planned_sfx_is_not_raised_to_a_duration_minimum():
    duration = 60
    transcript = {"segments": [
        {"start": 10, "end": 12, "text": "I tapped the trunk three times."},
        {"start": 25, "end": 27, "text": "The front door opened."},
        {"start": 40, "end": 42, "text": "A branch snapped behind me."},
    ]}
    plan = {
        "scenes": [{
            "id": "s1", "start": 0, "end": duration,
            "sfx": [{
                "offset": 10.0, "duration": 0.8,
                "query": "tree trunk hollow knock",
                "anchor_text": "I tapped the trunk three times.",
                "gain_db": -18.0,
            }],
        }],
        "music": [{"start": 0, "end": duration,
                   "query": "dark ambient horror instrumental no vocals", "gain_db": -23}],
    }
    fixed = audio_policy.apply_blueprint_audio_policy(plan, duration, "horror", transcript)
    assert fixed["audio_policy"]["sfx_input_count"] == 1
    assert fixed["audio_policy"]["sfx_output_count"] == 1
    assert sum(len(scene["sfx"]) for scene in fixed["scenes"]) == 1
    assert audio_policy.validate_audio_plan(fixed, duration, "horror") == (True, [])


def test_sfx_count_is_not_limited_by_per_scene_or_total_duration():
    duration = 60
    queries = [
        "metal chain dragging gravel", "footsteps on gravel path",
        "tree branches cracking loudly", "glass shattering on floor",
        "car engine starting outside", "door latch clicking shut",
        "heavy rain hitting window", "wooden floorboard creaking",
        "window glass tapping lightly", "phone vibrating on table",
        "clock ticking in quiet room", "wind gust through trees",
        "radio static burst noise", "metal gate scraping open",
        "distant thunder rumbling loudly",
    ]
    scene = {
        "id": "s1", "start": 0, "end": duration,
        "sfx": [
            {"offset": 1.0 + i * 3.0, "duration": 0.3,
             "query": query, "gain_db": -15.0}
            for i, query in enumerate(queries)
        ],
    }
    plan = {
        "scenes": [scene],
        "music": [{"start": 0, "end": duration,
                   "query": "dark ambient horror instrumental no vocals", "gain_db": -23}],
    }
    fixed = audio_policy.apply_blueprint_audio_policy(plan, duration, "horror")
    assert fixed["audio_policy"]["sfx_input_count"] == 15
    assert fixed["audio_policy"]["sfx_output_count"] == 15
    assert len(fixed["scenes"][0]["sfx"]) == 15
    assert audio_policy.validate_audio_plan(fixed, duration, "horror") == (True, [])


def test_never_knock_back_rule_does_not_create_fake_sfx_query():
    segments = [{"start": 1.0, "end": 4.0, "text": "Never knock back when dad disappeared."}]
    assert audio_policy._transcript_driven_sfx_candidates(segments) == []


def test_short_threat_sfx_uses_measured_source_peak_and_safe_limiter():
    event = {"duration": 0.9, "physics_gain_db": -18.0, "gain_db": -18.0,
             "source_peak_db": -24.5, "role": "threat_cue",
             "pan": 0.0, "high_cut_hz": 12000}
    graph = audio_director.sfx_filter(event)
    match = re.search(r"volume=([0-9.]+)", graph)
    assert match
    # -24.5 dBFS source is raised toward an -8 dBFS transient target.
    assert math.isclose(float(match.group(1)), 10 ** (20.5 / 20), rel_tol=1e-4)
    assert "alimiter=limit=0.95" in graph
    assert "loudnorm=" not in graph
    assert "sidechaincompress" not in graph


def test_audio_policy_preserves_valid_scene_offset_when_asr_anchor_differs():
    duration = 30.0
    transcript = {"segments": [{"start": 8.0, "end": 11.0,
                                 "text": "A door rattled once in the hallway."}]}
    plan = {"scenes": [{"id": "s1", "start": 0.0, "end": duration, "sfx": [{
        "query": "wooden door knock", "anchor_text": "The front door knocked three times",
        "offset": 9.0, "duration": 0.8, "gain_db": -18.0,
    }]}], "music": [{"start": 0, "end": duration,
                       "query": "dark ambient horror instrumental no vocals", "gain_db": -23}]}
    fixed = audio_policy.apply_blueprint_audio_policy(plan, duration, "horror", transcript)
    report = fixed["audio_policy"]
    assert report["sfx_input_count"] == 1
    assert report["sfx_output_count"] == 1
    assert report["sfx_dropped"]["anchor_phrase_not_found_offset_preserved"] == 1
    kept = fixed["scenes"][0]["sfx"]
    assert len(kept) == 1 and kept[0]["offset"] == 9.0
    assert audio_policy.validate_audio_plan(fixed, duration, "horror")[0]


def test_sfx_download_can_skip_a_silent_source_head(monkeypatch):
    from ytv2 import media
    class ProbeResult:
        returncode = 0
        stderr = "[silencedetect] silence_start: 0.000\n[silencedetect] silence_end: 1.230 | silence_duration: 1.230\n"
    monkeypatch.setattr(media, "probe", lambda _path: {"duration": 7.0, "audio_duration": 7.0})
    monkeypatch.setattr(media, "_run", lambda *_args, **_kwargs: ProbeResult())
    assert media._first_audible_sfx_offset("real-source.wav", 0.85) == 1.19


def test_long_music_requires_two_clean_views(monkeypatch, tmp_path):
    source = tmp_path / "track.m4a"
    source.write_bytes(b"test audio bytes")
    cache = tmp_path / "cache"
    monkeypatch.setattr(engine.ffmpeg, "audio_duration", lambda _path: 70.0)

    def fake_ffmpeg(args, timeout=None):
        Path(args[-1]).write_bytes(b"\0" * 200)
        return None

    decisions = [
        {"status": "no_vocals", "human_voice": "NO", "singing_or_humming": "NO"},
        {"status": "uncertain", "human_voice": "NO", "singing_or_humming": "UNCERTAIN"},
    ]
    monkeypatch.setattr(engine.ffmpeg, "run_ffmpeg", fake_ffmpeg)
    monkeypatch.setattr(engine, "_audio_flamingo_vocal_decision", lambda _path: decisions.pop(0))
    result = engine.screen_music_for_vocals(str(source), cache, "long-song")
    assert result["status"] == "uncertain"
    assert result["check_count"] == 2
    assert result["view_statuses"] == ["no_vocals", "uncertain"]


def test_horror_short_film_is_rejected_as_isolated_sfx_source():
    candidate = {
        "id": "9796789d589b5a98fba2",
        "source": "ytsearch",
        "title": "3 Knocks Came From Inside My Apartment… | Horror Short Film",
        "description": "A horror short film where three knocks come from inside a home.",
        "duration": 94.0,
        "url": "https://www.youtube.com/watch?v=QqBHnQ0h34c",
    }
    assert media.sfx_source_is_eligible(candidate) is False
    assert media.sfx_candidate_matches_query("multiple wood knocks sequence", candidate) is False


def test_user_rejected_vocal_music_sources_cannot_be_reselected():
    for cid, url in [
        ("8d67696de135c75e1685", "https://www.youtube.com/watch?v=U8rV_G_3JUM"),
        ("db1a58d7d160b760985c", "https://www.youtube.com/watch?v=z9Qc46JjSCg"),
    ]:
        candidate = {
            "id": cid, "candidate_id": cid, "url": url,
            "title": "Dark Ambient Horror Instrumental Music No Vocals",
            "description": "Instrumental score without singing or lyrics.",
            "tags": ["horror", "dark", "ambient", "instrumental", "no vocals"],
        }
        result = retrieval._music_candidate_compatibility(candidate, "dark ambient horror drone", "horror")
        assert not result["eligible"]
        assert "previously_rejected_vocal_music_source" in result["reasons"]


def test_doorbell_query_rejects_rotary_phone_bell_recording():
    candidate = {
        "title": "Old Rotary Phone Ringing - Western Electric Bell 500 phone",
        "description": "", "tags": [], "keywords": ["old rotary phone bell ringing"],
    }
    reason = audio_policy.sfx_candidate_mismatch("doorbell chime single ring", candidate)
    assert reason == "doorbell_requested_but_source_is_telephone_ringing"


def test_real_doorbell_recording_is_compatible_with_doorbell_query():
    candidate = {
        "title": "doorbell.wav", "description": "", "tags": [],
        "keywords": ["single ding dong doorbell"],
    }
    assert audio_policy.sfx_candidate_mismatch("doorbell", candidate) == ""
