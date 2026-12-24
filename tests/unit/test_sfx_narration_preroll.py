from __future__ import annotations

from ytv2 import sfx_preroll


def _words():
    return [
        {"word": "I", "start": 0.00, "end": 0.10},
        {"word": "waited.", "start": 0.12, "end": 0.55},
        {"word": "My", "start": 0.90, "end": 1.10},
        {"word": "phone", "start": 1.12, "end": 1.38},
        {"word": "buzzed", "start": 1.40, "end": 1.72},
        {"word": "at", "start": 1.74, "end": 1.82},
        {"word": "seven", "start": 1.84, "end": 2.10},
        {"word": "PM.", "start": 2.12, "end": 2.40},
        {"word": "Nobody", "start": 3.10, "end": 3.40},
        {"word": "else", "start": 3.42, "end": 3.62},
        {"word": "was", "start": 3.64, "end": 3.78},
        {"word": "home.", "start": 3.80, "end": 4.10},
    ]


def _assert_narration_untouched(audit):
    assert audit["version"] == "narration-anchor-coincident-v3"
    assert audit["speech_speed_factor"] == 1.0
    assert audit["total_pause_s"] == 0.0
    assert audit["total_preroll_s"] == 0.0
    assert audit["added_silence_s"] == 0.0
    assert audit["narration_audio_unchanged"] is True
    assert audit["programme_duration_extension_s"] == 0.0
    assert audit["active_preroll_events"] == 0


def test_sfx_starts_on_exact_spoken_action_word_without_changing_narration():
    events, audit = sfx_preroll.plan_sfx_prerolls(
        {"words": _words()},
        [{"id": "phone-buzz", "path": "/tmp/phone-buzz.wav", "start": 1.5,
          "duration": 0.6, "anchor_text": "phone buzzed at seven PM"}],
        8.0,
    )
    assert len(events) == 1
    event = events[0]
    assert event["start"] == event["narration_anchor_start_s"] == 1.12
    assert event["duration"] == event["planned_duration"] == 0.6
    assert event["pre_roll"] == 0.0
    assert event["narration_preroll_status"] == "same_time_as_spoken_anchor"
    assert event["narration_anchor_coincident"] is True
    assert audit["synchronized_events"] == 1
    assert audit["unresolved_events"] == 0
    _assert_narration_untouched(audit)


def test_multiple_cues_keep_their_own_spoken_anchors_without_forced_serialization():
    events, audit = sfx_preroll.plan_sfx_prerolls(
        {"words": _words()},
        [
            {"id": "buzz", "start": 1.5, "duration": 0.5,
             "anchor_text": "phone buzzed at seven PM"},
            {"id": "vibrate", "start": 1.6, "duration": 0.4,
             "anchor_text": "My phone buzzed"},
        ],
        8.0,
    )
    by_id = {row["id"]: row for row in events}
    assert by_id["vibrate"]["start"] == 0.90
    assert by_id["buzz"]["start"] == 1.12
    assert by_id["vibrate"]["duration"] == 0.4
    assert by_id["buzz"]["duration"] == 0.5
    assert all(row["start"] == row["narration_anchor_start_s"] for row in events)
    assert audit["synchronized_events"] == 2
    _assert_narration_untouched(audit)


def test_opening_word_anchor_at_program_start_is_valid_without_preroll():
    events, audit = sfx_preroll.plan_sfx_prerolls(
        {"words": [
            {"word": "Something", "start": 0.0, "end": 0.4},
            {"word": "moved.", "start": 0.42, "end": 0.8},
        ]},
        [{"id": "opening", "start": 0.0, "duration": 0.7,
          "anchor_text": "Something moved"}],
        5.0,
    )
    assert len(events) == 1
    assert events[0]["start"] == 0.0
    assert events[0]["pre_roll"] == 0.0
    assert audit["unresolved_events"] == 0
    _assert_narration_untouched(audit)


def test_missing_word_timestamps_are_reported_not_guessed():
    events, audit = sfx_preroll.plan_sfx_prerolls(
        {"segments": [{"start": 0.0, "end": 3.0, "text": "The phone buzzed."}]},
        [{"id": "buzz", "start": 1.0, "duration": 0.7,
          "anchor_text": "phone buzzed"}],
        5.0,
    )
    assert events == []
    assert audit["unresolved_events"] == 1
    assert audit["unresolved"][0]["reason"] == "word_level_transcript_unavailable"
    _assert_narration_untouched(audit)


def test_overlapping_word_timestamps_stay_at_exact_anchor_without_time_warp():
    words = [
        {"word": "The", "start": 0.0, "end": 0.50},
        {"word": "hallway.", "start": 0.45, "end": 1.10},
        {"word": "Then", "start": 1.60, "end": 1.90},
        {"word": "it", "start": 1.92, "end": 2.0},
        {"word": "stopped.", "start": 2.02, "end": 2.40},
    ]
    events, audit = sfx_preroll.plan_sfx_prerolls(
        {"words": words},
        [{"id": "stop", "start": 1.8, "duration": 0.5,
          "anchor_text": "Then it stopped"}],
        5.0,
    )
    assert len(events) == 1
    assert events[0]["start"] == events[0]["narration_anchor_start_s"] == 1.6
    assert events[0]["duration"] == 0.5
    _assert_narration_untouched(audit)


def test_narration_filter_graph_is_a_direct_pass_through():
    _, audit = sfx_preroll.plan_sfx_prerolls(
        {"words": _words()},
        [{"id": "buzz", "start": 1.5, "duration": 0.6,
          "anchor_text": "phone buzzed at seven PM"}],
        8.0,
    )
    nodes, output = sfx_preroll.build_narration_filter_graph(2, audit, 8.0)
    assert nodes == []
    assert output == "[2:a]"
    assert sfx_preroll.music_duck_expression(audit) == "1"
    assert "atempo=" not in ";".join(nodes)
    assert "concat=" not in ";".join(nodes)
    assert "anullsrc" not in ";".join(nodes)
    _assert_narration_untouched(audit)


def test_no_sfx_means_no_preroll_or_music_ducking():
    events, audit = sfx_preroll.plan_sfx_prerolls({"words": _words()}, [], 8.0)
    assert events == []
    assert audit["synchronized_events"] == 0
    assert audit["active_preroll_events"] == 0
    assert audit["total_preroll_s"] == 0.0
    assert audit["groups"] == []
    assert sfx_preroll.music_duck_expression(audit) == "1"
    _assert_narration_untouched(audit)


def test_sfx_filter_pads_short_source_to_exact_preroll_length():
    from ytv2 import audio_director

    filt = audio_director.sfx_filter({"duration": 0.613579})
    assert "apad=pad_dur=0.613579" in filt
    assert "atrim=duration=0.613579" in filt


def test_two_sfx_for_the_same_spoken_anchor_are_not_forced_sequentially():
    events, audit = sfx_preroll.plan_sfx_prerolls(
        {"words": _words()},
        [
            {"id": "buzz", "start": 1.5, "duration": 0.5,
             "anchor_text": "phone buzzed at seven PM"},
            {"id": "vibrate", "start": 1.6, "duration": 0.4,
             "anchor_text": "phone buzzed at seven PM"},
        ],
        8.0,
    )
    assert len(events) == 2
    assert {row["start"] for row in events} == {1.12}
    assert {row["duration"] for row in events} == {0.4, 0.5}
    assert all(row["narration_anchor_coincident"] for row in events)
    assert audit["total_preroll_s"] == 0.0
    assert audit["programme_duration_extension_s"] == 0.0


def test_unmatched_text_uses_explicit_timestamp_fallback_without_creating_preroll():
    events, audit = sfx_preroll.plan_sfx_prerolls(
        {"words": _words()},
        [{"id": "bark", "start": 1.5, "duration": 0.6,
          "anchor_text": "dog barking"}],
        8.0,
    )
    assert len(events) == 1
    assert events[0]["narration_anchor_match"] == "nearest_timestamp_word_fallback"
    assert events[0]["start"] == events[0]["narration_anchor_start_s"] == 1.4
    assert events[0]["pre_roll"] == 0.0
    assert audit["total_pause_s"] == 0.0
    assert audit["added_silence_s"] == 0.0
    assert audit["narration_audio_unchanged"] is True


def test_sfx_mix_level_is_lower_when_cue_overlaps_preceding_speech():
    from ytv2 import audio_director

    under_speech = audio_director.sfx_filter({
        "duration": 0.6, "source_peak_db": -18.0, "physics_gain_db": -12.0,
        "narration_preroll_overlaps_preceding_speech": True,
    })
    isolated = audio_director.sfx_filter({
        "duration": 0.6, "source_peak_db": -18.0, "physics_gain_db": -12.0,
        "narration_preroll_overlaps_preceding_speech": False,
    })
    assert "volume=1.9952623" in under_speech
    assert "volume=5.6234133" in isolated
