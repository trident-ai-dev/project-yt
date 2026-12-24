"""Mode-separation and Mr-Nightmare-inspired slow-burn regressions."""
import math

from ytv2 import audio_policy, horror, llm, media, pipeline


def _scene(scene_id, start, end, query="dark hallway night stock footage"):
    span = float(end - start)
    if span <= 10.5:
        visuals = [{"duration": span, "query": query}]
    elif span <= 12.25:
        visuals = [
            {"duration": round(span / 2.0, 3), "query": query},
            {"duration": round(span - span / 2.0, 3), "query": query + " alternate angle"},
        ]
    else:
        visuals = [{"duration": span, "query": query}]
    return {
        "id": scene_id, "start": float(start), "end": float(end),
        "visuals": visuals, "sfx": [],
    }


def test_visual_mode_switch_is_strictly_greater_than_90_seconds():
    assert llm.is_long_form_visual_mode(90.0) is False
    assert llm.is_long_form_visual_mode(90.001) is True
    assert llm.target_scene_count(90.0) == math.ceil(90.0 / 12.0)
    assert llm.target_scene_count(90.001) == math.ceil(90.001 / llm.SLOW_BURN_TARGET_HOLD_S)


def test_master_plan_prompt_uses_slow_burn_only_for_long_visuals(monkeypatch):
    captured = []

    def fake_call(prompt, *args, **kwargs):
        captured.append(prompt)
        return {}, {}

    monkeypatch.setattr(llm, "call", fake_call)
    llm.master_plan({"segments": []}, 90.0, "horror", "9:16", [])
    llm.master_plan({"segments": []}, 600.0, "horror", "16:9", [])
    short_prompt, long_prompt = captured
    assert "SHORT-FORM VISUAL MODE" in short_prompt
    assert '"end": 12.000' in short_prompt
    assert "LONG-FORM SLOW-BURN MODE" in long_prompt
    assert "15.0-25.0s" in long_prompt
    assert "15.0-25.0s" in long_prompt
    assert '"end": 20.000' in long_prompt
    assert "Do NOT create one scene, shot or clip for every sentence" in long_prompt
    assert "SFX MUST BE SPARSE, EVENT-LED AND STORY-SPECIFIC" in short_prompt
    assert "SFX MUST BE SPARSE, EVENT-LED AND STORY-SPECIFIC" in long_prompt
    assert "No fixed SFX count, per-minute quota" in short_prompt
    assert "No fixed SFX count, per-minute quota" in long_prompt
    assert '\"sfx\": []' in long_prompt
    assert "Most scenes should have an empty sfx array" in long_prompt


def test_repair_prompt_keeps_same_visual_and_audio_modes(monkeypatch):
    captured = {}

    def fake_call(prompt, *args, **kwargs):
        captured["prompt"] = prompt
        return {}, {}

    monkeypatch.setattr(llm, "call", fake_call)
    llm.repair_plan({}, {"segments": []}, 900.0, "horror", "16:9", [], validation_error="bad")
    prompt = captured["prompt"]
    assert "LONG-FORM SLOW-BURN MODE" in prompt
    assert "SFX MUST BE SPARSE, EVENT-LED AND STORY-SPECIFIC" in prompt
    assert "story/chapter boundary" in prompt
    assert "transition_reason" in prompt


def test_valid_plan_has_distinct_short_and_long_form_scene_contracts():
    short_scenes = [_scene(f"s{i}", i * 12, (i + 1) * 12) for i in range(7)]
    short_scenes.append(_scene("s8", 84, 90))
    short = {"scenes": short_scenes, "music": [
        {"start": 0, "end": 90, "query": "dark ambient horror drone instrumental no vocals"}
    ]}
    assert pipeline._valid_plan(short, 90) == (True, "ok")

    long_scenes = [_scene(f"l{i}", i * 20, (i + 1) * 20) for i in range(8)]
    long = {"scenes": long_scenes, "music": [
        {"start": 0, "end": 160, "query": "dark ambient horror drone instrumental no vocals"}
    ]}
    assert pipeline._valid_plan(long, 160) == (True, "ok")

    too_fast = dict(long_scenes[0], end=10, visuals=[{"duration": 10, "query": "random room"}])
    bad = {"scenes": [too_fast] + long_scenes[1:], "music": long["music"]}
    ok, reason = pipeline._valid_plan(bad, 130)
    assert not ok and "not a valid title/chapter card" in reason


def test_horror_director_keeps_one_long_form_shot_but_shorts_can_split():
    text = "I waited at the front door and heard footsteps behind me."
    transcript = {"text": text, "segments": [{"start": 0, "end": 40, "text": text}]}
    long_scene = _scene("l1", 0, 40, "empty dark hallway with doorway")
    long_plan = horror.build_plan(transcript, {"scenes": [long_scene], "music": []}, 160, "16:9")
    assert long_plan["slow_burn_visuals"] is True
    assert len(long_plan["scenes"][0]["visuals"]) == 1

    short_scene = _scene("s1", 0, 8, "empty dark hallway with doorway")
    short_transcript = {"text": text, "segments": [{"start": 0, "end": 8, "text": text}]}
    short_plan = horror.build_plan(short_transcript, {"scenes": [short_scene], "music": []}, 8, "9:16")
    assert short_plan["slow_burn_visuals"] is False
    assert len(short_plan["scenes"][0]["visuals"]) == 2


def test_horror_footage_mode_flag_does_not_change_audio_specs():
    base = {
        "inputs": {"duration": 240, "style": "horror"},
        "blueprint": {"music": [{"start": 0, "end": 240,
            "query": "dark ambient horror drone instrumental no vocals", "gain_db": -23}]},
        "horror_plan": {
            "scenes": [{"id": "s1", "start": 0, "end": 40,
                "visuals": [{"duration": 40, "query": "dark hallway stock footage"}],
                "sfx": [{"offset": 3, "duration": 0.8, "query": "wooden door knock three times",
                         "anchor_text": "I heard three knocks"}]}],
            "ambience": [],
        },
    }
    base["horror_plan"]["slow_burn_visuals"] = True
    long_specs = pipeline._horror_specs(base)
    base["horror_plan"]["slow_burn_visuals"] = False
    short_specs = pipeline._horror_specs(base)
    long_video = [x for x in long_specs if x["kind"] == "video"]
    short_video = [x for x in short_specs if x["kind"] == "video"]
    assert long_video[0]["slow_burn"] is True
    assert short_video[0]["slow_burn"] is False
    for specs in (long_specs, short_specs):
        assert [x["kind"] for x in specs].count("sfx") == 1
        assert [x["kind"] for x in specs].count("music") == 1
        assert all("slow_burn" not in x for x in specs if x["kind"] in {"sfx", "music"})


def test_story_boundary_reason_accepts_natural_chapter_labels_but_not_scene_cuts():
    assert audio_policy._story_transition_reason("Story 2 begins after the title card")
    assert audio_policy._story_transition_reason("Next chapter starts")
    assert not audio_policy._story_transition_reason("new visual scene transition")
    assert not audio_policy._story_transition_reason("change the camera angle")


def test_long_horror_music_changes_only_at_explicit_story_boundaries():
    duration = 720.0
    plan = {
        "scenes": [_scene("a", 0, 360), _scene("b", 360, 720)],
        "music": [
            {"start": 0, "end": 150, "query": "dark ambient horror drone instrumental no vocals", "gain_db": -23},
            {"start": 150, "end": 360, "query": "eerie ambient horror piano instrumental no vocals", "gain_db": -23},
            {"start": 360, "end": 720, "query": "subdued suspense ambient strings instrumental no vocals",
             "gain_db": -23, "transition_reason": "new story begins: Story 2"},
        ],
    }
    result = audio_policy.apply_blueprint_audio_policy(plan, duration, "horror")
    cues = result["music"]
    assert len(cues) == 2
    assert cues[0]["start"] == 0 and cues[0]["end"] == 360
    assert cues[1]["start"] == 360 and cues[1]["end"] == 720
    assert result["audio_policy"]["music_dropped_non_story_transitions"] == 1
    assert audio_policy.validate_audio_plan(result, duration, "horror")[0]


def test_long_horror_music_does_not_switch_when_story_has_no_boundary():
    duration = 720.0
    plan = {
        "scenes": [_scene("a", 0, 360), _scene("b", 360, 720)],
        "music": [
            {"start": 0, "end": 240, "query": "dark ambient horror drone instrumental no vocals"},
            {"start": 240, "end": 480, "query": "dark ambient horror piano instrumental no vocals"},
            {"start": 480, "end": 720, "query": "dark suspense strings instrumental no vocals"},
        ],
    }
    result = audio_policy.apply_blueprint_audio_policy(plan, duration, "horror")
    assert len(result["music"]) == 1
    assert result["music"][0]["start"] == 0
    assert result["music"][0]["end"] == duration


def test_shorts_music_keeps_one_bed_and_shares_audio_policy():
    duration = 90.0
    plan = {
        "scenes": [_scene("a", 0, 45), _scene("b", 45, 90)],
        "music": [
            {"start": 0, "end": 45, "query": "dark ambient horror drone instrumental no vocals"},
            {"start": 45, "end": 90, "query": "eerie piano instrumental no vocals"},
        ],
    }
    result = audio_policy.apply_blueprint_audio_policy(plan, duration, "horror")
    assert len(result["music"]) == 1
    assert result["audio_policy"]["version"] == 8
    assert audio_policy.validate_audio_plan(result, duration, "horror")[0]


def test_slow_burn_picker_never_turns_short_clips_into_fast_pack(monkeypatch):
    rows = [
        {"id": f"clip{i}", "url": f"https://example.test/{i}.mp4", "source": "pexels",
         "title": f"Dark hallway {i}", "duration": 10.4, "width": 1920, "height": 1080}
        for i in range(4)
    ]
    monkeypatch.setattr(media, "video_source_is_eligible", lambda _c: True)
    monkeypatch.setattr(media, "video_candidate_title_is_audio_only", lambda _c: False)
    monkeypatch.setattr(media, "_title_watermark_risk", lambda _t: False)
    monkeypatch.setattr(media.god_healer, "replacement_allowed", lambda *_a, **_k: True)
    monkeypatch.setattr(media, "inspect_candidate", lambda c, _style: {
        "ok": True, "duration": c["duration"], "width": 1920, "height": 1080, "vbr": 1000000,
    })
    assert media.choose_video(rows, 40, set(), style="horror", slow_burn=True) is None
    short_pick = media.choose_video(rows, 40, set(), style="horror", slow_burn=False)
    assert short_pick is not None
    assert len(short_pick["ytv2_short_clip_pack"]) == 4


def test_slow_burn_picker_allows_at_most_two_sustained_real_shots(monkeypatch):
    rows = [
        {"id": "clip-a", "url": "https://example.test/a.mp4", "source": "pexels",
         "title": "Dark hallway establishing shot", "duration": 25.0, "width": 1920, "height": 1080},
        {"id": "clip-b", "url": "https://example.test/b.mp4", "source": "pexels",
         "title": "Dark hallway door closeup", "duration": 20.3, "width": 1920, "height": 1080},
    ]
    monkeypatch.setattr(media, "video_source_is_eligible", lambda _c: True)
    monkeypatch.setattr(media, "video_candidate_title_is_audio_only", lambda _c: False)
    monkeypatch.setattr(media, "_title_watermark_risk", lambda _t: False)
    monkeypatch.setattr(media.god_healer, "replacement_allowed", lambda *_a, **_k: True)
    monkeypatch.setattr(media, "inspect_candidate", lambda c, _style: {
        "ok": True, "duration": c["duration"], "width": 1920, "height": 1080, "vbr": 1000000,
    })
    picked = media.choose_video(rows, 40, set(), style="horror", slow_burn=True)
    assert picked is not None
    assert picked["ytv2_slow_burn_pack"] is True
    pack = picked["ytv2_short_clip_pack"]
    assert len(pack) == 2
    assert sum(x["segment_duration"] for x in pack) == 40
    assert all(x["segment_duration"] >= 12 for x in pack)


def test_short_and_long_horror_plans_reach_same_audio_jobs_end_to_end():
    # Build both modes through validation, normalization, audio policy, horror
    # direction and acquisition-job creation. Only stock-footage specs differ.
    for duration, slow_burn, scene_span in ((90.0, False, 12.0), (360.0, True, 20.0)):
        scene_count = int(math.ceil(duration / scene_span))
        scenes = []
        transcript_segments = []
        for i in range(scene_count):
            start = i * scene_span
            end = min(duration, start + scene_span)
            spoken = ("Someone knocked three times outside the front door."
                      if i == 2 else f"The narrator describes the dark house and waits, part {i + 1}.")
            transcript_segments.append({"start": start + 1, "end": min(end, start + 4), "text": spoken})
            story_id = "story_1" if i < scene_count // 2 else "story_2"
            beat = ("hook" if i in (0, scene_count // 2) else
                    "grounding" if i in (1, scene_count // 2 + 1) else
                    "escalation" if i == scene_count // 2 - 1 or i == scene_count - 1 else "unease")
            scene = {
                "id": f"s{i + 1:02d}", "story_id": story_id,
                "story_title": "The Dark House" if story_id == "story_1" else "The Second Visitor",
                "beat": beat, "start": start, "end": end,
                "visuals": ([
                    {"duration": (end - start) / 2, "query": "dark house exterior at night"},
                    {"duration": (end - start) / 2, "query": "empty hallway with open doorway"},
                ] if not slow_burn else [
                    {"duration": end - start, "query": "empty dark house hallway with doorway"}
                ]),
                "sfx": [],
            }
            if i == 2:
                scene["sfx"] = [{
                    "offset": 1.0, "duration": 0.8,
                    "query": "wooden door knock three times", "gain_db": -18,
                    "anchor_text": "Someone knocked three times",
                }]
            scenes.append(scene)
        transcript = {"segments": transcript_segments}
        music = ([
            {"start": 0, "end": duration / 2,
             "query": "dark ambient horror drone instrumental no vocals", "gain_db": -23},
            {"start": float((scene_count // 2) * scene_span), "end": duration,
             "query": "subdued suspense ambient strings instrumental no vocals", "gain_db": -23,
             "story_id": "story_2", "transition_reason": "new story begins: The Second Visitor"},
        ] if slow_burn else [
            {"start": 0, "end": duration / 2,
             "query": "dark ambient horror drone instrumental no vocals", "gain_db": -23},
            {"start": duration / 2, "end": duration,
             "query": "subdued suspense ambient strings instrumental no vocals", "gain_db": -23},
        ])
        raw = {"version": 2, "duration": duration, "scenes": scenes, "music": music}
        assert pipeline._valid_plan(raw, duration, "horror") == (True, "ok")
        normalized = pipeline._normalize_plan(raw, duration)
        audio_plan = audio_policy.apply_blueprint_audio_policy(normalized, duration, "horror", transcript)
        assert audio_policy.validate_audio_plan(audio_plan, duration, "horror")[0]
        horror_plan = horror.build_plan(transcript, audio_plan, duration, "9:16" if not slow_burn else "16:9")
        assert horror_plan["slow_burn_visuals"] is slow_burn
        assert len(horror_plan["story_structure"]) == 2
        assert horror_plan["scenes"][scene_count // 2]["horror"]["kind"] == "hook"
        manifest = {
            "inputs": {"duration": duration, "style": "horror"},
            "blueprint": audio_plan,
            "horror_plan": horror_plan,
        }
        specs = pipeline._horror_specs(manifest)
        video_specs = [row for row in specs if row["kind"] == "video"]
        sfx_specs = [row for row in specs if row["kind"] == "sfx"]
        music_specs = [row for row in specs if row["kind"] == "music"]
        assert len(sfx_specs) == 1
        assert len(music_specs) == (2 if slow_burn else 1)
        assert all(bool(row.get("slow_burn")) is slow_burn for row in video_specs)
        assert all("slow_burn" not in row for row in sfx_specs + music_specs)
        if slow_burn:
            assert len(video_specs) == scene_count
            assert all(row["duration"] == 20.0 for row in video_specs)
        else:
            assert len(video_specs) == scene_count * 2


def test_horror_master_and_repair_prompts_require_story_beat_metadata(monkeypatch):
    captured = []
    monkeypatch.setattr(llm, "call", lambda prompt, *a, **k: (captured.append(prompt) or {}, {}))
    llm.master_plan({"segments": []}, 240, "horror", "16:9", [])
    llm.repair_plan({}, {"segments": []}, 240, "horror", "16:9", [])
    for prompt in captured:
        assert "story_id" in prompt and "story_title" in prompt
        assert "hook, grounding, unease, anomaly" in prompt
        assert "ordinary scene cut" in prompt
        assert "Keep all existing transcript words, timestamps and order untouched" in prompt


def test_story_metadata_is_required_for_horror_but_optional_for_other_styles():
    legacy = {
        "scenes": [_scene(f"a{i}", i * 20, (i + 1) * 20) for i in range(8)],
        "music": [{"start": 0, "end": 160, "query": "dark ambient horror drone"}],
    }
    assert pipeline._valid_plan(legacy, 160) == (True, "ok")
    ok, reason = pipeline._valid_plan(legacy, 160, "horror")
    assert not ok and "story_id" in reason
    tagged_scenes = [
        {**_scene(f"a{i}", i * 20, (i + 1) * 20), "story_id": "story_1",
         "story_title": "An Empty House", "beat": "hook" if i == 0 else "unease"}
        for i in range(8)
    ]
    tagged = {**legacy, "scenes": tagged_scenes}
    assert pipeline._valid_plan(tagged, 160, "horror") == (True, "ok")
    invalid = {**tagged, "scenes": [
        {**tagged_scenes[0], "beat": "reveal"}, *tagged_scenes[1:]
    ]}
    assert not pipeline._valid_plan(invalid, 160, "horror")[0]


def test_story_title_is_canonicalized_without_llm_repair():
    rows = [
        {**_scene(f"s{i}", i * 20, (i + 1) * 20),
         "story_id": "story_1",
         "story_title": "The First Label" if i == 0 else "A Different Wording",
         "beat": "hook" if i == 0 else "unease"}
        for i in range(8)
    ]
    raw = {"scenes": rows, "music": [
        {"start": 0, "end": 160, "query": "dark ambient horror instrumental no vocals"}
    ]}
    assert pipeline._valid_plan(raw, 160, "horror") == (True, "ok")
    normalized = pipeline._normalize_plan(raw, 160)
    assert {row["story_title"] for row in normalized["scenes"]} == {"The First Label"}


def test_story_motifs_and_tension_arc_reset_between_stories():
    transcript = {"segments": [
        {"start": 0, "end": 40, "text": "I saw a shadow at the hallway door."},
        {"start": 40, "end": 80, "text": "I heard footsteps in the dark hallway."},
    ]}
    scenes = [
        {**_scene("a", 0, 40, "dark hallway doorway"), "story_id": "story_1",
         "story_title": "The Hallway", "beat": "reveal"},
        {**_scene("b", 40, 80, "quiet cabin exterior"), "story_id": "story_2",
         "story_title": "The Cabin", "beat": "hook"},
    ]
    hp = horror.build_plan(transcript, {"scenes": scenes, "music": []}, 160, "16:9")
    assert len(hp["story_structure"]) == 2
    assert hp["scenes"][0]["horror"]["story_id"] == "story_1"
    assert hp["scenes"][1]["horror"]["story_id"] == "story_2"
    assert hp["scenes"][1]["horror"]["kind"] == "hook"
    assert hp["scenes"][1]["horror"]["story_scene_index"] == 1


def test_horror_music_transition_must_match_actual_story_start():
    scenes = [
        {**_scene("a", 0, 180), "story_id": "story_1",
         "story_title": "First Story", "beat": "hook"},
        {**_scene("b", 180, 360), "story_id": "story_2",
         "story_title": "Second Story", "beat": "hook"},
    ]
    plan = {
        "scenes": scenes,
        "music": [
            {"start": 0, "end": 180,
             "query": "dark ambient horror drone instrumental no vocals"},
            {"start": 90, "end": 360,
             "query": "eerie ambient horror piano instrumental no vocals",
             "story_id": "story_2", "transition_reason": "new story begins: Second Story"},
        ],
    }
    result = audio_policy.apply_blueprint_audio_policy(plan, 360, "horror")
    assert len(result["music"]) == 1
    assert result["audio_policy"]["music_dropped_non_story_transitions"] == 1
    assert audio_policy.validate_audio_plan(result, 360, "horror")[0]

    plan["music"][1]["start"] = 180
    result = audio_policy.apply_blueprint_audio_policy(plan, 360, "horror")
    assert len(result["music"]) == 2
    assert result["music"][1]["start"] == 180
    assert result["music"][1]["story_id"] == "story_2"
    assert audio_policy.validate_audio_plan(result, 360, "horror")[0]


def test_fake_story_id_reappearance_rejected():
    scenes = [
        {**_scene(f"a{i}", i * 20, (i + 1) * 20),
         "story_id": ("story_1" if i < 2 or i >= 4 else "story_2"),
         "story_title": ("A" if i < 2 or i >= 4 else "B"),
         "beat": "hook" if i in (0, 2) else "reveal" if i == 4 else "unease"}
        for i in range(6)
    ]
    plan = {"scenes": scenes,
            "music": [{"start": 0, "end": 120, "query": "dark ambient horror drone"}]}
    ok, reason = pipeline._valid_plan(plan, 120, "horror")
    assert not ok and "reappears" in reason


def test_long_form_short_final_tail_is_rejected_unless_it_is_a_card():
    scenes = [_scene(f"scene-{i}", i * 20, (i + 1) * 20) for i in range(8)]
    scenes.append(_scene("short-tail", 160, 165))
    for i, scene in enumerate(scenes):
        scene.update({"story_id": "story_1", "story_title": "The House",
                      "beat": "hook" if i == 0 else "reveal" if i == 4 else "unease"})
    plan = {"scenes": scenes, "music": [
        {"start": 0, "end": 165, "query": "dark ambient horror instrumental no vocals"}
    ]}
    ok, reason = pipeline._valid_plan(plan, 165, "horror")
    assert not ok and "15s slow-burn hold" in reason
    scenes[-1]["visuals"] = [{"duration": 5.0, "query": "black screen title card"}]
    ok, _ = pipeline._valid_plan(plan, 165, "horror")
    assert ok
