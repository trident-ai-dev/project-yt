import pytest

from ytv2 import horror
from ytv2 import media
from ytv2 import llm


def _blueprint(texts):
    scenes = []
    for i, text in enumerate(texts):
        a = float(i * 8)
        scenes.append({
            "id": f"s{i+1:02d}", "start": a, "end": a + 8,
            "intent": text, "visuals": [{"duration": 8, "query": text}], "sfx": []
        })
    return {"scenes": scenes, "music": [{"start": 0, "end": len(texts)*8,
                                         "query": "cinematic", "gain_db": -23}]}


def _transcript(texts):
    return {"text": " ".join(texts),
            "segments": [{"start": i*8, "end": (i+1)*8, "text": t}
                         for i, t in enumerate(texts)]}


def test_horror_plan_builds_distinct_phases_and_quiet_music():
    texts = ["quiet bedroom", "heard footsteps behind the door",
             "the hallway shadow appeared", "everything was normal again",
             "she ran as it came closer", "silence after the figure was gone"]
    p = horror.build_plan(_transcript(texts), _blueprint(texts), 48, "16:9")
    kinds = [s["horror"]["kind"] for s in p["scenes"]]
    assert "anticipation" in kinds and "reveal" in kinds
    assert "aftermath" in kinds and "false_release" in kinds
    assert any(not x["enabled"] for x in p["music_control"])
    assert max(x["horror"]["tension"] for x in p["scenes"]) - min(
        x["horror"]["tension"] for x in p["scenes"]) >= .35


def test_horror_queries_have_variants_and_withheld_threat_language():
    texts = ["I waited at the front door and heard footsteps"]
    p = horror.build_plan(_transcript(texts), _blueprint(texts), 8, "16:9")
    v = p["scenes"][0]["visuals"][0]
    assert len(v["query_variants"]) >= 2
    assert any("unseen" in q or "empty" in q for q in v["query_variants"])


def test_horror_sfx_does_not_extend_past_a_short_scene():
    short = {
        "id": "s1", "start": 0, "end": 0.8, "intent": "a phone rang",
        "visuals": [], "sfx": [
            {"offset": 0.3, "duration": 0.5, "query": "phone ring sound effect"}
        ],
    }
    p = horror.build_plan(_transcript(["a phone rang"]), {"scenes": [short], "music": []}, 0.8, "16:9")
    e = p["scenes"][0]["sfx"][0]
    assert e["offset"] + e["duration"] <= 0.8 + 1e-6


def test_horror_sfx_has_timing_spatial_and_ducking_fields():
    texts = ["a phone rang in the dark hallway"]
    blueprint = _blueprint(texts)
    blueprint["scenes"][0]["sfx"] = [
        {"offset": 1.0, "duration": 0.5, "query": "telephone ring sound effect"}
    ]
    p = horror.build_plan(_transcript(texts), blueprint, 8, "16:9")
    e = p["scenes"][0]["sfx"][0]
    assert {"pan", "duck", "pre_roll", "role"} <= set(e)
    assert -1 <= e["pan"] <= 1 and 0.3 <= e["duck"] <= 1


def test_horror_planner_does_not_invent_sfx_when_blueprint_has_none():
    texts = ["a phone rang, the door knocked, and footsteps approached"]
    p = horror.build_plan(_transcript(texts), _blueprint(texts), 8, "16:9")
    assert p["scenes"][0]["sfx"] == []


def test_non_horror_style_does_not_activate():
    assert horror.is_horror("cinematic") is False
    assert horror.is_horror("documentary") is False
    assert horror.is_horror("horror") is True


def test_max_music_gap_uses_plan_duration_when_music_is_fully_quiet():
    p = horror.build_plan(_transcript(["quiet room"]), _blueprint(["quiet room"]), 8, "16:9")
    p["music_control"] = [{"start": 0, "end": 8, "enabled": False, "gain_db": -40}]
    assert horror.max_music_gap(p) == 8.0


def test_music_expression_contains_an_intentional_silence():
    p = {"music_control": [
        {"start": 0, "end": 4, "enabled": True, "gain_db": -25},
        {"start": 4, "end": 6, "enabled": False, "gain_db": -40},
        {"start": 6, "end": 8, "enabled": True, "gain_db": -22},
    ]}
    expr = horror.music_expression(p)
    assert "0.0000000" in expr
    assert "between(t,4.000,6.000)" in expr
def test_horror_audio_picker_penalizes_vocal_tracks():
    cands = [
        {"id": "v", "title": "Dark Horror Song Vocals", "duration": 200},
        {"id": "a", "title": "Dark Ambient Horror Drone Instrumental", "duration": 200},
    ]
    pick = media.choose_audio(cands, 120, set(), True, "horror")
    assert pick["id"] == "a"


def test_title_key_is_deterministic():
    assert media._title_key("A Dark Hallway!!!") == "a dark hallway"
    assert media._title_key("A Dark Hallway!!!") == media._title_key("A Dark Hallway")


@pytest.mark.parametrize("motion", ["locked", "micro_push", "slow_push",
                                     "slow_pull", "restrained_handheld"])
def test_horror_motion_filter_has_required_geometry(motion):
    f = {"duration": 5, "horror": {"motion": motion, "transition": "cut"}}
    vf = __import__("ytv2.pipeline", fromlist=["_horror_vf"])._horror_vf(
        f, 1920, 1080, 30, 0, False)
    assert "scale=" in vf
    assert "crop=1920:1080" in vf


def test_horror_grade_runs_before_upscale_only_for_verified_matching_source():
    horror_vf = __import__("ytv2.pipeline", fromlist=["_horror_vf"])._horror_vf
    clip = {"duration": 5, "horror": {"motion": "locked", "transition": "cut"}}
    verified_720p = horror_vf(
        clip, 1920, 1080, 24, 0, False,
        # media.probe may leave SAR blank on ordinary square-pixel stock MP4 files.
        source_info={"width": 1280, "height": 720, "rotation": 0},
    )
    assert verified_720p.index("eq=") < verified_720p.index("scale=")
    assert verified_720p.index("vignette=") < verified_720p.index("scale=")
    unknown = horror_vf(clip, 1920, 1080, 24, 0, False)
    assert unknown.index("scale=") < unknown.index("eq=")


def test_horror_plan_preserves_each_llm_visual_query_for_its_own_shot():
    texts = ["Under the thermos was a spiral notebook. Then I locked the storage door."]
    blueprint = _blueprint(texts)
    blueprint["scenes"][0]["visuals"] = [
        {"duration": 5.5, "query": "spiral notebook full pages close up"},
        {"duration": 2.5, "query": "hand locking storage unit door"},
    ]
    p = horror.build_plan(_transcript(texts), blueprint, 8, "16:9")
    shots = p["scenes"][0]["visuals"]
    assert len(shots) == 2
    assert shots[0]["query"] == "spiral notebook full pages close up"
    assert shots[1]["query"] == "hand locking storage unit door"
    assert "notebook" in " ".join(shots[0]["query_variants"]).lower()
    assert "door" in " ".join(shots[1]["query_variants"]).lower()


def test_horror_plan_preserves_three_explicit_cues_in_one_scene():
    cues = [
        {"offset": 1.0, "duration": 0.5, "query": "explicit door creak", "gain_db": -14},
        {"offset": 3.0, "duration": 0.5, "query": "explicit telephone ring", "gain_db": -14},
        {"offset": 5.0, "duration": 0.5, "query": "explicit footsteps", "gain_db": -14},
    ]
    text = "The door creaked, a telephone rang, and footsteps approached."
    scene = {
        "id": "s01", "start": 0.0, "end": 8.0, "intent": text,
        "visuals": [{"duration": 8.0, "query": "empty hallway"}],
        "sfx": cues,
    }
    plan = horror.build_plan(
        {"text": text, "segments": [{"start": 0.0, "end": 8.0, "text": text}]},
        {"scenes": [scene], "music": []}, 8.0, "16:9",
    )
    planned = [e["query"] for s in plan["scenes"] for e in s.get("sfx", [])]
    assert all(cue["query"] in planned for cue in cues)
    assert len(planned) >= 3


def test_horror_plan_preserves_all_twelve_explicit_llm_sfx_cues():
    duration = 877.584
    scenes, segments = [], []
    for i in range(74):
        start = i * 12.0
        end = min(duration, start + 12.0)
        text = f"The narrator watches the door and describes the room, scene {i}."
        cues = ([{"offset": 2.0, "duration": 0.8,
                  "query": f"explicit sfx cue number {i}", "gain_db": -16}]
                if i % 6 == 1 and i <= 67 else [])
        scenes.append({
            "id": f"s{i+1:02d}", "start": start, "end": end,
            "intent": text, "visuals": [{"duration": end-start, "query": text}],
            "sfx": cues,
        })
        segments.append({"start": start, "end": end, "text": text})
    plan = horror.build_plan(
        {"text": " ".join(x["text"] for x in segments), "segments": segments},
        {"scenes": scenes, "music": []}, duration, "16:9",
    )
    explicit = [
        event["query"] for scene in plan["scenes"] for event in scene.get("sfx", [])
        if str(event.get("query") or "").startswith("explicit sfx cue number")
    ]
    assert len(explicit) == 12
    assert len(set(explicit)) == 12


def test_video_query_relevance_rejects_unrelated_fallback_footage():
    query = "spiral notebook full pages gas station waiting tense door threat unseen stock footage"
    unrelated = {
        "title": "Elegant Brick Archway Corridor in Historical Building",
        "description": "Historic masonry archway in an old building.",
        "tags": ["architecture", "brick", "corridor"],
    }
    relevant = {
        "title": "Close-up of Hand Writing in Notebook",
        "description": "A person writing notes by hand on notebook pages.",
        "tags": ["handwriting", "notebook", "paper", "pages"],
    }
    assert media.video_query_relevance(query, relevant)
    assert not media.video_query_relevance(query, unrelated)



def test_video_query_relevance_rejects_indoor_daylight_clip_for_night_road_scene():
    query = "dark suburban street night slow dolly toward distant house single orange window light"
    unrelated = {
        "title": "A Woman Removing Her Head Towel",
        "description": "Woman wrapped in towel, standing by window, enjoying natural light indoors.",
        "tags": ["Home", "Window", "Light", "Morning Light", "Indoor", "Relaxation"],
    }
    relevant = {
        "title": "Countryside Road at Night",
        "description": "Drone footage capturing a serene suburban street at night with streetlights.",
        "tags": ["Road", "Suburban", "Night Videos", "Streetlights", "Dark"],
    }
    assert not media.video_query_relevance(query, unrelated)
    assert media.video_query_relevance(query, relevant)


def test_video_query_relevance_requires_forest_evidence_for_woods_scene():
    query = "halloween night cul de sac woods stock footage"
    unrelated = {
        "title": "Dead End of Street in Residential District",
        "description": "Drone aerial view of a residential cul-de-sac in Edmonton, Alberta.",
        "tags": ["Road", "Street", "Residential", "Cul De Sac", "Night"],
    }
    relevant = {
        "title": "Aerial View of Suburban Street Surrounded by Forest",
        "description": "Night drone footage of a suburban neighborhood and forest edge.",
        "tags": ["Cul De Sac", "Driveway", "Trees", "Forest", "Night"],
    }
    assert not media.video_query_relevance(query, unrelated)
    assert media.video_query_relevance(query, relevant)


def test_slow_burn_context_pair_must_collectively_cover_road_forest_and_night():
    query = "halloween night cul de sac woods stock footage"
    forest_night = {
        "title": "A Person Walking Alone In A Dark Forest",
        "description": "Eerie silhouette moving through a forest at night.",
        "tags": ["Forest", "Night", "Trees"],
    }
    road_only = {
        "title": "Dead End of Street in Residential District",
        "description": "Drone aerial view of a residential cul-de-sac.",
        "tags": ["Street", "Road", "Cul De Sac"],
    }
    road_forest_day = {
        "title": "Aerial View of Suburban Street Surrounded by Forest",
        "description": "Drone footage of a suburban street and surrounding forest.",
        "tags": ["Street", "Road", "Forest", "Trees"],
    }
    assert media.video_query_relevance(query, forest_night, allow_partial_context=True)
    assert media.video_query_relevance(query, road_only, allow_partial_context=True)
    assert media._video_scene_context_pair_covers(query, forest_night, road_forest_day)
    assert not media._video_scene_context_pair_covers(query, forest_night, road_only)
    assert not media._video_scene_context_pair_covers(query, road_forest_day, road_only)


def test_download_video_accepts_only_context_verified_two_shot_slow_burn_pack(monkeypatch, tmp_path):
    query = "halloween night cul de sac woods stock footage"
    forest_night = {
        "id": "forest-night", "url": "https://example.test/forest.mp4",
        "title": "A Person Walking Alone In A Dark Forest",
        "description": "A person walks through a dark forest at night.",
        "tags": ["Forest", "Night", "Trees"], "duration": 21.0,
    }
    road_forest = {
        "id": "road-forest", "url": "https://example.test/road.mp4",
        "title": "Aerial View of Suburban Street Surrounded by Forest",
        "description": "A night aerial of a suburban road surrounded by forest and trees.",
        "tags": ["Street", "Road", "Forest", "Trees", "Night"], "duration": 39.0,
    }
    output = tmp_path / "composite.mp4"
    seen = {}
    def fake_composite(candidate, out, target, style, used, aspect):
        seen["candidate"] = candidate
        return out
    monkeypatch.setattr(media, "_download_composite_video", fake_composite)
    from ytv2 import visual_verify
    monkeypatch.setattr(visual_verify, "verify_video_scene", lambda *_a, **_k: {"decision": "pass"})
    packed = {
        **forest_night,
        "ytv2_short_clip_pack": [
            {**forest_night, "segment_duration": 20.88},
            {**road_forest, "segment_duration": 19.12},
        ],
    }
    assert media.download_video(
        packed, output, 40.0, style="horror", requested_query=query
    ) == output
    assert seen["candidate"] is packed

    bad = {**packed, "ytv2_short_clip_pack": [
        {**forest_night, "segment_duration": 20.88},
        {"id": "street-only", "url": "https://example.test/street.mp4",
         "title": "Dead End of Street", "description": "Residential cul-de-sac road.",
         "tags": ["Street", "Road", "Cul De Sac", "Night"], "duration": 22.0,
         "segment_duration": 19.12},
    ]}
    with pytest.raises(media.MediaError, match="collectively prove"):
        media.download_video(
            bad, output, 40.0, style="horror", requested_query=query
        )

def test_async_asset_destination_belongs_to_each_job():
    from pathlib import Path
    from ytv2.pipeline import _asset_output_path
    work = Path("/work/assets")
    assert _asset_output_path(work, {"kind": "video", "index": 7}) == work / "video-007.mp4"
    assert _asset_output_path(work, {"kind": "sfx", "index": 18}) == work / "sfx-018.wav"
    assert _asset_output_path(work, {"kind": "music", "index": 128}) == work / "music-128.m4a"


def test_horror_plan_preserves_all_blueprint_sfx_without_a_global_cap():
    texts = [
        "I heard a phone ring and footsteps near the door",
        "The door knocked again and the phone rang",
        "Footsteps approached the window and someone breathed",
        "The door creaked while the phone kept ringing",
        "I heard footsteps on the stairs behind the mirror",
        "The phone vibrated and a door slammed",
        "A whisper came from the window behind me",
        "The mirror showed a shadow near the door",
        "Footsteps stopped, then the phone rang again",
        "I heard knocking at the door and breathing",
        "The window creaked and footsteps came closer",
        "The figure vanished and the room fell silent",
    ]
    blueprint = _blueprint(texts)
    expected_queries = set()
    expected_count = 0
    for si, scene in enumerate(blueprint["scenes"]):
        scene["sfx"] = []
        for ci in range(4):
            query = f"explicit planned effect scene {si + 1} cue {ci + 1}"
            scene["sfx"].append({
                "offset": 0.5 + ci * 1.2, "duration": 0.4,
                "query": query, "gain_db": -15,
            })
            expected_queries.add(query)
            expected_count += 1
    p = horror.build_plan(_transcript(texts), blueprint, len(texts) * 8, "16:9")
    cues = [e for scene in p["scenes"] for e in scene.get("sfx", [])]
    assert len(cues) == expected_count == 48
    assert {e["query"] for e in cues} == expected_queries
    assert all(e.get("query") and e.get("duration", 0) > 0 for e in cues)
    assert all(float(scene["start"]) <= float(scene["end"]) for scene in p["scenes"])
