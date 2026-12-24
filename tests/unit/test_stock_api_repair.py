from __future__ import annotations

from ytv2 import media, media_apis
from ytv2.visual_verify import _empty_scene_required


def _pexels_candidate(title: str) -> dict:
    return {
        "id": "pexels:test-27778065",
        "source": "pexels",
        "scraper_id": "media_api_pexels",
        "title": title,
        "description": "Photographer: test",
        "tags": [],
        "keywords": ["empty train seat cushion sinking invisible weight POV"],
        "url": "https://videos.pexels.com/video-files/test.mp4",
        "direct_url": "https://videos.pexels.com/video-files/test.mp4",
        "page_url": "https://www.pexels.com/video/the-seats-on-a-train-are-empty-and-have-the-word-liner-on-them-27778065/",
        "duration": 9.0,
        "width": 3840,
        "height": 2160,
        "license": "Pexels License",
        "license_url": "https://www.pexels.com/license/",
    }


def test_pexels_adapter_uses_real_title_and_never_echoes_query_as_tags(monkeypatch):
    payload = {
        "videos": [{
            "id": 27778065,
            "url": "https://www.pexels.com/video/the-seats-on-a-train-are-empty-and-have-the-word-liner-on-them-27778065/",
            "user": {"id": 1, "name": "Test Photographer"},
            "video_files": [{
                "link": "https://videos.pexels.com/video-files/test.mp4",
                "file_type": "video/mp4",
                "width": 3840,
                "height": 2160,
                "quality": "uhd",
            }],
        }]
    }
    monkeypatch.setattr(media_apis, "_request_json", lambda *a, **k: (payload, "media_api.pexels.1"))
    rows = media_apis._pexels("empty train seat cushion sinking invisible weight POV", 10)
    assert len(rows) == 1
    assert rows[0]["title"] == "The Seats On A Train Are Empty And Have The Word Liner On Them"
    assert rows[0]["tags"] == []
    assert rows[0]["keywords"] == []
    assert rows[0]["search_query"] == "empty train seat cushion sinking invisible weight POV"


def test_train_story_queries_normalize_to_stock_searchable_visible_plates():
    cases = {
        "empty train seat cushion sinking invisible weight POV": "empty train seat",
        "little girl feet dangling train seat stopping swing closeup": "girl sitting on a train seat",
        "POV train passenger looking sideways girl whispering warning": "girl sitting on a train seat",
        "train passengers running exiting doors panic motion blur": "train doors",
        "second wet handprint appearing beside first train seat": "hand pressing into a train seat cushion",
        "wet handprint appearing train seat cushion closeup horror": "hand pressing into a train seat cushion",
        "girl mouthing words silent warning train doorway POV": "girl in a train doorway",
    }
    for query, expected in cases.items():
        assert media.video_search_intent(query, story_context="Ghost Train Encounter") == expected


def test_handprint_scene_still_search_uses_train_upholstery_not_glass():
    from ytv2.pipeline import _visual_image_recovery_queries, _vision_scene_target
    query = "second wet handprint appearing beside first train seat"
    rows = _visual_image_recovery_queries(query)
    normalized_rows = _visual_image_recovery_queries("hand pressing into a train seat cushion")
    target = _vision_scene_target({"query": query, "story_title": "Ghost Train Encounter"})
    assert rows and normalized_rows
    assert target == "hand pressing into a train seat cushion"
    assert all("train seat" in value and "hand" in value for value in rows + normalized_rows)
    assert all("glass" not in value and "window" not in value for value in rows + normalized_rows)


def test_story_context_supplies_train_setting_for_ear_reveal_only_when_available():
    query = "POV ear closeup invisible presence whispering horror"
    assert "train" not in media.video_search_intent(query)
    assert media.video_search_intent(query, story_context="Ghost Train Encounter") == "close up of a person's ear"


def test_empty_seat_does_not_trigger_entire_empty_scene_policy():
    assert _empty_scene_required("empty train seat") is False
    assert _empty_scene_required("empty train seats") is False
    assert _empty_scene_required("empty bedroom at night no people") is True


def test_empty_train_seat_metadata_match_is_recovered_but_wrong_scene_is_rejected():
    query = "empty train seat cushion sinking invisible weight POV"
    candidate = _pexels_candidate(
        "The Seats On A Train Are Empty And Have The Word Liner On Them"
    )
    assert media.video_candidate_matches_query(
        query, candidate, story_context="Ghost Train Encounter"
    )
    unrelated = _pexels_candidate("Ocean Waves And A Beach At Sunset")
    assert not media.video_candidate_matches_query(
        query, unrelated, story_context="Ghost Train Encounter"
    )


def test_visual_anchor_groups_contain_transit_and_seat_families():
    train = {"id": "pexels:train", "source": "pexels",
             "title": "Empty Train Seats In A Subway Carriage",
             "tags": [], "width": 3840, "height": 2160}
    assert media.video_candidate_matches_query("empty train seat", train)


def test_bounded_video_api_search_fans_out_visible_core_and_original_prompt(monkeypatch):
    from ytv2 import retrieval

    queries = []
    ranked_queries = []

    def fake_search(query, kind, **kwargs):
        queries.append((query, kind))
        return [{
            "id": f"pexels:{len(queries)}",
            "source": "pexels",
            "title": "Empty train seats inside a subway carriage",
            "tags": ["train", "subway", "seat"],
            "duration": 12,
            "width": 1920,
            "height": 1080,
            "url": f"https://videos.pexels.com/video-files/{len(queries)}.mp4",
        }]

    def fake_rank(rows, query, kind, style, directive, used):
        ranked_queries.append(query)
        return rows

    monkeypatch.setattr(retrieval, "_search_variant", fake_search)
    monkeypatch.setattr(retrieval, "_rank_rows", fake_rank)
    result = retrieval.search_bounded(
        "empty train seat cushion sinking invisible weight POV",
        "video",
        style="horror",
        directive={"story_title": "Ghost Train Encounter"},
        budget_s=3.0,
    )
    searched = {query for query, kind in queries if kind == "video"}
    assert "empty train seat" in searched
    assert "empty train seat cushion sinking invisible weight POV" in searched
    assert len(searched) == 2
    assert ranked_queries == ["empty train seat"]
    assert len(result) == 2


def test_public_video_director_uses_same_visible_core_fanout(monkeypatch):
    from ytv2 import retrieval

    queries = []
    ranked_queries = []

    def fake_search(query, kind, **kwargs):
        queries.append(query)
        return [{
            "id": f"pixabay:{len(queries)}:{index}",
            "source": "pixabay",
            "title": "Girl sitting on a train seat",
            "tags": ["girl", "train", "seat"],
            "duration": 10,
            "width": 1920,
            "height": 1080,
            "url": f"https://cdn.pixabay.com/video/{len(queries)}-{index}.mp4",
        } for index in range(5)]

    def fake_rank(rows, query, kind, style, directive, used):
        ranked_queries.append(query)
        return rows

    monkeypatch.setattr(retrieval, "_search_variant", fake_search)
    monkeypatch.setattr(retrieval, "_rank_rows", fake_rank)
    result = retrieval.RetrievalDirector().search(
        "little girl feet dangling train seat stopping swing closeup",
        "video",
        style="horror",
        directive={"story_title": "Ghost Train Encounter"},
    )
    assert "girl sitting on a train seat" in queries
    assert "little girl feet dangling train seat stopping swing closeup" in queries
    assert ranked_queries == ["girl sitting on a train seat"]
    assert len(result) == 10


def test_stock_resolution_is_not_an_eligibility_gate_anymore():
    assert media.video_resolution_eligible(1280, 720)
    assert media.video_resolution_eligible(720, 1280)
    assert media.video_resolution_eligible(640, 1280)
    assert media.video_resolution_eligible(320, 240)
    assert media_apis._video_resolution_eligible(320, 240)


def test_visual_qc_reconciles_reject_label_when_four_of_five_frames_match(tmp_path, monkeypatch):
    import json
    from ytv2 import visual_verify

    clip = tmp_path / "real-train-seat.mp4"
    clip.write_bytes(b"x" * 30000)
    answer = {
        "decision": "reject",
        "confidence": 0.95,
        "visible_scene": "A close-up view of green train seats inside a train car.",
        "frame_summaries": [f"Train seats and train interior visible in frame {i}" for i in range(1, 6)],
        "matching_frame_indices": [1, 2, 3, 4],
        "any_people_visible": False,
        "core_subject_match": True,
        "setting_match": True,
        "action_match": True,
        "supported_requirements": ["train seat", "train interior"],
        "missing_requirements": [],
        "contradictions": [],
        "recommended_use": "Train-seat detail insert",
        "reason": "Both core subject and setting match in all frames.",
    }

    class FakeResponse:
        ok = True
        text = ""
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": json.dumps(answer)}}]}

    captured = {}
    monkeypatch.setattr(visual_verify, "get_secret", lambda _name: "test-token")
    monkeypatch.setattr(visual_verify, "_sample_frames", lambda _path: ["frame"] * 5)
    def fake_post(*args, **kwargs):
        captured.update(kwargs.get("json") or {})
        return FakeResponse()
    monkeypatch.setattr(visual_verify.requests, "post", fake_post)
    result = visual_verify.verify_video_scene(
        clip, "second wet handprint appearing beside first train seat",
        candidate={"_ytv2_story_title": "Ghost Train Encounter"}, force=True,
    )
    assert result["decision"] == "pass"
    assert result["matching_frame_count"] == 4
    assert result["core_subject_match"] is True
    assert result["setting_match"] is True
    assert captured["stream"] is False
    assert captured["chat_template_kwargs"]["enable_thinking"] is False
    assert captured["response_format"]["type"] == "json_schema"
    assert captured["max_tokens"] >= 2000


def test_visual_qc_does_not_reconcile_strong_reject_when_contradiction_exists(tmp_path, monkeypatch):
    import json
    from ytv2 import visual_verify

    clip = tmp_path / "wrong-scene.mp4"
    clip.write_bytes(b"x" * 30000)
    answer = {
        "decision": "reject",
        "confidence": 0.95,
        "visible_scene": "Ocean waves at a beach.",
        "frame_summaries": [f"Ocean and waves in frame {i}" for i in range(1, 6)],
        "matching_frame_indices": [1, 2, 3, 4, 5],
        "any_people_visible": False,
        "core_subject_match": True,
        "setting_match": True,
        "action_match": True,
        "supported_requirements": [],
        "missing_requirements": [],
        "contradictions": ["The visible location is an ocean beach, not a train."],
        "reason": "The visible clip contradicts the required train setting.",
    }

    class FakeResponse:
        ok = True
        text = ""
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": json.dumps(answer)}}]}

    monkeypatch.setattr(visual_verify, "get_secret", lambda _name: "test-token")
    monkeypatch.setattr(visual_verify, "_sample_frames", lambda _path: ["frame"] * 5)
    monkeypatch.setattr(visual_verify.requests, "post", lambda *a, **k: FakeResponse())
    result = visual_verify.verify_video_scene(
        clip, "empty train seat", candidate={"_ytv2_story_title":"Ghost Train Encounter"}, force=True,
    )
    assert result["decision"] == "reject"
    assert result["contradictions"]


def test_close_up_is_a_camera_shot_not_a_required_physical_close_action():
    from ytv2.visual_verify import _core_action_required
    assert _core_action_required("close up of a train seat") is False
    assert _core_action_required("close-up of a person's ear") is False
    assert _core_action_required("train doors closing at a station") is True
    assert _core_action_required("a passenger opening the train door") is True
    assert _core_action_required("hand pressing into a train seat cushion") is True
    assert _core_action_required("wet handprint appearing on a train seat cushion") is True


def test_stock_scene_verification_uses_nemotron_35_super_vl():
    from ytv2 import visual_verify
    assert visual_verify.MODEL == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert visual_verify._SAMPLE_RATIOS == (0.10, 0.30, 0.50, 0.70, 0.90)


def test_nemotron_parser_reads_json_from_reasoning_content_when_content_is_empty():
    import json
    from ytv2.visual_verify import _answer_json
    expected = {"decision": "pass", "confidence": 0.9}
    assert _answer_json({"content": "", "reasoning_content": json.dumps(expected)}) == expected


def test_nemotron_parser_handles_json_object_content_directly():
    from ytv2.visual_verify import _answer_json
    expected = {"decision": "reject", "confidence": 0.99}
    assert _answer_json({"content": expected}) == expected
