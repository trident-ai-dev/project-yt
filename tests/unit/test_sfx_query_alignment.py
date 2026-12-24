"""Regression tests for concise SFX queries, source-preserving recovery, and uniqueness."""
from ytv2 import audio_policy, llm, media, retrieval


def test_master_plan_prompt_has_concrete_searchable_sfx_contract(monkeypatch):
    captured = {}
    def fake_call(prompt, *args, **kwargs):
        captured["prompt"] = prompt
        return {}, {}
    monkeypatch.setattr(llm, "call", fake_call)
    llm.master_plan({"segments": []}, 57.632, "horror", "9:16", [])
    prompt = captured["prompt"]
    assert "SFX QUERY CONTRACT" in prompt
    assert "3-6 common searchable keywords" in prompt
    assert "wooden door knock three times" in prompt
    assert "SFX MUST BE SPARSE, EVENT-LED AND STORY-SPECIFIC" in prompt
    assert "Long stretches with ZERO SFX are expected and correct" in prompt
    assert "hand print pressing outward" not in prompt


def test_repair_prompt_has_the_same_sfx_contract(monkeypatch):
    captured = {}
    def fake_call(prompt, *args, **kwargs):
        captured["prompt"] = prompt
        return {}, {}
    monkeypatch.setattr(llm, "call", fake_call)
    llm.repair_plan({}, {"segments": []}, 57.632, "horror", "9:16", [], validation_error="test")
    prompt = captured["prompt"]
    assert "SFX QUERY CONTRACT" in prompt
    assert "Never reuse one asset to fill distinct SFX slots" in prompt


def test_tree_knock_variants_do_not_fall_back_to_door_knock():
    variants = retrieval._sfx_query_variants("multiple trees knocking rhythmically")
    assert variants[0] == "multiple trees knocking rhythmically"
    assert any("tree trunk" in q and "knock" in q for q in variants)
    assert not any("wooden door" in q or "hollow wooden wall" in q for q in variants)


def test_door_knock_cannot_match_named_tree_knock():
    door = {"id": "door", "title": "Hollow Wood Door Knock / Knuckle",
            "description": "Hollow wooden door knock recording", "tags": ["door", "wood", "knock"]}
    assert retrieval._sfx_match_score(door, "multiple trees knocking rhythmically") < 0.75
    assert not media.sfx_candidate_matches_query("deep wooden tree trunk knocking sound effect", door)
    # Even target-scoped provenance from broad "knock on wood" recovery cannot
    # override the originally requested physical source.
    door["retrieval_recovery_target_query"] = "deep wooden tree trunk knocking sound effect"
    door["retrieval_recovery_query"] = "knock on wood sound effect"
    door["keywords"] = ["deep wooden tree trunk knocking sound effect"]  # injected search terms are not source proof
    assert "tree_sound_requested_but_source_has_no_tree_metadata" in audio_policy.sfx_candidate_mismatch(
        "deep wooden tree trunk knocking sound effect", door
    )
    assert not media.sfx_candidate_matches_query("deep wooden tree trunk knocking sound effect", door)


def test_tree_crack_query_requires_tree_source_and_crack_or_creak_event():
    door = {"id": "door", "title": "Wooden Door Creak Sound Effect",
            "description": "Old wooden door creaks slowly", "tags": ["door", "creak"]}
    tree = {"id": "tree", "title": "Tree Trunk Creaking and Bark Cracking Sound Effect",
            "description": "Real recording of a tree trunk creaking and cracking", "tags": ["tree", "bark", "cracking"]}
    query = "tree bark cracking pressing outward"
    assert retrieval._sfx_match_score(door, query) < 0.75
    assert retrieval._sfx_match_score(tree, query) >= 0.75


def test_used_sfx_source_is_not_reselected_for_another_cue():
    candidate = {"id": "knock1", "candidate_id": "knock1", "source": "ytsearch",
                "title": "Wooden Door Knock Three Times Sound Effect",
                "description": "Real wooden door knocks three times", "tags": ["wood", "door", "knock"],
                "duration": 10.0, "url": "https://example.invalid/knock1"}
    assert media.choose_audio([candidate], 0.8, set(), requested_query="wood knock three times") is candidate
    assert media.choose_audio([candidate], 0.8, {"knock1"}, allow_reuse=True,
                              requested_query="wood knock three times") is None
