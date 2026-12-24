"""Regressions for LLM music-query quality and plan-to-track semantic matching."""
from ytv2 import llm, retrieval


def test_music_query_rejects_unrelated_spiritual_cinematic_track():
    candidate = {
        "id": "mystic-india",
        "title": "Mystic India - Spiritual Mystery Cinematic Instrumental No Copyright Music",
        "description": "Instrumental cinematic score, no vocals, no singing, no lyrics.",
        "tags": ["instrumental", "cinematic", "no vocals"],
    }
    fit = retrieval._music_candidate_compatibility(
        candidate, "dark ambient horror drone instrumental no vocals", "horror"
    )
    assert not fit["eligible"]
    assert "insufficient_planned_music_cue_match" in fit["reasons"]



def test_music_query_requires_exact_planned_texture_not_generic_atmosphere():
    candidate = {
        "id": "gothic-reading",
        "title": "Atmospheric Gothic Horror Reading Music",
        "description": "An eerie instrumental playlist inspired by Gothic Horror fiction; 10 atmospheric soundtracks.",
        "tags": ["horror", "instrumental", "atmospheric", "no vocals"],
    }
    fit = retrieval._music_candidate_compatibility(
        candidate, "dark ambient horror drone subtle", "horror"
    )
    assert not fit["eligible"]
    assert "insufficient_planned_music_cue_match" in fit["reasons"]


def test_music_query_rejects_generic_drone_metal_when_metal_not_requested():
    candidate = {
        "id": "drone-metal",
        "title": "Dark Drone Metal Instrumental - No Vocals",
        "description": "A heavy metal instrumental soundtrack without singing or lyrics.",
        "tags": ["dark", "drone", "metal", "instrumental", "no vocals"],
    }
    fit = retrieval._music_candidate_compatibility(
        candidate, "dark ambient horror drone instrumental no vocals", "horror"
    )
    assert not fit["eligible"]
    assert "genre_mismatch:metal_or_rock" in fit["reasons"]


def test_music_query_accepts_candidate_matching_mood_and_texture():
    candidate = {
        "id": "dark-drone",
        "title": "Dark Ambient Horror Drone - Instrumental No Vocals",
        "description": "Ominous atmospheric soundscape with sustained low drone; no singing or lyrics.",
        "tags": ["dark", "ambient", "horror", "drone", "instrumental", "no vocals"],
    }
    fit = retrieval._music_candidate_compatibility(
        candidate, "dark ambient horror drone instrumental no vocals", "horror"
    )
    assert fit["eligible"], fit["reasons"]
    assert len(fit["matched_cue_groups"]) >= 2


def test_master_plan_prompt_asks_for_short_searchable_music_keywords(monkeypatch):
    captured = {}
    def fake_call(prompt, *args, **kwargs):
        captured["prompt"] = prompt
        return {}, {}
    monkeypatch.setattr(llm, "call", fake_call)
    llm.master_plan({"segments": []}, 57.632, "horror", "9:16", [])
    prompt = captured["prompt"]
    assert "MUSIC QUERY CONTRACT" in prompt
    assert "4-7 plain keywords" in prompt
    assert "dark ambient horror drone instrumental no vocals" in prompt
    assert "spiritual mystery" not in prompt
