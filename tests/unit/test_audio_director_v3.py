from ytv2 import audio_director as ad


def test_style_profile_horror():
    p = ad.style_profile("horror")
    assert p["sfx_min_gap"] == 0.28
    assert p["music_floor_db"] <= -40


def test_bounded_tension_preserves_endpoints():
    src = [{"t": float(i), "tension": i / 100} for i in range(101)]
    out = ad.bounded_tension(src, [{"start": 0, "end": 100}], max_points=24)
    assert len(out) <= 24
    assert out[0]["t"] == 0.0
    assert out[-1]["t"] == 100.0


def test_code_generated_scene_silence_does_not_override_blueprint_music():
    tension = [{"t": 0.0, "tension": 0.8}, {"t": 4.0, "tension": 0.8}]
    scenes = [{"start": 0.0, "end": 5.0,
               "horror": {"tension": 0.8, "music_enabled": False}}]
    out = ad.music_gain_curve(
        tension, ad.style_profile("horror"), {"flatness": 0.1, "flux": 0.1, "centroid_hz": 400},
        [], scenes
    )
    assert all(x["gain_db"] > -70 for x in out)


def test_spectral_overlap_bounded():
    a = {"centroid_hz": 1400, "flatness": 0.06}
    b = {"centroid_hz": 440, "flatness": 0.01}
    v = ad.spectral_overlap(a, b)
    assert 0.0 <= v <= 1.0


def test_sfx_physics_is_bounded():
    e = ad.event_physics(
        {"role": "threat_cue", "query": "left door", "asset_roughness": 0.9},
        {"horror": {"tension": 0.9}},
        "horror",
    )
    assert -18.0 <= e["physics_gain_db"] <= -8.0
    assert -1.0 <= e["pan"] <= 1.0
    assert 5000 <= e["high_cut_hz"] <= 19000


def test_legacy_refractory_helper_preserves_all_blueprint_cues():
    events = [
        {"start": 1.00, "role": "micro_foley"},
        {"start": 1.10, "role": "micro_foley"},
        {"start": 1.40, "role": "threat_cue"},
    ]
    out = ad.apply_refractory(events, 0.28)
    assert len(out) == 3
    assert [x["start"] for x in out] == [1.00, 1.10, 1.40]


def test_music_expression_is_bounded():
    pts = [{"t": float(i), "gain_db": -15.0, "tension": 0.5} for i in range(24)]
    expr = ad.music_expression(pts)
    assert expr.count("between(") == 24


def test_audio_plan_objective():
    assert ad.ANALYZER_VERSION.startswith("audio-director-3.")
    assert ad.STYLE_PROFILES["horror"]["roughness_max"] > 0.5

def test_music_spectral_fit_is_used_by_selector(monkeypatch):
    from ytv2 import media
    cands = [
        {"id": "semantic", "title": "dark horror drone instrumental",
         "duration": 200, "retrieval_score": 100, "audio_fit_score": 0.1},
        {"id": "spectral", "title": "dark horror drone instrumental",
         "duration": 200, "retrieval_score": 99, "audio_fit_score": 3.0},
    ]
    chosen = media.choose_audio(cands, 120, set(), music=True, style="horror")
    assert chosen["id"] == "spectral"


def test_extreme_spectral_overlap_is_warning_not_timeline_blocker():
    plan = {
        "spectral_overlap": 0.99,
        "music_points": [{"t": 0.0, "gain_db": -23.0}, {"t": 10.0, "gain_db": -23.0}],
        "sfx_events": [],
        "analysis_warnings": [],
    }
    result = ad.validate(plan, 10.0)
    assert result["pass"] is True
    assert result["issues"] == []
    assert any("high music/narration spectral overlap" in x for x in plan["analysis_warnings"])
