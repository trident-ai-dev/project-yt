"""Style-aware audio selection and rejection.

The point of these tests is that the *same* pool of tracks must produce a
*different* winner under a different style, and that material which is simply
wrong for a style is rejected before anything is downloaded. A horror
narration video and a motivational one previously ran through identical search
ladders, identical tag scoring and identical filters.
"""
import re

import pytest

from app.mcp import audio_styles as A
from app.mcp import normalize as norm
from app.mcp import rank as rankmod
from app.pipeline import easing
from app.llm import tables


UI_STYLES = ["cinematic", "documentary", "tech", "nature", "vlog", "moody",
             "horror", "motivation"]


def _ui_buttons():
    import pathlib
    html = pathlib.Path(__file__).resolve().parents[2] / "server/static/index.html"
    return re.findall(r'data-style="([a-z]+)"', html.read_text(encoding="utf-8"))


# ------------------------------------------------------------- consistency

class TestStyleTablesAreAligned:
    """The UI has a fixed set of buttons. Every one of them must resolve in
    all three style tables, otherwise a style silently degrades to cinematic
    pacing or to the neutral audio profile."""

    def test_every_ui_style_has_an_audio_profile(self):
        for s in _ui_buttons():
            assert s in A.STYLE_AUDIO, s

    def test_every_ui_style_has_pacing(self):
        for s in _ui_buttons():
            assert s in easing.STYLE_PACING, s

    def test_every_ui_style_has_a_visual_language(self):
        for s in _ui_buttons():
            assert s in tables.STYLE_LANGUAGE, s

    def test_the_ui_offers_the_styles_the_backend_knows(self):
        assert sorted(_ui_buttons()) == sorted(UI_STYLES)

    def test_every_profile_has_every_key_the_default_declares(self):
        for name, prof in A.STYLE_AUDIO.items():
            assert set(A._DEFAULT) <= set(prof), name


# ---------------------------------------------------------------- profiles

class TestProfileResolution:
    @pytest.mark.parametrize("text,expected", [
        ("horror", "horror"),
        ("scary narration", "horror"),
        ("true crime storytelling", "horror"),
        ("dark horror narration", "horror"),
        ("motivational speech", "motivation"),
        ("self improvement grind", "motivation"),
    ])
    def test_free_text_resolves(self, text, expected):
        """The UI has a free-text box, so most real input is a phrase."""
        assert A.profile_for(text)["style"] == expected

    def test_unknown_style_falls_back_to_neutral_not_empty(self):
        p = A.profile_for("something nobody defined")
        assert p["music_terms"] and p["want"]

    def test_empty_style_is_neutral(self):
        assert A.profile_for("")["style"] == ""
        assert A.profile_for(None)["style"] == ""


class TestLadders:
    def test_horror_never_searches_for_calm(self):
        """The old hardcoded fallback was [[mood], ["cinematic"], ["calm"]],
        so a horror project that missed its first rung went and searched for
        calm ambient music."""
        rungs = A.music_ladder("horror", "mysterious")
        flat = [t for rung in rungs for t in rung]
        assert "calm" not in flat
        assert any("dark" in t or "horror" in t or "tension" in t for t in flat)

    def test_motivation_searches_motivational_vocabulary(self):
        flat = [t for rung in A.music_ladder("motivation", "epic") for t in rung]
        assert "motivational" in flat or "inspiring" in flat

    def test_mood_rung_comes_first(self):
        assert A.music_ladder("horror", "mysterious")[0] == ["mysterious"]

    def test_horror_ambience_is_not_room_tone(self):
        flat = [t for rung in A.ambience_ladder("horror") for t in rung]
        assert flat[0] != "ambience room tone"
        assert any(t in flat for t in ("wind", "insects", "static", "night"))

    def test_sfx_ladder_does_not_degrade_to_whoosh_for_horror(self):
        flat = [t for rung in A.sfx_ladder("horror", ["creak"]) for t in rung]
        assert any(t in flat for t in ("whisper", "heartbeat", "creak", "door"))

    def test_ladders_never_empty(self):
        for s in UI_STYLES + ["", None]:
            assert A.music_ladder(s, "calm")
            assert A.ambience_ladder(s)
            assert A.sfx_ladder(s, ["whoosh"])


# --------------------------------------------------------------- rejection

def _track(cid, title, tags):
    return {"candidate_id": cid, "type": "audio", "category": "music",
            "title": title, "tags": tags, "keywords": [],
            "duration": 180.0, "file_size": 4_300_000,
            "extra": {"sample_rate": 44100}}


POOL = [
    _track("comedy", "Comedy Ukulele Jingle", ["happy", "fun", "comedy"]),
    _track("dark", "Dark Ambient Drone", ["dark", "tension", "eerie", "drone"]),
    _track("uplift", "Uplifting Inspiring Rise", ["uplifting", "epic", "build"]),
    _track("dance", "Upbeat Dance Energy", ["edm", "energetic", "dance"]),
    _track("dread", "Creepy Dread Atmosphere", ["dread", "creepy", "dark"]),
]
REQ = {"min_duration": 2, "max_duration": 600}


class TestStyleRejection:
    def _kept(self, style):
        kept, rejected = norm.technical_filter(
            POOL, dict(REQ, audio_style=style))
        return {c["candidate_id"] for c in kept}, rejected

    def test_horror_rejects_comedy_material_outright(self):
        kept, rejected = self._kept("horror")
        assert "comedy" not in kept
        assert any("wrong genre" in r["reject_reason"] for r in rejected)

    def test_rejection_is_per_style_not_global(self):
        """Comedy/upbeat is a legitimate motivational bed but is disqualifying
        under horror; dread is the reverse. Neither style may reject what the
        other one wants."""
        kept_h, rej_h = self._kept("horror")
        kept_m, rej_m = self._kept("motivation")
        assert "comedy" not in kept_h and "comedy" in kept_m
        assert "dread" in kept_h and "dread" not in kept_m
        assert any("wrong genre" in r["reject_reason"] for r in rej_h)
        assert any("wrong genre" in r["reject_reason"] for r in rej_m)

    def test_dark_is_only_soft_warned_under_motivation(self):
        """'dark' is in motivation's avoid list, not its reject list: a dark
        track is a poor fit, not an unusable one."""
        kept, _ = self._kept("motivation")
        assert "dark" in kept
        soft = [c for c in norm.technical_filter(
            POOL, dict(REQ, audio_style="motivation"))[0]
                if c["candidate_id"] == "dark"][0]
        assert soft["soft_warnings"]

    def test_avoid_tags_are_soft_not_fatal(self):
        """A single incidental tag must not throw away an otherwise good track."""
        kept, rejected = self._kept("horror")
        assert "dance" in kept
        soft = [c for c in norm.technical_filter(
            POOL, dict(REQ, audio_style="horror"))[0]
                if c["candidate_id"] == "dance"][0]
        assert soft["soft_warnings"]

    def test_no_style_rejects_nothing(self):
        """Backwards compatibility: a project with no style behaves as before."""
        kept, rejected = self._kept("")
        assert len(kept) == len(POOL)
        assert not rejected

    def test_rejection_reason_names_the_style_and_the_terms(self):
        _, rejected = self._kept("horror")
        reason = rejected[0]["reject_reason"]
        assert "horror" in reason and "comedy" in reason


# ------------------------------------------------------------------ ranking

class TestStyleChangesTheWinner:
    def _score(self, cand, style):
        sc = {"keywords": [], "visual_subject": "", "style": style,
              "min_duration": 60, "max_duration": 600}
        return rankmod.score_candidate(cand, sc, set(), None,
                                       rankmod.pool_idf(POOL, []))[0]

    def test_dark_drone_wins_under_horror(self):
        by = {c["candidate_id"]: self._score(c, "horror") for c in POOL}
        assert max(by, key=by.get) == "dark"

    def test_uplifting_wins_under_motivation(self):
        by = {c["candidate_id"]: self._score(c, "motivation") for c in POOL}
        assert max(by, key=by.get) == "uplift"

    def test_the_same_pool_orders_differently_per_style(self):
        h = sorted(POOL, key=lambda c: -self._score(c, "horror"))
        m = sorted(POOL, key=lambda c: -self._score(c, "motivation"))
        assert [c["candidate_id"] for c in h] != [c["candidate_id"] for c in m]

    def test_dark_material_scores_lower_under_motivation(self):
        dark = [c for c in POOL if c["candidate_id"] == "dark"][0]
        assert self._score(dark, "motivation") < self._score(dark, "horror")

    def test_reasons_explain_the_style_component(self):
        dark = [c for c in POOL if c["candidate_id"] == "dark"][0]
        sc = {"keywords": [], "visual_subject": "", "style": "horror",
              "min_duration": 60, "max_duration": 600}
        _, why = rankmod.score_candidate(dark, sc, set(), None,
                                         rankmod.pool_idf(POOL, []))
        assert any("style 'horror' fit" in r for r in why)

    def test_off_style_tags_are_reported(self):
        comedy = [c for c in POOL if c["candidate_id"] == "comedy"][0]
        sc = {"keywords": [], "visual_subject": "", "style": "horror",
              "min_duration": 60, "max_duration": 600}
        _, why = rankmod.score_candidate(comedy, sc, set(), None,
                                         rankmod.pool_idf(POOL, []))
        assert any("off-style" in r for r in why)

    def test_attribute_band_still_caps_at_its_weight(self):
        """Style fit shares the 8-point attribute band with bed suitability,
        so the band total must not have grown."""
        best = max(self._score(c, "horror") for c in POOL)
        assert best <= rankmod.W_TOTAL


# ------------------------------------------------------------- tag matching

class TestTagVerdict:
    def test_whole_word_matching(self):
        assert not A._has("darkness-free", "dark")
        assert not A._has("unhappy", "happy")
        assert A._has("a dark room", "dark")

    def test_verdict_precedence(self):
        """A reject tag outranks an avoid tag on the same track."""
        v, terms = A.tag_verdict(_track("x", "Happy Comedy Ukulele", ["edm"]),
                                 "horror")
        assert v == "reject" and "comedy" in terms

    def test_clean_track_has_no_verdict(self):
        v, terms = A.tag_verdict(_track("x", "Dark Ambient Drone", ["drone"]),
                                 "horror")
        assert v == "" and terms == []

    def test_no_style_never_rejects(self):
        v, _ = A.tag_verdict(_track("x", "Comedy Ukulele", ["comedy"]), "")
        assert v == ""


# ------------------------------------------------------------------ regressions


@pytest.fixture
def client(home, monkeypatch):
    """Exercise API validation/storage with real scraper IDs; no synthetic
    media is enabled by this fixture."""
    from fastapi.testclient import TestClient
    from server import main as server_mod
    v2cfg = server_mod._v2.config
    v2home = home / "v2home"
    v2paths = {
        "HOME": v2home,
        "CONFIG": v2home / "config.json",
        "SECRETS": v2home / "secrets.json",
        "PROJECTS": v2home / "projects",
        "UPLOADS": v2home / "uploads",
        "OUTPUTS": v2home / "outputs",
    }
    for name, value in v2paths.items():
        monkeypatch.setattr(v2cfg, name, value)
    cfg = {"limits": {"upload_max_mb": 50},
           "defaults": {"resolutions": {"16:9": "640x360", "9:16": "360x640", "1:1": "360x360"}},
           "scrapers": {"stock": {"enabled": {"universal_stock": True}},
                        "sfx": {"enabled": {"universal_sfx": True}},
                        "music": {"enabled": {"universal_music": True}}},
           "providers": [{"id": "test-provider", "name": "Test", "type": "openai_compatible", "enabled": True}]}
    v2cfg.atomic_json(v2cfg.CONFIG, cfg)
    monkeypatch.setattr(server_mod._v2.pipeline, "start", lambda pid: True)
    app = server_mod.create_app(exit_cb=lambda: None, start_healer=False)
    with TestClient(app) as c:
        yield c


class TestAPIAcceptsEveryUIStyle:
    """Regression: `server/main.py` kept its own hardcoded STYLES list, so
    adding Horror to the UI and to every style table still returned
    HTTP 400 "invalid style" when the button was clicked. STYLES is now
    derived, and this pins the whole chain end to end.
    """

    def test_api_style_list_covers_every_ui_button(self):
        import server.main as srv
        missing = [b for b in _ui_buttons() if b not in srv.STYLES]
        assert not missing, f"UI offers styles the API rejects: {missing}"

    def test_api_style_list_is_derived_not_hardcoded(self):
        import server.main as srv
        from app.pipeline import easing
        assert sorted(srv.STYLES) == sorted(easing.STYLE_PACING)

    @pytest.mark.parametrize("style", ["horror", "motivation"])
    def test_posting_the_style_creates_a_project(self, client, home, style):
        """The real user path: upload audio, pick the style, submit."""
        from tests.conftest import make_narration_wav
        wav = make_narration_wav(str(home / "n.wav"), 1.0)
        with open(wav, "rb") as fh:
            r = client.post("/api/projects",
                            files={"audio": ("n.wav", fh, "audio/wav")},
                            data={"style": style, "aspect": "16:9",
                                  "resolution": "640x360",
                                  "scrapers": "universal_stock,universal_sfx,"
                                              "universal_music",
                                  "providers": "test-provider"})
        assert r.status_code == 200, r.text
        pid = r.json()["id"]
        got = client.get(f"/api/projects/{pid}").json()
        assert got["inputs"]["style"] == style

    def test_an_unknown_style_with_no_custom_text_is_still_rejected(self, client, home):
        """The validator must still reject nonsense — deriving the list must
        not turn it into a no-op."""
        from tests.conftest import make_narration_wav
        wav = make_narration_wav(str(home / "n2.wav"), 1.0)
        with open(wav, "rb") as fh:
            r = client.post("/api/projects",
                            files={"audio": ("n2.wav", fh, "audio/wav")},
                            data={"style": "definitely-not-a-style",
                                  "aspect": "16:9", "resolution": "640x360",
                                  "scrapers": "universal_stock",
                                  "providers": "test-provider"})
        assert r.status_code == 400
        assert "invalid style" in r.text.lower()
