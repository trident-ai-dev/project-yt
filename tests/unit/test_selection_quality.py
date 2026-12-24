"""Selection-quality defects found by tracing the clip and audio flows.

Both are ranking-model bugs: nothing crashed, the pipeline just chose worse
assets than its own scoring model intended.
"""

from app.mcp import rank as rankmod


class TestAudioDurationModel:
    """B1: acquire_audio ranked music with the FOOTAGE duration model.

    scene_like omitted min/max_duration, so score_candidate defaulted to
    lo=3/hi=20s and applied the long-clip penalty to every real song.
    """

    def _score(self, dur, bounds=None):
        scene_like = {"keywords": ["epic"], "visual_subject": "epic",
                      "style": "cinematic"}
        if bounds:
            scene_like.update(bounds)
        c = {"candidate_id": "c%d" % dur, "title": "Epic Cinematic Score",
             "keywords": ["epic"], "tags": ["cinematic"],
             "duration": float(dur), "width": 0}
        s, _ = rankmod.score_candidate(c, scene_like, set(), None)
        return s

    def test_without_bounds_a_short_snippet_wins(self):
        """Documents the defect: the old scene_like preferred 15s over 180s."""
        assert self._score(15) > self._score(180)

    def test_with_bounds_in_range_tracks_win(self):
        b = {"min_duration": 60.0, "max_duration": 600.0}
        assert self._score(180, b) > self._score(15, b)
        assert self._score(120, b) > self._score(30, b)

    def test_acquire_audio_passes_the_bounds_through(self):
        """The actual fix: scene_like must carry the spec's duration bounds."""
        import inspect
        from app.mcp import select
        src = inspect.getsource(select.acquire_audio)
        i = src.index("scene_like = {")
        block = src[i:src.index("}", src.index('"style"', i)) + 1]
        assert "min_duration" in block and "max_duration" in block, (
            "scene_like must carry duration bounds or music is ranked as video")


class TestIntentBand:
    """B2: the intent band was documented as 12 but could only award 4."""

    def _score(self, title):
        sc = {"keywords": ["ocean"], "visual_subject": "ocean",
              "style": "cinematic",
              "intent": "slow drifting wide underwater coral reef",
              "min_duration": 3, "max_duration": 20}
        c = {"candidate_id": title, "title": title, "keywords": [], "tags": [],
             "duration": 10.0, "width": 1920}
        return rankmod.score_candidate(c, sc, set(), None)

    def test_multiple_intent_tokens_are_all_counted(self):
        _, why = self._score("Underwater coral reef drifting")
        hits = [w for w in why if w.startswith("intent token")]
        assert len(hits) == 3, hits

    def test_the_band_reaches_its_documented_weight(self):
        """3 tokens x 4 = 12, versus 4 when the loop broke on the first hit."""
        many, _ = self._score("Underwater coral reef drifting")
        one, _ = self._score("Coral reef")
        # 'Coral reef' matches 2 tokens; the delta must reflect >1 token counted
        assert many > one

    def test_capped_at_three_tokens(self):
        sc = {"keywords": [], "visual_subject": "", "style": "",
              "intent": "alpha beta gamma delta epsilon",
              "min_duration": 3, "max_duration": 20}
        c = {"candidate_id": "x", "title": "alpha beta gamma delta epsilon",
             "keywords": [], "tags": [], "duration": 10.0, "width": 0}
        s, why = rankmod.score_candidate(c, sc, set(), None)
        assert len([w for w in why if w.startswith("intent token")]) == 3
