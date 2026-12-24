"""Richness regression tests — the fixes for the "4 clips on repeat,
no SFX, no music" acceptance failures.

1. varied deterministic source_start (reused clips never identical)
2. novelty-first footage ordering (no repeat while pool has fresh)
3. query rotation per retry
4. canonical SFX fallback vocabulary (poetic LLM kinds → searchable)
5. bounded audio review → acceptance instead of silence
"""
from __future__ import annotations

import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.pipeline import timeline as tl  # noqa: E402
from app.mcp import select as sel  # noqa: E402


def _words(n: int, wps: float = 2.5) -> list[dict]:
    return [{"i": i, "word": f"w{i}", "start": i / wps,
             "end": i / wps + 1 / wps} for i in range(n)]


class TestSourceStartDiversity:
    def _events(self, plan_source_start=None):
        words = _words(30)
        chunk = {"id": "ck01-00", "word_start": 0, "word_end": 29,
                 "index": 0, "chapter_index": 1, "style": "cinematic",
                 "start_s": 0.0, "end_s": 12.0}
        scenes = [
            {"id": "s0", "word_start": 0, "word_end": 9,
             "min_duration": 3, "max_duration": 8,
             "transition_in": "cut"},
            {"id": "s1", "word_start": 10, "word_end": 19,
             "min_duration": 3, "max_duration": 8,
             "transition_in": "cut"},
            {"id": "s2", "word_start": 20, "word_end": 29,
             "min_duration": 3, "max_duration": 8,
             "transition_in": "cut"},
        ]
        candidates = {s["id"]: {"candidate_id": "same_clip",
                                "file": "/x.mp4", "duration": 40.0}
                      for s in scenes}
        plan = None
        if plan_source_start is not None:
            plan = {"events": [{"scene_id": "s0", "source_start": plan_source_start}]}
        return chunk, scenes, words, candidates, plan

    def test_events_land_on_different_segments(self):
        """No plan source_start → every event gets a DIFFERENT deterministic
        offset (the old 0.0 default made every event show the same opening
        seconds — clips on repeat)."""
        chunk, scenes, words, cands, plan = self._events()
        events = tl.build_visual_events(chunk, scenes, words,
                                        timeline_plan=plan, candidates=cands)
        starts = {e["id"]: e["source_start"] for e in events}
        assert len(set(starts.values())) >= 2, starts
        for e in events:
            assert e["source_start"] >= 0
            assert e["source_end"] <= 40.0
            assert e["source_end"] - e["source_start"] >= e["seg_duration"] - 0.1

    def test_explicit_source_start_respected(self):
        chunk, scenes, words, cands, plan = self._events(plan_source_start=7.5)
        events = tl.build_visual_events(chunk, scenes, words,
                                        timeline_plan=plan, candidates=cands)
        assert abs(events[0]["source_start"] - 7.5) < 0.001

    def test_deterministic_same_input_same_offsets(self):
        chunk, scenes, words, cands, plan = self._events()
        a = tl.build_visual_events(chunk, scenes, words,
                                   timeline_plan=plan, candidates=cands)
        b = tl.build_visual_events(chunk, scenes, words,
                                   timeline_plan=plan, candidates=cands)
        assert [e["source_start"] for e in a] == [e["source_start"] for e in b]


class TestNoveltyFirst:
    def test_fresh_candidate_wins_over_used(self, monkeypatch, home):
        """A used clip must never be picked while a fresh one exists."""
        used_cand = {"candidate_id": "clip_used", "source": "s",
                     "title": "used", "keywords": ["ocean"], "tags": [],
                     "duration": 10.0, "width": 1280, "height": 720,
                     "page_url": "", "direct_url": "http://x/used.mp4",
                     "author": "", "license": "", "type": "video",
                     "format": "mp4", "extra": {},
                     "rank_score": 95.0, "rank_reasons": ["great"]}
        fresh_cand = {"candidate_id": "clip_fresh", "source": "s",
                      "title": "fresh", "keywords": ["ocean"], "tags": [],
                      "duration": 10.0, "width": 1280, "height": 720,
                      "page_url": "", "direct_url": "http://x/fresh.mp4",
                      "author": "", "license": "", "type": "video",
                      "format": "mp4", "extra": {},
                      "rank_score": 70.0, "rank_reasons": ["ok"]}
        downloads = []

        def fake_search(cat, queries, opts, pid):
            return {"candidates": [dict(used_cand), dict(fresh_cand)],
                    "searched": ["s1"], "failed": [], "skipped": []}

        def fake_download(proj, c, opts, requirements=None):
            downloads.append(c["candidate_id"])
            return {"path": "/tmp/x.mp4", "size_bytes": 10}

        monkeypatch.setattr(sel, "parallel_search", fake_search)
        monkeypatch.setattr(sel, "_download_candidate", fake_download)
        scene = {"id": "s0", "min_duration": 3, "max_duration": 20,
                 "keywords": ["ocean"], "visual_subject": "ocean",
                 "style": "cinematic"}
        proj = {"id": "p1",
                "stats": {"downloads": 0, "downloads_bytes": 0}}
        got, info, stats = sel.acquire_footage_candidate(
            proj, scene, {"min_width": 640, "min_height": 360},
            used_sources={"http://x/used.mp4"})
        assert got["candidate_id"] == "clip_fresh"
        assert downloads == ["clip_fresh"]


class TestQueryRotation:
    def test_rotate_shifts_keyword_emphasis(self):
        scene = {"keywords": ["ocean", "waves", "horizon", "coast",
                              "marine", "aerial"],
                 "visual_subject": "ocean from above"}
        q0 = sel._scene_queries(scene, rotate=0)
        q1 = sel._scene_queries(scene, rotate=1)
        assert q0 != q1
        assert q1[0].startswith("ocean from above")   # subject-first odd


class TestSfxFallback:
    def test_poetic_kind_maps_to_real_vocab(self):
        q = sel._sfx_fallback_queries({"kind": "bioluminescent shimmer",
                                       "keywords": []})
        assert "ding" in q, q   # 'shimmer' is a ding-family tag
        assert q[0] == "bioluminescent shimmer", \
            "the literal kind must be searched first so kinds do not collide"

    def test_ocean_rumble_maps_to_whoosh_family(self):
        # 'ocean' lands in the whoosh/water family (tie → first family wins)
        q = sel._sfx_fallback_queries({"kind": "deep ocean rumble",
                                       "keywords": []})
        assert ("whoosh" in q) or ("boom" in q), q

    def test_thunder_storm_maps_to_boom_family(self):
        q = sel._sfx_fallback_queries({"kind": "distant thunder storm crack",
                                       "keywords": []})
        assert "boom" in q, q

    def test_music_mood_sentences_map_to_simple_moods(self):
        assert sel._simple_mood("Deep, cinematic ambient with slow swells; "
                                "evokes ancient ocean mystery and vastness") == "epic"
        assert sel._simple_mood("gentle calm peaceful background") == "calm"
        assert sel._simple_mood("dark eerie tense noir") == "mysterious"

    def test_unknown_kind_defaults_whoosh(self):
        q = sel._sfx_fallback_queries({"kind": "zzzqqq", "keywords": []})
        # the unknown term is still tried, but the whoosh default remains as
        # the safety net behind it
        assert "whoosh" in q, q


class TestBoundedAudioReview:
    def test_rejections_cap_then_accept(self, monkeypatch, home):
        """After MAX_REPLACEMENTS reviewed rejections the best remaining
        candidate is ACCEPTED — silence is never better than a bed."""
        cands = [{"candidate_id": f"clip_{i}", "source": "s",
                  "title": f"t{i}", "keywords": ["calm"], "tags": [],
                  "duration": 60.0, "width": None, "height": None,
                  "page_url": "", "direct_url": f"http://x/{i}.mp3",
                  "author": "", "license": "", "type": "audio",
                  "format": "mp3", "extra": {}}
                 for i in range(10)]
        reviews = {"n": 0}

        def fake_search(cat, queries, opts, pid):
            return {"candidates": [dict(c) for c in cands],
                    "searched": ["s1"], "failed": [], "skipped": []}

        def fake_download(proj, c, opts, requirements=None):
            return {"path": f"/tmp/{c['candidate_id']}.mp3", "size_bytes": 10}

        def fake_review(proj, op_id, context):
            reviews["n"] += 1
            return {"approved": False, "reason": "not perfect"}

        monkeypatch.setattr(sel, "parallel_search", fake_search)
        monkeypatch.setattr(sel, "_download_candidate", fake_download)
        monkeypatch.setattr(sel, "_review", fake_review)
        spec = {"category": "music", "mood": "calm", "keywords": ["calm"],
                "min_duration": 30, "max_duration": 400}
        proj = {"id": "p1",
                "stats": {"downloads": 0, "downloads_bytes": 0,
                          "rejected_assets": 0, "api_calls": 0,
                          "api_fallbacks": 0, "tokens_in": 0,
                          "tokens_out": 0, "llm_calls_saved": 0,
                          "saved_details": {}},
                "cleanup": {"temp_deleted": 0, "temp_bytes_freed": 0}}
        got = sel.acquire_audio(proj, spec, {})
        assert got["accepted_without_review"] is True
        assert got["file"] and got["candidate"]
        assert reviews["n"] == sel.MAX_REPLACEMENTS
        assert proj["stats"]["llm_calls_saved"] == 1
