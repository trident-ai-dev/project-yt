"""Schema normalization + weak-model robustness tests.

Found on the phone: with a VALID API key, projects died with
"output failed schema validation after retries".  Real models emit
near-misses — numbers as strings, "Fade In" instead of "fade",
"approved": "true", null for optional fields, one line over maxLength,
missing fields the pipeline has defaults for.  Strict rejection wasted
2 retries per op; weak models looped until the project failed.

normalize() fixes the obvious cases client-side and RECORDS every
change (no wasted API calls, honest via the logged changes).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.llm import schemas  # noqa: E402


def _check(schema_id: str, value: dict) -> tuple[dict, list[str]]:
    schema = schemas.SCHEMAS[schema_id]
    changes: list[str] = []
    out = schemas.normalize(value, schema, schema_id=schema_id,
                            changes=changes)
    errs = schemas.validate(out, schema)
    return out, changes, errs


class TestNormalizeNearMisses:
    def test_global_blueprint_realistic_output(self):
        """String numbers, null mood, missing shot_types, extra field."""
        weak = {
            "project_title": "Rise of the Machines",
            "style": "cinematic",
            "visual_language": {
                "mood": None,
                # shot_types missing entirely (required in schema)
            },
            "chapter_arc": [
                {"chapter": "1", "title": "Intro",
                 "start_s": "0", "end_s": "12.5",
                 "keywords": ["city", "night"]},
            ],
            "global_notes": "x" * 5000,          # over maxLength
            "extra_model_field": "ignored",      # additionalProperties ok
        }
        out, changes, errs = _check("global_blueprint", weak)
        assert errs == [], errs
        assert out["visual_language"]["mood"] == "cinematic"    # null dropped + filled
        assert out["visual_language"]["shot_types"] == ["wide", "medium", "close"]
        assert out["chapter_arc"][0]["chapter"] == 1            # "1" → 1
        assert out["chapter_arc"][0]["start_s"] == 0.0          # "0" → 0.0
        assert out["chapter_arc"][0]["end_s"] == 12.5
        assert len(out["global_notes"]) == 1200                 # truncated
        assert any("coerced" in c for c in changes)
        assert any("filled default" in c for c in changes)
        assert any("truncated" in c for c in changes)

    def test_chunk_planning_enum_and_number_coercion(self):
        weak = {
            "chunk_id": "ck01-00",
            "theme": "city at night",
            "scenes": [
                {"index": 0, "intent": "show the skyline",
                 "keywords": ["city", "skyline"],
                 "transition_in": "Fade In",
                 "min_duration": "4", "max_duration": "10",
                 "word_start": 0.0, "word_end": 12.0},
            ],
        }
        out, changes, errs = _check("chunk_planning", weak)
        assert errs == [], errs
        assert out["scenes"][0]["transition_in"] == "fade"
        assert out["scenes"][0]["min_duration"] == 4.0
        assert out["scenes"][0]["word_start"] == 0
        assert any("mapped" in c for c in changes)

    def test_audio_planning_defaults_and_bool_strings(self):
        weak = {
            # music/sfx/ambience/notes all omitted — pipeline has defaults
        }
        out, changes, errs = _check("audio_planning", weak)
        assert errs == [], errs
        assert out["music"] == {"use": False}
        assert out["sfx"] == []
        assert out["ambience"] == {"use": False}
        assert out["notes"] == ""

    def test_audio_planning_bool_and_timing_aliases(self):
        weak = {
            "music": {"use": "true", "mood": "epic", "volume": "0.2",
                      "duck": "no", "fade_in": 2, "fade_out": 3,
                      "keep_track": "yes"},
            "sfx": [{"kind": "whoosh", "word_start": 5, "word_end": 5,
                     "volume": 0.5, "timing": "at start"}],
            "ambience": {"use": "false", "mood": None},
            "notes": "",
        }
        out, changes, errs = _check("audio_planning", weak)
        assert errs == [], errs
        assert out["music"]["use"] is True
        assert out["music"]["duck"] is False
        assert out["music"]["keep_track"] is True
        assert out["music"]["volume"] == 0.2
        assert out["sfx"][0]["timing"] == "at_word_start"
        assert "ambience" in out and out["ambience"]["use"] is False
        assert any("coerced" in c for c in changes)

    def test_review_ops_bool_and_scope_aliases(self):
        weak = {
            "approved": "true",
            "replacement": {"needed": "false",
                            "prefer_keywords": ["space"]},
        }
        out, _, errs = _check("footage_review", weak)
        assert errs == [], errs
        assert out["approved"] is True
        assert out["replacement"]["needed"] is False

        weak_qc = {"pass": "yes",
                   "issues": [{"scope": "sound", "severity": "major",
                               "detail": "music too loud",
                               "recommended_action": "lower music volume"}]}
        out2, _, errs2 = _check("chunk_review", weak_qc)
        assert errs2 == [], errs2
        assert out2["pass"] is True
        assert out2["issues"][0]["scope"] == "audio"
        assert out2["issues"][0]["severity"] == "high"

    def test_sync_review_action_alias(self):
        weak = {"approved": False,
                "repairs": [{"event_id": "e1", "action": "re-clip",
                             "reason": "wrong clip"}]}
        out, _, errs = _check("sync_review", weak)
        assert errs == [], errs
        assert out["repairs"][0]["action"] == "reclip"

    def test_null_optional_dropped_not_rejected(self):
        weak = {"project_title": "T", "style": None, "tone": None,
                "visual_language": {"mood": "calm",
                                    "shot_types": ["wide"],
                                    "palette": None,
                                    "pacing": None},
                "chapter_arc": [{"chapter": 1, "title": "One",
                                 "start_s": 0, "end_s": 5}],
                "global_notes": ""}
        out, changes, errs = _check("global_blueprint", weak)
        assert errs == [], errs
        assert out["style"] == "cinematic"     # required + safe default
        assert "tone" not in out               # null optional dropped
        assert "palette" not in out["visual_language"]
        assert any("filled default" in c for c in changes)
        assert any("dropped null optional" in c for c in changes)


class TestNormalizeStrictnessPreserved:
    def test_truly_invalid_still_fails(self):
        """Missing chapter_arc (the one thing the pipeline really needs)
        must still fail validation — normalization never invents content."""
        weak = {"project_title": "T", "style": "cinematic",
                "visual_language": {"mood": "calm", "shot_types": ["wide"]},
                "global_notes": ""}
        _, _, errs = _check("global_blueprint", weak)
        assert any("chapter_arc" in e for e in errs)

    def test_unknown_enum_value_still_fails(self):
        weak = {"chunk_id": "ck", "theme": "t",
                "scenes": [{"index": 0, "intent": "i", "keywords": ["k"],
                            "transition_in": "sparkle_wipe"}]}
        _, _, errs = _check("chunk_planning", weak)
        assert any("transition_in" in e for e in errs)

    def test_negative_duration_still_fails(self):
        weak = {"chunk_id": "ck", "theme": "t",
                "scenes": [{"index": 0, "intent": "i", "keywords": ["k"],
                            "min_duration": -3}]}
        _, _, errs = _check("chunk_planning", weak)
        assert any("minimum" in e for e in errs)


class TestManagerUsesNormalization:
    def test_weak_output_succeeds_in_one_call(self, home, monkeypatch):
        """A near-miss output must NOT trigger retries: normalize fixes it
        client-side, one API call total (no wasted calls)."""
        from app.llm import adapters
        from app.llm.manager import LLMManager

        m = LLMManager()
        pid = "p-weak-01"
        m.upsert_provider({"name": "Weak", "type": "mock",
                           "id": pid, "priority": 10,
                           "models": ["mock-model-1"],
                           "default_model": "mock-model-1"})
        calls = {"n": 0}

        def weak_handler(messages, params):
            calls["n"] += 1
            weak = {
                "project_title": "Test",
                "style": "cinematic",
                "visual_language": {"mood": None},
                "chapter_arc": [{"chapter": "1", "title": "One",
                                 "start_s": "0", "end_s": "8",
                                 "mood": None}],
                "global_notes": "",
            }
            return {"text": json.dumps(weak),
                    "usage": {"tokens_in": 5, "tokens_out": 5},
                    "model": "mock-model-1"}

        adapters.MOCK_ROUTES[pid] = weak_handler
        value, meta = m.run_operation("global_blueprint",
                                      {"audio_duration": 8.0,
                                       "style": "cinematic"},
                                      project_id="p1",
                                      provider_ids=[pid])
        assert calls["n"] == 1, "normalization must avoid retries"
        assert meta["fallbacks"] == 0
        assert value["chapter_arc"][0]["chapter"] == 1
        assert value["visual_language"]["shot_types"] == ["wide", "medium", "close"]


class TestAdapterFallbacks:
    def test_reasoning_disabled_by_default(self, monkeypatch):
        from app.llm import adapters
        seen: list[dict] = []

        class FakeHTTP:
            def post(self, url, headers, payload):
                seen.append(dict(payload))
                return {"choices": [{"message": {"content": "{\"ok\": true}"}}],
                        "usage": {}, "model": "m"}

        monkeypatch.setattr(adapters, "_HTTP", FakeHTTP())
        monkeypatch.setattr(adapters, "_api_key", lambda p: "k")
        adapters.openai_compatible_chat(
            {"id": "x", "base_url": "https://example.com/v1"}, "m",
            [{"role": "user", "content": "hi"}], {})
        assert seen[0]["reasoning"] == {"enabled": False}

    def test_reasoning_400_falls_back_without_field(self, monkeypatch):
        from app.llm import adapters
        from app.llm.adapters import LLMError
        seen: list[dict] = []

        class FakeHTTP:
            def post(self, url, headers, payload):
                seen.append(dict(payload))
                if "reasoning" in payload:
                    raise LLMError("malformed", "bad request (400): "
                                   "reasoning is not supported")
                return {"choices": [{"message": {"content": "{\"ok\": true}"}}],
                        "usage": {}, "model": "m"}

        monkeypatch.setattr(adapters, "_HTTP", FakeHTTP())
        monkeypatch.setattr(adapters, "_api_key", lambda p: "k")
        out = adapters.openai_compatible_chat(
            {"id": "x", "base_url": "https://example.com/v1"}, "m",
            [{"role": "user", "content": "hi"}], {})
        assert out["text"] == '{"ok": true}'
        assert len(seen) == 2
        assert "reasoning" not in seen[1]

    def test_json_object_400_falls_back_without_response_format(
            self, monkeypatch):
        from app.llm import adapters
        from app.llm.adapters import LLMError
        seen: list[dict] = []

        class FakeHTTP:
            def post(self, url, headers, payload):
                seen.append(dict(payload))
                if "response_format" in payload:
                    raise LLMError("malformed", "bad request (400): "
                                   "response_format is not supported")
                return {"choices": [{"message": {"content": "{\"ok\": true}"},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                        "model": "m"}

        monkeypatch.setattr(adapters, "_HTTP", FakeHTTP())
        monkeypatch.setattr(adapters, "_api_key", lambda p: "k")
        out = adapters.openai_compatible_chat(
            {"id": "x", "base_url": "https://example.com/v1"}, "m",
            [{"role": "user", "content": "hi"}], {"json_mode": True})
        assert out["text"] == '{"ok": true}'
        assert len(seen) == 2
        assert "response_format" not in seen[1]

    def test_reasoning_content_fallback(self, monkeypatch):
        from app.llm import adapters

        class FakeHTTP:
            def post(self, url, headers, payload):
                return {"choices": [{"message": {"content": "",
                                                 "reasoning_content":
                                                     '{"ok": true}'}}],
                        "usage": {}, "model": "m"}

        monkeypatch.setattr(adapters, "_HTTP", FakeHTTP())
        monkeypatch.setattr(adapters, "_api_key", lambda p: "k")
        out = adapters.openai_compatible_chat(
            {"id": "x", "base_url": "https://example.com/v1"}, "m",
            [{"role": "user", "content": "hi"}], {})
        assert out["text"] == '{"ok": true}'
