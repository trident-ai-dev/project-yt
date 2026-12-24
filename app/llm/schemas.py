"""Structured-output schemas + validation (spec §10).

Every pipeline-driving LLM response is validated against one of these
schemas before it may touch any executor. Malformed output triggers a
repair/retry, provider failover, then a safe failure — never FFmpeg.
"""
from __future__ import annotations

import math
import re
from typing import Any

# ---------------------------------------------------------------- schema engine

def validate(value: Any, schema: dict, path: str = "$") -> list[str]:
    """Validate `value` against a compact JSON-schema-like definition.
    Returns a list of human-readable errors (empty = valid)."""
    errors: list[str] = []
    t = schema.get("type")
    if value is None:
        if t != "null":
            errors.append(f"{path}: expected {t}, got null")
        return errors
    if t == "object":
        if not isinstance(value, dict):
            return [f"{path}: expected object, got {type(value).__name__}"]
        required = set(schema.get("required", []))
        for req in required:
            if req not in value:
                errors.append(f"{path}.{req}: missing required field")
        props = schema.get("properties", {})
        for key, val in value.items():
            if key not in props and not schema.get("additionalProperties", True):
                errors.append(f"{path}.{key}: unexpected field")
            elif key in props:
                if val is None and key not in required:
                    # null on an OPTIONAL field = field absent (models emit
                    # "mood": null all the time; rejecting it wastes retries)
                    continue
                errors.extend(validate(val, props[key], f"{path}.{key}"))
    elif t == "array":
        if not isinstance(value, list):
            return [f"{path}: expected array, got {type(value).__name__}"]
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: needs >= {schema['minItems']} items, got {len(value)}")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: needs <= {schema['maxItems']} items, got {len(value)}")
        items = schema.get("items")
        if items:
            for i, item in enumerate(value):
                errors.extend(validate(item, items, f"{path}[{i}]"))
    elif t == "string":
        if not isinstance(value, str):
            return [f"{path}: expected string, got {type(value).__name__}"]
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: shorter than {schema['minLength']} chars")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: longer than {schema['maxLength']} chars")
        if "enum" in schema and value not in schema["enum"]:
            errors.append(f"{path}: '{value}' not in {schema['enum']}")
    elif t in ("number", "integer"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return [f"{path}: expected {t}, got {type(value).__name__}"]
        if isinstance(value, float) and not math.isfinite(value):
            return [f"{path}: non-finite {t} is not allowed"]
        if t == "integer" and isinstance(value, float) and not value.is_integer():
            errors.append(f"{path}: expected integer, got {value}")
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")
    elif t == "boolean":
        if not isinstance(value, bool):
            return [f"{path}: expected boolean, got {type(value).__name__}"]
    elif t == "any":
        pass
    else:
        errors.append(f"{path}: unknown schema type {t}")
    return errors


# ---------------------------------------------------------------- normalization
#
# Real models produce NEAR-MISSES of the schema: numbers as strings,
# "Fade In" instead of "fade", "approved": "true", null for optional
# fields, one extra sentence past maxLength. Rejecting those wastes 2
# API retries per operation (and weak models loop until the project
# fails with "output failed schema validation after retries").
# normalize() fixes the obvious cases CLIENT-SIDE, records every change
# it made, and validation then accepts the output — one API call
# instead of three, honest because the normalizations are logged.

def _enum_key(s: str) -> str:
    return s.strip().lower().replace("-", "_").replace(" ", "_")


ENUM_ALIASES: dict[str, dict[str, str]] = {
    "fade": {"fadein": "fade", "fade_in": "fade", "fade_out": "fade",
             "fadeout": "fade", "dissolve": "fade", "crossfade": "crossfade",
             "cross_fade": "crossfade", "crossfade_transition": "crossfade"},
    "cut": {"hard_cut": "cut", "straight_cut": "cut", "jump_cut": "cut"},
    "fade_black": {"fadeblack": "fade_black", "fade_to_black": "fade_black",
                   "to_black": "fade_black"},
    "crossfade": {"dissolve": "crossfade"},
    "standard": {"normal": "standard", "regular": "standard"},
    "hold": {"slow": "hold", "lingering": "hold"},
    "quick": {"fast": "quick", "rapid": "quick"},
    "at_word_start": {"start": "at_word_start", "at_start": "at_word_start",
                      "word_start": "at_word_start"},
    "at_word_end": {"end": "at_word_end", "at_end": "at_word_end",
                    "word_end": "at_word_end"},
    "span": {"both": "span", "full_word": "span"},
    "low": {"minor": "low", "info": "low"},
    "medium": {"moderate": "medium", "mid": "medium"},
    "high": {"major": "high", "critical": "high", "severe": "high"},
    "stock": {"video": "stock", "visuals": "stock", "footage": "stock",
              "visual": "stock"},
    "audio": {"sound": "audio", "music": "audio", "sfx": "audio"},
    "timeline": {"timing": "timeline", "visual_timeline": "timeline"},
    "sync": {"synchronization": "sync"},
    "pacing": {"pace": "pacing", "tempo": "pacing"},
    "style": {"styling": "style"},
    "reclip": {"re_clip": "reclip", "replace_clip": "reclip", "reselect": "reclip"},
    "retime": {"retiming": "retime", "re_time": "retime", "adjust_timing": "retime"},
    "retransition": {"change_transition": "retransition", "retransition_effect": "retransition"},
    "swap": {"swap_clip": "swap", "swap_scene": "swap", "reorder": "swap"},
    "cut_enum_fallback": {},
}


def _canonical_enum(value: str, enum: list) -> str | None:
    """Map a model's variant spelling to the schema's canonical member."""
    key = _enum_key(value)
    for member in enum:
        if _enum_key(member) == key:
            return member
    # one alias hop, only when the alias target IS a schema member
    for member in enum:
        aliases = ENUM_ALIASES.get(member, {})
        if key in aliases and aliases[key] in enum:
            return aliases[key]
    return None


# fields the pipeline has deterministic defaults for — when a model omits
# them, filling the default is SAFE (same code path as "plan missing")
FILLERS: dict[tuple[str, str], Any] = {
    ("global_blueprint", "style"): "cinematic",
    ("global_blueprint", "visual_language.mood"): "cinematic",
    ("global_blueprint", "visual_language.shot_types"): ["wide", "medium", "close"],
    ("global_blueprint", "global_notes"): "",
    ("chapter_planning", "notes"): "",
    ("chunk_planning", "audio_notes"): "",
    ("audio_planning", "music"): {"use": False},
    ("audio_planning", "sfx"): [],
    ("audio_planning", "ambience"): {"use": False},
    ("audio_planning", "notes"): "",
    ("timeline_planning", "pacing_notes"): "",
}


def _fill(schema_id: str, path: str) -> tuple[Any, bool]:
    key = (schema_id, path)
    if key in FILLERS:
        import copy as _copy
        return _copy.deepcopy(FILLERS[key]), True
    return None, False


def normalize(value: Any, schema: dict, schema_id: str = "",
              path: str = "$", changes: list[str] | None = None) -> Any:
    """Fix the obvious model near-misses IN PLACE (no API retry wasted).

    Returns the same object (mutated). `changes` collects human-readable
    descriptions of every normalization applied ([] when none).
    """
    if changes is None:
        changes = []
    if value is None or not isinstance(schema, dict):
        return value
    t = schema.get("type")
    if t == "array" and isinstance(value, str):
        # Models routinely emit a delimiter-separated string where an array is
        # wanted ("keywords": "fog, forest, night"). Splitting it client-side
        # costs nothing; rejecting it burned all three retries on
        # chunk_planning in run yt-6aa6c13d-9aee6d
        # ($.scenes[N].keywords: expected array, got str) and then fell back to
        # heuristics. Coerce first so the normal array handling below
        # (maxItems truncation, per-item recursion) still applies.
        parts = [p.strip() for p in re.split(r"[,;|\n]", value) if p.strip()]
        if parts:
            changes.append(f"{path}: split string into {len(parts)} items")
            value = parts
    if t == "object" and isinstance(value, dict):
        required = set(schema.get("required", []))
        props = schema.get("properties", {})
        for req in required:
            if req not in value or value[req] is None:
                # fillers keyed by dotted path from the schema root
                dotted = (path[2:] + "." if path.startswith("$.") else "") + req
                fill, ok = _fill(schema_id, dotted)
                if ok:
                    value[req] = fill
                    changes.append(f"filled default for {path}.{req}")
        for key, val in list(value.items()):
            if key in props:
                if val is None and key not in required:
                    value.pop(key, None)
                    changes.append(f"dropped null optional {path}.{key}")
                else:
                    value[key] = normalize(val, props[key], schema_id,
                                           f"{path}.{key}", changes)
    elif t == "array" and isinstance(value, list):
        cap = schema.get("maxItems")
        if isinstance(cap, int) and len(value) > cap:
            # Models routinely emit a couple of extra keywords. Truncating keeps
            # the response usable; rejecting the whole object wasted all three
            # retries and fell back to heuristics on every footage review
            # ($.replacement.prefer_keywords: needs <= 8 items, got 10).
            del value[cap:]
            changes.append(f"{path}: truncated to {cap} items")
        items = schema.get("items")
        if items:
            for i, item in enumerate(value):
                value[i] = normalize(item, items, schema_id,
                                     f"{path}[{i}]", changes)
    elif t in ("number", "integer") and isinstance(value, str):
        s = value.strip()
        try:
            f = float(s)
            if t == "integer" and f.is_integer():
                new: Any = int(f)
                changes.append(f"{path}: coerced '{value}' → {new}")
                return new
            if t == "number":
                changes.append(f"{path}: coerced '{value}' → {f}")
                return f
        except ValueError:
            pass
        return value
    elif t == "boolean" and isinstance(value, str):
        # Models occasionally emit the decision word instead of a boolean
        # ("approved": "approved"). Coerce the obvious positives/negatives
        # client-side so we do not burn an extra repair call.
        low = value.strip().lower()
        if low in ("true", "yes", "1", "approved", "pass", "ok",
                   "accept", "accepted"):
            changes.append(f"{path}: coerced '{value}' → True")
            return True
        if low in ("false", "no", "0", "rejected", "reject", "fail",
                   "failed", "deny", "denied"):
            changes.append(f"{path}: coerced '{value}' → False")
            return False
        return value
    elif t == "string" and isinstance(value, str):
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            new = value[: schema["maxLength"]]
            changes.append(f"{path}: truncated {len(value)} → "
                           f"{schema['maxLength']} chars")
            return new
        if "enum" in schema and value not in schema["enum"]:
            canon = _canonical_enum(value, schema["enum"])
            if canon:
                changes.append(f"{path}: mapped '{value}' → '{canon}'")
                return canon
        return value
    return value


# ---------------------------------------------------------------- schemas

_STR = {"type": "string", "maxLength": 400}
_TXT = {"type": "string", "maxLength": 1200}
_NUM = {"type": "number", "minimum": 0}
_INT = {"type": "integer", "minimum": 0}

SCHEMAS: dict[str, dict] = {
    "global_blueprint": {
        "type": "object",
        "required": ["project_title", "style", "visual_language", "chapter_arc", "global_notes"],
        "properties": {
            "project_title": {"type": "string", "minLength": 1, "maxLength": 140},
            "style": _STR,
            "tone": _STR,
            "visual_language": {
                "type": "object",
                "required": ["mood", "shot_types"],
                "properties": {
                    "palette": {"type": "array", "items": _STR, "maxItems": 8},
                    "mood": _STR, "shot_types": {"type": "array", "items": _STR, "maxItems": 10},
                    "pacing": _STR, "transition_style": _STR,
                },
            },
            "chapter_arc": {
                "type": "array", "minItems": 1, "maxItems": 40,
                "items": {
                    "type": "object",
                    "required": ["chapter", "title", "start_s", "end_s"],
                    "properties": {
                        "chapter": _INT, "title": {"type": "string", "maxLength": 100},
                        "start_s": _NUM, "end_s": _NUM,
                        "mood": _STR, "keywords": {"type": "array", "items": _STR, "maxItems": 12},
                    },
                },
            },
            "global_notes": _TXT,
        },
    },
    "chapter_planning": {
        "type": "object",
        "required": ["chapters"],
        "properties": {
            "chapters": {
                "type": "array", "minItems": 1, "maxItems": 40,
                "items": {
                    "type": "object",
                    "required": ["chapter", "title", "start_s", "end_s"],
                    "properties": {
                        "chapter": _INT, "title": {"type": "string", "maxLength": 100},
                        "start_s": _NUM, "end_s": _NUM, "mood": _STR,
                        "keywords": {"type": "array", "items": _STR, "maxItems": 12},
                    },
                },
            },
            "notes": _TXT,
        },
    },
    "chunk_planning": {
        "type": "object",
        "required": ["chunk_id", "theme", "scenes"],
        "properties": {
            "chunk_id": _STR, "theme": _STR,
            "scenes": {
                "type": "array", "minItems": 1, "maxItems": 30,
                "items": {
                    "type": "object",
                    "required": ["index", "intent", "keywords"],
                    "properties": {
                        "index": _INT, "intent": _TXT,
                        "visual_subject": _STR,
                        "keywords": {"type": "array", "items": _STR, "maxItems": 10},
                        "style": _STR, "min_duration": {"type": "number", "minimum": 2, "maximum": 60},
                        "max_duration": {"type": "number", "minimum": 2, "maximum": 90},
                        "word_start": _INT, "word_end": _INT,
                        "transition_in": {"type": "string", "enum": ["cut", "crossfade", "fade", "none"]},
                        "notes": _TXT,
                    },
                },
            },
            "audio_notes": _TXT,
        },
    },
    "scene_planning": {
        "type": "object",
        "required": ["scene_id", "intent", "keywords"],
        "properties": {
            "scene_id": _STR, "intent": _TXT, "visual_subject": _STR,
            "keywords": {"type": "array", "items": _STR, "maxItems": 10},
            "style": _STR, "min_duration": {"type": "number", "minimum": 2, "maximum": 60},
            "max_duration": {"type": "number", "minimum": 2, "maximum": 90},
            "notes": _TXT,
        },
    },
    "footage_review": {
        "type": "object",
        "required": ["approved"],
        "properties": {
            "approved": {"type": "boolean"},
            "reason": _TXT,
            "replacement": {
                "type": "object",
                "properties": {
                    "needed": {"type": "boolean"},
                    "requirements": _TXT,
                    "exclude_keywords": {"type": "array", "items": _STR, "maxItems": 8},
                    "prefer_keywords": {"type": "array", "items": _STR, "maxItems": 8},
                },
            },
        },
    },
    "timeline_planning": {
        "type": "object",
        "required": ["chunk_id", "events"],
        "properties": {
            "chunk_id": _STR,
            "events": {
                "type": "array", "minItems": 1, "maxItems": 40,
                "items": {
                    "type": "object",
                    "required": ["scene_id", "transition"],
                    "properties": {
                        "scene_id": _STR,
                        "source_start": _NUM,
                        "transition": {"type": "string",
                                       "enum": ["cut", "crossfade", "fade", "fade_black", "none"]},
                        "emphasis": {"type": "string", "enum": ["standard", "hold", "quick"]},
                        "notes": _TXT,
                    },
                },
            },
            "pacing_notes": _TXT,
        },
    },
    "sync_review": {
        "type": "object",
        "required": ["approved"],
        "properties": {
            "approved": {"type": "boolean"},
            "repairs": {
                "type": "array", "maxItems": 10,
                "items": {
                    "type": "object",
                    "required": ["event_id", "action", "reason"],
                    "properties": {
                        "event_id": _STR,
                        "action": {"type": "string", "enum": ["reclip", "retime", "retransition", "swap"]},
                        "reason": _TXT,
                    },
                },
            },
            "notes": _TXT,
        },
    },
    "audio_planning": {
        "type": "object",
        "required": ["music", "sfx", "ambience", "notes"],
        "properties": {
            "music": {
                "type": "object",
                "properties": {
                    "use": {"type": "boolean"}, "mood": _STR,
                    "volume": {"type": "number", "minimum": 0, "maximum": 1},
                    "duck": {"type": "boolean"}, "fade_in": {"type": "number", "minimum": 0, "maximum": 30},
                    "fade_out": {"type": "number", "minimum": 0, "maximum": 30},
                    "keep_track": {"type": "boolean"},
                },
            },
            "sfx": {
                "type": "array", "maxItems": 20,
                "items": {
                    "type": "object",
                    "required": ["kind", "word_start", "word_end", "volume"],
                    "properties": {
                        "kind": _STR, "word_start": _INT, "word_end": _INT,
                        "volume": {"type": "number", "minimum": 0, "maximum": 2},
                        "timing": {"type": "string", "enum": ["at_word_start", "at_word_end", "span"]},
                    },
                },
            },
            "ambience": {
                "type": "object",
                "properties": {"use": {"type": "boolean"}, "mood": _STR,
                               "volume": {"type": "number", "minimum": 0, "maximum": 1}},
            },
            "silent_sections": {
                "type": "array", "maxItems": 10,
                "items": {"type": "object",
                          "properties": {"start_s": _NUM, "end_s": _NUM}},
            },
            "notes": _TXT,
        },
    },
    "audio_review": {
        "type": "object",
        "required": ["approved"],
        "properties": {
            "approved": {"type": "boolean"},
            "issues": {"type": "array", "maxItems": 10, "items": {"type": "object",
                       "properties": {"kind": _STR, "detail": _TXT, "severity": _STR}}},
            "notes": _TXT,
        },
    },
    "footage_review_batch": {
        "type": "object",
        "required": ["decisions"],
        "properties": {
            "decisions": {
                "type": "array", "minItems": 1, "maxItems": 30,
                "items": {
                    "type": "object",
                    # scene_id/candidate_id stay in `properties` so they are
                    # validated when present, but are not REQUIRED: the
                    # nemotron models reliably omit them, and the consumer
                    # in select.review_footage_batch recovers them from the
                    # positional order of the entries it sent. Requiring them
                    # discarded usable reviews and failed the whole project.
                    "required": ["approved"],
                    "properties": {
                        "scene_id": _STR, "candidate_id": _STR,
                        "approved": {"type": "boolean"},
                        "reason": _TXT,
                        "replacement": {
                            "type": "object",
                            "properties": {
                                "needed": {"type": "boolean"},
                                "requirements": _TXT,
                                "exclude_keywords": {"type": "array", "items": _STR, "maxItems": 8},
                                "prefer_keywords": {"type": "array", "items": _STR, "maxItems": 8},
                            },
                        },
                    },
                },
            },
            "notes": _TXT,
        },
    },
    "audio_review_batch": {
        "type": "object",
        "required": ["decisions"],
        "properties": {
            "decisions": {
                "type": "array", "minItems": 1, "maxItems": 20,
                "items": {
                    "type": "object",
                    "required": ["category", "candidate_id", "approved"],
                    "properties": {
                        "category": _STR, "candidate_id": _STR,
                        "approved": {"type": "boolean"},
                        "reason": _TXT,
                    },
                },
            },
            "notes": _TXT,
        },
    },
    "chunk_review": {
        "type": "object",
        "required": ["pass"],
        "properties": {
            "pass": {"type": "boolean"},
            "issues": {
                "type": "array", "maxItems": 12,
                "items": {"type": "object",
                          "required": ["scope", "severity", "recommended_action"],
                          "properties": {
                              "scope": {"type": "string",
                                        "enum": ["stock", "audio", "timeline", "sync", "pacing", "style"]},
                              "severity": {"type": "string", "enum": ["low", "medium", "high"]},
                              "target_id": _STR, "detail": _TXT, "recommended_action": _TXT,
                          }},
            },
            "notes": _TXT,
        },
    },
    "qc_issues": {
        "type": "object",
        "required": ["pass"],
        "properties": {
            "pass": {"type": "boolean"},
            "issues": {
                "type": "array", "maxItems": 20,
                "items": {"type": "object",
                          "required": ["scope", "severity", "recommended_action"],
                          "properties": {
                              "scope": _STR, "id": _STR,
                              "severity": {"type": "string", "enum": ["low", "medium", "high"]},
                              "detail": _TXT, "recommended_action": _TXT,
                          }},
            },
            "notes": _TXT,
        },
    },
}


def schema_for(op_id: str) -> dict | None:
    from .ops import OPERATIONS
    op = OPERATIONS.get(op_id)
    return SCHEMAS.get(op.schema) if op else None
