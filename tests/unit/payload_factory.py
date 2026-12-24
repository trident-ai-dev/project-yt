"""Schema-driven sample payloads for tests.

Replaces the deleted app/llm/heuristics.build(). Tests used it purely as a
convenient way to obtain a schema-conformant payload for a given op id. This
generates the same thing directly from app.llm.schemas.SCHEMAS, so the
fixtures stay correct even as the schemas evolve, and nothing in the test
suite depends on a synthetic LLM responder.

This is test infrastructure. It must never be imported from app/.
"""
from __future__ import annotations

from app.llm import schemas as _schemas

_STR = {
    "reason": "sample reason",
    "requirements": "sample requirements",
    "title": "sample title",
    "id": "sample-id",
    "scene_id": "s1",
    "candidate_id": "c1",
    "chapter_id": "ch1",
    "chunk_id": "ck1",
    "kind": "boom",
    "mood": "calm",
    "query": "sample query",
    "text": "sample text",
}


def _sample(schema: dict, key: str = "") -> object:
    if not isinstance(schema, dict):
        return None
    if "enum" in schema:
        return schema["enum"][0]
    t = schema.get("type")
    if t == "object":
        props = schema.get("properties") or {}
        required = set(schema.get("required") or [])
        out = {}
        # always emit required keys, plus any optional ones we can fill
        for k, sub in props.items():
            if k in required or _has_type(sub):
                out[k] = _sample(sub, k)
        return out
    if t == "array":
        return [_sample(schema.get("items") or {}, key)]
    if t == "boolean":
        return True
    if t in ("integer", "number"):
        lo = schema.get("minimum")
        hi = schema.get("maximum")
        if lo is not None:
            return int(lo) if t == "integer" else float(lo)
        if hi is not None:
            return int(hi) if t == "integer" else float(hi)
        return 1
    if t == "string":
        return _STR.get(key, "sample")
    # no declared type: fall back to whatever the shape implies
    if "properties" in schema:
        return _sample({**schema, "type": "object"}, key)
    if "items" in schema:
        return _sample({**schema, "type": "array"}, key)
    return None


def _has_type(schema: dict) -> bool:
    return bool(schema.get("type") or schema.get("properties")
                or schema.get("items") or schema.get("enum"))


def build(op_id: str, text: str = "", context: dict | None = None) -> dict:
    """Return a schema-conformant payload for `op_id`."""
    # schema_for() applies op-id aliasing; not every key in SCHEMAS resolves
    # through it, so fall back to the table directly.
    schema = _schemas.schema_for(op_id) or _schemas.SCHEMAS.get(op_id)
    if schema is None:
        raise KeyError(f"no schema for op {op_id!r}")
    return _sample(schema)
