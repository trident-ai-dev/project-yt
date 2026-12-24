"""Offline LLM responder for the test suite. TEST INFRASTRUCTURE ONLY.

Why this exists
---------------
`app/llm/heuristics.py` — the synthetic offline responder — was deliberately
deleted from `app/`, and `LLMManager._ensure_demo_provider()` is now a no-op
with the comment *"a run without a working provider must fail loudly rather
than silently produce plausible JSON"*. That decision is right for
production. It left the test suite orphaned:

    tests/conftest.py did   default_provider("heuristic", …)
    adapters.ADAPTERS has   openai_compatible | anthropic | ollama | mock

There is no `heuristic` adapter, so every test home was configured with a
provider that cannot answer a single call. The result, on a phone with
ffmpeg and a full dependency set:

    [chunk_planning] all providers failed

…which failed 4 end-to-end pipeline tests, the long-form test, and 3 API
tests. Twelve failures, none of them about the code under test.

What this is
------------
A `mock`-type provider plus a handler that answers each operation with a
schema-conformant payload built from the CONTEXT the pipeline actually sent.
It lives in `tests/`, is registered through the adapter the codebase already
provides for exactly this (`adapters.MOCK_ROUTES`, commented *"test-only
scriptable adapter (registered by tests, never persisted)"*), and is never
importable from `app/`.

What it is not
--------------
This is not a model and does not make content guesses. It does not decide what
a video should look like. Every payload it returns is derived from the
caller's own context — the words, the chunk bounds, the scene ids, the
candidate ids — so the pipeline is exercising its real planning, acquisition,
verification and assembly code against inputs that are internally consistent.
Anything that would let a test pass by inventing plausible-looking JSON
instead of satisfying the pipeline's real constraints is a bug here.

Reviews approve. Deterministic QC still runs and still fails a bad timeline.
"""
from __future__ import annotations

import json
import re

from app.llm import adapters

PROVIDER_ID = "test-offline"
PROVIDER_NAME = "Offline Test Responder"
MODEL = "offline-test-1"

_OP_RE = re.compile(r"OPERATION_ID:\s*([A-Za-z0-9_\-]+)")


# ------------------------------------------------------------------ parsing

def parse(messages: list[dict]) -> tuple[str, dict]:
    """Pull (op_id, context) back out of the messages the manager built.

    `LLMManager._build_messages` puts `OPERATION_ID: <id>` and
    `CONTEXT_JSON:` into the user turn; this is the inverse, and it is the
    only coupling between this module and the prompt format.
    """
    user = ""
    for m in reversed(messages or []):
        if m.get("role") == "user":
            user = str(m.get("content") or "")
            break
    op = ""
    hit = _OP_RE.search(user)
    if hit:
        op = hit.group(1)
    ctx: dict = {}
    marker = "CONTEXT_JSON:"
    at = user.find(marker)
    if at >= 0:
        blob = user[at + len(marker):]
        # the context is followed by a TASK line; json.JSONDecoder stops at
        # the end of the first complete object, which is exactly the boundary
        try:
            ctx, _end = json.JSONDecoder().raw_decode(blob.lstrip())
        except ValueError:
            ctx = {}
    return op, (ctx if isinstance(ctx, dict) else {})


# ---------------------------------------------------------------- payloads

def _words(ctx: dict) -> list:
    w = ctx.get("words")
    return w if isinstance(w, list) else []


def _chapter_arc(ctx: dict) -> list[dict]:
    """One chapter spanning the whole narration.

    `plans.build_chapters` reconciles the arc against the transcript, so a
    single honest chapter is the payload least likely to contradict it —
    and inventing several would be exactly the "plausible JSON" this module
    refuses to fabricate.
    """
    dur = float(ctx.get("audio_duration") or 0.0)
    kws = [str(k) for k in (ctx.get("top_keywords") or [])][:6]
    return [{
        "chapter": 1,
        "title": "Chapter 1",
        "start_s": 0.0,
        "end_s": round(dur, 3),
        "mood": "steady",
        "keywords": kws or ["narration"],
    }]


def _chunk_planning(ctx: dict) -> dict:
    """Split the chunk's own words into contiguous scenes.

    `stage_chunk_plan` reads `word_start`/`word_end` as CHUNK-RELATIVE
    indices and clamps them into `[0, total_chunk_words]`. Gaps are filled
    downstream by `plans.fill_scene_gaps`, but a payload that already tiles
    the range contiguously is the one that exercises the real code path
    rather than the repair path.
    """
    total = int(ctx.get("total_chunk_words") or len(_words(ctx)) or 0)
    style = str(ctx.get("style") or "cinematic")
    scenes: list[dict] = []
    if total > 0:
        # ~8 words per scene, at least one scene, never more than the schema's 30
        per = max(4, min(12, round(total / max(1, min(8, max(1, total // 8))))))
        per = max(4, min(per, total))
        n = max(1, min(30, -(-total // per)))
        per = max(1, -(-total // n))
        start = 0
        for i in range(n):
            end = min(total, start + per) - 1
            if start > total - 1:
                break
            if i == n - 1:
                end = total - 1
            kw = [w["word"] for w in _words(ctx)[start:end + 1]
                  if isinstance(w, dict) and w.get("word")][:6]
            scenes.append({
                "index": i,
                "intent": f"scene {i}: {' '.join(kw[:4]) or 'continue'}",
                "visual_subject": " ".join(kw[:3]) or style,
                "keywords": kw or [style],
                "style": style,
                "min_duration": 3.0,
                "max_duration": 20.0,
                "word_start": int(start),
                "word_end": int(end),
                "transition_in": "cut",
                "notes": "",
            })
            start = end + 1
    if not scenes:
        scenes = [{"index": 0, "intent": "opening", "visual_subject": style,
                   "keywords": [style], "style": style,
                   "min_duration": 3.0, "max_duration": 20.0,
                   "word_start": 0, "word_end": max(0, total - 1),
                   "transition_in": "cut", "notes": ""}]
    return {
        "chunk_id": str(ctx.get("chunk_id") or ""),
        "theme": str(ctx.get("theme") or ctx.get("chapter_title") or style),
        "scenes": scenes,
        "audio_notes": "",
    }


def _timeline_planning(ctx: dict) -> dict:
    """One event per candidate the caller offered, in order.

    `stage_chunk_timeline` computes the word timestamps deterministically
    afterwards, so the model's job here is ordering and transitions — the
    two things it is actually asked for. Using the caller's own scene ids
    keeps the plan consistent with the chunk that requested it.
    """
    cands = ctx.get("candidates") or {}
    ids = list(cands.keys()) if isinstance(cands, dict) else []
    if not ids:
        for sc in (ctx.get("scenes") or []):
            if isinstance(sc, dict) and sc.get("id"):
                ids.append(str(sc["id"]))
    events = [{"scene_id": str(i), "transition": "cut",
               "source_start": 0.0, "emphasis": "normal", "notes": ""}
              for i in ids[:40]]
    if not events:
        events = [{"scene_id": "s0", "transition": "cut"}]
    return {"chunk_id": str(ctx.get("chunk_id") or ""),
            "events": events, "pacing_notes": ""}


def _audio_planning(ctx: dict) -> dict:
    """Music on, ambience on, NO scripted SFX.

    Returning `sfx: []` is deliberate: `stage_chunk_audio_plan` floors the
    model's plan with a deterministic silence scan, so an empty list means
    "I have nothing to add" and the deterministic layer still contributes.
    Inventing effect placements at made-up word indices would put audio
    where the narration does not support it.
    """
    return {
        "music": {"use": True, "mood": str(ctx.get("chapter_mood") or "calm"),
                  "volume": 0.22, "duck": True, "fade_in": 1.2,
                  "fade_out": 2.0, "keep_track": False},
        "sfx": [],
        "ambience": {"use": True,
                     "mood": str(ctx.get("chapter_mood") or "calm"),
                     "volume": 0.12},
        "silent_sections": [],
        "notes": "",
    }


def _batch_decisions(ctx: dict, id_key: str) -> list[dict]:
    """Approve every entry, keyed by the id the caller supplied.

    Approval is the correct default for a fixture: a reviewer that rejected
    things would make every test about the replacement path instead of the
    path under test. Rejection is still reachable — tests that need it
    register their own handler in `adapters.MOCK_ROUTES`.
    """
    out = []
    for e in (ctx.get("entries") or []):
        if not isinstance(e, dict):
            continue
        cand = e.get("candidate") if isinstance(e.get("candidate"), dict) else {}
        sc = e.get("scene") if isinstance(e.get("scene"), dict) else {}
        d: dict = {"approved": True, "reason": "offline test responder"}
        cid = cand.get("candidate_id")
        if cid:
            d["candidate_id"] = str(cid)
        sid = sc.get("id") or e.get("key")
        if sid:
            d["scene_id"] = str(sid)
        # `category` is REQUIRED on an audio_review_batch decision (it is how
        # the schema tells music from sfx from ambience). Omitting it failed
        # validation, which made the batch call fail, which made the caller
        # fall back to one review per candidate -- and the batching test
        # then saw 8 calls for 1 chunk. Echo what the caller sent.
        cat = e.get("category")
        if cat:
            d["category"] = str(cat)
        out.append(d)
    return out or [{"approved": True}]


_HANDLERS = {
    "global_blueprint": lambda ctx: {
        "project_title": "Offline Test Project",
        "style": str(ctx.get("style") or "cinematic"),
        "tone": "steady and clear",
        "visual_language": {
            "palette": ["deep teal", "warm sand", "charcoal"],
            "mood": "steady and clear",
            "shot_types": ["wide establishing", "slow push-in", "close-up"],
            "pacing": "deliberate",
            "transition_style": "cuts, with crossfades for atmosphere",
        },
        "chapter_arc": _chapter_arc(ctx),
        "global_notes": "Offline fixture blueprint.",
    },
    "chapter_planning": lambda ctx: {
        "chapters": _chapter_arc(ctx), "notes": "",
    },
    "chunk_planning": _chunk_planning,
    "scene_planning": lambda ctx: {
        "scene_id": str(ctx.get("scene_id") or "s0"),
        "intent": str(ctx.get("intent") or "continue the narration"),
        "visual_subject": str(ctx.get("visual_subject") or "the subject"),
        "keywords": [str(k) for k in (ctx.get("keywords") or ["narration"])][:8],
        "style": str(ctx.get("style") or "cinematic"),
        "min_duration": 3.0,
        "max_duration": 20.0,
        "notes": "",
    },
    "timeline_planning": _timeline_planning,
    "audio_planning": _audio_planning,
    "footage_review": lambda ctx: {
        "approved": True, "reason": "offline test responder",
        "replacement": {"needed": False, "requirements": "",
                        "exclude_keywords": [], "prefer_keywords": []},
    },
    "audio_review": lambda ctx: {
        "approved": True, "issues": [], "notes": "",
    },
    "sync_review": lambda ctx: {
        "approved": True, "repairs": [], "notes": "",
    },
    "chunk_review": lambda ctx: {
        "pass": True, "issues": [], "notes": "",
    },
    # the four global QCs and final_qc all share this schema
    "qc_issues": lambda ctx: {"pass": True, "issues": [], "notes": ""},
}

#: Several operations share one schema — the four global QCs and `final_qc`
#: all use `qc_issues`. Resolve the handler through the operation registry so
#: a new op that reuses an existing schema works without a second table, and
#: so an op this fixture has NOT been taught about fails loudly instead of
#: silently falling through to a plausible-looking default.
def _resolve(op: str):
    from app.llm import ops as _ops
    profile = _ops.OPERATIONS.get(op)
    if profile is not None:
        return _HANDLERS.get(profile.schema) or _HANDLERS.get(op)
    return _HANDLERS.get(op)


#: ops whose answer is per-entry rather than per-call
_BATCH_OPS = ("footage_review_batch", "audio_review_batch")


def payload(messages: list[dict]) -> dict:
    """The schema-conformant JSON value for the requested operation.

    Exposed separately from `respond` so a test can assert on the payload
    itself without unwrapping the adapter envelope.
    """
    op, ctx = parse(messages)
    if op in _BATCH_OPS:
        return {"decisions": _batch_decisions(ctx, "candidate_id")}
    handler = _resolve(op)
    if handler is None:
        # Unknown op: fail loudly rather than return something plausible.
        # A silently accepted payload here would hide a schema the fixture
        # has not been taught about.
        raise AssertionError(
            f"offline test responder has no payload for operation {op!r}; "
            f"known schemas: {sorted(_HANDLERS)}, batch ops: {sorted(_BATCH_OPS)}")
    return handler(ctx)


def respond(messages: list[dict], params: dict | None = None) -> dict:
    """Adapter-shaped reply: the payload as JSON TEXT, plus usage.

    `LLMManager.run_operation` does `text = raw.get("text")` and then
    `_parse_and_validate(text, …)`, so a chat adapter must return the model
    output as a STRING inside an envelope — not the parsed object. Returning
    the dict directly makes every operation fail with
    "all providers failed", which is precisely the symptom this module
    exists to remove. The envelope shape matches the existing
    `mock_ok()` fixtures in tests/unit/test_llm_manager.py.
    """
    value = payload(messages)
    text = json.dumps(value)
    return {
        "text": text,
        "usage": {"tokens_in": len(text) // 4, "tokens_out": len(text) // 4},
        "model": MODEL,
    }


def install(cfg: dict) -> dict:
    """Add (or refresh) the offline provider in a config dict, in place.

    Returns the provider record so a test can point a project at it via
    `inputs.llm_providers`.
    """
    from app.llm import ops
    rec = {
        "id": PROVIDER_ID,
        "name": PROVIDER_NAME,
        "type": "mock",
        "base_url": "",
        "enabled": True,
        "priority": 10,           # tried first; nothing else is configured
        "models": [MODEL],
        "default_model": MODEL,
        "capabilities": list(ops.CAPABILITIES_BY_TYPE.get("mock", ("chat", "json"))),
        "pricing": {},
        "health": {"status": "ok", "last_error": "", "cooldown_until": 0,
                   "consecutive_failures": 0, "last_latency_ms": None,
                   "validated_at": None, "models_known": True},
    }
    providers = [p for p in (cfg.get("providers") or [])
                 if p.get("id") != PROVIDER_ID]
    providers.append(rec)
    cfg["providers"] = providers
    adapters.MOCK_ROUTES[PROVIDER_ID] = respond
    return rec


def uninstall() -> None:
    adapters.MOCK_ROUTES.pop(PROVIDER_ID, None)
