"""Pipeline phase guard — the manifest-first contract, enforced.

The architecture: the pipeline decides what it wants from the transcript
BEFORE it touches the network, then goes and gets exactly that. It does not
reshape the plan around whatever the internet happens to offer.

That only holds if the middle of the run cannot call the model. So the rule
is enforced here rather than documented in a comment:

    PLAN     every planning call happens here, before any asset is fetched
    ACQUIRE  zero LLM calls. Hunt with the plan you already froze.
    VERIFY   every review call happens here, after all assets are in hand
    RENDER   zero LLM calls

Any operation requested outside PLAN/VERIFY raises LLMPhaseViolation. This
turns "we intended to batch the API calls" into something a test can prove
and a stray call cannot bypass.

PRERATE — the one deliberate, narrow exception, and why it does not break the
contract above.  Downloading a clip and only then asking whether it was
wanted pays for every rejection in bytes and minutes, so the acceptance gate
(app.mcp.prerate) rates a shortlist from METADATA before a byte moves.  That
gate is legal, and only that gate:

  * it runs in its own phase, so calls_by_phase shows exactly how many
    model calls acquisition made and what they were for;
  * ACQUIRE_GATED_OPS is an allowlist — any other op requested during
    acquisition still raises, so nothing can smuggle a planning call in;
  * the gate can only accept or reject.  It returns no keywords, no
    durations, no specs, and app.mcp.prerate imports no planning state, so
    there is no path by which it could reshape the frozen manifest.

The manifest-first rule that matters is "the plan is never rewritten to fit
what the internet offered".  A gate that says no to a candidate leaves the
plan untouched, so the rule holds; the model gates acquisition instead of
being consulted after the cost is already sunk.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Iterator

PLAN = "plan"
ACQUIRE = "acquire"
PRERATE = "prerate"
VERIFY = "verify"
RENDER = "render"

PHASES = (PLAN, ACQUIRE, PRERATE, VERIFY, RENDER)
#: Phases in which an LLM operation may run.
LLM_ALLOWED = frozenset({PLAN, PRERATE, VERIFY})
#: The ONLY operations the pre-download acceptance gate may make.  This is
#: the whole of its authority: accept or reject a shortlisted asset.
ACQUIRE_GATED_OPS = frozenset({"footage_review_batch", "audio_review_batch"})

_lock = threading.Lock()
_phase = PLAN
_calls_by_phase: dict[str, int] = {p: 0 for p in PHASES}
_blocked: list[str] = []


class LLMPhaseViolation(RuntimeError):
    """An LLM operation was requested in a phase that forbids it."""


def current() -> str:
    """The active phase name."""
    with _lock:
        return _phase


def is_llm_allowed() -> bool:
    with _lock:
        return _phase in LLM_ALLOWED


def record_call(op_id: str) -> None:
    """Count a call that was permitted. Called by the LLM manager."""
    with _lock:
        _calls_by_phase[_phase] = _calls_by_phase.get(_phase, 0) + 1


def check(op_id: str) -> None:
    """Raise unless an LLM call is legal right now.

    PLAN and VERIFY allow every op.  PRERATE allows exactly the acceptance
    gates — it is not a general-purpose LLM window, and an op outside
    ACQUIRE_GATED_OPS is refused there just as it is during ACQUIRE.
    """
    with _lock:
        phase = _phase
        if phase in (PLAN, VERIFY):
            return
        if phase == PRERATE and op_id in ACQUIRE_GATED_OPS:
            return
        _blocked.append(f"{phase}:{op_id}")
    raise LLMPhaseViolation(
        f"operation '{op_id}' requested during the '{phase}' phase. "
        + ("The pre-download acceptance gate may only run "
           f"{sorted(ACQUIRE_GATED_OPS)}. " if phase == PRERATE else
           f"LLM calls are only permitted in {sorted((PLAN, VERIFY))} — plan "
           "the work up front, or review it at the end. ")
    )


def blocked_attempts() -> list[str]:
    """Every rejected call, as 'phase:op_id'. Empty means the run was clean."""
    with _lock:
        return list(_blocked)


def calls_by_phase() -> dict[str, int]:
    with _lock:
        return dict(_calls_by_phase)


@contextmanager
def phase(name: str) -> Iterator[str]:
    """Run a block in `name`, restoring the previous phase afterwards.

    Nesting is allowed and restores correctly, so a verify block inside a
    plan block does not leak its phase into the rest of the run.
    """
    if name not in PHASES:
        raise ValueError(f"unknown phase '{name}'; expected one of {PHASES}")
    global _phase
    with _lock:
        prev = _phase
        _phase = name
    try:
        yield name
    finally:
        with _lock:
            _phase = prev


def reset() -> None:
    """Return to a clean slate. Test helper and server-start hygiene."""
    global _phase
    with _lock:
        _phase = PLAN
        for key in _calls_by_phase:
            _calls_by_phase[key] = 0
        _blocked.clear()
