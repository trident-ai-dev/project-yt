"""Self-tests for tools/bugscan.py.

A scanner that is broken in one direction is worse than no scanner: silent
false negatives let the class of bug it encodes back in, and false positives
train everyone to ignore the output. Every detector gets a known-buggy sample
that MUST fire and a known-clean sample that must NOT.

Two of these cases caught real bugs in the detector itself:
  * COLLAPSE_DEFAULT checked `len(targets) == 2`, but
    `best, best_score = "whoosh", 0` is ONE target holding a Tuple - the
    detector matched nothing at all.
  * UNBOUND_IN_HANDLER treated names bound by the FIRST statement of a try as
    safe. That is backwards: that assignment is the statement most likely to
    raise, so it is the one that leaves the name unbound for the handler.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "bugscan", ROOT / "tools" / "bugscan.py")
bugscan = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bugscan)


def _scan(code: str) -> set[str]:
    bugscan.FINDINGS.clear()
    bugscan._ALLOW_CACHE.clear()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "sample.py")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(code)
        bugscan.scan_file(p)
    return {f[2] for f in bugscan.FINDINGS}


# (code, detector, must_fire)
CASES = [
    # ---- FALLTHROUGH_RETURN: non-None annotation, path that returns None
    ('''
def f(x) -> tuple:
    for i in range(3):
        if x:
            return (1, 2, 3)
        if i == 2:
            break
        raise RuntimeError("x")
''', "FALLTHROUGH_RETURN", True),
    ('''
def f(x) -> tuple:
    for i in range(3):
        if x:
            return (1, 2, 3)
    raise RuntimeError("nothing")
''', "FALLTHROUGH_RETURN", False),
    ('''
def f(x) -> tuple | None:
    if x:
        return (1, 2, 3)
''', "FALLTHROUGH_RETURN", False),
    # abstract / bodyless stubs have no implementation to fall through
    ('''
class C:
    @abstractmethod
    def search(self, q) -> list:
        """Return candidates."""
''', "FALLTHROUGH_RETURN", False),
    # `while True:` has no normal exit
    ('''
def f(x) -> dict:
    while True:
        if x:
            return {}
        raise RuntimeError("x")
''', "FALLTHROUGH_RETURN", False),

    # ---- UNBOUND_IN_HANDLER
    ('''
def f():
    try:
        res = subprocess.run(["ffmpeg", "-i", "a"], capture_output=True)
        extra = compute()
        return extra
    except Exception:
        log.error(res)
''', "UNBOUND_IN_HANDLER", True),
    ('''
def f():
    res = None
    try:
        res = subprocess.run(["ffmpeg", "-i", "a"], capture_output=True)
    except Exception:
        log.error(res)
''', "UNBOUND_IN_HANDLER", False),
    ('''
def f():
    try:
        x = subprocess.run(["ffmpeg"])
    except Exception as exc:
        log.error(exc)
''', "UNBOUND_IN_HANDLER", False),
    # try/else runs ONLY on success, so names bound in the try are available
    ('''
def f():
    try:
        info = probe("x")
    except RuntimeError as exc:
        log(exc)
    else:
        return info.get("duration")
''', "UNBOUND_IN_HANDLER", False),
    # a function parameter is always bound
    ('''
def f(proj):
    try:
        proj = reload()
        return proj
    except Exception:
        return _fallback(proj)
''', "UNBOUND_IN_HANDLER", False),

    # ---- SUBPROCESS_UNCHECKED
    ('''
def f():
    subprocess.run(["ffmpeg", "-i", "a.mp4", "out.mp4"])
''', "SUBPROCESS_UNCHECKED", True),
    ('''
def f():
    p = subprocess.run(["ffmpeg", "-i", "a.mp4", "out.mp4"], capture_output=True)
    return p.stdout
''', "SUBPROCESS_UNCHECKED", True),
    ('''
def f():
    p = subprocess.run(["ffmpeg", "-i", "a"], capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr)
''', "SUBPROCESS_UNCHECKED", False),
    ('''
def f():
    subprocess.run(["ffprobe", "x"], check=True)
''', "SUBPROCESS_UNCHECKED", False),
    ('''
def f():
    subprocess.run(["ls", "-la"])
''', "SUBPROCESS_UNCHECKED", False),

    # ---- COLLAPSE_DEFAULT
    ('''
def f(text):
    best, best_score = "whoosh", 0
    for name, tags in VOCAB.items():
        score = sum(1 for t in tags if t in text)
        if score > best_score:
            best, best_score = name, score
    return best
''', "COLLAPSE_DEFAULT", True),
    # an empty default means "no match yet" and cannot collapse onto anything
    ('''
def f(text):
    best, best_score = "", 0
    for mood, tags in VOCAB.items():
        score = sum(1 for t in tags if t in text)
        if score > best_score:
            best, best_score = mood, score
    return best or "calm"
''', "COLLAPSE_DEFAULT", False),
    # a counter pair with no best-match comparison is not a collapse
    ('''
def f(sentences):
    chapter, start = 1, 0.0
    for s in sentences:
        end = float(s["end"])
        if (end - start) >= 80:
            chapter += 1
            start = end
    return chapter
''', "COLLAPSE_DEFAULT", False),

    # ---- NONE_DEREF
    ('''
def a(sc):
    sc["candidate"] = None


def b(sc):
    return sc["candidate"].get("duration")
''', "NONE_DEREF", True),
    # guarded by a plain if
    ('''
def a(sc):
    sc["candidate"] = None


def b(sc):
    if sc.get("candidate"):
        return sc["candidate"].get("duration")
''', "NONE_DEREF", False),
    # guarded by iterating an iterable that was itself filtered
    ('''
def a(sc):
    sc["candidate"] = None


def b(chunk):
    drawable = [sc for sc in chunk["scenes"] if sc.get("candidate")]
    return [{"d": sc["candidate"].get("duration")} for sc in drawable]
''', "NONE_DEREF", False),
    # a different variable sharing the key name is a different dict
    ('''
def a(sc):
    sc["candidate"] = None


def b(got):
    return got["candidate"].get("duration")
''', "NONE_DEREF", False),

    # ---- suppression
    ('''
def f():
    subprocess.run(["ffmpeg", "x"])  # bugscan:allow SUBPROCESS_UNCHECKED
''', "SUBPROCESS_UNCHECKED", False),
]


@pytest.mark.parametrize("code,detector,must_fire", CASES,
                         ids=[f"{d}-{'fires' if m else 'silent'}-{i}"
                              for i, (_, d, m) in enumerate(CASES)])
def test_detector(code, detector, must_fire):
    fired = detector in _scan(code)
    assert fired is must_fire, (
        f"{detector} fired={fired} expected={must_fire}\n{code}")


def test_production_tree_is_clean():
    """The whole app/server/tools tree must scan to zero un-suppressed
    defects. A new defect has to be fixed or explicitly allowed with a reason
    at the offending line - not quietly accepted."""
    bugscan.FINDINGS.clear()
    bugscan._ALLOW_CACHE.clear()
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        for root in ("app", "server", "tools"):
            for dp, dn, fn in os.walk(root):
                dn[:] = [d for d in dn
                         if d not in {"__pycache__", ".git", "node_modules"}]
                for f in sorted(fn):
                    if f.endswith(".py"):
                        bugscan.scan_file(os.path.join(dp, f))
    finally:
        os.chdir(cwd)
    # no category is informational any more
    real = list(bugscan.FINDINGS)
    assert not real, "unresolved bugscan defects:\n" + "\n".join(
        f"  {c} {p}:{l} {m}" for p, l, c, m in real)


# ---- BAD_RELATIVE_IMPORT: more dots than the module has parent packages.
# These need the file at a specific path, so they run in a temp tree.
RELATIVE_IMPORT_CASES = [
    ("app/mcp/heal_math.py",  "from ... import logs\n",  True),
    ("app/mcp/heal_math.py",  "from .. import logs\n",   False),
    ("app/mcp/scrapers/w.py", "from ... import logs\n",  False),
    ("app/mcp/scrapers/w.py", "from .... import logs\n", True),
    ("app/logs.py",           "from . import x\n",       False),
    ("tools/q.py",            "from .. import x\n",      True),
    ("app/mcp/__init__.py",   "from .. import x\n",      False),
]


@pytest.mark.parametrize("rel,code,must_fire", RELATIVE_IMPORT_CASES,
                         ids=[f"{r}-{'fires' if m else 'silent'}"
                              for r, _, m in RELATIVE_IMPORT_CASES])
def test_relative_import_depth(rel, code, must_fire):
    """Caught a bug I introduced: `from ... import logs` in app/mcp/heal_math.py
    is one dot too many and raises at import time, but nothing static flagged
    it - it only surfaced when a test imported the module."""
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        fp = os.path.join(d, rel)
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(code)
        os.chdir(d)          # scan_file resolves relative to cwd
        bugscan.FINDINGS.clear()
        bugscan._ALLOW_CACHE.clear()
        try:
            bugscan.scan_file(rel)
        finally:
            os.chdir(cwd)
    fired = any(f[2] == "BAD_RELATIVE_IMPORT" for f in bugscan.FINDINGS)
    assert fired is must_fire, f"{rel}: {code.strip()} fired={fired}"
