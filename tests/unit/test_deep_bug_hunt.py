"""Deep bug-hunt regressions.

Bugs found by the deep static sweep (ruff + tools/bugscan.py) that are real
defects rather than style, each reproduced against the wired code path.

1. `acquire_footage_candidate` returned None on the exhausted-retry-budget
   path. It is typed `-> tuple[dict, dict, dict]` and documented "Raises when
   nothing downloadable", but `break` left the retry loop with nothing after
   it, so the function fell off the end. Both call sites unpack three names:
   stages.py swallowed the resulting TypeError into a meaningless per-scene
   failure, select.py let it kill the stage.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.mcp import select as sel  # noqa: E402
from app.mcp import healer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def _proj() -> dict:
    return {"id": "yt-deepbug", "stats": {"downloads": 0, "downloads_bytes": 0}}


def _scene() -> dict:
    return {"id": "ck01-00-s001", "index": 0,
            "visual_subject": "a frozen clock displaying 11:41",
            "intent": "establish dread", "keywords": ["clock", "fog"],
            "min_duration": 3, "max_duration": 30}


class TestRetryBudgetExhaustedRaises:
    """The path that used to return None."""

    def _call(self, monkeypatch):
        # No candidate ever survives the filter, so every attempt falls
        # through to the widen-or-give-up tail.
        monkeypatch.setattr(sel, "parallel_search",
                            lambda *a, **k: {"searched": [], "candidates": []})
        monkeypatch.setattr(sel, "_bump_download_stats", lambda *a, **k: None)

    def test_raises_runtime_error_not_none(self, monkeypatch):
        self._call(monkeypatch)
        monkeypatch.setattr(healer, "retry_budget_allow", lambda cost=1.0: False)
        with pytest.raises(RuntimeError) as exc:
            sel.acquire_footage_candidate(_proj(), _scene())
        # The message must name the real cause, not "cannot unpack NoneType".
        assert "retry budget exhausted" in str(exc.value)

    def test_never_returns_none(self, monkeypatch):
        """Whatever the branch, the result is a 3-tuple or an exception."""
        self._call(monkeypatch)
        monkeypatch.setattr(healer, "retry_budget_allow", lambda cost=1.0: False)
        try:
            out = sel.acquire_footage_candidate(_proj(), _scene())
        except Exception:
            return
        assert out is not None
        assert isinstance(out, tuple) and len(out) == 3


class TestNoFallThroughReturns:
    """Structural guard: a function annotated to return a non-None type must
    not have a code path that reaches its end without returning or raising.
    This is the class of bug above; scanning for it keeps it from returning."""

    def _fall_through_funcs(self, relpath: str) -> list[str]:
        src = (ROOT / relpath).read_text()
        tree = ast.parse(src)
        bad: list[str] = []
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            ret = fn.returns
            if ret is None:
                continue
            ann = ast.unparse(ret)
            # only functions that promise a real value
            if ann in ("None",) or ann.startswith("None |") or ann.endswith("| None"):
                continue
            body = fn.body
            if not body:
                continue
            last = body[-1]
            if isinstance(last, (ast.Return, ast.Raise)):
                continue
            # a loop whose every exit is a return/raise is fine, but a bare
            # `break` inside it reaches the end of the function
            breaks = [n for n in ast.walk(fn) if isinstance(n, ast.Break)]
            if breaks and isinstance(last, (ast.For, ast.While)):
                bad.append(f"{fn.name} (break at L{breaks[0].lineno})")
            elif isinstance(last, (ast.If, ast.With, ast.Try)):
                bad.append(fn.name)
        return bad

    def test_acquire_footage_candidate_has_no_fall_through(self):
        bad = self._fall_through_funcs("app/mcp/select.py")
        assert "acquire_footage_candidate" not in " ".join(bad), (
            f"fall-through return paths in select.py: {bad}")


class TestWidenedRequirementsReachTheDownloadGate:
    """`acquire_footage_candidate` halves requirements on every retry, but the
    post-download size gate read `opts` - which stages.py sets from the project
    output size and never changes. A retry passed the widened technical_filter
    and then died with "source 640x360 below required 1920x1080", so the widening
    never had any effect and scenes were dropped for want of footage."""

    def _setup(self, monkeypatch, tmp_path):
        from app.mcp import select as sel
        monkeypatch.setattr(sel, "downloads_dir", lambda pid: tmp_path)
        monkeypatch.setattr(sel, "http_download",
                            lambda *a, **k: {"size_bytes": 1024})
        monkeypatch.setattr(sel.ffmpeg, "probe",
                            lambda p: {"video": {"width": 640, "height": 360},
                                       "duration": 12.0})
        monkeypatch.setattr(sel.ffmpeg, "validate_media", lambda p: True)
        # the content gate decodes real frames; stub it so this test needs no
        # ffmpeg binary and stays about the SIZE gate it is named for
        monkeypatch.setattr(sel.ffmpeg, "verify_source_quality",
                            lambda *a, **k: {"ok": True, "reasons": []})
        import app.mcp.registry as reg
        monkeypatch.setattr(reg, "get", lambda sid: None)
        tmp_path.mkdir(parents=True, exist_ok=True)
        (tmp_path / "clip_x.mp4").write_bytes(b"x" * 1024)
        return sel

    def _cand(self):
        return {"candidate_id": "clip_x", "direct_url": "https://e.com/x.mp4",
                "scraper_id": "stock_pixabay", "title": "foggy forest"}

    def test_widened_requirements_are_honoured(self, monkeypatch, tmp_path):
        sel = self._setup(monkeypatch, tmp_path)
        out = sel._download_candidate(
            {"id": "p"}, self._cand(),
            opts={"min_width": 1920, "min_height": 1080},
            requirements={"min_width": 320, "min_height": 180})
        assert out["size_bytes"] == 1024

    def test_unwidened_still_rejects(self, monkeypatch, tmp_path):
        """The gate is not simply removed - an un-widened 1080p requirement
        must still reject a 360p source."""
        sel = self._setup(monkeypatch, tmp_path)
        with pytest.raises(RuntimeError, match="below required"):
            sel._download_candidate(
                {"id": "p"}, self._cand(),
                opts={"min_width": 1920, "min_height": 1080})


class TestDroppedSceneDoesNotLeaveUncoveredWords:
    """The failure that ended run yt-6a984a0f-8b2847: dropping a footage-less
    scene left its words with no event, and timeline validation rejected the
    chunk after ~40 minutes of work."""

    def _chunk_scenes(self):
        chunk = {"id": "ck04-00", "word_start": 0, "word_end": 29}
        # three scenes; the first two were dropped for lack of footage
        scenes = [
            {"id": "s2", "index": 2, "word_start": 20, "word_end": 29},
        ]
        return chunk, scenes

    def test_survivor_absorbs_the_orphaned_words(self):
        from app.pipeline.stages import _retile_words
        chunk, scenes = self._chunk_scenes()
        out = _retile_words(chunk, scenes)
        assert out[0]["word_start"] == 0
        assert out[0]["word_end"] == 29

    def test_full_range_is_covered_contiguously(self):
        from app.pipeline.stages import _retile_words
        chunk = {"id": "c", "word_start": 5, "word_end": 34}
        scenes = [{"id": "s1", "index": 0, "word_start": 12, "word_end": 19},
                  {"id": "s3", "index": 2, "word_start": 28, "word_end": 31}]
        out = _retile_words(chunk, scenes)
        assert out[0]["word_start"] == 5
        assert out[0]["word_end"] == out[1]["word_start"] - 1
        assert out[1]["word_end"] == 34
        # every word in the chunk is covered exactly once
        covered = []
        for s in out:
            covered += list(range(s["word_start"], s["word_end"] + 1))
        assert covered == list(range(5, 35))

    def test_source_scenes_are_not_mutated(self):
        """Audio planning and the blueprint still read the recorded scene
        boundaries, so retile must copy."""
        from app.pipeline.stages import _retile_words
        chunk = {"id": "c", "word_start": 0, "word_end": 9}
        scenes = [{"id": "s0", "index": 0, "word_start": 4, "word_end": 9}]
        _retile_words(chunk, scenes)
        assert scenes[0]["word_start"] == 4
        assert scenes[0]["word_end"] == 9


class _StubCtx:
    def __init__(self, proj):
        self._proj = proj
        self.events = []
        self.ops = []

    def proj(self):
        return self._proj

    def stage(self, *a, **k):
        pass

    def stage_done(self, *a, **k):
        pass

    def save(self, proj):
        pass

    def emit(self, name, payload, *a, **k):
        self.events.append((name, payload))

    def llm(self, op_id, context, extra_instructions=None, required=True):
        """The budget gate is gone, so the planner IS asked.  Answer with
        None: the point of this test is that the DETERMINISTIC timeline
        builder covers every word when the model contributes nothing."""
        self.ops.append(op_id)
        return None


def _word(i, wps=2.5):
    return {"i": i, "word": f"w{i}", "start": round(i / wps, 3),
            "end": round((i + 1) / wps, 3)}


class TestTimelineWiringEndToEnd:
    """Runs the REAL stage_chunk_timeline on a chunk whose opening scenes have
    no footage - the exact shape that killed run yt-6a984a0f-8b2847. Asserting
    on _retile_words alone would pass even with the call site removed, which is
    how a fix that is not wired in gets reported as done."""

    def _proj(self):
        scenes = []
        for i in range(3):
            scenes.append({
                "id": f"ck04-00-s00{i}", "index": i,
                "word_start": i * 10, "word_end": i * 10 + 9,
                "intent": "keep going", "visual_subject": "fog over water",
                "keywords": ["fog"], "min_duration": 3, "max_duration": 30,
                "transition_in": "cut",
                # the first two scenes got no footage and were dropped
                "candidate": ({"candidate_id": "clip_ok", "file": "/x.mp4",
                               "duration": 40.0, "source": "coverr.co",
                               "title": "foggy water"} if i == 2 else None),
            })
        return {"id": "yt-wire", "inputs": {"style": "cinematic"},
                "transcript": {"words": [_word(i) for i in range(30)]},
                "chunks": [{"id": "ck04-00", "index": 0, "chapter_index": 1,
                            "style": "cinematic", "title": "c",
                            "word_start": 0, "word_end": 29,
                            "start_s": 0.0, "end_s": 12.0,
                            "scenes": scenes, "status": "running"}]}

    def test_dropped_opening_scenes_do_not_fail_validation(self, monkeypatch):
        from app.pipeline import stages
        proj = self._proj()
        ctx = _StubCtx(proj)
        stages.stage_chunk_timeline(ctx, proj, "ck04-00")
        assert "timeline_planning" in ctx.ops, \
            "the planner is no longer budget-skipped — it must be asked"
        events = proj["chunks"][0]["timeline"]["events"]
        covered = []
        for ev in events:
            covered += list(range(ev["word_start"], ev["word_end"] + 1))
        assert covered == list(range(30)), (
            f"words uncovered by events: "
            f"{sorted(set(range(30)) - set(covered))[:8]}")
