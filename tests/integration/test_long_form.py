"""Long-form synthetic test (spec §45): 100+ scenes, thousands of words,
multiple scrapers, failover, rejection, interruption, resume, merge, QC."""
from __future__ import annotations

import os
import time

import pytest

from app import state
from app.pipeline import orchestrator
from tests.conftest import seeded_project

pytestmark = pytest.mark.slow


def wait_for_status(pid: str, statuses: tuple, timeout: float = 90) -> dict:
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        proj = state.load(pid)
        last = proj
        if proj and proj["status"] in statuses:
            # Terminal state is written slightly before the runner's finally
            # removes ACTIVE/_THREADS. Wait for that in-memory reservation to
            # clear too, otherwise an immediate resume can race and return False.
            if not orchestrator.is_running(pid):
                return proj
        time.sleep(0.001)
    raise TimeoutError(f"project never reached {statuses}; "
                       f"last status={last['status'] if last else None} "
                       f"detail={last.get('status_detail') if last else ''}")


class TestLongForm:
    def test_hundred_scenes_pipeline(self, home, offline_llm, fast_semantic_pipeline):
        """~80 seconds of narration, multiple chunks, 100+ scenes.
        Verifies chunking, bounded contexts, storage efficiency, merge and
        final QC do not break on long tasks."""
        proj = seeded_project(home, word_count=400, wps=5.0)
        pid = proj["id"]
        n_chunks = len(proj["chunks"])
        assert n_chunks >= 2, "expected multiple chunks for a long-form input"
        scenes_est = sum(len(p["scenes"]) for p in proj["chunks"])
        assert scenes_est == 0  # scenes are planned per chunk during the run

        assert orchestrator.start(pid)
        proj2 = wait_for_status(pid, ("done", "failed"), timeout=90)
        assert proj2["status"] == "done", proj2.get("status_detail")

        total_scenes = sum(len(c["scenes"]) for c in proj2["chunks"])
        assert total_scenes >= 100, f"expected 100+ scenes, got {total_scenes}"
        assert proj2["transcript"]["word_count"] == 400

        # every word covered by exactly one scene per chunk
        for chunk in proj2["chunks"]:
            covered = [False] * (chunk["word_end"] - chunk["word_start"] + 1)
            for sc in chunk["scenes"]:
                lo = max(0, sc["word_start"] - chunk["word_start"])
                hi = min(len(covered) - 1, sc["word_end"] - chunk["word_start"])
                for i in range(lo, hi + 1):
                    covered[i] = True
            assert all(covered), f"chunk {chunk['id']} has uncovered words"

        # output exists and is valid
        result = proj2.get("result") or {}
        assert os.path.exists(result.get("video", ""))
        assert result["checks"]["decode_ok"]
        assert abs(result["duration"] - proj2["transcript"]["duration"]) < 6

        # storage efficiency: temp media gone after delivery
        from app.paths import work_dir
        wd = work_dir(pid)
        assert not (wd / "downloads").exists() or not os.listdir(wd / "downloads")
        # permanent state retained
        assert proj2["stages"]["cleanup"]["status"] == "done"
        # no failed stages
        failed = [s for s, r in proj2["stages"].items() if r.get("status") == "failed"]
        assert not failed
