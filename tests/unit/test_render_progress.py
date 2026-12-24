from __future__ import annotations

import subprocess
import sys
import time

import pytest

from ytv2 import media


def test_progress_runner_streams_structured_records_and_preserves_both_pipes():
    command = [sys.executable, "-c",
               "import sys,time; "
               "print('frame=10\\nout_time=00:00:01.000000\\nspeed=1.0x\\nprogress=continue', flush=True); "
               "print('stderr-marker', file=sys.stderr, flush=True); "
               "time.sleep(0.05); "
               "print('frame=20\\nout_time=00:00:02.000000\\nspeed=1.5x\\nprogress=end', flush=True)"]
    seen = []
    result = media._run_with_progress(command, timeout=5, progress_callback=seen.append)
    assert result.returncode == 0
    assert "progress=continue" in result.stdout
    assert "stderr-marker" in result.stderr
    assert len(seen) == 2
    assert seen[0]["out_time"] == "00:00:01.000000"
    assert seen[1]["progress"] == "end"


def test_progress_callback_failure_does_not_break_media_process():
    result = media._run_with_progress(
        [sys.executable, "-c", "print('progress=end', flush=True)"],
        timeout=5, progress_callback=lambda _row: (_ for _ in ()).throw(ValueError("observer failure")),
    )
    assert result.returncode == 0
    assert "progress=end" in result.stdout


def test_progress_runner_terminates_timed_out_child_process():
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        media._run_with_progress(
            [sys.executable, "-c", "import time; time.sleep(10)"], timeout=0.1,
        )
    assert time.monotonic() - started < 4.0


def test_progress_runner_preserves_large_stdout_and_stderr():
    command = [sys.executable, "-c",
               "import sys; [print('stdout-line-%d' % i) for i in range(4000)]; "
               "[print('stderr-line-%d' % i, file=sys.stderr) for i in range(3000)]"]
    result = media._run_with_progress(command, timeout=5)
    assert result.returncode == 0
    assert result.stdout.count("stdout-line-") == 4000
    assert result.stderr.count("stderr-line-") == 3000
