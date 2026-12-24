"""Launcher regression tests (spec §39/§52 — `yt` must work from anywhere).

Regressed bug found on a real phone: `yt doctor` failed with
`ModuleNotFoundError: No module named 'bootstrap'` when invoked through
the installed `$PREFIX/bin/yt` SYMLINK.  `APP_DIR` was computed from
`$0` (the symlink's directory = the bin dir), so every command ran from
the wrong place.  Direct invocation (`./launcher/yt doctor`) worked,
which is why the sandbox tests never caught it.

These tests invoke the launcher through a symlink on PATH — the exact
shape of a phone install — and assert the report actually loads.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "launcher" / "yt"


def _run_yt(bin_dir: Path, home: Path, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    env["PROJECT_YT_HOME"] = str(home)
    return subprocess.run(
        ["bash", str(bin_dir / "yt"), *args],
        capture_output=True, text=True, timeout=180,
        cwd=str(ROOT.parent),          # far away from the source tree
        env=env,
    )


class TestLauncherSymlink:
    def test_doctor_via_symlink_loads_bootstrap(self, tmp_path):
        """`yt doctor` through the installed symlink must resolve the app
        directory (regression: ModuleNotFoundError: bootstrap)."""
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        (bin_dir / "yt").symlink_to(LAUNCHER)
        home = tmp_path / "home"
        home.mkdir()

        res = _run_yt(bin_dir, home, "doctor")

        assert res.returncode == 0, res.stderr[-400:]
        assert "ModuleNotFoundError" not in res.stderr + res.stdout, (
            f"launcher ran from the wrong directory:\n{res.stderr[-400:]}")
        assert "ENVIRONMENT DOCTOR" in res.stdout

    def test_version_and_status_via_symlink(self, tmp_path):
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        (bin_dir / "yt").symlink_to(LAUNCHER)
        home = tmp_path / "home"
        home.mkdir()

        v = _run_yt(bin_dir, home, "version")
        assert v.returncode == 0, v.stderr[-300:]
        assert "Project YT" in v.stdout

        s = _run_yt(bin_dir, home, "status")
        assert s.returncode == 0, s.stderr[-300:]
        assert "running" in s.stdout or "not running" in s.stdout

    @pytest.mark.skipif(sys.platform == "win32", reason="posix only")
    def test_direct_invocation_still_works(self, tmp_path):
        """The symlink fix must not break plain `./launcher/yt doctor`."""
        home = tmp_path / "home"
        home.mkdir()
        env = dict(os.environ)
        env["PROJECT_YT_HOME"] = str(home)
        res = subprocess.run(
            ["bash", str(LAUNCHER), "doctor"],
            capture_output=True, text=True, timeout=180,
            cwd=str(ROOT), env=env)
        assert res.returncode == 0, res.stderr[-300:]
        assert "ENVIRONMENT DOCTOR" in res.stdout
