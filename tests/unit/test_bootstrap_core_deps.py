"""Bootstrap core-deps tests (found on the real phone).

Regressed gap: the bootstrap never installed the server stack
(fastapi/uvicorn/python-multipart/requests), so on a fresh phone the
server died at boot with a ModuleNotFoundError and the launcher only
reported 'server exited'.  The doctor didn't even check for them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class TestDoctorCoreDeps:
    def test_all_present(self, home):
        from bootstrap import doctor
        res = doctor.check_core_deps()
        assert res["ok"] is True
        assert "importable" in res["detail"]

    def test_missing_reported(self, monkeypatch):
        from bootstrap import doctor
        monkeypatch.setitem(sys.modules, "requests", None)
        res = doctor.check_core_deps()
        assert res["ok"] is False
        assert "requests" in res["detail"]

    def test_doctor_never_crashes_on_hidden_module(self, monkeypatch):
        from bootstrap import doctor
        monkeypatch.setitem(sys.modules, "multipart", None)
        res = doctor.run_all()
        names = {c["name"] for c in res}
        assert "Server deps" in names


class TestInstallerCoreDeps:
    def test_idempotent_no_pip_when_importable(self, monkeypatch):
        from bootstrap import installer
        calls = []
        monkeypatch.setattr(installer.subprocess, "run",
                            lambda *a, **k: calls.append(a))
        assert installer.install_core_deps() is True
        assert not calls, "must not shell out when everything imports"

    def test_import_error_captures_real_reason(self, monkeypatch):
        from bootstrap import installer
        monkeypatch.setitem(sys.modules, "fastapi", None)
        err = installer._import_error("fastapi")
        assert err is not None
        assert "Error" in err and "fastapi" in err

    def test_fallthrough_to_pydantic_v1_variant(self, monkeypatch):
        """REAL phone case: pip rc=0 but fastapi won't import (broken
        pydantic-core wheel) → variant 2 (pydantic<2) must be tried and
        must succeed — the old code raised before trying it."""
        from bootstrap import installer
        # This test is about the NON-Termux fallthrough (two pip variants).
        # Without pinning is_termux it silently exercises the Termux branch on
        # a real phone - which purges both sites then installs (3 commands) -
        # and the len(cmds) == 2 assertion fails even though nothing is broken.
        # The Termux path has its own test below.
        monkeypatch.setattr(installer, "is_termux", lambda: False)
        monkeypatch.setitem(sys.modules, "fastapi", None)
        cmds: list[list] = []
        calls = {"n": 0}

        class FakeRes:
            returncode = 0
            stdout = ""
            stderr = ""

        def fake_run(cmd, **kwargs):
            cmds.append(cmd)
            calls["n"] += 1
            if calls["n"] >= 2:
                # pip "fixes" the install on the second variant
                sys.modules.pop("fastapi", None)
            return FakeRes()

        monkeypatch.setattr(installer.subprocess, "run", fake_run)
        assert installer.install_core_deps() is True
        assert len(cmds) == 2, "both variants must be attempted"
        assert "pydantic<2" in cmds[1]

    def test_termux_purges_then_pins_both_sites(self, monkeypatch):
        """Termux: purge stale copies (user+system), then install the
        pinned stack into BOTH sites — a newest-fastapi shadow in
        ~/.local was making the pinned system install look broken."""
        from bootstrap import installer
        monkeypatch.setattr(installer, "is_termux", lambda: True)
        monkeypatch.setitem(sys.modules, "multipart", None)
        cmds: list[list] = []

        class FakeRes:
            returncode = 0
            stdout = ""
            stderr = ""

        def fake_run(cmd, **kwargs):
            cmds.append(cmd)
            sys.modules.pop("multipart", None)   # pretend pip fixed it
            return FakeRes()

        monkeypatch.setattr(installer.subprocess, "run", fake_run)
        assert installer.install_core_deps() is True
        uninstalls = [c for c in cmds if "uninstall" in c]
        installs = [c for c in cmds if "install" in c]
        assert len(uninstalls) == 2, "both purge variants must run"
        assert "fastapi" in uninstalls[0]
        assert len(installs) == 1, "stops after the first successful install"
        joined = " ".join(installs[0])
        assert "pydantic<2" in joined
        assert "fastapi==0.125.0" in joined
        assert "--upgrade" in joined

    def test_all_variants_fail_raises_with_diagnostics(self, monkeypatch):
        from bootstrap import installer
        # Same reason as the test above: this asserts the non-Termux two-variant
        # behaviour, so is_termux must be pinned or a real phone takes the
        # purge-both-sites branch and the command count differs.
        monkeypatch.setattr(installer, "is_termux", lambda: False)
        monkeypatch.setitem(sys.modules, "fastapi", None)
        cmds: list[list] = []

        class FakeRes:
            returncode = 0
            stdout = ""
            stderr = ""

        def fake_run(cmd, **kwargs):
            cmds.append(cmd)
            return FakeRes()

        monkeypatch.setattr(installer.subprocess, "run", fake_run)
        with pytest.raises(RuntimeError, match="import failed"):
            installer.install_core_deps()
        assert len(cmds) == 2

def test_run_bootstrap_checks_cloud_asr_after_server_deps(monkeypatch, tmp_path):
    from bootstrap import installer
    from app.transcription import engine
    order = []
    monkeypatch.setattr(installer, "install_core_deps",
                        lambda: order.append("server-deps") or True)
    monkeypatch.setattr(engine, "configured_provider_count", lambda: 2)
    monkeypatch.setenv("PROJECT_YT_HOME", str(tmp_path))
    result = installer.run_bootstrap()
    assert result["ok"] is True
    assert order == ["server-deps"]
    assert [entry["component"] for entry in result["report"]] == [
        "server-deps", "nvidia-parakeet-asr"
    ]
    assert all(entry["state"] == "ok" for entry in result["report"])
