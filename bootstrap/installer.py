"""Cloud-only bootstrap for the Project YT runtime.

Installs server dependencies and verifies that at least one NVIDIA provider
credential is saved for Parakeet CTC ASR. It never downloads/builds a local
speech-recognition model.
"""
from __future__ import annotations

import subprocess
import sys
import time

from .manifest import is_termux, load_manifest, mark_component, platform_id, save_manifest


def _log(msg: str) -> None:
    print(f"  {msg}", flush=True)


def _import_error(name: str) -> str | None:
    """None when importable, else a compact diagnostic string.

    Captures the REAL reason (ImportError / OSError from a broken
    compiled wheel / missing symbol) so the bootstrap report can say
    exactly what failed instead of a generic 'not importable'.
    """
    try:
        __import__(name)
        return None
    except Exception as exc:  # noqa: BLE001 — diagnose everything
        return f"{type(exc).__name__}: {str(exc)[:160]}"


def install_core_deps() -> bool:
    """Install the SERVER stack (fastapi/uvicorn/multipart/requests).

    Without this the server dies at boot with a ModuleNotFoundError and
    the user only sees 'server exited'.

    Android/Termux reality (found on the phone, verified against PyPI
    metadata):
      - pydantic v2's compiled core (pydantic-core) publishes NO
        bionic-compatible wheel and pip cannot build it (needs rustc) —
        pydantic v2 can never load on a phone.
      - fastapi 0.126.0 was the FIRST release to require pydantic>=2.7
        (PyPI requires_dist). The newest v1-compatible fastapi is
        0.125.0 — it imports `TypeAdapter` conditionally and works
        with pure-python pydantic 1.10.x.
      - Termux pip installs into ~/.local by default (user site), and
        python searches user site BEFORE system site-packages: a
        newest-fastapi copy left in ~/.local by an earlier run SHADOWS
        the pinned system install, and the import keeps failing with
        "TypeAdapter" even though the pinned install succeeded.
    So on Termux we PURGE every stale copy first, then install the
    pinned stack into BOTH sites — whichever site wins python's path
    order, it holds the correct versions.  Every step is verified by
    actually importing the modules — pip's exit code is never trusted.
    """
    needed: list[str] = []
    for name in ("fastapi", "uvicorn", "multipart", "requests"):
        if _import_error(name):
            needed.append(name)
    if not needed:
        _log("server deps (fastapi/uvicorn/multipart/requests) already importable")
        return True
    _log("installing server deps (pip)…")
    py = sys.executable
    base = [py, "-m", "pip", "install", "--quiet", "--upgrade"]
    pinned = ["pydantic<2", "fastapi==0.125.0", "uvicorn",
              "python-multipart", "requests"]
    if is_termux():
        # 1. purge: remove every old copy (user site AND system) so no
        #    shadowing newest-fastapi can survive
        for extra in ([], ["--break-system-packages"]):
            try:
                subprocess.run(
                    [py, "-m", "pip", "uninstall", "-y", *extra,
                     "fastapi", "pydantic", "starlette", "uvicorn",
                     "python-multipart", "requests"],
                    capture_output=True, text=True, timeout=600)
            except Exception as exc:
                # purge is best-effort; the installs below decide
                _log(f"note: dependency purge failed ({type(exc).__name__}: {exc})")
        # 2. install the pinned stack into BOTH sites (user site first —
        #    pip's natural target on Termux — then system as backup)
        variants = [base + pinned,
                    base + ["--break-system-packages"] + pinned]
    else:
        variants = [
            base + ["fastapi", "uvicorn", "python-multipart", "requests"],
            base + pinned,
        ]
    diagnostics: list[str] = []
    for i, cmd in enumerate(variants):
        try:
            res = subprocess.run(cmd, capture_output=True, text=True,
                                 timeout=1800)
        except subprocess.TimeoutExpired as exc:
            diagnostics.append(f"variant {i + 1}: pip timed out: {exc}")
            continue
        if res.returncode != 0:
            diagnostics.append(f"variant {i + 1}: pip failed: "
                               f"{(res.stderr or res.stdout)[-500:]}")
            continue
        # pip said ok — VERIFY by importing; fall through to the next
        # variant when something still won't load (never trust rc alone)
        still_broken = [n for n in ("fastapi", "uvicorn", "multipart", "requests")
                        if _import_error(n)]
        if not still_broken:
            _log("server deps installed and import-verified")
            try:
                import fastapi as _fastapi
                import pydantic as _pydantic
                _log(f"fastapi {_fastapi.__version__} at {_fastapi.__file__} "
                     f"(pydantic {getattr(_pydantic, 'VERSION', '?')})")
            except Exception as exc:
                _log(f"note: could not read installed versions "
                     f"({type(exc).__name__}: {exc})")
            return True
        diagnostics.append("variant %d: pip ok but import failed → %s"
                           % (i + 1, "; ".join(f"{n}: {_import_error(n)}"
                                               for n in still_broken)))
    raise RuntimeError("; ".join(diagnostics))



def run_bootstrap(audio_path: str | None = None) -> dict:
    """Install the server stack and verify cloud ASR credentials; no local model."""
    del audio_path
    report: list[dict] = []
    manifest = load_manifest()
    manifest["platform"] = {
        "id": platform_id(), "termux": is_termux(),
        "python": sys.version.split()[0],
    }
    components = manifest.setdefault("components", {})
    for obsolete in ("faster-whisper", "whisper-cpp", "whisper-small",
                     "whisper-model", "transcription-smoke"):
        components.pop(obsolete, None)
    save_manifest(manifest)

    try:
        install_core_deps()
        report.append({
            "component": "server-deps", "state": "ok",
            "action": "fastapi/uvicorn/multipart/requests installed or verified",
        })
        mark_component(manifest, "server-deps", "ok", ts=time.time())
    except Exception as exc:
        report.append({"component": "server-deps", "state": "failed",
                       "action": str(exc)[-400:]})
        mark_component(manifest, "server-deps", "failed", error=str(exc))
        return {"ok": False, "report": report}

    try:
        from app.transcription.engine import configured_provider_count
        count = configured_provider_count()
        if count < 1:
            raise RuntimeError("No enabled NVIDIA provider with a saved API key is available")
        detail = f"Parakeet CTC 1.1B ASR configured; {count} NVIDIA provider credential(s) available for priority-ordered failover"
        report.append({"component": "nvidia-parakeet-asr", "state": "ok",
                       "action": detail})
        mark_component(manifest, "nvidia-parakeet-asr", "ok",
                       providers=count, model="nvidia/parakeet-ctc-1.1b-asr",
                       engine="cloud-only", ts=time.time())
    except Exception as exc:
        report.append({"component": "nvidia-parakeet-asr", "state": "failed",
                       "action": str(exc)[-400:]})
        mark_component(manifest, "nvidia-parakeet-asr", "failed", error=str(exc))

    save_manifest(manifest)
    return {"ok": all(item.get("state") == "ok" for item in report),
            "report": report}


if __name__ == "__main__":
    print("PROJECT YT — CLOUD ASR BOOTSTRAP")
    print("=" * 34)
    result = run_bootstrap()
    print("=" * 34)
    for entry in result["report"]:
        print(f"{'✓' if entry['state'] == 'ok' else '!'} {entry['component']}: {entry['action']}")
    if result["ok"]:
        print("Bootstrap OK")
        sys.exit(0)
    print("Bootstrap FAILED — see errors above")
    sys.exit(1)
