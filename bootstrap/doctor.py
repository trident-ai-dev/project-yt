"""Environment doctor — detects the REAL runtime environment (spec §38/§40).

Detects Termux/Android, architecture, Python, FFmpeg and saved NVIDIA
credentials for cloud-only Parakeet CTC ASR.
"""
from __future__ import annotations



import platform
import shutil
import subprocess
import sys
from pathlib import Path

from .manifest import (PYTHON_MIN, is_termux, platform_id)

CHECK_ORDER = ["termux", "arch", "python", "pip", "core_deps", "ffmpeg",
               "ffprobe", "curl", "parakeet_asr"]

CORE_MODULES = ("fastapi", "uvicorn", "multipart", "requests")


def check_core_deps() -> dict:
    """The server stack (fastapi/uvicorn/multipart/requests) must be
    importable, or the server dies at boot with a ModuleNotFoundError
    and the user only sees 'server exited'.  The bootstrap installs
    them on first run."""
    missing: list[str] = []
    for name in CORE_MODULES:
        try:
            __import__(name)
        except ImportError:
            missing.append(name)
    if not missing:
        return {"ok": True, "name": "Server deps",
                "detail": "fastapi, uvicorn, multipart, requests — all importable"}
    return {"ok": False, "name": "Server deps",
            "detail": f"missing: {', '.join(missing)} — "
                      "'yt doctor --fix' installs them"}


def check_termux() -> dict:
    return {"ok": True, "name": "Termux",
            "detail": "Termux environment detected" if is_termux()
            else "not Termux (dev or other Linux) — launcher works anyway"}


def check_arch() -> dict:
    arch = platform_id()
    return {"ok": arch in ("arm64", "x86_64", "arm"), "name": "Architecture",
            "detail": f"{platform.machine()} ({arch})"}


def check_python() -> dict:
    ver = sys.version_info[:3]
    ok = ver >= PYTHON_MIN
    return {"ok": ok, "name": "Python",
            "detail": f"{sys.version.split()[0]} (min {'.'.join(map(str, PYTHON_MIN))})"}


def check_pip() -> dict:
    try:
        import pip  # noqa: F401
        return {"ok": True, "name": "pip", "detail": f"pip {pip.__version__}"}
    except ImportError:
        return {"ok": False, "name": "pip", "detail": "pip not importable"}


def check_ffmpeg() -> dict:
    path = shutil.which("ffmpeg")
    if not path:
        return {"ok": False, "name": "FFmpeg",
                "detail": "not found — install with: pkg install ffmpeg"}
    try:
        out = subprocess.run([path, "-version"], capture_output=True, text=True,
                             timeout=20, check=True).stdout.splitlines()[0]
        return {"ok": True, "name": "FFmpeg", "detail": out[:60]}
    except Exception as exc:
        return {"ok": False, "name": "FFmpeg", "detail": f"broken: {exc}"}


def check_ffprobe() -> dict:
    path = shutil.which("ffprobe")
    return ({"ok": True, "name": "ffprobe", "detail": path} if path
            else {"ok": False, "name": "ffprobe", "detail": "not found (part of ffmpeg)"})


def check_curl() -> dict:
    path = shutil.which("curl") or shutil.which("wget")
    return ({"ok": True, "name": "HTTP tool", "detail": path or "python fallback"}
            if path else {"ok": True, "name": "HTTP tool",
                          "detail": "using python requests (no curl needed)"})


def check_parakeet_asr() -> dict:
    """Check whether ASR has saved NVIDIA credentials; no local model is needed."""
    try:
        from app.transcription.engine import configured_provider_count
        count = configured_provider_count()
        if count:
            return {"ok": True, "name": "NVIDIA Parakeet ASR",
                    "detail": f"Parakeet CTC 1.1B ASR ready; {count} saved NVIDIA provider(s) in failover order"}
        return {"ok": False, "name": "NVIDIA Parakeet ASR",
                "detail": "no enabled NVIDIA provider has a saved API key"}
    except Exception as exc:
        return {"ok": False, "name": "NVIDIA Parakeet ASR",
                "detail": f"provider check failed: {type(exc).__name__}"}


def run_all() -> list[dict]:
    checks = []
    for name in CHECK_ORDER:
        fn = globals().get(f"check_{name}")
        try:
            res = fn()
        except Exception as exc:  # doctor must never crash
            res = {"ok": False, "name": name, "detail": f"check crashed: {exc}"}
        checks.append(res)
    return checks


def summary(checks: list[dict]) -> dict:
    ok = [c for c in checks if c.get("ok")]
    bad = [c for c in checks if not c.get("ok")]
    return {"total": len(checks), "ok": len(ok), "problems": len(bad),
            "missing": [c["name"] for c in bad], "checks": checks}


def print_report() -> dict:
    checks = run_all()
    print("PROJECT YT — ENVIRONMENT DOCTOR")
    print("=" * 34)
    for c in checks:
        mark = "✓" if c.get("ok") else "!"
        print(f"{mark} {c['name']}: {c['detail']}")
    print("=" * 34)
    s = summary(checks)
    if s["problems"]:
        print(f"→ {s['problems']} problem(s): {', '.join(s['missing'])}")
        print("  Run 'yt doctor --fix' to install missing dependencies.")
    else:
        print("→ All checks passed. Server can start.")
    return s


if __name__ == "__main__":
    print_report()
