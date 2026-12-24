"""Runtime dependency manifest (spec §38).

Declares every runtime dependency with version checks, sources and
checksums where available. If a dependency exists and works → skip.
Missing → install. Broken → repair. Wrong version → upgrade only when
necessary.
"""
from __future__ import annotations

import json
import platform
from pathlib import Path

PYTHON_MIN = (3, 9)


def platform_id() -> str:
    machine = platform.machine().lower()
    if machine in ("aarch64", "arm64"):
        return "arm64"
    if machine in ("x86_64", "amd64"):
        return "x86_64"
    if machine.startswith("arm"):
        return "arm"
    return machine


def is_termux() -> bool:
    import os
    return bool(os.environ.get("PREFIX", "").startswith("/data/data/com.termux")) \
        or os.path.exists("/data/data/com.termux")


def manifest_path() -> Path:
    from app.paths import home
    return home() / "runtime_manifest.json"


def load_manifest() -> dict:
    try:
        return json.loads(manifest_path().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"components": {}}


def save_manifest(manifest: dict) -> None:
    manifest_path().parent.mkdir(parents=True, exist_ok=True)
    manifest_path().write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def mark_component(manifest: dict, name: str, state: str, **fields) -> None:
    comp = manifest.setdefault("components", {}).setdefault(name, {})
    comp.update({"state": state, **fields})
    save_manifest(manifest)
