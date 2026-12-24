"""Path resolution for Project YT runtime.

The runtime home is portable and independent of the source tree:
  1. $PROJECT_YT_HOME if set
  2. otherwise  ~/.project-yt

No development-workspace absolute paths are ever assumed.
"""
from __future__ import annotations

import os
from pathlib import Path


def home() -> Path:
    """Runtime home directory (persistent app data)."""
    env = os.environ.get("PROJECT_YT_HOME")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".project-yt"


def ensure_home() -> Path:
    h = home()
    for sub in (
        "projects", "logs", "cache/llm", "cache/clips", "work", "work/.tmp",
        "models", "outputs", "run", "assets", "bin", "build",
    ):
        (h / sub).mkdir(parents=True, exist_ok=True)
    return h


def data_dir() -> Path:
    return home()


def projects_dir() -> Path:
    return home() / "projects"


def project_dir(project_id: str) -> Path:
    return projects_dir() / project_id


def work_dir(project_id: str | None = None) -> Path:
    base = home() / "work"
    return base if project_id is None else base / project_id


def downloads_dir(project_id: str) -> Path:
    return work_dir(project_id) / "downloads"


def render_dir(project_id: str) -> Path:
    return work_dir(project_id) / "render"


def outputs_dir() -> Path:
    return home() / "outputs"


def models_dir() -> Path:
    return home() / "models"


def bin_dir() -> Path:
    """Runtime helper binaries built for this device."""
    return home() / "bin"


def build_dir() -> Path:
    """Source checkouts / build trees for runtime-managed components."""
    return home() / "build"


def logs_dir() -> Path:
    return home() / "logs"


def cache_dir() -> Path:
    return home() / "cache"


def clip_cache_dir() -> Path:
    """Persistent, content-verified store of disposable downloaded media."""
    return home() / "cache" / "clips"


def media_cache_lease_dir() -> Path:
    """Tiny per-project leases for media cache entries on platforms where
    hardlinks are unavailable."""
    return home() / "cache" / ".media_leases"


def llm_cache_dir() -> Path:
    return home() / "cache" / "llm"


def config_path() -> Path:
    return home() / "config.json"


def secrets_path() -> Path:
    return home() / "secrets.json"


def pid_path() -> Path:
    return home() / "run" / "server.pid"


def manifest_path(project_id: str) -> Path:
    return project_dir(project_id) / "project.json"


def events_path(project_id: str) -> Path:
    return project_dir(project_id) / "events.jsonl"


def project_log_path(project_id: str) -> Path:
    return project_dir(project_id) / "pipeline.log"


def source_root() -> Path:
    """Directory of the application source tree (this file's parent's parent)."""
    return Path(__file__).resolve().parent.parent
