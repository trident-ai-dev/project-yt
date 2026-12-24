from __future__ import annotations
import json
import os
import shutil
import tempfile
from pathlib import Path

HOME = Path(os.environ.get("PROJECT_YT_HOME", str(Path.home() / ".project-yt"))).expanduser()
CONFIG = HOME / "config.json"
SECRETS = HOME / "secrets.json"
PROJECTS = HOME / "projects"
UPLOADS = HOME / "uploads"
OUTPUTS = HOME / "outputs"


def _tool_path(name: str) -> Path:
    """Resolve media tools through PATH or an explicit PROJECT_YT_*_PATH override."""
    override = os.environ.get(f"PROJECT_YT_{name.upper().replace('-', '_')}_PATH")
    return Path(override).expanduser() if override else Path(shutil.which(name) or name)


YTDLP = _tool_path("yt-dlp")
FFMPEG = _tool_path("ffmpeg")
FFPROBE = _tool_path("ffprobe")

def load() -> dict:
    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Project YT config.json must contain a JSON object")
    return data

def save(cfg: dict) -> None:
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="config.", suffix=".tmp", dir=CONFIG.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh, indent=2)
            fh.write("\n")
        os.replace(tmp, CONFIG)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass

def secrets() -> dict:
    try:
        data = json.loads(SECRETS.read_text(encoding="utf-8"))
        try:
            SECRETS.chmod(0o600)
        except OSError:
            pass
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}

def provider_records() -> list[dict]:
    rows = []
    providers = load().get("providers", [])
    if not isinstance(providers, list):
        raise ValueError("Project YT config providers must be a list")
    for p in providers:
        if not isinstance(p, dict):
            continue
        if p.get("enabled", True):
            q = dict(p)
            q["api_key"] = secrets().get(q.get("id", ""), "")
            rows.append(q)
    rows.sort(key=lambda x: int(x.get("priority", 50)))
    return rows

def scraper_enabled(category: str, selected: list[str] | None) -> bool:
    cfg = load().get("scrapers", {}).get(category, {})
    enabled = cfg.get("enabled", {})
    ids = [k for k, v in enabled.items() if v]
    if selected:
        return any(x in selected for x in ids)
    return bool(ids)

def project_dir(pid: str) -> Path:
    return PROJECTS / pid

def work_dir(pid: str) -> Path:
    return project_dir(pid) / "work"

def output_dir(pid: str) -> Path:
    return OUTPUTS / pid

def ensure_dirs(pid: str) -> None:
    project_dir(pid).mkdir(parents=True, exist_ok=True)
    work_dir(pid).mkdir(parents=True, exist_ok=True)
    output_dir(pid).mkdir(parents=True, exist_ok=True)

def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp, path)
        if Path(path) == SECRETS:
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
