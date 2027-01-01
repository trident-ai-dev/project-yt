from __future__ import annotations
import json
import os
import shutil
import tempfile
import threading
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
_LOCK = threading.RLock()


def load() -> dict:
    """Read config.json. A missing file means defaults; corrupt JSON raises."""
    with _LOCK:
        try:
            text = CONFIG.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("config.json must contain a JSON object")
        return data


def save(cfg: dict) -> None:
    with _LOCK:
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


def _read_secrets_strict() -> dict:
    """Missing file means no keys; a corrupt file must never be overwritten."""
    try:
        text = SECRETS.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("secrets.json must contain a JSON object")
    return data


def secrets() -> dict:
    try:
        data = _read_secrets_strict()
        try:
            SECRETS.chmod(0o600)
        except OSError:
            pass
        return data
    except (OSError, ValueError, TypeError):
        return {}


def set_secret(provider_id: str, value: str | None) -> None:
    """Atomic single-key update. Refuses to wipe keys on a corrupt file."""
    with _LOCK:
        data = _read_secrets_strict()
        if value:
            data[str(provider_id)] = str(value)
        else:
            data.pop(str(provider_id), None)
        atomic_json(SECRETS, data)


def provider_records() -> list[dict]:
    rows = []
    providers = load().get("providers", [])
    if not isinstance(providers, list):
        raise ValueError("Project YT config providers must be a list")
    sec = secrets()
    for p in providers:
        if not isinstance(p, dict):
            continue
        if p.get("enabled", True):
            q = dict(p)
            q["api_key"] = sec.get(q.get("id", ""), "")
            rows.append(q)

    def _priority(item: dict) -> int:
        try:
            return int(item.get("priority", 50))
        except (TypeError, ValueError):
            return 50

    rows.sort(key=_priority)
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
