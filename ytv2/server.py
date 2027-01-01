from __future__ import annotations
import asyncio
import json
import logging
import math
import mimetypes
import os
import re
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from . import config, media, pipeline, god_healer, media_apis
from app import storage
from app.version import APP_VERSION as RELEASE_VERSION, BUILD_ID as RELEASE_BUILD_ID

APP_NAME = "Project YT"
APP_VERSION = "2.0.0-deterministic"
STYLES = ("cinematic", "documentary", "tech", "nature", "vlog", "moody", "horror", "motivation")
PROVIDER_TYPES = {"openai_compatible", "anthropic", "ollama"}
ASPECTS = {"16:9": (16, 9), "9:16": (9, 16), "1:1": (1, 1)}
UI = Path(__file__).resolve().parents[1] / "server" / "static" / "index.html"
app = FastAPI(title=APP_NAME, version=APP_VERSION, docs_url=None, redoc_url=None)
ALLOWED = {".mp3",".wav",".m4a",".aac",".ogg",".opus",".flac",".mp4",".webm"}
REVIEW_AUDIO_ALLOWED = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".opus", ".flac", ".weba", ".webm", ".mp4"}
REVIEW_VIDEO_ALLOWED = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}
DEFAULT_UPLOAD_MAX_MB = 500

def _upload_max_mb(cfg: dict) -> int:
    """Return the configured upload ceiling; match the UI's documented 500 MB default."""
    try:
        value = int(cfg.get("limits", {}).get("upload_max_mb", DEFAULT_UPLOAD_MAX_MB))
    except (AttributeError, TypeError, ValueError):
        value = DEFAULT_UPLOAD_MAX_MB
    # The uploader explicitly advertises a 500 MB ceiling. Never report an
    # accidental zero/negative config value as a limit, and keep this UI/server
    # contract consistent even when the setting is absent or malformed.
    return min(DEFAULT_UPLOAD_MAX_MB, value) if value > 0 else DEFAULT_UPLOAD_MAX_MB

def _safe_name(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", name or "audio").strip(" .")
    return name[:120] or "audio"

def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return s[:80] or "video"


def _resolve_output_geometry(aspect: str, resolution: str, cfg: dict) -> tuple[int, int]:
    if aspect not in ASPECTS:
        raise HTTPException(400, f"unsupported aspect ratio: {aspect}")
    res = resolution.strip() if resolution else str(
        cfg.get("defaults", {}).get("resolutions", {}).get(aspect, "")
    ).strip()
    try:
        w_s, h_s = res.lower().split("x", 1)
        w, h = int(w_s), int(h_s)
    except (TypeError, ValueError):
        raise HTTPException(400, f"invalid resolution: {res or '<empty>'}")
    if w <= 0 or h <= 0:
        raise HTTPException(400, "resolution dimensions must be positive")
    aw, ah = ASPECTS[aspect]
    if w * ah != h * aw:
        raise HTTPException(400, f"resolution {w}x{h} does not match aspect {aspect}")
    # Bound allocations for the Android runtime. A crafted API request for an
    # enormous but ratio-correct frame can exhaust RAM in scaling/encoding.
    if max(w, h) > 1920 or w * h > 1920 * 1080:
        raise HTTPException(400, "resolution exceeds the supported 1080p delivery budget")
    return w, h

def _load(pid: str) -> dict:
    # Project IDs are path components, never arbitrary paths. Resolve both the
    # project directory and manifest to reject traversal and symlink escapes.
    if not re.fullmatch(r"yt-[A-Za-z0-9_-]{1,64}", str(pid or "")):
        raise HTTPException(404, "project not found")
    try:
        root = config.PROJECTS.resolve(strict=True)
        unresolved_project_path = root / pid
        if unresolved_project_path.is_symlink():
            raise HTTPException(404, "project not found")
        project_path = unresolved_project_path.resolve(strict=True)
        if (project_path.parent != root or project_path.name != pid
                or not project_path.is_dir()):
            raise HTTPException(404, "project not found")
        manifest_path = project_path / "manifest.json"
        if manifest_path.is_symlink() or manifest_path.resolve(strict=True).parent != project_path:
            raise HTTPException(404, "project not found")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise HTTPException(500, "project manifest is not a JSON object")
        return manifest
    except HTTPException:
        raise
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(404, "project not found") from exc

def _public(p: dict) -> dict:
    stages = p.get("stages", {})
    done = sum(1 for s in stages.values() if s.get("status") == "done")
    pct = round(done * 100 / len(stages)) if stages else 0
    now = time.time()
    elapsed = max(0, now - p.get("started_at", now))
    if p.get("status") == "done":
        elapsed = max(0, p.get("finished_at", now) - p.get("started_at", now))
    assets = p.get("assets", {})
    blueprint_scenes = (p.get("blueprint") or {}).get("scenes", [])
    video_assets = assets.get("video") or []
    image_assets = assets.get("images") or []
    visual_assets = video_assets + image_assets
    completed_scene_ids = {
        str(item.get("scene_id"))
        for item in visual_assets
        if item.get("scene_id") is not None
    }
    recorded_stats = p.get("stats") or {}
    learning = p.get("retrieval_learning") or {}
    learning_video = learning.get("video") if isinstance(learning.get("video"), list) else []
    learning_image = learning.get("image") if isinstance(learning.get("image"), list) else []

    return {
        "id": p["id"], "created_at": p["created_at"],
        "updated_at": p.get("updated_at", p["created_at"]),
        "status": p["status"], "status_detail": p.get("status_detail", ""),
        "inputs": {k:v for k,v in p["inputs"].items() if k != "audio_path"},
        "progress": {"percent": pct, "elapsed_s": round(elapsed,1),
                     "chunks_done": 0, "chunks_total": 0},
        "stats": {
            "scenes_done": len(completed_scene_ids),
            "scenes_total": len(blueprint_scenes),
            "downloads": len(video_assets) + len(image_assets) + len(assets.get("sfx",[])) +
                         (1 if assets.get("music") else 0),
            "videos": len(video_assets), "still_images": len(image_assets),
            "rejected_assets": int(recorded_stats.get("rejected_assets", 0) or 0),
            "prerated": int(recorded_stats.get("prerated", 0) or 0),
            "prerate_rejected": int(recorded_stats.get("prerate_rejected", 0) or 0),
            "downloads_avoided": int(recorded_stats.get("downloads_avoided", 0) or 0),
            "bytes_saved": int(recorded_stats.get("bytes_saved", 0) or 0),
            "llm_calls": int(p.get("llm_calls", 0)),
            "llm_calls_saved": int(recorded_stats.get("llm_calls_saved", 0) or 0),
            "api_fallbacks": int(recorded_stats.get("api_fallbacks", 0) or 0),
        },
        "has_result": bool(p.get("result")),
        "download_review": p.get("download_review"),
        "download_progress": p.get("download_progress"),
        "retrieval_learning": {
            "model_training": False,
            "strategy_count": int(learning.get("strategy_count") or 0),
            "video_profiles": len(learning_video),
            "image_profiles": len(learning_image),
            "updated_at": learning.get("updated_at"),
        },
        "result": {k:v for k,v in p["result"].items() if k != "checks"} if p.get("result") else None,
    }

def _provider_view(p: dict) -> dict:
    q = {k:v for k,v in p.items() if k != "api_key"}
    q.setdefault("models", [])
    q.setdefault("health", {})
    return q

def create_app(exit_cb=None, start_healer=False):
    """Return the v2 FastAPI app after bounded cache maintenance."""
    storage.maintain_cache()
    return app


@app.get("/")
async def index():
    return FileResponse(UI)

@app.get("/api/health")
async def health():
    return {"ok":True,"app":APP_NAME,"version":APP_VERSION,
            "release":RELEASE_VERSION,"build":RELEASE_BUILD_ID,"time":time.time()}

def _parakeet_provider_status() -> dict:
    try:
        from app.transcription.engine import configured_provider_count
        count = configured_provider_count()
        return {"ok": count > 0, "providers": count,
                "model": "nvidia/parakeet-ctc-1.1b-asr"}
    except Exception:
        return {"ok": False, "providers": 0,
                "model": "nvidia/parakeet-ctc-1.1b-asr"}


@app.get("/api/system/info")
async def system_info():
    st = os.statvfs(str(config.HOME))
    return {
        "version":APP_VERSION,"termux":"com.termux" in str(config.HOME),
        "arch":os.uname().machine,"ffmpeg":config.FFMPEG.exists(),
        "host":"127.0.0.1","port":int(config.load().get("server",{}).get("port",8642)),
        "parakeet_asr":_parakeet_provider_status(),
        "storage":{"disk_free_bytes":st.f_bavail*st.f_frsize},
    }

@app.get("/api/system/resources")
async def resources():
    st=os.statvfs(str(config.HOME))
    rss=0
    try:
        rss=int(Path("/proc/self/statm").read_text().split()[1])*os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError) as exc:
        logging.getLogger("ytv2.server").debug("RSS unavailable: %s", exc)
    try:
        project_bytes = int(storage.usage_report().get("permanent_total") or 0)
    except Exception:
        project_bytes = 0
    return {"ram":{"project_yt_mb":round(rss/1048576,1)},
            "storage":{"project_yt_bytes":project_bytes,"disk_free_bytes":st.f_bavail*st.f_frsize}}

@app.get("/api/doctor")
async def doctor():
    asr_status = _parakeet_provider_status()
    checks=[
        {"name":"FFmpeg","ok":config.FFMPEG.exists(),"detail":str(config.FFMPEG)},
        {"name":"NVIDIA Parakeet CTC ASR","ok":asr_status["ok"],
         "detail":f"{asr_status['providers']} saved NVIDIA provider(s); failover enabled"},
        {"name":"yt-dlp","ok":config.YTDLP.exists(),"detail":str(config.YTDLP)},
        {"name":"LLM provider","ok":bool(config.provider_records()),"detail":"Configured provider available"},
    ]
    return {"ok":all(x["ok"] for x in checks),"checks":checks}

@app.post("/api/doctor/fix")
async def doctor_fix():
    raise HTTPException(501, "automatic runtime installation is not available from the v2 server; use the documented bootstrap command")

def _request_server_shutdown(server: Any) -> None:
    """Ask the managed Uvicorn server to exit after the response is sent."""
    server.should_exit = True


@app.post("/api/server/stop")
async def stop_server(background_tasks: BackgroundTasks):
    server = getattr(app.state, "uvicorn_server", None)
    if server is None:
        raise HTTPException(503, "server shutdown is unavailable because this process is not managed by Project YT")
    background_tasks.add_task(_request_server_shutdown, server)
    return {"stopping": True}

@app.get("/api/projects")
async def list_projects():
    rows = []
    if not config.PROJECTS.exists():
        return {"projects": []}
    for d in sorted(config.PROJECTS.glob("yt-*"),
                    key=lambda p: p.lstat().st_mtime, reverse=True):
        try:
            rows.append(_public(_load(d.name)))
        except (OSError, ValueError, TypeError, KeyError, HTTPException) as exc:
            logging.getLogger("ytv2.server").debug(
                "ignored invalid project manifest %s: %s", d, exc
            )
    return {"projects": rows}

@app.post("/api/projects")
async def create_project(
    audio: UploadFile = File(...), style: str = Form("cinematic"),
    aspect: str = Form("16:9"), custom_style: str = Form(""),
    resolution: str = Form(""), fps: int = Form(24),
    providers: str | None = Form(None)
):
    cfg=config.load()
    if not custom_style.strip() and style not in STYLES:
        raise HTTPException(400, f"invalid style: {style}")
    ext=Path(audio.filename or "").suffix.lower()
    if ext not in ALLOWED: raise HTTPException(400,f"unsupported audio format {ext}")
    # Asset catalogues are selected automatically from API health. There are
    # no user-selectable scraper/source switches in the API-only pipeline.
    enabled={p.get("id") for p in cfg.get("providers",[]) if isinstance(p, dict) and p.get("enabled",True)}
    pchosen = sorted(enabled) if providers is None else list(dict.fromkeys(
        x.strip() for x in providers.split(",") if x.strip()))
    invalid_providers = sorted(set(pchosen) - enabled)
    if invalid_providers:
        raise HTTPException(400, "selected LLM provider is disabled or unknown: " + ", ".join(invalid_providers))
    if not pchosen: raise HTTPException(400,"select at least one enabled LLM provider")

    w, h = _resolve_output_geometry(aspect, resolution, cfg)
    try:
        fps = int(fps or 24)
    except (TypeError, ValueError):
        raise HTTPException(400, "fps must be an integer")
    if fps < 24 or fps > 30:
        raise HTTPException(400, "fps must be between 24 and 30")
    pid="yt-"+uuid.uuid4().hex[:14]
    config.ensure_dirs(pid)
    config.UPLOADS.mkdir(parents=True,exist_ok=True)
    dest=config.UPLOADS/f"{pid}-{_safe_name(audio.filename or 'audio')}"
    max_mb = _upload_max_mb(cfg)
    size=0
    with dest.open("wb") as fh:
        while True:
            b=await audio.read(1<<20)
            if not b: break
            size+=len(b)
            if size>max_mb*1048576:
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"audio upload exceeds the {max_mb} MB file-size limit")
            fh.write(b)
    try:
        inp=media.probe(dest)
        duration=inp["duration"]
        if duration<=0 or not inp["audio"]: raise ValueError("no audio")
    except Exception:
        dest.unlink(missing_ok=True); raise HTTPException(400,"uploaded file has no valid audio stream")

    now=time.time()
    obj={
        "id":pid,"created_at":now,"updated_at":now,"status":"queued",
        "status_detail":"v2 deterministic pipeline queued","started_at":now,
        "inputs":{
            "audio_path":str(dest),"audio_name":Path(audio.filename or "audio").name,
            "duration":round(duration,3),"style":custom_style.strip() or style,
            "aspect":aspect,"width":w,"height":h,"resolution":f"{w}x{h}","fps":fps,
            "llm_providers":pchosen},
        "slug":_slug(Path(audio.filename or "audio").stem),
        "stages":{},"events":[],"llm_calls":0
    }
    config.atomic_json(config.project_dir(pid)/"manifest.json",obj)
    pipeline.start(pid)
    return _public(obj)

@app.get("/api/projects/{pid}")
async def get_project(pid:str):
    p=_load(pid); out=_public(p)
    out["stages"]=p.get("stages",{}); out["qc"]=p.get("qc",{})
    out["blueprint"]=p.get("blueprint")
    out["download_progress"]=p.get("download_progress", {})
    out["download_summary"]=p.get("download_summary", {})
    return out

@app.get("/api/projects/{pid}/progress")
async def project_progress(pid:str): return _public(_load(pid))["progress"]

@app.get("/api/projects/{pid}/events")
async def project_events(pid: str, limit: int = 120):
    project = _load(pid)
    count = max(0, min(int(limit), 500))
    events = project.get("events") or []
    return {"events": events[-count:] if count else []}

@app.get("/api/projects/{pid}/logs")
async def project_logs(pid: str, lines: int = 300):
    _load(pid)
    count = max(0, min(int(lines), 1000))
    path = config.project_dir(pid) / "pipeline.log"
    if not path.exists() or count == 0:
        return {"lines": []}
    return {"lines": path.read_text(encoding="utf-8", errors="replace").splitlines()[-count:]}

@app.get("/api/projects/{pid}/result")
async def project_result(pid:str): return _load(pid).get("result") or {"ready":False}

@app.get("/api/projects/{pid}/video")
async def project_video(pid:str):
    r=_load(pid).get("result") or {}; path=r.get("video","")
    if not path:
        raise HTTPException(404, "video not ready")
    try:
        output_root = config.output_dir(pid).resolve(strict=True)
        video_path = Path(path).resolve(strict=True)
        if video_path.parent != output_root or not video_path.is_file():
            raise HTTPException(404, "video not ready")
    except HTTPException:
        raise
    except OSError as exc:
        raise HTTPException(404, "video not ready") from exc
    return FileResponse(str(video_path), media_type="video/mp4", filename=video_path.name)

@app.get("/api/projects/{pid}/poster")
async def project_poster(pid:str): raise HTTPException(404,"poster not generated by v2")

@app.get("/api/projects/{pid}/report")
async def project_report(pid: str):
    _load(pid)
    path = config.project_dir(pid) / "FINAL_REPORT.md"
    if not path.is_file() or path.is_symlink():
        raise HTTPException(404, "report not ready")
    return FileResponse(path, media_type="text/markdown", filename=path.name)

@app.post("/api/projects/{pid}/cancel")
async def cancel_project(pid:str):
    _load(pid)
    if not pipeline.cancel(pid): raise HTTPException(409,"project is not running")
    return {"ok":True}

@app.post("/api/projects/{pid}/pause")
async def pause_project(pid:str):
    _load(pid)
    if not pipeline.pause(pid): raise HTTPException(409,"project is not running")
    return {"ok":True}

@app.post("/api/projects/{pid}/download-review")
async def decide_project_download_review(pid: str, payload: dict):
    project = _load(pid)
    replacement = project.get("targeted_asset_replacement") or {}
    if replacement.get("status") in {"starting", "running"}:
        raise HTTPException(409, "Wait for the selected asset replacement to finish before proceeding or retrying.")
    decision = str(payload.get("decision") or "").strip().lower()
    if decision not in {"proceed", "retry"}:
        raise HTTPException(400, "decision must be proceed or retry")
    if decision == "proceed":
        coverage = (project.get("download_review") or {}).get("coverage") or {}
        incomplete = []
        for key, label in (("visuals", "visual slots (video or still image)"), ("sfx", "SFX"), ("music", "music")):
            part = (coverage.get("visuals") or coverage.get("stock_footage") or {}) if key == "visuals" else (coverage.get(key) or {})
            planned = int(part.get("planned") or 0)
            verified = int(part.get("found_and_verified") or 0)
            # A category omitted by the LLM (0 planned) is a valid skip.
            # Only block Proceed when a category has planned assets that are
            # still missing; preserve the zero-SFX LLM decision unchanged.
            if planned > 0 and verified < planned:
                incomplete.append(f"{label} {verified}/{planned}")
        if incomplete:
            raise HTTPException(
                409,
                "Cannot proceed until every LLM-planned required asset is downloaded and verified: "
                + ", ".join(incomplete) + ". Retry the missing assets.",
            )
    # Proceed only after the entire planned asset inventory is verified.
    try:
        accepted = pipeline.decide_download_review(pid, decision)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc

    if accepted:
        if decision == "proceed":
            return {"ok": True, "decision": "proceed", "message": "Asset checklist accepted"}
        # Let the paused worker persist retry state and exit, then resume from
        # its durable checkpoint so already-verified media is reused.
        deadline = time.monotonic() + 8.0
        while pipeline.running(pid) and time.monotonic() < deadline:
            await asyncio.sleep(0.1)
        if pipeline.running(pid):
            raise HTTPException(409, "Retry was saved, but the worker has not released yet; use Resume from Projects")
        latest = _load(pid)
        if latest.get("status") != "paused":
            raise HTTPException(409, f"Retry was saved but project is {latest.get('status')}; open the project and Resume")
        if not pipeline.resume(pid):
            raise HTTPException(409, "Could not restart the download stage; use Resume from Projects")
        return {"ok": True, "decision": "retry", "message": "Retrying missing assets; saved downloads will be reused"}

    # Termux may have restarted while the review was on screen. Recover that
    # durable pending decision instead of leaving the user's buttons unusable.
    latest = _load(pid)
    review = latest.get("download_review") or {}
    if (pipeline.running(pid)
            or latest.get("status") not in {"awaiting_review", "paused"}
            or review.get("state") != "pending"):
        raise HTTPException(409, "Asset review is no longer waiting for a choice; refresh the project")
    # Proceed accepts the reviewed inventory, including any missing slots.
    if decision == "proceed":
        review["decision"] = "proceed"
        review["state"] = "pending"
    else:
        review["decision"] = None
        review["state"] = "retrying"
        review["last_decision"] = "retry"
    latest["download_review"] = review
    stage = latest.setdefault("stages", {}).setdefault("download", {})
    stage["status"] = "pending"
    stage["detail"] = "Recovering the saved review decision and download checkpoints"
    stage.pop("finished", None)
    stage.pop("error", None)
    latest["status"] = "paused"
    latest["status_detail"] = "Recovering asset review after a server restart"
    latest["updated_at"] = time.time()
    pipeline._save(pid, latest)
    if not pipeline.resume(pid):
        raise HTTPException(409, "Could not recover this review; use Resume from Projects")
    message = ("Revalidating saved assets and applying your choice" if decision == "proceed"
               else "Retrying missing assets from the saved checkpoint")
    return {"ok": True, "decision": decision, "message": message}



@app.post("/api/projects/{pid}/refresh-sfx")
async def refresh_project_sfx(pid: str):
    project = _load(pid)
    review = project.get("download_review") or {}
    if project.get("status") not in {"awaiting_review", "paused"} or review.get("state") != "pending":
        raise HTTPException(409, "SFX-only refresh is available only while asset review is pending")
    try:
        started = pipeline.start_sfx_refresh(pid)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    if not started:
        raise HTTPException(409, "This project already has an active worker")
    return {
        "ok": True,
        "mode": "sfx_only",
        "message": "Fresh SFX source search/download started. Stock footage, music, timeline, and render are not part of this task.",
    }


def _require_pending_audio_review(project: dict) -> dict:
    review = project.get("download_review") or {}
    replacement = project.get("targeted_asset_replacement") or {}
    if replacement.get("status") in {"starting", "running"}:
        raise HTTPException(409, "Wait for the selected asset replacement to finish before changing another asset.")
    if project.get("status") not in {"awaiting_review", "paused"} or review.get("state") != "pending":
        raise HTTPException(409, "The download review is no longer waiting for changes; refresh the project.")
    return review


def _require_pending_asset_preview(project: dict) -> dict:
    review = project.get("download_review") or {}
    replacement = project.get("targeted_asset_replacement") or {}
    active_preview = (
        replacement.get("status") in {"starting", "running"}
        and project.get("status") in {"awaiting_review", "paused", "running"}
        and review.get("state") == "pending"
    )
    if not active_preview:
        return _require_pending_audio_review(project)
    return review


def _review_asset_item(review: dict, kind: str, index: int) -> dict:
    if kind not in {"video", "image", "music", "sfx"}:
        raise HTTPException(400, "Only video, still-image, music, and SFX assets can be reviewed here.")
    for item in review.get("items") or []:
        if not isinstance(item, dict) or str(item.get("index")) != str(index):
            continue
        actual = str(item.get("kind") or "")
        planned = str(item.get("planned_kind") or actual)
        if actual == kind or (kind == "video" and planned == "video"):
            return item
    raise HTTPException(404, "Selected asset slot was not found in this review.")


def _review_audio_item(review: dict, kind: str, index: int) -> dict:
    if kind not in {"music", "sfx"}:
        raise HTTPException(400, "Only music and SFX can be removed or manually replaced here.")
    return _review_asset_item(review, kind, index)


def _review_audio_row(project: dict, kind: str, index: int) -> dict | None:
    checkpoint = project.get("download_checkpoint") or {}
    for row in checkpoint.get("rows") or []:
        if isinstance(row, dict) and str(row.get("kind") or "") == kind and str(row.get("index")) == str(index):
            return row
    return None


def _safe_review_audio_path(pid: str, row: dict) -> Path:
    try:
        assets_root = (config.work_dir(pid) / "assets").resolve()
        path = Path(str(row.get("path") or "")).resolve(strict=True)
        if not path.is_relative_to(assets_root) or not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError("file is outside project assets or empty")
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(404, "The selected media file is not available in this project.") from exc
    return path


def _clean_unreferenced_review_file(pid: str, path_value: str, project: dict) -> None:
    if not path_value:
        return
    try:
        target = Path(path_value).resolve(strict=False)
        assets_root = (config.work_dir(pid) / "assets").resolve()
        if target.parent != assets_root:
            return
        refs = []
        refs.extend((project.get("download_checkpoint") or {}).get("rows") or [])
        assets = project.get("assets") or {}
        for key in ("video", "images", "sfx", "music_tracks"):
            refs.extend(assets.get(key) or [])
        music = assets.get("music")
        if isinstance(music, dict):
            refs.extend(music.get("tracks") or [])
            refs.append(music)
        ambience = assets.get("ambience")
        if isinstance(ambience, dict):
            refs.append(ambience)
        if any(str(row.get("path") or "") == str(target) for row in refs if isinstance(row, dict)):
            return
        target.unlink(missing_ok=True)
        Path(str(target) + ".meta.json").unlink(missing_ok=True)
        Path(str(target) + ".source.json").unlink(missing_ok=True)
    except OSError:
        return


@app.get("/api/projects/{pid}/download-review/audio/{kind}/{index}")
async def preview_project_review_audio(pid: str, kind: str, index: int):
    project = _load(pid)
    review = _require_pending_asset_preview(project)
    item = _review_audio_item(review, kind, index)
    if not item.get("found") or item.get("user_removed"):
        raise HTTPException(404, "This audio item has no active file to preview.")
    row = _review_audio_row(project, kind, index)
    if not row:
        raise HTTPException(404, "The selected audio file is not in the saved download checkpoint.")
    path = _safe_review_audio_path(pid, row)
    return FileResponse(
        path, media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/projects/{pid}/download-review/video/{index}")
async def preview_project_review_video(pid: str, index: int):
    project = _load(pid)
    review = _require_pending_asset_preview(project)
    item = _review_asset_item(review, "video", index)
    if not item.get("found") or item.get("user_removed"):
        raise HTTPException(404, "This footage slot has no active clip to preview.")
    row = _review_audio_row(project, "video", index)
    if not row:
        raise HTTPException(404, "The selected footage file is not in the saved download checkpoint.")
    path = _safe_review_audio_path(pid, row)
    try:
        info = media.probe(path)
    except Exception as exc:
        raise HTTPException(422, "The selected footage file cannot be decoded for preview.") from exc
    if not info.get("video"):
        raise HTTPException(422, "The selected file has no playable video stream.")
    return FileResponse(
        path, media_type=mimetypes.guess_type(path.name)[0] or "video/mp4",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/projects/{pid}/download-review/image/{index}")
async def preview_project_review_image(pid: str, index: int):
    project = _load(pid)
    review = _require_pending_asset_preview(project)
    item = _review_asset_item(review, "image", index)
    if not item.get("found") or item.get("user_removed"):
        raise HTTPException(404, "This still-image slot has no active photograph to preview.")
    row = _review_audio_row(project, "image", index)
    if not row:
        raise HTTPException(404, "The selected photograph is not in the saved download checkpoint.")
    qc = row.get("visual_qc") if isinstance(row.get("visual_qc"), dict) else {}
    if str(qc.get("decision") or "").lower() != "pass":
        raise HTTPException(422, "The selected photograph has not passed vision verification.")
    path = _safe_review_audio_path(pid, row)
    try:
        from PIL import Image
        with Image.open(path) as photo:
            photo.verify()
    except Exception as exc:
        raise HTTPException(422, "The selected photograph cannot be decoded.") from exc
    return FileResponse(
        path, media_type=mimetypes.guess_type(path.name)[0] or "image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@app.delete("/api/projects/{pid}/download-review/assets/{kind}/{index}")
async def delete_project_review_audio(pid: str, kind: str, index: int):
    project = _load(pid)
    review = _require_pending_audio_review(project)
    item = _review_audio_item(review, kind, index)
    if item.get("user_removed"):
        return {"ok": True, "message": "This audio slot is already removed."}
    if not item.get("found"):
        raise HTTPException(409, "This slot has no selected file to delete. Choose a replacement file instead.")
    coverage = review.setdefault("coverage", {})
    slot = coverage.setdefault(kind, {})
    if kind == "music" and int(slot.get("found_and_verified") or 0) <= 1:
        raise HTTPException(409, "Project YT needs at least one music cue. Replace this file or keep one music cue selected.")

    old_row = _review_audio_row(project, kind, index) or {}
    old_path = str(old_row.get("path") or "")
    item["found"] = False
    item["user_removed"] = True
    item["user_selected"] = False
    item["title"] = ""
    item["source"] = ""
    item.pop("audit_rejection", None)
    slot["planned"] = max(0, int(slot.get("planned") or 0) - 1)
    slot["found_and_verified"] = max(0, int(slot.get("found_and_verified") or 0) - 1)
    slot["missing_indices"] = [x for x in (slot.get("missing_indices") or []) if str(x) != str(index)]
    markers = list(review.get("user_removed_slots") or [])
    if not any(isinstance(x, dict) and str(x.get("kind")) == kind and str(x.get("index")) == str(index) for x in markers):
        markers.append({"kind": kind, "index": index, "query": str(item.get("query") or ""), "scene_id": str(item.get("scene_id") or "")})
    review["user_removed_slots"] = markers

    checkpoint = project.get("download_checkpoint") or {}
    checkpoint["rows"] = [
        row for row in (checkpoint.get("rows") or [])
        if not (isinstance(row, dict) and str(row.get("kind") or "") == kind and str(row.get("index")) == str(index))
    ]
    project["download_checkpoint"] = checkpoint
    selection = project.get("selection_checkpoint") or {}
    selection["jobs"] = [
        row for row in (selection.get("jobs") or [])
        if not (isinstance(row, dict) and str(row.get("kind") or "") == kind and str(row.get("index")) == str(index))
    ]
    project["selection_checkpoint"] = selection

    assets = project.get("assets") or {}
    key = "sfx" if kind == "sfx" else "music_tracks"
    assets[key] = [
        row for row in (assets.get(key) or [])
        if not (isinstance(row, dict) and str(row.get("index")) == str(index))
    ]
    music = assets.get("music")
    old_mix_path = ""
    if kind == "music" and isinstance(music, dict):
        old_mix_path = str(music.get("path") or "")
        music["tracks"] = [
            row for row in (music.get("tracks") or [])
            if not (isinstance(row, dict) and str(row.get("index")) == str(index))
        ]
        assets["music"] = None
    project["assets"] = assets
    project.pop("audio_approval_audit", None)
    project.pop("audio_approval_audit_rejections", None)
    project["updated_at"] = time.time()
    pipeline._save(pid, project)
    _clean_unreferenced_review_file(pid, old_path, project)
    _clean_unreferenced_review_file(pid, old_mix_path, project)
    return {"ok": True, "message": f"Removed selected {kind.upper()} from the timeline."}


@app.post("/api/projects/{pid}/download-review/assets/{kind}/{index}/replace-by-pipeline")
async def replace_project_review_asset_by_pipeline(pid: str, kind: str, index: int):
    project = _load(pid)
    review = _require_pending_audio_review(project)
    _review_asset_item(review, kind, index)
    try:
        started = pipeline.start_targeted_asset_replacement(pid, kind, index)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    if not started:
        raise HTTPException(409, "Another pipeline task is already active for this project.")
    label = {"video": "footage clip", "music": "music cue", "sfx": "SFX cue"}.get(kind, "asset")
    return {
        "ok": True, "mode": "targeted_replacement", "kind": kind, "index": index,
        "message": f"Searching for an alternative for this {label} only. Other assets will not be downloaded again.",
    }


async def _replace_review_video_manually(pid: str, index: int, file: UploadFile):
    project = _load(pid)
    review = _require_pending_audio_review(project)
    item = _review_asset_item(review, "video", index)
    filename = Path(str(file.filename or "replacement-video")).name
    suffix = Path(filename).suffix.lower()
    if suffix not in REVIEW_VIDEO_ALLOWED:
        raise HTTPException(400, "Choose footage in MP4, MOV, M4V, MKV, WebM, or AVI format.")
    limit_bytes = _upload_max_mb(config.load()) * 1024 * 1024
    assets_dir = config.work_dir(pid) / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    safe_filename = _safe_name(filename)
    custom_id = "user-video-" + uuid.uuid4().hex[:20]
    destination = assets_dir / f"video-{int(index):03d}-{uuid.uuid4().hex[:12]}-selected{suffix}"
    partial = destination.with_suffix(destination.suffix + ".uploading")
    written = 0
    try:
        with partial.open("wb") as output:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > limit_bytes:
                    raise HTTPException(413, f"Video replacement exceeds the configured {limit_bytes // (1024 * 1024)} MB upload limit.")
                output.write(chunk)
        if written <= 0:
            raise HTTPException(400, "The selected video file is empty.")
        os.replace(partial, destination)
        info = media.probe(destination)
        if not info.get("video"):
            raise HTTPException(422, "The selected file has no playable video stream.")
        target_duration = float(item.get("duration") or 0.0)
        actual_duration = float(info.get("video_duration") or info.get("duration") or 0.0)
        if not math.isfinite(target_duration) or target_duration <= 0:
            raise HTTPException(422, "The selected footage slot has an invalid target duration.")
        if not media.video_duration_covers_target(actual_duration, target_duration):
            raise HTTPException(
                422,
                f"The selected clip is too short ({actual_duration:.2f}s); this slot needs at least {target_duration:.2f}s of footage.",
            )
        quality_ok, quality_reason, _quality = media.assess_video_file(
            destination, str((project.get("inputs") or {}).get("style") or "")
        )
        if not quality_ok:
            raise HTTPException(422, f"The selected footage failed visual quality checks: {quality_reason}")
    except HTTPException:
        partial.unlink(missing_ok=True)
        destination.unlink(missing_ok=True)
        raise
    except Exception as exc:
        partial.unlink(missing_ok=True)
        destination.unlink(missing_ok=True)
        raise HTTPException(422, f"Could not decode/prepare the selected footage ({type(exc).__name__}).") from exc
    finally:
        await file.close()

    previous_row = (_review_audio_row(project, "video", index)
                    or _review_audio_row(project, "image", index) or {})
    old_path = str(previous_row.get("path") or "")
    pick = {
        "id": custom_id, "candidate_id": custom_id, "kind": "video",
        "query": str(item.get("query") or ""), "title": safe_filename,
        "source": "Local file selection", "description": "User-selected local footage; visual quality and duration checks passed.",
        "tags": [], "keywords": [], "user_selected": True,
    }
    row = dict(previous_row)
    row.update({
        "kind": "video", "index": int(index), "id": custom_id,
        "candidate_id": custom_id, "path": str(destination),
        "query": str(item.get("query") or ""), "title": safe_filename,
        "source": "Local file selection", "pick": pick, "user_selected": True,
        "duration": actual_duration, "timeline_duration": target_duration,
    })
    row.pop("image_metadata", None)
    row.pop("image_visual_qc", None)
    row.pop("visual_fallback", None)
    if item.get("scene_id") is not None:
        row["scene_id"] = item.get("scene_id")

    checkpoint = project.get("download_checkpoint") or {}
    checkpoint_rows = [
        saved for saved in (checkpoint.get("rows") or [])
        if not (isinstance(saved, dict) and str(saved.get("kind") or "") in {"video", "image"}
                and str(saved.get("index")) == str(index))
    ]
    checkpoint_rows.append(row)
    checkpoint["rows"] = checkpoint_rows
    project["download_checkpoint"] = checkpoint

    selection = project.get("selection_checkpoint") or {}
    selection_jobs = [
        saved for saved in (selection.get("jobs") or [])
        if not (isinstance(saved, dict) and str(saved.get("kind") or "") in {"video", "image"}
                and str(saved.get("index")) == str(index))
    ]
    selection_jobs.append({
        "kind": "video", "index": int(index), "query": str(item.get("query") or ""),
        "duration": target_duration, "scene_id": str(item.get("scene_id") or ""),
        "pick": pick, "path": str(destination), "id": custom_id,
    })
    selection["jobs"] = selection_jobs
    project["selection_checkpoint"] = selection

    assets = project.get("assets") or {}
    video_rows = [
        dict(saved) for saved in (assets.get("video") or [])
        if isinstance(saved, dict) and str(saved.get("index")) != str(index)
    ]
    video_rows.append(dict(row))
    assets["video"] = video_rows
    assets["images"] = [
        dict(saved) for saved in (assets.get("images") or [])
        if isinstance(saved, dict) and str(saved.get("index")) != str(index)
    ]
    project["assets"] = assets

    old_was_image = str(item.get("kind") or "") == "image"
    coverage = review.setdefault("coverage", {}).setdefault("stock_footage", {})
    was_removed = bool(item.get("user_removed"))
    was_found = bool(item.get("found"))
    if was_removed:
        coverage["planned"] = int(coverage.get("planned") or 0) + 1
        coverage["found_and_verified"] = int(coverage.get("found_and_verified") or 0) + 1
    elif not was_found:
        coverage["found_and_verified"] = int(coverage.get("found_and_verified") or 0) + 1
        coverage["missing"] = max(0, int(coverage.get("missing") or 0) - 1)
    if old_was_image:
        coverage["found_and_verified"] = int(coverage.get("found_and_verified") or 0) + 1
        images_coverage = review.setdefault("coverage", {}).setdefault("stock_images", {})
        images_coverage["planned"] = max(0, int(images_coverage.get("planned") or 0) - 1)
        images_coverage["found_and_verified"] = max(0, int(images_coverage.get("found_and_verified") or 0) - 1)
        images_coverage["missing"] = 0
        visual_coverage = review.setdefault("coverage", {}).setdefault("visuals", {})
        visual_coverage["video_found"] = int(visual_coverage.get("video_found") or 0) + 1
        visual_coverage["image_found"] = max(0, int(visual_coverage.get("image_found") or 0) - 1)
    coverage["missing_indices"] = [
        value for value in (coverage.get("missing_indices") or [])
        if str(value) != str(index)
    ]
    item["kind"] = "video"
    item["planned_kind"] = "video"
    item["category"] = "stock_footage"
    item["found"] = True
    item["user_removed"] = False
    item["user_selected"] = True
    item["title"] = safe_filename
    item["source"] = "Local file selection"
    item.pop("audit_rejection", None)
    review["user_removed_slots"] = [
        marker for marker in (review.get("user_removed_slots") or [])
        if not (isinstance(marker, dict) and str(marker.get("kind") or "") == "video"
                and str(marker.get("index")) == str(index))
    ]
    review["state"] = "pending"
    review["decision"] = None
    review["attempt"] = int(review.get("attempt") or 0) + 1
    review["last_manual_replacement"] = {
        "kind": "video", "index": index, "title": safe_filename, "finished_at": time.time(),
    }
    project.pop("audio_approval_audit", None)
    project.pop("audio_approval_audit_rejections", None)
    project["download_review"] = review
    project["updated_at"] = time.time()
    stage = project.setdefault("stages", {}).setdefault("download", {})
    stage.update({
        "status": "awaiting_review", "finished": time.time(),
        "detail": f"Manual footage replacement saved for clip #{index + 1}; review the updated list",
    })
    stage.pop("error", None)
    # Keep the live Download progress panel synchronized with review coverage.
    # Manual replacements update the checklist above; without this mirror the
    # UI can still display the pre-replacement missing count (e.g. 5/7).
    progress = project.setdefault("download_progress", {})
    parts = progress.setdefault("parts", {})
    found_count = int(coverage.get("found_and_verified") or 0)
    planned_count = int(coverage.get("planned") or 0)
    missing_count = int(coverage.get("missing") or 0)
    stock_progress = parts.setdefault("stock_footage", {"label": "Stock footage"})
    stock_progress.update({
        "planned": planned_count,
        "found": found_count,
        "downloaded": found_count,
        "missing": missing_count,
        "download_missing": missing_count,
        "status": "complete" if missing_count == 0 and found_count >= planned_count else "partial",
        "detail": (
            f"{found_count}/{planned_count} downloaded and verified"
            if missing_count == 0 and found_count >= planned_count
            else f"{found_count}/{planned_count} downloaded and verified; {missing_count} still missing"
        ),
    })
    image_coverage = (review.get("coverage") or {}).get("stock_images") or {}
    image_progress = parts.setdefault("stock_images", {"label": "Still images"})
    image_planned = int(image_coverage.get("planned") or 0)
    image_found = int(image_coverage.get("found_and_verified") or 0)
    image_progress.update({
        "planned": image_planned, "found": image_found, "downloaded": image_found,
        "missing": max(0, image_planned-image_found),
        "download_missing": max(0, image_planned-image_found),
        "status": "complete" if image_found >= image_planned else "partial",
        "detail": f"{image_found}/{image_planned} still images downloaded and verified",
    })
    visual_coverage = (review.get("coverage") or {}).get("visuals") or {}
    progress["visuals"] = {
        "planned": int(visual_coverage.get("planned") or planned_count),
        "video_found": int(visual_coverage.get("video_found") or found_count),
        "image_found": int(visual_coverage.get("image_found") or image_found),
        "found_and_verified": int(visual_coverage.get("found_and_verified") or found_count),
        "missing": int(visual_coverage.get("missing") or missing_count),
    }
    progress["active_part"] = None
    progress["updated_at"] = time.time()
    project["status"] = "awaiting_review"
    project["status_detail"] = f"Manual footage replacement ready for approval: clip #{index + 1}"
    pipeline._save(pid, project)
    _clean_unreferenced_review_file(pid, old_path, project)
    return {"ok": True, "message": f"Replaced footage clip with {safe_filename}. Review the updated clip before proceeding."}


@app.post("/api/projects/{pid}/download-review/assets/{kind}/{index}/replace")
async def replace_project_review_audio(pid: str, kind: str, index: int, file: UploadFile = File(...)):
    if kind == "video":
        return await _replace_review_video_manually(pid, index, file)
    project = _load(pid)
    review = _require_pending_audio_review(project)
    item = _review_audio_item(review, kind, index)
    filename = Path(str(file.filename or "replacement-audio")).name
    suffix = Path(filename).suffix.lower()
    if suffix not in REVIEW_AUDIO_ALLOWED:
        raise HTTPException(400, "Choose audio in MP3, WAV, M4A, AAC, OGG, OPUS, FLAC, WebM, or MP4 format.")
    limit_bytes = _upload_max_mb(config.load()) * 1024 * 1024
    assets_dir = config.work_dir(pid) / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    custom_id = "user-audio-" + uuid.uuid4().hex[:20]
    safe_filename = _safe_name(filename)
    raw_destination = assets_dir / f"{kind}-{int(index):03d}-{uuid.uuid4().hex[:12]}-upload{suffix}"
    partial = raw_destination.with_suffix(raw_destination.suffix + ".uploading")
    written = 0
    try:
        with partial.open("wb") as output:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > limit_bytes:
                    raise HTTPException(413, f"Audio replacement exceeds the configured {limit_bytes // (1024 * 1024)} MB upload limit.")
                output.write(chunk)
        if written <= 0:
            raise HTTPException(400, "The selected file is empty.")
        os.replace(partial, raw_destination)
    except HTTPException:
        partial.unlink(missing_ok=True)
        raise
    except OSError as exc:
        partial.unlink(missing_ok=True)
        raise HTTPException(500, f"Could not save the selected audio file ({type(exc).__name__}).") from exc
    finally:
        await file.close()

    # Normalize the file to the planned slot duration. Music loops/trim to cover
    # the complete cue (including crossfade headroom); SFX are trimmed/padded to
    # their cue length. The approval audit still scans every resulting audio byte.
    try:
        source_info = media.probe(raw_destination)
        if not source_info.get("audio"):
            raise HTTPException(422, "The selected file has no audio stream. Choose a music or sound-effects audio file.")
        target_duration = float(item.get("duration") or 0.0)
        if not math.isfinite(target_duration) or target_duration <= 0.0 or target_duration > 7200:
            raise HTTPException(422, "The selected audio slot has an invalid target duration.")
        out_ext = ".m4a" if kind == "music" else ".wav"
        destination = assets_dir / f"{kind}-{int(index):03d}-{uuid.uuid4().hex[:12]}-selected{out_ext}"
        if kind == "music":
            command = [
                str(config.FFMPEG), "-y", "-hide_banner", "-loglevel", "error",
                "-threads", "1", "-stream_loop", "-1", "-i", str(raw_destination),
                "-map", "0:a:0", "-vn", "-t", f"{target_duration:.3f}",
                "-af", "aresample=48000", "-c:a", "aac", "-b:a", "160k",
                "-ar", "48000", "-ac", "2", "-movflags", "+faststart", str(destination),
            ]
        else:
            command = [
                str(config.FFMPEG), "-y", "-hide_banner", "-loglevel", "error",
                "-threads", "1", "-i", str(raw_destination), "-map", "0:a:0", "-vn",
                "-af", f"aresample=48000,apad=pad_dur={target_duration:.3f},atrim=duration={target_duration:.3f},asetpts=PTS-STARTPTS",
                "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2", str(destination),
            ]
        timeout_seconds = max(30, min(600, int(target_duration * 2.0 + 30)))
        converted = await asyncio.to_thread(media._run, command, timeout_seconds)
        if converted.returncode != 0 or not destination.is_file() or destination.stat().st_size < 1024:
            error = str(getattr(converted, "stderr", "") or "")[-240:]
            raise HTTPException(422, "Could not prepare the selected audio file for this cue. Choose another audio file. " + error)
        normalized_info = media.probe(destination)
        if not normalized_info.get("audio"):
            raise HTTPException(422, "The selected file could not be normalized to a playable audio stream.")
    except HTTPException:
        try:
            raw_destination.unlink(missing_ok=True)
            if "destination" in locals():
                destination.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    except Exception as exc:
        try:
            raw_destination.unlink(missing_ok=True)
            if "destination" in locals():
                destination.unlink(missing_ok=True)
        except OSError:
            pass
        raise HTTPException(422, f"Could not decode/prepare selected audio ({type(exc).__name__}). Choose a different audio file.") from exc
    finally:
        raw_destination.unlink(missing_ok=True)

    previous_row = _review_audio_row(project, kind, index) or {}
    old_path = str(previous_row.get("path") or "")
    pick = {
        "id": custom_id, "candidate_id": custom_id, "kind": kind,
        "query": str(item.get("query") or ""), "title": safe_filename,
        "source": "Local file selection",
        "description": "User-selected local replacement; full-file audio checks still apply.",
        "tags": [], "keywords": [], "user_selected": True,
    }
    row = dict(previous_row)
    row.update({
        "kind": kind, "index": int(index), "id": custom_id, "candidate_id": custom_id,
        "path": str(destination), "query": str(item.get("query") or ""),
        "title": safe_filename, "source": "Local file selection",
        "pick": pick, "user_selected": True,
        "duration": item.get("duration") or previous_row.get("duration") or 0.0,
    })
    for field in ("scene_id", "start", "end", "gain_db", "timeline_duration", "offset", "pan", "duck", "pre_roll", "role", "anchor_text"):
        if item.get(field) is not None:
            row[field] = item[field]

    checkpoint = project.get("download_checkpoint") or {}
    rows = list(checkpoint.get("rows") or [])
    replaced = False
    for position, saved in enumerate(rows):
        if isinstance(saved, dict) and str(saved.get("kind") or "") == kind and str(saved.get("index")) == str(index):
            rows[position] = row
            replaced = True
            break
    if not replaced:
        rows.append(row)
    checkpoint["rows"] = rows
    project["download_checkpoint"] = checkpoint

    was_removed = bool(item.get("user_removed"))
    was_found = bool(item.get("found"))
    slot = (review.get("coverage") or {}).setdefault(kind, {})
    if was_removed:
        slot["planned"] = int(slot.get("planned") or 0) + 1
        slot["found_and_verified"] = int(slot.get("found_and_verified") or 0) + 1
    elif not was_found:
        slot["found_and_verified"] = int(slot.get("found_and_verified") or 0) + 1
        slot["missing"] = max(0, int(slot.get("missing") or 0) - 1)
    slot["missing_indices"] = [x for x in (slot.get("missing_indices") or []) if str(x) != str(index)]
    item["found"] = True
    item["user_removed"] = False
    item["user_selected"] = True
    item["title"] = safe_filename
    item["source"] = "Local file selection"
    item.pop("audit_rejection", None)
    review["user_removed_slots"] = [
        marker for marker in (review.get("user_removed_slots") or [])
        if not (isinstance(marker, dict) and str(marker.get("kind")) == kind and str(marker.get("index")) == str(index))
    ]

    selection = project.get("selection_checkpoint") or {}
    for job in (selection.get("jobs") or []):
        if isinstance(job, dict) and str(job.get("kind") or "") == kind and str(job.get("index")) == str(index):
            job.update({"pick": pick, "user_selected": True, "title": safe_filename, "source": "Local file selection", "path": str(destination), "id": custom_id})
    project["selection_checkpoint"] = selection

    assets = project.get("assets") or {}
    asset_key = "sfx" if kind == "sfx" else "music_tracks"
    asset_rows = [dict(x) for x in (assets.get(asset_key) or []) if isinstance(x, dict)]
    found_asset = False
    for position, saved in enumerate(asset_rows):
        if str(saved.get("index")) == str(index):
            asset_rows[position] = dict(row)
            found_asset = True
            break
    if not found_asset:
        asset_rows.append(dict(row))
    assets[asset_key] = asset_rows
    old_mix_path = ""
    if kind == "music":
        music = assets.get("music")
        if isinstance(music, dict):
            old_mix_path = str(music.get("path") or "")
            music["tracks"] = [
                dict(row) if str(saved.get("index")) == str(index) else saved
                for saved in (music.get("tracks") or []) if isinstance(saved, dict)
            ]
        assets["music"] = None
    project["assets"] = assets
    project.pop("audio_approval_audit", None)
    project.pop("audio_approval_audit_rejections", None)
    project["updated_at"] = time.time()
    pipeline._save(pid, project)
    _clean_unreferenced_review_file(pid, old_path, project)
    _clean_unreferenced_review_file(pid, old_mix_path, project)
    return {"ok": True, "message": f"Replaced {kind.upper()} with {safe_filename}. Audio checks still run before rendering."}


@app.post("/api/projects/{pid}/resume")
async def resume_project(pid:str):
    p=_load(pid)
    if p["status"]=="done": raise HTTPException(409,"project already finished")
    if not pipeline.resume(pid): raise HTTPException(409,"project already running")
    return {"ok":True}

@app.delete("/api/projects/{pid}")
async def delete_project(pid: str):
    _load(pid)
    if pipeline.running(pid):
        pipeline.cancel(pid)
        deadline = time.time() + 15
        while pipeline.running(pid) and time.time() < deadline:
            await asyncio.sleep(0.2)
        if pipeline.running(pid):
            # Leave every project/checkpoint file intact while the worker may
            # still be using it; deletion can be retried once cancellation ends.
            raise HTTPException(409, "cancellation is still in progress; project was not deleted")
    project_dir = config.project_dir(pid)
    output_dir = config.output_dir(pid)
    project_deleted = storage.delete_path(project_dir)[0] > 0 or not project_dir.exists()
    output_deleted = storage.delete_path(output_dir)[0] > 0 or not output_dir.exists()
    if not (project_deleted and output_deleted):
        raise HTTPException(500, "project deletion did not complete")
    cleanup_errors = []
    for f in config.UPLOADS.glob(pid + "-*"):
        try:
            f.unlink(missing_ok=True)
        except OSError as exc:
            cleanup_errors.append(str(exc))
    if cleanup_errors:
        raise HTTPException(500, "project upload cleanup did not complete")
    return {"ok":True}

@app.get("/api/events/stream")
async def event_stream(request: Request, project: str | None = None):
    # Validate a requested project before starting the stream, rather than
    # letting an invalid/path-like query reach the filesystem inside the loop.
    if project is not None:
        _load(project)

    async def gen():
        # Event sequence numbers are scoped to each project manifest. A single
        # global cursor can hide events from another project (project A seq=10
        # would suppress project B seq=1..9 forever). Track the latest sequence
        # independently for every subscribed project.
        sent_by_project: dict[str, int] = {}
        while not await request.is_disconnected():
            pids=[project] if project else [x.name for x in config.PROJECTS.glob("yt-*")]
            events=[]
            for pid in pids:
                try:
                    last_sent = sent_by_project.get(pid, 0)
                    for ev in _load(pid).get("events",[]):
                        if int(ev.get("seq",0))>last_sent: events.append(ev)
                except (OSError, ValueError, TypeError, KeyError, HTTPException, json.JSONDecodeError) as exc:
                    logging.getLogger("ytv2.server").debug("event stream skipped invalid project: %s", exc)
            events.sort(key=lambda x:x.get("ts",0))
            for ev in events:
                pid = str(ev.get("project_id") or "")
                seq = int(ev.get("seq",0))
                if pid:
                    sent_by_project[pid] = max(sent_by_project.get(pid, 0), seq)
                yield "data: "+json.dumps(ev)+"\n\n"
            if not events: yield ": keepalive\n\n"
            await asyncio.sleep(0.7)
    return StreamingResponse(gen(),media_type="text/event-stream",
                             headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})

@app.get("/api/settings")
async def get_settings():
    c=config.load()
    return {k:v for k,v in c.items() if k not in ("providers","secrets")}

@app.post("/api/settings")
async def save_settings(payload:dict):
    c=config.load()
    for key in ("server","limits","defaults","transcription"):
        if isinstance(payload.get(key),dict):
            c[key]={**c.get(key,{}),**payload[key]}
    config.save(c); return {"ok":True}

@app.get("/api/settings/providers")
async def list_providers():
    c=config.load()
    return {"providers":[_provider_view(p) for p in c.get("providers",[])],
            "types":{"openai_compatible":"OpenAI-compatible","anthropic":"Anthropic","ollama":"Ollama"}}

@app.post("/api/settings/providers")
async def upsert_provider(payload:dict):
    c=config.load(); rows=c.setdefault("providers",[])
    ptype = str(payload.get("type") or "openai_compatible")
    if ptype not in PROVIDER_TYPES:
        raise HTTPException(400, f"unsupported provider type: {ptype}")
    pid=str(payload.get("id") or "p-"+uuid.uuid4().hex[:12])
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", pid):
        raise HTTPException(400, "provider id must use letters, digits, '_' or '-' (max 64)")
    old=next((x for x in rows if x.get("id")==pid),None)
    row=dict(old or {})
    for key in ("id","name","type","base_url","priority","enabled","default_model","models"):
        if key in payload: row[key]=payload[key]
    row["id"]=pid; row.setdefault("name","Provider")
    row.setdefault("type","openai_compatible")
    try:
        row["priority"]=int(row.get("priority", 50))
    except (TypeError, ValueError):
        raise HTTPException(400, "priority must be an integer")
    enabled = row.get("enabled", True)
    if isinstance(enabled, str):
        enabled = enabled.strip().lower() in {"1", "true", "yes", "on"}
    row["enabled"] = bool(enabled)
    key=payload.get("api_key")

    if key:
        try:
            config.set_secret(pid, str(key))
        except ValueError as exc:
            raise HTTPException(500, f"secrets.json is corrupt; key was not saved: {exc}") from exc
    if old:
        rows[rows.index(old)]=row
    else:
        rows.append(row)
    config.save(c)
    return {"ok":True,"provider":_provider_view(row)}

def _models(base:str,key:str)->tuple[list[str],int]:
    from urllib.parse import urlsplit
    parsed = urlsplit(str(base or "").strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("base URL must use http:// or https:// with a host")
    url=base.rstrip("/")
    if not url.endswith("/models"): url += "/models"
    req=urllib.request.Request(url,headers={"Authorization":"Bearer "+key})
    t=time.time()
    with urllib.request.urlopen(req,timeout=20) as r:
        # Bound the response so a huge or hostile body cannot exhaust phone RAM.
        raw = r.read(2_000_000 + 1)
    if len(raw) > 2_000_000:
        raise ValueError("models response is too large")
    data=json.loads(raw.decode("utf-8","replace"))
    models=[str(x["id"]) for x in data.get("data",[]) if isinstance(x,dict) and x.get("id")]
    return models,round((time.time()-t)*1000)

@app.post("/api/settings/providers/models")
async def provider_models(payload: dict):
    pid = str(payload.get("id") or "")
    saved = next((x for x in config.load().get("providers", []) if x.get("id") == pid), {})
    provider_type = str(payload.get("type") or saved.get("type") or "openai_compatible")
    key = str(payload.get("api_key") or "") or config.secrets().get(pid, "")
    base = str(payload.get("base_url") or saved.get("base_url") or "")
    if provider_type != "ollama" and not key:
        raise HTTPException(400, "API key required")
    if not base:
        raise HTTPException(400, "base URL required")

    try:
        if provider_type == "openai_compatible":
            models, ms = _models(base, key)
        else:
            from app.llm import adapters
            adapter = adapters.adapter_for(provider_type)
            if not adapter or not adapter.get("list_models"):
                raise HTTPException(400, f"unsupported provider type: {provider_type}")
            provider = {"id": pid or "preview", "type": provider_type,
                        "base_url": base, "_api_key_override": key}
            started = time.time()
            models = adapter["list_models"](provider)
            ms = round((time.time() - started) * 1000)
        return {"models": models, "latency_ms": ms}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, f"{type(exc).__name__}: {exc}")

@app.post("/api/settings/providers/{pid}/validate")
async def validate_provider(pid:str,payload:dict|None=None):
    c=config.load()
    p=next((x for x in c.get("providers",[]) if x.get("id")==pid),None)
    if not p: raise HTTPException(404,"provider not found")
    key = str((payload or {}).get("api_key") or config.secrets().get(pid, ""))
    provider_type = str(p.get("type") or "openai_compatible")
    if not key and provider_type != "ollama":
        return {"ok": False, "message": "API key missing"}
    try:
        if provider_type == "openai_compatible":
            models, ms = _models(str(p.get("base_url", "")), key)
        else:
            from app.llm import adapters
            adapter = adapters.adapter_for(provider_type)
            if not adapter or not adapter.get("list_models"):
                raise ValueError(f"unsupported provider type: {provider_type}")
            provider = {**p, "id": pid, "base_url": str(p.get("base_url") or ""),
                        "_api_key_override": key}
            started = time.time()
            models = adapter["list_models"](provider)
            ms = round((time.time() - started) * 1000)
        p["models"] = models
        p["health"] = {"status": "ok", "last_error": "",
                       "last_latency_ms": ms, "models_known": bool(models)}
        config.save(c)
        return {"ok": True, "message": f"{len(models)} models discovered",
                "models": models, "latency_ms": ms}
    except Exception as exc:
        p["health"] = {"status": "error", "last_error": str(exc)[:500],
                       "models_known": bool(p.get("models"))}
        config.save(c)
        return {"ok": False, "message": f"{type(exc).__name__}: {exc}"}

@app.delete("/api/settings/providers/{pid}")
async def delete_provider(pid:str):
    c=config.load(); c["providers"]=[p for p in c.get("providers",[]) if p.get("id")!=pid]
    config.save(c)
    try:
        config.set_secret(pid, None)
    except ValueError:
        pass
    return {"ok":True}

@app.get("/api/settings/healer")
async def healer_status():
    snapshot = god_healer.stats()
    return {
        "engine": {
            "running": False,
            "mode": "bounded real-source recovery",
            "available": False,
            "message": "legacy iterative healer telemetry is not active in the v2 pipeline",
        },
        "stats": snapshot,
        "sites": snapshot.get("sources", []),
        "scrapers": snapshot.get("sources", []),
        "history": snapshot.get("events", 0),
    }

@app.post("/api/settings/healer/probe")
async def healer_probe():
    raise HTTPException(501, "the v2 deterministic pipeline does not run the legacy iterative healer probe")

@app.post("/api/settings/healer/heal/{sid}")
async def healer_one(sid:str):
    if not sid.startswith("universal_"): raise HTTPException(404,"real scraper not found")
    raise HTTPException(501, "manual legacy-healer treatment is not available in the v2 deterministic pipeline")

@app.post("/api/settings/healer/reset")
async def healer_reset():
    raise HTTPException(501, "there is no persistent legacy healer state to reset in the v2 deterministic pipeline")

@app.post("/api/settings/healer/reset/{sid}")
async def healer_reset_one(sid: str):
    if not sid.startswith("universal_"):
        raise HTTPException(404, "real scraper not found")
    raise HTTPException(501, "per-source healer reset is not available in the v2 deterministic pipeline")

@app.get("/api/settings/usage")
async def usage():
    rows=[]
    for d in config.PROJECTS.glob("yt-*"):
        try:
            x=json.loads((d/"manifest.json").read_text(encoding="utf-8"))
            if x.get("llm_meta"):
                rows.append({"ts":x.get("created_at",0),"op":"master_plan",
                             "provider":x["llm_meta"].get("provider_name"),
                             "model":x["llm_meta"].get("model"),
                             "status":"ok","latency_ms":x["llm_meta"].get("latency_s",0)*1000})
            if x.get("llm_repair"):
                rows.append({"ts":x.get("created_at",0),"op":"blueprint_repair",
                             "provider":x["llm_repair"].get("provider_name"),
                             "model":x["llm_repair"].get("model"),
                             "status":"ok","latency_ms":x["llm_repair"].get("latency_s",0)*1000})
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            logging.getLogger("ytv2.server").debug("usage record ignored: %s", exc)
    rows.sort(key=lambda r: float(r.get("ts") or 0))
    return {"recent":rows[-60:],"totals":{"calls":len(rows)}}

@app.get("/api/media/apis")
async def media_api_status():
    return media_apis.snapshot()


@app.post("/api/media/apis/keys")
async def save_media_api_keys(payload: dict):
    provider = str(payload.get("provider") or "").strip().lower()
    keys = payload.get("keys")
    if not isinstance(keys, list):
        raise HTTPException(400, "keys must be an array")
    try:
        return media_apis.save_keys(provider, keys)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/media/apis/check")
async def check_media_apis(payload: dict | None = None):
    all_keys = bool((payload or {}).get("all_keys", True))
    return await asyncio.to_thread(media_apis.check_all, all_keys)


# Compatibility URLs now point to API health; they never invoke scrapers.
@app.get("/api/media/health")
async def media_source_health():
    return media_apis.snapshot()


@app.post("/api/media/health/check")
async def check_media_source_health():
    return await asyncio.to_thread(media_apis.check_all, True)


@app.get("/api/media/registry")
async def media_api_registry():
    return media_apis.snapshot()

@app.get("/api/media/search")
async def media_api_search(q: str, kind: str = "video", limit: int = 10):
    """Manual diagnostic search using only the configured direct media APIs."""
    query = str(q or "").strip()
    if not query:
        raise HTTPException(400, "q is required")
    if len(query) > 240:
        raise HTTPException(400, "query is too long (maximum 240 characters)")
    kind = str(kind or "").strip().lower()
    if kind == "ambience":
        kind = "sfx"
    if kind not in ("video", "sfx", "music"):
        raise HTTPException(400, "kind must be video, sfx, or music")
    try:
        effective_limit = max(1, min(int(limit), 12))
    except (TypeError, ValueError):
        raise HTTPException(400, "limit must be an integer")
    started = time.monotonic()
    hits = await asyncio.to_thread(media.search, query, kind, effective_limit)
    return {
        "query": query,
        "kind": kind,
        "limit": effective_limit,
        "elapsed_ms": round((time.monotonic() - started) * 1000),
        "count": len(hits),
        "hits": hits,
        "engine": "direct_media_apis",
    }


_ASSET_DIR = Path(__file__).resolve().parents[1] / "assets"


@app.get("/manifest.webmanifest")
async def web_manifest():
    return {
        "name": "Project YT — AI Video Studio",
        "short_name": "Project YT",
        "description": "Turn narration into edited videos on your phone.",
        "start_url": "/",
        "scope": "/",
        "display": "standalone",
        "orientation": "any",
        "background_color": "#070a12",
        "theme_color": "#070a12",
        "icons": [
            {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
            {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
        ],
    }


@app.get("/sw.js")
async def service_worker():
    sw = _ASSET_DIR / "sw.js"
    if not sw.exists():
        raise HTTPException(404, "service worker not found")
    return FileResponse(sw, media_type="application/javascript", headers={"Cache-Control": "no-cache"})


@app.get("/icon-192.png")
async def icon_192():
    return FileResponse(_ASSET_DIR / "icons" / "icon-192.png", media_type="image/png")


@app.get("/icon-512.png")
async def icon_512():
    return FileResponse(_ASSET_DIR / "icons" / "icon-512.png", media_type="image/png")


def run_server():
    """Start the local Project YT HTTP server and recover stale projects."""
    config.PROJECTS.mkdir(parents=True, exist_ok=True)
    config.UPLOADS.mkdir(parents=True, exist_ok=True)
    config.OUTPUTS.mkdir(parents=True, exist_ok=True)
    stale = pipeline.recover_stale_projects()
    if stale:
        logging.getLogger("ytv2.server").info("recovered %d stale project(s)", len(stale))
    host = os.environ.get("PROJECT_YT_HOST", "127.0.0.1")
    port = int(os.environ.get(
        "PROJECT_YT_PORT", config.load().get("server", {}).get("port", 8642)
    ))
    app.state.host = host
    app.state.port = port
    import uvicorn
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))
    app.state.uvicorn_server = server
    try:
        server.run()
    finally:
        if getattr(app.state, "uvicorn_server", None) is server:
            app.state.uvicorn_server = None


if __name__ == "__main__":
    run_server()
