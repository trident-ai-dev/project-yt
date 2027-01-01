"""Direct API media discovery for Project YT.

No HTML parsing, search extractors, or page scraping live in this module.
It normalizes provider results into the existing candidate schema so the
existing rank, prerate, select, QC, and timeline stages remain authoritative.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
import concurrent.futures as cf
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests

from app import config as app_config
from . import config

log = logging.getLogger("ytv2.media_apis")
_LOCK = threading.RLock()
_PROVIDER_LOCKS = {
    "pexels": threading.BoundedSemaphore(3),
    "pixabay": threading.BoundedSemaphore(3),
    "coverr": threading.BoundedSemaphore(2),
    "soundza": threading.BoundedSemaphore(2),
    "freesound": threading.BoundedSemaphore(3),
}
_CACHE: dict[str, tuple[float, list[dict]]] = {}
_CACHE_LOADED = False

SPECS = {
    "pexels": {"name": "Pexels", "category": "stock", "ttl": 6 * 3600, "cooldown": 3600},
    "pixabay": {"name": "Pixabay", "category": "stock", "ttl": 24 * 3600, "cooldown": 60},
    "coverr": {"name": "Coverr", "category": "stock", "ttl": 6 * 3600, "cooldown": 3600},
    "soundza": {"name": "Soundza", "category": "audio", "ttl": 1800, "cooldown": 60},
    "freesound": {"name": "Freesound", "category": "audio", "ttl": 3600, "cooldown": 60},
}
KEY_PREFIX = "media_api."
MAX_RESULTS = 18



def _video_resolution_eligible(width: Any, height: Any) -> bool:
    """Compatibility shim: provider video resolution is no longer filtered."""
    return True

def _health_path() -> Path:
    return config.HOME / "cache" / "media_api_health.json"


def _cache_path() -> Path:
    return config.HOME / "cache" / "media_api_cache.json"


def _read_json(path: Path, fallback: dict) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else fallback
    except (OSError, ValueError, TypeError):
        return fallback


def _atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _health() -> dict:
    with _LOCK:
        raw = _read_json(_health_path(), {})
        raw.setdefault("providers", {})
        raw.setdefault("keys", {})
        return raw


def _save_health(data: dict) -> None:
    with _LOCK:
        _atomic_json(_health_path(), data)


def _key_ids(provider: str) -> list[str]:
    prefix = f"{KEY_PREFIX}{provider}."
    rows = app_config.load_secrets()
    return sorted(
        (k for k, v in rows.items()
         if k.startswith(prefix) and ".client_id." not in k and isinstance(v, str) and v.strip()),
        key=lambda x: (int(x.rsplit(".", 1)[-1]) if x.rsplit(".", 1)[-1].isdigit() else 999, x),
    )


def _secret(key_id: str) -> str:
    return str(app_config.get_secret(key_id) or "").strip()


def _set_key_status(key_id: str, status: str, message: str = "",
                    cooldown_s: float = 0) -> None:
    h = _health()
    row = {"status": status, "message": str(message)[:140], "checked_at": time.time()}
    if cooldown_s:
        row["cooldown_until"] = time.time() + max(1.0, float(cooldown_s))
    else:
        row["cooldown_until"] = 0
    h["keys"][key_id] = row
    _save_health(h)


def _set_provider_status(provider: str, status: str, message: str = "",
                         elapsed_ms: int = 0, cooldown_s: float = 0,
                         headers: dict | None = None, candidates: int | None = None) -> None:
    h = _health()
    old = h["providers"].get(provider, {})
    row = dict(old)
    row.update({
        "status": status,
        "message": str(message)[:180],
        "tested_at": time.time(),
        "elapsed_ms": int(max(0, elapsed_ms)),
    })
    if candidates is not None:
        row["candidates"] = int(candidates)
    if cooldown_s:
        row["cooldown_until"] = time.time() + max(1.0, float(cooldown_s))
    elif status == "working":
        row["cooldown_until"] = 0
    if headers:
        for name in ("x-ratelimit-limit", "x-ratelimit-remaining", "x-ratelimit-reset",
                     "retry-after", "x-ratelimit-policy"):
            if headers.get(name):
                row[name.replace("-", "_")] = str(headers[name])[:80]
    h["providers"][provider] = row
    _save_health(h)


def _provider_ready(provider: str) -> bool:
    row = _health()["providers"].get(provider, {})
    return float(row.get("cooldown_until") or 0) <= time.time()


def _cooldown_from_response(provider: str, headers: dict) -> int:
    default = int(SPECS[provider]["cooldown"])
    retry = headers.get("Retry-After") or headers.get("retry-after")
    reset = headers.get("X-RateLimit-Reset") or headers.get("x-ratelimit-reset")
    for value in (retry, reset):
        try:
            seconds = int(float(value))
            if 0 < seconds < 7 * 86400:
                return seconds + 2
        except (TypeError, ValueError):
            pass
    return default


def _request_json(provider: str, url: str, *, params: dict | None = None,
                  key_id: str | None = None, timeout: float = 8.0,
                  probe: bool = False) -> tuple[dict | None, str | None]:
    """Request JSON with per-key auth/quota rotation.

    Empty result sets never trigger same-provider retries. Invalid credentials
    and key-scoped 429 responses may move to another saved credential. A provider
    is paused only when all its available credentials are cooling down/invalid.
    """
    if not _provider_ready(provider) and not probe:
        return None, "provider cooldown"
    ids = [key_id] if key_id else _key_ids(provider)
    ids = [x for x in ids if x]
    if not ids:
        _set_provider_status(provider, "missing_key", "No API key saved")
        return None, "missing API key"

    h = _health()
    now = time.time()
    eligible = []
    cooldowns = []
    for kid in ids:
        state = h.get("keys", {}).get(kid, {})
        until = float(state.get("cooldown_until") or 0)
        status = str(state.get("status") or "")
        if until > now:
            cooldowns.append(until)
            continue
        if status == "invalid":
            continue
        eligible.append(kid)
    if not eligible:
        if cooldowns:
            delay = max(1.0, min(cooldowns) - now)
            _set_provider_status(provider, "quota", "All saved credentials are cooling down",
                                 cooldown_s=delay)
            return None, "all credentials cooling down"
        _set_provider_status(provider, "auth_error", "All saved credentials are marked invalid",
                             cooldown_s=3600)
        return None, "all credentials invalid"

    last_error = "request failed"
    rate_limited: list[tuple[str, int]] = []
    for kid in eligible:
        key = _secret(kid)
        if not key:
            continue
        headers = {"User-Agent": "ProjectYT/2.1 media-api"}
        req_params = dict(params or {})
        if provider == "pexels":
            headers["Authorization"] = key
        elif provider == "pixabay":
            req_params["key"] = key
        elif provider == "coverr":
            headers["x-api-key"] = key
        elif provider == "soundza":
            headers["Authorization"] = "Bearer " + key
        elif provider == "freesound":
            headers["Authorization"] = "Token " + key
        started = time.monotonic()
        try:
            response = requests.get(url, params=req_params, headers=headers,
                                    timeout=max(2.0, min(15.0, timeout)))
            elapsed = int((time.monotonic() - started) * 1000)
            status = int(response.status_code)
            if status == 401:
                _set_key_status(kid, "invalid", "Authentication rejected (401)")
                last_error = "credential rejected"
                continue
            if status == 400:
                body = str(getattr(response, "text", "") or "")[:700].casefold()
                auth_error = any(term in body for term in (
                    "invalid api key", "invalid key", "api key is invalid",
                    "incorrect api key", "unknown api key", "api_key_invalid",
                ))
                if provider == "pixabay" and auth_error:
                    _set_key_status(kid, "invalid", "Pixabay rejected this API key")
                    last_error = "credential rejected"
                    continue
                _set_provider_status(provider, "error", "Provider rejected request parameters (HTTP 400)",
                                     elapsed, 30, response.headers)
                return None, "HTTP 400"
            if status == 429:
                delay = _cooldown_from_response(provider, response.headers)
                _set_key_status(kid, "quota", "Rate limit reached; this key is paused", delay)
                rate_limited.append((kid, delay))
                last_error = "rate limit"
                # Try the next credential only when a distinct saved key exists.
                # An empty response never reaches this branch.
                continue
            if status == 403:
                _set_key_status(kid, "blocked", "Provider denied this credential (403)", 900)
                _set_provider_status(provider, "blocked", "Provider returned HTTP 403",
                                     elapsed, 900, response.headers)
                return None, "HTTP 403"
            response.raise_for_status()
            try:
                data = response.json()
            except ValueError:
                last_error = "invalid JSON response"
                _set_provider_status(provider, "error", last_error, elapsed, 12, response.headers)
                return None, last_error
            _set_key_status(kid, "working", "Credential accepted")
            _set_provider_status(provider, "working", "API responded successfully",
                                 elapsed, 0, response.headers)
            return data if isinstance(data, dict) else {}, kid
        except requests.Timeout:
            last_error = "request timeout"
            _set_provider_status(provider, "error", last_error,
                                 int((time.monotonic()-started)*1000), 12)
            return None, last_error
        except requests.RequestException as exc:
            last_error = f"network error ({type(exc).__name__})"
            _set_provider_status(provider, "error", last_error,
                                 int((time.monotonic()-started)*1000), 12)
            return None, last_error
        except Exception as exc:
            last_error = f"request error ({type(exc).__name__})"
            _set_provider_status(provider, "error", last_error,
                                 int((time.monotonic()-started)*1000), 12)
            return None, last_error

    if rate_limited:
        remaining = [kid for kid in ids if kid not in {x[0] for x in rate_limited}
                     and float(_health().get("keys", {}).get(kid, {}).get("cooldown_until") or 0) <= time.time()
                     and _health().get("keys", {}).get(kid, {}).get("status") != "invalid"]
        if remaining:
            _set_provider_status(provider, "degraded",
                                 "One or more keys are rate-limited; remaining keys may still work")
        else:
            all_until = [
                float(_health().get("keys", {}).get(kid, {}).get("cooldown_until") or 0)
                for kid in ids
            ]
            future_until = [value for value in all_until if value > time.time()]
            delay = max(1.0, min(future_until) - time.time()) if future_until else min(
                (d for _kid, d in rate_limited), default=int(SPECS[provider]["cooldown"])
            )
            _set_provider_status(provider, "quota",
                                 "All saved credentials are rate-limited",
                                 cooldown_s=delay)
        return None, "rate limit"
    _set_provider_status(provider, "auth_error" if last_error == "credential rejected" else "error",
                         last_error, cooldown_s=3600 if last_error == "credential rejected" else 12)
    return None, last_error


def _cache_get(provider: str, kind: str, query: str) -> list[dict] | None:
    global _CACHE_LOADED
    key = hashlib.sha256(f"{provider}|{kind}|{query.casefold()}|api-v2-real-metadata".encode()).hexdigest()
    with _LOCK:
        if not _CACHE_LOADED:
            raw = _read_json(_cache_path(), {})
            now = time.time()
            for cache_key, row in raw.items():
                if isinstance(row, dict) and float(row.get("expires") or 0) > now and isinstance(row.get("rows"), list):
                    _CACHE[cache_key] = (float(row["expires"]), row["rows"])
            _CACHE_LOADED = True
        now = time.time()
        for stale_key in [k for k, (exp, _val) in _CACHE.items() if exp <= now]:
            _CACHE.pop(stale_key, None)
        item = _CACHE.get(key)
        if item and item[0] > now:
            return [dict(x) for x in item[1] if isinstance(x, dict)]
    return None


def _cache_put(provider: str, kind: str, query: str, rows: list[dict], *,
               ttl_s: int | None = None) -> None:
    key = hashlib.sha256(f"{provider}|{kind}|{query.casefold()}|api-v2-real-metadata".encode()).hexdigest()
    expires = time.time() + int(ttl_s if ttl_s is not None else SPECS[provider]["ttl"])
    with _LOCK:
        _CACHE[key] = (expires, [dict(x) for x in rows])
        # Bounded cache: drop expired rows and evict the entries closest to
        # expiry first, in memory and on disk.
        now = time.time()
        for stale_key in [k for k, (exp, _val) in _CACHE.items() if exp <= now]:
            _CACHE.pop(stale_key, None)
        if len(_CACHE) > 1000:
            for stale_key, _val in sorted(_CACHE.items(), key=lambda kv: kv[1][0])[:len(_CACHE) - 1000]:
                _CACHE.pop(stale_key, None)
        clean = {k: {"expires": exp, "rows": val} for k, (exp, val) in _CACHE.items()}
        _atomic_json(_cache_path(), clean)


def _candidate(provider: str, kind: str, ident: str, title: str, query: str,
               direct_url: str, *, page_url: str = "", description: str = "",
               tags: Any = None, duration: Any = None, width: Any = None,
               height: Any = None, uploader: str = "", license_name: str = "",
               license_url: str = "", bitrate: Any = None, sample_rate: Any = None,
               channels: Any = None, file_size: Any = None, extra: dict | None = None,
               download_auth: str = "") -> dict | None:
    if not direct_url.startswith(("https://", "http://")) or not title:
        return None
    try:
        dur = float(duration) if duration is not None else None
        if dur is not None and (dur <= 0 or dur > 86400):
            dur = None
    except (ValueError, TypeError):
        dur = None
    try:
        w = int(width) if width else None
        h = int(height) if height else None
    except (ValueError, TypeError):
        w, h = None, None
    tag_list = tags.split(",") if isinstance(tags, str) else (tags or [])
    tag_list = [str(x).strip() for x in tag_list if str(x).strip()]
    cid = f"{provider}:{ident or hashlib.sha1(direct_url.encode()).hexdigest()[:18]}"
    item = {
        "id": cid, "candidate_id": cid, "source": provider, "scraper_id": "media_api_" + provider,
        "category": "stock" if kind == "video" else ("music" if kind == "music" else "sfx"),
        "type": "video" if kind == "video" else "audio",
        "title": str(title)[:240], "description": str(description or "")[:1600],
        "tags": tag_list, "keywords": [], "search_query": str(query)[:180],
        "duration": dur, "width": w, "height": h, "uploader": str(uploader or "")[:160],
        "url": direct_url, "direct_url": direct_url, "page_url": str(page_url or ""),
        "license": license_name, "license_url": license_url,
        "license_verified": bool(license_name and license_url),
        "licence_verified": bool(license_name and license_url),
        "licence_cc": bool(license_name and ("creative commons" in license_name.casefold() or "cc0" in license_name.casefold())),
        "license_verified_at": time.time(),
        "sample_rate": int(sample_rate) if sample_rate else None,
        "channels": int(channels) if channels else None,
        "bitrate_kbps": float(bitrate) if bitrate else None,
        "file_size": int(file_size) if file_size else None,
        "rank": 9, "penalty": 0, "relevance": 0.0,
        "extra": {"api_provider": provider, "api_v": 2, **(extra or {})},
    }
    if download_auth:
        item["_media_api_auth"] = download_auth
    return item


def _pexels_video_title(video: dict) -> str:
    """Extract a descriptive title from Pexels' canonical video-page slug."""
    from urllib.parse import unquote, urlsplit

    page = str(video.get("url") or "").strip()
    try:
        parts = [unquote(x) for x in urlsplit(page).path.split("/") if x]
    except ValueError:
        parts = []
    slug = ""
    if "video" in parts:
        pos = parts.index("video")
        if pos + 1 < len(parts):
            slug = parts[pos + 1]
    if not slug:
        slug = str(video.get("title") or video.get("name") or "").strip()
    if not slug:
        return "Pexels video"
    # Pexels slugs commonly end in the same numeric video ID as the API row.
    ident = str(video.get("id") or "").strip()
    if ident and slug.endswith("-" + ident):
        slug = slug[:-(len(ident) + 1)]
    else:
        slug = re.sub(r"-\d{5,}$", "", slug)
    title = re.sub(r"[-_]+", " ", slug)
    title = re.sub(r"\s+", " ", title).strip(" -_")
    return title[:240].title() if title else "Pexels video"


def _pexels(query: str, limit: int) -> list[dict]:
    url = "https://api.pexels.com/v1/videos/search"
    data, key_id = _request_json("pexels", url, params={
        "query": query[:100], "per_page": min(30, max(5, limit)),
        "size": "medium", "locale": "en-US",
    })
    if data is None:
        return []
    out = []
    for video in data.get("videos") or []:
        files = [f for f in (video.get("video_files") or [])
                 if isinstance(f, dict) and f.get("link")
                 and "mp4" in str(f.get("file_type") or "").lower()]
        files.sort(key=lambda f: (int(f.get("height") or 0), int(f.get("width") or 0)), reverse=True)
        chosen = next((f for f in files if _video_resolution_eligible(f.get("width"), f.get("height"))), None)
        if not chosen:
            continue
        user = video.get("user") if isinstance(video.get("user"), dict) else {}
        photographer = str(user.get("name") or video.get("user") or "Pexels contributor")
        photographer_url = str(user.get("url") or video.get("user_url") or "")
        row = _candidate("pexels", "video", str(video.get("id") or ""), _pexels_video_title(video),
            query, str(chosen["link"]), page_url=str(video.get("url") or ""),
            description=f"Photographer: {photographer}",
            tags=video.get("tags") or [], duration=video.get("duration"), width=chosen.get("width"),
            height=chosen.get("height"), uploader=photographer,
            license_name="Pexels License", license_url="https://www.pexels.com/license/",
            extra={"photographer": photographer, "photographer_url": photographer_url,
                   "thumbnail": video.get("image"), "video_id": video.get("id"),
                   "file_quality": chosen.get("quality")})
        if row:
            out.append(row)
    return out[:limit]


def _pixabay(query: str, limit: int) -> list[dict]:
    url = "https://pixabay.com/api/videos/"
    data, key_id = _request_json("pixabay", url, params={
        "q": query[:100], "per_page": min(30, max(3, limit)),
        "safesearch": "true", "order": "popular",
    })
    if data is None:
        return []
    out = []
    for video in data.get("hits") or []:
        variants = video.get("videos") or {}
        options = []
        for label, item in variants.items():
            if not isinstance(item, dict) or not item.get("url"):
                continue
            w, h = int(item.get("width") or 0), int(item.get("height") or 0)
            if _video_resolution_eligible(w, h):
                options.append((w * h, item))
        if not options:
            continue
        options.sort(key=lambda x: x[0], reverse=True)
        chosen = options[0][1]
        page = str(video.get("pageURL") or "")
        direct = str(chosen.get("url") or "")
        row = _candidate("pixabay", "video", str(video.get("id") or ""), str(video.get("tags") or "Pixabay video"),
            query, direct, page_url=page, tags=video.get("tags"),
            duration=video.get("duration"), width=chosen.get("width"),
            height=chosen.get("height"), uploader=str(video.get("user") or ""),
            license_name="Pixabay Content License", license_url="https://pixabay.com/service/license-summary/",
            file_size=chosen.get("size"), extra={"user_id": video.get("user_id"),
            "thumbnail": chosen.get("thumbnail"), "downloads": video.get("downloads")})
        if row:
            out.append(row)
    return out[:limit]


def _coverr(query: str, limit: int) -> list[dict]:
    data, key_id = _request_json("coverr", "https://api.coverr.co/videos", params={
        "query": query[:100], "page_size": min(30, max(5, limit)), "urls": "true",
    })
    if data is None:
        return []
    hits = data.get("hits") or data.get("videos") or []
    out = []
    for video in hits:
        urls = video.get("urls") or {}
        direct = str(urls.get("mp4_download") or urls.get("mp4") or video.get("mp4_download") or "")
        w = video.get("max_width") or video.get("width")
        h = video.get("max_height") or video.get("height")
        if not direct:
            continue
        row = _candidate("coverr", "video", str(video.get("id") or video.get("slug") or ""),
            str(video.get("title") or video.get("name") or "Coverr video"), query, direct,
            page_url=str(video.get("url") or video.get("page_url") or ""),
            description=video.get("description") or "", tags=video.get("tags") or [query],
            duration=video.get("duration"), width=w, height=h, uploader="Coverr",
            license_name="Coverr API License (attribution required)", license_url="https://coverr.co/license",
            extra={"thumbnail": video.get("thumbnail") or video.get("thumbnail_url"),
                   "video_id": video.get("id"), "attribution_required": True,
                   "attribution_text": "Video by Coverr — https://coverr.co"})
        if row and (not row.get("width") or not row.get("height") or _video_resolution_eligible(row["width"], row["height"])):
            out.append(row)
    return out[:limit]


def _soundza(query: str, kind: str, limit: int) -> list[dict]:
    sound_type = "music" if kind == "music" else ("ambience" if kind == "ambience" else "sound_effect")
    params = {"type": sound_type, "q": query[:160], "per_page": min(30, max(5, limit))}
    if kind == "music":
        params.update({"vocals": "none", "parts": "full_mix"})
    data, key_id = _request_json("soundza", "https://api.soundza.com/v1/sounds/search",
                                 params=params)
    if data is None:
        return []
    out = []
    for sound in data.get("sounds") or data.get("results") or []:
        ident = str(sound.get("id") or "")
        if not ident:
            continue
        duration = sound.get("duration")
        file_ext = str(sound.get("file_extension") or "wav").lower().lstrip(".")
        download_url = str(sound.get("download_url") or f"https://api.soundza.com/v1/sounds/{ident}/file")
        lic = sound.get("license") or {}
        if isinstance(lic, dict):
            license_name, license_url = str(lic.get("name") or "Soundza Standard License"), str(lic.get("url") or "https://soundza.com/license")
        else:
            license_name, license_url = "Soundza Standard License", "https://soundza.com/license"
        size = sound.get("size_bytes")
        br = None
        try:
            if size and duration:
                br = round(float(size) * 8 / (float(duration) * 1000), 1)
        except (TypeError, ValueError, ZeroDivisionError):
            pass
        sound_tags = list(sound.get("tags") or sound.get("mood") or [])
        if kind == "music":
            # Downstream policy requires positive evidence of an instrumental/no-vocal source.
            vocal_label = str(sound.get("vocals") or "").strip().casefold()
            if vocal_label in {"none", "no", "instrumental"}:
                sound_tags.append("instrumental no vocals")
            elif vocal_label:
                sound_tags.append("vocals " + vocal_label)
            for field_name in ("form", "parts", "style"):
                value = sound.get(field_name)
                if value:
                    sound_tags.append(str(value).replace("_", " "))
        row = _candidate("soundza", kind, ident, str(sound.get("title") or ""), query,
            download_url, description=sound.get("description") or "",
            tags=sound_tags,
            duration=duration, uploader=(sound.get("creator") or {}).get("name", "") if isinstance(sound.get("creator"), dict) else "",
            license_name=license_name, license_url=license_url,
            bitrate=br, sample_rate=sound.get("sample_rate"), channels=sound.get("channels"),
            file_size=size, download_auth=key_id or "",
            extra={"sound_id": ident, "file_extension": file_ext,
                   "file_type": sound.get("file_type"), "bit_depth": sound.get("bit_depth"),
                   "attribution": sound.get("attribution"), "source_page": sound.get("url"),
                   "preview_files": sound.get("preview_files"), "bpm": sound.get("bpm"),
                   "vocals": sound.get("vocals"), "mood": sound.get("mood"),
                   "lufs": sound.get("lufs"), "true_peak_db": sound.get("true_peak_db"),
                   "gain_db": sound.get("gain_db")})
        if row:
            row["page_url"] = ""
            out.append(row)
    return out[:limit]


def _freesound(query: str, kind: str, limit: int) -> list[dict]:
    fields = "id,name,tags,license,duration,previews,description,url,username,channels,samplerate,filesize"
    data, key_id = _request_json("freesound", "https://freesound.org/apiv2/search/",
        params={"query": query[:160], "page_size": min(30, max(5, limit)), "fields": fields})
    if data is None:
        return []
    out = []
    for sound in data.get("results") or []:
        ident = str(sound.get("id") or "")
        licence = str(sound.get("license") or "")
        low = licence.casefold().replace(" ", "")
        # Keep CC0 and attribution licences. Exclude NC/ND and sampling licences.
        if not (("creativecommons.org/publicdomain/zero" in low)
                or ("creativecommons.org/licenses/by/" in low and "nc" not in low and "nd" not in low)):
            continue
        previews = sound.get("previews") or {}
        hq_preview = bool(previews.get("preview-hq-mp3"))
        direct = str(previews.get("preview-hq-mp3") or previews.get("preview-lq-mp3") or "")
        if not direct:
            continue
        row = _candidate("freesound", kind, ident, str(sound.get("name") or ""), query,
            direct, page_url="", description=sound.get("description") or "",
            tags=sound.get("tags") or [], duration=sound.get("duration"),
            uploader=str(sound.get("username") or ""),
            license_name=("CC0" if "publicdomain/zero" in low else "Creative Commons Attribution"),
            license_url=licence, sample_rate=sound.get("samplerate"),
            channels=sound.get("channels"), file_size=sound.get("filesize"),
            extra={"sound_id": ident, "sound_page": sound.get("url"),
                   "download_mode": "high_quality_preview"})
        if row:
            row["page_url"] = ""
            # FreeSound previews are MP3 encodes; the official API exposes the
            # original download endpoint only to OAuth2 clients.
            row["bitrate_kbps"] = 192.0 if hq_preview else 96.0
            out.append(row)
    return out[:limit]


_PROVIDER_SEARCH = {
    ("pexels", "video"): lambda q, n: _pexels(q, n),
    ("pixabay", "video"): lambda q, n: _pixabay(q, n),
    ("coverr", "video"): lambda q, n: _coverr(q, n),
}


def _provider_query(provider: str, kind: str, query: str, limit: int) -> list[dict]:
    # Bound same-provider fan-out across simultaneously planned scenes/cues.
    # Independent providers still run in parallel; duplicate keys do not create
    # extra concurrency or quota.
    gate = _PROVIDER_LOCKS[provider]
    request_started = time.monotonic()
    if not gate.acquire(timeout=8.5):
        return []
    try:
        cached = _cache_get(provider, kind, query)
        if cached is not None:
            try:
                from . import retrieval_learning
                retrieval_learning.record(kind, provider, query, "cache_hit",
                                          elapsed_s=time.monotonic()-request_started)
            except Exception:
                pass
            return cached[:limit]
        if not _key_ids(provider):
            _set_provider_status(provider, "missing_key", "No API key saved")
            return []
        if not _provider_ready(provider):
            return []
        try:
            if provider in ("pexels", "pixabay", "coverr"):
                rows = _PROVIDER_SEARCH[(provider, "video")](query, limit)
            elif provider == "soundza":
                rows = _soundza(query, kind, limit)
            elif provider == "freesound":
                rows = _freesound(query, kind, limit)
            else:
                rows = []
            # Never cache an empty or failed result: a transient timeout or
            # quota error used to poison the provider cache for hours.
            if rows:
                _cache_put(provider, kind, query, rows)
            try:
                from . import retrieval_learning
                retrieval_learning.record(
                    kind, provider, query, "api_hit" if rows else "api_empty",
                    elapsed_s=time.monotonic()-request_started,
                )
            except Exception:
                pass
            if not rows:
                h = _health()
                current = h["providers"].get(provider, {})
                if current.get("status") == "working":
                    current["message"] = "API responded; no eligible candidates for this query"
                    current["candidates"] = 0
                    h["providers"][provider] = current
                    _save_health(h)
            return rows
        except Exception as exc:
            try:
                from . import retrieval_learning
                retrieval_learning.record("video" if kind == "video" else kind,
                                          provider, query, "api_error",
                                          elapsed_s=time.monotonic()-request_started)
            except Exception:
                pass
            log.warning("Media API adapter failed: provider=%s type=%s", provider, type(exc).__name__)
            _set_provider_status(provider, "error", f"Adapter error ({type(exc).__name__})")
            return []
    finally:
        gate.release()


def search(query: str, kind: str, limit: int = 12,
           timeout_s: float = 8.0) -> list[dict]:
    """Fetch independent providers concurrently under one strict wall-clock budget."""
    kind = "sfx" if str(kind).lower() == "ambience" else str(kind).lower()
    if kind not in ("video", "sfx", "music"):
        return []
    q = re.sub(r"\s+", " ", str(query or "")).strip()[:160]
    if not q:
        return []
    n = max(1, min(MAX_RESULTS, int(limit)))
    providers = ("pexels", "pixabay", "coverr") if kind == "video" else ("soundza", "freesound")
    pool = ThreadPoolExecutor(max_workers=len(providers))
    futures = {pool.submit(_provider_query, provider, kind, q, n): provider
               for provider in providers}
    rows: list[dict] = []
    try:
        done, pending = cf.wait(
            futures, timeout=max(1.0, min(12.0, float(timeout_s))),
            return_when=cf.ALL_COMPLETED,
        )
        for future in done:
            try:
                rows.extend(future.result() or [])
            except Exception as exc:
                log.debug("Provider search failed: %s", type(exc).__name__)
        for future in pending:
            future.cancel()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    unique, seen = [], set()
    for row in rows:
        ident = str(row.get("candidate_id") or row.get("url") or "")
        if ident and ident not in seen:
            seen.add(ident)
            unique.append(row)
    return unique[: max(n, min(36, n * 3))]


def has_configured_provider(kind: str) -> bool:
    providers = ("pexels", "pixabay", "coverr") if kind == "video" else ("soundza", "freesound")
    return any(_key_ids(p) for p in providers)


def save_keys(provider: str, values: list[str]) -> dict:
    if provider not in SPECS:
        raise ValueError("Unknown media API provider")
    if len(values or []) > 3:
        raise ValueError("At most three credentials per provider are supported")
    old = app_config.load_secrets()
    prefix = f"{KEY_PREFIX}{provider}."
    # Blank form slots mean "leave the saved credential unchanged". This
    # allows a user to rotate one key without accidentally deleting the others.
    for index, value in enumerate(values or [], 1):
        key = str(value or "").strip()
        if key:
            old[f"{prefix}{index}"] = key
    app_config.save_secrets(old)
    app_config.register_all_secrets()
    h = _health()
    h["providers"].pop(provider, None)
    for key_id in list(h["keys"]):
        if key_id.startswith(prefix):
            h["keys"].pop(key_id, None)
    _save_health(h)
    return snapshot()


def snapshot() -> dict:
    h = _health()
    categories = {"stock": [], "sfx": [], "music": []}
    mapping = {
        "pexels": ("stock", "Pexels"),
        "pixabay": ("stock", "Pixabay"),
        "coverr": ("stock", "Coverr"),
        "soundza": ("sfx", "Soundza"),
        "freesound": ("sfx", "Freesound"),
    }
    # Soundza is also a music provider; Freesound can contribute if its
    # high-quality preview passes the same existing music-content gate.
    for provider, (category, name) in mapping.items():
        ids = _key_ids(provider)
        row = h["providers"].get(provider, {})
        item = {
            "id": provider, "name": name, "category": category,
            "status": row.get("status", "configured" if ids else "missing_key"),
            "message": row.get("message", "Credentials saved; not tested yet" if ids else "API key not saved"),
            "tested_at": row.get("tested_at", 0),
            "elapsed_ms": row.get("elapsed_ms", 0),
            "candidates": row.get("candidates", 0),
            "cooldown_until": row.get("cooldown_until", 0),
            "configured_keys": len(ids),
            "keys": [{
                "label": f"Key {i+1}",
                "status": h["keys"].get(k, {}).get("status", "saved"),
                "cooldown_until": h["keys"].get(k, {}).get("cooldown_until", 0),
                "message": h["keys"].get(k, {}).get("message", ""),
            } for i, k in enumerate(ids)],
        }
        categories[category].append(item)
    # Music uses the same audio providers; derive it by id, never by list index.
    categories["music"] = [
        {**item, "category": "music"}
        for item in categories["sfx"] if item["id"] in {"soundza", "freesound"}
    ]
    summary = {}
    for cat, items in categories.items():
        summary[cat] = {
            "total": len(items),
            "configured": sum(x["configured_keys"] > 0 for x in items),
            "working": sum(x["status"] == "working" for x in items),
            "quota": sum(x["status"] == "quota" for x in items),
            "missing": sum(x["status"] == "missing_key" for x in items),
        }
    return {"providers": categories, "summary": summary, "checked_at": max(
        (r.get("tested_at", 0) for rows in categories.values() for r in rows), default=0)}


def _probe_one(provider: str, key_id: str | None = None) -> dict:
    query = {"pexels": "dark hallway", "pixabay": "dark hallway",
             "coverr": "dark hallway", "soundza": "door creak",
             "freesound": "door creak"}[provider]
    started = time.monotonic()
    if provider == "pexels":
        data, _kid = _request_json(provider, "https://api.pexels.com/v1/videos/search",
            params={"query": query, "per_page": 1, "size": "medium"}, key_id=key_id, probe=True)
        hits = (data or {}).get("videos") or []
    elif provider == "pixabay":
        data, _kid = _request_json(provider, "https://pixabay.com/api/videos/",
            params={"q": query, "per_page": 3, "safesearch": "true"}, key_id=key_id, probe=True)
        hits = (data or {}).get("hits") or []
    elif provider == "coverr":
        data, _kid = _request_json(provider, "https://api.coverr.co/videos",
            params={"query": query, "page_size": 1, "urls": "true"}, key_id=key_id, probe=True)
        hits = (data or {}).get("hits") or []
    elif provider == "soundza":
        data, _kid = _request_json(provider, "https://api.soundza.com/v1/sounds/search",
            params={"type": "sound_effect", "q": query, "per_page": 1}, key_id=key_id, probe=True)
        hits = (data or {}).get("sounds") or []
    else:
        data, _kid = _request_json(provider, "https://freesound.org/apiv2/search/",
            params={"query": query, "page_size": 1, "fields": "id,name,license,previews"},
            key_id=key_id, probe=True)
        hits = (data or {}).get("results") or []
    elapsed = int((time.monotonic() - started) * 1000)
    state = _health()["providers"].get(provider, {})
    return {"provider": provider, "key": key_id, "ok": data is not None,
            "status": state.get("status", "error"), "message": state.get("message", ""),
            "latency_ms": elapsed, "results": len(hits)}


def check_all(all_keys: bool = True) -> dict:
    """Verify configured credentials individually without repeating quota-limited keys."""
    results = []
    for provider in SPECS:
        ids = _key_ids(provider)
        if not ids:
            _set_provider_status(provider, "missing_key", "No API key saved")
            results.append(_probe_one(provider))
            continue
        for key_id in (ids if all_keys else ids[:1]):
            results.append(_probe_one(provider, key_id))
    return {"checks": results, **snapshot()}


def resolve_download(candidate: dict) -> tuple[str, dict]:
    """Return URL and headers for a candidate from an API provider.

    Soundza's stable /file endpoint authenticates and redirects to a short-lived
    signed CDN URL. We keep the key out of candidate manifests and URLs.
    """
    provider = str(candidate.get("source") or "")
    key_id = str(candidate.get("_media_api_auth") or "")
    url = str(candidate.get("direct_url") or candidate.get("url") or "")
    if provider != "soundza" or not key_id:
        return url, {}
    key = _secret(key_id)
    if not key:
        raise RuntimeError("Soundza download credential is missing")
    # Never send the bearer credential to a candidate-supplied host or across
    # a redirect. Only the provider's own API host may receive it.
    if urlsplit(url).hostname != "api.soundza.com":
        raise RuntimeError("Soundza download URL host is not api.soundza.com")
    response = requests.get(url, headers={"Authorization": "Bearer " + key},
                            timeout=15, allow_redirects=False, stream=True)
    try:
        if response.status_code in (301, 302, 303, 307, 308):
            location = response.headers.get("Location") or response.headers.get("location") or ""
            if not location.startswith(("https://", "http://")):
                raise RuntimeError("Soundza redirect has no valid URL")
            return location, {}
        response.raise_for_status()
        return response.url, {}
    finally:
        response.close()


def status_report() -> list[dict]:
    snap = snapshot()
    return [row for cat in ("stock", "sfx", "music") for row in snap["providers"][cat]
            if cat != "music"]


# --- First-class stock photograph discovery ---------------------------------

def _image_candidate(provider: str, ident: str, title: str, query: str,
                     download_url: str, preview_url: str, page_url: str,
                     width: Any, height: Any, uploader: str,
                     license_name: str, license_url: str, *,
                     description: str = "", tags: Any = None,
                     extra: dict | None = None) -> dict | None:
    """Normalize photo metadata without downloading the full-resolution image."""
    if not download_url.startswith(("https://", "http://")):
        return None
    try:
        w, h = int(width or 0), int(height or 0)
    except (TypeError, ValueError, OverflowError):
        w, h = 0, 0
    if w < 320 or h < 240:
        return None
    tag_list = tags.split(",") if isinstance(tags, str) else (tags or [])
    tag_list = [str(x).strip() for x in tag_list if str(x).strip()]
    cid = f"{provider}:{ident or hashlib.sha1(download_url.encode()).hexdigest()[:18]}"
    return {
        "id": cid, "candidate_id": cid, "source": provider,
        "scraper_id": "media_api_" + provider,
        "category": "stock", "type": "image", "kind": "image",
        "title": str(title or "Stock photograph")[:240],
        "description": str(description or "")[:1200],
        "tags": tag_list, "keywords": [], "search_query": str(query)[:180],
        "duration": None, "width": w, "height": h,
        "uploader": str(uploader or "")[:160],
        "url": download_url, "direct_url": download_url,
        "page_url": str(page_url or ""),
        "preview_url": str(preview_url or download_url),
        "license": license_name, "license_url": license_url,
        "license_verified": bool(license_name and license_url),
        "licence_verified": bool(license_name and license_url),
        "license_verified_at": time.time(),
        "rank": 9, "penalty": 0, "relevance": 0.0,
        "extra": {"api_provider": provider, "api_v": 2,
                  "asset_type": "still_image", **(extra or {})},
    }


def _pexels_images(query: str, limit: int) -> list[dict]:
    data, _key_id = _request_json(
        "pexels", "https://api.pexels.com/v1/search",
        params={"query": query[:100], "per_page": min(20, max(4, limit)),
                "locale": "en-US"},
        timeout=9.0,
    )
    if data is None:
        return None
    out = []
    for photo in data.get("photos") or []:
        if not isinstance(photo, dict):
            continue
        src = photo.get("src") if isinstance(photo.get("src"), dict) else {}
        user = photo.get("photographer") or "Pexels contributor"
        page = str(photo.get("url") or "")
        ident = str(photo.get("id") or "")
        alt = str(photo.get("alt") or "").strip()
        # Pexels does not expose photo tags/titles in its API. The alt text is
        # treated as metadata only; actual suitability is checked by the VLM.
        path_title = ""
        try:
            from urllib.parse import unquote, urlsplit
            path_title = unquote(urlsplit(page).path.rstrip("/").split("/")[-1]).replace("-", " ")
        except Exception:
            pass
        row = _image_candidate(
            "pexels", ident, alt or path_title or "Pexels photograph",
            query, str(src.get("original") or src.get("large2x") or ""),
            str(src.get("medium") or src.get("small") or src.get("large") or ""),
            page, photo.get("width"), photo.get("height"), str(user),
            "Pexels License", "https://www.pexels.com/license/",
            description=alt,
            extra={
                "photographer": str(user),
                "photographer_url": str(photo.get("photographer_url") or ""),
                "photographer_id": photo.get("photographer_id"),
                "avg_color": photo.get("avg_color"),
                "pexels_photo_id": ident,
            },
        )
        if row:
            out.append(row)
    return out[:limit]


def _pixabay_images(query: str, limit: int) -> list[dict]:
    data, _key_id = _request_json(
        "pixabay", "https://pixabay.com/api/",
        params={"q": query[:100], "per_page": min(20, max(4, limit)),
                "image_type": "photo", "safesearch": "true",
                "order": "popular"},
        timeout=9.0,
    )
    if data is None:
        return None
    out = []
    for photo in data.get("hits") or []:
        if not isinstance(photo, dict):
            continue
        ident = str(photo.get("id") or "")
        tags = photo.get("tags") or ""
        row = _image_candidate(
            "pixabay", ident, str(tags or "Pixabay photograph"),
            query, str(photo.get("largeImageURL") or photo.get("webformatURL") or ""),
            str(photo.get("webformatURL") or photo.get("previewURL") or ""),
            str(photo.get("pageURL") or ""),
            photo.get("imageWidth"), photo.get("imageHeight"),
            str(photo.get("user") or "Pixabay contributor"),
            "Pixabay Content License",
            "https://pixabay.com/service/license-summary/",
            description=str(tags or ""),
            tags=tags,
            extra={
                "photographer": str(photo.get("user") or ""),
                "photographer_id": photo.get("user_id"),
                "pixabay_photo_id": ident,
                "downloads": photo.get("downloads"),
                "views": photo.get("views"),
                "image_size": photo.get("imageSize"),
                "webformat_width": photo.get("webformatWidth"),
                "webformat_height": photo.get("webformatHeight"),
            },
        )
        if row:
            out.append(row)
    return out[:limit]


def search_images(query: str, limit: int = 8, timeout_s: float = 10.0) -> list[dict]:
    """Search Pexels Photos and Pixabay Images with metadata-only bounded requests.

    Results are cached for 24 hours. Full images are not fetched here; callers
    must preview-screen a shortlist with the vision model before downloading.
    """
    q = re.sub(r"\s+", " ", str(query or "")).strip()[:100]
    if not q:
        return []
    n = max(1, min(12, int(limit)))
    providers = ("pexels", "pixabay")
    pool = ThreadPoolExecutor(max_workers=2)
    futures = {}
    for provider in providers:
        futures[pool.submit(_image_provider_query, provider, q, n)] = provider
    rows: list[dict] = []
    try:
        done, pending = cf.wait(
            futures, timeout=max(1.0, min(12.0, float(timeout_s))),
            return_when=cf.ALL_COMPLETED,
        )
        for future in done:
            try:
                rows.extend(future.result() or [])
            except Exception as exc:
                log.warning("Image search failed for %s: %s", futures[future], type(exc).__name__)
        for future in pending:
            future.cancel()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    unique, seen = [], set()
    for row in rows:
        ident = str(row.get("candidate_id") or row.get("id") or row.get("direct_url") or "")
        if ident and ident not in seen:
            seen.add(ident)
            unique.append(row)
    return unique[:max(n, min(24, n * 2))]


def _image_provider_query(provider: str, query: str, limit: int) -> list[dict]:
    gate = _PROVIDER_LOCKS[provider]
    if not gate.acquire(timeout=8.0):
        return []
    started = time.monotonic()
    try:
        cached = _cache_get(provider, "image", query)
        if cached is not None:
            try:
                from . import retrieval_learning
                retrieval_learning.record("image", provider, query, "cache_hit",
                                          elapsed_s=time.monotonic()-started)
            except Exception:
                pass
            return cached[:limit]
        if not _key_ids(provider):
            _set_provider_status(provider, "missing_key", "No API key saved")
            return []
        if not _provider_ready(provider):
            return []
        rows = _pexels_images(query, limit) if provider == "pexels" else _pixabay_images(query, limit)
        if rows is None:
            # Auth, quota and network failures are transient and must not become
            # an empty-result cache entry. The provider health/cooldown owns these.
            return []
        # Photo results use a 24h TTL independently of Pexels video metadata.
        _cache_put(provider, "image", query, rows, ttl_s=24 * 3600)
        try:
            from . import retrieval_learning
            retrieval_learning.record(
                "image", provider, query, "api_hit" if rows else "api_empty",
                elapsed_s=time.monotonic()-started,
            )
        except Exception:
            pass
        _set_provider_status(
            provider, "working" if rows else "working",
            "Image search returned candidates" if rows else "Image API responded; no photos matched",
            elapsed_ms=int((time.monotonic() - started) * 1000),
            candidates=len(rows),
        )
        return rows
    except Exception as exc:
        try:
            from . import retrieval_learning
            retrieval_learning.record("image", provider, query, "api_error",
                                      elapsed_s=time.monotonic()-started)
        except Exception:
            pass
        _set_provider_status(provider, "error", f"Image adapter error ({type(exc).__name__})", cooldown_s=12)
        log.warning("Image API adapter failed: provider=%s error=%s", provider, type(exc).__name__)
        return []
    finally:
        gate.release()
