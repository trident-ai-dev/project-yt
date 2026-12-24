"""Safe, bounded download of vision-approved stock photographs."""
from __future__ import annotations
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any
import requests
from PIL import Image, ImageFile
from . import retrieval_learning

Image.MAX_IMAGE_PIXELS = 30_000_000
ImageFile.LOAD_TRUNCATED_IMAGES = False
MAX_IMAGE_BYTES = 32 * 1024 * 1024


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(512 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download_approved_image(candidate: dict[str, Any], output: str | Path,
                            query: str, verification: dict[str, Any] | None = None) -> tuple[Path, dict]:
    """Download one full-resolution photograph only after a VLM PASS."""
    qc = verification if isinstance(verification, dict) else {}
    from . import visual_verify
    expected_prompt_version = visual_verify.PROMPT_VERSION + "-still-image-v3"
    if (qc.get("decision") != "pass"
            or not str(qc.get("query_key") or "").strip()
            or qc.get("prompt_version") != expected_prompt_version
            or qc.get("critical_requirements_match") is not True):
        raise RuntimeError("image download blocked: current critical-detail planned-scene vision PASS is missing")
    url = str(candidate.get("direct_url") or candidate.get("url") or "").strip()
    if not url.startswith(("https://", "http://")):
        raise RuntimeError("image download blocked: missing provider image URL")
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    started = time.monotonic()
    total = 0
    try:
        with requests.get(url, timeout=(10, 35), stream=True,
                          headers={"User-Agent": "ProjectYT/2.0 (stock-media acquisition)"}) as response:
            response.raise_for_status()
            content_type = str(response.headers.get("Content-Type") or "").split(";", 1)[0].lower()
            if content_type and not content_type.startswith("image/"):
                raise RuntimeError("provider returned a non-image response")
            announced = int(response.headers.get("Content-Length") or 0)
            if announced > MAX_IMAGE_BYTES:
                raise RuntimeError(f"image exceeds {MAX_IMAGE_BYTES // (1024*1024)} MiB download budget")
            with part.open("wb") as stream:
                for chunk in response.iter_content(chunk_size=128 * 1024):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > MAX_IMAGE_BYTES:
                        raise RuntimeError("image exceeded bounded download size")
                    stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())
        if total < 2048:
            raise RuntimeError("downloaded photograph is empty or too small")
        with Image.open(part) as im:
            im.verify()
        with Image.open(part) as im:
            width, height = im.size
            fmt = str(im.format or "").upper()
            if width < 320 or height < 240 or width * height > Image.MAX_IMAGE_PIXELS:
                raise RuntimeError(f"photograph dimensions are not eligible: {width}x{height}")
        ext = {"JPEG": ".jpg", "JPG": ".jpg", "PNG": ".png",
               "WEBP": ".webp", "AVIF": ".avif"}.get(fmt)
        if not ext:
            raise RuntimeError(f"unsupported image format from provider: {fmt or 'unknown'}")
        if target.suffix.lower() != ext:
            target = target.with_suffix(ext)
            part2 = target.with_suffix(target.suffix + ".part")
            part.replace(part2)
            part = part2
        part.replace(target)
        digest = _sha256(target)
        metadata = {
            "kind": "image", "asset_type": "still_image",
            "id": str(candidate.get("id") or candidate.get("candidate_id") or ""),
            "provider": str(candidate.get("source") or ""),
            "title": str(candidate.get("title") or ""),
            "page_url": str(candidate.get("page_url") or ""),
            "original_url": str(candidate.get("direct_url") or candidate.get("url") or ""),
            "contributor": str(candidate.get("uploader") or ""),
            "license": str(candidate.get("license") or ""),
            "license_url": str(candidate.get("license_url") or ""),
            "width": width, "height": height, "format": fmt,
            "bytes": total, "sha256": digest, "path": str(target),
            "query": str(query or "")[:240],
            "visual_verification": qc,
            "downloaded_at": time.time(),
        }
        sidecar = target.with_suffix(target.suffix + ".source.json")
        tmp = sidecar.with_suffix(sidecar.suffix + ".tmp")
        tmp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(sidecar)
        try:
            from app.resources import project_yt_memory_mb
            ram = project_yt_memory_mb()
        except Exception:
            ram = 0.0
        retrieval_learning.record(
            "image", str(candidate.get("source") or ""), query, "download_ok",
            elapsed_s=time.monotonic()-started, bytes_count=total, ram_mb=ram,
        )
        return target, metadata
    except Exception as exc:
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            from app.resources import project_yt_memory_mb
            ram = project_yt_memory_mb()
        except Exception:
            ram = 0.0
        retrieval_learning.record(
            "image", str(candidate.get("source") or ""), query, "download_fail",
            elapsed_s=time.monotonic()-started, ram_mb=ram,
        )
        raise
