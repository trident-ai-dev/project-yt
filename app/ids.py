"""Deterministic ID generation for Project YT.

IDs must be stable across resumes so that manifests, assets and LLM
references never drift. Project IDs are unique per creation; everything
inside a project is derived deterministically from parent ids + counters.
"""
from __future__ import annotations

import hashlib
import re
import secrets
import unicodedata

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(text: str, max_len: int = 40) -> str:
    """Deterministic, filesystem-safe slug."""
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().replace("&", " and ")
    text = _SLUG_RE.sub("-", text).strip("-")
    return (text[:max_len] or "item").strip("-")


def digest(text: str, length: int = 12) -> str:
    """Stable hex digest used for asset/clip ids derived from content references."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:length]


def new_project_id(now_ts: float | None = None) -> str:
    """Unique project id: yt-<epochhex>-<random>."""
    import time
    ts = int(now_ts if now_ts is not None else time.time())
    return f"yt-{ts:x}-{secrets.token_hex(3)}"


def chapter_id(index: int) -> str:
    return f"ch{index:03d}"


def chunk_id(chapter_index: int, chunk_index: int) -> str:
    return f"ck{chapter_index:02d}-{chunk_index:02d}"


def scene_id(chunk_id_str: str, index: int) -> str:
    return f"{chunk_id_str}-s{index:03d}"


def event_id(chunk_id_str: str, index: int) -> str:
    return f"{chunk_id_str}-e{index:03d}"


def clip_id(source_ref: str) -> str:
    """Stable id for a media candidate derived from its source reference."""
    return f"clip_{digest(source_ref, 10)}"


def audio_asset_id(source_ref: str, kind: str) -> str:
    return f"{kind}_{digest(source_ref, 10)}"


def event_ref(project_id: str, seq: int) -> str:
    return f"{project_id}:{seq:06d}"
