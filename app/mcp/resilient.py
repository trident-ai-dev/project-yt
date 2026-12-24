"""Resilient media extraction — the self-healer's rescue battery.

When a scraper's own parser drifts (site markup changed) but the page is
still served, these GENERIC strategies recover candidates from the raw
HTML without knowing anything about the site's structure. Strategies run
in order; the first that yields results wins (and is remembered by the
healer as the learned strategy).

Strategies:
  1. jsonld        — JSON-LD VideoObject / AudioObject / MusicRecording
  2. video_tags    — <video src>/<source src> with .mp4/.webm
  3. audio_tags    — <audio src> with audio extensions
  4. og_meta       — og:video / og:audio / twitter:player meta
  5. embedded_json — brace-matched JSON blobs containing video_files/audio urls
  6. cdn_links     — direct CDN-style media URLs (domain/path filtered)
  7. link_preload  — <link rel=preload as=video/audio>

Every candidate is normalized to the common MCP schema and labeled with
`rescue: True` + `rescue_strategy` so the healer can learn what works.
"""
from __future__ import annotations

import json
import re

from ..ids import clip_id, digest
from .base import make_candidate

_ISO_DUR = re.compile(r"T(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?")

MEDIA_DOMAINS = (
    "cdn.pixabay.com", "videos.pexels.com", "player.vimeo.com",
    "assets.mixkit.co", "cdn.coverr.co", "cdn.freesound.org",
    "ak.picdn.net", "media.istockphoto.com", "player.pexels.com",
    "media.giphy.com", "cdn.zapsplat.com", "storage.googleapis.com",
    "video.xx.fbcdn.net", "cdn.jsdelivr.net",
)
AUDIO_PATH_HINTS = ("audio", "music", "sound", "sfx", "preview", "track",
                    "sample", "effect", "download/audio")
VIDEO_PATH_HINTS = ("video", "videos", "preview", "clip", "footage", "stock",
                    "video-files", "external", "1080p", "720p", "360p", "4k")


def _iso_duration(value: str | None) -> float | None:
    if not value:
        return None
    m = _ISO_DUR.search(str(value))
    if not m:
        return None
    return round(int(m.group(1) or 0) * 60 + float(m.group(2) or 0), 3)


def _title_near(page: str, pos: int, radius: int = 3000) -> str:
    window = page[max(0, pos - radius):pos + radius + 200]
    for pat in (r'alt="([^"]{4,150})"', r'aria-label="([^"]{4,150})"',
                r'title="([^"]{4,150})"', r'<h[1-3][^>]*>([^<]{4,150})</h[1-3]>',
                r'"name":"([^"]{3,150})"'):
        m = re.search(pat, window)
        if m:
            return m.group(1).strip()
    return ""


def _slug_from_url(url: str) -> str:
    base = url.split("?")[0].rsplit("/", 1)[-1]
    base = re.sub(r"\.(mp4|webm|mp3|ogg|wav|flac|m4a)$", "", base, flags=re.I)
    base = re.sub(r"[_\-\d]+$", "", base)
    return base.replace("-", " ").replace("_", " ").strip().title() or "media"


def _keywords(text: str, limit: int = 8) -> list[str]:
    seen, out = set(), []
    for t in re.split(r"[^a-zA-Z]+", (text or "").lower()):
        if len(t) > 2 and t not in seen:
            seen.add(t)
            out.append(t)
    return out[:limit]


def _looks_like_media(url: str, category: str) -> bool:
    """Reject tracker/analytics URLs; keep real media links."""
    url_l = url.lower()
    if category in ("sfx", "music"):
        if not re.search(r"\.(mp3|ogg|wav|flac|m4a)(\?|$)", url_l):
            return False
        return any(h in url_l for h in AUDIO_PATH_HINTS) or \
            any(d in url_l for d in MEDIA_DOMAINS)
    if not re.search(r"\.(mp4|webm|mov|m4v)(\?|$)", url_l):
        return False
    return any(h in url_l for h in VIDEO_PATH_HINTS) or \
        any(d in url_l for d in MEDIA_DOMAINS)


def _candidate(scraper_id: str, category: str, source: str, url: str,
               page: str, pos: int, strategy: str, **fields) -> dict:
    title = fields.pop("title", None) or _title_near(page, pos) or _slug_from_url(url)
    kind = "audio" if category in ("sfx", "music") else "video"
    cand = make_candidate(
        clip_id("rescue:" + digest(url, 20)), scraper_id, category,
        source=source, title=title, keywords=_keywords(title),
        type=kind, page_url="", direct_url=url, thumb_url="",
        license="self-healed extraction (verify license on source page)",
        format=url.rsplit(".", 1)[-1].split("?")[0][:4],
        **fields,
    )
    cand["extra"]["rescue"] = True
    cand["extra"]["rescue_strategy"] = strategy
    return cand


def extract_media(page: str, category: str, scraper_id: str,
                  source: str, limit: int = 15) -> list[dict]:
    """Run the strategy battery; return normalized candidates."""
    out: list[dict] = []
    seen: set[str] = set()

    def add(url: str, pos: int, strategy: str, **fields) -> None:
        if not url or url in seen or len(out) >= limit:
            return
        if not _looks_like_media(url, category):
            return
        seen.add(url)
        out.append(_candidate(scraper_id, category, source, url, page, pos,
                              strategy, **fields))

    # 1. JSON-LD
    for m in re.finditer(r'<script type="application/ld\+json">(.*?)</script>', page, re.S):
        try:
            data = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        t = data.get("@type")
        if t not in ("VideoObject", "AudioObject", "MusicRecording"):
            continue
        url = data.get("contentUrl") or data.get("url") or ""
        add(str(url).replace("&amp;", "&"), m.start(), "jsonld",
            title=data.get("name") or data.get("headline") or "",
            duration=_iso_duration(data.get("duration")))

    # 2. video tags
    if category == "stock":
        for m in re.finditer(r'<video[^>]*src="([^"]+)"', page):
            add(m.group(1).replace("&amp;", "&"), m.start(), "video_tags")
        for m in re.finditer(r'<source[^>]*src="([^"]+\.(?:mp4|webm)[^"]*)"', page):
            add(m.group(1).replace("&amp;", "&"), m.start(), "video_tags")

    # 3. audio tags
    if category in ("sfx", "music"):
        for m in re.finditer(r'<audio[^>]*src="([^"]+)"', page):
            add(m.group(1).replace("&amp;", "&"), m.start(), "audio_tags")
        for m in re.finditer(r'<source[^>]*src="([^"]+\.(?:mp3|ogg|wav|flac|m4a)[^"]*)"', page):
            add(m.group(1).replace("&amp;", "&"), m.start(), "audio_tags")

    # 4. og meta
    prop = "video" if category == "stock" else "audio"
    for m in re.finditer(r'property="og:%s"[^>]*content="([^"]+)"' % prop, page):
        add(m.group(1).replace("&amp;", "&"), m.start(), "og_meta")

    # 5. embedded JSON (video_files shape and friends)
    if not out:
        for m in re.finditer(r'"(?:video_files|audio_files|files)"\s*:\s*\[', page):
            blob = _json_blob_at(page, m.start())
            for url in _media_links_in(blob, category):
                add(url, m.start(), "embedded_json")

    # 6. direct CDN links
    if not out:
        pat = (r'https?://[^"\'\\\s<>]+?\.(?:mp3|ogg|wav|flac|m4a)(?:\?[^"\'\\\s<>]*)?'
               if category in ("sfx", "music")
               else r'https?://[^"\'\\\s<>]+?\.(?:mp4|webm)(?:\?[^"\'\\\s<>]*)?')
        for m in re.finditer(pat, page, re.I):
            add(m.group(0).replace("&amp;", "&"), m.start(), "cdn_links")

    # 7. preload hints
    if not out:
        for m in re.finditer(r'<link[^>]*rel="preload"[^>]*as="(?:video|audio)"[^>]*href="([^"]+)"', page):
            add(m.group(1).replace("&amp;", "&"), m.start(), "link_preload")

    return out


def _json_blob_at(page: str, marker: int, max_radius: int = 200_000) -> str:
    """Return the JSON object (brace-matched, string-aware) enclosing marker."""
    start = _enclosing_open(page, marker)
    if start == -1:
        return ""
    end = _match_brace(page, start)
    return page[start:end + 1] if end != -1 else ""


def _enclosing_open(text: str, marker: int) -> int:
    depth, in_str = 0, False
    i = marker - 1
    while i >= 0:
        ch = text[i]
        if in_str:
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "}":
                depth += 1
            elif ch == "{":
                depth -= 1
                if depth < 0:
                    return i
        i -= 1
    return -1


def _match_brace(text: str, start: int, max_len: int = 2_000_000) -> int:
    depth, in_str, esc = 0, False, False
    i, limit = start, min(len(text), start + max_len)
    while i < limit:
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    return -1


def _media_links_in(blob: str, category: str) -> list[str]:
    pat = (r'"link"\s*:\s*"(https?://[^"]+?(?:mp3|ogg|wav|flac|m4a)[^"]*)"'
           if category in ("sfx", "music")
           else r'"link"\s*:\s*"(https?://[^"]+?\.(?:mp4|webm)[^"]*)"')
    out = []
    for m in re.finditer(pat, blob, re.I):
        url = (m.group(1).replace("\\u0026", "&").replace("\\/", "/")
               .replace("&amp;", "&"))
        if url not in out:
            out.append(url)
    return out
