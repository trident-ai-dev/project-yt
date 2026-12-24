"""feedparse — RSS/Atom feed discovery for the healer's channel ladder.

Feeds are bot-friendly by design (sites publish them FOR crawlers). When
a site's HTML search page is blocked or drifted, the feed often still
works and yields titles + links + categories (+ media enclosures when
published). Feed candidates get validated later like any other candidate
(download → ffprobe) so quality stays guaranteed.
"""
from __future__ import annotations

import html
import re

from ..ids import clip_id, digest
from .base import make_candidate

_ITEM_RE = re.compile(r"<(?:item|entry)>(.*?)</(?:item|entry)>", re.S)
_TITLE_RE = re.compile(r"<(?:title|media:title)[^>]*>(.*?)</(?:title|media:title)>", re.S)
_LINK_RE = re.compile(r"<link[^>]*href=\"([^\"]+)\"[^>]*/?>|"
                      r"<link[^>]*>([^<]+)</link>")
_ENCLOSURE_RE = re.compile(r"<enclosure[^>]*url=\"([^\"]+)\"[^>]*>")
_CONTENT_RE = re.compile(r"<media:content[^>]*url=\"([^\"]+)\"[^>]*>")
_CATEGORY_RE = re.compile(r"<category[^>]*>([^<]+)</category>")
_GUID_RE = re.compile(r"<guid[^>]*>([^<]+)</guid>")


def _strip(text: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", "", text or ""))
    return re.sub(r"\s+", " ", text).strip()


def parse_feed(page: str, scraper_id: str, scraper_name: str,
               category: str, limit: int = 15) -> list[dict]:
    out: list[dict] = []
    for m in _ITEM_RE.finditer(page):
        if len(out) >= limit:
            break
        seg = m.group(1)
        title = _TITLE_RE.search(seg)
        title_txt = _strip(title.group(1)) if title else ""
        link_m = _LINK_RE.search(seg)
        link = (link_m.group(1) or link_m.group(2) or "") if link_m else ""
        enc = _ENCLOSURE_RE.search(seg)
        content = _CONTENT_RE.search(seg)
        media_url = (enc.group(1) if enc else content.group(1) if content else "")
        cats = [_strip(c) for c in _CATEGORY_RE.findall(seg) if _strip(c)][:6]
        guid = _GUID_RE.search(seg)
        ref = (media_url or link or (guid.group(1) if guid else title_txt))
        if not ref or not title_txt:
            continue
        kind = "audio" if category in ("sfx", "music") else "video"
        out.append(make_candidate(
            clip_id("feed:" + digest(ref, 20)), scraper_id, category,
            source=scraper_name, title=title_txt,
            keywords=[c.lower() for c in cats] or
                     [t for t in re.split(r"[^a-zA-Z]+", title_txt.lower()) if len(t) > 2][:8],
            type=kind, duration=None, width=None, height=None,
            page_url=link if link.startswith("http") else "",
            direct_url=media_url if media_url.startswith("http") else "",
            thumb_url="", author="", license="",
            format=(media_url.rsplit(".", 1)[-1].split("?")[0][:4] if media_url else ""),
            extra={"rescue": True, "rescue_strategy": "feed"},
        ))
    return out
