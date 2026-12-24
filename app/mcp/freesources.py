"""Keyless SFX and music sources, with the URL shapes I actually probed.

Every regex here was run against the live site and the hit count recorded.
Sites that failed are listed in `REJECTED` with the reason, so nobody
re-adds them on the strength of a plausible-looking URL.

Probed (HTTP status, media URLs found in the returned HTML):

  freesound  HTML search   200   15 `data-mp3=` + 15 cdn preview .mp3
  freesound  apiv2         401   token required - unusable
  zapsplat   search        200   31 wp-content .mp3/.wav
  mixkit     category      200   20 media URLs (already wired elsewhere)
  archive.org advancedsearch 200 real .mp3 names via /metadata/{id}
  soundbible tag page      200   0 media, 0 ?id= links - NOT a media source
  incompetech mp3 dir      403
  pixabay sound-effects    200   0 media (JS-rendered)

Licence note: freesound exposes a Creative Commons slug per sound, so it can
be gated properly. archive.org's `/metadata/{id}` response had NO `licenseurl`
on the item tested, so archive.org results are licence-UNVERIFIED and must be
labelled as such rather than silently passed through `app.mcp.licence`.
"""
from __future__ import annotations

import html
import json
import logging
import re
import threading
import time
import urllib.parse
import urllib.request
from typing import Any

logger = logging.getLogger("mcp.freesources")

_TIMEOUT_S = 12.0
_UA = ("Mozilla/5.0 (Linux; Android 13; Mobile) AppleWebKit/537.36 "
       "Chrome/124.0 Mobile Safari/537.36")

# Verified against live HTML. Kept explicit so a site that changes its markup
# yields zero hits loudly instead of silently returning nothing useful.
_FREESOUND_DATA_MP3 = re.compile(r'data-mp3="([^"]+)"')
_FREESOUND_CDN = re.compile(
    r'(https://cdn\.freesound\.org/previews/[^"\']+\.mp3)')
_FREESOUND_LICENCE = re.compile(
    r'(?:(?:https?:)?//)creativecommons\.org/(?:licenses|publicdomain)/[a-z0-9./\-]+',
    re.I)
_ZAPSPLAT_MEDIA = re.compile(
    r'(https://www\.zapsplat\.com/wp-content/uploads/[^"\']+\.(?:mp3|wav))')

REJECTED = {
    "freesound_apiv2": "HTTP 401 - the v2 API requires an OAuth token",
    "soundbible": "tag pages contain 0 media URLs and 0 ?id= links",
    "incompetech": "HTTP 403 on the mp3 directory; index is JS-rendered",
    "pixabay_sound_effects": "HTTP 200 but 0 media URLs - JS-rendered shell",
}

__all__ = ["freesound", "zapsplat", "archive_org", "smoke_test",
           "REJECTED", "_licence_is_cc"]


#: Substrings that mark a licence URL as permitting reuse.
_CC_MARKERS = ("creativecommons.org/licenses/by",
               "creativecommons.org/publicdomain",
               "creativecommons.org/share-your-work/public-domain")


def _licence_is_cc(url: object) -> bool:
    """True when a licence URL is a Creative Commons reuse-permitting one."""
    if not isinstance(url, str):
        return False
    u = url.lower()
    # "by-nc" and "by-nd" permit reuse only with restrictions; treat the plain
    # attribution and public-domain families as reusable and everything else
    # as not.
    if any(m in u for m in _CC_MARKERS):
        return not any(x in u for x in ("-nc", "-nd"))
    return False


def _get(url: str, timeout: float = _TIMEOUT_S) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read(900_000)
    except Exception as exc:
        logger.debug("fetch failed %s: %s", url, exc)
        return b""


def freesound(query: str, limit: int = 12, timeout_s: float = 7.0) -> list[dict[str, Any]]:
    """Search FreeSound and verify each candidate's actual sound-page licence.

    The search HTML contains preview URLs and titles but not reliable licence
    declarations. We therefore fetch the corresponding public sound page and
    accept only an explicit reusable CC BY / public-domain licence. The API
    requires credentials, so this is the bounded public-HTML route.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    q = urllib.parse.quote(query)
    search_timeout = max(2.0, min(9.0, float(timeout_s)))
    body = _get(f"https://freesound.org/search/?q={q}", timeout=search_timeout)
    if not body:
        return []
    text = body.decode("utf8", "replace")
    player_re = re.compile(
        r'<div\b(?=[^>]*\bclass="[^"]*\bbw-player\b[^"]*")[^>]*>',
        re.I | re.S,
    )

    def attr(attrs: str, name: str) -> str:
        m = re.search(
            rf'\bdata-{re.escape(name)}="([^"]*)"', attrs, re.I | re.S)
        return html.unescape(m.group(1)).strip() if m else ""

    # Collect metadata from the real result cards first. Do not use the query
    # itself as a fallback title; that would make unrelated previews look exact.
    candidates = []
    seen_ids = set()
    for match in player_re.finditer(text):
        tag = match.group(0)
        sound_id = attr(tag, "sound-id")
        username = attr(tag, "username")
        url = attr(tag, "mp3").replace("&amp;", "&")
        title = attr(tag, "title")
        if not (sound_id and username and url.startswith("https://cdn.freesound.org/")):
            continue
        if not title or title.casefold() == str(query or "").strip().casefold():
            continue
        key = (username.casefold(), sound_id)
        if key in seen_ids:
            continue
        seen_ids.add(key)
        try:
            duration = float(attr(tag, "duration")) if attr(tag, "duration") else None
        except ValueError:
            duration = None
        try:
            samplerate = int(float(attr(tag, "samplerate"))) if attr(tag, "samplerate") else None
        except ValueError:
            samplerate = None
        candidates.append({
            "url": url, "source": "freesound", "kind": "sfx", "query": query,
            "sound_id": sound_id, "username": username, "title": title,
            "duration": duration, "sample_rate": samplerate,
            "detail_url": f"https://freesound.org/people/{urllib.parse.quote(username)}/sounds/{urllib.parse.quote(sound_id)}/",
        })
        if len(candidates) >= max(12, min(36, max(1, int(limit)) * 3)):
            break

    if not candidates:
        return []

    def verify_licence(candidate):
        detail_url = candidate["detail_url"]
        raw = _get(detail_url, timeout=min(4.0, search_timeout))
        if not raw:
            return candidate, ""
        detail = raw.decode("utf8", "replace")
        # FreeSound pages display a visible link titled "Go to the full license
        # text". Only the actual source page can authorize a reusable result.
        urls = []
        for match in _FREESOUND_LICENCE.finditer(detail):
            value = html.unescape(match.group(0)).strip()
            if value.startswith("//"):
                value = "https:" + value
            if value not in urls:
                urls.append(value)
        # Be robust to query attributes / URL variations missed by the regex.
        if not urls:
            raw_urls = re.findall(
                r'href=["\']((?:https?:)?//creativecommons\.org/(?:licenses|publicdomain)/[^"\']+)["\']',
                detail, re.I,
            )
            for value in raw_urls:
                value = html.unescape(value).strip()
                if value.startswith("//"):
                    value = "https:" + value
                if value not in urls:
                    urls.append(value)
        licence = next((u for u in urls if _licence_is_cc(u)), "")
        return candidate, licence

    verified = []
    max_workers = min(4, len(candidates))
    pool = ThreadPoolExecutor(max_workers=max_workers)
    futures = [pool.submit(verify_licence, c) for c in candidates]
    try:
        for future in as_completed(futures, timeout=max(3.0, search_timeout + 0.5)):
            try:
                candidate, licence = future.result()
            except Exception as exc:
                logger.debug("FreeSound licence verification failed: %s", type(exc).__name__)
                continue
            if not licence:
                continue
            candidate["licence"] = licence
            candidate["licence_verified"] = True
            candidate["licence_cc"] = True
            verified.append(candidate)
            if len(verified) >= max(1, int(limit)):
                break
    except TimeoutError:
        logger.debug("FreeSound licence-detail verification reached bounded timeout")
    finally:
        for future in futures:
            if not future.done():
                future.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
    verified.sort(key=lambda row: (
        float(row.get("duration") or 0.0) <= 20.0,
        bool(row.get("sample_rate")),
        str(row.get("sound_id") or ""),
    ), reverse=True)
    return verified[:max(1, int(limit))]

_MIXKIT_MUSIC_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_MIXKIT_MUSIC_CACHE_LOCK = threading.RLock()
_MIXKIT_MUSIC_QUERY_LOCK = threading.Lock()
_MIXKIT_MUSIC_CACHE_TTL_S = 900.0


def _mixkit_music_page_paths(query: str) -> list[str]:
    """Choose real Mixkit music taxonomy pages from the planned sound intent."""
    low = " ".join(str(query or "").lower().split())
    pages: list[str] = []

    def add(path: str) -> None:
        if path not in pages:
            pages.append(path)

    if re.search(r"\b(horror|creepy|eerie|nightmarish|scary|haunted)\b", low):
        add("/free-stock-music/tag/horror/")
    if re.search(r"\b(drone|drones)\b", low):
        add("/free-stock-music/tag/drone-music/")
    if re.search(r"\b(eerie|nightmarish)\b", low):
        add("/free-stock-music/tag/eerie/")
    if "instrumental" in low or "no vocals" in low or "no lyrics" in low:
        add("/free-stock-music/tag/instrumental/")
    if re.search(r"\b(ambient|ambience|atmospheric)\b", low):
        add("/free-stock-music/ambient/")
    if re.search(r"\b(mysterious|dark|suspense|thriller|ominous)\b", low):
        add("/free-stock-music/mood/mysterious/")
    if "synth" in low:
        add("/free-stock-music/instrument/synth/")
    if not pages:
        tokens = [x for x in re.findall(r"[a-z0-9]+", low)
                  if len(x) > 2 and x not in {"music", "track", "free", "royalty", "copyright", "instrumental"}]
        if tokens:
            add("/free-stock-music/discover/" + urllib.parse.quote(tokens[0]) + "/")
        else:
            add("/free-stock-music/ambient/")
    # A small parallel category set gives independent catalogue breadth without
    # launching another serial waterfall for every generated query variant.
    return pages[:5]


def _mixkit_iso_duration(value: object) -> float | None:
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"PT(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?", value.strip(), re.I)
    if not match:
        return None
    hours, minutes, seconds = (float(x or 0.0) for x in match.groups())
    duration = hours * 3600.0 + minutes * 60.0 + seconds
    return duration if duration > 0 else None


def _mixkit_music_records(page: str) -> dict[str, dict[str, Any]]:
    """Read structured MusicRecording metadata; never infer a licence from a URL."""
    records: dict[str, dict[str, Any]] = {}

    def walk(node: object) -> None:
        if isinstance(node, dict):
            kind = node.get("@type")
            is_recording = kind == "MusicRecording" or (
                isinstance(kind, list) and "MusicRecording" in kind
            )
            if is_recording:
                url = str(node.get("url") or "").strip()
                name = str(node.get("name") or "").strip()
                license_url = str(node.get("license") or "").strip()
                copyright_notice = str(node.get("copyrightNotice") or "").strip()
                accessible = node.get("isAccessibleForFree") is True
                # Only catalogue items with an explicit Mixkit free-music licence
                # declaration are admitted by this parser.
                if (url.startswith("https://assets.mixkit.co/music/")
                        and url.lower().endswith(".mp3")
                        and name and accessible
                        and "mixkit stock music free license" in copyright_notice.lower()
                        and license_url.startswith("https://mixkit.co/license/")):
                    records[url] = {
                        "url": url,
                        "title": name,
                        "genre": str(node.get("genre") or ""),
                        "artist": str(node.get("byArtist") or ""),
                        "duration": _mixkit_iso_duration(node.get("duration")),
                        "license": copyright_notice,
                        "license_url": license_url,
                        "music_recording_verified": True,
                    }
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    scripts = re.findall(
        r"<script\b(?=[^>]*\btype=[\"']application/ld\+json[\"'])[^>]*>(.*?)</script\s*>",
        page, re.I | re.S,
    )
    for raw in scripts:
        try:
            walk(json.loads(html.unescape(raw.strip())))
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return records


def _mixkit_clock_duration(value: str) -> float | None:
    parts = re.findall(r"\d+", html.unescape(value or ""))
    if len(parts) == 2:
        return int(parts[0]) * 60.0 + int(parts[1])
    if len(parts) == 3:
        return int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + int(parts[2])
    return None


def _parse_mixkit_music_page(body: bytes, path: str) -> list[dict[str, Any]]:
    """Extract titled, timed, explicitly licensed Mixkit MP3s from one category page."""
    if not body:
        return []
    page = body.decode("utf-8", "replace")
    records = _mixkit_music_records(page)
    if not records:
        return []

    category_tags: list[str] = []
    category = re.search(r"/free-stock-music/(tag|mood|instrument)/([^/]+)/", path)
    if category:
        category_tags.append(category.group(2).replace("-", " ").strip().title())
    elif path.rstrip("/").endswith("/ambient"):
        category_tags.append("Ambient")

    card_starts = list(re.finditer(
        r"<div\b[^>]*\bclass=[\"'][^\"']*\bitem-grid__item\b[^\"']*[\"'][^>]*>",
        page, re.I | re.S,
    ))
    players = list(re.finditer(
        r"<div\b(?=[^>]*\bdata-audio-player-item-id-value=[\"'](\d+)[\"'])[^>]*>",
        page, re.I | re.S,
    ))
    out: list[dict[str, Any]] = []
    for player in players:
        start = next((m.start() for m in reversed(card_starts) if m.start() < player.start()), -1)
        if start < 0:
            continue
        end = next((m.start() for m in card_starts if m.start() > player.start()), len(page))
        card = page[start:end]
        attrs = player.group(0)
        item_id = re.search(r"\bdata-audio-player-item-id-value=[\"'](\d+)[\"']", attrs, re.I)
        audio_url = re.search(r"\bdata-audio-player-preview-url-value=[\"']([^\"']+)[\"']", attrs, re.I)
        if not item_id or not audio_url:
            continue
        url = html.unescape(audio_url.group(1)).strip()
        record = records.get(url)
        if not record or item_id.group(1) not in url.split("/")[-2:]:
            continue
        title_match = re.search(
            r"<h2\b[^>]*\bclass=[\"'][^\"']*item-grid-card__title[^\"']*[\"'][^>]*>(.*?)</h2>",
            card, re.I | re.S,
        )
        if not title_match:
            continue
        title = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", title_match.group(1))).split())
        artist_match = re.search(
            r"<p\b[^>]*\bclass=[\"'][^\"']*item-grid-music-preview__author[^\"']*[\"'][^>]*>(.*?)</p>",
            card, re.I | re.S,
        )
        artist = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", artist_match.group(1))).split()) if artist_match else record.get("artist", "")
        duration_match = re.search(
            r"data-test-id=[\"']duration[\"'][^>]*>(.*?)</div>", card, re.I | re.S,
        )
        duration = record.get("duration") or (_mixkit_clock_duration(duration_match.group(1)) if duration_match else None)
        if not duration or duration <= 0:
            continue
        tags = list(category_tags)
        for href, raw_label in re.findall(
            r"<a\b[^>]*\bclass=[\"'][^\"']*\bmeta-links__link\b[^\"']*[\"'][^>]*\bhref=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>",
            card, re.I | re.S,
        ):
            label = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", raw_label)).split())
            if label and label.lower() not in {x.lower() for x in tags}:
                tags.append(label)
        genre = str(record.get("genre") or "").strip()
        if genre and genre.lower() not in {x.lower() for x in tags}:
            tags.append(genre)
        description = " ".join(x for x in (
            f"Mixkit free stock music recording. Genre: {genre}." if genre else "Mixkit free stock music recording.",
            f"Artist: {artist}." if artist else "",
            "Catalogue tags: " + ", ".join(tags) + "." if tags else "",
        ) if x)
        out.append({
            "id": f"mixkit-music-{item_id.group(1)}",
            "candidate_id": f"mixkit-music-{item_id.group(1)}",
            "source": "mixkit", "kind": "music", "category": "music",
            "title": title, "description": description, "artist": artist,
            "tags": tags, "duration": float(duration),
            "url": url, "direct_url": url, "page_url": url,
            "license": record["license"], "license_url": record["license_url"],
            "licence_verified": True, "license_verified": True,
            "music_recording_verified": bool(record.get("music_recording_verified")),
            "vocal_screen_required": not any(str(x).casefold() == "instrumental" for x in tags),
            "is_accessible_for_free": True,
            "catalog_page": "https://mixkit.co" + path,
            "encoding_format": "audio/mpeg",
        })
    return out


def _mixkit_music_query_serial(query: str, limit: int = 12, timeout_s: float = 5.5) -> list[dict[str, Any]]:
    """Search Mixkit's public music taxonomy pages without a yt-dlp metadata probe.

    Each result is parsed from the page's MusicRecording JSON-LD and its card:
    direct MP3, duration, title, artist, source tags, and Mixkit's explicit free
    music licence must all be present. The page cache avoids fetching the same
    taxonomy repeatedly when a project fans out several related cue variants.
    """
    paths = _mixkit_music_page_paths(query)
    if not paths:
        return []
    try:
        timeout = max(2.0, min(6.0, float(timeout_s)))
    except (TypeError, ValueError, OverflowError):
        timeout = 5.5
    now = time.monotonic()
    found: dict[str, dict[str, Any]] = {}
    missing: list[str] = []

    def merge_row(row: dict[str, Any]) -> None:
        key = str(row.get("id") or row.get("url") or "")
        if not key:
            return
        if key not in found:
            found[key] = dict(row)
            return
        current = found[key]
        tags = list(current.get("tags") or [])
        known = {str(x).casefold() for x in tags}
        for tag in row.get("tags") or []:
            if str(tag).casefold() not in known:
                tags.append(tag)
                known.add(str(tag).casefold())
        current["tags"] = tags
        current["description"] = " ".join((
            str(current.get("description") or ""),
            "Additional verified Mixkit category tags: " + ", ".join(tags) + ".",
        )).strip()
        current["catalog_pages"] = list(dict.fromkeys(
            list(current.get("catalog_pages") or [current.get("catalog_page")])
            + [row.get("catalog_page")]
        ))
        if any(str(x).casefold() == "instrumental" for x in tags):
            current["vocal_screen_required"] = False

    with _MIXKIT_MUSIC_CACHE_LOCK:
        for path in paths:
            cached = _MIXKIT_MUSIC_CACHE.get(path)
            if cached and now - cached[0] <= _MIXKIT_MUSIC_CACHE_TTL_S:
                for row in cached[1]:
                    merge_row(row)
            else:
                missing.append(path)

    if missing:
        from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FuturesTimeout
        pool = ThreadPoolExecutor(max_workers=min(5, len(missing)), thread_name_prefix="mixkit-music-html")
        futures = {pool.submit(_get, "https://mixkit.co" + path, timeout): path for path in missing}
        try:
            try:
                for future in as_completed(futures, timeout=timeout + 0.5):
                    path = futures[future]
                    try:
                        body = future.result()
                    except Exception as exc:
                        logger.debug("Mixkit music page %s failed: %s", path, type(exc).__name__)
                        body = b""
                    rows = _parse_mixkit_music_page(body, path)
                    # Cache only positive catalogue results. Empty responses,
                    # parser drift and transport timeouts are query outcomes, not
                    # a provider restriction or a reason to suppress a later retry.
                    if rows:
                        with _MIXKIT_MUSIC_CACHE_LOCK:
                            _MIXKIT_MUSIC_CACHE[path] = (time.monotonic(), [dict(x) for x in rows])
                    else:
                        with _MIXKIT_MUSIC_CACHE_LOCK:
                            _MIXKIT_MUSIC_CACHE.pop(path, None)
                    for row in rows:
                        merge_row(row)
            except FuturesTimeout:
                logger.debug("Mixkit music taxonomy search reached its %.1fs page budget", timeout + 0.5)
        finally:
            for future in futures:
                if not future.done():
                    future.cancel()
            pool.shutdown(wait=False, cancel_futures=True)

    # Rows may also overlap across already-cached pages. Merge tags so a track
    # found under both Horror and Instrumental keeps both pieces of source proof.
    cap = max(1, min(36, max(int(limit), int(limit) * 3)))
    rows = sorted(found.values(), key=lambda row: (
        -len(row.get("tags") or []), str(row.get("title") or "").casefold(),
        str(row.get("id") or ""),
    ))
    return rows[:cap]


def mixkit_music(query: str, limit: int = 12, timeout_s: float = 5.5) -> list[dict[str, Any]]:
    """Coalesce concurrent cue lookups so each shared category page is fetched once.

    Music search fans out across many slot variants. Serializing only this small
    public-catalog operation lets the first query fill the positive page cache;
    concurrent variants then share those results instead of stampeding Mixkit
    with duplicate requests. This is not a source cooldown: failed/empty pages
    are not cached and the next query immediately gets a fresh attempt.
    """
    with _MIXKIT_MUSIC_QUERY_LOCK:
        return _mixkit_music_query_serial(query, limit=limit, timeout_s=timeout_s)


def zapsplat(query: str, limit: int = 12) -> list[dict[str, Any]]:
    """zapsplat.com search. Keyless, direct wp-content media URLs."""
    q = urllib.parse.quote(query)
    body = _get(f"https://www.zapsplat.com/?s={q}&post_type=music")
    if not body:
        return []
    text = body.decode("utf8", "replace")
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for match in _ZAPSPLAT_MEDIA.finditer(text):
        u = match.group(1)
        if u in seen:
            continue
        seen.add(u)
        before = text[max(0, match.start() - 2200):match.start()]
        headings = re.findall(r"<h[1-6][^>]*>(.*?)</h[1-6]>", before, re.I | re.S)
        title = ""
        for raw_heading in reversed(headings):
            candidate = html.unescape(re.sub(r"<[^>]+>", " ", raw_heading))
            candidate = " ".join(candidate.split()).strip(" :-|")
            if candidate and len(candidate) >= 3 and not any(
                    marker in candidate.lower()
                    for marker in ("search results", "zapsplat", "related sounds", "load more")):
                title = candidate
                break
        if not title:
            stem = urllib.parse.unquote(urllib.parse.urlparse(u).path.rsplit("/", 1)[-1])
            stem = re.sub(r"(?i)\.(mp3|wav)$", "", stem)
            stem = re.sub(r"(?i)[_-](?:[a-f0-9]{10,}|\d{7,})$", "", stem)
            title = " ".join(re.sub(r"[-_+]+", " ", stem).split()).strip()
        out.append({"url": u, "source": "zapsplat", "kind": "sfx",
                    "query": query, "title": title, "duration": None,
                    "licence_cc": False,
                    "license_note": "Zapsplat terms and attribution must be checked before publication"})
        if len(out) >= limit:
            break
    return out


def archive_org(query: str, limit: int = 8,
                collection: str | None = None) -> list[dict[str, Any]]:
    """archive.org advancedsearch -> /metadata/{id} -> media filenames.

    Two HTTP calls per usable result, which is why the limit is lower than the
    HTML scrapers. `collection` narrows to e.g. "netlabels" or "audio" for
    music.

    LICENCE: this is per-item, and I measured both cases. One item returned
    `licenseurl = https://creativecommons.org/publicdomain/zero/1.0/`; an
    earlier item returned no `licenseurl` at all. So `licence` carries the URL
    when the item declares one and None when it does not, and
    `licence_verified` is True only in the first case. Callers must not run
    the unverified ones through `licence.filter_by_licence(require_known=True)`
    - that drops them - nor silently treat them as clean.
    """
    q = urllib.parse.quote(query)
    scope = f"+collection:({collection})" if collection else ""
    search = (f"https://archive.org/advancedsearch.php?q={q}{scope}"
              f"&fl%5B%5D=identifier&fl%5B%5D=title&rows={max(limit * 3, 6)}"
              f"&output=json")
    body = _get(search)
    if not body:
        return []
    try:
        docs = json.loads(body)["response"]["docs"]
    except (KeyError, ValueError, json.JSONDecodeError) as exc:
        logger.debug("archive.org search parse failed: %s", exc)
        return []
    out: list[dict[str, Any]] = []
    for doc in docs:
        ident = str(doc.get("identifier") or "")
        if not ident:
            continue
        meta = _get(f"https://archive.org/metadata/{urllib.parse.quote(ident)}")
        if not meta:
            continue
        try:
            m = json.loads(meta)
        except (ValueError, json.JSONDecodeError):
            continue
        _lic_url = (m.get("metadata") or {}).get("licenseurl")
        files = m.get("files") or []
        media = [f.get("name") for f in files
                 if isinstance(f, dict)
                 and str(f.get("name", "")).lower().endswith(
                     (".mp3", ".wav", ".ogg", ".flac"))]
        if not media:
            continue
        out.append({
            "url": f"https://archive.org/download/"
                   f"{urllib.parse.quote(ident)}/{urllib.parse.quote(media[0])}",
            "source": "archive_org",
            "kind": "music" if collection in ("netlabels", "audio") else "sfx",
            "query": query,
            "title": doc.get("title") or ident,
            "licence": _lic_url,
            "licence_verified": bool(_lic_url),
            "licence_cc": _licence_is_cc(_lic_url),
        })
        if len(out) >= limit:
            break
    return out


def smoke_test() -> dict[str, Any]:
    """Cheap liveness check for every source this module claims works.

    A site that starts serving a JS shell returns HTTP 200 with no media URLs,
    which would otherwise look like "no results for this query" forever. Run
    this in tests so that failure is loud.
    """
    report: dict[str, Any] = {}
    for name, fn, query in (("freesound", freesound, "whoosh"),
                            ("zapsplat", zapsplat, "whoosh"),
                            ("archive_org", archive_org, "whoosh sound")):
        try:
            hits = fn(query, limit=3)
            report[name] = {"ok": bool(hits), "n": len(hits)}
        except Exception as exc:                    # pragma: no cover
            report[name] = {"ok": False, "n": 0, "error": str(exc)[:120]}
    return report
