from __future__ import annotations
import hashlib
import json
import logging
import math
import os
import re
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from . import config, god_healer

logger = logging.getLogger("ytv2.media")

class MediaError(RuntimeError):
    pass

# SFX cues are typically 1-3 seconds; do not transcode multi-minute/hour
# tutorials, podcasts, or ambience recordings to full-length WAV files.
MAX_SFX_SOURCE_DURATION_S = 180.0
# A downloaded shot may be short by at most about two 24-fps frames because
# of section-cut/container timestamp rounding. Longer under-runs must be
# rejected before they reach the renderer.
VIDEO_SLOT_DURATION_TOLERANCE_S = 0.085


def video_resolution_eligible(width: Any, height: Any) -> bool:
    """Compatibility shim: stock-footage resolution is no longer screened."""
    return True

_META_CACHE: dict[str, dict[str, Any]] = {}
_META_CACHE_RETRY_AT: dict[str, float] = {}
_META_TRANSIENT_FAILURES: set[str] = set()


def _cache_candidate_inspection(key: str, info: dict[str, Any]) -> dict[str, Any]:
    # Cache the result; never recurse into this helper.
    _META_CACHE[key] = dict(info)
    reason = str(info.get("reason") or "")
    if reason in _META_TRANSIENT_FAILURES:
        # A CDN timeout is not evidence that the source is low quality.
        # Retry the same candidate after a short cooldown instead of poisoning
        # every later scene that might reuse the exact URL.
        _META_CACHE_RETRY_AT[key] = time.monotonic() + 25.0
    else:
        _META_CACHE_RETRY_AT.pop(key, None)
    return info


def video_duration_covers_target(actual_duration: float, target_duration: float,
                                 tolerance: float = VIDEO_SLOT_DURATION_TOLERANCE_S) -> bool:
    """Return whether a real downloaded video covers its assigned timeline slot.

    Unknown/invalid durations are not coverage. A small bounded tolerance is
    reserved for sub-frame section trimming; substantial missing footage may
    never be silently hidden by a long frozen final frame.
    """
    try:
        actual = float(actual_duration)
        target = float(target_duration)
        allowed = max(0.0, float(tolerance))
    except (TypeError, ValueError):
        return False
    # FFprobe may report a section-trimmed duration a fraction of a
    # millisecond below the exact frame-boundary allowance. Keep the existing
    # two-frame tolerance, with only a 1 ms floating-point boundary cushion.
    return (math.isfinite(actual) and math.isfinite(target) and
            math.isfinite(allowed) and actual > 0.0 and target > 0.0 and
            actual + allowed + 0.001 >= target)

def _run(cmd: list[str], timeout: int = 120) -> subprocess.CompletedProcess:
    """Run media tooling with a deadline that also reaps spawned children.

    yt-dlp may launch FFmpeg for section downloads/merges. subprocess.run's
    timeout kills only the immediate process, which can leave FFmpeg orphaned
    and holding network sockets/files on Android. Start an isolated process
    group and terminate the whole group on timeout so repeated bad URLs cannot
    accumulate background workers.
    """
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=(os.name == "posix"),
    )
    try:
        stdout, stderr = proc.communicate(timeout=max(0.1, float(timeout)))
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.terminate()
                except OSError:
                    pass
        else:
            try:
                proc.terminate()
            except OSError:
                pass
        try:
            proc.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    try:
                        proc.kill()
                    except OSError:
                        pass
            else:
                try:
                    proc.kill()
                except OSError:
                    pass
            proc.communicate()
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)

def _run_with_progress(cmd: list[str], timeout: int = 120,
                       progress_callback=None) -> subprocess.CompletedProcess:
    """Run a media command while streaming FFmpeg-style key=value progress records.

    Unlike ``_run``, both pipes are drained concurrently so a long encode cannot
    block on a full stderr/stdout pipe. The callback receives a complete progress
    dictionary for each ``progress=continue/end`` record. Callback failures are
    isolated from the media process; timeout handling still reaps the process group.
    """
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        bufsize=1, start_new_session=(os.name == "posix"),
    )
    stdout_parts: list[str] = []
    stderr_parts: list[str] = []
    progress_values: dict[str, str] = {}

    def drain_stdout() -> None:
        try:
            if proc.stdout is None:
                return
            for line in proc.stdout:
                stdout_parts.append(line)
                if progress_callback is None:
                    continue
                record = line.strip()
                if "=" not in record:
                    continue
                key, value = record.split("=", 1)
                progress_values[key.strip()] = value.strip()
                if key.strip() == "progress":
                    snapshot = dict(progress_values)
                    progress_values.clear()
                    try:
                        progress_callback(snapshot)
                    except Exception:
                        # A monitoring callback must never crash a render.
                        logger.debug("media progress callback failed", exc_info=True)
        except (OSError, ValueError):
            logger.debug("stdout progress reader ended", exc_info=True)

    def drain_stderr() -> None:
        try:
            if proc.stderr is None:
                return
            for line in proc.stderr:
                stderr_parts.append(line)
        except (OSError, ValueError):
            logger.debug("stderr reader ended", exc_info=True)

    import threading
    stdout_thread = threading.Thread(target=drain_stdout, name="ytv2-ffmpeg-progress", daemon=True)
    stderr_thread = threading.Thread(target=drain_stderr, name="ytv2-ffmpeg-stderr", daemon=True)
    stdout_thread.start()
    stderr_thread.start()

    timed_out = False
    try:
        proc.wait(timeout=max(0.1, float(timeout)))
    except subprocess.TimeoutExpired:
        timed_out = True
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.terminate()
                except OSError:
                    pass
        else:
            try:
                proc.terminate()
            except OSError:
                pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    try:
                        proc.kill()
                    except OSError:
                        pass
            else:
                try:
                    proc.kill()
                except OSError:
                    pass
            proc.wait()
    # Drain both pipes completely before closing either one; closing a pipe
    # while its reader is consuming buffered output can truncate progress/logs.
    stdout_thread.join()
    stderr_thread.join()
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass
    if timed_out:
        raise subprocess.TimeoutExpired(cmd, timeout,
                                        output="".join(stdout_parts),
                                        stderr="".join(stderr_parts))
    return subprocess.CompletedProcess(cmd, proc.returncode,
                                       "".join(stdout_parts), "".join(stderr_parts))


def _title_watermark_risk(text: str) -> bool:
    """Compatibility shim: watermark/title metadata is not an acquisition gate."""
    return False

def _sfx_candidate_is_mislabeled_music(candidate: dict | None) -> bool:
    """Detect explicit musical-content metadata, never injected search keywords."""
    c = candidate or {}
    nested = c.get("pick") if isinstance(c.get("pick"), dict) else {}
    # `keywords` can be augmented with query words by retrieval. Only the
    # provider's title/description/tags and stable URL are content evidence.
    fields = ("title", "description", "tags", "url", "page_url", "direct_url")
    text = " ".join(
        str(source.get(key) or "")
        for source in (c, nested)
        for key in fields
    ).lower()
    if not text:
        return False
    # Remove explicitly negative labels before checking positive markers,
    # because "no background music" necessarily contains "background music".
    text_for_music_check = re.sub(
        r"\b(no background music|without background music|no music|without music|music[- ]free)\b",
        " ", text,
    )
    markers = (
        "soundtrack", "instrumental", "reading music", "background music",
        "horror music", "ambient music", "music track", "music video",
        "full album", "original score", "lyrics", "vocals", "singing",
        "karaoke", "lofi music", "lo-fi music", "official song",
    )
    if any(marker in text_for_music_check for marker in markers):
        return True
    # A plain word "song" or "album" in provider metadata is strong evidence
    # of a musical item, but "no music" is a common positive SFX label.
    if re.search(r"\b(song|album)\b", text_for_music_check):
        return True
    return False


def sfx_source_is_eligible(candidate: dict | None) -> bool:
    """Reject long-form/tutorial pages before selecting a short SFX cue."""
    c = candidate if isinstance(candidate, dict) else {}
    nested = c.get("pick") if isinstance(c.get("pick"), dict) else {}
    if _sfx_candidate_is_mislabeled_music(c):
        return False
    title = " ".join(str(x.get("title") or "") for x in (c, nested)).lower()
    metadata = " ".join(
        str(source.get(key) or "")
        for source in (c, nested)
        for key in ("title", "description", "tags", "categories")
    ).lower()
    non_isolated = re.compile(
        r"\b(asmr|full video|full recording|full episode|full movie|one minute|1 minute|"
        r"60 seconds|sound effects compilation|sfx compilation|compilation|extended version|"
        r"behind the scenes|tutorial|how to use|how to make)\b", re.I
    )
    if non_isolated.search(metadata):
        return False
    non_effect_titles = (
        "how to ", "tutorial", "step-by-step", "wiring diagram", "repair guide",
        "how to use", "diy led", "project tutorial", "product review",
        "safe driving", "driving safely", "blood cell counter",
        "best solar motion lights", "solar motion light | best",
        "sound effects like @", "test bench", "braking test",
        # Visual footage can mention the action without containing usable SFX audio.
        "b-roll", "b roll", "stock footage", "stock video", "free 4k",
        "4k emotional", "1080p", "2160p", "uhd footage", "video footage",
        "cinematic b roll", "cinematic footage", "visualizer", "screen recording",
        # Software/help videos often contain the physical cue's keywords
        # (notably "pen pressure") but are speech/tutorial recordings, not SFX.
        "not working on", "new fix", "error fix", "troubleshooting",
        "pressure sensitivity", "tablet driver", "krita", "photoshop",
        "procreate", "illustrator", "blender", "after effects",
        "premiere pro", "davinci resolve", "driver settings", "configuration fix",
        "car care products", "new car scent", "air freshener", "fragrance",
        "perfume", "scent diffuser", "jeremy clarkson", "the grand tour",
        "top gear", "tv show", "movie clip", "film scene", "episode",
        "interview", "reaction video", "reacts to", "podcast", "explained",
        "mr incredible", "becoming uncanny", "meme compilation", "meme edit",
        # Hardware listings, ads, and troubleshooting uploads are not isolated SFX.
        "microphone for cctv", "mic for cctv", "cctv microphone", "dome shape mic",
        "low noise high qualilty mic", "camera microphone accessory", "security camera mic",
        "samsung mobile charging", "charging issue solved", "mobile charging issue",
        "warning: unplug charger", "issue solved", "problem solved", "troubleshooting solution",
        "charging problem", "charging issue fix", "charger immediately issue solved",
        # A YouTube horror short/film may mention the requested knock in its
        # synopsis but includes dialogue, music, and a whole scene rather than
        # an isolated sound-effect recording. Never accept such videos as SFX.
        "short film", "horror short", "full movie", "movie trailer", "film trailer",
        "full episode", "cinematic scene", "storytime", "official short film",
        "telephones ad", "advertisement", "commercial", "product demonstration",
        "stop usb", "usb c cable falling", "charging port", "phone or tablet",
        "cable falling out", "cables falling out", "charging port of a phone",
    )
    if any(term in title for term in non_effect_titles):
        return False
    duration = 0.0
    for source in (c, nested):
        try:
            duration = float(source.get("duration") or
                             (source.get("source_quality") or {}).get("duration") or 0.0)
        except (TypeError, ValueError, AttributeError):
            duration = 0.0
        if math.isfinite(duration) and duration > 0:
            break
    return not (duration > MAX_SFX_SOURCE_DURATION_S)


def inspect_candidate(c: dict, style: str | None = None) -> dict[str, Any]:
    """Return provider metadata without technical/video-quality screening.

    Stock-footage scene matching is performed by the configured NVIDIA vision
    model on five frames after download. This stage only carries metadata into
    selection; it never rejects a clip for resolution, bitrate, blur, darkness,
    overlays, watermarks, or inability to sample a remote preview.
    """
    row = c if isinstance(c, dict) else {}
    try:
        width = int(row.get("width") or 0)
        height = int(row.get("height") or 0)
        duration = float(row.get("duration") or 0.0)
        vbr = float(row.get("bitrate_kbps") or row.get("vbr") or 0.0)
    except (TypeError, ValueError, OverflowError):
        width, height, duration, vbr = 0, 0, 0.0, 0.0
    info = {
        "ok": True,
        "reason": "technical_screening_disabled",
        "watermark_risk": False,
        "width": width,
        "height": height,
        "duration": duration,
        "vbr": vbr,
        "technical_screening": "disabled_by_user",
    }
    key = f"{str(style or '').lower()}|{row.get('id') or row.get('url') or ''}"
    if key.strip('|'):
        _cache_candidate_inspection(key, info)
    return info


def _horror_candidate_score(c: dict, directive: dict | None) -> float:
    d = directive or {}
    text = " ".join(str(c.get(k) or "") for k in ("title", "source", "description", "keywords", "tags")).lower()
    positive = {"eerie","creepy","haunted","shadow","silhouette","hallway","corridor","door","mirror",
                "night","dark","abandoned","empty","fog","rain","basement","staircase","ghost","mysterious"}
    negative = {"vlog","tutorial","review","travel","vacation","wedding","comedy","kids","cartoon","happy","sunny","party"}
    score = 2.0 * sum(1 for x in positive if x in text) - 3.0 * sum(1 for x in negative if x in text)
    motif = str(d.get("motif") or "").lower()
    kind = str(d.get("kind") or "").lower()
    visibility = str(d.get("threat_visibility") or "").lower()
    if motif and motif in text: score += 5.0
    if kind in text: score += 2.0
    if visibility == "hidden" and any(x in text for x in ("empty","shadow","silhouette","hallway","doorway")): score += 4.0
    if visibility == "partial" and any(x in text for x in ("silhouette","shadow","figure","reflection")): score += 4.0
    return score


def _title_key(title: object) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(title or "").lower()).strip()


def video_candidate_title_is_audio_only(candidate: dict | None) -> bool:
    """Reject retrieval results whose title clearly describes an audio cue, not footage."""
    row = candidate if isinstance(candidate, dict) else {}
    title = str(row.get("title") or "").lower()
    phrases = (
        "sound effect", "sound effects", "sound fx", "sfx", "audio only",
        "sound only", "audio visualizer", "audio spectrum", "visualizer",
        "background music", "horror music", "no copyright music", "royalty free music",
        "ambient music", "music track", "soundtrack only", "static noise effect",
    )
    return any(phrase in title for phrase in phrases)


_VISUAL_QUERY_NOISE = {
    "stock", "footage", "video", "horror", "cinematic", "scene", "clip",
    "waiting", "tense", "threat", "unseen", "partly", "obscured", "urgent",
    "unstable", "apparently", "safe", "ordinary", "lived", "visible", "quiet",
    "unsettling", "subtle", "slightly", "establish", "change", "framing",
    "without", "revealing", "much", "none", "the", "and", "with", "from",
    "into", "that", "this", "for", "near", "there", "then", "empty", "dark",
    "shadow", "night", "background", "atmosphere", "mysterious",
}
_VISUAL_QUERY_SYNONYMS = (
    {"notebook", "journal", "diary", "logbook", "ledger"},
    {"book", "notebook", "journal", "diary", "logbook", "page", "pages"},
    {"handwriting", "writing", "written", "write", "penmanship", "scribble", "pen"},
    {"paper", "page", "pages", "document", "letter", "note"},
    {"door", "doorway", "entrance", "entry"},
    {"hallway", "corridor", "passage"},
    {"camera", "surveillance", "cctv", "monitor", "screen", "display",
     "playback", "recording", "video", "feed", "timecode", "timestamp",
     "glitch", "jump", "skip"},
    {"phone", "telephone", "mobile", "cellphone", "smartphone"},
    {"car", "vehicle", "automobile", "driving"},
    {"key", "keys", "lock", "deadbolt", "unlock"},
    {"cup", "mug", "coffee", "thermos", "flask"},
    {"chair", "seat"},
    {"silhouette", "figure", "person"},
    {"guard", "security", "uniform", "badge", "patrol"},
    {"clock", "watch", "time"},
)



# Each family describes one visually meaningful subject. Families are
# deliberately narrower than general-language similarity: a microphone is
# not a radio, packaging is not a candy wrapper, and a house exterior is not
# proof of a driveway. Recovery queries may broaden catalog wording, but the
# selected source must still evidence the original scene's anchor families.
_VISUAL_ANCHOR_GROUPS = (
    {"notebook", "journal", "diary", "logbook", "ledger"},
    {"handwriting", "handwritten", "writing", "written", "write", "penmanship", "scribble", "pen", "pencil"},
    {"paper", "page", "pages", "document", "letter", "note", "receipt", "envelope", "form", "newspaper", "newspapers", "clipping", "clippings", "headline", "article"},
    {"rules", "rule", "notice", "bulletin", "sign", "signage", "poster", "instruction"},
    {"door", "doors", "doorway", "entrance", "entry", "threshold", "doorstep", "doorbell", "hinge", "handle"},
    {"train", "subway", "metro", "railway", "railcar", "carriage", "tram"},
    {"hand", "hands", "palm", "finger", "fingers", "wrist"},
    {"seat", "seats", "cushion", "bench"},
    {"hallway", "corridor", "passage", "hall"},
    {"closet", "wardrobe", "cupboard", "cabinet", "locker"},
    {"room", "interior", "indoors", "bedroom", "kitchen", "basement", "attic", "apartment"},
    {"porch", "veranda", "stoop", "steps", "frontstep"},
    {"tree", "trees", "trunk", "bark", "branch", "branches", "woodland", "forest", "woods", "oak"},
    {"road", "street", "lane", "driveway", "path", "trail", "highway", "roadway", "motorway", "cul", "sac", "culdesac"},
    {"house", "home", "building", "cabin", "cottage", "duplex", "residence", "apartment"},
    {"car", "vehicle", "automobile", "truck", "lorry", "van", "bus", "motorcycle"},
    {"headlight", "headlights", "lamp", "light", "lights", "bulb", "lightbulb", "streetlight", "streetlamp"},
    {"radio", "walkie", "transceiver", "two-way", "dispatch", "intercom"},
    {"static", "interference", "hiss", "white-noise", "noise"},
    {"surveillance", "cctv", "monitor", "screen", "display", "playback", "recording", "timecode", "timestamp", "camera", "security"},
    {"clock", "watch", "timepiece", "alarmclock", "digitalclock"},
    {"phone", "telephone", "mobile", "cellphone", "smartphone", "handset", "receiver"},
    {"key", "keys", "lock", "deadbolt", "latch", "padlock", "unlock"},
    {"trash", "garbage", "bin", "rubbish", "wastebasket", "dustbin"},
    {"wrapper", "wrappers", "foil", "packet", "packaging", "package", "box"},
    {"candy", "sweet", "sweets", "chocolate", "confectionery", "candybar"},
    {"dish", "plate", "bowl", "tray", "saucer"},
    {"wall", "walls", "brick", "bricks", "drywall", "masonry", "plaster"},
    {"child", "children", "kid", "kids", "toddler", "baby", "boy", "girl", "son", "daughter"},
    {"man", "woman", "person", "people", "passenger", "passengers", "commuter", "commuters", "rider", "riders", "figure", "silhouette", "male", "female"},
    {"mask", "costume", "disguise", "masquerade", "facepaint"},
    {"hand", "hands", "finger", "fingers", "ear", "ears", "gesture"},
    {"rain", "rainfall", "storm", "drizzle", "downpour", "wet"},
    {"window", "windows", "glass", "pane", "curtain", "blinds"},
    {"refrigerator", "fridge", "freezer", "oven", "stove", "appliance"},
    {"thermos", "flask", "mug", "cup", "bottle", "vacuum"},
)
_VISUAL_MODIFIERS = {
    "close", "up", "shot", "scene", "stock", "footage", "video", "clip", "cinematic",
    "horror", "dark", "night", "day", "dim", "light", "lighting", "old", "new",
    "silver", "gold", "golden", "black", "white", "red", "blue", "green", "yellow",
    "bright", "soft", "subtle", "quiet", "eerie", "creepy", "mysterious", "empty",
    "full", "spiral", "far", "end", "near", "slowly", "suddenly", "slightly",
    "first", "second", "planned", "tense", "threat", "unseen", "partly", "obscured",
    "urgent", "unstable", "apparently", "safe", "ordinary", "lived", "visible",
    "unsettling", "establish", "change", "framing", "without", "revealing", "much",
    "none", "the", "and", "with", "from", "into", "that", "this", "for", "there",
    "then", "background", "atmosphere", "waiting", "other", "side", "under", "over",
    "beside", "around", "showing", "looking", "view", "through", "during",
}


def video_source_is_eligible(candidate: dict | None) -> bool:
    """Permit trusted stock sources and unknown independent providers.

    Explicit platform-search pages (YouTube/SoundCloud/social video) are not
    stock footage unless the result carries a verifiable Creative Commons or
    public-domain license. Unknown scraper labels remain eligible so new
    independent stock catalogs are not silently excluded.
    """
    row = candidate if isinstance(candidate, dict) else {}
    source = str(row.get("source") or row.get("scraper_id") or "").strip().lower()
    source = source.removeprefix("universal_")
    trusted_sources = {
        "pexels", "pexels.com", "pixabay", "pixabay.com", "mixkit", "mixkit.co",
        "coverr", "coverr.co", "vidsplay", "vidsplay.com", "nasa", "nasa.gov",
        "wikimedia", "wikimedia.org", "archive", "archive.org",
    }
    if source in trusted_sources:
        return True
    url = str(row.get("direct_url") or row.get("url") or row.get("page_url") or "").lower()
    try:
        from urllib.parse import urlparse
        host = (urlparse(url).hostname or "").lower()
    except Exception:
        host = ""
    trusted_hosts = (
        "videos.pexels.com", "images.pexels.com", "pixabay.com",
        "mixkit.co", "coverr.co", "vidsplay.com", "nasa.gov",
        "wikimedia.org", "archive.org",
    )
    if host and any(host == item or host.endswith("." + item) for item in trusted_hosts):
        return True
    license_text = " ".join(
        str(row.get(k) or "")
        for k in ("license", "licence", "license_url", "licence_url")
    ).lower()
    licensed = bool(
        "creativecommons.org/licenses/" in license_text
        or re.search(r"cc0|cc-by(?:-sa)?|creative commons attribution|public[s-]domain", license_text)
    )
    if licensed:
        return True
    blocked_sources = {
        "youtube", "youtube.com", "ytsearch", "yt-dlp", "ytdlp",
        "soundcloud", "soundcloud.com", "scsearch",
        "tiktok", "instagram", "facebook", "vimeo",
    }
    if source in blocked_sources or source.startswith(("ytsearch", "scsearch", "ytdlp:")):
        return False
    blocked_hosts = (
        "youtube.com", "youtu.be", "soundcloud.com", "tiktok.com",
        "instagram.com", "facebook.com", "vimeo.com",
    )
    if host and any(host == item or host.endswith("." + item) for item in blocked_hosts):
        return False
    # New stock scrapers are allowed into retrieval; their normal format,
    # resolution, quality, and original-query gates still run before selection.
    return bool(source or host)


def video_native_endcard_type(query: str) -> str:
    """Identify planned branded cards that should be rendered natively, not scraped."""
    q = " ".join(re.findall(r"[a-z0-9]+", str(query or "").casefold()))
    words = set(q.split())
    if "subscribe" in words or "logo" in words or {"channel", "end", "card"} <= words:
        return "channel_subscribe"
    if "good night" in q or ({"good", "night"} <= words and "black" in words and "screen" in words):
        return "good_night"
    return ""


def video_search_intent(query: str, story_context: str | None = None) -> str:
    """Reduce an over-specified shot prompt to its visible, stock-searchable core.

    This intentionally removes camera aesthetics and story-only props that
    stock metadata cannot prove. The actual file is still checked independently
    by the five-frame visual model before it can be called a valid asset.
    """
    q = " ".join(re.findall(r"[a-z0-9]+", str(query or "").casefold()))
    if not q:
        return ""
    def has(*terms: str) -> bool:
        return any(term in q for term in terms)
    context = str(story_context or "").casefold()
    train_context = bool(
        re.search(r"\b(train|subway|metro|railway|railcar|carriage)\b", q)
        or re.search(r"\b(train|subway|metro|railway|railcar|carriage)\b", context)
    )
    # Stock searches describe the visible plate, not the supernatural event
    # that the editor will create. Keep the real setting and primary subject.
    if train_context:
        if has("ear") and has("whisper", "invisible", "presence"):
            return "close up of a person's ear"
        if (has("handprint", "hand print", "palm print") or
                (has("hand") and has("seat") and has("press", "pressing")) or
                (has("wet", "second") and has("hand") and has("seat"))):
            # Preserve the physical action and both primary objects. The
            # supernatural handprint effect itself can be an edit, but a
            # generic empty-seat clip is not a valid substitute.
            return "hand pressing into a train seat cushion"
        if has("empty") and has("seat", "cushion"):
            return "empty train seat"
        if has("girl", "child", "kid") and has("door", "doorway", "doors"):
            return "girl in a train doorway"
        if has("girl", "child", "kid") and has(
            "whisper", "warning", "mouthing", "silent", "feet", "swing", "sitting"
        ):
            return "girl sitting on a train seat"
        if has("passenger", "passengers") and has("run", "running", "exit", "exiting", "panic"):
            return "train doors"
        if has("door", "doors"):
            return "train doors"
        if has("seat", "seats", "cushion"):
            return "train seats inside a carriage"
        if has("ear") and context:
            return "close up of a person's ear"
        return "train interior"
    # End cards are native branded graphics, not stock-footage requests.
    if video_native_endcard_type(query):
        return ""
    if has("empty") and (has("bedroom") or "bed" in q.split()):
        return "empty bedroom at night no people"
    if has("police") and has("flashlight", "searching"):
        return "person searching with a flashlight in the dark"
    # This kitchen-table shot has a utility closet in the background; the
    # foreground action remains the man seated at the table, not the door.
    if has("kitchen") and has("table") and has("man", "person"):
        return "man at kitchen table at night"
    # Keep static locked-door aftermath shots distinct from hand-action shots.
    # `has()` is an any-term matcher, so the prior broad condition incorrectly
    # mapped every utility-closet security-camera door query to a hand close-up.
    if (has("utility closet") and has("door")
            and has("closed", "locked", "sealed", "static")
            and not has("hand", "handle", "closing", "turning", "moving", "opening", "reaching")):
        return "closed locked utility closet door"
    if (has("utility closet") and has("door")
            and has("security", "camera", "feed")
            and has("hand", "handle", "closing", "turning", "moving", "opening", "reaching", "withdrawing")):
        return "hand operating a door handle in close-up"
    if has("utility closet") and has("fuse box", "shelves", "panel", "latch"):
        return "utility closet shelves fuse box"
    if has("utility closet", "utility room", "fuse box", "electrical panel"):
        return "utility room fuse box electrical panel"
    if has("crawlspace", "crawl space", "hidden passage", "passage between", "narrow gap"):
        return "narrow crawlspace passage beneath a house"
    if has("warehouse", "industrial"):
        return "industrial warehouse storage racks"
    if has("front porch", "porch") and has("package", "packages", "delivery", "delivering"):
        return "person delivering packages to a suburban front porch"
    if has("duplex", "suburban", "neighborhood"):
        return "suburban houses streetlights at night"
    if has("flashlight") and has("basement", "attic", "passage"):
        return "person with a flashlight in a dark underground passage"
    if has("hotel") and has("lobby", "reception", "front desk"):
        return "hotel receptionist at a desk"
    if has("hotel") and has("corridor", "hallway"):
        if has("suitcase", "luggage") and has("woman"):
            return "woman carrying luggage in hotel hallway"
        if has("trolley", "room service"):
            return "hotel room service trolley in hallway"
        return "hotel hallway corridor doors"
    # Shaft, button-panel, and installation scenes are distinct visual
    # requests; do not collapse them all into a generic elevator-door query.
    if has("elevator shaft") and has("welded", "sealed", "access panel"):
        return "elevator shaft access panel"
    if has("elevator shaft") and has("tapping", "vibration", "mechanical"):
        return "close-up of gears and mechanical machinery in operation"
    if has("elevator") and has("hotel maintenance") and has("control panel") and has("buttons"):
        return "hand pressing elevator control panel buttons"
    if has("elevator") and has("camera system", "camera installation", "security cameras") and has("technician", "monitor", "installation"):
        return "technician installing security cameras"
    # The hotel-lobby shot is an elevator-door/floor-indicator scene; its
    # incidental maintenance-supervisor mention must not turn it into a
    # technician-wiring search.
    if has("elevator") and has("lobby") and has("floor indicator", "floor") and has("door", "doors", "opening"):
        return "elevator floor indicator doors opening"
    if has("elevator") and has("maintenance", "technician", "wiring", "control panel"):
        return "technician operating an electrical control panel"
    if has("hotel booking", "booking system", "reservation") and has("computer", "screen", "search"):
        return "person searching a booking website on a computer screen"
    if has("blue sedan") and has("gone", "empty parking", "no car", "disappeared"):
        return "empty gas station parking lot at night"
    if has("blue sedan") and has("driver window", "window dark", "empty") and not has("person", "face", "visible"):
        return "blue sedan at night with an empty dark driver window"
    if has("truck stop") and has("manager", "office") and has("security monitors", "camera feeds", "recording"):
        return "security guard monitoring multiple CCTV monitors in a control room"
    if has("elevator") and has("woman") and has("suitcase", "luggage") and has("corridor", "hallway"):
        return "woman carrying luggage walking in hotel hallway"
    if has("elevator") and has("woman"):
        return "woman in elevator"
    if has("elevator") and has("man"):
        return "man inside elevator"
    if has("elevator"):
        return "elevator floor indicator doors opening"
    # Preserve the action/setting of back-office security review shots before
    # the incidental sedan mentioned in the story. Otherwise these prompts
    # collapse into a car-only query and select unrelated parking-lot footage.
    if has("truck stop") and has("manager", "office") and has("security monitors", "camera feeds", "recording"):
        return "truck stop manager office reviewing security camera feeds"
    if has("back office", "office") and has("manager") and has("recording", "camera", "feeds", "monitor", "security"):
        return "manager reviewing security camera footage in a dim office"
    if has("blue sedan") and has("driver seat", "driver", "person"):
        return "person visible inside a blue sedan at night"
    # The stock-searchable action is the man making a purchase at the
    # convenience-store counter; the story role (truck driver/red cap/beard)
    # cannot reliably be established from catalog metadata.
    if has("truck driver") and has("counter", "coffee", "cashier"):
        return "man paying at a convenience store counter"
    if has("truck stop", "gas station", "convenience store") and has("parking", "truck", "highway"):
        return "truck stop gas station parking lot at night"
    if has("blue sedan") or (has("sedan") and has("parking")):
        return "blue sedan parked at night"
    if has("car") and has("driver window", "window reflection", "driver side"):
        return "person visible through car window at night"
    if has("security monitors", "security monitor", "camera monitors", "cctv monitors"):
        if has("behind", "person", "figure") and has("store", "interior", "counter"):
            return "convenience store checkout counter with customer and monitor"
        if has("convenience store", "truck stop", "counter"):
            return "convenience store security monitors counter"
        return "security guard CCTV monitor screens"
    if has("camera") and has("install", "installation", "installing") and has("technician", "system"):
        return "technician installing security cameras"
    if has("kitchen") and has("man", "intruder", "person"):
        return "man in kitchen at night"
    if has("kitchen") and has("table"):
        return "man at kitchen table"
    if has("telephone", "phone") and has("ring"):
        return "telephone on desk close up"
    if has("back office", "office") and has("monitor", "computer", "desk"):
        if has("locked", "manager", "door"):
            return "store back office door desk computer monitors"
        return "office desk computer monitors"
    if has("door handle", "handle") and has("turn", "moving", "reaching"):
        return "close up of a hand turning a door handle in a dark hallway"
    if has("notebook", "handwriting", "writing"):
        return "writing in an open notebook"
    if has("old photographs", "archive", "newspaper clipping"):
        return "hotel archive old photographs historical documents"
    if has("store", "manager") and has("door", "office"):
        return "store manager opening a back office door"
    # Drop camera-only adjectives while preserving all remaining concrete nouns.
    noise = {
        "security", "camera", "feed", "cctv", "grainy", "footage", "pov",
        "slow", "pan", "paning", "view", "angle", "shot", "frame",
        "surveillance", "monitor", "recording", "recorded", "footage",
        "apparently", "frozen", "timestamp", "overlay", "camera6",
        "lens", "zoomed", "grain", "nightvision", "infrared",
    }
    words = [x for x in q.split() if x not in noise]
    return " ".join(words[:14])


def _video_metadata_contradiction(query: str, title_desc: str) -> str | None:
    """Hard negative semantic filters; metadata can reject but never approve."""
    q = str(query or "").casefold()
    m = str(title_desc or "").casefold()
    def q_has(*terms: str) -> bool:
        return any(term in q for term in terms)
    def m_has(*terms: str) -> bool:
        return any(term in m for term in terms)
    if q_has("empty", "no people", "unoccupied", "nobody", "no one"):
        if m_has("woman", "man", "girl", "boy", "child", "children", "baby",
                 "family", "mother", "father", "bedtime", "people"):
            return "person/family subject in candidate metadata contradicts empty-scene requirement"
    if q_has("warehouse", "industrial warehouse") and m_has(
            "bedroom", "bedtime", "baby", "child", "family", "kitchen",
            "refrigerator", "living room"):
        return "domestic setting contradicts requested warehouse scene"
    if q_has("truck stop", "gas station", "service station", "petrol station") and m_has(
            "road construction", "roadwork", "construction site"):
        if not m_has("gas station", "truck stop", "service station", "petrol station", "rest area"):
            return "road-construction clip is not a truck-stop/service-station scene"
    if q_has("hotel", "elevator") and m_has(
            "laptop", "editing video", "video editor", "computer editing"):
        return "laptop/video-editing clip is unrelated to hotel/elevator scene"
    if q_has("archive", "old photographs", "historical photographs") and m_has(
            "burning newspaper", "newspapers in fireplace", "paper in fireplace"):
        if not m_has("archive room", "old photographs", "historical photos", "archive documents"):
            return "fireplace/news-burning footage is not a hotel archive or historical-photograph scene"
    if q_has("truck driver") and m_has("crime scene", "binoculars", "detective") and not m_has("truck driver", "lorry driver"):
        return "crime-scene/detective clip is not a truck-driver scene"
    if q_has("security monitor", "camera feed", "surveillance") and m_has(
            "placing leftovers", "food preparation", "cooking", "kitchen recipe"):
        return "food-preparation clip is unrelated to surveillance scene"
    if q_has("woman") and m_has("man walking", "young man", "man in corridor") and not m_has("woman"):
        return "candidate title identifies a man, not the requested woman"
    if q_has("man") and m_has("woman walking", "young woman", "woman in corridor") and not m_has("man"):
        return "candidate title identifies a woman, not the requested man"
    return None


def video_query_relevance(query: str, candidate: dict | None, *, allow_partial_context: bool = False, story_context: str | None = None) -> bool:
    """Require the visible core of the planned shot, not every narrative adjective."""
    original_query = str(query or "").lower()
    row = candidate if isinstance(candidate, dict) else {}
    directive = row.get("directive") if isinstance(row.get("directive"), dict) else {}
    context = (story_context or row.get("_ytv2_story_title")
               or row.get("story_title") or directive.get("story_title") or "")
    raw = video_search_intent(original_query, story_context=str(context)) or original_query
    query_words = set(re.findall(r"[a-z0-9]+", raw))
    tags = row.get("tags") or []
    if isinstance(tags, str):
        tags = [tags]
    title_desc = " ".join((str(row.get("title") or ""), str(row.get("description") or ""))).lower()
    if _video_metadata_contradiction(raw, title_desc):
        return False
    title_desc_words = set(re.findall(r"[a-z0-9]+", title_desc))
    all_evidence = title_desc + " " + " ".join(str(tag) for tag in tags).lower()
    all_words = set(re.findall(r"[a-z0-9]+", all_evidence))

    # Enforce hard scene-setting context before applying the softer anchor
    # coverage score. Shared words such as "home", "window" or "light" must
    # never turn indoor/daytime footage into a suburban night-road shot.
    roadway_terms = {
        "road", "street", "lane", "driveway", "roadway", "highway",
        "motorway", "sidewalk", "cul", "sac", "culdesac", "suburban",
        "neighborhood", "residential",
    }
    roadway_context = bool(query_words & roadway_terms) or bool(
        re.search(r"\bcul(?:[- ]+de)?[- ]+sac\b", raw)
    )
    roadway_evidence = bool(all_words & {
        "road", "street", "lane", "driveway", "roadway", "highway",
        "motorway", "sidewalk", "cul", "sac", "culdesac",
    }) or bool(re.search(r"\bcul(?:[- ]+de)?[- ]+sac\b", all_evidence))
    forest_terms = {"wood", "woods", "forest", "forested", "tree", "trees", "woodland"}
    forest_context = bool(query_words & forest_terms)
    both_outdoor_contexts = roadway_context and forest_context
    context_requirements = _video_scene_context_requirements(raw)
    context_markers = _video_scene_context_markers(raw, row)
    partial_context_mode = bool(allow_partial_context and context_requirements)
    if partial_context_mode:
        # Individual parts of a two-shot slow-burn composite may prove different
        # objects/settings. The final pair must cover every required marker.
        if not context_markers:
            return False
    else:
        if roadway_context and not roadway_evidence:
            return False
        if forest_context and not (all_words & forest_terms):
            return False

    night_terms = {
        "night", "nighttime", "evening", "midnight", "dusk", "twilight",
        "afterdark", "dark", "darkness", "dim", "dimly", "lowlight",
    }
    night_context = bool(query_words & {
        "night", "nighttime", "evening", "midnight", "dusk", "twilight",
    })
    night_evidence = bool(all_words & night_terms) or bool(
        re.search(r"\bnight[ -]?time\b|\bafter[ -]?dark\b|\blow[ -]?light\b", all_evidence)
    )
    if night_context and not night_evidence and not partial_context_mode:
        return False

    required = [group for group in _VISUAL_ANCHOR_GROUPS if query_words & group]
    if partial_context_mode:
        required = [group for group in required if all_words & group]
        if not required:
            return False
    elif both_outdoor_contexts and allow_partial_context:
        road_group = next((g for g in required if g & {
            "road", "street", "lane", "driveway", "path", "trail",
            "highway", "roadway", "motorway", "cul", "sac", "culdesac",
        }), None)
        forest_group = next((g for g in required if g & {
            "tree", "trees", "trunk", "bark", "branch", "branches",
            "woodland", "forest", "woods", "oak",
        }), None)
        required = [
            g for g in (road_group, forest_group) if g is not None and (
                (g is road_group and roadway_evidence)
                or (g is forest_group and bool(all_words & forest_terms))
            )
        ]
    if (roadway_context or forest_context) and not partial_context_mode:
        # For outdoor establishment shots, score the explicit place-setting
        # nouns rather than generic secondary objects (house/window/light).
        # The hard gates above already require every declared setting; using
        # only those groups here keeps a correct road-at-night clip eligible
        # without allowing an unrelated indoor clip to pass.
        contextual_groups = []
        for group in required:
            if roadway_context and group & {
                "road", "street", "lane", "driveway", "path", "trail",
                "highway", "roadway", "motorway",
            }:
                contextual_groups.append(group)
            if forest_context and group & {
                "tree", "trees", "trunk", "bark", "branch", "branches",
                "woodland", "forest", "woods", "oak",
            }:
                contextual_groups.append(group)
        required = contextual_groups or required
    matched_title_desc = [group for group in required if title_desc_words & group]
    matched_any = [group for group in required if all_words & group]

    if required:
        # Stock catalog metadata is sparse: title/description often prove the
        # principal visible subject while trusted tags prove its setting. Keep a
        # two-anchor floor for multi-part scenes, but do not demand 75% of every
        # incidental descriptor (e.g. hands + writing + notebook). The downloaded
        # file still must pass the independent five-frame visual verifier.
        threshold = 1 if len(required) == 1 else max(2, int(math.ceil(len(required) * 0.60)))
        if len(matched_any) < threshold:
            return False
        # Provider title/description must prove at least one anchor. Trusted
        # source tags may prove the remaining anchors, because real stock
        # catalogs often describe a composed shot in tags rather than its title.
        # Query-echo keywords are never consulted as evidence.
        if not matched_title_desc:
            return False
        return True

    meaningful = {
        word for word in query_words
        if len(word) >= 3 and word not in _VISUAL_MODIFIERS and not word.isdigit()
    }
    if not meaningful:
        return True
    direct_hits = meaningful & title_desc_words
    if len(meaningful) == 1:
        return bool(direct_hits)
    return len(direct_hits) >= 2


def video_candidate_matches_query(query: str, candidate: dict | None, *, story_context: str | None = None) -> bool:
    """A recovery query may broaden discovery, never rewrite the requested shot."""
    row = candidate if isinstance(candidate, dict) else {}
    if not video_source_is_eligible(row):
        return False
    pack = row.get("ytv2_short_clip_pack")
    if isinstance(pack, list):
        if len(pack) == 2 and all(
            bool(item.get("ytv2_visual_verified"))
            for item in pack if isinstance(item, dict)
        ):
            return True
    if row.get("ytv2_visual_verified") is True:
        return True
    context = str(story_context or "").strip()
    return (video_query_relevance(query, row, story_context=context)
            if context else video_query_relevance(query, row))


def _video_scene_context_markers(query: str, candidate: dict | None) -> set[str]:
    """Return hard scene-setting evidence carried by one real candidate."""
    raw = str(query or "").lower()
    query_words = set(re.findall(r"[a-z0-9]+", raw))
    row = candidate if isinstance(candidate, dict) else {}
    tags = row.get("tags") or []
    if isinstance(tags, str):
        tags = [tags]
    evidence = " ".join(
        [str(row.get("title") or ""), str(row.get("description") or ""),
         *(str(tag) for tag in tags)]
    ).lower()
    words = set(re.findall(r"[a-z0-9]+", evidence))
    markers = set()
    roadway_query = bool(query_words & {
        "road", "street", "lane", "driveway", "roadway", "highway",
        "motorway", "sidewalk", "cul", "sac", "culdesac",
        "suburban", "neighborhood", "residential",
    }) or bool(re.search(r"\bcul(?:[- ]+de)?[- ]+sac\b", raw))
    forest_query = bool(query_words & {
        "wood", "woods", "forest", "forested", "tree", "trees", "woodland",
    })
    night_query = bool(query_words & {
        "night", "nighttime", "evening", "midnight", "dusk", "twilight",
    })
    roadway_evidence = bool(words & {
        "road", "street", "lane", "driveway", "roadway", "highway",
        "motorway", "sidewalk", "cul", "sac", "culdesac",
    }) or bool(re.search(r"\bcul(?:[- ]+de)?[- ]+sac\b", evidence))
    forest_evidence = bool(words & {
        "wood", "woods", "forest", "forested", "tree", "trees", "woodland",
    })
    night_evidence = bool(words & {
        "night", "nighttime", "evening", "midnight", "dusk", "twilight",
        "afterdark", "dark", "darkness", "dim", "dimly", "lowlight",
    }) or bool(re.search(
        r"\bnight[ -]?time\b|\bafter[ -]?dark\b|\blow[ -]?light\b",
        evidence,
    ))
    if roadway_query and roadway_evidence:
        markers.add("roadway")
    if forest_query and forest_evidence:
        markers.add("forest")
    if night_query and night_evidence:
        markers.add("night")
    residence_query = bool(query_words & {
        "house", "home", "building", "cabin", "cottage", "residence",
        "apartment", "duplex", "bungalow",
    })
    if residence_query and (words & {
        "house", "home", "building", "cabin", "cottage", "residence",
        "apartment", "duplex", "bungalow", "residential",
    }):
        markers.add("residence")
    window_query = bool(query_words & {
        "window", "windows", "pane", "panes", "glass", "curtain", "curtains",
        "blinds",
    })
    if window_query and (words & {
        "window", "windows", "pane", "panes", "glass", "curtain", "curtains",
        "blinds",
    }):
        markers.add("window")
    return markers


def _video_scene_context_requirements(query: str) -> set[str]:
    raw = str(query or "").lower()
    words = set(re.findall(r"[a-z0-9]+", raw))
    required = set()
    if words & {
        "road", "street", "lane", "driveway", "roadway", "highway",
        "motorway", "sidewalk", "cul", "sac", "culdesac",
        "suburban", "neighborhood", "residential",
    } or re.search(r"\bcul(?:[- ]+de)?[- ]+sac\b", raw):
        required.add("roadway")
    if words & {"wood", "woods", "forest", "forested", "tree", "trees", "woodland"}:
        required.add("forest")
    if words & {"night", "nighttime", "evening", "midnight", "dusk", "twilight"}:
        required.add("night")
    if words & {"house", "home", "building", "cabin", "cottage", "residence", "apartment", "duplex", "bungalow"}:
        required.add("residence")
    if words & {"window", "windows", "pane", "panes", "glass", "curtain", "curtains", "blinds"}:
        required.add("window")
    return required


def _video_scene_context_pair_covers(query: str, first: dict, second: dict) -> bool:
    required = _video_scene_context_requirements(query)
    if not required:
        return True
    first_markers = _video_scene_context_markers(query, first)
    second_markers = _video_scene_context_markers(query, second)
    covered = first_markers | second_markers
    if not required.issubset(covered):
        return False
    # When a cue combines a road with woods, at least one of the two sustained
    # shots must visibly establish that shared geography; cross-cutting a
    # generic forest person with an unrelated road does not prove a wooded road.
    if {"roadway", "forest"}.issubset(required):
        return (
            {"roadway", "forest"}.issubset(first_markers)
            or {"roadway", "forest"}.issubset(second_markers)
        )
    return True

def choose_video(cands: list[dict], target: float, used: set[str],
                 horror_directive: dict | None = None,
                 used_titles: set[str] | None = None,
                 style: str | None = None,
                 max_screen_candidates: int = 12,
                 requested_query: str | None = None,
                 slow_burn: bool = False,
                 story_context: str | None = None) -> dict | None:
    try:
        target_duration = float(target)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(target_duration) or target_duration <= 0.0:
        return None
    pool = []
    for source_candidate in cands:
        if (not isinstance(source_candidate, dict)
                or source_candidate.get("id") in used
                or not video_source_is_eligible(source_candidate)
                or video_candidate_title_is_audio_only(source_candidate)
                or not god_healer.replacement_allowed(source_candidate, used)):
            continue
        candidate = dict(source_candidate)
        if story_context:
            candidate["_ytv2_story_title"] = str(story_context)
        pool.append(candidate)
    horror_on = "horror" in str(style or "").lower() or bool(horror_directive)
    # Admission uses story/scene metadata only. Technical stock-footage
    # screening is disabled; downloaded frames go to the NVIDIA vision model.
    metadata_ok = []
    for c in pool:
        vision_verified = c.get("ytv2_visual_verified") is True
        if (requested_query and not vision_verified
                and not video_query_relevance(
                    requested_query, c, allow_partial_context=bool(slow_burn),
                    story_context=story_context)):
            continue
        title = str(c.get("title") or "")
        width = int(c.get("width") or 0)
        height = int(c.get("height") or 0)
        try:
            duration = float(c.get("duration") or 0)
        except (TypeError, ValueError):
            duration = 0.0
        if not math.isfinite(duration):
            duration = 0.0
        # Unknown duration is not evidence that a source is too short.
        # Known short clips remain eligible for a multi-clip composite, but a
        # tiny fragment cannot become a slot by itself. Selection below requires
        # the aggregate verified real footage to cover the slot with headroom.
        if duration > 0 and duration < 1.0:
            continue
        score = (_horror_candidate_score(c, horror_directive) if horror_on else 0.0)
        score += float(c.get("retrieval_score", c.get("score", 0)) or 0)
        metadata_ok.append((score, c))
    metadata_ok.sort(key=lambda item: (-item[0], str(item[1].get("id", ""))))
    if not metadata_ok:
        return None

    # No sample/blur/exposure/overlay/watermark/resolution preflight is run.
    # The configured NVIDIA vision model judges the downloaded frames later.
    try:
        screen_limit = max(2, min(12, int(max_screen_candidates)))
    except (TypeError, ValueError):
        screen_limit = 12
    screened_short: list[dict] = []
    eligible: list[dict] = []
    for _, candidate in metadata_ok[:screen_limit]:
        info = inspect_candidate(candidate, style)
        try:
            actual_duration = float(info.get("duration") or candidate.get("duration") or 0)
        except (TypeError, ValueError):
            actual_duration = 0.0
        if not info.get("ok") or not math.isfinite(actual_duration) or actual_duration < 1.0:
            continue
        chosen = dict(candidate)
        chosen["duration"] = actual_duration
        # Retain this legacy field for duration metadata consumed by resume code;
        # it no longer contains any technical quality measurements.
        chosen["source_quality"] = info
        chosen["horror_score"] = _horror_candidate_score(chosen, horror_directive) if horror_on else 0.0
        chosen["_title_reuse"] = horror_on and _title_key(chosen.get("title")) in (used_titles or set())
        strict_context_match = (
            not requested_query or chosen.get("ytv2_visual_verified") is True
            or video_query_relevance(requested_query, chosen, story_context=story_context)
        )
        if actual_duration >= target_duration and strict_context_match:
            eligible.append(chosen)
        else:
            screened_short.append(chosen)
    if eligible:
        eligible.sort(key=lambda c: (
            1 if c.get("_title_reuse") else 0,
            -float(c.get("horror_score", 0)),
            -float(c.get("retrieval_score", c.get("score", 0)) or 0),
            -float(c.get("duration", 0) or 0),
            str(c.get("id") or ""),
        ))
        return eligible[0]

    ranked_short = sorted(
        screened_short,
        key=lambda c: (
            1 if c.get("_title_reuse") else 0,
            -float(c.get("horror_score", 0)),
            -float(c.get("retrieval_score", c.get("score", 0)) or 0),
            -float(c.get("duration", 0) or 0),
            str(c.get("id") or ""),
        ),
    )

    # Long-form slow-burn slots may use one real long shot or at most two
    # distinct real shots. Each part must sustain at least 12 seconds; never
    # assemble a rapid sequence of short clips to impersonate a long take.
    if slow_burn:
        min_piece = min(12.0, target_duration / 2.0)
        for first_index, first in enumerate(ranked_short):
            first_key = str(first.get("id") or first.get("candidate_id") or "")
            first_url = str(first.get("url") or first.get("page_url") or first.get("direct_url") or "").split("#", 1)[0]
            first_usable = float(first.get("duration") or 0.0) - 0.12
            first_segment = min(first_usable, target_duration - min_piece)
            if not first_key or first_segment < min_piece:
                continue
            remaining = target_duration - first_segment
            for second in ranked_short[first_index + 1:]:
                second_key = str(second.get("id") or second.get("candidate_id") or "")
                second_url = str(second.get("url") or second.get("page_url") or second.get("direct_url") or "").split("#", 1)[0]
                second_usable = float(second.get("duration") or 0.0) - 0.12
                if (not second_key or second_key == first_key
                        or (first_url and second_url and first_url == second_url)
                        or second_usable + 1e-6 < remaining
                        or remaining < min_piece):
                    continue
                if requested_query and not _video_scene_context_pair_covers(
                        requested_query, first, second):
                    continue
                pack = []
                for candidate, segment in ((first, first_segment), (second, remaining)):
                    row = dict(candidate)
                    row["segment_duration"] = round(segment, 6)
                    pack.append(row)
                chosen = dict(pack[0])
                chosen["ytv2_short_clip_pack"] = pack
                chosen["ytv2_composite_target_s"] = target_duration
                chosen["ytv2_composite_reason"] = "two long real shots for slow-burn visual block"
                chosen["ytv2_slow_burn_pack"] = True
                return chosen
        return None

    pack: list[dict] = []
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    covered = 0.0
    for candidate in ranked_short:
        cid = str(candidate.get("id") or candidate.get("candidate_id") or "")
        url = str(candidate.get("url") or candidate.get("page_url") or candidate.get("direct_url") or "").split("#", 1)[0]
        if not cid or cid in seen_ids or (url and url in seen_urls):
            continue
        try:
            actual_duration = float(candidate.get("duration") or 0)
        except (TypeError, ValueError):
            continue
        usable = actual_duration - 0.12
        if not math.isfinite(usable) or usable < 0.8:
            continue
        segment = min(usable, target_duration - covered)
        row = dict(candidate)
        row["segment_duration"] = round(segment, 6)
        pack.append(row)
        seen_ids.add(cid)
        if url:
            seen_urls.add(url)
        covered += segment
        if covered >= target_duration - 1e-6:
            chosen = dict(pack[0])
            chosen["ytv2_short_clip_pack"] = pack
            chosen["ytv2_composite_target_s"] = target_duration
            chosen["ytv2_composite_reason"] = "real clips cover slot without holds"
            return chosen
        if len(pack) >= 12:
            break
    return None

def assess_video_file(path: str | Path, style: str | None = None,
                       require_source_floor: bool = True) -> tuple[bool, str, dict[str, Any]]:
    """Check only that a local file has a real video stream and positive duration.

    No resolution, bitrate, blur, exposure, watermark, or overlay screening is
    performed. Those content/quality thresholds were explicitly disabled;
    scene relevance is checked separately by the NVIDIA five-frame VLM.
    """
    try:
        meta = probe(path)
        duration = float(meta.get("video_duration") or meta.get("duration") or 0.0)
    except Exception as exc:
        return False, f"probe-failed:{type(exc).__name__}", {}
    if not meta.get("video"):
        return False, "no-video-stream", meta
    if not math.isfinite(duration) or duration <= 0:
        return False, "missing-video-duration", meta
    return True, "technical-screening-disabled", meta

def _stream_duration_seconds(stream: dict[str, Any] | None) -> float:
    """Read a stream's own duration; container duration can hide a truncated track."""
    if not isinstance(stream, dict):
        return 0.0
    try:
        value = float(stream.get("duration") or 0)
        if math.isfinite(value) and value > 0:
            return value
    except (TypeError, ValueError):
        pass
    # Some formats expose only duration_ts/time_base rather than `duration`.
    try:
        ticks = float(stream.get("duration_ts") or 0)
        base = str(stream.get("time_base") or "")
        numerator, denominator = (int(x) for x in base.split("/", 1))
        value = ticks * numerator / denominator
        if math.isfinite(value) and value > 0 and denominator > 0:
            return value
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    return 0.0


def probe(path: str | Path) -> dict[str, Any]:
    cp = _run([str(config.FFPROBE), "-v", "error", "-show_format", "-show_streams",
               "-of", "json", str(path)], 30)
    if cp.returncode:
        raise MediaError(cp.stderr[-500:])
    data = json.loads(cp.stdout)
    fmt = data.get("format", {})
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    rotation = 0.0
    if isinstance(video, dict):
        raw_rotation = (video.get("tags") or {}).get("rotate")
        for side_data in video.get("side_data_list") or []:
            if isinstance(side_data, dict) and side_data.get("rotation") is not None:
                raw_rotation = side_data.get("rotation")
                break
        try:
            rotation = float(raw_rotation or 0.0)
        except (TypeError, ValueError, OverflowError):
            rotation = 0.0
    raw_video_frame_count = (video or {}).get("nb_frames")
    try:
        video_frame_count = int(raw_video_frame_count) if raw_video_frame_count not in (None, "", "N/A") else None
        if video_frame_count is not None and video_frame_count < 0:
            video_frame_count = None
    except (TypeError, ValueError, OverflowError):
        video_frame_count = None
    return {
        "duration": float(fmt.get("duration") or 0),
        "video_duration": _stream_duration_seconds(video),
        "video_frame_count": video_frame_count,
        "audio_duration": _stream_duration_seconds(audio),
        "size": int(fmt.get("size") or 0),
        "video": bool(video),
        "audio": bool(audio),
        "width": int((video or {}).get("width") or 0),
        "height": int((video or {}).get("height") or 0),
        "bit_rate": int((video or {}).get("bit_rate") or 0),
        "codec_name": str((video or {}).get("codec_name") or ""),
        "sample_aspect_ratio": str((video or {}).get("sample_aspect_ratio") or ""),
        "rotation": rotation,
        "pix_fmt": str((video or {}).get("pix_fmt") or ""),
        "avg_frame_rate": str((video or {}).get("avg_frame_rate") or "0/1"),
        "fps": (video or {}).get("r_frame_rate", "0/1"),
    }

def frozen_tail_check(path: str | Path, min_freeze_s: float = 3.0,
                      tail_window_s: float = 12.0,
                      video_duration_s: float | None = None) -> dict[str, Any]:
    """Fail closed if a repeated/frozen image persists at the end of the video.

    Only the final bounded window is decoded. This catches the common failure
    where the audio/container reaches the target duration but the visual stream
    freezes and the same last frame is held. A failed detector is not treated as
    evidence that the clip is clean.
    """
    try:
        if video_duration_s is None:
            meta = probe(path)
            duration = float(meta.get("video_duration") or meta.get("duration") or 0.0)
        else:
            duration = float(video_duration_s)
        freeze_floor = float(min_freeze_s)
        window = min(float(tail_window_s), duration)
        if not all(math.isfinite(x) for x in (duration, freeze_floor, window)):
            return {"pass": False, "reason": "invalid-freeze-qc-duration"}
        if duration <= 0 or freeze_floor <= 0 or window <= 0:
            return {"pass": False, "reason": "invalid-freeze-qc-duration"}
        cp = _run([
            str(config.FFMPEG), "-hide_banner", "-nostats", "-loglevel", "info",
            "-sseof", f"-{window:.3f}", "-i", str(path), "-an",
            "-vf", f"freezedetect=n=-50dB:d={freeze_floor:.3f}",
            "-f", "null", "-",
        ], 45)
        if cp.returncode != 0:
            return {"pass": False, "reason": "freeze-analysis-failed"}
        stderr = cp.stderr or ""
        starts = [float(x) for x in re.findall(
            r"lavfi\.freezedetect\.freeze_start:\s*([-+]?[0-9.]+)", stderr)]
        ends = [float(x) for x in re.findall(
            r"lavfi\.freezedetect\.freeze_end:\s*([-+]?[0-9.]+)", stderr)]
        offset = max(0.0, duration - window)
        for start in starts:
            end = next((x for x in ends if x >= start), window)
            tail_duration = max(0.0, min(duration, offset + end) - (offset + start))
            reaches_tail = end >= window - 0.5
            if reaches_tail and tail_duration >= freeze_floor:
                return {"pass": False, "reason": f"frozen-tail:{tail_duration:.2f}s",
                        "freeze_start_s": round(offset + start, 3),
                        "freeze_duration_s": round(tail_duration, 3),
                        "tail_window_s": round(window, 3)}
        return {"pass": True, "reason": "ok", "freeze_duration_s": 0.0,
                "tail_window_s": round(window, 3)}
    except Exception as exc:
        return {"pass": False, "reason": f"freeze-analysis-error:{type(exc).__name__}"}


def search(query: str, kind: str, limit: int = 8, style: str = "",
           directive: dict | None = None, used: set[str] | None = None,
           budget_s: float | None = None) -> list[dict]:
    """Unified real-source retrieval facade with optional strict time budget."""
    from . import retrieval
    if budget_s is not None:
        return retrieval.search_bounded(
            query, kind, limit, style=style, directive=directive,
            used=used, budget_s=budget_s,
        )
    return retrieval.search(query, kind, limit, style=style,
                            directive=directive, used=used)


def sfx_candidate_matches_query(query: str, candidate: dict | None, min_score: float = 0.60) -> bool:
    """Verify SFX metadata for the requested cue or its target-scoped recovery variant.

    Recovery variants are generated for one specific required cue and tagged with
    both the exact target and the actual query that returned the source. That proof
    allows genuine synonyms like a "light switch click" for a "lights clicking off"
    cue without permitting the same recording to match unrelated SFX slots.
    """
    row = candidate if isinstance(candidate, dict) else {}
    # Matching relevance cannot override the source-format gate.
    # Film, tutorial, ASMR, and compilation pages must never qualify as an isolated effect.
    if not sfx_source_is_eligible(row):
        return False
    target = " ".join(str(query or "").split())
    if not target:
        return False
    try:
        from . import audio_policy as _audio_policy, retrieval as _retrieval
        if _audio_policy.sfx_candidate_mismatch(target, row):
            return False
        if _retrieval._sfx_match_score(row, target) >= float(min_score):
            return True
        recovery_target = " ".join(str(row.get("retrieval_recovery_target_query") or "").split())
        recovery_query = " ".join(str(row.get("retrieval_recovery_query") or "").split())
        return bool(
            recovery_target.casefold() == target.casefold()
            and recovery_query
            and _retrieval._sfx_match_score(row, recovery_query) >= float(min_score)
        )
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False


def choose_audio(cands: list[dict], target: float, used: set[str],
                 music: bool = False, style: str | None = None,
                 allow_reuse: bool = False, requested_query: str | None = None) -> dict | None:
    minimum = target * 0.85 if music else max(0.7, target * 0.8)
    # SFX are short cues, but each query-scoped slot must use an unused real
    # recording. Music has a separate screened reuse policy for long beds.
    # First reject quarantined/bad candidates independently of slot reuse.
    # The old implementation passed `used` into replacement_allowed here,
    # filtering every consumed ID out of `eligible`; consequently its later
    # allow_reuse branch could never reuse a verified short SFX.
    eligible = [
        c for c in cands
        if god_healer.replacement_allowed(c, None)
        and (music or sfx_source_is_eligible(c))
    ]
    def _identity(candidate: dict) -> str:
        return str(candidate.get("id") or candidate.get("candidate_id") or "")
    unused = [c for c in eligible if _identity(c) not in used]
    if music:
        # Music cues remain unique here; the dedicated final music healer has
        # a separate, explicit reuse path for a previously screened long track.
        pool = unused
    elif requested_query:
        # For sound effects, determine semantic relevance before deciding
        # whether uniqueness is exhausted. A large pool of unrelated *unused*
        # sounds must not hide a valid previously-verified matching effect.
        pool = eligible
    elif unused:
        pool = unused
    elif allow_reuse:
        pool = eligible
    else:
        pool = []
    if music:
        from . import retrieval as _retrieval
        pool = _retrieval._music_ready(pool)
    if music:
        # A retrieval score cannot override a contradictory genre/style.
        # Candidate fit is based on provider metadata + the actual cue query.
        from . import retrieval as _retrieval
        scored_music = []
        for candidate in pool:
            fit = _retrieval._music_candidate_compatibility(
                candidate, str(requested_query or ""), str(style or "")
            )
            candidate["music_query_fit_score"] = float(fit.get("score", -5.0))
            candidate["music_query_fit_reasons"] = list(fit.get("reasons") or [])
            candidate["music_query_fit_ok"] = bool(fit.get("eligible"))
            # A clean but generic candidate may remain usable when metadata is
            # sparse; contradictory or entirely unrelated candidates fail closed.
            if fit.get("eligible") and float(fit.get("score", -5.0)) >= -1.5:
                scored_music.append(candidate)
        scored_music.sort(key=lambda c: (
            -float(c.get("music_query_fit_score", -5.0)),
            -float(c.get("audio_fit_score", -5.0) or -5.0),
            -float(c.get("retrieval_score", c.get("score", 0)) or 0.0),
            str(c.get("id") or c.get("candidate_id") or ""),
        ))
        pool = scored_music
    elif not music:
        # SFX selection is concept-aware and catalog-broad. The retrieval layer
        # may have found the requested sound under a synonym, while the
        # provider title can contain only that synonym. Use the provider's
        # title/description/tags as evidence; never trust our injected
        # retrieval keywords as proof of relevance.
        try:
            from . import retrieval as _retrieval
        except Exception:
            _retrieval = None

        bad = (
            "song", "music video", "lyrics", "vocal", "vocals", "singing",
            "rap", "podcast", "speech",
        )

        def sfx_query(c):
            extra = c.get("extra") or {}
            return str(
                c.get("search_query")
                or c.get("query")
                or extra.get("query")
                or ""
            ).strip()

        scored = []
        try:
            from . import audio_policy as _audio_policy
        except ImportError:
            _audio_policy = None
        for c in pool:
            if requested_query and _audio_policy is not None:
                mismatch = _audio_policy.sfx_candidate_mismatch(str(requested_query), c)
                if mismatch:
                    c["sfx_semantic_reject"] = mismatch
                    continue
            meta = " ".join(
                str(c.get(k) or "") for k in ("title", "description", "tags")
            ).lower()
            if any(x in meta for x in bad):
                continue
            q = str(requested_query or sfx_query(c)).strip()
            score = (
                _retrieval._sfx_match_score(c, q)
                if _retrieval and q else
                0.0
            )
            recovery_target = str(c.get("retrieval_recovery_target_query") or "").strip()
            recovery_query = str(c.get("retrieval_recovery_query") or "").strip()
            if (score < 0.75 and requested_query and recovery_query
                    and recovery_target.casefold() == str(requested_query).strip().casefold()):
                score = _retrieval._sfx_match_score(c, recovery_query) if _retrieval else 0.0
            # Generic audio labels can support legacy callers only when no cue
            # was supplied. Once a scene specifies a cue, unrelated recordings
            # such as a doorbell for a computer beep must fail closed. Candidates
            # found via the deterministic recovery ladder use its target-scoped
            # provenance above, so synonym matches remain possible without making
            # every generic sound effect eligible for every cue.
            if score <= 0.0 and not requested_query and not recovery_query:
                generic = ("sound effect", "foley", "sfx", "creak",
                           "footstep", "knock", "ring", "breath", "whisper",
                           "wind", "glass", "impact", "rustle", "rattle",
                           "thunder", "static", "click", "drip")
                score = 0.25 * sum(1 for x in generic if x in meta)
            c["sfx_match_score"] = round(score, 2)
            if score >= 0.75:
                scored.append(c)

        # Never manufacture a match from query text alone. If nothing has
        # semantic evidence, return None so the retrieval director/healer can
        # spend more search breadth instead of selecting an unrelated sound.
        if scored:
            scored.sort(key=lambda c: (
                -float(c.get("sfx_match_score", 0) or 0),
                -float(c.get("retrieval_score", 0) or 0),
                -float(c.get("duration", 0) or 0),
                str(c.get("id", "")),
            ))
            if requested_query:
                matching_unused = [c for c in scored if _identity(c) not in used]
                # Query-scoped SFX must be a distinct real recording. Reusing a
                # consumed knock/creak across a different planned event caused
                # identical audio to repeat even though the cues described
                # different physical events. Fail closed so retrieval can find
                # another source or report the slot missing; never duplicate it
                # invisibly. Music has its own separate, screened reuse policy.
                pool = matching_unused
            else:
                pool = scored
        else:
            pool = []

    v = [c for c in pool if float(c.get("duration") or 0.0) >= minimum]
    # A short music source cannot serve as the continuous bed for a much longer
    # narration. Returning pool[0] here silently selected a 1–7 minute track
    # for a 14+ minute video, delaying the failure until download/QC. Music must
    # fail closed into its real-source recovery path when no long-enough track
    # exists. Keep the permissive fallback only for short SFX.
    if music:
        return v[0] if v else None
    return v[0] if v else (pool[0] if pool else None)

def _artifact_variant(base: Path) -> Path | None:
    candidates = [base] + sorted(base.parent.glob(base.name + ".*"))
    valid = [p for p in candidates if p.exists() and p.is_file() and p.stat().st_size > 0]
    return max(valid, key=lambda p: p.stat().st_mtime) if valid else None

def _clean_download_parts(base: Path) -> None:
    for p in [base] + list(base.parent.glob(base.name + ".*")):
        try:
            if p.exists() and p.is_file():
                p.unlink()
        except OSError:
            pass


def _best_audible_sfx_window(path: str | Path, target_s: float,
                             scan_s: float = 30.0) -> float:
    """Locate a real audible window instead of blindly trimming source head.

    Search the first bounded portion of the provider recording using decoded
    mono PCM. This avoids selecting shared silence/room-tone heads from many
    different catalog files (which looked like duplicate SFX after trimming).
    A short lead-in is retained so the physical attack is not clipped.
    """
    try:
        meta = probe(path)
        source_duration = float(meta.get("audio_duration") or meta.get("duration") or 0.0)
        target = max(0.5, float(target_s))
        if (not math.isfinite(source_duration) or not math.isfinite(target)
                or source_duration <= target + 0.08):
            return 0.0
        scan = min(max(target, float(scan_s)), source_duration)
        command = [
            str(config.FFMPEG), "-hide_banner", "-v", "error", "-i", str(path),
            "-t", f"{scan:.3f}", "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "8000",
            "-f", "s16le", "pipe:1",
        ]
        cp = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=18.0)
        if cp.returncode != 0 or len(cp.stdout) < 8000:
            return 0.0
        import array
        samples = array.array("h")
        samples.frombytes(cp.stdout[:len(cp.stdout) - (len(cp.stdout) % 2)])
        if not samples:
            return 0.0
        rate = 8000
        window = max(1, min(len(samples), int(target * rate)))
        step = max(1, int(0.08 * rate))
        # Prefix sum of squares makes each RMS measurement cheap.
        prefix = [0.0] * (len(samples) + 1)
        running = 0.0
        for i, sample in enumerate(samples, 1):
            running += float(sample) * float(sample)
            prefix[i] = running
        best_start = 0
        best_rms = -1.0
        final_start = max(0, len(samples) - window)
        for begin in range(0, final_start + 1, step):
            energy = (prefix[begin + window] - prefix[begin]) / window
            rms = math.sqrt(max(0.0, energy)) / 32768.0
            if rms > best_rms:
                best_rms, best_start = rms, begin
        # Ignore a candidate window that is itself effectively digital silence.
        if best_rms < 0.0015:  # about -56.5 dBFS RMS
            return 0.0
        # Retain a little pre-attack context, but clamp to the valid target range.
        offset = max(0.0, best_start / rate - 0.08)
        return round(min(offset, max(0.0, source_duration - target)), 3)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError,
            OverflowError, subprocess.TimeoutExpired):
        return 0.0


def _first_audible_sfx_offset(path: str | Path, target_s: float,
                              scan_s: float = 30.0) -> float | None:
    """Find the first non-silent real-source SFX window when its head is blank.

    This function is called only after the fast initial trim fails the existing
    signal-level gate, so healthy assets incur no extra analysis cost. It scans
    at most 30 seconds and returns an offset that leaves room for the requested
    cue duration; the source still has to pass the ordinary audio signal gate.
    """
    try:
        meta = probe(path)
        source_duration = float(meta.get("audio_duration") or meta.get("duration") or 0.0)
        target = float(target_s)
        if (not math.isfinite(source_duration) or not math.isfinite(target)
                or source_duration <= 0.0 or target <= 0.0 or source_duration < target * 0.8):
            return None
        cp = _run([
            str(config.FFMPEG), "-hide_banner", "-nostats", "-loglevel", "info",
            "-t", f"{max(1.0, min(float(scan_s), source_duration)):.3f}",
            "-i", str(path), "-vn",
            "-af", "silencedetect=noise=-48dB:d=0.06", "-f", "null", "-",
        ], 20)
        if cp.returncode != 0:
            return None
        text = cp.stderr or ""
        starts = [float(x) for x in re.findall(r"silence_start:\s*([-+]?[0-9.]+)", text)]
        ends = [float(x) for x in re.findall(r"silence_end:\s*([-+]?[0-9.]+)", text)]
        for end in ends:
            start = next((x for x in starts if x < end), None)
            if start is None:
                continue
            # The clip's first segment was already checked and found too quiet;
            # only consider a silence span that actually begins near the head.
            if start > min(1.5, target * 0.75):
                continue
            proposed = max(0.0, end - 0.04)
            proposed = min(proposed, max(0.0, source_duration - target))
            if proposed >= 0.12:
                return round(proposed, 3)
        return None
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, OverflowError):
        return None


def audio_content_sha256(path: str | Path, timeout_s: float = 25.0) -> str:
    """Hash decoded mono PCM, so different filenames/containers cannot hide duplicate SFX."""
    command = [
        str(config.FFMPEG), "-hide_banner", "-v", "error", "-i", str(path),
        "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000",
        "-f", "s16le", "pipe:1",
    ]
    try:
        cp = subprocess.run(command, capture_output=True, timeout=max(2.0, float(timeout_s)))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"could not decode SFX for duplicate-content validation: {type(exc).__name__}") from exc
    if cp.returncode != 0 or not cp.stdout:
        raise RuntimeError("SFX duplicate-content validation received no decodable PCM")
    return hashlib.sha256(cp.stdout).hexdigest()


_AUDIO_SIGNAL_CACHE: dict[tuple[str, int, int], dict[str, float]] = {}

def _audio_signal_metrics(path: Path) -> dict[str, float]:
    """Return decoded mean/peak levels, cached against the source file version."""
    source = Path(path)
    try:
        stat = source.stat()
        key = (str(source.resolve()), int(stat.st_size), int(stat.st_mtime_ns))
    except OSError:
        # Test doubles and probing paths may intentionally not materialize files.
        key = (str(source), 0, 0)
    cached = _AUDIO_SIGNAL_CACHE.get(key)
    if cached is not None:
        return dict(cached)
    cp = _run([
        str(config.FFMPEG), "-hide_banner", "-loglevel", "info",
        "-t", "6", "-i", str(source), "-af", "volumedetect", "-f", "null", "-"
    ], 12)
    if cp.returncode != 0:
        raise RuntimeError("audio-analysis-failed:ffmpeg returned nonzero status")
    stderr = cp.stderr or ""
    means = re.findall(r"mean_volume:\s*(-?inf|[-+]?[0-9.]+) dB", stderr)
    peaks = re.findall(r"max_volume:\s*(-?inf|[-+]?[0-9.]+) dB", stderr)
    if not means:
        raise RuntimeError("audio-analysis-unavailable")
    mean_db = float("-inf") if means[-1] == "-inf" else float(means[-1])
    if not math.isfinite(mean_db):
        peak_db = float("-inf")
    elif not peaks:
        raise RuntimeError("audio-analysis-unavailable")
    else:
        peak_db = float("-inf") if peaks[-1] == "-inf" else float(peaks[-1])
    result = {"mean_db": mean_db, "peak_db": peak_db}
    if len(_AUDIO_SIGNAL_CACHE) >= 512:
        _AUDIO_SIGNAL_CACHE.pop(next(iter(_AUDIO_SIGNAL_CACHE)))
    _AUDIO_SIGNAL_CACHE[key] = dict(result)
    return result


def _audio_signal_ok(path: Path, target: float, music: bool) -> tuple[bool, str]:
    """Validate decoded audio presence, duration and real signal level."""
    try:
        info = probe(path)
    except Exception as exc:
        return False, f"probe-failed:{exc}"
    if not info.get("audio"):
        return False, "no-audio-stream"
    duration = float(info.get("audio_duration") or info.get("duration") or 0.0)
    minimum = max(0.5, float(target) * (0.60 if music else 0.45))
    if duration < minimum:
        return False, f"audio-too-short:{duration:.2f}<min:{minimum:.2f}"
    try:
        levels = _audio_signal_metrics(path)
        mean_db, peak_db = float(levels["mean_db"]), float(levels["peak_db"])
        if not math.isfinite(mean_db):
            return False, "silent-audio"
        if not music and not math.isfinite(peak_db):
            return False, "near-silent-audio:no-measurable-sfx-peak"
        if music:
            if mean_db < -58.0:
                return False, f"near-silent-audio:{mean_db}dB"
        elif mean_db < -50.0 and peak_db < -26.0:
            return False, (
                f"near-silent-audio:weak-sfx-signal:mean={mean_db:.1f}dB,"
                f"peak={peak_db:.1f}dB"
            )
    except RuntimeError as exc:
        detail = str(exc)
        if detail == "audio-analysis-unavailable":
            return False, detail
        if detail.startswith("audio-analysis-failed:"):
            return False, detail
        return False, f"audio-analysis-failed:{type(exc).__name__}:{detail[:180]}"
    except Exception as exc:
        return False, f"audio-analysis-failed:{type(exc).__name__}:{str(exc)[:180]}"
    return True, "ok"


_DOWNLOAD_METRICS_LOCK = threading.RLock()
_DOWNLOAD_METRICS: dict[str, float] = {
    "http_attempts": 0, "http_success": 0, "http_cache_hits": 0,
    "http_fallbacks": 0, "http_network_bytes": 0, "http_network_seconds": 0.0,
    "http_parallel_success": 0,
}


def _download_metric(name: str, amount: float = 1) -> None:
    with _DOWNLOAD_METRICS_LOCK:
        _DOWNLOAD_METRICS[name] = _DOWNLOAD_METRICS.get(name, 0) + amount


def download_metrics_snapshot() -> dict[str, float]:
    """Thread-safe cumulative counters for actual direct-HTTP acquisition work."""
    with _DOWNLOAD_METRICS_LOCK:
        return dict(_DOWNLOAD_METRICS)


_SIGNED_URL_KEYS = {
    "sig", "signature", "token", "access_token", "auth", "authorization",
    "expires", "expiry", "policy", "key-pair-id", "awsaccesskeyid",
    "hdnea", "hdntl", "jwt", "hmac",
}


def _sanitize_http_error(message: str, url: str) -> str:
    """Remove direct-URL query parameters from error text before logging."""
    from urllib.parse import urlsplit
    try:
        parts = urlsplit(str(url or ""))
        safe_url = f"{parts.scheme}://{parts.netloc}{parts.path}"
        message = str(message).replace(str(url), safe_url)
        if parts.query:
            message = message.replace(parts.query, "[query redacted]")
    except (TypeError, ValueError):
        message = "direct HTTP acquisition failed"
    return message[:220]


def stable_direct_media_url(url: str, kind: str) -> bool:
    """Return whether a direct URL is suitable for cacheable HTTP acquisition."""
    from urllib.parse import parse_qsl, urlsplit
    try:
        parts = urlsplit(str(url or "").strip())
        if parts.scheme not in {"http", "https"} or not parts.netloc:
            return False
        for key, _value in parse_qsl(parts.query, keep_blank_values=False):
            k = key.lower().replace("_", "-")
            if k in _SIGNED_URL_KEYS or k.startswith(
                    ("x-amz-", "x-goog-", "x-ms-token", "x-ms-signature")):
                return False
        path = parts.path.lower()
        if kind == "video":
            return path.endswith(".mp4")
        if kind in {"sfx", "music"}:
            return path.endswith((".mp3", ".wav", ".m4a", ".ogg", ".opus", ".aac", ".flac"))
    except (TypeError, ValueError):
        return False
    return False


def _download_direct_http_asset(
    c: dict, media_url: str, out: Path, target: float, kind: str,
    style: str | None, requested_start: float, requested_length: float,
    timeout_s: float | None,
) -> tuple[Path | None, str]:
    """Fast stable-URL path. Any error falls back to the existing yt-dlp healer."""
    source_name = "video" if kind == "video" else kind
    api_provider = str(c.get("source") or "").lower()
    api_hosts = {
        "pexels": (".pexels.com",),
        "pixabay": (".pixabay.com",),
        "coverr": (".coverr.co", ".coverr.com", ".storage.coverr.co"),
        "soundza": (".soundza.com",),
        "freesound": (".freesound.org",),
    }
    from urllib.parse import urlsplit
    try:
        host = (urlsplit(media_url).hostname or "").lower()
    except ValueError:
        host = ""
    trusted_api_asset = (
        api_provider in api_hosts
        and media_url.startswith("https://")
        and any(host == suffix.lstrip(".") or host.endswith(suffix)
                for suffix in api_hosts[api_provider])
    )
    if not stable_direct_media_url(media_url, source_name) and not trusted_api_asset:
        return None, "direct HTTP path not eligible"
    if kind == "video" and not (trusted_api_asset or c.get("_ytv2_allow_http_source")):
        return None, "direct HTTP footage not selected by API/source policy"
    if kind == "music" and c.get("page_url"):
        return None, "music page URL must be resolved by yt-dlp"
    from urllib.parse import urlsplit
    from app.media import download as http_downloader

    parsed_path = urlsplit(media_url).path.lower()
    suffix = Path(parsed_path).suffix
    if not suffix and api_provider == "soundza":
        extra = c.get("extra") if isinstance(c.get("extra"), dict) else {}
        ext = str(extra.get("file_extension") or "wav").lower().lstrip(".")
        if ext in {"wav", "mp3", "m4a", "ogg", "flac"}:
            suffix = "." + ext
    if not suffix:
        return None, "direct URL has no media extension"
    url_key = hashlib.sha256(media_url.encode("utf-8")).hexdigest()[:14]
    source_path = out.parent / f".{out.stem}.http-source-{url_key}{suffix}"
    stage_suffix = ".mp4" if kind == "video" else (".m4a" if kind == "music" else ".wav")
    stage_path = out.parent / f".{out.stem}.http-cut.part{stage_suffix}"
    started = time.monotonic()
    _download_metric("http_attempts")
    try:
        download_headers = {}
        if api_provider == "soundza":
            key_ref = str(c.get("_media_api_auth") or "")
            if not key_ref:
                raise MediaError("Soundza candidate has no stored API credential reference")
            from app.config import get_secret as _get_media_secret
            api_key = _get_media_secret(key_ref)
            if not api_key:
                raise MediaError("Soundza API credential is missing from the secure store")
            download_headers["Authorization"] = "Bearer " + str(api_key)
        # Keep the socket timeout within this candidate's remaining attempt
        # budget. A fixed 45-second floor let one late-stage API download
        # outlive the supervisor's deadline and hold a worker slot indefinitely.
        try:
            remaining_timeout = float(timeout_s) if timeout_s is not None else 90.0
        except (TypeError, ValueError):
            remaining_timeout = 90.0
        if not math.isfinite(remaining_timeout):
            remaining_timeout = 90.0
        info = http_downloader.download(
            media_url, str(source_path),
            max_bytes=(400 if kind == "music" else 180) * 1024 * 1024,
            timeout=max(5, min(180, int(remaining_timeout))),
            verify_media=False, expect=None, headers=download_headers,
            use_cache=True, parallel=True, parallel_fallback=True,
            cache_owner=str(c.get("_ytv2_cache_owner") or "") or None,
        )
        if info.get("cached"):
            _download_metric("http_cache_hits")
        else:
            _download_metric("http_network_bytes", float(info.get("size_bytes") or 0))
            _download_metric("http_network_seconds", float(info.get("seconds") or 0))
        if info.get("parallel"):
            _download_metric("http_parallel_success")
        source_path = Path(str(info.get("path") or source_path))
        if not source_path.is_file() or source_path.stat().st_size <= 0:
            raise MediaError("direct HTTP downloader returned no bytes")
        stage_path.unlink(missing_ok=True)

        if kind == "video":
            source_info = probe(source_path)
            if not source_info.get("video"):
                raise MediaError("direct HTTP source has no video stream")
            source_duration = float(source_info.get("video_duration") or source_info.get("duration") or 0)
            start = min(max(0.0, requested_start), max(0.0, source_duration - requested_length))
            cut_timeout = max(30, min(180, int(requested_length * 4 + 25)))
            cp = _run([
                str(config.FFMPEG), "-y", "-hide_banner", "-loglevel", "error",
                "-ss", f"{start:.3f}", "-i", str(source_path),
                "-t", f"{requested_length:.3f}", "-map", "0:v:0", "-an",
                "-c:v", "copy", "-avoid_negative_ts", "make_zero",
                "-movflags", "+faststart", str(stage_path),
            ], cut_timeout)
            if cp.returncode or not stage_path.is_file() or stage_path.stat().st_size < 4096:
                raise MediaError("local stream-copy section extraction failed")
            cut_info = probe(stage_path)
            actual = float(cut_info.get("video_duration") or cut_info.get("duration") or 0)
            if (not cut_info.get("video")
                    or not video_duration_covers_target(actual, requested_length)):
                raise MediaError(
                    f"direct HTTP section failed video/duration gate ({actual:.3f}s of {requested_length:.3f}s)")
        else:
            is_music = kind == "music"
            trim_timeout = (
                int(min(7200.0, max(180.0, 180.0 + requested_length * 1.6)))
                if is_music else int(min(90.0, max(15.0, 8.0 + requested_length * 5.0)))
            )
            selected_start = max(0.0, requested_start)
            if kind == "sfx":
                selected_start = _best_audible_sfx_window(source_path, requested_length)
            cp = _run([
                str(config.FFMPEG), "-y", "-hide_banner", "-loglevel", "error",
                "-ss", f"{selected_start:.3f}", "-i", str(source_path),
                "-t", f"{requested_length:.3f}", "-map", "0:a:0", "-vn",
                *(["-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart"]
                  if is_music else ["-c:a", "pcm_s16le"]),
                "-ar", "48000", "-ac", "2", str(stage_path),
            ], trim_timeout)
            min_size = 1024 if is_music else 2048
            if cp.returncode or not stage_path.is_file() or stage_path.stat().st_size < min_size:
                raise MediaError("local direct-audio trim produced no usable file")
            ok, reason = _audio_signal_ok(stage_path, requested_length, is_music)
            if not ok:
                raise MediaError("direct-audio signal gate failed: " + str(reason))

        os.replace(stage_path, out)
        _download_metric("http_success")
        logger.info("direct HTTP acquisition verified for %s (%s)", kind, urlsplit(media_url).netloc)
        return out, "ok"
    except Exception as exc:
        _download_metric("http_fallbacks")
        stage_path.unlink(missing_ok=True)
        safe_error = _sanitize_http_error(str(exc), media_url)
        logger.info("direct HTTP path falling back to yt-dlp for %s: %s",
                    kind, safe_error)
        return None, f"direct HTTP fallback: {safe_error}"
    finally:
        # Cache owns full source bytes. Remove only this job's temporary link/copy
        # and keep any resumable .part on network failure for the same stable URL.
        try:
            source_path.unlink(missing_ok=True)
        except OSError:
            pass


def _download_once(
    c: dict,
    out: Path,
    target: float,
    kind: str,
    attempt: int,
    style: str | None = None,
    music: bool = False,
    cause: str = "unknown",
    timeout_s: float | None = None,
) -> tuple[Path | None, str]:
    from . import god_healer

    source = str(c.get("source") or "").strip().lower()
    if source not in {"pexels", "pixabay", "coverr", "soundza", "freesound"}:
        return None, "non-API media source disabled"
    is_music = bool(music or kind == "music")
    if kind == "sfx" and not sfx_source_is_eligible(c):
        return None, "sfx-source-not-eligible: long-form or tutorial source"
    # Stream/CDN URLs are often signed and short-lived. Music acquisition must
    # begin from a stable provider page whenever one exists so yt-dlp resolves
    # a fresh media URL at download time (YouTube, SoundCloud and similar sites).
    if is_music:
        media_url = str(c.get("page_url") or c.get("url") or c.get("direct_url") or "")
    elif source in {"youtube", "ytsearch", "youtube_music", "youtube-music"}:
        media_url = str(c.get("page_url") or c.get("url") or c.get("direct_url") or "")
    else:
        media_url = str(c.get("direct_url") or c.get("url") or c.get("page_url") or "")
    if not media_url or not media_url.lower().startswith(("http://", "https://")):
        return None, "missing-or-invalid-url"
    direct_cdn = media_url.lower().split("?", 1)[0].split("#", 1)[0].endswith(
        (".mp4", ".webm", ".mov", ".mkv", ".m4v", ".mp3", ".wav", ".m4a", ".ogg", ".opus"))
    strategy = god_healer.attempt_strategy(kind, cause, attempt, direct_cdn)
    # For music, download a compressed real source first, then trim/transcode
    # locally. --download-sections makes FFmpeg open a short-lived signed
    # YouTube URL directly; that is exactly where this job hit 403 errors.
    # A partial belongs to this exact URL, not merely the timeline slot.
    # This preserves safe retries/resume without mixing bytes from replacements.
    # Section-download partials are a different byte stream from full-track
    # downloads. Keep separate resumable names so the fast 0-start/offset range
    # can never be mixed with a full-source partial after a fallback.
    partial_key_source = (media_url + "|section-range"
                          if is_music and attempt == 0 else media_url)
    candidate_key = hashlib.sha256(partial_key_source.encode("utf-8")).hexdigest()[:14]
    temp_base = out.parent / f"{out.stem}.source-{candidate_key}.part"
    stage_out = (
        out.parent / (out.stem + ".trim.part.m4a") if is_music else
        out.parent / (out.stem + ".trim.part.wav") if kind == "sfx" else None
    )
    # Candidate-specific partials are safe to continue on a later attempt.
    # Never blanket-delete them here: yt-dlp may have stored the partial under
    # an extension-suffixed sibling (for example .part.mp4.part). Validation
    # and permanent-error handlers below clean bad artifacts explicitly.
    if stage_out is not None:
        stage_out.unlink(missing_ok=True)
    try:
        source_duration = float(c.get("duration") or 0.0)
        requested_start = max(0.0, float(c.get("clip_start") or 0.0))
        requested_length = max(0.5, float(target))
        if math.isfinite(source_duration) and source_duration > 0:
            requested_start = min(requested_start, max(0.0, source_duration - requested_length))
        else:
            requested_start = 0.0
    except (TypeError, ValueError):
        requested_start, requested_length = 0.0, max(0.5, float(target))
    # Stable direct media URLs can avoid launching yt-dlp/FFmpeg download
    # subprocesses, but only if the candidate policy allows it. Validation is
    # unchanged; failure falls through to the established yt-dlp healer.
    http_path, http_reason = _download_direct_http_asset(
        c, media_url, out, target, kind, style, requested_start,
        requested_length, timeout_s,
    )
    if http_path is not None:
        return http_path, "ok"
    if source in {"pexels", "pixabay", "coverr", "soundza", "freesound"}:
        return None, "media-api-download-failed: " + str(http_reason or "direct HTTP transfer failed")
    section_end = requested_start + requested_length
    if kind == "video":
        fmt = strategy["selector"]
        cmd = [
            str(config.YTDLP), media_url, "--no-playlist", "--no-warnings",
            "--max-filesize", "100M", "-f", fmt, "-S", "res:1080,br,codec,fps",
            "--merge-output-format", "mp4",
            "--download-sections", f"*{requested_start:.3f}-{section_end:.3f}",
            "--retries", str(strategy["retries"]),
            "--fragment-retries", str(strategy["fragment_retries"]),
            "--socket-timeout", str(strategy["socket_timeout"]),
            "--concurrent-fragments", str(strategy["concurrent_fragments"]),
        ]
    else:
        cmd = [
            str(config.YTDLP), media_url, "--no-playlist", "--no-warnings",
            "--max-filesize", "100M", "-f", strategy["selector"],
            "--retries", str(strategy["retries"]),
            "--fragment-retries", str(strategy["fragment_retries"]),
            "--socket-timeout", str(strategy["socket_timeout"]),
            "--concurrent-fragments", str(strategy["concurrent_fragments"]),
        ]
        if not is_music and kind != "sfx":
            cmd += ["-x", "--audio-format", "wav", "--audio-quality", "0"]
        # For short SFX cues, keep yt-dlp's original compressed audio source.
        # Converting a 2-minute/1-hour recording to WAV before trimming created
        # huge temporary files and predictable download-stage timeouts. The
        # verified local FFmpeg trim below decodes only the needed cue duration
        # to WAV; we deliberately avoid remote --download-sections for YouTube
        # SFX because FFmpeg can hit expired signed-URL 403 errors.
    if is_music and attempt == 0 and source not in {
        "youtube", "ytsearch", "youtube_music", "youtube-music", "youtube.com"
    }:
        # Stable direct-file providers can use section extraction. YouTube's
        # page URL is resolved to an expiring signed CDN URL; remote FFmpeg
        # range seeking can return 403 after URL refresh. For YouTube-family
        # sources download the compressed real source and trim locally below.
        cmd += ["--download-sections", f"*{requested_start:.3f}-{section_end:.3f}"]
    if strategy.get("continue"):
        cmd.append("--continue")
    cmd += ["-o", str(temp_base)]
    try:
        fallback_timeout = 45 if attempt == 0 else 30
        cp = _run(cmd, max(5.0, float(timeout_s) if timeout_s is not None else fallback_timeout))
    except subprocess.TimeoutExpired:
        return None, "timeout"
    artifact = _artifact_variant(temp_base)
    source_artifact = artifact
    if cp.returncode or artifact is None:
        msg = (cp.stderr or cp.stdout or "download failed")[-900:]
        lower_msg = msg.lower()
        # Preserve retryable partials for the next candidate-attempt rung.
        # Parts are URL-keyed, so this cannot be mixed with another source.
        retryable = (
            any(token in lower_msg for token in (
                "429", "too many requests", "timed out", "timeout", "connection reset",
                "connection aborted", "temporary failure", "network is unreachable",
                "incomplete read", "remote end closed", "503 service unavailable",
                "502 bad gateway",
            ))
        )
        if not retryable:
            _clean_download_parts(temp_base)
        if stage_out is not None:
            stage_out.unlink(missing_ok=True)
        return None, msg
    try:
        if kind == "video":
            info = probe(artifact)
            if not info.get("video"):
                _clean_download_parts(temp_base)
                return None, "no video stream"
            if not info.get("duration"):
                _clean_download_parts(temp_base)
                return None, "downloaded media has no duration"
            actual_video_duration = float(
                info.get("video_duration") or info.get("duration") or 0.0
            )
            if not video_duration_covers_target(actual_video_duration, requested_length):
                _clean_download_parts(temp_base)
                return None, (
                    "quality:short-video-section: "
                    f"downloaded video={actual_video_duration:.3f}s, "
                    f"requested={requested_length:.3f}s, "
                    f"tolerance={VIDEO_SLOT_DURATION_TOLERANCE_S:.3f}s"
                )
        else:
            if is_music:
                trim_timeout = int(min(7200.0, max(180.0, 180.0 + max(0.0, float(target)) * 1.6)))
                trim_cp = _run([
                    str(config.FFMPEG), "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(artifact), "-t", f"{max(0.5, float(target)):.3f}",
                    "-map", "0:a:0", "-vn", "-c:a", "aac", "-b:a", "160k",
                    "-ar", "48000", "-ac", "2", "-movflags", "+faststart",
                    str(stage_out),
                ], trim_timeout)
                if trim_cp.returncode != 0 or not stage_out.is_file() or stage_out.stat().st_size < 1024:
                    reason_text = (trim_cp.stderr or trim_cp.stdout or "local music trim produced no usable file")[-600:]
                    _clean_download_parts(temp_base)
                    stage_out.unlink(missing_ok=True)
                    return None, "music-local-trim-failed:" + reason_text
                artifact = stage_out
            elif kind == "sfx":
                trim_timeout = int(min(90.0, max(15.0, 8.0 + max(0.0, float(target)) * 5.0)))
                selected_start = _best_audible_sfx_window(artifact, target)
                trim_cp = _run([
                    str(config.FFMPEG), "-y", "-hide_banner", "-loglevel", "error",
                    "-ss", f"{selected_start:.3f}", "-i", str(artifact), "-map", "0:a:0", "-vn",
                    "-t", f"{max(0.5, float(target)):.3f}",
                    "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2",
                    str(stage_out),
                ], trim_timeout)
                if trim_cp.returncode != 0 or not stage_out.is_file() or stage_out.stat().st_size < 2048:
                    reason_text = (trim_cp.stderr or trim_cp.stdout or "local SFX trim produced no usable file")[-600:]
                    _clean_download_parts(temp_base)
                    stage_out.unlink(missing_ok=True)
                    return None, "sfx-local-trim-failed:" + reason_text
                artifact = stage_out
            ok, reason = _audio_signal_ok(artifact, target, is_music)
            if (not ok and kind == "sfx" and source_artifact is not None
                    and str(reason).startswith("near-silent-audio:")):
                # Many real SFX tracks include an intro pad or several seconds
                # of room tone before the impact. Retry once at the first detected
                # audible onset rather than treating a valid real source as silent.
                onset = _first_audible_sfx_offset(source_artifact, target)
                if onset is not None and stage_out is not None:
                    onset_cp = _run([
                        str(config.FFMPEG), "-y", "-hide_banner", "-loglevel", "error",
                        "-ss", f"{onset:.3f}", "-i", str(source_artifact),
                        "-map", "0:a:0", "-vn", "-t", f"{max(0.5, float(target)):.3f}",
                        "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2", str(stage_out),
                    ], 25)
                    if onset_cp.returncode == 0 and stage_out.is_file() and stage_out.stat().st_size >= 2048:
                        onset_ok, onset_reason = _audio_signal_ok(stage_out, target, False)
                        if onset_ok:
                            artifact, ok, reason = stage_out, True, "ok"
                            logger.info("SFX source head was silent; selected verified audible window at %.3fs", onset)
                        else:
                            reason = f"{reason}; audible-window retry: {onset_reason}"
            if not ok:
                _clean_download_parts(temp_base)
                if stage_out is not None:
                    stage_out.unlink(missing_ok=True)
                return None, reason
        os.replace(artifact, out)
        _clean_download_parts(temp_base)
        if is_music and attempt == 0:
            # A successful small-range fetch supersedes any older full-track
            # partial for this same selected candidate; remove that stale large
            # file instead of leaving tens of MB consuming phone storage.
            try:
                full_key = hashlib.sha256(media_url.encode("utf-8")).hexdigest()[:14]
                _clean_download_parts(out.parent / f"{out.stem}.source-{full_key}.part")
            except (OSError, RuntimeError, ValueError, TypeError):
                pass
        if stage_out is not None:
            stage_out.unlink(missing_ok=True)
        return out, "ok"
    except Exception as exc:
        _clean_download_parts(temp_base)
        if stage_out is not None:
            stage_out.unlink(missing_ok=True)
        return None, f"verification-failed:{exc}"


def _music_candidate_identity(candidate: dict | None) -> str:
    c = candidate or {}
    return str(c.get("id") or c.get("candidate_id") or c.get("page_url")
               or c.get("url") or c.get("direct_url") or "").strip()


def _music_candidate_snapshot(candidate: dict | None, source: str = "",
                              candidate_id: str = "") -> dict:
    """Preserve safe source, licence and verification provenance for a screened track."""
    c = candidate or {}
    identity = str(c.get("id") or c.get("candidate_id") or candidate_id or "").strip()
    page = str(c.get("page_url") or c.get("url") or c.get("direct_url") or "").strip()
    licence = str(c.get("license") or c.get("licence") or "").strip()
    licence_url = str(c.get("license_url") or c.get("licence_url") or "").strip()
    snapshot = {
        "id": identity,
        "candidate_id": str(c.get("candidate_id") or c.get("id") or candidate_id or "").strip(),
        "source": str(c.get("source") or source or "").strip(),
        "scraper_id": str(c.get("scraper_id") or ""),
        "category": str(c.get("category") or "music"),
        "type": str(c.get("type") or "audio"),
        "title": str(c.get("title") or "")[:260],
        "description": str(c.get("description") or "")[:3000],
        "duration": c.get("duration"),
        "tags": [str(x) for x in (c.get("tags") or [])][:100],
        "keywords": [str(x) for x in (c.get("keywords") or [])][:100],
        "url": page[:1000],
        "page_url": page[:1000],
        "license": licence[:160],
        "license_url": licence_url[:1000],
        "license_verified": bool(c.get("license_verified") or c.get("licence_verified")),
        "vocal_screen_required": bool(c.get("vocal_screen_required")),
        "music_recording_verified": bool(c.get("music_recording_verified")),
    }
    return {key: value for key, value in snapshot.items() if value is not None}


def _music_source_family(candidate: dict | None) -> str:
    """Canonical provider family so aliases cannot evade or consume cooldowns."""
    c = candidate or {}
    source = str(c.get("source") or "").strip().lower().replace("www.", "")
    url = str(c.get("page_url") or c.get("url") or c.get("direct_url") or "").lower()
    groups = {
        "youtube": {"youtube", "youtube.com", "youtu.be", "ytsearch", "youtube_music",
                    "youtube-music", "ytmsearch", "ytdlp:ytsearch", "ytdlp:ytmsearch"},
        "soundcloud": {"soundcloud", "soundcloud.com", "scsearch", "ytdlp:scsearch"},
        "mixkit": {"mixkit", "mixkit.co"},
        "freesound": {"freesound", "freesound.org"},
        "archive": {"archive", "archive.org"},
        "pixabay": {"pixabay", "pixabay.com"},
        "bandcamp": {"bandcamp", "bandcamp.com"},
    }
    host = ""
    match = re.search(r"https?://([^/:?#]+)", url)
    if match:
        host = match.group(1).lower().removeprefix("www.")
    for family, aliases in groups.items():
        if source in aliases or host in aliases or any(host.endswith("." + a) for a in aliases if "." in a):
            return family
    return source or host or "unknown"


def _music_candidate_priority(candidate: dict) -> tuple[int, float, float, str]:
    """Prefer real music pages that do not rely on short-lived YouTube URLs."""
    source = str(candidate.get("source") or "").strip().lower()
    url = str(candidate.get("page_url") or candidate.get("url") or "").lower()
    is_youtube = source in {"youtube", "ytsearch", "youtube_music", "youtube-music"} or any(
        host in url for host in ("youtube.com/", "youtu.be/")
    )
    stable_free_sources = {"mixkit", "pixabay", "freesound", "soundcloud", "archive", "bandcamp"}
    source_rank = 0 if source in stable_free_sources and not is_youtube else (2 if is_youtube else 1)
    try:
        content = float(candidate.get("music_content_score") or 0.0)
        retrieval_score = float(candidate.get("retrieval_score", candidate.get("score", 0)) or 0.0)
    except (TypeError, ValueError):
        content, retrieval_score = 0.0, 0.0
    return (source_rank, -content, -retrieval_score, _music_candidate_identity(candidate))


def _music_fallback_candidates(
    candidates: list[dict] | None,
    *,
    exclude_ids: set[str] | None = None,
    limit: int = 32,
) -> list[dict]:
    """Admit only real pages with positive evidence they contain music."""
    from . import retrieval as _retrieval
    excluded = {str(x) for x in (exclude_ids or set()) if str(x)}
    rows = []
    for candidate in candidates or []:
        if not isinstance(candidate, dict):
            continue
        row = dict(candidate)
        key = _music_candidate_identity(row)
        if not key or key in excluded:
            continue
        page = str(row.get("page_url") or row.get("url") or row.get("direct_url") or "").strip()
        if not page.lower().startswith(("http://", "https://")):
            continue
        row["page_url"] = str(row.get("page_url") or row.get("url") or page)
        try:
            if god_healer.candidate_quarantined(row):
                continue
        except (OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
            logger.debug("music candidate quarantine check skipped: %s", exc)
        rows.append(row)
    ready = _retrieval._music_ready(rows)
    out = []
    seen_ids: set[str] = set()
    seen_pages: set[str] = set()
    for row in sorted(ready, key=_music_candidate_priority):
        key = _music_candidate_identity(row)
        page = str(row.get("page_url") or row.get("url") or "").split("#", 1)[0]
        if key in seen_ids or page in seen_pages:
            continue
        seen_ids.add(key)
        seen_pages.add(page)
        out.append(row)
        if len(out) >= max(1, min(64, int(limit))):
            break
    return out


def _replacement_music_candidates(
    failed: dict,
    target: float,
    style: str | None,
    used: set[str] | None,
    budget_s: float | None = None,
) -> list[dict]:
    """Gather several real music alternatives rather than returning one fragile URL.

    The previous path ran full narration/music spectral scans during every
    replacement round, then returned only the first candidate. That is both
    expensive on a phone and brittle when a provider URL expires or is blocked.
    This lane uses metadata ranking, verifies music-content evidence, and
    searches independent real-source phrases before returning a candidate pool.
    """
    from . import god_healer
    from . import retrieval as _retrieval
    base_query = str(
        failed.get("search_query") or failed.get("query")
        or (failed.get("extra") or {}).get("query")
        or failed.get("title") or ""
    ).strip()
    blocked = {str(x) for x in (used or set()) if str(x)}
    failed_id = _music_candidate_identity(failed)
    if failed_id:
        blocked.add(failed_id)
    gathered: list[dict] = []
    try:
        gathered.extend(god_healer.preferred_good_candidates("music", base_query, blocked))
    except (OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
        logger.debug("preferred music candidates unavailable: %s", exc)
    queries = god_healer.recovery_queries(base_query, "music", str(style or "")) if base_query else []
    queries.extend([
        "royalty free horror background music instrumental no vocals",
        "dark ambient suspense underscore instrumental music",
        "cinematic tension drone background soundtrack no vocals",
        "free horror suspense music background instrumental",
        "eerie dark ambient instrumental music track",
    ])
    distinct_queries = []
    seen_queries = set()
    for q in queries:
        q = " ".join(str(q or "").split())[:180]
        if q and q.lower() not in seen_queries:
            seen_queries.add(q.lower())
            distinct_queries.append(q)
    # Search budget is longer than the old 11-second SFX budget but still
    # bounded. The downloader has its own overall duration-based budget.
    try:
        search_budget = 55.0 if budget_s is None else max(0.0, min(55.0, float(budget_s)))
    except (TypeError, ValueError):
        search_budget = 55.0
    deadline = time.monotonic() + search_budget
    gathered = _music_fallback_candidates(gathered, exclude_ids=blocked, limit=64)
    for query in distinct_queries:
        if time.monotonic() >= deadline or len(gathered) >= 20:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0.20:
            break
        try:
            rows = search(
                query, "music", limit=12, style=str(style or ""), used=blocked,
                budget_s=min(6.5, remaining),
            )
        except (MediaError, OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.debug("music replacement search failed for %s: %s", query, str(exc)[:180])
            continue
        gathered.extend(rows or [])
        gathered = _music_fallback_candidates(gathered, exclude_ids=blocked, limit=64)
    if not gathered:
        return []
    logger.warning("Music recovery assembled %d verified music candidates from real search results", len(gathered))
    return gathered


def _verify_video_replacement_candidates(
    candidates: list[dict] | None,
    requested_query: str,
    max_candidates: int = 3,
) -> list[dict]:
    """Require fresh current-query frame VLM PASS before a video retry can be used.

    The media-level healer normally leaves visual source switching to the
    pipeline. This is a final defence for callers that do request replacements:
    cached good-candidate entries are never trusted for a different shot.
    """
    query = " ".join(str(requested_query or "").split())
    if not query:
        return []
    from . import visual_verify
    accepted = []
    checked = 0
    for raw in candidates or []:
        if not isinstance(raw, dict) or checked >= max(1, min(4, int(max_candidates))):
            continue
        candidate = dict(raw)
        checked += 1
        qc = visual_verify.verify_video_candidate(candidate, query)
        candidate["visual_qc"] = qc
        candidate["ytv2_visual_verified"] = str(qc.get("decision") or "").lower() == "pass"
        candidate["ytv2_visual_verification_phase"] = "media-replacement-current-query"
        if candidate["ytv2_visual_verified"]:
            accepted.append(candidate)
    return accepted


def _replacement_candidates(
    failed: dict,
    kind: str,
    target: float,
    style: str | None,
    used: set[str] | None,
    narration_path: str | None = None,
    analysis_cache_dir: str | Path | None = None,
    budget_s: float | None = None,
    requested_query: str | None = None,
) -> list[dict]:
    from . import god_healer
    base_query = str(
        (requested_query if kind == "video" else None)
        or failed.get("search_query") or failed.get("query")
        or (failed.get("extra") or {}).get("query")
        or failed.get("title") or ""
    ).strip()
    if not base_query:
        if kind == "music":
            return _replacement_music_candidates(failed, target, style, used, budget_s=budget_s)
        return []
    if kind == "music":
        return _replacement_music_candidates(failed, target, style, used, budget_s=budget_s)
    try:
        requested_budget = god_healer.SEARCH_RECOVERY_BUDGET_S if budget_s is None else max(0.0, float(budget_s))
    except (TypeError, ValueError):
        requested_budget = god_healer.SEARCH_RECOVERY_BUDGET_S
    deadline = time.monotonic() + min(god_healer.SEARCH_RECOVERY_BUDGET_S, requested_budget)
    if requested_budget <= 0.20:
        return []
    blocked = set(used or set())
    blocked.add(str(failed.get("id") or ""))
    preferred = god_healer.preferred_good_candidates(kind, base_query, blocked)
    if preferred:
        rows = preferred
        if kind == "sfx":
            # The healer's last-good cache spans earlier queries. Re-score each
            # cached cue against the *current* requested sound before download;
            # otherwise a previously successful music URL can be used as SFX.
            from . import retrieval as _retrieval
            rows = _retrieval._sfx_ready(list(rows), base_query)
        if kind == "music" and narration_path and analysis_cache_dir:
            try:
                from . import audio_director
                rows = audio_director.rank_music_candidates(
                    rows, narration_path, str(style or ""),
                    analysis_cache_dir, max_candidates=min(3, len(rows)),
                )
            except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
                logger.debug("music spectral ranking skipped: %s", exc)
        if kind == "video" and requested_query and rows:
            rows = _verify_video_replacement_candidates(rows, requested_query)
        if rows:
            return rows
    for q in god_healer.recovery_queries(base_query, kind, style):
        if time.monotonic() >= deadline:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0.20:
            break
        try:
            rows = search(
                q, kind, limit=8, style=style, used=blocked,
                budget_s=min(2.5, remaining),
            )
        except (MediaError, OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.debug("replacement search failed for %s: %s", q, exc)
            continue
        rows = [r for r in rows
                if god_healer.replacement_allowed(r, blocked)]
        if kind == "sfx" and rows:
            # Similar words are not enough: don't reuse a music page as a cue.
            from . import retrieval as _retrieval
            rows = _retrieval._sfx_ready(
                [candidate for candidate in rows
                 if not _sfx_candidate_is_mislabeled_music(candidate)], q
            )
        if kind == "video" and requested_query and rows:
            rows = _verify_video_replacement_candidates(rows, requested_query)
        if rows and kind == "music" and narration_path and analysis_cache_dir:
            try:
                from . import audio_director
                rows = audio_director.rank_music_candidates(
                    rows, narration_path, str(style or ""),
                    analysis_cache_dir, max_candidates=min(3, len(rows)),
                )
            except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
                logger.debug("music spectral ranking skipped: %s", exc)
        if rows:
            return rows
    return []


def _download_budget_seconds(target: float, kind: str, music: bool = False) -> float:
    """Bounded download deadline scaled to the requested media duration."""
    try:
        target_s = max(0.0, float(target))
    except (TypeError, ValueError):
        target_s = 0.0
    if not math.isfinite(target_s):
        target_s = 0.0
    if music or kind == "music":
        return min(3600.0, max(120.0, 60.0 + target_s * 0.40))
    if kind == "sfx":
        return min(38.0, max(22.0, 14.0 + target_s * 3.0))
    return min(900.0, max(60.0, 45.0 + target_s * 0.50))


def _download_attempt_timeout(target: float, kind: str, music: bool,
                              attempt: int, remaining: float) -> float:
    """Allocate enough time to download the requested track/clip without unbounded waits."""
    try:
        target_s = max(0.0, float(target))
    except (TypeError, ValueError):
        target_s = 0.0
    if not math.isfinite(target_s):
        target_s = 0.0
    if music or kind == "music":
        per_attempt = max(45.0, min(1800.0, 30.0 + target_s * 0.35))
    elif kind == "sfx":
        per_attempt = 18.0 if attempt == 0 else 10.0
    else:
        per_attempt = 45.0 if attempt == 0 else 30.0
    return max(0.0, min(per_attempt, float(remaining)))


def _healed_download(
    c: dict,
    out: Path,
    target: float,
    kind: str,
    style: str | None = None,
    used: set[str] | None = None,
    music: bool = False,
    narration_path: str | None = None,
    analysis_cache_dir: str | Path | None = None,
    budget_s: float | None = None,
    requested_query: str | None = None,
) -> Path:
    from . import god_healer
    # Keep the music-mode flag local to the healer. It controls whether a failed
    # short section fetch is allowed its single full-source fallback.
    is_music = bool(music or kind == "music")
    current = dict(c)
    requested_media_query = str(requested_query or "").strip() if kind in {"video", "sfx"} else ""
    current_vision_pass = current.get("ytv2_visual_verified") is True
    if (kind == "video" and requested_media_query and not current_vision_pass
            and not video_candidate_matches_query(requested_media_query, current)):
        raise MediaError(
            f"visual alignment guard: rejected candidate before download for '{requested_media_query[:100]}'; "
            f"candidate '{str(current.get('title') or '')[:100]}' does not match the requested shot"
        )
    if kind == "sfx" and requested_media_query:
        from . import audio_policy as _audio_policy
        semantic_mismatch = _audio_policy.sfx_candidate_mismatch(requested_media_query, current)
        if (semantic_mismatch
                or not sfx_source_is_eligible(current)
                or _sfx_candidate_is_mislabeled_music(current)
                or not sfx_candidate_matches_query(requested_media_query, current)):
            reason = semantic_mismatch or "source/query compatibility check failed"
            raise MediaError(
                f"SFX alignment guard: rejected candidate before download for '{requested_media_query[:100]}'; "
                f"candidate '{str(current.get('title') or '')[:100]}'; reason={reason}"
            )
    tried: set[str] = set()
    # The prior fixed 20-second budget made long background-music downloads
    # fail deterministically on mobile. Music scales with narration length; short
    # visuals/SFX retain a bounded but more realistic minimum download window.
    try:
        target_s = max(0.0, float(target))
    except (TypeError, ValueError):
        target_s = 0.0
    if not math.isfinite(target_s):
        target_s = 0.0
    download_budget_s = _download_budget_seconds(target_s, kind, music)
    if budget_s is not None:
        try:
            requested_budget = float(budget_s)
        except (TypeError, ValueError):
            requested_budget = download_budget_s
        if math.isfinite(requested_budget) and requested_budget > 0:
            download_budget_s = min(download_budget_s, requested_budget)
    deadline = time.monotonic() + download_budget_s
    best_error = "download failed"
    candidate_rounds = 0
    while candidate_rounds < 2 and time.monotonic() < deadline:
        cid = str(current.get("id") or current.get("candidate_id") or current.get("url") or "")
        if not cid or cid in tried or god_healer.candidate_quarantined(current):
            candidate_rounds += 1
            break
        tried.add(cid)
        admission = god_healer.source_admit(
            str(current.get("source") or "unknown"), kind, "download"
        )
        if not admission.get("allowed", True):
            admission_reason = str(admission.get("reason") or "cooldown").lower()
            admission_wait = float(admission.get("wait") or 0.0)
            best_error = (
                f"source-admission-blocked:{str(current.get('source') or 'unknown')}:"
                f"{admission_reason}:wait={admission_wait:.2f}s"
            )
            god_healer.event(
                "source_skipped", kind, admission_reason,
                str(current.get("source") or ""),
                f"wait={admission_wait:.2f}s",
            )
            # Search and download share provider health state. Search/extractor
            # timeouts can therefore cool a provider even when an already-selected
            # SFX page is downloadable. Permit one bounded candidate download
            # probe after transient/extractor-class failures only; never bypass
            # explicit block, 429/rate-limit, auth, or challenge states.
            if kind == "sfx" and requested_media_query and admission_reason in {
                    "timeout", "network", "connection", "unknown", "transient", "extractor"}:
                logger.warning(
                    "SFX download probing selected real candidate despite transient search cooldown: "
                    "source=%s reason=%s wait=%.2fs query=%s",
                    str(current.get("source") or "unknown"), admission_reason,
                    admission_wait, requested_media_query[:90],
                )
            else:
                candidate_rounds += 1
                remaining_recovery = max(0.0, deadline - time.monotonic())
                if kind in {"video", "sfx"} and requested_media_query:
                    # The outer pipeline owns query-specific replacement selection.
                    break
                replacements = _replacement_candidates(
                    current, kind, target, style, used,
                    narration_path, analysis_cache_dir, budget_s=remaining_recovery,
                    requested_query=requested_media_query or None,
                )
                if not replacements:
                    break
                current = replacements[0]
                continue
        cause = "unknown"
        for attempt in range(god_healer.ASSET_MAX_ATTEMPTS):
            if time.monotonic() >= deadline:
                break
            attempt_t0 = time.monotonic()
            remaining = max(0.0, deadline - time.monotonic())
            if remaining < 5.0:
                break
            attempt_timeout = _download_attempt_timeout(
                target_s, kind, music, attempt, remaining)
            result, error = _download_once(
                current, out, target, kind, attempt,
                style, music, cause, timeout_s=attempt_timeout,
            )
            attempt_latency = time.monotonic() - attempt_t0
            if result:
                if kind == "video" and requested_media_query:
                    # A candidate's title/tags and a technical sample screen do
                    # not establish what the downloaded frames actually show.
                    # Require independent, real-frame semantic QC before the
                    # clip is recorded as a successful asset.
                    from .visual_verify import verify_video_scene
                    visual_qc = verify_video_scene(
                        result, requested_media_query,
                        allow_partial=bool(current.get("allow_partial_visual_qc")),
                        candidate=current,
                    )
                    if visual_qc.get("decision") != "pass":
                        Path(result).unlink(missing_ok=True)
                        reason = str(visual_qc.get("reason") or visual_qc.get("decision") or "visual QC failed")
                        best_error = "visual-semantic-" + str(visual_qc.get("decision") or "unknown") + ": " + reason
                        god_healer.event(
                            "asset_rejected", kind, "visual_mismatch",
                            str(current.get("source") or ""),
                            f"query={requested_media_query[:120]}; {reason[:220]}",
                        )
                        logger.warning(
                            "Downloaded footage rejected by real-frame semantic QC: source=%s title=%s decision=%s reason=%s",
                            str(current.get("source") or "unknown"),
                            str(current.get("title") or "")[:100],
                            str(visual_qc.get("decision") or "unknown"),
                            reason[:180],
                        )
                        # Do not penalize the source for a semantic mismatch.
                        # The outer pipeline owns cue-specific replacement search.
                        break
                if (kind == "video" and requested_media_query and not current_vision_pass
                        and not video_candidate_matches_query(requested_media_query, current)):
                    Path(result).unlink(missing_ok=True)
                    raise MediaError(
                        f"visual alignment guard: downloaded fallback no longer matches '{requested_media_query[:100]}'"
                    )
                if kind == "sfx" and requested_media_query:
                    from . import audio_policy as _audio_policy
                    semantic_mismatch = _audio_policy.sfx_candidate_mismatch(requested_media_query, current)
                    if semantic_mismatch or not sfx_candidate_matches_query(requested_media_query, current):
                        Path(result).unlink(missing_ok=True)
                        reason = semantic_mismatch or "source/query compatibility check failed"
                        raise MediaError(
                            f"SFX alignment guard: downloaded fallback no longer matches '{requested_media_query[:100]}'; "
                            f"reason={reason}"
                        )
                if kind == "music":
                    try:
                        meta_path = Path(str(result) + ".meta.json")
                        meta_path.write_text(json.dumps({
                            "schema": 1,
                            "candidate_id": str(current.get("id") or current.get("candidate_id") or ""),
                            "source": str(current.get("source") or ""),
                            "title": str(current.get("title") or ""),
                            "kind": "music",
                            "target_duration": float(target),
                        }, sort_keys=True), encoding="utf-8")
                    except (OSError, TypeError, ValueError) as exc:
                        logger.debug("music checkpoint metadata write skipped: %s", exc)
                god_healer.clear_candidate_quarantine(current)
                god_healer.remember_good_candidate(current, kind)
                god_healer.source_outcome(
                    str(current.get("source") or "unknown"), kind,
                    True, "", attempt_latency, "download"
                )
                god_healer.event("asset_healed" if attempt or candidate_rounds else "asset_ok",
                                  kind, "", str(current.get("source") or ""), f"attempt={attempt + 1}")
                return result
            best_error = error or best_error
            cause = god_healer.diagnose(error, "download")
            god_healer.source_outcome(
                str(current.get("source") or "unknown"), kind,
                False, cause, attempt_latency, "download"
            )
            god_healer.quarantine_candidate(current, kind, cause if cause != "unknown" else "network")
            # A music section-extraction failure (including a signed-URL 403
            # or a timeout) gets exactly one full-compressed-source fallback on
            # attempt 1. Section and full-source partials use different filenames,
            # so a failed short-range stream can never corrupt a full-track retry.
            # Other hard failures still bypass retries exactly as before.
            section_fallback_retry = (
                is_music and attempt == 0 and (
                    cause in {"rate_limit", "blocked", "timeout", "network", "connection", "transient", "extractor", "unknown"}
                    or "403" in str(error or "") or "timed out" in str(error or "").lower()
                )
                and not any(token in str(error or "").lower() for token in (
                    "sign in", "confirm you're not a bot", "challenge", "no space left",
                    "out of memory", "source resolution too low", "quality gate",
                ))
            )
            if section_fallback_retry:
                # Drop only the failed range partial; a separate full-source
                # partial may exist and remains available to the fallback try.
                try:
                    section_key = hashlib.sha256(
                        (str(current.get("page_url") or current.get("url") or current.get("direct_url") or "") + "|section-range").encode("utf-8")
                    ).hexdigest()[:14]
                    _clean_download_parts(out.parent / f"{out.stem}.source-{section_key}.part")
                except (OSError, RuntimeError, ValueError, TypeError):
                    pass
                logger.warning("Music range download failed; falling back once to full compressed source for %s: %s",
                               str(current.get("title") or current.get("id") or "")[:100],
                               str(error or cause)[:180])
                continue
            # Credentials/challenges, rate limits, and dead URLs are not made
            # better by repeating the same URL. Move directly to replacement.
            if cause in {"rate_limit", "blocked", "not_found", "quality", "disk", "memory"}:
                break
        candidate_rounds += 1
        remaining_recovery = max(0.0, deadline - time.monotonic())
        if kind in {"video", "sfx"} and requested_media_query:
            # The outer pipeline owns cue-specific video/SFX source switching
            # and checkpoints a replacement together with its metadata. Do not
            # silently change the source from inside this downloader.
            break
        replacements = _replacement_candidates(
            current, kind, target, style, used,
            narration_path, analysis_cache_dir, budget_s=remaining_recovery,
            requested_query=requested_media_query or None,
        ) if remaining_recovery > 0.20 else []
        if not replacements:
            break
        current = replacements[0]
    raise MediaError(f"healed {kind} acquisition exhausted: {best_error[-500:]}")


def _download_composite_video(c: dict, out: Path, target: float,
                             style: str | None, used: set[str] | None,
                             aspect: str) -> Path:
    """Download short real clips and concatenate them to fill one visual slot.

    Every segment is independently downloaded and duration-verified from a real
    page, with a small extra headroom so section-download timestamp rounding
    cannot leave a hole. The final concat is trimmed to the target; no segment
    is looped, slowed, or extended with a held final frame.
    """
    try:
        target_s = float(target)
    except (TypeError, ValueError):
        raise MediaError("invalid target duration for real-clip composite")
    if not math.isfinite(target_s) or target_s <= 0:
        raise MediaError("invalid target duration for real-clip composite")
    raw_pack = c.get("ytv2_short_clip_pack")
    if not isinstance(raw_pack, list) or not raw_pack:
        raise MediaError("short-clip composite has no verified source pack")
    geometry = {"16:9": (1280, 720), "9:16": (720, 1280), "1:1": (720, 720)}
    width, height = geometry.get(str(aspect or "16:9"), geometry["16:9"])
    out.parent.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}-{time.time_ns():x}"
    staging = out.with_name(f".{out.stem}-{token}-composite.part.mp4")
    segment_paths: list[Path] = []
    segment_targets: list[float] = []
    try:
        for index, row in enumerate(raw_pack[:12]):
            if not isinstance(row, dict):
                continue
            try:
                segment_target = float(row.get("segment_duration") or 0)
                source_duration = float(row.get("duration") or 0)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(segment_target) or not math.isfinite(source_duration):
                continue
            if segment_target <= 0 or source_duration < segment_target + 0.12:
                continue
            candidate = dict(row)
            candidate.pop("ytv2_short_clip_pack", None)
            candidate.pop("ytv2_composite_target_s", None)
            candidate.pop("ytv2_composite_reason", None)
            candidate["duration"] = source_duration
            requested = segment_target + 0.12
            part = out.with_name(f".{out.stem}-{token}-segment-{index:02d}.mp4")
            path = _healed_download(candidate, part, requested, "video", style, used, False)
            info = probe(path)
            actual = float(info.get("video_duration") or info.get("duration") or 0.0)
            if not info.get("video") or not video_duration_covers_target(actual, requested):
                raise MediaError(
                    f"short real clip segment {index} failed post-download duration check "
                    f"({actual:.3f}s vs {requested:.3f}s)"
                )
            if actual + 1e-6 < segment_target + 0.01:
                raise MediaError(
                    f"short real clip segment {index} lacks composite headroom "
                    f"({actual:.3f}s vs {segment_target:.3f}s needed)"
                )
            segment_paths.append(Path(path))
            segment_targets.append(segment_target)
            if sum(segment_targets) >= target_s - 1e-6:
                break
        if sum(segment_targets) < target_s - 1e-6:
            raise MediaError(
                f"real short-clip pack only covers {sum(segment_targets):.3f}s of {target_s:.3f}s"
            )
        graph = []
        labels = []
        for index in range(len(segment_paths)):
            label = f"v{index}"
            graph.append(
                f"[{index}:v]setpts=PTS-STARTPTS,scale={width}:{height}:"
                f"force_original_aspect_ratio=increase:flags=lanczos,"
                f"crop={width}:{height},setsar=1,fps=24,format=yuv420p,"
                f"trim=duration={segment_targets[index]:.6f},setpts=PTS-STARTPTS[{label}]"
            )
            labels.append(f"[{label}]")
        graph.append("".join(labels) + f"concat=n={len(labels)}:v=1:a=0[vout]")
        cmd = [str(config.FFMPEG), "-y", "-hide_banner", "-loglevel", "error"]
        for path in segment_paths:
            cmd += ["-i", str(path)]
        cmd += [
            "-filter_complex", ";".join(graph), "-map", "[vout]", "-an",
            "-t", f"{target_s:.6f}", "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(staging),
        ]
        timeout_s = min(7200.0, max(90.0, 90.0 + target_s * 2.5))
        cp = _run(cmd, timeout_s)
        if cp.returncode != 0 or not staging.is_file() or staging.stat().st_size < 1024:
            raise MediaError("real short-clip composite encode failed: " +
                             str((cp.stderr or cp.stdout or "no output")[-400:]))
        info = probe(staging)
        actual = float(info.get("video_duration") or info.get("duration") or 0.0)
        if not info.get("video") or not video_duration_covers_target(actual, target_s):
            raise MediaError(
                f"real short-clip composite failed duration verification ({actual:.3f}s vs {target_s:.3f}s)"
            )
        decode = _run([str(config.FFMPEG), "-hide_banner", "-v", "error",
                       "-i", str(staging), "-f", "null", "-"], timeout_s)
        if decode.returncode:
            raise MediaError("real short-clip composite failed full decode")
        freeze = frozen_tail_check(staging, video_duration_s=actual)
        if not freeze.get("pass"):
            raise MediaError("real short-clip composite frozen-tail guard: " +
                             str(freeze.get("reason") or "unknown failure"))
        os.replace(staging, out)
        logger.info("video composite assembled from %d real clips: %.3fs target=%.3fs",
                    len(segment_paths), actual, target_s)
        return out
    finally:
        staging.unlink(missing_ok=True)
        for path in segment_paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


def download_video(c: dict, out: Path, target: float, style: str | None = None,
                   used: set[str] | None = None, aspect: str = "16:9",
                   requested_query: str | None = None) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    composite_pack = c.get("ytv2_short_clip_pack")
    if requested_query:
        if isinstance(composite_pack, list):
            pack_vlm_pass = (
                len(composite_pack) == 2
                and all(row.get("ytv2_visual_verified") is True for row in composite_pack)
            )
            if (len(composite_pack) != 2
                    or (not pack_vlm_pass and not _video_scene_context_pair_covers(
                        str(requested_query), composite_pack[0], composite_pack[1]
                    ))):
                raise MediaError(
                    f"visual alignment guard: refused slow-burn composite for "
                    f"'{str(requested_query)[:100]}'; its two real shots do not "
                    "collectively prove the requested scene setting"
                )
        elif not (
                c.get("ytv2_visual_verified") is True
                and isinstance(c.get("visual_qc"), dict)
                and str(c["visual_qc"].get("decision") or "").lower() == "pass"
        ):
            raise MediaError(
                f"visual alignment guard: current-query VLM PASS is required for "
                f"'{str(requested_query)[:100]}' before starting video download"
            )
    # A path existing is not a valid checkpoint by itself: the file may belong
    # to an older candidate with the same deterministic slot. The pipeline now
    # performs explicit per-asset checkpoint validation before skipping jobs.
    if isinstance(c.get("ytv2_short_clip_pack"), list):
        composite = _download_composite_video(c, out, target, style, used, aspect)
        if requested_query:
            from .visual_verify import verify_video_scene
            visual_qc = verify_video_scene(
                composite, str(requested_query),
                allow_partial=bool(c.get("allow_partial_visual_qc")),
                candidate=c,
            )
            if visual_qc.get("decision") != "pass":
                Path(composite).unlink(missing_ok=True)
                raise MediaError(
                    "visual semantic QC rejected composite: "
                    + str(visual_qc.get("reason") or visual_qc.get("decision") or "unknown")
                )
        return composite
    return _healed_download(
        c, out, target, "video", style, used, False,
        requested_query=str(requested_query or "").strip() or None,
    )


def _materialize_local_music_candidate(candidate: dict, out: Path, target_s: float) -> Path:
    """Encode a verified local licensed recording into the requested real music bed."""
    source = Path(str(candidate.get("local_path") or "")).expanduser()
    if not source.is_file() or source.stat().st_size <= 1024:
        raise MediaError("local licensed music file is missing or empty")
    info = probe(source)
    source_duration = float(info.get("audio_duration") or info.get("duration") or 0.0)
    if not info.get("audio") or not math.isfinite(source_duration) or source_duration <= 0.0:
        raise MediaError("local licensed music source has no valid audio stream")
    tempo = 1.0
    if source_duration + 0.05 < target_s:
        # Permit only a tiny, pitch-preserving time stretch to bridge a small
        # source/section mismatch; never loop or materially speed up a track.
        ratio = source_duration / target_s
        if ratio < 0.97:
            raise MediaError(
                f"local licensed music source is too short ({source_duration:.3f}s < {target_s:.3f}s)"
            )
        tempo = ratio
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(out.stem + ".local-source.tmp.m4a")
    temp.unlink(missing_ok=True)
    cmd = [
        str(config.FFMPEG), "-y", "-hide_banner", "-loglevel", "error",
        "-threads", "1", "-i", str(source), "-map", "0:a:0", "-vn",
    ]
    if tempo < 0.999999:
        cmd += ["-af", f"atempo={tempo:.8f}"]
    cmd += [
        "-t", f"{target_s:.4f}", "-c:a", "aac", "-b:a", "192k",
        "-ar", "48000", "-ac", "2", "-movflags", "+faststart", str(temp),
    ]
    try:
        cp = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, timeout=max(120, int(target_s * 1.2 + 60)))
        if cp.returncode or not temp.is_file() or temp.stat().st_size <= 1024:
            raise MediaError("could not materialize local licensed music: " + (cp.stderr or "")[-500:])
        result = probe(temp)
        actual = float(result.get("audio_duration") or result.get("duration") or 0.0)
        if (not result.get("audio") or not math.isfinite(actual)
                or actual + 0.1 < target_s or not _audio_signal_ok(temp, target_s, True)):
            raise MediaError(
                f"local licensed music failed duration/signal verification ({actual:.3f}s vs {target_s:.3f}s)"
            )
        os.replace(temp, out)
        return out
    except Exception:
        temp.unlink(missing_ok=True)
        raise


def _healed_music_download(
    candidate: dict,
    out: Path,
    target: float,
    style: str | None = None,
    used: set[str] | None = None,
    fallback_candidates: list[dict] | None = None,
    requested_query: str | None = None,
    analysis_cache_dir: str | Path | None = None,
) -> Path:
    """Try a bounded pool of real music candidates, failing over on each bad URL.

    Every candidate is downloaded from its stable page URL, transcoded locally
    to a duration-matched M4A, and checked for a real non-silent audio stream.
    No synthetic music or ambience/SFX substitution is allowed.
    """
    from . import god_healer
    try:
        target_s = max(0.5, float(target))
    except (TypeError, ValueError):
        target_s = 0.5
    if not math.isfinite(target_s):
        target_s = 0.5
    deadline = time.monotonic() + _download_budget_seconds(target_s, "music", True)
    candidate_limit = max(10, min(20, int(math.ceil(target_s / 180.0)) + 8))
    used_ids = {str(x) for x in (used or set()) if str(x)}
    current = dict(candidate or {})
    current_id = _music_candidate_identity(current)
    raw_candidates = [dict(x) for x in (fallback_candidates or []) if isinstance(x, dict)]
    pending = _music_fallback_candidates(raw_candidates, limit=64)
    pending = [row for row in pending if _music_candidate_identity(row) != current_id]
    tried: set[str] = set()
    rounds = 0  # candidates that actually passed source admission and were downloaded
    examined = 0  # also bounds already-cooled/candidate-quarantined queue entries
    max_examined = min(64, max(candidate_limit * 4, 32))
    cooldown_sources: set[str] = set()
    searched_cooldown_sources: set[str] = set()
    broad_search_done = False
    best_error = "no usable real music candidate found"
    queue: list[dict] = [current]
    queue_ids = {current_id} if current_id else set()
    for row in pending:
        key = _music_candidate_identity(row)
        if key and key not in queue_ids:
            queue.append(row)
            queue_ids.add(key)

    while rounds < candidate_limit and examined < max_examined and time.monotonic() < deadline:
        if not queue:
            replacements = _replacement_music_candidates(
                current, target_s, style, used_ids | tried,
                budget_s=max(0.0, deadline - time.monotonic()),
            )
            broad_search_done = True
            for row in replacements:
                key = _music_candidate_identity(row)
                family = _music_source_family(row)
                if (key and key not in tried and key not in queue_ids
                        and family not in cooldown_sources):
                    queue.append(row)
                    queue_ids.add(key)
            # The preferred source may be blocked but a second independent
            # search wave can uncover different provider domains.
            if not queue:
                break
        current = queue.pop(0)
        cid = _music_candidate_identity(current)
        if not cid or cid in tried:
            continue
        tried.add(cid)
        examined += 1
        if god_healer.candidate_quarantined(current):
            logger.warning("Skipping quarantined music candidate %s (%s)", cid[:48], current.get("source"))
            continue
        # Metadata compatibility is a hard pre-download gate. Retrieval rank
        # cannot override a contradictory horror cue/genre pairing.
        try:
            from . import retrieval as _retrieval
            fit = _retrieval._music_candidate_compatibility(
                current, str(requested_query or current.get("search_query") or current.get("query") or ""),
                str(style or ""),
            )
        except Exception as fit_exc:
            best_error = "music metadata compatibility analysis failed: " + str(fit_exc)[:180]
            continue
        if not fit.get("eligible"):
            best_error = "music style/query mismatch: " + ",".join(fit.get("reasons") or ["incompatible candidate"])
            logger.warning("Skipping incompatible real music candidate %s: %s", cid[:48], best_error)
            try:
                god_healer.quarantine_candidate(current, "music", "quality")
            except Exception as exc:
                logger.debug("music candidate quarantine skipped: %s", exc)
            continue
        source = str(current.get("source") or "unknown")
        family = _music_source_family(current)
        local_asset_path = str(current.get("local_path") or "").strip()
        if family in cooldown_sources and not local_asset_path:
            continue
        admission = (
            {"allowed": True, "reason": "verified local licensed music file"}
            if local_asset_path else
            god_healer.source_admit(source, "music", "download", allow_timeout_probe=True)
        )
        if not admission.get("allowed", True):
            # One provider cooldown must not consume the whole healing budget.
            # Purge its queued aliases immediately, then search for independent
            # real providers before the candidate limit is counted down.
            cooldown_sources.add(family)
            best_error = f"source-cooldown:{source}"
            queue = [row for row in queue if _music_source_family(row) not in cooldown_sources]
            if (time.monotonic() < deadline and family not in searched_cooldown_sources):
                searched_cooldown_sources.add(family)
                replacements = _replacement_music_candidates(
                current, target_s, style, used_ids | tried,
                budget_s=max(0.0, deadline - time.monotonic()),
            )
                broad_search_done = True
                for row in replacements:
                    key = _music_candidate_identity(row)
                    if (key and key not in tried and key not in queue_ids
                            and _music_source_family(row) not in cooldown_sources):
                        queue.append(row)
                        queue_ids.add(key)
                queue.sort(key=_music_candidate_priority)
            continue
        rounds += 1
        cause = "unknown"
        attempt_limit = 1 if local_asset_path else min(2, god_healer.ASSET_MAX_ATTEMPTS)
        for attempt in range(attempt_limit):
            remaining = deadline - time.monotonic()
            if remaining < 5.0:
                break
            # Local licensed tracks are encoded from their verified source
            # file; network candidates still use the bounded downloader.
            per_attempt = min(180.0, max(45.0, target_s * 0.16), remaining)
            started = time.monotonic()
            if local_asset_path:
                try:
                    path = _materialize_local_music_candidate(current, out, target_s)
                    error = None
                except Exception as local_exc:
                    path, error = None, str(local_exc)
            else:
                path, error = _download_once(
                    current, out, target_s, "music", attempt,
                    style=style, music=True, cause=cause, timeout_s=per_attempt,
                )
            latency = time.monotonic() - started
            if path:
                vocal_screen: dict[str, Any] = {"status": "not_run"}
                classifier_attempted = False
                # Do not approve a downloaded track until its actual audio has
                # been sampled. A regular beat-like pulse is incompatible with
                # ambient-leaning horror cues; a rejected source falls through
                # to the existing bounded real-source recovery queue.
                try:
                    from . import audio_director, retrieval as _retrieval
                    from app.transcription.engine import screen_music_for_vocals, AUDIO_VOCAL_CLASSIFIER_VERSION
                    acoustic = audio_director.analyze_music_candidate_file(path, analysis_cache_dir)
                    fit = _retrieval._music_candidate_compatibility(
                        current, str(requested_query or current.get("search_query") or current.get("query") or ""),
                        str(style or ""), acoustic=acoustic,
                    )
                    if not fit.get("eligible"):
                        raise RuntimeError(",".join(fit.get("reasons") or ["audio content incompatible with cue"]))
                    # Metadata alone is not enough: run one bounded, cached ASR
                    # screen over intro/middle/end snippets to catch songs whose
                    # actual content includes a singer or lyrics. This is one
                    # cloud request per unique selected track, not an LLM call.
                    classifier_attempted = True
                    vocal_screen = screen_music_for_vocals(
                        str(path), analysis_cache_dir, cache_key=cid
                    )
                    if vocal_screen.get("status") != "no_vocals":
                        raise RuntimeError(
                            "strict vocal-content gate rejected music candidate: "
                            + str(vocal_screen.get("status") or "inconclusive")
                            + " (" + str(vocal_screen.get("reason") or "no classifier result")[:160] + ")"
                        )
                except Exception as audio_exc:
                    Path(path).unlink(missing_ok=True)
                    Path(str(path) + ".meta.json").unlink(missing_ok=True)
                    best_error = "real music audio-fit rejected: " + str(audio_exc)[:260]
                    if classifier_attempted and vocal_screen.get("status") == "inconclusive":
                        # If every independent classifier endpoint is down, fail
                        # fast instead of downloading several more tracks that
                        # cannot be verified. Never guess that an unverified bed
                        # is instrumental.
                        raise MediaError(
                            "music was not accepted because the no-vocal classifier is unavailable; "
                            "Project YT refused to risk singing under narration. Last detail: "
                            + str(vocal_screen.get("reason") or "inconclusive")[:180]
                        ) from audio_exc
                    cause = "quality"
                    god_healer.source_outcome(source, "music", False, cause, latency, "audio-fit")
                    god_healer.quarantine_candidate(current, "music", cause)
                    logger.warning("Rejected music candidate %s after real-audio analysis: %s", cid[:48], best_error)
                    break
                try:
                    meta_path = Path(str(path) + ".meta.json")
                    vocal_fingerprint = None
                    if vocal_screen.get("status") == "no_vocals":
                        try:
                            vocal_stat = Path(path).stat()
                            vocal_fingerprint = {
                                "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                                "size_bytes": vocal_stat.st_size,
                                "mtime_ns": vocal_stat.st_mtime_ns,
                                "classifier_version": AUDIO_VOCAL_CLASSIFIER_VERSION,
                                "verified_at": time.time(),
                            }
                        except OSError as fingerprint_exc:
                            logger.warning("Could not bind music vocal-screen result to the accepted bytes: %s", fingerprint_exc)
                    meta_path.write_text(json.dumps({
                        "schema": 3,
                        "candidate_id": str(current.get("id") or current.get("candidate_id") or cid),
                        "source": source,
                        "title": str(current.get("title") or ""),
                        "kind": "music",
                        "query": str(requested_query or current.get("search_query") or current.get("query") or ""),
                        "target_duration": target_s,
                        "download_mode": "stable-page-then-local-trim",
                        "audio_analysis": acoustic,
                        "music_compatibility": fit,
                        "music_vocal_screen": vocal_screen,
                        "music_vocal_screen_fingerprint": vocal_fingerprint,
                        "license": str(current.get("license") or current.get("licence") or "")[:160],
                        "license_url": str(current.get("license_url") or current.get("licence_url") or "")[:1000],
                        "license_verified": bool(current.get("license_verified") or current.get("licence_verified")),
                        "vocal_screen_required": bool(current.get("vocal_screen_required")),
                        # The downloader can fail over internally to another
                        # candidate while preserving the planned output path.
                        # Persist the accepted candidate's safe metadata snapshot
                        # so the pipeline never attributes those bytes to the
                        # original failed candidate after restart/resume.
                        "candidate_snapshot": _music_candidate_snapshot(current, source, cid),
                    }, sort_keys=True), encoding="utf-8")
                except (OSError, TypeError, ValueError) as exc:
                    logger.warning("Music metadata checkpoint write skipped: %s", exc)
                god_healer.clear_candidate_quarantine(current)
                god_healer.remember_good_candidate(current, "music")
                god_healer.source_outcome(source, "music", True, "", latency, "download")
                god_healer.event("music_asset_ready", "music", "", source,
                                 f"candidate={cid[:32]} round={rounds}")
                logger.warning("Real background music acquired from %s after %d candidate round(s)", source, rounds)
                return path
            best_error = str(error or best_error)
            cause = god_healer.diagnose(best_error, "download")
            god_healer.source_outcome(source, "music", False, cause, latency, "download")
            god_healer.quarantine_candidate(current, "music", cause if cause != "unknown" else "network")
            if cause in {"blocked", "not_found", "rate_limit", "format"}:
                break

        # Expand from new, real providers after the first failed URL. Do not
        # let a large queue of dead YouTube results starve SoundCloud/Mixkit.
        if (not broad_search_done or len(queue) < 4) and time.monotonic() < deadline:
            replacements = _replacement_music_candidates(
                current, target_s, style, used_ids | tried,
                budget_s=max(0.0, deadline - time.monotonic()),
            )
            broad_search_done = True
            extra = []
            for row in replacements:
                key = _music_candidate_identity(row)
                family = _music_source_family(row)
                if (key and key not in tried and key not in queue_ids
                        and family not in cooldown_sources):
                    extra.append(row)
                    queue_ids.add(key)
            if extra:
                queue.extend(extra)
                # Promote providers whose pages can be resolved without a
                # short-lived YouTube signature. Stable page URLs are still
                # resolved afresh by yt-dlp on every attempt.
                queue = [queue[0]] + sorted(queue[1:], key=_music_candidate_priority)

    raise MediaError(
        f"real music acquisition exhausted after {rounds} candidate(s); "
        f"last error: {best_error[-360:]}"
    )


def download_audio(c: dict, out: Path, style: str | None = None,
                   music: bool = False, target: float | None = None,
                   used: set[str] | None = None,
                   narration_path: str | None = None,
                   analysis_cache_dir: str | Path | None = None,
                   fallback_candidates: list[dict] | None = None,
                   requested_query: str | None = None,
                   budget_s: float | None = None) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    if not music and requested_query and (
            not sfx_source_is_eligible(c)
            or _sfx_candidate_is_mislabeled_music(c)
            or not sfx_candidate_matches_query(str(requested_query), c)):
        raise MediaError(
            f"SFX alignment guard: refusing candidate '{str(c.get('title') or '')[:100]}' "
            f"for required cue '{str(requested_query)[:100]}' before network download"
        )
    # Never treat an existing slot path as proof that the selected candidate is
    # already downloaded. Resume validation happens at the manifest level, so
    # a changed candidate must be allowed to overwrite an old slot safely.
    target = float(target if target is not None else c.get("duration") or 1.0)
    if music:
        return _healed_music_download(
            c, out, target, style, used, fallback_candidates=fallback_candidates,
            requested_query=requested_query, analysis_cache_dir=analysis_cache_dir,
        )
    return _healed_download(
        c, out, target, "sfx", style, used, False,
        narration_path, analysis_cache_dir, budget_s=budget_s,
        requested_query=str(requested_query or "").strip() or None,
    )
