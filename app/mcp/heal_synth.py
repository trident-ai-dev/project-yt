"""heal_synth — parser synthesis: the healer WRITES a new parser.

When a site's markup drifts and the generic rescue battery recovers
candidates, this module turns that success into a LEARNED parser:

  evidence pages + recovered candidates
    → hypothesize URL / title / duration patterns from a pattern library
    → score each hypothesis against the known-good evidence
    → assemble the best into a SynthesizedParser
    → validate (must recover ≥ threshold of evidence)
    → persist (survives restarts)

From then on, the synthesized parser runs FIRST for that scraper — it is
site-aware (better than the generic battery) and is retrained online with
every new evidence page. Bounded, deterministic, honest: patterns only
ever come from real page data.
"""
from __future__ import annotations

import hashlib
import json
import re
import time

from .. import logs
from ..ids import clip_id, digest
from ..paths import home
from .base import make_candidate

logger = logs.get_logger("mcp.heal_synth")

# ---------------------------------------------------------------- pattern library

URL_PATTERNS = [
    r'https?://[^"\'\\\s<>]+?\.(?:mp4|webm)(?:\?[^"\'\\\s<>]*)?',
    r'https?://[^"\'\\\s<>]+?\.(?:mp3|ogg|wav|flac|m4a)(?:\?[^"\'\\\s<>]*)?',
]
TITLE_PATTERNS = [
    ('"name":"([^"]{3,150})"', 1),
    ('alt="([^"]{3,150})"', 1),
    ('title="([^"]{3,150})"', 1),
    ('<h[1-3][^>]*>\\s*([^<]{3,150})\\s*</h[1-3]>', 1),
    ('aria-label="([^"]{3,150})"', 1),
    ('data-title="([^"]{3,150})"', 1),
    ('"title":"([^"]{3,150})"', 1),
]
DURATION_PATTERNS = [
    ('"duration":"([^"]+)"', 1),
    ('>(\\d{1,2}:\\d{2})<', 1),
    ('data-duration="([^"]+)"', 1),
    ('"durationSeconds":(\\d+(?:\\.\\d+)?)', 1),
    ('class="duration[^"]*"[^>]*>\\s*(\\d{1,2}:\\d{2})', 1),
]

TITLE_WINDOW = 4000      # chars either side of the media URL
MIN_SCORE = 0.5          # a pattern must explain ≥ half the evidence
MIN_EVIDENCE = 6         # candidates needed to attempt synthesis


def _iso_to_seconds(value: str | None) -> float | None:
    if not value:
        return None
    m = re.search(r"T(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?", str(value))
    if not m:
        return None
    return round(int(m.group(1) or 0) * 60 + float(m.group(2) or 0), 3)


def _mmss_to_seconds(value: str) -> float | None:
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", (value or "").strip())
    if not m:
        return None
    return int(m.group(1)) * 60 + int(m.group(2))


def _normalize_title(t: str) -> str:
    return re.sub(r"\s+", " ", (t or "")).strip().lower()


class SynthesizedParser:
    def __init__(self, site: str, url_pattern: str, title_pattern: str | None,
                 title_group: int, duration_pattern: str | None,
                 duration_group: int, score: float, samples: int):
        self.site = site
        self.url_pattern = url_pattern
        self.title_pattern = title_pattern
        self.title_group = title_group
        self.duration_pattern = duration_pattern
        self.duration_group = duration_group
        self.score = score
        self.samples = samples
        self.trained_at = time.time()

    def apply(self, page: str, category: str, scraper_id: str,
              limit: int = 15) -> list[dict]:
        """Extract candidates from a page using the learned patterns."""
        out: list[dict] = []
        seen: set[str] = set()
        for m in re.finditer(self.url_pattern, page, re.I):
            url = m.group(0).replace("&amp;", "&")
            if url in seen or len(out) >= limit:
                continue
            if category in ("sfx", "music"):
                if not re.search(r"\.(mp3|ogg|wav|flac|m4a)(\?|$)", url, re.I):
                    continue
            else:
                if not re.search(r"\.(mp4|webm)(\?|$)", url, re.I):
                    continue
            seen.add(url)
            title, duration = "", None
            if self.title_pattern:
                lo, hi = max(0, m.start() - TITLE_WINDOW), m.end() + TITLE_WINDOW
                window = page[lo:hi]
                tm = re.search(self.title_pattern, window, re.S)
                if tm:
                    title = _normalize_title(tm.group(self.title_group))
            if self.duration_pattern:
                lo, hi = max(0, m.start() - TITLE_WINDOW), m.end() + 200
                window = page[lo:hi]
                dm = re.search(self.duration_pattern, window, re.S)
                if dm:
                    raw = dm.group(self.duration_group)
                    duration = (_iso_to_seconds(raw) if "T" in str(raw).upper()
                                else _mmss_to_seconds(raw) if ":" in str(raw)
                                else float(raw) if re.fullmatch(r"\d+(\.\d+)?", str(raw))
                                else None)
            out.append(make_candidate(
                clip_id("synth:" + digest(url, 20)), scraper_id, category,
                source=self.site, title=title or "media",
                keywords=[t for t in re.split(r"[^a-zA-Z]+", title.lower()) if len(t) > 2][:8],
                type="audio" if category in ("sfx", "music") else "video",
                duration=duration, width=None, height=None,
                page_url="", direct_url=url, thumb_url="",
                license="self-healed extraction (verify license on source page)",
                format=url.rsplit(".", 1)[-1].split("?")[0][:4],
                extra={"rescue": True, "rescue_strategy": "synth",
                       "synth_site": self.site},
            ))
        return out

    def to_dict(self) -> dict:
        return {"site": self.site, "url_pattern": self.url_pattern,
                "title_pattern": self.title_pattern, "title_group": self.title_group,
                "duration_pattern": self.duration_pattern,
                "duration_group": self.duration_group,
                "score": self.score, "samples": self.samples,
                "trained_at": self.trained_at}

    @staticmethod
    def from_dict(d: dict) -> "SynthesizedParser":
        p = SynthesizedParser(d["site"], d["url_pattern"], d.get("title_pattern"),
                              d.get("title_group", 1), d.get("duration_pattern"),
                              d.get("duration_group", 1), d.get("score", 0.0),
                              d.get("samples", 0))
        p.trained_at = d.get("trained_at", time.time())
        return p


# ---------------------------------------------------------------- store

def _path():
    return home() / "synth_parsers.json"


def load_all() -> dict[str, SynthesizedParser]:
    try:
        data = json.loads(_path().read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        logger.warning("heal_synth: ignored parser state with a non-object root")
        return {}
    parsers: dict[str, SynthesizedParser] = {}
    for key, row in data.items():
        if not isinstance(key, str) or not isinstance(row, dict):
            continue
        try:
            # Persisted regexes and required fields are untrusted state: validate
            # them before they can enter a live search path.
            site = row.get("site")
            url_pattern = row.get("url_pattern")
            if not isinstance(site, str) or not site.strip() or not isinstance(url_pattern, str):
                raise ValueError("missing site/url pattern")
            re.compile(url_pattern, re.I)
            title_pattern = row.get("title_pattern")
            duration_pattern = row.get("duration_pattern")
            if title_pattern is not None:
                if not isinstance(title_pattern, str):
                    raise ValueError("invalid title pattern")
                re.compile(title_pattern, re.S)
            if duration_pattern is not None:
                if not isinstance(duration_pattern, str):
                    raise ValueError("invalid duration pattern")
                re.compile(duration_pattern, re.S)
            parser = SynthesizedParser.from_dict(row)
            if not (0.0 <= float(parser.score) <= 1.0 and int(parser.samples) >= 0):
                raise ValueError("invalid parser score/samples")
            parsers[key] = parser
        except (KeyError, TypeError, ValueError, OverflowError, re.error) as exc:
            logger.warning("heal_synth: ignored invalid parser state %s (%s)", key[:80], type(exc).__name__)
    return parsers


def _save_all(parsers: dict[str, SynthesizedParser]) -> None:
    try:
        _path().parent.mkdir(parents=True, exist_ok=True)
        import os
        tmp = _path().with_suffix(f".{os.getpid()}.{time.time_ns():x}.tmp")
        tmp.write_text(json.dumps({k: v.to_dict() for k, v in parsers.items()},
                                  indent=2), encoding="utf-8")
        os.replace(tmp, _path())
    except OSError as exc:
        logger.warning("heal_synth: %s", exc)


def store(parsers: dict[str, SynthesizedParser],
          scraper_id: str, parser: SynthesizedParser) -> None:
    parsers[scraper_id] = parser
    _save_all(parsers)


def remove(scraper_id: str) -> None:
    parsers = load_all()
    if scraper_id in parsers:
        del parsers[scraper_id]
        _save_all(parsers)


# ---------------------------------------------------------------- learning

def learn(scraper_id: str, site: str, page: str,
          evidence: list[dict]) -> SynthesizedParser | None:
    """Learn a parser from a page + the candidates the generic battery
    recovered from it (the evidence)."""
    if len(evidence) < MIN_EVIDENCE:
        return None
    url_pattern = URL_PATTERNS[0] if evidence[0].get("category") != "sfx" \
        and evidence[0].get("type") != "audio" else URL_PATTERNS[1]

    def find_url(page, url):
        pos = page.find(url)
        if pos == -1 and "&" in url:
            pos = page.find(url.replace("&", "&amp;"))
        return pos

    # --- title pattern selection ---------------------------------------
    best_title, best_tg, best_ts = None, 1, 0.0
    for pat, group in TITLE_PATTERNS:
        matches = 0
        for cand in evidence:
            url = cand.get("direct_url") or ""
            pos = find_url(page, url)
            if pos == -1:
                continue
            window = page[max(0, pos - TITLE_WINDOW):pos + TITLE_WINDOW]
            m = re.search(pat, window, re.S)
            if not m:
                continue
            got = _normalize_title(m.group(group))
            known = _normalize_title(cand.get("title") or "")
            if got and known and (got in known or known in got or
                                  hashlib.sha256(got.encode()).hexdigest()[:8] ==
                                  hashlib.sha256(known.encode()).hexdigest()[:8]):
                matches += 1
        score = matches / len(evidence)
        if score > best_ts:
            best_title, best_tg, best_ts = pat, group, score

    # --- duration pattern selection ------------------------------------
    best_dur, best_dg, best_ds = None, 1, 0.0
    for pat, group in DURATION_PATTERNS:
        matches = 0
        for cand in evidence:
            if cand.get("duration") is None:
                continue
            url = cand.get("direct_url") or ""
            pos = find_url(page, url)
            if pos == -1:
                continue
            window = page[max(0, pos - TITLE_WINDOW):pos + 200]
            m = re.search(pat, window, re.S)
            if m:
                matches += 1
        score = matches / len(evidence)
        if score > best_ds:
            best_dur, best_dg, best_ds = pat, group, score

    overall = (best_ts + best_ds) / 2
    if overall < MIN_SCORE:
        return None
    parser = SynthesizedParser(site, url_pattern, best_title, best_tg,
                               best_dur, best_dg, round(overall, 3),
                               len(evidence))
    # validate: it must recover a good fraction of the evidence
    recovered = parser.apply(page, evidence[0].get("category") or "stock",
                             scraper_id)
    if len(recovered) < max(3, int(len(evidence) * 0.5)):
        return None
    parsers = load_all()
    store(parsers, scraper_id, parser)
    logger.info("heal_synth: learned parser for %s (site=%s score=%.2f samples=%d)",
                scraper_id, site, overall, len(evidence))
    return parser


def get(scraper_id: str) -> SynthesizedParser | None:
    return load_all().get(scraper_id)


def get_for_site(site: str) -> tuple[str, SynthesizedParser] | None:
    """Any learned parser belonging to the SAME site — sibling scrapers
    on a domain share one markup family, so one learned parser can
    rescue them all (transfer learning, no extra fetches)."""
    if not site:
        return None
    for scraper_id, parser in load_all().items():
        if parser.site == site:
            return scraper_id, parser
    return None
