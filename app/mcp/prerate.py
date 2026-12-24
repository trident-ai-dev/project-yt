"""Metadata-first acceptance gate — rate BEFORE downloading.

The problem this module exists to kill
--------------------------------------
The old order was:  search → rank → DOWNLOAD → ask the LLM → delete.
Every rejected clip, song and sound effect had already been paid for in
bytes and wall-clock before anyone asked whether it was wanted.  On a real
4-minute run that is 20-50 MB and ~40 s per rejected clip, and a rejected
music bed is often a multi-megabyte download that is deleted a second later.

The new order is:   search → rank → PROBE → RATE → download the winner.
Nothing is fetched until something has accepted it.

Two cheap gates run before a byte is transferred
------------------------------------------------
1. `technical_gate` — measures what the remote host can tell us without
   sending the payload.  For video it reads the MP4 `moov` box with at most
   two bounded HTTP ranges (~768 KB worst case against a 50 MB clip) and
   checks real pixel dimensions.  For audio it is a single HEAD request:
   Content-Length ÷ duration gives the true bitrate, which catches the
   32 kbps rips that no amount of ranking can hear past.  A candidate that
   cannot be measured is KEPT — silence is never evidence.

2. `semantic_gate` — ONE batched LLM call rates the whole shortlist from
   metadata alone (title, tags, duration, dimensions, source, author,
   license).  It answers accept/reject per candidate and has no authority
   to change the plan: it returns no keywords, no durations, no specs.
   That is what keeps the manifest-first contract honest — the model gates
   acquisition, it does not reshape the manifest around what the internet
   happened to offer.

The plan is never mutated here.  Deliberately: this module imports no
planning state and exposes no way to write any.

Fail-open by design
-------------------
An unavailable reviewer approves the shortlist.  A missing pre-rate must
degrade to the old behaviour (download the best-ranked candidate), never to
a project with no footage.  Rejections are only ever made on an explicit
`approved: false`.
"""
from __future__ import annotations

import threading
import re
import time
from concurrent.futures import ThreadPoolExecutor

from .. import logs, state
from .. import config as app_config
from ..events import bus
from ..llm import LLMOperationError
from ..llm import phase as llm_phase
from ..media import ffmpeg
from ..llm.manager import get_manager

logger = logs.get_logger("mcp.prerate")

# The two ops this gate is allowed to make.  The phase guard holds an
# identical allowlist: during acquisition the ONLY legal model calls are the
# pre-download acceptance gates below, nothing else.
OP_FOOTAGE = "footage_review_batch"
OP_AUDIO = "audio_review_batch"

# Candidates rated per LLM call.  The batch schemas cap footage_review_batch
# at 30 decisions and audio_review_batch at 20; 10 keeps the prompt well
# inside a small model's context while covering a whole shortlist in one call.
DEFAULT_BATCH = 10

# Remote probes run in parallel; they are pure network latency.
PROBE_WORKERS = 6

VISUAL_STYLE_PROFILES = {
    "horror": {
        "want": {"dark", "eerie", "creepy", "haunting", "fog", "night", "shadow", "abandoned", "rain", "storm", "ominous", "mystery"},
        "avoid": {"happy", "cheerful", "comedy", "cartoon", "kids", "wedding", "party", "corporate", "vlog", "tutorial"},
        "reject": {"kids", "cartoon", "comedy", "wedding", "jingle"},
    },
    "motivation": {
        "want": {"motivational", "inspiring", "success", "athlete", "running", "teamwork", "business", "sunrise", "achievement", "powerful", "epic", "training"},
        "avoid": {"horror", "creepy", "eerie", "funeral", "dread", "dark"},
        "reject": {"funeral", "horror", "gore", "creepy"},
    },
    "cinematic": {
        "want": {"cinematic", "dramatic", "aerial", "slowmotion", "epic", "film", "wide", "closeup", "establishing"},
        "avoid": {"selfie", "vlog", "tutorial", "vertical phone", "cartoon"},
        "reject": {"kids", "cartoon"},
    },
    "documentary": {
        "want": {"documentary", "interview", "investigation", "archive", "news", "research", "journalism", "real", "historical"},
        "avoid": {"vlog", "prank", "comedy", "trailer", "gameplay"},
        "reject": {"kids", "cartoon"},
    },
    "tech": {
        "want": {"technology", "computer", "server", "ai", "robot", "circuit", "coding", "smartphone", "digital", "data", "cyber", "future"},
        "avoid": {"acoustic", "wedding", "kids", "cartoon", "vlog"},
        "reject": {"kids", "cartoon"},
    },
    "nature": {
        "want": {"forest", "mountain", "ocean", "wildlife", "river", "waterfall", "rain", "birds", "nature", "landscape", "sunrise"},
        "avoid": {"office", "corporate", "traffic", "factory", "city"},
        "reject": {"kids", "cartoon"},
    },
    "vlog": {
        "want": {"vlog", "lifestyle", "travel", "people", "street", "city", "daily", "selfie", "friends", "food"},
        "avoid": {"horror", "funeral", "gore", "creepy"},
        "reject": {"funeral", "gore"},
    },
    "moody": {
        "want": {"dark", "rain", "night", "noir", "lonely", "silhouette", "moody", "melancholy", "shadow", "fog"},
        "avoid": {"happy", "comedy", "kids", "party", "corporate"},
        "reject": {"kids", "cartoon", "wedding"},
    },
}


def _style_name(style: object) -> str:
    s=str(style or "").strip().lower()
    aliases={"scary":"horror","spooky":"horror","thriller":"horror","true crime":"horror",
             "inspiring":"motivation","motivational":"motivation","futuristic":"tech",
             "technology":"tech","travel":"nature","wildlife":"nature","dark":"moody"}
    if s in VISUAL_STYLE_PROFILES:
        return s
    for k,v in sorted(aliases.items(), key=lambda x:-len(x[0])):
        if k in s:
            return v
    return ""


def visual_style_gate(candidates: list[dict], style: str | None) -> tuple[list[dict], list[dict]]:
    """Reject only explicit, high-confidence visual-style mismatches pre-download."""
    key=_style_name(style)
    p=VISUAL_STYLE_PROFILES.get(key)
    if not p or not candidates:
        return list(candidates), []
    kept=[]; rejected=[]
    for c in candidates:
        text=" ".join([str(c.get("title") or ""), str(c.get("description") or ""),
                        " ".join(str(x) for x in (c.get("keywords") or [])),
                        " ".join(str(x) for x in (c.get("tags") or []))]).lower()
        tokens={x for x in re.split(r"[^a-z0-9]+", text) if len(x)>2}
        hits=p["reject"] & tokens
        if hits:
            c={**c, "prerate_technical": [f"visual style '{key}' rejects explicit tags: {', '.join(sorted(hits)[:3])}"]}
            rejected.append(c)
        else:
            kept.append(c)
    return kept,rejected

_PROBE_LOCK = threading.Lock()
_PROBE_CACHE: dict[str, dict] = {}


# ------------------------------------------------------------------ config

def cfg() -> dict:
    return (app_config.load().get("quality") or {}).get("prerate") or {}


def enabled() -> bool:
    return bool(cfg().get("enabled", True))


def batch_size() -> int:
    try:
        return max(1, int(cfg().get("candidates_per_call", DEFAULT_BATCH)))
    except (TypeError, ValueError):
        return DEFAULT_BATCH


def shortlist_n() -> int:
    try:
        return max(1, int(cfg().get("shortlist", 8)))
    except (TypeError, ValueError):
        return 8


def probe_enabled() -> bool:
    return bool(cfg().get("remote_probe", True))


def min_audio_bitrate() -> int:
    """kbps floor for music/SFX.  0 disables the check."""
    try:
        return int(cfg().get("min_audio_bitrate_kbps", 96))
    except (TypeError, ValueError):
        return 96


def min_audio_sample_rate() -> int:
    try:
        return int(cfg().get("min_audio_sample_rate", 22050))
    except (TypeError, ValueError):
        return 22050


# ------------------------------------------------------- stats (thread-safe)

_STATS_LOCK = threading.Lock()

_STAT_KEYS = ("prerated", "prerate_approved", "prerate_rejected",
              "downloads_avoided", "bytes_saved", "probe_rejected",
              "probe_errors")


def bump(proj: dict, key: str, n: int = 1) -> None:
    """Serialized stat bumps — parallel scene workers share the project dict."""
    if key not in _STAT_KEYS or n == 0:
        return
    with _STATS_LOCK:
        stats = proj.setdefault("stats", {})
        stats[key] = int(stats.get(key, 0)) + int(n)
        state.save(proj)


# ------------------------------------------------------- remote measurement

# ------------------------------------------------- persistent probe cache
#
# Each pre-screen is an HTTP range request for the `moov` box: a full mobile
# round trip per candidate, and the same stock URLs come back run after run.
# Persisting the probe means a repeat run skips the radio entirely.
#
# THE STALE-RE-ENCODE HAZARD: a cached resolution is a HINT, not a guarantee.
# A site that re-encodes a clip down to 360p would ship a hard defect if the
# cached 1080p were trusted. So the cache is only allowed to skip the REMOTE
# pre-screen. The post-download local probe in select._download_candidate
# still runs on every clip and remains authoritative; a local probe is
# microseconds against a mobile round trip.
PROBE_CACHE_TTL_S = 12 * 3600
PROBE_CACHE_MAX_ENTRIES = 5000
_probe_cache_dirty = False
_probe_cache_loaded = False


def _probe_cache_file():
    from .. import paths
    return paths.cache_dir() / "probe_cache.json"


_probe_cache_home: str | None = None


def _probe_cache_load() -> None:
    """Load the on-disk probe cache once per home.

    The guard is keyed on the resolved cache path, not a bare boolean: if
    PROJECT_YT_HOME changes (a test harness, a second user on a shared box)
    the previously loaded entries belong to a DIFFERENT cache file and must
    be dropped, or stale probes leak across projects.
    """
    global _probe_cache_loaded, _probe_cache_dirty, _probe_cache_home
    with _PROBE_LOCK:
        here = str(_probe_cache_file())
        if _probe_cache_loaded and _probe_cache_home == here:
            return
        if _probe_cache_home != here:
            _PROBE_CACHE.clear()          # different home -> different cache
        _probe_cache_loaded = True
        _probe_cache_home = here
        try:
            import json as _json
            import time as _time
            raw = _json.loads(_probe_cache_file().read_text())
            now = _time.time()
            for k, v in (raw or {}).items():
                ts, info = v
                if now - float(ts) < PROBE_CACHE_TTL_S and isinstance(info, dict):
                    _PROBE_CACHE[k] = info
            _probe_cache_dirty = False
        except FileNotFoundError:
            pass                                # first run: nothing to load
        except Exception as exc:
            logger.debug("probe cache load failed: %s", exc)


def probe_cache_flush() -> None:
    """Persist pending probe results. Called at the end of a run."""
    global _probe_cache_dirty
    import json as _json
    import time as _time
    with _PROBE_LOCK:
        if not _probe_cache_dirty:
            return
        try:
            f = _probe_cache_file()
            f.parent.mkdir(parents=True, exist_ok=True)
            now = _time.time()
            items = list(_PROBE_CACHE.items())[:PROBE_CACHE_MAX_ENTRIES]
            f.write_text(_json.dumps({k: [now, v] for k, v in items}))
            _probe_cache_dirty = False
        except OSError as exc:
            logger.debug("probe cache save failed: %s", exc)


def _probe_cached(url: str) -> dict | None:
    global _probe_cache_dirty
    if not url:
        return None
    _probe_cache_load()
    with _PROBE_LOCK:
        if url in _PROBE_CACHE:
            return _PROBE_CACHE[url] or None
    info = ffmpeg.probe_remote(url)
    with _PROBE_LOCK:
        _PROBE_CACHE[url] = info or {}
        _probe_cache_dirty = True
    return info or None


def _clear_probe_cache() -> None:
    global _probe_cache_loaded, _probe_cache_dirty, _probe_cache_home
    with _PROBE_LOCK:
        _PROBE_CACHE.clear()
        _probe_cache_loaded = False
        _probe_cache_dirty = False
        _probe_cache_home = None


def measure(candidates: list[dict], kind: str = "video",
            workers: int = PROBE_WORKERS) -> list[dict]:
    """Attach `probe` measurements to candidates, in parallel.

    Adds, per candidate:
      probe.width / probe.height   — real pixel size from the MP4 header
      probe.duration               — real duration (any container ffprobe
                                     can parse from the leading range)
      probe.size_bytes             — total object size from Content-Length
      probe.bitrate_kbps           — size ÷ duration (audio quality proxy)
      probe.sample_rate            — when the header exposes it

    Never raises and never rejects: an unmeasurable candidate simply gets
    an empty `probe` dict and stays in the pool.
    """
    out = [dict(c) for c in candidates]
    if not probe_enabled() or not out:
        for c in out:
            c.setdefault("probe", {})
        return out
    # Synthetic scrapers generate the media locally; probing their
    # synthetic:// URL as if it were a remote object can block on unsupported
    # transports. Their candidate metadata is already authoritative enough
    # for the pre-download technical gate, while download-time validation still
    # verifies the generated file.
    local_infos: list[dict | None] = [None] * len(out)
    remote: list[tuple[int, str]] = []
    for i, c in enumerate(out):
        sid = str(c.get("scraper_id") or "")
        if sid.endswith("_synthetic") or str(c.get("direct_url") or "").startswith("synthetic://"):
            local_infos[i] = {
                k: c[k] for k in ("width", "height", "duration", "fps")
                if c.get(k) is not None
            }
        else:
            remote.append((i, str(c.get("direct_url") or "")))
    if remote:
        urls = [u for _, u in remote]
        if workers > 1 and len(urls) > 1:
            import concurrent.futures as _cf
            max_probe_workers = max(1, min(workers, len(urls)))
            ex = ThreadPoolExecutor(max_workers=max_probe_workers)
            futs = {ex.submit(_probe_cached, u): idx
                    for idx, u in enumerate(urls) if u}
            pending = set(futs)
            probed: list[dict | None] = [None] * len(urls)
            wave_timeout = max(
                10.0,
                8.0 * ((len(urls) + max_probe_workers - 1)
                       // max_probe_workers)
            )
            deadline = time.monotonic() + wave_timeout
            try:
                while pending:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    done, pending = _cf.wait(
                        pending, timeout=remaining,
                        return_when=_cf.FIRST_COMPLETED)
                    if not done:
                        break
                    for fut in done:
                        idx = futs[fut]
                        try:
                            probed[idx] = fut.result()
                        except Exception as exc:
                            logger.debug("probe worker failed: %s", exc)
                            probed[idx] = None
            finally:
                for fut in pending:
                    fut.cancel()
                ex.shutdown(wait=False, cancel_futures=True)
        else:
            probed = [_probe_cached(u) if u else None for u in urls]
        for (i, _), info in zip(remote, probed):
            local_infos[i] = info
        # Probe-cache persistence stays out of worker threads. The normal
        # run-end flush owns the disk write, so slow flash cannot stall a probe wave.
    infos = local_infos
    for c, info in zip(out, infos):
        c["probe"] = dict(info or {})
    return out


# ------------------------------------------------------------- size gate
#
# An object smaller than this is an HTML error page, a thumbnail, or a
# redirect stub - never a usable clip or track. Measured against the smallest
# real assets this pipeline accepts (a 3 s 720p clip is ~200 KB).
MIN_OBJECT_BYTES = 64 * 1024


def max_object_bytes(requirements: dict | None = None) -> int:
    """Upper size bound from config, or 0 for "no cap"."""
    try:
        from .. import config as app_config
        mb = ((app_config.load().get("limits") or {})
              .get("max_download_mb") or 0)
        return int(float(mb) * 1024 * 1024) if mb else 0
    except Exception:
        return 0


def technical_gate(candidates: list[dict], kind: str, requirements: dict,
                   proj: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Reject on a DEFINITE remote measurement only.  Returns (kept, rejected).

    kind: "video" | "music" | "sfx" | "ambience" | "audio"
    A candidate with no measurement is always kept — a host without range
    support says nothing about whether the asset is usable, and the
    post-download verify still catches the genuinely bad ones.
    """
    if not candidates:
        return [], []
    is_audio = kind in ("music", "sfx", "ambience", "audio")
    measured = measure(candidates, kind=kind)
    kept: list[dict] = []
    rejected: list[dict] = []
    for c in measured:
        p = c.get("probe") or {}
        reasons: list[str] = []
        # SIZE GATE. `measure()` already fetches Content-Length into
        # probe.size_bytes, but nothing ever gated on it - the only consumers
        # were download statistics. So an HTML error page served where a clip
        # was expected, or an object far over the size budget, was downloaded
        # in full before anyone noticed. The bytes are already in hand from
        # the same range request, so this costs no extra request.
        try:
            _n = int(float(p.get("size_bytes") or 0))
        except (TypeError, ValueError):
            _n = 0
        if _n and _n < MIN_OBJECT_BYTES:
            reasons.append(f"object is only {_n} bytes (error page, not media)")
        else:
            _cap = max_object_bytes(requirements)
            if _n and _cap and _n > _cap:
                reasons.append(f"object is {_n} bytes, over the {_cap} byte budget")
        if is_audio:
            mbps = min_audio_bitrate()
            kbps = p.get("bitrate_kbps")
            if mbps and kbps:
                try:
                    if float(kbps) < mbps:
                        reasons.append(f"{float(kbps):.0f} kbps < {mbps} kbps")
                except (TypeError, ValueError):
                    pass
            sr = p.get("sample_rate")
            msr = min_audio_sample_rate()
            if msr and sr:
                try:
                    if int(sr) < msr:
                        reasons.append(f"{int(sr)} Hz < {msr} Hz")
                except (TypeError, ValueError):
                    pass
            lo = requirements.get("min_duration")
            # NB: max_duration is deliberately NOT gated here. The mix trims
            # a long bed to the segment it has to cover, so a longer track is
            # always usable — rejecting one on length would only narrow the
            # pool for no quality gain.
            dur = p.get("duration")
            if dur:
                try:
                    if lo and float(dur) < float(lo):
                        reasons.append(f"{float(dur):.1f}s < min {float(lo):.1f}s")
                except (TypeError, ValueError):
                    pass
        else:
            mw = int(requirements.get("min_width") or 0)
            mh = int(requirements.get("min_height") or 0)
            w, h = p.get("width"), p.get("height")
            if (mw or mh) and w and h:
                if (mw and int(w) < mw) or (mh and int(h) < mh):
                    reasons.append(f"{int(w)}x{int(h)} below {mw}x{mh}")
            dur = p.get("duration")
            lo = requirements.get("min_duration")
            if dur and lo:
                try:
                    if float(dur) < float(lo):
                        reasons.append(f"{float(dur):.1f}s < min {float(lo):.1f}s")
                except (TypeError, ValueError):
                    pass
        if reasons:
            c["prerate_technical"] = reasons
            rejected.append(c)
        else:
            kept.append(c)
    if rejected and proj is not None:
        bump(proj, "probe_rejected", len(rejected))
        logger.info("pre-rate technical gate: %d of %d %s candidate(s) rejected "
                    "on remote measurement", len(rejected), len(candidates), kind)
    return kept, rejected


# ------------------------------------------------------------- metadata view

_META_KEYS = ("candidate_id", "source", "title", "keywords", "tags", "duration",
              "width", "height", "author", "license", "description",
              "sample_rate", "channels", "bitrate_kbps")


def _meta(cand: dict) -> dict:
    """The metadata the reviewer sees.  No file paths, no bytes, no pixels —
    this is exactly what makes rating possible before download."""
    m = {k: cand.get(k) for k in _META_KEYS if cand.get(k) not in (None, "", [])}
    p = cand.get("probe") or {}
    if p:
        m["measured"] = {k: p[k] for k in
                         ("width", "height", "duration", "bitrate_kbps",
                          "sample_rate", "size_bytes") if p.get(k)}
    return m


def _shorten(cands: list[dict], n: int) -> list[dict]:
    return list(cands)[:max(1, n)]


# ------------------------------------------------------------ semantic gate

def _run_batch(proj: dict, op_id: str, context: dict,
               n: int) -> list[dict] | None:
    """One LLM call, phase-legal during acquisition.  None on failure."""
    manager = get_manager()
    try:
        with llm_phase.phase(llm_phase.PRERATE):
            value, meta = manager.run_operation(
                op_id, context, project_id=proj.get("id"),
                provider_ids=_providers(proj))
    except LLMOperationError as exc:
        logger.warning("pre-rate %s unavailable (%s); failing open", op_id, exc)
        return None
    except llm_phase.LLMPhaseViolation as exc:
        logger.error("pre-rate %s blocked by the phase guard: %s", op_id, exc)
        return None
    _apply_stats(proj, meta)
    return value.get("decisions") or []


def _providers(proj: dict) -> list[str] | None:
    sel = (proj.get("inputs") or {}).get("llm_providers")
    if isinstance(sel, list) and sel:
        return [str(x) for x in sel]
    return None


def _real_only_project(proj: dict) -> bool:
    """True only when the project explicitly selected non-synthetic scrapers."""
    selected = (proj.get("inputs") or {}).get("scrapers")
    if not isinstance(selected, list) or not selected:
        return False
    return all(not str(x).lower().endswith("_synthetic") for x in selected)


def _apply_stats(proj: dict, meta: dict) -> None:
    if meta.get("cached"):
        return
    with _STATS_LOCK:
        stats = proj.setdefault("stats", {})
        stats["api_calls"] = int(stats.get("api_calls", 0)) + 1
        stats["tokens_in"] = int(stats.get("tokens_in", 0)) + meta.get("tokens_in", 0)
        stats["tokens_out"] = int(stats.get("tokens_out", 0)) + meta.get("tokens_out", 0)
        if meta.get("fallbacks"):
            stats["api_fallbacks"] = int(stats.get("api_fallbacks", 0)) + meta["fallbacks"]
        state.save(proj)


def _decide_by_position(decisions: list[dict], cands: list[dict],
                        id_key: str) -> dict[str, dict]:
    """Map decisions back to candidates by id, falling back to position.

    Small models reliably omit ids; the entries went out in a known order, so
    the i-th decision answers the i-th candidate.
    """
    out: dict[str, dict] = {}
    by_id = {str(c.get("candidate_id")): c for c in cands}
    for i, d in enumerate(decisions or []):
        if not isinstance(d, dict):
            continue
        cid = str(d.get("candidate_id") or "")
        if cid not in by_id and i < len(cands):
            cid = str(cands[i].get("candidate_id") or "")
        if not cid:
            continue
        out.setdefault(cid, d)
    return out


def _counted_bytes(cands: list[dict]) -> int:
    total = 0
    for c in cands:
        p = c.get("probe") or {}
        try:
            total += int(float(p.get("size_bytes") or 0))
        except (TypeError, ValueError):
            pass
    return total


def gate_footage(proj: dict, scene: dict, candidates: list[dict],
                 requirements: dict | None = None) -> tuple[list[dict], dict]:
    """Rate a footage shortlist before anything is downloaded.

    Returns (viable, info).  `viable` preserves the caller's rank order and
    contains every candidate worth spending bytes on; each carries
    `prerate` = the reviewer's decision.  `info` carries the counters.

    Fail-open: no reviewer, empty shortlist, or a call that errors returns
    the shortlist unchanged and says so.
    """
    requirements = requirements or {}
    info: dict = {"technical_rejected": 0, "semantic_rejected": 0,
                  "hard_rejected": 0, "skipped": None, "calls": 0}
    if not candidates:
        return [], info
    short = _shorten(candidates, shortlist_n())
    if not enabled():
        info["skipped"] = "prerate disabled"
        return short, info
    kept, tech_rej = technical_gate(short, "video", requirements, proj)
    style_rej: list[dict] = []
    style = requirements.get("video_style") or scene.get("style")
    if kept and style:
        kept, style_rej = visual_style_gate(kept, style)
    tech_rej = tech_rej + style_rej
    info["technical_rejected"] = len(tech_rej)
    info["hard_rejected"] = len(tech_rej)
    if not kept:
        # Every measured candidate failed a hard floor.  Hand back only the
        # UNMEASURED remainder — a candidate whose dimensions were measured
        # and found too small must never be downloaded, whatever happens
        # next.  Returning nothing at all is correct when the pool was fully
        # measured: the caller then hunts again instead of fetching a clip
        # that was already proven unusable.
        unmeasured = [c for c in tech_rej if not (c.get("probe") or {})]
        info["hard_rejected"] = len(tech_rej) - len(unmeasured)
        info["skipped"] = "all shortlist candidates failed the technical gate"
        return unmeasured, info
    viable: list[dict] = []
    n = batch_size()
    for i in range(0, len(kept), n):
        block = kept[i:i + n]
        context = {"entries": [
            {"scene": {k: scene.get(k) for k in
                       ("id", "index", "intent", "visual_subject", "keywords", "style")},
             "candidate": _meta(c)} for c in block]}
        decisions = _run_batch(proj, OP_FOOTAGE, context, len(block))
        info["calls"] += 1
        if decisions is None:
            info["skipped"] = info["skipped"] or "reviewer unavailable"
            viable.extend(block)
            continue
        by_id = _decide_by_position(decisions, block, "candidate_id")
        for c in block:
            d = by_id.get(str(c.get("candidate_id")))
            if d is None:
                c["prerate"] = {"approved": True, "reason": "no decision returned"}
                viable.append(c)
                continue
            c["prerate"] = d
            if d.get("approved"):
                viable.append(c)
            else:
                info["semantic_rejected"] += 1
    # In an explicitly real-only project, never dead-end merely because a
    # subjective semantic review rejected every otherwise-usable licensed
    # candidate. Keep the best-ranked real candidate after the all-rejected
    # verdict; this still requires the LLM review and never enables synthetic
    # media.
    if not viable and kept and _real_only_project(proj):
        chosen = kept[0]
        chosen["prerate"] = {
            "approved": True,
            "reason": "real-only fallback after all semantic candidates were rejected",
            "real_source_override": True,
        }
        viable = [chosen]
        info["semantic_fallback"] = True

    approved = [c for c in viable if (c.get("prerate") or {}).get("approved")]
    info["hard_rejected"] = info["technical_rejected"] + info["semantic_rejected"]
    bump(proj, "prerated", len(kept))
    bump(proj, "prerate_approved", len(approved))
    bump(proj, "prerate_rejected", info["semantic_rejected"] + info["technical_rejected"])
    _emit(proj, "footage", kept, viable, info)
    return viable, info


def gate_audio(proj: dict, spec: dict, candidates: list[dict],
               requirements: dict | None = None) -> tuple[list[dict], dict]:
    """Rate a music/SFX/ambience shortlist before anything is downloaded."""
    requirements = requirements or {}
    category = str(spec.get("category") or "sfx")
    kind = "music" if category == "music" else ("audio" if category == "ambience"
                                                else "sfx")
    info: dict = {"technical_rejected": 0, "semantic_rejected": 0,
                  "hard_rejected": 0, "skipped": None, "calls": 0}
    if not candidates:
        return [], info
    short = _shorten(candidates, shortlist_n())
    if not enabled():
        info["skipped"] = "prerate disabled"
        return short, info
    kept, tech_rej = technical_gate(short, kind, requirements, proj)
    # Deterministic style gate before the optional LLM review. Explicit
    # profile `reject` terms are hard incompatibilities; `avoid` terms remain
    # candidates and are penalized by the ranker. This keeps the selector from
    # approving an obviously off-style asset just because its generic keyword
    # score is high.
    style_rej: list[dict] = []
    style = spec.get("style")
    if kept and style:
        from . import audio_styles as _audio_styles
        style_kept: list[dict] = []
        for c in kept:
            verdict, matches = _audio_styles.tag_verdict(c, style)
            c["style_verdict"] = {"verdict": verdict or "", "matches": matches}
            if verdict == "reject":
                c["prerate_style_reject"] = matches
                style_rej.append(c)
            else:
                style_kept.append(c)
        kept = style_kept
    tech_rej = tech_rej + style_rej
    info["technical_rejected"] = len(tech_rej)
    info["hard_rejected"] = len(tech_rej)
    if not kept:
        unmeasured = [c for c in tech_rej if not (c.get("probe") or {})]
        info["hard_rejected"] = len(tech_rej) - len(unmeasured)
        info["skipped"] = "all shortlist candidates failed the technical gate"
        return unmeasured, info
    viable: list[dict] = []
    n = batch_size()
    clean_spec = {k: spec.get(k) for k in
                  ("category", "kind", "mood", "keywords", "min_duration",
                   "max_duration", "style", "purpose", "note") if spec.get(k)}
    for i in range(0, len(kept), n):
        block = kept[i:i + n]
        context = {"entries": [{"category": category, "spec": clean_spec,
                                "candidate": _meta(c)} for c in block]}
        decisions = _run_batch(proj, OP_AUDIO, context, len(block))
        info["calls"] += 1
        if decisions is None:
            info["skipped"] = info["skipped"] or "reviewer unavailable"
            viable.extend(block)
            continue
        by_id = _decide_by_position(decisions, block, "candidate_id")
        for c in block:
            d = by_id.get(str(c.get("candidate_id")))
            if d is None:
                c["prerate"] = {"approved": True, "reason": "no decision returned"}
                viable.append(c)
                continue
            c["prerate"] = d
            if d.get("approved"):
                viable.append(c)
            else:
                info["semantic_rejected"] += 1

    # Explicit real-only projects must not dead-end on subjective audio
    # review when a technically usable licensed candidate exists. The LLM
    # review still happened; this is a bounded acquisition fallback, not a
    # synthetic/offline path.
    if not viable and kept and _real_only_project(proj):
        chosen = kept[0]
        chosen["prerate"] = {
            "approved": True,
            "reason": "real-only audio fallback after all semantic candidates were rejected",
            "real_source_override": True,
        }
        viable = [chosen]
        info["semantic_fallback"] = True

    approved = [c for c in viable if (c.get("prerate") or {}).get("approved")]
    info["hard_rejected"] = info["technical_rejected"] + info["semantic_rejected"]
    bump(proj, "prerated", len(kept))
    bump(proj, "prerate_approved", len(approved))
    bump(proj, "prerate_rejected", info["semantic_rejected"] + info["technical_rejected"])
    _emit(proj, category, kept, viable, info)
    return viable, info


def _emit(proj: dict, category: str, shortlist: list[dict], viable: list[dict],
          info: dict) -> None:
    saved = _counted_bytes([c for c in shortlist if c not in viable])
    if saved:
        bump(proj, "bytes_saved", saved)
    bump(proj, "downloads_avoided", len(shortlist) - len(viable))
    try:
        bus.emit("prerate_report", {
            "category": category,
            "shortlist": len(shortlist),
            "accepted": len(viable),
            "technical_rejected": info["technical_rejected"],
            "semantic_rejected": info["semantic_rejected"],
            "bytes_saved": saved,
            "skipped": info["skipped"],
        }, proj.get("id"))
    except Exception as exc:
        # The event bus is observability, never load-bearing: a UI that is
        # not listening must not be able to fail an acquisition.
        logger.debug("prerate_report event not delivered: %s", exc)


# ------------------------------------------------- helpers for the callers

def already_approved(cand: dict | None) -> bool:
    """True when this candidate carries a pre-download approval, so the
    VERIFY phase does not spend a second call re-reading the same metadata."""
    if not isinstance(cand, dict):
        return False
    d = cand.get("prerate") or {}
    return bool(d.get("approved")) and not d.get("_unverified")


def without_prerated(entries: list[dict], kind: str = "footage") -> list[dict]:
    """Drop entries whose candidate was already accepted pre-download.

    entries: [(scene, candidate, file_info)] for footage or
             [{"key","category","spec","candidate","file"}] for audio.
    """
    out = []
    for e in entries or []:
        cand = e.get("candidate") if isinstance(e, dict) else e[1]
        if already_approved(cand):
            continue
        out.append(e)
    return out


def summary(proj: dict) -> dict:
    """The counters for the UI and the run report."""
    stats = proj.get("stats") or {}
    rated = int(stats.get("prerated", 0))
    accepted = int(stats.get("prerate_approved", 0))
    return {
        "rated": rated,
        "accepted": accepted,
        "rejected": int(stats.get("prerate_rejected", 0)),
        "downloads_avoided": int(stats.get("downloads_avoided", 0)),
        "bytes_saved": int(stats.get("bytes_saved", 0)),
        "probe_rejected": int(stats.get("probe_rejected", 0)),
        "accept_rate": round(accepted / rated, 3) if rated else None,
    }
