"""Creative selection with LLM review + targeted replacement (spec §14-§16, §19-§20).

v1.1 (API efficiency): footage and audio reviews are BATCHED — one LLM
call per chunk covers ALL its scenes/assets. Per-scene calls remain only
for targeted replacements of rejected items, so the pipeline never wastes
API calls on approvals.

Raw media is never sent to the LLM — only structured metadata.
"""
from __future__ import annotations

import os
import re


import threading

from .. import logs, state, storage
from .. import config as app_config
from ..events import bus
from ..llm import LLMOperationError
from ..llm.manager import get_manager
from ..media import ffmpeg
from ..media.download import download as http_download
from ..paths import downloads_dir
from . import audio_styles
from . import normalize as norm
from . import prerate
from . import rank as rankmod
from .registry import parallel_search

logger = logs.get_logger("mcp.select")

MAX_REPLACEMENTS = 3

# ---------------------------------------------------------------- concurrency
# Footage scenes acquire in PARALLEL (config limits.download_workers).
# Two shared pieces need protection: the used-sources set (novelty-first
# picking must never hand the same clip to two scenes of one wave) and
# the project download counters (read-modify-write across threads).


class SyncSourceSet:
    """Thread-safe set of used source refs.

    Workers RESERVE a ref before downloading (add) and release it on
    failure (discard) — parallel scenes can never pick the same clip
    from the same pool wave. Quacks like a set for the ranking code.
    """

    def __init__(self, initial: set | None = None):
        self._s: set = set(initial or ())
        self._lock = threading.Lock()

    def add(self, x: str) -> None:
        with self._lock:
            self._s.add(x)

    def discard(self, x: str) -> None:
        with self._lock:
            self._s.discard(x)

    def __contains__(self, x: object) -> bool:
        with self._lock:
            return x in self._s

    def copy(self) -> set:
        with self._lock:
            return set(self._s)

    def __len__(self) -> int:
        with self._lock:
            return len(self._s)

    def __iter__(self):
        with self._lock:
            return iter(set(self._s))


_stats_lock = threading.Lock()


def _bump_download_stats(proj: dict, size_bytes: int) -> None:
    """Serialized stat bumps: parallel acquisitions must never lose
    increments, and concurrent json dumps of the project state must
    never observe a half-updated dict."""
    with _stats_lock:
        proj["stats"]["downloads"] = proj["stats"].get("downloads", 0) + 1
        proj["stats"]["downloads_bytes"] = \
            proj["stats"].get("downloads_bytes", 0) + int(size_bytes or 0)
        state.save(proj)


# ---------------------------------------------------------- remote pre-screen
#
# The single biggest waste in footage acquisition was downloading a clip and
# only THEN discovering it was 640x360 against a 1080p timeline. Measured with
# tools/probe_bench.py: reading an MP4's header costs <= 786 KB against a
# 27.9 MB clip - 37x less data - because it needs only the `moov` box, never
# `mdat`.
#
# So the resolution gate runs against the REMOTE header first, and only
# candidates that can actually pass are ever downloaded.

# Per-host concurrency ceiling.
#
# Concurrency has to be budgeted per DOMAIN, not globally: N workers all
# hammering one stock site get rate-limited long before N workers spread over
# N sites do, and a 429 costs a full backoff cycle. Capping each host lets the
# global worker count rise without any one site seeing a burst.
#
# Sizing follows Little's Law (concurrency = throughput x latency). Clip
# downloads are latency-bound, not CPU-bound, so the ceiling is politeness and
# our own connection pool - not cores. 3 per host keeps a single site at a
# polite rate while 4+ distinct hosts still saturate the link.
PER_HOST_CONCURRENCY = 3
_HOST_SEMS: dict[str, threading.Semaphore] = {}
_HOST_SEM_LOCK = threading.Lock()


def _host_sem(url: str) -> threading.Semaphore:
    from urllib.parse import urlparse
    try:
        host = (urlparse(url).netloc or "_").lower()
    except Exception:
        host = "_"
    with _HOST_SEM_LOCK:
        sem = _HOST_SEMS.get(host)
        if sem is None:
            sem = threading.Semaphore(PER_HOST_CONCURRENCY)
            _HOST_SEMS[host] = sem
        return sem


PROBE_PRESCREEN_TOP_K = 6    # candidates to pre-screen per scene
PROBE_WORKERS = 6            # header probes are latency-bound, not bandwidth-bound

# ------------------------------------------------- probe cache
#
# Delegates to prerate, which owns the persistent probe cache. Two separate
# in-memory caches meant a URL probed on one path was probed AGAIN on the
# other - a wasted mobile round trip per candidate, twice.

PROBE_CACHE_TTL_S = prerate.PROBE_CACHE_TTL_S


def probe_cache_flush() -> None:
    """Persist pending probe results. Called at the end of a run."""
    prerate.probe_cache_flush()


def _probe_cached(url: str) -> dict | None:
    return prerate._probe_cached(url)


# ------------------------------------------------- size gate (item 3)
#
# probe_remote already reads Content-Length into `size_bytes`, but nothing
# ever gated on it: the only consumers were download statistics. So an HTML
# error page masquerading as a video, or a clip far over the size budget,
# was downloaded in full before anyone noticed. The bytes are already in
# hand from the same range request, so the gate costs nothing.
PROBE_MIN_BYTES = 64 * 1024          # below this is an error page, not a clip


def _size_gate(info: dict | None, max_bytes: int | None) -> str | None:
    """Return a rejection reason, or None if the size is plausible."""
    if not info:
        return None
    try:
        n = int(float(info.get("size_bytes") or 0))
    except (TypeError, ValueError):
        return None
    if n <= 0:
        return None                  # unknown: do not reject on silence
    if n < PROBE_MIN_BYTES:
        return f"object is only {n} bytes (error page, not media)"
    if max_bytes and n > max_bytes:
        return f"object is {n} bytes, over the {max_bytes} byte budget"
    return None


def prescreen_resolution(candidates: list[dict], min_w: int, min_h: int,
                         top_k: int = PROBE_PRESCREEN_TOP_K,
                         workers: int = PROBE_WORKERS,
                         max_bytes: int | None = None) -> tuple[list[dict], int]:
    """Re-order/drop candidates using remote headers. Returns (kept, dropped).

    A candidate is dropped ONLY on a definite measurement that fails.
    probe_remote returns None for a host with no range support, a non-MP4
    container, or a network error - those are KEPT, because guessing "too
    small" from silence would throw away usable footage. The post-download
    gate still catches them.

    `max_bytes` additionally enables the size gate: the probe already carries
    Content-Length, so rejecting an error page or an oversized object costs no
    extra request.
    """
    if not candidates or not (min_w or min_h):
        return list(candidates), 0
    head = candidates[:max(1, top_k)]
    tail = candidates[max(1, top_k):]
    urls = [str(c.get("direct_url") or "") for c in head]
    infos: list[dict | None] = [None] * len(head)
    if workers > 1 and len(head) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(workers, len(head))) as pool:
            for i, info in enumerate(pool.map(
                    lambda u: _probe_cached(u) if u else None, urls)):
                infos[i] = info
    else:
        infos = [_probe_cached(u) if u else None for u in urls]

    kept: list[dict] = []
    dropped = 0
    for cand, info in zip(head, infos):
        if info and info.get("width") and info.get("height"):
            if (min_w and info["width"] < min_w) or \
                    (min_h and info["height"] < min_h):
                dropped += 1
                logger.debug("pre-screen dropped %s: %sx%s below %sx%s",
                             cand.get("candidate_id"), info["width"],
                             info["height"], min_w, min_h)
                continue
        reason = _size_gate(info, max_bytes)
        if reason:
            dropped += 1
            logger.debug("size gate dropped %s: %s",
                         cand.get("candidate_id"), reason)
            continue
        kept.append(cand)      # passes, or unknown -> still worth a download
    return kept + tail, dropped


# ---------------------------------------------------------------- acquisition (no review)

def _default_source_floor(aspect: float | None = None) -> tuple[int, int]:
    """Configured source floor, oriented to the requested aspect."""
    cfg = app_config.load().get("video") or {}
    w = int(cfg.get("source_min_width") or 1280)
    h = int(cfg.get("source_min_height") or 720)
    try:
        vertical = float(aspect or (16 / 9)) < 1.0
    except (TypeError, ValueError):
        vertical = False
    return (h, w) if vertical else (w, h)


def acquire_footage_candidate(proj: dict, scene: dict, opts: dict | None = None,
                              used_sources: set[str] | None = None,
                              last_source: str | None = None,
                              queries: list[str] | None = None,
                              exclude: list[str] | None = None,
                              widen: bool = False,
                              exclude_ids: set[str] | None = None) -> tuple[dict, dict, dict]:
    """Search → normalize → dedupe → filter → rank → download (NO review).
    Returns (candidate, file_info, stats). Raises when nothing downloadable.

    `exclude_ids` — previously-rejected candidate ids: reviewing the same
    candidate again would be a wasted API call AND a wasted download.
    """
    opts = opts or {}
    project_id = proj["id"]
    explicit_queries = queries is not None
    queries = queries or _scene_queries(scene, exclude=exclude)
    exclude_ids = exclude_ids or set()
    floor_w, floor_h = _default_source_floor(opts.get("aspect"))
    requirements = {
        "min_duration": float(scene.get("min_duration") or 3),
        "max_duration": float(scene.get("max_duration") or 30),
        "min_width": opts.get("min_width") or floor_w,
        "min_height": opts.get("min_height") or floor_h,
        "aspect": opts.get("aspect"), "aspect_tolerance": 0.35,
        "video_style": scene.get("style") or opts.get("style") or "",
    }
    stats = {"searched": 0, "candidates": 0, "after_dedup": 0, "after_filter": 0,
             "rejections": 0, "downloads": 0}
    for attempt in range(MAX_REPLACEMENTS + 1):
        if not explicit_queries:
            # rotate the keyword emphasis per retry — the merged search
            # blob's first-8 window changes, so each round searches a
            # different slice of the vocabulary instead of repeating
            queries = _scene_queries(scene, exclude=exclude, rotate=attempt)
        res = parallel_search("stock", queries, opts, project_id)
        stats["searched"] += len(res["searched"])
        # UniversalSource.find() owns long-tail web reach.
        # A second selector-level reach pass duplicated web-search traffic
        # for every scene, so it is removed from the fast acquisition path.
        candidates, _removed = norm.deduplicate(res["candidates"])
        stats["candidates"] += len(res["candidates"])
        stats["after_dedup"] += len(candidates)
        kept, _rej = norm.technical_filter(candidates, requirements)
        kept = [c for c in kept if c.get("candidate_id") not in exclude_ids]
        stats["after_filter"] += len(kept)
        bus.emit("search_summary", {
            "scene_id": scene.get("id"), "searched": len(res["searched"]),
            "candidates": len(res["candidates"]), "after_dedup": len(candidates),
            "after_filter": len(kept),
        }, project_id)
        if kept:
            # Relevance gate: a clip whose title shares no word with what the
            # scene asked for is not a match, however good its other scores.
            # A real 4-minute run paired "a frozen clock displaying 11:41"
            # with "Winter Forest Landscape" and "train tracks vanishing into
            # fog" with "Young Man Smiling into Camera in Cozy Bedroom Vlog".
            # Only applied when alternatives exist, so a thin pool still fills.
            want = " ".join([
                str(scene.get("visual_subject") or ""),
                str(scene.get("intent") or ""),
                " ".join(scene.get("keywords") or []),
            ]).lower()
            stopwords = {"the","a","an","of","in","on","at","to","and","for",
                         "with","is","as","by","from","that","this","it","showing"}
            toks = {t for t in re.split(r"[^a-z0-9]+", want)
                    if len(t) > 3 and t not in stopwords}
            if toks:
                relevant = []
                for c in kept:
                    title = str(c.get("title") or "").lower()
                    ttoks = {t for t in re.split(r"[^a-z0-9]+", title) if len(t) > 3}
                    if ttoks & toks:
                        relevant.append(c)
                if relevant:
                    kept = relevant
            # Hard-exclude clips already used elsewhere in this project. The
            # ranker only gave a novelty BONUS, so with a thin result pool the
            # same clip was re-picked: a real 4-minute run put 28 scenes on
            # only 20 distinct clips, one of them four times, and the viewer
            # sees the same shot repeat.
            used = used_sources if isinstance(used_sources, (set, frozenset)) else set()
            fresh = [c for c in kept
                     if str(c.get("candidate_id") or "") not in used]
            if fresh:
                kept = fresh
            ranked = rankmod.rank(kept, scene, used_sources, last_source, top_n=12)
            # NOVELTY-FIRST: a used clip scores -10 vs +10 for fresh ones,
            # but with a small site pool the same top clips still won and
            # repeated across scenes. Prefer any fresh candidate; reuse
            # only when the whole pool is exhausted.
            def _ref(c: dict) -> str:
                return c.get("direct_url") or c.get("candidate_id") or ""
            used_refs = used_sources or set()
            novel = [c for c in ranked if _ref(c) and _ref(c) not in used_refs]
            ordered = novel + [c for c in ranked if _ref(c) in used_refs]
            # ---- PRE-DOWNLOAD ACCEPTANCE GATE ------------------------
            # Nothing below this line fetches a byte until the gate has
            # accepted something.  It measures the remote header (real pixel
            # size, duration) and then rates the whole shortlist from
            # METADATA in ONE batched LLM call, so a clip the reviewer would
            # turn down is never downloaded at all.  The old order paid
            # 20-50 MB and ~40 s per rejection and then deleted the file.
            pre_n = len(ordered)
            ordered, gate_info = prerate.gate_footage(
                proj, scene, ordered, requirements)
            # A candidate the reviewer read and turned down must never be
            # downloaded — that is the entire point of the gate. If the whole
            # shortlist was rejected outright, the scene hunts again with
            # rotated keywords instead of settling for a known-bad clip.
            if gate_info.get("hard_rejected") and not ordered:
                stats["rejections"] += pre_n
                stats["prerate_rejected"] = \
                    stats.get("prerate_rejected", 0) + pre_n
                logger.warning("scene %s: the reviewer rejected all %d "
                               "shortlisted candidate(s); none will be "
                               "downloaded — hunting again", scene.get("id"),
                               pre_n)
                if attempt < MAX_REPLACEMENTS:
                    continue
                raise RuntimeError(
                    f"scene {scene.get('id')}: every shortlisted candidate was "
                    f"rejected before download ({pre_n} candidates)")
            _dropped = pre_n - len(ordered)
            if _dropped:
                stats["rejections"] += _dropped
                stats["prerate_rejected"] = \
                    stats.get("prerate_rejected", 0) + _dropped
                logger.info("scene %s: pre-download gate rejected %d of %d "
                            "candidate(s) before any transfer "
                            "(technical=%d semantic=%d)", scene.get("id"),
                            _dropped, pre_n,
                            gate_info.get("technical_rejected", 0),
                            gate_info.get("semantic_rejected", 0))
            if gate_info.get("skipped"):
                logger.info("scene %s: pre-download gate skipped (%s)",
                            scene.get("id"), gate_info["skipped"])
            bus.emit("prerate_footage", {
                "scene_id": scene.get("id"),
                "accepted": len(ordered), "rejected": _dropped,
                "calls": gate_info.get("calls", 0),
            }, project_id)
            last_err = "no candidate passed the pre-download gate"
            for cand in ordered:
                ref = _ref(cand)
                _reserve = getattr(used_sources, "add", None)
                if _reserve:
                    _reserve(ref)   # RESERVE before download: parallel
                                    # scenes never pick the same clip
                try:
                    file_info = _download_candidate(proj, cand, opts,
                                                     requirements)
                    stats["downloads"] += 1
                    _bump_download_stats(proj, file_info["size_bytes"])
                    return cand, file_info, stats
                except Exception as exc:
                    _release = getattr(used_sources, "discard", None)
                    if _release:
                        _release(ref)
                    last_err = str(exc)[:200]
                    logger.warning("scene %s: download of %s failed: %s",
                                   scene.get("id"), cand.get("candidate_id"), exc)
            raise RuntimeError(f"all downloads failed for scene {scene.get('id')}: {last_err}")
        # widen the technical filter and retry (bounded)
        if attempt < MAX_REPLACEMENTS:
            # Global retry budget. Per-scraper backoff cannot see several
            # scrapers failing at once, which is the realistic outage mode;
            # without this every scene widens every scraper simultaneously.
            from . import healer as _healer
            if not _healer.retry_budget_allow():
                logger.warning("scene %s: global retry budget exhausted; "
                               "not widening", scene.get("id"))
                # MUST raise, not break: `break` leaves the retry loop and the
                # function body ends here, so the caller received None from a
                # function typed `-> tuple[dict, dict, dict]`. Both call sites
                # unpack three names, so that surfaced as "cannot unpack
                # non-iterable NoneType" — in stages.py it was swallowed into a
                # meaningless per-scene failure, in select.py it killed the
                # stage outright. Raise so the documented contract holds and
                # the log names the actual cause.
                raise RuntimeError(
                    f"no usable stock candidates for scene {scene.get('id')}: "
                    f"global retry budget exhausted")
            # Do NOT degrade the spec. The plan fixed the resolution floor from
            # the transcript, and halving it here is exactly how a 1080p project
            # silently shipped 360p clips. The retry budget is spent rotating
            # the query vocabulary across hosts instead: the pipeline hunts
            # until it finds what it asked for, or reports the slot unfilled.
            logger.warning("scene %s: nothing met the spec; rotating queries "
                           "(spec held at %sx%s)", scene.get("id"),
                           requirements["min_width"], requirements["min_height"])
            # duration bounds widen too: the timeline TRIMS long clips to the
            # scene span anyway, so a longer candidate is always usable — a
            # strict max_duration here just wastes a fallback
            requirements["max_duration"] = min(120.0,
                                               requirements["max_duration"] * 2 + 4)
            requirements["min_duration"] = max(1.0,
                                               requirements["min_duration"] / 2)
            continue
        raise RuntimeError(f"no usable stock candidates for scene {scene.get('id')}")


def acquire_footage(proj: dict, scene: dict, opts: dict | None = None,
                    used_sources: set[str] | None = None,
                    last_source: str | None = None,
                    review_rounds: int = 0) -> dict:
    """Acquire footage using the PRE-DOWNLOAD gate only.

    There is deliberately no post-download semantic review path anymore.
    The candidate is technically filtered, style-screened, ranked and
    prerated before bytes are fetched. Network/download failure simply moves
    to the next already-accepted candidate or a fresh search wave.
    """
    opts = opts or {}
    cand, file_info, stats = acquire_footage_candidate(
        proj, scene, opts, used_sources=used_sources, last_source=last_source)
    return {"candidate": cand, "file": file_info["path"], "stats": stats,
            "attempts": 1, "prerated": bool(prerate.already_approved(cand)),
            "accepted_without_review": True}

# ---------------------------------------------------------------- review gating
#
# The LLM is consulted only when it can change a decision.
#   1. unambiguous ranking (rank_score >= gate) → auto-approve, counted.
#   2. everything else → batched LLM review (one call per chunk).

def _gate_score(proj: dict) -> float:
    from app import config as app_config
    return float(app_config.load().get("quality", {}).get("review_gate_score", 88.0))


def _auto_approve_footage(proj: dict, entries: list[dict]) -> dict[str, dict] | None:
    """Return {scene_id: decision} for entries the LLM would not improve;
    None when the LLM should be consulted for at least one entry."""
    gate = _gate_score(proj)
    out: dict[str, dict] = {}
    for entry in entries:
        sc = entry.get("scene") if isinstance(entry, dict) else entry[0]
        cand = entry.get("candidate") if isinstance(entry, dict) else entry[1]
        score = float(cand.get("rank_score") or 0)
        if score >= gate:
            out[str(sc.get("id"))] = {
                "approved": True, "reason": f"auto-approved (rank {score:.0f})"}
    if len(out) == len(entries) and entries:
        return out
    return None


def _count_saved(proj: dict, n: int, kind: str, persist: bool = True) -> None:
    proj["stats"]["llm_calls_saved"] = proj["stats"].get("llm_calls_saved", 0) + n
    proj["stats"]["saved_details"] = proj["stats"].get("saved_details", {})
    proj["stats"]["saved_details"][kind] = \
        proj["stats"]["saved_details"].get(kind, 0) + n
    if persist:
        state.save(proj)


# ---------------------------------------------------------------- batched reviews

def review_footage_batch(proj: dict, entries: list[dict], persist: bool = True) -> dict[str, dict]:
    """ONE LLM call reviews all scenes of a chunk.
    entries: [{scene, candidate, file}]. Returns {scene_id: decision}.

    A candidate the pre-download gate already accepted is NOT sent again:
    the reviewer read exactly this metadata before the clip was fetched and
    said yes, so a second call on identical context is pure waste. Those
    entries are answered from the recorded decision and counted as saved.
    """
    if not entries:
        return {}

    def _norm(entry):
        """entries may be (scene, candidate, file) tuples or dicts."""
        if isinstance(entry, dict):
            return entry.get("scene") or {}, entry.get("candidate") or {}
        return entry[0], entry[1]

    # ---- pre-rated entries are settled before any call is made ----
    # NOTE: the manager is deliberately NOT constructed up front any more.
    # Acquiring it here meant an all-prerated chunk still touched the LLM
    # layer (and, with no provider configured, still raised) even though
    # there was nothing left to ask.
    pre_decisions: dict[str, dict] = {}
    fresh: list = []
    for e in entries:
        sc, cand = _norm(e)
        if prerate.already_approved(cand):
            pre_decisions[str(sc.get("id"))] = {
                "approved": True,
                "reason": (cand.get("prerate") or {}).get("reason")
                          or "accepted by the pre-download gate",
                "prerated": True,
            }
        else:
            fresh.append(e)
    if pre_decisions:
        _count_saved(proj, 1, "footage_batch_prerated", persist=persist)
    if not fresh:
        return pre_decisions
    entries = fresh

    normalized = [_norm(e) for e in entries]

    # confidence gate: unambiguous entries never cost an LLM call
    auto = _auto_approve_footage(proj, entries)
    if auto is not None and len(auto) == len(entries):
        _count_saved(proj, 1, "footage_batch_confident", persist=persist)
        return {**pre_decisions, **auto}

    context = {"entries": [
        {"scene": {k: sc.get(k) for k in ("id", "index", "intent", "visual_subject",
                                          "keywords", "style")},
         "candidate": _candidate_meta(cand)}
        for sc, cand in normalized
    ]}
    try:
        value, meta = get_manager().run_operation(
            "footage_review_batch", context, project_id=proj["id"],
            provider_ids=_project_providers(proj))
    except LLMOperationError as exc:
        logger.error("batch footage review failed (%s); auto-approving", exc)
        return {**pre_decisions,
                **{str(sc.get("id")): {"approved": True, "reason": "reviewer unavailable"}
                   for sc, _c in normalized}}
    _bump_stats(proj, meta, persist=persist)
    out: dict[str, dict] = {}
    decisions = value.get("decisions", []) or []
    for i, decision in enumerate(decisions):
        sid = decision.get("scene_id")
        if not sid:
            # Recover from position: entries were sent in order, so the i-th
            # decision answers the i-th entry. Without this the model's
            # (correct) verdicts were filed under the literal key "None".
            if i < len(normalized):
                sid = normalized[i][0].get("id")
                cid = normalized[i][1].get("candidate_id")
                if cid and not decision.get("candidate_id"):
                    decision = {**decision, "candidate_id": cid}
        if not sid:
            continue
        out[str(sid)] = decision
    # any entry the model forgot → safe default approve
    for sc, _c in normalized:
        out.setdefault(str(sc.get("id")), {"approved": True, "reason": "no decision"})
    out.update(pre_decisions)   # pre-rated verdicts are authoritative
    return out


def review_audio_batch(proj: dict, entries: list[dict], persist: bool = True) -> dict[str, dict]:
    """ONE LLM call reviews all audio assets of a chunk.
    entries: [{key, category, spec, candidate, file}]. Returns {key: decision}.

    Assets the pre-download gate already accepted are answered from the
    recorded decision instead of being sent again — same metadata, same
    context, so a second call could only repeat itself.
    """
    if not entries:
        return {}
    pre_decisions: dict[str, dict] = {}
    fresh: list[dict] = []
    for e in entries:
        if prerate.already_approved(e.get("candidate")):
            pre_decisions[e["key"]] = {
                "approved": True,
                "reason": (e["candidate"].get("prerate") or {}).get("reason")
                          or "accepted by the pre-download gate",
                "prerated": True,
            }
        else:
            fresh.append(e)
    if pre_decisions:
        _count_saved(proj, 1, "audio_batch_prerated", persist=persist)
    if not fresh:
        return pre_decisions
    entries = fresh
    context = {"entries": [
        {"category": e["category"], "spec": e["spec"],
         "candidate": _candidate_meta(e["candidate"])}
        for e in entries
    ]}
    try:
        value, meta = get_manager().run_operation(
            "audio_review_batch", context, project_id=proj["id"],
            provider_ids=_project_providers(proj))
    except LLMOperationError as exc:
        logger.error("batch audio review failed (%s); auto-approving", exc)
        return {**pre_decisions,
                **{e["key"]: {"approved": True, "reason": "reviewer unavailable"}
                   for e in entries}}
    _bump_stats(proj, meta, persist=persist)
    out: dict[str, dict] = {}
    for decision in value.get("decisions", []):
        for e in entries:
            if e["candidate"].get("candidate_id") == decision.get("candidate_id"):
                out[e["key"]] = decision
                break
    for e in entries:
        out.setdefault(e["key"], {"approved": True, "reason": "no decision"})
    out.update(pre_decisions)   # pre-rated verdicts are authoritative
    return out


# ---------------------------------------------------------------- audio acquisition

# canonical SFX vocabulary: the LLM invents poetic kind names
# ("bioluminescent shimmer", "wave crash and retreat") that match NOTHING
# in real libraries → every acquisition failed → silent videos. Map any
# freeform kind to the closest real searchable vocabulary by tag overlap.
SFX_VOCAB: dict[str, list[str]] = {
    "whoosh": ["whoosh", "transition", "swoosh", "wind", "movement",
               "swish", "pass", "sweep", "wave", "waves", "ocean", "surf",
               "water", "breeze", "air", "wash", "rolling", "flow"],
    "boom": ["boom", "explosion", "impact", "crash", "bass", "thunder",
             "rumble", "earthquake", "slam", "hit", "storm", "crack"],
    "ding": ["ding", "chime", "bell", "notification", "sparkle", "bright",
             "ping", "shimmer", "twinkle", "creature", "glow"],
    "riser": ["riser", "buildup", "tension", "climax", "suspense", "launch",
              "surge", "swell", "swells", "rise", "rising"],
    "pulse": ["pulse", "heartbeat", "rhythm", "techno", "ticking", "throb",
              "beat", "bioluminescent"],
    "ambience": ["ambience", "room tone", "background", "air", "atmosphere",
                 "noise", "city", "traffic", "underwater", "bubbles",
                 "current", "water", "rain", "forest", "night", "drone",
                 "hum", "crowd", "street", "ocean", "wind", "soft", "low",
                 "continuous", "distant", "bed", "tone"],
}

# music moods: the LLM sends poetic sentences ("Deep, cinematic ambient
# with slow swells; evokes ancient ocean mystery…") — real music
# libraries index SIMPLE moods only. Map sentences to the closest one.
MOOD_VOCAB: dict[str, list[str]] = {
    "calm": ["calm", "peaceful", "gentle", "soft", "slow", "ambient",
             "relax", "dream", "warm", "ocean", "water", "nature", "flow",
             "flowing", "smooth", "minimal"],
    "epic": ["epic", "dramatic", "powerful", "grand", "vast", "mystery",
             "ancient", "deep", "cinematic", "orchestra", "rise", "swell",
             "swells", "majestic", "big"],
    "upbeat": ["upbeat", "happy", "energetic", "fast", "bright", "playful",
               "joy", "lively"],
    "mysterious": ["mysterious", "dark", "tense", "suspense", "noir",
                   "eerie", "haunting"],
    "warm": ["warm", "acoustic", "cozy", "mellow", "heartfelt"],
}


def _sfx_fallback_queries(spec: dict) -> list[str]:
    """Map a freeform LLM kind to the closest searchable SFX vocabulary."""
    text = ((spec.get("kind") or spec.get("mood") or "") + " " +
            " ".join(spec.get("keywords") or [])).lower()
    best, best_score = "whoosh", 0  # bugscan:allow COLLAPSE_DEFAULT - the literal kind at L529 is searched first, so the cache key stays distinct
    for name, tags in SFX_VOCAB.items():
        score = sum(1 for t in tags if t in text)
        if score > best_score:
            best, best_score = name, score
    # The literal kind MUST be tried first. When nothing matched a tag every
    # kind fell through to the "whoosh" default, so a 4-minute video planned
    # 17 effects across creak/whisper/heartbeat/breath/door but resolved only
    # TWO audio files - the effects audibly repeated. Searching the kind itself
    # keeps them distinct, with the canonical term as the fallback.
    kind = (spec.get("kind") or "").strip().lower().replace("_", " ")
    out: list[str] = []
    if kind:
        out.append(kind)
    out.append(best)
    out += [t for t in SFX_VOCAB[best] if t in text][:2]
    seen: set[str] = set()
    return [q for q in out if q and not (q in seen or seen.add(q))]


def _simple_mood(text: str) -> str:
    """Map a poetic mood sentence to a simple searchable music mood.

    When nothing matched, this returned "calm" for EVERY unmatched mood - the
    same collapse that made all sound effects resolve to one file. The result
    is used as the per-mood track cache key, so distinct moods collided onto a
    single shared track: a real run planned "dark ambient" but cached it under
    "calm". Preserve a normalised form of the input instead, so different moods
    stay different; "calm" is only correct when the text actually says calm.
    """
    low = (text or "").lower().strip()
    best, best_score = "", 0
    for mood, tags in MOOD_VOCAB.items():
        score = sum(1 for t in tags if t in low)
        if score > best_score:
            best, best_score = mood, score
    if best_score > 0:
        return best
    if not low:
        return "calm"
    # nothing matched: keep the mood's own leading words as a stable key
    words = [w for w in re.split(r"[^a-z0-9]+", low) if len(w) > 2]
    return " ".join(words[:2]) or "calm"


def acquire_audio(proj: dict, spec: dict, opts: dict | None = None,
                  used_sources: set[str] | None = None,
                  skip_review: bool = False) -> dict:
    """Search→select→[review] for one audio asset (sfx/music/ambience).

    Review is BOUNDED: after MAX_REPLACEMENTS reviewed rejections the
    best-ranked remaining candidate is accepted deterministically —
    ranking + technical filters already guarantee quality, and silence
    is never better than a slightly imperfect bed (music/SFX are
    optional layers; narration is primary)."""
    opts = opts or {}
    project_id = proj["id"]
    category = spec["category"]
    search_category = "music" if category == "music" else "sfx"
    # CANONICAL SEARCH QUERIES ONLY — the LLM's poetic mood/kind sentences
    # ("Deep, cinematic ambient with slow swells; evokes ancient ocean
    # mystery…") match nothing in real libraries and poison the merged
    # search blob's 8-token window. Simple vocabulary is what sites index.
    spec_text = ((spec.get("mood") or spec.get("kind") or "") + " " +
                 " ".join(spec.get("keywords") or []))
    # Style drives what we search for. The ladders used to be hardcoded to
    # [[mood], ["cinematic"], ["calm"]] / [..., ["whoosh"]], so when the first
    # rung came up empty a horror narration video went off and searched for
    # calm ambient, and a motivational one settled for a generic whoosh.
    style = spec.get("style") or ""
    if category == "music":
        mood = _simple_mood(spec_text)
        # single-word queries: site tags are "epic", not "epic music"
        ladder = audio_styles.music_ladder(style, mood)
    elif category == "ambience":
        ladder = audio_styles.ambience_ladder(style)
    else:
        fb = _sfx_fallback_queries(spec)
        ladder = audio_styles.sfx_ladder(style, fb)
    requirements = {
        "min_duration": float(spec.get("min_duration") or 2),
        "max_duration": float(spec.get("max_duration") or 600),
        # style-aware rejection happens here, before anything is downloaded
        "audio_style": style,
    }
    stats = {"searched": 0, "candidates": 0, "rejections": 0}
    attempts = 0
    rejected_ids: set[str] = set()
    while True:
        attempts += 1
        queries = ladder[min(attempts - 1, len(ladder) - 1)]
        res = parallel_search(search_category, queries, opts, project_id)
        stats["searched"] += len(res["searched"])
        candidates, _removed = norm.deduplicate(res["candidates"])
        stats["candidates"] += len(candidates)
        kept, _rej = norm.technical_filter(candidates, requirements)
        # never re-review a candidate the reviewer already rejected —
        # that would be the same wasted LLM call on the same metadata
        kept = [c for c in kept if c.get("candidate_id") not in rejected_ids]
        if not kept:
            if attempts <= 2:
                continue
            raise RuntimeError(f"no {category} candidates for spec {spec.get('mood') or spec.get('kind')}")
        scene_like = {"keywords": spec.get("keywords") or [spec.get("mood") or spec.get("kind") or ""],
                      "visual_subject": spec.get("mood") or spec.get("kind") or "",
                      "style": spec.get("style") or "",
                      # Carry the spec's real duration bounds into the ranker.
                      # rank.score_candidate is the FOOTAGE model: with these
                      # absent it defaults to lo=3/hi=20 seconds and applies the
                      # "long clip penalty" to every real song. Measured on an
                      # "epic cinematic" query: a 15s snippet scored 73.0 while a
                      # 180s track scored 54.8, so the bed was systematically
                      # chosen too short to cover a chapter.
                      "min_duration": requirements["min_duration"],
                      "max_duration": requirements["max_duration"],
                      # category + kind let the ranker apply the AUDIO model
                      # (bed suitability, sample rate, bitrate) instead of
                      # scoring a song on its pixel width. Without these the
                      # ranker has no way to know it is looking at audio.
                      "category": category,
                      "kind": spec.get("kind") or "",
                      "mood": spec.get("mood") or ""}
        ranked = rankmod.rank(kept, scene_like, used_sources, top_n=8)
        # ---- PRE-DOWNLOAD ACCEPTANCE GATE (music / SFX / ambience) ----
        # The whole shortlist is rated from metadata in ONE batched call
        # BEFORE anything is fetched.  This is the change that matters most
        # for audio: a rejected music bed used to be a multi-megabyte
        # download that was deleted one second later, and an SFX rejected on
        # its title cost a full round trip for nothing.
        viable, gate_info = prerate.gate_audio(proj, spec, ranked, requirements)
        _gate_rej = len(ranked) - len(viable)
        if _gate_rej:
            stats["rejections"] += _gate_rej
            for c in ranked:
                if c.get("candidate_id") and not any(
                        v.get("candidate_id") == c.get("candidate_id")
                        for v in viable):
                    rejected_ids.add(c.get("candidate_id"))
            logger.info("%s: pre-download gate rejected %d of %d candidate(s) "
                        "before any transfer (technical=%d semantic=%d)",
                        category, _gate_rej, len(ranked),
                        gate_info.get("technical_rejected", 0),
                        gate_info.get("semantic_rejected", 0))
        bus.emit("prerate_audio", {
            "category": category, "spec": spec.get("mood") or spec.get("kind"),
            "accepted": len(viable), "rejected": _gate_rej,
            "calls": gate_info.get("calls", 0),
        }, project_id)
        if not viable:
            if attempts <= 2:
                logger.warning("%s: pre-download gate rejected the whole pool; "
                               "widening the query ladder", category)
                continue
            raise RuntimeError(
                f"no {category} candidate survived the pre-download gate for "
                f"spec {spec.get('mood') or spec.get('kind')}")
        # download the first ACCEPTED candidate, falling through to the next
        # accepted one only if the transfer itself fails.  A rejected
        # candidate is never fetched at all.
        file_info = None
        last_exc: Exception | None = None
        for cand in viable:
            try:
                file_info = _download_candidate(proj, cand, opts)
                break
            except Exception as exc:
                last_exc = exc
                logger.warning("%s download of %s failed (%s); trying the next "
                               "accepted candidate", category,
                               cand.get("candidate_id"), str(exc)[:120])
        if file_info is None:
            if attempts <= 2:
                logger.warning("audio download failed (%s); retrying", last_exc)
                continue
            raise RuntimeError(
                f"every accepted {category} candidate failed to download: "
                f"{last_exc}") from last_exc
        _bump_download_stats(proj, file_info["size_bytes"])
        # The reviewer already read this candidate's metadata and said yes —
        # asking again is the same call on the same context.
        if prerate.already_approved(cand):
            _count_saved(proj, 1, "audio_prerated")
            bus.emit("audio_selected", {
                "category": category, "candidate_id": cand.get("candidate_id"),
                "source": cand.get("source"), "title": cand.get("title"),
                "prerated": True,
            }, project_id)
            return {"candidate": cand, "file": file_info["path"],
                    "cache_url": file_info.get("cache_url"), "stats": stats,
                    "attempts": attempts, "reviewed": True, "prerated": True}
        if skip_review or attempts > MAX_REPLACEMENTS:
            # bounded review: the reviewer already rejected the pool's
            # best candidates; accept this one deterministically (and
            # count the saved call honestly) instead of silencing the layer
            if attempts > MAX_REPLACEMENTS and not skip_review:
                proj["stats"]["llm_calls_saved"] = \
                    proj["stats"].get("llm_calls_saved", 0) + 1
                proj["stats"]["saved_details"] = proj["stats"].get("saved_details", {})
                proj["stats"]["saved_details"]["audio_review_exhausted"] = \
                    proj["stats"]["saved_details"].get("audio_review_exhausted", 0) + 1
                state.save(proj)
            return {"candidate": cand, "file": file_info["path"],
                    "cache_url": file_info.get("cache_url"), "stats": stats,
                    "attempts": attempts, "reviewed": False,
                    "accepted_without_review": attempts > MAX_REPLACEMENTS}
        decision = _review(proj, "audio_review", {
            "spec": spec,
            "candidate": {k: cand.get(k) for k in ("candidate_id", "source", "title",
                                                   "keywords", "tags", "duration", "author")},
        })
        if decision.get("approved"):
            bus.emit("audio_selected", {
                "category": category, "candidate_id": cand.get("candidate_id"),
                "source": cand.get("source"), "title": cand.get("title"),
            }, project_id)
            return {"candidate": cand, "file": file_info["path"],
                    "cache_url": file_info.get("cache_url"), "stats": stats,
                    "attempts": attempts, "reviewed": True}
        stats["rejections"] += 1
        rejected_ids.add(cand.get("candidate_id", ""))   # never re-review it
        proj["stats"]["rejected_assets"] += 1
        state.save(proj)
        storage.delete_rejected_asset(
            proj, file_info["path"], "rejected",
            cache_url=file_info.get("cache_url"))
        bus.emit("footage_rejected", {
            "kind": category, "candidate_id": cand.get("candidate_id"),
            "reason": decision.get("reason") or "rejected",
        }, project_id)
    # Unreachable: every path out of the loop above returns or raises.  Stated
    # explicitly because the function is annotated `-> dict`, and an implicit
    # `return None` here would reach callers that unpack `got["file"]` and
    # fail with "NoneType is not subscriptable" instead of naming the cause.
    raise RuntimeError(
        f"no {category} asset could be resolved for spec "
        f"{spec.get('mood') or spec.get('kind')} after {attempts} attempt(s)")


# ---------------------------------------------------------------- internals

def _project_providers(proj: dict) -> list[str] | None:
    """The project's LLM provider selection (None = all enabled)."""
    sel = (proj.get("inputs") or {}).get("llm_providers")
    if isinstance(sel, list) and sel:
        return [str(x) for x in sel]
    return None


def _candidate_meta(cand: dict) -> dict:
    return {k: cand.get(k) for k in ("candidate_id", "source", "title",
                                     "keywords", "tags", "duration",
                                     "width", "height", "author", "license")}


def _bump_stats(proj: dict, meta: dict, persist: bool = True) -> None:
    if meta.get("cached"):
        return   # cache hits cost nothing — do not inflate the counters
    proj["stats"]["api_calls"] += 1
    proj["stats"]["tokens_in"] += meta.get("tokens_in", 0)
    proj["stats"]["tokens_out"] += meta.get("tokens_out", 0)
    if meta.get("fallbacks"):
        proj["stats"]["api_fallbacks"] += meta["fallbacks"]
    if persist:
        state.save(proj)


def _scene_queries(scene: dict, exclude: list[str] | None = None,
                   rotate: int = 0) -> list[str]:
    """Build compact, style-aware search queries for stock footage.

    One primary query is used on the fast path. Style vocabulary is added
    deterministically so horror searches stay horror, motivation stays
    motivational, etc.; retries rotate the content words rather than making
    a large matrix of network requests.
    """
    STYLE_TERMS = {
        "horror": "dark eerie cinematic",
        "motivation": "motivational inspiring cinematic",
        "cinematic": "cinematic dramatic",
        "documentary": "documentary real",
        "tech": "technology digital futuristic",
        "nature": "nature cinematic",
        "vlog": "lifestyle travel",
        "moody": "dark moody atmospheric",
    }
    kws = [str(k).strip() for k in (scene.get("keywords") or []) if str(k).strip()]
    if exclude:
        ex={str(e).lower() for e in exclude}
        kws=[k for k in kws if k.lower() not in ex]
    if rotate:
        r=rotate % max(1,len(kws))
        kws=kws[r:]+kws[:r]
    style=str(scene.get("style") or "").strip().lower()
    aliases={"scary":"horror","spooky":"horror","thriller":"horror",
             "inspiring":"motivation","motivational":"motivation",
             "futuristic":"tech","travel":"nature","dark":"moody"}
    sk=style if style in STYLE_TERMS else next((v for k,v in aliases.items() if k in style), "")
    style_blob=STYLE_TERMS.get(sk, "")
    subject=str(scene.get("visual_subject") or "").strip()
    primary=" ".join(x for x in (subject, " ".join(kws[:3]), style_blob) if x)
    secondary=" ".join(x for x in (" ".join(kws[3:6]), style_blob) if x)
    return [q for q in (primary, subject, secondary) if q.strip()]


def _review(proj: dict, op_id: str, context: dict) -> dict:
    manager = get_manager()
    try:
        value, meta = manager.run_operation(op_id, context, project_id=proj["id"],
                                            provider_ids=_project_providers(proj))
    except LLMOperationError as exc:
        logger.error("review op %s failed: %s", op_id, exc)
        if op_id == "footage_review":
            return {"approved": True, "reason": "reviewer unavailable — auto-approved"}
        return {"approved": True, "issues": [], "notes": "reviewer unavailable"}
    _bump_stats(proj, meta)
    return value



# Hosts whose candidate URLs are watch/player PAGES, not media files. A plain
# GET on these returns HTML -- measured: a youtube.com/watch?v= candidate
# answered 200 text/html, and the pipeline saved that as the asset until
# ffprobe rejected it with "moov atom not found". yt-dlp resolves the real
# stream; requests cannot.
_PAGE_URL_HOSTS = (
    "youtube.com", "youtu.be", "soundcloud.com", "bandcamp.com",
    "mixkit.co", "freesound.org", "vimeo.com", "dailymotion.com",
    "tiktok.com", "bilibili.com", "nicovideo.jp",
)


def _needs_ytdlp(url: str) -> bool:
    """True when `url` is a page that must be resolved by yt-dlp."""
    low = (url or "").lower()
    if any(h in low for h in _PAGE_URL_HOSTS):
        return True
    # a direct media file has a recognisable extension; a page URL does not
    path = low.split("?", 1)[0]
    return not path.endswith((".mp4", ".webm", ".mkv", ".mov", ".m4v",
                             ".mp3", ".ogg", ".oga", ".wav", ".flac",
                             ".m4a", ".opus", ".ogv"))


def _ytdlp_download(url: str, dest: str, opts: dict,
                    cand_kind: str | None = None) -> dict:
    """Fetch a page-URL candidate through yt-dlp instead of plain HTTP."""
    from .universal_source import UniversalSource
    import os as _os
    eng = UniversalSource(timeout=int(opts.get("download_timeout_s", 300)))
    dest_dir = _os.path.dirname(dest) or "."
    # kind drives yt-dlp's format selection: "video" pulls bestvideo+audio,
    # anything else pulls bestaudio only. Hardcoding "video" here made an SFX
    # or music candidate download a full 1080p video.
    # cand_kind arrives as a registry CATEGORY ("stock"/"sfx"/"music"), not a
    # media kind. acquire() branches on `kind == "video"`, so passing "stock"
    # straight through selected `bestaudio/best` and silently skipped the
    # audio-only rejection gate -- which is how opus-only files reached the
    # timeline and killed the draft stage. Map category -> media kind.
    _cat = str(cand_kind or "video").lower()
    kind = "audio" if _cat in ("sfx", "music", "ambience", "audio") else "video"
    path = eng.acquire({"url": url, "source": "url", "kind": kind,
                        "title": "", "origin": ""},
                       dest_dir,
                       max_height=int(opts.get("max_height") or 1080),
                       max_bytes=int(opts.get("max_download_mb", 400))
                       * 1024 * 1024,
                       max_seconds=opts.get("max_duration_s"))
    if not path or not _os.path.exists(path):
        raise RuntimeError(f"yt-dlp could not download {url}")
    # UniversalSource names the file itself; move it to the candidate's
    # expected path so the caller's bookkeeping still holds.
    if _os.path.abspath(path) != _os.path.abspath(dest):
        _os.replace(path, dest)
    from ..media import ffmpeg as _ff
    if opts.get("verify_downloads", True):
        _ff.validate_media(str(dest))
    if cand_kind in ("sfx", "music", "ambience", "audio") and opts.get("verify_audio", True):
        _aq = _ff.verify_audio_asset(
            str(dest), analyse_seconds=float(opts.get("verify_audio_seconds") or 5.0))
        if not _aq.get("ok"):
            try:
                _os.remove(str(dest))
            except OSError:
                pass
            raise RuntimeError("downloaded audio failed playback check: "
                               + "; ".join(_aq.get("reasons") or ["unknown"]))
    return {"path": str(dest), "size_bytes": _os.path.getsize(dest)}


def _download_candidate(proj: dict, cand: dict, opts: dict | None = None,
                        requirements: dict | None = None) -> dict:
    opts = opts or {}
    import time as _time
    _t0 = _time.time()
    dest_dir = downloads_dir(proj["id"])
    ext = _extension_for(cand)
    dest = dest_dir / f"{cand['candidate_id']}{ext}"
    scraper_id = cand.get("scraper_id")
    from .registry import get
    scraper = get(scraper_id)
    if scraper is not None and scraper.is_synthetic:
        # synthetic scrapers generate real media locally
        dest.parent.mkdir(parents=True, exist_ok=True)
        opts_render = {
            "width": opts.get("width"), "height": opts.get("height"),
            "fps": opts.get("fps", 30),
        }
        info = scraper.download(cand, str(dest), opts_render)
        ffmpeg.validate_media(str(dest))
        from ..mcp import healer as _healer
        _healer.observe_latency(scraper_id, (_time.time() - _t0) * 1000)
        return {"path": str(dest), "size_bytes": info.get("size_bytes", dest.stat().st_size)}
    url = cand.get("direct_url")
    if not url:
        # A reach candidate (app/mcp/reach.py) is discovered as a PAGE URL by
        # the web index, so `direct_url` is legitimately empty and `page_url`
        # is the thing to resolve. Without this fallback every reach candidate
        # failed here with "has no direct URL", which not only wasted the
        # download slot but masked the real error: a scene whose retry budget
        # was exhausted reported "all downloads failed" instead of "global
        # retry budget exhausted". Only accept the page URL when yt-dlp can
        # actually resolve it - a plain HTML page is not a media URL.
        page_url = cand.get("page_url") or ""
        if page_url and _needs_ytdlp(page_url):
            url = page_url
        else:
            raise RuntimeError(
                f"candidate {cand.get('candidate_id')} has no direct URL")
    if not (url.startswith("http://") or url.startswith("https://")):
        raise RuntimeError("unsafe download URL")
    limit = opts.get("max_download_mb", 400) * 1024 * 1024
    headers = None
    referer = (cand.get("extra") or {}).get("referer")
    if referer:
        headers = {"Referer": referer}
    # resolution ladder: when the primary size 404s, walk the candidate's
    # own size ladder (pixabay stores _large/_medium/_small/_tiny) —
    # the clip is still the same content, just a smaller encode
    # Page URLs (YouTube/SoundCloud/etc.) cannot be fetched with requests --
    # route them through yt-dlp, which resolves the actual stream.
    if _needs_ytdlp(url):
        try:
            with _host_sem(url):
                info = _ytdlp_download(
                    url, str(dest), opts,
                    cand_kind=(cand.get("category")
                               or (cand.get("extra") or {}).get("kind")))
            from ..mcp import healer as _healer
            _healer.observe_latency(cand.get("scraper_id", ""),
                                    (_time.time() - _t0) * 1000)
            return info
        except Exception as exc:
            raise RuntimeError(
                f"yt-dlp download failed for {url}: {exc}") from exc
    # Direct media URLs do not enter UniversalSource.acquire(), so give
    # those downloads the same fast healer admission check here. Page URLs
    # were already governed by UniversalSource above and must not consume a
    # second token.
    _category = ("music" if str(cand.get("category") or "").lower() == "music"
                 else "sfx" if str(cand.get("category") or "").lower()
                 in ("sfx", "ambience") else "stock")
    _source = str(cand.get("source") or cand.get("scraper_id") or "direct")
    from . import healer as _healer
    def _heal_direct_failure(message: str) -> None:
        try:
            _healer.media_failure(_source, _category, message, phase="download")
        except Exception as _heal_exc:
            logger.debug("direct-download healer failure hook failed: %s", _heal_exc)
    try:
        _admit = _healer.media_admit(_source, _category, phase="download")
        if not _admit.get("known"):
            # First direct request: respect the authoritative site controller
            # once, then seed the fast lane from its result below.
            _key = _healer.site_key(_source, _category)
            _wait = _healer.site_politeness_wait(_key)
            if _wait > 5.0:
                raise RuntimeError(f"healer throttled {_source} for {_wait:.1f}s")
            if _wait > 0:
                _time.sleep(_wait)
        elif not _admit.get("allowed"):
            raise RuntimeError(
                f"healer skipped {_source}: {_admit.get('reason')} "
                f"({float(_admit.get('wait') or 0):.1f}s)")
    except RuntimeError:
        raise
    except Exception as _heal_exc:
        logger.debug("direct-download healer admission failed open: %s", _heal_exc)

    ladder = (cand.get("extra") or {}).get("size_ladder") or []
    attempts = [url] + [u for u in ladder if u != url][:3]
    last_err: Exception | None = None
    for u in attempts:
        try:
            # per-host cap: the semaphore, not the global worker count, is
            # what keeps any one stock site at a polite request rate
            with _host_sem(u):
                info = http_download(u, str(dest), max_bytes=limit,
                                     timeout=opts.get("download_timeout_s", 300),
                                     verify_media=opts.get("verify_downloads", True),
                                     headers=headers,
                                     cache_owner=str(proj.get("id") or ""))
            from ..mcp import healer as _healer
            _healer.observe_latency(cand.get("scraper_id", ""),
                                    (_time.time() - _t0) * 1000)
            _healer.media_success(_source, _category, phase="download")
            break
        except Exception as exc:
            last_err = exc
            logger.info("candidate %s: size %s failed (%s); trying next rung",
                        cand.get("candidate_id"), u[:70], str(exc)[:80])
    else:
        try:
            _healer.media_failure(_source, _category, str(last_err or "download failed"),
                                  phase="download")
        except Exception as _heal_exc:
            logger.debug("download healer failure hook failed: %s", _heal_exc)
        raise RuntimeError(f"download failed for candidate "
                           f"{cand.get('candidate_id')}: {last_err}")
    # Real-size gate. technical_filter can only check dimensions a scraper
    # publishes, and coverr/nasa/vidsplay/wayback publish none - so a 720p
    # NASA rendition would otherwise be upscaled to a 1080p timeline. This
    # runs OUTSIDE the rung loop on purpose: a too-small source must go
    # straight back to the caller's next-candidate path, not be retried
    # against progressively smaller ladder rungs.
    # Audio files carry embedded cover art, which ffprobe reports as a
    # video stream - a 400x400 JPEG attached to an MP3 made the gate below
    # reject perfectly good music as "source 400x400 below required
    # 1920x1080". Skip every visual gate for audio candidates.
    _is_audio = (str(cand.get("type") or "").lower() == "audio"
                 or str(cand.get("category") or "").lower()
                 in ("music", "sfx", "ambience"))
    # Video-stream gate for the plain-HTTP route. _ytdlp_download inherits
    # acquire()'s gate, but this branch only ran validate_media, which passes
    # an audio file happily. An audio-only clip that reached the timeline made
    # the draft stage fail with ffmpeg rc=234 "Output file does not contain
    # any stream", killing the whole chunk -- so reject it here instead and
    # let the caller move on to the next candidate.
    if not _is_audio:
        _probe = ffmpeg.probe(str(dest))
        _pv = _probe.get("video") or {}
        if not (_pv.get("width") or _probe.get("width")):
            import os as _os_gate          # select.py has no module-level os
            try:
                _os_gate.remove(str(dest))
            except OSError:
                pass
            _heal_direct_failure("downloaded file has no video stream (audio-only)")
            raise RuntimeError(
                "downloaded file has no video stream (audio-only) - rejected")
    # Use the CURRENT (possibly widened) requirements, not the raw opts.
    # acquire_footage_candidate halves requirements["min_width"/"min_height"]
    # on every retry, but this gate read `opts` - which stages.py sets from the
    # project's output size and never changes. So a retry passed the widened
    # technical_filter and then died right here with "source 640x360 below
    # required 1920x1080": the widening was silently defeated, scenes were
    # dropped for lack of footage, and a chunk whose opening scene was dropped
    # failed timeline validation and killed the whole run at ~40 minutes.
    _req = requirements if isinstance(requirements, dict) else {}
    _mw = int(_req.get("min_width") or opts.get("min_width") or 0)
    _mh = int(_req.get("min_height") or opts.get("min_height") or 0)
    if (_mw or _mh) and not _is_audio:
        _v = (ffmpeg.probe(str(dest)).get("video") or {})
        _rw, _rh = int(_v.get("width") or 0), int(_v.get("height") or 0)
        if _rw and _rh and (_rw < _mw or _rh < _mh):
            _heal_direct_failure(f"source {_rw}x{_rh} below required {_mw}x{_mh}")
            raise RuntimeError(
                f"source {_rw}x{_rh} below required {_mw}x{_mh}")
        # Letterbox gate. A file can be honestly 1920x1080 and still contain
        # only 4:3 of image inside hard black bars, which passes every
        # dimension check above and then gets cropped or stretched into the
        # timeline. cropdetect reports the real content box.
        _aspect = opts.get("aspect")
        if _aspect and _rh and not _is_audio:
            _q = ffmpeg.verify_source_quality(str(dest), analyse_seconds=4.0)
            if _q.get("content_w") and _q.get("content_h"):
                _ca = _q["content_w"] / _q["content_h"]
                # 0.15, not 0.25: 4:3 inside a 16:9 frame differs by exactly
                # 0.25, so a 0.25 tolerance lets the common case through.
                # Measurement noise at round=2 is ~1%.
                if abs(_ca - float(_aspect)) / float(_aspect) > 0.15:
                    _msg = (f"content box {_q['content_w']}x{_q['content_h']} "
                            f"({_ca:.2f}) inside a {_rw}x{_rh} frame — letterboxed")
                    _heal_direct_failure(_msg)
                    raise RuntimeError(_msg)
    # Content gate. Three defects are invisible in metadata and only show up
    # by decoding: a clip that is mostly black, one that is a frozen still,
    # and (above) a letterboxed frame. Runs on the downscaled stream for a
    # few seconds only. Opt out with verify_sources=False.
    if opts.get("verify_sources", True) and str(cand.get("type") or "video") == "video":
        _q = ffmpeg.verify_source_quality(
            str(dest), analyse_seconds=float(opts.get("verify_seconds") or 6.0))
        if not _q.get("ok"):
            _msg = "source failed content check: " + "; ".join(
                _q.get("reasons") or ["unknown"])
            _heal_direct_failure(_msg)
            raise RuntimeError(_msg)
    if _is_audio and opts.get("verify_audio", True):
        _aq = ffmpeg.verify_audio_asset(
            str(dest), analyse_seconds=float(opts.get("verify_audio_seconds") or 5.0))
        if not _aq.get("ok"):
            _msg = "downloaded audio failed playback check: " + "; ".join(
                _aq.get("reasons") or ["unknown"])
            _heal_direct_failure(_msg)
            try:
                os.remove(str(dest))
            except OSError:
                pass
            raise RuntimeError(_msg)
    return info


def _extension_for(cand: dict) -> str:
    fmt = str(cand.get("format") or "").lower()
    if fmt in ("mp4", "webm", "mov", "mkv"):
        return "." + fmt
    if cand.get("category") in ("sfx", "music"):
        return ".mp3" if fmt not in ("wav", "ogg", "flac", "m4a") else "." + fmt
    return ".mp4"
