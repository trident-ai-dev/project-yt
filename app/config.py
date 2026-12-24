"""Persistent application configuration + secrets.

- config.json  : non-secret configuration (providers WITHOUT keys, scrapers, limits)
- secrets.json : API keys only, written with 0600 permissions, never in project state
"""
from __future__ import annotations

import json
import os
import threading
import time
from copy import deepcopy
from typing import Any

from . import logs
from .paths import config_path, secrets_path

logger = logs.get_logger("config")

DEFAULT_CONFIG: dict[str, Any] = {
    "version": 1,
    "server": {"host": "127.0.0.1", "port": 8642},
    "providers": [],            # provider records WITHOUT keys
    "scrapers": {
        "stock": {"enabled": {"universal_stock": True}, "settings": {}, "health": {}},
        "sfx": {"enabled": {"universal_sfx": True}, "settings": {}, "health": {}},
        "music": {"enabled": {"universal_music": True}, "settings": {}, "health": {}},
    },
    # Provider-native test results (Pexels, Coverr, Mixkit, etc.), independent
    # of the obsolete Universal adapter health records.
    "source_health": {"stock": {}, "sfx": {}, "music": {}},
    "video": {
        # Floor for SOURCE footage, deliberately decoupled from the OUTPUT
        # resolution. Free stock libraries rarely carry true 1080p for niche
        # queries: demanding it emptied whole chunks (run yt-6a9a9ca9 lost all
        # four scenes of ck03-00 to search timeouts) and took the video with
        # them. 720p sources upscaled onto a 1080p canvas is a normal delivery
        # path - this is a spec choice made up front, not a compromise made
        # mid-search when a query comes up empty.
        "source_min_width": 1280,
        "source_min_height": 720,
    },
    "limits": {
        "upload_max_mb": 500,
        "download_max_mb": 400,
        "scrape_timeout_s": 20,
        "scrape_per_worker": 6,
        "scrape_global_max": 40,
        "workers": 4,
        # 12, not 3: clip downloads are latency-bound, so 3 workers left the
        # link idle whenever a chunk's candidates spanned several sites. Each
        # host is separately capped at select.PER_HOST_CONCURRENCY (3), so no
        # single site sees a burst - the global number is about our own link.
        "download_workers": 6,      # adaptive_download_workers() clamps this
        # cap from live /proc/meminfo so the phone gets throughput without RAM thrash.
        "llm_timeout_s": 300,
        "llm_max_repair": 2,
        "wayback": {"enabled": True, "spn_max_per_hour": 20, "ttl_hours": 24},
        "healer": {"enabled": True, "probe_interval_s": 120, "workers": 4,
                   "reprobe_min_s": 60, "reprobe_max_s": 1800},
    },
    "transcription": {
        "engine": "nvidia-parakeet-ctc-1.1b-asr",
        "model": "nvidia/parakeet-ctc-1.1b-asr",
        "language": "en-US",
        "provider_failover": True,
        "request_timeout_s": 480,
    },
    "hardware": {
        # Runtime-probed acceleration policy. Backends never become
        # production-active merely because a library happens to exist.
        "auto_detect": True,
        "ai": {"enabled": True, "backend": "auto", "min_batch": 4096},
        "opencl": {"enabled": True, "backend": "auto"},
        "vulkan": {"enabled": True, "backend": "auto"},
        "cpu_blas": {"enabled": True, "backend": "auto"},
    },
    "quality": {
        "ken_burns": True, "grade": True, "grain": False,
        "captions": True, "title_overlay": True,
        "loudness_target": -16.0, "caption_max_chars": 40,
        "strict_qc": False,
        "music_bridge_s": 0.45,     # audio crossfade at chunk boundaries
        "chapters_metadata": True,  # embed chapter markers into the mp4
        "poster_thumbnail": True,   # extract a poster frame
        "parallel_segments": True,  # render event segments in parallel
        "motion_continuity": True,  # never repeat a camera move at a cut
        # Production export prefers tested H.264 MediaCodec on the target phone;
        # software libx264 is the AVC recovery path if hardware encoding fails.
        # These switches enable MediaCodec decoders and Vulkan filters only when
        # the current Android/FFmpeg runtime actually supports them.
        "hardware_video_decode": True,
        "render_hardware_decode": True,  # NDK MediaCodec after a real per-codec decode probe
        "hardware_audio_decode": True,
        # Capability-gated. The renderer may use Vulkan only after the
        # complete runtime probe proves native scale_vulkan + xfade_vulkan
        # work through the actual Android Vulkan loader. A build containing
        # the filters is not evidence of runtime support.
        "vulkan_video_filters": False,
        "render_filter_threads": 2,
        "segmented_render_enabled": True,
        "render_segment_clip_count": 6,
        "render_segment_workers": 2,
        "review_gate_score": 85.0,  # rank score >= this → skip LLM footage review
        # NOTE: there is deliberately NO `llm_budget` here any more. The
        # pipeline used to carry a four-way budget (minimal / fast / balanced
        # / thorough) that switched eight semantic checkpoints off to save
        # API calls. The API key is unlimited, so throttling the model was
        # only ever buying cost we do not pay at the price of quality we do
        # lose: every checkpoint now runs on every project. See
        # app/pipeline/context.py:llm_gate.
        # What DOES still save calls is deterministic and always on: the
        # pre-download acceptance gate (quality.prerate) rates candidates
        # before a byte is fetched, and rank_score >= review_gate_score
        # auto-approves a clip the model could not improve on.
        # film-physics upgrades (all deterministic, zero API):
        "sharpen": True,            # unsharp mask, luma-only 5:5:0.5
        "vignette": True,           # natural lens falloff (cos^4 physics)
        "silence_aware_cuts": True, # cut scenes at TRUE audio silences
                                    # (silencedetect -30dB/0.3s), not just
                                    # word gaps
        "segment_cache": True,      # skip re-encoding unchanged segments
        "download_resume": True,    # HTTP Range resume for interrupted
                                    # media downloads
        # ---- pre-download acceptance gate (app/mcp/prerate.py) ----
        # Nothing is fetched until something has accepted it. Footage, music
        # and SFX are all rated from metadata first; a rejection costs one
        # HEAD request or ~768 KB of MP4 header instead of a 20-50 MB clip.
        "prerate": {
            "enabled": True,
            # how many ranked candidates one LLM call rates at once
            "candidates_per_call": 10,
            # how deep into the ranked pool the gate looks per asset slot
            "shortlist": 8,
            # measure the remote header (dimensions / duration / bitrate)
            # before asking the model anything
            "remote_probe": True,
            # audio floors, measured from Content-Length ÷ duration. A 32 kbps
            # rip passes every keyword match and ruins the mix; no ranker can
            # hear it. 0 disables a check.
            "min_audio_bitrate_kbps": 96,
            "min_audio_sample_rate": 22050,
        },
    },
    "defaults": {
        "aspect": "16:9",
        "style": "cinematic",
        "fps": 30,
        "resolutions": {"16:9": "1920x1080", "9:16": "1080x1920", "1:1": "1080x1080"},
    },
}

_LOCK = threading.RLock()
_mem: dict[str, Any] | None = None
_mem_mtime: int | None = None   # mtime_ns of the file _mem was read from


def _load_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return default
    except json.JSONDecodeError as exc:
        logger.warning("corrupt json at %s (%s); using default", path, exc)
        return default


_tmp_seq = 0


def _write_json_atomic(path, data, mode: int | None = None) -> None:
    """Atomic write with a UNIQUE temp name: parallel writers (scraper
    health recording, the healer, the search engine) must never race on
    the same temp file — a fixed .tmp name can corrupt the config."""
    global _tmp_seq
    path.parent.mkdir(parents=True, exist_ok=True)
    _tmp_seq += 1
    tmp = path.with_suffix(
        path.suffix + f".{os.getpid()}.{_tmp_seq:x}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    finally:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass


def _merge_defaults(base: dict, defaults: dict) -> dict:
    out = deepcopy(defaults)
    for key, value in (base or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge_defaults(value, out[key])
        else:
            out[key] = value
    return out


def _disk_mtime() -> int | None:
    try:
        return config_path().stat().st_mtime_ns
    except OSError:
        return None


def load() -> dict[str, Any]:
    """Return the config, re-reading it when the file changed on disk.

    The cache used to be populated once and never invalidated, while save()
    wrote that snapshot back wholesale. So any edit made to config.json while
    the server was running was silently destroyed by the next save() - and
    registry.py saves on every scraper health update, i.e. constantly during a
    run. Refreshing on mtime means mutators that do
    `cfg = load(); cfg[...] = x; save(cfg)` pick up external edits first and
    preserve them.
    """
    global _mem, _mem_mtime
    with _LOCK:
        m = _disk_mtime()
        if _mem is None or m != _mem_mtime:
            raw = _load_json(config_path(), {})
            # Migrate retired provider state out of legacy runtime configs.
            # This removes it from disk and from memory; it is not a UI-only filter.
            if isinstance(raw, dict):
                raw.pop("demo_mode", None)
                providers = raw.get("providers")
                if isinstance(providers, list):
                    removed_ids = {
                        str(p.get("id"))
                        for p in providers
                        if isinstance(p, dict) and p.get("type") == "heuristic"
                    }
                    if removed_ids:
                        raw["providers"] = [
                            p for p in providers
                            if not (isinstance(p, dict) and p.get("type") == "heuristic")
                        ]
                        secrets = _load_json(secrets_path(), {})
                        if isinstance(secrets, dict):
                            changed = False
                            for pid in removed_ids:
                                if pid in secrets:
                                    secrets.pop(pid, None)
                                    changed = True
                            if changed:
                                _write_json_atomic(secrets_path(), secrets, mode=0o600)
                        _write_json_atomic(config_path(), raw)
            _mem = _merge_defaults(raw, DEFAULT_CONFIG)
            # Migrate the removed quality.llm_budget knob out of old runtime
            # configs. It no longer controls execution and leaving it around
            # makes the UI/config disagree with the current pipeline.
            quality = _mem.get("quality")
            if isinstance(quality, dict):
                quality.pop("llm_budget", None)
            _mem_mtime = m
        return _mem


def save(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    global _mem, _mem_mtime
    with _LOCK:
        if cfg is not None:
            _mem = cfg
        data = _mem or DEFAULT_CONFIG
        if isinstance(data, dict):
            data.pop("demo_mode", None)
            providers = data.get("providers")
            if isinstance(providers, list):
                data["providers"] = [
                    p for p in providers
                    if not (isinstance(p, dict) and p.get("type") == "heuristic")
                ]
        _write_json_atomic(config_path(), data)
        # our own write is now the known on-disk state; without this the next
        # load() would see a changed mtime and re-read what we just wrote
        _mem_mtime = _disk_mtime()
        return data


def reset() -> dict[str, Any]:
    global _mem, _mem_mtime
    with _LOCK:
        _mem = deepcopy(DEFAULT_CONFIG)
        _mem_mtime = None
        save(_mem)
        return _mem


# ---------------------------------------------------------------- secrets

def load_secrets() -> dict[str, Any]:
    return _load_json(secrets_path(), {})


def save_secrets(secrets: dict[str, Any]) -> None:
    _write_json_atomic(secrets_path(), secrets, mode=0o600)


def set_secret(provider_id: str, api_key: str | None) -> None:
    secrets = load_secrets()
    if api_key:
        secrets[provider_id] = api_key
        logs.register_secret(api_key)
    else:
        old = secrets.pop(provider_id, None)
        if old:
            logs.unregister_secret(old)
    save_secrets(secrets)


def get_secret(provider_id: str) -> str | None:
    secrets = load_secrets()
    return secrets.get(provider_id)


def register_all_secrets() -> None:
    """Call at startup so all stored keys are redactable in logs."""
    for value in load_secrets().values():
        if isinstance(value, str):
            logs.register_secret(value)


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")
