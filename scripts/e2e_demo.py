"""Real end-to-end smoke test (spec §44/§52).

Runs the COMPLETE pipeline with:
  - a real spoken narration (gTTS)
  - REAL Whisper transcription (word-level timestamps)
  - the offline heuristic provider (no real API keys in the dev sandbox)
  - synthetic stock/SFX/music scrapers generating REAL media with ffmpeg
  - real ffmpeg chunk drafts, merge, final render + validation + cleanup

Usage:
  PROJECT_YT_HOME=<home> python3 scripts/e2e_demo.py [--style cinematic] \
      [--aspect 16:9] [--resolution 960x540] [--audio narration.mp3] [--model small]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import config as app_config  # noqa: E402
from app import state  # noqa: E402
from app.ids import new_project_id  # noqa: E402
from app.mcp import load_builtin_scrapers, list_scrapers, set_enabled  # noqa: E402
from app.pipeline import orchestrator  # noqa: E402


def ensure_demo_config(model: str) -> None:
    cfg = app_config.load()
    cfg["demo_mode"] = True
    cfg["transcription"]["model"] = model
    from app.llm.manager import default_provider
    if not any(p.get("type") == "heuristic" for p in cfg["providers"]):
        prov = default_provider("heuristic", "Offline Heuristic (demo)", priority=90)
        prov["models"] = ["heuristic-v1"]
        prov["default_model"] = "heuristic-v1"
        prov["health"] = {"status": "ok", "last_error": "", "cooldown_until": 0,
                          "consecutive_failures": 0, "last_latency_ms": None,
                          "validated_at": None, "models_known": True}
        cfg["providers"].append(prov)
    app_config.save(cfg)
    load_builtin_scrapers()
    # demo: synthetic scrapers ON (generate real media), real web scrapers as available
    for s in list_scrapers():
        set_enabled(s.id, s.is_synthetic)
    for s in list_scrapers():
        if not s.is_synthetic and s.category == "stock":
            set_enabled(s.id, True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", default="")
    ap.add_argument("--style", default="documentary")
    ap.add_argument("--aspect", default="16:9")
    ap.add_argument("--resolution", default="960x540")
    ap.add_argument("--model", default="small")
    ap.add_argument("--title", default="Journey Across Our Living World")
    args = ap.parse_args()

    audio = args.audio
    if not audio or not os.path.exists(audio):
        print("generating narration…")
        from scripts.make_narration import synthesize
        audio = synthesize("/tmp/yt_demo_narration.mp3")
    print(f"narration: {audio}")

    ensure_demo_config(args.model)

    width, height = (int(x) for x in args.resolution.split("x"))
    from app.media import ffmpeg
    duration = ffmpeg.audio_duration(audio)
    print(f"duration: {duration:.1f}s → creating project")
    pid = new_project_id()
    state.new_project(pid, {
        "audio_path": audio, "audio_name": args.title,
        "duration": duration, "style": args.style, "aspect": args.aspect,
        "aspect_num": round(width / height, 4), "width": width, "height": height,
        "resolution": args.resolution, "fps": 30, "custom": False,
    })
    print(f"project: {pid}")
    print("starting pipeline…")
    orchestrator.start(pid)
    last = ""
    while True:
        time.sleep(3)
        p = state.load(pid)
        pr = state.progress(p)
        line = (f"[{p['status']}] {pr['percent']}% stage={pr['current_stage'] or '-'} "
                f"scenes={pr['scenes_done']}/{pr['scenes_total']} "
                f"chunks={pr['chunks_done']}/{pr['chunks_total']} "
                f"elapsed={pr['elapsed_s']:.0f}s")
        if line != last:
            print(line, flush=True)
            last = line
        if p["status"] in ("done", "failed", "cancelled"):
            break
    p = state.load(pid)
    print("=" * 60)
    if p["status"] == "done":
        res = p.get("result", {})
        print(f"✓ VIDEO READY: {res.get('video')}")
        print(f"  report:      {res.get('report')}")
        print(f"  duration:    {res.get('duration')}s")
        print(f"  size:        {res.get('size_bytes', 0) / 1e6:.1f} MB")
        print(f"  checks:      {res.get('checks', {}).get('resolution')} "
              f"@ {res.get('checks', {}).get('fps')}fps "
              f"decode={res.get('checks', {}).get('decode_ok')}")
        print(f"  cleanup:     {p['cleanup'].get('temp_deleted')} temp files freed "
              f"({p['cleanup'].get('temp_bytes_freed', 0) / 1e6:.1f} MB)")
        print(f"  llm calls:   {p['stats'].get('api_calls')} "
              f"(fallbacks {p['stats'].get('api_fallbacks')})")
        print(f"  downloads:   {p['stats'].get('downloads')}")
        return 0
    print(f"✕ pipeline failed: {p.get('status_detail')}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
