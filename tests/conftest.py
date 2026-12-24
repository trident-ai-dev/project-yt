"""Shared fixtures: isolated runtime home and deterministic test configuration."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest


_FAST_MEDIA_FILES = {
    "test_audio_quality_fixes.py",
    "test_audio_render.py",
    "test_drawtext_escaping.py",
    "test_fused_draft_encode.py",
    "test_physics_upgrade.py",
    "test_segment_split.py",
    "test_whisper_cpp.py",
    "test_final_upgrade.py",
}


def pytest_collection_modifyitems(config, items):
    """Keep all 922 node IDs but skip hardware-bound media work in fast mode."""
    if os.environ.get("PROJECT_YT_TEST_FAST") != "1":
        return
    mark = pytest.mark.skip(reason="fast regression profile: real media/device smoke is run separately")
    for item in items:
        if Path(item.fspath).name in _FAST_MEDIA_FILES:
            item.add_marker(mark)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config as app_config  # noqa: E402
from app import state  # noqa: E402
from app.mcp import load_builtin_scrapers, list_scrapers, set_enabled  # noqa: E402
from app.media import ffmpeg  # noqa: E402


_STYLE_TONE = {
    "cinematic": ("epic and atmospheric", ["deep teal", "amber", "charcoal"],
                  ["wide establishing", "slow push-in", "aerial",
                   "dramatic close-up"], "slow and deliberate"),
}


def _fixture_blueprint(transcript: dict, style: str, summary: dict) -> dict:
    """Schema-shaped blueprint built from the transcript, no model involved."""
    tone, palette, shots, pacing = _STYLE_TONE.get(
        style, ("neutral and clear", ["neutral grey", "warm sand"],
                ["wide establishing", "close-up"], "steady"))
    kws = list(summary.get("top_keywords") or [])[:3]
    dur = float(transcript.get("duration") or 0.0)
    return {
        "project_title": "Test Project",
        "style": style,
        "tone": tone,
        "visual_language": {
            "palette": palette, "mood": tone, "shot_types": shots,
            "pacing": pacing,
            "transition_style": "crossfade for atmosphere, cuts for energy",
        },
        "chapter_arc": [{
            "chapter": 1, "title": "Part 1", "start_s": 0.0, "end_s": dur,
            "mood": tone, "keywords": kws,
        }],
        "global_notes": "Visual identity: %s, palette %s."
                        % (tone, ", ".join(palette)),
    }



@pytest.fixture()
def home(tmp_path, monkeypatch):
    """Fresh isolated runtime home per test."""
    monkeypatch.setenv("PROJECT_YT_HOME", str(tmp_path / "home"))
    app_config._mem = None
    state._cache.clear()
    cfg = app_config.load()
    cfg["limits"]["upload_max_mb"] = 50
    cfg["defaults"]["resolutions"] = {"16:9": "640x360", "9:16": "360x640", "1:1": "360x360"}
    app_config.save(cfg)
    # disable real (network) scrapers — synthetic only for hermetic tests
    load_builtin_scrapers()
    for s in list_scrapers():
        set_enabled(s.id, s.is_synthetic)
    from app import logs
    logs._known_secrets[:] = []
    return tmp_path


@pytest.fixture()
def demo_config(home):
    return app_config.load()


@pytest.fixture()
def offline_llm(home):
    """A provider that can actually ANSWER, for tests that run the pipeline.

    Installs the scripted mock provider in tests/offline_llm.py so pipeline
    tests have a deterministic answering backend.
    """
    from tests import offline_llm as _mod
    cfg = app_config.load()
    rec = _mod.install(cfg)
    app_config.save(cfg)
    yield rec
    _mod.uninstall()


def make_words(count: int, wps: float = 2.5, start: float = 0.0) -> list[dict]:
    """Fabricate a deterministic word-level transcript (test fixture only)."""
    vocab = ("the ocean waves rise and fall across a distant horizon while "
             "sunlight paints the water gold and silver a forest breathes "
             "quietly under ancient trees mountains stand guard over silent "
             "valleys the city hums with electric life at night technology "
             "reshapes the world around us energy flows through every wire "
             "and every star above the desert keeps its ancient secrets "
             "space expands without end beyond the sky we travel forward "
             "together toward tomorrow").split()
    words = []
    t = start
    for i in range(count):
        w = vocab[i % len(vocab)]
        dur = 1.0 / wps
        words.append({"i": i, "word": w, "start": round(t, 3), "end": round(t + dur * 0.9, 3),
                      "conf": 0.95})
        t += dur
    return words


def make_transcript(count: int = 40, wps: float = 2.5) -> dict:
    words = make_words(count, wps)
    duration = words[-1]["end"] + 0.5
    segs = []
    for i in range(0, count, 8):
        segs.append({"id": f"seg_{i // 8 + 1:04d}",
                     "start": words[i]["start"], "end": words[min(i + 7, count - 1)]["end"],
                     "text": " ".join(w["word"] for w in words[i:i + 8])})
    return {"engine": "test-fixture", "model": "fixture", "language": "en",
            "duration": round(duration, 3), "words": words, "segments": segs,
            "word_count": count, "validation": {"issues": [], "ok": True},
            "transcribe_seconds": 0.0}


def make_narration_wav(path: str, duration: float, sr: int = 16000) -> str:
    """Synthesize a valid narration-like wav for pipeline tests."""
    ffmpeg.run_ffmpeg([
        "-f", "lavfi", "-i",
        f"aevalsrc=(sin(2*PI*180*t)*(0.6+0.4*sin(2*PI*2.3*t)))*exp(-t*0.02):s={sr}:d={duration:.2f}",
        "-ac", "1", "-c:a", "pcm_s16le", path,
    ], timeout=300)
    return path


def seeded_project(home, word_count: int = 40, wps: float = 2.5,
                   style: str = "cinematic", aspect: str = "16:9",
                   resolution: str = "320x180") -> dict:
    """Create a project with ingest→chunking stages pre-completed,
    so the pipeline exercises chunk production + assembly + render."""
    from app.ids import new_project_id
    from app.pipeline import plans
    from app import state as state_mod

    transcript = make_transcript(word_count, wps)
    width, height = (int(x) for x in resolution.split("x"))
    proj = state_mod.new_project(new_project_id(), {
        "audio_path": "", "audio_name": "fixture-narration.wav",
        "duration": transcript["duration"], "style": style, "aspect": aspect,
        "aspect_num": round(width / height, 4),
        "width": width, "height": height, "resolution": resolution, "fps": 24,
        "custom": False,
    })
    # write real narration wav
    wav = str(Path(home) / "narration.wav")
    make_narration_wav(wav, transcript["duration"] + 0.5)
    proj["inputs"]["audio_path"] = wav
    proj["transcript"] = transcript
    summary = plans.transcript_summary(transcript)
    proj["transcript"]["summary"] = summary
    proj["transcript"]["normalized"] = True
    # Literal blueprint fixture. This used to come from the offline
    # heuristic responder, which has been deleted -- fixtures must not
    # depend on a synthetic LLM.
    blueprint = _fixture_blueprint(transcript, style, summary)
    proj["blueprint"] = blueprint
    proj["chapters"] = plans.build_chapters(proj, blueprint, transcript)
    proj["chunks"] = plans.build_chunks(proj["chapters"], transcript)
    proj["stats"]["scenes_total"] = sum(max(2, int((c["end_s"] - c["start_s"]) / 8))
                                        for c in proj["chunks"])
    for sid in ("ingest", "transcribe", "normalize", "global_blueprint",
                "chapters", "chunking"):
        state_mod.stage_mark(proj, sid, "done", {"fixture": True})
    state_mod.save(proj)
    return proj


@pytest.fixture()
def fast_pipeline(home, monkeypatch):
    """Fast deterministic pipeline contract fixture.

    Keeps semantic planning, timeline construction, LLM checkpoint accounting,
    orchestration, resume and state transitions real. Replaces only byte-heavy
    acquisition/render/export/QC boundaries with deterministic tiny artifacts,
    so the 922-test contract suite is seconds-scale on a phone. Dedicated
    media tests continue to exercise the real ffmpeg path.
    """
    from pathlib import Path as _Path
    import shutil as _shutil
    from app.pipeline import stages as st
    from app.paths import outputs_dir as _outputs_dir

    artifact = _Path(home) / "fast-artifact.mp4"
    artifact.write_bytes(b"PROJECT_YT_FAST_TEST_ARTIFACT\n" + (b"0" * 2048))
    audio = _Path(home) / "fast-narration.wav"
    audio.write_bytes(b"RIFFFASTTEST" + (b"0" * 2048))

    def footage(ctx, proj, chunk_id):
        chunk = next(c for c in ctx.proj()["chunks"] if c["id"] == chunk_id)
        for sc in chunk.get("scenes") or []:
            dur = float(sc.get("max_duration") or sc.get("min_duration") or 2.0)
            sc["candidate"] = {
                "candidate_id": f"fast:{sc['id']}",
                "file": str(artifact), "source": "fast-test", "title": "fast test clip",
                "duration": max(10.0, dur), "width": proj["inputs"]["width"],
                "height": proj["inputs"]["height"],
            }
            sc["status"] = "acquired"
            sc["fallback"] = False
            sc["_pending_review"] = False
        chunk["_pending_footage_review"] = False
        chunk["status"] = chunk.get("status", "planned")
        ctx.save(proj)
        ctx.stage_done(st.chunk_stage_id(chunk_id, "footage"), {"scenes": len(chunk.get("scenes") or []), "fast": True})

    def audio_exec(ctx, proj, chunk_id):
        chunk = next(c for c in ctx.proj()["chunks"] if c["id"] == chunk_id)
        dur = round(float(chunk["end_s"] - chunk["start_s"]), 3)
        chunk["_audio_duration"] = dur
        chunk["_audio_bounds"] = [float(chunk["start_s"]), float(chunk["end_s"])]
        chunk["audio"] = {"path": str(audio), "duration": dur,
                          "sfx": 0, "music": False, "fast": True}
        chunk["_pending_audio_review"] = []
        ctx.save(proj)
        ctx.stage_done(st.chunk_stage_id(chunk_id, "audio_exec"), {"duration": dur, "fast": True})

    def drafts(ctx, proj):
        proj = ctx.proj()
        for chunk in proj.get("chunks") or []:
            dur = round(float(chunk["end_s"] - chunk["start_s"]), 3)
            chunk["draft"] = {"path": str(artifact), "duration": dur,
                              "fast": True}
        ctx.save(proj)
        ctx.stage_done("drafts_parallel", {"rendered": len(proj.get("chunks") or []), "fast": True})

    def chunk_draft(ctx, proj, chunk_id):
        chunk = next(c for c in ctx.proj()["chunks"] if c["id"] == chunk_id)
        dur = round(float(chunk["end_s"] - chunk["start_s"]), 3)
        chunk["draft"] = {"path": str(artifact), "duration": dur, "fast": True}
        ctx.save(proj)
        ctx.stage_done(st.chunk_stage_id(chunk_id, "draft"), {"duration": dur, "fast": True})

    def chunk_qc(ctx, proj, chunk_id):
        chunk = next(c for c in ctx.proj()["chunks"] if c["id"] == chunk_id)
        review = ctx.llm("chunk_review", {
            "chunk_id": chunk_id, "style": proj["inputs"].get("style"),
            "duration": chunk.get("_audio_duration", 0.0),
            "scenes": [{"id": sc.get("id"), "intent": sc.get("intent", ""),
                        "clip_title": (sc.get("candidate") or {}).get("title"),
                        "clip_source": (sc.get("candidate") or {}).get("source")}
                       for sc in chunk.get("scenes") or []],
        }, required=False) or {"pass": True}
        chunk["status"] = "done"
        chunk.setdefault("qc", {})["deterministic_ok"] = True
        chunk["qc"]["review"] = review
        ctx.save(proj)
        ctx.stage_done(st.chunk_stage_id(chunk_id, "qc"), {"rounds": 1, "review_pass": bool(review.get("pass", True)), "fast": True})

    def merge(ctx, proj):
        proj = ctx.proj()
        dur = float(proj["transcript"]["duration"])
        proj["merged"] = {"path": str(artifact), "duration": dur, "fast": True}
        ctx.save(proj)
        ctx.stage_done("merge", {"path": str(artifact), "duration": dur, "fast": True})

    def qc_global(ctx, proj):
        proj = ctx.proj()
        for sid, op in (("qc_consistency", "global_consistency"),
                        ("qc_narrative", "narrative_review"),
                        ("qc_timeline", "timeline_review"),
                        ("qc_audio", "audio_global_review")):
            ctx.stage(sid, "running")
            review = (proj.get("_global_qc_reviews", {}) or {}).get(op) or {"pass": True, "issues": []}
            proj.setdefault("qc", {})[op] = {"pass": review.get("pass", True), "issues": []}
            ctx.stage_done(sid, {"issues": 0, "pass": True, "fast": True})
        proj.pop("_global_qc_reviews", None)
        ctx.save(proj)
        ctx.stage_done("qc_global", {"checks": 4, "fast": True})

    def final_qc(ctx, proj):
        proj = ctx.proj()
        review = ctx.llm("final_qc", {"style": proj["inputs"].get("style"),
                                      "duration": proj["transcript"]["duration"],
                                      "chunks_done": len(proj.get("chunks") or []),
                                      "total_chunks": len(proj.get("chunks") or []),
                                      "notes": proj.get("qc") or {}}, required=False) or {"pass": True, "issues": []}
        proj.setdefault("qc", {})["final"] = {"deterministic_issues": [], "semantic": review, "pass": bool(review.get("pass", True))}
        ctx.save(proj)
        ctx.stage_done("qc_final", {"issues": 0, "fast": True})

    def render(ctx, proj):
        proj = ctx.proj()
        dur = float(proj["transcript"]["duration"])
        inp = proj["inputs"]
        proj["result_file"] = str(artifact)
        proj["result_checks"] = {"decode_ok": True, "resolution": f"{inp['width']}x{inp['height']}",
                                 "fps": inp["fps"], "duration": dur}
        ctx.save(proj)
        ctx.stage_done("render", {"path": str(artifact), "checks": proj["result_checks"], "fast": True})

    def export(ctx, proj):
        proj = ctx.proj()
        out_dir = _outputs_dir() / proj["id"]
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / "fast-test-final.mp4"
        _shutil.copyfile(artifact, dest)
        report = out_dir / "FINAL_REPORT.md"
        report.write_text("# Fast test pipeline report\n\nAll contract stages completed.\n", encoding="utf-8")
        size = dest.stat().st_size
        proj["result"] = {"video": str(dest), "poster": None, "report": str(report),
                          "duration": proj["transcript"]["duration"], "size_bytes": size,
                          "checks": proj.get("result_checks") or {"decode_ok": True,
                            "resolution": f"{proj['inputs']['width']}x{proj['inputs']['height']}",
                            "fps": proj['inputs']['fps'], "duration": proj['transcript']['duration']}}
        ctx.save(proj)
        ctx.stage_done("export", {"video": str(dest), "size_bytes": size, "fast": True})

    def blueprint(ctx, proj):
        proj = ctx.proj()
        tr = proj["transcript"]
        summary = tr.get("summary") or {}
        style = proj["inputs"].get("style", "cinematic")
        proj["blueprint"] = _fixture_blueprint(tr, style, summary)
        ctx.save(proj)
        ctx.stage_done("global_blueprint", {"fast": True})

    def plans_parallel(ctx, proj):
        proj = ctx.proj()
        for chunk in proj.get("chunks") or []:
            lo, hi = int(chunk["word_start"]), int(chunk["word_end"])
            # Preserve the 100+ scene contract with a much smaller transcript:
            # target ~100 scenes across the whole synthetic project.
            target_per_scene = max(1, (len(proj["transcript"]["words"]) + 99) // 100)
            per = max(1, target_per_scene)
            scenes = []
            start = lo
            i = 0
            while start <= hi:
                end = min(hi, start + per - 1)
                words = proj["transcript"]["words"][start:end + 1]
                kws = [str(w.get("word", "")) for w in words[:6] if w.get("word")]
                scenes.append({"index": i, "intent": f"scene {i}",
                               "visual_subject": " ".join(kws[:3]) or "narration",
                               "keywords": kws or ["narration"], "style": proj["inputs"].get("style", "cinematic"),
                               "min_duration": 3.0, "max_duration": 20.0,
                               "word_start": start - lo, "word_end": end - lo,
                               "transition_in": "cut", "notes": ""})
                start = end + 1
                i += 1
            chunk["_plan"] = {"chunk_id": chunk["id"], "theme": chunk.get("chapter_title", ""),
                               "scenes": scenes, "audio_notes": ""}
        ctx.save(proj)
        ctx.stage_done("plans_parallel", {"pre_planned": len(proj.get("chunks") or []), "fast": True})

    def audio_plans_parallel(ctx, proj):
        proj = ctx.proj()
        for chunk in proj.get("chunks") or []:
            mood = next((c.get("mood", "calm") for c in proj.get("chapters", [])
                         if c.get("id") == chunk.get("chapter_id")), "calm")
            chunk["_audio_plan"] = {"music": {"use": False, "mood": mood, "volume": 0.0,
                                                "duck": False, "fade_in": 0.0, "fade_out": 0.0,
                                                "keep_track": True},
                                    "sfx": [], "ambience": {"use": False, "mood": mood, "volume": 0.0},
                                    "silent_sections": [], "notes": ""}
        ctx.save(proj)
        ctx.stage_done("audio_plans_parallel", {"pre_planned": len(proj.get("chunks") or []), "fast": True})

    def timelines_parallel(ctx, proj):
        proj = ctx.proj()
        for chunk in proj.get("chunks") or []:
            ids = [s["id"] for s in chunk.get("scenes") or []]
            chunk["_timeline_plan"] = {"chunk_id": chunk["id"],
                                       "events": [{"scene_id": sid, "transition": "cut",
                                                   "source_start": 0.0, "emphasis": "normal", "notes": ""}
                                                  for sid in ids],
                                       "pacing_notes": ""}
        ctx.save(proj)
        ctx.stage_done("timelines_parallel", {"pre_planned": len(proj.get("chunks") or []), "fast": True})

    def sync_parallel(ctx, proj):
        proj = ctx.proj()
        for chunk in proj.get("chunks") or []:
            chunk.setdefault("timeline", {})["sync_review"] = {"approved": True, "repairs": [], "notes": "fast"}
        ctx.save(proj)
        ctx.stage_done("sync_parallel", {"pre_reviewed": len(proj.get("chunks") or []), "fast": True})

    def chunk_sync(ctx, proj, chunk_id):
        chunk = next(c for c in ctx.proj()["chunks"] if c["id"] == chunk_id)
        chunk.setdefault("timeline", {})["sync_review"] = {"approved": True, "repairs": [], "notes": "fast"}
        ctx.save(proj)
        ctx.stage_done(st.chunk_stage_id(chunk_id, "sync"), {"approved": True, "fast": True})

    monkeypatch.setattr(st, "stage_chunk_footage", footage)
    monkeypatch.setattr(st, "stage_chunk_audio_exec", audio_exec)
    monkeypatch.setattr(st, "stage_drafts_parallel", drafts)
    monkeypatch.setattr(st, "stage_chunk_draft", chunk_draft)
    monkeypatch.setattr(st, "stage_chunk_qc", chunk_qc)
    monkeypatch.setattr(st, "stage_merge", merge)
    monkeypatch.setattr(st, "stage_qc_global", qc_global)
    monkeypatch.setattr(st, "stage_final_qc", final_qc)
    monkeypatch.setattr(st, "stage_render", render)
    monkeypatch.setattr(st, "stage_export", export)
    return {"artifact": str(artifact), "audio": str(audio),
            "_semantic_stubs": {
                "stage_blueprint": blueprint,
                "stage_plans_parallel": plans_parallel,
                "stage_audio_plans_parallel": audio_plans_parallel,
                "stage_timelines_parallel": timelines_parallel,
                "stage_sync_parallel": sync_parallel,
            }}


@pytest.fixture()
def fast_semantic_pipeline(fast_pipeline, monkeypatch):
    """Fast media boundary plus deterministic semantic planning for soak tests."""
    from app.pipeline import stages as _st
    for name, fn in fast_pipeline.get("_semantic_stubs", {}).items():
        monkeypatch.setattr(_st, name, fn)
    return fast_pipeline
