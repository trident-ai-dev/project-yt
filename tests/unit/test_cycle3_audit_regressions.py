import asyncio
from pathlib import Path

import pytest


def test_delete_project_refuses_false_success(monkeypatch, tmp_path):
    import server.main as main

    project_id = "cycle3-delete"
    project_dir = tmp_path / "project"
    work_dir = tmp_path / "work"
    out_dir = tmp_path / "output"
    project_dir.mkdir()
    work_dir.mkdir()
    out_dir.mkdir()

    monkeypatch.setattr(main.state, "load", lambda _pid: {"id": project_id})
    monkeypatch.setattr(main.orchestrator, "is_running", lambda _pid: False)
    monkeypatch.setattr(main.paths, "project_dir", lambda _pid: project_dir)
    monkeypatch.setattr(main.paths, "work_dir", lambda _pid: work_dir)
    monkeypatch.setattr(main.paths, "outputs_dir", lambda: tmp_path)
    monkeypatch.setattr(main.storage, "delete_path", lambda _path: None)

    with pytest.raises(main.HTTPException) as exc:
        asyncio.run(main.delete_project(project_id))
    assert exc.value.status_code == 500
    assert project_dir.exists()


def test_project_switch_rebinds_sse_and_activity_cursor():
    html = Path("server/static/index.html").read_text(encoding="utf-8")
    start = html.index("async function openProject(id){")
    end = html.index("\nfunction renderStats", start)
    body = html[start:end]
    assert "if(sse){ sse.close(); sse=null; }" in body
    assert "curFeedSeq = 0;" in body
    assert "const feed = $('#pdFeed'); if(feed) feed.innerHTML = '';" in body
    assert body.index("sse.close()") < body.index("curProject = id;")


def test_chunk_audio_bounds_rejects_invalid_transcript_range():
    from app.pipeline.timeline import chunk_audio_bounds

    words = [{"start": 0.0, "end": 0.5, "word": "a"}]
    with pytest.raises(ValueError, match="outside transcript"):
        chunk_audio_bounds({"word_start": 2, "word_end": 2}, words)
    with pytest.raises(ValueError, match="outside transcript"):
        chunk_audio_bounds({"word_start": 0, "word_end": 5}, words)


def test_chunk_audio_bounds_rejects_missing_range():
    from app.pipeline.timeline import chunk_audio_bounds

    with pytest.raises(ValueError, match="invalid word_start/word_end"):
        chunk_audio_bounds({}, [{"start": 0.0, "end": 0.5, "word": "a"}])


def test_markov_zero_step_is_identity():
    from app.mcp.heal_math import MarkovForecast

    model = MarkovForecast()
    model.update("ok")
    result = model.predict(0)
    assert result["steps"] == 0
    assert result["prob"] == {"ok": 1.0, "suspect": 0.0, "broken": 0.0}
    assert result["p_fail"] == 0.0
def test_timeline_explicit_cut_is_authoritative():
    from app.pipeline.timeline import build_visual_events
    from tests.conftest import make_words

    words = make_words(12, 2.0)
    chunk = {"id": "ck01-00", "word_start": 0, "word_end": 11,
             "index": 0, "chapter_index": 1, "style": "cinematic"}
    scenes = [
        {"id": "s0", "word_start": 0, "word_end": 5, "transition_in": "cut"},
        {"id": "s1", "word_start": 6, "word_end": 11, "transition_in": "crossfade"},
    ]
    candidates = {s["id"]: {"candidate_id": s["id"], "file": "/tmp/x.mp4",
                            "duration": 12, "source": "x"} for s in scenes}
    plan = {"events": [{"scene_id": "s0", "transition": "cut"},
                       {"scene_id": "s1", "transition": "fade"}]}
    events = build_visual_events(chunk, scenes, words,
                                 timeline_plan=plan, candidates=candidates)
    assert [e["transition"] for e in events] == ["cut", "fade"]


def test_timeline_explicit_zero_source_start_is_authoritative():
    from app.pipeline.timeline import build_visual_events
    from tests.conftest import make_words

    words = make_words(12, 2.0)
    chunk = {"id": "ck01-00", "word_start": 0, "word_end": 11,
             "index": 0, "chapter_index": 1, "style": "cinematic"}
    scenes = [{"id": "s0", "word_start": 0, "word_end": 11}]
    candidates = {"s0": {"candidate_id": "s0", "file": "/tmp/x.mp4",
                         "duration": 20, "source": "x"}}
    plan = {"events": [{"scene_id": "s0", "source_start": 0.0}]}
    events = build_visual_events(chunk, scenes, words,
                                 timeline_plan=plan, candidates=candidates)
    assert events[0]["source_start"] == 0.0


def test_sfx_out_of_range_word_end_is_skipped():
    from app.pipeline.audio import sfx_placements

    words = [{"start": 0.0, "end": 0.5, "word": "a"}]
    chunk = {"word_start": 0, "word_end": 0}
    plan = {"sfx": [{"word_start": 0, "word_end": 99, "timing": "at_word_end"}]}
    assert sfx_placements(plan, chunk, words, 0.0) == []


def test_caption_files_are_chunk_specific():
    import inspect
    from app.pipeline import render

    src = inspect.getsource(render.render_chunk_draft)
    assert 'os.path.join(rdir, "captions", str(chunk["id"]))' in src


def test_schema_rejects_non_finite_numbers():
    from app.llm.schemas import validate

    schema = {"type": "number", "minimum": 0}
    assert validate(float("nan"), schema)
    assert validate(float("inf"), schema)
    assert not validate(1.0, schema)


def test_clean_project_temp_does_not_claim_success_when_delete_fails(monkeypatch, tmp_path):
    import app.storage as storage

    wd = tmp_path / "work"
    (wd / "downloads").mkdir(parents=True)
    (wd / "render").mkdir()
    (wd / "downloads" / "x.bin").write_bytes(b"x")
    monkeypatch.setattr(storage, "work_dir", lambda _pid: wd)
    monkeypatch.setattr(storage, "delete_path", lambda _p: (0, 0))
    proj = {"id": "cycle3-clean", "cleanup": {
        "temp_deleted": 0, "temp_bytes_freed": 0, "done": False}}
    storage.clean_project_temp(proj)
    assert proj["cleanup"]["done"] is False
    assert proj["cleanup"]["errors"]


def test_purge_cache_does_not_count_failed_rmtree(monkeypatch, tmp_path):
    import app.storage as storage
    import app.paths as paths

    root = tmp_path / "cache"
    (root / "clips").mkdir(parents=True)
    (root / "clips" / "x.bin").write_bytes(b"1234")
    monkeypatch.setattr(paths, "cache_dir", lambda: root)
    monkeypatch.setattr(storage.shutil, "rmtree", lambda *a, **k: None)
    files, freed = storage.purge_cache()
    assert (root / "clips").exists()
    assert files == 0
    assert freed == 0


def test_create_project_rejects_resolution_aspect_mismatch(monkeypatch, tmp_path):
    import io
    from fastapi import HTTPException
    from fastapi.datastructures import UploadFile
    import server.main as main

    monkeypatch.setattr(main.app_config, "load", lambda: {
        "limits": {"upload_max_mb": 10},
        "defaults": {"resolutions": {"16:9": "1920x1080",
                                     "9:16": "1080x1920", "1:1": "1080x1080"}}})
    monkeypatch.setattr(main.paths, "home", lambda: tmp_path)
    monkeypatch.setattr(main, "new_project_id", lambda: "cycle3-aspect")
    monkeypatch.setattr(main, "slugify", lambda s: "audio")
    monkeypatch.setattr(main.ffmpeg, "probe",
                        lambda _p: {"duration": 1.0, "audio": {"codec": "pcm_s16le"}})
    audio = UploadFile(io.BytesIO(b"x"), filename="audio.wav")
    with pytest.raises(HTTPException) as exc:
        asyncio.run(main.create_project(
            audio=audio, style="cinematic", aspect="16:9",
            custom_style="", resolution="1080x1920", fps=30,
            scrapers="", providers=""))
    assert exc.value.status_code == 400
    assert "does not match aspect" in str(exc.value.detail)


def test_project_sse_cursor_advances_for_live_events():
    html = Path("server/static/index.html").read_text(encoding="utf-8")
    start = html.index("function appendFeed(ev){")
    end = html.index("\nfunction humanize(ev)", start)
    body = html[start:end]
    assert "const seq = Number(ev.seq||0);" in body
    assert "if(seq && seq<=curFeedSeq) return;" in body
    assert "if(seq) curFeedSeq = seq;" in body
