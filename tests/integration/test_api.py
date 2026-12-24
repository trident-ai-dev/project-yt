from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from tests.conftest import make_narration_wav
from app import config as app_config
from ytv2 import server as server_mod


@pytest.fixture()
def client(home, monkeypatch):
    # The shared home fixture initializes fresh public defaults.
    cfg = app_config.load()
    root = home / "v2home"
    monkeypatch.setattr(server_mod.config, "HOME", root)
    monkeypatch.setattr(server_mod.config, "CONFIG", root / "config.json")
    monkeypatch.setattr(server_mod.config, "SECRETS", root / "secrets.json")
    monkeypatch.setattr(server_mod.config, "PROJECTS", root / "projects")
    monkeypatch.setattr(server_mod.config, "UPLOADS", root / "uploads")
    monkeypatch.setattr(server_mod.config, "OUTPUTS", root / "outputs")
    server_mod.config.save(cfg)
    cfg["providers"] = [{
        "id": "p-test", "name": "Test provider", "type": "openai_compatible",
        "base_url": "https://example.test/v1", "priority": 50, "enabled": True,
        "default_model": "model-a", "models": ["model-a"],
    }]
    for cat, sid in (("stock", "universal_stock"), ("sfx", "universal_sfx"), ("music", "universal_music")):
        cfg["scrapers"][cat]["enabled"] = {sid: True}
    server_mod.config.save(cfg)

    monkeypatch.setattr(server_mod.pipeline, "start", lambda pid: True)
    monkeypatch.setattr(server_mod.pipeline, "cancel", lambda pid: False)
    monkeypatch.setattr(server_mod.pipeline, "running", lambda pid: False)
    monkeypatch.setattr(server_mod, "_models", lambda base, key: (["model-a", "model-b"], 1))

    with TestClient(server_mod.app) as c:
        yield c


class TestSystemEndpoints:
    def test_health(self, client):
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["version"].startswith("2.0.0-")

    def test_system_info_and_resources(self, client):
        info = client.get("/api/system/info")
        resources = client.get("/api/system/resources")
        assert info.status_code == 200
        assert resources.status_code == 200
        assert info.json()["ffmpeg"] is True
        assert resources.json()["storage"]["disk_free_bytes"] > 0

    def test_doctor_reports_actual_cloud_asr_and_provider_readiness(self, client):
        response = client.get("/api/doctor")
        assert response.status_code == 200
        body = response.json()
        assert body["ok"] is all(bool(item["ok"]) for item in body["checks"])
        assert {x["name"] for x in body["checks"]} >= {
            "FFmpeg", "NVIDIA Parakeet CTC ASR", "yt-dlp", "LLM provider"
        }
        assert all(isinstance(item["ok"], bool) for item in body["checks"])

    def test_ui_served(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "Project YT" in r.text


class TestProjects:
    def _upload(self, client, home, **data):
        wav = make_narration_wav(str(home / "nar.wav"), 1.0)
        with open(wav, "rb") as fh:
            return client.post(
                "/api/projects",
                files={"audio": ("narration.wav", fh, "audio/wav")},
                data={"style": "cinematic", "aspect": "16:9",
                      "resolution": "640x360", "fps": 24, **data},
            )

    def test_create_list_get_delete(self, client, home):
        r = self._upload(client, home)
        assert r.status_code == 200, r.text
        pid = r.json()["id"]
        assert r.json()["inputs"]["duration"] > 0.5
        assert any(p["id"] == pid for p in client.get("/api/projects").json()["projects"])
        assert client.get(f"/api/projects/{pid}").json()["inputs"]["style"] == "cinematic"
        assert self._upload(client, home, aspect="4:3").status_code == 400
        assert self._upload(client, home, aspect="9:16", resolution="640x360").status_code == 400
        bad = client.post("/api/projects",
                          files={"audio": ("bad.exe", b"MZ", "application/x-msdownload")},
                          data={"style": "cinematic", "aspect": "16:9"})
        assert bad.status_code == 400
        assert client.delete(f"/api/projects/{pid}").status_code == 200
        assert not client.get("/api/projects").json()["projects"]

    def test_upload_over_50mb_is_accepted_below_advertised_500mb_limit(
            self, client, home, monkeypatch):
        """Regression: the UI advertises 500 MB, so a 60 MiB WAV must not hit a 50 MB server cap."""
        class ChunkedUpload:
            filename = "long_narration.wav"

            def __init__(self, total_bytes):
                self.remaining = total_bytes

            async def read(self, size=1 << 20):
                count = min(size, self.remaining)
                self.remaining -= count
                return b"\0" * count if count else b""

        cfg = server_mod.config.load()
        cfg.setdefault("limits", {})["upload_max_mb"] = 500
        server_mod.config.save(cfg)
        uploaded_bytes = 60 * 1024 * 1024
        monkeypatch.setattr(
            server_mod.media, "probe",
            lambda _path: {
                "duration": 1379.08,
                "audio": {"codec": "pcm_s16le"},
                "video": None,
            },
        )
        result = asyncio.run(server_mod.create_project(
            audio=ChunkedUpload(uploaded_bytes),
            style="horror", aspect="16:9", custom_style="",
            resolution="640x360", fps=24,
            providers="p-test",
        ))
        assert result["inputs"]["duration"] == 1379.08
        saved = list(server_mod.config.UPLOADS.glob(f"{result['id']}-*.wav"))
        assert len(saved) == 1
        assert saved[0].stat().st_size == uploaded_bytes
        saved[0].unlink(missing_ok=True)

    def test_progress_logs_result_video_and_report(self, client, home):
        r = self._upload(client, home, style="vlog", aspect="9:16", resolution="360x640")
        assert r.status_code == 200
        pid = r.json()["id"]
        assert "percent" in client.get(f"/api/projects/{pid}/progress").json()
        assert isinstance(client.get(f"/api/projects/{pid}/events").json()["events"], list)
        assert "lines" in client.get(f"/api/projects/{pid}/logs").json()
        assert client.get(f"/api/projects/{pid}/video").status_code == 404
        assert client.get(f"/api/projects/{pid}/report").status_code == 404

    def test_cancel_pause_resume_contracts(self, client, home, monkeypatch):
        pid = self._upload(client, home).json()["id"]
        monkeypatch.setattr(server_mod.pipeline, "cancel", lambda _pid: True)
        assert client.post(f"/api/projects/{pid}/cancel").status_code == 200
        pid2 = self._upload(client, home).json()["id"]
        monkeypatch.setattr(server_mod.pipeline, "pause", lambda _pid: True)
        assert client.post(f"/api/projects/{pid2}/pause").status_code == 200
        pid3 = self._upload(client, home).json()["id"]
        monkeypatch.setattr(server_mod.pipeline, "resume", lambda _pid: True)
        assert client.post(f"/api/projects/{pid3}/resume").status_code == 200

    def test_sse_stream_uses_project_events(self, client, home):
        pid = self._upload(client, home).json()["id"]
        manifest = server_mod.config.project_dir(pid) / "manifest.json"
        obj = json.loads(manifest.read_text(encoding="utf-8"))
        obj["events"] = [{"seq": 1, "ts": time.time(), "type": "probe",
                          "project_id": pid, "data": {"ok": 1}}]
        manifest.write_text(json.dumps(obj), encoding="utf-8")
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        config = uvicorn.Config(server_mod.app, host="127.0.0.1", port=port, log_level="error")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.time() + 10
        while time.time() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1):
                    break
            except OSError:
                time.sleep(0.05)
        try:
            with httpx.Client(timeout=5) as http:
                with http.stream("GET", f"http://127.0.0.1:{port}/api/events/stream?project={pid}") as response:
                    assert response.status_code == 200
                    line = next((line for line in response.iter_lines() if line.startswith("data:")), None)
                    assert line is not None
                    assert json.loads(line[5:].strip())["type"] == "probe"
        finally:
            server.should_exit = True
            thread.join(timeout=5)
            assert not thread.is_alive()


class TestSettings:
    def test_provider_crud_and_model_discovery(self, client):
        preview = client.post("/api/settings/providers/models", json={
            "id": "", "base_url": "https://example.test/v1", "api_key": "not-persisted"})
        assert preview.status_code == 200
        assert preview.json()["models"] == ["model-a", "model-b"]
        saved = client.post("/api/settings/providers", json={
            "name": "Second", "type": "openai_compatible",
            "base_url": "https://example.test/v1", "api_key": "secret-test",
            "default_model": "model-a", "models": ["model-a"],
        })
        assert saved.status_code == 200
        pid = saved.json()["provider"]["id"]
        providers = client.get("/api/settings/providers").json()["providers"]
        assert not any("secret-test" in json.dumps(p) for p in providers)
        validated = client.post(f"/api/settings/providers/{pid}/validate")
        assert validated.status_code == 200
        assert validated.json()["ok"] is True
        assert client.delete(f"/api/settings/providers/{pid}").status_code == 200

    def test_provider_rejects_unknown_type(self, client):
        assert client.post("/api/settings/providers",
                           json={"name": "bad", "type": "nope"}).status_code == 400

    def test_media_registry_exposes_api_providers_and_no_legacy_scraper_switches(self, client):
        assert client.get("/api/settings/scrapers").status_code == 404
        registry = client.get("/api/media/registry")
        health = client.get("/api/media/health")
        assert registry.status_code == health.status_code == 200
        body = registry.json()
        assert {"providers", "summary", "checked_at"} <= set(body)
        assert {"stock", "sfx", "music"} <= set(body["providers"])
        stock_ids = {row["id"] for row in body["providers"]["stock"]}
        sfx_ids = {row["id"] for row in body["providers"]["sfx"]}
        assert {"pexels", "pixabay", "coverr"} <= stock_ids
        assert {"soundza", "freesound"} <= sfx_ids
        assert body == health.json()

    def test_settings_save_and_usage(self, client):
        assert client.post("/api/settings", json={"limits": {"workers": 2}}).status_code == 200
        assert client.get("/api/settings").json()["limits"]["workers"] == 2
        assert client.get("/api/settings/usage").status_code == 200

    def test_healer_contract_reports_v2_capabilities_truthfully(self, client):
        body = client.get("/api/settings/healer").json()
        assert {"engine", "stats", "scrapers", "history"} <= set(body)
        assert body["engine"]["available"] is False
        assert client.post("/api/settings/healer/probe").status_code == 501
        assert client.post("/api/settings/healer/reset").status_code == 501
        assert client.post("/api/settings/healer/heal/universal_stock").status_code == 501
        assert client.post("/api/settings/healer/reset/universal_stock").status_code == 501


def _write_v2_test_project(server_mod, pid, *, event_count=0, log_lines=0):
    project_dir = server_mod.config.project_dir(pid)
    project_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "id": pid, "status": "done", "created_at": time.time(),
        "updated_at": time.time(), "started_at": time.time(), "stages": {},
        "events": [{"seq": i + 1, "ts": time.time(), "type": "test",
                    "project_id": pid, "data": {}} for i in range(event_count)],
    }
    (project_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (project_dir / "pipeline.log").write_text(
        "".join(f"line-{i}\n" for i in range(log_lines)), encoding="utf-8"
    )
    return project_dir


def test_project_event_and_log_limits_are_bounded(client):
    from ytv2 import server as server_mod
    import shutil

    pid = "yt-pagination-audit"
    project_dir = _write_v2_test_project(server_mod, pid, event_count=7, log_lines=7)
    try:
        assert client.get(f"/api/projects/{pid}/events?limit=0").json()["events"] == []
        assert client.get(f"/api/projects/{pid}/events?limit=-5").json()["events"] == []
        assert [e["seq"] for e in client.get(f"/api/projects/{pid}/events?limit=2").json()["events"]] == [6, 7]
        assert client.get(f"/api/projects/{pid}/logs?lines=0").json()["lines"] == []
        assert client.get(f"/api/projects/{pid}/logs?lines=-5").json()["lines"] == []
        assert client.get(f"/api/projects/{pid}/logs?lines=2").json()["lines"] == ["line-5", "line-6"]
        assert len(client.get(f"/api/projects/{pid}/events?limit=9999").json()["events"]) == 7
    finally:
        shutil.rmtree(project_dir, ignore_errors=True)


def test_event_stream_rejects_path_like_project_ids(client):
    response = client.get("/api/events/stream?project=../../etc/passwd")
    assert response.status_code == 404


def test_stop_endpoint_requests_managed_uvicorn_shutdown(client):
    from types import SimpleNamespace
    from ytv2 import server as server_mod

    old = getattr(server_mod.app.state, "uvicorn_server", None)
    fake_server = SimpleNamespace(should_exit=False)
    server_mod.app.state.uvicorn_server = fake_server
    try:
        response = client.post("/api/server/stop")
        assert response.status_code == 200
        assert response.json()["stopping"] is True
        assert fake_server.should_exit is True
    finally:
        if old is None:
            try:
                delattr(server_mod.app.state, "uvicorn_server")
            except AttributeError:
                pass
        else:
            server_mod.app.state.uvicorn_server = old


def test_delete_refuses_to_remove_files_while_pipeline_is_still_running(
    client, monkeypatch,
):
    from types import SimpleNamespace
    import shutil
    from ytv2 import server as server_mod

    pid = "yt-delete-running-audit"
    project_dir = _write_v2_test_project(server_mod, pid)
    ticks = iter((100.0, 116.0))
    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(server_mod.pipeline, "cancel", lambda _pid: True)
    monkeypatch.setattr(server_mod.pipeline, "running", lambda _pid: True)
    monkeypatch.setattr(server_mod, "time", SimpleNamespace(time=lambda: next(ticks)))
    monkeypatch.setattr(server_mod.asyncio, "sleep", no_sleep)
    try:
        response = client.delete(f"/api/projects/{pid}")
        assert response.status_code == 409
        assert project_dir.exists()
        assert (project_dir / "manifest.json").is_file()
    finally:
        shutil.rmtree(project_dir, ignore_errors=True)


class TestCreateProjectSelectionContracts:
    def _create_with_legacy_scraper_field(self, client, home, scraper_value):
        from tests.conftest import make_narration_wav
        wav = make_narration_wav(str(home / "legacy-selection.wav"), 1.0)
        with open(wav, "rb") as fh:
            return client.post(
                "/api/projects",
                data={"scrapers": scraper_value, "providers": "p-test"},
                files={"audio": ("voice.wav", fh, "audio/wav")},
            )

    def test_legacy_empty_scraper_field_is_ignored_and_media_api_health_selects_sources(self, client, home):
        response = self._create_with_legacy_scraper_field(client, home, "")
        assert response.status_code == 200, response.text
        inputs = response.json()["inputs"]
        assert "scrapers" not in inputs
        assert inputs["llm_providers"] == ["p-test"]

    def test_legacy_partial_scraper_field_is_ignored_by_v2_api_pipeline(self, client, home):
        response = self._create_with_legacy_scraper_field(client, home, "universal_stock,universal_sfx")
        assert response.status_code == 200, response.text
        inputs = response.json()["inputs"]
        assert "scrapers" not in inputs
        assert inputs["llm_providers"] == ["p-test"]

    def test_omitted_source_fields_keep_compatible_enabled_defaults(self, client, monkeypatch):
        monkeypatch.setattr(server_mod.media, "probe", lambda _path: {
            "duration": 12.0, "audio": True, "video": False, "size": 1,
            "audio_duration": 12.0, "video_duration": 0.0,
            "width": 0, "height": 0, "bit_rate": 0,
        })
        response = client.post(
            "/api/projects",
            files={"audio": ("voice.mp3", b"fixture bytes", "audio/mpeg")},
        )
        assert response.status_code == 200, response.text
        inputs = response.json()["inputs"]
        assert "scrapers" not in inputs
        assert inputs["llm_providers"] == ["p-test"]


class TestDownloadReviewReplacementEndpoints:
    def _pending_video_project(self, home):
        pid = "yt-review-clip"
        server_mod.config.ensure_dirs(pid)
        assets_dir = server_mod.config.work_dir(pid) / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)
        old_path = assets_dir / "video-000.mp4"
        old_path.write_bytes(b"old footage bytes")
        row = {
            "kind": "video", "index": 0, "query": "empty hallway",
            "duration": 4.0, "scene_id": "scene-a",
            "path": str(old_path), "title": "Old footage", "source": "old source",
            "id": "old-footage", "pick": {"id": "old-footage", "title": "Old footage"},
        }
        manifest = {
            "id": pid, "status": "awaiting_review",
            "inputs": {"style": "cinematic", "duration": 4.0, "aspect": "16:9"},
            "blueprint": {
                "scenes": [{"id": "scene-a", "visuals": [{"query": "empty hallway", "duration": 4.0}]}],
                "music": [],
            },
            "download_checkpoint": {"rows": [row]},
            "selection_checkpoint": {"jobs": [{"kind": "video", "index": 0, "pick": row["pick"]}]},
            "assets": {"video": [row]},
            "stages": {"download": {"status": "awaiting_review"}},
            "download_review": {
                "state": "pending", "decision": None, "attempt": 1,
                "coverage": {
                    "stock_footage": {"planned": 1, "found_and_verified": 1, "missing": 0, "missing_indices": []},
                    "music": {"planned": 0, "found_and_verified": 0, "missing": 0, "missing_indices": []},
                    "sfx": {"planned": 0, "found_and_verified": 0, "missing": 0, "missing_indices": []},
                },
                "items": [{
                    "index": 0, "kind": "video", "category": "stock_footage",
                    "query": "empty hallway", "scene_id": "scene-a", "duration": 4.0,
                    "found": True, "user_removed": False, "title": "Old footage", "source": "old source",
                }],
            },
        }
        server_mod.pipeline._save(pid, manifest)
        return pid, old_path

    def test_footage_preview_streams_only_selected_review_clip(self, client, home, monkeypatch):
        pid, old_path = self._pending_video_project(home)
        monkeypatch.setattr(server_mod.media, "probe", lambda _path: {"video": True, "duration": 4.0})
        response = client.get(f"/api/projects/{pid}/download-review/video/0")
        assert response.status_code == 200
        assert response.content == b"old footage bytes"
        assert response.headers["cache-control"] == "no-store"

    def test_pipeline_replace_endpoint_passes_exact_slot(self, client, home, monkeypatch):
        pid, _old_path = self._pending_video_project(home)
        calls = []
        monkeypatch.setattr(
            server_mod.pipeline, "start_targeted_asset_replacement",
            lambda project_id, kind, index: calls.append((project_id, kind, index)) or True,
        )
        response = client.post(
            f"/api/projects/{pid}/download-review/assets/video/0/replace-by-pipeline"
        )
        assert response.status_code == 200, response.text
        assert calls == [(pid, "video", 0)]
        assert response.json()["mode"] == "targeted_replacement"

    def test_manual_footage_upload_updates_only_selected_slot(self, client, home, monkeypatch):
        pid, old_path = self._pending_video_project(home)
        monkeypatch.setattr(server_mod.media, "probe", lambda _path: {
            "video": True, "video_duration": 6.0, "duration": 6.0,
        })
        monkeypatch.setattr(server_mod.media, "assess_video_file",
                            lambda *_args, **_kwargs: (True, "ok", {}))
        response = client.post(
            f"/api/projects/{pid}/download-review/assets/video/0/replace",
            files={"file": ("new-clip.mp4", b"new validated footage", "video/mp4")},
        )
        assert response.status_code == 200, response.text
        saved = server_mod._load(pid)
        rows = saved["download_checkpoint"]["rows"]
        assert len(rows) == 1
        assert rows[0]["user_selected"] is True
        assert Path(rows[0]["path"]).read_bytes() == b"new validated footage"
        assert saved["download_review"]["state"] == "pending"
        assert saved["download_review"]["items"][0]["found"] is True
        assert saved["download_review"]["items"][0]["title"] == "new-clip.mp4"
        assert saved["status"] == "awaiting_review"
        assert not old_path.exists()
    def test_proceed_is_blocked_while_single_asset_pipeline_replacement_runs(self, client, home):
        pid, _old_path = self._pending_video_project(home)
        project = server_mod._load(pid)
        project["targeted_asset_replacement"] = {"status": "running", "kind": "video", "index": 0}
        server_mod.pipeline._save(pid, project)
        response = client.post(f"/api/projects/{pid}/download-review", json={"decision": "proceed"})
        assert response.status_code == 409
        assert "replacement to finish" in response.json()["detail"].lower()


    def test_proceed_accepts_zero_planned_music_and_sfx_categories(self, client, home, monkeypatch):
        pid, _old_path = self._pending_video_project(home)
        calls = []
        monkeypatch.setattr(
            server_mod.pipeline, "decide_download_review",
            lambda project_id, decision: calls.append((project_id, decision)) or True,
        )
        response = client.post(
            f"/api/projects/{pid}/download-review", json={"decision": "proceed"}
        )
        assert response.status_code == 200, response.text
        assert response.json()["decision"] == "proceed"
        assert calls == [(pid, "proceed")]

    def test_proceed_still_blocks_missing_assets_from_nonempty_plan(self, client, home, monkeypatch):
        pid, _old_path = self._pending_video_project(home)
        project = server_mod._load(pid)
        project["download_review"]["coverage"]["sfx"] = {
            "planned": 2, "found_and_verified": 1, "missing": 1,
            "missing_indices": [1],
        }
        server_mod.pipeline._save(pid, project)
        calls = []
        monkeypatch.setattr(
            server_mod.pipeline, "decide_download_review",
            lambda project_id, decision: calls.append((project_id, decision)) or True,
        )
        response = client.post(
            f"/api/projects/{pid}/download-review", json={"decision": "proceed"}
        )
        assert response.status_code == 409
        assert "SFX 1/2" in response.json()["detail"]
        assert calls == []
