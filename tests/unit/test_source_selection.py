"""Source-selection tests — the user chooses exactly which scrapers and
LLM providers take part in a video generation."""
from __future__ import annotations

import pytest

from app import state
from app.ids import new_project_id
from app.llm import adapters
from app.llm.manager import LLMManager, default_provider
from app.mcp import (load_builtin_scrapers, list_scrapers, parallel_search,
                     set_enabled)


from app.mcp.base import BaseScraper, make_candidate
from app.mcp.registry import register, unregister


def _make_test_scraper(sid: str) -> BaseScraper:
    class S(BaseScraper):
        id = sid
        name = sid
        category = "stock"

        def search(self, query, opts=None):
            return [make_candidate("c-" + sid, sid, "stock", title=sid,
                                   duration=8, width=1920, height=1080,
                                   direct_url="https://example.invalid/" + sid + ".mp4")]

        def health(self):
            return {"status": "ok", "message": "fine"}

    try:
        register(S())
    except ValueError:
        pass
    return S()


@pytest.fixture(autouse=True)
def fresh(home):
    load_builtin_scrapers()
    for s in list_scrapers():
        set_enabled(s.id, s.is_synthetic)   # hermetic: web scrapers off
    for sid in ("seltest_a", "seltest_b", "seltest_c"):
        unregister(sid)
        _make_test_scraper(sid)
    yield
    for sid in ("seltest_a", "seltest_b", "seltest_c"):
        unregister(sid)


class TestScraperAllowlist:
    def test_only_selected_scrapers_search(self, home):
        """When a project selects specific scraper ids, ONLY those run —
        no other scraper participates, no matter its health."""
        allow = ["seltest_a"]
        res = parallel_search("stock", ["ocean waves"],
                              {"scrapers": allow, "timeout_s": 10},
                              max_per_scraper=4)
        assert set(res["searched"]) == set(allow), (
            f"searched {res['searched']}, expected only {allow}")
        # every non-selected scraper is reported as skipped, honestly
        skipped_ids = {sk["id"] for sk in res["skipped"]}
        for sid in ("seltest_b", "seltest_c"):
            assert sid in skipped_ids

    def test_empty_selection_searches_nothing(self, home):
        res = parallel_search("stock", ["ocean"],
                              {"scrapers": [], "timeout_s": 10})
        assert res["candidates"] == [] and res["searched"] == []
        assert any(sk["id"] == "seltest_a" for sk in res["skipped"])

    def test_no_selection_means_all_enabled(self, home):
        res = parallel_search("stock", ["ocean"],
                              {"timeout_s": 10}, max_per_scraper=3)
        assert "seltest_a" in res["searched"]
        assert "seltest_b" in res["searched"]

    def test_global_toggle_still_respected_within_allowlist(self, home):
        set_enabled("seltest_a", False)            # globally disabled
        res = parallel_search("stock", ["ocean"],
                              {"scrapers": ["seltest_a", "seltest_b"], "timeout_s": 10})
        assert "seltest_a" not in res["searched"]
        assert "seltest_a" in {sk["id"] for sk in res["skipped"]}
        assert "seltest_b" in res["searched"]

    def test_pipeline_opts_carry_selection(self, home):
        """The stages' _opts() must forward the project's scraper selection
        to every search call."""
        from app.pipeline.stages import _opts
        proj = {"inputs": {"width": 320, "height": 180, "fps": 24,
                           "aspect_num": 16 / 9, "scrapers": ["stock_x"]}}
        opts = _opts(proj)
        assert opts["scrapers"] == ["stock_x"]
        proj2 = {"inputs": {"width": 320, "height": 180, "fps": 24,
                            "aspect_num": 16 / 9}}
        assert "scrapers" not in _opts(proj2)


class TestProviderSelection:
    def test_manager_restricts_candidates(self, home):
        m = LLMManager()
        for pid in ("sel_a", "sel_b", "sel_c"):
            rec = default_provider("mock", f"P {pid}", priority=10)
            rec["id"] = pid
            rec["models"] = ["mock-model-1"]
            rec["default_model"] = "mock-model-1"
            m.upsert_provider(rec)
        profile = __import__("app.llm.ops", fromlist=["OPERATIONS"]).OPERATIONS["chunk_review"]
        allowed = m._candidates(profile, provider_ids=["sel_a"])
        assert {c[0]["id"] for c in allowed} == {"sel_a"}
        allowed2 = m._candidates(profile, provider_ids=["sel_b", "sel_c"])
        assert {c[0]["id"] for c in allowed2} == {"sel_b", "sel_c"}

    def test_project_selection_drives_llm_calls(self, home, monkeypatch):
        """The pipeline's ctx.llm must pass the project's provider list to
        the manager."""
        from app.pipeline import context
        proj = state.new_project(new_project_id(), {
            "style": "cinematic", "llm_providers": ["only_this_one"]})
        assert context._project_provider_ids(proj) == ["only_this_one"]
        proj2 = state.new_project(new_project_id(), {"style": "cinematic"})
        assert context._project_provider_ids(proj2) is None
        # and select.py's helper agrees
        from app.mcp.select import _project_providers
        assert _project_providers(proj) == ["only_this_one"]

    def test_run_operation_respects_provider_ids(self, home):
        """A real op run with a restricted provider list only touches the
        allowed provider — even when others are higher priority."""
        m = LLMManager()
        calls = {"a": 0, "b": 0}

        def mock_ok(messages, params):
            import json as _json
            from tests.unit.payload_factory import build
            import re as _re
            text = " ".join(x.get("content", "") for x in messages
                             if x["role"] == "user")
            op = _re.search(r"OPERATION_ID:\s*([a-z_]+)", text).group(1)
            return {"text": _json.dumps(build(op, text, {})),
                    "usage": {"tokens_in": 1, "tokens_out": 1},
                    "model": "mock-model-1"}

        def handler_a(messages, params):
            calls["a"] += 1
            return mock_ok(messages, params)

        def handler_b(messages, params):
            calls["b"] += 1
            return mock_ok(messages, params)

        adapters.MOCK_ROUTES["sel_a"] = handler_a
        adapters.MOCK_ROUTES["sel_b"] = handler_b
        for pid, name in (("sel_a", "A"), ("sel_b", "B")):
            rec = default_provider("mock", name, priority=5)
            rec["id"] = pid
            rec["models"] = ["mock-model-1"]
            rec["default_model"] = "mock-model-1"
            m.upsert_provider(rec)
        # selection = B only → A (equal priority, listed first) must NOT run
        value, meta = m.run_operation("chunk_review", {"chunk_id": "x"},
                                      provider_ids=["sel_b"])
        assert value["pass"] is True
        assert meta["provider"] == "sel_b"
        assert calls["a"] == 0 and calls["b"] == 1

    def test_restricted_to_missing_provider_raises(self, home):
        m = LLMManager()
        rec = default_provider("mock", "P", priority=5)
        rec["id"] = "exists"
        rec["models"] = ["mock-model-1"]
        rec["default_model"] = "mock-model-1"
        m.upsert_provider(rec)
        from app.llm.manager import LLMOperationError
        with pytest.raises(LLMOperationError) as excinfo:
            m.run_operation("chunk_review", {"chunk_id": "x"},
                            provider_ids=["does_not_exist"])
        assert "selected" in str(excinfo.value)


@pytest.fixture()
def client(home, monkeypatch):
    from fastapi.testclient import TestClient
    from server import main as server_mod
    v2cfg = server_mod._v2.config
    v2home = home / "v2home"
    v2paths = {
        "HOME": v2home,
        "CONFIG": v2home / "config.json",
        "SECRETS": v2home / "secrets.json",
        "PROJECTS": v2home / "projects",
        "UPLOADS": v2home / "uploads",
        "OUTPUTS": v2home / "outputs",
    }
    for name, value in v2paths.items():
        monkeypatch.setattr(v2cfg, name, value)
    cfg = {"limits": {"upload_max_mb": 50},
           "defaults": {"resolutions": {"16:9": "640x360", "9:16": "360x640", "1:1": "360x360"}},
           "scrapers": {"stock": {"enabled": {"universal_stock": True}},
                        "sfx": {"enabled": {"universal_sfx": True}},
                        "music": {"enabled": {"universal_music": True}}},
           "providers": [{"id": "test-provider", "name": "Test", "type": "openai_compatible", "enabled": True}]}
    v2cfg.atomic_json(v2cfg.CONFIG, cfg)
    monkeypatch.setattr(server_mod._v2.pipeline, "start", lambda pid: True)
    app = server_mod.create_app(exit_cb=lambda: None, start_healer=False)
    with TestClient(app) as c:
        yield c


class TestAPIAndE2ESelection:
    def test_create_project_stores_selection(self, client, home):
        from tests.conftest import make_narration_wav
        wav = make_narration_wav(str(home / "n.wav"), 1.0)
        with open(wav, "rb") as fh:
            r = client.post("/api/projects",
                            files={"audio": ("n.wav", fh, "audio/wav")},
                            data={"style": "cinematic", "aspect": "16:9",
                                  "resolution": "640x360",
                                  "providers": "test-provider"})
        assert r.status_code == 200, r.text
        pid = r.json()["id"]
        got = client.get(f"/api/projects/{pid}").json()
        assert "scrapers" not in got["inputs"]
        assert got["inputs"]["llm_providers"] == ["test-provider"]

    def test_pipeline_uses_selected_scrapers_only(self, home, monkeypatch):
        """Selection wiring only: downloading generated media is outside this
        assertion and belongs to the dedicated media/render tests."""
        from app.mcp import select as mcp_select

        def _fake_download(proj, cand, opts=None, requirements=None):
            path = home / "selected.mp4"
            path.write_bytes(b"selection-test")
            return {"path": str(path), "size_bytes": path.stat().st_size}

        monkeypatch.setattr(mcp_select, "_download_candidate", _fake_download)
        monkeypatch.setattr(
            mcp_select.prerate,
            "gate_footage",
            lambda proj, scene, candidates, requirements=None: (
                candidates,
                {"technical_rejected": 0, "semantic_rejected": 0,
                 "hard_rejected": 0, "skipped": "selection-test", "calls": 0},
            ),
        )
        load_builtin_scrapers()
        for s in list_scrapers():
            set_enabled(s.id, s.is_synthetic)
        proj = state.new_project(new_project_id(), {
            "style": "cinematic", "width": 320, "height": 180, "fps": 24,
            "aspect_num": 16 / 9, "audio_name": "x", "audio_path": "",
            "scrapers": ["stock_synthetic"]})
        scene = {"id": "ck01-00-s000", "index": 0, "intent": "Ocean waves",
                 "visual_subject": "ocean", "keywords": ["ocean", "waves"],
                 "style": "cinematic", "min_duration": 6, "max_duration": 20,
                 "word_start": 0, "word_end": 10}
        # selection flows through _opts → parallel_search
        from app.pipeline.stages import _opts
        opts = _opts(proj)
        assert opts["scrapers"] == ["stock_synthetic"]
        # Selection wiring must not invoke live web discovery; reach is tested
        # independently and is outside this scraper-allowlist contract.
        opts["enable_reach"] = False
        got = mcp_select.acquire_footage_candidate(proj, scene, opts,
                                                   used_sources=set())
        cand = got[0]
        assert cand["scraper_id"] == "stock_synthetic"
