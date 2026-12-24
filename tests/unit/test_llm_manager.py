"""LLM API manager tests: routing, validation, retry/backoff, failover,
cooldowns, structured repair, caching, secret handling (spec §7/§8/§10/§11)."""
from __future__ import annotations

import json
import time

import pytest

from app import config as app_config
from app.llm import adapters, manager as llm_manager
from app.llm.adapters import LLMError
from app.llm.manager import LLMManager, LLMOperationError
from app.llm.ops import OPERATIONS


def make_provider(manager: LLMManager, pid: str, name: str, priority: int,
                  type_: str = "mock", **kw) -> dict:
    rec = llm_manager.default_provider(type_, name, priority=priority)
    rec["id"] = pid
    rec["models"] = rec.get("models") or ["mock-model-1"]
    rec["default_model"] = rec.get("default_model") or "mock-model-1"
    rec.update(kw)
    manager.upsert_provider(rec)
    return rec


def mock_ok(op_schema):
    """Script a mock provider that returns valid JSON for any op."""

    def handler(messages, params):
        text = "\n".join(m.get("content", "") for m in messages if m["role"] == "user")
        import re
        m = re.search(r"OPERATION_ID:\s*([a-z_]+)", text)
        op = m.group(1)
        from tests.unit.payload_factory import build
        out = build(op, text, {})
        return {"text": json.dumps(out), "usage": {"tokens_in": 10, "tokens_out": 20},
                "model": "mock-model-1"}

    return handler


class TestRegistry:
    def test_upsert_and_strip_key(self, home):
        m = LLMManager()
        rec = m.upsert_provider({
            "name": "Test", "type": "mock", "api_key": "secret-abc-123456",
            "models": ["m1"],
        })
        saved = m.get_provider(rec["id"])
        assert "api_key" not in json.dumps(saved)
        from app.config import get_secret
        assert get_secret(rec["id"]) == "secret-abc-123456"

    def test_unknown_type_rejected(self, home):
        m = LLMManager()
        with pytest.raises(ValueError):
            m.upsert_provider({"name": "x", "type": "carrier_pigeon"})

    def test_delete(self, home):
        m = LLMManager()
        rec = m.upsert_provider({"name": "T", "type": "mock", "api_key": "k-abcdef123456"})
        m.delete_provider(rec["id"])
        assert m.get_provider(rec["id"]) is None
        from app.config import get_secret
        assert get_secret(rec["id"]) is None


class TestFailover:
    def test_priority_order_and_fallback(self, home):
        m = LLMManager()

        adapters.MOCK_ROUTES["p1"] = lambda msg, p: (_ for _ in ()).throw(
            LLMError("server", "boom 500"))
        adapters.MOCK_ROUTES["p2"] = mock_ok(None)
        make_provider(m, "p1", "broken", 10)
        make_provider(m, "p2", "good", 20)
        value, meta = m.run_operation("chunk_review", {"chunk_id": "x"},
                                      project_id="t1")
        assert value["pass"] is True
        assert meta["provider"] == "p2"
        assert meta["fallbacks"] == 1
        assert m.get_provider("p2")["health"]["status"] == "ok"

    def test_rate_limit_retry_then_failover(self, home, monkeypatch):
        m = LLMManager()
        monkeypatch.setattr(llm_manager.time, "sleep", lambda s: None)
        adapters.MOCK_ROUTES["p1"] = lambda msg, p: (_ for _ in ()).throw(
            LLMError("rate_limit", "429 slow down"))
        adapters.MOCK_ROUTES["p2"] = mock_ok(None)
        make_provider(m, "p1", "limited", 10)
        make_provider(m, "p2", "good", 20)
        value, meta = m.run_operation("chunk_review", {"chunk_id": "x"},
                                      project_id="t2")
        assert meta["provider"] == "p2"
        h = m.get_provider("p1")["health"]
        assert h["status"] == "degraded"
        assert h["cooldown_until"] > time.time()  # in cooldown now

    def test_auth_failure_marks_broken_and_skipped(self, home):
        m = LLMManager()
        adapters.MOCK_ROUTES["p1"] = lambda msg, p: (_ for _ in ()).throw(
            LLMError("auth", "invalid key"))
        adapters.MOCK_ROUTES["p2"] = mock_ok(None)
        make_provider(m, "p1", "badkey", 5)
        make_provider(m, "p2", "good", 20)
        value, meta = m.run_operation("chunk_review", {"chunk_id": "x"})
        assert meta["provider"] == "p2"
        assert m.get_provider("p1")["health"]["status"] == "broken"
        # broken providers are never eligible again
        candidates = m._candidates(OPERATIONS["chunk_review"])
        assert all(c[0]["id"] != "p1" for c in candidates)

    def test_no_provider_configured(self, home):
        cfg = app_config.load()
        cfg["providers"] = []
        app_config.save(cfg)
        m = LLMManager()
        with pytest.raises(LLMOperationError):
            m.run_operation("chunk_review", {"chunk_id": "x"})

    def test_all_fail_raises(self, home, monkeypatch):
        monkeypatch.setattr(llm_manager.time, "sleep", lambda s: None)
        cfg = app_config.load()
        cfg["providers"] = []
        app_config.save(cfg)
        m = LLMManager()
        adapters.MOCK_ROUTES["p1"] = lambda msg, p: (_ for _ in ()).throw(
            LLMError("connection", "refused"))
        adapters.MOCK_ROUTES["p2"] = lambda msg, p: (_ for _ in ()).throw(
            LLMError("timeout", "timed out"))
        make_provider(m, "p1", "a", 5)
        make_provider(m, "p2", "b", 10)
        with pytest.raises(LLMOperationError) as excinfo:
            m.run_operation("chunk_review", {"chunk_id": "x"})
        assert len(excinfo.value.attempts) >= 2


class TestStructuredOutput:
    def test_invalid_json_repaired(self, home):
        m = LLMManager()
        state_box = {"n": 0}

        def flaky(messages, params):
            state_box["n"] += 1
            if state_box["n"] == 1:
                return {"text": "{ definitely not json", "usage": {},
                        "model": "m"}
            text = "\n".join(x.get("content", "") for x in messages if x["role"] == "user")
            import re
            op = re.search(r"OPERATION_ID:\s*([a-z_]+)", text).group(1)
            from tests.unit.payload_factory import build
            return {"text": json.dumps(build(op, text, {})), "usage": {},
                    "model": "m"}

        adapters.MOCK_ROUTES["p1"] = flaky
        make_provider(m, "p1", "flaky", 5)
        value, meta = m.run_operation("chunk_review", {"chunk_id": "x"})
        assert value["pass"] is True
        assert state_box["n"] >= 2  # repair retry happened

    def test_schema_violation_repaired(self, home):
        m = LLMManager()
        state_box = {"n": 0}

        def schema_breaker(messages, params):
            state_box["n"] += 1
            if state_box["n"] == 1:
                return {"text": json.dumps({"pass": "not-a-bool"}),
                        "usage": {}, "model": "m"}
            from tests.unit.payload_factory import build
            import re
            text = "\n".join(x.get("content", "") for x in messages if x["role"] == "user")
            op = re.search(r"OPERATION_ID:\s*([a-z_]+)", text).group(1)
            return {"text": json.dumps(build(op, text, {})), "usage": {}, "model": "m"}

        adapters.MOCK_ROUTES["p1"] = schema_breaker
        make_provider(m, "p1", "breaker", 5)
        value, _ = m.run_operation("chunk_review", {"chunk_id": "x"})
        assert value["pass"] is True


class TestCaching:
    def test_deterministic_cache(self, home):
        m = LLMManager()

        adapters.MOCK_ROUTES["p1"] = lambda msg, p: mock_ok(None)(msg, p)
        make_provider(m, "p1", "cacher", 5)
        ctx = {"chunk_id": "ck01-00", "chunk_duration": 30, "style": "cinematic",
               "chapter_title": "x", "chapter_mood": "calm", "words": [],
               "word_index_base": 0, "total_chunk_words": 0, "theme": ""}
        v1, meta1 = m.run_operation("chunk_planning", ctx, project_id="t")
        v2, meta2 = m.run_operation("chunk_planning", ctx, project_id="t")
        assert meta1["cached"] is False
        assert meta2["cached"] is True
        assert v1 == v2

    def test_cache_invalidated_by_input_change(self, home):
        m = LLMManager()
        adapters.MOCK_ROUTES["p1"] = lambda msg, p: mock_ok(None)(msg, p)
        make_provider(m, "p1", "cacher", 5)
        ctx = {"chunk_id": "ck01-00", "chunk_duration": 30, "style": "cinematic",
               "chapter_title": "x", "chapter_mood": "calm", "words": [],
               "word_index_base": 0, "total_chunk_words": 0, "theme": ""}
        m.run_operation("chunk_planning", ctx)
        ctx2 = dict(ctx, chapter_mood="mysterious")
        _, meta2 = m.run_operation("chunk_planning", ctx2)
        assert meta2["cached"] is False


class TestMetricsAndSecrets:
    def test_metrics_recorded(self, home):
        from app.llm import metrics
        metrics.record({"op": "x", "status": "ok", "tokens_in": 10})
        totals = metrics.totals()
        assert totals["calls"] >= 1

    def test_redaction(self, home):
        from app import logs
        token = "sk-" + "topsecret999"
        logs.register_secret(token)
        assert token not in logs.redact("key " + token + " here")
        assert "***REDACTED***" in logs.redact("key " + token + " here")

    def test_sk_tokens_and_formatter_failures_never_leak(self, home, monkeypatch):
        import logging
        from app import logs
        token = "sk-" + "regression-secret123"
        assert token not in logs.redact(f"provider returned {token}")
        formatter = logs.RedactingFormatter("%(message)s")
        record = logging.LogRecord("test", logging.ERROR, __file__, 1,
                                   f"provider returned {token}", (), None)
        monkeypatch.setattr(logs, "redact", lambda _text: (_ for _ in ()).throw(RuntimeError("forced")))
        rendered = formatter.format(record)
        assert token not in rendered
        assert "redaction failed" in rendered.lower()


def test_provider_adapter_endpoints_do_not_duplicate_api_segments():
    assert adapters._openai_endpoint("https://api.openai.com/v1", "models") == "https://api.openai.com/v1/models"
    assert adapters._openai_endpoint("https://api.openai.com/v1/models", "models") == "https://api.openai.com/v1/models"
    assert adapters._anthropic_endpoint("https://api.anthropic.com") == "https://api.anthropic.com/v1/messages"
    assert adapters._anthropic_endpoint("https://api.anthropic.com/v1") == "https://api.anthropic.com/v1/messages"
    assert adapters._anthropic_models_endpoint("https://api.anthropic.com/v1") == "https://api.anthropic.com/v1/models"
    assert adapters._anthropic_models_endpoint("https://api.anthropic.com/v1/models") == "https://api.anthropic.com/v1/models"
    assert adapters._ollama_endpoint("http://localhost:11434", "chat") == "http://localhost:11434/api/chat"
    assert adapters._ollama_endpoint("http://localhost:11434/api", "chat") == "http://localhost:11434/api/chat"
    assert adapters._ollama_endpoint("http://localhost:11434/api/chat", "chat") == "http://localhost:11434/api/chat"
