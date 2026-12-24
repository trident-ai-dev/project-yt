"""Timeout robustness tests (found via the real NVIDIA NIM E2E).

Reasoning models (nemotron-3-ultra) take 5-120s per response; a
hard-coded 120s timeout + no-retry-on-timeout killed single-provider
projects with "all providers failed". Now:
  - the request timeout comes from config limits.llm_timeout_s
    (default 300)
  - a timeout triggers a same-provider retry (bounded by the op's
    same_provider_retries) before failing over / failing
"""
from __future__ import annotations

import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app import config as app_config  # noqa: E402
from app.llm import adapters  # noqa: E402
from app.llm.adapters import LLMError  # noqa: E402


class TestRequestTimeoutConfig:
    def test_default_is_300(self, home):
        cfg = app_config.load()
        assert cfg["limits"]["llm_timeout_s"] == 300

    def test_adapter_uses_config_timeout(self, home, monkeypatch):
        cfg = app_config.load()
        cfg["limits"]["llm_timeout_s"] = 45
        app_config.save(cfg)
        assert adapters._request_timeout() == 45.0

    def test_explicit_timeout_overrides_config(self, home):
        http = adapters.ProviderHTTP(timeout=12.0)
        assert http._t() == 12.0

    def test_floor_of_30s(self, home):
        cfg = app_config.load()
        cfg["limits"]["llm_timeout_s"] = 5
        app_config.save(cfg)
        assert adapters._request_timeout() == 30.0


class TestTimeoutRetry:
    def test_timeout_retried_same_provider_then_succeeds(self, home):
        """One slow timeout must not kill a single-provider project."""
        from app.llm import adapters as ad
        from app.llm.manager import LLMManager

        cfg = app_config.load()
        cfg["providers"] = []
        app_config.save(cfg)
        m = LLMManager()
        m.upsert_provider({"name": "P", "type": "mock", "id": "p1",
                           "priority": 5, "models": ["m"],
                           "default_model": "m"})
        box = {"n": 0}

        def flaky(msg, params):
            box["n"] += 1
            if box["n"] == 1:
                raise LLMError("timeout", "slow reasoning model")
            from tests.unit.payload_factory import build
            import json, re
            text = "\n".join(x.get("content", "") for x in msg
                             if x["role"] == "user")
            op = re.search(r"OPERATION_ID:\s*([a-z_]+)", text).group(1)
            return {"text": json.dumps(build(op, text, {})), "usage": {},
                    "model": "m"}

        ad.MOCK_ROUTES["p1"] = flaky
        value, meta = m.run_operation("chunk_review", {"chunk_id": "x"},
                                      provider_ids=["p1"])
        assert value.get("pass") is True
        assert box["n"] == 2, "timeout must be retried on the same provider"
        assert meta["fallbacks"] == 0
