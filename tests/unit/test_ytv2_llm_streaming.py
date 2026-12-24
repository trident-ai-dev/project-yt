from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ytv2 import llm  # noqa: E402


class _SSEResponse:
    def __init__(self, lines):
        self._lines = iter(lines)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def readline(self):
        return next(self._lines, b"")


def _sse_event(content=None, finish_reason=None):
    event = {"choices": [{"delta": {}, "finish_reason": finish_reason}]}
    if content is not None:
        event["choices"][0]["delta"]["content"] = content
    return b"data: " + json.dumps(event).encode() + b"\n\n"


def test_master_plan_uses_single_streamed_json_request_and_disables_reasoning(monkeypatch):
    output = '{"ok":true,"scenes":[{"id":"s01"}]}'
    chunks = [output[:8], output[8:19], output[19:]]
    lines = []
    for index, chunk in enumerate(chunks):
        lines.append(_sse_event(chunk, "stop" if index == len(chunks) - 1 else None))
    lines.append(b"data: [DONE]\n\n")
    seen = {}

    monkeypatch.setattr(llm.config, "provider_records", lambda: [{
        "id": "p1", "name": "Test NIM", "type": "openai_compatible",
        "base_url": "https://example.invalid/v1", "api_key": "not-a-real-key",
        "model": "test-model", "priority": 1,
    }])
    monkeypatch.setattr(llm, "_record_provider_health", lambda *a, **k: None)

    def fake_urlopen(req, timeout):
        seen["url"] = req.full_url
        seen["timeout"] = timeout
        seen["payload"] = json.loads(req.data.decode())
        return _SSEResponse(lines)

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    result, meta = llm.call(
        "create a blueprint", "master_plan", ["p1"], max_tokens=1024,
        timeout_s=45, validator=lambda value: value.get("ok") is True,
    )

    assert result == {"ok": True, "scenes": [{"id": "s01"}]}
    assert meta["provider"] == "p1"
    assert seen["url"] == "https://example.invalid/v1/chat/completions"
    assert seen["timeout"] == 45
    assert seen["payload"]["stream"] is True
    assert seen["payload"]["reasoning_effort"] == "none"
    assert seen["payload"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen["payload"]["response_format"] == {"type": "json_object"}
    assert seen["payload"]["max_tokens"] == 1024


def test_streamed_non_json_response_fails_validation_cleanly(monkeypatch):
    lines = [_sse_event("not json", "stop"), b"data: [DONE]\n\n"]
    monkeypatch.setattr(llm.config, "provider_records", lambda: [{
        "id": "p1", "name": "Test NIM", "type": "openai_compatible",
        "base_url": "https://example.invalid/v1", "api_key": "not-a-real-key",
        "model": "test-model", "priority": 1,
    }])
    monkeypatch.setattr(llm, "_record_provider_health", lambda *a, **k: None)
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda req, timeout: _SSEResponse(lines))
    try:
        llm.call("bad JSON", "master_plan", ["p1"], max_tokens=128, timeout_s=45)
    except llm.LLMError as exc:
        assert "valid JSON object" in str(exc)
    else:
        raise AssertionError("malformed streamed JSON must not be accepted")
