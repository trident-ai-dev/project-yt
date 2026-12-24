"""Provider adapters (spec §6).

Each adapter implements: list_models(provider), chat(provider, model,
messages, params). Errors are normalized into LLMError with a `kind`
that drives retry / cooldown / failover decisions.

Kinds:
  auth               — key invalid/revoked          → provider BROKEN until revalidated
  rate_limit         — 429                          → retry w/ backoff, then cooldown (degraded)
  quota              — quota exhausted              → failover, cooldown (degraded)
  server             — 5xx                          → retry w/ backoff, then failover
  timeout            — request timed out            → failover
  connection         — DNS/conn refused             → failover
  model_unavailable  — 404 model                    → failover (model-level)
  malformed          — unparsable response          → retry once, then failover
"""
from __future__ import annotations

import json
import re
from typing import Any

import requests

from .. import logs
from ..config import get_secret

logger = logs.get_logger("llm.adapters")


class LLMError(Exception):
    def __init__(self, kind: str, message: str, status: int | None = None):
        super().__init__(message)
        self.kind = kind
        self.status = status


def _openai_endpoint(base: str, endpoint: str) -> str:
    base = str(base or "").rstrip("/")
    suffix = "/" + endpoint.strip("/")
    return base if base.endswith(suffix) else base + suffix


def _anthropic_endpoint(base: str) -> str:
    base = str(base or "https://api.anthropic.com").rstrip("/")
    if base.endswith("/v1/messages"):
        return base
    if base.endswith("/v1"):
        return base + "/messages"
    return base + "/v1/messages"


def _anthropic_models_endpoint(base: str) -> str:
    base = str(base or "https://api.anthropic.com").rstrip("/")
    if base.endswith("/v1/models"):
        return base
    if base.endswith("/v1"):
        return base + "/models"
    return base + "/v1/models"


def _ollama_endpoint(base: str, endpoint: str) -> str:
    base = str(base or "http://127.0.0.1:11434").rstrip("/")
    suffix = "/" + endpoint.strip("/")
    if base.endswith(suffix):
        return base
    if base.endswith("/api"):
        return base + suffix
    return base + "/api" + suffix


def _request_timeout() -> float:
    """LLM request timeout from config (limits.llm_timeout_s).

    Found on the phone/NIM: reasoning models (nemotron-3-ultra) can take
    60-120s per response; a hard-coded 120s timeout killed long ops and,
    with a single provider, the whole project ("all providers failed").
    """
    try:
        from ..config import load as _load
        t = float((_load().get("limits") or {}).get("llm_timeout_s", 300) or 300)
        return max(30.0, t)
    except Exception:
        return 300.0


class ProviderHTTP:
    """Shared HTTP plumbing for adapters."""

    def __init__(self, timeout: float | None = None):
        self.timeout = timeout   # None → per-request config timeout

    def _t(self) -> float:
        return self.timeout if self.timeout is not None else _request_timeout()

    def post(self, url: str, headers: dict, payload: dict) -> dict:
        t = self._t()
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=t)
        except requests.exceptions.Timeout:
            raise LLMError("timeout", f"request to {url} timed out after {t}s")
        except requests.exceptions.ConnectionError as exc:
            raise LLMError("connection", f"connection error for {url}: {exc}")
        return self._check(resp, url)

    def get(self, url: str, headers: dict) -> dict:
        t = self._t()
        try:
            resp = requests.get(url, headers=headers, timeout=t)
        except requests.exceptions.Timeout:
            raise LLMError("timeout", f"request to {url} timed out after {t}s")
        except requests.exceptions.ConnectionError as exc:
            raise LLMError("connection", f"connection error for {url}: {exc}")
        return self._check(resp, url)

    @staticmethod
    def _check(resp: requests.Response, url: str) -> dict:
        status = resp.status_code
        text = resp.text or ""
        if status == 401 or status == 403:
            raise LLMError("auth", f"authentication rejected ({status}) for {url}", status)
        if status == 404:
            raise LLMError("model_unavailable", f"not found ({status}) for {url}", status)
        if status == 429:
            raise LLMError("rate_limit", f"rate limited (429) by {url}", status)
        if status >= 500:
            raise LLMError("server", f"server error ({status}) from {url}", status)
        if status in (400, 422):
            raise LLMError("malformed", f"bad request ({status}): {text[:300]}", status)
        if status not in (200, 201):
            raise LLMError("server", f"unexpected status {status} from {url}", status)
        try:
            return resp.json()
        except json.JSONDecodeError:
            raise LLMError("malformed", f"non-JSON response from {url}")


_HTTP = ProviderHTTP()


def _api_key(provider: dict) -> str:
    # _api_key_override is used only for the unsaved Settings "Load models"
    # preview. It is never written to provider records or config.
    key = provider.get("_api_key_override") or get_secret(provider.get("id", "")) or ""
    if not key:
        raise LLMError("auth", f"no API key configured for provider '{provider.get('id')}'")
    return key


def _extract_json_text(text: str) -> dict:
    """Extract a JSON object from a model response (code-fence tolerant)."""
    if not text:
        raise LLMError("malformed", "empty model response")
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.M)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # find first {...} block
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError:
            pass
    raise LLMError("malformed", "model output is not valid JSON")


# ---------------------------------------------------------------- adapters

def openai_compatible_list_models(provider: dict) -> list[str]:
    base = (provider.get("base_url") or "https://api.openai.com/v1").rstrip("/")
    key = _api_key(provider)
    data = _HTTP.get(_openai_endpoint(base, "models"), {"Authorization": f"Bearer {key}"})
    models = [m.get("id") for m in data.get("data", []) if m.get("id")]
    return sorted(set(models))


def openai_compatible_chat(provider: dict, model: str, messages: list[dict],
                           params: dict) -> dict:
    base = (provider.get("base_url") or "https://api.openai.com/v1").rstrip("/")
    key = _api_key(provider)
    payload = {
        "model": model,
        "messages": messages,
        "temperature": params.get("temperature", 0.4),
        "max_tokens": params.get("max_tokens", 2400),
    }
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    if params.get("json_mode"):
        payload["response_format"] = {"type": "json_object"}
    # reasoning models (nemotron-3-ultra etc.) burn the max_tokens budget
    # on internal reasoning and the final JSON answer gets TRUNCATED
    # mid-way → unparseable output → "all providers failed". NVIDIA NIM
    # accepts {"reasoning": {"enabled": false}} (verified live); strict
    # gateways that reject the field are retried without it.
    payload["reasoning"] = {"enabled": False}
    # several OpenAI-compatible gateways/models reject json_object or the
    # reasoning field with a 400. Fall back WITHOUT the offending field(s)
    # — JSON is still requested in the prompt, so structured output
    # remains the expectation. (bounded: at most 2 fallback retries)
    data = None
    for _fallback in range(3):
        try:
            data = _HTTP.post(_openai_endpoint(base, "chat/completions"), headers, payload)
            break
        except LLMError as exc:
            if exc.kind != "malformed":
                raise
            removed = False
            if "response_format" in str(exc) and payload.get("response_format"):
                payload.pop("response_format", None)
                removed = True
            if "reasoning" in str(exc) and payload.get("reasoning"):
                payload.pop("reasoning", None)
                removed = True
            if not removed:
                raise
    if data is None:
        raise LLMError("malformed", "chat completions rejected after fallbacks")
    try:
        choice = data["choices"][0]
        content = choice["message"].get("content") or ""
        if not content:
            # reasoning models (deepseek-reasoner, o1-style, …) sometimes
            # return the final answer under reasoning_content only
            content = choice["message"].get("reasoning_content") or ""
        usage = data.get("usage") or {}
    except (KeyError, IndexError, TypeError):
        raise LLMError("malformed", "unexpected chat completion shape")
    return {
        "text": content or "",
        "usage": {
            "tokens_in": usage.get("prompt_tokens") or 0,
            "tokens_out": usage.get("completion_tokens") or 0,
        },
        "model": data.get("model") or model,
    }


def anthropic_list_models(provider: dict) -> list[str]:
    base = (provider.get("base_url") or "https://api.anthropic.com").rstrip("/")
    key = _api_key(provider)
    data = _HTTP.get(_anthropic_models_endpoint(base),
                     {"x-api-key": key, "anthropic-version": "2023-06-01"})
    return sorted({m.get("id") for m in data.get("data", []) if m.get("id")})


def anthropic_chat(provider: dict, model: str, messages: list[dict],
                   params: dict) -> dict:
    base = (provider.get("base_url") or "https://api.anthropic.com").rstrip("/")
    key = _api_key(provider)
    system = ""
    chat_messages = []
    for m in messages:
        if m["role"] == "system":
            system += (m["content"] or "") + "\n"
        else:
            chat_messages.append({"role": m["role"], "content": m["content"] or ""})
    payload = {
        "model": model,
        "messages": chat_messages,
        "max_tokens": params.get("max_tokens", 2400),
        "temperature": params.get("temperature", 0.4),
    }
    if system.strip():
        payload["system"] = system.strip()
    data = _HTTP.post(_anthropic_endpoint(base),
                      {"x-api-key": key, "anthropic-version": "2023-06-01",
                       "Content-Type": "application/json"}, payload)
    try:
        parts = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
        content = "\n".join(parts)
        usage = data.get("usage") or {}
    except (AttributeError, TypeError):
        raise LLMError("malformed", "unexpected anthropic response shape")
    return {
        "text": content,
        "usage": {
            "tokens_in": usage.get("input_tokens") or 0,
            "tokens_out": usage.get("output_tokens") or 0,
        },
        "model": data.get("model") or model,
    }


def ollama_list_models(provider: dict) -> list[str]:
    base = (provider.get("base_url") or "http://127.0.0.1:11434").rstrip("/")
    data = _HTTP.get(_ollama_endpoint(base, "tags"), {})
    return sorted({m.get("name") for m in data.get("models", []) if m.get("name")})


def ollama_chat(provider: dict, model: str, messages: list[dict], params: dict) -> dict:
    base = (provider.get("base_url") or "http://127.0.0.1:11434").rstrip("/")
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": params.get("temperature", 0.4),
                    "num_predict": params.get("max_tokens", 2400)},
    }
    if params.get("json_mode"):
        payload["format"] = "json"
    data = _HTTP.post(_ollama_endpoint(base, "chat"), {"Content-Type": "application/json"}, payload)
    try:
        content = data["message"]["content"]
    except (KeyError, TypeError):
        raise LLMError("malformed", "unexpected ollama response shape")
    return {
        "text": content or "",
        "usage": {"tokens_in": 0, "tokens_out": 0},
        "model": data.get("model") or model,
    }


# test-only scriptable adapter (registered by tests, never persisted)
MOCK_ROUTES: dict[str, Any] = {}


def mock_list_models(provider: dict) -> list[str]:
    return ["mock-model-1", "mock-model-2"]


def mock_chat(provider: dict, model: str, messages: list[dict], params: dict) -> dict:
    handler = MOCK_ROUTES.get(provider.get("id"))
    if handler is None:
        raise LLMError("server", "mock provider has no scripted handler")
    result = handler(messages, params)
    if isinstance(result, Exception):
        raise result
    if isinstance(result, dict):
        return result
    raise LLMError("malformed", "mock handler returned garbage")

ADAPTERS = {
    "openai_compatible": {"list_models": openai_compatible_list_models,
                          "chat": openai_compatible_chat},
    "anthropic": {"list_models": anthropic_list_models, "chat": anthropic_chat},
    "ollama": {"list_models": ollama_list_models, "chat": ollama_chat},
    "mock": {"list_models": mock_list_models, "chat": mock_chat},
}


def adapter_for(provider_type: str) -> dict | None:
    return ADAPTERS.get(provider_type)


def supports_model_listing(provider_type: str) -> bool:
    adapter = ADAPTERS.get(provider_type)
    return bool(adapter and adapter.get("list_models"))
