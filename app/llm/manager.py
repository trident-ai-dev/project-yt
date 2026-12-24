"""LLM API manager (spec §6/§7/§8/§9/§10/§11).

PIPELINE → LLM SERVICE → API MANAGER → PROVIDER ROUTER → ADAPTER → MODEL

Responsibilities:
  - provider registry (unlimited providers, persisted in config, keys in secrets)
  - provider validation & model discovery (health: green/red/yellow/gray)
  - automatic failover with classified errors, retry/backoff, cooldowns
  - structured output validation with repair loop and safe failure
  - token/cost/latency metrics and deterministic response caching
"""
from __future__ import annotations

import json
import threading
import time

from .. import config as app_config
from .. import logs
from ..events import bus
from . import phase, adapters, cache as llm_cache, metrics, ops, schemas
from .adapters import LLMError

logger = logs.get_logger("llm.manager")

HEALTH_STATUSES = ("unknown", "ok", "degraded", "broken")


class LLMOperationError(Exception):
    def __init__(self, op_id: str, message: str, attempts: list[dict] | None = None):
        super().__init__(f"[{op_id}] {message}")
        self.op_id = op_id
        self.attempts = attempts or []


def default_provider(type_: str, name: str, base_url: str = "", model: str = "",
                    priority: int = 50, enabled: bool = True) -> dict:
    return {
        "id": f"p-{time.time_ns():x}"[:14],
        "name": name, "type": type_, "base_url": base_url,
        "enabled": enabled, "priority": priority,
        "models": [model] if model else [],
        "default_model": model or "",
        "capabilities": list(ops.CAPABILITIES_BY_TYPE.get(type_, ("chat", "json"))),
        "pricing": {},
        "health": {
            "status": "unknown", "last_error": "", "cooldown_until": 0,
            "consecutive_failures": 0, "last_latency_ms": None,
            "validated_at": None, "models_known": False,
        },
    }


class LLMManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()

    # ------------------------------------------------------------ registry

    def _cfg(self) -> dict:
        return app_config.load()

    def _save_cfg(self) -> None:
        app_config.save()

    def providers(self) -> list[dict]:
        cfg = self._cfg()
        return sorted(cfg.get("providers", []),
                      key=lambda p: (not p.get("enabled", True), p.get("priority", 100), p.get("name", "")))

    def get_provider(self, provider_id: str) -> dict | None:
        for p in self.providers():
            if p.get("id") == provider_id:
                return p
        return None

    def upsert_provider(self, record: dict) -> dict:
        """Add/update a provider. API keys are stripped into the secret store."""
        with self._lock:
            cfg = self._cfg()
            rec = dict(record)
            rec_id = str(rec.get("id") or "").strip()
            api_key = rec.pop("api_key", None)
            if not rec_id:
                rec["id"] = f"p-{time.time_ns():x}"[:14]
            rec_id = rec["id"]
            rec["name"] = str(rec.get("name") or "Unnamed provider").strip()
            if rec.get("type") not in adapters.ADAPTERS:
                raise ValueError(f"unknown provider type '{rec.get('type')}'")
            rec.setdefault("enabled", True)
            rec.setdefault("priority", 50)
            rec.setdefault("base_url", "")
            rec.setdefault("models", [])
            rec.setdefault("default_model", "")
            rec.setdefault("pricing", {})
            health = rec.get("health") or {}
            rec["health"] = {k: health.get(k, v) for k, v in
                             default_provider(rec["type"], rec["name"])["health"].items()}
            rec["capabilities"] = list(ops.CAPABILITIES_BY_TYPE.get(rec["type"], ("chat", "json")))
            # never persist keys inside provider records
            if "api_key" in rec:
                del rec["api_key"]
            for i, p in enumerate(cfg["providers"]):
                if p.get("id") == rec_id:
                    cfg["providers"][i] = rec
                    break
            else:
                cfg["providers"].append(rec)
            self._save_cfg()
            if api_key:
                app_config.set_secret(rec_id, api_key)
            return rec

    def delete_provider(self, provider_id: str) -> None:
        with self._lock:
            cfg = self._cfg()
            cfg["providers"] = [p for p in cfg["providers"] if p.get("id") != provider_id]
            self._save_cfg()
            app_config.set_secret(provider_id, None)

    # ------------------------------------------------------------ validation

    def discover_models_preview(self, provider_id: str | None = None,
                                type_: str | None = None,
                                name: str = "Preview",
                                base_url: str = "",
                                api_key: str | None = None) -> dict:
        """Discover models from Settings without persisting an unsaved key."""
        if provider_id:
            saved = self.get_provider(provider_id)
            if saved is None:
                raise ValueError("provider not found")
            # Work on a detached copy: discovery is a preview and must not
            # mutate the saved provider before the user presses Save.
            prov = dict(saved)
            if type_:
                prov["type"] = type_
            if base_url:
                prov["base_url"] = base_url
        else:
            if type_ not in adapters.ADAPTERS:
                raise ValueError(f"unknown provider type '{type_}'")
            prov = default_provider(type_, name, base_url=base_url)
            prov["id"] = f"preview-{time.time_ns():x}"
        if api_key:
            prov["_api_key_override"] = api_key

        adapter = adapters.adapter_for(prov["type"])
        if not adapter or not adapter.get("list_models"):
            raise ValueError(f"provider type '{prov['type']}' does not support model discovery")

        started = time.time()
        models = adapter["list_models"](prov)
        return {
            "ok": True,
            "models": models,
            "count": len(models),
            "latency_ms": round((time.time() - started) * 1000),
        }

    def validate_provider(self, provider_id: str, api_key: str | None = None,
                          store_key: bool = False) -> dict:
        """Health-check a provider with the smallest reasonable request."""
        prov = self.get_provider(provider_id)
        if prov is None:
            return {"ok": False, "status": "broken", "message": "provider not found"}
        if api_key is not None and store_key:
            app_config.set_secret(provider_id, api_key)
        started = time.time()
        try:
            adapter = adapters.adapter_for(prov["type"])
            models: list[str] = []
            if adapters.supports_model_listing(prov["type"]):
                models = adapter["list_models"](prov)
                prov["health"]["models_known"] = True
                prov["health"]["models_known"] = True
            else:
                # smallest health request for types without model listing:
                # a 1-token chat probe would cost tokens; treat as reachable via list_models
                # fallback: probe base url with a minimal models call attempt
                try:
                    models = adapter["list_models"](prov)
                    prov["health"]["models_known"] = True
                except LLMError:
                    prov["health"]["models_known"] = False
            if models:
                known = set(prov.get("models") or [])
                prov["models"] = sorted(set(prov.get("models") or []) | set(models))
                prov["default_model"] = prov.get("default_model") or (models[0] if models else "")
                _ = known
            latency = round((time.time() - started) * 1000)
            self._mark_health(prov, "ok", f"validated in {latency}ms", latency, validated=True)
            return {"ok": True, "status": "ok",
                    "message": f"valid, {len(models)} models discovered",
                    "models": models, "latency_ms": latency}
        except LLMError as exc:
            self._mark_health(prov, "broken" if exc.kind == "auth" else "degraded",
                              exc.args[0], int((time.time() - started) * 1000))
            return {"ok": False,
                    "status": "broken" if exc.kind == "auth" else "degraded",
                    "message": exc.args[0], "models": []}
        except Exception as exc:  # unexpected adapter bug
            self._mark_health(prov, "broken", str(exc), int((time.time() - started) * 1000))
            return {"ok": False, "status": "broken", "message": str(exc), "models": []}

    def _mark_health(self, prov: dict, status: str, message: str,
                     latency_ms: int | None = None, validated: bool = False) -> None:
        if status == "ok":
            prov["health"].update({"status": "ok", "last_error": "", "cooldown_until": 0,
                                   "consecutive_failures": 0, "last_latency_ms": latency_ms})
        else:
            prov["health"]["consecutive_failures"] = prov["health"].get("consecutive_failures", 0) + 1
            prov["health"]["last_error"] = message[:300]
            prov["health"]["status"] = status
        if latency_ms is not None:
            prov["health"]["last_latency_ms"] = latency_ms
        if validated:
            prov["health"]["validated_at"] = time.time()
        self._save_cfg()

    # ------------------------------------------------------------ operations

    def run_operation(self, op_id: str, context: dict, *,
                      project_id: str | None = None,
                      extra_instructions: str | None = None,
                      provider_ids: list[str] | None = None) -> tuple[dict, dict]:
        """Execute a logical operation with routing/retry/failover/validation."""
        phase.check(op_id)
        phase.record_call(op_id)
        profile = ops.OPERATIONS.get(op_id)
        if profile is None:
            raise LLMOperationError(op_id, f"unknown operation '{op_id}'")
        schema = schemas.SCHEMAS.get(profile.schema)
        if schema is None:
            raise LLMOperationError(op_id, f"no schema for '{profile.schema}'")

        messages = self._build_messages(profile, context, extra_instructions)
        bounded = _bounded_context(context)

        # deterministic cache
        if profile.cacheable:
            key = llm_cache.cache_key(op_id, "*", profile.prompt_version,
                                      profile.schema_version, messages, bounded)
            cached = llm_cache.get(key)
            if isinstance(cached, dict) and isinstance(cached.get("value"), dict):
                value = cached["value"]
                errs = schemas.validate(value, schema)
                if not errs:
                    metrics.record({"op": op_id, "project": project_id, "status": "cache",
                                    "phase": phase.current(),
                                    "provider": None, "model": None, "tokens_in": 0,
                                    "tokens_out": 0, "fallback": False, "latency_ms": 0})
                    return value, {"provider": None, "model": None, "cached": True,
                                   "tokens_in": 0, "tokens_out": 0, "fallbacks": 0}

        candidates = self._candidates(profile, provider_ids=provider_ids)
        if not candidates:
            if provider_ids:
                raise LLMOperationError(
                    op_id, "none of the providers selected for this project "
                           "are eligible. Add, enable and validate an LLM "
                           "provider in Settings, or include it in the "
                           "project's provider selection.")
            raise LLMOperationError(op_id, "no eligible provider configured. "
                                           "Add and validate an LLM provider in Settings.")

        errors: list[str] = []
        attempts: list[dict] = []
        fallbacks = 0
        last_provider_id: str | None = None
        repair_hint = ""
        first_candidate = True

        base_messages = messages
        for cand in candidates:
            provider, model = cand
            if not first_candidate:
                fallbacks += 1
                bus.emit("api_fallback", {
                    "op": op_id, "from": last_provider_id or "?",
                    "to": provider["id"],
                    "model": model, "reason": errors[-1] if errors else "unknown",
                }, project_id)
                logger.warning("api_fallback op=%s %s -> %s/%s (%s)",
                               op_id, last_provider_id or "?",
                               provider["id"], model,
                               errors[-1] if errors else "")
            last_provider_id = provider["id"]
            first_candidate = False
            adapter = adapters.adapter_for(provider["type"])
            max_tries = 1 + profile.same_provider_retries
            done = False
            for attempt in range(max_tries):
                if attempt > 0:
                    delay = min(profile.max_delay_s, profile.base_delay_s * (2 ** (attempt - 1)))
                    logger.info("retry op=%s provider=%s attempt=%d delay=%.1fs", op_id,
                                provider["id"], attempt + 1, delay)
                    time.sleep(delay)
                try:
                    params = {"temperature": profile.temperature,
                              "max_tokens": profile.max_tokens,
                              "json_mode": True,
                              "_context": bounded}
                    started = time.time()
                    if repair_hint:
                        hint = ("Your previous response failed schema validation. "
                                f"Fix these issues and return ONLY the corrected JSON:\n{repair_hint}")
                        # rebuild from the ORIGINAL messages: hints must not
                        # stack on repeated retries
                        messages = base_messages + [{"role": "user", "content": hint}]
                    raw = adapter["chat"](provider, model, messages, params)
                    latency = round((time.time() - started) * 1000)
                    text = raw.get("text") or ""
                    usage = raw.get("usage") or {}
                    tokens_in = int(usage.get("tokens_in") or 0)
                    tokens_out = int(usage.get("tokens_out") or 0)
                    value = _parse_and_validate(text, schema, op_id)
                    # client-side normalization: fix obvious model
                    # near-misses (string numbers, "Fade In" vs "fade",
                    # "approved":"true", null optionals…) WITHOUT spending
                    # an API retry — every change is recorded and logged
                    norm_changes: list[str] = []
                    value = schemas.normalize(value, schema,
                                              schema_id=profile.schema,
                                              changes=norm_changes)
                    if norm_changes:
                        logger.info("llm op=%s provider=%s: normalized %d "
                                    "near-miss(es): %s", op_id, provider["id"],
                                    len(norm_changes),
                                    "; ".join(norm_changes[:5]))
                    errs = schemas.validate(value, schema)
                    if errs:
                        repair_hint = "\n".join(f"- {e}" for e in errs[:12])
                        logger.warning("llm op=%s provider=%s model=%s: "
                                       "schema validation failed (attempt %d): %s "
                                       "| model output head: %r",
                                       op_id, provider["id"], model,
                                       attempt + 1, "; ".join(errs[:6]),
                                       (text or "")[:300])
                        metrics.record({"op": op_id, "project": project_id, "provider": provider["id"],
                                        "phase": phase.current(),
                                        "model": model, "status": "validation_failed",
                                        "tokens_in": tokens_in, "tokens_out": tokens_out,
                                        "fallback": fallbacks > 0, "latency_ms": latency,
                                        "request_id": metrics.next_req_id()})
                        if attempt < max_tries - 1:
                            continue  # repair retry on same provider
                        detail = "; ".join(errs[:6]) or "unknown schema errors"
                        raise LLMError(
                            "malformed",
                            f"output failed schema validation after retries "
                            f"(op={op_id}, provider={provider['id']}/{model}): "
                            f"{detail}")
                    # success
                    metrics.record({"op": op_id, "project": project_id, "provider": provider["id"],
                                    "phase": phase.current(),
                                    "model": model,
                                    "status": "ok_after_repair" if (attempt > 0 or repair_hint) else "ok",
                                    "tokens_in": tokens_in, "tokens_out": tokens_out,
                                    "fallback": fallbacks > 0, "latency_ms": latency,
                                    "request_id": metrics.next_req_id()})
                    self._mark_health(provider, "ok", "", latency)
                    if profile.cacheable:
                        llm_cache.put(llm_cache.cache_key(
                            op_id, "*", profile.prompt_version, profile.schema_version,
                            messages, bounded), value)
                    meta = {"provider": provider["id"], "model": model, "cached": False,
                            "tokens_in": tokens_in, "tokens_out": tokens_out,
                            "fallbacks": fallbacks, "latency_ms": latency}
                    return value, meta
                except LLMError as exc:
                    errors.append(f"{provider['id']}: {exc.kind}: {exc.args[0][:200]}")
                    attempts.append({"provider": provider["id"], "model": model,
                                     "kind": exc.kind, "attempt": attempt + 1})
                    metrics.record({"op": op_id, "project": project_id, "provider": provider["id"],
                                    "phase": phase.current(),
                                    "model": model, "status": f"error_{exc.kind}",
                                    "tokens_in": 0, "tokens_out": 0,
                                    "fallback": fallbacks > 0, "latency_ms": None,
                                    "request_id": metrics.next_req_id()})
                    kind = exc.kind
                    self._handle_failure(provider, kind, exc.args[0])
                    if kind == "malformed":
                        repair_hint = ("Your response was not valid JSON. Return ONLY one "
                                       "valid JSON object — no markdown fences, no prose.")
                    # timeout is retryable too: reasoning models on shared
                    # endpoints vary between 5s and 120s per response — one
                    # slow call must not kill a single-provider project
                    if kind in ("rate_limit", "server", "malformed", "timeout") \
                            and attempt < max_tries - 1:
                        continue  # same-provider retry (structured repair for malformed)
                    if kind == "auth":
                        break  # no point retrying same provider
                    done = True
                    break
                except Exception as exc:  # adapter crash
                    errors.append(f"{provider['id']}: internal: {str(exc)[:200]}")
                    self._handle_failure(provider, "server", str(exc))
                    done = True
                    break
            if done:
                continue  # failover to next candidate

        raise LLMOperationError(op_id, "all providers failed", attempts)

    def _candidates(self, profile: ops.OperationProfile,
                    provider_ids: list[str] | None = None) -> list[tuple[dict, str]]:
        """Ordered (provider, model) candidates for this operation.

        `provider_ids` (project-level selection) restricts which providers
        may participate — None means every enabled provider."""
        now = time.time()
        allow = set(str(x) for x in provider_ids) if provider_ids is not None else None
        out: list[tuple[dict, str]] = []
        seen: set[str] = set()
        provs = self.providers()

        def allowed(prov: dict) -> bool:
            return allow is None or prov["id"] in allow

        # 1. explicit preferred models
        for pref in profile.preferred_models:
            pid, _, model = pref.partition(":")
            prov = self.get_provider(pid)
            if prov and prov.get("enabled") and allowed(prov) and self._eligible(prov, now):
                out.append((prov, model))
                seen.add(pid)
        # 2. enabled providers by priority
        for prov in provs:
            if not prov.get("enabled") or prov["id"] in seen:
                continue
            if not allowed(prov) or not self._eligible(prov, now):
                continue
            # prov["model"] is the model the user explicitly chose and must win.
            # validate_provider sets default_model to models[0] - the alphabetically
            # first model the endpoint lists - which sent requests to an unrelated
            # model and 404'd despite a perfectly valid key.
            model = (prov.get("model") or prov.get("default_model")
                     or (prov.get("models") or [""])[0])
            if model:
                out.append((prov, model))
                seen.add(prov["id"])
        # 3. degraded providers as last resort
        for prov in provs:
            if not prov.get("enabled") or prov["id"] in seen:
                continue
            if not allowed(prov):
                continue
            if prov.get("health", {}).get("status") == "degraded" and prov["health"].get("cooldown_until", 0) <= now:
                # prov["model"] is the model the user explicitly chose and must win.
                # validate_provider sets default_model to models[0] - the alphabetically
                # first model the endpoint lists - which sent requests to an unrelated
                # model and 404'd despite a perfectly valid key.
                model = (prov.get("model") or prov.get("default_model")
                         or (prov.get("models") or [""])[0])
                if model:
                    out.append((prov, model))
                    seen.add(prov["id"])
        return out

    @staticmethod
    def _eligible(prov: dict, now: float) -> bool:
        health = prov.get("health", {})
        if health.get("status") == "broken":
            return False
        if health.get("cooldown_until", 0) > now:
            return False
        return True

    def _handle_failure(self, prov: dict, kind: str, message: str) -> None:
        health = prov.get("health", {})
        if kind == "auth":
            prov["health"] = {**health, "status": "broken", "last_error": message[:300]}
        elif kind in ("rate_limit", "quota"):
            cooldown = 60 * min(30, 2 ** health.get("consecutive_failures", 0))
            prov["health"] = {**health, "status": "degraded", "last_error": message[:300],
                              "cooldown_until": time.time() + cooldown}
        else:
            fails = health.get("consecutive_failures", 0) + 1
            prov["health"] = {**health, "consecutive_failures": fails,
                              "last_error": message[:300],
                              "status": "degraded" if fails >= 3 else health.get("status", "unknown")}
        self._save_cfg()

    # ------------------------------------------------------------ prompt build

    @staticmethod
    def _build_messages(profile: ops.OperationProfile, context: dict,
                        extra: str | None) -> list[dict]:
        schema = schemas.SCHEMAS[profile.schema]
        schema_json = json.dumps(schema, indent=1)
        system = (
            f"You are the planning brain of a deterministic video-production pipeline. "
            f"Operation: {profile.name}.\n{profile.description}\n\n"
            "Rules:\n"
            "- Respond with ONLY a single JSON object matching the schema below.\n"
            "- Never invent word timestamps or durations that contradict the provided data.\n"
            "- Use the exact IDs given in the context; never rename them.\n"
            "- Keep all text concise and professional.\n\n"
            f"SCHEMA:\n{schema_json}"
        )
        if extra:
            system += f"\n\nAdditional instructions:\n{extra}"
        user = ("OPERATION_ID: " + profile.id + "\n\nCONTEXT_JSON:\n" +
                json.dumps(_bounded_context(context), ensure_ascii=False, default=str) +
                "\n\nTASK: produce the JSON result for this operation.")
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _parse_and_validate(text: str, schema: dict, op_id: str) -> dict:
    try:
        value = adapters._extract_json_text(text)
    except LLMError:
        raise LLMError("malformed", "model returned non-JSON output")
    if not isinstance(value, dict):
        raise LLMError("malformed", "model returned JSON that is not an object")
    return value


def _bounded_context(context: dict) -> dict:
    """Clip large lists/strings so long-form contexts stay token-efficient.
    Lists are truncated silently (consumers must never see marker strings)."""
    def clip(obj, depth=0):
        if depth > 4:
            if isinstance(obj, (dict, list)):
                return {} if isinstance(obj, dict) else []
            return obj
        if isinstance(obj, dict):
            return {k: clip(v, depth + 1) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clip(v, depth + 1) for v in obj[:80]]
        if isinstance(obj, str) and len(obj) > 600:
            return obj[:600] + f"...({len(obj) - 600} chars trimmed)"
        return obj
    return clip(context)


# ------------------------------------------------------------ singleton

_manager: LLMManager | None = None
_manager_lock = threading.Lock()


def get_manager() -> LLMManager:
    global _manager
    with _manager_lock:
        if _manager is None:
            _manager = LLMManager()
        return _manager
