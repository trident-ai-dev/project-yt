from __future__ import annotations
import json
import logging
import math
import socket
import time
from typing import Callable
import urllib.error
import urllib.request
from . import config

logger = logging.getLogger("ytv2.llm")

# The 90-second threshold applies ONLY to visual/footage planning.
# Music and SFX remain on the same shared planning and acquisition routes.
LONG_FORM_VISUAL_THRESHOLD_S = 90.0
# A 20-second slow-burn shot is long enough to let suspense register, while
# being much easier to source from real stock libraries than a 40-second clip.
SLOW_BURN_TARGET_HOLD_S = 20.0
SLOW_BURN_MIN_HOLD_S = 15.0
SLOW_BURN_MAX_HOLD_S = 25.0


def is_long_form_visual_mode(duration_s: float) -> bool:
    """Use slow-burn footage planning only when source narration exceeds 90s."""
    try:
        duration = float(duration_s)
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(duration) and duration > LONG_FORM_VISUAL_THRESHOLD_S


def _visual_pacing_contract(duration_s: float, scene_count: int) -> str:
    if is_long_form_visual_mode(duration_s):
        return (
            f"LONG-FORM SLOW-BURN MODE: create approximately {scene_count} contiguous "
            f"story/visual blocks for the full narration, targeting {SLOW_BURN_TARGET_HOLD_S}s "
            f"per block. Aim for ordinary holds of {SLOW_BURN_MIN_HOLD_S}-{SLOW_BURN_MAX_HOLD_S}s; "
            "a meaningful reveal may be shorter or longer, but never cut merely because a "
            "sentence or ASR segment ended. Keep the final narrated story beat coherent; "
            "merge a tiny leftover into the previous block when the setting/action remains "
            "the same, but do not force unrelated beats together. Do NOT create one scene, "
            "shot or clip for every sentence, ASR segment, clause, noun or minor narration "
            "detail. Group consecutive beats that share the same place, time, physical setup "
            "or atmosphere. Prefer ONE coherent real-footage query/shot per block. Use a "
            "second shot only for a meaningful visible action/location reveal that genuinely "
            "changes what the viewer should see; when used, keep both shots substantial "
            "(normally at least 8s each), never a burst of short inserts. A new sentence, "
            "new detail, slight camera change or added adjective is NOT a cut reason. Reuse "
            "coherent settings and recurring visual motifs while the story remains in the "
            "same environment. Let narration carry suspense: steady, restrained visuals, "
            "deliberate changes roughly every 15-25 seconds, no rapid slideshow. Keep scene "
            "boundaries contiguous and cover the complete narration."
        )
    return (
        f"SHORT-FORM VISUAL MODE: target {scene_count} contiguous scenes, each at most 12s "
        "except a shorter final scene. Keep the existing faster visual rhythm appropriate "
        "to Shorts; visuals may change with the narration/action. Every scene has 1-2 real "
        "visual queries. For a scene longer than 10s, use two real shots, each 2.5-10s. "
        "Never loop a clip. Visual durations must sum to the scene duration."
    )


def _narrative_pacing_contract(style: str) -> str:
    """Require a timestamp-faithful story map for horror without rewriting narration."""
    name = str(style or "").strip().lower()
    is_horror = (
        name in {"horror", "scary", "spooky", "creepy", "thriller", "paranormal"}
        or "horror" in name
    )
    if not is_horror:
        return ""
    return (
        "HORROR STORY MAP (required metadata on EVERY scene): add story_id, story_title, "
        "and beat to each scene. Use one stable short story_id (for example story_1) for "
        "all scenes belonging to the same narrated story; increment it ONLY when a genuinely "
        "separate story begins. A single continuous narration is story_1 throughout. Detect "
        "compilation boundaries from actual narration/title-card transitions, never from an "
        "ordinary scene cut. story_title is a concise 2-6 word neutral label for that story, "
        "stable across its scenes and without spoiling its reveal. beat MUST be one of: "
        "hook, grounding, unease, anomaly, anticipation, false_release, escalation, reveal, aftermath, neutral. "
        "For each story, label its first narrated scene hook (an intriguing real detail already "
        "present in the opening words); follow with grounding where the situation is established, "
        "then only the supported stages of unease/anomaly/anticipation/false_release/escalation/reveal/aftermath. "
        "Stages may be skipped or repeated when the transcript warrants it; never force an event, "
        "reveal or aftermath that is not in the narration. Use neutral when no stage fits. Keep "
        "all existing transcript words, timestamps and order untouched: this is a visual/audio "
        "map only, NOT script rewriting, cold-open relocation, invented dialogue, or a new story. "
        "Each story's beat progression resets at its own story_id boundary. Place the first scene "
        "of each new story exactly at that narration boundary. Do not create a new story per scene."
    )


def _long_form_music_cue_count(duration_s: float) -> int:
    """Target four to six distinct music cues for narrated videos of 20+ minutes."""
    try:
        duration = float(duration_s)
    except (TypeError, ValueError):
        return 1
    if not math.isfinite(duration) or duration < 1200.0:
        return 1
    return max(4, min(6, int(duration / 300.0 + 0.5)))


def _music_schedule_example(duration_s: float, style: str) -> list[dict]:
    """Build a coverage-shaped example; the LLM must move cuts to real story beats."""
    count = _long_form_music_cue_count(duration_s)
    span = float(duration_s) / count
    textures = [
        "dark ambient horror drone instrumental no vocals",
        "sparse ominous low strings instrumental no vocals",
        "cold atmospheric piano drone instrumental no vocals",
        "dissonant dark ambient texture no vocals",
        "low cinematic tension soundscape instrumental",
        "minimal eerie sustained strings no vocals",
    ]
    examples = []
    for i in range(count):
        start = round(i * span, 3)
        end = round(float(duration_s), 3) if i == count - 1 else round((i + 1) * span, 3)
        row = {
            "start": start,
            "end": end,
            "query": textures[i],
            "gain_db": -23,
        }
        if i:
            row["transition_reason"] = (
                "A major narrated story-beat transition (replace this with the actual "
                "reveal, escalation, false release, aftermath, or new-story event)"
            )
        examples.append(row)
    return examples


def _music_pacing_contract(duration_s: float, style: str) -> str:
    style_name = str(style or "").strip().lower()
    horror_style = (
        style_name in {"horror", "scary", "spooky", "creepy", "thriller", "paranormal"}
        or "horror" in style_name
    )
    if duration_s <= 120.0:
        return (
            "For narrated videos up to 120 seconds, use exactly ONE cohesive "
            "instrumental/ambient music bed from time 0 through the full duration."
        )
    if duration_s >= 1200.0:
        count = _long_form_music_cue_count(duration_s)
        average = float(duration_s) / count
        common = (
            f"LONG-FORM MUSIC SCHEDULE (music only): create EXACTLY {count} DISTINCT music cues "
            f"for this {duration_s:.1f}-second narration (the required 4–6 range; target about "
            f"{average:.0f} seconds per section). Cue 1 starts at 0; the final cue ends exactly "
            "at the narration duration; every interval is contiguous with no gaps or uncovered "
            "moments. Use a different, concise, searchable music query for every cue so retrieval "
            "can find separate real tracks; do not repeat the same query or intentionally reuse "
            "one track for multiple sections. Keep all tracks instrumental/no vocals, restrained "
            "under speech, and tonally coherent while giving each story section a distinct texture. "
            "Choose each later start at a genuine narrated story boundary OR a major internal "
            "story-arc beat transition (for example a meaningful escalation, false release, "
            "reveal, turning point, or aftermath). If the number of story beginnings is below "
            "the required cue count, use major internal beat transitions from the transcript; "
            "do not leave the video with one bed merely because it is one compilation, and do "
            "not invent story events. Every later cue MUST include transition_reason describing "
            "the actual narrated event/beat that justifies the musical change; include story_id "
            "when the cue belongs to a known story. The timestamps in the schema example are "
            "only a coverage illustration: move them to real story/beat boundaries supported "
            "by the transcript. Never change music at every visual scene, every sentence, or "
            "on an arbitrary repeating timer."
        )
        if horror_style:
            return (
                common
                + " For horror, use sparse dark ambient/drone textures, low tension, restrained "
                "piano/strings only when narratively appropriate; avoid loud rhythmic beds, "
                "melody that competes with narration, and sudden jump-scare stings as background music."
            )
        return common
    if horror_style:
        return (
            "For narrated videos between 120 seconds and 20 minutes, use a restrained, continuous "
            "atmospheric music bed within each individual story. Change the music only at a "
            "clearly marked new-story/chapter boundary or a major story-arc beat transition, "
            "never at ordinary visual scene changes or on a repeating timer. Every additional "
            "music cue must include a concise transition_reason describing the actual narrative "
            "change. Keep the sound identity subdued and coherent across sections."
        )
    return (
        "For longer narrated videos below 20 minutes, keep a continuous bed and change tracks "
        "only for a real story/energy transition, not at every visual boundary."
    )


def _sfx_pacing_contract() -> str:
    return (
        "SFX MUST BE SPARSE, EVENT-LED AND STORY-SPECIFIC. Add a cue only for a discrete, "
        "important physical event that the narration explicitly describes and that materially "
        "advances the story, signals an unexpected threat, or delivers a reveal/payoff. "
        "Examples can include a clearly described series of wooden door knocks (search wording: "
        "wooden door knock three times), a pivotal phone ring, a sudden impact/crash, an important door slam/opening, glass breaking, or "
        "approaching footsteps when the approach itself is a key threat. These are examples, "
        "not a checklist. Do NOT put an SFX on every scene, every clip, every sentence, every "
        "ASR segment or every physical verb. Routine walking, ordinary room movement, generic "
        "door use, environmental descriptions, mood words, silence, and a visual cut do not "
        "automatically deserve an effect. Do not add continuous ambience as foreground SFX. "
        "Long stretches with ZERO SFX are expected and correct. When in doubt, OMIT the cue. "
        "No fixed SFX count, per-minute quota, minimum or per-scene target is allowed: choose "
        "by narrative significance, not by count. One multi-knock/action sequence should "
        "normally be one cue, not separate cues for each knock. Never duplicate narration "
        "with voice, dialogue, whisper, gasp or breathing recordings. Every retained cue "
        "must be a real audible physical event with its exact source/action, a concise 3-6 "
        "keyword searchable query, and a short exact transcript anchor. Do not invent a "
        "sound merely because a visual scene would look cinematic."
    )


def _music_query_contract() -> str:
    return (
        "MUSIC QUERY CONTRACT (music only): each music query must be a short searchable "
        "library phrase of about 4-7 plain keywords, not a poetic sentence. Describe audible "
        "sound, not scenery or story lore. Include a fitting mood/genre and texture/instrument, "
        "plus 'instrumental no vocals' for narrated videos. Use common catalog terms such as "
        "dark ambient horror drone, suspense, ominous soundscape, piano or strings only when "
        "they accurately describe the desired bed. Do not use unrelated genre labels, artist "
        "names or invented song titles. Keep music restrained beneath narration."
    )


def _sfx_query_contract() -> str:
    return (
        "SFX QUERY CONTRACT: for each selected event use about 3-6 common searchable keywords "
        "for ONE exact audible physical event. Name the physical source/object and action when "
        "both matter. Describe what the microphone would hear, not what the camera sees or "
        "what the story means. Avoid poetic metaphors, full sentences, dialogue, character "
        "identities, shot descriptions and mood-only wording. Never substitute a related but "
        "different source/action. Keep the source and action exact."
    )

class LLMError(RuntimeError):
    pass


class LLMValidationError(LLMError):
    """All responding providers returned JSON that failed the caller's schema."""

    def __init__(self, message: str, *, last_result: dict | None = None,
                 last_meta: dict | None = None, attempts: int = 0,
                 validation_reason: str = "") -> None:
        super().__init__(message)
        self.last_result = last_result
        self.last_meta = last_meta or {}
        self.attempts = int(attempts)
        self.validation_reason = str(validation_reason or message)


def target_scene_count(duration_s: float) -> int:
    """Target 40s slow-burn visual blocks only when audio is longer than 90s."""
    try:
        duration = float(duration_s)
    except (TypeError, ValueError):
        return 1
    if not math.isfinite(duration) or duration <= 0:
        return 1
    divisor = SLOW_BURN_TARGET_HOLD_S if is_long_form_visual_mode(duration) else 12.0
    return max(1, min(2048, int(math.ceil(duration / divisor))))


def blueprint_output_tokens(duration_s: float, *, repair: bool = False) -> int:
    """Scale JSON-output budget with scene count; enforce a bounded API ceiling."""
    scenes = target_scene_count(duration_s)
    base = 2600 if repair else 2200
    # The executor needs only scene boundaries, visual durations/queries,
    # timed SFX, and one music query. Compact schema keeps large-video JSON fast.
    # Budget for variable LLM-authored SFX and multi-segment music as well
    # as the fixed scene/visual schema; the resulting token budget is not an
    # audio-event count and must not imply a per-duration SFX/music ceiling.
    requested = base + scenes * 260
    return max(4200, min(32768, int(requested)))


def duration_request_timeout(duration_s: float, configured_s: float,
                             output_tokens: int) -> float:
    """Give long whole-video plans enough wall-clock time for large JSON replies."""
    try:
        duration = max(0.0, float(duration_s))
    except (TypeError, ValueError):
        duration = 0.0
    if not math.isfinite(duration):
        duration = 0.0
    try:
        configured = max(30.0, float(configured_s))
    except (TypeError, ValueError):
        configured = 300.0
    estimate = 120.0 + duration * 0.35 + max(3200, int(output_tokens)) / 25.0
    return float(min(3600.0, max(configured, estimate)))

def _record_provider_health(provider_id: str, ok: bool, latency_ms: float | None = None,
                            error: str = "") -> None:
    """Persist provider health without ever masking the original LLM result."""
    if not provider_id:
        return
    try:
        cfg = config.load()
        for p in cfg.get("providers", []):
            if p.get("id") != provider_id:
                continue
            health = dict(p.get("health") or {})
            failures = int(health.get("consecutive_failures", 0) or 0)
            if ok:
                health.update({
                    "status": "ok",
                    "last_error": "",
                    "consecutive_failures": 0,
                    "last_latency_ms": round(float(latency_ms), 1) if latency_ms is not None else health.get("last_latency_ms"),
                    "validated_at": time.time(),
                    "models_known": bool(p.get("models") or health.get("models_known")),
                })
            else:
                health.update({
                    "status": "degraded" if failures < 2 else "error",
                    "last_error": str(error)[:500],
                    "consecutive_failures": failures + 1,
                    "last_latency_ms": round(float(latency_ms), 1) if latency_ms is not None else health.get("last_latency_ms"),
                })
            p["health"] = health
            config.save(cfg)
            return
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        # Health persistence is telemetry; never turn a successful generation
        # into a failure because the config file is temporarily unavailable.
        pass

def _is_transient_dns_failure(exc: BaseException) -> bool:
    """Recognize name-resolution errors that can recover on a short retry."""
    if not isinstance(exc, urllib.error.URLError):
        return False
    reason = getattr(exc, "reason", None)
    if isinstance(reason, socket.gaierror):
        return True
    text = str(reason or exc).lower()
    return any(marker in text for marker in (
        "no address associated with hostname",
        "temporary failure in name resolution",
        "name or service not known",
        "nodename nor servname provided",
        "eai_again", "eai_noname",
    ))


def _url(base: str) -> str:
    base = base.rstrip("/")
    return base if base.endswith("/chat/completions") else base + "/chat/completions"


def _provider_url(base: str, provider_type: str) -> str:
    """Build the endpoint for each provider family without duplicating path segments."""
    base = str(base or "").rstrip("/")
    if provider_type == "anthropic":
        if base.endswith("/v1/messages"):
            return base
        if base.endswith("/v1"):
            return base + "/messages"
        return base + "/v1/messages"
    if provider_type == "ollama":
        if base.endswith("/api/chat"):
            return base
        if base.endswith("/api"):
            return base + "/chat"
        return base + "/api/chat"
    return _url(base)


def _extract_json(text: str) -> dict:
    text = (text or "").strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except (json.JSONDecodeError, TypeError):
        pass
    for start, ch in enumerate(text):
        if ch != "{":
            continue
        depth = 0
        quote = False
        esc = False
        for i in range(start, len(text)):
            c = text[i]
            if quote:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    quote = False
                continue
            if c == '"':
                quote = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except Exception:
                        break
    raise LLMError("model did not return a valid JSON object")

def call(prompt: str, purpose: str = "master_plan",
         provider_ids: list[str] | None = None, *,
         max_tokens: int | None = None, timeout_s: float | None = None,
         validator: Callable[[dict], tuple[bool, str] | bool] | None = None,
         _network_retry_depth: int = 0,
         _request_counter: list[int] | None = None,
         _network_retry_counter: list[int] | None = None) -> tuple[dict, dict]:
    allp = config.provider_records()
    if provider_ids:
        wanted = set(provider_ids)
        providers = [p for p in allp if p.get("id") in wanted]
    else:
        providers = allp
    if not providers:
        raise LLMError("no enabled LLM provider configured")
    providers.sort(key=lambda p: (
        0 if (p.get("health") or {}).get("models_known") else 1,
        0 if (p.get("health") or {}).get("status") == "ok" else 1,
        float((p.get("health") or {}).get("last_latency_ms") or 999999)
    ))
    errors = []
    # Keep the error variable initialized so unusual exception paths cannot
    # accidentally mask the provider failure with an UnboundLocalError.
    msg = ""
    request_counter = _request_counter if _request_counter is not None else [0]
    network_retry_counter = _network_retry_counter if _network_retry_counter is not None else [0]
    last_invalid_result: dict | None = None
    last_invalid_meta: dict | None = None
    last_validation_reason = ""
    requested_tokens = max(1000, min(32768, int(max_tokens or 3200)))
    # Planning operations MUST use only configured real LLM providers.
    # Never silently collapse the provider list to one provider: when a selected
    # provider fails, the next configured provider must be tried before the
    # operation is considered unavailable.
    for p in providers:
        provider_type = str(p.get("type") or "openai_compatible").strip().lower()
        if provider_type not in {"openai_compatible", "anthropic", "ollama"}:
            errors.append(f'{p.get("name", "provider")}: unsupported provider type {provider_type!r}')
            continue
        key = p.get("api_key") or ""
        if not key and provider_type != "ollama":
            errors.append(f'{p.get("name","provider")}: missing API key')
            continue
        models = p.get("models") or []
        # The model explicitly configured by the user is authoritative.
        # Do not silently replace it with a hard-coded "fast" model.
        default_model = str(p.get("default_model") or "").strip()
        explicit_model = str(p.get("model") or "").strip()
        candidates = []
        if explicit_model:
            candidates.append(explicit_model)
        elif default_model:
            candidates.append(default_model)
        candidates += [m for m in models if m not in candidates]
        if not candidates:
            errors.append(f'{p.get("name","provider")}: no model selected')
            continue
        model = candidates[0]
        messages = [
            {"role": "system", "content": "Return ONLY one valid JSON object. No markdown or commentary."},
            {"role": "user", "content": prompt},
        ]
        if provider_type == "anthropic":
            system_text = "\\n".join(str(m.get("content") or "") for m in messages
                                      if m.get("role") == "system").strip()
            payload = {
                "model": model,
                "messages": [{"role": m["role"], "content": m.get("content") or ""}
                             for m in messages if m.get("role") != "system"],
                "temperature": 0.1,
                "max_tokens": requested_tokens,
            }
            if system_text:
                payload["system"] = system_text
            headers = {
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            }
        elif provider_type == "ollama":
            payload = {
                "model": model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.1, "num_predict": requested_tokens},
            }
            if purpose in ("master_plan", "blueprint_repair", "stock_footage_replan"):
                payload["format"] = "json"
            headers = {"Content-Type": "application/json"}
        else:
            payload = {
                "model": model,
                "messages": messages,
                "temperature": 0.1,
                "max_tokens": requested_tokens,
                "response_format": {"type": "json_object"} if purpose in ("master_plan", "blueprint_repair", "stock_footage_replan") else None,
                # Long blueprints must stream: waiting for the entire JSON
                # before sending response bytes lets shared NIM gateways time
                # out with HTTP 504. We still assemble and validate ONE JSON
                # object locally; streaming does not split the planning task.
                "chat_template_kwargs": {"enable_thinking": False} if purpose in ("master_plan", "blueprint_repair", "stock_footage_replan") else None,
                # The public Nemotron API defaults reasoning_effort to high.
                # Explicitly disable it for schema-driven planning to avoid
                # spending the gateway deadline on hidden reasoning tokens.
                "reasoning_effort": "none" if purpose in ("master_plan", "blueprint_repair", "stock_footage_replan") else None,
                "stream": True if purpose in ("master_plan", "blueprint_repair", "stock_footage_replan") else None,
            }
            if payload.get("response_format") is None:
                payload.pop("response_format", None)
            if payload.get("chat_template_kwargs") is None:
                payload.pop("chat_template_kwargs", None)
            if payload.get("stream") is None:
                payload.pop("stream", None)
            headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
        stream_plan_response = (
            provider_type == "openai_compatible"
            and purpose in ("master_plan", "blueprint_repair", "stock_footage_replan")
        )
        body = json.dumps(payload, ensure_ascii=False).encode()
        req = urllib.request.Request(
            _provider_url(str(p.get("base_url", "")), provider_type),
            data=body,
            headers=headers,
            method="POST",
        )
        t0 = time.time()
        request_counter[0] += 1
        # Keep a defined timeout even when persisted limits are malformed so
        # the exception/reporting and provider-failover path never masks the
        # original provider/configuration error with UnboundLocalError.
        request_timeout = 300.0
        try:
            try:
                limits = config.load().get("limits", {})
                configured_timeout = float(limits.get("llm_timeout_s", 300) or 300)
                if not math.isfinite(configured_timeout) or configured_timeout <= 0:
                    configured_timeout = 300.0
            except (OSError, ValueError, TypeError, AttributeError):
                configured_timeout = 300.0
            try:
                desired_timeout = (float(timeout_s) if timeout_s is not None else
                                   (configured_timeout if purpose in ("master_plan", "blueprint_repair", "stock_footage_replan")
                                    else max(90.0, configured_timeout)))
            except (TypeError, ValueError, OverflowError):
                desired_timeout = configured_timeout
            if not math.isfinite(desired_timeout):
                desired_timeout = configured_timeout
            request_timeout = max(30.0, min(3600.0, desired_timeout))
            finish_reason = None
            raw = ""
            data = {}
            try:
                with urllib.request.urlopen(req, timeout=request_timeout) as r:
                    # Track elapsed time with monotonic time (t0 below is wall
                    # clock and is used for latency/health reporting only).
                    deadline_started = time.monotonic()
                    if stream_plan_response:
                        # NIM's OpenAI-compatible SSE transport yields JSON
                        # deltas as soon as they are generated. Assemble the
                        # whole assistant content before applying our normal
                        # JSON extraction and schema validator.
                        content_parts: list[str] = []
                        envelope_lines: list[bytes] = []
                        stream_error = ""
                        while True:
                            if time.monotonic() - deadline_started >= request_timeout:
                                raise TimeoutError(
                                    f"LLM stream exceeded total request budget of {request_timeout:.1f}s"
                                )
                            line = r.readline()
                            if not line:
                                break
                            if time.monotonic() - deadline_started >= request_timeout:
                                raise TimeoutError(
                                    f"LLM stream exceeded total request budget of {request_timeout:.1f}s"
                                )
                            stripped = line.strip()
                            if not stripped or stripped.startswith(b":"):
                                continue
                            if stripped.startswith(b"event:"):
                                if b"error" in stripped.lower():
                                    stream_error = "provider emitted an SSE error event"
                                continue
                            if not stripped.startswith(b"data:"):
                                # Gracefully support a compatible proxy that
                                # returns a normal JSON envelope despite the
                                # stream request.
                                envelope_lines.append(line)
                                continue
                            event_data = stripped[5:].strip()
                            if event_data == b"[DONE]":
                                break
                            try:
                                event = json.loads(event_data.decode("utf-8", "replace"))
                            except json.JSONDecodeError:
                                continue
                            if isinstance(event, dict) and event.get("error"):
                                stream_error = str(event.get("error"))[:300]
                                continue
                            choices = event.get("choices") or [] if isinstance(event, dict) else []
                            if not choices:
                                # Usage/keepalive events can have no choices.
                                continue
                            choice = choices[0] if isinstance(choices[0], dict) else {}
                            delta = choice.get("delta") or {}
                            piece = delta.get("content") if isinstance(delta, dict) else None
                            if piece is None:
                                # Some OpenAI-compatible gateways send a full
                                # message in the first/only streaming event.
                                message = choice.get("message") or {}
                                piece = message.get("content") if isinstance(message, dict) else None
                            if isinstance(piece, str):
                                content_parts.append(piece)
                            elif isinstance(piece, list):
                                for part in piece:
                                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                                        content_parts.append(part["text"])
                                    elif isinstance(part, str):
                                        content_parts.append(part)
                            if choice.get("finish_reason") is not None:
                                finish_reason = choice.get("finish_reason")
                        raw = "".join(content_parts)
                        if not raw and envelope_lines:
                            try:
                                data = json.loads(b"".join(envelope_lines).decode("utf-8", "replace"))
                            except json.JSONDecodeError as exc:
                                raise LLMError(
                                    "model did not return valid JSON: streaming endpoint returned neither SSE content nor a JSON envelope"
                                ) from exc
                            choices = data.get("choices") or [{}]
                            choice = choices[0] if choices else {}
                            message = choice.get("message") or {}
                            raw = message.get("content") or choice.get("text") or ""
                            finish_reason = choice.get("finish_reason") or finish_reason
                        if stream_error and not raw:
                            raise LLMError(f"provider stream failed: {stream_error}")
                        if not raw:
                            raise LLMError("provider stream ended without any assistant content")
                    else:
                        body_chunks = []
                        while True:
                            if time.monotonic() - deadline_started >= request_timeout:
                                raise TimeoutError(
                                    f"LLM response exceeded total request budget of {request_timeout:.1f}s"
                                )
                            chunk = r.read(65536)
                            if not chunk:
                                break
                            body_chunks.append(chunk)
                            if time.monotonic() - deadline_started >= request_timeout:
                                raise TimeoutError(
                                    f"LLM response exceeded total request budget of {request_timeout:.1f}s"
                                )
                        try:
                            data = json.loads(b"".join(body_chunks).decode("utf-8", "replace"))
                        except json.JSONDecodeError as exc:
                            raise LLMError(
                                "model did not return a valid JSON object: provider response envelope was invalid JSON"
                            ) from exc
            except json.JSONDecodeError as exc:
                raise LLMError(
                    "model did not return a valid JSON object: provider response envelope was invalid JSON"
                ) from exc
            if stream_plan_response:
                was_truncated = finish_reason == "length"
            elif provider_type == "anthropic":
                content_blocks = data.get("content") or []
                raw = "\\n".join(
                    str(block.get("text") or "") for block in content_blocks
                    if isinstance(block, dict) and block.get("type") == "text"
                )
                finish_reason = data.get("stop_reason")
                was_truncated = finish_reason == "max_tokens"
            elif provider_type == "ollama":
                message = data.get("message") or {}
                raw = message.get("content") or ""
                finish_reason = data.get("done_reason")
                was_truncated = finish_reason == "length"
            else:
                choices = data.get("choices") or [{}]
                choice = choices[0] if choices else {}
                message = choice.get("message") or {}
                if not stream_plan_response:
                    raw = message.get("content") or choice.get("text") or ""
                    finish_reason = choice.get("finish_reason")
                    was_truncated = finish_reason == "length"
            if was_truncated:
                raise LLMError(
                    f"provider truncated the blueprint at max_tokens={requested_tokens}; "
                    "duration-scaled output budget was exhausted"
                )
            try:
                result = _extract_json(raw)
            except LLMError as exc:
                # Structure-only diagnostics help future repairs without writing narration to logs.
                diagnostic = (
                    f"raw_chars={len(raw)}; starts_with_object={raw.lstrip().startswith('{')}; "
                    f"ends_with_object={raw.rstrip().endswith('}')}; "
                    f"contains_scenes_key={'\"scenes\"' in raw}; "
                    f"contains_music_key={'\"music\"' in raw}; finish_reason={finish_reason or 'unknown'}"
                )
                raise LLMError(f"{exc}; response diagnostics: {diagnostic}") from exc
            latency_s = round(time.time() - t0, 3)
            meta = {
                "provider": p.get("id"),
                "provider_name": p.get("name"),
                "model": model,
                "latency_s": latency_s,
                "purpose": purpose,
                "attempts": request_counter[0],
                "network_retries": network_retry_counter[0],
                "max_tokens": requested_tokens,
                "timeout_s": round(request_timeout, 1),
            }
            if validator is not None:
                try:
                    verdict = validator(result)
                    if isinstance(verdict, tuple):
                        valid = bool(verdict[0]) if verdict else False
                        reason = str(verdict[1]) if len(verdict) > 1 else "schema validator rejected output"
                    else:
                        valid = bool(verdict)
                        reason = "schema validator rejected output"
                except Exception as validation_exc:
                    valid = False
                    reason = f"schema validator raised {type(validation_exc).__name__}: {validation_exc}"
                if not valid:
                    last_invalid_result = result
                    last_invalid_meta = meta
                    last_validation_reason = reason or "schema validator rejected output"
                    detail = "output schema rejected: " + last_validation_reason
                    _record_provider_health(p.get("id", ""), False, latency_s * 1000, detail)
                    errors.append(f'{p.get("name","provider")}: {detail}')
                    continue
            _record_provider_health(p.get("id", ""), True, latency_s * 1000)
            return result, meta
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError,
                json.JSONDecodeError, LLMError, OSError, ValueError, TypeError, AttributeError) as exc:
            if isinstance(exc, urllib.error.HTTPError):
                try:
                    detail = exc.read().decode("utf-8", "replace")[:500]
                except Exception:
                    detail = str(exc)
                msg = f"HTTP {exc.code}: {detail}"
            else:
                msg = str(exc)
            elapsed_ms = (time.time() - t0) * 1000
            if (_is_transient_dns_failure(exc) and _network_retry_depth < 2):
                network_retry_counter[0] += 1
                delay_s = 0.5 * (_network_retry_depth + 1)
                logger.warning(
                    "temporary DNS resolution failure for provider %s; retry %s/2 after %.1fs",
                    p.get("name", p.get("id", "provider")), _network_retry_depth + 1, delay_s,
                )
                time.sleep(delay_s)
                try:
                    retried_result, retried_meta = call(
                        prompt, purpose, [str(p.get("id", ""))],
                        max_tokens=requested_tokens, timeout_s=request_timeout,
                        validator=validator,
                        _network_retry_depth=_network_retry_depth + 1,
                        _request_counter=request_counter,
                        _network_retry_counter=network_retry_counter,
                    )
                    retried_meta["attempts"] = request_counter[0]
                    retried_meta["network_retries"] = network_retry_counter[0]
                    return retried_result, retried_meta
                except LLMError as retry_exc:
                    # Give other configured providers a chance after bounded
                    # DNS retries against this provider have been exhausted.
                    msg = f"{msg}; bounded DNS retry failed: {retry_exc}"
            # Invalid JSON/truncated JSON is a content/schema failure, not a
            # network failure. Preserve that distinction so the pipeline can
            # ask a configured real LLM to rebuild the complete plan.
            if isinstance(exc, LLMError) and (
                "valid JSON object" in msg or "truncated the blueprint" in msg
            ):
                last_invalid_result = {}
                last_invalid_meta = {
                    "provider": p.get("id"), "provider_name": p.get("name"),
                    "model": model, "latency_s": round(elapsed_ms / 1000.0, 3),
                    "purpose": purpose, "attempts": request_counter[0],
                    "network_retries": network_retry_counter[0],
                    "max_tokens": requested_tokens,
                    "timeout_s": round(request_timeout, 1),
                }
                last_validation_reason = msg
            _record_provider_health(p.get("id", ""), False, elapsed_ms, msg)
            errors.append(f'{p.get("name","provider")}: {type(exc).__name__}: {msg}')
    combined_error = "LLM request failed; " + " | ".join(errors)
    if last_invalid_result is not None:
        raise LLMValidationError(
            combined_error,
            last_result=last_invalid_result,
            last_meta=last_invalid_meta,
            attempts=request_counter[0],
            validation_reason=last_validation_reason,
        )
    raise LLMError(combined_error)

def master_plan(transcript: dict, duration: float, style: str, aspect: str,
                provider_ids: list[str] | None, *,
                validator: Callable[[dict], tuple[bool, str] | bool] | None = None) -> tuple[dict, dict]:
    scene_count = target_scene_count(duration)
    output_tokens = blueprint_output_tokens(duration)
    visual_rules = _visual_pacing_contract(duration, scene_count)
    music_rules = _music_pacing_contract(duration, style)
    narrative_rules = _narrative_pacing_contract(style)
    sfx_rules = _sfx_pacing_contract()
    music_query_rules = _music_query_contract()
    sfx_query_rules = _sfx_query_contract()
    music_schema_example = json.dumps(
        _music_schedule_example(duration, style), ensure_ascii=False, indent=2
    )
    schema_scene_span = min(float(duration), 20.0 if is_long_form_visual_mode(duration) else 12.0)
    schema_visuals = (
        f'{{"duration": {schema_scene_span:.3f}, "query": "one coherent sustained atmospheric shot"}}'
        if is_long_form_visual_mode(duration) else
        f'{{"duration": {schema_scene_span / 2.0:.3f}, "query": "..."}}, '
        f'{{"duration": {schema_scene_span / 2.0:.3f}, "query": "..."}}'
    )
    compact_transcript = {
        # Segments already contain all the spoken text. Avoid sending the same
        # narration twice; keep real word content and timestamps intact.
        "segments": [
            {"start": float(s.get("start", 0)), "end": float(s.get("end", 0)),
             "text": str(s.get("text", "")).strip()}
            for s in transcript.get("segments", []) if str(s.get("text", "")).strip()
        ],
    }
    txt = json.dumps(compact_transcript, ensure_ascii=False)
    prompt = f"""You are the sole video-planning agent.
Create the COMPLETE deterministic production blueprint for a {duration:.3f}-second {aspect} video in style "{style}".

INPUT TRANSCRIPT:
{txt}

Rules:
1. Plan the entire video in ONE JSON object. No candidate judging and no iterative media decisions.
2. Scene times must cover narration from 0 to {duration:.3f}s with no gaps or overlaps.
3. {visual_rules}
4. {narrative_rules}
5. Keep JSON compact: no redundant intent or shot_intent text. Each visual needs only duration and query; visual durations must sum to the scene duration.
6. AUDIO CONTINUITY: {music_rules} {music_query_rules}
7. AUDIO RESTRAINT: {sfx_rules} {sfx_query_rules} Most scenes should have an empty sfx array; only populate it at a small number of pivotal, transcript-supported physical events.
8. TIMING CONTRACT: Every SFX offset is scene-relative and MUST satisfy 0 <= offset <= scene_duration; never output project-absolute offsets. A cue may continue across a visual scene cut when its anchored spoken phrase straddles that cut, but it must end before the whole video's end. Give each narration-linked cue an "anchor_text" containing a short exact phrase from the supplied timestamped transcript; the engine aligns the cue near that phrase, including phrases split across adjacent ASR segments. If no exact transcript phrase supports a cue, omit the cue. Do not place more than one foreground effect at a time for narrative styles; avoid overlapping effects and leave at least a short quiet gap between distinct cues. Use durations that fit the actual sound, generally 0.3-2.5 seconds; never stretch a tiny knock across a scene.
9. REAL-SOURCE SEMANTICS: Queries must name the exact audible event, not just the scene. A requested gasp must actually be a gasp; vehicle motion must not resolve to a car-door sound; a requested tree knock must come from metadata describing a tree/trunk/bark/branch being knocked, not merely a wooden door; tree bark cracking must include credible wood/tree cracking, splitting, straining or creaking evidence. Do not repeat an identical source clip throughout a video. Each cue should use a distinct real recording unless the user explicitly asked to repeat the same recording; repeated knocks in one event belong in one sequence cue.
10. SEARCH-QUERY CONTRACT: SFX queries must be concise 3–6 searchable keywords for the physical sound and source/action, not full cinematic sentences. Prefer concrete library vocabulary (“tree trunk knock”, “tree bark crack creak”) over poetic visual language (“pressing outward through the bark”). Omit mood adjectives unless they identify a real audible characteristic. Do not include camera directions, timestamps, quotation-heavy dialogue, or decorative adjectives. Do not put URLs in the plan.
11. Completeness: return the full scene array and a non-empty music array with complete coverage. Prefer continuity and precise story-synced audio over filler. Include only the small number of genuinely salient, plot-relevant sound events. Long gaps with no SFX are expected; do not add routine actions or effects for every scene.

Return exactly this schema for approximately {scene_count} contiguous scenes:
{{
  "version": 2,
  "duration": {duration:.3f},
  "scenes": [
    {{
      "id": "s01", "story_id": "story_1", "story_title": "A Night at Home", "beat": "hook",
      "start": 0, "end": {schema_scene_span:.3f},
      "visuals": [{schema_visuals}],
      "sfx": []
    }}
  ],
  "music": {music_schema_example}
}}

For videos of 20 minutes or longer, the music array MUST contain exactly {_long_form_music_cue_count(duration)} distinct music cues, each with start/end/query/gain_db; every cue after the first also needs transition_reason and, when known, story_id. The example intervals are a coverage illustration only: align transitions to actual story or major beat boundaries, not equal-time or visual-scene timers. For videos below 20 minutes, follow the shorter-form music rule above. Keep all music coverage contiguous.

Every narration-linked SFX must have anchor_text matching an exact short phrase in the supplied transcript. Offsets are scene-relative; cue start must be inside that scene and the cue must end before the whole video ends. A cue may continue across a visual cut if its spoken anchor straddles that cut. The audio policy must not enforce a total or per-scene SFX count limit or add transcript-inferred extras. It preserves valid LLM-planned salient-event cues and may remove only invalidly timed, narration-conflicting, duplicate, or overlapping/too-close cues.

Keep the transcript meaning intact and use supplied timestamps to align scenes."""
    return call(
        prompt, "master_plan", provider_ids,
        max_tokens=output_tokens,
        timeout_s=duration_request_timeout(duration, 300.0, output_tokens),
        validator=validator,
    )

def stock_footage_replan(transcript: dict, blueprint: dict, duration: float,
                          style: str, aspect: str, provider_ids: list[str] | None,
                          *, validator: Callable[[dict], tuple[bool, str] | bool] | None = None
                          ) -> tuple[dict, dict]:
    """Re-plan visuals only; the frozen scene timing and every audio cue remain untouched."""
    import re

    source_scenes = [s for s in (blueprint.get("scenes") or []) if isinstance(s, dict)]
    if not source_scenes:
        raise LLMError("stock-footage-only planning requires a completed Master Plan")
    segments = list(transcript.get("segments") or transcript.get("transcription") or [])
    scene_inputs = []
    expected_counts: dict[str, int] = {}
    expected_first_queries: dict[str, str] = {}

    for scene in source_scenes:
        scene_id = str(scene.get("id") or "").strip()
        if not scene_id:
            raise LLMError("stock-footage-only planning found a scene without an ID")
        start = float(scene.get("start", 0.0))
        end = float(scene.get("end", start))
        scene_len = max(0.0, end - start)
        old_visuals = [
            str(v.get("query") or "").strip()
            for v in scene.get("visuals") or [] if isinstance(v, dict)
        ]
        beat_context = " ".join([
            str(scene.get("beat") or ""),
            str(scene.get("intent") or ""),
            *old_visuals,
        ]).casefold()
        static_card = any(term in beat_context for term in (
            "subscribe", "channel logo", "end card", "outro", "black screen",
            "good night", "title card", "chapter card",
        ))
        shot_count = 2 if scene_len >= 30.0 and not static_card else 1
        expected_counts[scene_id] = shot_count
        expected_first_queries[scene_id] = old_visuals[0] if old_visuals else " ".join(
            str(scene.get("intent") or "story setting stock footage").split()
        )

        narration = []
        for seg in segments:
            try:
                seg_start = float(seg.get("start", 0.0))
                seg_end = float(seg.get("end", seg_start))
            except (TypeError, ValueError):
                continue
            if seg_end > start and seg_start < end:
                spoken = str(seg.get("text") or "").strip()
                if spoken:
                    narration.append({
                        "start": round(seg_start, 3),
                        "end": round(seg_end, 3),
                        "text": spoken,
                    })
        scene_inputs.append({
            "id": scene_id,
            "start": round(start, 3),
            "end": round(end, 3),
            "story_id": str(scene.get("story_id") or ""),
            "story_title": str(scene.get("story_title") or ""),
            "beat": str(scene.get("beat") or ""),
            "intent": str(scene.get("intent") or ""),
            "current_visuals": old_visuals,
            "narration": narration,
            "required_shots": shot_count,
        })

    compact = json.dumps(scene_inputs, ensure_ascii=False, separators=(",", ":"))
    prompt = f"""You are the stock-footage director for an existing long-form horror video.
The completed Master Plan below is FROZEN. Create a replacement visual-shot map ONLY.
Video duration: {duration:.3f} seconds. Style: {style}. Aspect: {aspect}.

FROZEN SCENES AND THEIR TIMESTAMPED NARRATION:
{compact}

STRICT PRESERVATION CONTRACT:
1. Return every existing scene ID exactly once. Do not add, delete, rename, merge, split, reorder, or retime scenes.
2. Do not output or modify story IDs/titles, beats, scene boundaries, narration, SFX, music, ambience, gains, offsets, or any audio field.
3. Output only scene IDs and replacement visual search queries. The application assigns exact shot durations from the unchanged scene boundaries.
4. For each scene with required_shots=2, return exactly TWO sequential shots. visuals[0].query MUST repeat the first current_visuals query verbatim, preserving its verified asset match as the first half. visuals[1].query must be ONE genuinely new, complementary stock-footage query for the second half. The application assigns equal durations (normally about 20 seconds each for a 40-second scene). This is deliberate slow-burn pacing, not a rapid montage.
5. For each scene with required_shots=1, return exactly ONE sustained shot and repeat its first current_visuals query verbatim. Static channel cards, title/outro cards, black-screen endings, and scenes shorter than 30 seconds must stay as one shot.
6. Shot 1 should establish the same story location, environment, or subject. Shot 2 should show a meaningful story-relevant action, object/detail, or alternate view in that SAME time/place. Preserve continuity; do not jump to a different character, location, or time just to create variety.
7. Write each query as a concise stock-catalog search phrase of 4-8 plain keywords: concrete visible nouns + action + setting. No full sentences, dialogue, camera instructions, timestamps, poetic wording, URLs, or generic mood padding.
8. Optimize for footage that realistically exists in mainstream real stock libraries. Prefer searchable, filmable actions and ordinary environments. Do not demand exact fictional identities, exact city names, exact clothing colours, impossible supernatural beings, or several tiny props at once. When an event is supernatural, show the grounded place/object/reaction that can actually be filmed; do not invent literal footage of an impossible event.
9. Keep the core scene meaning. Do not use generic unrelated forests, oceans, abstract particles, random people, or repeated filler to satisfy the shot count. Queries in a pair must be genuinely different but clearly belong to the same scene.
10. Avoid visual changes just because a sentence ends. The aim is one deliberate visual change about every 20 seconds, with quieter holds allowed. Never create a fast slideshow.

Return exactly this JSON shape and no other text:
{{"scenes":[{{"id":"s01","visuals":[{{"query":"quiet suburban duplex exterior night"}},{{"query":"person opening utility closet door"}}]}}]}}
The example illustrates the schema only; use the real scene IDs and the correct required_shots count for every scene."""

    def validate_result(candidate: dict) -> tuple[bool, str]:
        rows = candidate.get("scenes") if isinstance(candidate, dict) else None
        if not isinstance(rows, list) or len(rows) != len(expected_counts):
            return False, "stock visual map must contain every frozen scene exactly once"
        seen_ids: set[str] = set()
        for row in rows:
            if not isinstance(row, dict):
                return False, "stock visual scene entries must be objects"
            scene_id = str(row.get("id") or "").strip()
            if scene_id not in expected_counts or scene_id in seen_ids:
                return False, f"unknown or duplicate frozen scene ID: {scene_id!r}"
            seen_ids.add(scene_id)
            visuals = row.get("visuals")
            required = expected_counts[scene_id]
            if not isinstance(visuals, list) or len(visuals) != required:
                return False, f"scene {scene_id} must have exactly {required} visual query/queries"
            queries = []
            for visual_index, visual in enumerate(visuals):
                if not isinstance(visual, dict):
                    return False, f"scene {scene_id} visual entries must be objects"
                query = " ".join(str(visual.get("query") or "").split())
                words = re.findall(r"[A-Za-z0-9]+", query)
                if not query or len(query) > 240 or "://" in query or "\\n" in query:
                    return False, f"scene {scene_id} query is empty or malformed"
                # Existing first-shot queries are preserved verbatim and may be
                # longer than the compact-query target. Only newly generated
                # complementary shots must meet the catalog keyword range.
                if visual_index > 0 and not 4 <= len(words) <= 16:
                    return False, f"scene {scene_id} new query must contain 4-16 searchable keywords"
                if visual_index > 0 and len(query) > 120:
                    return False, f"scene {scene_id} new query is not a concise catalog search phrase"
                queries.append(query.casefold())
            if queries[0] != expected_first_queries[scene_id].casefold():
                return False, f"scene {scene_id} must preserve its existing first-shot query exactly"
            if len(set(queries)) != len(queries):
                return False, f"scene {scene_id} has duplicate visual queries"
        if seen_ids != set(expected_counts):
            return False, "stock visual map omitted one or more frozen scenes"
        return True, "valid stock-footage-only scene map"

    chosen_validator = validator or validate_result
    output_tokens = max(4200, min(10000, 1100 + len(source_scenes) * 105))
    return call(
        prompt, "stock_footage_replan", provider_ids,
        max_tokens=output_tokens, timeout_s=300.0,
        validator=chosen_validator,
    )


def repair_plan(plan: dict, transcript: dict, duration: float, style: str,
                aspect: str, provider_ids: list[str] | None, *,
                validator: Callable[[dict], tuple[bool, str] | bool] | None = None,
                validation_error: str = "") -> tuple[dict, dict]:
    scene_count = target_scene_count(duration)
    output_tokens = blueprint_output_tokens(duration, repair=True)
    visual_rules = _visual_pacing_contract(duration, scene_count)
    music_rules = _music_pacing_contract(duration, style)
    narrative_rules = _narrative_pacing_contract(style)
    sfx_rules = _sfx_pacing_contract()
    music_query_rules = _music_query_contract()
    sfx_query_rules = _sfx_query_contract()
    compact_transcript = {
        "segments": [
            {"start": float(seg.get("start", 0)), "end": float(seg.get("end", 0)),
             "text": str(seg.get("text", "")).strip()}
            for seg in transcript.get("segments", []) if str(seg.get("text", "")).strip()
        ]
    }
    previous = plan if isinstance(plan, dict) else {}
    prior_scenes = previous.get("scenes") if isinstance(previous.get("scenes"), list) else []
    prior_summary = {
        "duration": previous.get("duration"),
        "scene_count": len(prior_scenes),
        "scene_summary": [
            {"id": str(scene.get("id") or ""), "start": scene.get("start"),
             "end": scene.get("end"), "intent": str(scene.get("intent") or "")[:80]}
            for scene in prior_scenes[:10] if isinstance(scene, dict)
        ],
        "music_queries": [str(item.get("query") or "")[:80]
                          for item in (previous.get("music") or []) if isinstance(item, dict)],
    }
    prompt = f"""Rebuild the COMPLETE executable video blueprint using a configured real LLM.
Duration: {duration:.3f}s. Style: {style}. Aspect: {aspect}.
Visual planning: {visual_rules}
Story map: {narrative_rules}
Audio rules: {music_rules} {music_query_rules}
SFX selection: {sfx_rules} {sfx_query_rules}
Every SFX cue must have an exact short transcript anchor and scene-relative timing. Do not add routine or filler effects. For a narration of 20 minutes or longer, the music array must contain exactly {_long_form_music_cue_count(duration)} distinct contiguous music cues; later cues may begin at a real story boundary OR a major internal narrative-beat transition and must state the actual transition_reason. Do not use visual cuts or arbitrary timer intervals.
The prior output failed validation, so rebuild it. Return ONE complete JSON object with version, duration, scenes, music. Each scene requires id/start/end/visuals/sfx; for horror, EVERY scene also requires story_id/story_title/beat using the master-plan enum; each visual duration/query; each SFX offset/duration/query/gain_db and anchor_text containing exact short transcript words. Each SFX query must use about 3–6 common searchable keywords for one exact audible physical event, naming source and action when needed; never use poetic visual metaphors, dialogue, or scene-only descriptions. Require real metadata evidence for the exact source/action (tree knock must identify a tree/trunk/bark/branch, not just wooden door knocking). Never reuse one asset to fill distinct SFX slots; omit unsupported cues rather than inventing them. No decorative intent fields, transcript quotations beyond anchor_text, markdown, or commentary. Include every scene and do not abbreviate.
Validation issue: {validation_error or 'none supplied'}
Prior compact summary: {json.dumps(prior_summary, ensure_ascii=False)}
Timestamp-authoritative transcript segments: {json.dumps(compact_transcript, ensure_ascii=False)}"""
    return call(
        prompt, "blueprint_repair", provider_ids,
        max_tokens=output_tokens,
        timeout_s=duration_request_timeout(duration, 300.0, output_tokens),
        validator=validator,
    )
