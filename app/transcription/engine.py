"""Cloud-only speech transcription using NVIDIA Parakeet CTC 1.1B ASR.

The transcription provider is deliberately independent of the Master Plan LLM.
Every enabled NVIDIA provider with a saved credential is tried in priority order.
There is no local-model or offline fallback.
"""
from __future__ import annotations

import base64
import gc
import hashlib
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import requests
import httpx

from .. import config, logs
from ..media import ffmpeg

logger = logs.get_logger("transcription")
ProgressCB = Callable[[str, float], None]

PARAKEET_MODEL = "nvidia/parakeet-ctc-1.1b-asr"
PARAKEET_ENDPOINT = (
    "https://1598d209-5e27-4d3c-8079-4751568b1081."
    "invocation.api.nvcf.nvidia.com/v1/audio/transcriptions"
)
REQUEST_CONNECT_TIMEOUT_S = 30
REQUEST_READ_TIMEOUT_MAX_S = 900
REQUEST_WRITE_TIMEOUT_S = 1200
# Network handshakes/resets can be transient on mobile connections. Retry the
# same provider before moving to the next configured NVIDIA credential.
ASR_TRANSPORT_ATTEMPTS = 3
ASR_RETRY_DELAYS_S = (2.0, 5.0)


def _post_parakeet_transcription(wav_path: Path, api_key: str,
                                  timeout_s: int, provider_id: str):
    """Upload the complete audio as ONE streamed multipart HTTP request.

    HTTPX streams the file body from disk and declares its content length;
    requests(files=...) materializes the multipart body before sending it and
    does not expose a separate write timeout. The entire input remains one
    file field in one POST. This is not audio chunking and never calls ASR on
    partial clips.
    """
    for attempt in range(1, ASR_TRANSPORT_ATTEMPTS + 1):
        try:
            timeout = httpx.Timeout(
                connect=REQUEST_CONNECT_TIMEOUT_S,
                read=max(float(timeout_s), 900.0),
                write=REQUEST_WRITE_TIMEOUT_S,
                pool=30.0,
            )
            with httpx.Client(timeout=timeout, follow_redirects=True) as client:
                with wav_path.open("rb") as audio_file:
                    response = client.post(
                        PARAKEET_ENDPOINT,
                        headers={"Authorization": f"Bearer {api_key}"},
                        data={"language": "en-US", "word_time_offsets": "True"},
                        files={"file": (wav_path.name, audio_file, "audio/flac")},
                    )
            return response
        except (httpx.TimeoutException, httpx.NetworkError,
                requests.ConnectionError, requests.Timeout) as exc:
            detail = f"{type(exc).__name__}: {str(exc)[:180]}"
            logger.warning(
                "NVIDIA Parakeet single-request upload failed provider=%s attempt=%d/%d error=%s",
                provider_id, attempt, ASR_TRANSPORT_ATTEMPTS, detail,
            )
            if attempt >= ASR_TRANSPORT_ATTEMPTS:
                raise
            time.sleep(ASR_RETRY_DELAYS_S[attempt - 1])


def _provider_candidates() -> list[tuple[dict, str]]:
    """Return all enabled NVIDIA providers with saved keys, sorted by priority.

    Provider health/cooldown and the Master Plan's selected provider/model are
    intentionally ignored: ASR must get its own complete failover chain.
    """
    cfg = config.load()
    providers = cfg.get("providers", []) if isinstance(cfg, dict) else []
    found: list[tuple[float, int, dict, str]] = []
    for index, provider in enumerate(providers if isinstance(providers, list) else []):
        if not isinstance(provider, dict) or not provider.get("enabled", True):
            continue
        provider_id = str(provider.get("id") or "").strip()
        if not provider_id:
            continue
        name = str(provider.get("name") or "")
        host = urlparse(str(provider.get("base_url") or "")).hostname or ""
        identifier = f"{provider_id} {name}".lower()
        is_nvidia = "nvidia" in identifier or host.lower().endswith("nvidia.com")
        if not is_nvidia:
            continue
        key = config.get_secret(provider_id)
        if not isinstance(key, str) or not key.strip():
            continue
        try:
            priority = float(provider.get("priority", 100))
        except (TypeError, ValueError):
            priority = 100.0
        found.append((priority, index, provider, key.strip()))
    found.sort(key=lambda item: (item[0], item[1]))
    return [(provider, key) for _, _, provider, key in found]


def configured_provider_count() -> int:
    """Number of saved NVIDIA credentials that can participate in ASR failover."""
    try:
        return len(_provider_candidates())
    except Exception as exc:
        logger.warning("NVIDIA ASR provider configuration could not be read: %s",
                       type(exc).__name__)
        return 0


def model_available(model_name: str | None = None) -> bool:
    """True when cloud ASR has at least one saved NVIDIA provider credential."""
    return configured_provider_count() > 0


# Music Flamingo is tried first because this task is specifically about a music
# bed; Audio Flamingo is the independent fallback. Both are audio-understanding
# demos, not the configured LLM planner or the Parakeet ASR endpoint.
AUDIO_VOCAL_CLASSIFIER_BASES = (
    "https://nvidia-music-flamingo.hf.space",
    "https://nvidia-audio-flamingo-next-think.hf.space",
)
AUDIO_VOCAL_CLASSIFIER_VERSION = "nvidia-nemotron-omni-v1-dual-view-v2"
NVIDIA_AUDIO_VOCAL_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"



def _nvidia_omni_vocal_decision(sample_wav: Path) -> dict:
    """Classify an audio sample through the configured NVIDIA NIM audio model.

    This uses the user's existing NVIDIA NIM credentials, not a public Gradio
    demo that can be asleep or return worker errors. The file is compressed to
    a small mono MP3 before upload; nothing is downloaded or installed locally.
    """
    providers = _provider_candidates()
    if not providers:
        return {"status": "inconclusive", "reason": "nvidia_nim_credentials_unavailable"}

    try:
        with tempfile.TemporaryDirectory(prefix="yt-nim-audio-vocal-") as td:
            compact = Path(td) / "sample.mp3"
            ffmpeg.run_ffmpeg([
                "-y", "-i", str(sample_wav), "-vn", "-ac", "1", "-ar", "16000",
                "-c:a", "libmp3lame", "-b:a", "48k", str(compact),
            ], timeout=20)
            if not compact.is_file() or compact.stat().st_size < 256:
                return {"status": "inconclusive", "reason": "nvidia_sample_compression_failed"}
            encoded = base64.b64encode(compact.read_bytes()).decode("ascii")
    except Exception as exc:
        logger.warning("NVIDIA music-vocal sample preparation failed (%s)", type(exc).__name__)
        return {"status": "inconclusive", "reason": f"nvidia_sample_prepare:{type(exc).__name__}"}

    prompt = (
        "Listen to the attached audio, not its filename, title, source, or metadata. "
        "This audio is a candidate background music bed under horror narration. "
        "Classify whether ANY human voice is audible: spoken words, a narrator, singing, lyrics, "
        "wordless singing, humming, choir, chanting, or vocal samples. Pure instrumental sounds only "
        "may pass. An unclear voice-like sound must be UNCERTAIN, not NO. Do not confuse a real human "
        "voice with an ordinary synthesized instrument, but be conservative if you cannot distinguish it. "
        "Return exactly these three lines and no extra commentary: "
        "HUMAN_VOICE: YES or NO or UNCERTAIN; "
        "SINGING_OR_HUMMING: YES or NO or UNCERTAIN; "
        "EVIDENCE: short acoustic evidence. "
        "Use NO only when you are confident no human voice or vocalization is audible."
    )
    failures: list[str] = []
    for provider, api_key in providers:
        provider_id = str(provider.get("id") or "nvidia")
        base_url = str(provider.get("base_url") or "https://integrate.api.nvidia.com/v1").rstrip("/")
        if base_url.endswith("/chat/completions"):
            endpoint = base_url
        else:
            endpoint = base_url + "/chat/completions"
        body = {
            "model": NVIDIA_AUDIO_VOCAL_MODEL,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "audio_url", "audio_url": {
                        "url": "data:audio/mpeg;base64," + encoded,
                    }},
                ],
            }],
            "temperature": 0,
            "max_tokens": 384,
            "stream": False,
            # Nemotron 3 Nano Omni otherwise spends a small completion budget
            # on hidden reasoning and can return HTTP 200 with no content.
            # Vocal screening is a bounded classification task, not reasoning.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            response = requests.post(
                endpoint,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                json=body,
                # Audio-understanding requests can take longer than ordinary
                # chat completions, especially on cold NIM workers. Keep the
                # connection timeout short but allow a bounded 75s inference.
                timeout=(8, 75),
            )
            if not 200 <= int(response.status_code or 0) < 300:
                failures.append(f"{provider_id}:http_{response.status_code}")
                logger.warning("NVIDIA vocal classifier provider %s returned HTTP %s",
                               provider_id, response.status_code)
                continue
            payload = response.json()
            choices = payload.get("choices") if isinstance(payload, dict) else None
            message = (choices or [{}])[0].get("message") or {}
            result_text = message.get("content", "")
            if isinstance(result_text, list):
                result_text = "\n".join(
                    str(part.get("text") or "") if isinstance(part, dict) else str(part)
                    for part in result_text
                )
            result_text = str(result_text or "").strip()
            if not result_text:
                failures.append(f"{provider_id}:empty_response")
                continue
            human = re.search(r"HUMAN[ _-]*VOICE\s*:\s*(YES|NO|UNCERTAIN)", result_text, re.I)
            singing = re.search(
                r"SINGING[ _-]*OR[ _-]*HUMMING\s*:\s*(YES|NO|UNCERTAIN)", result_text, re.I
            )
            human_value = human.group(1).upper() if human else "UNCERTAIN"
            singing_value = singing.group(1).upper() if singing else "UNCERTAIN"
            if human_value == "YES" or singing_value == "YES":
                status = "vocal_detected"
            elif human_value == "NO" and singing_value == "NO":
                status = "no_vocals"
            else:
                status = "uncertain"
            evidence_match = re.search(r"EVIDENCE\s*:\s*(.+)", result_text, re.I | re.S)
            evidence = evidence_match.group(1).strip()[:500] if evidence_match else result_text[:500]
            return {
                "status": status,
                "reason": "nvidia_nemotron_audio_understanding",
                "human_voice": human_value,
                "singing_or_humming": singing_value,
                "evidence": evidence,
                "classifier_version": AUDIO_VOCAL_CLASSIFIER_VERSION,
                "classifier_host": "integrate.api.nvidia.com",
                "classifier_model": NVIDIA_AUDIO_VOCAL_MODEL,
                "classifier_provider": provider_id,
            }
        except Exception as exc:
            failures.append(f"{provider_id}:{type(exc).__name__}")
            logger.warning("NVIDIA music-vocal classifier request failed for %s (%s)",
                           provider_id, type(exc).__name__)
    return {
        "status": "inconclusive",
        "reason": "nvidia_nim_failover_exhausted",
        "classifier_version": AUDIO_VOCAL_CLASSIFIER_VERSION,
        "classifier_failures": failures[:6],
    }


def _music_vocal_decision(sample_wav: Path) -> dict:
    """Prefer NVIDIA NIM; use independent public demos only on transport failure."""
    nim = _nvidia_omni_vocal_decision(sample_wav)
    if nim.get("status") != "inconclusive":
        return nim
    # The hosted demos are an emergency fallback only. They are known to return
    # occasional inference-worker errors; they must never override an explicit
    # NIM vocal-positive or an ambiguous NIM result.
    fallback = _audio_flamingo_vocal_decision(sample_wav)
    if fallback.get("status") != "inconclusive":
        fallback["fallback_after"] = "nvidia_nim_failover_exhausted"
        fallback["classifier_version"] = AUDIO_VOCAL_CLASSIFIER_VERSION
        return fallback
    return {
        **nim,
        "reason": "all_audio_classifiers_inconclusive",
        "fallback_failures": fallback.get("reason"),
    }


def _audio_flamingo_vocal_decision(sample_wav: Path) -> dict:
    """Classify human voice, singing, and humming using music/audio models.

    A dedicated Music Flamingo classifier is tried first, with the Audio
    Flamingo model as failover. Only explicit NO for both fields is clean; any
    YES, UNCERTAIN, malformed response, or exhausted endpoint chain fails closed.
    """
    prompt = (
        "Determine whether this audio contains ANY human singing, lead/background vocals, wordless singing, "
        "humming, sung vowels, vocal samples, chanting, spoken voice, or choir. This is a music bed for spoken "
        "horror narration; any human voice/vocal layer is disallowed. Be conservative: uncertainty must be stated "
        "as UNCERTAIN, not NO. Return exactly: HUMAN_VOICE: YES/NO/UNCERTAIN; "
        "SINGING_OR_HUMMING: YES/NO/UNCERTAIN; EVIDENCE: short acoustic description. "
        "A synthesized tone that might be a vowel-like voice must be UNCERTAIN unless you are confident it is purely instrumental."
    )
    failures: list[str] = []
    for base in AUDIO_VOCAL_CLASSIFIER_BASES:
        try:
            with sample_wav.open("rb") as fh:
                upload = requests.post(
                    base + "/gradio_api/upload",
                    files=[("files", (sample_wav.name, fh, "audio/wav"))],
                    timeout=(5, 10),
                )
            if not 200 <= int(upload.status_code or 0) < 300:
                failures.append(f"{base}:upload_http_{upload.status_code}")
                continue
            uploaded = upload.json()
            if not isinstance(uploaded, list) or not uploaded or not isinstance(uploaded[0], str):
                failures.append(f"{base}:upload_response_invalid")
                continue
            submitted = requests.post(
                base + "/gradio_api/call/infer",
                json={"data": [
                    {"path": uploaded[0], "meta": {"_type": "gradio.FileData"}}, "", prompt,
                ]},
                timeout=(5, 8),
            )
            if not 200 <= int(submitted.status_code or 0) < 300:
                failures.append(f"{base}:submit_http_{submitted.status_code}")
                continue
            event_id = str((submitted.json() or {}).get("event_id") or "")
            if not event_id:
                failures.append(f"{base}:event_id_missing")
                continue
            chunks: list[str] = []
            error_event = False
            with requests.get(
                base + "/gradio_api/call/infer/" + event_id,
                stream=True,
                # Gradio's queued audio inference often emits no SSE bytes
                # until the model finishes. An 18s read timeout rejected healthy
                # but slower jobs; allow 60s before moving to the independent
                # second classifier endpoint.
                timeout=(8, 60),
            ) as response:
                if not 200 <= int(response.status_code or 0) < 300:
                    failures.append(f"{base}:result_http_{response.status_code}")
                    continue
                for raw_line in response.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    line = str(raw_line)
                    if line.strip().lower() == "event: error":
                        error_event = True
                        continue
                    if not line.startswith("data:"):
                        continue
                    body = line[5:].strip()
                    try:
                        value = json.loads(body)
                        if isinstance(value, list):
                            chunks.extend(str(x) for x in value if isinstance(x, str))
                        elif isinstance(value, str):
                            chunks.append(value)
                        elif isinstance(value, dict):
                            for member in ("text", "value", "caption", "response", "output"):
                                if isinstance(value.get(member), str):
                                    chunks.append(value[member])
                    except (json.JSONDecodeError, TypeError, ValueError):
                        continue
            result_text = "\n".join(chunks).strip()
            if error_event or not result_text:
                failures.append(f"{base}:inference_event_error_or_empty")
                continue
            human = re.search(r"HUMAN[ _-]*VOICE\s*:\s*(YES|NO|UNCERTAIN)", result_text, re.I)
            singing = re.search(r"SINGING[ _-]*OR[ _-]*HUMMING\s*:\s*(YES|NO|UNCERTAIN)", result_text, re.I)
            human_value = human.group(1).upper() if human else "UNCERTAIN"
            singing_value = singing.group(1).upper() if singing else "UNCERTAIN"
            if human_value == "YES" or singing_value == "YES":
                status = "vocal_detected"
            elif human_value == "NO" and singing_value == "NO":
                status = "no_vocals"
            else:
                status = "uncertain"
            return {
                "status": status,
                "reason": "audio_flamingo_classifier",
                "human_voice": human_value,
                "singing_or_humming": singing_value,
                "classifier_version": AUDIO_VOCAL_CLASSIFIER_VERSION,
                "classifier_host": base,
            }
        except Exception as exc:
            failures.append(f"{base}:{type(exc).__name__}")
            logger.warning("Music vocal classifier endpoint failed (%s)", type(exc).__name__)
    logger.warning("All music-vocal classifier endpoints inconclusive (%d attempted)", len(failures))
    return {"status": "inconclusive", "reason": "classifier_failover_exhausted"}

def screen_music_for_vocals(source_path: str, cache_dir: str | Path | None = None,
                            cache_key: str | None = None) -> dict:
    """Cached, dual-view voice/singing/humming classifier for a selected music bed.

    For beds longer than 11 seconds, acceptance requires two independent Audio
    Flamingo checks: a continuous opening slice and a separate montage from the
    beginning/middle/end. Both must explicitly say no human voice AND no
    singing/humming. One YES, UNCERTAIN, malformed response, or service error
    rejects the candidate. This intentionally does not interpret ASR silence as
    proof of instrumental music.
    """
    source = Path(str(source_path or "")).expanduser()
    try:
        stat = source.stat()
        if not source.is_file() or stat.st_size <= 0:
            return {"status": "inconclusive", "reason": "source_missing"}
        identity = f"music-vocal-v5|{AUDIO_VOCAL_CLASSIFIER_VERSION}|{cache_key or source.name}|{stat.st_size}|{stat.st_mtime_ns}"
        key = hashlib.sha256(identity.encode("utf-8", errors="replace")).hexdigest()[:24]
        cache_path = None
        if cache_dir:
            directory = Path(cache_dir)
            directory.mkdir(parents=True, exist_ok=True)
            cache_path = directory / f"music-vocal-screen-v5-{key}.json"
            if cache_path.is_file():
                try:
                    cached = json.loads(cache_path.read_text(encoding="utf-8"))
                    # Only definitive decisions are reusable. An uncertain or
                    # inconclusive outcome can be caused by a transient remote
                    # classifier timeout; re-run it on resume instead of
                    # permanently poisoning the candidate's cache entry.
                    if cached.get("schema") == 5 and cached.get("status") in {
                        "no_vocals", "vocal_detected"
                    } and int(cached.get("check_count") or 0) >= 1:
                        return cached
                except (OSError, ValueError, TypeError):
                    pass
    except (OSError, ValueError, TypeError) as exc:
        return {"status": "inconclusive", "reason": f"cache_setup:{type(exc).__name__}"}

    def make_sample(out_path: Path, windows: list[tuple[float, float]]) -> bool:
        try:
            if len(windows) == 1:
                start, span = windows[0]
                args = [
                    "-y", "-ss", f"{start:.3f}", "-i", str(source), "-t", f"{span:.3f}",
                    "-vn", "-ac", "1", "-ar", "32000", "-c:a", "pcm_s16le", str(out_path),
                ]
            else:
                filters = []
                split_labels = "".join(f"[src{i}]" for i in range(len(windows)))
                filters.append(f"[0:a]asplit={len(windows)}{split_labels}")
                labels = []
                for i, (start, span) in enumerate(windows):
                    labels.append(f"[win{i}]")
                    filters.append(
                        f"[src{i}]atrim=start={start:.3f}:duration={span:.3f},"
                        f"asetpts=PTS-STARTPTS[win{i}]"
                    )
                filters.append("".join(labels) + f"concat=n={len(windows)}:v=0:a=1[out]")
                args = [
                    "-y", "-i", str(source), "-vn", "-filter_complex", ";".join(filters),
                    "-map", "[out]", "-ac", "1", "-ar", "32000",
                    "-c:a", "pcm_s16le", str(out_path),
                ]
            ffmpeg.run_ffmpeg(args, timeout=35)
            return out_path.is_file() and out_path.stat().st_size > 44
        except Exception as exc:
            logger.warning("Music vocal sample preparation failed (%s)", type(exc).__name__)
            return False

    try:
        duration = float(ffmpeg.audio_duration(str(source)) or 0.0)
        if not math.isfinite(duration) or duration <= 0.15:
            return {"status": "inconclusive", "reason": "invalid_audio_duration"}
        with tempfile.TemporaryDirectory(prefix="yt-music-vocal-screen-") as td:
            tmp = Path(td)
            initial_span = min(12.0, duration)
            initial_wav = tmp / "music-opening-sample.wav"
            if not make_sample(initial_wav, [(0.0, initial_span)]):
                return {"status": "inconclusive", "reason": "opening_sample_build_failed"}
            first = _music_vocal_decision(initial_wav)
            checks = [first]
            # An uncertain or vocal-positive opening already fails. For clean
            # openings, test a second independent view so a local vocal passage
            # elsewhere in the rendered music clip is less likely to slip by.
            if first.get("status") != "no_vocals":
                decision = first
            elif duration <= 12.0:
                decision = first
            else:
                span = min(7.0, duration / 3.0)
                starts = [0.0, max(0.0, duration * 0.5 - span * 0.5), max(0.0, duration - span)]
                windows: list[tuple[float, float]] = []
                for start in starts:
                    if not any(abs(start - old[0]) < 0.25 for old in windows):
                        windows.append((start, min(span, duration - start)))
                montage = tmp / "music-distributed-samples.wav"
                if not make_sample(montage, windows):
                    return {"status": "inconclusive", "reason": "distributed_sample_build_failed"}
                second = _music_vocal_decision(montage)
                checks.append(second)
                statuses = [str(x.get("status") or "inconclusive") for x in checks]
                if any(x == "vocal_detected" for x in statuses):
                    decision = {**second, "status": "vocal_detected", "reason": "vocal_content_detected_in_one_or_more_views"}
                elif all(x == "no_vocals" for x in statuses):
                    decision = {**second, "status": "no_vocals", "reason": "two_independent_audio_views_confirmed_no_vocals"}
                elif any(x == "uncertain" for x in statuses):
                    decision = {**second, "status": "uncertain", "reason": "classifier_uncertain_in_at_least_one_view"}
                else:
                    decision = {**second, "status": "inconclusive", "reason": "classifier_failed_in_at_least_one_view"}
        result = {
            "schema": 5,
            "status": str(decision.get("status") or "inconclusive"),
            "reason": str(decision.get("reason") or "no_classifier_reason"),
            "human_voice": str(decision.get("human_voice") or "UNCERTAIN"),
            "singing_or_humming": str(decision.get("singing_or_humming") or "UNCERTAIN"),
            "classifier_version": AUDIO_VOCAL_CLASSIFIER_VERSION,
            "sampled_audio_s": round(min(12.0, duration) + (sum(span for _, span in windows) if duration > 12.0 else 0.0), 2)
                if 'windows' in locals() and duration > 12.0 else round(min(12.0, duration), 2),
            "check_count": len(checks),
            "view_statuses": [str(x.get("status") or "inconclusive") for x in checks],
        }
        # Cache only definitive results. Uncertain/inconclusive outcomes may
        # reflect transient network/model-worker failures and must be retried on
        # the next resume; they are never accepted as evidence of no vocals.
        if cache_path is not None and result["status"] in {"no_vocals", "vocal_detected"}:
            try:
                temp = cache_path.with_suffix(".tmp")
                temp.write_text(json.dumps(result, sort_keys=True), encoding="utf-8")
                os.replace(temp, cache_path)
            except OSError as exc:
                logger.debug("music vocal-screen cache write skipped: %s", type(exc).__name__)
        logger.info("Music vocal screen status=%s views=%s sampled_s=%.1f",
                    result["status"], result["view_statuses"], result["sampled_audio_s"])
        return result
    except Exception as exc:
        logger.warning("Music vocal screen failed closed (%s)", type(exc).__name__)
        return {"status": "inconclusive", "reason": f"screen_error:{type(exc).__name__}"}

def _numeric(value, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Parakeet returned invalid {field} timestamp") from exc
    if not math.isfinite(number):
        raise ValueError(f"Parakeet returned non-finite {field} timestamp")
    return number


def _join_tokens(tokens: list[str]) -> str:
    text = ""
    tight_left = set(",.;:!?%)]}»”’")
    tight_right = set("([{«“‘")
    for raw in tokens:
        token = str(raw or "").strip()
        if not token:
            continue
        if not text:
            text = token
        elif token[0] in tight_left or text[-1] in tight_right:
            text += token
        else:
            text += " " + token
    return text.strip()


def _normalise_response(payload: dict, duration: float, source_path: str,
                        elapsed: float, provider: dict,
                        attempts: list[str]) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Parakeet response is not a JSON object")
    raw_words = payload.get("words")
    if not isinstance(raw_words, list) or not raw_words:
        raise ValueError("Parakeet response contained no word-level timestamps")

    raw_ends: list[float] = []
    for item in raw_words:
        if not isinstance(item, dict):
            raise ValueError("Parakeet returned a malformed word entry")
        raw_ends.append(_numeric(item.get("end", item.get("end_time")), "end"))
    max_raw_end = max(raw_ends)
    # NVIDIA's hosted endpoint returns timestamp offsets in milliseconds.
    # Permit seconds-formatted responses too, but never silently accept a
    # truncated timestamp list for long audio.
    scale = 0.001 if max_raw_end > duration + max(2.0, duration * 0.005) else 1.0

    words: list[dict] = []
    previous_start = -1.0
    for index, item in enumerate(raw_words):
        start = _numeric(item.get("start", item.get("start_time")), "start") * scale
        end = _numeric(item.get("end", item.get("end_time")), "end") * scale
        word = str(item.get("word", item.get("text", "")) or "").strip()
        if not word:
            raise ValueError(f"Parakeet returned an empty word at index {index}")
        # The hosted CTC endpoint sometimes assigns the first valid token a
        # zero-width span (start=end=0). Borrow the next token's start only
        # when it is close; otherwise use a conservative 40 ms minimum span.
        if end == start:
            next_start = None
            for following in raw_words[index + 1:index + 5]:
                try:
                    candidate = _numeric(
                        following.get("start", following.get("start_time")), "start"
                    ) * scale
                except (AttributeError, ValueError):
                    continue
                if candidate > start + 0.001:
                    next_start = candidate
                    break
            end = (next_start if next_start is not None and next_start - start <= 0.30
                   else start + 0.04)
        if start < -0.05 or end <= start or end > duration + max(2.0, duration * 0.005):
            raise ValueError(f"Parakeet returned an out-of-range timestamp at word {index}")
        if start < previous_start - 0.05:
            raise ValueError("Parakeet word timestamps are not chronological")
        previous_start = start
        confidence = item.get("confidence", item.get("conf", item.get("probability")))
        try:
            confidence = float(confidence) if confidence is not None else None
            if confidence is not None and not math.isfinite(confidence):
                confidence = None
        except (TypeError, ValueError):
            confidence = None
        words.append({
            "i": index, "word": word,
            "start": round(max(0.0, start), 3), "end": round(end, 3),
            "conf": round(confidence, 4) if confidence is not None else None,
        })

    last_end = words[-1]["end"]
    if duration > 60 and last_end < duration * 0.5:
        raise ValueError("Parakeet timestamps cover less than half of the audio; response may be truncated")

    text = str(payload.get("text") or "").strip()
    if not text:
        text = _join_tokens([word["word"] for word in words])
    if not text:
        raise ValueError("Parakeet returned an empty transcript")

    # The API provides word timings; create segment spans solely from those
    # timings. Boundaries are punctuation, long pauses, or a modest max size.
    segments: list[dict] = []
    group: list[dict] = []
    def flush() -> None:
        if not group:
            return
        segments.append({
            "id": f"seg_{len(segments) + 1:04d}",
            "start": group[0]["start"],
            "end": group[-1]["end"],
            "text": _join_tokens([w["word"] for w in group]),
        })
        group.clear()
    for word in words:
        if group:
            gap = word["start"] - group[-1]["end"]
            previous = group[-1]["word"].rstrip()
            if gap >= 1.6 or len(group) >= 18 or previous.endswith((".", "!", "?")):
                flush()
        group.append(word)
    flush()
    if not segments:
        raise ValueError("Parakeet transcript could not be segmented")

    return {
        "engine": "nvidia-parakeet-ctc-1.1b-asr",
        "model": PARAKEET_MODEL,
        "language": "en-US",
        "duration": round(duration, 3),
        "source_path": source_path,
        "text": text,
        "segments": segments,
        "words": words,
        "word_count": len(words),
        "transcribe_seconds": round(elapsed, 2),
        "provider_id": str(provider.get("id") or ""),
        "provider_name": str(provider.get("name") or provider.get("id") or "NVIDIA provider"),
        "providers_tried": len(attempts),
        "provider_attempt_ids": list(attempts),
        "validation": {"ok": True, "issues": [],
                       "timestamp_coverage": round(last_end / duration, 4) if duration > 0 else 0.0},
    }


def transcribe_auto(path: str, model_name: str | None = None,
                    language: str | None = None,
                    progress: ProgressCB | None = None, **kwargs) -> dict:
    """Transcribe with NVIDIA Parakeet CTC ASR; model_name is deliberately ignored.

    Master Plan model selection cannot affect this function. Local Whisper models
    and cached Whisper results are never consulted.
    """
    del model_name, kwargs
    source = Path(path).expanduser()
    if not source.is_file():
        raise RuntimeError(f"transcription audio file does not exist: {source}")
    if language and not str(language).lower().startswith("en"):
        raise RuntimeError("NVIDIA Parakeet CTC 1.1B ASR is English-only; select English audio")
    candidates = _provider_candidates()
    if not candidates:
        raise RuntimeError(
            "No enabled NVIDIA provider with a saved API key is available for Parakeet ASR. "
            "Add or enable a NVIDIA provider in API Manager."
        )

    started = time.monotonic()
    duration = float(ffmpeg.audio_duration(str(source)) or 0.0)
    if not math.isfinite(duration) or duration <= 0:
        raise RuntimeError("could not determine a valid audio duration for Parakeet ASR")
    timeout_s = max(180, min(REQUEST_READ_TIMEOUT_MAX_S, int(120 + duration * 0.2)))
    if progress:
        progress("Preparing 16 kHz mono audio for NVIDIA Parakeet CTC ASR", 0.04)

    failures: list[str] = []
    tried: list[str] = []
    # NVIDIA's official HTTP API accepts a WAV upload with word_time_offsets=True.
    with tempfile.TemporaryDirectory(prefix="yt-parakeet-asr-") as td:
        wav_path = Path(td) / "audio_16k_mono.flac"
        conversion_timeout = max(180, min(900, int(duration * 1.5 + 60)))
        ffmpeg.run_ffmpeg([
            "-y", "-i", str(source), "-vn", "-ac", "1", "-ar", "16000",
            "-c:a", "flac", "-compression_level", "5", str(wav_path),
        ], timeout=conversion_timeout)
        if not wav_path.is_file() or wav_path.stat().st_size <= 128:
            raise RuntimeError("FFmpeg did not produce a valid FLAC file for NVIDIA Parakeet ASR")
        logger.info(
            "Parakeet upload prepared format=lossless_FLAC duration_s=%.1f size_mib=%.2f mode=one_single_request",
            duration, wav_path.stat().st_size / (1024 * 1024),
        )
        if progress:
            progress(
                f"Uploading full {duration / 60:.1f}-minute lossless FLAC in one NVIDIA Parakeet request "
                f"({wav_path.stat().st_size / (1024 * 1024):.1f} MiB)", 0.10
            )

        for index, (provider, api_key) in enumerate(candidates):
            provider_id = str(provider.get("id") or f"provider-{index + 1}")
            tried.append(provider_id)
            name = str(provider.get("name") or provider_id)
            if progress:
                progress(f"NVIDIA Parakeet ASR: trying saved provider {index + 1}/{len(candidates)} ({name})",
                         min(0.12 + index * 0.12, 0.68))
            request_started = time.monotonic()
            try:
                response = _post_parakeet_transcription(
                    wav_path, api_key, timeout_s, provider_id
                )
                status = int(getattr(response, "status_code", 0) or 0)
                if status < 200 or status >= 300:
                    raise RuntimeError(f"HTTP {status or 'unknown'}")
                try:
                    payload = response.json()
                except Exception as exc:
                    raise ValueError("response was not valid JSON") from exc
                elapsed = time.monotonic() - started
                result = _normalise_response(
                    payload, duration, str(source), elapsed, provider, tried
                )
                result["provider_request_seconds"] = round(time.monotonic() - request_started, 2)
                if progress:
                    progress(f"Parakeet ASR complete: {result['word_count']} words with word timestamps",
                             0.96)
                logger.info(
                    "NVIDIA Parakeet ASR succeeded provider=%s attempts=%d duration=%.1fs words=%d elapsed=%.1fs",
                    provider_id, len(tried), duration, result["word_count"], elapsed,
                )
                if progress:
                    progress("NVIDIA Parakeet ASR transcript validated", 1.0)
                return result
            except Exception as exc:
                if isinstance(exc, requests.Timeout):
                    reason = f"request timed out ({type(exc).__name__}: {str(exc)[:160]})"
                elif isinstance(exc, requests.ConnectionError):
                    reason = f"connection failed ({type(exc).__name__}: {str(exc)[:160]})"
                else:
                    reason = f"{type(exc).__name__}: {str(exc)[:180]}"
                failures.append(f"{provider_id} ({reason})")
                logger.warning("NVIDIA Parakeet ASR provider failed provider=%s reason=%s; moving to next saved NVIDIA provider",
                               provider_id, reason)

    details = "; ".join(failures) if failures else "no provider responded"
    raise RuntimeError(
        f"NVIDIA Parakeet CTC ASR failed on all {len(candidates)} configured NVIDIA provider(s): {details}"
    )


def release_transcription_resources() -> None:
    """Release temporary Python/native allocations after cloud transcription."""
    gc.collect()
    try:
        import ctypes
        try:
            libc = ctypes.CDLL("libc.so.6")
        except OSError:
            libc = ctypes.CDLL("libc.so")
        trim = getattr(libc, "malloc_trim", None)
        if trim is not None:
            try:
                trim(0)
            except Exception as exc:
                # This is an optional allocator optimisation. It must never mask
                # the transcription result or turn a platform quirk into failure.
                logger.debug("optional malloc_trim call failed: %s", exc)
    except (OSError, ImportError, AttributeError, TypeError, ValueError) as exc:
        logger.debug("optional libc memory trimming is unavailable: %s", exc)
