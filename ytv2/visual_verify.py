from __future__ import annotations
"""Actual-frame semantic QC for downloaded stock footage.

Technical quality (resolution/blur/overlays) and semantic fit are separate gates.
The VLM is fail-closed: unavailable/ambiguous output is UNKNOWN, never PASS.
"""
import base64
import hashlib
import json
import logging
import math
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import requests

from app.config import get_secret
from ytv2 import config as media_config

logger = logging.getLogger("ytv2.visual_verify")
MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
PROMPT_VERSION = "scene-fit-5frames-v8-nemotron-3.5-super-vl-no-technical-screen"
_TIMEOUT_S = 65
_SAMPLE_RATIOS = (0.10, 0.30, 0.50, 0.70, 0.90)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _core_action_required(query: str) -> bool:
    """Only actions in the normalized visible shot are mandatory for QC."""
    return bool(re.search(
        r"\b(search|searching|open|opens|opening|close(?!\s+up\b|[-]up\b)|closing|walk|walking|sit|sitting|"
        r"run|running|write|writing|carry|carrying|drive|driving|enter|entering|"
        r"exit|exiting|press|pressing|turn|turning|point|pointing|look|looking|"
        r"hold|holding|install|installing|check|checking|talk|talking|ring|ringing|"
        r"crawl|crawling|stand|standing|reach|reaching|unlock|unlocking|"
        r"appear(?:s|ed|ing)?|emerg(?:e|es|ed|ing)|form(?:s|ed|ing)|"
        r"materializ(?:e|es|ed|ing)|imprint(?:s|ed|ing))\b",
        str(query or "").casefold(),
    ))


def _empty_scene_required(query: str) -> bool:
    q = " ".join(str(query or "").casefold().split())
    # "Empty train seat" is a local object condition, not an entirely empty carriage.
    if re.search(r"\bempty\s+(?:(?:train|subway|railway)\s+)?(?:seat|seats|chair|chairs)\b", q):
        return False
    return bool(re.search(
        r"\b(no people|no person|nobody|no one|without people|without a person|unoccupied|empty scene|empty room|empty hallway|empty bedroom)\b",
        q,
    ))

def _metadata_conflict(query: str, candidate: dict[str, Any] | None) -> str | None:
    """Metadata may veto an obvious mismatch; it can never prove a visual match."""
    if not isinstance(candidate, dict):
        return None
    title = str(candidate.get("title") or "").casefold()
    description = str(candidate.get("description") or "").casefold()
    metadata = " ".join((title, description))
    q = str(query or "").casefold()
    def has(*terms: str) -> bool:
        return any(term in metadata for term in terms)
    if _empty_scene_required(q) and has("woman", "man", "girl", "boy", "child", "children",
                                        "family", "bedtime", "mother", "father", "people"):
        return "candidate metadata describes people/bedtime content for an explicitly empty scene"
    if "warehouse" in q and has("bedroom", "bedtime", "baby", "child", "family", "kitchen", "refrigerator"):
        return "candidate metadata describes a domestic scene, not a warehouse"
    if ("truck stop" in q or "gas station" in q) and has("road construction", "roadwork", "construction site"):
        if not has("gas station", "truck stop", "service station", "petrol station", "rest area"):
            return "candidate metadata identifies road construction, not a truck stop/service station"
    if ("hotel" in q or "elevator" in q) and has("laptop", "editing video", "video editor", "computer screen"):
        return "candidate metadata describes laptop/video-editing footage, not a hotel/elevator"
    if "truck driver" in q and has("crime scene", "binoculars", "detective") and not has("truck driver", "lorry driver"):
        return "candidate metadata describes a crime-scene/detective shot, not a truck driver"
    if ("security monitor" in q or "camera feed" in q) and has("placing leftovers", "cooking", "food preparation"):
        return "candidate metadata describes food/kitchen activity, not surveillance footage"
    return None


def _sidecar(path: Path) -> Path:
    return Path(str(path) + ".visual_qc.json")


def _load_cached(path: Path, digest: str, query: str) -> dict[str, Any] | None:
    sidecar = _sidecar(path)
    if not sidecar.is_file():
        return None
    try:
        row = json.loads(sidecar.read_text(encoding="utf-8"))
        if (row.get("sha256") == digest
                and row.get("query_key") == " ".join(str(query).split()).casefold()
                and row.get("model") == MODEL
                and row.get("prompt_version") == PROMPT_VERSION
                and row.get("decision") in {"pass", "partial", "reject"}):
            return row
    except Exception:
        return None
    return None


def _save_sidecar(path: Path, result: dict[str, Any]) -> None:
    target = _sidecar(path)
    tmp = target.with_name(target.name + ".tmp")
    try:
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(target)
    except OSError as exc:
        logger.warning("Could not persist visual-QC sidecar for %s: %s", path.name, type(exc).__name__)


def _sample_frames(path: Path) -> list[str]:
    probe = subprocess.run(
        [str(media_config.FFPROBE), "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, timeout=20, check=True,
    )
    duration = float(probe.stdout.strip())
    if not math.isfinite(duration) or duration < 1.0:
        raise ValueError("clip is too short for semantic inspection")
    frames: list[str] = []
    with tempfile.TemporaryDirectory(prefix="ytv2-vlm-") as temp:
        root = Path(temp)
        for index, ratio in enumerate(_SAMPLE_RATIOS):
            frame = root / f"frame-{index}.jpg"
            at = max(0.0, min(duration * ratio, duration - 0.08))
            subprocess.run(
                [str(media_config.FFMPEG), "-y", "-hide_banner", "-loglevel", "error",
                 "-ss", f"{at:.3f}", "-i", str(path), "-frames:v", "1",
                 "-vf", "scale=512:288:force_original_aspect_ratio=decrease,pad=512:288:(ow-iw)/2:(oh-ih)/2",
                 "-q:v", "7", str(frame)],
                capture_output=True, timeout=25, check=True,
            )
            if not frame.is_file() or frame.stat().st_size < 1000:
                raise RuntimeError("could not extract all five semantic-QC frames")
            frames.append(base64.b64encode(frame.read_bytes()).decode("ascii"))
    return frames


def _answer_json(message: dict) -> dict[str, Any]:
    """Read structured JSON from the visible answer or a reasoning field."""
    import json as _json

    def as_text(value: Any) -> str:
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, list):
            chunks = []
            for part in value:
                if isinstance(part, str):
                    chunks.append(part)
                elif isinstance(part, dict):
                    text = part.get("text")
                    if isinstance(text, str):
                        chunks.append(text)
            return "\\n".join(chunks).strip()
        if isinstance(value, dict):
            if isinstance(value.get("text"), str):
                return value["text"].strip()
            return _json.dumps(value, ensure_ascii=False)
        return ""

    candidates = [
        message.get("content"),
        message.get("reasoning_content"),
        message.get("reasoning"),
    ]
    decoder = _json.JSONDecoder()
    for candidate in candidates:
        if isinstance(candidate, dict) and "decision" in candidate:
            return candidate
        raw = as_text(candidate)
        if not raw:
            continue
        try:
            value = _json.loads(raw)
            if isinstance(value, dict) and "decision" in value:
                return value
        except (TypeError, ValueError):
            pass
        # Allow a short preamble/fence around a single JSON object.
        cursor = 0
        while True:
            start = raw.find("{", cursor)
            if start < 0:
                break
            try:
                value, _end = decoder.raw_decode(raw[start:])
                if isinstance(value, dict) and "decision" in value:
                    return value
            except (TypeError, ValueError):
                pass
            cursor = start + 1
    raise ValueError("Nemotron response did not contain a JSON decision object")

def verify_video_scene(
    path: str | Path,
    query: str,
    *,
    allow_partial: bool = False,
    force: bool = False,
    candidate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify the actual downloaded clip against its scene prompt.

    Returns decision=pass|partial|reject|unknown. Callers may use only PASS,
    or PARTIAL when their shot specification explicitly permits neutral B-roll.
    """
    media = Path(path)
    query = " ".join(str(query or "").split()).strip()
    if not media.is_file() or media.stat().st_size < 20_000:
        return {"decision": "unknown", "reason": "downloaded clip missing or too small"}
    if not query:
        return {"decision": "unknown", "reason": "empty scene query"}

    candidate_row = candidate if isinstance(candidate, dict) else {}
    directive = candidate_row.get("directive") if isinstance(candidate_row.get("directive"), dict) else {}
    story_context = (candidate_row.get("_ytv2_story_title")
                     or candidate_row.get("story_title")
                     or directive.get("story_title") or "")
    from ytv2.media import video_search_intent
    visual_intent = video_search_intent(query, story_context=str(story_context)) or query
    cache_query_key = " ".join(visual_intent.split()).casefold()

    # Metadata may veto an obvious contradiction in the normalized visible shot,
    # but titles/tags are never accepted as proof of a visual match.
    metadata_reason = _metadata_conflict(visual_intent, candidate)
    if metadata_reason:
        return {"decision": "reject", "reason": metadata_reason, "metadata_conflict": True}

    try:
        digest = _sha256(media)
    except OSError as exc:
        return {"decision": "unknown", "reason": "could not hash clip: " + type(exc).__name__}
    if not force:
        cached = _load_cached(media, digest, cache_query_key)
        if cached is not None:
            return cached

    try:
        key = get_secret("nvidia-nim")
        if not key:
            return {"decision": "unknown", "reason": "NVIDIA NIM vision credential is not configured"}
        frames = _sample_frames(media)
    except Exception as exc:
        return {"decision": "unknown", "reason": "frame preparation failed: " + type(exc).__name__}

    empty_required = _empty_scene_required(visual_intent)
    prompt = (
        "You are a strict stock-footage semantic quality reviewer.\n"
        "ORIGINAL PLANNED SHOT (narrative context and optional style notes): " + query + "\n"
        "CORE VISIBLE SHOT TO VERIFY (the mandatory visual target): " + visual_intent + "\n"
        "The CORE VISIBLE SHOT line defines the mandatory visible subject, action (when a verb is present), and setting. "
        "Evaluate only that normalized core for stock-footage matching. Actions, microdetails, and supernatural effects present only in the ORIGINAL PLANNED SHOT but omitted from the CORE VISIBLE SHOT are NOT required in the source clip; they may be created by editing, sound design, or compositing. "
        "The original planned shot may contain camera/capture styling such as POV, CCTV, security-camera overlay, grain, film texture, slow pan, zoom, lens, timestamp, color grade, low-light aesthetic, or cinematic pacing. "
        "Those camera/capture/style preferences are NOT required scene content: their absence must never cause rejection, must not be listed as a missing requirement or contradiction, and must not lower confidence when the core shot is visibly correct. "
        "Specific props, wardrobe, and story-only microdetails that are absent from the CORE VISIBLE SHOT are preferences unless they visibly contradict the core subject or setting. "
        "The five images are chronological frames extracted from the SAME real video, at 10%, 30%, 50%, 70%, and 90%. "
        "Treat every frame independently. Describe what is actually visible in each frame. "
        "The stock title, tags, and query are not visual evidence. Never invent an object, person, action, location, camera overlay, floor number, clothing, or facial attribute that is not clearly visible. "
        "Do not infer the city or a real person's identity. "
        "A PASS requires the core subject AND setting to be clearly visible together in at least FOUR of the FIVE sampled frames. If the CORE VISIBLE SHOT contains a clear physical action, that action must also be visibly occurring; do not require camera movement or visual effects. "
        "Count frames individually; do not count the whole video as a match merely because one frame contains a relevant object. "
        "If a different main setting appears in two or more frames, do not PASS. "
        "PARTIAL is allowed only when the clip is honestly useful neutral establishing/detail B-roll; pipeline defaults to rejecting PARTIAL. "
        "REJECT when the core subject or setting is wrong, or required details contradict the footage. "
        + ("CRITICAL EMPTY-SCENE RULE: the target explicitly requires an entirely empty scene/no people. If ANY ONE of the five sampled frames contains a visible person, child, body, or animal, decision MUST be reject. Do not call a clip empty because the last frame is empty.\n" if empty_required else "")
        + ("EMPTY-SEAT RULE: when the target is an empty train seat, verify that the target seat itself is unoccupied. Other passengers elsewhere in the train are allowed and must not cause rejection.\n" if re.search(r"\bempty\s+(?:(?:train|subway|railway)\s+)?(?:seat|seats)\b", visual_intent.casefold()) else "")
        + "Return a compact JSON object with: decision (pass/partial/reject), confidence (0.0-1.0), "
        "visible_scene (one sentence), frame_summaries (array of exactly five short descriptions in order), "
        "matching_frame_indices (array of one-based frame numbers 1-5 where the core subject AND setting are both clearly visible), "
        "any_people_visible (boolean), core_subject_match (boolean), setting_match (boolean), "
        "action_match (boolean), supported_requirements (array), missing_requirements (array), "
        "contradictions (array), recommended_use (one sentence), reason (one sentence)."
    )
    content = [{"type": "text", "text": prompt}]
    content.extend(
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + frame}}
        for frame in frames
    )
    payload = {
        "model": MODEL,
        "temperature": 0.6,
        "top_p": 0.95,
        "max_tokens": 2048,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "stock_footage_scene_review",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "decision": {"type": "string", "enum": ["pass", "partial", "reject"]},
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                        "visible_scene": {"type": "string"},
                        "frame_summaries": {"type": "array", "items": {"type": "string"}, "minItems": 5, "maxItems": 5},
                        "matching_frame_indices": {"type": "array", "items": {"type": "integer"}},
                        "any_people_visible": {"type": "boolean"},
                        "core_subject_match": {"type": "boolean"},
                        "setting_match": {"type": "boolean"},
                        "action_match": {"type": "boolean"},
                        "supported_requirements": {"type": "array", "items": {"type": "string"}},
                        "missing_requirements": {"type": "array", "items": {"type": "string"}},
                        "contradictions": {"type": "array", "items": {"type": "string"}},
                        "recommended_use": {"type": "string"},
                        "reason": {"type": "string"}
                    },
                    "required": [
                        "decision", "confidence", "visible_scene", "frame_summaries",
                        "matching_frame_indices", "any_people_visible", "core_subject_match",
                        "setting_match", "action_match", "supported_requirements",
                        "missing_requirements", "contradictions", "recommended_use", "reason"
                    ],
                    "additionalProperties": False
                }
            }
        },
        "messages": [
            {"role": "system", "content": "Return only the required JSON object. Do not include analysis or prose."},
            {"role": "user", "content": content},
        ],
    }
    try:
        response = requests.post(
            API_URL,
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
            json=payload, timeout=_TIMEOUT_S,
        )
        if not response.ok:
            return {"decision": "unknown", "reason": f"VLM HTTP {response.status_code}: {response.text[:180]}"}
        response_body = response.json()
        choices = response_body.get("choices") or []
        message = (choices[0].get("message") or {}) if choices else {}
        if not choices:
            raise ValueError("Nemotron response contained no choices; keys=" + ",".join(sorted(response_body.keys())))
        answer = _answer_json(message)
    except Exception as exc:
        return {"decision": "unknown", "reason": "VLM request/parse failed: " + type(exc).__name__ + ": " + str(exc)[:180]}

    decision = str(answer.get("decision") or "unknown").strip().lower()
    if decision in {"false", "no", "fail"}:
        decision = "reject"
    elif decision in {"true", "yes"}:
        decision = "pass"
    if decision not in {"pass", "partial", "reject"}:
        decision = "unknown"

    contradictions = answer.get("contradictions") or []
    missing = answer.get("missing_requirements") or []
    any_people = answer.get("any_people_visible") is True
    core_ok = answer.get("core_subject_match") is True
    setting_ok = answer.get("setting_match") is True
    action_ok = answer.get("action_match") is True
    core_action_required = _core_action_required(visual_intent)
    try:
        confidence = float(answer.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0

    # The model is not allowed to override these deterministic fail-closed rules.
    if empty_required and any_people:
        decision = "reject"
        contradictions = list(contradictions) + ["a person/animal is visible in an empty-scene requirement"]
    frame_summaries = answer.get("frame_summaries") or []
    raw_matching_frames = answer.get("matching_frame_indices")
    if isinstance(raw_matching_frames, list):
        matching_frames = sorted({
            int(x) for x in raw_matching_frames
            if str(x).strip().isdigit() and 1 <= int(x) <= len(_SAMPLE_RATIOS)
        })
    else:
        matching_frames = []
    if decision == "pass" and (
        len(frame_summaries) != len(_SAMPLE_RATIOS)
        or len(matching_frames) < 4
    ):
        decision = "unknown" if len(frame_summaries) != len(_SAMPLE_RATIOS) else "partial"
    # Reconcile contradictory VLM labels against its explicit frame evidence.
    # Some responses label an obvious matching shot as "reject" while also
    # returning >=4 matching frames, high confidence, true subject/setting
    # flags, no contradictions and no missing requirements. In that case the
    # structured evidence is internally consistent and the single label is
    # the outlier; do not discard a valid real clip.
    strong_visual_evidence = bool(
        len(frame_summaries) == len(_SAMPLE_RATIOS)
        and len(matching_frames) >= 4
        and confidence >= 0.78
        and core_ok and setting_ok
        and (not core_action_required or action_ok)
        and not contradictions and not missing
        and not (empty_required and any_people)
    )
    if strong_visual_evidence:
        decision = "pass"
    elif decision == "pass" and (
        confidence < 0.78 or not core_ok or not setting_ok
        or (core_action_required and not action_ok)
        or contradictions or missing
    ):
        decision = "unknown" if confidence < 0.55 else "partial"
    if decision == "partial" and not allow_partial:
        decision = "reject"

    result: dict[str, Any] = {
        "decision": decision,
        "confidence": confidence,
        "visible_scene": answer.get("visible_scene"),
        "frame_summaries": frame_summaries,
        "matching_frame_indices": matching_frames,
        "matching_frame_count": len(matching_frames),
        "any_people_visible": any_people,
        "core_subject_match": core_ok,
        "setting_match": setting_ok,
        "action_match": action_ok,
        "core_action_required": core_action_required,
        "supported_requirements": answer.get("supported_requirements") or [],
        "missing_requirements": missing,
        "contradictions": contradictions,
        "recommended_use": answer.get("recommended_use"),
        "reason": answer.get("reason") or "No reason supplied",
        "sha256": digest,
        "query_key": cache_query_key,
        "model": MODEL,
        "prompt_version": PROMPT_VERSION,
        "frames_sampled": len(frames),
        "verified_at": time.time(),
    }
    _save_sidecar(media, result)
    return result


# --- Pre-selection vision gates for remote video candidates and photo results -

def _candidate_qc_path() -> Path:
    return media_config.HOME / "cache" / "visual_candidate_qc.json"


def _candidate_qc_key(kind: str, candidate: dict, query: str) -> str:
    identity = str(candidate.get("id") or candidate.get("candidate_id") or
                   candidate.get("direct_url") or candidate.get("url") or "")
    raw = f"{kind}|{identity}|{' '.join(str(query or '').split()).casefold()}|{MODEL}|{PROMPT_VERSION}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _candidate_qc_load(key: str) -> dict[str, Any] | None:
    try:
        data = json.loads(_candidate_qc_path().read_text(encoding="utf-8"))
        row = (data.get("rows") or {}).get(key)
        if (isinstance(row, dict) and row.get("decision") in {"pass", "reject"}
                and time.time() - float(row.get("verified_at") or 0) < 7 * 86400):
            return dict(row)
    except Exception:
        pass
    return None


def _candidate_qc_save(key: str, result: dict[str, Any]) -> None:
    path = _candidate_qc_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except Exception:
            data = {}
        rows = data.get("rows") if isinstance(data.get("rows"), dict) else {}
        rows[key] = dict(result)
        if len(rows) > 600:
            rows = dict(sorted(rows.items(),
                               key=lambda item: float(item[1].get("verified_at") or 0))[-600:])
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": 1, "rows": rows},
                                  ensure_ascii=False, separators=(",", ":")),
                       encoding="utf-8")
        tmp.replace(path)
    except OSError as exc:
        logger.warning("could not cache candidate visual result: %s", type(exc).__name__)


def _vlm_candidate_request(prompt: str, frames: list[str], schema: dict,
                           schema_name: str) -> dict[str, Any]:
    key = get_secret("nvidia-nim")
    if not key:
        raise RuntimeError("NVIDIA NIM vision credential is not configured")
    content = [{"type": "text", "text": prompt}]
    content.extend({"type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64," + frame}}
                   for frame in frames)
    payload = {
        "model": MODEL, "temperature": 0.2, "top_p": 0.9,
        "max_tokens": 1600, "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": schema_name, "strict": True, "schema": schema},
        },
        "messages": [
            {"role": "system", "content": "Return only the requested JSON object. No analysis or prose."},
            {"role": "user", "content": content},
        ],
    }
    response = requests.post(API_URL,
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        json=payload, timeout=_TIMEOUT_S)
    if not response.ok:
        raise RuntimeError(f"VLM HTTP {response.status_code}: {response.text[:160]}")
    choices = response.json().get("choices") or []
    if not choices:
        raise RuntimeError("VLM returned no choices")
    return _answer_json(choices[0].get("message") or {})


_VIDEO_CANDIDATE_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["pass", "partial", "reject"]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "visible_scene": {"type": "string"},
        "frame_summaries": {"type": "array", "items": {"type": "string"}, "minItems": 5, "maxItems": 5},
        "matching_frame_indices": {"type": "array", "items": {"type": "integer"}},
        "core_subject_match": {"type": "boolean"},
        "setting_match": {"type": "boolean"},
        "action_match": {"type": "boolean"},
        "any_people_visible": {"type": "boolean"},
        "missing_requirements": {"type": "array", "items": {"type": "string"}},
        "contradictions": {"type": "array", "items": {"type": "string"}},
        "reason": {"type": "string"},
    },
    "required": ["decision", "confidence", "visible_scene", "frame_summaries",
                 "matching_frame_indices", "core_subject_match", "setting_match",
                 "action_match", "any_people_visible", "missing_requirements",
                 "contradictions", "reason"],
    "additionalProperties": False,
}


def _sample_remote_video(candidate: dict[str, Any]) -> list[str]:
    """Extract five genuine frames from the provider's video URL, one at a time."""
    url = str(candidate.get("direct_url") or candidate.get("url") or "").strip()
    if not url.startswith(("https://", "http://")):
        raise ValueError("candidate has no direct video URL")
    duration = float(candidate.get("duration") or 0.0)
    if not math.isfinite(duration) or duration < 1.0:
        raise ValueError("candidate has no usable video duration")
    frames: list[str] = []
    with tempfile.TemporaryDirectory(prefix="ytv2-candidate-vlm-") as temp:
        root = Path(temp)
        for index, ratio in enumerate(_SAMPLE_RATIOS):
            frame = root / f"candidate-frame-{index}.jpg"
            at = max(0.0, min(duration * ratio, duration - 0.08))
            cmd = [
                str(media_config.FFMPEG), "-y", "-hide_banner", "-loglevel", "error",
                "-rw_timeout", "14000000", "-user_agent", "Mozilla/5.0 ProjectYT",
                "-ss", f"{at:.3f}", "-i", url,
                "-frames:v", "1",
                "-vf", "scale=512:288:force_original_aspect_ratio=decrease,pad=512:288:(ow-iw)/2:(oh-ih)/2",
                "-q:v", "7", str(frame),
            ]
            subprocess.run(cmd, capture_output=True, timeout=20, check=True)
            if not frame.is_file() or frame.stat().st_size < 1000:
                raise RuntimeError("one or more remote video frames could not be extracted")
            frames.append(base64.b64encode(frame.read_bytes()).decode("ascii"))
    return frames


def verify_video_candidate(candidate: dict[str, Any], query: str, *,
                           force: bool = False) -> dict[str, Any]:
    """Vision-check actual candidate video frames before media.choose_video()."""
    query = " ".join(str(query or "").split()).strip()
    if not isinstance(candidate, dict) or not query:
        return {"decision": "unknown", "reason": "candidate or scene query missing"}
    key = _candidate_qc_key("video", candidate, query)
    # Story plans describe editorial effects (for example, a supernatural
    # handprint appearing). Stock footage cannot be expected to contain that
    # effect. Match the same concrete visible core used by the downloaded-file
    # verifier, while preserving the original prompt as narrative context.
    directive = candidate.get("directive") if isinstance(candidate.get("directive"), dict) else {}
    story_context = (candidate.get("_ytv2_story_title") or candidate.get("story_title")
                     or directive.get("story_title") or "")
    from ytv2.media import video_search_intent
    visible_target = video_search_intent(query, story_context=str(story_context)) or query
    intent = " ".join(str(visible_target).split())[:1800]
    expected_query_key = " ".join(intent.split()).casefold()
    expected_prompt_version = PROMPT_VERSION + "-remote-candidate-v2-core-visible"
    if not force:
        cached = _candidate_qc_load(key)
        if (cached
                and str(cached.get("query_key") or "") == expected_query_key
                and str(cached.get("prompt_version") or "") == expected_prompt_version):
            return cached
    conflict = _metadata_conflict(intent, candidate)
    if conflict:
        result = {"decision": "reject", "reason": conflict, "metadata_conflict": True,
                  "verified_at": time.time(), "model": MODEL}
        _candidate_qc_save(key, result)
        return result
    started = time.monotonic()
    try:
        frames = _sample_remote_video(candidate)
        empty_required = _empty_scene_required(intent)
        prompt = (
            "Strict pre-selection review of a real stock VIDEO. The following five images are "
            "chronological frames extracted from the SAME candidate video at 10%, 30%, 50%, "
            "70%, and 90%.\n"
            "ORIGINAL PLANNED SHOT (narrative context and possible editorial effects): " + query + "\n"
            "CORE VISIBLE SHOT TO VERIFY (mandatory physical subject, action and setting): " + intent + "\n"
            "The CORE VISIBLE SHOT is the only mandatory stock-footage target. The original plan "
            "may describe supernatural, impossible, or editorial effects (such as a handprint "
            "appearing, an invisible presence, or a mark materializing). Do NOT require those "
            "effects to exist in source footage when they are not part of the core visible shot; "
            "they may be created later through editing or compositing. Do not treat story effects "
            "as missing requirements or contradictions. "
            "Judge actual pixels, not the title, tags, provider or query. Describe each frame. "
            "A PASS requires the core subject and setting together in at least FOUR of FIVE frames. "
            "If the CORE VISIBLE SHOT contains a physical action, that action must be visibly "
            "occurring in the sampled sequence. A generic train-seat shot without the required "
            "hand-to-seat action is NOT a match. Do not invent details or identities. "
            "Reject contradictions and a different primary setting. "
            + ("EMPTY SCENE: reject if any sampled frame contains any person or animal. " if empty_required else "")
            + "Return exactly five frame summaries and one-based matching frame numbers."
        )
        answer = _vlm_candidate_request(prompt, frames, _VIDEO_CANDIDATE_SCHEMA,
                                        "preselection_video_scene_check")
        matching = sorted({int(x) for x in (answer.get("matching_frame_indices") or [])
                           if str(x).isdigit() and 1 <= int(x) <= 5})
        summaries = answer.get("frame_summaries") or []
        try:
            confidence = float(answer.get("confidence") or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        core_ok = answer.get("core_subject_match") is True
        setting_ok = answer.get("setting_match") is True
        action_required = _core_action_required(intent)
        action_ok = answer.get("action_match") is True
        contradictions = answer.get("contradictions") or []
        missing = answer.get("missing_requirements") or []
        people = answer.get("any_people_visible") is True
        passed = bool(
            answer.get("decision") == "pass"
            and confidence >= 0.78
            and len(summaries) == 5 and len(matching) >= 4
            and core_ok and setting_ok
            and (not action_required or action_ok)
            and not contradictions and not missing
            and not (empty_required and people)
        )
        result = {
            "decision": "pass" if passed else "reject",
            "confidence": confidence, "visible_scene": answer.get("visible_scene"),
            "frame_summaries": summaries, "matching_frame_indices": matching,
            "matching_frame_count": len(matching), "core_subject_match": core_ok,
            "setting_match": setting_ok, "action_match": action_ok,
            "missing_requirements": missing, "contradictions": contradictions,
            "reason": answer.get("reason") or "VLM did not meet the strict video acceptance gate",
            "frames_sampled": len(frames), "model": MODEL,
            "query_key": " ".join(intent.split()).casefold(),
            "prompt_version": PROMPT_VERSION + "-remote-candidate-v2-core-visible",
            "elapsed_s": round(time.monotonic()-started, 3), "verified_at": time.time(),
        }
        _candidate_qc_save(key, result)
        return result
    except Exception as exc:
        return {"decision": "unknown", "reason": "candidate frame/VLM check failed: " +
                type(exc).__name__ + ": " + str(exc)[:160],
                "elapsed_s": round(time.monotonic()-started, 3), "model": MODEL}


_IMAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["pass", "reject"]},
        "classification": {"type": "string", "enum": ["exact_visual_still", "close_visual_still", "unsuitable"]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "visible_scene": {"type": "string"},
        "essential_subject_match": {"type": "boolean"},
        "setting_match": {"type": "boolean"},
        "pose_or_state_match": {"type": "boolean"},
        "critical_requirements_match": {"type": "boolean"},
        "temporal_action_not_verifiable": {"type": "boolean"},
        "supported_requirements": {"type": "array", "items": {"type": "string"}},
        "missing_requirements": {"type": "array", "items": {"type": "string"}},
        "contradictions": {"type": "array", "items": {"type": "string"}},
        "reason": {"type": "string"},
    },
    "required": ["decision", "classification", "confidence", "visible_scene",
                 "essential_subject_match", "setting_match", "pose_or_state_match",
                 "critical_requirements_match", "temporal_action_not_verifiable", "supported_requirements",
                 "missing_requirements", "contradictions", "reason"],
    "additionalProperties": False,
}


def _sample_image_url(url: str) -> tuple[str, str]:
    """Fetch a single small preview with a strict byte ceiling and normalize to JPEG."""
    from PIL import Image
    import io
    response = None
    # Providers occasionally rate-limit hotlink preview requests. Retry only
    # transient HTTP statuses, at most twice, and keep the wait bounded so an
    # unavailable image source cannot stall the phone's acquisition stage.
    for attempt in range(3):
        response = requests.get(
            url, timeout=(8, 14), stream=True,
            headers={"User-Agent": "ProjectYT/2.0"},
        )
        status_code = int(getattr(response, "status_code", 200) or 200)
        if status_code in {429, 500, 502, 503, 504} and attempt < 2:
            retry_after = str(getattr(response, "headers", {}).get("Retry-After") or "").strip()
            try:
                delay_s = min(2.0, max(0.0, float(retry_after)))
            except (TypeError, ValueError):
                delay_s = 0.4 * (attempt + 1)
            close = getattr(response, "close", None)
            if callable(close):
                close()
            if delay_s:
                time.sleep(delay_s)
            continue
        break
    if response is None:
        raise RuntimeError("image preview request did not produce a response")
    raw = bytearray()
    with response:
        response.raise_for_status()
        for chunk in response.iter_content(64 * 1024):
            if chunk:
                raw.extend(chunk)
                if len(raw) > 4 * 1024 * 1024:
                    raise ValueError("image preview exceeds 4 MiB limit")
    if len(raw) < 1024:
        raise ValueError("image preview is empty or too small")
    digest = hashlib.sha256(raw).hexdigest()
    # Candidate previews are deliberately small. Do not decode an enormous
    # provider image into RAM just because its compressed response was small.
    # Do not change Image.MAX_IMAGE_PIXELS here: Pillow's Image module is a
    # process-wide singleton shared with visual_assets. Mutating the global
    # here silently lowers the full-resolution download limit for every
    # subsequent still-image download in this process. Enforce the preview
    # ceiling locally before decoding instead.
    with Image.open(io.BytesIO(raw)) as im:
        if im.width <= 0 or im.height <= 0 or im.width * im.height > 12_000_000:
            raise ValueError("image preview exceeds the 12 MP RAM-safe vision limit")
        im.verify()
    with Image.open(io.BytesIO(raw)) as im:
        if im.width <= 0 or im.height <= 0 or im.width * im.height > 12_000_000:
            raise ValueError("image preview exceeds the 12 MP RAM-safe vision limit")
        im = im.convert("RGB")
        im.thumbnail((768, 768), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        im.save(buffer, format="JPEG", quality=82, optimize=True)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return encoded, digest


def verify_image_candidate(candidate: dict[str, Any], query: str, *,
                           force: bool = False) -> dict[str, Any]:
    """Vision-check one small photo preview; only an explicit PASS may be downloaded."""
    query = " ".join(str(query or "").split()).strip()
    if not isinstance(candidate, dict) or not query:
        return {"decision": "unknown", "reason": "candidate or scene query missing"}
    key = _candidate_qc_key("image", candidate, query)
    if not force:
        cached = _candidate_qc_load(key)
        expected_query_key = " ".join(query.split()).casefold()
        expected_prompt_version = PROMPT_VERSION + "-still-image-v3"
        if (cached
                and str(cached.get("query_key") or "") == expected_query_key
                and str(cached.get("prompt_version") or "") == expected_prompt_version
                and cached.get("critical_requirements_match") is True):
            return cached
    preview_url = str(candidate.get("preview_url") or candidate.get("direct_url") or candidate.get("url") or "")
    started = time.monotonic()
    try:
        frame, preview_sha = _sample_image_url(preview_url)
        prompt = (
            "You are reviewing ONE real stock photograph as a possible still-image fallback "
            "for a planned video shot.\nTARGET SCENE: " + query + "\n"
            "Judge only what is visible in the photograph, not title/tags/metadata. "
            "Any line labelled 'story context' is background narrative, not a required visible object. "
            "Non-photographable ideas such as a ghost, invisible presence, whisper, silence, fear, "
            "or a warning do not need to appear literally in a still. Do not reject solely because "
            "these narrative ideas cannot be photographed. "
            "The image may represent a moment or pose associated with an action, but one still "
            "cannot prove that temporal movement occurred. Never claim walking, swinging, "
            "slowing, speaking or other movement actually happened unless the image itself "
            "shows a static pose/state relevant to that moment. "
            "For a close-up or POV close-up, do not require a distant background or environment "
            "that is outside the requested crop unless the target explicitly asks that it be visible. "
            "PASS only if the essential physical subject, any explicitly requested visible setting, "
            "pose/state AND all critical visual requirements are visibly correct, no contradiction "
            "changes the shot meaning, and the image is useful as a timeline still. A missing "
            "temporal action may be accepted only as a CLOSE still when its static pose/state "
            "preserves the shot meaning; a missing critical subject, prop or required visible state "
            "must be rejected. "
            "Use exact_visual_still when the required visible scene is directly represented. "
            "Use close_visual_still when the central subject and setting preserve the essential "
            "meaning but a nonessential detail or temporal action cannot be proven. "
            "Use unsuitable when the essential scene is absent or contradictory. "
            "A random photo of a person near the right location is not a match."
        )
        answer = _vlm_candidate_request(prompt, [frame], _IMAGE_SCHEMA,
                                        "still_image_scene_check")
        try:
            confidence = float(answer.get("confidence") or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        classification = str(answer.get("classification") or "unsuitable")
        contradictions = answer.get("contradictions") or []
        missing = answer.get("missing_requirements") or []
        passed = bool(
            answer.get("decision") == "pass"
            and classification in {"exact_visual_still", "close_visual_still"}
            and confidence >= 0.78
            and answer.get("essential_subject_match") is True
            and answer.get("setting_match") is True
            and answer.get("pose_or_state_match") is True
            and answer.get("critical_requirements_match") is True
            and not contradictions
        )
        result = {
            "decision": "pass" if passed else "reject",
            "classification": classification if classification in {
                "exact_visual_still", "close_visual_still", "unsuitable"
            } else "unsuitable",
            "confidence": confidence, "visible_scene": answer.get("visible_scene"),
            "essential_subject_match": answer.get("essential_subject_match") is True,
            "setting_match": answer.get("setting_match") is True,
            "pose_or_state_match": answer.get("pose_or_state_match") is True,
            "critical_requirements_match": answer.get("critical_requirements_match") is True,
            "temporal_action_not_verifiable": answer.get("temporal_action_not_verifiable") is True,
            "supported_requirements": answer.get("supported_requirements") or [],
            "missing_requirements": missing, "contradictions": contradictions,
            "reason": answer.get("reason") or "VLM did not pass the still-image suitability gate",
            "preview_sha256": preview_sha,
            "query_key": " ".join(query.split()).casefold(),
            "frames_sampled": 1, "model": MODEL,
            "prompt_version": PROMPT_VERSION + "-still-image-v3",
            "elapsed_s": round(time.monotonic()-started, 3), "verified_at": time.time(),
        }
        _candidate_qc_save(key, result)
        return result
    except Exception as exc:
        return {"decision": "unknown", "reason": "image preview/VLM check failed: " +
                type(exc).__name__ + ": " + str(exc)[:160],
                "elapsed_s": round(time.monotonic()-started, 3), "model": MODEL}
