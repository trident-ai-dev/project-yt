"""API operation profiles (spec §9).

The pipeline requests LOGICAL operations. Profiles map an operation to
model requirements, retry policy, token budget and output schema — never
to a hard-coded vendor.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..version import PROMPT_VERSION, SCHEMA_VERSION


@dataclass(frozen=True)
class OperationProfile:
    id: str
    name: str
    schema: str
    description: str
    temperature: float = 0.4
    max_tokens: int = 2400
    same_provider_retries: int = 2
    base_delay_s: float = 2.0
    max_delay_s: float = 10.0
    required_capabilities: tuple[str, ...] = ("json",)
    preferred_models: tuple[str, ...] = ()   # provider:model strings, in order
    cacheable: bool = False
    prompt_version: str = PROMPT_VERSION
    schema_version: str = SCHEMA_VERSION

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "name": self.name, "schema": self.schema,
            "description": self.description, "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "same_provider_retries": self.same_provider_retries,
            "base_delay_s": self.base_delay_s, "max_delay_s": self.max_delay_s,
            "required_capabilities": list(self.required_capabilities),
            "preferred_models": list(self.preferred_models),
            "cacheable": self.cacheable,
        }


OPERATIONS: dict[str, OperationProfile] = {
    op.id: op for op in [
        OperationProfile(
            "global_blueprint", "Global Video Blueprint", "global_blueprint",
            "Analyze the full narration and create the global video blueprint: "
            "title, style, visual language and a chapter arc.",
            cacheable=True, max_tokens=2000),
        OperationProfile(
            "chapter_planning", "Chapter Planning", "chapter_planning",
            "Refine the chapter arc into final chapters with mood and keywords.",
            cacheable=True, max_tokens=1600),
        OperationProfile(
            "chunk_planning", "Chunk Planning", "chunk_planning",
            "Plan the scenes for one bounded chunk of the narration: intents, "
            "visual subjects, keywords, durations, transitions.",
            cacheable=True, max_tokens=2000),
        OperationProfile(
            "scene_planning", "Scene Planning", "scene_planning",
            "Refine a single scene: search keywords, visual intent, style notes.",
            cacheable=True, max_tokens=800),
        OperationProfile(
            "footage_review", "Footage Review", "footage_review",
            "Approve or reject a selected stock clip for a scene using only its "
            "structured metadata. On reject, give exact replacement requirements.",
            max_tokens=600),
        OperationProfile(
            "timeline_planning", "Visual Timeline Plan", "timeline_planning",
            "Map selected clips to scenes: ordering, source ranges, transitions, "
            "emphasis. Word timestamps are computed deterministically afterwards.",
            cacheable=True, max_tokens=2200),
        OperationProfile(
            "sync_review", "Word Sync Review", "sync_review",
            "Semantically review the computed visual timeline against the words "
            "in each event. Approve or request targeted repairs.",
            max_tokens=1200),
        OperationProfile(
            "footage_review_batch", "Footage Review (chunk batch)", "footage_review_batch",
            "Review the selected stock clips for ALL scenes of one chunk in a single "
            "call. Each entry carries a scene and its chosen candidate metadata; "
            "return one decision per entry. Approve only genuine matches.",
            max_tokens=2000),
        OperationProfile(
            "audio_review_batch", "Audio Review (chunk batch)", "audio_review_batch",
            "Review the selected audio assets (music/SFX/ambience) for one chunk in "
            "a single call. Return one decision per entry.",
            max_tokens=1200),
        OperationProfile(
            "audio_planning", "Audio Blueprint", "audio_planning",
            "Plan music, ambience and SFX placement with volume relationships, "
            "fades and ducking for one chunk.",
            cacheable=True, max_tokens=2000),
        OperationProfile(
            "audio_review", "Audio Review", "audio_review",
            "Review the audio blueprint for fit and repetition.",
            max_tokens=800),
        OperationProfile(
            "chunk_review", "Chunk QC Review", "chunk_review",
            "Semantic QC of one finished chunk: visual relevance, narrative fit, "
            "pacing, repetition, audio fit, style consistency.",
            max_tokens=1000),
        OperationProfile(
            "global_consistency", "Global Consistency QC", "qc_issues",
            "Check global consistency across merged chunks.",
            max_tokens=1000),
        OperationProfile(
            "narrative_review", "Narrative QC", "qc_issues",
            "Check narrative continuity across the whole video.",
            max_tokens=1000),
        OperationProfile(
            "timeline_review", "Timeline QC", "qc_issues",
            "Check global timeline consistency.",
            max_tokens=1000),
        OperationProfile(
            "audio_global_review", "Global Audio QC", "qc_issues",
            "Check audio consistency across the whole video.",
            max_tokens=1000),
        OperationProfile(
            "final_qc", "Final QC", "qc_issues",
            "Final high-confidence creative QC of the assembled video.",
            max_tokens=1000),
    ]
}

CAPABILITIES_BY_TYPE = {
    "openai_compatible": ("chat", "json", "list_models"),
    "anthropic": ("chat", "json"),
    "ollama": ("chat", "json", "list_models"),
    "mock": ("chat", "json", "list_models"),
}
