"""Retrieval DTOs: search results and embedded chunks.

``ChunkHit`` is defined in:mod:`mcppaw_qdrant.domain.models` and re-exported
here . The remaining models are the frozen service DTOs of
/. No MCP/Qdrant/channel types cross this module.
"""

from __future__ import annotations

import math
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from mcppaw_qdrant.domain.models import ChunkDraft, ChunkHit

_FROZEN = ConfigDict(frozen=True, extra="forbid")


class EmbeddedChunk(BaseModel):
    """One chunk draft paired with its embedding (upload output)."""

    model_config = _FROZEN

    draft: ChunkDraft
    vector: list[float]

    @field_validator("vector")
    @classmethod
    def _validate_vector(cls, value: list[float]) -> list[float]:
        if not value:
            raise ValueError("vector must not be empty")
        if any(not math.isfinite(component) for component in value):
            raise ValueError("vector components must be finite")
        return value


class ResolvedSearchParams(BaseModel):
    """Effective C/N/k and rerank switch returned by ``resolve_params``."""

    model_config = _FROZEN

    top_k: int
    candidate_limit: int
    rerank_candidate_limit: int
    rerank_enabled: bool


class SearchResult(BaseModel):
    """Frozen search outcome; empty ``hits`` is not an error."""

    model_config = _FROZEN

    hits: list[ChunkHit]
    top_k: int
    candidate_limit: int
    rerank_candidate_limit: int
    rerank_enabled: bool
    rerank_applied: bool
    rerank_model: str | None
    rerank_fallback_used: bool
    rerank_degraded: bool
    rerank_skip_reason: Literal["disabled", "no_candidates", "degraded"] | None
    rerank_failure_code: str | None
    degraded_reason: str | None
    candidate_count: int

    @model_validator(mode="after")
    def _validate_state(self) -> Self:
        if self.candidate_count < 0:
            raise ValueError("candidate_count must be >= 0")
        if self.rerank_applied:
            if self.rerank_skip_reason is not None:
                raise ValueError("rerank_skip_reason must be None when rerank is applied")
            if self.rerank_degraded:
                raise ValueError("rerank_degraded must be false when rerank is applied")
            if self.rerank_model is None:
                raise ValueError("rerank_model must be set when rerank is applied")
        if self.rerank_degraded:
            if self.rerank_failure_code is None:
                raise ValueError("rerank_failure_code is required when degraded")
            if self.degraded_reason != self.rerank_failure_code:
                raise ValueError("degraded_reason must equal rerank_failure_code")
            if self.rerank_skip_reason != "degraded":
                raise ValueError('rerank_skip_reason must be "degraded" when degraded')
            if self.rerank_applied or self.rerank_fallback_used:
                raise ValueError("degraded result cannot be applied or use a fallback")
        if not self.rerank_degraded:
            if self.rerank_failure_code is not None:
                raise ValueError("rerank_failure_code is only set when degraded")
            if self.degraded_reason is not None:
                raise ValueError("degraded_reason is only set when degraded")
        return self


__all__ = [
    "ChunkHit",
    "EmbeddedChunk",
    "ResolvedSearchParams",
    "SearchResult",
]
