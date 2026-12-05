"""Channel ports and shared DTOs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from mcppaw_qdrant.domain.models import EmbeddingFingerprint


class RerankHit(BaseModel):
    """One rerank result; ``index`` refers to the request document order."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int
    score: float
    channel: str | None = None
    model: str | None = None
    fallback_used: bool = False


class EmbeddingProvider(Protocol):
    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...

    def fingerprint(self) -> EmbeddingFingerprint: ...


class EmbeddingProviderFactory(Protocol):
    def build(
        self,
        *,
        embedding_dim_override: int | None = None,
    ) -> EmbeddingProvider: ...


class RerankProvider(Protocol):
    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        top_n: int,
    ) -> list[RerankHit]: ...


@dataclass(frozen=True)
class Providers:
    embedding: EmbeddingProvider
    rerank: RerankProvider | None
