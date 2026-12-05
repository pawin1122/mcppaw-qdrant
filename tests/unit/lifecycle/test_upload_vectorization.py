"""Interface integration for the upload workflow."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from mcppaw_qdrant.domain.fingerprints import build_embedding_fingerprint
from mcppaw_qdrant.domain.models import EmbeddingFingerprint
from mcppaw_qdrant.lifecycle.dto import UploadDocumentRequest
from mcppaw_qdrant.retrieval.vectorization import VectorizationService
from tests.unit.lifecycle.conftest import (
    FakeClock,
    FakeVectorization,
    build_harness,
    load_config_for,
)


class _Provider:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.texts: list[str] = []

    def fingerprint(self) -> EmbeddingFingerprint:
        return build_embedding_fingerprint(
            provider="openai_embeddings",
            model="fake",
            revision="",
            quantization="",
            dim=self.dim,
            normalize=False,
            query_prefix="",
            document_prefix="",
            max_length=0,
        )

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.texts.extend(texts)
        return [[0.1] * self.dim for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        return [0.1] * self.dim


class _Factory:
    def __init__(self, provider: _Provider) -> None:
        self.provider = provider

    def build(self, *, embedding_dim_override: int | None = None) -> _Provider:
        return self.provider


async def test_upload_uses_real_vectorization_service(tmp_path: Path) -> None:
    config = load_config_for(tmp_path, dim=4, batch_size=1)
    provider = _Provider(4)
    vectorization = VectorizationService(
        provider=provider,
        provider_factory=_Factory(provider),
        embedding=config.embedding,
        clock=FakeClock(),
        logger=logging.getLogger("tests.lifecycle.vectorization"),
    )
    harness = build_harness(
        config,
        vectorization=cast(FakeVectorization, vectorization),
    )
    content = "\n\n".join("段落" + "x" * 300 for _ in range(3))
    result = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="vector.md", content=content)
    )
    assert result.chunk_count == len(provider.texts)
    assert result.chunk_count >= 2
    document = harness.repo.documents[result.document_id]
    assert document.embedding_dim == 4
    assert await harness.repo.count_chunks(result.document_id, True) == result.chunk_count
