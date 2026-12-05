"""Fallback ordering and circuit aggregation tests."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import pytest

from mcppaw_qdrant.channels.errors import circuit_open_error
from mcppaw_qdrant.channels.factory import (
    _FallbackEmbeddingProvider,
    _FallbackRerankProvider,
)
from mcppaw_qdrant.channels.ports import RerankHit
from mcppaw_qdrant.domain.fingerprints import build_embedding_fingerprint
from mcppaw_qdrant.domain.models import EmbeddingFingerprint
from mcppaw_qdrant.runtime.errors import ChannelError, ErrorCode

_LOGGER = logging.getLogger("test.channels.fallback")


def _fingerprint(dim: int = 8) -> EmbeddingFingerprint:
    return build_embedding_fingerprint(
        provider="openai_embeddings",
        model="fake-model",
        revision="",
        quantization="",
        dim=dim,
        normalize=False,
        query_prefix="",
        document_prefix="",
        max_length=0,
    )


def _error(
    code: ErrorCode = ErrorCode.EMBEDDING_UNAVAILABLE,
    *,
    failure_class: str = "R",
) -> ChannelError:
    error = ChannelError(code, "fake failure", retryable=True)
    error.__dict__["failure_class"] = failure_class
    return error


class FakeEmbedding:
    def __init__(self, *, name: str, fail: ChannelError | None = None) -> None:
        self.name = name
        self.fail = fail
        self.calls = 0

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        if self.fail is not None:
            raise self.fail
        return [[float(len(text))] for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        if self.fail is not None:
            raise self.fail
        return [float(len(text))]

    def fingerprint(self) -> EmbeddingFingerprint:
        return _fingerprint()


class FakeRerank:
    def __init__(self, *, fail: ChannelError | None = None) -> None:
        self.fail = fail
        self.calls = 0

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        top_n: int,
    ) -> list[RerankHit]:
        self.calls += 1
        if self.fail is not None:
            raise self.fail
        return [
            RerankHit(index=0, score=0.9, channel="fake", model="fake-model"),
        ]


@pytest.mark.asyncio
async def test_order_and_same_fingerprint() -> None:
    primary = FakeEmbedding(
        name="primary",
        fail=_error(ErrorCode.EMBEDDING_UNAVAILABLE, failure_class="R"),
    )
    fallback = FakeEmbedding(name="fallback")
    provider = _FallbackEmbeddingProvider(
        primary=primary,
        fallbacks=[fallback],
        names=["primary", "fallback"],
        logger=_LOGGER,
    )
    vectors = await provider.embed_documents(["a", "bb"])
    assert vectors == [[1.0], [2.0]]
    assert primary.calls == 1
    assert fallback.calls == 1
    assert provider.fingerprint() == _fingerprint()


@pytest.mark.asyncio
async def test_all_open_returns_circuit_open_min_retry_after() -> None:
    primary = FakeEmbedding(name="primary", fail=circuit_open_error("embedding", 100))
    fallback = FakeEmbedding(name="fallback", fail=circuit_open_error("embedding", 50))
    provider = _FallbackEmbeddingProvider(
        primary=primary,
        fallbacks=[fallback],
        names=["primary", "fallback"],
        logger=_LOGGER,
    )
    with pytest.raises(ChannelError) as excinfo:
        await provider.embed_query("q")
    assert excinfo.value.code is ErrorCode.CHANNEL_CIRCUIT_OPEN
    assert excinfo.value.details["retry_after_ms"] == 50


@pytest.mark.asyncio
async def test_rerank_fallback_marks_fallback_used() -> None:
    primary = FakeRerank(
        fail=_error(ErrorCode.RERANK_UNAVAILABLE, failure_class="R"),
    )
    fallback = FakeRerank()
    provider = _FallbackRerankProvider(
        primary=primary,
        fallbacks=[fallback],
        names=["primary", "fallback"],
        logger=_LOGGER,
    )
    hits = await provider.rerank("q", ["a"], 1)
    assert primary.calls == 1
    assert fallback.calls == 1
    assert hits[0].fallback_used is True


@pytest.mark.asyncio
async def test_non_switchable_error_does_not_try_fallback() -> None:
    primary = FakeEmbedding(
        name="primary",
        fail=_error(ErrorCode.EMBEDDING_BAD_RESPONSE, failure_class="N"),
    )
    fallback = FakeEmbedding(name="fallback")
    provider = _FallbackEmbeddingProvider(
        primary=primary,
        fallbacks=[fallback],
        names=["primary", "fallback"],
        logger=_LOGGER,
    )
    with pytest.raises(ChannelError):
        await provider.embed_query("q")
    assert fallback.calls == 0
