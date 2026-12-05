"""Unit tests for ``VectorizationService``."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import cast

import pytest

from mcppaw_qdrant.config.models import EmbeddingConfig
from mcppaw_qdrant.retrieval.vectorization import VectorizationService
from mcppaw_qdrant.runtime.clock import SystemClock
from mcppaw_qdrant.runtime.errors import (
    ChannelError,
    DimensionMismatchError,
    ErrorCode,
    InvalidArgumentError,
    render_message,
)
from tests.unit.retrieval.support import (
    FakeEmbeddingProvider,
    FakeEmbeddingProviderFactory,
    make_config,
    make_draft,
)

_LOGGER = logging.getLogger("tests.retrieval.vectorization")


def _embedding(
    config: EmbeddingConfig,
    *,
    probe_timeout_ms: int | None = None,
) -> EmbeddingConfig:
    if probe_timeout_ms is None:
        return config
    return config.model_copy(update={"probe_timeout_ms": probe_timeout_ms})


def _service(
    tmp_path: Path,
    *,
    provider: FakeEmbeddingProvider,
    factory: FakeEmbeddingProviderFactory | None = None,
    dim: int = 8,
    normalize: bool = False,
    probe_timeout_ms: int | None = None,
) -> VectorizationService:
    config = make_config(tmp_path, dim=dim, normalize=normalize)
    return VectorizationService(
        provider=provider,
        provider_factory=factory
        or FakeEmbeddingProviderFactory(response_dim=max(dim, 1)),
        embedding=_embedding(config.embedding, probe_timeout_ms=probe_timeout_ms),
        clock=SystemClock(),
        logger=_LOGGER,
    )


async def test_embed_chunks_order_and_values(tmp_path: Path) -> None:
    provider = FakeEmbeddingProvider(dim=4, response_dim=4)
    service = _service(tmp_path, provider=provider, dim=4)
    drafts = [make_draft(0, "alpha"), make_draft(1, "beta")]

    embedded = await service.embed_chunks(drafts)

    assert [item.draft for item in embedded] == drafts
    assert [item.vector for item in embedded] == [
        [1.0, 2.0, 3.0, 4.0],
        [1.0, 2.0, 3.0, 4.0],
    ]
    # The  adapter owns query/document prefixes.
    assert provider.received_documents == [["alpha", "beta"]]


async def test_embed_chunks_empty_returns_empty(tmp_path: Path) -> None:
    provider = FakeEmbeddingProvider(dim=4, response_dim=4)
    service = _service(tmp_path, provider=provider, dim=4)

    assert await service.embed_chunks([]) == []
    assert provider.document_calls == 0


async def test_embed_chunks_count_mismatch(tmp_path: Path) -> None:
    provider = FakeEmbeddingProvider(
        dim=4,
        response_dim=4,
        responses=[[1.0, 2.0, 3.0, 4.0]],
    )
    service = _service(tmp_path, provider=provider, dim=4)

    with pytest.raises(ChannelError) as excinfo:
        await service.embed_chunks([make_draft(0, "alpha"), make_draft(1, "beta")])

    assert excinfo.value.code is ErrorCode.EMBEDDING_BAD_RESPONSE
    assert excinfo.value.details == {
        "reason": "count_mismatch",
        "source": "embedding_response",
    }


async def test_embed_chunks_dimension_mismatch(tmp_path: Path) -> None:
    provider = FakeEmbeddingProvider(
        dim=4,
        response_dim=4,
        responses=[[1.0, 2.0, 3.0]],
    )
    service = _service(tmp_path, provider=provider, dim=4)

    with pytest.raises(DimensionMismatchError) as excinfo:
        await service.embed_chunks([make_draft(0, "alpha")])

    assert excinfo.value.code is ErrorCode.DIMENSION_MISMATCH
    assert excinfo.value.details == {
        "expected": 4,
        "actual": 3,
        "source": "embedding_response",
    }


@pytest.mark.parametrize(
    "component",
    [None, True, "1.0", float("nan"), float("inf")],
)
async def test_embed_chunks_rejects_non_numeric_components(
    tmp_path: Path,
    component: object,
) -> None:
    bad = cast(float, component)
    provider = FakeEmbeddingProvider(
        dim=2,
        response_dim=2,
        responses=[[1.0, bad]],
    )
    service = _service(tmp_path, provider=provider, dim=2)

    with pytest.raises(ChannelError) as excinfo:
        await service.embed_chunks([make_draft(0, "alpha")])

    assert excinfo.value.code is ErrorCode.EMBEDDING_BAD_RESPONSE
    assert excinfo.value.details["reason"] == "non_numeric"


async def test_embed_chunks_normalizes_l2(tmp_path: Path) -> None:
    provider = FakeEmbeddingProvider(
        dim=2,
        response_dim=2,
        responses=[[3.0, 4.0]],
    )
    service = _service(tmp_path, provider=provider, dim=2, normalize=True)

    embedded = await service.embed_chunks([make_draft(0, "alpha")])

    assert embedded[0].vector == pytest.approx([0.6, 0.8])


async def test_embed_query_empty(tmp_path: Path) -> None:
    provider = FakeEmbeddingProvider(dim=4, response_dim=4)
    service = _service(tmp_path, provider=provider, dim=4)

    with pytest.raises(InvalidArgumentError) as excinfo:
        await service.embed_query("  \t  ")

    assert excinfo.value.details["reason"] == "empty_query"
    assert excinfo.value.details["field"] == "query"
    assert provider.query_calls == 0


async def test_embed_query_strips_text(tmp_path: Path) -> None:
    provider = FakeEmbeddingProvider(dim=2, response_dim=2)
    service = _service(tmp_path, provider=provider, dim=2)

    vector = await service.embed_query("  hello  ")

    assert vector == [1.0, 2.0]
    assert provider.received_queries == ["hello"]


@pytest.mark.parametrize(
    "component",
    [None, True, "1.0", float("nan"), float("inf")],
)
async def test_embed_query_rejects_non_numeric_components(
    tmp_path: Path,
    component: object,
) -> None:
    bad = cast(float, component)
    provider = FakeEmbeddingProvider(
        dim=2,
        response_dim=2,
        query_response=[1.0, bad],
    )
    service = _service(tmp_path, provider=provider, dim=2)

    with pytest.raises(ChannelError) as excinfo:
        await service.embed_query("hello")

    assert excinfo.value.code is ErrorCode.EMBEDDING_BAD_RESPONSE
    assert excinfo.value.details["reason"] == "non_numeric"


async def test_embed_query_dimension_mismatch(tmp_path: Path) -> None:
    provider = FakeEmbeddingProvider(
        dim=4,
        response_dim=4,
        query_response=[1.0, 2.0],
    )
    service = _service(tmp_path, provider=provider, dim=4)

    with pytest.raises(DimensionMismatchError) as excinfo:
        await service.embed_query("hello")

    assert excinfo.value.details == {
        "expected": 4,
        "actual": 2,
        "source": "embedding_response",
    }


async def test_probe_dim_cached_single_flight(tmp_path: Path) -> None:
    provider = FakeEmbeddingProvider(dim=0, response_dim=8)
    service = _service(tmp_path, provider=provider, dim=0)

    results = await asyncio.gather(*(service.probe_dim() for _ in range(5)))

    assert results == [8, 8, 8, 8, 8]
    assert provider.document_calls == 1
    assert provider.received_documents == [["dimension-probe"]]
    assert await service.probe_dim() == 8
    assert provider.document_calls == 1


async def test_embed_query_uses_cached_probe_dim(tmp_path: Path) -> None:
    provider = FakeEmbeddingProvider(
        dim=0,
        response_dim=8,
        query_response=[1.0, 2.0, 3.0, 4.0],
        allow_query=True,
    )
    service = _service(tmp_path, provider=provider, dim=0)
    assert await service.probe_dim() == 8

    with pytest.raises(DimensionMismatchError) as excinfo:
        await service.embed_query("hello")

    assert excinfo.value.details == {
        "expected": 8,
        "actual": 4,
        "source": "embedding_response",
    }


@pytest.mark.parametrize(
    "component",
    [None, True, "1.0", float("nan"), float("inf")],
)
async def test_probe_dim_rejects_non_numeric_components(
    tmp_path: Path,
    component: object,
) -> None:
    bad = cast(float, component)
    provider = FakeEmbeddingProvider(
        dim=0,
        response_dim=2,
        responses=[[1.0, bad]],
    )
    service = _service(tmp_path, provider=provider, dim=0)

    with pytest.raises(DimensionMismatchError) as excinfo:
        await service.probe_dim()

    assert excinfo.value.details["source"] == "embedding_response"
    assert excinfo.value.details["actual"] == 2


async def test_probe_dim_timeout(tmp_path: Path) -> None:
    provider = FakeEmbeddingProvider(dim=0, response_dim=8, document_delay=10.0)
    service = _service(
        tmp_path,
        provider=provider,
        dim=0,
        probe_timeout_ms=500,
    )

    with pytest.raises(ChannelError) as excinfo:
        await service.probe_dim()

    assert excinfo.value.code is ErrorCode.EMBEDDING_TIMEOUT
    assert excinfo.value.details == {"timeout_ms": 500, "batch_index": 0}


async def test_probe_dim_failure_not_cached(tmp_path: Path) -> None:
    failure = ChannelError(
        ErrorCode.EMBEDDING_UNAVAILABLE,
        render_message(ErrorCode.EMBEDDING_UNAVAILABLE),
        retryable=True,
        details={"reason": "unreachable"},
    )
    provider = FakeEmbeddingProvider(
        dim=0,
        response_dim=8,
        document_failure=failure,
    )
    service = _service(tmp_path, provider=provider, dim=0)

    with pytest.raises(ChannelError) as excinfo:
        await service.probe_dim()
    assert excinfo.value.code is ErrorCode.EMBEDDING_UNAVAILABLE

    provider.document_failure = None
    assert await service.probe_dim() == 8
    assert provider.document_calls == 2


async def test_refresh_provider_uses_factory_override(tmp_path: Path) -> None:
    initial = FakeEmbeddingProvider(dim=0, response_dim=8)
    factory = FakeEmbeddingProviderFactory(response_dim=8)
    service = _service(tmp_path, provider=initial, factory=factory, dim=0)

    service.refresh_provider(embedding_dim_override=8)

    assert factory.overrides == [8]
    assert len(factory.providers) == 1
    vector = await service.embed_query("hello")
    assert vector == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    assert factory.providers[0].query_calls == 1
    assert initial.query_calls == 0
    await asyncio.sleep(0)
    assert initial.close_calls == 1


async def test_embed_chunks_uses_refreshed_provider_dim(tmp_path: Path) -> None:
    initial = FakeEmbeddingProvider(dim=0, response_dim=3)
    factory = FakeEmbeddingProviderFactory(response_dim=3)
    service = _service(tmp_path, provider=initial, factory=factory, dim=0)

    service.refresh_provider(embedding_dim_override=3)
    assert factory.providers[0].fingerprint().dim == 3
    factory.providers[0].responses = [[1.0, 2.0]]

    with pytest.raises(DimensionMismatchError) as excinfo:
        await service.embed_chunks([make_draft(0, "alpha")])

    assert excinfo.value.details == {
        "expected": 3,
        "actual": 2,
        "source": "embedding_response",
    }


async def test_replace_provider_clears_probe_cache(tmp_path: Path) -> None:
    initial = FakeEmbeddingProvider(dim=0, response_dim=8)
    service = _service(tmp_path, provider=initial, dim=0)
    assert await service.probe_dim() == 8

    replacement = FakeEmbeddingProvider(dim=4, response_dim=4)
    service.replace_provider(replacement)
    await asyncio.sleep(0)
    assert initial.close_calls == 1

    assert await service.probe_dim() == 4
    assert replacement.document_calls == 1
    assert initial.document_calls == 1
