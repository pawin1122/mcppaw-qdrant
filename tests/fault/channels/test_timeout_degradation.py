"""Rerank/embedding timeout behavior across retrieval, lifecycle, and tools.

Covers the degrade/error split for rerank and the upload failure-cleanup/retry
path for embedding, all with deterministic fakes (no real channels).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import cast

from mcppaw_qdrant.config.defaults import resolve_retrieval_params
from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.domain.dto import CollectionContext
from mcppaw_qdrant.domain.enums import DocumentStatus
from mcppaw_qdrant.domain.models import ChunkHit
from mcppaw_qdrant.lifecycle.service import DocumentLifecycleService
from mcppaw_qdrant.lifecycle.upload import VectorizationPort
from mcppaw_qdrant.retrieval.search import SearchService
from mcppaw_qdrant.retrieval.vectorization import VectorizationService
from mcppaw_qdrant.runtime.clock import Clock, SystemClock
from mcppaw_qdrant.runtime.errors import (
    ChannelError,
    ErrorCode,
    render_message,
)
from mcppaw_qdrant.runtime.redact import Redactor
from mcppaw_qdrant.tools.handlers import ToolHandlers
from tests.unit.lifecycle.conftest import (
    FakeIds,
    LifecycleRepository,
    make_manifest,
    make_manifest_factory,
    make_params,
)
from tests.unit.retrieval.support import (
    FakeEmbeddingProvider,
    FakeEmbeddingProviderFactory,
    FakeRerankProvider,
    RecordingRepository,
    build_search_service,
    make_chunk_hit,
    make_config,
)
from tests.unit.tools.test_handlers_validation import (
    FakeLifecycle,
    _ctx,
    _error,
)

_LOGGER = logging.getLogger("tests.fault.channels")
_UUID = "00000000-0000-4000-8000-000000000001"


def _timeout_error(code: ErrorCode) -> ChannelError:
    if code is ErrorCode.RERANK_TIMEOUT:
        return ChannelError(
            code,
            render_message(code, timeout_ms=8000),
            retryable=True,
            details={"timeout_ms": 8000},
        )
    return ChannelError(
        code,
        render_message(code, timeout_ms=1000, batch_index=0),
        retryable=True,
        details={"timeout_ms": 1000, "batch_index": 0},
    )


def _hits() -> list[ChunkHit]:
    return [
        make_chunk_hit(document_index=0, content="会议结论", vector_score=0.9),
        make_chunk_hit(document_index=1, content="行动项", vector_score=0.8),
        make_chunk_hit(document_index=2, content="风险", vector_score=0.7),
    ]


def _handlers_for_search(config: AppConfig, service: SearchService) -> ToolHandlers:
    return ToolHandlers(
        config=config,
        context=CollectionContext(knowledge_base="kb", collection="c"),
        lifecycle=cast(DocumentLifecycleService, FakeLifecycle()),
        search=service,
        clock=SystemClock(),
        logger=_LOGGER,
        redactor=Redactor(),
    )


async def test_rerank_timeout_degrades_to_vector_results(tmp_path: Path) -> None:
    config = make_config(
        tmp_path / "degrade",
        dim=8,
        rerank_enabled=True,
        rerank_channel=True,
        rerank_failure_policy="degrade",
        top_k=3,
    )
    repo = RecordingRepository(hits=_hits())
    rerank = FakeRerankProvider(
        failure=_timeout_error(ErrorCode.RERANK_TIMEOUT),
    )
    service, _, _ = build_search_service(config, repo, rerank_provider=rerank)

    result = await service.search("会议结论")

    assert result.rerank_enabled is True
    assert result.rerank_applied is False
    assert result.rerank_degraded is True
    assert result.rerank_failure_code == ErrorCode.RERANK_TIMEOUT.value
    assert result.rerank_skip_reason == "degraded"
    assert rerank.calls
    assert len(result.hits) == 3
    assert all(hit.rerank_score is None for hit in result.hits)
    assert [hit.score for hit in result.hits] == [
        hit.vector_score for hit in result.hits
    ]


async def test_rerank_timeout_with_error_policy_returns_envelope(
    tmp_path: Path,
) -> None:
    config = make_config(
        tmp_path / "error",
        dim=8,
        rerank_enabled=True,
        rerank_channel=True,
        rerank_failure_policy="error",
        top_k=3,
    )
    repo = RecordingRepository(hits=_hits())
    rerank = FakeRerankProvider(
        failure=_timeout_error(ErrorCode.RERANK_TIMEOUT),
    )
    service, _, _ = build_search_service(config, repo, rerank_provider=rerank)
    handlers = _handlers_for_search(config, service)

    outcome = await handlers.invoke_tool(
        "search",
        {"query": "会议结论"},
        _ctx("search"),
    )

    assert outcome.is_error is True
    error = _error(outcome)
    assert error["code"] == ErrorCode.RERANK_TIMEOUT.value
    assert error["retryable"] is True


class _Pipeline:
    def __init__(
        self,
        *,
        config: AppConfig,
        repo: LifecycleRepository,
        provider: FakeEmbeddingProvider,
        clock: Clock,
    ) -> None:
        factory = FakeEmbeddingProviderFactory(response_dim=config.embedding.dim)
        vectorization = VectorizationService(
            provider=provider,
            provider_factory=factory,
            embedding=config.embedding,
            clock=clock,
            logger=_LOGGER,
        )
        params = make_params()
        context = CollectionContext(knowledge_base="kb", collection="c")
        manifest_factory = make_manifest_factory(config, params)
        self.lifecycle = DocumentLifecycleService(
            config=config,
            context=context,
            repo=repo,
            vectorization=cast(VectorizationPort, vectorization),
            chunk_params=params,
            manifest_factory=manifest_factory,
            clock=clock,
            ids=FakeIds(),
            logger=_LOGGER,
        )
        self.search = SearchService(
            config=config,
            repo=repo,
            vectorization=vectorization,
            rerank_provider=None,
            retrieval_params=resolve_retrieval_params(
                config.retrieval,
                config.rerank,
                distance=config.qdrant.distance,
            ),
            manifest_factory=manifest_factory,
            clock=clock,
            logger=_LOGGER,
        )
        self.handlers = ToolHandlers(
            config=config,
            context=context,
            lifecycle=self.lifecycle,
            search=self.search,
            clock=clock,
            logger=_LOGGER,
            redactor=Redactor(),
        )


async def test_embedding_timeout_fails_upload_cleans_and_retry_succeeds(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path / "embedding", dim=4)
    params = make_params()
    repo = LifecycleRepository(
        exists=True,
        manifest=make_manifest(config, params, dim=4),
    )
    provider = FakeEmbeddingProvider(
        dim=4,
        response_dim=4,
        document_failure=_timeout_error(ErrorCode.EMBEDDING_TIMEOUT),
    )
    pipeline = _Pipeline(
        config=config,
        repo=repo,
        provider=provider,
        clock=SystemClock(),
    )

    failed = await pipeline.handlers.invoke_tool(
        "upload_document",
        {"filename": "超时.md", "content": "嵌入超时正文"},
        _ctx("upload_document"),
    )
    assert failed.is_error is True
    assert _error(failed)["code"] == ErrorCode.EMBEDDING_TIMEOUT.value
    documents = list(repo.documents.values())
    assert len(documents) == 1
    document = documents[0]
    assert document.status is DocumentStatus.FAILED
    assert document.visible is False
    assert document.error is not None
    assert document.error.code == ErrorCode.EMBEDDING_TIMEOUT.value
    assert await repo.count_chunks(document.document_id, True) == 0

    provider.document_failure = None
    retried = await pipeline.handlers.invoke_tool(
        "upload_document",
        {"filename": "超时.md", "content": "嵌入超时正文"},
        _ctx("upload_document"),
    )
    assert retried.is_error is False
    data = retried.envelope["data"]
    assert isinstance(data, dict)
    assert data["status"] == "ready"
    assert data.get("duplicate") is not True
    assert await repo.count_chunks(str(data["document_id"]), True) >= 1

    searched = await pipeline.handlers.invoke_tool(
        "search",
        {"query": "嵌入超时正文"},
        _ctx("search"),
    )
    assert searched.is_error is False
    search_data = searched.envelope["data"]
    assert isinstance(search_data, dict)
    count = search_data.get("count")
    assert isinstance(count, int)
    assert count >= 1
