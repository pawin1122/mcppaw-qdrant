"""Search orchestration tests."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import cast

import pytest

from mcppaw_qdrant.config.collection import resolve_collection
from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.domain.models import ChunkHit
from mcppaw_qdrant.retrieval.search import SearchService
from mcppaw_qdrant.retrieval.vectorization import VectorizationService
from mcppaw_qdrant.runtime.clock import SystemClock
from mcppaw_qdrant.runtime.errors import (
    ChannelError,
    ErrorCode,
    InvalidArgumentError,
    McpawError,
    ModelMismatchError,
    render_message,
)
from tests.unit.retrieval.support import (
    RERANK_MODEL,
    FakeEmbeddingProvider,
    FakeEmbeddingProviderFactory,
    FakeRerankHit,
    FakeRerankProvider,
    RecordingManifestFactory,
    RecordingRepository,
    make_chunk_hit,
    make_config,
    make_retrieval_params,
)

_LOGGER = logging.getLogger("tests.retrieval.search")


def _service(
    config: AppConfig,
    repo: RecordingRepository,
    *,
    rerank_provider: FakeRerankProvider | None = None,
    manifest_factory: RecordingManifestFactory | None = None,
) -> tuple[SearchService, FakeEmbeddingProvider, FakeEmbeddingProviderFactory]:
    dim = config.embedding.dim
    response_dim = max(dim, 1)
    provider = FakeEmbeddingProvider(dim=dim, response_dim=response_dim)
    factory = FakeEmbeddingProviderFactory(response_dim=response_dim)
    vectorization = VectorizationService(
        provider=provider,
        provider_factory=factory,
        embedding=config.embedding,
        clock=SystemClock(),
        logger=_LOGGER,
    )
    service = SearchService(
        config=config,
        repo=repo,
        vectorization=vectorization,
        rerank_provider=rerank_provider,
        retrieval_params=make_retrieval_params(config),
        manifest_factory=manifest_factory or RecordingManifestFactory(config),
        clock=SystemClock(),
        logger=_LOGGER,
    )
    return service, provider, factory


def _hits() -> list[ChunkHit]:
    return [
        make_chunk_hit(document_index=0, content="a", vector_score=0.9),
        make_chunk_hit(document_index=1, content="b", vector_score=0.8),
        make_chunk_hit(document_index=2, content="c", vector_score=0.7),
        make_chunk_hit(document_index=3, content="d", vector_score=0.6),
    ]


def _channel_error(code: ErrorCode) -> ChannelError:
    if code is ErrorCode.RERANK_TIMEOUT:
        return ChannelError(
            code,
            render_message(code, timeout_ms=8000),
            details={"timeout_ms": 8000},
        )
    if code is ErrorCode.CHANNEL_CIRCUIT_OPEN:
        return ChannelError(
            code,
            render_message(code, role="rerank", retry_after_ms=1000),
            details={"role": "rerank", "retry_after_ms": 1000},
        )
    return ChannelError(code, render_message(code))


def test_resolve_params_c_n_k(tmp_path: Path) -> None:
    config = make_config(tmp_path / "defaults", dim=8)
    repo = RecordingRepository()
    service, _, _ = _service(config, repo)

    disabled = service.resolve_params()
    assert disabled.candidate_limit == 30
    assert disabled.top_k == 8
    assert disabled.rerank_candidate_limit == 8
    assert disabled.rerank_enabled is False

    enabled_service, _, _ = _service(
        config,
        repo,
        rerank_provider=FakeRerankProvider(),
    )
    enabled = enabled_service.resolve_params()
    assert enabled.candidate_limit == 30
    assert enabled.rerank_candidate_limit == 20
    assert enabled.top_k == 8
    assert enabled.rerank_enabled is True

    overridden = enabled_service.resolve_params(
        top_k=5,
        candidate_limit=40,
        rerank_candidate_limit=10,
    )
    assert (overridden.candidate_limit, overridden.rerank_candidate_limit) == (40, 10)
    assert overridden.top_k == 5

    config_off = make_config(tmp_path / "off", dim=8, rerank_enabled=False)
    off_service, _, _ = _service(
        config_off,
        repo,
        rerank_provider=FakeRerankProvider(),
    )
    resolved_off = off_service.resolve_params(rerank_candidate_limit=15)
    assert resolved_off.rerank_enabled is False
    assert resolved_off.rerank_candidate_limit == resolved_off.top_k == 8


def test_resolve_params_out_of_range_fields(tmp_path: Path) -> None:
    config = make_config(
        tmp_path / "base",
        dim=8,
        rerank_channel=True,
        rerank_enabled=True,
    )
    service, _, _ = _service(
        config,
        RecordingRepository(),
        rerank_provider=FakeRerankProvider(),
    )

    cases: list[tuple[dict[str, int], str]] = [
        ({"top_k": 51}, "top_k"),
        ({"candidate_limit": 201}, "candidate_limit"),
        ({"rerank_candidate_limit": 101}, "rerank_candidate_limit"),
        ({"candidate_limit": 5, "top_k": 8}, "candidate_limit"),
        ({"top_k": 30}, "top_k"),
    ]
    for overrides, field in cases:
        with pytest.raises(InvalidArgumentError) as excinfo:
            service.resolve_params(**overrides)
        assert excinfo.value.details["reason"] == "search_params_out_of_range"
        assert excinfo.value.details["field"] == field

    config_docs = make_config(
        tmp_path / "docs-limit",
        dim=8,
        rerank_channel=True,
        rerank_enabled=True,
        rerank_candidate_limit=10,
        rerank_max_documents=10,
    )
    docs_service, _, _ = _service(
        config_docs,
        RecordingRepository(),
        rerank_provider=FakeRerankProvider(),
    )
    with pytest.raises(InvalidArgumentError) as excinfo:
        docs_service.resolve_params(rerank_candidate_limit=20)
    assert excinfo.value.details["field"] == "rerank_candidate_limit"


async def test_search_query_validation(tmp_path: Path) -> None:
    config = make_config(tmp_path / "query", dim=8, max_query_chars=5)
    repo = RecordingRepository(hits=[])
    service, provider, _ = _service(config, repo)

    for query, reason in (("   ", "empty_query"), ("abcdef", "query_too_long")):
        with pytest.raises(InvalidArgumentError) as excinfo:
            await service.search(query)
        assert excinfo.value.details["reason"] == reason
        assert excinfo.value.details["field"] == "query"

    assert provider.query_calls == 0
    assert repo.search_calls == []
    assert repo.ensure_calls == []


async def test_search_empty_results_skip_rerank(tmp_path: Path) -> None:
    config = make_config(
        tmp_path / "empty",
        dim=8,
        rerank_channel=True,
        rerank_enabled=True,
    )
    rerank = FakeRerankProvider()
    service, provider, _ = _service(
        config,
        RecordingRepository(hits=[]),
        rerank_provider=rerank,
    )

    result = await service.search("hello")

    assert result.hits == []
    assert result.candidate_count == 0
    assert result.rerank_enabled is True
    assert result.rerank_applied is False
    assert result.rerank_skip_reason == "no_candidates"
    assert result.rerank_model is None
    assert result.rerank_degraded is False
    assert rerank.calls == []
    assert provider.query_calls == 1

    disabled_config = make_config(tmp_path / "empty-disabled", dim=8)
    disabled_service, _, _ = _service(
        disabled_config,
        RecordingRepository(hits=[]),
    )
    disabled = await disabled_service.search("hello")
    assert disabled.rerank_enabled is False
    assert disabled.rerank_skip_reason == "disabled"


async def test_search_rerank_applied_sort_and_scores(tmp_path: Path) -> None:
    config = make_config(
        tmp_path / "applied",
        dim=8,
        candidate_limit=4,
        top_k=2,
        rerank_candidate_limit=3,
        rerank_channel=True,
        rerank_enabled=True,
    )
    repo = RecordingRepository(hits=_hits())
    rerank = FakeRerankProvider(scores=[0.1, 0.9, 0.5])
    service, provider, _ = _service(config, repo, rerank_provider=rerank)

    result = await service.search("hello")

    assert len(rerank.calls) == 1
    assert rerank.calls[0].query == "hello"
    assert rerank.calls[0].documents == ["a", "b", "c"]
    assert rerank.calls[0].top_n == 3
    assert repo.search_calls[0].limit == 4
    assert repo.search_calls[0].vector == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    assert provider.query_calls == 1

    assert result.candidate_count == 4
    assert result.rerank_enabled is True
    assert result.rerank_applied is True
    assert result.rerank_model == RERANK_MODEL
    assert result.rerank_fallback_used is False
    assert result.rerank_degraded is False
    assert result.rerank_skip_reason is None
    assert result.rerank_failure_code is None
    assert result.degraded_reason is None
    assert [hit.document_id for hit in result.hits] == [
        "00000000-0000-4000-8000-000000000001",
        "00000000-0000-4000-8000-000000000002",
    ]
    assert [hit.score for hit in result.hits] == [0.9, 0.5]
    assert [hit.vector_score for hit in result.hits] == [0.8, 0.7]
    assert [hit.rerank_score for hit in result.hits] == [0.9, 0.5]


@pytest.mark.parametrize(
    "code",
    [
        ErrorCode.RERANK_TIMEOUT,
        ErrorCode.RERANK_UNAVAILABLE,
        ErrorCode.CHANNEL_CIRCUIT_OPEN,
    ],
)
async def test_search_rerank_degraded_codes(
    tmp_path: Path,
    code: ErrorCode,
) -> None:
    config = make_config(
        tmp_path / f"degrade-{code.value}",
        dim=8,
        candidate_limit=4,
        top_k=2,
        rerank_candidate_limit=3,
        rerank_channel=True,
        rerank_enabled=True,
    )
    rerank = FakeRerankProvider(failure=_channel_error(code))
    service, _, _ = _service(
        config,
        RecordingRepository(hits=_hits()),
        rerank_provider=rerank,
    )

    result = await service.search("hello")

    assert result.rerank_enabled is True
    assert result.rerank_applied is False
    assert result.rerank_degraded is True
    assert result.rerank_failure_code == code.value
    assert result.degraded_reason == code.value
    assert result.rerank_skip_reason == "degraded"
    assert result.rerank_model is None
    assert result.rerank_fallback_used is False
    assert result.candidate_count == 4
    assert [hit.vector_score for hit in result.hits] == [0.9, 0.8]
    assert all(hit.score == hit.vector_score for hit in result.hits)
    assert all(hit.rerank_score is None for hit in result.hits)
    assert len(rerank.calls) == 1


async def test_search_rerank_failure_policy_error(tmp_path: Path) -> None:
    config = make_config(
        tmp_path / "fail",
        dim=8,
        rerank_channel=True,
        rerank_enabled=True,
        rerank_failure_policy="error",
    )
    failure = _channel_error(ErrorCode.RERANK_TIMEOUT)
    service, _, _ = _service(
        config,
        RecordingRepository(hits=_hits()),
        rerank_provider=FakeRerankProvider(failure=failure),
    )

    with pytest.raises(ChannelError) as excinfo:
        await service.search("hello")
    assert excinfo.value.code is ErrorCode.RERANK_TIMEOUT


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (
            ChannelError(
                ErrorCode.RERANK_BAD_RESPONSE,
                render_message(ErrorCode.RERANK_BAD_RESPONSE, reason="bad_json"),
                retryable=False,
                details={"reason": "bad_json"},
            ),
            ErrorCode.RERANK_BAD_RESPONSE,
        ),
        (
            ModelMismatchError(
                role="rerank",
                expected=RERANK_MODEL,
                actual="other-model",
            ),
            ErrorCode.MODEL_MISMATCH,
        ),
    ],
)
async def test_search_rerank_bad_response_not_degraded(
    tmp_path: Path,
    failure: Exception,
    expected: ErrorCode,
) -> None:
    config = make_config(
        tmp_path / f"nodegrade-{expected.value}",
        dim=8,
        rerank_channel=True,
        rerank_enabled=True,
    )
    service, _, _ = _service(
        config,
        RecordingRepository(hits=_hits()[:2]),
        rerank_provider=FakeRerankProvider(failure=failure),
    )

    with pytest.raises(McpawError) as excinfo:
        await service.search("hello")
    assert excinfo.value.code is expected


async def test_search_rerank_malformed_response(tmp_path: Path) -> None:
    config = make_config(
        tmp_path / "malformed",
        dim=8,
        rerank_channel=True,
        rerank_enabled=True,
    )
    malformed = FakeRerankProvider(
        hits=[FakeRerankHit(index=0, score=0.5, model=RERANK_MODEL)]
    )
    service, _, _ = _service(
        config,
        RecordingRepository(hits=_hits()[:2]),
        rerank_provider=malformed,
    )

    with pytest.raises(ChannelError) as excinfo:
        await service.search("hello")
    assert excinfo.value.code is ErrorCode.RERANK_BAD_RESPONSE
    assert excinfo.value.details["reason"] == "count_mismatch"

    non_finite = FakeRerankProvider(
        hits=[
            FakeRerankHit(index=0, score=float("nan"), model=RERANK_MODEL),
            FakeRerankHit(index=1, score=0.5, model=RERANK_MODEL),
        ]
    )
    service2, _, _ = _service(
        config,
        RecordingRepository(hits=_hits()[:2]),
        rerank_provider=non_finite,
    )
    with pytest.raises(ChannelError) as excinfo:
        await service2.search("hello")
    assert excinfo.value.details["reason"] == "non_numeric"


@pytest.mark.parametrize(
    "component",
    [None, True, "1.0", float("nan"), float("inf")],
)
async def test_search_rerank_bad_score_types(
    tmp_path: Path,
    component: object,
) -> None:
    bad = cast(float, component)
    config = make_config(
        tmp_path / "bad-score",
        dim=8,
        rerank_channel=True,
        rerank_enabled=True,
    )
    rerank = FakeRerankProvider(
        hits=[FakeRerankHit(index=0, score=bad, model=RERANK_MODEL)]
    )
    service, _, _ = _service(
        config,
        RecordingRepository(hits=_hits()[:1]),
        rerank_provider=rerank,
    )

    with pytest.raises(ChannelError) as excinfo:
        await service.search("hello")

    assert excinfo.value.code is ErrorCode.RERANK_BAD_RESPONSE
    assert excinfo.value.details["reason"] == "non_numeric"


async def test_search_rerank_fallback_used(tmp_path: Path) -> None:
    config = make_config(
        tmp_path / "fallback",
        dim=8,
        rerank_channel=True,
        rerank_enabled=True,
    )
    rerank = FakeRerankProvider(
        scores=[0.7, 0.6],
        model="backup-rerank-model",
        fallback_used=True,
    )
    service, _, _ = _service(
        config,
        RecordingRepository(hits=_hits()[:2]),
        rerank_provider=rerank,
    )

    result = await service.search("hello")

    assert result.rerank_applied is True
    assert result.rerank_model == "backup-rerank-model"
    assert result.rerank_fallback_used is True
    assert result.rerank_degraded is False
    assert result.rerank_failure_code is None


async def test_search_disabled_sorts_by_vector_score(tmp_path: Path) -> None:
    config = make_config(
        tmp_path / "disabled",
        dim=8,
        candidate_limit=5,
        top_k=2,
        rerank_candidate_limit=2,
        rerank_enabled=False,
    )
    repo = RecordingRepository(hits=_hits()[:3])
    service, _, _ = _service(config, repo)

    result = await service.search("hello")

    assert repo.search_calls[0].limit == 5
    assert result.rerank_enabled is False
    assert result.rerank_applied is False
    assert result.rerank_model is None
    assert result.rerank_skip_reason == "disabled"
    assert result.candidate_count == 3
    assert [hit.vector_score for hit in result.hits] == [0.9, 0.8]
    assert [hit.score for hit in result.hits] == [0.9, 0.8]
    assert all(hit.rerank_score is None for hit in result.hits)


async def test_search_passes_score_threshold(tmp_path: Path) -> None:
    config = make_config(
        tmp_path / "threshold",
        dim=8,
        score_threshold=0.3,
        rerank_enabled=False,
    )
    repo = RecordingRepository(hits=[])
    service, _, _ = _service(config, repo)

    await service.search("hello")

    assert repo.search_calls[0].score_threshold == 0.3


async def test_search_sort_tie_break(tmp_path: Path) -> None:
    config = make_config(
        tmp_path / "tie",
        dim=8,
        top_k=3,
        rerank_enabled=False,
    )
    hits = [
        make_chunk_hit(document_index=2, content="z", vector_score=0.5),
        make_chunk_hit(
            document_index=0, content="a1", vector_score=0.5, chunk_index=1
        ),
        make_chunk_hit(
            document_index=0, content="a0", vector_score=0.5, chunk_index=0
        ),
    ]
    service, _, _ = _service(config, RecordingRepository(hits=hits))

    result = await service.search("hello")

    assert [
        (hit.document_id, hit.chunk_index) for hit in result.hits
    ] == [
        ("00000000-0000-4000-8000-000000000000", 0),
        ("00000000-0000-4000-8000-000000000000", 1),
        ("00000000-0000-4000-8000-000000000002", 0),
    ]


async def test_manifest_factory_injected(tmp_path: Path) -> None:
    config = make_config(tmp_path / "manifest", dim=8)
    repo = RecordingRepository(hits=[], collection_dim=8)
    factory = RecordingManifestFactory(config)
    service, _, _ = _service(config, repo, manifest_factory=factory)

    await service.search("hello")

    assert len(factory.calls) == 1
    identity, fingerprint = factory.calls[0]
    assert identity.dim == 8
    assert fingerprint.dim == 8
    assert identity.collection == resolve_collection(
        knowledge_base_name=config.knowledge_base.name,
        override=config.qdrant.collection,
    )
    assert len(repo.ensure_calls) == 1
    expected = repo.ensure_calls[0].expected_manifest
    assert expected is not None
    assert expected.dim == 8
    assert expected.embedding_fingerprint.dim == 8


def test_rerank_enabled_null_auto(tmp_path: Path) -> None:
    config = make_config(tmp_path / "auto", dim=8)
    auto_with_provider, _, _ = _service(
        config,
        RecordingRepository(),
        rerank_provider=FakeRerankProvider(),
    )
    assert auto_with_provider.resolve_params().rerank_enabled is True

    auto_without_provider, _, _ = _service(config, RecordingRepository())
    assert auto_without_provider.resolve_params().rerank_enabled is False

    config_true = make_config(
        tmp_path / "explicit-true",
        dim=8,
        rerank_channel=True,
        rerank_enabled=True,
    )
    explicit_true, _, _ = _service(
        config_true,
        RecordingRepository(),
        rerank_provider=FakeRerankProvider(),
    )
    assert explicit_true.resolve_params().rerank_enabled is True

    config_false = make_config(
        tmp_path / "explicit-false",
        dim=8,
        rerank_channel=True,
        rerank_enabled=False,
    )
    explicit_false, _, _ = _service(
        config_false,
        RecordingRepository(),
        rerank_provider=FakeRerankProvider(),
    )
    assert explicit_false.resolve_params().rerank_enabled is False
