"""Tests for chunk/retrieval defaults and tool budgets."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from mcppaw_qdrant.config import defaults as defaults_module
from mcppaw_qdrant.config import models as models_module
from mcppaw_qdrant.config.defaults import (
    effective_upload_timeout_ms,
    resolve_chunk_params,
    resolve_retrieval_params,
    select_tool_budget,
)
from mcppaw_qdrant.config.models import (
    AppConfig,
    ChunkConfig,
    RequestConfig,
    RerankConfig,
    RetrievalConfig,
)
from mcppaw_qdrant.domain.enums import ChunkStrategy, DistanceMetric
from mcppaw_qdrant.runtime.errors import ConfigError, ErrorCode

DEFAULT_SEPARATORS = ("\n\n", "\n", "。", "！", "？", "；", ". ", "! ", "? ", "; ")


def _app_config(request: RequestConfig) -> AppConfig:
    """Build a real AppConfig shell carrying only the request section."""
    return AppConfig.model_construct(request=request)


def test_resolved_chunk_defaults() -> None:
    params = resolve_chunk_params(ChunkConfig())
    assert params.strategy is ChunkStrategy.AUTO
    assert params.size == 800
    assert params.overlap == 120
    assert params.min_size == 100
    assert params.max_size == 2000
    assert params.separators == DEFAULT_SEPARATORS

    explicit = resolve_chunk_params(
        ChunkConfig(
            strategy=ChunkStrategy.FIXED,
            size=500,
            overlap=50,
            min=40,
            max=1000,
            separators=("\n", " "),
        )
    )
    assert explicit.strategy is ChunkStrategy.FIXED
    assert explicit.size == 500
    assert explicit.overlap == 50
    assert explicit.min_size == 40
    assert explicit.max_size == 1000
    assert explicit.separators == ("\n", " ")

    invalid: tuple[Callable[[], ChunkConfig], ...] = (
        lambda: ChunkConfig(overlap=800),
        lambda: ChunkConfig(size=500, min=900),
        lambda: ChunkConfig(size=500, max=400),
        lambda: ChunkConfig(size=99),
        lambda: ChunkConfig(overlap=401),
        lambda: ChunkConfig(separators=()),
        lambda: ChunkConfig(separators=tuple("x" for _ in range(17))),
        lambda: ChunkConfig(separators=("a" * 65,)),
        lambda: ChunkConfig(separators=("",)),
    )
    for make_config in invalid:
        with pytest.raises(ValueError):
            resolve_chunk_params(make_config())


def test_resolved_retrieval_defaults() -> None:
    params = resolve_retrieval_params(
        RetrievalConfig(), RerankConfig(), distance=DistanceMetric.COSINE
    )
    assert params.candidate_limit == 30
    assert params.top_k == 8
    assert params.score_threshold is None
    assert params.max_query_chars == 4000
    assert params.find_limit == 20
    assert params.list_limit == 20
    assert params.scan_limit == 10000
    assert params.list_tie_buffer == 256

    explicit = resolve_retrieval_params(
        RetrievalConfig(
            candidate_limit=50,
            top_k=10,
            score_threshold=0.3,
            max_query_chars=1000,
            find_limit=5,
            list_limit=30,
            scan_limit=500,
            list_tie_buffer=32,
        ),
        RerankConfig(candidate_limit=20, max_documents=100),
        distance=DistanceMetric.COSINE,
    )
    assert explicit.candidate_limit == 50
    assert explicit.top_k == 10
    assert explicit.score_threshold == 0.3
    assert explicit.max_query_chars == 1000
    assert explicit.find_limit == 5
    assert explicit.list_limit == 30
    assert explicit.scan_limit == 500
    assert explicit.list_tie_buffer == 32

    invalid: tuple[Callable[[], tuple[RetrievalConfig, RerankConfig]], ...] = (
        lambda: (RetrievalConfig(candidate_limit=10), RerankConfig(candidate_limit=20)),
        lambda: (RetrievalConfig(candidate_limit=30, top_k=10), RerankConfig(candidate_limit=5)),
        lambda: (RetrievalConfig(), RerankConfig(candidate_limit=20, max_documents=10)),
        lambda: (RetrievalConfig(candidate_limit=201), RerankConfig(candidate_limit=20)),
        lambda: (RetrievalConfig(top_k=51), RerankConfig(candidate_limit=20)),
        lambda: (RetrievalConfig(scan_limit=99), RerankConfig()),
        lambda: (RetrievalConfig(list_tie_buffer=15), RerankConfig()),
    )
    for make_case in invalid:
        with pytest.raises(ValueError):
            cfg, rerank = make_case()
            resolve_retrieval_params(cfg, rerank, distance=DistanceMetric.COSINE)


def test_score_threshold_requires_cosine() -> None:
    with pytest.raises(ConfigError) as excinfo:
        resolve_retrieval_params(
            RetrievalConfig(score_threshold=0.5),
            RerankConfig(),
            distance=DistanceMetric.DOT,
        )
    assert excinfo.value.code is ErrorCode.CONFIG_INVALID
    assert excinfo.value.details["field"] == "retrieval.score_threshold"
    assert "retrieval.score_threshold" in excinfo.value.message

    cosine = resolve_retrieval_params(
        RetrievalConfig(score_threshold=0.5), RerankConfig(), distance=DistanceMetric.COSINE
    )
    assert cosine.score_threshold == 0.5
    no_threshold = resolve_retrieval_params(
        RetrievalConfig(), RerankConfig(), distance=DistanceMetric.DOT
    )
    assert no_threshold.score_threshold is None


def test_effective_upload_budget_defaults_to_min_600000_total() -> None:
    assert (
        defaults_module.effective_upload_timeout_ms
        is models_module.effective_upload_timeout_ms
    )
    assert effective_upload_timeout_ms(RequestConfig()) == 600000
    assert effective_upload_timeout_ms(RequestConfig(total_timeout_ms=300000)) == 300000
    assert effective_upload_timeout_ms(RequestConfig(upload_timeout_ms=120000)) == 120000

    default = _app_config(RequestConfig())
    assert select_tool_budget(default, "upload_document") == (600000, "tool")
    assert select_tool_budget(default, "add_text") == (600000, "tool")
    # Upload must never fall back to request.timeout_ms (60000 by default).
    assert select_tool_budget(default, "upload_document")[0] != 60000
    assert select_tool_budget(default, "search") == (60000, "tool")

    # An explicit upload budget above total is capped to total ("total" source).
    tight = _app_config(
        RequestConfig.model_construct(
            timeout_ms=60000, upload_timeout_ms=800000, total_timeout_ms=500000
        )
    )
    assert select_tool_budget(tight, "upload_document") == (500000, "total")
    equal = _app_config(RequestConfig(total_timeout_ms=600000))
    assert select_tool_budget(equal, "upload_document") == (600000, "tool")
    explicit_low = _app_config(RequestConfig(upload_timeout_ms=120000))
    assert select_tool_budget(explicit_low, "upload_document") == (120000, "tool")
