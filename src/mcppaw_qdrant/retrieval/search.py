"""Search orchestration: C/N/k, Qdrant recall, rerank, degradation.

``SearchService`` is the only retrieval orchestration entry point. It depends on
the injected ``VectorRepository``, ``VectorizationService``, ``RerankProvider``,
and ``ManifestFactory``; it never speaks HTTP or imports ``channels`` /
``chunking`` / ``lifecycle``. The protocols below are structural copies of
 (``channels/ports.py`` remains the implementation contract).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
from collections.abc import Sequence
from typing import Literal, Protocol

from mcppaw_qdrant.config.collection import resolve_collection
from mcppaw_qdrant.config.dataspace import (
    build_fingerprint_from_config,
    resolve_dataspace,
)
from mcppaw_qdrant.config.models import (
    DEFAULT_RERANK_CANDIDATE_LIMIT,
    AppConfig,
    RerankFailurePolicy,
)
from mcppaw_qdrant.domain.enums import CollectionState
from mcppaw_qdrant.domain.models import (
    ChunkHit,
    DataSpaceIdentity,
    ManifestRecord,
    RetrievalParams,
)
from mcppaw_qdrant.retrieval.result import ResolvedSearchParams, SearchResult
from mcppaw_qdrant.retrieval.vectorization import VectorizationService
from mcppaw_qdrant.runtime.clock import Clock
from mcppaw_qdrant.runtime.errors import (
    ChannelError,
    ErrorCode,
    InvalidArgumentError,
    McpawError,
    render_message,
)
from mcppaw_qdrant.storage.ports import ManifestFactory, VectorRepository

_DEGRADE_CODES = frozenset(
    {
        ErrorCode.RERANK_TIMEOUT,
        ErrorCode.RERANK_UNAVAILABLE,
        ErrorCode.CHANNEL_CIRCUIT_OPEN,
    }
)
_RERANK_BAD_RESPONSE = ErrorCode.RERANK_BAD_RESPONSE
_QUERY_LOG_HASH_CHARS = 8


class RerankHit(Protocol):
    """Structural copy of ``channels.ports.RerankHit``."""

    @property
    def index(self) -> int: ...

    @property
    def score(self) -> float: ...

    @property
    def channel(self) -> str | None: ...

    @property
    def model(self) -> str | None: ...

    @property
    def fallback_used(self) -> bool: ...


class RerankProvider(Protocol):
    """Structural copy of ``channels.ports.RerankProvider``."""

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        top_n: int,
    ) -> Sequence[RerankHit]: ...


class SearchService:
    """Resolve C/N/k, recall with the vector, rerank, and assemble results."""

    def __init__(
        self,
        *,
        config: AppConfig,
        repo: VectorRepository,
        vectorization: VectorizationService,
        rerank_provider: RerankProvider | None,
        retrieval_params: RetrievalParams,
        manifest_factory: ManifestFactory,
        clock: Clock,
        logger: logging.Logger,
    ) -> None:
        self._config = config
        self._repo = repo
        self._vectorization = vectorization
        self._rerank_provider = rerank_provider
        self._retrieval = retrieval_params
        self._manifest_factory = manifest_factory
        self._clock = clock
        self._logger = logger
        self._collection = resolve_collection(
            knowledge_base_name=config.knowledge_base.name,
            override=config.qdrant.collection,
        )
        self._identity: DataSpaceIdentity | None = None
        self._expected_manifest: ManifestRecord | None = None
        self._ensure_lock = asyncio.Lock()

    def resolve_params(
        self,
        *,
        top_k: int | None = None,
        candidate_limit: int | None = None,
        rerank_candidate_limit: int | None = None,
    ) -> ResolvedSearchParams:
        """Resolve defaults and validate ``C >= N >= k`` (pure, no I/O)."""

        candidate = candidate_limit or self._retrieval.candidate_limit
        rerank_candidate = (
            rerank_candidate_limit
            or self._config.rerank.candidate_limit
            or DEFAULT_RERANK_CANDIDATE_LIMIT
        )
        top = top_k or self._retrieval.top_k
        if self._config.rerank.enabled is None:
            rerank_enabled = self._rerank_provider is not None
        else:
            rerank_enabled = (
                bool(self._config.rerank.enabled) and self._rerank_provider is not None
            )
        if not rerank_enabled:
            rerank_candidate = top
        self._validate_params(
            candidate_limit=candidate,
            rerank_candidate_limit=rerank_candidate,
            top_k=top,
        )
        return ResolvedSearchParams(
            top_k=top,
            candidate_limit=candidate,
            rerank_candidate_limit=rerank_candidate,
            rerank_enabled=rerank_enabled,
        )

    async def search(
        self,
        query: str,
        top_k: int | None = None,
        candidate_limit: int | None = None,
        rerank_candidate_limit: int | None = None,
    ) -> SearchResult:
        """Run the pipeline; empty hits are a successful result."""

        started = self._clock.monotonic_ms()
        params = self.resolve_params(
            top_k=top_k,
            candidate_limit=candidate_limit,
            rerank_candidate_limit=rerank_candidate_limit,
        )
        stripped = query.strip()
        if not stripped:
            raise InvalidArgumentError(reason="empty_query", field="query")
        if len(stripped) > self._retrieval.max_query_chars:
            raise InvalidArgumentError(reason="query_too_long", field="query")

        await self._ensure_readable_collection()
        query_vector = await self._vectorization.embed_query(stripped)
        hits = await self._repo.search_chunks(
            query_vector,
            limit=params.candidate_limit,
            score_threshold=self._retrieval.score_threshold,
        )
        result = await self._assemble_result(params=params, query=stripped, hits=hits)
        self._logger.debug(
            "检索完成",
            extra={
                "stage": "search",
                "query_len": len(stripped),
                "query_sha256": hashlib.sha256(stripped.encode("utf-8")).hexdigest()[
                    :_QUERY_LOG_HASH_CHARS
                ],
                "result_count": len(result.hits),
                "duration_ms": self._clock.monotonic_ms() - started,
            },
        )
        return result

    async def _assemble_result(
        self,
        *,
        params: ResolvedSearchParams,
        query: str,
        hits: Sequence[ChunkHit],
    ) -> SearchResult:
        if not hits:
            empty_skip_reason: Literal["disabled", "no_candidates"] = (
                "no_candidates" if params.rerank_enabled else "disabled"
            )
            return SearchResult(
                hits=[],
                top_k=params.top_k,
                candidate_limit=params.candidate_limit,
                rerank_candidate_limit=params.rerank_candidate_limit,
                rerank_enabled=params.rerank_enabled,
                rerank_applied=False,
                rerank_model=None,
                rerank_fallback_used=False,
                rerank_degraded=False,
                rerank_skip_reason=empty_skip_reason,
                rerank_failure_code=None,
                degraded_reason=None,
                candidate_count=0,
            )

        if params.rerank_enabled:
            provider = self._rerank_provider
            assert provider is not None  # rerank_enabled implies a provider
            take = hits[: min(params.rerank_candidate_limit, len(hits))]
            try:
                reranked = await provider.rerank(
                    query,
                    [hit.content for hit in take],
                    top_n=len(take),
                )
                merged, rerank_model, fallback_used = self._merge_rerank(
                    take=take,
                    reranked=reranked,
                )
            except McpawError as exc:
                if (
                    self._config.rerank.failure_policy is RerankFailurePolicy.DEGRADE
                    and exc.code in _DEGRADE_CODES
                ):
                    self._logger.warning(
                        "rerank 失败，降级为向量结果",
                        extra={"stage": "search", "code": exc.code.value},
                    )
                    return self._vector_result(
                        params=params,
                        hits=hits,
                        rerank_enabled=True,
                        degraded=True,
                        failure_code=exc.code.value,
                    )
                raise
            pool = sorted(merged, key=_final_sort_key)
            return SearchResult(
                hits=pool[: params.top_k],
                top_k=params.top_k,
                candidate_limit=params.candidate_limit,
                rerank_candidate_limit=params.rerank_candidate_limit,
                rerank_enabled=True,
                rerank_applied=True,
                rerank_model=rerank_model,
                rerank_fallback_used=fallback_used,
                rerank_degraded=False,
                rerank_skip_reason=None,
                rerank_failure_code=None,
                degraded_reason=None,
                candidate_count=len(hits),
            )

        return self._vector_result(
            params=params,
            hits=hits,
            rerank_enabled=False,
            degraded=False,
            failure_code=None,
        )

    def _vector_result(
        self,
        *,
        params: ResolvedSearchParams,
        hits: Sequence[ChunkHit],
        rerank_enabled: bool,
        degraded: bool,
        failure_code: str | None,
    ) -> SearchResult:
        pool = [
            hit.model_copy(update={"score": hit.vector_score, "rerank_score": None})
            for hit in hits
        ]
        pool.sort(key=_final_sort_key)
        skip_reason: Literal["disabled", "degraded"] | None
        if degraded:
            skip_reason = "degraded"
        elif rerank_enabled:
            skip_reason = None
        else:
            skip_reason = "disabled"
        return SearchResult(
            hits=pool[: params.top_k],
            top_k=params.top_k,
            candidate_limit=params.candidate_limit,
            rerank_candidate_limit=params.rerank_candidate_limit,
            rerank_enabled=rerank_enabled,
            rerank_applied=False,
            rerank_model=None,
            rerank_fallback_used=False,
            rerank_degraded=degraded,
            rerank_skip_reason=skip_reason,
            rerank_failure_code=failure_code,
            degraded_reason=failure_code,
            candidate_count=len(hits),
        )

    def _merge_rerank(
        self,
        *,
        take: Sequence[ChunkHit],
        reranked: Sequence[RerankHit],
    ) -> tuple[list[ChunkHit], str, bool]:
        scores = self._rerank_scores(take=take, reranked=reranked)
        merged = [
            hit.model_copy(
                update={"rerank_score": scores[position], "score": scores[position]}
            )
            for position, hit in enumerate(take)
        ]
        first = reranked[0]
        model = first.model or self._config.rerank.model
        return merged, model, bool(first.fallback_used)

    def _rerank_scores(
        self,
        *,
        take: Sequence[ChunkHit],
        reranked: Sequence[RerankHit],
    ) -> dict[int, float]:
        expected = len(take)
        if len(reranked) != expected:
            raise _bad_rerank_response("count_mismatch")
        scores: dict[int, float] = {}
        for hit in reranked:
            index = hit.index
            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or index < 0
                or index >= expected
                or index in scores
            ):
                raise _bad_rerank_response("index_mismatch")
            raw_score = hit.score
            if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
                raise _bad_rerank_response("non_numeric")
            try:
                score = float(raw_score)
            except OverflowError:
                raise _bad_rerank_response("non_numeric") from None
            if not math.isfinite(score):
                raise _bad_rerank_response("non_numeric")
            scores[index] = score
        if len(scores) != expected:
            raise _bad_rerank_response("index_mismatch")
        return scores

    def _validate_params(
        self,
        *,
        candidate_limit: int,
        rerank_candidate_limit: int,
        top_k: int,
    ) -> None:
        if not 1 <= candidate_limit <= 200:
            raise _params_out_of_range("candidate_limit")
        if not 1 <= rerank_candidate_limit <= 100:
            raise _params_out_of_range("rerank_candidate_limit")
        if not 1 <= top_k <= 50:
            raise _params_out_of_range("top_k")
        if candidate_limit < rerank_candidate_limit:
            raise _params_out_of_range("candidate_limit")
        if rerank_candidate_limit < top_k:
            raise _params_out_of_range("top_k")
        if rerank_candidate_limit > self._config.rerank.max_documents:
            raise _params_out_of_range("rerank_candidate_limit")

    async def _ensure_readable_collection(self) -> None:
        """Ensure the collection is readable; read-only mismatches stay queryable."""

        if self._identity is not None:
            await self._ensure_cached_collection()
            return
        async with self._ensure_lock:
            if self._cached_identity() is None:
                await self._resolve_collection()
                return
        await self._ensure_cached_collection()

    def _cached_identity(self) -> DataSpaceIdentity | None:
        # Indirection keeps mypy from narrowing the attribute to None; another
        # coroutine may resolve it while this one waits on the lock.
        return self._identity

    async def _resolve_collection(self) -> None:
        """Resolve identity/dim once; cache after a successful ensure."""

        fingerprint = build_fingerprint_from_config(
            self._config, dim=self._config.embedding.dim
        )
        if fingerprint.dim == 0:
            dim = await self._repo.collection_dim()
            if dim is not None:
                self._vectorization.refresh_provider(embedding_dim_override=dim)
                fingerprint = build_fingerprint_from_config(self._config, dim=dim)
                identity = resolve_dataspace(
                    config=self._config,
                    collection=self._collection,
                    fingerprint=fingerprint,
                )
                expected = self._manifest_factory(
                    identity=identity,
                    embedding_fingerprint=fingerprint,
                )
                await self._repo.ensure_collection(
                    identity,
                    auto_create=self._config.qdrant.auto_create,
                    expected_manifest=expected,
                )
                self._cache_identity(identity, expected)
                return
            identity = resolve_dataspace(
                config=self._config,
                collection=self._collection,
                fingerprint=fingerprint,
            )
            state = await self._repo.ensure_collection(
                identity,
                auto_create=self._config.qdrant.auto_create,
                expected_manifest=None,
            )
            if state is not CollectionState.PENDING_CREATE:
                return
            probed_dim = await self._vectorization.probe_dim()
            self._vectorization.refresh_provider(embedding_dim_override=probed_dim)
            fingerprint = build_fingerprint_from_config(
                self._config, dim=probed_dim
            )
            identity = resolve_dataspace(
                config=self._config,
                collection=self._collection,
                fingerprint=fingerprint,
            )
            expected = self._manifest_factory(
                identity=identity,
                embedding_fingerprint=fingerprint,
            )
            await self._repo.ensure_collection(
                identity,
                auto_create=True,
                expected_manifest=expected,
            )
            self._cache_identity(identity, expected)
            return

        identity = resolve_dataspace(
            config=self._config,
            collection=self._collection,
            fingerprint=fingerprint,
        )
        expected = self._manifest_factory(
            identity=identity,
            embedding_fingerprint=fingerprint,
        )
        await self._repo.ensure_collection(
            identity,
            auto_create=self._config.qdrant.auto_create,
            expected_manifest=expected,
        )
        self._cache_identity(identity, expected)

    def _cache_identity(
        self,
        identity: DataSpaceIdentity,
        expected: ManifestRecord,
    ) -> None:
        self._identity = identity
        self._expected_manifest = expected

    async def _ensure_cached_collection(self) -> None:
        identity = self._identity
        assert identity is not None  # only called after a successful resolve
        await self._repo.ensure_collection(
            identity,
            auto_create=self._config.qdrant.auto_create,
            expected_manifest=self._expected_manifest,
        )


def _final_sort_key(hit: ChunkHit) -> tuple[float, str, int]:
    return (-hit.score, hit.document_id, hit.chunk_index)


def _params_out_of_range(field: str) -> InvalidArgumentError:
    return InvalidArgumentError(reason="search_params_out_of_range", field=field)


def _bad_rerank_response(reason: str) -> ChannelError:
    return ChannelError(
        _RERANK_BAD_RESPONSE,
        render_message(_RERANK_BAD_RESPONSE, reason=reason),
        retryable=False,
        details={"reason": reason},
    )


__all__ = ["RerankHit", "RerankProvider", "SearchService"]
