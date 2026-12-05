"""Document/query vectorization and PENDING dimension refresh.

The service owns validation, L2 normalization, and the ``probe_dim`` /
``refresh_provider`` lifecycle. It never talks HTTP: embedding providers are
injected ports. ``channels`` is deliberately not imported (architecture rule);
the protocols below are structural copies of  so the injected channel
adapters and test doubles satisfy them without a layer violation.

Prefixes (``embedding.query_prefix`` / ``document_prefix``) are applied by the
 channel adapter  and are therefore not added again here; doing
so would double-prefix every request.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable, Sequence
from typing import Protocol, cast

from mcppaw_qdrant.config.models import EmbeddingConfig
from mcppaw_qdrant.domain.models import ChunkDraft, EmbeddingFingerprint
from mcppaw_qdrant.retrieval.result import EmbeddedChunk
from mcppaw_qdrant.runtime.clock import Clock
from mcppaw_qdrant.runtime.errors import (
    ChannelError,
    DimensionMismatchError,
    ErrorCode,
    InvalidArgumentError,
    render_message,
)

_PROBE_TEXT = "dimension-probe"
_DEFAULT_PROBE_TIMEOUT_MS = 5000
_BAD_RESPONSE = ErrorCode.EMBEDDING_BAD_RESPONSE


class EmbeddingProvider(Protocol):
    """Structural copy of ``channels.ports.EmbeddingProvider``."""

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...

    def fingerprint(self) -> EmbeddingFingerprint: ...


class EmbeddingProviderFactory(Protocol):
    """Structural copy of ``channels.ports.EmbeddingProviderFactory``."""

    def build(
        self,
        *,
        embedding_dim_override: int | None = None,
    ) -> EmbeddingProvider: ...


class VectorizationService:
    """Vectorize chunks/queries and rebuild the provider after a dim probe."""

    def __init__(
        self,
        *,
        provider: EmbeddingProvider,
        provider_factory: EmbeddingProviderFactory,
        embedding: EmbeddingConfig,
        clock: Clock,
        logger: logging.Logger,
    ) -> None:
        self._provider = provider
        self._provider_factory = provider_factory
        self._embedding = embedding
        self._clock = clock
        self._logger = logger
        self._fingerprint = provider.fingerprint()
        self._probed_dim: int | None = None
        self._probe_lock = asyncio.Lock()
        self._close_tasks: set[asyncio.Task[None]] = set()

    async def embed_chunks(self, drafts: Sequence[ChunkDraft]) -> list[EmbeddedChunk]:
        """Embed *drafts* in input order; an empty input costs zero channel calls."""

        if not drafts:
            return []
        started = self._clock.monotonic_ms()
        texts = [draft.content for draft in drafts]
        vectors = await self._provider.embed_documents(texts)
        validated = self._validated_vectors(
            vectors,
            expected_count=len(texts),
            expected_dim=self._expected_dim(),
        )
        self._logger.debug(
            "chunk 向量化完成",
            extra={
                "stage": "embed",
                "batch_count": len(texts),
                "dim": self._fingerprint.dim,
                "duration_ms": self._clock.monotonic_ms() - started,
            },
        )
        return [
            EmbeddedChunk(draft=draft, vector=vector)
            for draft, vector in zip(drafts, validated, strict=True)
        ]

    async def embed_query(self, query: str) -> list[float]:
        """Embed one query; ``max_query_chars`` is validated by SearchService."""

        stripped = query.strip()
        if not stripped:
            raise InvalidArgumentError(reason="empty_query", field="query")
        started = self._clock.monotonic_ms()
        vector = await self._provider.embed_query(stripped)
        validated = self._validated_vector(
            vector,
            expected_dim=self._expected_dim(),
        )
        self._logger.debug(
            "查询向量化完成",
            extra={
                "stage": "embed",
                "query_len": len(stripped),
                "dim": len(validated),
                "duration_ms": self._clock.monotonic_ms() - started,
            },
        )
        return validated

    async def probe_dim(self) -> int:
        """Return the channel dimension, probing at most once per process state."""

        if self._probed_dim is not None:
            return self._probed_dim
        async with self._probe_lock:
            cached = self._cached_probe_dim()
            if cached is not None:
                return cached
            timeout_ms = self._embedding.probe_timeout_ms or _DEFAULT_PROBE_TIMEOUT_MS
            started = self._clock.monotonic_ms()
            try:
                vectors = await asyncio.wait_for(
                    self._provider.embed_documents([_PROBE_TEXT]),
                    timeout=timeout_ms / 1000,
                )
            except TimeoutError:
                raise ChannelError(
                    ErrorCode.EMBEDDING_TIMEOUT,
                    render_message(
                        ErrorCode.EMBEDDING_TIMEOUT,
                        timeout_ms=timeout_ms,
                        batch_index=0,
                    ),
                    details={"timeout_ms": timeout_ms, "batch_index": 0},
                ) from None
            dim = self._probe_dimension(vectors)
            self._probed_dim = dim
            self._logger.debug(
                "embedding 维度探测完成",
                extra={
                    "stage": "embed",
                    "dim": dim,
                    "duration_ms": self._clock.monotonic_ms() - started,
                },
            )
            return dim

    def _cached_probe_dim(self) -> int | None:
        # Indirection keeps mypy from narrowing the double-checked cache to None;
        # another coroutine may fill it while this one waits on the lock.
        return self._probed_dim

    def _expected_dim(self) -> int:
        #: embedding.dim or the cached probe value; 0 means "any non-empty".
        if self._fingerprint.dim > 0:
            return self._fingerprint.dim
        if self._probed_dim is not None:
            return self._probed_dim
        return 0

    def replace_provider(self, provider: EmbeddingProvider) -> None:
        """Install *provider* and clear probe state (refresh_provider internal)."""

        previous = self._provider
        self._provider = provider
        self._fingerprint = provider.fingerprint()
        self._probed_dim = None
        if previous is not provider:
            self._close_replaced_provider(previous)

    def refresh_provider(self, *, embedding_dim_override: int) -> None:
        """Rebuild the provider through the injected factory."""

        provider = self._provider_factory.build(
            embedding_dim_override=embedding_dim_override
        )
        self.replace_provider(provider)

    def _close_replaced_provider(self, provider: EmbeddingProvider) -> None:
        """Best-effort close of a replaced provider; never blocks the caller."""

        close = getattr(provider, "aclose", None)
        if not callable(close):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        close_callable = cast(Callable[[], Awaitable[None]], close)
        task = loop.create_task(self._aclose_quietly(close_callable))
        self._close_tasks.add(task)
        task.add_done_callback(self._close_tasks.discard)

    async def _aclose_quietly(
        self,
        close: Callable[[], Awaitable[None]],
    ) -> None:
        try:
            await close()
        except Exception:  # noqa: BLE001 - cleanup must not break the request
            self._logger.debug("关闭旧 embedding provider 失败", exc_info=True)

    def _validated_vectors(
        self,
        vectors: Sequence[Sequence[float]],
        *,
        expected_count: int,
        expected_dim: int,
    ) -> list[list[float]]:
        if len(vectors) != expected_count:
            raise _bad_embedding_response("count_mismatch")
        return [
            self._validated_vector(vector, expected_dim=expected_dim)
            for vector in vectors
        ]

    def _validated_vector(
        self,
        vector: Sequence[float],
        *,
        expected_dim: int,
    ) -> list[float]:
        raw = list(vector)
        if expected_dim > 0:
            if len(raw) != expected_dim:
                raise DimensionMismatchError(
                    expected=expected_dim,
                    actual=len(raw),
                    source="embedding_response",
                )
        elif not raw:
            raise _bad_embedding_response("missing_vectors")
        values: list[float] = []
        for component in raw:
            number = _finite_number(component)
            if number is None:
                raise _bad_embedding_response("non_numeric")
            values.append(number)
        if self._embedding.normalize:
            return _l2_normalized(values)
        return values

    def _probe_dimension(self, vectors: Sequence[Sequence[float]]) -> int:
        if not vectors:
            raise DimensionMismatchError(
                expected=self._embedding.dim,
                actual=0,
                source="embedding_response",
            )
        vector = vectors[0]
        actual = len(vector)
        if actual == 0:
            raise DimensionMismatchError(
                expected=self._embedding.dim,
                actual=0,
                source="embedding_response",
            )
        if self._embedding.dim > 0 and actual != self._embedding.dim:
            raise DimensionMismatchError(
                expected=self._embedding.dim,
                actual=actual,
                source="embedding_response",
            )
        if any(_finite_number(component) is None for component in vector):
            raise DimensionMismatchError(
                expected=self._embedding.dim,
                actual=actual,
                source="embedding_response",
            )
        return actual


def _finite_number(value: object) -> float | None:
    """Accept only non-bool int/float values that convert to a finite float."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _bad_embedding_response(reason: str) -> ChannelError:
    return ChannelError(
        _BAD_RESPONSE,
        render_message(_BAD_RESPONSE, reason=reason, source="embedding_response"),
        retryable=False,
        details={"reason": reason, "source": "embedding_response"},
    )


def _l2_normalized(vector: list[float]) -> list[float]:
    norm = math.hypot(*vector)
    if norm == 0.0 or not math.isfinite(norm):
        return vector
    return [component / norm for component in vector]


__all__ = [
    "EmbeddingProvider",
    "EmbeddingProviderFactory",
    "VectorizationService",
]
