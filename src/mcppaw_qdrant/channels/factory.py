"""Provider factory, fallback wrappers, and channel probe adapter."""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable, Sequence
from typing import TypeVar

from mcppaw_qdrant import __version__
from mcppaw_qdrant.channels.breaker import CircuitBreaker
from mcppaw_qdrant.channels.cohere_jina_rerank import CohereJinaRerankProvider
from mcppaw_qdrant.channels.errors import circuit_open_error
from mcppaw_qdrant.channels.executor import RequestExecutor
from mcppaw_qdrant.channels.openai_embeddings import OpenAIEmbeddingsProvider
from mcppaw_qdrant.channels.ports import (
    EmbeddingProvider,
    Providers,
    RerankHit,
    RerankProvider,
)
from mcppaw_qdrant.config.models import (
    AppConfig,
    Capability,
    ChannelConfig,
    ChannelProtocol,
)
from mcppaw_qdrant.domain.models import ChannelProbe, EmbeddingFingerprint
from mcppaw_qdrant.runtime.clock import Clock
from mcppaw_qdrant.runtime.errors import (
    ConfigError,
    ErrorCode,
    McpawError,
    render_message,
)

_USER_AGENT = f"mcppaw-qdrant/{__version__}"
_T = TypeVar("_T")


def _config_error(field: str, reason: str) -> ConfigError:
    return ConfigError(
        render_message(ErrorCode.CONFIG_INVALID, field=field),
        field=field,
        reason=reason,
    )


def _find_channel(
    config: AppConfig,
    *,
    name: str,
    capability: Capability,
    protocol: ChannelProtocol,
    field: str,
) -> ChannelConfig:
    for channel in config.channels:
        if channel.name != name:
            continue
        if not channel.enabled:
            raise _config_error(field, f"渠道 {name} 未启用")
        if capability not in channel.capabilities:
            raise _config_error(field, f"渠道 {name} 不支持 {capability.value}")
        if channel.protocol is not protocol:
            raise _config_error(field, f"渠道 {name} 协议不匹配")
        return channel
    raise _config_error(field, f"渠道 {name} 不存在")


def _make_executor(
    *,
    config: AppConfig,
    clock: Clock,
    logger: logging.Logger,
    semaphore: asyncio.Semaphore,
) -> RequestExecutor:
    breaker = CircuitBreaker(config=config.circuit_breaker, clock=clock)
    return RequestExecutor(
        retry=config.retry,
        breaker=breaker,
        semaphore=semaphore,
        clock=clock,
        logger=logger,
        acquire_timeout_ms=config.concurrency.acquire_timeout_ms,
        max_connections=config.concurrency.max_provider_calls,
    )


def _finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _switchable(error: McpawError) -> bool:
    return getattr(error, "failure_class", "N") in {"R", "F"}


def _all_open(errors: Sequence[McpawError]) -> bool:
    return bool(errors) and all(
        error.code is ErrorCode.CHANNEL_CIRCUIT_OPEN for error in errors
    )


def _min_retry_after(errors: Sequence[McpawError]) -> int:
    values: list[int] = []
    for error in errors:
        value = error.details.get("retry_after_ms")
        if isinstance(value, int):
            values.append(value)
    return min(values) if values else 0


class _FallbackEmbeddingProvider:
    """Try the primary channel, then fallbacks in configuration order."""

    def __init__(
        self,
        *,
        primary: EmbeddingProvider,
        fallbacks: Sequence[EmbeddingProvider],
        names: Sequence[str],
        logger: logging.Logger,
    ) -> None:
        self._providers = [primary, *fallbacks]
        self._names = list(names)
        self._logger = logger

    def fingerprint(self) -> EmbeddingFingerprint:
        return self._providers[0].fingerprint()

    async def _run(
        self,
        call: Callable[[EmbeddingProvider], Awaitable[_T]],
    ) -> _T:
        errors: list[McpawError] = []
        for index, provider in enumerate(self._providers):
            try:
                result = await call(provider)
                if index > 0:
                    self._logger.warning(
                        "embedding 备用切换",
                        extra={
                            "channel": self._names[index],
                            "fallback_used": True,
                        },
                    )
                return result
            except McpawError as error:
                errors.append(error)
                if not _switchable(error):
                    raise
                self._logger.warning(
                    "embedding 渠道失败",
                    extra={
                        "channel": self._names[index],
                        "code": error.code.value,
                    },
                )
        if _all_open(errors):
            raise circuit_open_error("embedding", _min_retry_after(errors))
        raise errors[-1]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        async def call(provider: EmbeddingProvider) -> list[list[float]]:
            return await provider.embed_documents(texts)

        return await self._run(call)

    async def embed_query(self, text: str) -> list[float]:
        async def call(provider: EmbeddingProvider) -> list[float]:
            return await provider.embed_query(text)

        return await self._run(call)

    async def aclose(self) -> None:
        for provider in self._providers:
            close = getattr(provider, "aclose", None)
            if close is not None:
                await close()


class _FallbackRerankProvider:
    """Try the primary rerank channel, then fallbacks in order."""

    def __init__(
        self,
        *,
        primary: RerankProvider,
        fallbacks: Sequence[RerankProvider],
        names: Sequence[str],
        logger: logging.Logger,
    ) -> None:
        self._providers = [primary, *fallbacks]
        self._names = list(names)
        self._logger = logger

    async def _run(
        self,
        call: Callable[[RerankProvider], Awaitable[list[RerankHit]]],
    ) -> list[RerankHit]:
        errors: list[McpawError] = []
        for index, provider in enumerate(self._providers):
            try:
                hits = await call(provider)
                if index > 0:
                    self._logger.warning(
                        "rerank 备用切换",
                        extra={
                            "channel": self._names[index],
                            "fallback_used": True,
                        },
                    )
                    return [
                        hit.model_copy(update={"fallback_used": True})
                        for hit in hits
                    ]
                return hits
            except McpawError as error:
                errors.append(error)
                if not _switchable(error):
                    raise
                self._logger.warning(
                    "rerank 渠道失败",
                    extra={
                        "channel": self._names[index],
                        "code": error.code.value,
                    },
                )
        if _all_open(errors):
            raise circuit_open_error("rerank", _min_retry_after(errors))
        raise errors[-1]

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        top_n: int,
    ) -> list[RerankHit]:
        if not documents:
            return []

        async def call(provider: RerankProvider) -> list[RerankHit]:
            return await provider.rerank(query, documents, top_n)

        return await self._run(call)

    async def aclose(self) -> None:
        for provider in self._providers:
            close = getattr(provider, "aclose", None)
            if close is not None:
                await close()


def _build_embedding_provider(
    *,
    config: AppConfig,
    clock: Clock,
    logger: logging.Logger,
    embedding_dim_override: int | None,
) -> _FallbackEmbeddingProvider:
    main = _find_channel(
        config,
        name=config.embedding.channel,
        capability=Capability.EMBEDDING,
        protocol=ChannelProtocol.OPENAI_EMBEDDINGS,
        field="embedding.channel",
    )
    fallbacks = [
        _find_channel(
            config,
            name=name,
            capability=Capability.EMBEDDING,
            protocol=ChannelProtocol.OPENAI_EMBEDDINGS,
            field="embedding.fallback_channels",
        )
        for name in config.embedding.fallback_channels
    ]
    semaphore = asyncio.Semaphore(config.concurrency.max_provider_calls)

    def provider(channel: ChannelConfig) -> OpenAIEmbeddingsProvider:
        return OpenAIEmbeddingsProvider(
            channel=channel,
            embedding=config.embedding,
            executor=_make_executor(
                config=config,
                clock=clock,
                logger=logger,
                semaphore=semaphore,
            ),
            logger=logger,
            embedding_dim_override=embedding_dim_override,
        )

    primary = provider(main)
    return _FallbackEmbeddingProvider(
        primary=primary,
        fallbacks=[provider(channel) for channel in fallbacks],
        names=[main.name, *(channel.name for channel in fallbacks)],
        logger=logger,
    )


def _build_rerank_provider(
    *,
    config: AppConfig,
    clock: Clock,
    logger: logging.Logger,
) -> _FallbackRerankProvider | None:
    enabled = config.rerank.enabled
    if enabled is False:
        return None
    if not config.rerank.channel:
        if enabled is True:
            raise _config_error("rerank.channel", "显式启用 rerank 但未配置渠道")
        logger.warning("rerank 未配置可用渠道，自动禁用")
        return None
    main = _find_channel(
        config,
        name=config.rerank.channel,
        capability=Capability.RERANK,
        protocol=ChannelProtocol.COHERE_JINA_RERANK,
        field="rerank.channel",
    )
    fallbacks = [
        _find_channel(
            config,
            name=name,
            capability=Capability.RERANK,
            protocol=ChannelProtocol.COHERE_JINA_RERANK,
            field="rerank.fallback_channels",
        )
        for name in config.rerank.fallback_channels
    ]
    semaphore = asyncio.Semaphore(config.concurrency.max_provider_calls)

    def provider(channel: ChannelConfig) -> CohereJinaRerankProvider:
        return CohereJinaRerankProvider(
            channel=channel,
            rerank=config.rerank,
            executor=_make_executor(
                config=config,
                clock=clock,
                logger=logger,
                semaphore=semaphore,
            ),
            logger=logger,
        )

    primary = provider(main)
    return _FallbackRerankProvider(
        primary=primary,
        fallbacks=[provider(channel) for channel in fallbacks],
        names=[main.name, *(channel.name for channel in fallbacks)],
        logger=logger,
    )


class ConfiguredEmbeddingProviderFactory:
    """Rebuild the embedding provider after a PENDING_CREATE dimension probe."""

    def __init__(
        self,
        *,
        config: AppConfig,
        clock: Clock,
        logger: logging.Logger,
    ) -> None:
        self._config = config
        self._clock = clock
        self._logger = logger

    def build(
        self,
        *,
        embedding_dim_override: int | None = None,
    ) -> EmbeddingProvider:
        return _build_embedding_provider(
            config=self._config,
            clock=self._clock,
            logger=self._logger,
            embedding_dim_override=embedding_dim_override,
        )


class ProviderFactory:
    """Build the frozen ``Providers`` snapshot (no network)."""

    @staticmethod
    def build(
        *,
        config: AppConfig,
        clock: Clock,
        logger: logging.Logger,
        embedding_dim_override: int | None = None,
    ) -> Providers:
        embedding = _build_embedding_provider(
            config=config,
            clock=clock,
            logger=logger,
            embedding_dim_override=embedding_dim_override,
        )
        rerank = _build_rerank_provider(
            config=config,
            clock=clock,
            logger=logger,
        )
        return Providers(embedding=embedding, rerank=rerank)


class _ChannelProbeAdapter:
    """Probe the configured channels for SelfCheck (never raises)."""

    def __init__(
        self,
        *,
        config: AppConfig,
        clock: Clock,
        logger: logging.Logger,
    ) -> None:
        self._config = config
        self._clock = clock
        self._logger = logger

    def _executor(self) -> RequestExecutor:
        breaker = CircuitBreaker(
            config=self._config.circuit_breaker.model_copy(
                update={"enabled": False}
            ),
            clock=self._clock,
        )
        retry = self._config.retry.model_copy(update={"max_attempts": 1})
        return RequestExecutor(
            retry=retry,
            breaker=breaker,
            semaphore=asyncio.Semaphore(1),
            clock=self._clock,
            logger=self._logger,
            acquire_timeout_ms=self._config.concurrency.acquire_timeout_ms,
            max_connections=1,
        )

    def _headers(self, channel: ChannelConfig) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
        }
        if channel.api_key is not None:
            value = channel.api_key.get_secret_value()
            if value:
                headers["Authorization"] = f"Bearer {value}"
        return headers

    async def probe(self, *, role: str, timeout_ms: int) -> ChannelProbe:
        try:
            if role == "embedding":
                return await self._probe_embedding(timeout_ms)
            return await self._probe_rerank(timeout_ms)
        except McpawError as error:
            return ChannelProbe(
                configured=True,
                reachable=False,
                checked_at=self._clock.now_utc(),
                error_code=error.code.value,
            )
        except Exception:
            fallback = (
                ErrorCode.EMBEDDING_UNAVAILABLE
                if role == "embedding"
                else ErrorCode.RERANK_UNAVAILABLE
            )
            return ChannelProbe(
                configured=True,
                reachable=False,
                checked_at=self._clock.now_utc(),
                error_code=fallback.value,
            )

    async def _probe_embedding(self, timeout_ms: int) -> ChannelProbe:
        try:
            channel = _find_channel(
                self._config,
                name=self._config.embedding.channel,
                capability=Capability.EMBEDDING,
                protocol=ChannelProtocol.OPENAI_EMBEDDINGS,
                field="embedding.channel",
            )
        except ConfigError:
            return ChannelProbe(
                configured=False,
                reachable=None,
                checked_at=None,
            )
        executor = self._executor()
        try:
            response = await executor.post_json(
                role="embedding",
                url=f"{channel.base_url}/v1/embeddings",
                headers=self._headers(channel),
                payload={
                    "model": self._config.embedding.model,
                    "input": ["ping"],
                    "encoding_format": "float",
                },
                timeout_ms=timeout_ms,
            )
            data = response.json().get("data")
            vector = data[0].get("embedding") if isinstance(data, list) and data else None
            valid = (
                isinstance(vector, list)
                and bool(vector)
                and all(_finite_number(value) for value in vector)
            )
            return ChannelProbe(
                configured=True,
                reachable=valid,
                checked_at=self._clock.now_utc(),
                error_code=None
                if valid
                else ErrorCode.EMBEDDING_BAD_RESPONSE.value,
            )
        finally:
            await executor.aclose()

    async def _probe_rerank(self, timeout_ms: int) -> ChannelProbe:
        if not self._config.rerank.channel:
            return ChannelProbe(
                configured=False,
                reachable=None,
                checked_at=None,
            )
        try:
            channel = _find_channel(
                self._config,
                name=self._config.rerank.channel,
                capability=Capability.RERANK,
                protocol=ChannelProtocol.COHERE_JINA_RERANK,
                field="rerank.channel",
            )
        except ConfigError:
            return ChannelProbe(
                configured=False,
                reachable=None,
                checked_at=None,
            )
        executor = self._executor()
        try:
            response = await executor.post_json(
                role="rerank",
                url=f"{channel.base_url}/v1/rerank",
                headers=self._headers(channel),
                payload={
                    "model": channel.rerank_model,
                    "query": "ping",
                    "documents": ["ping"],
                    "top_n": 1,
                },
                timeout_ms=timeout_ms,
            )
            results = response.json().get("results")
            score = None
            if isinstance(results, list) and results:
                first = results[0]
                if isinstance(first, dict):
                    score = first.get("relevance_score", first.get("score"))
            valid = _finite_number(score)
            return ChannelProbe(
                configured=True,
                reachable=valid,
                checked_at=self._clock.now_utc(),
                error_code=None
                if valid
                else ErrorCode.RERANK_BAD_RESPONSE.value,
            )
        finally:
            await executor.aclose()


__all__ = [
    "ConfiguredEmbeddingProviderFactory",
    "ProviderFactory",
    "_ChannelProbeAdapter",
]
