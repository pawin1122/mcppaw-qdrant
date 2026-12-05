"""Provider factory, fallback, and rebuild tests (/13.7)."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import httpx
import pytest

from mcppaw_qdrant.channels.factory import (
    ConfiguredEmbeddingProviderFactory,
    ProviderFactory,
    _ChannelProbeAdapter,
    _FallbackEmbeddingProvider,
)
from mcppaw_qdrant.channels.ports import RerankHit
from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.domain.fingerprints import build_embedding_fingerprint
from mcppaw_qdrant.domain.models import EmbeddingFingerprint
from mcppaw_qdrant.runtime.clock import SystemClock
from mcppaw_qdrant.runtime.errors import ChannelError, ErrorCode

_LOGGER = logging.getLogger("test.channels.factory")


def _config(
    *,
    dim: int = 0,
    rerank_enabled: bool | None = None,
    rerank_channel: str = "",
) -> AppConfig:
    channels: list[dict[str, object]] = [
        {
            "name": "embed",
            "base_url": "http://127.0.0.1:8080",
            "protocol": "openai_embeddings",
            "capabilities": ["embedding"],
            "embedding_model": "fake-model",
        }
    ]
    if rerank_channel:
        channels.append(
            {
                "name": "rerank",
                "base_url": "http://127.0.0.1:8081",
                "protocol": "cohere_jina_rerank",
                "capabilities": ["rerank"],
                "rerank_model": "rerank-model",
            }
        )
    payload: dict[str, object] = {
        "instance": {},
        "knowledge_base": {"name": "test-kb"},
        "qdrant": {"url": "http://127.0.0.1:6333"},
        "transport": {"mode": "stdio"},
        "http": {},
        "channels": channels,
        "embedding": {"channel": "embed", "model": "fake-model", "dim": dim},
        "rerank": {
            "enabled": rerank_enabled,
            "channel": rerank_channel,
            "model": "rerank-model" if rerank_channel else "",
        },
        "upload": {},
        "chunk": {},
        "retrieval": {},
        "find": {},
        "dedup": {},
        "processing": {},
        "consistency": {},
        "compat": {},
        "recovery": {},
        "request": {},
        "timeouts": {},
        "retry": {},
        "circuit_breaker": {},
        "concurrency": {},
        "log": {},
        "health": {},
        "security": {},
        "config_path": "/tmp/mcppaw-wp07/config.toml",
        "config_sources": [],
        "instance_id": "11111111-1111-4111-8111-111111111111",
        "program_version": "0.1.6",
    }
    return AppConfig.model_validate(payload)


async def _close(provider: object) -> None:
    close = getattr(provider, "aclose", None)
    if close is not None:
        await close()


@pytest.mark.asyncio
async def test_pending_dim_rebuild_via_configured_factory() -> None:
    config = _config(dim=0)
    factory = ConfiguredEmbeddingProviderFactory(
        config=config,
        clock=SystemClock(),
        logger=_LOGGER,
    )
    provider = factory.build(embedding_dim_override=8)
    try:
        assert provider.fingerprint().dim == 8
        assert config.embedding.dim == 0
    finally:
        await _close(provider)


@pytest.mark.asyncio
async def test_rerank_enabled_none_not_collapsed() -> None:
    config = _config(rerank_enabled=None, rerank_channel="rerank")
    providers = ProviderFactory.build(
        config=config,
        clock=SystemClock(),
        logger=_LOGGER,
    )
    try:
        assert config.rerank.enabled is None
        assert providers.rerank is not None
    finally:
        await _close(providers.embedding)
        if providers.rerank is not None:
            await _close(providers.rerank)

    disabled = ProviderFactory.build(
        config=_config(rerank_enabled=False),
        clock=SystemClock(),
        logger=_LOGGER,
    )
    try:
        assert disabled.rerank is None
    finally:
        await _close(disabled.embedding)


class _FakeEmbedding:
    def __init__(self, *, fail: bool) -> None:
        self.fail = fail
        self.received: list[str] = []

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if self.fail:
            error = ChannelError(
                ErrorCode.EMBEDDING_UNAVAILABLE,
                "primary failed",
                retryable=True,
            )
            error.__dict__["failure_class"] = "R"
            raise error
        self.received = list(texts)
        return [[float(len(text))] for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return [float(len(text))]

    def fingerprint(self) -> EmbeddingFingerprint:
        return build_embedding_fingerprint(
            provider="openai_embeddings",
            model="fake-model",
            revision="",
            quantization="",
            dim=8,
            normalize=False,
            query_prefix="",
            document_prefix="",
            max_length=0,
        )


@pytest.mark.asyncio
async def test_batch_failure_no_partial_and_fallback_restarts() -> None:
    primary = _FakeEmbedding(fail=True)
    fallback = _FakeEmbedding(fail=False)
    provider = _FallbackEmbeddingProvider(
        primary=primary,
        fallbacks=[fallback],
        names=["primary", "fallback"],
        logger=_LOGGER,
    )
    result = await provider.embed_documents(["a", "bb", "ccc"])
    assert fallback.received == ["a", "bb", "ccc"]
    assert len(result) == 3


def test_rerank_hit_shape() -> None:
    hit = RerankHit(index=0, score=0.5)
    assert hit.channel is None
    assert hit.model is None
    assert hit.fallback_used is False


class _ProbeExecutor:
    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        self.calls = 0
        self.closed = False

    async def post_json(self, **_kwargs: object) -> httpx.Response:
        self.calls += 1
        return self.response

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_probe_adapter_never_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _ChannelProbeAdapter(
        config=_config(dim=8),
        clock=SystemClock(),
        logger=_LOGGER,
    )
    fake = _ProbeExecutor(httpx.Response(200, content=b"not-json"))
    monkeypatch.setattr(adapter, "_executor", lambda: fake)
    probe = await adapter.probe(role="embedding", timeout_ms=100)
    assert probe.configured is True
    assert probe.reachable is False
    assert probe.error_code == "EMBEDDING_UNAVAILABLE"
    assert fake.calls == 1
    assert fake.closed is True


@pytest.mark.asyncio
async def test_probe_adapter_rejects_bool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedding_adapter = _ChannelProbeAdapter(
        config=_config(dim=8),
        clock=SystemClock(),
        logger=_LOGGER,
    )
    embedding_fake = _ProbeExecutor(
        httpx.Response(200, json={"data": [{"embedding": [True]}]})
    )
    monkeypatch.setattr(embedding_adapter, "_executor", lambda: embedding_fake)
    probe = await embedding_adapter.probe(role="embedding", timeout_ms=100)
    assert probe.reachable is False
    assert probe.error_code == "EMBEDDING_BAD_RESPONSE"

    rerank_adapter = _ChannelProbeAdapter(
        config=_config(rerank_enabled=None, rerank_channel="rerank"),
        clock=SystemClock(),
        logger=_LOGGER,
    )
    rerank_fake = _ProbeExecutor(
        httpx.Response(200, json={"results": [{"score": True}]})
    )
    monkeypatch.setattr(rerank_adapter, "_executor", lambda: rerank_fake)
    rerank_probe = await rerank_adapter.probe(role="rerank", timeout_ms=100)
    assert rerank_probe.reachable is False
    assert rerank_probe.error_code == "RERANK_BAD_RESPONSE"


@pytest.mark.asyncio
async def test_probe_adapter_accepts_relevance_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _ChannelProbeAdapter(
        config=_config(rerank_enabled=None, rerank_channel="rerank"),
        clock=SystemClock(),
        logger=_LOGGER,
    )
    fake = _ProbeExecutor(
        httpx.Response(200, json={"results": [{"relevance_score": 0.5}]})
    )
    monkeypatch.setattr(adapter, "_executor", lambda: fake)
    probe = await adapter.probe(role="rerank", timeout_ms=100)
    assert probe.reachable is True
    assert probe.error_code is None


@pytest.mark.asyncio
async def test_probe_adapter_accepts_finite_numbers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _ChannelProbeAdapter(
        config=_config(dim=8),
        clock=SystemClock(),
        logger=_LOGGER,
    )
    fake = _ProbeExecutor(
        httpx.Response(200, json={"data": [{"embedding": [1.0, 2]}]})
    )
    monkeypatch.setattr(adapter, "_executor", lambda: fake)
    probe = await adapter.probe(role="embedding", timeout_ms=100)
    assert probe.reachable is True
    assert probe.error_code is None
