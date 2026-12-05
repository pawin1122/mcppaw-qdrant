"""Embedding fingerprint tests."""

from __future__ import annotations

import logging
from typing import cast

from mcppaw_qdrant.channels.executor import RequestExecutor
from mcppaw_qdrant.channels.openai_embeddings import OpenAIEmbeddingsProvider
from mcppaw_qdrant.config.dataspace import build_fingerprint_from_config
from mcppaw_qdrant.config.models import (
    AppConfig,
    Capability,
    ChannelConfig,
    ChannelProtocol,
    EmbeddingConfig,
)
from mcppaw_qdrant.domain.fingerprints import embedding_fingerprint_hash

_LOGGER = logging.getLogger("test.channels.fingerprint")
_MODEL = "test-embedding-model"
_EXPECTED_HASH = (
    "d9e6ac28b55b6d4c235c52390583581a17452f96e311f9ce38988163a3a48a96"
)


class _NullExecutor:
    async def post_json(self, **_kwargs: object) -> object:
        raise AssertionError("fingerprint must not perform HTTP")

    def record_success(self, _role: str) -> None:
        pass

    def record_failure(self, _role: str, *, retryable: bool) -> None:
        pass

    async def aclose(self) -> None:
        pass


def _channel() -> ChannelConfig:
    return ChannelConfig.model_construct(
        name="embed",
        base_url="http://127.0.0.1:8080",
        api_key=None,
        protocol=ChannelProtocol.OPENAI_EMBEDDINGS,
        capabilities=frozenset({Capability.EMBEDDING}),
        embedding_model=_MODEL,
        enabled=True,
    )


def _embedding() -> EmbeddingConfig:
    return EmbeddingConfig.model_construct(
        channel="embed",
        model=_MODEL,
        dim=8,
        revision="rev-1",
        quantization="q8",
        normalize=True,
        query_prefix="query: ",
        document_prefix="passage: ",
        max_length=512,
    )


def _config() -> AppConfig:
    return AppConfig.model_construct(
        embedding=_embedding(),
        channels=(_channel(),),
    )


def _provider(dim_override: int | None = None) -> OpenAIEmbeddingsProvider:
    return OpenAIEmbeddingsProvider(
        channel=_channel(),
        embedding=_embedding(),
        executor=cast(RequestExecutor, _NullExecutor()),
        logger=_LOGGER,
        embedding_dim_override=dim_override,
    )


def test_fingerprint_fixed_vector() -> None:
    fingerprint = _provider().fingerprint()
    assert fingerprint.provider == "openai_embeddings"
    assert fingerprint.model == _MODEL
    assert fingerprint.revision == "rev-1"
    assert fingerprint.quantization == "q8"
    assert fingerprint.dim == 8
    assert fingerprint.normalize is True
    assert fingerprint.query_prefix == "query: "
    assert fingerprint.document_prefix == "passage: "
    assert fingerprint.max_length == 512
    assert fingerprint.text_normalization == "utf8-nobom-crlf2lf"
    assert embedding_fingerprint_hash(fingerprint) == _EXPECTED_HASH


def test_fingerprint_matches_config_entry() -> None:
    config = _config()
    provider = _provider()
    from_config = build_fingerprint_from_config(config)
    assert provider.fingerprint() == from_config
    assert embedding_fingerprint_hash(provider.fingerprint()) == (
        embedding_fingerprint_hash(from_config)
    )
