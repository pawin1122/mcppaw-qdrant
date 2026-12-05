"""Batch splitting, ordering, and input-limit tests."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

import httpx
import pytest

from mcppaw_qdrant.channels.executor import RequestExecutor
from mcppaw_qdrant.channels.openai_embeddings import OpenAIEmbeddingsProvider
from mcppaw_qdrant.config.models import (
    Capability,
    ChannelConfig,
    ChannelProtocol,
    EmbeddingConfig,
)
from mcppaw_qdrant.runtime.errors import ErrorCode, InvalidArgumentError

_LOGGER = logging.getLogger("test.channels.batching")


@dataclass
class _Call:
    role: str
    url: str
    headers: Mapping[str, str]
    payload: Mapping[str, object]
    timeout_ms: int


def _inputs(payload: Mapping[str, object]) -> list[str]:
    raw = payload.get("input")
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, str)]
    raise AssertionError("payload input missing")


class _FakeExecutor:
    def __init__(self) -> None:
        self.calls: list[_Call] = []
        self.successes: list[str] = []
        self.failures: list[tuple[str, bool]] = []
        self.closed = False

    async def post_json(
        self,
        *,
        role: str,
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, object],
        timeout_ms: int,
    ) -> httpx.Response:
        self.calls.append(
            _Call(
                role=role,
                url=url,
                headers=headers,
                payload=payload,
                timeout_ms=timeout_ms,
            )
        )
        data = [
            {
                "index": index,
                "embedding": [float(ord(text[0]))],
            }
            for index, text in enumerate(_inputs(payload))
        ]
        return httpx.Response(
            200,
            json={"model": "test-model", "data": data},
        )

    def record_success(self, role: str) -> None:
        self.successes.append(role)

    def record_failure(self, role: str, *, retryable: bool) -> None:
        self.failures.append((role, retryable))

    async def aclose(self) -> None:
        self.closed = True


def _provider(
    fake: _FakeExecutor,
    embedding: EmbeddingConfig,
) -> OpenAIEmbeddingsProvider:
    channel = ChannelConfig(
        name="primary",
        base_url="http://127.0.0.1:19000",
        protocol=ChannelProtocol.OPENAI_EMBEDDINGS,
        capabilities=frozenset({Capability.EMBEDDING}),
        embedding_model=embedding.model,
    )
    return OpenAIEmbeddingsProvider(
        channel=channel,
        embedding=embedding,
        executor=cast(RequestExecutor, fake),
        logger=_LOGGER,
    )


async def test_split_and_order() -> None:
    fake = _FakeExecutor()
    embedding = EmbeddingConfig(
        channel="primary",
        model="test-model",
        batch_size=2,
        encoding_format="float",
        batch_timeout_ms=7000,
    )
    provider = _provider(fake, embedding)

    vectors = await provider.embed_documents(["a", "b", "c", "d", "e"])

    assert vectors == [[97.0], [98.0], [99.0], [100.0], [101.0]]
    assert [_inputs(call.payload) for call in fake.calls] == [
        ["a", "b"],
        ["c", "d"],
        ["e"],
    ]
    assert [call.timeout_ms for call in fake.calls] == [7000, 7000, 7000]
    assert all(call.role == "embedding" for call in fake.calls)
    assert all(call.url == "http://127.0.0.1:19000/v1/embeddings" for call in fake.calls)
    assert fake.successes == ["embedding", "embedding", "embedding"]
    assert fake.failures == []


async def test_max_input_zero_http() -> None:
    fake = _FakeExecutor()
    embedding = EmbeddingConfig(
        channel="primary",
        model="test-model",
        max_input=3,
    )
    provider = _provider(fake, embedding)

    with pytest.raises(InvalidArgumentError) as documents_error:
        await provider.embed_documents(["abcd"])
    assert documents_error.value.code is ErrorCode.INVALID_ARGUMENT
    assert documents_error.value.details["reason"] == "embedding_input_too_long"
    assert documents_error.value.details["field"] == "content"

    with pytest.raises(InvalidArgumentError) as query_error:
        await provider.embed_query("abcd")
    assert query_error.value.code is ErrorCode.INVALID_ARGUMENT
    assert query_error.value.details["reason"] == "embedding_input_too_long"
    assert query_error.value.details["field"] == "query"

    prefixed = EmbeddingConfig(
        channel="primary",
        model="test-model",
        max_input=3,
        document_prefix=">>",
    )
    prefixed_provider = _provider(fake, prefixed)
    with pytest.raises(InvalidArgumentError):
        await prefixed_provider.embed_documents(["ab"])

    assert fake.calls == []
    assert fake.failures == [
        ("embedding", False),
        ("embedding", False),
        ("embedding", False),
    ]
