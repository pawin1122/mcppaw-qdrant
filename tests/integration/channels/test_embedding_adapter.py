"""OpenAI-compatible embedding adapter integration tests."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import struct
import time

import httpx
import pytest
import respx
from pydantic import SecretStr

from mcppaw_qdrant import __version__
from mcppaw_qdrant.channels.breaker import CircuitBreaker
from mcppaw_qdrant.channels.executor import RequestExecutor
from mcppaw_qdrant.channels.openai_embeddings import OpenAIEmbeddingsProvider
from mcppaw_qdrant.config.models import (
    ChannelConfig,
    CircuitBreakerConfig,
    EmbeddingConfig,
    RetryConfig,
)
from mcppaw_qdrant.runtime.clock import SystemClock
from mcppaw_qdrant.runtime.errors import (
    ChannelError,
    DimensionMismatchError,
    ErrorCode,
    ModelMismatchError,
)

_LOGGER = logging.getLogger("test.channels.embedding_adapter")
_BASE = "http://127.0.0.1:19001"
_ENDPOINT = f"{_BASE}/v1/embeddings"


def _executor(*, max_attempts: int = 3, max_backoff_ms: int = 100) -> RequestExecutor:
    return RequestExecutor(
        retry=RetryConfig(
            max_attempts=max_attempts,
            initial_backoff_ms=50,
            max_backoff_ms=max_backoff_ms,
            jitter_ratio=0.0,
        ),
        breaker=CircuitBreaker(
            config=CircuitBreakerConfig(enabled=False),
            clock=SystemClock(),
        ),
        semaphore=asyncio.Semaphore(2),
        clock=SystemClock(),
        logger=_LOGGER,
        acquire_timeout_ms=1000,
        max_connections=2,
    )


def _provider(
    executor: RequestExecutor,
    *,
    base_url: str = _BASE,
    api_key: str | None = None,
    **overrides: object,
) -> OpenAIEmbeddingsProvider:
    channel_values: dict[str, object] = {
        "name": "primary",
        "base_url": base_url,
        "protocol": "openai_embeddings",
        "capabilities": ["embedding"],
        "embedding_model": "test-model",
    }
    if api_key is not None:
        channel_values["api_key"] = SecretStr(api_key)
    embedding_values: dict[str, object] = {
        "channel": "primary",
        "model": "test-model",
        "dim": 3,
        "encoding_format": "float",
        "batch_size": 16,
    }
    embedding_values.update(overrides)
    return OpenAIEmbeddingsProvider(
        channel=ChannelConfig.model_validate(channel_values),
        embedding=EmbeddingConfig.model_validate(embedding_values),
        executor=executor,
        logger=_LOGGER,
    )


def _body(
    vectors: list[list[float]],
    *,
    model: str = "test-model",
) -> dict[str, object]:
    return {
        "object": "list",
        "model": model,
        "data": [
            {"index": index, "embedding": vector}
            for index, vector in enumerate(vectors)
        ],
    }


def _sent_json(route: respx.Route, call_index: int = 0) -> dict[str, object]:
    request = route.calls[call_index].request
    parsed: object = json.loads(request.content)
    assert isinstance(parsed, dict)
    return {str(key): value for key, value in parsed.items()}


async def test_out_of_order_index_aligned() -> None:
    payload = {
        "object": "list",
        "model": "test-model",
        "data": [
            {"index": 2, "embedding": [3.0, 3.0, 3.0]},
            {"index": 0, "embedding": [1.0, 1.0, 1.0]},
            {"index": 1, "embedding": [2.0, 2.0, 2.0]},
        ],
    }
    with respx.mock(assert_all_called=False) as router:
        route = router.post(_ENDPOINT).mock(
            return_value=httpx.Response(200, json=payload)
        )
        executor = _executor()
        provider = _provider(executor, dim=3)
        try:
            vectors = await provider.embed_documents(["x", "y", "z"])
        finally:
            await provider.aclose()

    assert vectors == [
        [1.0, 1.0, 1.0],
        [2.0, 2.0, 2.0],
        [3.0, 3.0, 3.0],
    ]
    assert route.call_count == 1
    assert _sent_json(route)["input"] == ["x", "y", "z"]


async def test_base64_little_endian() -> None:
    encoded = base64.b64encode(
        struct.pack("<3f", 1.5, 2.5, -3.25)
    ).decode("ascii")
    payload = {
        "object": "list",
        "model": "test-model",
        "data": [{"index": 0, "embedding": encoded}],
    }
    with respx.mock(assert_all_called=False) as router:
        route = router.post(_ENDPOINT).mock(
            return_value=httpx.Response(200, json=payload)
        )
        executor = _executor()
        provider = _provider(executor, dim=3, encoding_format="base64")
        try:
            vector = await provider.embed_query("q")
        finally:
            await provider.aclose()

    assert vector == [1.5, 2.5, -3.25]
    sent = _sent_json(route)
    assert sent["encoding_format"] == "base64"
    assert sent["input"] == "q"


async def test_4xx_no_retry_5xx_three_attempts() -> None:
    base_404 = "http://127.0.0.1:19011"
    with respx.mock(assert_all_called=False) as router:
        route_404 = router.post(f"{base_404}/v1/embeddings").mock(
            return_value=httpx.Response(404, json={"error": "not found"})
        )
        provider = _provider(_executor(), base_url=base_404)
        try:
            with pytest.raises(ChannelError) as not_found:
                await provider.embed_query("q")
        finally:
            await provider.aclose()
    assert not_found.value.code is ErrorCode.EMBEDDING_UNAVAILABLE
    assert getattr(not_found.value, "failure_class", None) == "N"
    assert route_404.call_count == 1

    base_500 = "http://127.0.0.1:19012"
    with respx.mock(assert_all_called=False) as router:
        route_500 = router.post(f"{base_500}/v1/embeddings").mock(
            return_value=httpx.Response(500, json={"error": "server"})
        )
        provider = _provider(_executor(), base_url=base_500, dim=1)
        try:
            with pytest.raises(ChannelError) as server_error:
                await provider.embed_query("q")
        finally:
            await provider.aclose()
    assert server_error.value.code is ErrorCode.EMBEDDING_UNAVAILABLE
    assert getattr(server_error.value, "failure_class", None) == "R"
    assert route_500.call_count == 3


async def test_429_retry_after_capped() -> None:
    payload = _body([[1.0, 2.0, 3.0]])
    with respx.mock(assert_all_called=False) as router:
        route = router.post(_ENDPOINT).mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "3600"}),
                httpx.Response(429, headers={"Retry-After": "3600"}),
                httpx.Response(200, json=payload),
            ]
        )
        provider = _provider(_executor(max_backoff_ms=100), dim=3)
        started = time.monotonic()
        try:
            vector = await provider.embed_query("q")
        finally:
            await provider.aclose()
        elapsed_ms = (time.monotonic() - started) * 1000

    assert vector == [1.0, 2.0, 3.0]
    assert route.call_count == 3
    assert elapsed_ms < 1000


async def test_dim_and_model_mismatch_no_fallback() -> None:
    base_dim = "http://127.0.0.1:19013"
    with respx.mock(assert_all_called=False) as router:
        route_dim = router.post(f"{base_dim}/v1/embeddings").mock(
            return_value=httpx.Response(
                200,
                json=_body([[1.0, 2.0]]),
            )
        )
        provider = _provider(_executor(), base_url=base_dim, dim=3)
        try:
            with pytest.raises(DimensionMismatchError) as dimension_error:
                await provider.embed_query("q")
        finally:
            await provider.aclose()
    assert dimension_error.value.details == {
        "expected": 3,
        "actual": 2,
        "source": "embedding_response",
    }
    assert getattr(dimension_error.value, "failure_class", "N") == "N"
    assert route_dim.call_count == 1

    base_model = "http://127.0.0.1:19014"
    with respx.mock(assert_all_called=False) as router:
        route_model = router.post(f"{base_model}/v1/embeddings").mock(
            return_value=httpx.Response(
                200,
                json=_body([[1.0, 2.0, 3.0]], model="other-model"),
            )
        )
        provider = _provider(_executor(), base_url=base_model, dim=3)
        try:
            with pytest.raises(ModelMismatchError) as model_error:
                await provider.embed_query("q")
        finally:
            await provider.aclose()
    assert model_error.value.details == {
        "role": "embedding",
        "expected": "test-model",
        "actual": "other-model",
    }
    assert getattr(model_error.value, "failure_class", "N") == "N"
    assert route_model.call_count == 1


async def test_401_403_404_422_no_fallback() -> None:
    base = "http://127.0.0.1:19015"
    statuses = [401, 403, 404, 422]
    with respx.mock(assert_all_called=False) as router:
        route = router.post(f"{base}/v1/embeddings").mock(
            side_effect=[httpx.Response(status) for status in statuses]
        )
        provider = _provider(_executor(), base_url=base)
        try:
            for attempt, status in enumerate(statuses, start=1):
                with pytest.raises(ChannelError) as excinfo:
                    await provider.embed_query("q")
                assert excinfo.value.code is ErrorCode.EMBEDDING_UNAVAILABLE
                assert excinfo.value.details["http_status"] == status
                assert getattr(excinfo.value, "failure_class", None) == "N"
                assert route.call_count == attempt
        finally:
            await provider.aclose()


async def test_bad_json_raises_bad_response() -> None:
    with respx.mock(assert_all_called=False) as router:
        route = router.post(_ENDPOINT).mock(
            return_value=httpx.Response(200, content=b"{not json")
        )
        provider = _provider(_executor(), dim=3)
        try:
            with pytest.raises(ChannelError) as excinfo:
                await provider.embed_query("q")
        finally:
            await provider.aclose()
    assert excinfo.value.code is ErrorCode.EMBEDDING_BAD_RESPONSE
    assert excinfo.value.details["reason"] == "bad_json"
    assert route.call_count == 1


async def test_timeout_maps_to_embedding_timeout() -> None:
    with respx.mock(assert_all_called=False) as router:
        route = router.post(_ENDPOINT).mock(
            side_effect=httpx.ReadTimeout("timed out")
        )
        provider = _provider(_executor(max_attempts=1), dim=3)
        try:
            with pytest.raises(ChannelError) as excinfo:
                await provider.embed_query("q")
        finally:
            await provider.aclose()
    assert excinfo.value.code is ErrorCode.EMBEDDING_TIMEOUT
    assert excinfo.value.details["timeout_ms"] == 5000
    assert route.call_count == 1


async def test_query_and_document_prefixes_applied() -> None:
    query_payload = _body([[1.0]])
    documents_payload = _body([[0.0], [1.0]])
    with respx.mock(assert_all_called=False) as router:
        route = router.post(_ENDPOINT).mock(
            side_effect=[
                httpx.Response(200, json=query_payload),
                httpx.Response(200, json=documents_payload),
            ]
        )
        provider = _provider(
            _executor(),
            dim=0,
            batch_size=2,
            query_prefix="query: ",
            document_prefix="passage: ",
        )
        try:
            await provider.embed_query("alpha")
            await provider.embed_documents(["beta", "gamma"])
        finally:
            await provider.aclose()

    assert _sent_json(route, 0)["input"] == "query: alpha"
    assert _sent_json(route, 1)["input"] == ["passage: beta", "passage: gamma"]


async def test_request_id_reused_within_call() -> None:
    with respx.mock(assert_all_called=False) as router:
        route = router.post(_ENDPOINT).mock(
            side_effect=[
                httpx.Response(200, json=_body([[0.0], [1.0]])),
                httpx.Response(200, json=_body([[2.0]])),
            ]
        )
        provider = _provider(_executor(), dim=0, batch_size=2)
        try:
            await provider.embed_documents(["a", "b", "c"])
        finally:
            await provider.aclose()

    first_id = route.calls[0].request.headers["x-request-id"]
    second_id = route.calls[1].request.headers["x-request-id"]
    assert first_id
    assert first_id == second_id
    assert route.call_count == 2


async def test_auth_header_absent_when_key_empty() -> None:
    with respx.mock(assert_all_called=False) as router:
        route = router.post(_ENDPOINT).mock(
            return_value=httpx.Response(200, json=_body([[1.0, 2.0, 3.0]]))
        )
        provider = _provider(_executor(), dim=3, api_key="")
        try:
            await provider.embed_query("q")
        finally:
            await provider.aclose()

    headers = route.calls[0].request.headers
    assert "authorization" not in headers
    assert headers["user-agent"] == f"mcppaw-qdrant/{__version__}"
    assert headers["x-request-id"]


async def test_bearer_header_when_key_set() -> None:
    with respx.mock(assert_all_called=False) as router:
        route = router.post(_ENDPOINT).mock(
            return_value=httpx.Response(200, json=_body([[1.0, 2.0, 3.0]]))
        )
        provider = _provider(_executor(), dim=3, api_key="placeholder-key")
        try:
            await provider.embed_query("q")
        finally:
            await provider.aclose()

    assert route.calls[0].request.headers["authorization"] == (
        "Bearer placeholder-key"
    )


async def test_send_dimensions_and_max_length_body() -> None:
    with respx.mock(assert_all_called=False) as router:
        route = router.post(_ENDPOINT).mock(
            return_value=httpx.Response(
                200,
                json=_body([[1.0, 2.0, 3.0, 4.0]]),
            )
        )
        provider = _provider(
            _executor(max_attempts=1),
            dim=4,
            send_dimensions=True,
            max_length=128,
            truncation=True,
        )
        try:
            await provider.embed_query("q")
        finally:
            await provider.aclose()

    assert _sent_json(route) == {
        "model": "test-model",
        "input": "q",
        "encoding_format": "float",
        "dimensions": 4,
        "max_length": 128,
        "truncation": True,
    }


async def test_batch_failure_no_partial_results() -> None:
    with respx.mock(assert_all_called=False) as router:
        route = router.post(_ENDPOINT).mock(
            side_effect=[
                httpx.Response(200, json=_body([[0.0], [1.0]])),
                httpx.Response(500, json={"error": "server"}),
            ]
        )
        provider = _provider(
            _executor(max_attempts=1),
            dim=0,
            batch_size=2,
        )
        try:
            with pytest.raises(ChannelError) as excinfo:
                await provider.embed_documents(["a", "b", "c"])
        finally:
            await provider.aclose()

    assert excinfo.value.code is ErrorCode.EMBEDDING_UNAVAILABLE
    assert _sent_json(route, 0)["input"] == ["a", "b"]
    assert _sent_json(route, 1)["input"] == ["c"]
    assert route.call_count == 2


async def test_dim_zero_rejects_empty_vector() -> None:
    payload = {
        "object": "list",
        "model": "test-model",
        "data": [{"index": 0, "embedding": []}],
    }
    with respx.mock(assert_all_called=False) as router:
        route = router.post(_ENDPOINT).mock(
            return_value=httpx.Response(200, json=payload)
        )
        provider = _provider(_executor(), dim=0)
        try:
            with pytest.raises(ChannelError) as excinfo:
                await provider.embed_query("q")
        finally:
            await provider.aclose()

    assert excinfo.value.code is ErrorCode.EMBEDDING_BAD_RESPONSE
    assert route.call_count == 1


async def test_fingerprint_matches_embedding_config() -> None:
    executor = _executor()
    try:
        provider = _provider(
            executor,
            dim=0,
            max_length=64,
            query_prefix="q:",
            document_prefix="d:",
            revision="r1",
            quantization="q8",
            normalize=True,
        )
        fingerprint = provider.fingerprint()
    finally:
        await executor.aclose()

    assert fingerprint.provider == "openai_embeddings"
    assert fingerprint.model == "test-model"
    assert fingerprint.revision == "r1"
    assert fingerprint.quantization == "q8"
    assert fingerprint.dim == 0
    assert fingerprint.normalize is True
    assert fingerprint.query_prefix == "q:"
    assert fingerprint.document_prefix == "d:"
    assert fingerprint.max_length == 64


@pytest.mark.asyncio
async def test_model_field_presence_and_types() -> None:
    from unittest import mock

    for index, (model_value, expected_actual) in enumerate(
        (("", ""), (123, "123"))
    ):
        base = f"http://127.0.0.1:{19031 + index}"
        with respx.mock(assert_all_called=False) as router:
            router.post(f"{base}/v1/embeddings").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "model": model_value,
                        "data": [{"index": 0, "embedding": [1.0, 2.0, 3.0]}],
                    },
                )
            )
            executor = _executor(max_attempts=1)
            provider = _provider(executor, base_url=base)
            try:
                with mock.patch.object(executor, "record_success") as success:
                    with pytest.raises(ModelMismatchError) as excinfo:
                        await provider.embed_query("q")
                    success.assert_not_called()
            finally:
                await provider.aclose()
        assert excinfo.value.details == {
            "role": "embedding",
            "expected": "test-model",
            "actual": expected_actual,
        }

    base = "http://127.0.0.1:19033"
    body = _body([[1.0, 2.0, 3.0]])
    body.pop("model")
    with respx.mock(assert_all_called=False) as router:
        router.post(f"{base}/v1/embeddings").mock(
            return_value=httpx.Response(200, json=body)
        )
        executor = _executor(max_attempts=1)
        provider = _provider(executor, base_url=base)
        try:
            with mock.patch.object(executor, "record_success") as success:
                result = await provider.embed_query("q")
                success.assert_called_once_with("embedding")
        finally:
            await provider.aclose()
    assert result == [1.0, 2.0, 3.0]


@pytest.mark.asyncio
async def test_second_batch_timeout_has_batch_index() -> None:
    base = "http://127.0.0.1:19034"
    with respx.mock(assert_all_called=False) as router:
        router.post(f"{base}/v1/embeddings").mock(
            side_effect=[
                httpx.Response(
                    200,
                    json=_body([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
                ),
                httpx.ReadTimeout("slow"),
            ]
        )
        executor = _executor(max_attempts=1)
        provider = _provider(executor, base_url=base, batch_size=2)
        try:
            with pytest.raises(ChannelError) as excinfo:
                await provider.embed_documents(["a", "b", "c"])
        finally:
            await provider.aclose()
    assert excinfo.value.code is ErrorCode.EMBEDDING_TIMEOUT
    assert excinfo.value.details["batch_index"] == 1
