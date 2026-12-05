"""Cohere/Jina-compatible rerank adapter integration tests."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

import httpx
import pytest
from pydantic import SecretStr

from mcppaw_qdrant.channels.cohere_jina_rerank import CohereJinaRerankProvider
from mcppaw_qdrant.channels.executor import RequestExecutor
from mcppaw_qdrant.config.models import (
    ChannelConfig,
    RerankConfig,
)
from mcppaw_qdrant.runtime.errors import (
    ChannelError,
    ErrorCode,
    ModelMismatchError,
)

_LOGGER = logging.getLogger("test.channels.rerank_adapter")
_BASE = "http://127.0.0.1:19100"
_ENDPOINT = f"{_BASE}/v1/rerank"


@dataclass
class _Call:
    role: str
    url: str
    headers: Mapping[str, str]
    payload: Mapping[str, object]
    timeout_ms: int


class _FakeExecutor:
    def __init__(self, response: httpx.Response) -> None:
        self.response = response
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
        return self.response

    def record_success(self, role: str) -> None:
        self.successes.append(role)

    def record_failure(self, role: str, *, retryable: bool) -> None:
        self.failures.append((role, retryable))

    async def aclose(self) -> None:
        self.closed = True


def _provider(
    fake: _FakeExecutor,
    *,
    base_url: str = _BASE,
    channel_name: str = "rerank-primary",
    rerank_model: str = "rerank-test",
    api_key: str | None = None,
    return_documents: bool = False,
    max_length: int = 0,
) -> CohereJinaRerankProvider:
    channel_values: dict[str, object] = {
        "name": channel_name,
        "base_url": base_url,
        "protocol": "cohere_jina_rerank",
        "capabilities": ["rerank"],
        "rerank_model": rerank_model,
    }
    if api_key is not None:
        channel_values["api_key"] = SecretStr(api_key)
    return CohereJinaRerankProvider(
        channel=ChannelConfig.model_validate(channel_values),
        rerank=RerankConfig.model_validate(
            {
                "model": rerank_model,
                "return_documents": return_documents,
                "max_length": max_length,
            }
        ),
        executor=cast(RequestExecutor, fake),
        logger=_LOGGER,
    )


def _response(
    results: list[dict[str, object]],
    *,
    model: str = "rerank-test",
) -> httpx.Response:
    return httpx.Response(
        200,
        json={"model": model, "results": results},
    )


def _result(index: int, score: float) -> dict[str, object]:
    return {"index": index, "score": score}


def _relevance_result(index: int, score: float) -> dict[str, object]:
    return {"index": index, "relevance_score": score}


async def test_full_coverage_sort_stability() -> None:
    fake = _FakeExecutor(
        _response(
            [
                _result(3, 0.1),
                _result(1, 0.9),
                _result(2, 0.9),
                _result(0, 0.5),
            ]
        )
    )
    provider = _provider(
        fake,
        return_documents=True,
        max_length=64,
    )

    hits = await provider.rerank(
        "what is qdrant",
        ["a", "b", "c", "d"],
        3,
    )

    assert [(hit.index, hit.score) for hit in hits] == [
        (1, 0.9),
        (2, 0.9),
        (0, 0.5),
    ]
    assert all(hit.channel == "rerank-primary" for hit in hits)
    assert all(hit.model == "rerank-test" for hit in hits)
    assert all(hit.fallback_used is False for hit in hits)

    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call.role == "rerank"
    assert call.url == _ENDPOINT
    assert call.payload == {
        "model": "rerank-test",
        "query": "what is qdrant",
        "documents": ["a", "b", "c", "d"],
        "top_n": 4,
        "return_documents": True,
        "max_length": 64,
    }
    assert call.timeout_ms == 8000
    assert fake.successes == ["rerank"]
    assert fake.failures == []


async def test_relevance_score_and_legacy_score_priority() -> None:
    fake = _FakeExecutor(
        _response(
            [
                {"index": 0, "relevance_score": 0.2, "score": 0.9},
                {"index": 1, "relevance_score": 0.8, "score": 0.1},
            ]
        )
    )
    provider = _provider(fake)

    hits = await provider.rerank("q", ["a", "b"], 2)

    assert [(hit.index, hit.score) for hit in hits] == [(1, 0.8), (0, 0.2)]
    assert fake.successes == ["rerank"]
    assert fake.failures == []

    legacy = _FakeExecutor(_response([_relevance_result(0, 0.7)]))
    legacy_hits = await _provider(legacy).rerank("q", ["a"], 1)
    assert [(hit.index, hit.score) for hit in legacy_hits] == [(0, 0.7)]


async def test_rerank_model_mismatch() -> None:
    fake = _FakeExecutor(
        _response(
            [_result(0, 0.5), _result(1, 0.4)],
            model="other-model",
        )
    )
    provider = _provider(fake, rerank_model="rerank-test")

    with pytest.raises(ModelMismatchError) as excinfo:
        await provider.rerank("q", ["a", "b"], 2)

    assert excinfo.value.code is ErrorCode.MODEL_MISMATCH
    assert excinfo.value.details == {
        "role": "rerank",
        "expected": "rerank-test",
        "actual": "other-model",
    }
    assert getattr(excinfo.value, "failure_class", "N") == "N"
    assert fake.failures == [("rerank", False)]
    assert fake.successes == []
    assert len(fake.calls) == 1


async def test_empty_documents_zero_http() -> None:
    fake = _FakeExecutor(_response([_result(0, 1.0)]))
    provider = _provider(fake)

    assert await provider.rerank("q", [], 5) == []
    assert fake.calls == []
    assert fake.successes == []
    assert fake.failures == []


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (httpx.Response(200, content=b"[]"), "bad_json"),
        (
            httpx.Response(200, json={"results": [_result(0, 1.0)]}),
            "count_mismatch",
        ),
        (
            httpx.Response(
                200,
                json={"results": [_result(0, 1.0), _result(0, 0.5)]},
            ),
            "index_mismatch",
        ),
        (
            httpx.Response(
                200,
                content=(
                    b'{"model":"rerank-test","results":'
                    b'[{"index":0,"score":1.0},{"index":1,"score":NaN}]}'
                ),
            ),
            "non_numeric",
        ),
        (
            httpx.Response(
                200,
                json={
                    "results": [
                        {"index": 0},
                        {"index": 1, "score": 0.5},
                    ]
                },
            ),
            "non_numeric",
        ),
        (
            httpx.Response(
                200,
                json={
                    "results": [
                        {"index": 0, "relevance_score": "0.5", "score": 0.9},
                        {"index": 1, "score": 0.5},
                    ]
                },
            ),
            "non_numeric",
        ),
        (
            httpx.Response(
                200,
                json={
                    "results": [
                        {"index": 0, "relevance_score": True, "score": 0.9},
                        {"index": 1, "score": 0.5},
                    ]
                },
            ),
            "non_numeric",
        ),
    ],
)
async def test_bad_rerank_response_reasons(
    response: httpx.Response,
    reason: str,
) -> None:
    fake = _FakeExecutor(response)
    provider = _provider(fake)

    with pytest.raises(ChannelError) as excinfo:
        await provider.rerank("q", ["a", "b"], 2)

    assert excinfo.value.code is ErrorCode.RERANK_BAD_RESPONSE
    assert excinfo.value.details["reason"] == reason
    assert fake.failures == [("rerank", True)]
    assert fake.successes == []
    assert len(fake.calls) == 1


async def test_auth_header_absent_when_key_empty() -> None:
    fake = _FakeExecutor(_response([_result(0, 0.5)]))
    provider = _provider(fake, api_key="")

    await provider.rerank("q", ["a"], 1)

    headers = fake.calls[0].headers
    assert "Authorization" not in headers
    assert headers["Content-Type"] == "application/json"
    assert headers["X-Request-Id"]


async def test_aclose_closes_executor() -> None:
    fake = _FakeExecutor(_response([_result(0, 0.5)]))
    provider = _provider(fake)

    await provider.aclose()

    assert fake.closed is True


@pytest.mark.asyncio
async def test_rerank_model_presence_and_types() -> None:
    for model_value, expected_actual in (("", ""), (123, "123")):
        fake = _FakeExecutor(
            httpx.Response(
                200,
                json={
                    "model": model_value,
                    "results": [_result(0, 1.0)],
                },
            )
        )
        provider = _provider(fake, rerank_model="rerank-test")
        with pytest.raises(ModelMismatchError) as excinfo:
            await provider.rerank("q", ["a"], 1)
        assert excinfo.value.details == {
            "role": "rerank",
            "expected": "rerank-test",
            "actual": expected_actual,
        }
        assert fake.successes == []
        assert fake.failures == [("rerank", False)]
        await provider.aclose()

    fake = _FakeExecutor(
        httpx.Response(200, json={"results": [_result(0, 0.7)]})
    )
    provider = _provider(fake, rerank_model="rerank-test")
    hits = await provider.rerank("q", ["a"], 1)
    assert len(hits) == 1
    assert fake.successes == ["rerank"]
    await provider.aclose()
