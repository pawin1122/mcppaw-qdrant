"""Channel HTTP error mapping tests."""

from __future__ import annotations

import httpx

from mcppaw_qdrant.channels.errors import (
    bad_embedding_response,
    bad_rerank_response,
    circuit_open_error,
    translate_http_error,
)
from mcppaw_qdrant.runtime.errors import ErrorCode

_REQUEST = httpx.Request("POST", "http://127.0.0.1:8080/v1/embeddings")


def _response(status: int) -> httpx.Response:
    return httpx.Response(status, request=_REQUEST)


def _class(error: object) -> str:
    return getattr(error, "failure_class", "N")


def test_http_error_mapping() -> None:
    connect = translate_http_error(
        httpx.ConnectError("boom"),
        role="embedding",
        stage="request",
    )
    assert connect.code is ErrorCode.EMBEDDING_UNAVAILABLE
    assert connect.details["reason"] == "unreachable"
    assert _class(connect) == "R"

    timeout = translate_http_error(
        httpx.ReadTimeout("slow"),
        role="embedding",
        stage="request",
        timeout_ms=5000,
        batch_index=2,
    )
    assert timeout.code is ErrorCode.EMBEDDING_TIMEOUT
    assert timeout.details["timeout_ms"] == 5000
    assert timeout.details["batch_index"] == 2
    assert _class(timeout) == "R"

    for timeout_type in (httpx.ConnectTimeout, httpx.PoolTimeout):
        unavailable = translate_http_error(
            timeout_type("connect/pool"),
            role="embedding",
            stage="request",
            timeout_ms=5000,
        )
        assert unavailable.code is ErrorCode.EMBEDDING_UNAVAILABLE
        assert unavailable.details["reason"] == "unreachable"
        assert _class(unavailable) == "R"

    rerank_pool = translate_http_error(
        httpx.PoolTimeout("pool"),
        role="rerank",
        stage="request",
        timeout_ms=8000,
    )
    assert rerank_pool.code is ErrorCode.RERANK_UNAVAILABLE

    for status, reason, failure in (
        (401, "auth", "N"),
        (403, "auth", "N"),
        (404, "unreachable", "N"),
        (422, "unreachable", "N"),
        (429, "rate_limited", "R"),
        (500, "http_5xx", "R"),
        (502, "bad_gateway", "R"),
        (503, "http_5xx", "R"),
    ):
        error = translate_http_error(
            _response(status),
            role="embedding",
            stage="request",
        )
        assert error.code is ErrorCode.EMBEDDING_UNAVAILABLE
        assert error.details["reason"] == reason
        assert error.details["http_status"] == status
        assert _class(error) == failure

    rerank = translate_http_error(
        _response(503),
        role="rerank",
        stage="request",
    )
    assert rerank.code is ErrorCode.RERANK_UNAVAILABLE
    assert rerank.details["reason"] == "http_5xx"

    rerank_timeout = translate_http_error(
        httpx.ReadTimeout("slow"),
        role="rerank",
        stage="request",
        timeout_ms=8000,
    )
    assert rerank_timeout.code is ErrorCode.RERANK_TIMEOUT
    assert rerank_timeout.details["timeout_ms"] == 8000


def test_bad_response_and_circuit_errors() -> None:
    embedding = bad_embedding_response("index_mismatch")
    assert embedding.code is ErrorCode.EMBEDDING_BAD_RESPONSE
    assert embedding.details["reason"] == "index_mismatch"
    assert _class(embedding) == "F"

    rerank = bad_rerank_response("non_numeric")
    assert rerank.code is ErrorCode.RERANK_BAD_RESPONSE
    assert rerank.details["reason"] == "non_numeric"
    assert _class(rerank) == "F"

    circuit = circuit_open_error("embedding", 1200)
    assert circuit.code is ErrorCode.CHANNEL_CIRCUIT_OPEN
    assert circuit.details == {"role": "embedding", "retry_after_ms": 1200}
    assert _class(circuit) == "F"
