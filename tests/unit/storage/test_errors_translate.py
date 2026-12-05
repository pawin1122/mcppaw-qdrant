"""Unit tests for Qdrant/HTTP error translation."""

from __future__ import annotations

import asyncio
import logging
import ssl

import httpx
import pytest
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from mcppaw_qdrant.runtime.errors import CompatibilityError, ErrorCode, StorageError
from mcppaw_qdrant.storage.client import QdrantClientHandle
from mcppaw_qdrant.storage.errors import translate_qdrant_error


def _response(status: int, body: bytes = b"") -> UnexpectedResponse:
    return UnexpectedResponse(status, "reason", body, httpx.Headers({}))


def test_qdrant_error_mapping() -> None:
    auth = translate_qdrant_error(_response(401), stage="search")
    assert isinstance(auth, StorageError)
    assert auth.code is ErrorCode.QDRANT_AUTH_FAILED
    assert auth.retryable is False

    missing = translate_qdrant_error(_response(404), stage="manifest", collection="kb")
    assert missing.code is ErrorCode.COLLECTION_NOT_FOUND
    assert missing.details == {"collection": "kb"}

    too_large = translate_qdrant_error(_response(413), stage="upsert")
    assert too_large.code is ErrorCode.QDRANT_REQUEST_TOO_LARGE
    assert too_large.retryable is False

    dimension = translate_qdrant_error(
        _response(400, b"Vector dimension error: expected 4, got 8"),
        stage="search",
    )
    assert dimension.code is ErrorCode.DIMENSION_MISMATCH
    assert dimension.details["source"] == "collection"

    distance = translate_qdrant_error(
        _response(400, b"Wrong input: distance metric mismatch"),
        stage="ensure_collection",
    )
    assert distance.code is ErrorCode.COLLECTION_INCOMPATIBLE
    assert distance.details["field"] == "distance"

    server = translate_qdrant_error(_response(500), stage="scroll")
    assert server.code is ErrorCode.QDRANT_ERROR
    assert server.retryable is True

    other = translate_qdrant_error(_response(422, b"unprocessable"), stage="upsert")
    assert other.code is ErrorCode.QDRANT_ERROR
    assert other.retryable is False

    connection = translate_qdrant_error(
        ResponseHandlingException(httpx.ConnectError("connection refused")),
        stage="probe",
    )
    assert connection.code is ErrorCode.QDRANT_UNAVAILABLE
    assert connection.retryable is True

    unknown = translate_qdrant_error(RuntimeError("boom"), stage="mystery")
    assert unknown.code is ErrorCode.QDRANT_ERROR
    assert unknown.retryable is False
    assert unknown.details["stage"] == "upsert"


def test_auth_tls_timeout_413() -> None:
    tls = translate_qdrant_error(
        ssl.SSLCertVerificationError("certificate verify failed"),
        stage="ensure_collection",
    )
    assert tls.code is ErrorCode.QDRANT_TLS_ERROR
    assert tls.details["reason"] == "certificate_verify_failed"

    timeout = translate_qdrant_error(httpx.ReadTimeout("slow"), stage="search", timeout_ms=5000)
    assert timeout.code is ErrorCode.QDRANT_TIMEOUT
    assert timeout.retryable is True
    assert timeout.details == {"stage": "search", "timeout_ms": 5000}

    too_large = translate_qdrant_error(_response(413), stage="upsert")
    assert too_large.code is ErrorCode.QDRANT_REQUEST_TOO_LARGE

    secret_body = _response(400, b"SECRET-TOKEN-SHOULD-NOT-LEAK")
    hidden = translate_qdrant_error(secret_body, stage="upsert")
    assert "SECRET-TOKEN" not in str(hidden)
    assert all("SECRET-TOKEN" not in str(value) for value in hidden.details.values())

    with pytest.raises(asyncio.CancelledError):
        translate_qdrant_error(asyncio.CancelledError(), stage="upsert")

    existing = StorageError(ErrorCode.QDRANT_ERROR, "already translated", retryable=False)
    assert translate_qdrant_error(existing, stage="upsert") is existing


async def test_execute_404_uses_collection_name() -> None:
    from types import SimpleNamespace
    from typing import Any, cast

    async def _fail() -> None:
        raise _response(404)

    handle = object.__new__(QdrantClientHandle)
    handle._closed = False
    handle._collection = "mcppaw_kb"
    handle._semaphore = asyncio.Semaphore(1)
    handle._logger = logging.getLogger("tests.storage")
    handle._config = cast("Any", SimpleNamespace(qdrant=SimpleNamespace(timeout_ms=5000)))

    with pytest.raises(CompatibilityError) as exc:
        await handle._execute("get_document", _fail, stage="upsert", retry="none")
    assert exc.value.code is ErrorCode.COLLECTION_NOT_FOUND
    assert exc.value.details["collection"] == "mcppaw_kb"
