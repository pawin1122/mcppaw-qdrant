"""Qdrant/HTTP exception translation.

This module is the only place in ``storage/`` that classifies Qdrant and HTTP
exceptions. Raw response bodies never enter messages or details.
"""

from __future__ import annotations

import asyncio
import re
import socket
import ssl

from mcppaw_qdrant.runtime.errors import (
    CompatibilityError,
    ErrorCode,
    McpawError,
    StorageError,
    render_message,
)

_VALID_STAGES = frozenset(
    {"ensure_collection", "manifest", "upsert", "search", "scroll", "count", "delete"}
)
_DIMENSION_MARKERS = ("dimension", "vector dimension", "does not match", "size mismatch")
_DISTANCE_MARKERS = ("distance",)
_VECTOR_NAME_MARKERS = ("vector name", "not existing vector", "named vector")
_TIMEOUT_NAMES = frozenset(
    {"TimeoutException", "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout"}
)
_CONNECTION_NAMES = frozenset(
    {
        "ConnectError",
        "NetworkError",
        "ReadError",
        "WriteError",
        "RemoteProtocolError",
        "ConnectionError",
        "gaierror",
    }
)


def _iter_causes(exc: BaseException) -> list[BaseException]:
    seen: set[int] = set()
    current: BaseException | None = exc
    causes: list[BaseException] = []
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        causes.append(current)
        nxt = getattr(current, "__cause__", None)
        if not isinstance(nxt, BaseException):
            nxt = getattr(current, "source", None)
        if not isinstance(nxt, BaseException):
            nxt = getattr(current, "__context__", None)
        current = nxt if isinstance(nxt, BaseException) else None
    return causes


def _status_code(exc: BaseException) -> int | None:
    value = getattr(exc, "status_code", None)
    return value if isinstance(value, int) else None


def _body_text(exc: BaseException) -> str:
    content = getattr(exc, "content", None)
    if isinstance(content, bytes):
        return content.decode("utf-8", errors="ignore").lower()
    if isinstance(content, str):
        return content.lower()
    return ""


def _cause(exc: BaseException) -> Exception | None:
    return exc if isinstance(exc, Exception) else None


def _numbers(text: str) -> tuple[int, int]:
    values = [int(item) for item in re.findall(r"\d+", text)]
    if len(values) >= 2:
        return values[0], values[1]
    if values:
        return values[0], 0
    return 0, 0


def _tls_reason(causes: list[BaseException]) -> str | None:
    for cause in causes:
        if isinstance(cause, ssl.SSLCertVerificationError):
            text = str(cause).lower()
            if "hostname" in text:
                return "hostname_mismatch"
            return "certificate_verify_failed"
        if isinstance(cause, (ssl.SSLError, ssl.CertificateError)):
            return "unknown"
        if type(cause).__name__ == "ConnectError":
            text = str(cause).lower()
            if "certificate" in text or "ssl" in text:
                return "certificate_verify_failed"
    return None


def _is_timeout(causes: list[BaseException]) -> bool:
    return any(
        isinstance(cause, (asyncio.TimeoutError, TimeoutError))
        or type(cause).__name__ in _TIMEOUT_NAMES
        for cause in causes
    )


def _is_connection(causes: list[BaseException]) -> bool:
    return any(
        isinstance(cause, (ConnectionError, socket.gaierror))
        or type(cause).__name__ in _CONNECTION_NAMES
        for cause in causes
    )


def translate_qdrant_error(
    exc: BaseException,
    *,
    stage: str,
    timeout_ms: int | None = None,
    collection: str | None = None,
) -> McpawError:
    """Translate a Qdrant/HTTP exception into a public storage error."""

    if isinstance(exc, asyncio.CancelledError):
        raise exc
    if isinstance(exc, McpawError):
        return exc

    normalized = stage if stage in _VALID_STAGES else "upsert"
    causes = _iter_causes(exc)

    tls_reason = _tls_reason(causes)
    if tls_reason is not None:
        return StorageError(
            ErrorCode.QDRANT_TLS_ERROR,
            render_message(ErrorCode.QDRANT_TLS_ERROR),
            retryable=False,
            details={"reason": tls_reason},
            cause=_cause(exc),
        )

    if _is_timeout(causes):
        timeout_value = timeout_ms if timeout_ms is not None else 0
        return StorageError(
            ErrorCode.QDRANT_TIMEOUT,
            render_message(ErrorCode.QDRANT_TIMEOUT, timeout_ms=timeout_value),
            retryable=True,
            details={"stage": normalized, "timeout_ms": timeout_value},
            cause=_cause(exc),
        )

    status = _status_code(exc)
    if status is None:
        for cause in causes:
            status = _status_code(cause)
            if status is not None:
                break

    if status is not None:
        if status in (401, 403):
            return StorageError(
                ErrorCode.QDRANT_AUTH_FAILED,
                render_message(ErrorCode.QDRANT_AUTH_FAILED),
                retryable=False,
                details={"http_status": status},
                cause=_cause(exc),
            )
        if status == 404:
            name = collection or "unknown"
            return CompatibilityError(
                ErrorCode.COLLECTION_NOT_FOUND,
                render_message(ErrorCode.COLLECTION_NOT_FOUND, collection=name),
                details={"collection": name},
                cause=_cause(exc),
            )
        if status == 413:
            return StorageError(
                ErrorCode.QDRANT_REQUEST_TOO_LARGE,
                render_message(ErrorCode.QDRANT_REQUEST_TOO_LARGE),
                retryable=False,
                details={},
                cause=_cause(exc),
            )
        if status == 400:
            text = _body_text(exc)
            if any(marker in text for marker in _DIMENSION_MARKERS):
                expected, actual = _numbers(text)
                return CompatibilityError(
                    ErrorCode.DIMENSION_MISMATCH,
                    render_message(
                        ErrorCode.DIMENSION_MISMATCH,
                        expected=expected,
                        actual=actual,
                    ),
                    details={
                        "expected": expected,
                        "actual": actual,
                        "source": "collection",
                    },
                    cause=_cause(exc),
                )
            if any(marker in text for marker in _DISTANCE_MARKERS):
                field = "distance"
            elif any(marker in text for marker in _VECTOR_NAME_MARKERS):
                field = "vector_name"
            else:
                field = None
            if field is not None:
                return CompatibilityError(
                    ErrorCode.COLLECTION_INCOMPATIBLE,
                    render_message(ErrorCode.COLLECTION_INCOMPATIBLE, field=field),
                    details={"field": field},
                    cause=_cause(exc),
                )
            return StorageError(
                ErrorCode.QDRANT_ERROR,
                render_message(
                    ErrorCode.QDRANT_ERROR,
                    stage=normalized,
                    http_status=status,
                ),
                retryable=False,
                details={"stage": normalized, "http_status": status},
                cause=_cause(exc),
            )
        if 500 <= status <= 599:
            return StorageError(
                ErrorCode.QDRANT_ERROR,
                render_message(
                    ErrorCode.QDRANT_ERROR,
                    stage=normalized,
                    http_status=status,
                ),
                retryable=True,
                details={"stage": normalized, "http_status": status},
                cause=_cause(exc),
            )
        return StorageError(
            ErrorCode.QDRANT_ERROR,
            render_message(
                ErrorCode.QDRANT_ERROR,
                stage=normalized,
                http_status=status,
            ),
            retryable=False,
            details={"stage": normalized, "http_status": status},
            cause=_cause(exc),
        )

    if _is_connection(causes):
        return StorageError(
            ErrorCode.QDRANT_UNAVAILABLE,
            render_message(ErrorCode.QDRANT_UNAVAILABLE),
            retryable=True,
            details={"service": "qdrant"},
            cause=_cause(exc),
        )

    return StorageError(
        ErrorCode.QDRANT_ERROR,
        render_message(ErrorCode.QDRANT_ERROR, stage=normalized, http_status=None),
        retryable=False,
        details={"stage": normalized},
        cause=_cause(exc),
    )
