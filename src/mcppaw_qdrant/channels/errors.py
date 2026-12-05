"""HTTP/channel error translation and failure classification.

``failure_class`` is an internal attribute on the raised ``ChannelError``:
``R`` = retryable/switchable, ``F`` = bad response / circuit open (switchable
but not replayable), ``N`` = terminal (no retry, no fallback). It is never
serialized into ``details``.
"""

from __future__ import annotations

from typing import Literal

import httpx

from mcppaw_qdrant.domain.fingerprints import JSONValue
from mcppaw_qdrant.runtime.errors import ChannelError, ErrorCode, render_message

FailureClass = Literal["R", "F", "N"]

_BAD_EMBEDDING_REASONS = frozenset(
    {"bad_json", "missing_vectors", "count_mismatch", "index_mismatch", "non_numeric"}
)
_BAD_RERANK_REASONS = frozenset(
    {"bad_json", "count_mismatch", "index_mismatch", "non_numeric"}
)


def _with_failure_class(
    code: ErrorCode,
    message: str,
    *,
    retryable: bool,
    details: dict[str, JSONValue],
    failure_class: FailureClass,
) -> ChannelError:
    error = ChannelError(code, message, retryable=retryable, details=details)
    error.__dict__["failure_class"] = failure_class
    return error


def _unavailable_code(role: str) -> ErrorCode:
    return (
        ErrorCode.EMBEDDING_UNAVAILABLE
        if role == "embedding"
        else ErrorCode.RERANK_UNAVAILABLE
    )


def _timeout_code(role: str) -> ErrorCode:
    return (
        ErrorCode.EMBEDDING_TIMEOUT
        if role == "embedding"
        else ErrorCode.RERANK_TIMEOUT
    )


def _reason_for_status(status: int) -> str:
    if status in (401, 403):
        return "auth"
    if status == 429:
        return "rate_limited"
    if status in (502, 504):
        return "bad_gateway"
    if 500 <= status <= 599:
        return "http_5xx"
    return "unreachable"


def translate_http_error(
    exc: httpx.HTTPError | httpx.Response,
    *,
    role: str,
    stage: str,
    timeout_ms: int | None = None,
    batch_index: int | None = None,
) -> ChannelError:
    """Translate an HTTP failure to the public channel error.

    ``stage`` is accepted for caller symmetry and diagnostics; it is not added
    to ``details`` because it is not in the error whitelist.
    """

    del stage
    if isinstance(exc, (httpx.ConnectTimeout, httpx.PoolTimeout)):
        code = _unavailable_code(role)
        return _with_failure_class(
            code,
            render_message(code),
            retryable=True,
            details={"reason": "unreachable"},
            failure_class="R",
        )

    if isinstance(exc, httpx.TimeoutException):
        code = _timeout_code(role)
        resolved_timeout = int(timeout_ms or 0)
        details: dict[str, JSONValue] = {"timeout_ms": resolved_timeout}
        if role == "embedding" and batch_index is not None:
            details["batch_index"] = batch_index
        return _with_failure_class(
            code,
            render_message(code, timeout_ms=resolved_timeout),
            retryable=True,
            details=details,
            failure_class="R",
        )

    if isinstance(exc, httpx.Response):
        status = exc.status_code
        code = _unavailable_code(role)
        failure: FailureClass = (
            "R" if status == 429 or 500 <= status <= 599 else "N"
        )
        return _with_failure_class(
            code,
            render_message(code),
            retryable=True,
            details={"reason": _reason_for_status(status), "http_status": status},
            failure_class=failure,
        )

    code = _unavailable_code(role)
    return _with_failure_class(
        code,
        render_message(code),
        retryable=True,
        details={"reason": "unreachable"},
        failure_class="R",
    )


def bad_embedding_response(reason: str) -> ChannelError:
    """Build ``EMBEDDING_BAD_RESPONSE`` with an enumerated reason."""

    if reason not in _BAD_EMBEDDING_REASONS:
        reason = "bad_json"
    code = ErrorCode.EMBEDDING_BAD_RESPONSE
    return _with_failure_class(
        code,
        render_message(code, reason=reason),
        retryable=False,
        details={"reason": reason, "source": "embedding_response"},
        failure_class="F",
    )


def bad_rerank_response(reason: str) -> ChannelError:
    """Build ``RERANK_BAD_RESPONSE`` with an enumerated reason."""

    if reason not in _BAD_RERANK_REASONS:
        reason = "bad_json"
    code = ErrorCode.RERANK_BAD_RESPONSE
    return _with_failure_class(
        code,
        render_message(code, reason=reason),
        retryable=False,
        details={"reason": reason},
        failure_class="F",
    )


def circuit_open_error(role: str, retry_after_ms: int) -> ChannelError:
    """Build the circuit-open error used by ``CircuitBreaker``."""

    code = ErrorCode.CHANNEL_CIRCUIT_OPEN
    return _with_failure_class(
        code,
        render_message(
            code,
            role=role,
            retry_after_ms=retry_after_ms,
        ),
        retryable=True,
        details={"role": role, "retry_after_ms": retry_after_ms},
        failure_class="F",
    )
