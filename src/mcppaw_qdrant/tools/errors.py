"""Error-to-ErrorBody mapping."""

from __future__ import annotations

import math
from typing import Final

from pydantic import ValidationError

from mcppaw_qdrant.domain.fingerprints import JSONValue
from mcppaw_qdrant.runtime.errors import (
    ALLOWED_DETAIL_KEYS,
    ErrorCode,
    InternalError,
    InvalidArgumentError,
    McpawError,
)
from mcppaw_qdrant.runtime.logging import get_logger
from mcppaw_qdrant.runtime.redact import Redactor
from mcppaw_qdrant.tools.schemas import ErrorBody

_LOGGER = get_logger("tools.errors")
_MAX_DETAIL_ARRAY_ITEMS: Final[int] = 8

_VALIDATION_REASONS: Final[dict[str, str]] = {
    "string_too_short": "长度不足",
    "missing": "缺少必填字段",
    "extra_forbidden": "不支持的字段",
    "int_parsing": "应为整数",
}
_DEFAULT_VALIDATION_REASON: Final[str] = "格式无效"


class _Omit:
    """Sentinel for details values that must be dropped."""


_OMIT = _Omit()


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "…"


def _warn_detail_dropped(*, key: str, reason: str) -> None:
    _LOGGER.warning(
        "error detail dropped",
        extra={"detail_key": key, "reason": reason},
    )


def _sanitize_scalar(
    value: JSONValue,
    *,
    redactor: Redactor,
    max_detail_chars: int,
) -> JSONValue | _Omit:
    if value is None:
        return _OMIT
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else _OMIT
    if isinstance(value, str):
        cleaned = _truncate(redactor.redact_text(value), max_detail_chars)
        return cleaned if cleaned else _OMIT
    return _OMIT


def _sanitize_value(
    value: JSONValue,
    *,
    key: str,
    redactor: Redactor,
    max_detail_chars: int,
) -> JSONValue | _Omit:
    if isinstance(value, list):
        if len(value) > _MAX_DETAIL_ARRAY_ITEMS:
            _warn_detail_dropped(key=key, reason="array_too_long")
            return _OMIT
        items: list[JSONValue] = []
        for item in value:
            if isinstance(item, (list, dict)):
                _warn_detail_dropped(key=key, reason="array_not_flat")
                return _OMIT
            cleaned_item = _sanitize_scalar(
                item,
                redactor=redactor,
                max_detail_chars=max_detail_chars,
            )
            if not isinstance(cleaned_item, _Omit):
                items.append(cleaned_item)
        return items
    return _sanitize_scalar(
        value,
        redactor=redactor,
        max_detail_chars=max_detail_chars,
    )


def _filter_details(
    *,
    code: ErrorCode,
    details: dict[str, JSONValue],
    redactor: Redactor,
    max_detail_chars: int,
) -> dict[str, JSONValue]:
    if code is ErrorCode.EMPTY_CONTENT:
        return {}
    allowed = ALLOWED_DETAIL_KEYS[code]
    filtered: dict[str, JSONValue] = {}
    for key in sorted(allowed):
        if key not in details:
            continue
        value = details[key]
        if value is None:
            if code is ErrorCode.CONFLICT and key == "state":
                filtered[key] = None
            continue
        cleaned = _sanitize_value(
            value,
            key=key,
            redactor=redactor,
            max_detail_chars=max_detail_chars,
        )
        if not isinstance(cleaned, _Omit):
            filtered[key] = cleaned
    return filtered


def _internal_from(exc: McpawError, *, redactor: Redactor) -> ErrorBody:
    raw_request_id = exc.details.get("request_id")
    request_id = raw_request_id if isinstance(raw_request_id, str) else "unknown"
    internal = InternalError(request_id=request_id)
    return ErrorBody(
        code=ErrorCode.INTERNAL_ERROR,
        message=redactor.redact_text(internal.message),
        retryable=False,
        details={"request_id": request_id},
    )


def map_error(
    exc: McpawError,
    *,
    redactor: Redactor,
    max_detail_chars: int,
    ctx: object | None = None,
) -> ErrorBody:
    """Map a business exception to the frozen ErrorBody shape.

    ``ctx`` is reserved for the tool call context; it is not needed by the
    contract layer and is accepted now so handlers can pass it unchanged.
    """

    del ctx
    if exc.code not in ALLOWED_DETAIL_KEYS:
        return _internal_from(exc, redactor=redactor)
    return ErrorBody(
        code=exc.code,
        message=redactor.redact_text(exc.message),
        retryable=exc.retryable,
        details=_filter_details(
            code=exc.code,
            details=exc.details,
            redactor=redactor,
            max_detail_chars=max_detail_chars,
        ),
    )


def _validation_to_error(ve: ValidationError) -> InvalidArgumentError:
    """Translate the first Pydantic validation error to INVALID_ARGUMENT."""

    first = ve.errors()[0]
    loc = first.get("loc", ())
    field = str(loc[-1]) if loc else None
    reason = _VALIDATION_REASONS.get(first.get("type", ""), _DEFAULT_VALIDATION_REASON)
    return InvalidArgumentError(reason=reason, field=field)
