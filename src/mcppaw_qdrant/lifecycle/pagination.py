"""Read/download cursor codec and UTF-8 page slicing."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re
import uuid
from datetime import UTC, datetime
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict

from mcppaw_qdrant.domain.constants import CURSOR_MAX_CHARS
from mcppaw_qdrant.domain.dto import ListCursor
from mcppaw_qdrant.domain.fingerprints import JSONValue, canonical_json
from mcppaw_qdrant.domain.models import _UtcDatetime
from mcppaw_qdrant.lifecycle.dto import PageSlice
from mcppaw_qdrant.runtime.clock import Clock
from mcppaw_qdrant.runtime.errors import InvalidCursorError

_FROZEN = ConfigDict(frozen=True, extra="forbid")
_CURSOR_VERSION = 1
_CURSOR_PREFIX = b"mcppaw-cursor/v1\x00"
_CHARSET_RE = re.compile(r"[A-Za-z0-9_-]+")
_TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$")
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_READ_FIELDS = frozenset(
    {
        "v",
        "op",
        "collection",
        "document_id",
        "offset",
        "page_no",
        "total",
        "content_hash",
        "page_size",
        "iat",
    }
)
_READ_PAGE_MIN = 4096
_READ_PAGE_MAX = 262144
_LIST_FIELDS = frozenset(
    {
        "v",
        "op",
        "collection",
        "after_created_at",
        "after_document_id",
        "iat",
    }
)


class ReadCursor(BaseModel):
    """Opaque read/download continuation payload."""

    model_config = _FROZEN

    v: int
    op: Literal["read", "download"]
    collection: str
    document_id: str
    offset: int
    page_no: int
    total: int
    content_hash: str
    page_size: int
    iat: _UtcDatetime


class CursorCodec:
    """The single cursor encode/decode point for read/download."""

    def __init__(self, *, collection: str, clock: Clock) -> None:
        self._collection = collection
        self._clock = clock

    def encode_read(self, cursor: ReadCursor) -> str:
        payload: dict[str, JSONValue] = {
            "v": cursor.v,
            "op": cursor.op,
            "collection": cursor.collection,
            "document_id": cursor.document_id,
            "offset": cursor.offset,
            "page_no": cursor.page_no,
            "total": cursor.total,
            "content_hash": cursor.content_hash,
            "page_size": cursor.page_size,
            "iat": _format_time(cursor.iat),
        }
        return self._encode_payload(payload)

    def encode_list(self, cursor: ListCursor) -> str:
        payload: dict[str, JSONValue] = {
            "v": _CURSOR_VERSION,
            "op": "list",
            "collection": self._collection,
            "after_created_at": _format_time(cursor.created_at),
            "after_document_id": cursor.document_id,
            "iat": _format_time(self._clock.now_utc()),
        }
        return self._encode_payload(payload)

    def _encode_payload(self, payload: dict[str, JSONValue]) -> str:
        payload_json = canonical_json(payload)
        checksum = hashlib.sha256(_CURSOR_PREFIX + payload_json).hexdigest()[:16].encode("ascii")
        raw = payload_json + b"." + checksum
        encoded = base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")
        if len(encoded) > CURSOR_MAX_CHARS:
            raise ValueError("cursor exceeds CURSOR_MAX_CHARS")
        return encoded

    def _decode_payload(self, cursor: str) -> dict[str, JSONValue]:
        if not isinstance(cursor, str) or not cursor or len(cursor) > CURSOR_MAX_CHARS:
            raise InvalidCursorError(reason="malformed")
        if _CHARSET_RE.fullmatch(cursor) is None:
            raise InvalidCursorError(reason="malformed")
        padding = "=" * ((4 - len(cursor) % 4) % 4)
        try:
            raw = base64.urlsafe_b64decode((cursor + padding).encode("ascii"))
        except (ValueError, binascii.Error, UnicodeEncodeError) as exc:
            raise InvalidCursorError(reason="malformed") from exc
        payload_json, separator, checksum = raw.rpartition(b".")
        if not separator or len(checksum) != 16:
            raise InvalidCursorError(reason="malformed")
        expected = hashlib.sha256(_CURSOR_PREFIX + payload_json).hexdigest()[:16].encode("ascii")
        if not hmac.compare_digest(checksum, expected):
            raise InvalidCursorError(reason="checksum_mismatch")
        try:
            payload = json.loads(payload_json.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise InvalidCursorError(reason="malformed") from exc
        if not isinstance(payload, dict):
            raise InvalidCursorError(reason="malformed")
        return payload

    def decode_read(self, cursor: str, *, expected_document_id: str | None = None) -> ReadCursor:
        payload = self._decode_payload(cursor)
        if set(payload) != _READ_FIELDS:
            raise InvalidCursorError(reason="malformed")

        version = _int_value(payload["v"])
        if version is None:
            raise InvalidCursorError(reason="malformed")
        if version != _CURSOR_VERSION:
            raise InvalidCursorError(reason="version_unsupported")

        op = payload["op"]
        if not isinstance(op, str):
            raise InvalidCursorError(reason="malformed")
        if op not in {"read", "download"}:
            raise InvalidCursorError(reason="op_mismatch", expected_op=None)
        collection = payload["collection"]
        if not isinstance(collection, str):
            raise InvalidCursorError(reason="malformed")
        if collection != self._collection:
            raise InvalidCursorError(reason="collection_mismatch")
        document_id = payload["document_id"]
        if not isinstance(document_id, str) or not _is_canonical_uuid(document_id):
            raise InvalidCursorError(reason="malformed")
        if expected_document_id is not None and document_id != expected_document_id:
            raise InvalidCursorError(reason="malformed")

        offset = _int_value(payload["offset"])
        page_no = _int_value(payload["page_no"])
        total = _int_value(payload["total"])
        page_size = _int_value(payload["page_size"])
        if (
            offset is None
            or page_no is None
            or total is None
            or page_size is None
            or page_no < 1
            or total <= 0
            or not _READ_PAGE_MIN <= page_size <= _READ_PAGE_MAX
        ):
            raise InvalidCursorError(reason="malformed")
        if offset < 0 or offset > total:
            raise InvalidCursorError(reason="offset_out_of_range")

        content_hash = payload["content_hash"]
        if not isinstance(content_hash, str) or _HASH_RE.fullmatch(content_hash) is None:
            raise InvalidCursorError(reason="malformed")
        iat_value = payload["iat"]
        if not isinstance(iat_value, str):
            raise InvalidCursorError(reason="malformed")
        iat = _parse_time(iat_value)
        if iat is None:
            raise InvalidCursorError(reason="malformed")
        return ReadCursor(
            v=version,
            op=cast('Literal["read", "download"]', op),
            collection=collection,
            document_id=document_id,
            offset=offset,
            page_no=page_no,
            total=total,
            content_hash=content_hash,
            page_size=page_size,
            iat=iat,
        )

    def decode_list(self, cursor: str) -> ListCursor:
        payload = self._decode_payload(cursor)
        if set(payload) != _LIST_FIELDS:
            raise InvalidCursorError(reason="malformed")
        version = _int_value(payload["v"])
        if version is None:
            raise InvalidCursorError(reason="malformed")
        if version != _CURSOR_VERSION:
            raise InvalidCursorError(reason="version_unsupported")
        op = payload["op"]
        if not isinstance(op, str):
            raise InvalidCursorError(reason="malformed")
        if op != "list":
            raise InvalidCursorError(reason="op_mismatch", expected_op="list")
        collection = payload["collection"]
        if not isinstance(collection, str):
            raise InvalidCursorError(reason="malformed")
        if collection != self._collection:
            raise InvalidCursorError(reason="collection_mismatch")
        after_created_at = payload["after_created_at"]
        if not isinstance(after_created_at, str):
            raise InvalidCursorError(reason="malformed")
        created_at = _parse_time(after_created_at)
        if created_at is None:
            raise InvalidCursorError(reason="malformed")
        after_document_id = payload["after_document_id"]
        if not isinstance(after_document_id, str) or not _is_canonical_uuid(after_document_id):
            raise InvalidCursorError(reason="malformed")
        iat_value = payload["iat"]
        if not isinstance(iat_value, str) or _parse_time(iat_value) is None:
            raise InvalidCursorError(reason="malformed")
        return ListCursor(created_at=created_at, document_id=after_document_id)


def _int_value(value: JSONValue) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _is_canonical_uuid(value: str) -> bool:
    if len(value) != 36:
        return False
    try:
        return str(uuid.UUID(value)) == value
    except ValueError:
        return False


def _format_time(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("cursor iat must be timezone-aware")
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _parse_time(value: str) -> datetime | None:
    if _TIME_RE.fullmatch(value) is None:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=UTC)
    except ValueError:
        return None


def slice_page(text: str, *, offset: int, page_bytes: int) -> PageSlice:
    """Slice by UTF-8 byte budget without splitting a code point."""

    if not 0 <= offset <= len(text):
        raise InvalidCursorError(reason="offset_out_of_range")
    if page_bytes <= 0:
        raise ValueError("page_bytes must be positive")
    budget = page_bytes
    end = offset
    while end < len(text):
        size = len(text[end].encode("utf-8"))
        if size > budget:
            break
        budget -= size
        end += 1
    return PageSlice(
        content=text[offset:end],
        next_offset=end if end < len(text) else None,
        page_bytes=page_bytes - budget,
    )


__all__ = ["CursorCodec", "ReadCursor", "slice_page"]
