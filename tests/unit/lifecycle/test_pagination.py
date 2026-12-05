"""Cursor codec and UTF-8 page-slice boundary tests."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from mcppaw_qdrant.config.collection import resolve_collection
from mcppaw_qdrant.lifecycle.pagination import CursorCodec, ReadCursor, slice_page
from mcppaw_qdrant.runtime.errors import ErrorCode, InvalidCursorError
from tests.unit.lifecycle.conftest import UploadHarness

_DOC_ID = "189f27b5-8888-57d0-9cee-156d3c51c12f"
_HASH = "a" * 64
_NOW = datetime(2026, 12, 1, 9, 30, 0, 123456, tzinfo=UTC)


def _cursor(**overrides: object) -> ReadCursor:
    values = {
        "v": 1,
        "op": "read",
        "collection": "团队知识库",
        "document_id": _DOC_ID,
        "offset": 10,
        "page_no": 2,
        "total": 100,
        "content_hash": _HASH,
        "page_size": 4096,
        "iat": _NOW,
    }
    values.update(overrides)
    return ReadCursor.model_validate(values)


def _collection(harness: UploadHarness) -> str:
    return resolve_collection(
        knowledge_base_name=harness.config.knowledge_base.name,
        override=harness.config.qdrant.collection,
    )


def _codec(harness: UploadHarness, collection: str | None = None) -> CursorCodec:
    return CursorCodec(
        collection=collection or _collection(harness),
        clock=harness.clock,
    )


def test_read_cursor_round_trip(harness: UploadHarness) -> None:
    codec = _codec(harness)
    cursor = _cursor(collection=_collection(harness))
    encoded = codec.encode_read(cursor)
    decoded = codec.decode_read(encoded)
    assert decoded.model_dump() == cursor.model_dump()
    assert len(encoded) <= 4096


def test_cursor_collection_mismatch(harness: UploadHarness) -> None:
    encoded = _codec(harness, "other").encode_read(_cursor(collection="other"))
    with pytest.raises(InvalidCursorError) as exc:
        _codec(harness).decode_read(encoded)
    assert exc.value.code is ErrorCode.INVALID_CURSOR
    assert exc.value.details["reason"] == "collection_mismatch"


def test_cursor_checksum_tamper(harness: UploadHarness) -> None:
    encoded = _codec(harness).encode_read(_cursor(collection=_collection(harness)))
    last = encoded[-1]
    tampered = encoded[:-1] + ("A" if last != "A" else "B")
    with pytest.raises(InvalidCursorError) as exc:
        _codec(harness).decode_read(tampered)
    assert exc.value.details["reason"] == "checksum_mismatch"


@pytest.mark.parametrize("value", ["", "!!!", "a", "not_a_cursor"])
def test_cursor_malformed(harness: UploadHarness, value: str) -> None:
    with pytest.raises(InvalidCursorError) as exc:
        _codec(harness).decode_read(value)
    assert exc.value.details["reason"] == "malformed"


def test_cursor_version_and_expected_document(harness: UploadHarness) -> None:
    codec = _codec(harness)
    versioned = codec.encode_read(_cursor(collection=_collection(harness), v=2))
    with pytest.raises(InvalidCursorError) as exc:
        codec.decode_read(versioned)
    assert exc.value.details["reason"] == "version_unsupported"

    encoded = codec.encode_read(_cursor(collection=_collection(harness)))
    with pytest.raises(InvalidCursorError) as mismatch:
        codec.decode_read(encoded, expected_document_id=_DOC_ID.replace("1", "2"))
    assert mismatch.value.details["reason"] == "malformed"


def test_cursor_offset_out_of_range(harness: UploadHarness) -> None:
    encoded = _codec(harness).encode_read(
        _cursor(collection=_collection(harness), offset=101, total=100)
    )
    with pytest.raises(InvalidCursorError) as exc:
        _codec(harness).decode_read(encoded)
    assert exc.value.details["reason"] == "offset_out_of_range"

    negative = _codec(harness).encode_read(
        _cursor(collection=_collection(harness), offset=-1, total=100)
    )
    with pytest.raises(InvalidCursorError) as negative_exc:
        _codec(harness).decode_read(negative)
    assert negative_exc.value.details["reason"] == "offset_out_of_range"

    zero_total = _codec(harness).encode_read(
        _cursor(collection=_collection(harness), offset=0, total=0)
    )
    with pytest.raises(InvalidCursorError) as zero_exc:
        _codec(harness).decode_read(zero_total)
    assert zero_exc.value.details["reason"] == "malformed"


def test_slice_page_utf8_boundary() -> None:
    text = "A中B"
    first = slice_page(text, offset=1, page_bytes=3)
    assert first.content == "中"
    assert first.page_bytes == 3
    assert first.next_offset == 2
    second = slice_page(text, offset=2, page_bytes=3)
    assert second.content == "B"
    assert second.next_offset is None
    assert second.page_bytes == 1


def test_slice_page_64k_256k_budgets() -> None:
    text = "x" * 300_000
    first = slice_page(text, offset=0, page_bytes=65_536)
    assert first.content == "x" * 65_536
    assert first.page_bytes == 65_536
    assert first.next_offset == 65_536
    whole = slice_page(text, offset=0, page_bytes=262_144)
    assert whole.content == "x" * 262_144
    assert whole.page_bytes == 262_144
    assert whole.next_offset == 262_144


def test_slice_page_end_and_invalid_offset() -> None:
    end = slice_page("abc", offset=3, page_bytes=4096)
    assert end.content == ""
    assert end.next_offset is None
    assert end.page_bytes == 0
    with pytest.raises(InvalidCursorError) as exc:
        slice_page("abc", offset=4, page_bytes=4096)
    assert exc.value.details["reason"] == "offset_out_of_range"
