"""Unit tests for the frozen domain constants."""

from __future__ import annotations

import uuid

from mcppaw_qdrant.domain import constants

EXPECTED_VALUES: dict[str, object] = {
    "SCHEMA_VERSION": 1,
    "PAYLOAD_INDEX_VERSION": 1,
    "CHUNKER_VERSION": 1,
    "CHUNKER_ALGORITHM": "mcppaw-chunker",
    "TEXT_NORMALIZATION_ID": "utf8-nobom-crlf2lf",
    "MANIFEST_POINT_ID": "00000000-0000-4000-8000-000000000001",
    "MAX_CHUNKS_PER_DOCUMENT": 10_000,
    "LIST_TIE_HARD_LIMIT": 100_000,
    "CURSOR_MAX_CHARS": 4_096,
    "UPLOAD_DEFAULT_LIMIT_BYTES": 1_048_576,
    "UPLOAD_HARD_LIMIT_BYTES": 8_388_608,
    "MCP_HTTP_MAX_BODY_BYTES": 25_165_824,
    "QDRANT_MAX_REQUEST_BYTES": 29_360_128,
}

EXPECTED_UUIDS: dict[str, str] = {
    "PROJECT_NS_ROOT": "32c669df-2da1-522a-a225-195d626ab6bb",
    "PROJECT_DOC_NS": "189f27b5-8888-57d0-9cee-156d3c51c12f",
    "PROJECT_CHUNK_NS": "fff25798-878c-58db-abdc-fbe60630de59",
    "PROJECT_INSTANCE_NS": "3a3fc6fe-ddab-5292-9d08-6bdbc7950989",
}


def test_frozen_constants() -> None:
    exported = {name for name in dir(constants) if name.isupper()}
    assert exported == set(EXPECTED_VALUES) | set(EXPECTED_UUIDS)

    for name, value in EXPECTED_VALUES.items():
        assert getattr(constants, name) == value, name

    for name, text in EXPECTED_UUIDS.items():
        value = getattr(constants, name)
        assert isinstance(value, uuid.UUID), name
        assert str(value) == text, name
        assert value.bytes == uuid.UUID(text).bytes, name

    assert constants.SCHEMA_VERSION == 1
    assert constants.PAYLOAD_INDEX_VERSION == 1
    assert constants.CHUNKER_VERSION == 1
