"""Tests for deterministic IDs and content hashes."""

from __future__ import annotations

import typing
import uuid

import pytest

from mcppaw_qdrant.domain.constants import MAX_CHUNKS_PER_DOCUMENT
from mcppaw_qdrant.domain.ids import (
    canonical_uuid,
    chunk_point_id,
    content_hash,
    document_id_for,
    instance_id_for,
    uuid5_str,
)

CONTENT_HASH_EXAMPLE = (
    "20a195341c159cdeb95499f5cc75e141bd3e9d3ab814928f45b7cb4d1f383aa5"
)
CONTENT_HASH_LINE_ENDINGS = (
    "068a3759f4a47340010652b34cbd2f71658f8b2acb48efb514c9bb9408413fdf"
)
DOCUMENT_ID_EXAMPLE = "04e44108-b914-51bd-9a12-f1ed5260aac5"
CHUNK_POINT_ID_0 = "17369c8d-b867-5d50-8010-0f7e14fe515a"
CHUNK_POINT_ID_1 = "03029ecc-af91-543d-925a-d90f512cd82c"


def test_content_hash_fixed_vectors() -> None:
    assert content_hash("会议结论\n第二行") == CONTENT_HASH_EXAMPLE
    assert content_hash("A\nB\rC") == CONTENT_HASH_LINE_ENDINGS


def test_document_id_uuid5() -> None:
    assert document_id_for(CONTENT_HASH_EXAMPLE) == DOCUMENT_ID_EXAMPLE


def test_chunk_point_id_uuid5() -> None:
    assert chunk_point_id(DOCUMENT_ID_EXAMPLE, 0) == CHUNK_POINT_ID_0
    assert chunk_point_id(DOCUMENT_ID_EXAMPLE, 1) == CHUNK_POINT_ID_1


def test_instance_id_seed() -> None:
    first = instance_id_for("device-seed-01")
    assert instance_id_for("device-seed-01") == first
    assert instance_id_for("device-seed-02") != first
    assert str(uuid.UUID(first)) == first
    assert first == first.lower()
    assert len(first) == 36
    with pytest.raises(ValueError):
        instance_id_for("")


def test_canonical_uuid_normalizes_case_and_accepts_uuid() -> None:
    assert canonical_uuid(DOCUMENT_ID_EXAMPLE.upper()) == DOCUMENT_ID_EXAMPLE
    assert canonical_uuid(uuid.UUID(DOCUMENT_ID_EXAMPLE.upper())) == DOCUMENT_ID_EXAMPLE
    assert canonical_uuid(uuid.UUID(DOCUMENT_ID_EXAMPLE)) == DOCUMENT_ID_EXAMPLE
    assert canonical_uuid(DOCUMENT_ID_EXAMPLE) == DOCUMENT_ID_EXAMPLE


def test_canonical_uuid_rejects_invalid() -> None:
    with pytest.raises(ValueError):
        canonical_uuid("not-a-uuid")
    with pytest.raises(ValueError):
        canonical_uuid("")
    with pytest.raises(ValueError):
        canonical_uuid(DOCUMENT_ID_EXAMPLE[:-1])
    with pytest.raises(ValueError):
        canonical_uuid(typing.cast("str | uuid.UUID", 42))


def test_content_hash_rejects_non_str() -> None:
    with pytest.raises(ValueError):
        content_hash(typing.cast(str, b"bytes"))


def test_document_id_for_rejects_invalid_hash() -> None:
    valid = CONTENT_HASH_EXAMPLE
    for invalid in (valid.upper(), valid[:-1], valid + "0", "g" + valid[1:], ""):
        with pytest.raises(ValueError):
            document_id_for(invalid)
    with pytest.raises(ValueError):
        document_id_for(typing.cast(str, 123))


def test_chunk_point_id_bounds_and_normalization() -> None:
    # Uppercase input converges to the same point ID after canonicalization.
    assert chunk_point_id(DOCUMENT_ID_EXAMPLE.upper(), 0) == CHUNK_POINT_ID_0
    last = chunk_point_id(DOCUMENT_ID_EXAMPLE, MAX_CHUNKS_PER_DOCUMENT - 1)
    assert str(uuid.UUID(last)) == last
    for index in (-1, MAX_CHUNKS_PER_DOCUMENT, MAX_CHUNKS_PER_DOCUMENT + 1):
        with pytest.raises(ValueError):
            chunk_point_id(DOCUMENT_ID_EXAMPLE, index)
    with pytest.raises(ValueError):
        chunk_point_id("not-a-uuid", 0)
    with pytest.raises(ValueError):
        chunk_point_id(DOCUMENT_ID_EXAMPLE, typing.cast(int, "0"))


def test_uuid5_str_matches_uuid5() -> None:
    namespace = uuid.UUID("189f27b5-8888-57d0-9cee-156d3c51c12f")
    assert uuid5_str(namespace, "name") == str(uuid.uuid5(namespace, "name"))
    with pytest.raises(ValueError):
        uuid5_str(namespace, typing.cast(str, 1))
    with pytest.raises(ValueError):
        uuid5_str(typing.cast(uuid.UUID, "not-a-namespace"), "name")
