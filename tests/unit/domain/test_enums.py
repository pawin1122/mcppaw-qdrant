"""Unit tests for the domain StrEnums."""

from __future__ import annotations

from enum import StrEnum

from mcppaw_qdrant.domain.enums import (
    ChunkStrategy,
    CollectionState,
    DistanceMetric,
    DocumentStatus,
    RecordType,
)

ENUM_VALUES: dict[type[StrEnum], dict[str, str]] = {
    RecordType: {
        "DOCUMENT": "document",
        "CHUNK": "chunk",
        "MANIFEST": "manifest",
    },
    DocumentStatus: {
        "PROCESSING": "processing",
        "READY": "ready",
        "FAILED": "failed",
        "DELETING": "deleting",
    },
    CollectionState: {
        "READY": "ready",
        "PENDING_CREATE": "pending_create",
        "READ_ONLY_INDEX_MISMATCH": "read_only_index_mismatch",
        "READ_ONLY_CHUNKER_MISMATCH": "read_only_chunker_mismatch",
    },
    ChunkStrategy: {
        "AUTO": "auto",
        "MARKDOWN": "markdown",
        "PARAGRAPH": "paragraph",
        "FIXED": "fixed",
    },
    DistanceMetric: {
        "COSINE": "Cosine",
        "DOT": "Dot",
    },
}


def test_str_enum_values() -> None:
    for enum_type, expected in ENUM_VALUES.items():
        assert {member.name: member.value for member in enum_type} == expected
        for member in enum_type:
            assert isinstance(member, str)
            assert isinstance(member, StrEnum)
