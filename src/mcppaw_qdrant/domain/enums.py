"""Domain enumerations.

Every member value is the literal stored in Qdrant payloads and JSON output.
Never write an enum *name* into a payload.
"""

from __future__ import annotations

from enum import StrEnum


class RecordType(StrEnum):
    DOCUMENT = "document"
    CHUNK = "chunk"
    MANIFEST = "manifest"


class DocumentStatus(StrEnum):
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"
    DELETING = "deleting"


class CollectionState(StrEnum):
    READY = "ready"
    PENDING_CREATE = "pending_create"
    READ_ONLY_INDEX_MISMATCH = "read_only_index_mismatch"
    READ_ONLY_CHUNKER_MISMATCH = "read_only_chunker_mismatch"


class ChunkStrategy(StrEnum):
    AUTO = "auto"
    MARKDOWN = "markdown"
    PARAGRAPH = "paragraph"
    FIXED = "fixed"


class DistanceMetric(StrEnum):
    COSINE = "Cosine"
    DOT = "Dot"
