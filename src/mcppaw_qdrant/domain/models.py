"""Frozen domain models for the kernel.

Every model is ``frozen=True, extra="forbid"`` and performs pure validation only:
no I/O, clock, randomness, or logging. Field names and counts are frozen by
/ and must not be renamed or extended.
"""

from __future__ import annotations

import math
import uuid
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    model_validator,
)

from mcppaw_qdrant.domain.constants import (
    CHUNKER_VERSION,
    MAX_CHUNKS_PER_DOCUMENT,
    PAYLOAD_INDEX_VERSION,
    SCHEMA_VERSION,
    TEXT_NORMALIZATION_ID,
)
from mcppaw_qdrant.domain.enums import (
    ChunkStrategy,
    DistanceMetric,
    DocumentStatus,
    RecordType,
)
from mcppaw_qdrant.domain.fingerprints import (
    embedding_fingerprint_hash as _embedding_fingerprint_hash,
)
from mcppaw_qdrant.domain.ids import chunk_point_id, content_hash

MetadataValue = str | int | float | bool | None

_FROZEN = ConfigDict(frozen=True, extra="forbid")
_UTC_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"
_HEX_CHARS = frozenset("0123456789abcdef")


def _require_aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError("datetime must be timezone-aware UTC")
    return value


def _serialize_utc(value: datetime) -> str:
    # pydantic omits ".000000" by default; the frozen wire format never does.
    return value.astimezone(UTC).strftime(_UTC_FORMAT)


_UtcDatetime = Annotated[
    datetime,
    AfterValidator(_require_aware_utc),
    PlainSerializer(_serialize_utc, return_type=str, when_used="json"),
]


def _is_sha256_hex(value: str) -> bool:
    return len(value) == 64 and all(char in _HEX_CHARS for char in value)


def _is_canonical_uuid(value: str) -> bool:
    try:
        return str(uuid.UUID(value)) == value
    except (AttributeError, TypeError, ValueError):
        return False


def _is_short_hex(value: str) -> bool:
    return len(value) == 8 and all(char in _HEX_CHARS for char in value)


class NormalizedText(BaseModel):
    model_config = _FROZEN

    text: str
    original_bytes: int
    normalized_bytes: int
    had_bom: bool

    @model_validator(mode="after")
    def _validate_bytes(self) -> Self:
        if self.original_bytes < 0:
            raise ValueError("original_bytes must be >= 0")
        if self.normalized_bytes != len(self.text.encode("utf-8")):
            raise ValueError("normalized_bytes must equal len(text.encode('utf-8'))")
        return self


class ChunkDraft(BaseModel):
    model_config = _FROZEN

    chunk_index: int
    content: str
    content_hash: str
    heading_path: str
    start_offset: int
    end_offset: int
    char_count: int
    synthetic_prefix: bool

    @model_validator(mode="after")
    def _validate_draft(self) -> Self:
        if not 0 <= self.chunk_index < MAX_CHUNKS_PER_DOCUMENT:
            raise ValueError("chunk_index must be in [0, MAX_CHUNKS_PER_DOCUMENT)")
        if not 0 <= self.start_offset < self.end_offset:
            raise ValueError("0 <= start_offset < end_offset is required")
        if self.char_count != self.end_offset - self.start_offset:
            raise ValueError("char_count must equal end_offset - start_offset")
        if not self.content:
            raise ValueError("content must not be empty")
        if self.heading_path and len(self.heading_path.split(" > ")) > 6:
            raise ValueError("heading_path must have at most 6 levels")
        if not _is_sha256_hex(self.content_hash):
            raise ValueError("content_hash must be 64 lowercase hex characters")
        if self.content_hash != content_hash(self.content):
            raise ValueError("content_hash must equal sha256(content)")
        return self


class ChunkParams(BaseModel):
    model_config = _FROZEN

    strategy: ChunkStrategy
    size: int
    overlap: int
    min_size: int
    max_size: int
    separators: tuple[str, ...]

    @model_validator(mode="after")
    def _validate_params(self) -> Self:
        if not 0 <= self.overlap < self.size <= self.max_size:
            raise ValueError("0 <= overlap < size <= max_size is required")
        if self.min_size > self.size:
            raise ValueError("min_size must be <= size")
        if not self.separators:
            raise ValueError("separators must not be empty")
        if any(not separator for separator in self.separators):
            raise ValueError("separator elements must not be empty")
        return self


class RetrievalParams(BaseModel):
    model_config = _FROZEN

    candidate_limit: int
    top_k: int
    score_threshold: float | None
    max_query_chars: int
    find_limit: int
    list_limit: int
    scan_limit: int
    list_tie_buffer: int


class EmbeddingFingerprint(BaseModel):
    model_config = _FROZEN

    provider: str
    model: str
    revision: str
    quantization: str
    dim: int
    normalize: bool
    query_prefix: str
    document_prefix: str
    max_length: int
    text_normalization: str

    @model_validator(mode="after")
    def _validate_fingerprint(self) -> Self:
        if self.dim < 0:
            raise ValueError("dim must be >= 0")
        if self.max_length < 0:
            raise ValueError("max_length must be >= 0")
        if not self.provider or not self.model:
            raise ValueError("provider and model must be non-empty")
        if self.text_normalization != TEXT_NORMALIZATION_ID:
            raise ValueError(f"text_normalization must be {TEXT_NORMALIZATION_ID!r}")
        return self


class DocumentError(BaseModel):
    model_config = _FROZEN

    code: str
    message: str
    retryable: bool
    at: _UtcDatetime


class DocumentRecord(BaseModel):
    model_config = _FROZEN

    record_type: Literal[RecordType.DOCUMENT] = RecordType.DOCUMENT
    schema_version: int
    document_id: str
    knowledge_base: str
    filename: str
    filename_lower: str
    title: str
    title_lower: str
    source: str
    metadata: dict[str, MetadataValue]
    tags: list[str]
    content: str | None
    content_hash: str
    size_bytes: int
    normalized_bytes: int
    encoding: Literal["utf-8"] = "utf-8"
    status: DocumentStatus
    visible: bool
    chunk_count: int
    embedding_model: str
    embedding_dim: int
    embedding_fingerprint: EmbeddingFingerprint
    embedding_fingerprint_hash: str
    chunker_version: int
    chunker_fingerprint: str
    vector_name: str
    created_at: _UtcDatetime
    updated_at: _UtcDatetime
    owner_instance_id: str
    writer_token: str
    lease_expires_at: _UtcDatetime | None
    heartbeat_at: _UtcDatetime | None
    deleting_at: _UtcDatetime | None
    error: DocumentError | None

    @model_validator(mode="after")
    def _validate_record(self) -> Self:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("schema_version must equal SCHEMA_VERSION")
        if self.chunker_version != CHUNKER_VERSION:
            raise ValueError("chunker_version must equal CHUNKER_VERSION")
        if not _is_canonical_uuid(self.document_id):
            raise ValueError("document_id must be a canonical lowercase UUID")
        if not _is_sha256_hex(self.content_hash):
            raise ValueError("content_hash must be 64 lowercase hex characters")
        if not _is_sha256_hex(self.chunker_fingerprint):
            raise ValueError("chunker_fingerprint must be 64 lowercase hex characters")
        if not _is_canonical_uuid(self.owner_instance_id):
            raise ValueError("owner_instance_id must be a canonical lowercase UUID")
        if not _is_canonical_uuid(self.writer_token):
            raise ValueError("writer_token must be a canonical lowercase UUID")
        if self.status != DocumentStatus.PROCESSING and (
            self.lease_expires_at is not None or self.heartbeat_at is not None
        ):
            raise ValueError("lease_expires_at/heartbeat_at are only allowed while processing")
        if self.status != DocumentStatus.DELETING and self.deleting_at is not None:
            raise ValueError("deleting_at is only allowed while deleting")
        if len(self.tags) != len(set(self.tags)):
            raise ValueError("tags must be unique")
        fingerprint = self.embedding_fingerprint
        if fingerprint.dim <= 0:
            raise ValueError("embedding_fingerprint.dim must be > 0 for stored documents")
        if self.embedding_dim != fingerprint.dim:
            raise ValueError("embedding_dim must equal embedding_fingerprint.dim")
        if self.embedding_fingerprint_hash != _embedding_fingerprint_hash(fingerprint):
            raise ValueError("embedding_fingerprint_hash must match embedding_fingerprint")
        if self.content is not None and self.normalized_bytes != len(
            self.content.encode("utf-8")
        ):
            raise ValueError("normalized_bytes must equal len(content.encode('utf-8'))")
        if self.visible != (self.status == DocumentStatus.READY):
            raise ValueError("visible must equal (status == READY)")
        return self


class ChunkRecord(BaseModel):
    model_config = _FROZEN

    record_type: Literal[RecordType.CHUNK] = RecordType.CHUNK
    schema_version: int
    document_id: str
    chunk_id: str
    chunk_index: int
    content: str
    content_hash: str
    heading_path: str
    start_offset: int
    end_offset: int
    char_count: int
    synthetic_prefix: bool
    filename: str
    title: str
    source: str
    tags: list[str]
    visible: bool
    embedding_fingerprint_hash: str
    chunker_version: int
    chunker_fingerprint: str
    vector_name: str
    writer_token: str
    created_at: _UtcDatetime
    vector: list[float] | None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def _validate_chunk(self) -> Self:
        if not 0 <= self.chunk_index < MAX_CHUNKS_PER_DOCUMENT:
            raise ValueError("chunk_index must be in [0, MAX_CHUNKS_PER_DOCUMENT)")
        if not _is_canonical_uuid(self.document_id):
            raise ValueError("document_id must be a canonical lowercase UUID")
        if not _is_canonical_uuid(self.chunk_id):
            raise ValueError("chunk_id must be a canonical lowercase UUID")
        if self.chunk_id != chunk_point_id(self.document_id, self.chunk_index):
            raise ValueError("chunk_id must equal chunk_point_id(document_id, chunk_index)")
        if not 0 <= self.start_offset < self.end_offset:
            raise ValueError("0 <= start_offset < end_offset is required")
        if self.char_count != self.end_offset - self.start_offset:
            raise ValueError("char_count must equal end_offset - start_offset")
        if not self.content:
            raise ValueError("content must not be empty")
        if not _is_sha256_hex(self.content_hash):
            raise ValueError("content_hash must be 64 lowercase hex characters")
        if not _is_sha256_hex(self.embedding_fingerprint_hash):
            raise ValueError("embedding_fingerprint_hash must be 64 lowercase hex characters")
        if not _is_sha256_hex(self.chunker_fingerprint):
            raise ValueError("chunker_fingerprint must be 64 lowercase hex characters")
        return self


class ManifestRecord(BaseModel):
    model_config = _FROZEN

    record_type: Literal[RecordType.MANIFEST] = RecordType.MANIFEST
    schema_version: int
    payload_index_version: int
    chunker_version: int
    chunker_fingerprint: str
    vector_name: str
    dim: int
    distance: DistanceMetric
    embedding_fingerprint: EmbeddingFingerprint
    embedding_fingerprint_hash: str
    knowledge_base_name_hash: str
    created_at: _UtcDatetime
    updated_at: _UtcDatetime
    writer_instance_id: str
    app_version: str

    @model_validator(mode="after")
    def _validate_manifest(self) -> Self:
        if self.dim <= 0:
            raise ValueError("dim must be > 0")
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("schema_version must equal SCHEMA_VERSION")
        if self.payload_index_version != PAYLOAD_INDEX_VERSION:
            raise ValueError("payload_index_version must equal PAYLOAD_INDEX_VERSION")
        if self.vector_name != "dense":
            raise ValueError('vector_name must be "dense"')
        if not _is_sha256_hex(self.chunker_fingerprint):
            raise ValueError("chunker_fingerprint must be 64 lowercase hex characters")
        if not _is_sha256_hex(self.knowledge_base_name_hash):
            raise ValueError("knowledge_base_name_hash must be 64 lowercase hex characters")
        if not _is_canonical_uuid(self.writer_instance_id):
            raise ValueError("writer_instance_id must be a canonical lowercase UUID")
        fingerprint = self.embedding_fingerprint
        if fingerprint.dim != self.dim:
            raise ValueError("embedding_fingerprint.dim must equal dim")
        if self.embedding_fingerprint_hash != _embedding_fingerprint_hash(fingerprint):
            raise ValueError("embedding_fingerprint_hash must match embedding_fingerprint")
        return self


class DocumentPatch(BaseModel):
    model_config = _FROZEN

    status: DocumentStatus | None = None
    visible: bool | None = None
    chunk_count: int | None = None
    updated_at: _UtcDatetime | None = None
    lease_expires_at: _UtcDatetime | None = None
    heartbeat_at: _UtcDatetime | None = None
    deleting_at: _UtcDatetime | None = None
    error: DocumentError | None = None


class DataSpaceIdentity(BaseModel):
    model_config = _FROZEN

    endpoint: str
    collection: str
    embedding_fingerprint: EmbeddingFingerprint
    embedding_fingerprint_hash: str
    distance: DistanceMetric
    vector_name: str
    schema_version: int
    data_space_id: str | None = None

    @model_validator(mode="after")
    def _validate_identity(self) -> Self:
        fingerprint = self.embedding_fingerprint
        if self.embedding_fingerprint_hash != _embedding_fingerprint_hash(fingerprint):
            raise ValueError("embedding_fingerprint_hash must match embedding_fingerprint")
        if (self.data_space_id is None) != (fingerprint.dim == 0):
            raise ValueError("data_space_id must be None if and only if dim == 0")
        return self

    @property
    def dim(self) -> int:
        return self.embedding_fingerprint.dim


class QdrantProbe(BaseModel):
    model_config = _FROZEN

    reachable: bool
    endpoint_id: str
    checked_at: _UtcDatetime
    error_code: str | None = None

    @model_validator(mode="after")
    def _validate_probe(self) -> Self:
        if not _is_short_hex(self.endpoint_id):
            raise ValueError("endpoint_id must be 8 lowercase hex characters")
        return self


class ChannelProbe(BaseModel):
    model_config = _FROZEN

    configured: bool
    reachable: bool | None
    checked_at: _UtcDatetime | None
    error_code: str | None = None


class ChunkHit(BaseModel):
    model_config = _FROZEN

    document_id: str
    filename: str
    title: str
    source: str
    tags: list[str]
    chunk_index: int
    content: str
    score: float
    vector_score: float
    rerank_score: float | None
    heading_path: str
    start_offset: int
    end_offset: int
    content_hash: str

    @model_validator(mode="after")
    def _validate_scores(self) -> Self:
        if not _is_canonical_uuid(self.document_id):
            raise ValueError("document_id must be a canonical lowercase UUID")
        if not 0 <= self.chunk_index < MAX_CHUNKS_PER_DOCUMENT:
            raise ValueError("chunk_index must be in [0, MAX_CHUNKS_PER_DOCUMENT)")
        if not 0 <= self.start_offset < self.end_offset:
            raise ValueError("0 <= start_offset < end_offset is required")
        if not _is_sha256_hex(self.content_hash):
            raise ValueError("content_hash must be 64 lowercase hex characters")
        if not math.isfinite(self.score) or not math.isfinite(self.vector_score):
            raise ValueError("score and vector_score must be finite")
        if self.rerank_score is not None and not math.isfinite(self.rerank_score):
            raise ValueError("rerank_score must be finite when set")
        return self


DOC_PAYLOAD_SUMMARY = tuple(f for f in DocumentRecord.model_fields if f != "content")
CHUNK_PAYLOAD_ALL = tuple(f for f in ChunkRecord.model_fields if f != "vector")
MANIFEST_PAYLOAD_ALL = tuple(ManifestRecord.model_fields)
