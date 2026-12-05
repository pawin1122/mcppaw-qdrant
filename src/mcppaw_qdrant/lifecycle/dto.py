"""Lifecycle service DTOs."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mcppaw_qdrant.domain.dto import DocumentSummary
from mcppaw_qdrant.domain.enums import DistanceMetric
from mcppaw_qdrant.domain.models import MetadataValue, _UtcDatetime

_FROZEN = ConfigDict(frozen=True, extra="forbid")


class UploadDocumentRequest(BaseModel):
    """Input for ``upload_document``; validation order starts in the service."""

    model_config = _FROZEN

    filename: str
    content: str
    title: str | None = None
    source: str | None = None
    metadata: dict[str, MetadataValue] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)


class AddTextRequest(BaseModel):
    """Input for ``add_text``; filename is derived from the content hash."""

    model_config = _FROZEN

    text: str
    title: str | None = None
    source: str | None = None
    metadata: dict[str, MetadataValue] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)


class UploadResult(BaseModel):
    """Successful upload/add_text result (maps this to tool data)."""

    model_config = _FROZEN

    document_id: str
    filename: str
    title: str
    source: str
    tags: list[str]
    chunk_count: int
    status: Literal["ready"] = "ready"
    duplicate: bool
    content_hash: str
    size_bytes: int
    normalized_bytes: int
    created_at: _UtcDatetime
    updated_at: _UtcDatetime


class DocumentRef(BaseModel):
    """A read selector; exactly one field is semantically required."""

    model_config = _FROZEN

    document_id: str | None = None
    filename: str | None = None


class PageRequest(BaseModel):
    """First-page or continuation request."""

    model_config = _FROZEN

    offset: int = 0
    page_bytes: int | None = None
    cursor: str | None = None


class PageSlice(BaseModel):
    """A UTF-8 budgeted slice; ``next_offset`` is None at end of text."""

    model_config = _FROZEN

    content: str
    next_offset: int | None
    page_bytes: int


class ReadResult(BaseModel):
    """Full read result, including the internal offset/next_offset values."""

    model_config = _FROZEN

    document: DocumentSummary
    metadata: dict[str, MetadataValue]
    content: str
    offset: int
    next_offset: int | None
    total_chars: int
    total_bytes: int
    page_bytes: int
    content_hash: str
    has_more: bool
    page_index: int
    next_cursor: str | None

    @model_validator(mode="after")
    def _validate_page(self) -> Self:
        if self.page_index < 1:
            raise ValueError("page_index must be >= 1")
        if self.has_more != (self.next_offset is not None):
            raise ValueError("has_more must equal (next_offset is not None)")
        if self.has_more != (self.next_cursor is not None):
            raise ValueError("has_more must equal (next_cursor is not None)")
        return self


class DownloadResult(ReadResult):
    """Download result: ReadResult plus the original filename/encoding."""

    filename: str
    encoding: Literal["utf-8"] = "utf-8"


class ReadOutcome(BaseModel):
    """Read three-state outcome: document, candidates, or NOT_FOUND."""

    model_config = _FROZEN

    state: Literal["document", "candidates", "NOT_FOUND"]
    result: ReadResult | None = None
    candidates: list[DocumentSummary] = Field(default_factory=list)
    count: int = 0

    @model_validator(mode="after")
    def _validate_state(self) -> Self:
        if self.state == "document":
            if self.result is None or self.candidates:
                raise ValueError("document state requires result and no candidates")
        elif self.state == "candidates":
            if self.result is not None or not self.candidates:
                raise ValueError("candidates state requires candidates and no result")
            if len(self.candidates) > 50:
                raise ValueError("candidates must be <= 50")
        elif self.result is not None or self.candidates:
            raise ValueError("NOT_FOUND must not carry result/candidates")
        return self


class DownloadOutcome(BaseModel):
    """Download two-state outcome: document or NOT_FOUND."""

    model_config = _FROZEN

    state: Literal["document", "NOT_FOUND"]
    result: DownloadResult | None = None

    @model_validator(mode="after")
    def _validate_state(self) -> Self:
        if self.state == "document" and self.result is None:
            raise ValueError("document state requires result")
        if self.state == "NOT_FOUND" and self.result is not None:
            raise ValueError("NOT_FOUND must not carry result")
        return self


class FindResult(BaseModel):
    """Find outcome (no content); has_more is data-layer limit+1 detection."""

    model_config = _FROZEN

    documents: list[DocumentSummary]
    count: int
    limit: int
    has_more: bool
    truncated: bool


class PageResult(BaseModel):
    """Keyset list outcome; external cursor is opaque or None."""

    model_config = _FROZEN

    documents: list[DocumentSummary]
    count: int
    limit: int
    next_cursor: str | None
    has_more: bool
    truncated: bool
    truncated_reason: Literal["LIST_TIE_LIMIT"] | None


class DeleteResult(BaseModel):
    """Delete protocol result."""

    model_config = _FROZEN

    status: Literal["deleted", "not_found"]
    document_id: str
    deleted_chunks: int | None
    resumed: bool


class DocumentsStats(BaseModel):
    model_config = _FROZEN

    ready: int
    processing: int
    failed: int
    deleting: int
    total: int


class ChunksStats(BaseModel):
    model_config = _FROZEN

    visible: int
    total: int


class EmbeddingStats(BaseModel):
    model_config = _FROZEN

    model: str
    dim: int
    fingerprint_short: str
    vector_name: str
    distance: DistanceMetric


class Stats(BaseModel):
    """Nested stats for the current collection only."""

    model_config = _FROZEN

    collection: str
    knowledge_base: str
    documents: DocumentsStats
    chunks: ChunksStats
    latest_ready_created_at: _UtcDatetime | None
    latest_ready_updated_at: _UtcDatetime | None
    embedding: EmbeddingStats
    chunker_fingerprint_short: str
    schema_version: int
    payload_index_version: int
    program_version: str


class RecoveryReport(BaseModel):
    """Startup recovery counters; structurally satisfies RecoveryStatus."""

    model_config = _FROZEN

    scanned: int
    deleted_deleting: int
    failed_cleaned: int
    visibility_fixed: int
    incomplete: bool
    duration_ms: int


__all__ = [
    "AddTextRequest",
    "ChunksStats",
    "DeleteResult",
    "DocumentRef",
    "DocumentsStats",
    "DownloadOutcome",
    "DownloadResult",
    "EmbeddingStats",
    "FindResult",
    "PageRequest",
    "PageResult",
    "PageSlice",
    "ReadOutcome",
    "ReadResult",
    "RecoveryReport",
    "Stats",
    "UploadDocumentRequest",
    "UploadResult",
]
