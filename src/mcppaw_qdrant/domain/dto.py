"""Cross-module DTOs, shared by /03/07.

Field types follow. All DTOs are frozen with ``extra="forbid"`` and use
the same aware-UTC / JSON datetime contract as the domain models.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from mcppaw_qdrant.domain.enums import DocumentStatus
from mcppaw_qdrant.domain.models import DocumentRecord, _is_canonical_uuid, _UtcDatetime

_FROZEN = ConfigDict(frozen=True, extra="forbid")


class DocumentSummary(BaseModel):
    model_config = _FROZEN

    document_id: str
    filename: str
    title: str
    source: str
    tags: list[str]
    size_bytes: int
    normalized_bytes: int
    chunk_count: int
    created_at: _UtcDatetime
    updated_at: _UtcDatetime
    status: DocumentStatus

    @model_validator(mode="after")
    def _validate_ready(self) -> Self:
        if not _is_canonical_uuid(self.document_id):
            raise ValueError("document_id must be a canonical lowercase UUID")
        if self.status != DocumentStatus.READY:
            raise ValueError("DocumentSummary only represents READY documents")
        return self


class FindQuery(BaseModel):
    model_config = _FROZEN

    filename: str | None = None
    title: str | None = None
    limit: int


class ListCursor(BaseModel):
    model_config = _FROZEN

    created_at: _UtcDatetime
    document_id: str

    @model_validator(mode="after")
    def _validate_document_id(self) -> Self:
        if not _is_canonical_uuid(self.document_id):
            raise ValueError("document_id must be a canonical lowercase UUID")
        return self


class FindPage(BaseModel):
    model_config = _FROZEN

    items: list[DocumentRecord]
    has_more: bool
    truncated: bool


class Page[T](BaseModel):
    model_config = _FROZEN

    items: list[T]
    next_cursor: ListCursor | None
    truncated: bool
    truncated_reason: str | None

    @model_validator(mode="after")
    def _validate_truncated_reason(self) -> Self:
        if self.truncated_reason not in {None, "LIST_TIE_LIMIT"}:
            raise ValueError('truncated_reason must be "LIST_TIE_LIMIT" or None')
        return self


class CollectionContext(BaseModel):
    model_config = _FROZEN

    knowledge_base: str
    collection: str


class RepairItem(BaseModel):
    model_config = _FROZEN

    kind: Literal[
        "deleting_resumed",
        "stale_processing",
        "visibility_fixed",
        "failed_cleanup",
        "orphan_deleted",
        "chunk_index_gap",
        "chunk_count_fixed",
    ]
    count: int
    document_id: str | None = None

    @model_validator(mode="after")
    def _validate_document_id(self) -> Self:
        if self.document_id is not None and not _is_canonical_uuid(self.document_id):
            raise ValueError("document_id must be a canonical lowercase UUID")
        return self


class RepairReport(BaseModel):
    model_config = _FROZEN

    status: Literal["ok", "dry_run", "repaired", "partial", "failed"]
    items: list[RepairItem]
    pending: int
    scanned: int
    truncated: bool
    duration_ms: int
