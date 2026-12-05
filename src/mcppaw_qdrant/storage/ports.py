"""Storage ports shared with lifecycle, retrieval, and self-check."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from mcppaw_qdrant.domain.dto import FindPage, FindQuery, ListCursor, Page
from mcppaw_qdrant.domain.enums import CollectionState, DocumentStatus, RecordType
from mcppaw_qdrant.domain.models import (
    ChunkHit,
    ChunkRecord,
    DataSpaceIdentity,
    DocumentPatch,
    DocumentRecord,
    EmbeddingFingerprint,
    ManifestRecord,
    QdrantProbe,
)

_FROZEN = ConfigDict(frozen=True, extra="forbid")


class RecordFilter(BaseModel):
    model_config = _FROZEN

    record_type: RecordType
    status: DocumentStatus | None = None
    document_id: str | None = None
    visible: bool | None = None


class ChunkFilter(BaseModel):
    model_config = _FROZEN

    document_id: str | None = None
    visible: bool | None = None
    filename_lower_substring: str | None = None
    title_lower_substring: str | None = None
    writer_token: str | None = None


class ManifestFactory(Protocol):
    def __call__(
        self,
        *,
        identity: DataSpaceIdentity,
        embedding_fingerprint: EmbeddingFingerprint,
    ) -> ManifestRecord: ...


class VectorRepository(Protocol):
    async def probe(self) -> QdrantProbe: ...

    async def ensure_collection(
        self,
        identity: DataSpaceIdentity,
        auto_create: bool,
        *,
        expected_manifest: ManifestRecord | None = None,
    ) -> CollectionState: ...

    async def read_manifest(self) -> ManifestRecord | None: ...

    async def write_manifest(self, manifest: ManifestRecord) -> None: ...

    async def collection_dim(self) -> int | None: ...

    async def upsert_document(self, doc: DocumentRecord) -> None: ...

    async def get_document(
        self, document_id: str, include_content: bool
    ) -> DocumentRecord | None: ...

    async def get_documents(
        self, document_ids: Sequence[str], include_content: bool
    ) -> list[DocumentRecord]: ...

    async def update_document(
        self,
        document_id: str,
        patch: DocumentPatch,
        writer_token: str | None = None,
    ) -> bool: ...

    async def find_documents(self, query: FindQuery, scan_limit: int) -> FindPage: ...

    async def list_documents(
        self, cursor: ListCursor | None, limit: int
    ) -> Page[DocumentRecord]: ...

    async def upsert_chunks(self, chunks: Sequence[ChunkRecord]) -> None: ...

    async def set_chunks_visibility(
        self,
        document_id: str,
        visible: bool,
        *,
        writer_token: str | None = None,
    ) -> int: ...

    async def delete_chunks(self, document_id: str, writer_token: str | None = None) -> int: ...

    async def delete_chunk_points(self, chunk_ids: Sequence[str]) -> int: ...

    async def delete_document(self, document_id: str) -> bool: ...

    async def search_chunks(
        self,
        vector: Sequence[float],
        limit: int,
        score_threshold: float | None,
    ) -> list[ChunkHit]: ...

    async def scroll_chunks(
        self, filter: ChunkFilter, limit: int, offset: str | None
    ) -> tuple[list[ChunkRecord], str | None]: ...

    async def count(self, filter: RecordFilter) -> int: ...

    async def count_chunks(self, document_id: str, visible: bool | None) -> int: ...

    async def list_documents_by_status(
        self, status: DocumentStatus, limit: int, offset: str | None
    ) -> tuple[list[DocumentRecord], str | None]: ...

    async def latest_ready_timestamps(
        self,
    ) -> tuple[datetime | None, datetime | None]: ...

    async def repair_chunk_commit(
        self, chunk_ids: Sequence[str], *, writer_token: str, visible: bool
    ) -> int: ...

    async def find_ready_by_filename_exact(
        self, filename_lower: str, limit: int
    ) -> list[DocumentRecord]: ...

    async def close(self) -> None: ...
