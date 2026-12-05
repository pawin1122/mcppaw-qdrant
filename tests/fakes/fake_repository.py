"""In-memory ``VectorRepository`` test double.

Implements every method of ``storage.ports.VectorRepository`` with pure Python
state. It deliberately does not import ``qdrant_client`` and does not inherit
the concrete repository, so tests exercise only the public contract.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime

from mcppaw_qdrant.domain.dto import FindPage, FindQuery, ListCursor, Page
from mcppaw_qdrant.domain.enums import CollectionState, DocumentStatus, RecordType
from mcppaw_qdrant.domain.models import (
    ChunkHit,
    ChunkRecord,
    DataSpaceIdentity,
    DocumentPatch,
    DocumentRecord,
    ManifestRecord,
    QdrantProbe,
)
from mcppaw_qdrant.runtime.errors import (
    CompatibilityError,
    ErrorCode,
    StorageError,
    render_message,
)
from mcppaw_qdrant.storage.ports import ChunkFilter, RecordFilter

_ENDPOINT_ID = "00000000"


def _default_failure() -> BaseException:
    return StorageError(
        ErrorCode.QDRANT_UNAVAILABLE,
        render_message(ErrorCode.QDRANT_UNAVAILABLE),
        retryable=True,
        details={"service": "qdrant"},
    )


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def _summary(record: DocumentRecord) -> DocumentRecord:
    return record.model_copy(update={"content": None})


class FakeRepository:
    """Deterministic in-memory repository for service-level tests."""

    def __init__(
        self,
        *,
        exists: bool = True,
        state: CollectionState | None = None,
        collection_dim: int | None = None,
        manifest: ManifestRecord | None = None,
    ) -> None:
        self.documents: dict[str, DocumentRecord] = {}
        self.chunks: dict[str, ChunkRecord] = {}
        self.manifest = manifest
        self._exists = exists
        self._state = state
        self._collection_dim = collection_dim
        self._failures: dict[str, list[BaseException]] = {}
        self._closed = False

    def fail_next(self, method_name: str, exc: BaseException | None = None) -> None:
        """Make the next call to *method_name* raise *exc* (or a default error)."""

        self._failures.setdefault(method_name, []).append(
            exc if exc is not None else _default_failure()
        )

    def _maybe_fail(self, method_name: str) -> None:
        failures = self._failures.get(method_name)
        if failures:
            raise failures.pop(0)

    async def probe(self) -> QdrantProbe:
        self._maybe_fail("probe")
        return QdrantProbe(
            reachable=True,
            endpoint_id=_ENDPOINT_ID,
            checked_at=datetime.now(UTC),
        )

    async def ensure_collection(
        self,
        identity: DataSpaceIdentity,
        auto_create: bool,
        *,
        expected_manifest: ManifestRecord | None = None,
    ) -> CollectionState:
        self._maybe_fail("ensure_collection")
        if not self._exists:
            if not auto_create:
                raise CompatibilityError(
                    ErrorCode.COLLECTION_NOT_FOUND,
                    render_message(
                        ErrorCode.COLLECTION_NOT_FOUND,
                        collection=identity.collection,
                    ),
                    details={"collection": identity.collection},
                )
            if identity.dim == 0:
                self._state = CollectionState.PENDING_CREATE
                return self._state
            if expected_manifest is None:
                raise CompatibilityError(
                    ErrorCode.MANIFEST_MISSING,
                    render_message(ErrorCode.MANIFEST_MISSING),
                    details={"collection": identity.collection},
                )
            self._exists = True
            self._collection_dim = identity.dim
            self.manifest = expected_manifest
            self._state = CollectionState.READY
            return self._state
        if self._state == CollectionState.PENDING_CREATE:
            return self._state
        if expected_manifest is not None:
            self.manifest = expected_manifest
        if self._collection_dim is None and identity.dim > 0:
            self._collection_dim = identity.dim
        return CollectionState.READY if self._state is None else self._state

    async def read_manifest(self) -> ManifestRecord | None:
        self._maybe_fail("read_manifest")
        return self.manifest

    async def write_manifest(self, manifest: ManifestRecord) -> None:
        self._maybe_fail("write_manifest")
        self.manifest = manifest

    async def collection_dim(self) -> int | None:
        self._maybe_fail("collection_dim")
        return self._collection_dim

    async def upsert_document(self, doc: DocumentRecord) -> None:
        self._maybe_fail("upsert_document")
        self.documents[doc.document_id] = doc

    async def claim_processing_document(
        self,
        doc: DocumentRecord,
        *,
        retry_from: DocumentRecord | None = None,
    ) -> DocumentRecord | None:
        """Atomic in-memory mimic of the private CAS extension."""
        self._maybe_fail("upsert_document")
        self._maybe_fail("claim_processing_document")
        current = self.documents.get(doc.document_id)
        if current is None:
            self.documents[doc.document_id] = doc
            return None
        if (
            retry_from is not None
            and current.writer_token == retry_from.writer_token
            and current.status in (DocumentStatus.FAILED, DocumentStatus.PROCESSING)
        ):
            if (
                current.status == DocumentStatus.PROCESSING
                and current.lease_expires_at != retry_from.lease_expires_at
            ):
                return current
            self.documents[doc.document_id] = doc
            return None
        return current

    async def get_document(self, document_id: str, include_content: bool) -> DocumentRecord | None:
        self._maybe_fail("get_document")
        record = self.documents.get(document_id)
        if record is None:
            return None
        return record if include_content else _summary(record)

    async def get_documents(
        self, document_ids: Sequence[str], include_content: bool
    ) -> list[DocumentRecord]:
        self._maybe_fail("get_documents")
        seen: set[str] = set()
        records: list[DocumentRecord] = []
        for document_id in document_ids:
            if document_id in seen:
                continue
            seen.add(document_id)
            record = self.documents.get(document_id)
            if record is None:
                continue
            records.append(record if include_content else _summary(record))
        return records

    async def update_document(
        self,
        document_id: str,
        patch: DocumentPatch,
        writer_token: str | None = None,
    ) -> bool:
        self._maybe_fail("update_document")
        record = self.documents.get(document_id)
        if record is None:
            return False
        if writer_token is not None and (
            record.writer_token != writer_token or record.status != DocumentStatus.PROCESSING
        ):
            return False
        updates = patch.model_dump(exclude_unset=True)
        if not updates:
            return True
        updated = record.model_copy(update=updates)
        self.documents[document_id] = DocumentRecord.model_validate(updated.model_dump())
        return True

    async def find_documents(self, query: FindQuery, scan_limit: int) -> FindPage:
        self._maybe_fail("find_documents")
        ready = [
            record
            for record in self.documents.values()
            if record.status == DocumentStatus.READY and record.visible
        ]
        ready.sort(key=lambda record: (record.created_at, record.document_id), reverse=True)
        scanned = ready[:scan_limit] if scan_limit > 0 else ready
        truncated = len(ready) > len(scanned)
        matched = scanned
        if query.filename is not None:
            matched = [record for record in matched if query.filename in record.filename_lower]
        if query.title is not None:
            matched = [record for record in matched if query.title in record.title_lower]
        page = matched[: query.limit]
        return FindPage(
            items=[_summary(record) for record in page],
            has_more=len(matched) > query.limit,
            truncated=truncated,
        )

    async def list_documents(self, cursor: ListCursor | None, limit: int) -> Page[DocumentRecord]:
        self._maybe_fail("list_documents")
        ready = [
            record
            for record in self.documents.values()
            if record.status == DocumentStatus.READY and record.visible
        ]
        ready.sort(key=lambda record: (record.created_at, record.document_id), reverse=True)
        if cursor is not None:
            position = (cursor.created_at, cursor.document_id)
            ready = [
                record for record in ready if (record.created_at, record.document_id) < position
            ]
        page = ready[:limit]
        has_more = len(ready) > limit
        next_cursor = (
            ListCursor(
                created_at=page[-1].created_at,
                document_id=page[-1].document_id,
            )
            if has_more and page
            else None
        )
        return Page[DocumentRecord](
            items=[_summary(record) for record in page],
            next_cursor=next_cursor,
            truncated=False,
            truncated_reason=None,
        )

    async def upsert_chunks(self, chunks: Sequence[ChunkRecord]) -> None:
        self._maybe_fail("upsert_chunks")
        for chunk in chunks:
            assert chunk.vector is not None and len(chunk.vector) > 0
            self.chunks[chunk.chunk_id] = chunk

    async def set_chunks_visibility(
        self,
        document_id: str,
        visible: bool,
        *,
        writer_token: str | None = None,
    ) -> int:
        self._maybe_fail("set_chunks_visibility")
        for chunk_id, chunk in list(self.chunks.items()):
            if chunk.document_id != document_id:
                continue
            if writer_token is not None and chunk.writer_token != writer_token:
                continue
            self.chunks[chunk_id] = chunk.model_copy(update={"visible": visible})
        return sum(
            1
            for chunk in self.chunks.values()
            if chunk.document_id == document_id and chunk.visible == visible
        )

    async def delete_chunks(self, document_id: str, writer_token: str | None = None) -> int:
        self._maybe_fail("delete_chunks")
        doomed = [
            chunk_id
            for chunk_id, chunk in self.chunks.items()
            if chunk.document_id == document_id
            and (writer_token is None or chunk.writer_token == writer_token)
        ]
        for chunk_id in doomed:
            del self.chunks[chunk_id]
        return len(doomed)

    async def delete_chunk_points(self, chunk_ids: Sequence[str]) -> int:
        self._maybe_fail("delete_chunk_points")
        doomed = {chunk_id for chunk_id in chunk_ids if chunk_id in self.chunks}
        for chunk_id in doomed:
            del self.chunks[chunk_id]
        return len(doomed)

    async def delete_document(self, document_id: str) -> bool:
        self._maybe_fail("delete_document")
        self.documents.pop(document_id, None)
        return True

    async def search_chunks(
        self,
        vector: Sequence[float],
        limit: int,
        score_threshold: float | None,
    ) -> list[ChunkHit]:
        self._maybe_fail("search_chunks")
        scored: list[tuple[float, ChunkRecord]] = []
        for chunk in self.chunks.values():
            if not chunk.visible or chunk.vector is None:
                continue
            score = _cosine(vector, chunk.vector)
            if score_threshold is not None and score < score_threshold:
                continue
            scored.append((score, chunk))
        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
        return [
            ChunkHit(
                document_id=chunk.document_id,
                filename=chunk.filename,
                title=chunk.title,
                source=chunk.source,
                tags=chunk.tags,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                score=score,
                vector_score=score,
                rerank_score=None,
                heading_path=chunk.heading_path,
                start_offset=chunk.start_offset,
                end_offset=chunk.end_offset,
                content_hash=chunk.content_hash,
            )
            for score, chunk in scored[:limit]
        ]

    async def scroll_chunks(
        self, filter: ChunkFilter, limit: int, offset: str | None
    ) -> tuple[list[ChunkRecord], str | None]:
        self._maybe_fail("scroll_chunks")
        matched = [
            chunk for chunk in self.chunks.values() if self._matches_chunk_filter(chunk, filter)
        ]
        matched.sort(key=lambda chunk: (chunk.document_id, chunk.chunk_index))
        start = int(offset) if offset is not None else 0
        window = matched[start : start + limit]
        next_offset = str(start + limit) if start + limit < len(matched) else None
        return (
            [chunk.model_copy(update={"vector": None}) for chunk in window],
            next_offset,
        )

    async def count(self, filter: RecordFilter) -> int:
        self._maybe_fail("count")
        if filter.record_type == RecordType.MANIFEST:
            return 1 if self.manifest is not None else 0
        if filter.record_type == RecordType.DOCUMENT:
            return sum(
                1
                for record in self.documents.values()
                if self._matches_record_filter(record, filter)
            )
        return sum(
            1 for chunk in self.chunks.values() if self._matches_record_filter(chunk, filter)
        )

    async def count_chunks(self, document_id: str, visible: bool | None) -> int:
        self._maybe_fail("count_chunks")
        return sum(
            1
            for chunk in self.chunks.values()
            if chunk.document_id == document_id and (visible is None or chunk.visible == visible)
        )

    async def list_documents_by_status(
        self, status: DocumentStatus, limit: int, offset: str | None
    ) -> tuple[list[DocumentRecord], str | None]:
        self._maybe_fail("list_documents_by_status")
        matched = [record for record in self.documents.values() if record.status == status]
        matched.sort(key=lambda record: (record.created_at, record.document_id), reverse=True)
        start = int(offset) if offset is not None else 0
        window = matched[start : start + limit]
        next_offset = str(start + limit) if start + limit < len(matched) else None
        return ([_summary(record) for record in window], next_offset)

    async def latest_ready_timestamps(
        self,
    ) -> tuple[datetime | None, datetime | None]:
        self._maybe_fail("latest_ready_timestamps")
        ready = [
            record
            for record in self.documents.values()
            if record.status == DocumentStatus.READY and record.visible
        ]
        if not ready:
            return (None, None)
        return (
            max(record.created_at for record in ready),
            max(record.updated_at for record in ready),
        )

    async def repair_chunk_commit(
        self, chunk_ids: Sequence[str], *, writer_token: str, visible: bool
    ) -> int:
        self._maybe_fail("repair_chunk_commit")
        updated = 0
        for chunk_id in {chunk_id for chunk_id in chunk_ids if chunk_id in self.chunks}:
            chunk = self.chunks[chunk_id]
            self.chunks[chunk_id] = chunk.model_copy(
                update={"writer_token": writer_token, "visible": visible}
            )
            updated += 1
        return updated

    async def find_ready_by_filename_exact(
        self, filename_lower: str, limit: int
    ) -> list[DocumentRecord]:
        self._maybe_fail("find_ready_by_filename_exact")
        matched = [
            record
            for record in self.documents.values()
            if record.status == DocumentStatus.READY
            and record.visible
            and record.filename_lower == filename_lower
        ]
        matched.sort(key=lambda record: (record.created_at, record.document_id), reverse=True)
        return [_summary(record) for record in matched[:limit]]

    async def close(self) -> None:
        self._maybe_fail("close")
        self._closed = True

    @staticmethod
    def _matches_record_filter(record: DocumentRecord | ChunkRecord, filter: RecordFilter) -> bool:
        if filter.document_id is not None and record.document_id != filter.document_id:
            return False
        if filter.visible is not None and record.visible != filter.visible:
            return False
        if (
            filter.status is not None
            and isinstance(record, DocumentRecord)
            and record.status != filter.status
        ):
            return False
        return True

    @staticmethod
    def _matches_chunk_filter(chunk: ChunkRecord, filter: ChunkFilter) -> bool:
        if filter.document_id is not None and chunk.document_id != filter.document_id:
            return False
        if filter.visible is not None and chunk.visible != filter.visible:
            return False
        if filter.writer_token is not None and chunk.writer_token != filter.writer_token:
            return False
        if (
            filter.filename_lower_substring is not None
            and filter.filename_lower_substring not in chunk.filename.lower()
        ):
            return False
        if (
            filter.title_lower_substring is not None
            and filter.title_lower_substring not in chunk.title.lower()
        ):
            return False
        return True
