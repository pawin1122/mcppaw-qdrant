"""Document lifecycle service entry point (incremental slice).

Only upload/add_text/read/download are implemented; delete/find/list/stats and
recovery belong to  and are intentionally absent.
"""

from __future__ import annotations

import logging

from mcppaw_qdrant.config.collection import resolve_collection
from mcppaw_qdrant.config.models import (
    DEFAULT_FIND_LIMIT,
    DEFAULT_LIST_LIMIT,
    DEFAULT_SCAN_LIMIT,
    AppConfig,
)
from mcppaw_qdrant.domain.dto import (
    CollectionContext,
    DocumentSummary,
    FindQuery,
)
from mcppaw_qdrant.domain.enums import DocumentStatus, RecordType
from mcppaw_qdrant.domain.models import ChunkParams, DocumentRecord
from mcppaw_qdrant.domain.text import ascii_lower, nfc_trim
from mcppaw_qdrant.lifecycle.delete import DeleteWorkflow
from mcppaw_qdrant.lifecycle.dto import (
    AddTextRequest,
    ChunksStats,
    DeleteResult,
    DocumentRef,
    DocumentsStats,
    DownloadOutcome,
    EmbeddingStats,
    FindResult,
    PageRequest,
    PageResult,
    ReadOutcome,
    Stats,
    UploadDocumentRequest,
    UploadResult,
)
from mcppaw_qdrant.lifecycle.pagination import CursorCodec
from mcppaw_qdrant.lifecycle.read import ReadWorkflow
from mcppaw_qdrant.lifecycle.upload import UploadWorkflow, VectorizationPort
from mcppaw_qdrant.runtime.clock import Clock
from mcppaw_qdrant.runtime.errors import (
    CompatibilityError,
    ErrorCode,
    InvalidArgumentError,
    render_message,
)
from mcppaw_qdrant.runtime.ids import IdGenerator
from mcppaw_qdrant.storage.ports import ManifestFactory, RecordFilter, VectorRepository


class DocumentLifecycleService:
    """Lifecycle entry point; public methods are extended by later WPs."""

    def __init__(
        self,
        *,
        config: AppConfig,
        context: CollectionContext,
        repo: VectorRepository,
        vectorization: VectorizationPort,
        chunk_params: ChunkParams,
        manifest_factory: ManifestFactory,
        clock: Clock,
        ids: IdGenerator,
        logger: logging.Logger,
    ) -> None:
        self._upload = UploadWorkflow(
            config=config,
            context=context,
            repo=repo,
            vectorization=vectorization,
            chunk_params=chunk_params,
            manifest_factory=manifest_factory,
            clock=clock,
            ids=ids,
            logger=logger,
        )
        self._read = ReadWorkflow(
            config=config,
            repo=repo,
            clock=clock,
            logger=logger,
        )
        self._delete = DeleteWorkflow(
            config=config,
            repo=repo,
            clock=clock,
            ids=ids,
            logger=logger,
        )
        self._config = config
        self._context = context
        self._repo = repo
        self._clock = clock
        self._collection = resolve_collection(
            knowledge_base_name=config.knowledge_base.name,
            override=config.qdrant.collection,
        )
        self._codec = CursorCodec(collection=self._collection, clock=clock)
        self._find_limit = config.retrieval.find_limit or DEFAULT_FIND_LIMIT
        self._list_limit = config.retrieval.list_limit or DEFAULT_LIST_LIMIT
        self._scan_limit = config.retrieval.scan_limit or DEFAULT_SCAN_LIMIT

    async def upload_document(self, request: UploadDocumentRequest) -> UploadResult:
        return await self._upload.upload_document(request)

    async def add_text(self, request: AddTextRequest) -> UploadResult:
        return await self._upload.add_text(request)

    async def read_document(self, ref: DocumentRef | None, page: PageRequest) -> ReadOutcome:
        return await self._read.read(ref, page)

    async def download_document(self, document_id: str, page: PageRequest) -> DownloadOutcome:
        return await self._read.download(document_id, page)

    async def delete_document(self, document_id: str) -> DeleteResult:
        return await self._delete.delete(document_id)

    async def find_documents(self, query: FindQuery) -> FindResult:
        filename = _match_value(query.filename, field="filename")
        title = _match_value(query.title, field="title")
        if filename is None and title is None:
            raise InvalidArgumentError(reason="query_required", field="query")
        limit = _limit_value(query.limit, default=self._find_limit)
        page = await self._repo.find_documents(
            FindQuery(filename=filename, title=title, limit=limit),
            scan_limit=self._scan_limit,
        )
        items = page.items[:limit]
        return FindResult(
            documents=[_summary(item) for item in items],
            count=len(items),
            limit=limit,
            has_more=page.has_more,
            truncated=page.truncated,
        )

    async def list_documents(self, cursor: str | None, limit: int) -> PageResult:
        limit = _limit_value(limit, default=self._list_limit)
        cursor_obj = self._codec.decode_list(cursor) if cursor is not None else None
        page = await self._repo.list_documents(cursor_obj, limit)
        next_cursor = (
            self._codec.encode_list(page.next_cursor) if page.next_cursor is not None else None
        )
        return PageResult(
            documents=[_summary(item) for item in page.items],
            count=len(page.items),
            limit=limit,
            next_cursor=next_cursor,
            has_more=next_cursor is not None,
            truncated=page.truncated,
            truncated_reason=(
                "LIST_TIE_LIMIT" if page.truncated_reason == "LIST_TIE_LIMIT" else None
            ),
        )

    async def get_stats(self) -> Stats:
        manifest = await self._repo.read_manifest()
        if manifest is None:
            raise CompatibilityError(
                ErrorCode.MANIFEST_MISSING,
                render_message(ErrorCode.MANIFEST_MISSING, collection=self._collection),
                details={"collection": self._collection},
            )
        counts: dict[DocumentStatus, int] = {}
        for status in (
            DocumentStatus.READY,
            DocumentStatus.PROCESSING,
            DocumentStatus.FAILED,
            DocumentStatus.DELETING,
        ):
            counts[status] = await self._repo.count(
                RecordFilter(record_type=RecordType.DOCUMENT, status=status)
            )
        total_documents = await self._repo.count(RecordFilter(record_type=RecordType.DOCUMENT))
        visible_chunks = await self._repo.count(
            RecordFilter(record_type=RecordType.CHUNK, visible=True)
        )
        total_chunks = await self._repo.count(RecordFilter(record_type=RecordType.CHUNK))
        latest_created, latest_updated = await self._repo.latest_ready_timestamps()
        return Stats(
            collection=self._context.collection,
            knowledge_base=self._context.knowledge_base,
            documents=DocumentsStats(
                ready=counts[DocumentStatus.READY],
                processing=counts[DocumentStatus.PROCESSING],
                failed=counts[DocumentStatus.FAILED],
                deleting=counts[DocumentStatus.DELETING],
                total=total_documents,
            ),
            chunks=ChunksStats(visible=visible_chunks, total=total_chunks),
            latest_ready_created_at=latest_created,
            latest_ready_updated_at=latest_updated,
            embedding=EmbeddingStats(
                model=manifest.embedding_fingerprint.model,
                dim=manifest.dim,
                fingerprint_short=manifest.embedding_fingerprint_hash[:16],
                vector_name=manifest.vector_name,
                distance=manifest.distance,
            ),
            chunker_fingerprint_short=manifest.chunker_fingerprint[:16],
            schema_version=manifest.schema_version,
            payload_index_version=manifest.payload_index_version,
            program_version=self._config.program_version,
        )


def _summary(document: DocumentRecord) -> DocumentSummary:
    return DocumentSummary(
        document_id=document.document_id,
        filename=document.filename,
        title=document.title,
        source=document.source,
        tags=list(document.tags),
        size_bytes=document.size_bytes,
        normalized_bytes=document.normalized_bytes,
        chunk_count=document.chunk_count,
        created_at=document.created_at,
        updated_at=document.updated_at,
        status=document.status,
    )


def _match_value(value: str | None, *, field: str) -> str | None:
    if value is None:
        return None
    normalized = nfc_trim(value)
    if not normalized:
        raise InvalidArgumentError(reason="empty", field=field)
    return ascii_lower(normalized)


def _limit_value(value: int, *, default: int) -> int:
    if value == 0:
        return default
    if not 1 <= value <= 100:
        raise InvalidArgumentError(reason="limit_out_of_range", field="limit")
    return value


__all__ = ["DocumentLifecycleService"]
