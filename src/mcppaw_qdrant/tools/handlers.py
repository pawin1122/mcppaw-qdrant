"""Tool handlers and invoke pipeline.

All nine tools are wired to the lifecycle/retrieval services; handlers only
validate, map DTOs, and let the frozen envelope pipeline convert results.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from mcppaw_qdrant.config.defaults import resolve_retrieval_params
from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.domain.dto import (
    CollectionContext,
    FindQuery,
)
from mcppaw_qdrant.domain.dto import (
    DocumentSummary as DomainDocumentSummary,
)
from mcppaw_qdrant.domain.fingerprints import JSONValue
from mcppaw_qdrant.domain.ids import canonical_uuid
from mcppaw_qdrant.lifecycle.dto import (
    AddTextRequest,
    DeleteResult,
    DocumentRef,
    DownloadOutcome,
    FindResult,
    PageRequest,
    PageResult,
    ReadOutcome,
    ReadResult,
    UploadDocumentRequest,
    UploadResult,
)
from mcppaw_qdrant.lifecycle.dto import (
    Stats as LifecycleStats,
)
from mcppaw_qdrant.lifecycle.service import DocumentLifecycleService
from mcppaw_qdrant.retrieval.result import SearchResult
from mcppaw_qdrant.retrieval.search import SearchService
from mcppaw_qdrant.runtime.clock import Clock
from mcppaw_qdrant.runtime.errors import (
    ConcurrencyError,
    InternalError,
    InvalidArgumentError,
    McpawError,
    RequestTimeoutError,
)
from mcppaw_qdrant.runtime.logging import request_context
from mcppaw_qdrant.runtime.redact import Redactor
from mcppaw_qdrant.tools.context import ToolCallContext
from mcppaw_qdrant.tools.envelope import ToolOutcome, failure, success
from mcppaw_qdrant.tools.errors import _validation_to_error, map_error
from mcppaw_qdrant.tools.registry import get_spec
from mcppaw_qdrant.tools.schemas import (
    AddTextData,
    AddTextInput,
    ChunksStats,
    DeleteDocumentData,
    DeleteDocumentInput,
    DocumentsStats,
    DocumentSummary,
    DownloadDocumentData,
    DownloadDocumentInput,
    DownloadDocumentState,
    DownloadNotFoundState,
    EmbeddingStats,
    FindDocumentsData,
    FindDocumentsInput,
    GetStatsData,
    GetStatsInput,
    ListDocumentsData,
    ListDocumentsInput,
    ReadCandidatesState,
    ReadDocumentBody,
    ReadDocumentData,
    ReadDocumentInput,
    ReadDocumentState,
    ReadNotFoundState,
    ReadRef,
    SearchData,
    SearchHit,
    SearchInput,
    UploadDocumentData,
    UploadDocumentInput,
)

_METADATA_MAX_KEYS = 32
_METADATA_KEY_MAX_CHARS = 64
_METADATA_STRING_MAX_CHARS = 1024
_METADATA_SERIALIZED_MAX_BYTES = 8192
_FILENAME_MAX_BYTES = 255
_READ_NOT_FOUND_MESSAGE = "文档不存在、已删除或尚未 ready。"
_CANDIDATES_MESSAGE = "同名文档有多篇，请使用 document_id 精确读取。"
_DELETE_MESSAGE = "已删除。"
_DELETE_NOT_FOUND_MESSAGE = "文档不存在（可能已被删除）。"


class ToolHandlers:
    """Invoke one tool with the frozen validation/envelope pipeline."""

    def __init__(
        self,
        *,
        config: AppConfig,
        context: CollectionContext,
        lifecycle: DocumentLifecycleService,
        search: SearchService,
        clock: Clock,
        logger: logging.Logger,
        redactor: Redactor,
        max_detail_chars: int | None = None,
    ) -> None:
        self._config = config
        self._context = context
        self._lifecycle = lifecycle
        self._search = search
        self._clock = clock
        self._logger = logger
        self._redactor = redactor
        self._max_detail_chars = (
            config.security.max_error_detail_chars
            if max_detail_chars is None
            else max_detail_chars
        )
        self._retrieval_params = resolve_retrieval_params(
            config.retrieval,
            config.rerank,
            distance=config.qdrant.distance,
        )
        self._tool_gate = asyncio.Semaphore(config.concurrency.max_tool_calls)
        self._acquire_timeout_ms = config.concurrency.acquire_timeout_ms

    async def invoke_tool(
        self,
        name: str,
        arguments: Mapping[str, JSONValue],
        ctx: ToolCallContext,
    ) -> ToolOutcome:
        with request_context(ctx.request_id):
            spec = get_spec(name)
            tool_task = asyncio.current_task()
            watcher: asyncio.Task[Any] | None = None
            if ctx.cancel_event is not None and tool_task is not None:
                watcher = asyncio.create_task(
                    self._cancel_on_event(ctx.cancel_event, tool_task)
                )
            acquired = False
            outcome: ToolOutcome | None = None
            cancelled = False
            started = self._clock.monotonic_ms()
            try:
                remaining_ms = max(0, ctx.deadline_ms - self._clock.monotonic_ms())
                async with asyncio.timeout(remaining_ms / 1000):
                    try:
                        await self._acquire_tool_slot()
                        acquired = True
                    except ConcurrencyError as exc:
                        outcome = failure(
                            map_error(
                                exc,
                                redactor=self._redactor,
                                max_detail_chars=self._max_detail_chars,
                                ctx=ctx,
                            )
                        )
                        return outcome
                    try:
                        params = spec.input_model.model_validate(dict(arguments))
                    except ValidationError as ve:
                        raise _validation_to_error(ve) from ve
                    self._validate_semantics(name, params)
                    data = await getattr(self, spec.handler_name)(params)
                    outcome = success(data)
                    return outcome
            except asyncio.CancelledError:
                cancelled = True
                raise
            except TimeoutError:
                outcome = failure(
                    map_error(
                        RequestTimeoutError(
                            stage=ctx.deadline_source,
                            timeout_ms=ctx.budget_ms,
                        ),
                        redactor=self._redactor,
                        max_detail_chars=self._max_detail_chars,
                        ctx=ctx,
                    )
                )
                return outcome
            except McpawError as exc:
                outcome = failure(
                    map_error(
                        exc,
                        redactor=self._redactor,
                        max_detail_chars=self._max_detail_chars,
                        ctx=ctx,
                    )
                )
                return outcome
            except Exception:
                self._logger.exception(
                    "tool_call_failed",
                    extra={
                        "request_id": ctx.request_id,
                        "tool": name,
                        "stage": "handler",
                    },
                )
                outcome = self.internal_error_outcome(ctx.request_id)
                return outcome
            finally:
                if acquired:
                    self._tool_gate.release()
                if watcher is not None:
                    watcher.cancel()
                    await asyncio.gather(watcher, return_exceptions=True)
                self._log_call(
                    ctx,
                    name,
                    started=started,
                    outcome=outcome,
                    cancelled=cancelled,
                )

    async def upload_document(
        self,
        params: UploadDocumentInput,
    ) -> UploadDocumentData:
        request = UploadDocumentRequest(
            filename=params.filename,
            content=params.content,
            title=params.title,
            source=params.source,
            metadata=params.metadata,
            tags=list(params.tags),
        )
        result = await self._lifecycle.upload_document(request)
        return self._to_upload_data(result)

    async def add_text(self, params: AddTextInput) -> AddTextData:
        request = AddTextRequest(
            text=params.text,
            title=params.title,
            source=params.source,
            metadata=params.metadata,
            tags=list(params.tags),
        )
        result = await self._lifecycle.add_text(request)
        upload_data = self._to_upload_data(result)
        return AddTextData(**upload_data.model_dump())

    async def search(self, params: SearchInput) -> SearchData:
        result = await self._search.search(
            params.query,
            top_k=params.top_k,
            candidate_limit=params.candidate_limit,
            rerank_candidate_limit=params.rerank_candidate_limit,
        )
        return self._to_search_data(result)

    async def read_document(self, params: ReadDocumentInput) -> ReadDocumentData:
        ref = None
        page = PageRequest(
            cursor=params.cursor,
            page_bytes=None if params.cursor is not None else params.page_size,
        )
        if params.cursor is None:
            ref = DocumentRef(
                document_id=params.document_id,
                filename=params.filename,
            )
        outcome = await self._lifecycle.read_document(ref, page)
        return self._to_read_data(outcome, params)

    async def download_document(
        self,
        params: DownloadDocumentInput,
    ) -> DownloadDocumentData:
        page = PageRequest(
            cursor=params.cursor,
            page_bytes=None if params.cursor is not None else params.page_size,
        )
        outcome = await self._lifecycle.download_document(
            params.document_id,
            page,
        )
        return self._to_download_data(outcome, params.document_id)

    async def delete_document(
        self,
        params: DeleteDocumentInput,
    ) -> DeleteDocumentData:
        result = await self._lifecycle.delete_document(params.document_id)
        return self._to_delete_data(result)

    async def find_documents(
        self,
        params: FindDocumentsInput,
    ) -> FindDocumentsData:
        limit = (
            self._retrieval_params.find_limit
            if params.limit is None
            else params.limit
        )
        result = await self._lifecycle.find_documents(
            FindQuery(
                filename=params.filename,
                title=params.title,
                limit=limit,
            )
        )
        return self._to_find_data(result)

    async def list_documents(
        self,
        params: ListDocumentsInput,
    ) -> ListDocumentsData:
        limit = (
            self._retrieval_params.list_limit
            if params.limit is None
            else params.limit
        )
        result = await self._lifecycle.list_documents(params.cursor, limit)
        return self._to_list_data(result)

    async def get_stats(self, params: GetStatsInput) -> GetStatsData:
        result = await self._lifecycle.get_stats()
        return self._to_stats_data(result)

    def _validate_semantics(self, name: str, params: Any) -> None:
        if name == "upload_document":
            self._validate_upload_semantics(params)
        elif name == "search":
            self._validate_search_semantics(params)
        elif name == "read_document":
            self._validate_read_semantics(params)
        elif name == "download_document":
            self._validate_download_semantics(params)
        elif name == "find_documents":
            self._validate_find_semantics(params)

    def _validate_upload_semantics(self, params: UploadDocumentInput) -> None:
        filename = params.filename
        if not filename.strip() or len(filename.encode("utf-8")) > _FILENAME_MAX_BYTES:
            raise InvalidArgumentError(reason="invalid_filename", field="filename")
        metadata = params.metadata
        if len(metadata) > _METADATA_MAX_KEYS:
            raise InvalidArgumentError(reason="metadata_too_many_keys", field="metadata")
        for key, value in metadata.items():
            if not 1 <= len(key) <= _METADATA_KEY_MAX_CHARS:
                raise InvalidArgumentError(reason="invalid_metadata_key", field="metadata")
            if isinstance(value, str) and len(value) > _METADATA_STRING_MAX_CHARS:
                raise InvalidArgumentError(reason="metadata_value_too_long", field="metadata")
            if isinstance(value, float) and not math.isfinite(value):
                raise InvalidArgumentError(reason="invalid_metadata_value", field="metadata")
        try:
            serialized = json.dumps(
                metadata,
                ensure_ascii=True,
                allow_nan=False,
                separators=(",", ":"),
            )
        except (TypeError, ValueError) as exc:
            raise InvalidArgumentError(
                reason="invalid_metadata_value",
                field="metadata",
            ) from exc
        if len(serialized.encode("utf-8")) > _METADATA_SERIALIZED_MAX_BYTES:
            raise InvalidArgumentError(reason="metadata_too_large", field="metadata")

    def _validate_search_semantics(self, params: SearchInput) -> None:
        if not params.query.strip():
            raise InvalidArgumentError(reason="empty_query", field="query")
        self._search.resolve_params(
            top_k=params.top_k,
            candidate_limit=params.candidate_limit,
            rerank_candidate_limit=params.rerank_candidate_limit,
        )

    def _validate_read_semantics(self, params: ReadDocumentInput) -> None:
        if params.cursor is not None:
            if (
                params.document_id is not None
                or params.filename is not None
                or params.page_size is not None
            ):
                raise InvalidArgumentError(reason="cursor_invalid", field="cursor")
            return
        if (params.document_id is None) == (params.filename is None):
            raise InvalidArgumentError(reason="ref_invalid", field="document_id")
        self._validate_filename_bytes(params.filename, field="filename")

    def _validate_download_semantics(
        self,
        params: DownloadDocumentInput,
    ) -> None:
        if params.cursor is not None and params.page_size is not None:
            raise InvalidArgumentError(reason="cursor_invalid", field="page_size")

    def _validate_find_semantics(self, params: FindDocumentsInput) -> None:
        if params.filename is None and params.title is None:
            raise InvalidArgumentError(reason="query_required", field="query")
        if params.filename is not None:
            if not params.filename.strip():
                raise InvalidArgumentError(reason="empty", field="filename")
            self._validate_filename_bytes(params.filename, field="filename")
        if params.title is not None and not params.title.strip():
            raise InvalidArgumentError(reason="empty", field="title")

    @staticmethod
    def _validate_filename_bytes(value: str | None, *, field: str) -> None:
        if value is not None and len(value.encode("utf-8")) > _FILENAME_MAX_BYTES:
            raise InvalidArgumentError(reason="too_long", field=field)

    def _to_upload_data(self, result: UploadResult) -> UploadDocumentData:
        return UploadDocumentData(
            knowledge_base=self._context.knowledge_base,
            collection=self._context.collection,
            document_id=result.document_id,
            filename=result.filename,
            title=result.title,
            source=result.source,
            tags=result.tags,
            chunk_count=result.chunk_count,
            status=result.status,
            size_bytes=result.size_bytes,
            normalized_bytes=result.normalized_bytes,
            content_hash=result.content_hash,
            created_at=result.created_at,
            updated_at=result.updated_at,
            duplicate=result.duplicate if self._config.dedup.enabled else None,
        )

    def _to_search_data(self, result: SearchResult) -> SearchData:
        hits = [
            SearchHit(
                document_id=hit.document_id,
                filename=hit.filename,
                title=hit.title,
                source=hit.source,
                tags=hit.tags,
                chunk_index=hit.chunk_index,
                content=hit.content,
                score=hit.score,
                vector_score=hit.vector_score,
                rerank_score=hit.rerank_score,
                rerank_applied=result.rerank_applied,
                rerank_model=result.rerank_model,
                rerank_fallback_used=result.rerank_fallback_used,
            )
            for hit in result.hits
        ]
        return SearchData(
            knowledge_base=self._context.knowledge_base,
            collection=self._context.collection,
            results=hits,
            count=len(hits),
            top_k=result.top_k,
            candidate_limit=result.candidate_limit,
            rerank_candidate_limit=result.rerank_candidate_limit,
            rerank_enabled=result.rerank_enabled,
            rerank_applied=result.rerank_applied,
            rerank_model=result.rerank_model,
            rerank_fallback_used=result.rerank_fallback_used,
            rerank_degraded=result.rerank_degraded,
            rerank_skip_reason=result.rerank_skip_reason,
            rerank_failure_code=result.rerank_failure_code,
        )

    def _to_read_data(
        self,
        outcome: ReadOutcome,
        params: ReadDocumentInput,
    ) -> ReadDocumentData:
        ref = ReadRef(
            document_id=params.document_id,
            filename=params.filename,
        )
        if outcome.state == "document":
            result = outcome.result
            assert result is not None
            state: ReadDocumentState | ReadCandidatesState | ReadNotFoundState = (
                ReadDocumentState(
                    state="document",
                    knowledge_base=self._context.knowledge_base,
                    collection=self._context.collection,
                    document=self._to_read_body(result),
                )
            )
        elif outcome.state == "candidates":
            candidates = [self._to_summary(item) for item in outcome.candidates]
            state = ReadCandidatesState(
                state="candidates",
                knowledge_base=self._context.knowledge_base,
                collection=self._context.collection,
                ref=ref,
                candidates=candidates,
                count=outcome.count,
                has_more=outcome.count > len(candidates),
                message=_CANDIDATES_MESSAGE,
            )
        else:
            state = ReadNotFoundState(
                state="NOT_FOUND",
                knowledge_base=self._context.knowledge_base,
                collection=self._context.collection,
                ref=ref,
                message=_READ_NOT_FOUND_MESSAGE,
            )
        return ReadDocumentData.model_validate(state.model_dump(mode="json"))

    def _to_read_body(self, result: ReadResult) -> ReadDocumentBody:
        document = result.document
        return ReadDocumentBody(
            document_id=document.document_id,
            filename=document.filename,
            title=document.title,
            source=document.source,
            tags=list(document.tags),
            metadata=dict(result.metadata),
            size_bytes=document.size_bytes,
            normalized_bytes=document.normalized_bytes,
            content_hash=result.content_hash,
            hash_algorithm="sha256",
            chunk_count=document.chunk_count,
            created_at=document.created_at,
            updated_at=document.updated_at,
            status="ready",
            content=result.content,
            encoding="utf-8",
            mime_type=_mime_for(document.filename),
            page_index=result.page_index,
            page_bytes=result.page_bytes,
            total_chars=result.total_chars,
            total_bytes=result.total_bytes,
            has_more=result.has_more,
            next_cursor=result.next_cursor,
        )

    def _to_download_data(
        self,
        outcome: DownloadOutcome,
        document_id: str,
    ) -> DownloadDocumentData:
        if outcome.state == "document":
            result = outcome.result
            assert result is not None
            state: DownloadDocumentState | DownloadNotFoundState = (
                DownloadDocumentState(
                    state="document",
                    knowledge_base=self._context.knowledge_base,
                    collection=self._context.collection,
                    document_id=result.document.document_id,
                    filename=result.filename,
                    title=result.document.title,
                    content=result.content,
                    encoding="utf-8",
                    mime_type=_mime_for(result.filename),
                    size_bytes=result.document.size_bytes,
                    normalized_bytes=result.document.normalized_bytes,
                    content_hash=result.content_hash,
                    hash_algorithm="sha256",
                    page_index=result.page_index,
                    page_bytes=result.page_bytes,
                    total_chars=result.total_chars,
                    total_bytes=result.total_bytes,
                    has_more=result.has_more,
                    next_cursor=result.next_cursor,
                )
            )
        else:
            state = DownloadNotFoundState(
                state="NOT_FOUND",
                knowledge_base=self._context.knowledge_base,
                collection=self._context.collection,
                document_id=canonical_uuid(document_id),
                message=_READ_NOT_FOUND_MESSAGE,
            )
        return DownloadDocumentData.model_validate(state.model_dump(mode="json"))

    def _to_delete_data(self, result: DeleteResult) -> DeleteDocumentData:
        deleted = result.status == "deleted"
        return DeleteDocumentData(
            knowledge_base=self._context.knowledge_base,
            collection=self._context.collection,
            document_id=result.document_id,
            deleted=deleted,
            existed_before=deleted,
            chunks_before=result.deleted_chunks if deleted else 0,
            message=_DELETE_MESSAGE if deleted else _DELETE_NOT_FOUND_MESSAGE,
        )

    def _to_find_data(self, result: FindResult) -> FindDocumentsData:
        return FindDocumentsData(
            knowledge_base=self._context.knowledge_base,
            collection=self._context.collection,
            documents=[self._to_summary(item) for item in result.documents],
            count=result.count,
            limit=result.limit,
            has_more=result.has_more,
            truncated=result.truncated,
        )

    def _to_list_data(self, result: PageResult) -> ListDocumentsData:
        return ListDocumentsData(
            knowledge_base=self._context.knowledge_base,
            collection=self._context.collection,
            documents=[self._to_summary(item) for item in result.documents],
            count=result.count,
            limit=result.limit,
            next_cursor=result.next_cursor,
            has_more=result.next_cursor is not None,
            truncated=result.truncated,
            truncated_reason=result.truncated_reason,
        )

    def _to_stats_data(self, result: LifecycleStats) -> GetStatsData:
        return GetStatsData(
            knowledge_base=result.knowledge_base,
            collection=result.collection,
            schema_version=result.schema_version,
            payload_index_version=result.payload_index_version,
            program_version=result.program_version,
            documents=DocumentsStats(
                ready=result.documents.ready,
                processing=result.documents.processing,
                failed=result.documents.failed,
                deleting=result.documents.deleting,
                total=result.documents.total,
            ),
            chunks=ChunksStats(
                visible=result.chunks.visible,
                total=result.chunks.total,
            ),
            latest_ready_created_at=result.latest_ready_created_at,
            latest_ready_updated_at=result.latest_ready_updated_at,
            embedding=EmbeddingStats(
                model=result.embedding.model,
                dim=result.embedding.dim,
                fingerprint_short=result.embedding.fingerprint_short,
                vector_name=result.embedding.vector_name,
                distance=result.embedding.distance.value,
            ),
            chunker_fingerprint_short=result.chunker_fingerprint_short,
        )

    @staticmethod
    def _to_summary(summary: DomainDocumentSummary) -> DocumentSummary:
        return DocumentSummary(
            document_id=summary.document_id,
            filename=summary.filename,
            title=summary.title,
            source=summary.source,
            tags=list(summary.tags),
            size_bytes=summary.size_bytes,
            normalized_bytes=summary.normalized_bytes,
            chunk_count=summary.chunk_count,
            created_at=summary.created_at,
            updated_at=summary.updated_at,
            status="ready",
        )

    def internal_error_outcome(self, request_id: str) -> ToolOutcome:
        """Build the frozen INTERNAL_ERROR envelope for an escaped exception."""

        return failure(
            map_error(
                InternalError(request_id=request_id),
                redactor=self._redactor,
                max_detail_chars=self._max_detail_chars,
            )
        )

    async def _acquire_tool_slot(self) -> None:
        try:
            await asyncio.wait_for(
                self._tool_gate.acquire(),
                timeout=self._acquire_timeout_ms / 1000,
            )
        except TimeoutError as exc:
            raise ConcurrencyError(scope="tool") from exc

    async def _cancel_on_event(
        self,
        event: asyncio.Event,
        task: asyncio.Task[Any],
    ) -> None:
        await event.wait()
        task.cancel()

    def _log_call(
        self,
        ctx: ToolCallContext,
        name: str,
        *,
        started: int,
        outcome: ToolOutcome | None,
        cancelled: bool,
    ) -> None:
        extra: dict[str, object] = {
            "event": "tool_call",
            "request_id": ctx.request_id,
            "tool": name,
            "stage": "tool",
            "duration_ms": self._clock.monotonic_ms() - started,
            "ok": outcome is not None and not outcome.is_error,
            "cancelled": cancelled,
        }
        if outcome is not None and outcome.is_error:
            error = outcome.envelope.get("error")
            if isinstance(error, dict):
                code = error.get("code")
                if isinstance(code, str):
                    extra["code"] = code
        self._logger.info("工具调用完成", extra=extra)


def _mime_for(filename: str) -> str:
    suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix in {"md", "markdown"}:
        return "text/markdown"
    if suffix == "txt":
        return "text/plain"
    return "text/plain"


__all__ = ["ToolHandlers"]
