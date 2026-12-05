"""Read/download workflow, exact filename selection, and integrity checks."""

from __future__ import annotations

import logging
from typing import Literal, cast

from mcppaw_qdrant.config.collection import resolve_collection
from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.domain.dto import DocumentSummary
from mcppaw_qdrant.domain.enums import DocumentStatus
from mcppaw_qdrant.domain.ids import canonical_uuid
from mcppaw_qdrant.domain.ids import content_hash as text_sha256
from mcppaw_qdrant.domain.models import DocumentRecord
from mcppaw_qdrant.domain.text import ascii_lower, nfc
from mcppaw_qdrant.lifecycle.dto import (
    DocumentRef,
    DownloadOutcome,
    DownloadResult,
    PageRequest,
    ReadOutcome,
    ReadResult,
)
from mcppaw_qdrant.lifecycle.pagination import CursorCodec, ReadCursor, slice_page
from mcppaw_qdrant.runtime.clock import Clock
from mcppaw_qdrant.runtime.errors import (
    DataInconsistentError,
    InvalidArgumentError,
    InvalidCursorError,
)
from mcppaw_qdrant.storage.ports import VectorRepository

_PAGE_DEFAULT_BYTES = 65536
_PAGE_MIN_BYTES = 4096
_PAGE_MAX_BYTES = 262144
_FILENAME_MAX_CHARS = 255
_FILENAME_MAX_BYTES = 255
_CANDIDATE_LIMIT = 51
_CANDIDATE_RETURN = 50


class ReadWorkflow:
    """Read/download a ready document without touching any write path."""

    def __init__(
        self,
        *,
        config: AppConfig,
        repo: VectorRepository,
        clock: Clock,
        logger: logging.Logger,
    ) -> None:
        self._config = config
        self._repo = repo
        self._clock = clock
        self._logger = logger
        self._collection = resolve_collection(
            knowledge_base_name=config.knowledge_base.name,
            override=config.qdrant.collection,
        )
        self._codec = CursorCodec(collection=self._collection, clock=clock)

    async def read(self, ref: DocumentRef | None, page: PageRequest) -> ReadOutcome:
        if page.cursor is not None:
            if ref is not None:
                raise InvalidArgumentError(reason="ref_invalid", field="ref")
            self._validate_continuation_page(page)
            cursor = self._codec.decode_read(page.cursor)
            if cursor.op != "read":
                raise InvalidCursorError(reason="op_mismatch", expected_op="read")
            document = await self._repo.get_document(cursor.document_id, include_content=True)
            if not self._is_readable(document):
                return ReadOutcome(state="NOT_FOUND", count=0)
            assert document is not None
            return ReadOutcome(
                state="document",
                result=await self._build_result(
                    document,
                    offset=cursor.offset,
                    page_bytes=cursor.page_size,
                    page_index=cursor.page_no,
                    continuation=cursor,
                    operation="read",
                ),
                count=1,
            )

        if ref is None:
            raise InvalidArgumentError(reason="ref_invalid", field="ref")
        document_id, filename = self._select_ref(ref)
        page_bytes = self._first_page_bytes(page)
        offset = page.offset

        if document_id is not None:
            document = await self._repo.get_document(document_id, include_content=True)
        else:
            assert filename is not None
            query = ascii_lower(nfc(filename))
            candidates = await self._repo.find_ready_by_filename_exact(query, _CANDIDATE_LIMIT)
            if not candidates:
                return ReadOutcome(state="NOT_FOUND", count=0)
            if len(candidates) >= 2:
                return ReadOutcome(
                    state="candidates",
                    candidates=[
                        _summary(candidate) for candidate in candidates[:_CANDIDATE_RETURN]
                    ],
                    count=len(candidates),
                )
            selected = await self._repo.get_document(
                candidates[0].document_id, include_content=True
            )
            document = selected

        if not self._is_readable(document):
            return ReadOutcome(state="NOT_FOUND", count=0)
        assert document is not None
        return ReadOutcome(
            state="document",
            result=await self._build_result(
                document,
                offset=offset,
                page_bytes=page_bytes,
                page_index=1,
                continuation=None,
                operation="read",
            ),
            count=1,
        )

    async def download(self, document_id: str, page: PageRequest) -> DownloadOutcome:
        canonical = self._canonical_document_id(document_id)
        if page.cursor is not None:
            self._validate_continuation_page(page)
            cursor = self._codec.decode_read(page.cursor, expected_document_id=canonical)
            if cursor.op != "download":
                raise InvalidCursorError(reason="op_mismatch", expected_op="download")
            document = await self._repo.get_document(cursor.document_id, include_content=True)
            if not self._is_readable(document):
                return DownloadOutcome(state="NOT_FOUND")
            assert document is not None
            return DownloadOutcome(
                state="document",
                result=cast(
                    DownloadResult,
                    await self._build_result(
                        document,
                        offset=cursor.offset,
                        page_bytes=cursor.page_size,
                        page_index=cursor.page_no,
                        continuation=cursor,
                        operation="download",
                    ),
                ),
            )

        page_bytes = self._first_page_bytes(page)
        document = await self._repo.get_document(canonical, include_content=True)
        if not self._is_readable(document):
            return DownloadOutcome(state="NOT_FOUND")
        assert document is not None
        return DownloadOutcome(
            state="document",
            result=cast(
                DownloadResult,
                await self._build_result(
                    document,
                    offset=page.offset,
                    page_bytes=page_bytes,
                    page_index=1,
                    continuation=None,
                    operation="download",
                ),
            ),
        )

    async def _build_result(
        self,
        document: DocumentRecord,
        *,
        offset: int,
        page_bytes: int,
        page_index: int,
        continuation: ReadCursor | None,
        operation: Literal["read", "download"],
    ) -> ReadResult | DownloadResult:
        content = document.content
        if content is None:
            raise DataInconsistentError(document_id=document.document_id, field="content")
        encoded = content.encode("utf-8")
        if text_sha256(content) != document.content_hash:
            raise DataInconsistentError(document_id=document.document_id, field="content_hash")
        if document.normalized_bytes != len(encoded):
            raise DataInconsistentError(document_id=document.document_id, field="normalized_bytes")
        total_chars = len(content)
        total_bytes = document.normalized_bytes
        if continuation is not None:
            if (
                continuation.total != total_chars
                or continuation.content_hash != document.content_hash
            ):
                raise InvalidCursorError(reason="content_changed")
        if not 0 <= offset <= total_chars:
            if continuation is None:
                raise InvalidArgumentError(reason="offset_out_of_range", field="offset")
            raise InvalidCursorError(reason="offset_out_of_range")

        page = slice_page(content, offset=offset, page_bytes=page_bytes)
        has_more = page.next_offset is not None
        next_cursor: str | None = None
        if has_more:
            assert page.next_offset is not None
            next_cursor = self._codec.encode_read(
                ReadCursor(
                    v=1,
                    op=operation,
                    collection=self._collection,
                    document_id=document.document_id,
                    offset=page.next_offset,
                    page_no=page_index + 1,
                    total=total_chars,
                    content_hash=document.content_hash,
                    page_size=page_bytes,
                    iat=self._clock.now_utc(),
                )
            )

        summary = _summary(document)
        if operation == "download":
            return DownloadResult(
                document=summary,
                metadata=dict(document.metadata),
                content=page.content,
                offset=offset,
                next_offset=page.next_offset,
                total_chars=total_chars,
                total_bytes=total_bytes,
                page_bytes=page.page_bytes,
                content_hash=document.content_hash,
                has_more=has_more,
                page_index=page_index,
                next_cursor=next_cursor,
                filename=document.filename,
            )
        return ReadResult(
            document=summary,
            metadata=dict(document.metadata),
            content=page.content,
            offset=offset,
            next_offset=page.next_offset,
            total_chars=total_chars,
            total_bytes=total_bytes,
            page_bytes=page.page_bytes,
            content_hash=document.content_hash,
            has_more=has_more,
            page_index=page_index,
            next_cursor=next_cursor,
        )

    def _select_ref(self, ref: DocumentRef) -> tuple[str | None, str | None]:
        has_id = ref.document_id is not None
        has_filename = ref.filename is not None
        if has_id == has_filename:
            raise InvalidArgumentError(reason="ref_invalid", field="ref")
        if has_id:
            assert ref.document_id is not None
            return self._canonical_document_id(ref.document_id), None
        assert ref.filename is not None
        filename = ref.filename
        if not filename:
            raise InvalidArgumentError(reason="empty", field="filename")
        if (
            len(filename) > _FILENAME_MAX_CHARS
            or len(filename.encode("utf-8")) > _FILENAME_MAX_BYTES
        ):
            raise InvalidArgumentError(reason="too_long", field="filename")
        return None, filename

    @staticmethod
    def _canonical_document_id(document_id: str) -> str:
        try:
            return canonical_uuid(document_id)
        except ValueError as exc:
            raise InvalidArgumentError(reason="invalid_uuid", field="document_id") from exc

    @staticmethod
    def _first_page_bytes(page: PageRequest) -> int:
        value = _PAGE_DEFAULT_BYTES if page.page_bytes is None else page.page_bytes
        if not _PAGE_MIN_BYTES <= value <= _PAGE_MAX_BYTES:
            raise InvalidArgumentError(reason="invalid_page_size", field="page_bytes")
        return value

    @staticmethod
    def _validate_continuation_page(page: PageRequest) -> None:
        if page.page_bytes is not None:
            raise InvalidArgumentError(reason="cursor_invalid", field="page_bytes")
        if page.offset != 0:
            raise InvalidArgumentError(reason="cursor_invalid", field="offset")

    @staticmethod
    def _is_readable(document: DocumentRecord | None) -> bool:
        return document is not None and document.status == DocumentStatus.READY and document.visible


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


__all__ = ["ReadWorkflow"]
