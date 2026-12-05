"""Document read/write primitives over Qdrant."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import ValidationError
from qdrant_client import models as qm

from mcppaw_qdrant.config.models import FindBackend
from mcppaw_qdrant.domain.constants import LIST_TIE_HARD_LIMIT, QDRANT_MAX_REQUEST_BYTES
from mcppaw_qdrant.domain.dto import FindPage, FindQuery, ListCursor, Page
from mcppaw_qdrant.domain.enums import DocumentStatus, RecordType
from mcppaw_qdrant.domain.models import (
    DOC_PAYLOAD_SUMMARY,
    DocumentPatch,
    DocumentRecord,
)
from mcppaw_qdrant.runtime.errors import (
    ErrorCode,
    McpawError,
    StorageError,
    render_message,
)
from mcppaw_qdrant.storage.client import QdrantClientHandle, _IncompleteUpdate
from mcppaw_qdrant.storage.filters import (
    DOCUMENT_READY,
    document_by_id,
    document_by_status,
    document_filter,
    with_expired_lease,
    with_writer_token,
)

_SCROLL_BATCH = 256
_RETRIEVE_BATCH = 256


class SubstringUnsupported(Exception):
    """Server-side ``MatchSubstring`` is unavailable; the caller falls back to scroll."""


def _payload_error() -> StorageError:
    return StorageError(
        ErrorCode.QDRANT_ERROR,
        render_message(ErrorCode.QDRANT_ERROR, stage="upsert", http_status=None),
        retryable=False,
        details={"stage": "upsert"},
    )


def _ensure_completed(result: qm.UpdateResult) -> None:
    if result.status != qm.UpdateStatus.COMPLETED:
        raise _IncompleteUpdate()


def _parse_document(payload: Mapping[str, Any] | None) -> DocumentRecord:
    if payload is None or payload.get("record_type") != RecordType.DOCUMENT.value:
        raise _payload_error()
    data = dict(payload)
    # Summary reads omit content; Qdrant set_payload also drops keys set to null.
    # Nullable fields therefore come back absent and mean None.
    for field in (
        "content",
        "lease_expires_at",
        "heartbeat_at",
        "deleting_at",
        "error",
    ):
        data.setdefault(field, None)
    try:
        return DocumentRecord.model_validate(data)
    except ValidationError as exc:
        raise _payload_error() from exc


def _is_unsupported(exc: BaseException) -> bool:
    if isinstance(exc, AssertionError):
        return True
    if isinstance(exc, McpawError):
        return exc.details.get("http_status") == 400
    return False


async def _scroll_records(
    handle: QdrantClientHandle,
    collection: str,
    scroll_filter: qm.Filter,
    *,
    limit: int,
    offset: str | None,
    order_by: qm.OrderBy | None = None,
) -> tuple[list[qm.Record], str | None]:
    async def _scroll() -> tuple[list[qm.Record], object]:
        if order_by is None:
            return await handle.client.scroll(
                collection,
                scroll_filter=scroll_filter,
                limit=limit,
                offset=offset,
                with_payload=list(DOC_PAYLOAD_SUMMARY),
                with_vectors=False,
            )
        return await handle.client.scroll(
            collection,
            scroll_filter=scroll_filter,
            limit=limit,
            offset=offset,
            order_by=order_by,
            with_payload=list(DOC_PAYLOAD_SUMMARY),
            with_vectors=False,
        )

    records, next_offset = await handle._execute(
        "scroll_documents", _scroll, stage="scroll", retry="read"
    )
    return records, str(next_offset) if next_offset is not None else None


def _document_point(doc: DocumentRecord, *, max_request_bytes: int) -> qm.PointStruct:
    payload = doc.model_dump(mode="json")
    actual_bytes = len(json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode())
    max_bytes = min(max_request_bytes, QDRANT_MAX_REQUEST_BYTES)
    if actual_bytes > max_bytes:
        raise StorageError(
            ErrorCode.QDRANT_REQUEST_TOO_LARGE,
            render_message(
                ErrorCode.QDRANT_REQUEST_TOO_LARGE,
                actual_bytes=actual_bytes,
                max_bytes=max_bytes,
            ),
            retryable=False,
            details={"actual_bytes": actual_bytes, "max_bytes": max_bytes},
        )
    return qm.PointStruct(id=doc.document_id, vector={}, payload=payload)


async def upsert_document(
    handle: QdrantClientHandle,
    collection: str,
    doc: DocumentRecord,
    *,
    max_request_bytes: int,
) -> None:
    point = _document_point(doc, max_request_bytes=max_request_bytes)

    async def _upsert() -> None:
        result = await handle.client.upsert(collection, [point], wait=True)
        _ensure_completed(result)

    await handle._execute("upsert_document", _upsert, stage="upsert", retry="write")
    post = await get_document(handle, collection, doc.document_id, False)
    if post is None or post.document_id != doc.document_id:
        raise _payload_error()


async def claim_processing_document(
    handle: QdrantClientHandle,
    collection: str,
    doc: DocumentRecord,
    *,
    retry_from: DocumentRecord | None,
    max_request_bytes: int,
) -> DocumentRecord | None:
    """Atomically insert a processing document, or conditionally retry one.

    Fresh claims use Qdrant ``insert_only`` so an existing READY/visible point
    is never overwritten.  Retries use ``update_only`` with a filter pinned to
    the old status and writer token, so a concurrent commit wins.  The caller
    receives ``None`` only when the point now belongs to ``doc.writer_token``;
    otherwise it receives the current document for duplicate/conflict mapping.
    """
    point = _document_point(doc, max_request_bytes=max_request_bytes)
    update_mode = qm.UpdateMode.INSERT_ONLY
    update_filter: qm.Filter | None = None
    if retry_from is not None and retry_from.status in (
        DocumentStatus.FAILED,
        DocumentStatus.PROCESSING,
    ):
        update_mode = qm.UpdateMode.UPDATE_ONLY
        update_filter = with_writer_token(
            document_filter(
                record_type=RecordType.DOCUMENT,
                document_id=doc.document_id,
                status=retry_from.status,
            ),
            retry_from.writer_token,
        )
        if retry_from.status == DocumentStatus.PROCESSING:
            # A stale retry snapshot must not steal a live lease.  Treat a
            # missing lease as expired (design ) but require an expired
            # timestamp otherwise.
            update_filter = with_expired_lease(update_filter, now=handle._clock.now_utc())

    async def _claim() -> None:
        result = await handle.client.upsert(
            collection,
            [point],
            wait=True,
            update_filter=update_filter,
            update_mode=update_mode,
        )
        _ensure_completed(result)

    await handle._execute("claim_processing_document", _claim, stage="upsert", retry="write")
    current = await get_document(handle, collection, doc.document_id, False)
    if (
        current is not None
        and current.writer_token == doc.writer_token
        and current.status == DocumentStatus.PROCESSING
    ):
        return None
    return current


async def get_document(
    handle: QdrantClientHandle,
    collection: str,
    document_id: str,
    include_content: bool,
) -> DocumentRecord | None:
    selector: bool | list[str] = True if include_content else list(DOC_PAYLOAD_SUMMARY)

    async def _retrieve() -> list[qm.Record]:
        return await handle.client.retrieve(
            collection,
            [document_id],
            with_payload=selector,
            with_vectors=False,
        )

    records = await handle._execute("get_document", _retrieve, stage="upsert", retry="read")
    if not records:
        return None
    return _parse_document(records[0].payload)


async def get_documents(
    handle: QdrantClientHandle,
    collection: str,
    document_ids: Sequence[str],
    include_content: bool,
) -> list[DocumentRecord]:
    if not document_ids:
        return []
    unique_ids = list(dict.fromkeys(document_ids))
    selector: bool | list[str] = True if include_content else list(DOC_PAYLOAD_SUMMARY)
    found: dict[str, DocumentRecord] = {}
    for start in range(0, len(unique_ids), _RETRIEVE_BATCH):
        batch = unique_ids[start : start + _RETRIEVE_BATCH]

        async def _retrieve(ids: list[str] = batch) -> list[qm.Record]:
            return await handle.client.retrieve(
                collection,
                ids,
                with_payload=selector,
                with_vectors=False,
            )

        records = await handle._execute("get_documents", _retrieve, stage="upsert", retry="read")
        for record in records:
            key = str(record.id)
            if key in found:
                continue
            found[key] = _parse_document(record.payload)
    return [found[doc_id] for doc_id in unique_ids if doc_id in found]


async def update_document(
    handle: QdrantClientHandle,
    collection: str,
    document_id: str,
    patch: DocumentPatch,
    writer_token: str | None = None,
) -> bool:
    pre = await get_document(handle, collection, document_id, False)
    if pre is None:
        return False
    if writer_token is not None and (
        pre.writer_token != writer_token or pre.status != DocumentStatus.PROCESSING
    ):
        return False
    payload = patch.model_dump(mode="json", exclude_unset=True)
    if not payload:
        return True
    fence = document_filter(
        record_type=RecordType.DOCUMENT,
        document_id=document_id,
        status=DocumentStatus.PROCESSING if writer_token is not None else None,
    )
    if writer_token is not None:
        fence = with_writer_token(fence, writer_token)

    async def _set() -> None:
        result = await handle.client.set_payload(collection, payload, fence, wait=True)
        _ensure_completed(result)

    await handle._execute("update_document", _set, stage="upsert", retry="write")

    post = await get_document(handle, collection, document_id, False)
    if post is None:
        return False
    post_payload = post.model_dump(mode="json")
    for key, value in payload.items():
        if post_payload.get(key) != value:
            return False
    if writer_token is not None and post.writer_token != writer_token:
        return False
    return True


async def _find_substring(
    handle: QdrantClientHandle,
    collection: str,
    query: FindQuery,
    *,
    list_tie_buffer: int,
) -> FindPage:
    scroll_filter = document_filter(
        record_type=RecordType.DOCUMENT,
        status=DocumentStatus.READY,
        visible=True,
        filename_lower_substring=query.filename or None,
        title_lower_substring=query.title or None,
    )
    order_by = qm.OrderBy(key="created_at", direction=qm.Direction.DESC)
    try:
        records, _ = await _scroll_records(
            handle,
            collection,
            scroll_filter,
            limit=query.limit + list_tie_buffer,
            offset=None,
            order_by=order_by,
        )
    except (AssertionError, McpawError) as exc:
        if _is_unsupported(exc):
            raise SubstringUnsupported() from exc
        raise
    documents = [_parse_document(record.payload) for record in records]
    documents.sort(key=lambda doc: (doc.created_at, doc.document_id), reverse=True)
    return FindPage(
        items=documents[: query.limit],
        has_more=len(documents) > query.limit,
        truncated=False,
    )


async def _find_scroll(
    handle: QdrantClientHandle,
    collection: str,
    query: FindQuery,
    scan_limit: int,
) -> FindPage:
    collected: list[DocumentRecord] = []
    seen = 0
    offset: str | None = None
    while seen < scan_limit:
        records, offset = await _scroll_records(
            handle,
            collection,
            DOCUMENT_READY,
            limit=min(_SCROLL_BATCH, scan_limit - seen),
            offset=offset,
        )
        if not records:
            offset = None
            break
        seen += len(records)
        for record in records:
            document = _parse_document(record.payload)
            if query.filename and query.filename not in document.filename_lower:
                continue
            if query.title and query.title not in document.title_lower:
                continue
            collected.append(document)
        if offset is None:
            break
    truncated = seen >= scan_limit and offset is not None
    collected.sort(key=lambda doc: (doc.created_at, doc.document_id), reverse=True)
    return FindPage(
        items=collected[: query.limit],
        has_more=len(collected) > query.limit,
        truncated=truncated,
    )


async def find_documents(
    handle: QdrantClientHandle,
    collection: str,
    query: FindQuery,
    scan_limit: int,
    *,
    backend: FindBackend | None,
    substring_supported: bool,
    list_tie_buffer: int,
) -> FindPage:
    if backend is FindBackend.SUBSTRING and substring_supported:
        return await _find_substring(handle, collection, query, list_tie_buffer=list_tie_buffer)
    return await _find_scroll(handle, collection, query, scan_limit)


async def list_documents(
    handle: QdrantClientHandle,
    collection: str,
    cursor: ListCursor | None,
    limit: int,
    *,
    list_tie_buffer: int,
) -> Page[DocumentRecord]:
    collected: list[DocumentRecord] = []
    scanned = 0
    offset: str | None = None
    exhausted = False
    fallback_top = False
    while len(collected) <= limit and scanned < LIST_TIE_HARD_LIMIT:
        remaining = LIST_TIE_HARD_LIMIT - scanned
        first_batch = limit + list_tie_buffer if scanned == 0 else _SCROLL_BATCH
        batch = max(1, min(first_batch, remaining))
        use_start_from = cursor is not None and not fallback_top and offset is None
        order_by = (
            None
            if fallback_top
            else qm.OrderBy(
                key="created_at",
                direction=qm.Direction.DESC,
                start_from=cursor.created_at if use_start_from and cursor else None,
            )
        )
        try:
            records, next_offset = await _scroll_records(
                handle,
                collection,
                DOCUMENT_READY,
                limit=batch,
                offset=offset,
                order_by=order_by,
            )
        except (AssertionError, McpawError) as exc:
            if fallback_top or not _is_unsupported(exc):
                raise
            fallback_top = True
            offset = None
            collected = []
            scanned = 0
            continue
        if not records:
            exhausted = True
            offset = None
            break
        scanned += len(records)
        for record in records:
            document = _parse_document(record.payload)
            if cursor is not None and not (
                (document.created_at, document.document_id)
                < (cursor.created_at, cursor.document_id)
            ):
                continue
            collected.append(document)
        offset = next_offset
        if offset is None:
            exhausted = True
            break
    collected.sort(key=lambda doc: (doc.created_at, doc.document_id), reverse=True)
    page = collected[:limit]
    truncated = scanned >= LIST_TIE_HARD_LIMIT and not exhausted
    has_more = len(collected) > limit or (truncated and bool(page))
    next_cursor = (
        ListCursor(created_at=page[-1].created_at, document_id=page[-1].document_id)
        if has_more and page
        else None
    )
    return Page[DocumentRecord](
        items=page,
        next_cursor=next_cursor,
        truncated=truncated,
        truncated_reason="LIST_TIE_LIMIT" if truncated else None,
    )


async def list_documents_by_status(
    handle: QdrantClientHandle,
    collection: str,
    status: DocumentStatus,
    limit: int,
    offset: str | None,
) -> tuple[list[DocumentRecord], str | None]:
    scroll_filter = document_by_status(status)

    async def _scroll() -> tuple[list[qm.Record], object]:
        return await handle.client.scroll(
            collection,
            scroll_filter=scroll_filter,
            limit=limit,
            offset=offset,
            with_payload=list(DOC_PAYLOAD_SUMMARY),
            with_vectors=False,
        )

    records, next_offset = await handle._execute(
        "list_documents_by_status", _scroll, stage="scroll", retry="read"
    )
    documents = [_parse_document(record.payload) for record in records]
    return documents, str(next_offset) if next_offset is not None else None


async def find_ready_by_filename_exact(
    handle: QdrantClientHandle,
    collection: str,
    filename_lower: str,
    limit: int,
) -> list[DocumentRecord]:
    if limit <= 0:
        return []
    scroll_filter = document_filter(
        record_type=RecordType.DOCUMENT,
        status=DocumentStatus.READY,
        visible=True,
        filename_lower_exact=filename_lower,
    )
    order_by = qm.OrderBy(key="created_at", direction=qm.Direction.DESC)
    records, _ = await _scroll_records(
        handle,
        collection,
        scroll_filter,
        limit=limit,
        offset=None,
        order_by=order_by,
    )
    documents = [_parse_document(record.payload) for record in records]
    documents.sort(key=lambda doc: (doc.created_at, doc.document_id), reverse=True)
    return documents[:limit]


async def delete_document(
    handle: QdrantClientHandle,
    collection: str,
    document_id: str,
) -> bool:
    target = document_by_id(document_id)

    async def _delete() -> None:
        result = await handle.client.delete(collection, target, wait=True)
        _ensure_completed(result)

    await handle._execute("delete_document", _delete, stage="delete", retry="write")
    return await get_document(handle, collection, document_id, False) is None
