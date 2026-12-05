"""Chunk payload, visibility, cleanup, and repair primitives."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import ValidationError
from qdrant_client import models as qm

from mcppaw_qdrant.domain.enums import RecordType
from mcppaw_qdrant.domain.models import CHUNK_PAYLOAD_ALL, ChunkRecord
from mcppaw_qdrant.runtime.errors import (
    CompatibilityError,
    ErrorCode,
    StorageError,
    render_message,
)
from mcppaw_qdrant.storage.client import QdrantClientHandle, _IncompleteUpdate
from mcppaw_qdrant.storage.filters import (
    chunk_by_doc,
    chunk_by_doc_token,
    chunk_filter,
    chunk_ids_filter,
    with_has_id,
)
from mcppaw_qdrant.storage.ports import ChunkFilter

_CHUNK_POINT_MAX_BYTES = 4 * 1024 * 1024


def _payload_error() -> StorageError:
    return StorageError(
        ErrorCode.QDRANT_ERROR,
        render_message(ErrorCode.QDRANT_ERROR, stage="upsert", http_status=None),
        retryable=False,
        details={"stage": "upsert"},
    )


def _dimension_mismatch(expected: int, actual: int) -> CompatibilityError:
    return CompatibilityError(
        ErrorCode.DIMENSION_MISMATCH,
        render_message(ErrorCode.DIMENSION_MISMATCH, expected=expected, actual=actual),
        details={"expected": expected, "actual": actual, "source": "embedding_response"},
    )


def _ensure_completed(result: qm.UpdateResult) -> None:
    if result.status != qm.UpdateStatus.COMPLETED:
        raise _IncompleteUpdate()


def _parse_chunk(payload: Mapping[str, Any] | None) -> ChunkRecord:
    if payload is None or payload.get("record_type") != RecordType.CHUNK.value:
        raise _payload_error()
    try:
        return ChunkRecord.model_validate(payload)
    except ValidationError as exc:
        raise _payload_error() from exc


def _point_bytes(point: qm.PointStruct) -> int:
    serialized = json.dumps(point.model_dump(mode="json"), ensure_ascii=True, separators=(",", ":"))
    return len(serialized.encode())


async def upsert_chunks(
    handle: QdrantClientHandle,
    collection: str,
    chunks: Sequence[ChunkRecord],
    *,
    batch_size: int,
) -> None:
    if not chunks:
        return
    vectors: list[list[float]] = []
    for chunk in chunks:
        vector = chunk.vector
        if vector is None or len(vector) == 0:
            raise _payload_error()
        vectors.append(vector)
    dim = len(vectors[0])
    for vector in vectors[1:]:
        if len(vector) != dim:
            raise _dimension_mismatch(dim, len(vector))

    async def _flush(points: list[qm.PointStruct]) -> None:
        async def _upsert() -> None:
            result = await handle.client.upsert(collection, points, wait=True)
            _ensure_completed(result)

        await handle._execute("upsert_chunks", _upsert, stage="upsert", retry="write")

    batch: list[qm.PointStruct] = []
    batch_bytes = 0
    for chunk, vector in zip(chunks, vectors, strict=True):
        payload = chunk.model_dump(mode="json", exclude={"vector"})
        point = qm.PointStruct(
            id=chunk.chunk_id,
            vector={"dense": vector},
            payload=payload,
        )
        point_bytes = _point_bytes(point)
        if batch and (
            len(batch) >= batch_size or batch_bytes + point_bytes > _CHUNK_POINT_MAX_BYTES
        ):
            await _flush(batch)
            batch = []
            batch_bytes = 0
        if point_bytes > _CHUNK_POINT_MAX_BYTES:
            raise StorageError(
                ErrorCode.QDRANT_REQUEST_TOO_LARGE,
                render_message(
                    ErrorCode.QDRANT_REQUEST_TOO_LARGE,
                    actual_bytes=point_bytes,
                    max_bytes=_CHUNK_POINT_MAX_BYTES,
                ),
                retryable=False,
                details={
                    "actual_bytes": point_bytes,
                    "max_bytes": _CHUNK_POINT_MAX_BYTES,
                },
            )
        batch.append(point)
        batch_bytes += point_bytes
    if batch:
        await _flush(batch)


async def set_chunks_visibility(
    handle: QdrantClientHandle,
    collection: str,
    document_id: str,
    visible: bool,
    *,
    writer_token: str | None = None,
) -> int:
    target = chunk_filter(document_id=document_id, writer_token=writer_token)
    payload: dict[str, Any] = {"visible": visible}

    async def _set() -> None:
        result = await handle.client.set_payload(collection, payload, target, wait=True)
        _ensure_completed(result)

    await handle._execute("set_chunks_visibility", _set, stage="upsert", retry="write")
    return await count_chunks(handle, collection, document_id, visible)


async def delete_chunks(
    handle: QdrantClientHandle,
    collection: str,
    document_id: str,
    writer_token: str | None = None,
) -> int:
    deleted = await count_chunks(handle, collection, document_id, None)
    target = (
        chunk_by_doc(document_id)
        if writer_token is None
        else chunk_by_doc_token(document_id, writer_token)
    )

    async def _delete() -> None:
        result = await handle.client.delete(collection, target, wait=True)
        _ensure_completed(result)

    await handle._execute("delete_chunks", _delete, stage="delete", retry="write")
    return deleted


async def delete_chunk_points(
    handle: QdrantClientHandle,
    collection: str,
    chunk_ids: Sequence[str],
    *,
    batch_size: int,
) -> int:
    ids = list(dict.fromkeys(chunk_ids))
    if not ids:
        return 0

    async def _count() -> int:
        result = await handle.client.count(
            collection, count_filter=chunk_ids_filter(ids), exact=True
        )
        return int(result.count)

    before = await handle._execute("count_chunk_points", _count, stage="count", retry="read")
    step = max(1, batch_size)
    for start in range(0, len(ids), step):
        batch = ids[start : start + step]
        selector = qm.FilterSelector(filter=chunk_ids_filter(batch))

        async def _delete(selector: qm.FilterSelector = selector) -> None:
            result = await handle.client.delete(collection, selector, wait=True)
            _ensure_completed(result)

        await handle._execute("delete_chunk_points", _delete, stage="delete", retry="write")
    return before


async def scroll_chunks(
    handle: QdrantClientHandle,
    collection: str,
    filter: ChunkFilter,
    limit: int,
    offset: str | None,
) -> tuple[list[ChunkRecord], str | None]:
    target = chunk_filter(
        document_id=filter.document_id,
        visible=filter.visible,
        filename_lower_substring=filter.filename_lower_substring,
        title_lower_substring=filter.title_lower_substring,
        writer_token=filter.writer_token,
    )

    async def _scroll() -> tuple[list[qm.Record], object]:
        return await handle.client.scroll(
            collection,
            scroll_filter=target,
            limit=limit,
            offset=offset,
            with_payload=list(CHUNK_PAYLOAD_ALL),
            with_vectors=False,
        )

    records, next_offset = await handle._execute(
        "scroll_chunks", _scroll, stage="scroll", retry="read"
    )
    chunks = [_parse_chunk(record.payload) for record in records]
    return chunks, str(next_offset) if next_offset is not None else None


async def count_chunks(
    handle: QdrantClientHandle,
    collection: str,
    document_id: str,
    visible: bool | None,
) -> int:
    target = (
        chunk_by_doc(document_id)
        if visible is None
        else chunk_filter(document_id=document_id, visible=visible)
    )

    async def _count() -> int:
        result = await handle.client.count(collection, count_filter=target, exact=True)
        return int(result.count)

    return await handle._execute("count_chunks", _count, stage="count", retry="read")


async def repair_chunk_commit(
    handle: QdrantClientHandle,
    collection: str,
    chunk_ids: Sequence[str],
    *,
    writer_token: str,
    visible: bool,
) -> int:
    ids = list(dict.fromkeys(chunk_ids))
    if not ids:
        return 0
    target = chunk_ids_filter(ids)

    async def _count_target() -> int:
        result = await handle.client.count(collection, count_filter=target, exact=True)
        return int(result.count)

    before = await handle._execute(
        "repair_chunk_commit_count", _count_target, stage="count", retry="read"
    )
    if before == 0:
        return 0
    payload: dict[str, Any] = {"writer_token": writer_token, "visible": visible}

    async def _set() -> None:
        result = await handle.client.set_payload(collection, payload, target, wait=True)
        _ensure_completed(result)

    await handle._execute("repair_chunk_commit", _set, stage="upsert", retry="write")
    committed = with_has_id(chunk_filter(writer_token=writer_token, visible=visible), ids)

    async def _count_committed() -> int:
        result = await handle.client.count(collection, count_filter=committed, exact=True)
        return int(result.count)

    return await handle._execute(
        "repair_chunk_commit_verify", _count_committed, stage="count", retry="read"
    )
