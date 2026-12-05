"""Search, count, and latest-timestamp queries over Qdrant."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from qdrant_client import models as qm

from mcppaw_qdrant.domain.models import (
    CHUNK_PAYLOAD_ALL,
    DOC_PAYLOAD_SUMMARY,
    ChunkHit,
)
from mcppaw_qdrant.storage.chunks import _parse_chunk
from mcppaw_qdrant.storage.client import QdrantClientHandle
from mcppaw_qdrant.storage.documents import _parse_document
from mcppaw_qdrant.storage.filters import (
    CHUNK_VISIBLE,
    DOCUMENT_READY,
    document_filter,
)
from mcppaw_qdrant.storage.ports import RecordFilter


def _to_hit(point: qm.ScoredPoint) -> ChunkHit:
    chunk = _parse_chunk(point.payload)
    return ChunkHit(
        document_id=chunk.document_id,
        filename=chunk.filename,
        title=chunk.title,
        source=chunk.source,
        tags=chunk.tags,
        chunk_index=chunk.chunk_index,
        content=chunk.content,
        score=point.score,
        vector_score=point.score,
        rerank_score=None,
        heading_path=chunk.heading_path,
        start_offset=chunk.start_offset,
        end_offset=chunk.end_offset,
        content_hash=chunk.content_hash,
    )


async def search_chunks(
    handle: QdrantClientHandle,
    collection: str,
    vector: Sequence[float],
    limit: int,
    score_threshold: float | None,
) -> list[ChunkHit]:
    async def _query() -> list[qm.ScoredPoint]:
        if score_threshold is None:
            response = await handle.client.query_points(
                collection,
                query=list(vector),
                using="dense",
                limit=limit,
                query_filter=CHUNK_VISIBLE,
                with_payload=list(CHUNK_PAYLOAD_ALL),
                with_vectors=False,
            )
        else:
            response = await handle.client.query_points(
                collection,
                query=list(vector),
                using="dense",
                limit=limit,
                query_filter=CHUNK_VISIBLE,
                with_payload=list(CHUNK_PAYLOAD_ALL),
                with_vectors=False,
                score_threshold=score_threshold,
            )
        return list(response.points)

    points = await handle._execute("search_chunks", _query, stage="search", retry="read")
    return [_to_hit(point) for point in points]


async def count(
    handle: QdrantClientHandle,
    collection: str,
    filter: RecordFilter,
) -> int:
    target = document_filter(
        record_type=filter.record_type,
        status=filter.status,
        document_id=filter.document_id,
        visible=filter.visible,
    )

    async def _count() -> int:
        result = await handle.client.count(collection, count_filter=target, exact=True)
        return int(result.count)

    return await handle._execute("count", _count, stage="count", retry="read")


async def latest_ready_timestamps(
    handle: QdrantClientHandle,
    collection: str,
) -> tuple[datetime | None, datetime | None]:
    async def _latest(key: str) -> datetime | None:
        order_by = qm.OrderBy(key=key, direction=qm.Direction.DESC)

        async def _scroll() -> list[qm.Record]:
            records, _ = await handle.client.scroll(
                collection,
                scroll_filter=DOCUMENT_READY,
                limit=1,
                order_by=order_by,
                with_payload=list(DOC_PAYLOAD_SUMMARY),
                with_vectors=False,
            )
            return records

        records = await handle._execute(
            "latest_ready_timestamps", _scroll, stage="scroll", retry="read"
        )
        if not records:
            return None
        document = _parse_document(records[0].payload)
        return document.created_at if key == "created_at" else document.updated_at

    created = await _latest("created_at")
    updated = await _latest("updated_at")
    return created, updated
