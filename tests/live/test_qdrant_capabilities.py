"""L3 live Qdrant capability checks.

Environment (never stored in the repository):
``MCPPAW_TEST_LIVE=1`` and ``MCPPAW_TEST_QDRANT_URL`` (optional
``MCPPAW_TEST_QDRANT_API_KEY``). Every test uses a fresh temporary collection
with the ``mcppaw_test_`` prefix and deletes it in ``finally``.
"""

from __future__ import annotations

import os
import uuid
import warnings
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from qdrant_client import AsyncQdrantClient, models

pytestmark = pytest.mark.live

_SKIP_REASON = "live Qdrant disabled: set MCPPAW_TEST_LIVE=1 and MCPPAW_TEST_QDRANT_URL"
_COLLECTION_PREFIX = "mcppaw_test_"


def _live_settings() -> tuple[str, str | None]:
    if os.environ.get("MCPPAW_TEST_LIVE") != "1":
        pytest.skip(_SKIP_REASON)
    url = os.environ.get("MCPPAW_TEST_QDRANT_URL")
    if not url:
        pytest.skip(_SKIP_REASON)
    return url, os.environ.get("MCPPAW_TEST_QDRANT_API_KEY") or None


@pytest_asyncio.fixture
async def client() -> AsyncIterator[AsyncQdrantClient]:
    url, api_key = _live_settings()
    qdrant = AsyncQdrantClient(
        url=url,
        api_key=api_key,
        timeout=30,
        prefer_grpc=False,
        check_compatibility=False,
    )
    try:
        yield qdrant
    finally:
        await qdrant.close()


@pytest_asyncio.fixture
async def collection(client: AsyncQdrantClient) -> AsyncIterator[str]:
    name = f"{_COLLECTION_PREFIX}{uuid.uuid4().hex[:12]}"
    await client.create_collection(
        name,
        vectors_config={
            "dense": models.VectorParams(size=4, distance=models.Distance.COSINE)
        },
    )
    try:
        yield name
    finally:
        for attempt in range(2):
            try:
                await client.delete_collection(name)
                break
            except Exception as exc:
                if attempt == 1:
                    warnings.warn(
                        "failed to delete live test collection "
                        f"{name}: {type(exc).__name__}",
                        stacklevel=2,
                    )


async def test_no_vector_point_supported(
    client: AsyncQdrantClient, collection: str
) -> None:
    point_id = "00000000-0000-4000-8000-000000000001"
    result = await client.upsert(
        collection,
        [models.PointStruct(id=point_id, vector={}, payload={"record_type": "manifest"})],
        wait=True,
    )
    assert result.status == models.UpdateStatus.COMPLETED
    records = await client.retrieve(
        collection, [point_id], with_payload=True, with_vectors=False
    )
    assert len(records) == 1
    assert records[0].payload == {"record_type": "manifest"}


async def test_named_dense_vector(
    client: AsyncQdrantClient, collection: str
) -> None:
    info = await client.get_collection(collection)
    vectors = info.config.params.vectors
    assert isinstance(vectors, dict)
    assert set(vectors) == {"dense"}
    assert vectors["dense"].size == 4
    assert vectors["dense"].distance == models.Distance.COSINE

    point_id = str(uuid.uuid4())
    await client.upsert(
        collection,
        [
            models.PointStruct(
                id=point_id,
                vector={"dense": [0.1, 0.2, 0.3, 0.4]},
                payload={"record_type": "chunk"},
            )
        ],
        wait=True,
    )
    hits = await client.query_points(
        collection,
        query=[0.1, 0.2, 0.3, 0.4],
        using="dense",
        limit=1,
        with_payload=True,
    )
    assert len(hits.points) == 1
    assert str(hits.points[0].id) == point_id


async def test_wait_true_visibility(
    client: AsyncQdrantClient, collection: str
) -> None:
    point_id = str(uuid.uuid4())
    result = await client.upsert(
        collection,
        [
            models.PointStruct(
                id=point_id,
                vector={"dense": [0.5, 0.5, 0.5, 0.5]},
                payload={"record_type": "chunk", "visible": True},
            )
        ],
        wait=True,
    )
    assert result.status == models.UpdateStatus.COMPLETED
    records = await client.retrieve(
        collection, [point_id], with_payload=True, with_vectors=False
    )
    assert len(records) == 1
    assert records[0].payload is not None
    assert records[0].payload["visible"] is True


async def test_substring_match(
    client: AsyncQdrantClient, collection: str
) -> None:
    await client.create_payload_index(
        collection,
        "filename_lower",
        field_schema=models.KeywordIndexParams(
            type=models.KeywordIndexType.KEYWORD,
            is_tenant=False,
            on_disk=False,
        ),
        wait=True,
    )
    await client.upsert(
        collection,
        [
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector={},
                payload={"record_type": "document", "filename_lower": "meeting-note.md"},
            ),
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector={},
                payload={"record_type": "document", "filename_lower": "other.md"},
            ),
        ],
        wait=True,
    )
    points, _ = await client.scroll(
        collection,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="filename_lower",
                    match=models.MatchSubstring(substring="note"),
                )
            ]
        ),
        limit=10,
        with_payload=True,
    )
    assert len(points) == 1
    assert points[0].payload is not None
    assert points[0].payload["filename_lower"] == "meeting-note.md"
