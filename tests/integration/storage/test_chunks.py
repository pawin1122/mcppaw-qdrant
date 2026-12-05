"""Integration tests for chunk storage, visibility, token fences, and cleanup."""

from __future__ import annotations

from datetime import UTC, datetime

from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.domain.constants import SCHEMA_VERSION
from mcppaw_qdrant.domain.enums import DocumentStatus
from mcppaw_qdrant.domain.fingerprints import embedding_fingerprint_hash
from mcppaw_qdrant.domain.ids import chunk_point_id, content_hash, document_id_for
from mcppaw_qdrant.domain.models import (
    ChunkRecord,
    DataSpaceIdentity,
    DocumentRecord,
    ManifestRecord,
)
from mcppaw_qdrant.domain.text import ascii_lower
from mcppaw_qdrant.storage.ports import ChunkFilter
from mcppaw_qdrant.storage.repository import QdrantVectorRepository

FIXED_NOW = datetime(2026, 12, 1, 9, 30, 0, 123456, tzinfo=UTC)
TOKEN_1 = "7c9e6679-7425-40de-944b-e07fc1f90ae7"
TOKEN_2 = "9b2f0d1e-3c4a-4b5c-8d6e-7f8091a2b3c4"
VECTOR = [0.1, 0.2, 0.3, 0.4]


def _document(
    config: AppConfig,
    identity: DataSpaceIdentity,
    manifest: ManifestRecord,
    *,
    filename: str,
    content: str,
) -> DocumentRecord:
    digest = content_hash(content)
    fingerprint = identity.embedding_fingerprint
    return DocumentRecord(
        schema_version=SCHEMA_VERSION,
        document_id=document_id_for(digest),
        knowledge_base=config.knowledge_base.name,
        filename=filename,
        filename_lower=ascii_lower(filename),
        title=filename,
        title_lower=ascii_lower(filename),
        source="test",
        metadata={},
        tags=[],
        content=content,
        content_hash=digest,
        size_bytes=len(content.encode("utf-8")),
        normalized_bytes=len(content.encode("utf-8")),
        status=DocumentStatus.READY,
        visible=True,
        chunk_count=1,
        embedding_model=fingerprint.model,
        embedding_dim=fingerprint.dim,
        embedding_fingerprint=fingerprint,
        embedding_fingerprint_hash=embedding_fingerprint_hash(fingerprint),
        chunker_version=manifest.chunker_version,
        chunker_fingerprint=manifest.chunker_fingerprint,
        vector_name=manifest.vector_name,
        created_at=FIXED_NOW,
        updated_at=FIXED_NOW,
        owner_instance_id=config.instance_id,
        writer_token=TOKEN_1,
        lease_expires_at=None,
        heartbeat_at=None,
        deleting_at=None,
        error=None,
    )


def _chunk(
    document: DocumentRecord,
    *,
    index: int,
    content: str,
    visible: bool,
    writer_token: str,
    vector: list[float] | None = VECTOR,
) -> ChunkRecord:
    return ChunkRecord(
        schema_version=SCHEMA_VERSION,
        document_id=document.document_id,
        chunk_id=chunk_point_id(document.document_id, index),
        chunk_index=index,
        content=content,
        content_hash=content_hash(content),
        heading_path="",
        start_offset=0,
        end_offset=len(content),
        char_count=len(content),
        synthetic_prefix=False,
        filename=document.filename,
        title=document.title,
        source=document.source,
        tags=document.tags,
        visible=visible,
        embedding_fingerprint_hash=document.embedding_fingerprint_hash,
        chunker_version=document.chunker_version,
        chunker_fingerprint=document.chunker_fingerprint,
        vector_name=document.vector_name,
        writer_token=writer_token,
        created_at=document.created_at,
        vector=vector,
    )


async def _init(
    repo: QdrantVectorRepository,
    identity: DataSpaceIdentity,
    manifest: ManifestRecord,
) -> None:
    await repo.ensure_collection(identity, True, expected_manifest=manifest)


async def _seed_document(
    repo: QdrantVectorRepository,
    config: AppConfig,
    identity: DataSpaceIdentity,
    manifest: ManifestRecord,
) -> DocumentRecord:
    document = _document(
        config,
        identity,
        manifest,
        filename="chunks.md",
        content="document body",
    )
    await repo.upsert_document(document)
    return document


async def test_upsert_and_visibility(
    repo: QdrantVectorRepository,
    config: AppConfig,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
) -> None:
    await _init(repo, identity, expected_manifest)
    document = await _seed_document(repo, config, identity, expected_manifest)
    chunks = [
        _chunk(document, index=i, content=f"chunk {i}", visible=False, writer_token=TOKEN_1)
        for i in range(2)
    ]
    await repo.upsert_chunks(chunks)
    assert await repo.count_chunks(document.document_id, False) == 2
    assert await repo.count_chunks(document.document_id, True) == 0

    updated = await repo.set_chunks_visibility(document.document_id, True, writer_token=TOKEN_1)
    assert updated == 2
    assert await repo.count_chunks(document.document_id, True) == 2


async def test_set_visibility_token_fence(
    repo: QdrantVectorRepository,
    config: AppConfig,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
) -> None:
    await _init(repo, identity, expected_manifest)
    document = await _seed_document(repo, config, identity, expected_manifest)
    await repo.upsert_chunks(
        [
            _chunk(document, index=0, content="mine", visible=False, writer_token=TOKEN_1),
            _chunk(document, index=1, content="other", visible=False, writer_token=TOKEN_2),
        ]
    )
    assert await repo.set_chunks_visibility(document.document_id, True, writer_token=TOKEN_1) == 1
    records, _ = await repo.scroll_chunks(
        ChunkFilter(document_id=document.document_id), 10, None
    )
    by_token = {record.writer_token: record.visible for record in records}
    assert by_token == {TOKEN_1: True, TOKEN_2: False}


async def test_repair_chunk_commit(
    repo: QdrantVectorRepository,
    config: AppConfig,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
) -> None:
    await _init(repo, identity, expected_manifest)
    document = await _seed_document(repo, config, identity, expected_manifest)
    chunks = [
        _chunk(document, index=i, content=f"repair {i}", visible=False, writer_token=TOKEN_1)
        for i in range(2)
    ]
    await repo.upsert_chunks(chunks)
    repaired = await repo.repair_chunk_commit(
        [chunk.chunk_id for chunk in chunks],
        writer_token=TOKEN_2,
        visible=True,
    )
    assert repaired == 2
    records, _ = await repo.scroll_chunks(
        ChunkFilter(document_id=document.document_id), 10, None
    )
    assert {record.writer_token for record in records} == {TOKEN_2}
    assert all(record.visible for record in records)


async def test_delete_chunks_by_token(
    repo: QdrantVectorRepository,
    config: AppConfig,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
) -> None:
    await _init(repo, identity, expected_manifest)
    document = await _seed_document(repo, config, identity, expected_manifest)
    await repo.upsert_chunks(
        [
            _chunk(document, index=0, content="old", visible=False, writer_token=TOKEN_1),
            _chunk(document, index=1, content="current", visible=False, writer_token=TOKEN_2),
        ]
    )
    assert await repo.delete_chunks(document.document_id, TOKEN_1) == 2
    records, _ = await repo.scroll_chunks(
        ChunkFilter(document_id=document.document_id), 10, None
    )
    assert [record.writer_token for record in records] == [TOKEN_2]


async def test_delete_chunk_points_outside_keep_set(
    repo: QdrantVectorRepository,
    config: AppConfig,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
) -> None:
    await _init(repo, identity, expected_manifest)
    document = await _seed_document(repo, config, identity, expected_manifest)
    current = [
        _chunk(document, index=i, content=f"current {i}", visible=True, writer_token=TOKEN_2)
        for i in range(2)
    ]
    stale = _chunk(
        document,
        index=9,
        content="stale",
        visible=False,
        writer_token=TOKEN_1,
    )
    await repo.upsert_chunks([*current, stale])
    keep = {chunk.chunk_id for chunk in current}
    observed, _ = await repo.scroll_chunks(
        ChunkFilter(document_id=document.document_id), 100, None
    )
    stale_ids = [record.chunk_id for record in observed if record.chunk_id not in keep]
    assert stale_ids == [stale.chunk_id]
    assert await repo.delete_chunk_points(stale_ids) == 1

    remaining, _ = await repo.scroll_chunks(
        ChunkFilter(document_id=document.document_id), 100, None
    )
    assert {record.chunk_id for record in remaining} == keep
