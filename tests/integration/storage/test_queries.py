"""Integration tests for search, count, latest, list keyset, and find semantics."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

from qdrant_client import AsyncQdrantClient

from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.domain.constants import SCHEMA_VERSION
from mcppaw_qdrant.domain.dto import FindQuery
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
from mcppaw_qdrant.runtime.clock import SystemClock
from mcppaw_qdrant.storage.ports import RecordFilter
from mcppaw_qdrant.storage.repository import QdrantVectorRepository

FIXED_NOW = datetime(2026, 12, 1, 9, 30, 0, 123456, tzinfo=UTC)
TOKEN = "7c9e6679-7425-40de-944b-e07fc1f90ae7"
VECTOR = [0.1, 0.2, 0.3, 0.4]


def _document(
    config: AppConfig,
    identity: DataSpaceIdentity,
    manifest: ManifestRecord,
    *,
    filename: str,
    title: str,
    content: str,
    status: DocumentStatus = DocumentStatus.READY,
    visible: bool = True,
    created_at: datetime = FIXED_NOW,
    updated_at: datetime | None = None,
) -> DocumentRecord:
    digest = content_hash(content)
    fingerprint = identity.embedding_fingerprint
    processing = status is DocumentStatus.PROCESSING
    return DocumentRecord(
        schema_version=SCHEMA_VERSION,
        document_id=document_id_for(digest),
        knowledge_base=config.knowledge_base.name,
        filename=filename,
        filename_lower=ascii_lower(filename),
        title=title,
        title_lower=ascii_lower(title),
        source="test",
        metadata={},
        tags=[],
        content=content,
        content_hash=digest,
        size_bytes=len(content.encode("utf-8")),
        normalized_bytes=len(content.encode("utf-8")),
        status=status,
        visible=visible,
        chunk_count=1 if status is DocumentStatus.READY else 0,
        embedding_model=fingerprint.model,
        embedding_dim=fingerprint.dim,
        embedding_fingerprint=fingerprint,
        embedding_fingerprint_hash=embedding_fingerprint_hash(fingerprint),
        chunker_version=manifest.chunker_version,
        chunker_fingerprint=manifest.chunker_fingerprint,
        vector_name=manifest.vector_name,
        created_at=created_at,
        updated_at=updated_at or created_at,
        owner_instance_id=config.instance_id,
        writer_token=TOKEN,
        lease_expires_at=FIXED_NOW + timedelta(minutes=5) if processing else None,
        heartbeat_at=FIXED_NOW if processing else None,
        deleting_at=None,
        error=None,
    )


def _chunk(
    document: DocumentRecord,
    *,
    index: int,
    content: str,
    visible: bool,
    vector: list[float] = VECTOR,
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
        writer_token=TOKEN,
        created_at=document.created_at,
        vector=vector,
    )


async def _init(
    repo: QdrantVectorRepository,
    identity: DataSpaceIdentity,
    manifest: ManifestRecord,
) -> None:
    await repo.ensure_collection(identity, True, expected_manifest=manifest)


async def test_search_filters_visible(
    repo: QdrantVectorRepository,
    config: AppConfig,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
) -> None:
    await _init(repo, identity, expected_manifest)
    document = _document(
        config,
        identity,
        expected_manifest,
        filename="search.md",
        title="Search",
        content="search document",
    )
    await repo.upsert_document(document)
    await repo.upsert_chunks(
        [
            _chunk(document, index=0, content="visible", visible=True),
            _chunk(document, index=1, content="hidden", visible=False),
        ]
    )
    hits = await repo.search_chunks(VECTOR, 10, None)
    assert [hit.content for hit in hits] == ["visible"]
    assert hits[0].score == hits[0].vector_score
    assert hits[0].rerank_score is None


async def test_latest_ready_timestamps(
    repo: QdrantVectorRepository,
    config: AppConfig,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
) -> None:
    await _init(repo, identity, expected_manifest)
    older = _document(
        config,
        identity,
        expected_manifest,
        filename="older.md",
        title="Older",
        content="older",
        created_at=FIXED_NOW - timedelta(days=2),
        updated_at=FIXED_NOW - timedelta(days=1),
    )
    newest = _document(
        config,
        identity,
        expected_manifest,
        filename="newest.md",
        title="Newest",
        content="newest",
        created_at=FIXED_NOW,
        updated_at=FIXED_NOW + timedelta(hours=1),
    )
    processing = _document(
        config,
        identity,
        expected_manifest,
        filename="processing.md",
        title="Processing",
        content="processing",
        status=DocumentStatus.PROCESSING,
        visible=False,
        created_at=FIXED_NOW + timedelta(days=1),
        updated_at=FIXED_NOW + timedelta(days=1),
    )
    for document in (older, newest, processing):
        await repo.upsert_document(document)

    created, updated = await repo.latest_ready_timestamps()
    assert created == newest.created_at
    assert updated == newest.updated_at


async def test_list_keyset_tie_break(
    repo: QdrantVectorRepository,
    config: AppConfig,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
) -> None:
    await _init(repo, identity, expected_manifest)
    expected: list[str] = []
    for index in range(5):
        document = _document(
            config,
            identity,
            expected_manifest,
            filename=f"tie-{index}.md",
            title=f"Tie {index}",
            content=f"tie content {index}",
            created_at=FIXED_NOW,
        )
        await repo.upsert_document(document)
        expected.append(document.document_id)
    expected.sort(reverse=True)

    collected: list[str] = []
    cursor = None
    while True:
        page = await repo.list_documents(cursor, 2)
        collected.extend(item.document_id for item in page.items)
        assert all(item.content is None for item in page.items)
        if page.next_cursor is None:
            break
        cursor = page.next_cursor
    assert collected == expected


async def test_find_has_more_limit_plus_one(
    repo: QdrantVectorRepository,
    config: AppConfig,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
) -> None:
    await _init(repo, identity, expected_manifest)
    for index in range(3):
        await repo.upsert_document(
            _document(
                config,
                identity,
                expected_manifest,
                filename=f"note-{index}.md",
                title="Note",
                content=f"note body {index}",
            )
        )
    page = await repo.find_documents(FindQuery(filename="note", limit=1), scan_limit=100)
    assert len(page.items) == 1
    assert page.has_more is True
    assert page.truncated is False


async def test_find_must_and_dual_backend(
    config: AppConfig,
    config_substring: AppConfig,
    local_qdrant: AsyncQdrantClient,
) -> None:
    scroll_repo = QdrantVectorRepository.from_config(
        config=config,
        clock=SystemClock(),
        logger=logging.getLogger("tests.storage"),
    )
    substring_repo = QdrantVectorRepository.from_config(
        config=config_substring,
        clock=SystemClock(),
        logger=logging.getLogger("tests.storage"),
    )
    try:
        from mcppaw_qdrant.config.collection import knowledge_base_name_hash, resolve_collection
        from mcppaw_qdrant.config.dataspace import (
            build_fingerprint_from_config,
            resolve_dataspace,
        )

        collection = resolve_collection(
            knowledge_base_name=config.knowledge_base.name,
            override=config.qdrant.collection,
        )
        fingerprint = build_fingerprint_from_config(config)
        identity = resolve_dataspace(
            config=config, collection=collection, fingerprint=fingerprint
        )
        from mcppaw_qdrant.domain.constants import CHUNKER_VERSION
        from mcppaw_qdrant.storage import manifest as manifest_ops

        expected = manifest_ops.build_manifest(
            identity=identity,
            embedding_fingerprint=fingerprint,
            chunker_version=CHUNKER_VERSION,
            chunker_fingerprint="a" * 64,
            knowledge_base_name_hash=knowledge_base_name_hash(config.knowledge_base.name),
            app_version=config.program_version,
            writer_instance_id=config.instance_id,
            now=FIXED_NOW,
        )
        await _init(scroll_repo, identity, expected)
        await _init(substring_repo, identity, expected)
        for filename, title, content in (
            ("note-alpha.md", "Alpha", "first"),
            ("note-beta.md", "Beta", "second"),
            ("other.md", "Alpha", "third"),
        ):
            await scroll_repo.upsert_document(
                _document(
                    config,
                    identity,
                    expected,
                    filename=filename,
                    title=title,
                    content=content,
                )
            )
        query = FindQuery(filename="note", title="alpha", limit=10)
        scroll_page = await scroll_repo.find_documents(query, scan_limit=100)
        substring_page = await substring_repo.find_documents(query, scan_limit=100)
        assert [item.filename for item in scroll_page.items] == ["note-alpha.md"]
        assert [item.filename for item in substring_page.items] == ["note-alpha.md"]
    finally:
        await scroll_repo.close()
        await substring_repo.close()


async def test_count_filters(
    repo: QdrantVectorRepository,
    config: AppConfig,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
) -> None:
    await _init(repo, identity, expected_manifest)
    ready = _document(
        config,
        identity,
        expected_manifest,
        filename="ready.md",
        title="Ready",
        content="ready",
    )
    failed = _document(
        config,
        identity,
        expected_manifest,
        filename="failed.md",
        title="Failed",
        content="failed",
        status=DocumentStatus.FAILED,
        visible=False,
    )
    await repo.upsert_document(ready)
    await repo.upsert_document(failed)

    from mcppaw_qdrant.domain.enums import RecordType

    assert await repo.count(RecordFilter(record_type=RecordType.DOCUMENT)) == 2
    assert (
        await repo.count(
            RecordFilter(
                record_type=RecordType.DOCUMENT,
                status=DocumentStatus.READY,
                visible=True,
            )
        )
        == 1
    )


async def test_sparse_and_large_single_field(
    repo: QdrantVectorRepository,
    config: AppConfig,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
) -> None:
    await _init(repo, identity, expected_manifest)
    filename = ("x" * 240) + ".md"
    document = _document(
        config,
        identity,
        expected_manifest,
        filename=filename,
        title="Large single field",
        content="large single field document",
    )
    await repo.upsert_document(document)
    found = await repo.find_ready_by_filename_exact(filename.lower(), 10)
    assert [item.document_id for item in found] == [document.document_id]
