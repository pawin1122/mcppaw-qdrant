"""Integration tests for document storage, selectors, fencing, and find."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.domain.constants import SCHEMA_VERSION
from mcppaw_qdrant.domain.enums import DocumentStatus
from mcppaw_qdrant.domain.fingerprints import embedding_fingerprint_hash
from mcppaw_qdrant.domain.ids import content_hash, document_id_for
from mcppaw_qdrant.domain.models import (
    DataSpaceIdentity,
    DocumentPatch,
    DocumentRecord,
    ManifestRecord,
)
from mcppaw_qdrant.domain.text import ascii_lower
from mcppaw_qdrant.storage.repository import QdrantVectorRepository

FIXED_NOW = datetime(2026, 12, 1, 9, 30, 0, 123456, tzinfo=UTC)
TOKEN_1 = "7c9e6679-7425-40de-944b-e07fc1f90ae7"
TOKEN_2 = "9b2f0d1e-3c4a-4b5c-8d6e-7f8091a2b3c4"


def _document(
    config: AppConfig,
    identity: DataSpaceIdentity,
    manifest: ManifestRecord,
    *,
    filename: str,
    content: str,
    status: DocumentStatus = DocumentStatus.READY,
    visible: bool = True,
    writer_token: str = TOKEN_1,
    created_at: datetime = FIXED_NOW,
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
        title=filename,
        title_lower=ascii_lower(filename),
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
        updated_at=created_at,
        owner_instance_id=config.instance_id,
        writer_token=writer_token,
        lease_expires_at=FIXED_NOW + timedelta(minutes=5) if processing else None,
        heartbeat_at=FIXED_NOW if processing else None,
        deleting_at=None,
        error=None,
    )


async def _init(
    repo: QdrantVectorRepository,
    identity: DataSpaceIdentity,
    manifest: ManifestRecord,
) -> None:
    await repo.ensure_collection(identity, True, expected_manifest=manifest)


async def test_payload_selector_excludes_content(
    repo: QdrantVectorRepository,
    config: AppConfig,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
) -> None:
    await _init(repo, identity, expected_manifest)
    doc = _document(config, identity, expected_manifest, filename="note.md", content="hello")
    await repo.upsert_document(doc)

    summary = await repo.get_document(doc.document_id, False)
    assert summary is not None
    assert summary.content is None
    assert summary.document_id == doc.document_id

    full = await repo.get_document(doc.document_id, True)
    assert full is not None
    assert full.content == "hello"

    listed = await repo.list_documents(None, 10)
    assert len(listed.items) == 1
    assert listed.items[0].content is None


async def test_update_document_writer_token_fence(
    repo: QdrantVectorRepository,
    config: AppConfig,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
) -> None:
    await _init(repo, identity, expected_manifest)
    processing = _document(
        config,
        identity,
        expected_manifest,
        filename="processing.md",
        content="work in progress",
        status=DocumentStatus.PROCESSING,
        visible=False,
    )
    await repo.upsert_document(processing)

    patch = DocumentPatch(
        status=DocumentStatus.READY,
        visible=True,
        chunk_count=1,
        updated_at=FIXED_NOW + timedelta(seconds=1),
        lease_expires_at=None,
        heartbeat_at=None,
        error=None,
    )
    assert await repo.update_document(processing.document_id, patch, TOKEN_2) is False
    assert await repo.update_document(processing.document_id, patch, TOKEN_1) is True

    updated = await repo.get_document(processing.document_id, False)
    assert updated is not None
    assert updated.status is DocumentStatus.READY
    assert updated.visible is True
    assert updated.writer_token == TOKEN_1
    assert await repo.update_document(processing.document_id, patch, TOKEN_1) is False


async def test_find_ready_by_filename_exact(
    repo: QdrantVectorRepository,
    config: AppConfig,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
) -> None:
    await _init(repo, identity, expected_manifest)
    for filename, content in (
        ("a.md", "first"),
        ("a2.md", "second"),
        ("ab.md", "third"),
        ("b.md", "fourth"),
    ):
        await repo.upsert_document(
            _document(
                config,
                identity,
                expected_manifest,
                filename=filename,
                content=content,
            )
        )
    await repo.upsert_document(
        _document(
            config,
            identity,
            expected_manifest,
            filename="a.md",
            content="processing",
            status=DocumentStatus.PROCESSING,
            visible=False,
        )
    )

    found = await repo.find_ready_by_filename_exact("a.md", 10)
    assert [item.filename_lower for item in found] == ["a.md"]
    assert found[0].content is None


async def test_claim_processing_insert_only_does_not_overwrite_ready(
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
        content="same content",
    )
    await repo.upsert_document(ready)
    contender = _document(
        config,
        identity,
        expected_manifest,
        filename="contender.md",
        content="same content",
        status=DocumentStatus.PROCESSING,
        visible=False,
        writer_token=TOKEN_2,
    )
    current = await repo.claim_processing_document(contender)
    assert current is not None
    assert current.status is DocumentStatus.READY
    assert current.writer_token == TOKEN_1
    stored = await repo.get_document(ready.document_id, False)
    assert stored is not None
    assert stored.status is DocumentStatus.READY
    assert stored.visible is True
    assert stored.filename == "ready.md"


async def test_claim_processing_insert_only_creates_absent_point(
    repo: QdrantVectorRepository,
    config: AppConfig,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
) -> None:
    await _init(repo, identity, expected_manifest)
    processing = _document(
        config,
        identity,
        expected_manifest,
        filename="new.md",
        content="new content",
        status=DocumentStatus.PROCESSING,
        visible=False,
        writer_token=TOKEN_2,
    )
    current = await repo.claim_processing_document(processing)
    assert current is None
    stored = await repo.get_document(processing.document_id, False)
    assert stored is not None
    assert stored.status is DocumentStatus.PROCESSING
    assert stored.writer_token == TOKEN_2


async def test_claim_processing_retry_uses_update_only_filter(
    repo: QdrantVectorRepository,
    config: AppConfig,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
) -> None:
    await _init(repo, identity, expected_manifest)
    failed = _document(
        config,
        identity,
        expected_manifest,
        filename="failed.md",
        content="retry content",
        status=DocumentStatus.FAILED,
        visible=False,
    )
    await repo.upsert_document(failed)
    retried = _document(
        config,
        identity,
        expected_manifest,
        filename="failed.md",
        content="retry content",
        status=DocumentStatus.PROCESSING,
        visible=False,
        writer_token=TOKEN_2,
    )
    current = await repo.claim_processing_document(retried, retry_from=failed)
    assert current is None
    stored = await repo.get_document(failed.document_id, False)
    assert stored is not None
    assert stored.status is DocumentStatus.PROCESSING
    assert stored.writer_token == TOKEN_2


async def test_claim_processing_retry_requires_expired_lease(
    repo: QdrantVectorRepository,
    config: AppConfig,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
) -> None:
    await _init(repo, identity, expected_manifest)
    now = datetime.now(UTC)
    current = _document(
        config,
        identity,
        expected_manifest,
        filename="leased.md",
        content="leased content",
        status=DocumentStatus.PROCESSING,
        visible=False,
    )
    current = current.model_copy(
        update={
            "lease_expires_at": now + timedelta(hours=1),
            "heartbeat_at": now,
        }
    )
    await repo.upsert_document(current)
    stale_snapshot = current.model_copy(
        update={
            "lease_expires_at": now - timedelta(minutes=1),
            "heartbeat_at": now - timedelta(minutes=2),
        }
    )
    contender = _document(
        config,
        identity,
        expected_manifest,
        filename="leased.md",
        content="leased content",
        status=DocumentStatus.PROCESSING,
        visible=False,
        writer_token=TOKEN_2,
    )
    blocked = await repo.claim_processing_document(contender, retry_from=stale_snapshot)
    assert blocked is not None
    assert blocked.writer_token == TOKEN_1
    stored = await repo.get_document(current.document_id, False)
    assert stored is not None
    assert stored.status is DocumentStatus.PROCESSING
    assert stored.writer_token == TOKEN_1

    expired = current.model_copy(
        update={
            "lease_expires_at": now - timedelta(minutes=1),
            "heartbeat_at": now - timedelta(minutes=2),
        }
    )
    await repo.upsert_document(expired)
    claimed = await repo.claim_processing_document(contender, retry_from=expired)
    assert claimed is None
    stored = await repo.get_document(current.document_id, False)
    assert stored is not None
    assert stored.writer_token == TOKEN_2


async def test_list_documents_falls_back_without_order_by(
    repo: QdrantVectorRepository,
    config: AppConfig,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init(repo, identity, expected_manifest)
    document = _document(
        config,
        identity,
        expected_manifest,
        filename="fallback.md",
        content="fallback document",
    )
    await repo.upsert_document(document)
    original = repo._client.client.scroll

    async def fake_scroll(collection: str, **kwargs: Any) -> Any:
        if kwargs.get("order_by") is not None:
            raise AssertionError("order_by unsupported")
        kwargs.pop("order_by", None)
        return await original(collection, **kwargs)

    monkeypatch.setattr(repo._client.client, "scroll", fake_scroll)
    page = await repo.list_documents(None, 1)
    assert [item.document_id for item in page.items] == [document.document_id]
