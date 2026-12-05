"""Hard-delete protocol tests."""

from __future__ import annotations

import uuid

import pytest

from mcppaw_qdrant.domain.enums import DocumentStatus
from mcppaw_qdrant.lifecycle.dto import UploadDocumentRequest
from mcppaw_qdrant.lifecycle.service import DocumentLifecycleService
from mcppaw_qdrant.runtime.errors import InvalidArgumentError, StorageError
from tests.unit.lifecycle.conftest import UploadHarness


async def _upload(harness: UploadHarness, content: str = "delete body") -> str:
    result = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="delete.md", content=content)
    )
    return result.document_id


async def test_delete_hard_removes_document_and_chunks(
    harness: UploadHarness, service: DocumentLifecycleService
) -> None:
    document_id = await _upload(harness)
    result = await service.delete_document(document_id)
    assert result.status == "deleted"
    assert result.document_id == document_id
    assert result.deleted_chunks == 1
    assert result.resumed is False
    assert await harness.repo.get_document(document_id, False) is None
    assert await harness.repo.count_chunks(document_id, None) == 0

    again = await service.delete_document(document_id)
    assert again.status == "not_found"
    assert again.deleted_chunks == 0
    assert again.resumed is False


async def test_delete_resumes_existing_deleting(
    harness: UploadHarness, service: DocumentLifecycleService
) -> None:
    document_id = await _upload(harness)
    document = harness.repo.documents[document_id]
    harness.repo.documents[document_id] = document.model_copy(
        update={
            "status": DocumentStatus.DELETING,
            "visible": False,
            "deleting_at": harness.clock.now_utc(),
            "lease_expires_at": None,
            "heartbeat_at": None,
        }
    )
    result = await service.delete_document(document_id)
    assert result.status == "deleted"
    assert result.resumed is True
    assert await harness.repo.get_document(document_id, False) is None


async def test_delete_invalid_id(
    service: DocumentLifecycleService,
) -> None:
    with pytest.raises(InvalidArgumentError) as exc:
        await service.delete_document("not-a-uuid")
    assert exc.value.details["field"] == "document_id"


async def test_delete_failure_keeps_deleting(
    harness: UploadHarness, service: DocumentLifecycleService
) -> None:
    document_id = await _upload(harness)
    harness.repo.fail_next("delete_chunks")
    with pytest.raises(StorageError):
        await service.delete_document(document_id)
    document = await harness.repo.get_document(document_id, False)
    assert document is not None
    assert document.status is DocumentStatus.DELETING


async def test_delete_not_found(service: DocumentLifecycleService) -> None:
    result = await service.delete_document(str(uuid.uuid4()))
    assert result.status == "not_found"
    assert result.deleted_chunks == 0
