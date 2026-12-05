"""Find semantics tests for both storage backends."""

from __future__ import annotations

import pytest

from mcppaw_qdrant.domain.dto import FindQuery
from mcppaw_qdrant.lifecycle.dto import UploadDocumentRequest
from mcppaw_qdrant.lifecycle.service import DocumentLifecycleService
from mcppaw_qdrant.runtime.errors import InvalidArgumentError
from tests.unit.lifecycle.conftest import UploadHarness


async def _upload(
    harness: UploadHarness,
    filename: str,
    content: str,
    title: str | None = None,
) -> str:
    result = await harness.workflow.upload_document(
        UploadDocumentRequest(filename=filename, content=content, title=title)
    )
    return result.document_id


async def test_find_filename_and_title_and(
    harness: UploadHarness, service: DocumentLifecycleService
) -> None:
    first = await _upload(harness, "Alpha.md", "alpha", "Meeting Notes")
    await _upload(harness, "Alpha.md", "beta", "Other")
    result = await service.find_documents(FindQuery(filename="ALPHA", title="meeting", limit=20))
    assert result.count == 1
    assert result.limit == 20
    assert result.has_more is False
    assert result.truncated is False
    assert result.documents[0].document_id == first
    assert result.documents[0].status.value == "ready"


async def test_find_has_more(harness: UploadHarness, service: DocumentLifecycleService) -> None:
    for index in range(3):
        await _upload(harness, "same.md", f"content-{index}")
    result = await service.find_documents(FindQuery(filename="same", limit=2))
    assert result.count == 2
    assert result.has_more is True


async def test_find_empty_is_normal(
    harness: UploadHarness, service: DocumentLifecycleService
) -> None:
    result = await service.find_documents(FindQuery(filename="absent", limit=20))
    assert result.documents == []
    assert result.count == 0
    assert result.has_more is False


@pytest.mark.parametrize(
    "query",
    [
        FindQuery(limit=20),
        FindQuery(filename="  ", limit=20),
        FindQuery(filename="x", limit=-1),
        FindQuery(filename="x", limit=101),
    ],
)
async def test_find_validation(
    harness: UploadHarness,
    service: DocumentLifecycleService,
    query: FindQuery,
) -> None:
    with pytest.raises(InvalidArgumentError):
        await service.find_documents(query)
