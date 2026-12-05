"""Read reference selection, candidates, and request validation."""

from __future__ import annotations

import uuid

import pytest

from mcppaw_qdrant.domain.enums import DocumentStatus
from mcppaw_qdrant.lifecycle.dto import DocumentRef, PageRequest, UploadDocumentRequest
from mcppaw_qdrant.lifecycle.read import ReadWorkflow
from mcppaw_qdrant.runtime.errors import InvalidArgumentError
from tests.unit.lifecycle.conftest import UploadHarness


async def _upload(
    harness: UploadHarness,
    filename: str,
    content: str,
) -> str:
    result = await harness.workflow.upload_document(
        UploadDocumentRequest(filename=filename, content=content)
    )
    return result.document_id


async def test_read_by_document_id(harness: UploadHarness, reader: ReadWorkflow) -> None:
    document_id = await _upload(harness, "case.md", "# Case\n\nbody")
    outcome = await reader.read(DocumentRef(document_id=document_id), PageRequest())
    assert outcome.state == "document"
    assert outcome.result is not None
    result = outcome.result
    assert result.document.document_id == document_id
    assert result.content == "# Case\n\nbody"
    assert result.document.filename == "case.md"
    assert result.offset == 0
    assert result.total_chars == len("# Case\n\nbody")
    assert result.total_bytes == len(b"# Case\n\nbody")
    assert result.page_index == 1
    assert result.has_more is False
    assert result.next_cursor is None


async def test_read_by_exact_filename_is_case_normalized(
    harness: UploadHarness, reader: ReadWorkflow
) -> None:
    document_id = await _upload(harness, "Case.MD", "filename body")
    outcome = await reader.read(DocumentRef(filename="case.md"), PageRequest())
    assert outcome.state == "document"
    assert outcome.result is not None
    assert outcome.result.document.document_id == document_id
    assert outcome.result.document.filename == "Case.MD"


async def test_filename_candidates_are_not_autoselected(
    harness: UploadHarness, reader: ReadWorkflow
) -> None:
    first = await _upload(harness, "same.md", "first body")
    second = await _upload(harness, "same.md", "second body")
    outcome = await reader.read(DocumentRef(filename="same.md"), PageRequest())
    assert outcome.state == "candidates"
    assert outcome.result is None
    assert outcome.count == 2
    expected = sorted([first, second], reverse=True)
    assert [item.document_id for item in outcome.candidates] == expected
    assert all(item.status is DocumentStatus.READY for item in outcome.candidates)


async def test_filename_candidate_limit(harness: UploadHarness, reader: ReadWorkflow) -> None:
    for index in range(51):
        await _upload(harness, "many.md", f"body-{index}")
    outcome = await reader.read(DocumentRef(filename="many.md"), PageRequest())
    assert outcome.state == "candidates"
    assert len(outcome.candidates) == 50
    assert outcome.count == 51


async def test_read_not_found(harness: UploadHarness, reader: ReadWorkflow) -> None:
    missing_id = str(uuid.uuid4())
    by_id = await reader.read(DocumentRef(document_id=missing_id), PageRequest())
    assert by_id.state == "NOT_FOUND"
    assert by_id.result is None
    assert by_id.count == 0
    by_name = await reader.read(DocumentRef(filename="missing.md"), PageRequest())
    assert by_name.state == "NOT_FOUND"


async def test_non_ready_document_is_not_found(
    harness: UploadHarness, reader: ReadWorkflow
) -> None:
    document_id = await _upload(harness, "state.md", "state body")
    document = harness.repo.documents[document_id]
    harness.repo.documents[document_id] = document.model_copy(
        update={"status": DocumentStatus.FAILED, "visible": False}
    )
    outcome = await reader.read(DocumentRef(document_id=document_id), PageRequest())
    assert outcome.state == "NOT_FOUND"


@pytest.mark.parametrize(
    "ref",
    [
        DocumentRef(),
        DocumentRef(
            document_id="189f27b5-8888-57d0-9cee-156d3c51c12f",
            filename="both.md",
        ),
    ],
)
async def test_ref_must_be_exactly_one(
    harness: UploadHarness, reader: ReadWorkflow, ref: DocumentRef
) -> None:
    with pytest.raises(InvalidArgumentError) as exc:
        await reader.read(ref, PageRequest())
    assert exc.value.details["reason"] == "ref_invalid"


async def test_read_invalid_arguments(harness: UploadHarness, reader: ReadWorkflow) -> None:
    with pytest.raises(InvalidArgumentError) as ref_cursor:
        await reader.read(
            DocumentRef(document_id="189f27b5-8888-57d0-9cee-156d3c51c12f"),
            PageRequest(cursor="x"),
        )
    assert ref_cursor.value.details["field"] == "ref"

    with pytest.raises(InvalidArgumentError) as bad_uuid:
        await reader.read(DocumentRef(document_id="not-a-uuid"), PageRequest())
    assert bad_uuid.value.details["reason"] == "invalid_uuid"

    with pytest.raises(InvalidArgumentError) as bad_name:
        await reader.read(DocumentRef(filename="x" * 256), PageRequest())
    assert bad_name.value.details["field"] == "filename"

    with pytest.raises(InvalidArgumentError) as bad_page:
        await reader.read(
            DocumentRef(filename="case.md"),
            PageRequest(page_bytes=4095),
        )
    assert bad_page.value.details["field"] == "page_bytes"

    with pytest.raises(InvalidArgumentError) as cursor_page:
        await reader.read(
            None,
            PageRequest(cursor="x", page_bytes=4096),
        )
    assert cursor_page.value.details["reason"] == "cursor_invalid"

    with pytest.raises(InvalidArgumentError) as cursor_offset:
        await reader.read(
            None,
            PageRequest(cursor="x", offset=1),
        )
    assert cursor_offset.value.details["reason"] == "cursor_invalid"
