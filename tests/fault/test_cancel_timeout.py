"""Cancellation cleanup/recovery and tool-deadline mapping.

Cancelling an in-flight upload only stops the writer; the claimed PROCESSING
document and any partial chunks must be repaired by startup recovery before a
retry can succeed. A tool deadline that expires before the handler finishes
must produce the frozen REQUEST_TIMEOUT envelope.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import cast

import pytest

from mcppaw_qdrant.domain.enums import DocumentStatus
from mcppaw_qdrant.lifecycle.dto import UploadDocumentRequest
from mcppaw_qdrant.runtime.ids import Uuid4Generator
from mcppaw_qdrant.tools.registry import get_spec
from mcppaw_qdrant.transport.context import (
    CallCancellationRegistry,
    CallContextFactory,
)
from mcppaw_qdrant.transport.server import ToolAdapter
from tests.fault.support import (
    build_app,
    make_config,
    make_providers,
    make_repository,
    silence_app_logging,
)
from tests.unit.lifecycle.conftest import FakeClock
from tests.unit.retrieval.support import FakeEmbeddingProvider
from tests.unit.tools.test_handlers_validation import (
    FakeLifecycle,
    FakeSearch,
    _ctx,
    _error,
    _handlers,
    _upload_result,
)

_INSTANCE = "11111111-1111-4111-8111-111111111111"


async def test_cancelled_upload_is_recovered_and_retryable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = make_config(
        tmp_path,
        collection="fault_cancel",
        instance_id=_INSTANCE,
    )
    repo = make_repository(config)
    clock = FakeClock()
    providers = make_providers(document_delay=1.0)
    provider = cast(FakeEmbeddingProvider, providers.embedding)
    silence_app_logging(monkeypatch)
    app = build_app(config, repo=repo, providers=providers, clock=clock)
    request = UploadDocumentRequest(
        filename="cancel.md",
        content="# 取消\n\n取消后恢复正文。\n",
    )
    try:
        assert (await app.startup()).exit_code == 0
        registry = CallCancellationRegistry()
        adapter = ToolAdapter(
            spec=get_spec("upload_document"),
            handlers=app.handlers,
            ctx_factory=CallContextFactory(
                config=config,
                ids=Uuid4Generator(),
                clock=clock,
            ),
            cancellation_registry=registry,
        )
        task = asyncio.create_task(
            adapter(filename=request.filename, content=request.content)
        )
        for _ in range(500):
            if provider.document_calls > 0 and registry._events:
                break
            await asyncio.sleep(0.01)
        assert provider.document_calls > 0
        request_id = next(iter(registry._events))
        registry.cancel(request_id)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)

        documents = list(repo.documents.values())
        assert len(documents) == 1
        document = documents[0]
        assert document.status is DocumentStatus.PROCESSING
        assert document.visible is False
        assert await repo.count_chunks(document.document_id, True) == 0

        clock.advance(milliseconds=config.processing.stale_timeout + 1000)
        report = await app.recovery.run(budget_ms=60_000)
        assert report.failed_cleaned >= 1
        recovered = repo.documents[document.document_id]
        assert recovered.status is DocumentStatus.FAILED
        assert recovered.visible is False
        assert await repo.count_chunks(document.document_id, None) == 0

        retried = await app.lifecycle.upload_document(request)
        assert retried.document_id == document.document_id
        assert retried.duplicate is False
        assert retried.status == "ready"
        assert await repo.count_chunks(retried.document_id, True) == retried.chunk_count
        searched = await app.search.search("取消后恢复正文", top_k=5)
        assert any(hit.document_id == retried.document_id for hit in searched.hits)
    finally:
        await app.shutdown(reason="cancel-test")


async def test_tool_deadline_returns_request_timeout_envelope() -> None:
    handlers, _ = _handlers(
        lifecycle=FakeLifecycle(upload_result=_upload_result(), delay=0.2),
        search=FakeSearch(),
    )
    outcome = await handlers.invoke_tool(
        "upload_document",
        {"filename": "timeout.md", "content": "正文"},
        _ctx("upload_document", deadline_ms=10, budget_ms=10),
    )
    assert outcome.is_error is True
    error = _error(outcome)
    assert error["code"] == "REQUEST_TIMEOUT"
    details = error["details"]
    assert isinstance(details, dict)
    assert details["stage"] == "tool"
    assert details["timeout_ms"] == 10
