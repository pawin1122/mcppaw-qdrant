"""Concurrent same-content uploads from two instances.

The race window is created at the repository CAS claim: the slow writer is
paused immediately before its atomic claim, the fast writer commits READY, then
the slow writer resumes and must converge on the committed document without a
second visible chunk group.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from mcp.client.session import ClientSession
from mcp.shared.memory import create_connected_server_and_client_session

from mcppaw_qdrant.app import Application
from mcppaw_qdrant.domain.models import DocumentRecord, ManifestRecord
from mcppaw_qdrant.lifecycle.dto import UploadDocumentRequest
from tests.fault.support import (
    build_app,
    make_config,
    make_providers,
    make_repository,
    silence_app_logging,
)
from tests.live.support import payload
from tests.unit.lifecycle.conftest import LifecycleRepository

_INSTANCE_A = "11111111-1111-4111-8111-111111111111"
_INSTANCE_B = "22222222-2222-4222-8222-222222222222"


class _PausedClaimRepository(LifecycleRepository):
    """Pause one claim immediately before its atomic insert/update."""

    def __init__(self, manifest: ManifestRecord) -> None:
        super().__init__(exists=True, manifest=manifest)
        self.entered = asyncio.Event()
        self.resume = asyncio.Event()
        self.pause_next_claim = False

    async def claim_processing_document(
        self,
        doc: DocumentRecord,
        *,
        retry_from: DocumentRecord | None = None,
    ) -> DocumentRecord | None:
        if self.pause_next_claim:
            self.pause_next_claim = False
            self.entered.set()
            await self.resume.wait()
        return await super().claim_processing_document(doc, retry_from=retry_from)


@asynccontextmanager
async def _session(app: Application) -> AsyncIterator[ClientSession]:
    async with create_connected_server_and_client_session(app.transport._server) as session:
        await session.initialize()
        yield session


async def test_concurrent_same_content_keeps_one_visible_writer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_a = make_config(
        tmp_path,
        collection="fault_race",
        instance_id=_INSTANCE_A,
    )
    config_b = make_config(
        tmp_path,
        collection="fault_race",
        instance_id=_INSTANCE_B,
    )
    base = make_repository(config_a)
    assert base.manifest is not None
    repo = _PausedClaimRepository(base.manifest)
    providers = make_providers()
    silence_app_logging(monkeypatch)
    app_a = build_app(config_a, repo=repo, providers=providers)
    app_b = build_app(config_b, repo=repo, providers=providers)
    try:
        assert (await app_a.startup()).exit_code == 0
        assert (await app_b.startup()).exit_code == 0
        async with _session(app_a) as first, _session(app_b) as second:
            repo.pause_next_claim = True
            slow_task = asyncio.create_task(
                first.call_tool(
                    "upload_document",
                    {"filename": "竞争.md", "content": "# 竞争\n\n并发上传同一内容。\n"},
                )
            )
            await asyncio.wait_for(repo.entered.wait(), timeout=5)
            fast_result = await asyncio.wait_for(
                second.call_tool(
                    "upload_document",
                    {"filename": "竞争.md", "content": "# 竞争\n\n并发上传同一内容。\n"},
                ),
                timeout=5,
            )
            repo.resume.set()
            slow_result = await asyncio.wait_for(slow_task, timeout=5)

            fast_data = payload(fast_result)
            slow_data = payload(slow_result)
            document_id = fast_data["document_id"]
            assert slow_data["document_id"] == document_id
            assert fast_data.get("duplicate") is not True
            assert slow_data["duplicate"] is True

            document = repo.documents[document_id]
            assert document.chunk_count >= 1
            assert await repo.count_chunks(document_id, True) == document.chunk_count
            assert await repo.count_chunks(document_id, None) == document.chunk_count

            searched = payload(
                await second.call_tool(
                    "search", {"query": "并发上传同一内容", "top_k": 5}
                )
            )
            assert any(
                hit["document_id"] == document_id
                for hit in searched["results"]
            )
    finally:
        await app_a.shutdown(reason="fault-race")
        await app_b.shutdown(reason="fault-race")


async def test_workflow_level_race_reports_duplicate_without_second_group(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_a = make_config(
        tmp_path,
        collection="fault_race_wf",
        instance_id=_INSTANCE_A,
    )
    config_b = make_config(
        tmp_path,
        collection="fault_race_wf",
        instance_id=_INSTANCE_B,
    )
    base = make_repository(config_a)
    assert base.manifest is not None
    repo = _PausedClaimRepository(base.manifest)
    providers = make_providers()
    silence_app_logging(monkeypatch)
    app_a = build_app(config_a, repo=repo, providers=providers)
    app_b = build_app(config_b, repo=repo, providers=providers)
    request = UploadDocumentRequest(filename="工作流.md", content="工作流竞争正文")
    try:
        assert (await app_a.startup()).exit_code == 0
        assert (await app_b.startup()).exit_code == 0
        repo.pause_next_claim = True
        slow = asyncio.create_task(app_a.lifecycle.upload_document(request))
        await asyncio.wait_for(repo.entered.wait(), timeout=5)
        fast = await asyncio.wait_for(app_b.lifecycle.upload_document(request), timeout=5)
        repo.resume.set()
        slow_result = await asyncio.wait_for(slow, timeout=5)

        assert slow_result.document_id == fast.document_id
        assert slow_result.duplicate is True
        assert fast.duplicate is False
        assert await repo.count_chunks(fast.document_id, None) == fast.chunk_count
    finally:
        await app_a.shutdown(reason="fault-race")
        await app_b.shutdown(reason="fault-race")
