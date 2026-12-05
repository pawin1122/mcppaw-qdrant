"""Crash/restart recovery through the composition root (QA-01/QA-02).

The first instance uploads a document, then the repository is rewound to look
like a writer that crashed after claiming PROCESSING and before commit. The
next startup must fail that document, remove its chunks, stay idempotent, and
allow the same content to be uploaded again.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mcppaw_qdrant.domain.enums import DocumentStatus
from mcppaw_qdrant.lifecycle.dto import UploadDocumentRequest
from tests.fault.support import (
    build_app,
    make_config,
    make_providers,
    make_repository,
    silence_app_logging,
)
from tests.unit.lifecycle.conftest import LifecycleRepository

_INSTANCE = "11111111-1111-4111-8111-111111111111"


def _simulate_crash(repo: LifecycleRepository, document_id: str) -> None:
    document = repo.documents[document_id]
    stale = datetime.now(UTC) - timedelta(hours=1)
    repo.documents[document_id] = document.model_copy(
        update={
            "status": DocumentStatus.PROCESSING,
            "visible": False,
            "lease_expires_at": stale,
            "heartbeat_at": stale - timedelta(minutes=1),
            "error": None,
        }
    )
    for chunk_id, chunk in list(repo.chunks.items()):
        if chunk.document_id == document_id:
            repo.chunks[chunk_id] = chunk.model_copy(update={"visible": False})


async def test_restart_recovers_stale_processing_and_allows_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = make_config(
        tmp_path,
        collection="fault_recovery",
        instance_id=_INSTANCE,
    )
    repo = make_repository(config)
    providers = make_providers()
    request = UploadDocumentRequest(
        filename="recovery.md",
        content="# 恢复\n\n崩溃恢复正文，重启后应清理并可重传。\n",
    )
    silence_app_logging(monkeypatch)

    first = build_app(config, repo=repo, providers=providers)
    try:
        assert (await first.startup()).exit_code == 0
        uploaded = await first.lifecycle.upload_document(request)
        document_id = uploaded.document_id
        assert uploaded.status == "ready"
        assert await repo.count_chunks(document_id, True) >= 1
        _simulate_crash(repo, document_id)
        assert repo.documents[document_id].status is DocumentStatus.PROCESSING
    finally:
        await first.shutdown(reason="crash-simulation")

    second = build_app(config, repo=repo, providers=providers)
    try:
        startup = await second.startup()
        assert startup.exit_code == 0
        recovered = repo.documents[document_id]
        assert recovered.status is DocumentStatus.FAILED
        assert recovered.visible is False
        assert recovered.error is not None
        assert recovered.error.code == "STALE_PROCESSING"
        assert await repo.count_chunks(document_id, True) == 0
        assert await repo.count_chunks(document_id, None) == 0

        retried = await second.lifecycle.upload_document(request)
        assert retried.document_id == document_id
        assert retried.duplicate is False
        assert retried.status == "ready"
        assert await repo.count_chunks(document_id, True) == retried.chunk_count

        searched = await second.search.search("崩溃恢复正文", top_k=5)
        assert any(hit.document_id == document_id for hit in searched.hits)
    finally:
        await second.shutdown(reason="recovered")

    third = build_app(config, repo=repo, providers=providers)
    try:
        startup = await third.startup()
        assert startup.exit_code == 0
        assert repo.documents[document_id].status is DocumentStatus.READY
        assert await repo.count_chunks(document_id, True) == retried.chunk_count
    finally:
        await third.shutdown(reason="idempotent-restart")


async def test_foreign_processing_document_is_not_preempted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = make_config(
        tmp_path,
        collection="fault_recovery_foreign",
        instance_id=_INSTANCE,
    )
    other_config = make_config(
        tmp_path,
        collection="fault_recovery_foreign",
        instance_id="22222222-2222-4222-8222-222222222222",
    )
    repo = make_repository(config)
    providers = make_providers()
    silence_app_logging(monkeypatch)

    owner = build_app(other_config, repo=repo, providers=providers)
    try:
        assert (await owner.startup()).exit_code == 0
        uploaded = await owner.lifecycle.upload_document(
            UploadDocumentRequest(filename="foreign.md", content="外部写者正文")
        )
        document_id = uploaded.document_id
        _simulate_crash(repo, document_id)
        repo.documents[document_id] = repo.documents[document_id].model_copy(
            update={"owner_instance_id": other_config.instance_id}
        )
    finally:
        await owner.shutdown(reason="foreign-owner")

    restarted = build_app(config, repo=repo, providers=providers)
    try:
        assert (await restarted.startup()).exit_code == 0
        document = repo.documents[document_id]
        assert document.status is DocumentStatus.PROCESSING
        assert document.owner_instance_id == other_config.instance_id
    finally:
        await restarted.shutdown(reason="foreign-check")
