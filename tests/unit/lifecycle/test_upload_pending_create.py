"""PENDING_CREATE and dim=0 resolution tests."""

from __future__ import annotations

from pathlib import Path

from mcppaw_qdrant.lifecycle.dto import UploadDocumentRequest
from tests.unit.lifecycle.conftest import (
    LifecycleRepository,
    PendingCreateRepository,
    build_harness,
    load_config_for,
    make_manifest,
    make_params,
)


async def test_pending_create_probes_refreshes_and_rebuilds_manifest(
    tmp_path: Path,
) -> None:
    config = load_config_for(tmp_path, dim=0)
    repo = PendingCreateRepository()
    harness = build_harness(config, repo=repo)
    result = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="pending.md", content="pending body")
    )
    assert result.duplicate is False
    assert harness.vectorization.probe_calls == 1
    assert harness.vectorization.refresh_calls == [4]
    assert repo.manifest is not None
    assert repo.manifest.dim == 4
    assert repo.documents[result.document_id].embedding_dim == 4
    assert repo.documents[result.document_id].status.value == "ready"


async def test_pending_existing_collection_refresh(
    tmp_path: Path,
) -> None:
    """: existing collection dim=0 through the complete upload path."""
    config = load_config_for(tmp_path, dim=0)
    params = make_params()
    manifest = make_manifest(config, params, dim=4)
    repo = LifecycleRepository(exists=True, collection_dim=4, manifest=manifest)
    harness = build_harness(config, repo=repo)
    result = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="existing.md", content="existing body")
    )
    assert harness.vectorization.probe_calls == 0
    assert harness.vectorization.refresh_calls == [4]
    assert result.duplicate is False
    assert repo.documents[result.document_id].embedding_dim == 4
