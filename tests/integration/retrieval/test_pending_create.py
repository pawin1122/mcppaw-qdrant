"""PENDING_CREATE rebuild tests."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from mcppaw_qdrant.domain.enums import CollectionState
from mcppaw_qdrant.runtime.errors import ChannelError, ErrorCode, render_message
from tests.unit.retrieval.support import (
    FakeEmbeddingProvider,
    FakeEmbeddingProviderFactory,
    RecordingManifestFactory,
    RecordingRepository,
    build_search_service,
    make_chunk_hit,
    make_config,
)


async def test_pending_existing_collection_refresh(tmp_path: Path) -> None:
    """Dim=0 + existing collection: collection_dim→refresh→manifest→ensure."""

    config = make_config(tmp_path / "existing", dim=0)
    repo = RecordingRepository(exists=True, collection_dim=8)
    initial = FakeEmbeddingProvider(dim=0, response_dim=8)
    factory = FakeEmbeddingProviderFactory(response_dim=8)
    manifest_factory = RecordingManifestFactory(config)
    service, provider, _ = build_search_service(
        config,
        repo,
        provider=initial,
        factory=factory,
        manifest_factory=manifest_factory,
    )

    result = await service.search("hello")

    assert result.hits == []
    assert repo.collection_dim_calls == 1
    assert initial.document_calls == 0  # existing collection needs no probe
    assert initial.query_calls == 0  # dim=0 provider never serves queries
    assert factory.overrides == [8]
    assert len(factory.providers) == 1
    assert factory.providers[0].query_calls == 1
    assert provider is initial

    assert len(manifest_factory.calls) == 1
    identity, fingerprint = manifest_factory.calls[0]
    assert identity.dim == 8
    assert fingerprint.dim == 8

    assert len(repo.ensure_calls) == 1
    ensure = repo.ensure_calls[0]
    assert ensure.auto_create is config.qdrant.auto_create
    assert ensure.identity.dim == 8
    assert ensure.expected_manifest is not None
    assert ensure.expected_manifest.dim == 8
    assert ensure.expected_manifest.embedding_fingerprint.dim == 8

    assert len(repo.search_calls) == 1
    assert repo.search_calls[0].vector == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    await asyncio.sleep(0)
    assert initial.close_calls == 1


async def test_consecutive_search_caches_refresh(tmp_path: Path) -> None:
    """Second search reuses the cached identity; no extra probe/build/refresh."""

    config = make_config(tmp_path / "cached", dim=0)
    repo = RecordingRepository(exists=True, collection_dim=8)
    initial = FakeEmbeddingProvider(dim=0, response_dim=8)
    factory = FakeEmbeddingProviderFactory(response_dim=8)
    manifest_factory = RecordingManifestFactory(config)
    service, _, _ = build_search_service(
        config,
        repo,
        provider=initial,
        factory=factory,
        manifest_factory=manifest_factory,
    )

    first = await service.search("one")
    second = await service.search("two")

    assert first.hits == []
    assert second.hits == []
    assert repo.collection_dim_calls == 1
    assert factory.overrides == [8]
    assert len(manifest_factory.calls) == 1
    assert len(repo.ensure_calls) == 2
    assert [call.identity.dim for call in repo.ensure_calls] == [8, 8]
    assert repo.ensure_calls[0].expected_manifest is repo.ensure_calls[1].expected_manifest
    assert initial.query_calls == 0
    assert factory.providers[0].query_calls == 2
    await asyncio.sleep(0)
    assert initial.close_calls == 1


async def test_pending_missing_collection_probe_and_create(tmp_path: Path) -> None:
    config = make_config(tmp_path / "missing", dim=0)
    repo = RecordingRepository(exists=False)
    initial = FakeEmbeddingProvider(dim=0, response_dim=8)
    factory = FakeEmbeddingProviderFactory(response_dim=8)
    manifest_factory = RecordingManifestFactory(config)
    service, _, _ = build_search_service(
        config,
        repo,
        provider=initial,
        factory=factory,
        manifest_factory=manifest_factory,
    )

    result = await service.search("hello")

    assert result.hits == []
    assert repo.collection_dim_calls == 1
    assert initial.document_calls == 1
    assert initial.received_documents == [["dimension-probe"]]
    assert initial.query_calls == 0
    assert factory.overrides == [8]
    assert factory.providers[0].query_calls == 1

    assert len(repo.ensure_calls) == 2
    first, second = repo.ensure_calls
    assert first.identity.dim == 0
    assert first.expected_manifest is None
    assert second.identity.dim == 8
    assert second.auto_create is True
    assert second.expected_manifest is not None
    assert second.expected_manifest.dim == 8

    assert len(manifest_factory.calls) == 1
    assert manifest_factory.calls[0][0].dim == 8
    assert repo.manifest is not None
    assert repo.manifest.dim == 8
    await asyncio.sleep(0)
    assert initial.close_calls == 1


async def test_pending_probe_failure_propagates(tmp_path: Path) -> None:
    config = make_config(tmp_path / "probe-failure", dim=0)
    repo = RecordingRepository(exists=False)
    failure = ChannelError(
        ErrorCode.EMBEDDING_TIMEOUT,
        render_message(
            ErrorCode.EMBEDDING_TIMEOUT,
            timeout_ms=5000,
            batch_index=0,
        ),
        details={"timeout_ms": 5000, "batch_index": 0},
    )
    initial = FakeEmbeddingProvider(
        dim=0,
        response_dim=8,
        document_failure=failure,
    )
    factory = FakeEmbeddingProviderFactory(response_dim=8)
    manifest_factory = RecordingManifestFactory(config)
    service, _, _ = build_search_service(
        config,
        repo,
        provider=initial,
        factory=factory,
        manifest_factory=manifest_factory,
    )

    with pytest.raises(ChannelError) as excinfo:
        await service.search("hello")

    assert excinfo.value.code is ErrorCode.EMBEDDING_TIMEOUT
    assert len(repo.ensure_calls) == 1
    assert repo.ensure_calls[0].expected_manifest is None
    assert manifest_factory.calls == []
    assert factory.overrides == []
    assert repo.search_calls == []


@pytest.mark.parametrize(
    "state",
    [
        CollectionState.READ_ONLY_INDEX_MISMATCH,
        CollectionState.READ_ONLY_CHUNKER_MISMATCH,
    ],
)
async def test_read_only_states_allow_query(
    tmp_path: Path,
    state: CollectionState,
) -> None:
    config = make_config(tmp_path / f"readonly-{state.value}", dim=8)
    hit = make_chunk_hit(document_index=0, content="alpha", vector_score=0.9)
    repo = RecordingRepository(
        hits=[hit],
        exists=True,
        state=state,
        collection_dim=8,
    )
    service, _, _ = build_search_service(config, repo)

    result = await service.search("hello")

    assert [item.content for item in result.hits] == ["alpha"]
    assert len(repo.ensure_calls) == 1
    assert repo.ensure_calls[0].expected_manifest is not None
    assert repo.ensure_calls[0].expected_manifest.dim == 8
