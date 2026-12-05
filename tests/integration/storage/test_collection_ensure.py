"""Integration tests for collection creation, adoption, and compatibility."""

from __future__ import annotations

import logging

import pytest
from qdrant_client import AsyncQdrantClient, models

from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.domain.constants import MANIFEST_POINT_ID
from mcppaw_qdrant.domain.enums import CollectionState
from mcppaw_qdrant.domain.models import DataSpaceIdentity, ManifestRecord
from mcppaw_qdrant.runtime.clock import SystemClock
from mcppaw_qdrant.runtime.errors import (
    CompatibilityError,
    ErrorCode,
    StorageError,
)
from mcppaw_qdrant.storage import collection as collection_ops
from mcppaw_qdrant.storage import manifest as manifest_ops
from mcppaw_qdrant.storage.client import QdrantClientHandle
from mcppaw_qdrant.storage.repository import QdrantVectorRepository


async def _ensure(
    repo: QdrantVectorRepository,
    identity: DataSpaceIdentity,
    manifest: ManifestRecord,
) -> CollectionState:
    return await repo.ensure_collection(identity, True, expected_manifest=manifest)


async def _overwrite_manifest(
    local_qdrant: AsyncQdrantClient,
    collection: str,
    payload: dict[str, object],
) -> None:
    await local_qdrant.upsert(
        collection,
        [models.PointStruct(id=MANIFEST_POINT_ID, vector={}, payload=payload)],
        wait=True,
    )


async def test_auto_create_writes_manifest(
    repo: QdrantVectorRepository,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
) -> None:
    state = await _ensure(repo, identity, expected_manifest)
    assert state is CollectionState.READY
    assert await repo.read_manifest() == expected_manifest


async def test_adopt_empty_collection(
    repo: QdrantVectorRepository,
    local_qdrant: AsyncQdrantClient,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
) -> None:
    await local_qdrant.create_collection(
        repo.collection,
        vectors_config={
            "dense": models.VectorParams(size=4, distance=models.Distance.COSINE)
        },
    )
    state = await _ensure(repo, identity, expected_manifest)
    assert state is CollectionState.READY
    assert await repo.read_manifest() == expected_manifest


async def test_non_empty_without_manifest_fails(
    repo: QdrantVectorRepository,
    local_qdrant: AsyncQdrantClient,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
) -> None:
    await local_qdrant.create_collection(
        repo.collection,
        vectors_config={
            "dense": models.VectorParams(size=4, distance=models.Distance.COSINE)
        },
    )
    await local_qdrant.upsert(
        repo.collection,
        [
            models.PointStruct(
                id="00000000-0000-4000-8000-000000000001",
                vector={},
                payload={"record_type": "document"},
            )
        ],
        wait=True,
    )
    with pytest.raises(CompatibilityError) as exc:
        await _ensure(repo, identity, expected_manifest)
    assert exc.value.code is ErrorCode.MANIFEST_MISSING


async def test_vector_config_mismatch_fails(
    repo: QdrantVectorRepository,
    local_qdrant: AsyncQdrantClient,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
) -> None:
    await local_qdrant.create_collection(
        repo.collection,
        vectors_config={
            "dense": models.VectorParams(size=8, distance=models.Distance.COSINE)
        },
    )
    with pytest.raises(CompatibilityError) as exc:
        await _ensure(repo, identity, expected_manifest)
    assert exc.value.code is ErrorCode.DIMENSION_MISMATCH


async def test_expected_manifest_single_write(
    repo: QdrantVectorRepository,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[ManifestRecord] = []
    original = manifest_ops.write_manifest

    async def wrapper(
        *, handle: QdrantClientHandle, collection: str, manifest: ManifestRecord
    ) -> None:
        calls.append(manifest)
        await original(handle=handle, collection=collection, manifest=manifest)

    monkeypatch.setattr(manifest_ops, "write_manifest", wrapper, raising=False)
    monkeypatch.setattr(collection_ops, "write_manifest", wrapper, raising=False)

    state = await _ensure(repo, identity, expected_manifest)
    assert state is CollectionState.READY
    assert len(calls) == 1
    assert calls[0] == expected_manifest


async def test_collection_dim_readonly(
    repo: QdrantVectorRepository,
    local_qdrant: AsyncQdrantClient,
) -> None:
    await local_qdrant.create_collection(
        repo.collection,
        vectors_config={
            "dense": models.VectorParams(size=8, distance=models.Distance.COSINE)
        },
    )
    assert await repo.collection_dim() == 8
    assert await repo.collection_dim() == 8
    info = await local_qdrant.get_collection(repo.collection)
    vectors = info.config.params.vectors
    assert isinstance(vectors, dict)
    assert vectors["dense"].size == 8


async def test_startup_dim_zero_pending(
    config_dim_zero: AppConfig,
    identity_dim_zero: DataSpaceIdentity,
    local_qdrant: AsyncQdrantClient,
) -> None:
    zero_repo = QdrantVectorRepository.from_config(
        config=config_dim_zero,
        clock=SystemClock(),
        logger=logging.getLogger("tests.storage"),
    )
    try:
        state = await zero_repo.ensure_collection(
            identity_dim_zero,
            True,
            expected_manifest=None,
        )
        assert state is CollectionState.PENDING_CREATE
        assert not await local_qdrant.collection_exists(zero_repo.collection)
        with pytest.raises(CompatibilityError) as exc:
            await zero_repo.get_document(
                "04e44108-b914-51bd-9a12-f1ed5260aac5", False
            )
        assert exc.value.code is ErrorCode.COLLECTION_NOT_FOUND
    finally:
        await zero_repo.close()


@pytest.mark.parametrize(
    ("mutation", "expected_code", "expected_state"),
    (
        (
            {"payload_index_version": 2},
            None,
            CollectionState.READ_ONLY_INDEX_MISMATCH,
        ),
        (
            {"schema_version": 2},
            ErrorCode.SCHEMA_MISMATCH,
            None,
        ),
        (
            {"vector_name": "other"},
            ErrorCode.COLLECTION_INCOMPATIBLE,
            None,
        ),
    ),
)
async def test_raw_manifest_compatibility_matrix(
    repo: QdrantVectorRepository,
    local_qdrant: AsyncQdrantClient,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
    mutation: dict[str, object],
    expected_code: ErrorCode | None,
    expected_state: CollectionState | None,
) -> None:
    await _ensure(repo, identity, expected_manifest)
    payload = {
        **expected_manifest.model_dump(mode="json"),
        **mutation,
    }
    await _overwrite_manifest(local_qdrant, repo.collection, payload)

    if expected_code is None:
        state = await _ensure(repo, identity, expected_manifest)
        assert state is expected_state
        assert await repo.read_manifest() is None
    else:
        with pytest.raises(CompatibilityError) as exc:
            await _ensure(repo, identity, expected_manifest)
        assert exc.value.code is expected_code


async def test_low_qdrant_version_rejected(
    repo: QdrantVectorRepository,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _old_version(self: QdrantClientHandle) -> str:
        return "1.19.9"

    monkeypatch.setattr(QdrantClientHandle, "info_version", _old_version)
    with pytest.raises(CompatibilityError) as exc:
        await _ensure(repo, identity, expected_manifest)
    assert exc.value.code is ErrorCode.COLLECTION_INCOMPATIBLE
    assert exc.value.details["field"] == "record_semantics"
    assert exc.value.details["actual"] == "1.19.9"


async def test_vectorless_point_rejected(
    repo: QdrantVectorRepository,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _reject_write(
        *, handle: QdrantClientHandle, collection: str, manifest: ManifestRecord
    ) -> None:
        raise StorageError(
            ErrorCode.QDRANT_ERROR,
            "vectorless point rejected",
            retryable=False,
            details={"stage": "manifest", "http_status": 400},
        )

    monkeypatch.setattr(collection_ops, "write_manifest", _reject_write)
    with pytest.raises(CompatibilityError) as exc:
        await _ensure(repo, identity, expected_manifest)
    assert exc.value.code is ErrorCode.COLLECTION_INCOMPATIBLE
    assert exc.value.details["field"] == "record_semantics"


async def test_ensure_is_only_writer(
    repo: QdrantVectorRepository,
    local_qdrant: AsyncQdrantClient,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await local_qdrant.create_collection(
        repo.collection,
        vectors_config={
            "dense": models.VectorParams(size=4, distance=models.Distance.COSINE)
        },
    )
    calls: list[ManifestRecord] = []
    original = manifest_ops.write_manifest

    async def wrapper(
        *, handle: QdrantClientHandle, collection: str, manifest: ManifestRecord
    ) -> None:
        calls.append(manifest)
        await original(handle=handle, collection=collection, manifest=manifest)

    monkeypatch.setattr(collection_ops, "write_manifest", wrapper, raising=False)
    state = await _ensure(repo, identity, expected_manifest)
    assert state is CollectionState.READY
    assert len(calls) == 1
    await repo.read_manifest()
    assert len(calls) == 1


async def test_collection_dim(
    repo: QdrantVectorRepository,
    local_qdrant: AsyncQdrantClient,
) -> None:
    await local_qdrant.create_collection(
        repo.collection,
        vectors_config={
            "dense": models.VectorParams(size=8, distance=models.Distance.COSINE)
        },
    )
    assert await repo.collection_dim() == 8


async def test_close_then_probe_unavailable(
    repo: QdrantVectorRepository,
) -> None:
    await repo.close()
    with pytest.raises(StorageError) as exc:
        await repo.probe()
    assert exc.value.code is ErrorCode.QDRANT_UNAVAILABLE


async def test_recheck_recovers_ready(
    repo: QdrantVectorRepository,
    local_qdrant: AsyncQdrantClient,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _ensure(repo, identity, expected_manifest)
    incompatible = {
        **expected_manifest.model_dump(mode="json"),
        "payload_index_version": 2,
    }
    await _overwrite_manifest(local_qdrant, repo.collection, incompatible)
    assert (
        await _ensure(repo, identity, expected_manifest)
        is CollectionState.READ_ONLY_INDEX_MISMATCH
    )

    await _overwrite_manifest(
        local_qdrant,
        repo.collection,
        expected_manifest.model_dump(mode="json"),
    )
    monkeypatch.setattr(repo, "_last_compat_check_ms", -1_000_000_000)
    await repo.list_documents(None, 1)
    assert repo._state is CollectionState.READY


async def test_recheck_blocks_after_vector_drift(
    repo: QdrantVectorRepository,
    local_qdrant: AsyncQdrantClient,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _ensure(repo, identity, expected_manifest)
    await local_qdrant.delete_collection(repo.collection)
    await local_qdrant.create_collection(
        repo.collection,
        vectors_config={
            "dense": models.VectorParams(size=8, distance=models.Distance.DOT)
        },
    )
    monkeypatch.setattr(repo, "_last_compat_check_ms", -1_000_000_000)
    with pytest.raises(CompatibilityError) as exc:
        await repo.list_documents(None, 1)
    assert exc.value.code in {
        ErrorCode.DIMENSION_MISMATCH,
        ErrorCode.COLLECTION_INCOMPATIBLE,
    }


_MANIFEST_WRITE_ERRORS = (
    pytest.param(
        StorageError(
            ErrorCode.QDRANT_TIMEOUT,
            "timeout",
            retryable=True,
            details={"stage": "manifest", "timeout_ms": 5000},
        ),
        id="timeout",
    ),
    pytest.param(
        StorageError(
            ErrorCode.QDRANT_UNAVAILABLE,
            "unavailable",
            retryable=True,
            details={"service": "qdrant"},
        ),
        id="unavailable",
    ),
    pytest.param(
        StorageError(
            ErrorCode.QDRANT_AUTH_FAILED,
            "auth",
            retryable=False,
            details={"http_status": 401},
        ),
        id="auth",
    ),
    pytest.param(
        StorageError(
            ErrorCode.QDRANT_TLS_ERROR,
            "tls",
            retryable=False,
            details={"reason": "certificate_verify_failed"},
        ),
        id="tls",
    ),
    pytest.param(
        StorageError(
            ErrorCode.QDRANT_ERROR,
            "server",
            retryable=True,
            details={"stage": "manifest", "http_status": 503},
        ),
        id="5xx",
    ),
    pytest.param(
        StorageError(
            ErrorCode.QDRANT_REQUEST_TOO_LARGE,
            "too large",
            retryable=False,
            details={"actual_bytes": 10, "max_bytes": 5},
        ),
        id="413",
    ),
)


@pytest.mark.parametrize("error", _MANIFEST_WRITE_ERRORS)
async def test_manifest_write_errors_propagate(
    repo: QdrantVectorRepository,
    identity: DataSpaceIdentity,
    expected_manifest: ManifestRecord,
    monkeypatch: pytest.MonkeyPatch,
    error: StorageError,
) -> None:
    async def _fail_write(
        *, handle: QdrantClientHandle, collection: str, manifest: ManifestRecord
    ) -> None:
        raise error

    monkeypatch.setattr(collection_ops, "write_manifest", _fail_write)
    with pytest.raises(StorageError) as exc:
        await _ensure(repo, identity, expected_manifest)
    assert exc.value is error
    assert exc.value.code is error.code
    assert exc.value.retryable is error.retryable
    assert exc.value.details == error.details
