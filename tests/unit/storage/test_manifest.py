"""Unit tests for manifest construction and the raw comparison matrix."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast

import pytest

from mcppaw_qdrant.domain.constants import (
    PAYLOAD_INDEX_VERSION,
    SCHEMA_VERSION,
)
from mcppaw_qdrant.domain.enums import CollectionState, DistanceMetric, RecordType
from mcppaw_qdrant.domain.fingerprints import (
    build_embedding_fingerprint,
    embedding_fingerprint_hash,
)
from mcppaw_qdrant.domain.models import (
    DataSpaceIdentity,
    EmbeddingFingerprint,
    ManifestRecord,
)
from mcppaw_qdrant.runtime.errors import ErrorCode
from mcppaw_qdrant.storage.client import QdrantClientHandle
from mcppaw_qdrant.storage.manifest import (
    build_manifest,
    compare_raw_manifest,
    read_raw_manifest,
)

_NOW = datetime(2026, 12, 1, 12, 30, 45, 123456, tzinfo=UTC)
_WRITER_INSTANCE_ID = "00000000-0000-4000-8000-0000000000aa"
_CHUNKER_FINGERPRINT = "a" * 64
_OTHER_CHUNKER_FINGERPRINT = "d" * 64
_KB_HASH = "b" * 64
_DATA_SPACE_ID = "0123456789abcdef"


class _FakeClient:
    def __init__(self, payload: dict[str, Any] | None) -> None:
        self._payload = payload

    async def retrieve(self, **_kwargs: object) -> list[SimpleNamespace]:
        if self._payload is None:
            return []
        return [SimpleNamespace(payload=self._payload)]


class _FakeHandle:
    def __init__(self, payload: dict[str, Any] | None) -> None:
        self.client = _FakeClient(payload)

    async def _execute(
        self,
        _operation: str,
        fn: Any,
        *,
        stage: str,
        retry: str,
        passthrough_409: bool = False,
    ) -> Any:
        return await fn()


def _fingerprint(
    *, model: str = "embedding-model", dim: int = 8
) -> EmbeddingFingerprint:
    return build_embedding_fingerprint(
        provider="openai",
        model=model,
        revision="2026-11",
        quantization="none",
        dim=dim,
        normalize=True,
        query_prefix="query: ",
        document_prefix="passage: ",
        max_length=512,
    )


def _identity(
    *,
    fingerprint: EmbeddingFingerprint | None = None,
    distance: DistanceMetric = DistanceMetric.COSINE,
) -> DataSpaceIdentity:
    resolved = fingerprint if fingerprint is not None else _fingerprint()
    return DataSpaceIdentity(
        endpoint="http://127.0.0.1:6333",
        collection="mcppaw_test",
        embedding_fingerprint=resolved,
        embedding_fingerprint_hash=embedding_fingerprint_hash(resolved),
        distance=distance,
        vector_name="dense",
        schema_version=SCHEMA_VERSION,
        data_space_id=None if resolved.dim == 0 else _DATA_SPACE_ID,
    )


def _manifest(
    *,
    identity: DataSpaceIdentity | None = None,
    chunker_version: int = 1,
    chunker_fingerprint: str = _CHUNKER_FINGERPRINT,
    knowledge_base_name_hash: str = _KB_HASH,
) -> ManifestRecord:
    resolved = identity if identity is not None else _identity()
    return build_manifest(
        identity=resolved,
        embedding_fingerprint=resolved.embedding_fingerprint,
        chunker_version=chunker_version,
        chunker_fingerprint=chunker_fingerprint,
        knowledge_base_name_hash=knowledge_base_name_hash,
        app_version="0.1.4",
        writer_instance_id=_WRITER_INSTANCE_ID,
        now=_NOW,
    )


def _payload(manifest: ManifestRecord) -> dict[str, Any]:
    return manifest.model_dump(mode="json")


def _handle(payload: dict[str, Any]) -> QdrantClientHandle:
    return cast(QdrantClientHandle, _FakeHandle(payload))


_MATRIX_CASES = (
    pytest.param({}, None, None, None, (), id="ready"),
    pytest.param(
        {"schema_version": SCHEMA_VERSION + 1},
        ErrorCode.SCHEMA_MISMATCH,
        None,
        "schema_version",
        (),
        id="schema-newer",
    ),
    pytest.param(
        {"schema_version": SCHEMA_VERSION - 1},
        ErrorCode.SCHEMA_MISMATCH,
        None,
        "schema_version",
        (),
        id="schema-older",
    ),
    pytest.param(
        {"embedding_fingerprint_hash": "c" * 64},
        ErrorCode.COLLECTION_INCOMPATIBLE,
        None,
        "embedding_fingerprint",
        (),
        id="fingerprint-hash",
    ),
    pytest.param(
        {"embedding_fingerprint": _fingerprint(model="other-model").model_dump(mode="json")},
        ErrorCode.COLLECTION_INCOMPATIBLE,
        None,
        "embedding_fingerprint",
        (),
        id="fingerprint-object",
    ),
    pytest.param(
        {"vector_name": "other"},
        ErrorCode.COLLECTION_INCOMPATIBLE,
        None,
        "vector_name",
        (),
        id="vector-name",
    ),
    pytest.param(
        {"dim": 16},
        ErrorCode.DIMENSION_MISMATCH,
        None,
        "dim",
        (),
        id="dim",
    ),
    pytest.param(
        {"distance": DistanceMetric.DOT.value},
        ErrorCode.COLLECTION_INCOMPATIBLE,
        None,
        "distance",
        (),
        id="distance",
    ),
    pytest.param(
        {"payload_index_version": PAYLOAD_INDEX_VERSION + 1},
        None,
        CollectionState.READ_ONLY_INDEX_MISMATCH,
        "payload_index_version",
        (),
        id="payload-index-version",
    ),
    pytest.param(
        {"chunker_version": 2},
        None,
        CollectionState.READ_ONLY_CHUNKER_MISMATCH,
        "chunker_version",
        (),
        id="chunker-version",
    ),
    pytest.param(
        {"chunker_fingerprint": _OTHER_CHUNKER_FINGERPRINT},
        None,
        CollectionState.READ_ONLY_CHUNKER_MISMATCH,
        "chunker_fingerprint",
        (),
        id="chunker-fingerprint",
    ),
    pytest.param(
        {"knowledge_base_name_hash": "e" * 64},
        None,
        None,
        None,
        ("knowledge_base_name_hash",),
        id="knowledge-base-name-hash-warn",
    ),
)


@pytest.mark.parametrize(
    ("update", "code", "state", "field", "warn"),
    _MATRIX_CASES,
)
async def test_compare_matrix(
    update: dict[str, object],
    code: ErrorCode | None,
    state: CollectionState | None,
    field: str | None,
    warn: tuple[str, ...],
) -> None:
    expected = _manifest()
    payload = {**_payload(expected), **update}
    raw = await read_raw_manifest(handle=_handle(payload), collection="mcppaw_test")
    assert raw is not None

    comparison = compare_raw_manifest(actual=raw, expected=expected)

    assert comparison.code == code
    assert comparison.state == state
    assert comparison.field == field
    assert comparison.warn == warn


async def test_read_only_chunker_mismatch() -> None:
    expected = _manifest()
    payload = {
        **_payload(expected),
        "chunker_version": 2,
        "chunker_fingerprint": _OTHER_CHUNKER_FINGERPRINT,
    }
    raw = await read_raw_manifest(handle=_handle(payload), collection="mcppaw_test")
    assert raw is not None

    comparison = compare_raw_manifest(actual=raw, expected=expected)

    assert comparison.state is CollectionState.READ_ONLY_CHUNKER_MISMATCH
    assert comparison.code is None
    assert comparison.field == "chunker_fingerprint"
    assert comparison.expected == _CHUNKER_FINGERPRINT[:12]
    assert comparison.actual == _OTHER_CHUNKER_FINGERPRINT[:12]

    both_payload = {
        **_payload(expected),
        "payload_index_version": PAYLOAD_INDEX_VERSION + 1,
        "chunker_fingerprint": _OTHER_CHUNKER_FINGERPRINT,
    }
    both_raw = await read_raw_manifest(
        handle=_handle(both_payload), collection="mcppaw_test"
    )
    assert both_raw is not None
    assert (
        compare_raw_manifest(actual=both_raw, expected=expected).state
        is CollectionState.READ_ONLY_INDEX_MISMATCH
    )


async def test_malformed_raw_manifest_is_missing() -> None:
    payload = _payload(_manifest())
    payload.pop("schema_version")
    from mcppaw_qdrant.runtime.errors import CompatibilityError

    with pytest.raises(CompatibilityError) as exc:
        await read_raw_manifest(handle=_handle(payload), collection="mcppaw_test")
    assert exc.value.code is ErrorCode.MANIFEST_MISSING


def test_build_manifest_pure() -> None:
    identity = _identity()
    fingerprint = identity.embedding_fingerprint

    manifest = _manifest(identity=identity)

    assert manifest.record_type is RecordType.MANIFEST
    assert manifest.schema_version == SCHEMA_VERSION
    assert manifest.payload_index_version == PAYLOAD_INDEX_VERSION
    assert manifest.chunker_version == 1
    assert manifest.chunker_fingerprint == _CHUNKER_FINGERPRINT
    assert manifest.vector_name == "dense"
    assert manifest.dim == fingerprint.dim
    assert manifest.distance == identity.distance
    assert manifest.embedding_fingerprint == fingerprint
    assert manifest.embedding_fingerprint_hash == identity.embedding_fingerprint_hash
    assert manifest.knowledge_base_name_hash == _KB_HASH
    assert manifest.writer_instance_id == _WRITER_INSTANCE_ID
    assert manifest.app_version == "0.1.4"
    assert manifest.created_at == _NOW
    assert manifest.updated_at == _NOW

    assert _manifest(identity=identity) == manifest

    other_fingerprint = _fingerprint(model="other-model")
    with pytest.raises(ValueError, match="embedding_fingerprint_hash"):
        build_manifest(
            identity=identity,
            embedding_fingerprint=other_fingerprint,
            chunker_version=1,
            chunker_fingerprint=_CHUNKER_FINGERPRINT,
            knowledge_base_name_hash=_KB_HASH,
            app_version="0.1.4",
            writer_instance_id=_WRITER_INSTANCE_ID,
            now=_NOW,
        )

    zero_identity = _identity(fingerprint=_fingerprint(dim=0))
    with pytest.raises(ValueError, match="dim"):
        build_manifest(
            identity=zero_identity,
            embedding_fingerprint=zero_identity.embedding_fingerprint,
            chunker_version=1,
            chunker_fingerprint=_CHUNKER_FINGERPRINT,
            knowledge_base_name_hash=_KB_HASH,
            app_version="0.1.4",
            writer_instance_id=_WRITER_INSTANCE_ID,
            now=_NOW,
        )

    invalid_normalization = EmbeddingFingerprint.model_construct(
        **{**fingerprint.model_dump(), "text_normalization": "other-normalization"}
    )
    with pytest.raises(ValueError, match="text_normalization"):
        build_manifest(
            identity=identity,
            embedding_fingerprint=invalid_normalization,
            chunker_version=1,
            chunker_fingerprint=_CHUNKER_FINGERPRINT,
            knowledge_base_name_hash=_KB_HASH,
            app_version="0.1.4",
            writer_instance_id=_WRITER_INSTANCE_ID,
            now=_NOW,
        )


@pytest.mark.parametrize(
    "field",
    ("created_at", "updated_at", "writer_instance_id", "app_version"),
)
async def test_raw_manifest_requires_diagnostic_fields(field: str) -> None:
    payload = _payload(_manifest())
    payload.pop(field)
    from mcppaw_qdrant.runtime.errors import CompatibilityError

    with pytest.raises(CompatibilityError) as exc:
        await read_raw_manifest(handle=_handle(payload), collection="mcppaw_test")
    assert exc.value.code is ErrorCode.MANIFEST_MISSING


@pytest.mark.parametrize(
    "timestamp",
    ("2026-12-01T00:00:00", "2026-12-01T00:00:00+08:00"),
)
async def test_raw_manifest_requires_aware_utc_timestamp(timestamp: str) -> None:
    payload = _payload(_manifest())
    payload["created_at"] = timestamp
    from mcppaw_qdrant.runtime.errors import CompatibilityError

    with pytest.raises(CompatibilityError) as exc:
        await read_raw_manifest(handle=_handle(payload), collection="mcppaw_test")
    assert exc.value.code is ErrorCode.MANIFEST_MISSING


@pytest.mark.parametrize(
    "writer_instance_id",
    ("not-a-uuid", "00000000-0000-4000-8000-0000000000AA"),
)
async def test_raw_manifest_requires_canonical_writer_uuid(
    writer_instance_id: str,
) -> None:
    payload = _payload(_manifest())
    payload["writer_instance_id"] = writer_instance_id
    from mcppaw_qdrant.runtime.errors import CompatibilityError

    with pytest.raises(CompatibilityError) as exc:
        await read_raw_manifest(handle=_handle(payload), collection="mcppaw_test")
    assert exc.value.code is ErrorCode.MANIFEST_MISSING
