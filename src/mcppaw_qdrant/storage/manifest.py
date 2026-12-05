"""Manifest raw reading, construction, and compatibility comparison.

The write model ``ManifestRecord`` is intentionally strict and describes only the
current schema. Compatibility must still be diagnosable for older/incompatible
payloads, so storage reads the fixed manifest point through ``RawManifest`` and
compares raw fields. The public ``read_manifest`` returns a ``ManifestRecord``
only when the payload is fully compatible with the current write model.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import cast

from pydantic import ValidationError
from qdrant_client import models as qm

from mcppaw_qdrant.domain.constants import (
    MANIFEST_POINT_ID,
    PAYLOAD_INDEX_VERSION,
    TEXT_NORMALIZATION_ID,
)
from mcppaw_qdrant.domain.enums import CollectionState, RecordType
from mcppaw_qdrant.domain.fingerprints import JSONValue, embedding_fingerprint_hash
from mcppaw_qdrant.domain.models import (
    DataSpaceIdentity,
    EmbeddingFingerprint,
    ManifestRecord,
)
from mcppaw_qdrant.runtime.errors import (
    CompatibilityError,
    ErrorCode,
    render_message,
)
from mcppaw_qdrant.storage.client import QdrantClientHandle, _IncompleteUpdate

_SHORT_HASH_CHARS = 12
_KB_HASH_WARNING = "knowledge_base_name_hash"


@dataclass(frozen=True)
class ManifestComparison:
    """Diagnostic result of a manifest comparison."""

    state: CollectionState | None = None
    code: ErrorCode | None = None
    field: str | None = None
    expected: object | None = None
    actual: object | None = None
    warn: tuple[str, ...] = ()


@dataclass(frozen=True)
class RawManifest:
    """Structurally valid manifest payload without current-schema constraints."""

    payload: dict[str, JSONValue]
    schema_version: int
    payload_index_version: int
    chunker_version: int
    chunker_fingerprint: str
    vector_name: str
    dim: int
    distance: str
    embedding_fingerprint: dict[str, JSONValue]
    embedding_fingerprint_hash: str
    knowledge_base_name_hash: str


def _short(value: str) -> str:
    return value[:_SHORT_HASH_CHARS]


def _manifest_missing(collection: str) -> CompatibilityError:
    return CompatibilityError(
        ErrorCode.MANIFEST_MISSING,
        render_message(ErrorCode.MANIFEST_MISSING),
        details={"collection": collection},
    )


def _collection_not_found(collection: str) -> CompatibilityError:
    return CompatibilityError(
        ErrorCode.COLLECTION_NOT_FOUND,
        render_message(ErrorCode.COLLECTION_NOT_FOUND, collection=collection),
        details={"collection": collection},
    )


def _require_int(payload: dict[str, object], key: str, collection: str) -> int:
    value = payload.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise _manifest_missing(collection)
    return value


def _require_str(payload: dict[str, object], key: str, collection: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str):
        raise _manifest_missing(collection)
    return value


def _require_timestamp(payload: dict[str, object], key: str, collection: str) -> str:
    value = _require_str(payload, key, collection)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise _manifest_missing(collection) from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise _manifest_missing(collection)
    return value


def _require_canonical_uuid(payload: dict[str, object], key: str, collection: str) -> str:
    value = _require_str(payload, key, collection)
    try:
        canonical = str(uuid.UUID(value))
    except ValueError as exc:
        raise _manifest_missing(collection) from exc
    if canonical != value:
        raise _manifest_missing(collection)
    return value


def _raw_from_payload(payload: object, *, collection: str) -> RawManifest:
    if not isinstance(payload, dict):
        raise _manifest_missing(collection)
    data = cast("dict[str, object]", payload)
    if data.get("record_type") != RecordType.MANIFEST.value:
        raise _manifest_missing(collection)
    embedding_fingerprint = data.get("embedding_fingerprint")
    if not isinstance(embedding_fingerprint, dict):
        raise _manifest_missing(collection)
    _require_timestamp(data, "created_at", collection)
    _require_timestamp(data, "updated_at", collection)
    _require_canonical_uuid(data, "writer_instance_id", collection)
    _require_str(data, "app_version", collection)
    return RawManifest(
        payload=cast("dict[str, JSONValue]", payload),
        schema_version=_require_int(data, "schema_version", collection),
        payload_index_version=_require_int(data, "payload_index_version", collection),
        chunker_version=_require_int(data, "chunker_version", collection),
        chunker_fingerprint=_require_str(data, "chunker_fingerprint", collection),
        vector_name=_require_str(data, "vector_name", collection),
        dim=_require_int(data, "dim", collection),
        distance=_require_str(data, "distance", collection),
        embedding_fingerprint=cast("dict[str, JSONValue]", embedding_fingerprint),
        embedding_fingerprint_hash=_require_str(data, "embedding_fingerprint_hash", collection),
        knowledge_base_name_hash=_require_str(data, "knowledge_base_name_hash", collection),
    )


def _raw_from_record(record: ManifestRecord) -> RawManifest:
    payload = record.model_dump(mode="json")
    return RawManifest(
        payload=cast("dict[str, JSONValue]", payload),
        schema_version=record.schema_version,
        payload_index_version=record.payload_index_version,
        chunker_version=record.chunker_version,
        chunker_fingerprint=record.chunker_fingerprint,
        vector_name=record.vector_name,
        dim=record.dim,
        distance=record.distance.value,
        embedding_fingerprint=record.embedding_fingerprint.model_dump(mode="json"),
        embedding_fingerprint_hash=record.embedding_fingerprint_hash,
        knowledge_base_name_hash=record.knowledge_base_name_hash,
    )


async def read_raw_manifest(*, handle: QdrantClientHandle, collection: str) -> RawManifest | None:
    """Read the fixed manifest point as a structural raw manifest.

    Missing fields or invalid field types are ``MANIFEST_MISSING``; values that
    are structurally valid but incompatible with the current schema are returned
    so the comparison matrix can diagnose them.
    """

    try:
        records = await handle._execute(
            "read_manifest",
            lambda: handle.client.retrieve(
                collection_name=collection,
                ids=[MANIFEST_POINT_ID],
                with_payload=True,
                with_vectors=False,
            ),
            stage="manifest",
            retry="read",
        )
    except CompatibilityError as exc:
        if exc.code is ErrorCode.COLLECTION_NOT_FOUND:
            raise _collection_not_found(collection) from exc
        raise
    if not records:
        return None
    return _raw_from_payload(records[0].payload, collection=collection)


async def read_manifest(*, handle: QdrantClientHandle, collection: str) -> ManifestRecord | None:
    """Return the manifest only when it validates against the current schema."""

    raw = await read_raw_manifest(handle=handle, collection=collection)
    if raw is None:
        return None
    try:
        return ManifestRecord.model_validate(raw.payload)
    except ValidationError:
        # Structurally readable but schema-incompatible (older/newer payload).
        # Callers that need compatibility diagnosis use read_raw_manifest.
        return None


async def write_manifest(
    *,
    handle: QdrantClientHandle,
    collection: str,
    manifest: ManifestRecord,
) -> None:
    """Write and verify the fixed manifest point (ensure/tests only)."""

    payload = manifest.model_dump(mode="json")

    async def _upsert() -> None:
        result = await handle.client.upsert(
            collection_name=collection,
            points=[qm.PointStruct(id=MANIFEST_POINT_ID, vector={}, payload=payload)],
            wait=True,
        )
        if result.status != qm.UpdateStatus.COMPLETED:
            raise _IncompleteUpdate()

    await handle._execute("write_manifest", _upsert, stage="manifest", retry="write")
    actual = await read_manifest(handle=handle, collection=collection)
    if actual is None or actual.model_dump(mode="json") != payload:
        raise _manifest_missing(collection)


def build_manifest(
    *,
    identity: DataSpaceIdentity,
    embedding_fingerprint: EmbeddingFingerprint,
    chunker_version: int,
    chunker_fingerprint: str,
    knowledge_base_name_hash: str,
    app_version: str,
    writer_instance_id: str,
    now: datetime,
) -> ManifestRecord:
    """Build a manifest from an identity and the current chunker identity."""

    if embedding_fingerprint.dim <= 0:
        raise ValueError("build_manifest requires embedding_fingerprint.dim > 0")
    if embedding_fingerprint.text_normalization != TEXT_NORMALIZATION_ID:
        raise ValueError(
            f"embedding_fingerprint.text_normalization must be {TEXT_NORMALIZATION_ID!r}"
        )
    fingerprint_hash = embedding_fingerprint_hash(embedding_fingerprint)
    if identity.embedding_fingerprint_hash != fingerprint_hash:
        raise ValueError("identity.embedding_fingerprint_hash must match embedding_fingerprint")
    return ManifestRecord(
        schema_version=identity.schema_version,
        payload_index_version=PAYLOAD_INDEX_VERSION,
        chunker_version=chunker_version,
        chunker_fingerprint=chunker_fingerprint,
        vector_name=identity.vector_name,
        dim=embedding_fingerprint.dim,
        distance=identity.distance,
        embedding_fingerprint=embedding_fingerprint,
        embedding_fingerprint_hash=fingerprint_hash,
        knowledge_base_name_hash=knowledge_base_name_hash,
        created_at=now,
        updated_at=now,
        writer_instance_id=writer_instance_id,
        app_version=app_version,
    )


def compare_raw_manifest(*, actual: RawManifest, expected: ManifestRecord) -> ManifestComparison:
    """Apply the seven-level comparison matrix to a raw manifest."""

    if actual.schema_version != expected.schema_version:
        return ManifestComparison(
            code=ErrorCode.SCHEMA_MISMATCH,
            field="schema_version",
            expected=expected.schema_version,
            actual=actual.schema_version,
        )
    expected_fingerprint = expected.embedding_fingerprint.model_dump(mode="json")
    if (
        actual.embedding_fingerprint_hash != expected.embedding_fingerprint_hash
        or actual.embedding_fingerprint != expected_fingerprint
    ):
        return ManifestComparison(
            code=ErrorCode.COLLECTION_INCOMPATIBLE,
            field="embedding_fingerprint",
            expected=_short(expected.embedding_fingerprint_hash),
            actual=_short(actual.embedding_fingerprint_hash),
        )
    if actual.vector_name != expected.vector_name:
        return ManifestComparison(
            code=ErrorCode.COLLECTION_INCOMPATIBLE,
            field="vector_name",
            expected=expected.vector_name,
            actual=actual.vector_name,
        )
    if actual.dim != expected.dim:
        return ManifestComparison(
            code=ErrorCode.DIMENSION_MISMATCH,
            field="dim",
            expected=expected.dim,
            actual=actual.dim,
        )
    if actual.distance != expected.distance.value:
        return ManifestComparison(
            code=ErrorCode.COLLECTION_INCOMPATIBLE,
            field="distance",
            expected=expected.distance.value,
            actual=actual.distance,
        )

    warn: list[str] = []
    state: CollectionState | None = None
    field: str | None = None
    expected_value: object | None = None
    actual_value: object | None = None
    if actual.payload_index_version != expected.payload_index_version:
        state = CollectionState.READ_ONLY_INDEX_MISMATCH
        field = "payload_index_version"
        expected_value = expected.payload_index_version
        actual_value = actual.payload_index_version
    elif (
        actual.chunker_fingerprint != expected.chunker_fingerprint
        or actual.chunker_version != expected.chunker_version
    ):
        state = CollectionState.READ_ONLY_CHUNKER_MISMATCH
        if actual.chunker_fingerprint != expected.chunker_fingerprint:
            field = "chunker_fingerprint"
            expected_value = _short(expected.chunker_fingerprint)
            actual_value = _short(actual.chunker_fingerprint)
        else:
            field = "chunker_version"
            expected_value = expected.chunker_version
            actual_value = actual.chunker_version
    if actual.knowledge_base_name_hash != expected.knowledge_base_name_hash:
        warn.append(_KB_HASH_WARNING)
    return ManifestComparison(
        state=state,
        code=None,
        field=field,
        expected=expected_value,
        actual=actual_value,
        warn=tuple(warn),
    )


def compare_manifest(*, actual: ManifestRecord, expected: ManifestRecord) -> ManifestComparison:
    """Compatibility wrapper for callers already holding a valid ManifestRecord."""

    return compare_raw_manifest(actual=_raw_from_record(actual), expected=expected)


def compare_raw_manifest_identity(
    *,
    actual: RawManifest,
    identity: DataSpaceIdentity,
    actual_dim: int,
) -> ManifestComparison:
    """Diagnostic-only comparison used when no expected manifest is supplied."""

    if actual.schema_version != identity.schema_version:
        return ManifestComparison(
            code=ErrorCode.SCHEMA_MISMATCH,
            field="schema_version",
            expected=identity.schema_version,
            actual=actual.schema_version,
        )
    if actual.vector_name != identity.vector_name:
        return ManifestComparison(
            code=ErrorCode.COLLECTION_INCOMPATIBLE,
            field="vector_name",
            expected=identity.vector_name,
            actual=actual.vector_name,
        )
    if actual.distance != identity.distance.value:
        return ManifestComparison(
            code=ErrorCode.COLLECTION_INCOMPATIBLE,
            field="distance",
            expected=identity.distance.value,
            actual=actual.distance,
        )
    if actual.embedding_fingerprint_hash != identity.embedding_fingerprint_hash:
        return ManifestComparison(
            code=ErrorCode.COLLECTION_INCOMPATIBLE,
            field="embedding_fingerprint",
            expected=_short(identity.embedding_fingerprint_hash),
            actual=_short(actual.embedding_fingerprint_hash),
        )
    if actual.dim != actual_dim:
        return ManifestComparison(
            code=ErrorCode.DIMENSION_MISMATCH,
            field="dim",
            expected=actual_dim,
            actual=actual.dim,
        )
    return ManifestComparison()


def compare_manifest_identity(
    *,
    actual: ManifestRecord,
    identity: DataSpaceIdentity,
    actual_dim: int,
) -> ManifestComparison:
    """Compatibility wrapper for the diagnostic identity comparison."""

    return compare_raw_manifest_identity(
        actual=_raw_from_record(actual),
        identity=identity,
        actual_dim=actual_dim,
    )
