"""Collection creation, adoption, payload indexes, and compatibility.

``ensure_collection`` is the only business path that may write a manifest. The
state machine mirrors the frozen  pseudocode: probe, create or adopt only
with an expected manifest, validate named dense vectors, then run the full
seven-level manifest comparison (or the diagnostic identity comparison when no
expected manifest is supplied).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from qdrant_client import models as qm

from mcppaw_qdrant.domain.enums import CollectionState
from mcppaw_qdrant.domain.fingerprints import JSONValue
from mcppaw_qdrant.domain.models import DataSpaceIdentity, ManifestRecord
from mcppaw_qdrant.runtime.errors import (
    CompatibilityError,
    ErrorCode,
    McpawError,
    render_message,
)
from mcppaw_qdrant.storage.client import QdrantClientHandle, _IncompleteUpdate
from mcppaw_qdrant.storage.manifest import (
    ManifestComparison,
    compare_raw_manifest,
    compare_raw_manifest_identity,
    read_raw_manifest,
    write_manifest,
)

_LOGGER = logging.getLogger(__name__)
_VECTOR_NAME = "dense"
_INDEX_RETRYABLE_STATUS = frozenset({400, 422})


@dataclass(frozen=True)
class _CollectionProbe:
    dim: int
    distance: str
    vector_name: str
    points_count: int
    payload_fields: frozenset[str]


@dataclass(frozen=True)
class _IndexSpec:
    field_name: str
    schema: (
        qm.KeywordIndexParams
        | qm.IntegerIndexParams
        | qm.DatetimeIndexParams
        | qm.BoolIndexParams
        | qm.PayloadSchemaType
    )
    prefix: bool = False


@dataclass
class _PayloadIndexReport:
    created: int = 0
    existed: int = 0
    prefix_supported: bool = True
    errors: list[str] = field(default_factory=list)


def _collection_not_found(collection: str) -> CompatibilityError:
    return CompatibilityError(
        ErrorCode.COLLECTION_NOT_FOUND,
        render_message(ErrorCode.COLLECTION_NOT_FOUND, collection=collection),
        details={"collection": collection},
    )


def _manifest_missing(collection: str) -> CompatibilityError:
    return CompatibilityError(
        ErrorCode.MANIFEST_MISSING,
        render_message(ErrorCode.MANIFEST_MISSING),
        details={"collection": collection},
    )


def _as_json_value(value: object) -> JSONValue:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    return str(value)


def _incompatible(field_name: str, expected: object, actual: object) -> CompatibilityError:
    return CompatibilityError(
        ErrorCode.COLLECTION_INCOMPATIBLE,
        render_message(ErrorCode.COLLECTION_INCOMPATIBLE, field=field_name),
        details={
            "field": field_name,
            "expected": _as_json_value(expected),
            "actual": _as_json_value(actual),
        },
    )


def _is_vectorless_rejection(exc: McpawError) -> bool:
    """Only a 400 QDRANT_ERROR is treated as the vectorless-point capability refusal."""

    return exc.code is ErrorCode.QDRANT_ERROR and exc.details.get("http_status") == 400


def _vectorless_unsupported(collection: str, exc: BaseException) -> CompatibilityError:
    return CompatibilityError(
        ErrorCode.COLLECTION_INCOMPATIBLE,
        render_message(ErrorCode.COLLECTION_INCOMPATIBLE, field="record_semantics"),
        details={
            "field": "record_semantics",
            "expected": "vectorless point",
            "actual": type(exc).__name__,
        },
        cause=exc if isinstance(exc, Exception) else None,
    )


def _parse_version(version: str) -> tuple[int, int, int] | None:
    parts = version.split(".")
    if len(parts) < 2:
        return None
    try:
        major, minor = int(parts[0]), int(parts[1])
        patch = int(parts[2]) if len(parts) >= 3 else 0
    except ValueError:
        return None
    return major, minor, patch


async def _ensure_qdrant_version(handle: QdrantClientHandle) -> None:
    version = await handle.info_version()
    if version is None:
        return
    parsed = _parse_version(version)
    if parsed is not None and parsed < (1, 20, 0):
        raise CompatibilityError(
            ErrorCode.COLLECTION_INCOMPATIBLE,
            render_message(ErrorCode.COLLECTION_INCOMPATIBLE, field="record_semantics"),
            details={
                "field": "record_semantics",
                "expected": "qdrant>=1.20",
                "actual": version,
            },
        )


def _keyword_tenant_index() -> qm.KeywordIndexParams:
    return qm.KeywordIndexParams(
        type=qm.KeywordIndexType.KEYWORD,
        is_tenant=False,
        on_disk=False,
    )


def _payload_index_specs() -> tuple[_IndexSpec, ...]:
    return (
        _IndexSpec("record_type", _keyword_tenant_index()),
        _IndexSpec("document_id", _keyword_tenant_index()),
        _IndexSpec("status", _keyword_tenant_index()),
        _IndexSpec(
            "visible",
            qm.BoolIndexParams(type=qm.BoolIndexType.BOOL, on_disk=False),
        ),
        _IndexSpec("content_hash", _keyword_tenant_index()),
        _IndexSpec(
            "filename",
            qm.KeywordIndexParams(type=qm.KeywordIndexType.KEYWORD, prefix=True),
            prefix=True,
        ),
        _IndexSpec(
            "title",
            qm.KeywordIndexParams(type=qm.KeywordIndexType.KEYWORD, prefix=True),
            prefix=True,
        ),
        _IndexSpec(
            "filename_lower",
            qm.KeywordIndexParams(type=qm.KeywordIndexType.KEYWORD, prefix=True),
            prefix=True,
        ),
        _IndexSpec(
            "title_lower",
            qm.KeywordIndexParams(type=qm.KeywordIndexType.KEYWORD, prefix=True),
            prefix=True,
        ),
        _IndexSpec(
            "created_at",
            qm.DatetimeIndexParams(type=qm.DatetimeIndexType.DATETIME, on_disk=False),
        ),
        _IndexSpec(
            "updated_at",
            qm.DatetimeIndexParams(type=qm.DatetimeIndexType.DATETIME, on_disk=False),
        ),
        _IndexSpec("owner_instance_id", qm.PayloadSchemaType.KEYWORD),
        _IndexSpec("writer_token", qm.PayloadSchemaType.KEYWORD),
        _IndexSpec("lease_expires_at", qm.PayloadSchemaType.DATETIME),
        _IndexSpec("tags", qm.PayloadSchemaType.KEYWORD),
        _IndexSpec(
            "chunk_index",
            qm.IntegerIndexParams(
                type=qm.IntegerIndexType.INTEGER,
                lookup=True,
                range=False,
                on_disk=False,
            ),
        ),
    )


def _describe_vectors(
    vectors: qm.VectorParams | dict[str, qm.VectorParams] | None,
) -> str:
    if isinstance(vectors, dict):
        return ",".join(sorted(vectors)) if vectors else "named:empty"
    if isinstance(vectors, qm.VectorParams):
        return "unnamed"
    return "absent"


def _probe_from_info(info: qm.CollectionInfo) -> _CollectionProbe:
    vectors = info.config.params.vectors
    if not isinstance(vectors, dict) or set(vectors) != {_VECTOR_NAME}:
        raise _incompatible("vector_name", _VECTOR_NAME, _describe_vectors(vectors))
    params = vectors[_VECTOR_NAME]
    if params.size <= 0:
        raise _incompatible("vector_name", _VECTOR_NAME, "missing_size")
    return _CollectionProbe(
        dim=params.size,
        distance=params.distance.value,
        vector_name=_VECTOR_NAME,
        points_count=info.points_count if info.points_count is not None else 0,
        payload_fields=frozenset(info.payload_schema),
    )


async def _read_collection_probe(
    handle: QdrantClientHandle, collection: str
) -> _CollectionProbe | None:
    """Return the collection probe, or ``None`` when it does not exist."""

    response = await handle._execute(
        "get_collections",
        lambda: handle.client.get_collections(),
        stage="ensure_collection",
        retry="read",
    )
    if collection not in {item.name for item in response.collections}:
        return None
    try:
        info = await handle._execute(
            "get_collection",
            lambda: handle.client.get_collection(collection_name=collection),
            stage="ensure_collection",
            retry="read",
        )
    except CompatibilityError as exc:
        if exc.code is ErrorCode.COLLECTION_NOT_FOUND:
            return None
        raise
    return _probe_from_info(info)


def _validate_collection_vectors(probe: _CollectionProbe, identity: DataSpaceIdentity) -> None:
    if identity.vector_name != _VECTOR_NAME or probe.vector_name != identity.vector_name:
        raise _incompatible("vector_name", identity.vector_name, probe.vector_name)
    if identity.dim > 0 and probe.dim != identity.dim:
        raise CompatibilityError(
            ErrorCode.DIMENSION_MISMATCH,
            render_message(
                ErrorCode.DIMENSION_MISMATCH,
                expected=identity.dim,
                actual=probe.dim,
            ),
            details={
                "expected": identity.dim,
                "actual": probe.dim,
                "source": "collection",
            },
        )
    if probe.distance != identity.distance.value:
        raise _incompatible("distance", identity.distance.value, probe.distance)


async def _create_collection(
    handle: QdrantClientHandle,
    collection: str,
    identity: DataSpaceIdentity,
) -> None:
    if identity.vector_name != _VECTOR_NAME:
        raise _incompatible("vector_name", _VECTOR_NAME, identity.vector_name)
    if identity.dim <= 0:
        raise ValueError("create_collection requires a positive embedding dim")
    vectors_config: dict[str, qm.VectorParams] = {
        identity.vector_name: qm.VectorParams(
            size=identity.dim,
            distance=qm.Distance(identity.distance.value),
            on_disk=False,
            datatype=qm.Datatype.FLOAT32,
        )
    }
    await handle._execute(
        "create_collection",
        lambda: handle.client.create_collection(
            collection_name=collection,
            vectors_config=vectors_config,
            shard_number=1,
            replication_factor=1,
            write_consistency_factor=1,
            on_disk_payload=True,
            hnsw_config=qm.HnswConfigDiff(
                m=16,
                ef_construct=100,
                full_scan_threshold=10000,
                on_disk=False,
            ),
            optimizers_config=qm.OptimizersConfigDiff(
                default_segment_number=2,
                memmap_threshold=20000,
                indexing_threshold=20000,
                flush_interval_sec=5,
            ),
        ),
        stage="ensure_collection",
        retry="none",
        passthrough_409=True,
    )


def _prefix_rejected(exc: McpawError) -> bool:
    status = exc.details.get("http_status")
    return status in _INDEX_RETRYABLE_STATUS


async def _create_payload_index(
    handle: QdrantClientHandle,
    collection: str,
    spec: _IndexSpec,
) -> None:
    async def _create() -> None:
        result = await handle.client.create_payload_index(
            collection_name=collection,
            field_name=spec.field_name,
            field_schema=spec.schema,
            wait=True,
        )
        if result.status != qm.UpdateStatus.COMPLETED:
            raise _IncompleteUpdate()

    await handle._execute(
        f"create_payload_index:{spec.field_name}",
        _create,
        stage="ensure_collection",
        retry="write",
    )


async def _ensure_payload_indexes(
    handle: QdrantClientHandle,
    collection: str,
    *,
    existing: frozenset[str],
) -> _PayloadIndexReport:
    """Create every payload index; failures are recorded, never fatal."""

    report = _PayloadIndexReport()
    for spec in _payload_index_specs():
        if spec.field_name in existing:
            report.existed += 1
            continue
        try:
            await _create_payload_index(handle, collection, spec)
        except McpawError as exc:
            if not spec.prefix or not _prefix_rejected(exc):
                report.errors.append(spec.field_name)
                continue
            report.prefix_supported = False
            plain = _IndexSpec(spec.field_name, qm.PayloadSchemaType.KEYWORD)
            try:
                await _create_payload_index(handle, collection, plain)
            except McpawError:
                report.errors.append(spec.field_name)
            else:
                report.created += 1
        else:
            report.created += 1
    if report.errors:
        _LOGGER.warning(
            "payload index setup incomplete for %s (created=%d existed=%d errors=%d)",
            collection,
            report.created,
            report.existed,
            len(report.errors),
        )
    if not report.prefix_supported:
        _LOGGER.warning(
            "payload index prefix unsupported for %s; keyword fallback used",
            collection,
        )
    return report


def _comparison_details(comparison: ManifestComparison) -> dict[str, JSONValue]:
    details: dict[str, JSONValue] = {}
    if comparison.field is not None:
        details["field"] = comparison.field
    if comparison.expected is not None:
        details["expected"] = _as_json_value(comparison.expected)
    if comparison.actual is not None:
        details["actual"] = _as_json_value(comparison.actual)
    return details


async def _ensure_existing(
    *,
    handle: QdrantClientHandle,
    collection: str,
    probe: _CollectionProbe,
    identity: DataSpaceIdentity,
    auto_create: bool,
    expected_manifest: ManifestRecord | None,
) -> CollectionState:
    _validate_collection_vectors(probe, identity)
    raw_manifest = await read_raw_manifest(handle=handle, collection=collection)
    if raw_manifest is None:
        if probe.points_count == 0 and auto_create:
            if expected_manifest is None:
                raise _manifest_missing(collection)
            await _ensure_payload_indexes(handle, collection, existing=probe.payload_fields)
            try:
                await write_manifest(
                    handle=handle,
                    collection=collection,
                    manifest=expected_manifest,
                )
            except McpawError as exc:
                if _is_vectorless_rejection(exc):
                    raise _vectorless_unsupported(collection, exc) from exc
                raise
            return CollectionState.READY
        raise _manifest_missing(collection)
    if expected_manifest is not None:
        comparison = compare_raw_manifest(actual=raw_manifest, expected=expected_manifest)
    else:
        comparison = compare_raw_manifest_identity(
            actual=raw_manifest,
            identity=identity,
            actual_dim=probe.dim,
        )
    if comparison.code is not None:
        details = _comparison_details(comparison)
        raise CompatibilityError(
            comparison.code,
            render_message(comparison.code, **details),
            details=details,
        )
    await _ensure_payload_indexes(handle, collection, existing=probe.payload_fields)
    return CollectionState.READY if comparison.state is None else comparison.state


async def ensure_collection(
    handle: QdrantClientHandle,
    *,
    collection: str,
    identity: DataSpaceIdentity,
    auto_create: bool,
    expected_manifest: ManifestRecord | None = None,
) -> CollectionState:
    """Create, adopt, or verify the collection (the only manifest writer)."""

    await _ensure_qdrant_version(handle)
    probe = await _read_collection_probe(handle, collection)
    if probe is not None:
        return await _ensure_existing(
            handle=handle,
            collection=collection,
            probe=probe,
            identity=identity,
            auto_create=auto_create,
            expected_manifest=expected_manifest,
        )
    if not auto_create:
        raise _collection_not_found(collection)
    if identity.dim == 0:
        return CollectionState.PENDING_CREATE
    if expected_manifest is None:
        raise _manifest_missing(collection)
    try:
        await _create_collection(handle, collection, identity)
    except Exception as exc:
        # 409 is the documented concurrent-create control flow; re-read and
        # continue through the existing-collection branch without overwriting.
        if getattr(exc, "status_code", None) != 409:
            raise
        probe = await _read_collection_probe(handle, collection)
        if probe is None:
            raise _collection_not_found(collection) from exc
        return await _ensure_existing(
            handle=handle,
            collection=collection,
            probe=probe,
            identity=identity,
            auto_create=auto_create,
            expected_manifest=expected_manifest,
        )
    await _ensure_payload_indexes(handle, collection, existing=frozenset())
    try:
        await write_manifest(
            handle=handle,
            collection=collection,
            manifest=expected_manifest,
        )
    except McpawError as exc:
        if _is_vectorless_rejection(exc):
            raise _vectorless_unsupported(collection, exc) from exc
        raise
    return CollectionState.READY


async def read_collection_probe(
    handle: QdrantClientHandle, *, collection: str
) -> _CollectionProbe | None:
    """Expose the internal probe for drift re-check (storage-internal only)."""

    return await _read_collection_probe(handle, collection)


def validate_collection_vectors(probe: _CollectionProbe, identity: DataSpaceIdentity) -> None:
    """Expose vector validation for drift re-check (storage-internal only)."""

    _validate_collection_vectors(probe, identity)


async def collection_dim(handle: QdrantClientHandle, *, collection: str) -> int | None:
    """Return the collection's named-dense dimension without any writes."""

    probe = await _read_collection_probe(handle, collection)
    return None if probe is None else probe.dim


async def info_version(handle: QdrantClientHandle) -> str | None:
    """Return the cached Qdrant server version, or ``None`` when unavailable."""

    return await handle.info_version()
