"""Qdrant URL normalization and cryptographic identity derivation.

Pure functions only: no environment access, no network, no logging, no clock.
``build_fingerprint_from_config`` is the single 10-field fingerprint entry point;
``resolve_dataspace`` is the single ``data_space_id`` derivation point.
"""

from __future__ import annotations

import socket
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from mcppaw_qdrant.domain.fingerprints import (
    JSONValue,
    build_embedding_fingerprint,
    canonical_json,
    embedding_fingerprint_hash,
    sha256_hex,
)
from mcppaw_qdrant.domain.ids import canonical_uuid, instance_id_for
from mcppaw_qdrant.domain.models import DataSpaceIdentity, EmbeddingFingerprint

if TYPE_CHECKING:
    from mcppaw_qdrant.config.models import AppConfig

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_DEFAULT_PORTS = {"http": 80, "https": 443}
_DATA_SPACE_ID_LENGTH = 16


def normalize_qdrant_url(url: str) -> str:
    """Return the canonical Qdrant endpoint identity for *url*.

    Rules : scheme in ``{http, https}``; lowercase scheme/host; omit
    default ports 80/443; drop a trailing ``/``; reject userinfo, query,
    fragment, a non-empty path other than ``/``, and an empty host. The result
    is idempotent under this function.
    """
    if not isinstance(url, str):
        raise ValueError(f"normalize_qdrant_url expects str, got {type(url).__name__}")
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise ValueError(f"qdrant URL scheme must be http or https: {url!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("qdrant URL must not contain userinfo")
    if parsed.query or parsed.fragment:
        raise ValueError("qdrant URL must not contain a query or fragment")
    if parsed.path not in ("", "/"):
        raise ValueError("qdrant URL must not contain a path")
    host = parsed.hostname
    if not host:
        raise ValueError("qdrant URL must contain a host")
    host = host.lower()
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"invalid qdrant URL: {exc}") from exc
    host_part = f"[{host}]" if ":" in host else host
    if port is None or port == _DEFAULT_PORTS[scheme]:
        return f"{scheme}://{host_part}"
    return f"{scheme}://{host_part}:{port}"


def build_fingerprint_from_config(
    config: AppConfig, *, dim: int | None = None
) -> EmbeddingFingerprint:
    """Build the exact 10-field embedding fingerprint from *config*.

    ``provider`` comes from the primary embedding channel protocol; *dim* may
    override ``embedding.dim`` with a probed value. A missing channel raises
    ``ValueError`` (the loader's cross-field validation rejects it first).
    """
    embedding = config.embedding
    channel = next(
        (item for item in config.channels if item.name == embedding.channel),
        None,
    )
    if channel is None:
        raise ValueError(f"embedding channel not found: {embedding.channel!r}")
    return build_embedding_fingerprint(
        provider=channel.protocol.value,
        model=embedding.model,
        revision=embedding.revision,
        quantization=embedding.quantization,
        dim=embedding.dim if dim is None else dim,
        normalize=embedding.normalize,
        query_prefix=embedding.query_prefix,
        document_prefix=embedding.document_prefix,
        max_length=embedding.max_length,
    )


def resolve_dataspace(
    *,
    config: AppConfig,
    collection: str,
    fingerprint: EmbeddingFingerprint,
) -> DataSpaceIdentity:
    """Derive the data-space identity for *collection* and *fingerprint*.

    ``data_space_id`` hashes the canonical JSON of endpoint, collection,
    fingerprint hash, distance, vector name, and schema version; it is ``None``
    while ``fingerprint.dim`` is 0 (probe-only, never persisted).
    """
    endpoint = normalize_qdrant_url(config.qdrant.url)
    fingerprint_hash = embedding_fingerprint_hash(fingerprint)
    canonical: dict[str, JSONValue] = {
        "endpoint": endpoint,
        "collection": collection,
        "embedding_fingerprint_hash": fingerprint_hash,
        "distance": config.qdrant.distance.value,
        "vector_name": config.qdrant.vector_name,
        "schema_version": config.qdrant.schema_version,
    }
    data_space_id = (
        sha256_hex(canonical_json(canonical))[:_DATA_SPACE_ID_LENGTH]
        if fingerprint.dim > 0
        else None
    )
    return DataSpaceIdentity(
        endpoint=endpoint,
        collection=collection,
        embedding_fingerprint=fingerprint,
        embedding_fingerprint_hash=fingerprint_hash,
        distance=config.qdrant.distance,
        vector_name=config.qdrant.vector_name,
        schema_version=config.qdrant.schema_version,
        data_space_id=data_space_id,
    )


def resolve_instance_id(
    *, config: AppConfig, collection: str, hostname: str | None = None
) -> str:
    """Return the canonical instance ID from ``instance.id`` or the seed hash."""
    return _instance_id_from_values(
        instance_id=config.instance.id,
        config_path=config.config_path,
        normalized_url=normalize_qdrant_url(config.qdrant.url),
        collection=collection,
        hostname=hostname,
    )


def _instance_id_from_values(
    *,
    instance_id: str,
    config_path: Path,
    normalized_url: str,
    collection: str,
    hostname: str | None = None,
) -> str:
    """Derive the instance ID without constructing ``AppConfig``.

    The config path and hostname participate only in the hash seed; they are
    never logged by this function.
    """
    if instance_id:
        return canonical_uuid(instance_id)
    host = hostname or socket.gethostname()
    seed = f"{config_path.resolve()}|{host}|{normalized_url}|{collection}"
    return instance_id_for(seed)
