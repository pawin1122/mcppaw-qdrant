"""Deterministic identifiers and hashes for the domain kernel.

Every function here is pure: no I/O, no clock, no randomness, no logging. Equal
inputs produce byte-identical outputs in any process on any device. Invalid
arguments always raise ``ValueError``; boundaries translate it to public errors.
"""

from __future__ import annotations

import hashlib
import uuid

from mcppaw_qdrant.domain.constants import (
    MAX_CHUNKS_PER_DOCUMENT,
    PROJECT_CHUNK_NS,
    PROJECT_DOC_NS,
    PROJECT_INSTANCE_NS,
)

_LOWER_HEX_DIGITS = frozenset("0123456789abcdef")
_CONTENT_HASH_HEX_LENGTH = 64


def canonical_uuid(value: str | uuid.UUID) -> str:
    """Return the canonical lowercase hyphenated form of *value*."""

    if isinstance(value, uuid.UUID):
        return str(value).lower()
    if not isinstance(value, str):
        raise ValueError(
            f"canonical_uuid expects str or uuid.UUID, got {type(value).__name__}"
        )
    try:
        return str(uuid.UUID(value)).lower()
    except ValueError as exc:
        raise ValueError(f"invalid UUID: {value!r}") from exc


def content_hash(text: str) -> str:
    """Return the SHA-256 hex digest of the UTF-8 bytes of *text*.

    The text is hashed exactly as given: no NFC normalization, no line-ending
    conversion, and no bytes input.
    """

    if not isinstance(text, str):
        raise ValueError(f"content_hash expects str, got {type(text).__name__}")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def document_id_for(content_hash_hex: str) -> str:
    """Derive the stable document ID from a 64-character lowercase hex hash."""

    if not isinstance(content_hash_hex, str):
        raise ValueError(
            f"document_id_for expects str, got {type(content_hash_hex).__name__}"
        )
    if len(content_hash_hex) != _CONTENT_HASH_HEX_LENGTH or any(
        char not in _LOWER_HEX_DIGITS for char in content_hash_hex
    ):
        raise ValueError(
            "document_id_for expects a 64-character lowercase hex SHA-256 digest"
        )
    return uuid5_str(PROJECT_DOC_NS, content_hash_hex)


def chunk_point_id(document_id: str, chunk_index: int) -> str:
    """Derive the point ID for *chunk_index* of *document_id*."""

    if not isinstance(chunk_index, int):
        raise ValueError(
            f"chunk_point_id expects int chunk_index, got {type(chunk_index).__name__}"
        )
    if not 0 <= chunk_index < MAX_CHUNKS_PER_DOCUMENT:
        raise ValueError(
            f"chunk_index out of range [0, {MAX_CHUNKS_PER_DOCUMENT}): {chunk_index}"
        )
    canonical_document_id = canonical_uuid(document_id)
    name = f"{canonical_document_id}:{chunk_index:010d}"
    return uuid5_str(PROJECT_CHUNK_NS, name)


def instance_id_for(seed: str) -> str:
    """Derive the stable instance ID from a non-empty *seed*."""

    if not isinstance(seed, str):
        raise ValueError(f"instance_id_for expects str, got {type(seed).__name__}")
    if not seed:
        raise ValueError("instance_id_for expects a non-empty seed")
    return uuid5_str(PROJECT_INSTANCE_NS, seed)


def uuid5_str(namespace: uuid.UUID, name: str) -> str:
    """Return ``str(uuid.uuid5(namespace, name))`` with strict argument checks."""

    if not isinstance(namespace, uuid.UUID):
        raise ValueError(
            f"uuid5_str expects uuid.UUID namespace, got {type(namespace).__name__}"
        )
    if not isinstance(name, str):
        raise ValueError(f"uuid5_str expects str name, got {type(name).__name__}")
    return str(uuid.uuid5(namespace, name))
