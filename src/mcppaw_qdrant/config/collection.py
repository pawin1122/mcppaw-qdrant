"""Collection naming and knowledge-base identity derivation.

Every function here is pure: no I/O, environment access, network, or logging.
Invalid overrides raise ``ValueError``; warnings for overrides are emitted by
``config/loader.py``, never here.
"""

from __future__ import annotations

import hashlib
import re

from mcppaw_qdrant.domain.text import nfc_trim

_OVERRIDE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,254}$")
_KEEP_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_-")
_DASH_RUN = re.compile(r"-{2,}")
_SLUG_MAX_LENGTH = 40
_SLUG_FALLBACK = "kb"
_COLLECTION_PREFIX = "mcppaw_"
_HASH_NAMESPACE = "mcppaw-qdrant/kb/v1\n"
_HASH_LENGTH = 12


def _slug_from_normalized(value: str) -> str:
    segments: list[str] = []
    current: list[str] = []
    for char in value:
        if char in _KEEP_CHARS:
            current.append(char)
        elif current:
            segments.append("".join(current))
            current = []
    if current:
        segments.append("".join(current))
    slug = _DASH_RUN.sub("-", "-".join(segments))
    slug = slug.strip("-")[:_SLUG_MAX_LENGTH].rstrip("-")
    return slug or _SLUG_FALLBACK


def collection_slug(name: str) -> str:
    """Return the ASCII slug derived from the NFC-trimmed *name*."""
    return _slug_from_normalized(nfc_trim(name))


def knowledge_base_name_hash(name: str) -> str:
    """Return the full lowercase SHA-256 hex digest of the NFC-trimmed name."""
    return hashlib.sha256(nfc_trim(name).encode("utf-8")).hexdigest()


def resolve_collection(*, knowledge_base_name: str, override: str) -> str:
    """Return *override* when non-empty, else the derived collection name.

    An invalid override raises ``ValueError``. The loader is responsible for
    emitting the override warning; this function never logs.
    """
    if override:
        if _OVERRIDE_PATTERN.fullmatch(override) is None:
            raise ValueError(f"invalid collection override: {override!r}")
        return override
    normalized = nfc_trim(knowledge_base_name)
    slug = _slug_from_normalized(normalized)
    digest = hashlib.sha256(f"{_HASH_NAMESPACE}{normalized}".encode()).hexdigest()
    return f"{_COLLECTION_PREFIX}{slug}_{digest[:_HASH_LENGTH]}"
