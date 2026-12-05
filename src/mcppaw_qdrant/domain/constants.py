"""Frozen constants for the domain kernel.

All constants are schema semantics: they must never be read from configuration or
the environment, and changing a UUID namespace is a schema-incompatible change.
"""

from __future__ import annotations

import typing
import uuid

SCHEMA_VERSION: typing.Final[int] = 1
PAYLOAD_INDEX_VERSION: typing.Final[int] = 1
CHUNKER_VERSION: typing.Final[int] = 1
CHUNKER_ALGORITHM: typing.Final[str] = "mcppaw-chunker"
TEXT_NORMALIZATION_ID: typing.Final[str] = "utf8-nobom-crlf2lf"
PROJECT_NS_ROOT: typing.Final[uuid.UUID] = uuid.UUID("32c669df-2da1-522a-a225-195d626ab6bb")
PROJECT_DOC_NS: typing.Final[uuid.UUID] = uuid.UUID("189f27b5-8888-57d0-9cee-156d3c51c12f")
PROJECT_CHUNK_NS: typing.Final[uuid.UUID] = uuid.UUID("fff25798-878c-58db-abdc-fbe60630de59")
PROJECT_INSTANCE_NS: typing.Final[uuid.UUID] = uuid.UUID("3a3fc6fe-ddab-5292-9d08-6bdbc7950989")
MANIFEST_POINT_ID: typing.Final[str] = "00000000-0000-4000-8000-000000000001"
MAX_CHUNKS_PER_DOCUMENT: typing.Final[int] = 10_000
LIST_TIE_HARD_LIMIT: typing.Final[int] = 100_000
CURSOR_MAX_CHARS: typing.Final[int] = 4_096
UPLOAD_DEFAULT_LIMIT_BYTES: typing.Final[int] = 1_048_576
UPLOAD_HARD_LIMIT_BYTES: typing.Final[int] = 8_388_608
MCP_HTTP_MAX_BODY_BYTES: typing.Final[int] = 25_165_824
QDRANT_MAX_REQUEST_BYTES: typing.Final[int] = 29_360_128
