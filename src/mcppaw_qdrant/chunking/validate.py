"""Input validation and normalization for chunking."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

from mcppaw_qdrant.domain.constants import UPLOAD_HARD_LIMIT_BYTES
from mcppaw_qdrant.domain.ids import canonical_uuid
from mcppaw_qdrant.domain.models import NormalizedText
from mcppaw_qdrant.domain.text import nfc_trim
from mcppaw_qdrant.runtime.errors import (
    EmptyContentError,
    FileTooLargeError,
    InvalidArgumentError,
    UnsupportedEncodingError,
    UnsupportedFileTypeError,
)

_ALLOWED_EXTENSIONS = (".md", ".markdown", ".txt")
_MARKDOWN_EXTENSIONS = frozenset({".md", ".markdown"})
_FILENAME_MAX_CHARS = 255
_FILENAME_MAX_BYTES = 255
_PATH_SEPARATORS = re.compile(r"[/\\]")
_MAX_BYTES = UPLOAD_HARD_LIMIT_BYTES


class ValidatedDocument(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    filename: str
    extension: str
    kind: Literal["markdown", "text"]
    normalized: NormalizedText
    size_bytes: int


def _clean_filename(filename: object) -> str:
    if not isinstance(filename, str):
        raise InvalidArgumentError(reason="invalid_filename", field="filename")
    basename = _PATH_SEPARATORS.split(filename)[-1]
    cleaned = nfc_trim(basename)
    if not cleaned:
        raise InvalidArgumentError(reason="empty", field="filename")
    if len(cleaned) > _FILENAME_MAX_CHARS:
        raise InvalidArgumentError(reason="too_long", field="filename")
    if len(cleaned.encode("utf-8")) > _FILENAME_MAX_BYTES:
        raise InvalidArgumentError(reason="too_long", field="filename")
    return cleaned


def _extension(filename: str) -> tuple[str, Literal["markdown", "text"]]:
    dot = filename.rfind(".")
    extension = filename[dot:].lower() if dot >= 0 else ""
    if extension not in _ALLOWED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            extension=extension,
            allowed=_ALLOWED_EXTENSIONS,
        )
    kind: Literal["markdown", "text"] = (
        "markdown" if extension in _MARKDOWN_EXTENSIONS else "text"
    )
    return extension, kind


def _normalize_text(raw_text: str, *, raw_size: int, had_bom: bool) -> NormalizedText:
    text = raw_text
    if text.startswith("\ufeff"):
        text = text[1:]
        had_bom = True
    text = text.replace("\r\n", "\n")
    if text.strip() == "":
        raise EmptyContentError()
    return NormalizedText(
        text=text,
        original_bytes=raw_size,
        normalized_bytes=len(text.encode("utf-8")),
        had_bom=had_bom,
    )


def _check_size(raw_size: int, max_bytes: int) -> None:
    if raw_size > _MAX_BYTES:
        raise FileTooLargeError(
            actual_bytes=raw_size,
            max_bytes=_MAX_BYTES,
            limit_kind="hard",
        )
    if raw_size > max_bytes:
        raise FileTooLargeError(
            actual_bytes=raw_size,
            max_bytes=max_bytes,
            limit_kind="configured",
        )


def validate_and_normalize(
    *, filename: str, content: bytes, max_bytes: int
) -> ValidatedDocument:
    """Validate an uploaded filename/bytes pair and normalize its text."""

    if not isinstance(content, bytes):
        raise InvalidArgumentError(reason="invalid_content", field="content")
    if not isinstance(max_bytes, int) or max_bytes < 0:
        raise InvalidArgumentError(reason="invalid_max_bytes", field="max_bytes")

    cleaned = _clean_filename(filename)
    extension, kind = _extension(cleaned)
    raw_size = len(content)
    try:
        decoded = content.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise UnsupportedEncodingError(byte_offset=exc.start) from exc

    had_bom = decoded.startswith("\ufeff")
    normalized = _normalize_text(decoded, raw_size=raw_size, had_bom=had_bom)
    _check_size(raw_size, max_bytes)
    return ValidatedDocument(
        filename=cleaned,
        extension=extension,
        kind=kind,
        normalized=normalized,
        size_bytes=raw_size,
    )


def validate_text(*, text: str, max_bytes: int) -> ValidatedDocument:
    """Validate add_text input; the virtual filename is filled in later."""

    if not isinstance(text, str):
        raise InvalidArgumentError(reason="invalid_text", field="text")
    if not isinstance(max_bytes, int) or max_bytes < 0:
        raise InvalidArgumentError(reason="invalid_max_bytes", field="max_bytes")
    try:
        encoded = text.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        byte_offset = len(text[: exc.start].encode("utf-8"))
        raise UnsupportedEncodingError(byte_offset=byte_offset) from exc

    raw_size = len(encoded)
    had_bom = text.startswith("\ufeff")
    normalized = _normalize_text(text, raw_size=raw_size, had_bom=had_bom)
    _check_size(raw_size, max_bytes)
    return ValidatedDocument(
        filename="",
        extension=".md",
        kind="markdown",
        normalized=normalized,
        size_bytes=raw_size,
    )


def virtual_filename(document_id: str) -> str:
    """Return ``text-<canonical-uuid>.md``; invalid UUIDs raise ValueError."""

    return f"text-{canonical_uuid(document_id)}.md"
