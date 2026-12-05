"""Validation/normalization tests for upload input."""

from __future__ import annotations

import pytest

from mcppaw_qdrant.chunking.validate import validate_and_normalize, virtual_filename
from mcppaw_qdrant.runtime.errors import (
    EmptyContentError,
    UnsupportedFileTypeError,
)

MAX_BYTES = 1_048_576


def test_extension_case_insensitive() -> None:
    for filename, kind in (
        ("note.MD", "markdown"),
        ("note.Markdown", "markdown"),
        ("note.TXT", "text"),
    ):
        document = validate_and_normalize(
            filename=filename,
            content=b"hello",
            max_bytes=MAX_BYTES,
        )
        assert document.kind == kind
        assert document.extension == f".{filename.rsplit('.', 1)[1].lower()}"


def test_bom_only_first() -> None:
    document = validate_and_normalize(
        filename="bom.md",
        content="﻿﻿hello".encode(),
        max_bytes=MAX_BYTES,
    )
    assert document.normalized.had_bom is True
    assert document.normalized.text == "﻿hello"


def test_crlf_to_lf_keep_lone_cr() -> None:
    document = validate_and_normalize(
        filename="lines.md",
        content=b"a\r\nb\rc",
        max_bytes=MAX_BYTES,
    )
    assert document.normalized.text == "a\nb\rc"


def test_blank_only_rejected() -> None:
    with pytest.raises(EmptyContentError):
        validate_and_normalize(
            filename="blank.md",
            content=" \n\t　".encode(),
            max_bytes=MAX_BYTES,
        )


def test_size_uses_raw_bytes() -> None:
    raw = "﻿a\r\nb".encode()
    document = validate_and_normalize(
        filename="size.md",
        content=raw,
        max_bytes=MAX_BYTES,
    )
    assert document.size_bytes == len(raw)
    assert document.normalized.original_bytes == len(raw)
    assert document.normalized.normalized_bytes == len(b"a\nb")


def test_filename_path_prefix_stripped() -> None:
    document = validate_and_normalize(
        filename="../dir\\nested/note.md",
        content=b"hello",
        max_bytes=MAX_BYTES,
    )
    assert document.filename == "note.md"
    assert document.extension == ".md"


def test_virtual_filename_stable() -> None:
    document_id = "04e44108-b914-51bd-9a12-f1ed5260aac5"
    assert virtual_filename(document_id) == f"text-{document_id}.md"
    with pytest.raises(ValueError):
        virtual_filename("not-a-uuid")


def test_unsupported_extension() -> None:
    with pytest.raises(UnsupportedFileTypeError):
        validate_and_normalize(
            filename="note.pdf",
            content=b"hello",
            max_bytes=MAX_BYTES,
        )


def test_file_size_limits_and_invalid_inputs() -> None:
    from mcppaw_qdrant.domain.constants import UPLOAD_HARD_LIMIT_BYTES
    from mcppaw_qdrant.runtime.errors import (
        FileTooLargeError,
        InvalidArgumentError,
        UnsupportedEncodingError,
    )

    with pytest.raises(FileTooLargeError) as hard:
        validate_and_normalize(
            filename="hard.md",
            content=b"a" * (UPLOAD_HARD_LIMIT_BYTES + 1),
            max_bytes=UPLOAD_HARD_LIMIT_BYTES + 1,
        )
    assert hard.value.details["limit_kind"] == "hard"

    with pytest.raises(FileTooLargeError) as configured:
        validate_and_normalize(
            filename="configured.md",
            content=b"a" * 11,
            max_bytes=10,
        )
    assert configured.value.details["limit_kind"] == "configured"

    with pytest.raises(InvalidArgumentError):
        validate_and_normalize(
            filename="x" * 256 + ".md",
            content=b"hello",
            max_bytes=MAX_BYTES,
        )
    with pytest.raises(InvalidArgumentError):
        validate_and_normalize(
            filename="汉" * 100 + ".md",
            content=b"hello",
            max_bytes=MAX_BYTES,
        )
    with pytest.raises(UnsupportedEncodingError):
        validate_and_normalize(
            filename="bad.md",
            content=b"\xff",
            max_bytes=MAX_BYTES,
        )
    with pytest.raises(InvalidArgumentError):
        validate_and_normalize(
            filename="bad.md",
            content=b"hello",
            max_bytes=-1,
        )
