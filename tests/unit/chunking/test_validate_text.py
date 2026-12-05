"""Add_text validation tests."""

from __future__ import annotations

import pytest

from mcppaw_qdrant.chunking.validate import validate_text
from mcppaw_qdrant.runtime.errors import (
    EmptyContentError,
    UnsupportedEncodingError,
)

MAX_BYTES = 1_048_576


def test_surrogate_rejected() -> None:
    with pytest.raises(UnsupportedEncodingError):
        validate_text(text="\ud800", max_bytes=MAX_BYTES)


def test_validate_text_normalizes_and_uses_markdown() -> None:
    document = validate_text(
        text="﻿标题\r\n\r\n正文。",
        max_bytes=MAX_BYTES,
    )
    assert document.kind == "markdown"
    assert document.filename == ""
    assert document.extension == ".md"
    assert document.normalized.text == "标题\n\n正文。"
    assert document.normalized.had_bom is True


def test_validate_text_rejects_blank() -> None:
    with pytest.raises(EmptyContentError):
        validate_text(text="  \n　", max_bytes=MAX_BYTES)
