"""Unit tests for the single Qdrant filter construction point."""

from __future__ import annotations

import ast
from pathlib import Path

from qdrant_client import models as qm

from mcppaw_qdrant.domain.enums import DocumentStatus, RecordType
from mcppaw_qdrant.storage.filters import (
    DOCUMENT_READY,
    chunk_filter,
    document_filter,
    with_writer_token,
)

STORAGE_ROOT = Path(__file__).resolve().parents[3] / "src" / "mcppaw_qdrant" / "storage"


def test_single_filter_construction_point() -> None:
    violations: list[str] = []
    for path in sorted(STORAGE_ROOT.glob("*.py")):
        if path.name == "filters.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name == "Filter":
                violations.append(f"Filter constructed outside filters.py: {path.name}")
    assert not violations, "\n".join(violations)


def test_substring_and_semantics() -> None:
    built = chunk_filter(
        filename_lower_substring="note",
        title_lower_substring="会议",
        document_id="04e44108-b914-51bd-9a12-f1ed5260aac5",
        visible=True,
    )
    assert built.should is None
    assert isinstance(built.must, list)
    assert len(built.must) == 5
    substrings = [
        condition.match
        for condition in built.must
        if isinstance(condition, qm.FieldCondition)
        and isinstance(condition.match, qm.MatchSubstring)
    ]
    assert {match.substring for match in substrings} == {"note", "会议"}

    combined = document_filter(
        record_type=RecordType.DOCUMENT,
        status=DocumentStatus.READY,
        visible=True,
    )
    assert isinstance(combined.must, list)
    assert len(combined.must) == 3
    assert DOCUMENT_READY.must is not None

    fenced = with_writer_token(combined, "7c9e6679-7425-40de-944b-e07fc1f90ae7")
    assert isinstance(fenced.must, list)
    assert len(fenced.must) == 4
    assert len(combined.must) == 3


def test_token_filter() -> None:
    token = "7c9e6679-7425-40de-944b-e07fc1f90ae7"
    built = chunk_filter(writer_token=token)
    assert isinstance(built.must, list)
    matches = [
        condition.match
        for condition in built.must
        if isinstance(condition, qm.FieldCondition)
        and condition.key == "writer_token"
    ]
    assert len(matches) == 1
    assert isinstance(matches[0], qm.MatchValue)
    assert matches[0].value == token
