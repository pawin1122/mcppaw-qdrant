"""Protocol/Fake/Repository signature conformance."""

from __future__ import annotations

import inspect
from typing import Any

from mcppaw_qdrant.storage.ports import VectorRepository
from mcppaw_qdrant.storage.repository import QdrantVectorRepository
from tests.fakes.fake_repository import FakeRepository

_METHODS = (
    "probe",
    "ensure_collection",
    "read_manifest",
    "write_manifest",
    "collection_dim",
    "upsert_document",
    "get_document",
    "get_documents",
    "update_document",
    "find_documents",
    "list_documents",
    "upsert_chunks",
    "set_chunks_visibility",
    "delete_chunks",
    "delete_chunk_points",
    "delete_document",
    "search_chunks",
    "scroll_chunks",
    "count",
    "count_chunks",
    "list_documents_by_status",
    "latest_ready_timestamps",
    "repair_chunk_commit",
    "find_ready_by_filename_exact",
    "close",
)


def _parameters(func: Any) -> list[tuple[str, inspect._ParameterKind, object]]:
    return [
        (parameter.name, parameter.kind, parameter.default)
        for parameter in inspect.signature(func).parameters.values()
    ]


def _assert_matches(implementation: type[Any]) -> None:
    for name in _METHODS:
        protocol_method = getattr(VectorRepository, name)
        method = getattr(implementation, name)
        assert inspect.iscoroutinefunction(method), f"{name} must be async"
        assert _parameters(protocol_method) == _parameters(method), name


def test_fake_repository_conforms() -> None:
    _assert_matches(FakeRepository)
    assert not issubclass(FakeRepository, QdrantVectorRepository)


def test_repository_signatures_match_dl_4_2() -> None:
    _assert_matches(QdrantVectorRepository)
