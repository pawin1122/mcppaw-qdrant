"""Unit tests for the frozen domain models."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import pytest
from pydantic import ValidationError

from mcppaw_qdrant.domain.constants import (
    CHUNKER_VERSION,
    PAYLOAD_INDEX_VERSION,
    SCHEMA_VERSION,
    TEXT_NORMALIZATION_ID,
)
from mcppaw_qdrant.domain.dto import FindPage
from mcppaw_qdrant.domain.enums import (
    ChunkStrategy,
    DistanceMetric,
    DocumentStatus,
    RecordType,
)
from mcppaw_qdrant.domain.fingerprints import embedding_fingerprint_hash
from mcppaw_qdrant.domain.ids import content_hash as content_hash_hex
from mcppaw_qdrant.domain.models import (
    CHUNK_PAYLOAD_ALL,
    DOC_PAYLOAD_SUMMARY,
    MANIFEST_PAYLOAD_ALL,
    ChannelProbe,
    ChunkDraft,
    ChunkHit,
    ChunkParams,
    ChunkRecord,
    DataSpaceIdentity,
    DocumentError,
    DocumentPatch,
    DocumentRecord,
    EmbeddingFingerprint,
    ManifestRecord,
    NormalizedText,
    QdrantProbe,
    RetrievalParams,
)

FIXED_NOW = datetime(2026, 12, 1, 9, 30, 0, 123456, tzinfo=UTC)
DOCUMENT_ID = "04e44108-b914-51bd-9a12-f1ed5260aac5"

DOCUMENT_FIELDS = frozenset(
    {
        "record_type",
        "schema_version",
        "document_id",
        "knowledge_base",
        "filename",
        "filename_lower",
        "title",
        "title_lower",
        "source",
        "metadata",
        "tags",
        "content",
        "content_hash",
        "size_bytes",
        "normalized_bytes",
        "encoding",
        "status",
        "visible",
        "chunk_count",
        "embedding_model",
        "embedding_dim",
        "embedding_fingerprint",
        "embedding_fingerprint_hash",
        "chunker_version",
        "chunker_fingerprint",
        "vector_name",
        "created_at",
        "updated_at",
        "owner_instance_id",
        "writer_token",
        "lease_expires_at",
        "heartbeat_at",
        "deleting_at",
        "error",
    }
)


def _fingerprint(dim: int = 8) -> EmbeddingFingerprint:
    return EmbeddingFingerprint(
        provider="openai_embeddings",
        model="Qwen3-Embedding-0.6B-mxfp8",
        revision="",
        quantization="",
        dim=dim,
        normalize=False,
        query_prefix="",
        document_prefix="",
        max_length=0,
        text_normalization=TEXT_NORMALIZATION_ID,
    )


def _document_payload(content: str | None = "hello") -> dict[str, Any]:
    fingerprint = _fingerprint()
    return {
        "record_type": RecordType.DOCUMENT,
        "schema_version": SCHEMA_VERSION,
        "document_id": DOCUMENT_ID,
        "knowledge_base": "default",
        "filename": "note.md",
        "filename_lower": "note.md",
        "title": "Note",
        "title_lower": "note",
        "source": "upload",
        "metadata": {"lang": "zh"},
        "tags": ["a", "b"],
        "content": content,
        "content_hash": "0" * 64,
        "size_bytes": 5,
        "normalized_bytes": 5,
        "encoding": "utf-8",
        "status": DocumentStatus.READY,
        "visible": True,
        "chunk_count": 1,
        "embedding_model": fingerprint.model,
        "embedding_dim": fingerprint.dim,
        "embedding_fingerprint": fingerprint,
        "embedding_fingerprint_hash": embedding_fingerprint_hash(fingerprint),
        "chunker_version": CHUNKER_VERSION,
        "chunker_fingerprint": "1" * 64,
        "vector_name": "dense",
        "created_at": FIXED_NOW,
        "updated_at": FIXED_NOW,
        "owner_instance_id": "3a3fc6fe-ddab-5292-9d08-6bdbc7950989",
        "writer_token": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
        "lease_expires_at": None,
        "heartbeat_at": None,
        "deleting_at": None,
        "error": None,
    }


def _chunk_payload(vector: list[float] | None = None) -> dict[str, Any]:
    return {
        "record_type": RecordType.CHUNK,
        "schema_version": SCHEMA_VERSION,
        "document_id": DOCUMENT_ID,
        "chunk_id": "17369c8d-b867-5d50-8010-0f7e14fe515a",
        "chunk_index": 0,
        "content": "hello",
        "content_hash": "0" * 64,
        "heading_path": "",
        "start_offset": 0,
        "end_offset": 5,
        "char_count": 5,
        "synthetic_prefix": False,
        "filename": "note.md",
        "title": "Note",
        "source": "upload",
        "tags": ["a"],
        "visible": True,
        "embedding_fingerprint_hash": "1" * 64,
        "chunker_version": CHUNKER_VERSION,
        "chunker_fingerprint": "2" * 64,
        "vector_name": "dense",
        "writer_token": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
        "created_at": FIXED_NOW,
        "vector": vector,
    }


def _manifest_payload(dim: int = 8) -> dict[str, Any]:
    fingerprint = _fingerprint(dim)
    return {
        "record_type": RecordType.MANIFEST,
        "schema_version": SCHEMA_VERSION,
        "payload_index_version": PAYLOAD_INDEX_VERSION,
        "chunker_version": CHUNKER_VERSION,
        "chunker_fingerprint": "1" * 64,
        "vector_name": "dense",
        "dim": dim,
        "distance": DistanceMetric.COSINE,
        "embedding_fingerprint": fingerprint,
        "embedding_fingerprint_hash": embedding_fingerprint_hash(fingerprint),
        "knowledge_base_name_hash": "2" * 64,
        "created_at": FIXED_NOW,
        "updated_at": FIXED_NOW,
        "writer_instance_id": "3a3fc6fe-ddab-5292-9d08-6bdbc7950989",
        "app_version": "0.1.0",
    }


def _identity_payload(dim: int = 8, data_space_id: str | None = "ds-1") -> dict[str, Any]:
    fingerprint = _fingerprint(dim)
    return {
        "endpoint": "http://127.0.0.1:6333",
        "collection": "mcppaw_default",
        "embedding_fingerprint": fingerprint,
        "embedding_fingerprint_hash": embedding_fingerprint_hash(fingerprint),
        "distance": DistanceMetric.COSINE,
        "vector_name": "dense",
        "schema_version": SCHEMA_VERSION,
        "data_space_id": data_space_id,
    }


def test_document_record_shape() -> None:
    assert len(DocumentRecord.model_fields) == 34
    assert set(DocumentRecord.model_fields) == DOCUMENT_FIELDS

    record = DocumentRecord.model_validate(_document_payload())
    assert record.record_type is RecordType.DOCUMENT
    with pytest.raises(ValidationError):
        record.visible = False
    with pytest.raises(ValidationError):
        DocumentRecord.model_validate({**_document_payload(), "unexpected": 1})

    summary = DocumentRecord.model_validate(_document_payload(content=None))
    assert summary.content is None

    assert DOC_PAYLOAD_SUMMARY == tuple(
        name for name in DocumentRecord.model_fields if name != "content"
    )
    assert "content" not in DOC_PAYLOAD_SUMMARY
    assert "vector" not in CHUNK_PAYLOAD_ALL
    assert MANIFEST_PAYLOAD_ALL == tuple(ManifestRecord.model_fields)


def test_document_record_invariants() -> None:
    assert DocumentRecord.model_validate(_document_payload()).visible is True

    failed = _document_payload()
    failed["status"] = DocumentStatus.FAILED
    failed["visible"] = False
    assert DocumentRecord.model_validate(failed).visible is False
    with pytest.raises(ValidationError):
        DocumentRecord.model_validate({**failed, "visible": True})

    mismatch = _document_payload()
    mismatch["embedding_fingerprint_hash"] = "0" * 64
    with pytest.raises(ValidationError):
        DocumentRecord.model_validate(mismatch)

    with pytest.raises(ValidationError):
        DocumentRecord.model_validate({**_document_payload(), "embedding_dim": 4})
    with pytest.raises(ValidationError):
        DocumentRecord.model_validate({**_document_payload(), "schema_version": 2})
    with pytest.raises(ValidationError):
        DocumentRecord.model_validate({**_document_payload(), "chunker_version": 2})
    with pytest.raises(ValidationError):
        DocumentRecord.model_validate({**_document_payload(), "normalized_bytes": 4})
    with pytest.raises(ValidationError):
        DocumentRecord.model_validate({**_document_payload(), "document_id": "not-a-uuid"})
    with pytest.raises(ValidationError):
        DocumentRecord.model_validate({**_document_payload(), "writer_token": "token"})
    with pytest.raises(ValidationError):
        DocumentRecord.model_validate({**_document_payload(), "content_hash": "0" * 63})
    with pytest.raises(ValidationError):
        DocumentRecord.model_validate(
            {**_document_payload(), "chunker_fingerprint": "x" * 64}
        )
    with pytest.raises(ValidationError):
        DocumentRecord.model_validate({**_document_payload(), "tags": ["a", "a"]})
    with pytest.raises(ValidationError):
        DocumentRecord.model_validate({**_document_payload(), "lease_expires_at": FIXED_NOW})
    with pytest.raises(ValidationError):
        DocumentRecord.model_validate({**_document_payload(), "deleting_at": FIXED_NOW})

    zero_dim = _document_payload()
    zero_fingerprint = _fingerprint(0)
    zero_dim["embedding_fingerprint"] = zero_fingerprint
    zero_dim["embedding_dim"] = 0
    zero_dim["embedding_fingerprint_hash"] = embedding_fingerprint_hash(zero_fingerprint)
    with pytest.raises(ValidationError):
        DocumentRecord.model_validate(zero_dim)


def test_identity_dim_property() -> None:
    identity = DataSpaceIdentity.model_validate(_identity_payload())
    assert identity.dim == 8
    assert identity.embedding_fingerprint.dim == 8
    with pytest.raises(ValidationError):
        identity.__setattr__("dim", 9)
    assert not hasattr(identity, "fingerprint")

    pending = DataSpaceIdentity.model_validate(_identity_payload(dim=0, data_space_id=None))
    assert pending.dim == 0
    with pytest.raises(ValidationError):
        DataSpaceIdentity.model_validate(_identity_payload(dim=8, data_space_id=None))
    with pytest.raises(ValidationError):
        DataSpaceIdentity.model_validate(_identity_payload(dim=0, data_space_id="ds-1"))
    with pytest.raises(ValidationError):
        DataSpaceIdentity.model_validate(
            {**_identity_payload(), "embedding_fingerprint_hash": "0" * 64}
        )


def test_find_page_has_more_truncated() -> None:
    item = DocumentRecord.model_validate(_document_payload(content=None))

    first = FindPage(items=[item], has_more=True, truncated=False)
    second = FindPage(items=[item], has_more=False, truncated=True)
    third = FindPage(items=[], has_more=False, truncated=False)
    fourth = FindPage(items=[item], has_more=True, truncated=True)

    assert (first.has_more, first.truncated) == (True, False)
    assert (second.has_more, second.truncated) == (False, True)
    assert (third.has_more, third.truncated) == (False, False)
    assert (fourth.has_more, fourth.truncated) == (True, True)


def test_chunk_vector_excluded() -> None:
    assert len(ChunkRecord.model_fields) == 24
    record = ChunkRecord.model_validate(_chunk_payload(vector=[0.1, 0.2]))
    assert record.vector == [0.1, 0.2]
    assert "vector" not in record.model_dump(mode="json")
    assert "vector" not in record.model_dump()
    assert "vector" not in CHUNK_PAYLOAD_ALL
    assert set(CHUNK_PAYLOAD_ALL) == set(ChunkRecord.model_fields) - {"vector"}
    assert len(CHUNK_PAYLOAD_ALL) == 23

    reading = ChunkRecord.model_validate(_chunk_payload())
    assert reading.vector is None


def test_chunk_record_invariants() -> None:
    assert ChunkRecord.model_validate(_chunk_payload()).record_type is RecordType.CHUNK
    with pytest.raises(ValidationError):
        ChunkRecord.model_validate({**_chunk_payload(), "char_count": 4})
    with pytest.raises(ValidationError):
        ChunkRecord.model_validate({**_chunk_payload(), "content": ""})
    with pytest.raises(ValidationError):
        ChunkRecord.model_validate({**_chunk_payload(), "content_hash": "ABCDEF"})
    with pytest.raises(ValidationError):
        ChunkRecord.model_validate({**_chunk_payload(), "content_hash": "A" * 64})
    with pytest.raises(ValidationError):
        ChunkRecord.model_validate(
            {
                **_chunk_payload(),
                "chunk_id": "00000000-0000-4000-8000-000000000000",
            }
        )
    with pytest.raises(ValidationError):
        ChunkRecord.model_validate({**_chunk_payload(), "document_id": "not-a-uuid"})
    with pytest.raises(ValidationError):
        ChunkRecord.model_validate(
            {**_chunk_payload(), "start_offset": 5, "end_offset": 5, "char_count": 0}
        )
    with pytest.raises(ValidationError):
        ChunkRecord.model_validate(
            {**_chunk_payload(), "embedding_fingerprint_hash": "x" * 64}
        )


def test_manifest_invariants() -> None:
    assert len(ManifestRecord.model_fields) == 15
    assert MANIFEST_PAYLOAD_ALL == tuple(ManifestRecord.model_fields)
    record = ManifestRecord.model_validate(_manifest_payload())
    assert record.dim == 8
    assert record.vector_name == "dense"
    assert record.record_type is RecordType.MANIFEST

    with pytest.raises(ValidationError):
        ManifestRecord.model_validate(_manifest_payload(dim=0))
    with pytest.raises(ValidationError):
        ManifestRecord.model_validate({**_manifest_payload(), "vector_name": "sparse"})
    with pytest.raises(ValidationError):
        ManifestRecord.model_validate({**_manifest_payload(), "schema_version": 2})
    with pytest.raises(ValidationError):
        ManifestRecord.model_validate({**_manifest_payload(), "payload_index_version": 2})
    with pytest.raises(ValidationError):
        ManifestRecord.model_validate(
            {**_manifest_payload(), "embedding_fingerprint": _fingerprint(4)}
        )
    with pytest.raises(ValidationError):
        ManifestRecord.model_validate(
            {**_manifest_payload(), "embedding_fingerprint_hash": "0" * 64}
        )
    with pytest.raises(ValidationError):
        ManifestRecord.model_validate(
            {**_manifest_payload(), "chunker_fingerprint": "x" * 64}
        )
    with pytest.raises(ValidationError):
        ManifestRecord.model_validate(
            {**_manifest_payload(), "knowledge_base_name_hash": "x" * 64}
        )
    with pytest.raises(ValidationError):
        ManifestRecord.model_validate(
            {**_manifest_payload(), "writer_instance_id": "not-a-uuid"}
        )


def test_embedding_fingerprint_shape() -> None:
    fingerprint = _fingerprint()
    assert len(EmbeddingFingerprint.model_fields) == 10
    assert set(fingerprint.model_dump()) == set(EmbeddingFingerprint.model_fields)
    assert embedding_fingerprint_hash(fingerprint) == embedding_fingerprint_hash(
        EmbeddingFingerprint.model_validate(fingerprint.model_dump())
    )
    with pytest.raises(ValidationError):
        EmbeddingFingerprint.model_validate({**fingerprint.model_dump(), "dim": -1})
    with pytest.raises(ValidationError):
        EmbeddingFingerprint.model_validate({**fingerprint.model_dump(), "provider": ""})
    with pytest.raises(ValidationError):
        EmbeddingFingerprint.model_validate({**fingerprint.model_dump(), "model": ""})
    with pytest.raises(ValidationError):
        EmbeddingFingerprint.model_validate(
            {**fingerprint.model_dump(), "text_normalization": "other"}
        )
    with pytest.raises(ValidationError):
        EmbeddingFingerprint.model_validate({**fingerprint.model_dump(), "unknown": 1})


def test_embedding_fingerprint_max_length_rejects_negative() -> None:
    fingerprint = _fingerprint()
    with pytest.raises(ValidationError):
        EmbeddingFingerprint.model_validate(
            {**fingerprint.model_dump(), "max_length": -1}
        )


def test_normalized_text_bytes() -> None:
    value = NormalizedText(text="héllo", original_bytes=7, normalized_bytes=6, had_bom=False)
    assert value.normalized_bytes == len("héllo".encode())
    with pytest.raises(ValidationError):
        NormalizedText(text="héllo", original_bytes=-1, normalized_bytes=6, had_bom=False)
    with pytest.raises(ValidationError):
        NormalizedText(text="héllo", original_bytes=7, normalized_bytes=7, had_bom=False)


def test_chunk_draft_invariants() -> None:
    draft = ChunkDraft(
        chunk_index=0,
        content="hello",
        content_hash=content_hash_hex("hello"),
        heading_path="",
        start_offset=0,
        end_offset=5,
        char_count=5,
        synthetic_prefix=False,
    )
    assert draft.char_count == draft.end_offset - draft.start_offset

    with pytest.raises(ValidationError):
        ChunkDraft.model_validate({**draft.model_dump(), "chunk_index": 10_000})
    with pytest.raises(ValidationError):
        ChunkDraft.model_validate({**draft.model_dump(), "end_offset": 0, "start_offset": 0})
    with pytest.raises(ValidationError):
        ChunkDraft.model_validate({**draft.model_dump(), "char_count": 4})
    with pytest.raises(ValidationError):
        ChunkDraft.model_validate({**draft.model_dump(), "content": ""})
    with pytest.raises(ValidationError):
        ChunkDraft.model_validate({**draft.model_dump(), "content_hash": "0" * 63})
    with pytest.raises(ValidationError):
        ChunkDraft.model_validate({**draft.model_dump(), "content_hash": "0" * 64})
    with pytest.raises(ValidationError):
        ChunkDraft.model_validate(
            {**draft.model_dump(), "heading_path": " > ".join(["h"] * 7)}
        )


def test_chunk_params_invariants() -> None:
    params = ChunkParams(
        strategy=ChunkStrategy.AUTO,
        size=800,
        overlap=120,
        min_size=100,
        max_size=2000,
        separators=("\n\n", "\n"),
    )
    assert params.min_size == 100
    assert params.max_size == 2000

    with pytest.raises(ValidationError):
        ChunkParams(
            strategy=ChunkStrategy.AUTO,
            size=800,
            overlap=800,
            min_size=100,
            max_size=2000,
            separators=("\n",),
        )
    with pytest.raises(ValidationError):
        ChunkParams(
            strategy=ChunkStrategy.AUTO,
            size=800,
            overlap=120,
            min_size=100,
            max_size=799,
            separators=("\n",),
        )
    with pytest.raises(ValidationError):
        ChunkParams(
            strategy=ChunkStrategy.AUTO,
            size=800,
            overlap=120,
            min_size=801,
            max_size=2000,
            separators=("\n",),
        )
    with pytest.raises(ValidationError):
        ChunkParams(
            strategy=ChunkStrategy.AUTO,
            size=800,
            overlap=120,
            min_size=100,
            max_size=2000,
            separators=(),
        )
    with pytest.raises(ValidationError):
        ChunkParams(
            strategy=ChunkStrategy.AUTO,
            size=800,
            overlap=120,
            min_size=100,
            max_size=2000,
            separators=("\n", ""),
        )


def test_retrieval_params_shape() -> None:
    params = RetrievalParams(
        candidate_limit=50,
        top_k=10,
        score_threshold=None,
        max_query_chars=2_000,
        find_limit=20,
        list_limit=50,
        scan_limit=1_000,
        list_tie_buffer=100,
    )
    assert params.score_threshold is None
    with pytest.raises(ValidationError):
        RetrievalParams.model_validate({**params.model_dump(), "extra_field": 1})


def test_probes() -> None:
    qdrant = QdrantProbe(reachable=True, endpoint_id="ab12cd34", checked_at=FIXED_NOW)
    assert qdrant.error_code is None
    channel = ChannelProbe(
        configured=False, reachable=None, checked_at=None, error_code="CHANNEL_DISABLED"
    )
    assert channel.checked_at is None

    for endpoint_id in ("ab12cd3", "AB12CD34", "zzzzzzzz"):
        with pytest.raises(ValidationError):
            QdrantProbe(reachable=True, endpoint_id=endpoint_id, checked_at=FIXED_NOW)


def test_chunk_hit_finite_scores() -> None:
    base: dict[str, Any] = {
        "document_id": DOCUMENT_ID,
        "filename": "note.md",
        "title": "Note",
        "source": "upload",
        "tags": ["a"],
        "chunk_index": 0,
        "content": "hello",
        "score": 0.5,
        "vector_score": 0.5,
        "rerank_score": None,
        "heading_path": "",
        "start_offset": 0,
        "end_offset": 5,
        "content_hash": "0" * 64,
    }
    hit = ChunkHit.model_validate(base)
    assert hit.rerank_score is None
    assert ChunkHit.model_validate({**base, "rerank_score": 0.25}).rerank_score == 0.25

    for field in ("score", "vector_score", "rerank_score"):
        with pytest.raises(ValidationError):
            ChunkHit.model_validate({**base, field: float("nan")})
        with pytest.raises(ValidationError):
            ChunkHit.model_validate({**base, field: float("inf")})

    with pytest.raises(ValidationError):
        ChunkHit.model_validate({**base, "document_id": "not-a-uuid"})
    with pytest.raises(ValidationError):
        ChunkHit.model_validate({**base, "content_hash": "x" * 64})
    with pytest.raises(ValidationError):
        ChunkHit.model_validate({**base, "chunk_index": -1})


def test_document_patch_semantics() -> None:
    patch = DocumentPatch(status=DocumentStatus.READY)
    assert patch.model_dump(mode="json", exclude_unset=True) == {"status": "ready"}

    cleared = DocumentPatch(
        status=DocumentStatus.READY,
        error=None,
        lease_expires_at=None,
    )
    dumped = cleared.model_dump(mode="json", exclude_unset=True)
    assert dumped == {"status": "ready", "error": None, "lease_expires_at": None}

    with pytest.raises(ValidationError):
        DocumentPatch.model_validate({"unknown": 1})
    with pytest.raises(ValidationError):
        patch.__setattr__("visible", True)


def test_datetime_requires_aware_utc() -> None:
    naive = datetime(2026, 12, 1, 9, 30)
    shifted = datetime(2026, 12, 1, 9, 30, tzinfo=timezone(timedelta(hours=8)))

    for value in (naive, shifted):
        with pytest.raises(ValidationError):
            DocumentError(code="EMBEDDING_TIMEOUT", message="timeout", retryable=True, at=value)
        with pytest.raises(ValidationError):
            DocumentPatch(updated_at=value)

    accepted = DocumentPatch(updated_at=datetime(2026, 12, 1, 9, 30, tzinfo=UTC))
    assert accepted.updated_at == datetime(2026, 12, 1, 9, 30, tzinfo=UTC)


def test_datetime_json_serialization_six_microseconds() -> None:
    whole = DocumentError(
        code="X",
        message="m",
        retryable=False,
        at=datetime(2026, 12, 1, 9, 30, 0, tzinfo=UTC),
    )
    fractional = DocumentError(
        code="X",
        message="m",
        retryable=False,
        at=datetime(2026, 12, 1, 9, 30, 0, 123456, tzinfo=UTC),
    )

    assert whole.model_dump(mode="json")["at"] == "2026-12-01T09:30:00.000000Z"
    assert fractional.model_dump(mode="json")["at"] == "2026-12-01T09:30:00.123456Z"
    assert fractional.model_dump()["at"] == datetime(
        2026, 12, 1, 9, 30, 0, 123456, tzinfo=UTC
    )

    record = DocumentRecord.model_validate(_document_payload())
    payload = record.model_dump(mode="json")
    assert payload["record_type"] == "document"
    assert payload["status"] == "ready"
    assert payload["created_at"] == "2026-12-01T09:30:00.123456Z"
    assert payload["lease_expires_at"] is None
