"""The single Qdrant filter construction point."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import cast
from uuid import UUID

from qdrant_client import models as qm

from mcppaw_qdrant.domain.enums import DocumentStatus, RecordType


def _match(key: str, value: str | int | bool) -> qm.FieldCondition:
    return qm.FieldCondition(key=key, match=qm.MatchValue(value=value))


def _substring(key: str, value: str) -> qm.FieldCondition:
    return qm.FieldCondition(key=key, match=qm.MatchSubstring(substring=value))


def document_filter(
    *,
    record_type: RecordType,
    status: DocumentStatus | None = None,
    document_id: str | None = None,
    visible: bool | None = None,
    filename_lower_substring: str | None = None,
    title_lower_substring: str | None = None,
    filename_lower_exact: str | None = None,
) -> qm.Filter:
    must: list[qm.Condition] = [_match("record_type", record_type.value)]
    if status is not None:
        must.append(_match("status", status.value))
    if document_id is not None:
        must.append(_match("document_id", document_id))
    if visible is not None:
        must.append(_match("visible", visible))
    if filename_lower_substring is not None:
        must.append(_substring("filename_lower", filename_lower_substring))
    if title_lower_substring is not None:
        must.append(_substring("title_lower", title_lower_substring))
    if filename_lower_exact is not None:
        must.append(_match("filename_lower", filename_lower_exact))
    return qm.Filter(must=must)


def chunk_filter(
    *,
    document_id: str | None = None,
    visible: bool | None = None,
    filename_lower_substring: str | None = None,
    title_lower_substring: str | None = None,
    writer_token: str | None = None,
) -> qm.Filter:
    must: list[qm.Condition] = [_match("record_type", RecordType.CHUNK.value)]
    if document_id is not None:
        must.append(_match("document_id", document_id))
    if visible is not None:
        must.append(_match("visible", visible))
    if filename_lower_substring is not None:
        must.append(_substring("filename_lower", filename_lower_substring))
    if title_lower_substring is not None:
        must.append(_substring("title_lower", title_lower_substring))
    if writer_token is not None:
        must.append(_match("writer_token", writer_token))
    return qm.Filter(must=must)


def with_has_id(filter: qm.Filter, ids: Sequence[str]) -> qm.Filter:
    must: list[qm.Condition] = [
        condition
        for condition in (filter.must or [])
        if isinstance(condition, (qm.FieldCondition, qm.HasIdCondition))
    ]
    must.append(qm.HasIdCondition(has_id=cast("list[int | str | UUID]", list(ids))))
    return qm.Filter(must=must)


def chunk_ids_filter(ids: Sequence[str]) -> qm.Filter:
    return with_has_id(chunk_filter(), ids)


def with_writer_token(filter: qm.Filter, writer_token: str) -> qm.Filter:
    must: list[qm.Condition] = [
        condition for condition in (filter.must or []) if isinstance(condition, qm.FieldCondition)
    ]
    must.append(_match("writer_token", writer_token))
    return qm.Filter(must=must)


def with_expired_lease(filter: qm.Filter, *, now: datetime) -> qm.Filter:
    """Require an expired or missing ``lease_expires_at`` (retry)."""

    must: list[qm.Condition] = [
        condition
        for condition in (filter.must or [])
        if isinstance(condition, (qm.FieldCondition, qm.IsEmptyCondition, qm.Filter))
    ]
    must.append(
        qm.Filter(
            should=[
                qm.FieldCondition(
                    key="lease_expires_at",
                    range=qm.DatetimeRange(lt=now),
                ),
                qm.IsEmptyCondition(is_empty=qm.PayloadField(key="lease_expires_at")),
            ]
        )
    )
    return qm.Filter(must=must)


DOCUMENT_READY = document_filter(
    record_type=RecordType.DOCUMENT,
    status=DocumentStatus.READY,
    visible=True,
)
CHUNK_VISIBLE = chunk_filter(visible=True)


def document_by_status(status: DocumentStatus) -> qm.Filter:
    return document_filter(record_type=RecordType.DOCUMENT, status=status)


def document_by_id(document_id: str) -> qm.Filter:
    return document_filter(record_type=RecordType.DOCUMENT, document_id=document_id)


def chunk_by_doc(document_id: str) -> qm.Filter:
    return chunk_filter(document_id=document_id)


def chunk_by_doc_token(document_id: str, writer_token: str) -> qm.Filter:
    return chunk_filter(document_id=document_id, writer_token=writer_token)
