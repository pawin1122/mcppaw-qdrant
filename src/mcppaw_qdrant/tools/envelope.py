"""Envelope construction; the only envelope builder."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import cast

from pydantic import BaseModel

from mcppaw_qdrant.domain.fingerprints import JSONValue
from mcppaw_qdrant.tools.schemas import ErrorBody


@dataclass(frozen=True, slots=True)
class ToolOutcome:
    envelope: dict[str, JSONValue]
    is_error: bool


def compact_json(value: JSONValue) -> str:
    """Serialize an envelope with the frozen compact JSON settings."""

    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=False,
    )


def _success_envelope(data: BaseModel) -> dict[str, JSONValue]:
    return {
        "ok": True,
        "data": cast(JSONValue, data.model_dump(mode="json")),
    }


def _failure_envelope(error: ErrorBody) -> dict[str, JSONValue]:
    return {
        "ok": False,
        "error": cast(JSONValue, error.model_dump(mode="json")),
    }


def success(data: BaseModel) -> ToolOutcome:
    """Build a successful outcome carrying *data*."""

    return ToolOutcome(envelope=_success_envelope(data), is_error=False)


def failure(error: ErrorBody) -> ToolOutcome:
    """Build an error outcome carrying *error*."""

    return ToolOutcome(envelope=_failure_envelope(error), is_error=True)
