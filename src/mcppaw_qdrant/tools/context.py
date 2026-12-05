"""Frozen per-call context for tool handlers."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime
from typing import Literal


@dataclass(frozen=True, slots=True)
class ToolCallContext:
    request_id: str
    tool_name: str
    received_at: datetime
    deadline_ms: int
    budget_ms: int
    deadline_source: Literal["tool", "total"]
    cancel_event: asyncio.Event | None
