"""Every frozen tool maps an escaped exception to INTERNAL_ERROR.

The handler boundary is replaced by a raising coroutine; the real ToolAdapter,
server registration, and envelope pipeline remain in place. Each tool must
return the same client-safe shape: ``INTERNAL_ERROR`` with only ``request_id``
in details and no exception text.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import TextContent

from mcppaw_qdrant.tools.registry import TOOL_SPECS
from tests.contract.test_tools_e2e import _build

_SECRET = "secret-stack-detail"


async def test_every_tool_maps_escaped_exception_to_internal_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server, handlers, _, _, _ = _build(tmp_path)

    async def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(_SECRET)

    monkeypatch.setattr(handlers, "invoke_tool", boom)
    async with create_connected_server_and_client_session(server) as session:
        await session.initialize()
        for spec in TOOL_SPECS:
            result = await session.call_tool(spec.name, {})
            assert result.isError is True, spec.name
            assert result.structuredContent is not None, spec.name
            error = cast(dict[str, Any], result.structuredContent["error"])
            assert error["code"] == "INTERNAL_ERROR", spec.name
            assert set(error["details"]) == {"request_id"}, spec.name
            text_items = [
                item for item in result.content if isinstance(item, TextContent)
            ]
            assert len(text_items) == 1, spec.name
            assert _SECRET not in text_items[0].text, spec.name
