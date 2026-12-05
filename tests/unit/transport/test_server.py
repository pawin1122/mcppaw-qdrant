"""McpTransport HTTP shutdown semantics."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import pytest

from mcppaw_qdrant.config.loader import CliOverrides, load_config
from mcppaw_qdrant.runtime.ids import Uuid4Generator
from mcppaw_qdrant.transport.context import (
    CallCancellationRegistry,
    CallContextFactory,
)
from mcppaw_qdrant.transport.server import McpTransport, build_server
from tests.unit.tools.test_handlers_validation import (
    FakeLifecycle,
    FakeSearch,
    _handlers,
    _search_result,
    _upload_result,
)

_MINIMAL = Path(__file__).resolve().parents[2] / "fixtures" / "configs" / "minimal.toml"


class _FakeUvicornServer:
    mode = "ok"
    instances: list[_FakeUvicornServer] = []

    def __init__(self, config: Any) -> None:
        self.config = config
        self.started = False
        self.should_exit = False
        self.force_exit = False
        self.serve_calls = 0
        _FakeUvicornServer.instances.append(self)

    async def serve(self) -> None:
        self.serve_calls += 1
        if self.mode == "fail":
            self.started = False
            return
        self.started = True
        self.should_exit = True
        if self.mode == "hang":
            while not self.force_exit:
                await asyncio.sleep(0.005)


def _transport() -> McpTransport:
    config = load_config(
        cli=CliOverrides(config_path=_MINIMAL),
        env={},
        cwd=_MINIMAL.parent,
    )
    handlers, clock = _handlers(
        lifecycle=FakeLifecycle(upload_result=_upload_result()),
        search=FakeSearch(result=_search_result([])),
    )
    registry = CallCancellationRegistry()
    server = build_server(
        config=config,
        handlers=handlers,
        ctx_factory=CallContextFactory(
            config=config,
            ids=Uuid4Generator(),
            clock=clock,
        ),
        cancellation_registry=registry,
        logger=logging.getLogger("test.server"),
    )
    return McpTransport(
        server=server,
        config=config,
        cancellation_registry=registry,
        logger=logging.getLogger("test.server"),
    )


@pytest.mark.asyncio
async def test_run_http_startup_failure_returns_two(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeUvicornServer.mode = "fail"
    _FakeUvicornServer.instances.clear()
    monkeypatch.setattr(
        "mcppaw_qdrant.transport.server._SignalSafeUvicornServer",
        _FakeUvicornServer,
    )
    transport = _transport()
    assert await transport.run_http() == 2
    assert transport._shutdown_done is True


@pytest.mark.asyncio
async def test_run_http_normal_shutdown_and_idempotence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeUvicornServer.mode = "ok"
    _FakeUvicornServer.instances.clear()
    monkeypatch.setattr(
        "mcppaw_qdrant.transport.server._SignalSafeUvicornServer",
        _FakeUvicornServer,
    )
    transport = _transport()
    assert await transport.run_http() == 0
    assert transport._shutdown_done is True
    await transport.shutdown(timeout_ms=10)
    await transport.shutdown(timeout_ms=10)


@pytest.mark.asyncio
async def test_run_http_grace_timeout_returns_six(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeUvicornServer.mode = "hang"
    _FakeUvicornServer.instances.clear()
    monkeypatch.setattr(
        "mcppaw_qdrant.transport.server._SignalSafeUvicornServer",
        _FakeUvicornServer,
    )
    transport = _transport()
    transport._http_grace_ms = 10
    assert await transport.run_http() == 6
    assert transport._shutdown_timed_out is True
    assert transport._shutdown_done is True
    assert _FakeUvicornServer.instances[0].force_exit is True
