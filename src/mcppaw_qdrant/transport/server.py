"""FastMCP registration, HTTP app, and process transport."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import signal
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import replace
from typing import Any, cast

import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.tools import Tool
from mcp.server.fastmcp.utilities.func_metadata import ArgModelBase
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import BaseModel, ConfigDict
from starlette.types import ASGIApp

from mcppaw_qdrant import __version__
from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.domain.fingerprints import JSONValue
from mcppaw_qdrant.runtime.errors import MCP_PROTOCOL_ERROR
from mcppaw_qdrant.runtime.logging import get_logger
from mcppaw_qdrant.tools.context import ToolCallContext
from mcppaw_qdrant.tools.descriptions import SERVER_INSTRUCTIONS
from mcppaw_qdrant.tools.envelope import ToolOutcome, compact_json
from mcppaw_qdrant.tools.handlers import ToolHandlers
from mcppaw_qdrant.tools.registry import TOOL_SPECS, ToolSpec
from mcppaw_qdrant.tools.schemas import tool_input_schema, tool_output_schema
from mcppaw_qdrant.transport.context import (
    CallCancellationRegistry,
    CallContextFactory,
)
from mcppaw_qdrant.transport.security import (
    BodySizeLimitMiddleware,
    OriginHostGuard,
    SessionConcurrencyMiddleware,
)
from mcppaw_qdrant.transport.stdio_guard import (
    StdoutGuard,
    install_stdout_guard,
)


class _PassthroughArgs(ArgModelBase):
    """Accept raw tool arguments; validation stays in ``invoke_tool``."""

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    def model_dump_one_level(self) -> dict[str, Any]:
        return dict(self.__pydantic_extra__ or {})


class _EnvelopeModel(BaseModel):
    """Permissive model used only for SDK structuredContent validation."""

    model_config = ConfigDict(extra="allow")


def _annotations(spec: ToolSpec) -> ToolAnnotations:
    return ToolAnnotations(
        readOnlyHint=spec.annotations.read_only_hint,
        destructiveHint=spec.annotations.destructive_hint,
        idempotentHint=spec.annotations.idempotent_hint,
        openWorldHint=spec.annotations.open_world_hint,
    )


def _signature_for(model: type[BaseModel]) -> inspect.Signature:
    parameters: list[inspect.Parameter] = []
    for name, field in model.model_fields.items():
        if field.is_required():
            default: Any = inspect.Parameter.empty
        else:
            default = field.get_default(call_default_factory=True)
        parameters.append(
            inspect.Parameter(
                name,
                inspect.Parameter.KEYWORD_ONLY,
                default=default,
                annotation=Any,
            )
        )
    return inspect.Signature(parameters=parameters)


def _require_object_root(kind: str, name: str, schema: dict[str, Any]) -> None:
    """Reject a schema that clients would refuse before it is published."""

    if schema.get("type") != "object":
        raise RuntimeError(
            f"{kind}Schema for tool {name} must declare root type 'object'"
        )


def _apply_explicit_schema(tool: Tool, spec: ToolSpec) -> None:
    input_schema = tool_input_schema(spec.input_model)
    output_schema = tool_output_schema(spec)
    _require_object_root("input", spec.name, input_schema)
    _require_object_root("output", spec.name, output_schema)
    tool.parameters = input_schema
    tool.fn_metadata.arg_model = _PassthroughArgs
    tool.fn_metadata.output_schema = output_schema
    tool.fn_metadata.output_model = _EnvelopeModel
    tool.__dict__.pop("output_schema", None)


def _register_one(
    server: FastMCP,
    spec: ToolSpec,
    entry: Callable[..., Awaitable[CallToolResult]],
) -> None:
    """Register one tool with explicit schemas, with a Tool-manager fallback."""

    try:
        server.add_tool(
            entry,
            name=spec.name,
            description=spec.description,
            annotations=_annotations(spec),
            structured_output=False,
        )
        manager = cast(Any, server)._tool_manager
        tool = manager._tools[spec.name]
        _apply_explicit_schema(tool, spec)
        return
    except Exception:
        try:
            fallback = Tool.from_function(
                entry,
                name=spec.name,
                description=spec.description,
                annotations=_annotations(spec),
                structured_output=False,
            )
            _apply_explicit_schema(fallback, spec)
            manager = cast(Any, server)._tool_manager
            manager._tools[spec.name] = fallback
            return
        except Exception as second:
            raise RuntimeError(
                f"cannot publish explicit schemas for tool {spec.name}"
            ) from second


class ToolAdapter:
    """Convert one MCP call into a ToolHandlers invocation and envelope."""

    def __init__(
        self,
        *,
        spec: ToolSpec,
        handlers: ToolHandlers,
        ctx_factory: CallContextFactory,
        cancellation_registry: CallCancellationRegistry,
        logger: logging.Logger | None = None,
    ) -> None:
        self._spec = spec
        self._handlers = handlers
        self._ctx_factory = ctx_factory
        self._cancellation_registry = cancellation_registry
        self._logger = logger or get_logger("transport.server")

    async def __call__(self, **arguments: JSONValue) -> CallToolResult:
        ctx: ToolCallContext = self._ctx_factory.create(self._spec.name)
        if self._cancellation_registry.available:
            event = self._cancellation_registry.new(ctx.request_id)
            ctx = replace(ctx, cancel_event=event)
        try:
            try:
                outcome: ToolOutcome = await self._handlers.invoke_tool(
                    self._spec.name,
                    arguments,
                    ctx,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                self._logger.warning(
                    "MCP protocol error",
                    extra={
                        "mcp_error": MCP_PROTOCOL_ERROR,
                        "stage": "transport",
                    },
                )
                outcome = self._handlers.internal_error_outcome(ctx.request_id)
        finally:
            if ctx.cancel_event is not None:
                self._cancellation_registry.discard(ctx.request_id)
        return CallToolResult(
            content=[
                TextContent(
                    type="text",
                    text=compact_json(outcome.envelope),
                )
            ],
            structuredContent=outcome.envelope,
            isError=outcome.is_error,
        )


def _make_entrypoint(
    spec: ToolSpec,
    adapter: ToolAdapter,
) -> Callable[..., Awaitable[CallToolResult]]:
    async def _entry(**arguments: JSONValue) -> CallToolResult:
        return await adapter(**arguments)

    _entry.__name__ = spec.name
    _entry.__doc__ = spec.description
    _entry.__signature__ = _signature_for(spec.input_model)  # type: ignore[attr-defined]
    return _entry


def register_tools(
    *,
    server: FastMCP,
    handlers: ToolHandlers,
    ctx_factory: CallContextFactory,
    cancellation_registry: CallCancellationRegistry,
    logger: logging.Logger | None = None,
) -> None:
    for spec in TOOL_SPECS:
        adapter = ToolAdapter(
            spec=spec,
            handlers=handlers,
            ctx_factory=ctx_factory,
            cancellation_registry=cancellation_registry,
            logger=logger,
        )
        _register_one(server, spec, _make_entrypoint(spec, adapter))


def _apply_sdk_settings(server: FastMCP, config: AppConfig) -> None:
    server._mcp_server.version = __version__
    server.settings.log_level = cast(Any, config.log.level)


def _install_protocol_error_logging(
    server: FastMCP,
    logger: logging.Logger,
) -> None:
    manager = cast(Any, server)._tool_manager
    original = manager.call_tool

    async def wrapped(
        name: str,
        arguments: dict[str, Any],
        *,
        context: Any = None,
        convert_result: bool = False,
    ) -> Any:
        try:
            return await original(
                name,
                arguments,
                context=context,
                convert_result=convert_result,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "MCP protocol error",
                extra={
                    "mcp_error": MCP_PROTOCOL_ERROR,
                    "stage": "transport",
                },
            )
            raise

    manager.call_tool = wrapped


def build_server(
    *,
    config: AppConfig,
    handlers: ToolHandlers,
    ctx_factory: CallContextFactory,
    cancellation_registry: CallCancellationRegistry,
    logger: logging.Logger,
) -> FastMCP:
    server = FastMCP(
        name="mcppaw-qdrant",
        instructions=SERVER_INSTRUCTIONS,
        host=config.http.host,
        port=config.http.port,
        streamable_http_path=config.http.path,
        max_request_body_size=config.http.max_body_bytes,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=False
        ),
    )
    _apply_sdk_settings(server, config)
    register_tools(
        server=server,
        handlers=handlers,
        ctx_factory=ctx_factory,
        cancellation_registry=cancellation_registry,
        logger=logger,
    )
    _install_protocol_error_logging(server, logger)
    return server


def build_http_app(
    *,
    config: AppConfig,
    server: FastMCP,
    logger: logging.Logger,
    cancellation_registry: CallCancellationRegistry | None = None,
) -> ASGIApp:
    app: ASGIApp = cast(ASGIApp, server.streamable_http_app())
    app = SessionConcurrencyMiddleware(
        app,
        max_sessions=config.concurrency.max_sessions,
        path=config.http.path,
        cancellation_registry=cancellation_registry,
    )
    app = BodySizeLimitMiddleware(
        app,
        max_body_bytes=config.http.max_body_bytes,
    )
    app = OriginHostGuard(app, http=config.http)
    return app


class _SignalSafeUvicornServer(uvicorn.Server):
    """Uvicorn server without its post-shutdown signal re-raise.

    The process transport installs its own SIGTERM/SIGINT handlers so the
    application shutdown path always runs exactly once.
    """

    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield


class McpTransport:
    """Run FastMCP over stdio or loopback HTTP and own process shutdown."""

    def __init__(
        self,
        *,
        server: FastMCP,
        config: AppConfig,
        cancellation_registry: CallCancellationRegistry,
        logger: logging.Logger,
    ) -> None:
        self._server = server
        self._config = config
        self._cancellation_registry = cancellation_registry
        self._logger = logger
        self._stop_event = asyncio.Event()
        self._shutdown_timed_out = False
        self._shutdown_done = False
        self._http_server: uvicorn.Server | None = None
        self._http_grace_ms = config.http.shutdown_grace_ms
        self._guard: StdoutGuard | None = None
        self._active_stdio_task: asyncio.Task[Any] | None = None

    def _install_signals(self) -> None:
        try:
            signal.signal(signal.SIGTERM, self._on_stop)
            signal.signal(signal.SIGINT, self._on_stop)
            if hasattr(signal, "SIGHUP"):
                signal.signal(signal.SIGHUP, self._on_hup)
            if hasattr(signal, "SIGPIPE"):
                signal.signal(signal.SIGPIPE, signal.SIG_IGN)
        except (ValueError, OSError) as exc:
            self._logger.warning(
                "signal handlers unavailable",
                extra={"stage": "transport", "reason": str(exc)},
            )

    def _on_stop(self, signum: int, frame: object) -> None:
        if self._stop_event.is_set():
            self._logger.warning(
                "重复停止信号，加速关闭",
                extra={"stage": "transport"},
            )
            return
        self._logger.info("停止信号", extra={"stage": "transport"})
        self._stop_event.set()

    def _on_hup(self, signum: int, frame: object) -> None:
        self._logger.warning("SIGHUP 不热加载", extra={"stage": "transport"})

    async def run_stdio(self) -> int:
        guard = install_stdout_guard(logger=self._logger)
        self._guard = guard
        self._install_signals()
        run_task = asyncio.create_task(self._server.run_stdio_async())
        self._active_stdio_task = run_task
        violation = asyncio.create_task(guard.violation_event.wait())
        stop = asyncio.create_task(self._stop_event.wait())
        try:
            await asyncio.wait(
                {run_task, violation, stop},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if guard.violated:
                await self.shutdown(timeout_ms=5_000)
                return 5
            if stop.done():
                await self.shutdown(timeout_ms=5_000)
                return 6 if self._shutdown_timed_out else 0
            if run_task.done():
                return 0 if run_task.exception() is None else 1
            return 1
        finally:
            for task in (run_task, violation, stop):
                if not task.done():
                    task.cancel()
            await asyncio.gather(
                run_task,
                violation,
                stop,
                return_exceptions=True,
            )
            guard.restore()
            self._guard = None
            self._active_stdio_task = None

    async def run_http(self) -> int:
        app = build_http_app(
            config=self._config,
            server=self._server,
            logger=self._logger,
            cancellation_registry=self._cancellation_registry,
        )
        config = uvicorn.Config(
            app,
            host=self._config.http.host,
            port=self._config.http.port,
            log_config=None,
            access_log=False,
            lifespan="on",
        )
        http_server = _SignalSafeUvicornServer(config)
        self._http_server = http_server
        self._install_signals()
        serve_task = asyncio.create_task(http_server.serve())
        stop_task = asyncio.create_task(self._stop_event.wait())
        try:
            await self._monitor_http_serve(serve_task, http_server, stop_task)
        finally:
            if not stop_task.done():
                stop_task.cancel()
            await asyncio.gather(stop_task, return_exceptions=True)
            self._http_server = None
            await self.shutdown(timeout_ms=self._http_grace_ms)
        started = http_server.started
        if not started:
            return 2
        return 6 if self._shutdown_timed_out else 0

    async def _monitor_http_serve(
        self,
        serve_task: asyncio.Task[Any],
        http_server: uvicorn.Server,
        stop_task: asyncio.Task[bool],
    ) -> None:
        while not serve_task.done():
            await asyncio.wait(
                {serve_task, stop_task},
                timeout=0.01,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if stop_task.done() and not http_server.should_exit:
                http_server.should_exit = True
            if serve_task.done():
                break
            if not http_server.should_exit:
                continue
            done, _ = await asyncio.wait(
                {serve_task},
                timeout=self._http_grace_ms / 1000,
            )
            if not done:
                self._shutdown_timed_out = True
                http_server.force_exit = True
                await asyncio.wait(
                    {serve_task},
                    timeout=self._http_grace_ms / 1000,
                )
                if not serve_task.done():
                    serve_task.cancel()
                    await asyncio.gather(serve_task, return_exceptions=True)
            break
        if serve_task.done() and not serve_task.cancelled():
            exception = serve_task.exception()
            if exception is not None:
                raise exception

    async def shutdown(self, *, timeout_ms: int) -> None:
        if self._shutdown_done:
            return
        self._shutdown_done = True
        self._stop_event.set()
        if self._http_server is not None:
            self._http_server.should_exit = True
        task = self._active_stdio_task
        if task is not None and not task.done():
            task.cancel()
            try:
                async with asyncio.timeout(timeout_ms / 1000):
                    await asyncio.gather(task, return_exceptions=True)
            except TimeoutError:
                self._shutdown_timed_out = True
        else:
            try:
                async with asyncio.timeout(timeout_ms / 1000):
                    await asyncio.sleep(0)
            except TimeoutError:  # pragma: no cover
                self._shutdown_timed_out = True


__all__ = [
    "McpTransport",
    "ToolAdapter",
    "build_http_app",
    "build_server",
    "register_tools",
]
