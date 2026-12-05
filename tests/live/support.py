"""Shared helpers for live MCP stdio E2E tests and the semi-automatic harness.

Real endpoints and keys are only read from the process environment; config text
that carries non-secret real channel URLs is streamed through a FIFO so it is
never persisted as a regular file. Collections created here use the unique
``mcppaw_e2e_`` prefix and are removed by the caller.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
import threading
import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest
from mcp import StdioServerParameters, stdio_client
from mcp.client.session import ClientSession
from mcp.types import CallToolResult, TextContent
from qdrant_client import AsyncQdrantClient

from mcppaw_qdrant.domain.fingerprints import JSONValue
from mcppaw_qdrant.tools.envelope import compact_json

ROOT = Path(__file__).resolve().parents[2]
COLLECTION_PREFIX = "mcppaw_e2e_"
TEST_COLLECTION_PREFIX = "mcppaw_test_"
LIVE_SKIP_REASON = "live E2E disabled: set MCPPAW_TEST_LIVE=1 and the MCPPAW_TEST_* live env"
REQUIRED_ENV: tuple[str, ...] = (
    "MCPPAW_TEST_QDRANT_URL",
    "MCPPAW_TEST_EMBEDDING_BASE_URL",
    "MCPPAW_TEST_EMBEDDING_API_KEY",
    "MCPPAW_TEST_EMBEDDING_MODEL",
    "MCPPAW_TEST_EMBEDDING_DIM",
    "MCPPAW_TEST_RERANK_BASE_URL",
    "MCPPAW_TEST_RERANK_API_KEY",
    "MCPPAW_TEST_RERANK_MODEL",
)
_INITIALIZE_TIMEOUT_SECONDS = 90.0


@dataclass(frozen=True)
class LiveSettings:
    """Resolved live endpoints; never print or persist this object."""

    qdrant_url: str
    qdrant_api_key: str | None
    embedding_base_url: str
    embedding_api_key: str
    embedding_model: str
    embedding_dim: int
    rerank_base_url: str
    rerank_api_key: str
    rerank_model: str


def missing_live_env(env: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """Return missing variable names (never values) for the live E2E gate."""

    source = os.environ if env is None else env
    missing = [name for name in REQUIRED_ENV if not source.get(name)]
    if source.get("MCPPAW_TEST_LIVE") != "1":
        missing.insert(0, "MCPPAW_TEST_LIVE=1")
    return tuple(missing)


def live_settings_from_env() -> LiveSettings | None:
    """Return resolved settings, or ``None`` when the live gate is incomplete."""

    if missing_live_env():
        return None
    return LiveSettings(
        qdrant_url=os.environ["MCPPAW_TEST_QDRANT_URL"],
        qdrant_api_key=os.environ.get("MCPPAW_TEST_QDRANT_API_KEY") or None,
        embedding_base_url=os.environ["MCPPAW_TEST_EMBEDDING_BASE_URL"],
        embedding_api_key=os.environ["MCPPAW_TEST_EMBEDDING_API_KEY"],
        embedding_model=os.environ["MCPPAW_TEST_EMBEDDING_MODEL"],
        embedding_dim=_dim_from_env(),
        rerank_base_url=os.environ["MCPPAW_TEST_RERANK_BASE_URL"],
        rerank_api_key=os.environ["MCPPAW_TEST_RERANK_API_KEY"],
        rerank_model=os.environ["MCPPAW_TEST_RERANK_MODEL"],
    )


def _dim_from_env() -> int:
    raw = os.environ["MCPPAW_TEST_EMBEDDING_DIM"]
    try:
        dim = int(raw, 10)
    except ValueError:
        raise pytest.UsageError("MCPPAW_TEST_EMBEDDING_DIM must be an integer") from None
    if dim <= 0:
        raise pytest.UsageError("MCPPAW_TEST_EMBEDDING_DIM must be positive")
    return dim


def live_settings() -> LiveSettings:
    """Return live settings or skip the calling test (reason lists names only)."""

    resolved = live_settings_from_env()
    if resolved is None:
        pytest.skip(LIVE_SKIP_REASON + ": " + ", ".join(missing_live_env()))
    return resolved


def collection_name() -> str:
    return f"{COLLECTION_PREFIX}{uuid.uuid4().hex[:12]}"


def knowledge_base_name(collection: str) -> str:
    return f"mcppaw_e2e_kb_{collection.removeprefix(COLLECTION_PREFIX)}"


def new_instance_id() -> str:
    return str(uuid.uuid4())


def channel_root(url: str) -> str:
    """Accept both a server root and an OpenAI-style ``/v1`` endpoint form."""

    for suffix in ("/v1/embeddings", "/v1/rerank", "/v1"):
        if url.endswith(suffix):
            return url[: -len(suffix)]
    return url


def build_stdio_config(
    settings: LiveSettings,
    *,
    collection: str,
    knowledge_base: str,
    instance_id: str,
    rerank_enabled: bool = True,
) -> str:
    """Render a temporary stdio config with ``${ENV:...}`` secrets only."""

    lines: list[str] = [
        "[instance]",
        f'id = "{instance_id}"',
        "",
        "[knowledge_base]",
        f'name = "{knowledge_base}"',
        "",
        "[qdrant]",
        'url = "http://127.0.0.1:1"',
        f'collection = "{collection}"',
        "auto_create = true",
        "timeout_ms = 15000",
        "",
        "[transport]",
        'mode = "stdio"',
        "",
        "[log]",
        'level = "WARNING"',
        'destination = "stderr"',
        "",
        "[[channels]]",
        'name = "embedding-primary"',
        f'base_url = "{channel_root(settings.embedding_base_url)}"',
        'api_key = "${ENV:E2E_EMBEDDING_API_KEY}"',
        'protocol = "openai_embeddings"',
        'capabilities = ["embedding"]',
        f'embedding_model = "{settings.embedding_model}"',
        f"embedding_dim = {settings.embedding_dim}",
        "batch_size = 0",
        "timeout_ms = 60000",
        "",
        "[embedding]",
        'channel = "embedding-primary"',
        f'model = "{settings.embedding_model}"',
        f"dim = {settings.embedding_dim}",
        "batch_size = 8",
        "query_timeout_ms = 30000",
        "batch_timeout_ms = 60000",
        "probe_on_startup = false",
        "",
        "[request]",
        "timeout_ms = 120000",
        "upload_timeout_ms = 180000",
        "total_timeout_ms = 300000",
        "",
        "[timeouts]",
        "startup_check_ms = 15000",
        "doctor_check_ms = 15000",
        "recovery_ms = 10000",
        "",
        "[concurrency]",
        "acquire_timeout_ms = 30000",
    ]
    if rerank_enabled:
        lines.extend(
            [
                "",
                "[[channels]]",
                'name = "rerank-primary"',
                f'base_url = "{channel_root(settings.rerank_base_url)}"',
                'api_key = "${ENV:E2E_RERANK_API_KEY}"',
                'protocol = "cohere_jina_rerank"',
                'capabilities = ["rerank"]',
                f'rerank_model = "{settings.rerank_model}"',
                "top_n = 0",
                "timeout_ms = 30000",
                "",
                "[rerank]",
                "enabled = true",
                'channel = "rerank-primary"',
                f'model = "{settings.rerank_model}"',
                "timeout_ms = 30000",
                "candidate_limit = 20",
                'failure_policy = "degrade"',
                "probe_on_startup = false",
            ]
        )
    else:
        lines.extend(["", "[rerank]", "enabled = false"])
    return "\n".join(lines) + "\n"


def _serve_command(config_path: Path) -> tuple[str, list[str]]:
    uv = shutil.which("uv")
    serve_args = ["serve", "--config", str(config_path), "--transport", "stdio"]
    if uv is not None:
        return uv, ["run", "--frozen", "--no-sync", "mcppaw-qdrant", *serve_args]
    return sys.executable, ["-m", "mcppaw_qdrant", *serve_args]


def _start_fifo_writer(path: Path, text: str) -> threading.Thread:
    def _write() -> None:
        try:
            with path.open("w", encoding="utf-8") as handle:
                handle.write(text)
        except OSError:
            return

    thread = threading.Thread(target=_write, name="mcppaw-e2e-config", daemon=True)
    thread.start()
    return thread


def _child_environment(settings: LiveSettings) -> dict[str, str]:
    env = dict(os.environ)
    env.pop("MCPPAW_CONFIG", None)
    env["MCPPAW_QDRANT__URL"] = settings.qdrant_url
    if settings.qdrant_api_key:
        env["MCPPAW_QDRANT__API_KEY"] = settings.qdrant_api_key
    env["E2E_EMBEDDING_API_KEY"] = settings.embedding_api_key
    env["E2E_RERANK_API_KEY"] = settings.rerank_api_key
    return env


@asynccontextmanager
async def live_session(
    settings: LiveSettings,
    *,
    collection: str,
    knowledge_base: str,
    instance_id: str | None = None,
    rerank_enabled: bool = True,
) -> AsyncIterator[ClientSession]:
    """Launch a real ``serve`` subprocess and yield an initialized MCP session."""

    config_text = build_stdio_config(
        settings,
        collection=collection,
        knowledge_base=knowledge_base,
        instance_id=instance_id or new_instance_id(),
        rerank_enabled=rerank_enabled,
    )
    with tempfile.TemporaryDirectory(prefix="mcppaw-e2e-") as tmp:
        config_path = Path(tmp) / "config.toml"
        os.mkfifo(config_path, 0o600)
        writer = _start_fifo_writer(config_path, config_text)
        command, args = _serve_command(config_path)
        params = StdioServerParameters(
            command=command,
            args=args,
            env=_child_environment(settings),
            cwd=str(ROOT),
        )
        with open(os.devnull, "w", encoding="utf-8") as errlog:
            async with stdio_client(params, errlog=errlog) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    async with asyncio.timeout(_INITIALIZE_TIMEOUT_SECONDS):
                        await session.initialize()
                    yield session
        writer.join(timeout=5)


@asynccontextmanager
async def qdrant_admin(settings: LiveSettings) -> AsyncIterator[AsyncQdrantClient]:
    client = AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        timeout=30,
        prefer_grpc=False,
        check_compatibility=False,
    )
    try:
        yield client
    finally:
        await client.close()


async def list_collections_with_prefix(
    settings: LiveSettings,
    prefix: str,
) -> list[str]:
    async with qdrant_admin(settings) as client:
        listing = await client.get_collections()
    return sorted(item.name for item in listing.collections if item.name.startswith(prefix))


async def list_e2e_collections(settings: LiveSettings) -> list[str]:
    return await list_collections_with_prefix(settings, COLLECTION_PREFIX)


async def live_residue(settings: LiveSettings) -> tuple[list[str], list[str]]:
    """Return ``(mcppaw_e2e_*, mcppaw_test_*)`` collections in one listing."""

    async with qdrant_admin(settings) as client:
        listing = await client.get_collections()
    names = [item.name for item in listing.collections]
    return (
        sorted(name for name in names if name.startswith(COLLECTION_PREFIX)),
        sorted(name for name in names if name.startswith(TEST_COLLECTION_PREFIX)),
    )


async def delete_collection(settings: LiveSettings, name: str) -> None:
    async with qdrant_admin(settings) as client:
        listing = await client.get_collections()
        if name not in {item.name for item in listing.collections}:
            return
        for attempt in range(3):
            try:
                await client.delete_collection(name)
                break
            except Exception:
                if attempt == 2:
                    raise
                await asyncio.sleep(0.2)


async def collection_exists(settings: LiveSettings, name: str) -> bool:
    async with qdrant_admin(settings) as client:
        listing = await client.get_collections()
    return any(item.name == name for item in listing.collections)


def payload(result: CallToolResult) -> dict[str, Any]:
    """Assert the success contract; return ``envelope["data"]``."""

    if result.isError:
        raise AssertionError("expected success but the tool reported isError=true")
    structured = result.structuredContent
    if structured is None:
        raise AssertionError("success result is missing structuredContent")
    if structured.get("ok") is not True:
        raise AssertionError("success envelope is not ok=true")
    _assert_text_matches(result, structured)
    data = structured.get("data")
    if not isinstance(data, dict):
        raise AssertionError("success envelope data is not an object")
    return cast(dict[str, Any], data)


def error_payload(result: CallToolResult) -> dict[str, Any]:
    """Assert the failure envelope contract; return ``envelope["error"]``."""

    if not result.isError:
        raise AssertionError("expected isError=true for a failure envelope")
    structured = result.structuredContent
    if structured is None:
        raise AssertionError("failure result is missing structuredContent")
    if structured.get("ok") is not False:
        raise AssertionError("failure envelope is not ok=false")
    _assert_text_matches(result, structured)
    error = structured.get("error")
    if not isinstance(error, dict):
        raise AssertionError("failure envelope error is not an object")
    return cast(dict[str, Any], error)


def _assert_text_matches(result: CallToolResult, structured: dict[str, Any]) -> None:
    text_items = [item for item in result.content if isinstance(item, TextContent)]
    if len(text_items) != 1:
        raise AssertionError("expected exactly one TextContent item")
    text = text_items[0].text
    if json.loads(text) != structured:
        raise AssertionError("content text and structuredContent differ")
    if text != compact_json(cast(JSONValue, structured)):
        raise AssertionError("content text is not the compact JSON of structuredContent")


def protocol_error_text(result: CallToolResult) -> str:
    """Assert an SDK-level protocol error (no envelope) and return its text."""

    if not result.isError:
        raise AssertionError("expected isError=true for a protocol error")
    if result.structuredContent is not None:
        raise AssertionError("protocol error must not carry an envelope")
    text_items = [item for item in result.content if isinstance(item, TextContent)]
    if len(text_items) != 1:
        raise AssertionError("expected exactly one TextContent item")
    return text_items[0].text
