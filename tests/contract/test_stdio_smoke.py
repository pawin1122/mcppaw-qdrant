"""Stdio purity/exit-code smoke tests (10.10)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_MINIMAL = Path(__file__).resolve().parents[1] / "fixtures" / "configs" / "minimal.toml"

_PREFIX = """
import asyncio
import logging
import sys
from pathlib import Path
from mcppaw_qdrant.config.loader import CliOverrides, load_config
from mcppaw_qdrant.transport.context import CallCancellationRegistry
from mcppaw_qdrant.transport.server import McpTransport

logging.getLogger("thirdparty").debug("third-party debug")

class FakeServer:
    async def run_stdio_async(self):
"""

_VIOLATION = _PREFIX + """
        sys.stdout.write("not an MCP frame")

config = load_config(cli=CliOverrides(config_path=Path({path!r})), env={{}}, cwd=Path({cwd!r}))
transport = McpTransport(
    server=FakeServer(),
    config=config,
    cancellation_registry=CallCancellationRegistry(available=False),
    logger=logging.getLogger("stdio"),
)
raise SystemExit(asyncio.run(transport.run_stdio()))
"""

_CLEAN = _PREFIX + """
        return None

config = load_config(cli=CliOverrides(config_path=Path({path!r})), env={{}}, cwd=Path({cwd!r}))
transport = McpTransport(
    server=FakeServer(),
    config=config,
    cancellation_registry=CallCancellationRegistry(available=False),
    logger=logging.getLogger("stdio"),
)
raise SystemExit(asyncio.run(transport.run_stdio()))
"""


def _run(script: str) -> subprocess.CompletedProcess[bytes]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_ROOT / "src")
    return subprocess.run(
        [sys.executable, "-c", script.format(path=str(_MINIMAL), cwd=str(_MINIMAL.parent))],
        cwd=str(_ROOT),
        env=env,
        capture_output=True,
        check=False,
        timeout=30,
    )


def test_clean_stdio_exits_zero_with_empty_stdout() -> None:
    result = _run(_CLEAN)
    assert result.returncode == 0
    assert result.stdout == b""


def test_stdout_violation_exits_five_without_leaking() -> None:
    result = _run(_VIOLATION)
    assert result.returncode == 5
    assert result.stdout == b""
    assert b"stdout" in result.stderr.lower()


def test_serve_stdio_starts_and_exits_zero(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    text = _MINIMAL.read_text(encoding="utf-8").replace(
        'url = "http://127.0.0.1:6333"',
        'url = "http://127.0.0.1:1"\nauto_create = false',
    )
    text += (
        "\n[log]\n"
        'destination = "stderr"\n'
        f'file = "{tmp_path / "app.log"}"\n'
    )
    config.write_text(text, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_ROOT / "src")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mcppaw_qdrant",
            "serve",
            "--transport",
            "stdio",
            "--config",
            str(config),
        ],
        cwd=str(_ROOT),
        env=env,
        input=b"",
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0
    assert result.stdout == b""


def test_serve_stdio_rejects_stdout_logging(tmp_path: Path) -> None:
    fixture = (
        Path(__file__).resolve().parents[1]
        / "fixtures"
        / "configs"
        / "invalid_stdio_stdout.toml"
    )
    config = tmp_path / "config.toml"
    config.write_text(fixture.read_text(encoding="utf-8"), encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_ROOT / "src")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mcppaw_qdrant",
            "serve",
            "--transport",
            "stdio",
            "--config",
            str(config),
        ],
        cwd=str(_ROOT),
        env=env,
        input=b"",
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 2
    assert result.stdout == b""
