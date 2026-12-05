"""Real HTTP subprocess lifecycle checks (10.10)."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_MINIMAL = Path(__file__).resolve().parents[1] / "fixtures" / "configs" / "minimal.toml"


def _config(tmp_path: Path, *, port: int | None = None) -> Path:
    text = _MINIMAL.read_text(encoding="utf-8").replace(
        'url = "http://127.0.0.1:6333"',
        'url = "http://127.0.0.1:1"\nauto_create = false',
    )
    text += (
        '\n[transport]\nmode = "http"\n'
        "\n[log]\n"
        'destination = "stderr"\n'
        f'file = "{tmp_path / "app.log"}"\n'
    )
    if port is not None:
        text += f"\n[http]\nhost = \"127.0.0.1\"\nport = {port}\n"
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def _wait_ready(port: int, process: subprocess.Popen[bytes]) -> bool:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return True
        except OSError:
            time.sleep(0.05)
    return False


def _start(config: Path, port: int) -> subprocess.Popen[bytes]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_ROOT / "src")
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "mcppaw_qdrant",
            "serve",
            "--transport",
            "http",
            "--http-port",
            str(port),
            "--config",
            str(config),
        ],
        cwd=str(_ROOT),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


@pytest.mark.parametrize("stop_signal", [signal.SIGTERM, signal.SIGINT])
def test_http_serve_signal_exits_zero_and_shuts_down(
    tmp_path: Path,
    stop_signal: signal.Signals,
) -> None:
    port = _free_port()
    process = _start(_config(tmp_path, port=port), port)
    try:
        assert _wait_ready(port, process), "HTTP server did not become ready"
        process.send_signal(stop_signal)
        stdout, stderr = process.communicate(timeout=20)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
    assert process.returncode == 0
    assert stdout == b""
    assert b"stage=transport" in stderr
    assert b"stage=shutdown" in stderr


def test_http_port_occupied_exits_two_before_startup(tmp_path: Path) -> None:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = int(listener.getsockname()[1])
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "mcppaw_qdrant",
                "serve",
                "--transport",
                "http",
                "--http-port",
                str(port),
                "--config",
                str(_config(tmp_path, port=port)),
            ],
            cwd=str(_ROOT),
            env={**os.environ, "PYTHONPATH": str(_ROOT / "src")},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            timeout=20,
        )
    finally:
        listener.close()
    assert result.returncode == 2
    assert result.stdout == b""
    assert b"PORT_UNAVAILABLE" in result.stderr
    assert "启动完成".encode() not in result.stderr
