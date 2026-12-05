"""Integration tests for the offline doctor skeleton."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from unittest import mock

import pytest

from mcppaw_qdrant import __version__
from mcppaw_qdrant.__main__ import _build_parser, main

ROOT = Path(__file__).resolve().parents[3]
MINIMAL = ROOT / "tests" / "fixtures" / "configs" / "minimal.toml"


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith("MCPPAW_"):
            monkeypatch.delenv(name)


def test_offline_no_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log_path = tmp_path / "logs" / "mcppaw-qdrant.log"
    monkeypatch.setattr(
        "mcppaw_qdrant.runtime.selfcheck.default_log_path",
        lambda: log_path,
    )
    with mock.patch("socket.socket.connect", side_effect=AssertionError("network")):
        code = main(
            [
                "doctor",
                "--offline",
                "--config",
                str(MINIMAL),
                "--json",
            ]
        )
    assert code == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["mode"] == "offline"
    assert report["status"] == "unknown"
    assert report["health"] is None
    assert report["version"] == __version__
    ids = [item["id"] for item in report["checks"]]
    assert ids == [
        "config",
        "log_dir",
        "dependencies",
        "mcp_schema",
        "permissions",
        "version",
    ]
    mcp_schema = next(item for item in report["checks"] if item["id"] == "mcp_schema")
    assert mcp_schema["status"] == "pass"
    assert mcp_schema["message"] == "工具 schema 根类型正常（9/9）"
    assert log_path.parent.is_dir()

    human = main(["doctor", "--offline", "--config", str(MINIMAL)])
    assert human == 0
    assert "结论：READY" in capsys.readouterr().out


class _FakeHealth:
    status = "ready"
    writes_enabled = True

    def model_dump(self, mode: str = "json") -> dict[str, object]:
        return {"status": self.status, "writes_enabled": self.writes_enabled}


class _FakeReport:
    status = "pass"
    checks: tuple[object, ...] = ()
    version = __version__
    schema_version = 1


class _FakeRepair:
    status = "failed"
    pending = 1
    scanned = 1

    def model_dump(self, mode: str = "json") -> dict[str, object]:
        return {"status": self.status, "pending": self.pending}


class _FakeOutcome:
    def __init__(self, exit_code: int) -> None:
        self.report = _FakeReport()
        self.health = _FakeHealth()
        self.repair: _FakeRepair | None = None
        self.exit_code = exit_code


def _copy_config(tmp_path: Path) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(MINIMAL.read_text(encoding="utf-8"), encoding="utf-8")
    return path


def test_online_exit_codes_with_fakes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def fake_run_doctor(**kwargs: object) -> object:
        return _FakeOutcome(0)

    monkeypatch.setattr("mcppaw_qdrant.app.run_doctor", fake_run_doctor)
    code = main(
        [
            "doctor",
            "--online",
            "--config",
            str(_copy_config(tmp_path)),
            "--json",
        ]
    )
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "online"
    assert report["status"] == "ready"
    assert report["health"]["writes_enabled"] is True


def test_doctor_repair_failure_exit3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def fake_run_doctor(**kwargs: object) -> object:
        outcome = _FakeOutcome(3)
        outcome.repair = _FakeRepair()
        return outcome

    monkeypatch.setattr("mcppaw_qdrant.app.run_doctor", fake_run_doctor)
    code = main(
        [
            "doctor",
            "--online",
            "--repair",
            "--config",
            str(_copy_config(tmp_path)),
        ]
    )
    assert code == 3
    assert "结论：FAILED（退出码 3）" in capsys.readouterr().out


def test_doctor_parser_defaults() -> None:
    args = _build_parser().parse_args(["doctor", "--offline"])
    assert args.max_docs == 10_000
    assert args.max_chunks == 100_000


def test_custom_world_readable_log_dir_warns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    custom = tmp_path / "custom-logs"
    custom.mkdir()
    os.chmod(custom, 0o755)
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        MINIMAL.read_text(encoding="utf-8")
        + f'\n[log]\nfile = "{custom / "app.log"}"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "mcppaw_qdrant.runtime.selfcheck.default_log_path",
        lambda: tmp_path / "unused" / "app.log",
    )
    code = main(
        ["doctor", "--offline", "--config", str(config_path), "--json"]
    )
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    log_dir = next(item for item in report["checks"] if item["id"] == "log_dir")
    assert log_dir["status"] == "warn"
    assert log_dir["code"] == "CONFIG_PERMISSION_WARN"
    assert stat.S_IMODE(custom.stat().st_mode) == 0o755


def test_offline_mcp_schema_failure_exit2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "mcppaw_qdrant.runtime.selfcheck.default_log_path",
        lambda: tmp_path / "logs" / "mcppaw-qdrant.log",
    )
    violations = ["search: outputSchema 根 type 不是 object"]
    monkeypatch.setattr(
        "mcppaw_qdrant.app.tool_schema_violations",
        lambda: list(violations),
    )
    code = main(
        ["doctor", "--offline", "--config", str(MINIMAL), "--json"]
    )
    assert code == 2
    report = json.loads(capsys.readouterr().out)
    item = next(
        check for check in report["checks"] if check["id"] == "mcp_schema"
    )
    assert item["status"] == "fail"
    assert item["code"] == "SCHEMA_MISMATCH"
    assert item["details"]["violations"] == violations
    # Existing offline JSON semantics: top-level status stays "unknown".
    assert report["status"] == "unknown"


def test_offline_rejects_repair_flags(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "mcppaw_qdrant.runtime.selfcheck.default_log_path",
        lambda: Path("/tmp/mcppaw-doctor-test.log"),
    )
    code = main(
        [
            "doctor",
            "--offline",
            "--repair",
            "--config",
            str(MINIMAL),
        ]
    )
    assert code == 2
    assert "仅在线模式" in capsys.readouterr().err
