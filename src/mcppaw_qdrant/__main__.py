"""Command-line entry point for mcppaw-qdrant."""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from mcppaw_qdrant import __version__
from mcppaw_qdrant.config.collection import resolve_collection
from mcppaw_qdrant.config.dataspace import (
    build_fingerprint_from_config,
    resolve_dataspace,
)
from mcppaw_qdrant.config.defaults import default_config_path
from mcppaw_qdrant.config.loader import (
    CliOverrides,
    ConfigWarning,
    _resolve_config_path_for_cli,
    export_redacted,
    load_config,
    load_config_detailed,
    write_template,
)
from mcppaw_qdrant.config.models import ConfigSource
from mcppaw_qdrant.domain.constants import (
    CHUNKER_VERSION,
    PAYLOAD_INDEX_VERSION,
    SCHEMA_VERSION,
)
from mcppaw_qdrant.runtime.clock import SystemClock
from mcppaw_qdrant.runtime.errors import ConfigError, LogInitError
from mcppaw_qdrant.runtime.selfcheck import SelfCheckReport

if TYPE_CHECKING:
    from mcppaw_qdrant.app import DoctorOutcome

_PROGRAM = "mcppaw-qdrant"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=_PROGRAM,
        description="MCP service for Qdrant-backed knowledge bases.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"{_PROGRAM} {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="<command>")
    version_parser = subparsers.add_parser("version", help="print the program version")
    version_parser.add_argument("--json", action="store_true")

    serve_parser = subparsers.add_parser(
        "serve",
        help="start the MCP service",
    )
    serve_parser.add_argument("--config", type=Path, default=None)
    serve_parser.add_argument(
        "--transport",
        choices=("stdio", "http"),
        default=None,
    )
    serve_parser.add_argument("--http-host", default=None)
    serve_parser.add_argument("--http-port", type=int, default=None)
    serve_parser.add_argument("--log-level", default=None)
    serve_parser.add_argument("--set", dest="set_values", action="append", default=[])

    config_parser = subparsers.add_parser("config", help="manage configuration")
    config_subparsers = config_parser.add_subparsers(
        dest="config_command",
        metavar="<command>",
    )
    init_parser = config_subparsers.add_parser(
        "init",
        help="write the placeholder configuration template",
    )
    init_parser.add_argument("--path", type=Path, default=None)
    init_parser.add_argument("--force", action="store_true")
    check_parser = config_subparsers.add_parser(
        "check",
        help="load and validate configuration offline",
    )
    check_parser.add_argument("--config", type=Path, default=None)
    check_parser.add_argument("--json", action="store_true")
    export_parser = config_subparsers.add_parser(
        "export",
        help="export a redacted, reloadable configuration copy",
    )
    export_parser.add_argument("--redacted", action="store_true", required=True)
    export_parser.add_argument("--config", type=Path, default=None)
    export_parser.add_argument("--output", type=Path, required=True)

    doctor_parser = subparsers.add_parser(
        "doctor",
        help="diagnose configuration and runtime",
    )
    doctor_parser.add_argument("--config", type=Path, default=None)
    doctor_mode = doctor_parser.add_mutually_exclusive_group()
    doctor_mode.add_argument("--offline", action="store_true")
    doctor_mode.add_argument("--online", action="store_true")
    doctor_parser.add_argument("--json", action="store_true")
    doctor_parser.add_argument("--repair", action="store_true")
    doctor_parser.add_argument("--dry-run", action="store_true")
    doctor_parser.add_argument("--max-docs", type=int, default=10_000)
    doctor_parser.add_argument("--max-chunks", type=int, default=100_000)
    return parser


def _display_path(path: Path) -> str:
    try:
        return "~/" + str(path.expanduser().resolve().relative_to(Path.home().resolve()))
    except ValueError:
        return path.name


def _source_label(source: ConfigSource) -> str:
    return "file" if source is ConfigSource.TOML else source.value


def _configured(secret: object) -> bool:
    get_secret_value = getattr(secret, "get_secret_value", None)
    if get_secret_value is None or not callable(get_secret_value):
        return False
    return bool(get_secret_value())


def _resolved_config_path(cli_path: Path | None) -> str:
    return str(_resolve_config_path_for_cli(cli_path=cli_path))


def _mcp_sdk_version() -> str:
    try:
        from importlib.metadata import version

        return version("mcp")
    except Exception:
        return "unknown"


def cmd_version_json() -> int:
    payload = {
        "program_version": __version__,
        "schema_version": SCHEMA_VERSION,
        "payload_index_version": PAYLOAD_INDEX_VERSION,
        "chunker_version": CHUNKER_VERSION,
        "mcp_sdk_version": _mcp_sdk_version(),
        "python_version": platform.python_version(),
    }
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from mcppaw_qdrant.app import run_application

    try:
        config = load_config(
            cli=CliOverrides(
                config_path=args.config,
                transport=args.transport,
                http_host=args.http_host,
                http_port=args.http_port,
                log_level=args.log_level,
                set_values=tuple(args.set_values or ()),
            )
        )
    except (ConfigError, ValueError) as exc:
        message = exc.message if isinstance(exc, ConfigError) else str(exc)
        sys.stderr.write(f"{message}\n")
        return 2
    try:
        return asyncio.run(run_application(config=config))
    except (ConfigError, ValueError) as exc:
        message = exc.message if isinstance(exc, ConfigError) else str(exc)
        sys.stderr.write(f"{message}\n")
        return 2
    except LogInitError:
        sys.stderr.write("日志初始化失败；请检查 log 配置与权限。\n")
        return 4
    except KeyboardInterrupt:
        return 0
    except Exception:
        sys.stderr.write("服务异常退出；详见日志。\n")
        return 1


def cmd_config_init(args: argparse.Namespace) -> int:
    path = args.path if args.path is not None else default_config_path()
    try:
        write_template(path=path, force=bool(args.force))
    except ConfigError as exc:
        sys.stderr.write(f"{exc.message}\n")
        return 2
    sys.stdout.write(
        f"已写入配置模板：{_display_path(path)}\n"
        f"下一步：编辑该文件，然后运行 {_PROGRAM} config check --config {path}\n"
    )
    return 0


def cmd_config_check(args: argparse.Namespace) -> int:
    want_json = bool(args.json)
    try:
        loaded = load_config_detailed(
            cli=CliOverrides(config_path=args.config),
            apply_permissions=False,
        )
    except ConfigError as exc:
        failures = [{"field": exc.details.get("field"), "message": exc.message}]
        if want_json:
            report = {
                "ok": False,
                "config_path": _resolved_config_path(args.config),
                "sources": {},
                "collection": None,
                "data_space_id": None,
                "warnings": [],
                "errors": failures,
                "secrets": {
                    "qdrant.api_key": "unset",
                    "channels[].api_key": "unset",
                },
            }
            sys.stdout.write(json.dumps(report, ensure_ascii=False) + "\n")
        else:
            sys.stderr.write(f"[FAIL] {exc.message}\n")
            sys.stderr.write("结论：配置检查失败；退出码：2\n")
        return 2

    config = loaded.config
    try:
        collection = resolve_collection(
            knowledge_base_name=config.knowledge_base.name,
            override=config.qdrant.collection,
        )
        identity = resolve_dataspace(
            config=config,
            collection=collection,
            fingerprint=build_fingerprint_from_config(config),
        )
    except (ConfigError, ValueError) as exc:
        message = exc.message if isinstance(exc, ConfigError) else str(exc)
        if want_json:
            report = {
                "ok": False,
                "config_path": str(config.config_path),
                "sources": {},
                "collection": None,
                "data_space_id": None,
                "warnings": [],
                "errors": [{"field": None, "message": message}],
                "secrets": {
                    "qdrant.api_key": "unset",
                    "channels[].api_key": "unset",
                },
            }
            sys.stdout.write(json.dumps(report, ensure_ascii=False) + "\n")
        else:
            sys.stderr.write(f"[FAIL] {message}\n")
            sys.stderr.write("结论：配置检查失败；退出码：2\n")
        return 2

    warnings = list(loaded.warnings)
    if identity.data_space_id is None:
        warnings.append(
            ConfigWarning(
                "embedding.dim",
                "dim 未配置，首次写入前探测",
                ConfigSource.DEFAULT,
            )
        )
    secrets_report = {
        "qdrant.api_key": "configured" if _configured(config.qdrant.api_key) else "unset",
        "channels[].api_key": (
            "configured"
            if any(_configured(channel.api_key) for channel in config.channels)
            else "unset"
        ),
    }
    if want_json:
        report = {
            "ok": True,
            "config_path": str(config.config_path),
            "sources": {
                entry.key: _source_label(entry.source)
                for entry in config.config_sources
            },
            "collection": collection,
            "data_space_id": identity.data_space_id,
            "warnings": [
                {
                    "key": warning.key,
                    "reason": warning.reason,
                    "source": _source_label(warning.source),
                }
                for warning in warnings
            ],
            "errors": [],
            "secrets": secrets_report,
        }
        sys.stdout.write(json.dumps(report, ensure_ascii=False) + "\n")
        return 0

    sys.stdout.write(f"[PASS] 配置文件：{_display_path(config.config_path)}\n")
    sys.stdout.write("[PASS] 配置加载与校验\n")
    sys.stdout.write(f"[PASS] collection：{collection}\n")
    data_space_id = identity.data_space_id
    sys.stdout.write(
        f"[PASS] data_space_id：{data_space_id if data_space_id is not None else 'null'}\n"
    )
    qdrant_mark = "已配置" if secrets_report["qdrant.api_key"] == "configured" else "未配置"
    channels_mark = (
        "已配置" if secrets_report["channels[].api_key"] == "configured" else "未配置"
    )
    sys.stdout.write(
        f"[PASS] 密钥：qdrant.api_key=<{qdrant_mark}>；channels[].api_key=<{channels_mark}>\n"
    )
    for warning in warnings:
        sys.stdout.write(
            f"[WARN] {warning.key}：{warning.reason}"
            f"（来源：{_source_label(warning.source)}）\n"
        )
    sys.stdout.write("结论：配置检查通过；退出码：0\n")
    return 0


def cmd_config_export(args: argparse.Namespace) -> int:
    try:
        config = load_config(cli=CliOverrides(config_path=args.config))
        export_redacted(config=config, output=args.output)
    except ConfigError as exc:
        sys.stderr.write(f"{exc.message}\n")
        return 2
    sys.stdout.write(
        f"已导出脱敏配置：{_display_path(args.output)}\n"
        "密钥未导出，请另行保管；如使用 ${ENV:NAME}，请确保对应环境变量已设置。\n"
    )
    return 0


_DOCTOR_STATUS_LABEL = {
    "pass": "PASS",
    "warn": "WARN",
    "fail": "FAIL",
    "skipped": "SKIP",
}


def _doctor_json(report: SelfCheckReport) -> str:
    return json.dumps(
        {
            "mode": "offline",
            "status": "unknown",
            "checks": [item.model_dump(mode="json") for item in report.checks],
            "health": None,
            "version": report.version,
            "schema_version": report.schema_version,
        },
        ensure_ascii=False,
    )


def _doctor_human(report: SelfCheckReport, exit_code: int) -> list[str]:
    lines = [
        f"[{_DOCTOR_STATUS_LABEL[item.status]}] {item.id}：{item.message}"
        for item in report.checks
    ]
    conclusion = "READY" if exit_code == 0 else "FAILED"
    lines.append(f"结论：{conclusion}（退出码 {exit_code}）")
    return lines


def _doctor_json_online(outcome: DoctorOutcome) -> str:
    report = outcome.report
    health = outcome.health
    repair = outcome.repair
    return json.dumps(
        {
            "mode": "online",
            "status": (
                "fail"
                if report.status == "fail"
                else (health.status if health is not None else report.status)
            ),
            "checks": [item.model_dump(mode="json") for item in report.checks],
            "health": health.model_dump(mode="json") if health is not None else None,
            "repair": repair.model_dump(mode="json") if repair is not None else None,
            "version": report.version,
            "schema_version": report.schema_version,
        },
        ensure_ascii=False,
    )


def _doctor_human_online(outcome: DoctorOutcome, exit_code: int) -> list[str]:
    report = outcome.report
    health = outcome.health
    repair = outcome.repair
    lines = [
        f"[{_DOCTOR_STATUS_LABEL[item.status]}] {item.id}：{item.message}"
        for item in report.checks
    ]
    if health is not None:
        lines.append(
            f"[INFO] 健康：{health.status}；写入：{'可用' if health.writes_enabled else '禁用'}"
        )
    if repair is not None:
        lines.append(
            f"[INFO] repair：{repair.status}"
            f"（pending {repair.pending}，scanned {repair.scanned}）"
        )
    if exit_code == 0:
        conclusion = "READY"
    elif exit_code == 1:
        conclusion = (
            "WRITE_BLOCKED"
            if health is not None and health.status == "write_blocked"
            else "DEGRADED"
        )
    else:
        conclusion = "FAILED"
    lines.append(f"结论：{conclusion}（退出码 {exit_code}）")
    return lines


def cmd_doctor_online(args: argparse.Namespace) -> int:
    from mcppaw_qdrant.app import run_doctor

    try:
        config = load_config(cli=CliOverrides(config_path=args.config))
    except (ConfigError, ValueError) as exc:
        message = exc.message if isinstance(exc, ConfigError) else str(exc)
        return cmd_doctor_error(args, message, 2)
    try:
        outcome = asyncio.run(
            run_doctor(
                config=config,
                repair=bool(args.repair),
                dry_run=bool(args.dry_run),
                max_docs=int(args.max_docs),
                max_chunks=int(args.max_chunks),
            )
        )
    except (ConfigError, ValueError) as exc:
        message = exc.message if isinstance(exc, ConfigError) else str(exc)
        return cmd_doctor_error(args, message, 2)
    except LogInitError:
        return cmd_doctor_error(args, "日志初始化失败；请检查 log 配置与权限。", 4)
    except Exception:
        return cmd_doctor_error(args, "在线自检失败；详见日志。", 4)
    exit_code = int(outcome.exit_code)
    if args.json:
        sys.stdout.write(_doctor_json_online(outcome) + "\n")
    else:
        for line in _doctor_human_online(outcome, exit_code):
            sys.stdout.write(line + "\n")
    return exit_code


def cmd_doctor_error(
    args: argparse.Namespace,
    message: str,
    exit_code: int,
) -> int:
    mode = "online" if (args.online or not args.offline) else "offline"
    if args.json:
        payload = {
            "mode": mode,
            "status": "fail",
            "checks": [
                {
                    "id": "doctor",
                    "status": "fail",
                    "duration_ms": 0,
                    "code": "CONFIG_INVALID",
                    "message": message,
                    "details": {},
                }
            ],
            "health": None,
            "version": __version__,
            "schema_version": SCHEMA_VERSION,
        }
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    else:
        sys.stderr.write(f"[FAIL] {message}\n")
        sys.stderr.write(f"结论：FAILED（退出码 {exit_code}）\n")
    return exit_code


def cmd_doctor(args: argparse.Namespace) -> int:
    from mcppaw_qdrant.app import run_offline_doctor

    online = bool(args.online) or not args.offline
    if args.offline and (args.repair or args.dry_run):
        return cmd_doctor_error(
            args,
            "--repair/--dry-run 仅在线模式支持",
            2,
        )
    if args.dry_run and not args.repair:
        return cmd_doctor_error(args, "--dry-run 仅与 --repair 一起使用", 2)
    if online:
        return cmd_doctor_online(args)

    try:
        loaded = load_config_detailed(
            cli=CliOverrides(config_path=args.config),
            apply_permissions=False,
        )
    except ConfigError as exc:
        return cmd_doctor_error(args, exc.message, 2)

    config = loaded.config
    try:
        collection = resolve_collection(
            knowledge_base_name=config.knowledge_base.name,
            override=config.qdrant.collection,
        )
        identity = resolve_dataspace(
            config=config,
            collection=collection,
            fingerprint=build_fingerprint_from_config(config),
        )
    except (ConfigError, ValueError) as exc:
        message = exc.message if isinstance(exc, ConfigError) else str(exc)
        return cmd_doctor_error(args, message, 2)

    report = run_offline_doctor(
        config=config,
        collection=collection,
        data_space_id=identity.data_space_id,
        clock=SystemClock(),
    )
    failed = [item for item in report.checks if item.status == "fail"]
    if failed:
        exit_code = 4 if any(item.id == "log_dir" for item in failed) else 2
    else:
        exit_code = 0
    if args.json:
        sys.stdout.write(_doctor_json(report) + "\n")
    else:
        for line in _doctor_human(report, exit_code):
            sys.stdout.write(line + "\n")
    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return the process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "version":
        if getattr(args, "json", False):
            return cmd_version_json()
        # Route through argparse's version action so the output goes to stdout
        # without a direct print/sys.stdout.write call in this module.
        parser.parse_args(["--version"])
        return 0
    if args.command == "serve":
        return cmd_serve(args)
    if args.command == "config":
        config_command = getattr(args, "config_command", None)
        if config_command == "init":
            return cmd_config_init(args)
        if config_command == "check":
            return cmd_config_check(args)
        if config_command == "export":
            return cmd_config_export(args)
        parser.print_help(sys.stderr)
        return 2
    if args.command == "doctor":
        return cmd_doctor(args)
    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
