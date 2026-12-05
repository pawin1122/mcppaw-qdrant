"""Semi-automatic live E2E harness.

Runs the same real stdio + Qdrant + embedding path as the pytest live suite,
prints per-step timings, child max RSS, and concurrency results, then deletes
its ``mcppaw_e2e_*`` collection and verifies no residue. Missing live env is
reported by variable name only; no endpoint or key is ever printed.

Usage::

    MCPPAW_TEST_LIVE=1... uv run python -m tests.live.run_e2e
"""

from __future__ import annotations

import asyncio
import platform
import resource
import sys
import time
import uuid
from typing import Any

_EXIT_OK = 0
_EXIT_FAILED = 1
_EXIT_USAGE = 2
_EXIT_RESIDUE = 3


def _out(message: str) -> None:
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


def _child_max_rss_mib() -> float:
    usage = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if platform.system() == "Darwin":
        return usage / (1024 * 1024)
    return usage / 1024


def _ensure_repo_root() -> None:
    from pathlib import Path

    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)


async def _run() -> int:
    _ensure_repo_root()
    from tests.live.support import (
        collection_name,
        delete_collection,
        knowledge_base_name,
        live_residue,
        live_session,
        live_settings_from_env,
        missing_live_env,
        payload,
    )

    missing = missing_live_env()
    if missing:
        _out("live E2E skipped; missing env: " + ", ".join(missing))
        return _EXIT_USAGE
    settings = live_settings_from_env()
    assert settings is not None

    before_e2e, before_test = await live_residue(settings)
    if (before_e2e, before_test) != ([], []):
        _out(
            "refusing to run: pre-existing live test collections: "
            f"e2e={before_e2e}, test={before_test}"
        )
        return _EXIT_RESIDUE

    collection = collection_name()
    knowledge_base = knowledge_base_name(collection)
    token = uuid.uuid4().hex[:10]
    rss_before = _child_max_rss_mib()
    metrics: dict[str, Any] = {}
    failed = False
    try:
        started = time.perf_counter()
        async with live_session(
            settings,
            collection=collection,
            knowledge_base=knowledge_base,
            rerank_enabled=False,
        ) as session:
            metrics["startup_ms"] = round((time.perf_counter() - started) * 1000.0, 1)

            tools = await session.list_tools()
            metrics["tool_count"] = len(tools.tools)

            step = time.perf_counter()
            uploaded = payload(
                await session.call_tool(
                    "upload_document",
                    {
                        "filename": "harness.md",
                        "content": (
                            "# Harness\n\n"
                            f"性能与链路标记：{token}。\n\n"
                            "会议结论：下周一上线。\n"
                        ),
                    },
                )
            )
            metrics["upload_ms"] = round((time.perf_counter() - step) * 1000.0, 1)
            document_id = uploaded["document_id"]
            metrics["chunks"] = uploaded["chunk_count"]

            step = time.perf_counter()
            payload(
                await session.call_tool(
                    "add_text",
                    {"text": f"补充文本：{token} 的第二次写入。"},
                )
            )
            metrics["add_text_ms"] = round((time.perf_counter() - step) * 1000.0, 1)

            step = time.perf_counter()
            searched = payload(
                await session.call_tool(
                    "search", {"query": f"性能与链路标记 {token}", "top_k": 5}
                )
            )
            metrics["search_ms"] = round((time.perf_counter() - step) * 1000.0, 1)
            metrics["search_hits"] = searched["count"]

            step = time.perf_counter()
            read = payload(
                await session.call_tool(
                    "read_document", {"document_id": document_id}
                )
            )
            metrics["read_ms"] = round((time.perf_counter() - step) * 1000.0, 1)
            metrics["read_state"] = read["state"]

            step = time.perf_counter()
            listed = payload(await session.call_tool("list_documents", {"limit": 10}))
            metrics["list_ms"] = round((time.perf_counter() - step) * 1000.0, 1)
            metrics["list_count"] = listed["count"]

            step = time.perf_counter()
            stats = payload(await session.call_tool("get_stats", {}))
            metrics["stats_ms"] = round((time.perf_counter() - step) * 1000.0, 1)
            metrics["ready_docs"] = stats["documents"]["ready"]
            metrics["visible_chunks"] = stats["chunks"]["visible"]

            step = time.perf_counter()
            deleted = payload(
                await session.call_tool(
                    "delete_document", {"document_id": document_id}
                )
            )
            metrics["delete_ms"] = round((time.perf_counter() - step) * 1000.0, 1)
            metrics["deleted"] = deleted["deleted"]

            step = time.perf_counter()
            concurrent = await asyncio.gather(
                *[
                    session.call_tool("search", {"query": f"会议结论 {index}"})
                    for index in range(4)
                ]
            )
            metrics["concurrent_search_ms"] = round(
                (time.perf_counter() - step) * 1000.0, 1
            )
            metrics["concurrent_ok"] = sum(
                1 for result in concurrent if payload(result)["count"] >= 0
            )
    except Exception as exc:
        failed = True
        _out(f"live E2E failed: {type(exc).__name__}")
    finally:
        try:
            await delete_collection(settings, collection)
        except Exception as exc:
            failed = True
            _out(f"collection cleanup failed: {type(exc).__name__}")
        after_e2e, after_test = await live_residue(settings)

    metrics["child_max_rss_mib"] = round(_child_max_rss_mib(), 1)
    metrics["child_max_rss_delta_mib"] = round(
        metrics["child_max_rss_mib"] - rss_before, 1
    )
    metrics["residue_e2e"] = after_e2e
    metrics["residue_test"] = after_test
    _out("live E2E metrics: " + repr(metrics))
    if failed:
        return _EXIT_FAILED
    if (after_e2e, after_test) != ([], []):
        _out(
            "residual live test collections found: "
            f"e2e={after_e2e}, test={after_test}"
        )
        return _EXIT_RESIDUE
    return _EXIT_OK


def main() -> int:
    return asyncio.run(_run())


if __name__ == "__main__":
    raise SystemExit(main())
