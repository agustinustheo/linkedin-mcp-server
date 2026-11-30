"""The messages.csv exporter against a stand-in server."""

from __future__ import annotations

import argparse
import asyncio
import csv
import importlib.util
from pathlib import Path
from typing import Any

import pytest
from fastmcp import FastMCP

from linkedin_mcp_server.error_handler import (
    CodedToolError,
    ErrorCode,
    ErrorCodeMiddleware,
)
from linkedin_mcp_server.linkedin.message_archive import EXPORT_COLUMNS

_SPEC = importlib.util.spec_from_file_location(
    "export_messages_csv",
    Path(__file__).parent.parent / "scripts" / "export_messages_csv.py",
)
assert _SPEC and _SPEC.loader
exporter = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(exporter)


def _row(thread: str, n: int) -> dict[str, str]:
    return {column: "" for column in EXPORT_COLUMNS} | {
        "CONVERSATION ID": thread,
        "CONTENT": f'{thread} says "{n}"\nsecond line',
        "DATE": f"2026-11-0{n} 10:00:00 UTC",
        "IS MESSAGE DRAFT": "No",
        "IS CONVERSATION DRAFT": "No",
    }


def _server(
    calls: list[str], *, fail_on: str | None = None, error: Exception | None = None
) -> FastMCP:
    mcp = FastMCP("stand-in")
    mcp.add_middleware(ErrorCodeMiddleware())

    @mcp.tool
    async def list_message_conversations(limit: int = 100) -> dict[str, Any]:
        calls.append("list")
        return {
            "conversations": [
                {"thread_id": "2-aaaaaaaaaa==", "read": True},
                {"thread_id": "2-bbbbbbbbbb==", "read": False},
                {"thread_id": "2-cccccccccc==", "read": True},
            ],
            "pagination": {"reason": "complete"},
        }

    @mcp.tool
    async def get_message_history(thread_id: str) -> dict[str, Any]:
        calls.append(thread_id)
        if thread_id == fail_on and error is not None:
            raise error
        return {
            "rows": [_row(thread_id, 2), _row(thread_id, 1)],
            "pagination": {"reason": "complete"},
        }

    return mcp


@pytest.fixture(autouse=True)
def no_pauses(monkeypatch):
    async def instant(_seconds: float) -> None:
        return None

    monkeypatch.setattr(exporter.asyncio, "sleep", instant)


def _args(server: Any, out: Path) -> argparse.Namespace:
    return argparse.Namespace(
        server=server,
        out=str(out),
        max_conversations=500,
        include_unread=False,
        pause_min=0.0,
        pause_max=0.0,
    )


async def test_the_csv_has_the_exports_columns_quoting_and_order(tmp_path):
    calls: list[str] = []

    assert await exporter.run(_args(_server(calls), tmp_path)) == 0

    text = (tmp_path / "messages.csv").read_text(encoding="utf-8")
    assert text.splitlines()[0] == ",".join(f'"{c}"' for c in EXPORT_COLUMNS)
    rows = list(csv.DictReader(text.splitlines(keepends=True)))
    assert [r["CONVERSATION ID"] for r in rows] == ["2-aaaaaaaaaa=="] * 2 + [
        "2-cccccccccc=="
    ] * 2
    assert rows[0]["CONTENT"] == '2-aaaaaaaaaa== says "2"\nsecond line'
    assert "\r\n" not in text
    # The unread conversation was never opened.
    assert calls == ["list", "2-aaaaaaaaaa==", "2-cccccccccc=="]
    report = (tmp_path / "export-report.txt").read_text()
    assert "skipped because unread: 1" in report


async def test_a_second_run_reads_nothing_again(tmp_path):
    first: list[str] = []
    await exporter.run(_args(_server(first), tmp_path))
    again: list[str] = []

    assert await exporter.run(_args(_server(again), tmp_path)) == 0

    assert again == []


async def test_throttling_stops_the_run_and_keeps_what_was_read(tmp_path):
    calls: list[str] = []
    error = CodedToolError(
        "LinkedIn answered 429/999; paging paused",
        ErrorCode.RATE_LIMITED,
        retry_after=900,
    )

    code = await exporter.run(
        _args(_server(calls, fail_on="2-cccccccccc==", error=error), tmp_path)
    )

    assert code == 2
    assert calls == ["list", "2-aaaaaaaaaa==", "2-cccccccccc=="]
    rows = list(csv.DictReader((tmp_path / "messages.csv").open(encoding="utf-8")))
    assert {r["CONVERSATION ID"] for r in rows} == {"2-aaaaaaaaaa=="}


async def test_a_spent_budget_is_waited_out_once(tmp_path, monkeypatch):
    calls: list[str] = []
    waits: list[float] = []

    async def record(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(exporter.asyncio, "sleep", record)
    error = CodedToolError(
        "Paging budget spent: 60 pages per hour",
        ErrorCode.RATE_LIMITED,
        retry_after=600,
    )

    code = await exporter.run(
        _args(_server(calls, fail_on="2-cccccccccc==", error=error), tmp_path)
    )

    # Waited once, retried once, and stopped when refused again.
    assert code == 2
    assert calls.count("2-cccccccccc==") == 2
    assert any(600 <= w <= 900 for w in waits)


async def test_a_challenge_stops_without_waiting(tmp_path, monkeypatch):
    calls: list[str] = []
    error = CodedToolError("Security checkpoint", ErrorCode.AUTH_REQUIRED)

    code = await exporter.run(
        _args(_server(calls, fail_on="2-aaaaaaaaaa==", error=error), tmp_path)
    )

    assert code == 2
    assert calls == ["list", "2-aaaaaaaaaa=="]
