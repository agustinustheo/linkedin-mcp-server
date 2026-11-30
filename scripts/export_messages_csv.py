"""Rebuild LinkedIn's data-export messages.csv from a running server, slowly.

    uv run python scripts/export_messages_csv.py --server http://127.0.0.1:8766/mcp \
        --out ~/linkedin-exports/account

Calls the read-only tools ``list_message_conversations`` and
``get_message_history`` of a server that is already logged in, one call at a
time, and writes ``messages.csv`` with the export's columns, quoting and order.
The server's paging guard paces every page and scroll; this script adds a
pause between calls on top of that.

Resumable: progress is kept in ``--out``. Running it again continues where it
stopped and never reads a finished conversation again.

It stops, and never retries, on LinkedIn throttling (429/999), a checkpoint or
sign-in wall, or any error it does not recognise. When only the hourly or
daily page budget is spent, it waits for the budget (up to two hours) and goes
on. Unread conversations are skipped unless ``--include-unread`` is given,
because opening a conversation marks it read.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

from fastmcp import Client

from linkedin_mcp_server.error_handler import ERROR_META_KEY
from linkedin_mcp_server.linkedin.message_archive import EXPORT_COLUMNS

MAX_BUDGET_WAIT_SECONDS = 2 * 3600


class Stop(Exception):
    """A reason to end the run without retrying."""


def _load(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _save(path: Path, value: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _safe_name(thread_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", thread_id)


async def _call(client: Client, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """One tool call; waits out a spent budget once, stops on anything else."""
    for attempt in (1, 2):
        result = await client.call_tool(
            name, arguments, raise_on_error=False, timeout=600
        )
        if not result.is_error:
            data = result.structured_content or {}
            return data.get("result", data) if isinstance(data, dict) else {}
        marker = (result.meta or {}).get(ERROR_META_KEY, {})
        message = " ".join(
            getattr(block, "text", "") for block in result.content or []
        ).strip()
        code = marker.get("code")
        retry_after = marker.get("retry_after")
        throttled = re.search(r"429|999|throttl|unusual", message, re.IGNORECASE)
        if (
            attempt == 1
            and code == "rate_limited"
            and not throttled
            and isinstance(retry_after, int)
            and retry_after <= MAX_BUDGET_WAIT_SECONDS
        ):
            wait = retry_after + random.uniform(60, 300)
            print(f"  paging budget spent; waiting {wait / 60:.0f} min", flush=True)
            await asyncio.sleep(wait)
            continue
        raise Stop(f"{name} failed ({code}): {message}")
    raise Stop(f"{name} was refused twice")


def _write_csv(out: Path, state: dict[str, Any]) -> int:
    rows: list[dict[str, str]] = []
    for convo in state["conversations"]:
        rows.extend(
            _load(out / "threads" / f"{_safe_name(convo['thread_id'])}.json", [])
        )
    tmp = out / "messages.csv.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(EXPORT_COLUMNS),
            quoting=csv.QUOTE_ALL,
            lineterminator="\n",
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out / "messages.csv")
    return len(rows)


def _write_report(out: Path, state: dict[str, Any], rows: int) -> None:
    done = state["done"]
    partial = {t: d for t, d in done.items() if d.get("reason") != "complete"}
    lines = [
        f"conversations listed: {len(state['conversations'])}"
        f" (list reason: {state.get('list_reason')})",
        f"conversations read: {len(done)}",
        f"messages written: {rows}",
        f"read only partly (newest messages only): {len(partial)}",
        *(
            f"  {t}: {d.get('reason')} ({d.get('messages')} messages)"
            for t, d in partial.items()
        ),
        f"skipped because unread: {len(state['skipped_unread'])}",
        *(f"  {t}" for t in state["skipped_unread"]),
    ]
    (out / "export-report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


async def run(args: argparse.Namespace) -> int:
    out = Path(args.out).expanduser()
    (out / "threads").mkdir(parents=True, exist_ok=True)
    out.chmod(0o700)
    state_path = out / "state.json"
    state = _load(state_path, {})
    state.setdefault("conversations", [])
    state.setdefault("done", {})
    state.setdefault("skipped_unread", [])

    try:
        async with Client(args.server) as client:
            if not state["conversations"]:
                print("Listing conversations ...", flush=True)
                listed = await _call(
                    client,
                    "list_message_conversations",
                    {"limit": args.max_conversations},
                )
                state["conversations"] = listed.get("conversations", [])
                state["list_reason"] = listed.get("pagination", {}).get("reason")
                _save(state_path, state)
                print(
                    f"  {len(state['conversations'])} conversations"
                    f" ({state['list_reason']})",
                    flush=True,
                )
            todo = [
                c
                for c in state["conversations"]
                if c["thread_id"] not in state["done"]
                and c["thread_id"] not in state["skipped_unread"]
            ]
            for number, convo in enumerate(todo, 1):
                thread_id = convo["thread_id"]
                if convo.get("read") is False and not args.include_unread:
                    state["skipped_unread"].append(thread_id)
                    _save(state_path, state)
                    print(f"[{number}/{len(todo)}] skipped (unread)", flush=True)
                    continue
                pause = random.uniform(args.pause_min, args.pause_max)
                print(f"[{number}/{len(todo)}] waiting {pause:.0f}s", flush=True)
                await asyncio.sleep(pause)
                started = time.monotonic()
                result = await _call(
                    client, "get_message_history", {"thread_id": thread_id}
                )
                rows = result.get("rows", [])
                _save(out / "threads" / f"{_safe_name(thread_id)}.json", rows)
                pagination = result.get("pagination", {})
                state["done"][thread_id] = {
                    "reason": pagination.get("reason"),
                    "messages": len(rows),
                }
                _save(state_path, state)
                print(
                    f"  {len(rows)} messages ({pagination.get('reason')},"
                    f" {time.monotonic() - started:.0f}s)",
                    flush=True,
                )
    except Stop as stop:
        print(f"STOPPED: {stop}", file=sys.stderr, flush=True)
        written = _write_csv(out, state)
        _write_report(out, state, written)
        print(f"Wrote {written} messages so far to {out / 'messages.csv'}")
        return 2
    written = _write_csv(out, state)
    _write_report(out, state, written)
    print(f"Done: {written} messages in {out / 'messages.csv'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--server", required=True, help="the server's MCP URL")
    parser.add_argument("--out", required=True, help="output and progress folder")
    parser.add_argument("--max-conversations", type=int, default=500)
    parser.add_argument("--include-unread", action="store_true")
    parser.add_argument("--pause-min", type=float, default=30.0)
    parser.add_argument("--pause-max", type=float, default=90.0)
    return asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
