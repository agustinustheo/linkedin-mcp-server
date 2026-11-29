"""The invitation reader's walk: windows, stop reasons and safety stops.

The extractor JavaScript itself runs in tests/test_invitations_dom.py; here the
page is a fake that answers each card read from a script.
"""

from __future__ import annotations

import random
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from patchright.async_api import TimeoutError as PlaywrightTimeoutError

from linkedin_mcp_server.core import throttle
from linkedin_mcp_server.core.exceptions import AuthenticationError
from linkedin_mcp_server.core.pacing import (
    MAX_SCROLLS_PER_CALL,
    PagingGuard,
    PagingHaltedError,
    PagingRefusedError,
)
from linkedin_mcp_server.linkedin.navigation import PageNavigator
from linkedin_mcp_server.linkedin.session import PageSession
from linkedin_mcp_server.linkedin.invitations import (
    INVITATION_MANAGER_URLS,
    InvitationsReader,
    _entry_text,
)


def _cards(count: int) -> list[dict[str, str]]:
    return [
        {"key": f"/in/m-{i}/", "text": f"Member {i}\n\nHeadline"} for i in range(count)
    ]


class _Session:
    """Answers card reads in order; the last answer repeats once spent."""

    def __init__(self, *reads: list[dict[str, str]], scroll_effect: Any = None):
        self.reads = list(reads)
        self.scrolls = 0
        self.scroll_effect = scroll_effect
        self.now = 0.0
        self.page = MagicMock()
        self.page.wait_for_function = AsyncMock()
        self.check_rate_limit = AsyncMock()

    async def run_on_linkedin(self, script: str) -> Any:
        if "scrollIntoView" in script:
            self.scrolls += 1
            if self.scroll_effect is not None:
                self.scroll_effect()
            return True
        return self.reads.pop(0) if len(self.reads) > 1 else self.reads[0]

    def monotonic(self) -> float:
        return self.now

    async def delay(self, seconds: float) -> None:
        self.now += seconds


def _reader(session: _Session) -> tuple[InvitationsReader, AsyncMock]:
    navigator = MagicMock()
    navigator._navigate_to_page = AsyncMock()
    return (
        InvitationsReader(cast(PageSession, session), cast(PageNavigator, navigator)),
        navigator._navigate_to_page,
    )


def _guard() -> PagingGuard:
    async def no_pause(seconds: float) -> None:
        return None

    return PagingGuard(sleep=no_pause, rng=random.Random(3))


async def test_one_navigation_then_scrolls_until_the_window_is_filled():
    session = _Session(_cards(10), _cards(20), _cards(30))
    reader, navigate = _reader(session)

    result = await reader.list_invitations("sent", offset=12, limit=10, guard=_guard())

    navigate.assert_awaited_once_with(INVITATION_MANAGER_URLS["sent"])
    assert session.scrolls == 2
    assert [r["url"] for r in result["references"]["invitations"]] == [
        f"/in/m-{i}/" for i in range(12, 22)
    ]
    assert result["pagination"] == {
        "offset": 12,
        "returned": 10,
        "loaded": 30,
        "next_offset": 22,
        "reason": "limit",
    }


async def test_two_empty_batches_end_the_list():
    session = _Session(_cards(10), _cards(14), _cards(14))
    reader, _ = _reader(session)

    result = await reader.list_invitations("received", limit=50, guard=_guard())

    assert session.scrolls == 3
    assert result["pagination"]["reason"] == "complete"
    assert result["pagination"]["next_offset"] is None
    assert result["pagination"]["returned"] == 14


async def test_an_offset_past_the_end_returns_nothing_and_no_cursor():
    session = _Session(_cards(5))
    reader, _ = _reader(session)

    result = await reader.list_invitations("sent", offset=40, guard=_guard())

    assert result["sections"] == {}
    assert result["pagination"]["next_offset"] is None


async def test_the_batch_ceiling_stops_a_deep_read_with_a_cursor():
    grown = iter(range(20, 10_000, 10))
    session = _Session(_cards(10))
    session.scroll_effect = lambda: session.reads.append(_cards(next(grown)))
    reader, _ = _reader(session)

    result = await reader.list_invitations(
        "sent", offset=900, limit=100, guard=_guard()
    )

    assert session.scrolls == MAX_SCROLLS_PER_CALL
    assert result["pagination"]["reason"] == "scroll_cap"
    assert result["pagination"]["next_offset"] == 900


async def test_a_429_during_a_batch_stops_and_pauses_paging():
    guard = _guard()
    session = _Session(_cards(10), _cards(20))

    def throttled() -> None:
        throttle._record(
            type(
                "R",
                (),
                {
                    "status": 999,
                    "url": "https://www.linkedin.com/flagship-web/x",
                    "headers": {},
                    "request": None,
                },
            )()
        )

    session.scroll_effect = throttled
    reader, _ = _reader(session)

    result = await reader.list_invitations("sent", limit=50, guard=guard)

    assert session.scrolls == 1
    assert result["pagination"]["reason"] == "throttled"
    assert result["pagination"]["next_offset"] == 20
    assert result["section_errors"]["invitations"]["error_type"] == "rate_limit"
    with pytest.raises(PagingRefusedError):
        guard.preflight("page")


async def test_a_checkpoint_on_arrival_halts_and_reads_nothing():
    guard = _guard()
    session = _Session(_cards(10))
    reader, navigate = _reader(session)
    navigate.side_effect = AuthenticationError("checkpoint")

    with pytest.raises(PagingHaltedError):
        await reader.list_invitations("received", guard=guard)

    assert session.scrolls == 0
    with pytest.raises(PagingRefusedError):
        guard.preflight("page")


async def test_a_checkpoint_after_a_batch_stops_the_walk_there():
    guard = _guard()
    session = _Session(_cards(10), _cards(20), _cards(30))
    session.check_rate_limit.side_effect = [None, AuthenticationError("challenge")]
    reader, _ = _reader(session)

    with pytest.raises(PagingHaltedError):
        await reader.list_invitations("sent", limit=50, guard=guard)

    assert session.scrolls == 1


async def test_an_empty_list_is_read_once_and_never_scrolled():
    session = _Session([])
    session.page.wait_for_function.side_effect = PlaywrightTimeoutError("none")
    reader, _ = _reader(session)

    result = await reader.list_invitations("sent", guard=_guard())

    assert session.scrolls == 0
    assert result["pagination"]["reason"] == "complete"


def test_entry_text_has_no_blank_line_to_split_on():
    assert _entry_text("Name \n wants to connect\n\n\nHeadline\n") == (
        "Name\nwants to connect\nHeadline"
    )
