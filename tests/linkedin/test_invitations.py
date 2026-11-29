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
from linkedin_mcp_server.core import pacing as pacing_module
from linkedin_mcp_server.core.exceptions import AuthenticationError, RateLimitError
from linkedin_mcp_server.core.pacing import (
    MAX_SCROLLS_PER_CALL,
    PagingGuard,
    PageNotServedError,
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


def _lands(session: "_Session") -> Any:
    """A navigation that lands where it was sent, as a healthy one does."""

    async def navigate(url: str, **kwargs: Any) -> None:
        session.page.url = url

    return navigate


def _reader(session: _Session) -> tuple[InvitationsReader, AsyncMock]:
    navigator = MagicMock()
    navigator._navigate_to_page = AsyncMock(side_effect=_lands(session))
    navigator._raise_if_auth_barrier = AsyncMock()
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

    # The saved-account chooser is refused, never clicked through.
    navigate.assert_awaited_once_with(
        INVITATION_MANAGER_URLS["sent"], allow_remember_me=False
    )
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


def _growing(session: _Session) -> None:
    grown = iter(range(20, 10_000, 10))
    session.scroll_effect = lambda: session.reads.append(_cards(next(grown)))


async def test_the_batch_ceiling_stops_with_a_cursor_that_can_advance():
    session = _Session(_cards(10))
    _growing(session)
    reader, _ = _reader(session)

    result = await reader.list_invitations(
        "sent", offset=250, limit=100, guard=_guard()
    )

    assert session.scrolls == MAX_SCROLLS_PER_CALL
    assert result["pagination"]["reason"] == "scroll_cap"
    loaded = result["pagination"]["loaded"]
    assert result["pagination"]["next_offset"] == loaded > 250


async def test_an_offset_beyond_one_calls_reach_ends_the_cursor_instead_of_repeating():
    session = _Session(_cards(10))
    _growing(session)
    reader, _ = _reader(session)

    result = await reader.list_invitations(
        "sent", offset=900, limit=100, guard=_guard()
    )

    assert result["pagination"]["reason"] == "depth_limit"
    assert result["pagination"]["next_offset"] is None
    assert result["section_errors"]["invitations"]["error_type"] == "depth_limit"


async def test_the_walk_stops_before_a_batch_the_tool_timeout_cannot_fit():
    session = _Session(_cards(10))
    _growing(session)
    reader, _ = _reader(session)

    # The guard's pauses run on the session's clock, as they do for real.
    guard = PagingGuard(
        clock=session.monotonic, sleep=session.delay, rng=random.Random(3)
    )

    result = await reader.list_invitations(
        "sent", limit=100, guard=guard, tool_timeout=30.0
    )

    assert result["pagination"]["reason"] == "time_budget"
    assert result["pagination"]["next_offset"] == result["pagination"]["returned"]
    assert session.now <= 30.0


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
    session.check_rate_limit.side_effect = [
        None,
        None,
        AuthenticationError("challenge"),
    ]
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


async def test_a_challenge_landing_during_the_first_wait_halts_instead_of_reading_empty():
    guard = _guard()
    session = _Session([])
    session.page.wait_for_function.side_effect = PlaywrightTimeoutError("none")
    # Clean on arrival; the redirect lands while the reader waits for cards.
    session.check_rate_limit.side_effect = [None, AuthenticationError("checkpoint")]
    reader, _ = _reader(session)

    with pytest.raises(PagingHaltedError):
        await reader.list_invitations("received", guard=guard)

    with pytest.raises(PagingRefusedError):
        guard.preflight("page")


async def test_linkedins_retry_after_sets_the_cooldown():
    guard = _guard()
    session = _Session(_cards(10), _cards(20))

    def throttled() -> None:
        throttle._record(
            type(
                "R",
                (),
                {
                    "status": 429,
                    "url": "https://www.linkedin.com/flagship-web/x",
                    "headers": {"retry-after": "7200"},
                    "request": None,
                },
            )()
        )

    session.scroll_effect = throttled
    reader, _ = _reader(session)

    await reader.list_invitations("sent", limit=50, guard=guard)

    with pytest.raises(PagingRefusedError) as refused:
        guard.preflight("page")
    assert refused.value.retry_after == 7200


async def test_a_budget_spent_mid_walk_returns_the_cards_already_loaded():
    guard = _guard()
    for _ in range(pacing_module.BUDGETS["scroll"][0][0] - 1):
        guard._loads["scroll"].append(guard.wall())
    session = _Session(_cards(10), _cards(20))
    _growing(session)
    reader, _ = _reader(session)

    result = await reader.list_invitations("sent", limit=100, guard=guard)

    assert session.scrolls == 1
    assert result["pagination"]["reason"] == "budget"
    assert result["pagination"]["next_offset"] == result["pagination"]["returned"] > 10
    assert result["section_errors"]["invitations"]["error_type"] == "paging_budget"


async def test_a_rate_limit_page_after_a_batch_keeps_the_cards_and_pauses():
    guard = _guard()
    session = _Session(_cards(10), _cards(20))
    session.check_rate_limit.side_effect = [None, None, RateLimitError("slow down")]
    reader, _ = _reader(session)

    result = await reader.list_invitations("sent", limit=50, guard=guard)

    assert result["pagination"]["reason"] == "throttled"
    assert result["pagination"]["returned"] == 20
    with pytest.raises(PagingRefusedError):
        guard.preflight("page")


async def test_a_rate_limit_page_that_renders_no_cards_keeps_the_cards_read():
    guard = _guard()
    session = _Session(_cards(10), [])
    session.check_rate_limit.side_effect = [None, None, RateLimitError("slow down")]
    reader, _ = _reader(session)

    result = await reader.list_invitations("sent", limit=50, guard=guard)

    assert result["pagination"]["reason"] == "throttled"
    assert result["pagination"]["returned"] == 10
    assert result["pagination"]["next_offset"] == 10


async def test_a_time_budget_short_of_the_offset_ends_the_cursor():
    session = _Session(_cards(10))
    _growing(session)
    reader, _ = _reader(session)
    guard = PagingGuard(
        clock=session.monotonic, sleep=session.delay, rng=random.Random(3)
    )

    result = await reader.list_invitations(
        "sent", offset=100, limit=10, guard=guard, tool_timeout=20.0
    )

    assert result["pagination"]["reason"] == "depth_limit"
    assert result["pagination"]["next_offset"] is None
    assert result["section_errors"]["invitations"]["error_type"] == "depth_limit"


async def test_a_sign_in_surface_without_a_challenge_route_halts():
    """The title and markers count, not only the URL route."""
    guard = _guard()
    session = _Session(_cards(10))
    navigator = MagicMock()
    navigator._navigate_to_page = AsyncMock(side_effect=_lands(session))
    navigator._raise_if_auth_barrier = AsyncMock(
        side_effect=AuthenticationError("sign-in")
    )
    reader = InvitationsReader(
        cast(PageSession, session), cast(PageNavigator, navigator)
    )

    with pytest.raises(PagingHaltedError):
        await reader.list_invitations("received", guard=guard)

    assert session.scrolls == 0


async def test_a_throttled_empty_list_keeps_its_throttle_error():
    session = _Session([])
    session.page.wait_for_function.side_effect = PlaywrightTimeoutError("none")

    async def refused_wait(*args: Any, **kwargs: Any) -> None:
        throttle._record(
            type(
                "R",
                (),
                {
                    "status": 429,
                    "url": "https://www.linkedin.com/x",
                    "headers": {},
                    "request": None,
                },
            )()
        )
        raise PlaywrightTimeoutError("none")

    session.page.wait_for_function = refused_wait
    reader, _ = _reader(session)

    result = await reader.list_invitations("received", guard=_guard())

    assert result["pagination"]["reason"] == "throttled"
    assert result["section_errors"]["invitations"]["error_type"] == "rate_limit"


async def test_a_list_where_no_card_ever_appeared_says_so():
    session = _Session([])
    session.page.wait_for_function.side_effect = PlaywrightTimeoutError("none")
    reader, _ = _reader(session)

    result = await reader.list_invitations("received", guard=_guard())

    assert (
        result["section_errors"]["invitations"]["error_type"] == "no_invitations_seen"
    )


def test_entry_text_has_no_blank_line_to_split_on():
    assert _entry_text("Name \n wants to connect\n\n\nHeadline\n") == (
        "Name\nwants to connect\nHeadline"
    )


async def test_a_challenge_redirect_during_the_first_wait_halts():
    guard = _guard()
    session = _Session(_cards(10))
    session.page.wait_for_function.side_effect = RuntimeError(
        "Execution context was destroyed"
    )
    navigator = MagicMock()
    navigator._navigate_to_page = AsyncMock(side_effect=_lands(session))
    # The page went to a challenge while the reader waited for cards.
    navigator._raise_if_auth_barrier = AsyncMock(
        side_effect=AuthenticationError("checkpoint")
    )
    reader = InvitationsReader(
        cast(PageSession, session), cast(PageNavigator, navigator)
    )

    with pytest.raises(PagingHaltedError):
        await reader.list_invitations("received", guard=guard)

    with pytest.raises(PagingRefusedError):
        guard.preflight("page")


async def test_a_failed_scroll_mid_walk_keeps_the_cards_read():
    session = _Session(_cards(10))

    def broken() -> None:
        raise RuntimeError("Target page, context or browser has been closed")

    session.scroll_effect = broken
    reader, _ = _reader(session)

    result = await reader.list_invitations("sent", limit=50, guard=_guard())

    assert result["pagination"]["reason"] == "error"
    assert result["pagination"]["returned"] == 10
    assert result["pagination"]["next_offset"] == 10


async def test_a_landing_off_the_invitation_list_reads_nothing():
    session = _Session(_cards(10))
    navigator = MagicMock()

    async def to_the_feed(url: str, **kwargs: Any) -> None:
        session.page.url = "https://www.linkedin.com/feed/"

    navigator._navigate_to_page = AsyncMock(side_effect=to_the_feed)
    navigator._raise_if_auth_barrier = AsyncMock()
    reader = InvitationsReader(
        cast(PageSession, session), cast(PageNavigator, navigator)
    )

    with pytest.raises(PageNotServedError):
        await reader.list_invitations("sent", guard=_guard())

    assert session.scrolls == 0


async def test_the_documented_offset_loop_reads_every_invitation_exactly_once():
    seen: list[str] = []
    offset: int | None = 0
    calls = 0
    while offset is not None:
        calls += 1
        assert calls < 20
        session = _Session(_cards(10))
        grown = iter([20, 30, 37, 37, 37])
        session.scroll_effect = lambda s=session, g=grown: s.reads.append(
            _cards(next(g, 37))
        )
        reader, _ = _reader(session)
        result = await reader.list_invitations(
            "sent", offset=offset, limit=15, guard=_guard()
        )
        seen += [r["url"] for r in result.get("references", {}).get("invitations", [])]
        offset = result["pagination"]["next_offset"]

    assert seen == [f"/in/m-{i}/" for i in range(37)]
