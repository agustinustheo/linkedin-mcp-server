"""withdraw_invitation against a scripted page: every browser action recorded.

The page is a strict fake (``support/policy_trace.py``): an action nobody
scripted fails the test, and an outcome scripted but never consumed fails
``assert_clean``. So each scenario below pins not only the status but exactly
which clicks happened, and a status reached by clicking more than it should
cannot pass. No live LinkedIn is involved anywhere.
"""

from __future__ import annotations

from itertools import count
from typing import Any
from unittest.mock import patch

import pytest

from linkedin_mcp_server.core import throttle
from linkedin_mcp_server.core.exceptions import AuthenticationError, RateLimitError
from linkedin_mcp_server.core.pacing import paging_guard
from linkedin_mcp_server.linkedin.invitation_withdraw import warning_in
from linkedin_mcp_server.linkedin.invitations import same_entity
from linkedin_mcp_server.write_confirmation import PROMPTS

from .policy_scenarios import WITHDRAW_CONFIRMATION, withdraw_invitation_scenario


def _clicks(trace: dict[str, Any]) -> list[str]:
    return [e["handle"] for e in trace["events"] if e["kind"] == "handle.click"]


def _escapes(trace: dict[str, Any]) -> int:
    return sum(
        1
        for e in trace["events"]
        if e["kind"] == "keyboard.press" and e.get("key") == "Escape"
    )


def _navigations(trace: dict[str, Any]) -> int:
    return sum(1 for e in trace["events"] if e["kind"] == "navigate")


WITHDRAW = "withdraw_control_first"
CONFIRM = "withdraw_confirm_first"


async def test_found_clicked_confirmed_and_verified_gone_is_withdrawn():
    trace = await withdraw_invitation_scenario()

    result = trace["result"]
    assert result["status"] == "withdrawn"
    assert "reason" not in result
    assert result["confirmed"] is True
    assert result["username"] == "member-12"
    assert "Sent 2 months ago" in result["entry"]
    # One Withdraw, one confirmation, in that order, then a reload to verify.
    assert _clicks(trace) == [WITHDRAW, CONFIRM]
    assert _navigations(trace) == 2


async def test_a_member_beyond_the_first_batch_is_reached_by_scrolling():
    # Member 12 renders only after the list scrolls, as on a later page.
    trace = await withdraw_invitation_scenario(
        find_batches=[list(range(10)), list(range(10)), list(range(14))],
    )

    events = trace["events"]
    marked = next(
        i for i, e in enumerate(events) if e.get("operation") == "withdraw_control"
    )
    scrolls_before = [
        e
        for e in events[:marked]
        if e.get("operation") == "invitation_scroll_last_card"
    ]
    assert len(scrolls_before) == 2
    assert trace["result"]["status"] == "withdrawn"


async def test_a_list_that_ends_without_the_member_is_not_found_and_clicks_nothing():
    trace = await withdraw_invitation_scenario(
        "not_found",
        find_batches=[[0, 1, 2], [0, 1, 2], [0, 1, 2]],
        stop_after="find",
    )

    result = trace["result"]
    assert result["status"] == "not_found"
    assert "3 listed" in result["reason"]
    assert result["confirmed"] is False
    assert _clicks(trace) == []
    assert not any(e.get("operation") == "withdraw_control" for e in trace["events"])


@pytest.mark.parametrize(
    ("dialog", "status"),
    [
        (
            {
                **WITHDRAW_CONFIRMATION,
                "text": "You've reached the weekly invitation limit.\nGot it\nOK",
            },
            "rate_limited",
        ),
        ({**WITHDRAW_CONFIRMATION, "premium": 1}, "rate_limited"),
        ({**WITHDRAW_CONFIRMATION, "frames": 1}, "checkpoint"),
        (
            {
                **WITHDRAW_CONFIRMATION,
                "text": "We've detected unusual activity.\nCancel\nContinue",
            },
            "checkpoint",
        ),
    ],
    ids=["limit text", "premium upsell", "captcha frame", "unusual activity"],
)
async def test_a_warning_dialog_stops_before_the_confirmation(dialog, status):
    trace = await withdraw_invitation_scenario(
        status, dialog=dialog, stop_after="dialog"
    )

    result = trace["result"]
    assert result["status"] == status
    assert "nothing was confirmed" in result["reason"]
    assert result["confirmed"] is False
    # Withdraw only; the dialog is closed with Escape, never a button.
    assert _clicks(trace) == [WITHDRAW]
    assert _escapes(trace) == 1
    assert _navigations(trace) == 1


@pytest.mark.parametrize(
    ("dialog", "reason"),
    [
        ({**WITHDRAW_CONFIRMATION, "buttons": 1}, "fewer than two"),
        ({**WITHDRAW_CONFIRMATION, "fields": 1}, "asks for input"),
        ({"dialogs": 2, "lang": "en"}, "found 2"),
    ],
    ids=["one button", "text field", "two dialogs"],
)
async def test_an_unexpected_dialog_is_an_error_and_never_confirmed(dialog, reason):
    trace = await withdraw_invitation_scenario(
        "error", dialog=dialog, stop_after="dialog"
    )

    assert trace["result"]["status"] == "error"
    assert reason in trace["result"]["reason"]
    assert _clicks(trace) == [WITHDRAW]


async def test_a_checkpoint_after_the_withdraw_click_halts_without_confirming():
    # Rate-limit checks 1-3 belong to the walk; the fourth follows the click.
    trace = await withdraw_invitation_scenario(
        "checkpoint_after_click",
        barrier=AuthenticationError("checkpoint"),
        barrier_on_check=4,
        stop_after="click",
    )

    result = trace["result"]
    assert result["status"] == "checkpoint"
    assert _clicks(trace) == [WITHDRAW]
    assert paging_guard().is_halted()


async def test_a_rate_limit_page_after_the_click_stops_without_confirming():
    trace = await withdraw_invitation_scenario(
        "rate_limited_after_click",
        barrier=RateLimitError("slow down", suggested_wait_time=60),
        barrier_on_check=4,
        stop_after="click",
    )

    assert trace["result"]["status"] == "rate_limited"
    assert _clicks(trace) == [WITHDRAW]
    with pytest.raises(Exception, match="pausing LinkedIn"):
        paging_guard().check_pause()


async def test_a_429_during_the_walk_is_rate_limited_and_clicks_nothing():
    # The call and the walk each note the record first; every later look
    # sees a 429 the page received in between.
    counts = count()

    def throttled() -> int:
        return 0 if next(counts) < 2 else 1

    with patch.object(throttle, "throttled_count", throttled):
        trace = await withdraw_invitation_scenario(
            "throttled_walk",
            find_batches=[list(range(10))],
            stop_after="find",
        )

    assert trace["result"]["status"] == "rate_limited"
    assert _clicks(trace) == []


async def test_no_confirmation_dialog_is_an_error_without_a_second_click():
    trace = await withdraw_invitation_scenario(
        "no_dialog", dialog_appears=False, stop_after="dialog"
    )

    result = trace["result"]
    assert result["status"] == "error"
    assert "no confirmation dialog" in result["reason"]
    assert _clicks(trace) == [WITHDRAW]


async def test_a_dialog_that_stays_open_after_confirming_is_not_clicked_again():
    trace = await withdraw_invitation_scenario(
        "dialog_stays_open", dialog_closes=False, stop_after="confirm"
    )

    result = trace["result"]
    assert result["status"] == "error"
    assert result["confirmed"] is True
    assert _clicks(trace) == [WITHDRAW, CONFIRM]
    assert _escapes(trace) == 1
    assert _navigations(trace) == 1


async def test_an_invitation_still_listed_after_the_reload_is_an_error_not_a_retry():
    trace = await withdraw_invitation_scenario(
        "still_listed",
        verify_batches=[list(range(10)), list(range(14))],
    )

    result = trace["result"]
    assert result["status"] == "error"
    assert "still listed" in result["reason"]
    assert result["confirmed"] is True
    assert _clicks(trace) == [WITHDRAW, CONFIRM]


async def test_dry_run_finds_the_control_and_clicks_nothing():
    trace = await withdraw_invitation_scenario(
        "dry_run", dry_run=True, stop_after="mark"
    )

    result = trace["result"]
    assert result["status"] == "dry_run"
    assert result["control"] == {
        "tag": "a",
        "path": "/mynetwork/invitation-manager/sent/",
    }
    assert _clicks(trace) == []


@pytest.mark.parametrize("state", ["ambiguous", "linked_other", "no_control"])
async def test_a_card_without_one_clear_control_clicks_nothing(state):
    trace = await withdraw_invitation_scenario(
        state, control={"state": state}, stop_after="mark"
    )

    assert trace["result"]["status"] == "error"
    assert "Nothing was clicked" in trace["result"]["reason"]
    assert _clicks(trace) == []


def test_profile_keys_match_across_case_and_encoding():
    assert same_entity("/in/Jane-Doe/", "/in/jane-doe/")
    assert same_entity("/in/j%C3%A9r%C3%B4me/", "/in/jérôme/")
    assert not same_entity("/in/jane-doe/", "/in/jane-doe-2/")


def test_warning_phrases_apply_only_to_a_language_with_a_table():
    assert warning_in("You've reached the weekly invitation limit", "en-US") == (
        "rate_limited"
    )
    assert warning_in("unusual activity and a weekly limit", "en") == "checkpoint"
    assert warning_in(str(WITHDRAW_CONFIRMATION["text"]), "en") is None
    # No table for German: the structural checks alone decide there.
    assert warning_in("weekly invitation limit", "de") is None
    # A page naming no language is held to every table.
    assert warning_in("weekly invitation limit", "") == "rate_limited"


def test_the_user_is_asked_before_a_withdrawal_but_not_a_dry_run():
    prompt = PROMPTS["withdraw_invitation"]
    asked = prompt({"profile_url": "https://www.linkedin.com/in/jane-doe/"})
    assert asked is not None and '"jane-doe"' in asked
    assert prompt({"profile_url": "jane-doe", "dry_run": True}) is None


@pytest.mark.parametrize(
    ("pause", "status"),
    [("note_barrier", "checkpoint"), ("note_throttled", "rate_limited")],
)
async def test_a_paused_guard_answers_before_the_browser(pause, status):
    from unittest.mock import AsyncMock, MagicMock

    from fastmcp import FastMCP
    from fastmcp.tools import FunctionTool

    from linkedin_mcp_server.tools import invitation as invitation_tools

    guard = paging_guard()
    if pause == "note_barrier":
        guard.note_barrier("a checkpoint")
    else:
        guard.note_throttled(60)
    mcp = FastMCP("test")
    invitation_tools.register_invitation_tools(mcp)
    tool = await mcp.get_tool("withdraw_invitation")
    assert isinstance(tool, FunctionTool)
    ready = AsyncMock()
    context = MagicMock()
    context.report_progress = AsyncMock()

    with patch.object(invitation_tools, "get_ready_extractor", ready):
        result = await tool.fn(context, "https://www.linkedin.com/in/jane-doe/?x=1")

    assert result["status"] == status
    assert result["profile_url"] == "https://www.linkedin.com/in/jane-doe/"
    assert "Nothing was opened" in result["reason"]
    ready.assert_not_awaited()
