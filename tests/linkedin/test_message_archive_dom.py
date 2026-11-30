"""The message archive reader against a page that fetches its own payloads.

The page is synthetic (see its fixture); the GraphQL answers are built from
the measured payload shapes in tests/linkedin/support/message_payloads.py.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, cast

import pytest
from patchright.async_api import Page, Route, async_playwright

from linkedin_mcp_server.linkedin import message_archive as archive_module
from linkedin_mcp_server.linkedin.message_archive import MessageArchiveReader
from linkedin_mcp_server.linkedin.navigation import PageNavigator
from linkedin_mcp_server.linkedin.session import PageSession
from .support.message_payloads import (
    ME,
    conversation,
    conversations_payload,
    member,
    message,
    messages_payload,
)

pytestmark = [
    pytest.mark.browser_dom,
    pytest.mark.xdist_group("browser_runtime"),
]

FIXTURE = (
    Path(__file__).parent.parent / "fixtures" / "linkedin" / "messaging.html"
).read_text()
ADA = member("ada-l", "Ada", "Lovelace")
NOW = 1_760_000_000_000


@pytest.fixture
async def dom_browser():
    async with async_playwright() as p:
        try:
            browser = await p.chromium.launch(channel="chromium", headless=True)
        except Exception as exc:  # browser binary missing
            pytest.skip(f"chromium unavailable: {exc}")
        try:
            yield browser
        finally:
            await browser.close()


@pytest.fixture(autouse=True)
def short_waits(monkeypatch):
    monkeypatch.setattr(archive_module, "_BATCH_TIMEOUT_SECONDS", 1.0)
    monkeypatch.setattr(archive_module, "_FIRST_PAYLOAD_TIMEOUT_SECONDS", 5.0)


def _thread_id(i: int) -> str:
    return f"2-VGhyZWFk{i:04d}QUJDREVGR0hJSktMTU5PUA=="


def _site(conversations: int, messages: dict[str, int]) -> dict[str, Any]:
    convos = [
        conversation(
            _thread_id(i),
            [member(f"person-{i}", "Person", str(i))],
            categories=["ARCHIVE"] if i % 5 == 4 else ["INBOX", "PRIMARY_INBOX"],
            last=NOW - i * 60_000,
            read=i != 3,
        )
        for i in range(conversations)
    ]
    history = {
        thread: [
            message(
                f"{thread[-8:]}-{n}",
                thread,
                ME if n % 2 else ADA,
                f"message {n}",
                NOW - (count - n) * 1000,
            )
            for n in range(count)
        ]
        for thread, count in messages.items()
    }
    return {"conversations": convos, "messages": history, "queries": []}


async def _reader_on(
    dom_browser: Any, site: dict[str, Any]
) -> tuple[Page, MessageArchiveReader]:
    page = await dom_browser.new_page(viewport={"width": 1280, "height": 720})

    async def serve(route: Route) -> None:
        url = route.request.url
        if "/voyagerMessagingGraphQL/graphql" not in url:
            await route.fulfill(content_type="text/html", body=FIXTURE)
            return
        query = re.search(r"queryId=(\w+)\.", url)
        page_match = re.search(r"page:(\d+)", url)
        assert page_match is not None
        page_no = int(page_match.group(1))
        site["queries"].append(query.group(1) if query else "")
        if query and query.group(1) == "messengerConversations":
            batch = site["conversations"][page_no * 20 : (page_no + 1) * 20]
            body = conversations_payload(batch)
        else:
            thread_match = re.search(r"thread:([^,)]+)", url)
            assert thread_match is not None
            thread = thread_match.group(1)
            newest_first = list(reversed(site["messages"].get(thread, [])))
            body = messages_payload(newest_first[page_no * 10 : (page_no + 1) * 10])
        await route.fulfill(content_type="application/json", body=json.dumps(body))

    await page.route("https://www.linkedin.com/**", serve)
    session = PageSession(cast(Page, page))
    return page, MessageArchiveReader(session, PageNavigator(session))


async def _pressed(page: Page) -> str:
    return await page.evaluate("() => document.body.dataset.pressed || ''")


async def test_the_whole_conversation_list_is_read_by_scrolling_only(dom_browser):
    site = _site(45, {})
    page, reader = await _reader_on(dom_browser, site)

    result = await reader.list_conversations(limit=100)

    listed = result["conversations"]
    assert [c["thread_id"] for c in listed] == [_thread_id(i) for i in range(45)]
    assert result["pagination"]["reason"] == "complete"
    assert result["pagination"]["returned"] == 45
    assert listed[3]["read"] is False
    assert listed[4]["folder"] == "ARCHIVE"
    assert listed[0]["participants"][1] == {
        "name": "Person 0",
        "url": "https://www.linkedin.com/in/person-0",
    }
    assert set(site["queries"]) == {"messengerConversations"}
    assert page.url.endswith("/messaging/compose/")
    assert await _pressed(page) == ""


async def test_the_list_stops_at_the_limit(dom_browser):
    page, reader = await _reader_on(dom_browser, _site(45, {}))

    result = await reader.list_conversations(limit=25)

    assert result["pagination"]["reason"] == "limit"
    assert result["pagination"]["returned"] == 25
    assert len(result["conversations"]) == 25
    assert await _pressed(page) == ""


async def test_a_conversation_is_read_back_to_its_first_message(dom_browser):
    thread = _thread_id(4)
    page, reader = await _reader_on(dom_browser, _site(10, {thread: 35}))

    result = await reader.read_conversation(thread)

    rows = result["rows"]
    assert result["pagination"]["reason"] == "complete"
    assert [row["CONTENT"] for row in rows] == [
        f"message {n}" for n in range(34, -1, -1)
    ]
    assert {row["CONVERSATION ID"] for row in rows} == {thread}
    assert {row["FOLDER"] for row in rows} == {"ARCHIVE"}
    assert rows[1]["FROM"] == "Self Member"
    assert rows[1]["TO"] == "Person 4"
    assert rows[1]["RECIPIENT PROFILE URLS"] == "https://www.linkedin.com/in/person-4"
    assert await _pressed(page) == ""


async def test_a_short_conversation_needs_no_scroll_beyond_the_end_check(dom_browser):
    thread = _thread_id(0)
    _, reader = await _reader_on(dom_browser, _site(3, {thread: 4}))

    result = await reader.read_conversation(thread)

    assert result["pagination"]["messages"] == 4
    assert result["pagination"]["reason"] == "complete"


async def test_a_malformed_thread_id_loads_nothing(dom_browser):
    page, reader = await _reader_on(dom_browser, _site(3, {}))

    with pytest.raises(ValueError):
        await reader.read_conversation("../../feed")

    assert page.url == "about:blank"


async def test_a_spent_scroll_budget_stops_the_walk_and_keeps_what_was_read(
    dom_browser, monkeypatch
):
    from linkedin_mcp_server.core import pacing

    monkeypatch.setitem(pacing.BUDGETS, "scroll", ((1, 3600),))
    page, reader = await _reader_on(dom_browser, _site(45, {}))

    result = await reader.list_conversations(limit=100)

    assert result["pagination"]["reason"] == "budget"
    assert result["pagination"]["scrolls"] == 1
    assert result["pagination"]["returned"] == 40
    assert result["section_errors"]["messages"]["error_type"] == "paging_budget"
    assert await _pressed(page) == ""
