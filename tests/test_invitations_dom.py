"""The invitation reader against a real DOM shaped like the measured page.

The fixture is synthetic and claims only the structure documented at its top:
a list scrolling inside a nested container, separators, lazily appended batch
wrappers, one profile link target per card, and Accept, Ignore and Withdraw
controls that record any press.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
from patchright.async_api import Page, async_playwright

from linkedin_mcp_server.linkedin import invitations as invitations_module
from linkedin_mcp_server.linkedin.invitations import InvitationsReader
from linkedin_mcp_server.linkedin.navigation import PageNavigator
from linkedin_mcp_server.linkedin.session import PageSession

pytestmark = [
    pytest.mark.browser_dom,
    pytest.mark.xdist_group("browser_runtime"),
]

FIXTURE = (
    Path(__file__).parent / "fixtures" / "linkedin" / "invitation_manager.html"
).read_text()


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


async def _reader_on(
    dom_browser: Any,
    *,
    total: int,
    batch: int,
    suggestions: int = 0,
    edits: tuple[tuple[str, str], ...] = (),
) -> tuple[Page, InvitationsReader]:
    page = await dom_browser.new_page(viewport={"width": 1280, "height": 720})
    body = (
        FIXTURE.replace("__TOTAL__", str(total))
        .replace("__BATCH__", str(batch))
        .replace("__SUGGESTIONS__", str(suggestions))
    )
    for old, new in edits:
        assert body.count(old) == 1, old
        body = body.replace(old, new)
    await page.route(
        "https://www.linkedin.com/**",
        lambda route: route.fulfill(content_type="text/html", body=body),
    )
    session = PageSession(cast(Page, page))
    return page, InvitationsReader(session, PageNavigator(session))


@pytest.fixture(autouse=True)
def short_batch_timeout(monkeypatch):
    # The live figure waits eight seconds for a batch; the fixture answers in
    # 150ms, and the end of a list costs two full timeouts.
    monkeypatch.setattr(invitations_module, "_BATCH_TIMEOUT_SECONDS", 1.0)


async def _pressed(page: Page) -> str:
    return await page.evaluate("() => document.body.dataset.pressed || ''")


async def test_sent_list_is_read_to_its_end_without_pressing_anything(dom_browser):
    page, reader = await _reader_on(dom_browser, total=25, batch=10)

    result = await reader.list_invitations("sent", limit=50)

    urls = [ref["url"] for ref in result["references"]["invitations"]]
    assert urls == [f"/in/member-{i}/" for i in range(25)]
    assert result["pagination"] == {
        "offset": 0,
        "returned": 25,
        "loaded": 25,
        "next_offset": None,
        "reason": "complete",
    }
    entries = result["sections"]["invitations"].split("\n\n")
    assert len(entries) == 25
    # The note sits inside the card, and survives into its entry.
    assert "Note from member 24" in entries[24]
    assert "Sent 25 days ago" in entries[24]
    assert await _pressed(page) == ""


async def test_received_window_starts_at_the_offset_and_says_where_to_continue(
    dom_browser,
):
    page, reader = await _reader_on(dom_browser, total=60, batch=20)

    result = await reader.list_invitations("received", offset=10, limit=20)

    refs = result["references"]["invitations"]
    assert [ref["url"] for ref in refs] == [f"/in/member-{i}/" for i in range(10, 30)]
    assert refs[0]["text"] == "Member 10"
    assert refs[0]["context"] == "received invitation"
    assert result["pagination"]["reason"] == "limit"
    assert result["pagination"]["next_offset"] == 30
    assert (
        "Mutual Person 10 is a mutual connection" in result["sections"]["invitations"]
    )
    assert await _pressed(page) == ""


async def test_a_single_invitation_is_one_entry(dom_browser):
    page, reader = await _reader_on(dom_browser, total=1, batch=10)

    result = await reader.list_invitations("received")

    assert [ref["url"] for ref in result["references"]["invitations"]] == [
        "/in/member-0/"
    ]
    assert "Note from member 0" in result["sections"]["invitations"]
    assert result["pagination"]["reason"] == "complete"
    assert await _pressed(page) == ""


async def test_an_empty_list_returns_no_entries(dom_browser, monkeypatch):
    monkeypatch.setattr(invitations_module, "_FIRST_CARD_TIMEOUT_MS", 500)
    page, reader = await _reader_on(dom_browser, total=0, batch=10)

    result = await reader.list_invitations("sent")

    assert result["sections"] == {}
    assert "references" not in result
    assert result["pagination"]["returned"] == 0
    assert result["pagination"]["next_offset"] is None


# "People you may know" on the received list. Read as invitations, a caller
# "accepting" one with connect_with_person would send an invitation instead.


async def test_suggestions_on_an_empty_received_list_are_not_invitations(
    dom_browser, monkeypatch
):
    monkeypatch.setattr(invitations_module, "_FIRST_CARD_TIMEOUT_MS", 500)
    page, reader = await _reader_on(dom_browser, total=0, batch=10, suggestions=8)

    result = await reader.list_invitations("received")

    assert result["sections"] == {}
    assert "references" not in result
    assert result["pagination"]["returned"] == 0
    assert result["pagination"]["reason"] == "complete"
    assert await _pressed(page) == ""


async def test_suggestions_below_one_invitation_stay_out_of_its_entry(dom_browser):
    page, reader = await _reader_on(dom_browser, total=1, batch=10, suggestions=8)

    result = await reader.list_invitations("received")

    assert [ref["url"] for ref in result["references"]["invitations"]] == [
        "/in/member-0/"
    ]
    assert "Note from member 0" in result["sections"]["invitations"]
    assert "Suggested" not in result["sections"]["invitations"]
    assert "People you may know" not in result["sections"]["invitations"]
    assert await _pressed(page) == ""


async def test_suggestions_below_a_long_received_list_are_not_read(dom_browser):
    page, reader = await _reader_on(dom_browser, total=25, batch=10, suggestions=8)

    result = await reader.list_invitations("received", limit=50)

    urls = [ref["url"] for ref in result["references"]["invitations"]]
    assert urls == [f"/in/member-{i}/" for i in range(25)]
    assert "Suggested" not in result["sections"]["invitations"]
    assert result["pagination"]["reason"] == "complete"
    assert await _pressed(page) == ""


# The suggestion box created detached, then placed by the test.
_DETACHED_BOX = (
    "const box = document.getElementById('suggestions');",
    "const box = document.createElement('div'); window.suggestionBox = box;",
)


async def test_suggestions_after_cards_in_the_list_stay_out_of_entries(dom_browser):
    page, reader = await _reader_on(
        dom_browser,
        total=3,
        batch=10,
        suggestions=4,
        edits=(
            _DETACHED_BOX,
            (
                "append(list, Math.min(10, TOTAL));",
                "append(list, Math.min(10, TOTAL)); list.appendChild(window.suggestionBox);",
            ),
        ),
    )

    result = await reader.list_invitations("received")

    urls = [ref["url"] for ref in result["references"]["invitations"]]
    assert urls == [f"/in/member-{i}/" for i in range(3)]
    assert "Suggested" not in result["sections"]["invitations"]
    assert "People you may know" not in result["sections"]["invitations"]
    assert await _pressed(page) == ""


async def test_suggestions_sharing_a_batch_with_one_card_stay_out_of_it(dom_browser):
    page, reader = await _reader_on(
        dom_browser,
        total=11,
        batch=10,
        suggestions=4,
        edits=(
            _DETACHED_BOX,
            (
                "append(wrapper, BATCH);",
                "append(wrapper, BATCH); wrapper.appendChild(window.suggestionBox);",
            ),
        ),
    )

    result = await reader.list_invitations("received", limit=50)

    urls = [ref["url"] for ref in result["references"]["invitations"]]
    assert urls == [f"/in/member-{i}/" for i in range(11)]
    assert "Note from member 10" in result["sections"]["invitations"]
    assert "Suggested" not in result["sections"]["invitations"]
    assert await _pressed(page) == ""


@pytest.mark.parametrize(
    "edit",
    [
        ('componentkey="ConnectButtonstate:invitation:urn:li:member:${i}"', ""),
        ('<svg id="person-plus-outline-small"></svg>', ""),
    ],
    ids=["icon_only", "key_only"],
)
async def test_either_suggestion_mark_alone_is_enough(dom_browser, monkeypatch, edit):
    monkeypatch.setattr(invitations_module, "_FIRST_CARD_TIMEOUT_MS", 500)
    _, reader = await _reader_on(
        dom_browser, total=0, batch=10, suggestions=8, edits=(edit,)
    )

    result = await reader.list_invitations("received")

    assert "references" not in result
