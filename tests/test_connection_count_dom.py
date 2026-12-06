"""The connection-count reader against the measured connections page.

The fixtures are real markup of /mynetwork/invite-connect/connections/,
trimmed and stripped of personal data (see the note at their top). Every
control on the page records a press, so a read that clicked would fail.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
from patchright.async_api import Page, async_playwright

from linkedin_mcp_server.core.pacing import PageNotServedError
from linkedin_mcp_server.linkedin import connection_count as module
from linkedin_mcp_server.linkedin.connection_count import (
    CONNECTIONS_URL,
    ConnectionCountReader,
)
from linkedin_mcp_server.linkedin.navigation import PageNavigator
from linkedin_mcp_server.linkedin.session import PageSession

pytestmark = [
    pytest.mark.browser_dom,
    pytest.mark.xdist_group("browser_runtime"),
]

FIXTURES = Path(__file__).parent / "fixtures" / "linkedin"
PAGE = (FIXTURES / "connections_page.html").read_text()
NO_HEADER = (FIXTURES / "connections_page_no_header.html").read_text()

# Records any click on the page, so a test can prove none happened.
_RECORD_PRESSES = """
<script>
document.addEventListener('click', (e) => {
  document.body.dataset.pressed = (document.body.dataset.pressed || '') + 'x';
}, true);
</script>
"""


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
def short_header_timeout(monkeypatch):
    # The live wait is ten seconds; a fixture without a header would spend it.
    monkeypatch.setattr(module, "_HEADER_TIMEOUT_MS", 500)


async def _reader_on(dom_browser: Any, body: str) -> tuple[Page, ConnectionCountReader]:
    page = await dom_browser.new_page()
    body = body.replace("</body>", _RECORD_PRESSES + "</body>")
    await page.route(
        "https://www.linkedin.com/**",
        lambda route: route.fulfill(content_type="text/html", body=body),
    )
    session = PageSession(cast(Page, page))
    return page, ConnectionCountReader(session, PageNavigator(session))


@pytest.mark.parametrize(
    ("header", "expected", "raw"),
    [
        # As measured: React splits the number and the word with a comment.
        ("923<!-- --> connections", 923, "923 connections"),
        ("1,234<!-- --> connections", 1234, "1,234 connections"),
        ("12.345<!-- --> Kontakte", 12345, "12.345 Kontakte"),
        ("1\u00a0234<!-- --> relations", 1234, "1 234 relations"),
        ("1\u202f234<!-- --> relations", 1234, "1 234 relations"),
        ("1<!-- --> connection", 1, "1 connection"),
    ],
)
async def test_the_header_count_is_read_whatever_groups_its_digits(
    dom_browser, header, expected, raw
):
    page, reader = await _reader_on(dom_browser, PAGE.replace("{{HEADER}}", header))

    result = await reader.get_connection_count()

    assert result == {
        "connections": expected,
        "raw": raw,
        "source_url": CONNECTIONS_URL,
    }
    assert await page.evaluate("() => document.body.dataset.pressed || ''") == ""


async def test_a_page_without_the_header_returns_no_number(dom_browser):
    page, reader = await _reader_on(dom_browser, NO_HEADER)

    with pytest.raises(PageNotServedError, match="header was not found"):
        await reader.get_connection_count()
    assert await page.evaluate("() => document.body.dataset.pressed || ''") == ""


async def test_a_lower_bound_is_not_reported_as_the_count(dom_browser):
    _, reader = await _reader_on(
        dom_browser, PAGE.replace("{{HEADER}}", "500+<!-- --> connections")
    )

    with pytest.raises(PageNotServedError, match="header was not found"):
        await reader.get_connection_count()


async def test_the_header_is_found_without_its_component_key(dom_browser):
    # If LinkedIn renames the component, a numbered heading in main still
    # identifies the header.
    body = PAGE.replace("{{HEADER}}", "2,048<!-- --> connections").replace(
        "ConnectionsPage_ConnectionsListHeader", "SomethingElse"
    )
    _, reader = await _reader_on(dom_browser, body)

    result = await reader.get_connection_count()

    assert result["connections"] == 2048
