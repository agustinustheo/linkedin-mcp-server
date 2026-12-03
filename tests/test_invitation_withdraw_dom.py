"""withdraw_invitation's page scripts against a real DOM, never LinkedIn.

The sent list is the synthetic fixture the reader's DOM tests use, whose cards
carry a Withdraw anchor linking back to the sent page (the measured shape).
Here that anchor opens a confirmation dialog: a dismiss, Cancel and the
primary Withdraw, as LinkedIn's does. Confirming removes the card and
remembers it in ``localStorage``, so the verifying reload renders the list
without it. Every press is logged in ``localStorage`` to survive that reload.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
from patchright.async_api import Page, async_playwright

from linkedin_mcp_server.linkedin import invitation_withdraw as withdraw_module
from linkedin_mcp_server.linkedin import invitations as invitations_module
from linkedin_mcp_server.linkedin.invitation_withdraw import InvitationWithdrawer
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

# Skip cards already withdrawn, so a reload lists the remaining ones.
_SKIP_WITHDRAWN = (
    "      for (let n = 0; n < count && rendered < TOTAL; n++) {",
    "      for (let n = 0; n < count && rendered < TOTAL; n++) {\n"
    "        if (localStorage.getItem(`gone-${rendered}`)) { rendered++; n--; continue; }",
)

_DIALOG = r"""
    // Kept in localStorage, so the presses survive the verifying reload.
    const log = (what) =>
      localStorage.setItem('pressed', (localStorage.getItem('pressed') || '') + what + ';');
    const openDialog = (cardEl, mode) => {
      const d = document.createElement('div');
      d.setAttribute('role', 'dialog');
      const body = mode === 'captcha'
        ? '<iframe title="challenge"></iframe>'
        : mode === 'limit'
          ? "<p>You've reached the weekly invitation limit</p>"
          : '<p>If you withdraw now, you will not be able to resend for up to 3 weeks.</p>';
      d.innerHTML = `<h2>Withdraw invitation</h2>${body}
        <button type="button">Dismiss</button>
        <button type="button">Cancel</button>
        <button type="button">Withdraw</button>`;
      const [dismiss, cancel, confirm] = d.querySelectorAll('button');
      for (const b of [dismiss, cancel]) b.addEventListener('click', () => {
        log(b.textContent); d.remove();
      });
      d.addEventListener('keydown', (e) => { if (e.key === 'Escape') d.remove(); });
      document.addEventListener('keydown', (e) => { if (e.key === 'Escape') d.remove(); });
      confirm.addEventListener('click', () => {
        log('Confirm');
        // 'sticky': LinkedIn took the click but kept the invitation.
        if (MODE !== 'sticky') {
          localStorage.setItem(`gone-${cardEl.getAttribute('componentkey').slice(5)}`, '1');
          cardEl.remove();
        }
        d.remove();
      });
      document.body.appendChild(d);
    };
    document.addEventListener('click', (event) => {
      const a = event.target.closest('a');
      if (!a || a.textContent !== 'Withdraw') return;
      log('Withdraw');
      if (MODE === 'nodialog') return;
      openDialog(a.closest('.card'), MODE);
    });
    observer.observe(document.getElementById('sentinel'));"""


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
    monkeypatch.setattr(invitations_module, "_BATCH_TIMEOUT_SECONDS", 1.0)
    monkeypatch.setattr(withdraw_module, "_SETTLE_SECONDS", 0.1)
    monkeypatch.setattr(withdraw_module, "_DIALOG_TIMEOUT_MS", 1500)


async def _withdrawer_on(
    dom_browser: Any, *, total: int, mode: str = "confirm"
) -> tuple[Page, InvitationWithdrawer]:
    page = await dom_browser.new_page(viewport={"width": 1280, "height": 720})
    body = (
        FIXTURE.replace("__TOTAL__", str(total))
        .replace("__BATCH__", "10")
        .replace("__SUGGESTIONS__", "0")
        .replace("const SENT = ", f"const MODE = {mode!r};\n    const SENT = ")
        .replace(_SKIP_WITHDRAWN[0], _SKIP_WITHDRAWN[1])
        .replace("    observer.observe(document.getElementById('sentinel'));", _DIALOG)
    )
    # The fixture's own handler cancels the anchor's navigation and records it.
    await page.route(
        "https://www.linkedin.com/**",
        lambda route: route.fulfill(content_type="text/html", body=body),
    )
    session = PageSession(cast(Page, page))
    navigator = PageNavigator(session)
    return page, InvitationWithdrawer(
        session, navigator, InvitationsReader(session, navigator)
    )


async def _pressed(page: Page) -> str:
    return await page.evaluate("() => localStorage.getItem('pressed') || ''")


async def test_a_card_on_a_later_batch_is_withdrawn_and_verified(dom_browser):
    page, withdrawer = await _withdrawer_on(dom_browser, total=25)

    result = await withdrawer.withdraw("https://www.linkedin.com/in/member-17/")

    assert result["status"] == "withdrawn", result
    assert result["control"]["tag"] == "a"
    assert "Member 17" in result["entry"]
    # The card's own anchor, then the dialog's last button; nothing else.
    assert await _pressed(page) == "Withdraw;Confirm;"


async def test_dry_run_marks_the_card_s_own_anchor_and_presses_nothing(dom_browser):
    page, withdrawer = await _withdrawer_on(dom_browser, total=12)

    result = await withdrawer.withdraw("member-3", dry_run=True)

    assert result["status"] == "dry_run"
    marked = await page.evaluate(
        """() => [...document.querySelectorAll('[data-linkedin-mcp-withdraw]')]
              .map((a) => a.closest('.card').getAttribute('componentkey'))"""
    )
    assert marked == ["card-3"]
    assert await _pressed(page) == ""


async def test_a_single_invitation_marks_its_withdraw_not_the_tabs(dom_browser):
    # With one card, the card's ancestors reach the Received and Sent tabs,
    # which link the invitation manager too; the nearest control wins.
    page, withdrawer = await _withdrawer_on(dom_browser, total=1)

    result = await withdrawer.withdraw("member-0", dry_run=True)

    assert result["status"] == "dry_run", result
    assert (
        await page.evaluate(
            "() => document.querySelector('[data-linkedin-mcp-withdraw]').textContent"
        )
        == "Withdraw"
    )


@pytest.mark.parametrize(
    ("mode", "status"), [("captcha", "checkpoint"), ("limit", "rate_limited")]
)
async def test_a_warning_dialog_is_closed_and_never_confirmed(
    dom_browser, mode, status
):
    page, withdrawer = await _withdrawer_on(dom_browser, total=5, mode=mode)

    result = await withdrawer.withdraw("member-2")

    assert result["status"] == status
    assert "Confirm" not in await _pressed(page)
    assert await page.locator('[role="dialog"]').count() == 0


async def test_still_listed_after_the_reload_is_an_error_without_a_retry(dom_browser):
    page, withdrawer = await _withdrawer_on(dom_browser, total=5, mode="sticky")

    result = await withdrawer.withdraw("member-2")

    assert result["status"] == "error"
    assert "still listed" in result["reason"]
    assert result["confirmed"] is True
    assert await _pressed(page) == "Withdraw;Confirm;"


async def test_no_dialog_is_an_error_after_one_press(dom_browser):
    page, withdrawer = await _withdrawer_on(dom_browser, total=5, mode="nodialog")

    result = await withdrawer.withdraw("member-2")

    assert result["status"] == "error"
    assert await _pressed(page) == "Withdraw;"


async def test_an_unknown_member_is_not_found_and_nothing_is_pressed(dom_browser):
    page, withdrawer = await _withdrawer_on(dom_browser, total=5)

    result = await withdrawer.withdraw("someone-else")

    assert result["status"] == "not_found"
    assert await _pressed(page) == ""
