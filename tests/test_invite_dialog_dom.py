"""Invite-dialog submission against a real DOM with a chat overlay open.

Measured on LinkedIn in September 2026: after a message send, LinkedIn keeps
the conversation open as an overlay dialog on later pages, including the
custom-invite deeplink, so two dialogs are open when the invite renders.
"""

from __future__ import annotations

from typing import Any, cast
from unittest.mock import patch

import pytest
from patchright.async_api import Page, async_playwright

from linkedin_mcp_server.core.exceptions import OffLinkedInLandingError
import linkedin_mcp_server.linkedin.connection_actions as ca
from linkedin_mcp_server.linkedin.connection_actions import ConnectionActions
from linkedin_mcp_server.linkedin.navigation import PageNavigator
from linkedin_mcp_server.linkedin.session import PageSession

pytestmark = [
    pytest.mark.browser_dom,
    pytest.mark.xdist_group("browser_runtime"),
]

INVITE_DIALOG = """
  <div role="dialog" id="invite">
    <h2>Add a note to your invitation?</h2>
    <button onclick="document.body.dataset.invite = 'note';
      const note = document.createElement('textarea');
      note.style.display = 'block';
      document.getElementById('invite').insertBefore(note, this);
      this.nextElementSibling.textContent = 'Send'">Add a note</button>
    <button onclick="document.body.dataset.invite = 'sent';
      const note = document.querySelector('#invite textarea');
      document.body.dataset.note = note ? note.value : '';
      document.getElementById('invite').remove()">Send without a note</button>
  </div>
"""

CHAT_OVERLAY = """
  <div role="dialog" id="chat">
    <form class="msg-form">
      <div role="textbox" contenteditable="true"
           style="display:block;width:200px;height:30px"></div>
      <button type="submit" disabled>Send</button>
      <button type="button" class="msg-form__send-toggle"
        onclick="document.body.dataset.chat = 'clicked'">Open send options</button>
    </form>
  </div>
"""


@pytest.fixture
async def dom_page():
    async with async_playwright() as p:
        try:
            browser = await p.chromium.launch(channel="chromium", headless=True)
            page = await browser.new_page()
        except Exception as exc:  # browser binary missing
            pytest.skip(f"chromium unavailable: {exc}")
        try:
            # On a LinkedIn address, because the reads refuse any other
            # page, and `set_content` keeps the address it replaces.
            await page.route(
                "https://www.linkedin.com/**",
                lambda route: route.fulfill(content_type="text/html", body=""),
            )
            await page.goto(
                "https://www.linkedin.com/preload/custom-invite/?vanityName=testuser"
            )
            yield page
        finally:
            await browser.close()


def _actions(page) -> ConnectionActions:
    async def unreachable(_username: str) -> dict[str, Any]:
        raise AssertionError("the dialog cases never read a profile")

    session = PageSession(cast(Page, page))
    return ConnectionActions(session, PageNavigator(session), unreachable)


@pytest.mark.parametrize(
    "body", [INVITE_DIALOG + CHAT_OVERLAY, CHAT_OVERLAY + INVITE_DIALOG]
)
async def test_invite_is_sent_past_an_open_chat_overlay(dom_page, body):
    await dom_page.set_content(f"<!DOCTYPE html><html><body>{body}</body></html>")

    submitted, note_sent, note_limit = await _actions(dom_page)._submit_invite_dialog(
        None
    )

    assert (submitted, note_sent, note_limit) == (True, False, None)
    assert await dom_page.evaluate("document.body.dataset.invite") == "sent"
    assert await dom_page.evaluate("document.body.dataset.chat") is None


async def test_chat_overlay_alone_is_not_an_invite_dialog(dom_page, monkeypatch):
    monkeypatch.setattr(ca, "_DIALOG_OPEN_TIMEOUT_MS", 200)
    await dom_page.set_content(
        f"<!DOCTYPE html><html><body>{CHAT_OVERLAY}</body></html>"
    )

    submitted, _, _ = await _actions(dom_page)._submit_invite_dialog(None)

    assert submitted is False
    assert await dom_page.evaluate("document.body.dataset.chat") is None


async def test_invite_note_is_sent_past_an_open_chat_overlay(dom_page):
    await dom_page.set_content(
        f"<!DOCTYPE html><html><body>{INVITE_DIALOG}{CHAT_OVERLAY}</body></html>"
    )

    submitted, note_sent, note_limit = await _actions(dom_page)._submit_invite_dialog(
        "Hello"
    )

    assert (submitted, note_sent, note_limit) == (True, True, None)
    assert await dom_page.evaluate("document.body.dataset.invite") == "sent"
    assert await dom_page.evaluate("document.body.dataset.note") == "Hello"
    assert await dom_page.evaluate("document.body.dataset.chat") is None


PORTAL_URL = "https://portal.invalid/interstitial"

UPSELL_DIALOG = """
  <div role="dialog" id="upsell">
    <p>You're out of free custom notes.</p>
    <a href="https://www.linkedin.com/premium/products/">Try Premium</a>
  </div>
"""

#: Closes an open dialog on Escape, the way LinkedIn's dialogs do. A page
#: script, so it runs in the page's world and sees the real key event.
CLOSES_ON_ESCAPE = """
  <script>
    document.addEventListener('keydown', event => {
      if (event.key !== 'Escape') return;
      document.body.dataset.escaped = 'true';
      document.querySelectorAll('[role="dialog"]').forEach(d => d.remove());
    });
  </script>
"""

#: A portal that records any key it is sent.
RECORDS_KEYS = """<!DOCTYPE html><html><body><p>Portal</p>
  <script>
    document.addEventListener('keydown', event => {
      document.body.dataset.foreignKey = event.key;
    });
  </script>
</body></html>"""


async def test_escape_is_not_sent_to_a_portal_that_replaced_the_page(dom_page):
    """The upsell was read on LinkedIn; the page left before the dismissal.

    The review's case: the guarded snapshot answers LinkedIn's own text, a
    navigation to a portal completes before the caller acts on it, and the
    Escape meant to close LinkedIn's dialog would run the portal's handlers.
    """
    await dom_page.set_content(
        f"<!DOCTYPE html><html><body>{UPSELL_DIALOG}{CLOSES_ON_ESCAPE}</body></html>"
    )
    await dom_page.route(
        "https://portal.invalid/**",
        lambda route: route.fulfill(content_type="text/html", body=RECORDS_KEYS),
    )
    actions = _actions(dom_page)
    read_on_linkedin = actions._get_premium_upsell_message
    answers: list[str | None] = []

    async def read_then_leave(*args: Any, **kwargs: Any) -> str | None:
        answer = await read_on_linkedin(*args, **kwargs)
        answers.append(answer)
        await dom_page.goto(PORTAL_URL)
        return answer

    with (
        patch.object(actions, "_get_premium_upsell_message", read_then_leave),
        pytest.raises(OffLinkedInLandingError, match="https://portal.invalid"),
    ):
        await actions._probe_invite_note_limit()

    assert answers and answers[0] is not None and "custom notes" in answers[0]
    assert dom_page.url == PORTAL_URL
    assert await dom_page.evaluate("document.body.dataset.foreignKey") is None


async def test_escape_still_closes_linkedins_dialog(dom_page):
    await dom_page.set_content(
        f"<!DOCTYPE html><html><body>{UPSELL_DIALOG}{CLOSES_ON_ESCAPE}</body></html>"
    )

    message = await _actions(dom_page)._probe_invite_note_limit()

    assert message is not None and "custom notes" in message
    assert await dom_page.evaluate("document.body.dataset.escaped") == "true"
    assert await dom_page.locator('[role="dialog"]').count() == 0


#: A dialog whose own handler closes it, with focus on a field inside it and a
#: body that can take focus, so a press that refocuses the body misses it.
FOCUSED_DIALOG_ON_A_FOCUSABLE_BODY = """<!DOCTYPE html><html>
<body tabindex="-1">
  <div role="dialog" id="upsell">
    <p>You're out of free custom notes.</p>
    <a href="https://www.linkedin.com/premium/products/">Try Premium</a>
    <input id="inside">
  </div>
  <script>
    const dialog = document.getElementById('upsell');
    dialog.addEventListener('keydown', event => {
      if (event.key === 'Escape') dialog.remove();
    });
    document.getElementById('inside').focus();
  </script>
</body></html>"""


async def test_escape_reaches_the_dialog_that_has_focus(dom_page):
    """Pressed where focus is, not on the body, which would take it away."""
    await dom_page.set_content(FOCUSED_DIALOG_ON_A_FOCUSABLE_BODY)

    message = await _actions(dom_page)._probe_invite_note_limit()

    assert message is not None and "custom notes" in message
    assert await dom_page.locator('[role="dialog"]').count() == 0


# Variants of the invite dialog's structure. Labels are irrelevant to the
# scan; the cases differ only in where the buttons sit and when they mount.

#: The dismiss control last in the markup but drawn in the header, the way
#: a positioned close button often is. Its click records "dismissed".
DISMISS_LAST_IN_MARKUP = """
  <div role="dialog" id="invite" style="position:relative;padding:40px 16px 16px">
    <h2>Add a note to your invitation?</h2>
    <p>Personalize your invitation.</p>
    <div class="footer">
      <button onclick="document.body.dataset.invite = 'note'">Add a note</button>
      <button onclick="document.body.dataset.invite = 'sent';
        document.getElementById('invite').remove()">Send without a note</button>
    </div>
    <button aria-label="x" style="position:absolute;top:4px;right:4px"
      onclick="document.body.dataset.invite = 'dismissed';
        document.getElementById('invite').remove()"><svg width="16" height="16"></svg></button>
  </div>
"""

#: A native <dialog open> without a role: its buttons must still be found.
NATIVE_DIALOG = """
  <dialog open id="invite">
    <h2>Add a note to your invitation?</h2>
    <p>Personalize your invitation.</p>
    <button onclick="document.body.dataset.invite = 'note'">Add a note</button>
    <button onclick="document.body.dataset.invite = 'sent';
      document.getElementById('invite').remove()">Send without a note</button>
  </dialog>
"""

#: Send disabled until a field LinkedIn asks for (an email) is filled.
DISABLED_SEND = """
  <div role="dialog" id="invite">
    <h2>How do you know Test User?</h2>
    <input type="email">
    <div>
      <button onclick="document.body.dataset.invite = 'back'">Back</button>
      <button disabled onclick="document.body.dataset.invite = 'sent'">Send</button>
    </div>
  </div>
"""

#: The dialog shell first, its footer half a second later.
LATE_FOOTER = """
  <div role="dialog" id="invite" style="position:relative;padding:40px 16px 16px">
    <button aria-label="x" style="position:absolute;top:4px;right:4px"
      onclick="document.body.dataset.invite = 'dismissed';
        document.getElementById('invite').remove()"><svg width="16" height="16"></svg></button>
    <h2>Add a note to your invitation?</h2>
    <p>Personalize your invitation.</p>
  </div>
  <script>
    setTimeout(() => {
      const footer = document.createElement('div');
      footer.innerHTML = `
        <button onclick="document.body.dataset.invite = 'note'">Add a note</button>
        <button onclick="document.body.dataset.invite = 'sent';
          document.getElementById('invite').remove()">Send without a note</button>`;
      document.getElementById('invite').appendChild(footer);
    }, 500);
  </script>
"""


@pytest.mark.parametrize(
    "body",
    [DISMISS_LAST_IN_MARKUP, NATIVE_DIALOG, LATE_FOOTER],
    ids=["dismiss-last-in-markup", "native-dialog", "late-footer"],
)
async def test_send_is_the_footers_last_button(dom_page, body):
    await dom_page.set_content(f"<!DOCTYPE html><html><body>{body}</body></html>")

    submitted, note_sent, note_limit = await _actions(dom_page)._submit_invite_dialog(
        None
    )

    assert await dom_page.evaluate("document.body.dataset.invite") == "sent"
    assert (submitted, note_sent, note_limit) == (True, False, None)


async def test_a_disabled_send_is_not_clicked(dom_page, monkeypatch):
    monkeypatch.setattr(ca, "_DIALOG_DISMISS_TIMEOUT_MS", 200)
    await dom_page.set_content(
        f"<!DOCTYPE html><html><body>{DISABLED_SEND}</body></html>"
    )

    submitted, _, _ = await _actions(dom_page)._submit_invite_dialog(None)

    assert submitted is False
    assert await dom_page.evaluate("document.body.dataset.invite") is None


async def test_the_scan_describes_the_dialog_without_clicking(dom_page):
    await dom_page.set_content(
        f"<!DOCTYPE html><html><body>{DISMISS_LAST_IN_MARKUP}{CHAT_OVERLAY}"
        "</body></html>"
    )

    scan = await _actions(dom_page)._scan_invite_dialog(mark=False)

    assert scan["found"] is True
    assert (scan["buttons"], scan["footer"]) == (3, 2)
    assert scan["primary"] is True and scan["primary_disabled"] is False
    assert scan["secondary"] is True
    assert await dom_page.evaluate("document.body.dataset.invite") is None


async def test_quota_probe_never_clicks_send_when_dismiss_is_last_in_markup(
    dom_page, monkeypatch
):
    """Regression: buttons.nth(btn_count - 2) clicked Send on DISMISS_LAST_IN_MARKUP.

    Using _settle_invite_dialog() + _click_dialog_secondary_button() clicks
    Add a note (secondary) and never clicks Send.
    """
    monkeypatch.setattr(ca, "_DIALOG_SETTLE_TIMEOUT_S", 0.5)
    monkeypatch.setattr(ca, "_DIALOG_SETTLE_INTERVAL_S", 0.05)
    monkeypatch.setattr(ca, "_DIALOG_DISMISS_TIMEOUT_MS", 200)
    await dom_page.set_content(
        f"<!DOCTYPE html><html><body>{DISMISS_LAST_IN_MARKUP}{CLOSES_ON_ESCAPE}"
        "</body></html>"
    )
    actions = _actions(dom_page)
    orig_upsell = actions._get_premium_upsell_message

    async def fast_upsell(*_args: Any, **_kwargs: Any) -> str | None:
        return await orig_upsell(timeout=150)

    with patch.object(actions, "_get_premium_upsell_message", fast_upsell):
        result = await actions._probe_invite_note_limit()

    assert result is None
    assert await dom_page.evaluate("document.body.dataset.invite") == "note"


#: One-button informational modal (e.g. weekly limit "Got it"), no textarea.
ONE_BUTTON_GOT_IT_MODAL = """
  <div role="dialog" id="limit" style="position:relative;padding:40px 16px 16px">
    <button aria-label="x" style="position:absolute;top:4px;right:4px"
      onclick="document.body.dataset.clicked = 'dismiss'">x</button>
    <h2>You've reached the weekly invitation limit</h2>
    <p>Try again next week.</p>
    <div class="footer">
      <button onclick="document.body.dataset.clicked = 'got_it'">Got it</button>
    </div>
  </div>
"""

#: Note-entry dialog with a visible textarea and a single Send button in the footer.
ONE_BUTTON_WITH_TEXTAREA = """
  <div role="dialog" id="invite" style="position:relative;padding:40px 16px 16px">
    <button aria-label="x" style="position:absolute;top:4px;right:4px"
      onclick="document.body.dataset.invite = 'dismiss'">x</button>
    <h2>Add a note</h2>
    <textarea style="display:block;width:200px;height:60px"></textarea>
    <div class="footer">
      <button onclick="document.body.dataset.invite = 'sent';
        document.body.dataset.note = document.querySelector('#invite textarea').value;
        document.getElementById('invite').remove()">Send</button>
    </div>
  </div>
"""


async def test_one_button_got_it_modal_is_never_clicked(dom_page, monkeypatch):
    monkeypatch.setattr(ca, "_DIALOG_SETTLE_TIMEOUT_S", 0.2)
    monkeypatch.setattr(ca, "_DIALOG_SETTLE_INTERVAL_S", 0.05)
    monkeypatch.setattr(ca, "_DIALOG_DISMISS_TIMEOUT_MS", 200)
    await dom_page.set_content(
        f"<!DOCTYPE html><html><body>{ONE_BUTTON_GOT_IT_MODAL}{CLOSES_ON_ESCAPE}"
        "</body></html>"
    )
    actions = _actions(dom_page)

    scan = await actions._scan_invite_dialog(mark=False)
    assert scan["found"] is True
    assert scan["footer"] == 1
    assert scan["primary"] is False

    submitted, _, _ = await actions._submit_invite_dialog(None)
    assert submitted is False
    assert await dom_page.evaluate("document.body.dataset.clicked") is None


async def test_one_button_dialog_with_visible_textarea_can_send(dom_page, monkeypatch):
    monkeypatch.setattr(ca, "_DIALOG_SETTLE_INTERVAL_S", 0.05)
    monkeypatch.setattr(ca, "_POST_CLOSE_UPSELL_TIMEOUT_MS", 150)
    await dom_page.set_content(
        f"<!DOCTYPE html><html><body>{ONE_BUTTON_WITH_TEXTAREA}</body></html>"
    )
    actions = _actions(dom_page)

    scan = await actions._scan_invite_dialog(mark=False)
    assert scan["primary"] is True
    assert scan["textarea"] is True

    submitted, note_sent, note_limit = await actions._submit_invite_dialog("Hi!")
    assert (submitted, note_sent, note_limit) == (True, True, None)
    assert await dom_page.evaluate("document.body.dataset.invite") == "sent"
    assert await dom_page.evaluate("document.body.dataset.note") == "Hi!"


#: Note dialog where Send starts disabled and enables 150 ms after input.
DELAYED_ENABLE_NOTE_DIALOG = """
  <div role="dialog" id="invite" style="position:relative;padding:40px 16px 16px">
    <h2>Add a note</h2>
    <textarea id="note-box" style="display:block;width:200px;height:60px"></textarea>
    <div class="footer">
      <button onclick="document.body.dataset.invite = 'cancel'">Cancel</button>
      <button id="send-btn" disabled onclick="document.body.dataset.invite = 'sent';
        document.body.dataset.note = document.getElementById('note-box').value;
        document.getElementById('invite').remove()">Send</button>
    </div>
  </div>
  <script>
    document.getElementById('note-box').addEventListener('input', () => {
      setTimeout(() => {
        document.getElementById('send-btn').disabled = false;
      }, 150);
    });
  </script>
"""


async def test_note_send_waits_for_disabled_send_button_to_enable(
    dom_page, monkeypatch
):
    monkeypatch.setattr(ca, "_DIALOG_SETTLE_INTERVAL_S", 0.05)
    monkeypatch.setattr(ca, "_POST_CLOSE_UPSELL_TIMEOUT_MS", 150)
    await dom_page.set_content(
        f"<!DOCTYPE html><html><body>{DELAYED_ENABLE_NOTE_DIALOG}</body></html>"
    )

    submitted, note_sent, note_limit = await _actions(dom_page)._submit_invite_dialog(
        "Hello there"
    )

    assert (submitted, note_sent, note_limit) == (True, True, None)
    assert await dom_page.evaluate("document.body.dataset.invite") == "sent"
    assert await dom_page.evaluate("document.body.dataset.note") == "Hello there"


#: Clicking Send closes the invite dialog and mounts a new visible Premium upsell.
REPLACED_BY_UPSELL_DIALOG = """
  <div role="dialog" id="hidden-old" style="display:none">
    <p>Stale hidden banner</p>
    <a href="https://www.linkedin.com/premium/old/">Old Premium</a>
  </div>
  <div role="dialog" id="invite" style="position:relative;padding:40px 16px 16px">
    <h2>Add a note</h2>
    <textarea style="display:block;width:200px;height:60px"></textarea>
    <div class="footer">
      <button>Cancel</button>
      <button onclick="
        document.getElementById('invite').remove();
        setTimeout(() => {
          const upsell = document.createElement('div');
          upsell.setAttribute('role', 'dialog');
          upsell.id = 'upsell';
          upsell.innerHTML = '<p>Out of free notes this month</p>' +
            '<a href=&quot;https://www.linkedin.com/premium/products/&quot;>Upgrade</a>';
          document.body.appendChild(upsell);
        }, 100);
      ">Send</button>
    </div>
  </div>
"""


async def test_replacement_visible_upsell_after_dialog_close_is_detected(
    dom_page, monkeypatch
):
    monkeypatch.setattr(ca, "_DIALOG_SETTLE_INTERVAL_S", 0.05)
    monkeypatch.setattr(ca, "_DIALOG_DISMISS_TIMEOUT_MS", 200)
    await dom_page.set_content(
        f"<!DOCTYPE html><html><body>{REPLACED_BY_UPSELL_DIALOG}{CLOSES_ON_ESCAPE}"
        "</body></html>"
    )

    submitted, note_sent, note_limit = await _actions(dom_page)._submit_invite_dialog(
        "Hello"
    )

    assert submitted is False
    assert note_sent is False
    assert note_limit is not None
    assert "Out of free notes" in note_limit
    assert "Stale hidden" not in note_limit


async def test_hidden_premium_upsell_dialog_is_ignored(dom_page):
    await dom_page.set_content(
        "<!DOCTYPE html><html><body>"
        '<div role="dialog" style="display:none">'
        "<p>Hidden upsell</p>"
        '<a href="https://www.linkedin.com/premium/products/">Try Premium</a>'
        "</div></body></html>"
    )

    message = await _actions(dom_page)._get_premium_upsell_message(timeout=150)

    assert message is None
