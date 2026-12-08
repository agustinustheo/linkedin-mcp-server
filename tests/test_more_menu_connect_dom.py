"""Connect under the profile's More menu, against a real DOM.

The fixtures are LinkedIn's own markup captured read-only on 2026-12-05 from
Theo's account (More menu open, nothing else clicked) and anonymised:

* ``follow_primary_action_row_theo.html`` — Message, Follow, More
* ``follow_primary_more_menu_theo.html`` — that profile's open More menu,
  whose Connect item is ``<a role="menuitem" href="/in/USER/">`` keyed
  ``…state:invitation:…_connect`` with an ``svg#person-plus-…`` icon
* ``connected_action_row_theo.html`` / ``connected_more_menu.html`` — a
  1st-degree connection: Message, More, and a menu with "Remove connection"
  (``svg#person-xmark-…``) and no Connect

Before the fix four live profiles of this shape returned
``connect_unavailable``. The tests below hold that the menu's Connect item is
found without reading a word (the labels are swapped per locale), that the
variants LinkedIn has served (no href, no key, a custom-invite href with an
odd vanity) are found too, that Pending or ambiguity never opens the gate, and
that the whole flow sends through the custom-invite deeplink's dialog, falls
back to the dialog the menu click opens, reports a Send LinkedIn never shows
as pending as ``unconfirmed`` — or, under ``dry_run``, looks at the dialog and
sends nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest
from patchright.async_api import Page, async_playwright

from linkedin_mcp_server.linkedin.connection_actions import (
    ACTION_SIGNALS_JS,
    CONNECT_TARGET_ATTR,
    MARK_TOP_CARD_CONNECT_JS,
    MORE_MENU_SCAN_JS,
    OPEN_MORE_BUTTON_JS,
    ConnectionActions,
)
from linkedin_mcp_server.linkedin.navigation import PageNavigator
from linkedin_mcp_server.linkedin.session import PageSession

pytestmark = [
    pytest.mark.browser_dom,
    pytest.mark.xdist_group("browser_runtime"),
]

USER = "testuser"
_FIXTURES = Path(__file__).parent / "fixtures" / "connection_state"

# Every visible word and aria-label value in the fixtures, per label set. A
# decision that read any of them would change between these sets.
LOCALES: dict[str, dict[str, str]] = {
    "en": {},
    "de": {
        "Invite Test User to connect": "Test User einladen, sich zu vernetzen",
        ">Connect<": ">Vernetzen<",
        "Follow Test User": "Test User folgen",
        ">Follow<": ">Folgen<",
        ">Message<": ">Nachricht<",
        ">More<": ">Mehr<",
        "Remove connection": "Verbindung entfernen",
        "Send profile in a message": "Profil per Nachricht senden",
    },
    "opaque": {
        "Invite Test User to connect": "x",
        ">Connect<": ">x<",
        "Follow Test User": "x",
        ">Follow<": ">x<",
        ">Message<": ">x<",
        ">More<": ">x<",
        "Remove connection": "x",
        "Send profile in a message": "x",
    },
}


def _fixture(name: str, locale: str = "en") -> str:
    html = (_FIXTURES / name).read_text().split("-->", 1)[1]
    for old, new in LOCALES[locale].items():
        html = html.replace(old, new)
    return html


# The interactions LinkedIn's own scripts provide, as inline handlers (they run
# in the page world; Patchright evaluates in an isolated one, the DOM is
# shared). More mounts the menu template in a portal outside <main>; the menu's
# Connect item mounts the invite dialog; Send swaps the top card to Pending.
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
    document.getElementById('invite').remove();
    const pending = document.createElement('a');
    pending.href = 'https://www.linkedin.com/in/testuser/';
    pending.setAttribute('aria-label', 'Pending');
    pending.setAttribute('componentkey',
      'ConnectButtonstate:invitation:urn:li:member:100000001_pending');
    pending.textContent = 'Pending';
    document.querySelector('main button[aria-expanded]').before(pending);
    document.querySelector('main button[aria-label]').remove()"
    >Send without a note</button>
</div>
"""

WIRE_JS = """
(() => {
  const more = document.querySelector('main button[aria-expanded]');
  more.setAttribute('onclick',
    "this.setAttribute('aria-expanded', 'true');" +
    "document.getElementById('portal').innerHTML =" +
    " document.getElementById('menu-tpl').innerHTML;" +
    "document.body.dataset.more = 'opened'");
})
"""

CONNECT_ITEM_ONCLICK = (
    "document.body.dataset.connect = 'clicked';"
    "document.getElementById('portal').innerHTML ="
    " document.getElementById('dialog-tpl').innerHTML;"
    "return false"
)


#: LinkedIn's dialogs close on Escape; the dry run relies on it.
CLOSES_ON_ESCAPE = """<script>
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    document.body.dataset.escaped = 'true';
    document.querySelectorAll('[role="dialog"]').forEach((d) => d.remove());
  });
</script>"""


def _page(row: str, menu: str, dialog: str = INVITE_DIALOG) -> str:
    return (
        "<html><body><main><section><h1>Test User</h1>"
        f"{row}</section></main><div id='portal'></div>"
        f"<template id='menu-tpl'>{menu}</template>"
        f"<template id='dialog-tpl'>{dialog}</template>{CLOSES_ON_ESCAPE}"
        "</body></html>"
    )


#: The custom-invite deeplink, played in place: the profile stays loaded and
#: the dialog mounts over it, as the deeplink's page does over its own copy.
MOUNT_DIALOG_JS = """
() => {
  document.body.dataset.deeplink = 'opened';
  document.getElementById('portal').innerHTML =
    document.getElementById('dialog-tpl').innerHTML;
}
"""


def _deeplink(page, *, serves_dialog: bool = True):
    """Patch navigation: the deeplink mounts the dialog (or nothing)."""

    async def navigate(_self, url: str, *args: Any, **kwargs: Any) -> None:
        if "preload/custom-invite" in url and serves_dialog:
            await page.evaluate(MOUNT_DIALOG_JS)

    return patch.object(PageNavigator, "_navigate_to_page", navigate)


def _wire_connect_item(menu: str) -> str:
    """The menu's keyed Connect item opens the dialog when clicked."""
    marker = (
        'componentkey="ConnectButtonstate:invitation:urn:li:member:100000001_connect"'
    )
    first = menu.index(marker)
    return menu[:first] + f'onclick="{CONNECT_ITEM_ONCLICK}" ' + menu[first:]


@pytest.fixture
async def dom_page():
    """Real chromium page on a LinkedIn profile address, or skip."""
    async with async_playwright() as p:
        try:
            browser = await p.chromium.launch(channel="chromium", headless=True)
            page = await browser.new_page()
        except Exception as exc:  # browser binary missing
            pytest.skip(f"chromium unavailable: {exc}")
        try:
            await page.route(
                "https://www.linkedin.com/**",
                lambda route: route.fulfill(content_type="text/html", body=""),
            )
            await page.goto(f"https://www.linkedin.com/in/{USER}/")
            yield page
        finally:
            await browser.close()


def _actions(page, text: str = "Test User\n\nMessage\nFollow\nMore\n"):
    async def read(_username: str) -> dict[str, Any]:
        return {
            "url": f"https://www.linkedin.com/in/{USER}/",
            "sections": {"main_profile": text},
        }

    session = PageSession(cast(Page, page))
    return ConnectionActions(session, PageNavigator(session), read)


async def _open_menu(page, menu: str) -> None:
    """A page whose menu portal already holds ``menu`` (opened)."""
    await page.set_content(
        f"<html><body><main><section><h1>Test User</h1></section></main>"
        f"<div id='portal'>{menu}</div></body></html>"
    )


async def _scan(page, username: str = USER, mark: bool = False) -> dict[str, Any]:
    return await page.evaluate(
        MORE_MENU_SCAN_JS,
        {"username": username, "mark": mark, "attr": CONNECT_TARGET_ATTR},
    )


class TestMenuScanOnCapturedMarkup:
    @pytest.mark.parametrize("locale", list(LOCALES))
    async def test_finds_the_keyed_connect_item_in_every_locale(self, dom_page, locale):
        await _open_menu(
            dom_page, _fixture("follow_primary_more_menu_theo.html", locale)
        )
        scan = await _scan(dom_page)

        assert scan["pending"] is False
        assert scan["connect"] is not None
        assert scan["connect"]["connect_signal"] == "key"
        assert scan["connect"]["role"] == "menuitem"
        assert "person-plus-outline-medium" in scan["connect"]["icons"]

    async def test_mark_tags_only_the_connect_item(self, dom_page):
        await _open_menu(dom_page, _fixture("follow_primary_more_menu_theo.html"))
        await _scan(dom_page, mark=True)

        tagged = await dom_page.evaluate(
            "(attr) => [...document.querySelectorAll(`[${attr}]`)]"
            ".map((n) => n.getAttribute('componentkey'))",
            CONNECT_TARGET_ATTR,
        )
        assert tagged == [
            "ConnectButtonstate:invitation:urn:li:member:100000001_connect"
        ]

    @pytest.mark.parametrize("locale", list(LOCALES))
    async def test_a_connected_profiles_menu_offers_no_connect(self, dom_page, locale):
        # "Remove connection" carries svg#person-xmark: not a connect glyph.
        await _open_menu(dom_page, _fixture("connected_more_menu.html", locale))
        scan = await _scan(dom_page)

        assert scan["connect"] is None
        assert scan["pending"] is False
        assert scan["ambiguous"] is False

    async def test_a_closed_menu_is_not_scanned(self, dom_page):
        await dom_page.set_content(
            "<html><body><main></main><div hidden>"
            f"{_fixture('follow_primary_more_menu_theo.html')}</div></body></html>"
        )
        scan = await _scan(dom_page)
        assert (scan["menus"], scan["connect"]) == (0, None)


# Variants of the captured menu, made by editing its Connect item in place.
STRIP_KEYS_JS = """
() => {
  const item = document.querySelector('[componentkey$="_connect"]').closest('[role=menuitem]');
  for (const n of [item, ...item.querySelectorAll('[componentkey]')]) n.removeAttribute('componentkey');
  return item;
}
"""


async def _variant(page, edit: str) -> dict[str, Any]:
    await _open_menu(page, _fixture("follow_primary_more_menu_theo.html"))
    await page.evaluate(
        "(edit) => { const strip = "
        + STRIP_KEYS_JS
        + "; (new Function('strip', edit))(strip); }",
        edit,
    )
    return await _scan(page)


class TestMenuScanVariants:
    async def test_a_hrefless_div_menuitem_is_found_by_its_icon(self, dom_page):
        scan = await _variant(
            dom_page,
            """
            const item = strip();
            const div = document.createElement('div');
            div.setAttribute('role', 'menuitem');
            div.innerHTML = item.innerHTML;
            item.replaceWith(div);
            """,
        )
        assert scan["connect"]["connect_signal"] == "icon"
        assert scan["connect"]["tag"] == "div"

    async def test_an_encoded_cased_slashed_vanity_still_matches(self, dom_page):
        scan = await _variant(
            dom_page,
            """
            const item = strip();
            item.querySelector('svg').removeAttribute('id');
            item.setAttribute('href',
              '/preload/custom-invite/?vanityName=TestUser%252F');
            """,
        )
        assert scan["connect"]["connect_signal"] == "invite"
        assert "custom-invite" in scan["connect"]["invite_href"]

    async def test_another_vanity_in_the_profiles_own_menu_still_counts(self, dom_page):
        scan = await _variant(
            dom_page,
            """
            const item = strip();
            item.querySelector('svg').removeAttribute('id');
            item.setAttribute('href', '/preload/custom-invite/?vanityName=renamed-member');
            """,
        )
        assert scan["connect"]["connect_signal"] == "invite_other_vanity"

    async def test_pending_in_the_menu_never_offers_connect(self, dom_page):
        await _open_menu(
            dom_page,
            _fixture("follow_primary_more_menu_theo.html").replace(
                "_connect", "_pending"
            ),
        )
        scan = await _scan(dom_page)
        assert scan["pending"] is True
        assert scan["connect"] is None

    async def test_a_pending_item_beside_a_connect_item_is_pending(self, dom_page):
        pending_item = (
            '<div role="menuitem" componentkey="ConnectButtonstate:invitation:'
            'urn:li:member:100000001_pending">Pending</div>'
        )
        menu = _fixture("follow_primary_more_menu_theo.html").replace(
            '<div role="menu">', f'<div role="menu">{pending_item}', 1
        )
        await _open_menu(dom_page, menu)
        scan = await _scan(dom_page)
        assert scan["pending"] is True
        assert scan["connect"] is None

    async def test_two_icon_only_candidates_are_ambiguous(self, dom_page):
        scan = await _variant(
            dom_page,
            "const item = strip(); item.after(item.cloneNode(true));",
        )
        assert scan["connect"] is None
        assert scan["ambiguous"] is True

    async def test_a_connect_glyph_that_leaves_the_profile_is_not_connect(
        self, dom_page
    ):
        scan = await _variant(
            dom_page,
            """
            const item = strip();
            item.setAttribute('href', 'https://www.linkedin.com/premium/products/');
            """,
        )
        assert scan["connect"] is None


class TestInviteAnchorVanity:
    @pytest.mark.parametrize(
        "href",
        [
            "/preload/custom-invite/?vanityName=testuser",
            "/preload/custom-invite/?vanityName=TestUser",
            "/preload/custom-invite/?vanityName=testuser%2F",
            "/preload/custom-invite/?vanityName=testuser%252F",
        ],
    )
    async def test_variants_of_the_same_vanity_match(self, dom_page, href):
        await dom_page.set_content(
            f'<html><body><main><a href="{href}">x</a></main></body></html>'
        )
        signals = await dom_page.evaluate(ACTION_SIGNALS_JS, USER)
        assert signals["hasInvite"] is True

    async def test_the_loaded_profiles_vanity_matches_an_old_username(self, dom_page):
        # The page is /in/testuser/; the caller passed a vanity it redirected from.
        await dom_page.set_content(
            '<html><body><main><a href="/preload/custom-invite/?vanityName=testuser">x</a>'
            "</main></body></html>"
        )
        signals = await dom_page.evaluate(ACTION_SIGNALS_JS, "old-vanity")
        assert signals["hasInvite"] is True

    async def test_another_members_invite_does_not_match(self, dom_page):
        await dom_page.set_content(
            '<html><body><main><a href="/preload/custom-invite/?vanityName=someone-else">x</a>'
            "</main></body></html>"
        )
        signals = await dom_page.evaluate(ACTION_SIGNALS_JS, "old-vanity")
        assert signals["hasInvite"] is False


class TestMoreButton:
    async def test_the_captured_row_opens_its_more_button(self, dom_page):
        await dom_page.set_content(
            _page(_fixture("follow_primary_action_row_theo.html"), "")
        )
        await dom_page.evaluate(WIRE_JS)
        assert await dom_page.evaluate(OPEN_MORE_BUTTON_JS) is True
        assert await dom_page.evaluate("document.body.dataset.more") == "opened"

    async def test_more_in_a_sibling_wrapper_is_found(self, dom_page):
        await dom_page.set_content(
            "<html><body><main><section><div class='row'>"
            "<div><a href='/messaging/compose/?x'>m</a><button aria-label='f'>f</button></div>"
            "<div><button aria-expanded='false' "
            "onclick=\"document.body.dataset.more='opened'\">.</button></div>"
            "</div></section></main></body></html>"
        )
        assert await dom_page.evaluate(OPEN_MORE_BUTTON_JS) is True
        assert await dom_page.evaluate("document.body.dataset.more") == "opened"

    async def test_a_player_expander_before_the_row_is_not_more(self, dom_page):
        await dom_page.set_content(
            "<html><body><main><section><div class='card'>"
            "<div class='player'><button aria-expanded='false' "
            "onclick=\"document.body.dataset.more='player'\">s</button></div>"
            "<div class='row'><div><a href='/messaging/compose/?x'>m</a>"
            "<button aria-label='f'>f</button></div>"
            "<div><button aria-expanded='false' "
            "onclick=\"document.body.dataset.more='opened'\">.</button></div></div>"
            "</div></section></main></body></html>"
        )
        assert await dom_page.evaluate(OPEN_MORE_BUTTON_JS) is True
        assert await dom_page.evaluate("document.body.dataset.more") == "opened"


LATE_ROW = """
<html><body><main><section><div class="row">
  <div><a href="/messaging/compose/?x">m</a><button aria-label="f">f</button></div>
  <div><button aria-expanded="false" onclick="{onclick}">.</button></div>
</div></section></main><div id="portal"></div></body></html>
"""

# Counts every click; mounts the menu only once the top card is "hydrated"
# (from the second click on), as live profiles did right after loading.
UNHYDRATED_ONCLICK = (
    "document.body.dataset.clicks = (+document.body.dataset.clicks || 0) + 1;"
    "if (+document.body.dataset.clicks < 2) return;"
    "this.setAttribute('aria-expanded', 'true');"
    "document.getElementById('portal').innerHTML = "
    "'<div role=&quot;menu&quot;><div role=&quot;menuitem&quot;>x</div></div>'"
)

# Opens on the first click, but the menu mounts late: a second click would
# toggle it shut.
SLOW_ONCLICK = (
    "document.body.dataset.clicks = (+document.body.dataset.clicks || 0) + 1;"
    "if (this.getAttribute('aria-expanded') === 'true') {"
    "  this.setAttribute('aria-expanded', 'false');"
    "  document.getElementById('portal').innerHTML = ''; return; }"
    "this.setAttribute('aria-expanded', 'true');"
    "setTimeout(() => { document.getElementById('portal').innerHTML = "
    "'<div role=&quot;menu&quot;><div role=&quot;menuitem&quot;>x</div></div>' }, 800)"
)


class TestMoreOpensReliably:
    @pytest.fixture(autouse=True)
    def _fast(self, monkeypatch):
        import linkedin_mcp_server.linkedin.connection_actions as ca

        monkeypatch.setattr(ca, "_MORE_MENU_WAIT_MS", 500)
        monkeypatch.setattr(ca, "_MORE_RETRY_WAIT_S", 0.1)

    async def test_a_click_before_hydration_is_retried(self, dom_page):
        await dom_page.set_content(LATE_ROW.format(onclick=UNHYDRATED_ONCLICK))
        assert await _actions(dom_page)._open_more_menu() is True
        assert await dom_page.evaluate("document.body.dataset.clicks") == "2"

    async def test_an_opening_menu_is_waited_for_not_clicked_shut(self, dom_page):
        await dom_page.set_content(LATE_ROW.format(onclick=SLOW_ONCLICK))
        assert await _actions(dom_page)._open_more_menu() is True
        assert await dom_page.evaluate("document.body.dataset.clicks") == "1"

    async def test_a_hidden_player_menu_ahead_of_it_does_not_hide_more(self, dom_page):
        # Live 2026-12-05 (mattbrat, kayvanyazdi, novaldi-nur): a video
        # player's hidden [role=menu] sits in <main> before the More menu's
        # portal. Waiting on the first match timed out with More open.
        await dom_page.set_content(
            LATE_ROW.format(
                onclick="document.body.dataset.clicks = "
                "(+document.body.dataset.clicks || 0) + 1;"
                "this.setAttribute('aria-expanded', 'true');"
                "document.getElementById('portal').innerHTML = "
                "'<div role=&quot;menu&quot;><div role=&quot;menuitem&quot;>x</div></div>'"
            ).replace(
                "<section>",
                '<section><div class="player"><div role="menu" hidden>'
                '<div role="menuitem">1x</div></div></div>',
            )
        )
        assert await _actions(dom_page)._open_more_menu() is True
        assert await dom_page.evaluate("document.body.dataset.clicks") == "1"

    async def test_a_button_that_never_opens_gives_up(self, dom_page):
        await dom_page.set_content(
            LATE_ROW.format(
                onclick="document.body.dataset.clicks = "
                "(+document.body.dataset.clicks || 0) + 1"
            )
        )
        assert await _actions(dom_page)._open_more_menu() is False
        assert await dom_page.evaluate("document.body.dataset.clicks") == "3"


class TestTopCardFallbackTarget:
    async def test_marks_the_keyed_top_card_connect(self, dom_page):
        row = (
            (_FIXTURES / "connect_top_card_action_root.html")
            .read_text()
            .split("-->", 1)[1]
        )
        await dom_page.set_content(
            f"<html><body><main><section>{row}</section></main></body></html>"
        )
        marked = await dom_page.evaluate(
            MARK_TOP_CARD_CONNECT_JS, {"username": USER, "attr": CONNECT_TARGET_ATTR}
        )
        assert marked is True
        key = await dom_page.evaluate(
            "(attr) => document.querySelector(`[${attr}]`).getAttribute('componentkey')",
            CONNECT_TARGET_ATTR,
        )
        assert key.endswith("_connect")

    async def test_marks_nothing_on_a_follow_primary_row(self, dom_page):
        await dom_page.set_content(
            _page(_fixture("follow_primary_action_row_theo.html"), "")
        )
        marked = await dom_page.evaluate(
            MARK_TOP_CARD_CONNECT_JS, {"username": USER, "attr": CONNECT_TARGET_ATTR}
        )
        assert marked is False


class TestTheWholeFlow:
    """``connect_with_person`` over the captured row and menu, real clicks."""

    async def _load(
        self, page, row: str, menu: str, dialog: str = INVITE_DIALOG
    ) -> None:
        await page.set_content(_page(row, menu, dialog))
        await page.evaluate(WIRE_JS)

    @pytest.mark.parametrize("locale", list(LOCALES))
    async def test_sends_through_the_deeplinks_dialog(self, dom_page, locale):
        await self._load(
            dom_page,
            _fixture("follow_primary_action_row_theo.html", locale),
            _wire_connect_item(_fixture("follow_primary_more_menu_theo.html", locale)),
        )
        actions = _actions(dom_page)
        with (
            _deeplink(dom_page),
            patch.object(
                actions,
                "_invitation_is_pending",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch(
                "linkedin_mcp_server.linkedin.connection_actions._VERIFY_SETTLE_S", 0
            ),
        ):
            result = await actions.connect_with_person(USER)

        assert result["status"] == "connected", result
        assert result["state_after_send"] == "pending"
        assert await dom_page.evaluate("document.body.dataset.deeplink") == "opened"
        assert await dom_page.evaluate("document.body.dataset.connect") is None
        assert await dom_page.evaluate("document.body.dataset.invite") == "sent"
        assert (
            await dom_page.evaluate(
                "(attr) => document.querySelectorAll(`[${attr}]`).length",
                CONNECT_TARGET_ATTR,
            )
            == 0
        )

    @pytest.mark.parametrize("locale", list(LOCALES))
    async def test_falls_back_to_the_dialog_the_menu_item_opens(self, dom_page, locale):
        await self._load(
            dom_page,
            _fixture("follow_primary_action_row_theo.html", locale),
            _wire_connect_item(_fixture("follow_primary_more_menu_theo.html", locale)),
        )
        actions = _actions(dom_page)
        with (
            _deeplink(dom_page, serves_dialog=False),
            patch.object(
                actions,
                "_invitation_is_pending",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch(
                "linkedin_mcp_server.linkedin.connection_actions._DIALOG_OPEN_TIMEOUT_MS",
                500,
            ),
            patch(
                "linkedin_mcp_server.linkedin.connection_actions._VERIFY_SETTLE_S", 0
            ),
        ):
            result = await actions.connect_with_person(USER)

        assert result["status"] == "connected", result
        assert "pending" in result["message"]
        assert await dom_page.evaluate("document.body.dataset.connect") == "clicked"
        assert await dom_page.evaluate("document.body.dataset.invite") == "sent"
        assert (
            await dom_page.evaluate(
                "(attr) => document.querySelectorAll(`[${attr}]`).length",
                CONNECT_TARGET_ATTR,
            )
            == 0
        )

    async def test_a_note_goes_through_add_a_note(self, dom_page):
        await self._load(
            dom_page,
            _fixture("follow_primary_action_row_theo.html"),
            _wire_connect_item(_fixture("follow_primary_more_menu_theo.html")),
        )
        actions = _actions(dom_page)
        with (
            _deeplink(dom_page),
            patch.object(
                actions,
                "_invitation_is_pending",
                new_callable=AsyncMock,
                return_value=False,
            ),
        ):
            result = await actions.connect_with_person(USER, note="Hello there")

        assert result["status"] == "connected", result
        assert result["note_sent"] is True
        assert await dom_page.evaluate("document.body.dataset.note") == "Hello there"

    async def test_dry_run_looks_at_the_dialog_and_sends_nothing(self, dom_page):
        await self._load(
            dom_page,
            _fixture("follow_primary_action_row_theo.html"),
            _wire_connect_item(_fixture("follow_primary_more_menu_theo.html")),
        )
        actions = _actions(dom_page)
        with (
            _deeplink(dom_page),
            patch.object(
                actions,
                "_invitation_is_pending",
                new_callable=AsyncMock,
                return_value=False,
            ) as sent_list,
        ):
            result = await actions.connect_with_person(USER, note="Hi", dry_run=True)

        assert result["status"] == "dry_run"
        assert result["dry_run"] is True
        assert result["detection"]["connect_via"] == "more_menu"
        assert result["detection"]["more_menu"]["connect"]["connect_signal"] == "key"
        dialog = result["detection"]["invite_dialog"]
        assert dialog["opened"] is True
        assert dialog["send_ready"] is True
        assert dialog["secondary"] is True
        assert "usable Send button" in result["message"]
        assert await dom_page.evaluate("document.body.dataset.more") == "opened"
        assert await dom_page.evaluate("document.body.dataset.deeplink") == "opened"
        assert await dom_page.evaluate("document.body.dataset.escaped") == "true"
        assert await dom_page.evaluate("document.body.dataset.connect") is None
        assert await dom_page.evaluate("document.body.dataset.invite") is None
        assert (
            await dom_page.evaluate(
                "(attr) => document.querySelectorAll(`[${attr}]`).length",
                CONNECT_TARGET_ATTR,
            )
            == 0
        )
        sent_list.assert_not_awaited()

    async def test_a_connected_profile_is_never_sent_to(self, dom_page, monkeypatch):
        import linkedin_mcp_server.linkedin.connection_actions as ca

        monkeypatch.setattr(ca, "_MENU_SCAN_INTERVAL_S", 0.05)
        await self._load(
            dom_page,
            _fixture("connected_action_row_theo.html"),
            _fixture("connected_more_menu.html"),
        )
        actions = _actions(dom_page, "Test User\n\nMessage\nMore\n")
        with patch.object(
            actions,
            "_invitation_is_pending",
            new_callable=AsyncMock,
            return_value=False,
        ):
            result = await actions.connect_with_person(USER)

        assert result["status"] == "already_connected"
        assert await dom_page.evaluate("document.body.dataset.invite") is None

    async def test_pending_in_the_menu_is_reported_and_not_sent(
        self, dom_page, monkeypatch
    ):
        import linkedin_mcp_server.linkedin.connection_actions as ca

        monkeypatch.setattr(ca, "_MENU_SCAN_INTERVAL_S", 0.05)
        await self._load(
            dom_page,
            _fixture("follow_primary_action_row_theo.html"),
            _fixture("follow_primary_more_menu_theo.html").replace(
                "_connect", "_pending"
            ),
        )
        actions = _actions(dom_page)
        with patch.object(
            actions,
            "_invitation_is_pending",
            new_callable=AsyncMock,
            return_value=False,
        ):
            result = await actions.connect_with_person(USER)

        assert result["status"] == "pending"
        assert await dom_page.evaluate("document.body.dataset.invite") is None


#: The dialog of the 7 Dec 2026 false sends, as far as the outcome shows: Send
#: is clicked, the dialog closes, and LinkedIn records nothing. The profile
#: still reads follow_only afterwards.
SEND_THAT_DOES_NOT_LAND = """
<div role="dialog" id="invite">
  <h2>Add a note to your invitation?</h2>
  <button>Add a note</button>
  <button onclick="document.body.dataset.invite = 'clicked';
    document.getElementById('invite').remove()">Send without a note</button>
</div>
"""


class TestASendLinkedInDoesNotRecord:
    async def test_is_unconfirmed_and_names_the_state_it_read(self, dom_page):
        await dom_page.set_content(
            _page(
                _fixture("follow_primary_action_row_theo.html"),
                _wire_connect_item(_fixture("follow_primary_more_menu_theo.html")),
                SEND_THAT_DOES_NOT_LAND,
            )
        )
        await dom_page.evaluate(WIRE_JS)
        actions = _actions(dom_page)
        with (
            _deeplink(dom_page),
            patch.object(
                actions,
                "_invitation_is_pending",
                new_callable=AsyncMock,
                return_value=False,
            ) as sent_list,
            patch(
                "linkedin_mcp_server.linkedin.connection_actions._VERIFY_SETTLE_S", 0
            ),
        ):
            result = await actions.connect_with_person(USER)

        assert await dom_page.evaluate("document.body.dataset.invite") == "clicked"
        assert result["status"] == "unconfirmed", result
        assert result["state_after_send"] == "follow_only"
        assert "follow_only" in result["message"]
        # The sent list was asked before giving up on the send.
        sent_list.assert_awaited()
