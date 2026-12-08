"""Tests for the invitation-action owner.

The write gate is what most of these hold: the invite deeplink may only be
opened to submit once LinkedIn has exposed the vanityName invite anchor, and
the one other thing allowed to open it — the note-quota probe — never clicks
a primary button. Every case that reaches a decision drives the real
classifier from structural signals; no case reads a label.

``tests/test_action_signals_dom.py`` covers the other half, where the
programs run against a real DOM in four label sets. Here ``page.evaluate`` is
a mock, so the JS never executes and the signals are supplied directly.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from patchright.async_api import TimeoutError as PlaywrightTimeoutError

from linkedin_mcp_server.core.exceptions import (
    AccountRestrictedError,
    AuthenticationError,
    OffLinkedInLandingError,
    ProxyConnectionError,
    RateLimitError,
)
from linkedin_mcp_server.core.throttle import (
    _record as record_throttle,
    browser_call_record,
)
from linkedin_mcp_server.linkedin.connection import ActionSignals
from linkedin_mcp_server.linkedin.connection_actions import (
    _DIALOG_PREMIUM_LINK_SELECTOR,
    INVITE_PRIMARY_ATTR,
    INVITE_SECONDARY_ATTR,
    SENT_INVITATIONS_URL,
    ConnectionActions,
)
from linkedin_mcp_server.linkedin.navigation import PageNavigator
from linkedin_mcp_server.linkedin.session import PageSession

from .support.navigation import held_in


@pytest.fixture(autouse=True)
def _no_menu_rescan_wait(monkeypatch):
    """The lazy-item re-scan waits between tries; nothing here renders late."""
    monkeypatch.setattr(
        "linkedin_mcp_server.linkedin.connection_actions._MENU_SCAN_INTERVAL_S", 0
    )
    monkeypatch.setattr(
        "linkedin_mcp_server.linkedin.connection_actions._MORE_RETRY_WAIT_S", 0
    )
    # The dialog settle poll ends at once: its scan is the mocked evaluate.
    monkeypatch.setattr(
        "linkedin_mcp_server.linkedin.connection_actions._DIALOG_SETTLE_TIMEOUT_S", 0
    )
    monkeypatch.setattr(
        "linkedin_mcp_server.linkedin.connection_actions._VERIFY_SETTLE_S", 0
    )


PREMIUM_MESSAGE = (
    "Wysyłaj nieograniczoną liczbę spersonalizowanych zaproszeń dzięki Premium"
)


def _actions(page, read_main_profile: Any = None) -> ConnectionActions:
    """Wire the connection owner the way the facade does.

    The facade hands over one main-profile read and nothing else of the
    person workflow, so the borrow is the whole collaborator surface a test
    has to supply. The default refuses the call: a case that never reads a
    profile should not be able to, and one that does says which texts it
    expects.
    """

    async def unread(_username: str) -> dict[str, Any]:
        raise AssertionError("this case does not read a profile")

    session = PageSession(page)
    return ConnectionActions(
        session,
        PageNavigator(session),
        read_main_profile if read_main_profile is not None else unread,
    )


def _reads(*texts: str) -> AsyncMock:
    """Script the main-profile read: one answer per call, in order.

    A single text answers every call, which is what the states that never
    re-read need. Two or more script the verification re-reads an action
    performs, and a further call raises ``StopIteration`` rather than
    quietly repeating the last page.
    """
    pages = [
        {
            "url": "https://www.linkedin.com/in/testuser/",
            "sections": {"main_profile": text} if text else {},
        }
        for text in texts
    ]
    if len(pages) == 1:
        return AsyncMock(return_value=pages[0])
    return AsyncMock(side_effect=pages)


def _signals(
    invite: bool = False,
    compose: bool = False,
    edit: bool = False,
    labeled_action: bool = False,
    labeled_anchor: bool = False,
    incoming_row: bool = False,
    connect_control: bool = False,
    pending_control: bool = False,
) -> ActionSignals:
    return ActionSignals(
        has_invite_anchor=invite,
        has_compose_anchor_in_action_root=compose,
        has_edit_intro_anchor=edit,
        has_labeled_action_button=labeled_action,
        has_labeled_action_anchor=labeled_anchor,
        has_incoming_action_row=incoming_row,
        has_connect_control=connect_control,
        has_pending_control=pending_control,
    )


def _menu(
    signal: str | None = "key",
    *,
    pending: bool = False,
    invite_href: str | None = None,
) -> dict[str, Any]:
    """What ``_scan_more_menu`` reports for one open More menu."""
    connect = (
        None
        if signal is None or pending
        else {"index": 2, "connect_signal": signal, "invite_href": invite_href}
    )
    return {"menus": 1, "items": [], "pending": pending, "connect": connect}


def _not_on_sent_list(actions: ConnectionActions):
    """The sent-invitations list does not name the target."""
    return patch.object(
        actions, "_invitation_is_pending", new_callable=AsyncMock, return_value=False
    )


class TestConnectWithPerson:
    async def test_connectable_navigates_deeplink_and_verifies(self, mock_page):
        """Connect via deeplink: dialog opens, submit succeeds, one light verify."""
        text = "Jane\n\n· 3rd\n\nEngineer\n\nConnect\nMore\nAbout\n"
        reads = _reads(text)
        actions = _actions(mock_page, reads)

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                side_effect=[
                    _signals(invite=True),
                    _signals(labeled_anchor=True, pending_control=True),
                ],
            ),
            patch.object(
                PageNavigator,
                "_navigate_to_page",
                new_callable=AsyncMock,
            ) as mock_nav,
            patch.object(
                actions,
                "_dialog_is_open",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                actions,
                "_click_dialog_primary_button",
                new_callable=AsyncMock,
                return_value=True,
            ),
        ):
            result = await actions.connect_with_person("testuser")

        assert result["status"] == "connected"
        assert result["state_after_send"] == "pending"
        # Initial full profile read only; verification uses a light navigation.
        reads.assert_awaited_once_with("testuser")
        nav_urls = [c.args[0] for c in mock_nav.await_args_list]
        assert len(nav_urls) == 2
        assert "preload/custom-invite" in nav_urls[0]
        assert nav_urls[1] == "https://www.linkedin.com/in/testuser/"

    async def test_connectable_send_failed_when_anchor_persists(self, mock_page):
        """Profile still exposes Connect after the light post-send read → send_failed."""
        text = "Jane\n\n· 3rd\n\nEngineer\n\nConnect\nMore\nAbout\n"
        reads = _reads(text)
        actions = _actions(mock_page, reads)

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                side_effect=[
                    _signals(invite=True),
                    _signals(invite=True),
                ],
            ),
            patch.object(PageNavigator, "_navigate_to_page", new_callable=AsyncMock),
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=True
            ),
            patch.object(
                actions,
                "_click_dialog_primary_button",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch(
                "linkedin_mcp_server.linkedin.connection_actions.asyncio.sleep",
                new_callable=AsyncMock,
            ),
            _not_on_sent_list(actions),
        ):
            result = await actions.connect_with_person("testuser")

        assert result["status"] == "send_failed"
        assert result["state_after_send"] == "connectable"
        reads.assert_awaited_once_with("testuser")

    @pytest.mark.parametrize(
        ("post_signals", "status", "state"),
        [
            (
                _signals(labeled_anchor=True, pending_control=True),
                "connected",
                "pending",
            ),
            (_signals(compose=True), "unconfirmed", "already_connected"),
        ],
        ids=["pending", "accepted-meanwhile"],
    )
    async def test_connectable_verifies_after_randomized_settle_pause(
        self, mock_page, monkeypatch, post_signals, status, state
    ):
        """After Send, _verify_sent pauses a randomized 2.5–5.0s then does one
        light profile re-read (never a second full profile read). Only pending
        reports connected; anything else is unconfirmed."""
        monkeypatch.setattr(
            "linkedin_mcp_server.linkedin.connection_actions._VERIFY_SETTLE_S",
            (2.5, 5.0),
        )
        text = "Jane\n\n· 2nd\n\nEngineer\n\nConnect\nMore\nAbout\n"
        reads = _reads(text)
        actions = _actions(mock_page, reads)

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                side_effect=[
                    _signals(invite=True),
                    post_signals,
                ],
            ),
            patch.object(
                PageNavigator, "_navigate_to_page", new_callable=AsyncMock
            ) as mock_nav,
            patch.object(
                PageSession, "check_rate_limit", new_callable=AsyncMock
            ) as mock_rl,
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=True
            ),
            patch.object(
                actions,
                "_click_dialog_primary_button",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                actions,
                "_invitation_is_pending",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch(
                "linkedin_mcp_server.linkedin.connection_actions.asyncio.sleep",
                new_callable=AsyncMock,
            ) as mock_sleep,
        ):
            result = await actions.connect_with_person("testuser")

        assert result["status"] == status
        assert result["state_after_send"] == state
        assert state in result["message"]
        reads.assert_awaited_once_with("testuser")
        mock_rl.assert_awaited_once()
        mock_sleep.assert_awaited_once()
        assert mock_sleep.await_args is not None
        slept = mock_sleep.await_args.args[0]
        assert 2.5 <= slept <= 5.0
        assert [c.args[0] for c in mock_nav.await_args_list][1] == (
            "https://www.linkedin.com/in/testuser/"
        )

    @pytest.mark.parametrize(
        "post_signals",
        [_signals(), _signals(compose=True, labeled_action=True)],
        ids=["unreadable", "follow-only"],
    )
    async def test_light_verify_without_pending_is_unconfirmed(
        self, mock_page, post_signals
    ):
        """Non-connectable, non-pending light verify without sent-list match is unconfirmed."""
        text = "Jane\n\n· 2nd\n\nEngineer\n\nConnect\nMore\nAbout\n"
        actions = _actions(mock_page, _reads(text))

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                side_effect=[
                    _signals(invite=True),
                    post_signals,
                ],
            ),
            patch.object(PageNavigator, "_navigate_to_page", new_callable=AsyncMock),
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=True
            ),
            patch.object(
                actions,
                "_click_dialog_primary_button",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch(
                "linkedin_mcp_server.linkedin.connection_actions.asyncio.sleep",
                new_callable=AsyncMock,
            ),
            _not_on_sent_list(actions),
        ):
            result = await actions.connect_with_person("testuser")

        assert result["status"] == "unconfirmed"

    async def test_connectable_no_dialog_returns_connect_unavailable(self, mock_page):
        """Deeplink opened but no dialog appeared → connect_unavailable."""
        text = "Jane\n\n· 3rd\n\nEngineer\n\nConnect\nMore\nAbout\n"
        actions = _actions(mock_page, _reads(text))

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                return_value=_signals(invite=True),
            ),
            patch.object(PageNavigator, "_navigate_to_page", new_callable=AsyncMock),
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=False
            ),
            patch.object(actions, "_dismiss_dialog", new_callable=AsyncMock),
        ):
            result = await actions.connect_with_person("testuser")

        assert result["status"] == "connect_unavailable"

    async def test_returns_already_connected_via_anchor(self, mock_page):
        """1st-degree detected via /messaging/compose anchor."""
        text = "Collin\n\n· 1st\n\nEngineer\n\nMessage\nMore\nAbout\n"
        actions = _actions(mock_page, _reads(text))

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                return_value=_signals(compose=True),
            ),
            patch.object(
                actions,
                "_invitation_is_pending",
                new_callable=AsyncMock,
                return_value=False,
            ),
        ):
            result = await actions.connect_with_person("testuser")

        assert result["status"] == "already_connected"

    async def test_reports_pending_when_sent_list_holds_the_invite(self, mock_page):
        """Message-only top card + invitation on the sent page → pending, not 1st."""
        text = "Sohrab\n\n· 2nd\n\nTalent\n\nMessage\nView in Recruiter\nMore\n"
        actions = _actions(mock_page, _reads(text))

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                return_value=_signals(compose=True),
            ),
            patch.object(
                actions,
                "_invitation_is_pending",
                new_callable=AsyncMock,
                return_value=True,
            ),
        ):
            result = await actions.connect_with_person("testuser")

        assert result["status"] == "pending"

    async def test_send_message_names_pending_when_sent_list_confirms(self, mock_page):
        """After a send, a Message-only top card is settled by the sent page."""
        text = "Sohrab\n\n· 2nd\n\nTalent\n\nMessage\nView in Recruiter\nMore\n"
        actions = _actions(mock_page, _reads(text))

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                side_effect=[
                    _signals(invite=True),
                    _signals(compose=True),
                ],
            ),
            patch.object(PageNavigator, "_navigate_to_page", new_callable=AsyncMock),
            patch(
                "linkedin_mcp_server.linkedin.connection_actions.asyncio.sleep",
                new_callable=AsyncMock,
            ),
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=True
            ),
            patch.object(
                actions,
                "_click_dialog_primary_button",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                actions,
                "_invitation_is_pending",
                new_callable=AsyncMock,
                return_value=True,
            ),
        ):
            result = await actions.connect_with_person("testuser")

        assert result["status"] == "connected"
        assert "State after send: pending" in result["message"]

    async def test_invitation_is_pending_reads_the_sent_page(self, mock_page):
        """The helper navigates to the sent page, checks rate limit, and passes names."""
        actions = _actions(mock_page)
        mock_page.url = SENT_INVITATIONS_URL

        with (
            patch.object(
                PageNavigator, "_navigate_to_page", new_callable=AsyncMock
            ) as mock_nav,
            patch.object(
                PageSession, "check_rate_limit", new_callable=AsyncMock
            ) as mock_rl,
            patch.object(
                PageSession,
                "run_on_linkedin",
                new_callable=AsyncMock,
                return_value=True,
            ) as mock_run,
        ):
            mock_page.wait_for_selector = AsyncMock()
            assert await actions._invitation_is_pending("testuser", "old-slug") is True

        nav_args = mock_nav.await_args
        run_args = mock_run.await_args
        assert nav_args is not None
        assert run_args is not None
        assert "invitation-manager/sent" in nav_args.args[0]
        mock_rl.assert_awaited_once()
        assert run_args.args[1] == ["testuser", "old-slug"]

    @pytest.mark.parametrize(
        "exc",
        [
            AuthenticationError("reauth"),
            AccountRestrictedError(),
            RateLimitError("slow down", suggested_wait_time=60),
            ProxyConnectionError("proxy down"),
            OffLinkedInLandingError("https://portal.invalid"),
        ],
        ids=["auth", "restricted", "rate-limit", "proxy", "off-linkedin"],
    )
    async def test_invitation_is_pending_reraises_operation_errors(
        self, mock_page, exc
    ):
        """LinkedInOperationError subclasses propagate instead of returning False."""
        actions = _actions(mock_page)

        with (
            patch.object(
                PageNavigator,
                "_navigate_to_page",
                new_callable=AsyncMock,
                side_effect=exc,
            ),
            pytest.raises(type(exc)),
        ):
            await actions._invitation_is_pending("testuser")

    async def test_invitation_is_pending_reraises_rate_limit_from_check(
        self, mock_page
    ):
        """check_rate_limit() runs after navigating and its RateLimitError propagates."""
        actions = _actions(mock_page)
        mock_page.url = SENT_INVITATIONS_URL

        with (
            patch.object(PageNavigator, "_navigate_to_page", new_callable=AsyncMock),
            patch.object(
                PageSession,
                "check_rate_limit",
                new_callable=AsyncMock,
                side_effect=RateLimitError("throttled", suggested_wait_time=45),
            ),
            pytest.raises(RateLimitError),
        ):
            await actions._invitation_is_pending("testuser")

    @pytest.mark.parametrize(
        "landed_url",
        [
            "https://www.linkedin.com/feed/",
            "https://www.linkedin.com/mynetwork/invitation-manager/received/",
            "https://www.linkedin.com/in/testuser/",
        ],
        ids=["feed", "received", "profile"],
    )
    async def test_invitation_is_pending_returns_false_on_wrong_path(
        self, mock_page, landed_url
    ):
        """A redirect away from /mynetwork/invitation-manager/sent never matches."""
        actions = _actions(mock_page)
        mock_page.url = landed_url

        with (
            patch.object(PageNavigator, "_navigate_to_page", new_callable=AsyncMock),
            patch.object(PageSession, "check_rate_limit", new_callable=AsyncMock),
            patch.object(
                PageSession, "run_on_linkedin", new_callable=AsyncMock
            ) as mock_run,
        ):
            assert await actions._invitation_is_pending("testuser") is False

        mock_run.assert_not_awaited()

    async def test_pending_elsewhere_checks_both_names_in_one_navigation(
        self, mock_page
    ):
        """Different username and redirected vanity are checked in one call."""
        actions = _actions(mock_page)
        with patch.object(
            actions, "_invitation_is_pending", new_callable=AsyncMock, return_value=True
        ) as mock_pending:
            assert await actions._pending_elsewhere("old-slug", "new-slug") is True

        mock_pending.assert_awaited_once_with("old-slug", "new-slug")

    async def test_returns_self_profile_via_edit_intro_anchor(self, mock_page):
        """Editing-your-own-profile anchor blocks connect attempts."""
        actions = _actions(mock_page, _reads("Daniel\n\nEdit profile\n"))

        with patch.object(
            actions,
            "_read_action_signals",
            new_callable=AsyncMock,
            return_value=_signals(edit=True),
        ):
            result = await actions.connect_with_person("testuser")

        assert result["status"] == "connect_unavailable"
        assert "own profile" in result["message"]

    async def test_connect_via_more_menu(self, mock_page):
        """Follow-primary profile with Connect under More: the deeplink's
        dialog is submitted, the way every send that landed on 7 Dec 2026
        went; the menu item is not clicked."""
        pre = "Christian\n\n· 2nd\n\nFounder\n\nFollow\nMessage\nMore\n"
        post = "Christian\n\n· 2nd\n\nFounder\n\nMessage\nPending\nMore\n"
        actions = _actions(mock_page, _reads(pre, post))

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                # 1st: follow_only (compose+labeled, no invite).
                # 2nd: post-send verification, Pending keyed.
                side_effect=[
                    _signals(compose=True, labeled_action=True),
                    _signals(compose=True, labeled_anchor=True, pending_control=True),
                ],
            ),
            patch.object(
                actions,
                "_open_more_menu",
                new_callable=AsyncMock,
                return_value=True,
            ) as mock_open_more,
            patch.object(
                actions, "_scan_more_menu", new_callable=AsyncMock, return_value=_menu()
            ),
            patch.object(
                actions,
                "_click_connect_target",
                new_callable=AsyncMock,
                return_value=True,
            ) as mock_click,
            patch.object(
                PageNavigator, "_navigate_to_page", new_callable=AsyncMock
            ) as mock_nav,
            patch.object(
                actions,
                "_dialog_is_open",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                actions,
                "_click_dialog_primary_button",
                new_callable=AsyncMock,
                return_value=True,
            ),
        ):
            result = await actions.connect_with_person("testuser")

        assert result["status"] == "connected"
        assert result["state_after_send"] == "pending"
        mock_open_more.assert_awaited_once()
        mock_click.assert_not_awaited()
        nav_urls = [c.args[0] for c in mock_nav.await_args_list]
        assert len(nav_urls) == 2
        assert "preload/custom-invite" in nav_urls[0]
        assert nav_urls[1] == "https://www.linkedin.com/in/testuser/"

    async def test_follow_only_after_more_does_not_send(self, mock_page):
        """Pending or genuinely follow-only profile: invite anchor never
        appears even after More-menu open. Critical write-gate guardrail —
        no deeplink fires, no connection request goes out."""
        text = "Public Figure\n\n· 3rd+\n\nCEO\n\nFollow\nMessage\nMore\n"
        actions = _actions(mock_page, _reads(text))

        with (
            _not_on_sent_list(actions),
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                # Both reads (initial + post-More) show no invite anchor.
                side_effect=[
                    _signals(compose=True, labeled_action=True),
                    _signals(compose=True, labeled_action=True),
                ],
            ),
            patch.object(
                actions,
                "_open_more_menu",
                new_callable=AsyncMock,
                return_value=True,
            ) as mock_open_more,
            patch.object(
                PageNavigator, "_navigate_to_page", new_callable=AsyncMock
            ) as mock_nav,
            patch.object(
                actions,
                "_submit_invite_dialog",
                new_callable=AsyncMock,
                # A successful submit, so a gate that stopped holding reports
                # the deeplink it fired rather than crashing on the mock.
                return_value=(True, False, None),
            ) as mock_submit,
        ):
            result = await actions.connect_with_person("testuser")

        assert result["status"] == "connect_unavailable"
        assert result.get("note_sent") is False or "note_sent" not in result
        mock_open_more.assert_awaited_once()
        # Critical: deeplink must NOT fire and dialog must NOT be submitted.
        mock_nav.assert_not_awaited()
        mock_submit.assert_not_awaited()

    async def test_follow_only_with_note_reports_note_limit_from_deeplink_probe(
        self, mock_page
    ):
        """A requested note may reveal Premium quota without submitting."""
        text = "Public Figure\n\n· 3rd+\n\nCEO\n\nFollow\nMessage\nMore\n"
        actions = _actions(mock_page, _reads(text))

        with (
            _not_on_sent_list(actions),
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                side_effect=[
                    _signals(compose=True, labeled_action=True),
                    _signals(compose=True, labeled_action=True),
                ],
            ),
            patch.object(
                actions,
                "_open_more_menu",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                PageNavigator, "_navigate_to_page", new_callable=AsyncMock
            ) as mock_nav,
            patch.object(
                actions,
                "_probe_invite_note_limit",
                new_callable=AsyncMock,
                return_value=PREMIUM_MESSAGE,
            ) as mock_probe,
            patch.object(
                actions,
                "_submit_invite_dialog",
                new_callable=AsyncMock,
                # A successful submit, so a gate that stopped holding reports
                # the deeplink it fired rather than crashing on the mock.
                return_value=(True, False, None),
            ) as mock_submit,
        ):
            result = await actions.connect_with_person("testuser", note="Hello")

        assert result["status"] == "custom_note_limit_reached"
        assert result["message"] == PREMIUM_MESSAGE
        assert result["note_sent"] is False
        mock_nav.assert_awaited_once()
        mock_probe.assert_awaited_once()
        mock_submit.assert_not_awaited()

    async def test_more_menu_unavailable_does_not_send(self, mock_page):
        """Action root present but no More button (unusual but possible):
        _open_more_menu returns False, no retry, no deeplink fires."""
        text = "Public Figure\n\n· 3rd+\n\nCEO\n\nFollow\nMessage\n"
        actions = _actions(mock_page, _reads(text))

        with (
            _not_on_sent_list(actions),
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                return_value=_signals(compose=True, labeled_action=True),
            ),
            patch.object(
                actions,
                "_open_more_menu",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch.object(
                PageNavigator, "_navigate_to_page", new_callable=AsyncMock
            ) as mock_nav,
            patch.object(
                actions,
                "_submit_invite_dialog",
                new_callable=AsyncMock,
                # A successful submit, so a gate that stopped holding reports
                # the deeplink it fired rather than crashing on the mock.
                return_value=(True, False, None),
            ) as mock_submit,
        ):
            result = await actions.connect_with_person("testuser")

        assert result["status"] == "connect_unavailable"
        mock_nav.assert_not_awaited()
        mock_submit.assert_not_awaited()

    async def test_returns_pending(self, mock_page):
        """Profile with a pending invitation: LinkedIn's Pending control
        (componentkey ``…state:invitation:…_pending``) in the action root.
        Returns status='pending' without firing the deeplink."""
        text = "Frank\n\n· 3rd\n\nFounder\n\nMessage\nPending\nMore\n"
        actions = _actions(mock_page, _reads(text))

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                return_value=_signals(
                    compose=True, labeled_anchor=True, pending_control=True
                ),
            ),
            patch.object(
                PageNavigator, "_navigate_to_page", new_callable=AsyncMock
            ) as mock_nav,
            patch.object(
                actions,
                "_submit_invite_dialog",
                new_callable=AsyncMock,
                # A successful submit, so a gate that stopped holding reports
                # the deeplink it fired rather than crashing on the mock.
                return_value=(True, False, None),
            ) as mock_submit,
            patch.object(
                actions, "_open_more_menu", new_callable=AsyncMock
            ) as mock_open_more,
            patch.object(
                actions, "_click_incoming_accept", new_callable=AsyncMock
            ) as mock_accept,
            patch.object(
                actions, "_invitation_is_pending", new_callable=AsyncMock
            ) as mock_sent_list,
        ):
            result = await actions.connect_with_person("testuser")

        assert result["status"] == "pending"
        # No write-path side effects, and no action taken on the invitation
        # already out: withdrawing it is what the Pending control does.
        mock_nav.assert_not_awaited()
        mock_submit.assert_not_awaited()
        mock_open_more.assert_not_awaited()
        mock_accept.assert_not_awaited()
        mock_sent_list.assert_not_awaited()

    @pytest.mark.parametrize(
        ("on_sent_list", "status"),
        [(True, "pending"), (False, "connect_unavailable")],
        ids=["listed-as-sent", "not-listed"],
    )
    async def test_unkeyed_labeled_anchor_is_not_pending_by_itself(
        self, mock_page, on_sent_list, status
    ):
        """Regression (2026-12-02): a labeled <a> in the action root used to
        mean Pending, but LinkedIn renders Connect as one too. Without a
        recognised key, Pending needs the sent-invitations list; either way
        nothing is sent."""
        text = "Rudy\n\n· 2nd\n\nEngineer\n\nConnect\nMessage\nMore\n"
        actions = _actions(mock_page, _reads(text))

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                return_value=_signals(compose=True, labeled_anchor=True),
            ),
            patch.object(
                actions,
                "_invitation_is_pending",
                new_callable=AsyncMock,
                return_value=on_sent_list,
            ) as mock_sent_list,
            patch.object(
                PageNavigator, "_navigate_to_page", new_callable=AsyncMock
            ) as mock_nav,
            patch.object(
                actions,
                "_submit_invite_dialog",
                new_callable=AsyncMock,
                return_value=(True, False, None),
            ) as mock_submit,
        ):
            result = await actions.connect_with_person("testuser")

        assert result["status"] == status
        mock_sent_list.assert_awaited_once_with("testuser")
        mock_nav.assert_not_awaited()
        mock_submit.assert_not_awaited()

    async def test_keyed_connect_in_the_top_card_opens_the_write_gate(self, mock_page):
        """Regression (2026-12-02): a keyed Connect control without the legacy
        custom-invite anchor is connectable; the deeplink sends it."""
        text = "Rudy\n\n· 2nd\n\nEngineer\n\nConnect\nMessage\nMore\n"
        post = "Rudy\n\n· 2nd\n\nEngineer\n\nMessage\nPending\nMore\n"
        actions = _actions(mock_page, _reads(text, post))

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                side_effect=[
                    _signals(compose=True, labeled_anchor=True, connect_control=True),
                    _signals(compose=True, labeled_anchor=True, pending_control=True),
                ],
            ),
            patch.object(
                actions, "_open_more_menu", new_callable=AsyncMock, return_value=True
            ) as mock_open_more,
            patch.object(
                PageNavigator, "_navigate_to_page", new_callable=AsyncMock
            ) as mock_nav,
            patch.object(
                actions,
                "_submit_invite_dialog",
                new_callable=AsyncMock,
                return_value=(True, False, None),
            ) as mock_submit,
            _not_on_sent_list(actions),
        ):
            result = await actions.connect_with_person("testuser")

        assert result["status"] == "connected"
        assert "pending" in result["message"]
        mock_open_more.assert_not_awaited()
        assert [c.args[0] for c in mock_nav.await_args_list] == [
            "https://www.linkedin.com/preload/custom-invite/?vanityName=testuser",
            "https://www.linkedin.com/in/testuser/",
        ]
        mock_submit.assert_awaited_once()

    async def test_returns_incoming_request_accepted(self, mock_page):
        """Structural detection + structural accept click, German locale."""
        pre = "Eric\n\n· 2.\n\nAachen\n\nAnnehmen\nIgnorieren\nMehr\nInfo\n"
        post = "Eric\n\n· 1.\n\nAachen\n\nNachricht\nMehr\nInfo\n"
        actions = _actions(mock_page, _reads(pre, post))

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                side_effect=[
                    _signals(incoming_row=True),
                    _signals(compose=True),
                ],
            ),
            patch.object(
                actions,
                "_click_incoming_accept",
                new_callable=AsyncMock,
                return_value=True,
            ) as mock_accept,
            patch.object(
                PageNavigator,
                "_navigate_to_page",
                new_callable=AsyncMock,
            ) as mock_nav,
            patch.object(
                actions,
                "_submit_invite_dialog",
                new_callable=AsyncMock,
            ) as mock_submit,
        ):
            result = await actions.connect_with_person("testuser")

        assert result["status"] == "accepted"
        mock_accept.assert_awaited_once()
        mock_nav.assert_not_awaited()
        mock_submit.assert_not_awaited()

    async def test_incoming_request_send_failed_when_click_fails(self, mock_page):
        """Structural accept click did not land; no locale-text guessing —
        report send_failed without navigating or clicking anything else.

        The owner holds no click-by-text helper to patch, so the claim is
        made against the page: a text fallback would have to build a
        locator, and nothing here builds one.
        """
        pre = "Eric\n\n· 2.\n\nAachen\n\nAnnehmen\nIgnorieren\nMehr\nInfo\n"
        actions = _actions(mock_page, _reads(pre))

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                return_value=_signals(incoming_row=True),
            ),
            patch.object(
                actions,
                "_click_incoming_accept",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch.object(
                PageNavigator,
                "_navigate_to_page",
                new_callable=AsyncMock,
            ) as mock_nav,
        ):
            result = await actions.connect_with_person("testuser")

        assert result["status"] == "send_failed"
        mock_nav.assert_not_awaited()
        mock_page.locator.assert_not_called()

    async def test_incoming_request_send_failed_when_no_first_degree(self, mock_page):
        """Accept clicked but profile never transitions to 1st-degree."""
        pre = "Eric\n\n· 2.\n\nAachen\n\nAnnehmen\nIgnorieren\nMehr\nInfo\n"
        actions = _actions(mock_page, _reads(pre, pre, pre))

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                return_value=_signals(incoming_row=True),
            ),
            patch.object(
                actions,
                "_click_incoming_accept",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch(
                "linkedin_mcp_server.linkedin.connection_actions.asyncio.sleep",
                new_callable=AsyncMock,
            ),
        ):
            result = await actions.connect_with_person("testuser")

        assert result["status"] == "send_failed"

    async def test_incoming_request_accepted_on_settle_retry(self, mock_page):
        """The first post-click read still renders the old top card;
        the settle retry sees the 1st-degree state and reports accepted."""
        pre = "Eric\n\n· 2.\n\nAachen\n\nAnnehmen\nIgnorieren\nMehr\nInfo\n"
        post = "Eric\n\n· 1.\n\nAachen\n\nNachricht\nMehr\nInfo\n"
        actions = _actions(mock_page, _reads(pre, pre, post))

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                side_effect=[
                    _signals(incoming_row=True),
                    _signals(incoming_row=True),
                    _signals(compose=True),
                ],
            ),
            patch.object(
                actions,
                "_click_incoming_accept",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch(
                "linkedin_mcp_server.linkedin.connection_actions.asyncio.sleep",
                new_callable=AsyncMock,
            ) as mock_sleep,
        ):
            result = await actions.connect_with_person("testuser")

        assert result["status"] == "accepted"
        mock_sleep.assert_awaited_once()

    async def test_returns_unavailable_when_no_signals_and_text(self, mock_page):
        """No structural signals, no actionable text → connect_unavailable."""
        text = "Public Figure\n\n· 3rd+\n\nCEO\n\nFollow\nMore\nAbout\n"
        actions = _actions(mock_page, _reads(text))

        with (
            _not_on_sent_list(actions),
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                return_value=_signals(),
            ),
            patch.object(PageNavigator, "_navigate_to_page", new_callable=AsyncMock),
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=False
            ),
            patch.object(actions, "_dismiss_dialog", new_callable=AsyncMock),
        ):
            result = await actions.connect_with_person("testuser")

        # follow_only path goes through deeplink; no dialog opens → unavailable
        assert result["status"] == "connect_unavailable"

    async def test_returns_unavailable_on_empty_page(self, mock_page):
        actions = _actions(mock_page, _reads(""))

        result = await actions.connect_with_person("testuser")

        assert result["status"] == "unavailable"

    async def test_normalizes_before_its_own_downstream_use(self, mock_page):
        """The traversal case cannot see this one.

        The person workflow normalizes too, so removing this workflow's own
        call still raises on "../../feed". A full URL is what separates
        them: the read would succeed while the invite deeplink and the
        action-signal selectors kept receiving the URL where they expect
        the vanity.
        """
        read = _reads("text")
        actions = _actions(mock_page, read)
        seen: list[str] = []

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                side_effect=lambda username: seen.append(username) or _signals(),
            ),
            patch.object(PageNavigator, "_navigate_to_page", new_callable=AsyncMock),
        ):
            await actions.connect_with_person(
                "https://de.linkedin.com/in/williamhgates"
            )

        assert seen == ["williamhgates"]
        read.assert_awaited_once_with("williamhgates")


class TestInviteDialog:
    async def test_premium_upsell_message_reads_linkedin_dialog_text(self, mock_page):
        """Premium upsell detection returns LinkedIn's raw dialog text."""
        actions = _actions(mock_page)
        premium_link = MagicMock()
        premium_link.wait_for = AsyncMock(return_value=None)
        premium_link.is_visible = AsyncMock(return_value=True)
        premium_link.inner_text = AsyncMock(return_value="fallback")
        premium_link.first = premium_link
        mock_page.locator.return_value = premium_link
        mock_page.evaluate = AsyncMock(return_value=PREMIUM_MESSAGE)

        result = await actions._get_premium_upsell_message(timeout=1234)

        assert result == PREMIUM_MESSAGE
        mock_page.locator.assert_called_once_with(_DIALOG_PREMIUM_LINK_SELECTOR)
        premium_link.wait_for.assert_awaited_once_with(state="visible", timeout=1234)

    async def test_reports_premium_after_add_note(self, mock_page):
        """Add-note Premium upsell is a note-limit block, not no-dialog."""
        actions = _actions(mock_page)
        textarea = MagicMock()
        textarea.count = AsyncMock(return_value=0)
        mock_page.locator.return_value = textarea
        mock_page.wait_for_selector = AsyncMock(
            side_effect=PlaywrightTimeoutError("textarea timeout")
        )

        with (
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=True
            ),
            patch.object(
                actions,
                "_click_dialog_secondary_button",
                new_callable=AsyncMock,
                return_value=True,
            ) as add_note,
            patch.object(
                actions,
                "_get_premium_upsell_message",
                new_callable=AsyncMock,
                return_value=PREMIUM_MESSAGE,
            ) as mock_message,
            patch.object(
                actions, "_dismiss_dialog", new_callable=AsyncMock
            ) as mock_dismiss,
        ):
            result = await actions._submit_invite_dialog("Hello")

        assert result == (False, False, PREMIUM_MESSAGE)
        add_note.assert_awaited_once()
        mock_message.assert_awaited_once()
        mock_dismiss.assert_awaited_once()

    async def test_note_sent_despite_premium_banner_when_textarea_appears(
        self, mock_page
    ):
        """A Premium nudge banner alongside a live textarea is not a block.

        LinkedIn renders the "N personalized invitations remaining" /
        Activate Premium banner on this step as a persistent upsell nudge,
        not only when the free quota is truly exhausted, and it can still be
        in the DOM for a moment right after a successful Send, before it
        unmounts with the closing dialog. The regression this guards: an
        earlier version bailed the instant that banner was detectable —
        either the moment the textarea appeared, or the moment Send
        succeeded — silently dropping the note on every single send that
        rendered it, independent of actual remaining quota.

        ``_get_premium_upsell_message`` is mocked to always return a message
        (a banner that is genuinely detectable start to finish), so a
        version that still gates either check on banner presence alone
        fails this test; only gating on textarea absence / dialog staying
        open lets it pass.
        """
        actions = _actions(mock_page)
        textarea = MagicMock()
        textarea.count = AsyncMock(return_value=0)
        add_note_button = held_in(MagicMock())
        add_note_button.click = AsyncMock(return_value=None)
        buttons = MagicMock()
        buttons.count = AsyncMock(return_value=2)
        buttons.nth.return_value = add_note_button

        def locator_for(selector: str):
            return textarea if "textarea" in selector else buttons

        mock_page.locator.side_effect = locator_for
        dialog_open = {"value": True}

        async def wait_selector(selector: str, **_kwargs):
            if "data-mcp-invite-dialog" in selector:
                dialog_open["value"] = False

        async def upsell_while_open(*_args, **_kwargs):
            # Benign nudge banner lives inside the invite dialog and unmounts
            # once the dialog closes.
            return PREMIUM_MESSAGE if dialog_open["value"] else None

        mock_page.wait_for_selector = AsyncMock(side_effect=wait_selector)

        with (
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=True
            ),
            patch.object(
                actions,
                "_fill_dialog_textarea",
                new_callable=AsyncMock,
                return_value=True,
            ) as mock_fill,
            patch.object(
                actions,
                "_click_dialog_primary_button",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                actions,
                "_get_premium_upsell_message",
                new_callable=AsyncMock,
                side_effect=upsell_while_open,
            ) as mock_message,
        ):
            result = await actions._submit_invite_dialog("Hello")

        # Proves the reveal-step bail is gone: the code must reach the fill
        # call rather than returning the instant the banner is detectable.
        mock_fill.assert_awaited_once_with("Hello")
        assert result == (True, True, None)
        # Only the brief post-close replacement check runs (seeing None once the
        # invite dialog closed); the reveal step never called it.
        mock_message.assert_awaited_once_with(timeout=500)

    @pytest.mark.parametrize(
        "recount",
        [1, RuntimeError("count failed")],
        ids=["textarea-mounted", "recount-failed"],
    )
    async def test_failed_fill_beside_a_mounted_textarea_is_not_a_note_limit(
        self, mock_page, recount
    ):
        """A fill that fails while the textarea may still be there sends nothing.

        The Premium nudge banner is detectable throughout, so reading it
        after any failed fill reported ``custom_note_limit_reached`` for an
        account with quota left (observed live: the dialog said three
        personalized invitations remained). A recount that fails proves no
        absence, so it reports no quota either.
        """
        actions = _actions(mock_page)
        textarea = MagicMock()
        textarea.count = AsyncMock(side_effect=[1, recount])
        mock_page.locator.return_value = textarea

        with (
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=True
            ),
            patch.object(
                actions,
                "_fill_dialog_textarea",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch.object(
                actions,
                "_get_premium_upsell_message",
                new_callable=AsyncMock,
                return_value=PREMIUM_MESSAGE,
            ),
            patch.object(
                actions, "_click_dialog_primary_button", new_callable=AsyncMock
            ) as mock_send,
            patch.object(
                actions, "_dismiss_dialog", new_callable=AsyncMock
            ) as mock_dismiss,
        ):
            result = await actions._submit_invite_dialog("Hello")

        assert result == (False, False, None)
        mock_send.assert_not_called()
        mock_dismiss.assert_awaited_once()

    async def test_failed_fill_after_the_upsell_replaced_the_textarea(self, mock_page):
        """The upsell taking the textarea's place is still a note limit."""
        actions = _actions(mock_page)
        textarea = MagicMock()
        # Mounted when the dialog opens, gone once the fill has failed.
        textarea.count = AsyncMock(side_effect=[1, 0])
        mock_page.locator.return_value = textarea

        with (
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=True
            ),
            patch.object(
                actions,
                "_fill_dialog_textarea",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch.object(
                actions,
                "_get_premium_upsell_message",
                new_callable=AsyncMock,
                return_value=PREMIUM_MESSAGE,
            ),
            patch.object(
                actions, "_dismiss_dialog", new_callable=AsyncMock
            ) as mock_dismiss,
        ):
            result = await actions._submit_invite_dialog("Hello")

        assert result == (False, False, PREMIUM_MESSAGE)
        mock_dismiss.assert_awaited_once()

    async def test_failed_fill_beside_a_hidden_textarea_is_a_note_limit(
        self, mock_page
    ):
        """A textarea the upsell left mounted but hidden is no note field."""
        actions = _actions(mock_page)
        mounted = MagicMock()
        mounted.count = AsyncMock(return_value=1)
        shown = MagicMock()
        shown.count = AsyncMock(return_value=0)

        def locator_for(selector: str):
            return shown if "visible" in selector else mounted

        mock_page.locator.side_effect = locator_for

        with (
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=True
            ),
            patch.object(
                actions,
                "_fill_dialog_textarea",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch.object(
                actions,
                "_get_premium_upsell_message",
                new_callable=AsyncMock,
                return_value=PREMIUM_MESSAGE,
            ),
            patch.object(actions, "_dismiss_dialog", new_callable=AsyncMock),
        ):
            result = await actions._submit_invite_dialog("Hello")

        assert result == (False, False, PREMIUM_MESSAGE)

    async def test_reports_premium_after_send_click_failure(self, mock_page):
        """Premium upsell intercepting the Send click is a note-limit block.

        When LinkedIn swaps the invite dialog for the Premium upsell at the
        moment of submit, the original primary button is detached or pointer-
        event covered, so ``_click_dialog_primary_button`` and the keyboard
        fallback both fail. Without the post-click upsell probe the caller
        would dismiss the dialog and report ``connect_unavailable`` even
        though LinkedIn's raw quota message is sitting in the visible modal.
        """
        actions = _actions(mock_page)

        # Textarea already exposed so the reveal/fill branch succeeds and the
        # test focuses on the post-submit failure path.
        textarea = MagicMock()
        textarea.count = AsyncMock(return_value=1)
        textarea.first = textarea
        textarea.fill = AsyncMock()

        buttons = MagicMock()
        buttons.count = AsyncMock(return_value=2)
        primary_button = held_in(MagicMock())
        primary_button.focus = AsyncMock()
        buttons.nth.return_value = primary_button

        def locator_for(selector: str):
            return textarea if "textarea" in selector else buttons

        mock_page.locator.side_effect = locator_for
        mock_page.keyboard = MagicMock()
        mock_page.keyboard.press = AsyncMock()

        message = "You're out of free custom notes. Bypass the limit with Premium..."

        with (
            patch.object(
                actions,
                "_dialog_is_open",
                new_callable=AsyncMock,
                # First call: dialog open at entry. Second call: still open
                # after the keyboard fallback, so sent remains False.
                side_effect=[True, True],
            ),
            patch.object(
                actions,
                "_fill_dialog_textarea",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                actions,
                "_click_dialog_primary_button",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch.object(
                actions,
                "_get_premium_upsell_message",
                new_callable=AsyncMock,
                return_value=message,
            ) as mock_message,
            patch.object(
                actions, "_dismiss_dialog", new_callable=AsyncMock
            ) as mock_dismiss,
        ):
            result = await actions._submit_invite_dialog("Hello")

        assert result == (False, False, message)
        mock_message.assert_awaited_once()
        mock_dismiss.assert_awaited_once()

    async def test_reports_premium_after_an_accepted_send_click(self, mock_page):
        """A Send click that succeeds is not yet a note that was delivered.

        LinkedIn accepts the click and then swaps the invite dialog for the
        quota upsell modal, which matches the same dialog selector as the
        invite dialog it replaced — so the close-wait genuinely times out
        rather than resolving, and that timeout is the real, structural
        signal (no label text read) that distinguishes this from a benign
        nudge banner that closes with the dialog on a real send. Reporting
        this as a send would tell the caller a note reached a member who
        never got one, and the two earlier upsell probes cannot see it: both
        sit on failure paths.
        """
        actions = _actions(mock_page)

        textarea = MagicMock()
        textarea.count = AsyncMock(return_value=1)
        textarea.first = textarea
        textarea.fill = AsyncMock()
        mock_page.locator.return_value = textarea
        # The close-wait times out: the upsell modal that replaced the
        # invite dialog still matches _DIALOG_SELECTOR, so it never becomes
        # "hidden".
        mock_page.wait_for_selector = AsyncMock(
            side_effect=PlaywrightTimeoutError("dialog still open")
        )

        with (
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=True
            ),
            patch.object(
                actions,
                "_fill_dialog_textarea",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                actions,
                "_click_dialog_primary_button",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                actions,
                "_get_premium_upsell_message",
                new_callable=AsyncMock,
                return_value=PREMIUM_MESSAGE,
            ) as mock_message,
            patch.object(
                actions, "_dismiss_dialog", new_callable=AsyncMock
            ) as mock_dismiss,
        ):
            result = await actions._submit_invite_dialog("Hello")

        assert result == (False, False, PREMIUM_MESSAGE)
        mock_message.assert_awaited_once()
        mock_dismiss.assert_awaited_once()
        # The close wait is what proves this is the blocked path: it is
        # attempted and times out, which is the real signal gating the
        # premium check below it.
        mock_page.wait_for_selector.assert_awaited_once()

    async def test_the_quota_probe_never_clicks_the_primary_button(self, mock_page):
        """The probe opens the note editor via _settle_invite_dialog +
        _click_dialog_secondary_button and never clicks the primary button."""
        actions = _actions(mock_page)
        textarea = MagicMock()
        textarea.count = AsyncMock(return_value=0)
        mock_page.locator.return_value = textarea
        mock_page.wait_for_selector = AsyncMock()
        clicked_attrs: list[str] = []

        async def record_click(attr: str, **_kwargs) -> bool:
            clicked_attrs.append(attr)
            return True

        with (
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=True
            ),
            patch.object(
                actions,
                "_scan_invite_dialog",
                new_callable=AsyncMock,
                return_value={"found": True, "primary": True, "secondary": True},
            ),
            patch.object(
                actions,
                "_click_marked",
                new_callable=AsyncMock,
                side_effect=record_click,
            ),
            patch.object(
                actions,
                "_click_dialog_primary_button",
                new_callable=AsyncMock,
            ) as mock_primary,
            patch.object(
                actions,
                "_get_premium_upsell_message",
                new_callable=AsyncMock,
                # Nothing before the note editor opens, the quota block after.
                side_effect=[None, PREMIUM_MESSAGE],
            ),
            patch.object(
                actions, "_dismiss_dialog", new_callable=AsyncMock
            ) as mock_dismiss,
        ):
            message = await actions._probe_invite_note_limit()

        assert message == PREMIUM_MESSAGE
        assert clicked_attrs == [INVITE_SECONDARY_ATTR]
        assert INVITE_PRIMARY_ATTR not in clicked_attrs
        mock_primary.assert_not_awaited()
        mock_dismiss.assert_awaited_once()

    async def test_reports_replacement_premium_upsell_after_dialog_closes(
        self, mock_page
    ):
        """A visible Premium upsell dialog mounting after the invite dialog
        closes is reported as a note-limit block."""
        actions = _actions(mock_page)
        textarea = MagicMock()
        textarea.count = AsyncMock(return_value=1)
        mock_page.locator.return_value = textarea
        # Marked invite dialog closes cleanly.
        mock_page.wait_for_selector = AsyncMock(return_value=None)

        with (
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=True
            ),
            patch.object(
                actions,
                "_fill_dialog_textarea",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                actions,
                "_click_dialog_primary_button",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                actions,
                "_get_premium_upsell_message",
                new_callable=AsyncMock,
                return_value=PREMIUM_MESSAGE,
            ) as mock_message,
            patch.object(
                actions, "_dismiss_dialog", new_callable=AsyncMock
            ) as mock_dismiss,
        ):
            result = await actions._submit_invite_dialog("Hello")

        assert result == (True, False, PREMIUM_MESSAGE)
        mock_message.assert_awaited_once_with(timeout=500)
        mock_dismiss.assert_awaited_once()

    @pytest.mark.parametrize(
        ("enabled", "aria_disabled", "expected_sent"),
        [
            (False, None, False),
            (True, "true", False),
            (True, None, True),
        ],
        ids=["disabled-prop", "aria-disabled", "enabled"],
    )
    async def test_enter_fallback_requires_enabled_primary_button(
        self, mock_page, enabled, aria_disabled, expected_sent
    ):
        """Enter fallback runs only when button.is_enabled() and aria-disabled != 'true'."""
        actions = _actions(mock_page)
        button = held_in(MagicMock())
        button.count = AsyncMock(return_value=1)
        button.first = button
        button.is_enabled = AsyncMock(return_value=enabled)
        button.get_attribute = AsyncMock(return_value=aria_disabled)
        button.press = AsyncMock()
        mock_page.locator.return_value = button

        with (
            patch.object(
                actions,
                "_scan_invite_dialog",
                new_callable=AsyncMock,
                return_value={
                    "found": True,
                    "primary": True,
                    "primary_disabled": False,
                },
            ),
            patch.object(
                actions, "_click_marked", new_callable=AsyncMock, return_value=False
            ),
        ):
            sent = await actions._click_dialog_primary_button()

        assert sent is expected_sent
        if expected_sent:
            button.press.assert_awaited_once_with("Enter")
        else:
            button.press.assert_not_awaited()

    async def test_polls_for_send_to_enable_after_filling_note(
        self, mock_page, monkeypatch
    ):
        """After filling a note, _submit_invite_dialog polls until Send enables."""
        monkeypatch.setattr(
            "linkedin_mcp_server.linkedin.connection_actions._NOTE_SEND_ENABLE_INTERVAL_S",
            0,
        )
        actions = _actions(mock_page)
        textarea = MagicMock()
        textarea.count = AsyncMock(return_value=1)
        mock_page.locator.return_value = textarea
        mock_page.wait_for_selector = AsyncMock(return_value=None)

        scans = [
            # _settle_invite_dialog (timeout=0 -> 1 call)
            {"found": True, "primary": True, "primary_disabled": True},
            # _wait_primary_enabled poll 1 (still disabled)
            {"found": True, "primary": True, "primary_disabled": True},
            # _wait_primary_enabled poll 2 (enabled!)
            {"found": True, "primary": True, "primary_disabled": False},
            # _click_dialog_primary_button scan
            {"found": True, "primary": True, "primary_disabled": False},
        ]

        with (
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=True
            ),
            patch.object(
                actions,
                "_scan_invite_dialog",
                new_callable=AsyncMock,
                side_effect=scans,
            ),
            patch.object(
                actions,
                "_fill_dialog_textarea",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                actions, "_click_marked", new_callable=AsyncMock, return_value=True
            ) as mock_click,
            patch.object(
                actions,
                "_get_premium_upsell_message",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            result = await actions._submit_invite_dialog("Hello")

        assert result == (True, True, None)
        mock_click.assert_awaited_once_with(INVITE_PRIMARY_ATTR, timeout=5000)

    async def test_a_note_reveals_the_textarea_before_send(self, mock_page):
        """With a note, "Add a note" (the footer button before Send) is
        clicked first, the note is filled, and only then is Send clicked.
        Which footer button is which is ``INVITE_DIALOG_SCAN_JS``'s call,
        covered against a real DOM in ``tests/test_invite_dialog_dom.py``."""
        actions = _actions(mock_page)
        order: list[str] = []
        textarea_visible = {"value": False}

        async def reveal():
            order.append("add_note")
            textarea_visible["value"] = True
            return True

        async def fill(value):
            order.append(f"fill:{value}")
            return True

        async def send(**_kwargs):
            order.append("send")
            return True

        textarea_locator = MagicMock()
        textarea_locator.count = AsyncMock(
            side_effect=lambda: 1 if textarea_visible["value"] else 0
        )
        mock_page.locator = MagicMock(return_value=textarea_locator)
        mock_page.wait_for_selector = AsyncMock()

        with (
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=True
            ),
            patch.object(actions, "_click_dialog_secondary_button", side_effect=reveal),
            patch.object(actions, "_fill_dialog_textarea", side_effect=fill),
            patch.object(actions, "_click_dialog_primary_button", side_effect=send),
            patch.object(
                actions,
                "_get_premium_upsell_message",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            result = await actions._submit_invite_dialog("Hi from a test")

        assert result == (True, True, None)
        assert order == ["add_note", "fill:Hi from a test", "send"]

    async def test_a_send_that_was_not_clicked_is_not_submitted(self, mock_page):
        """No usable Send button (none in the footer, or disabled): nothing
        is reported submitted and the dialog is dismissed."""
        actions = _actions(mock_page)
        with (
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=True
            ),
            patch.object(
                actions,
                "_scan_invite_dialog",
                new_callable=AsyncMock,
                return_value={"found": True, "primary": True, "primary_disabled": True},
            ),
            patch.object(actions, "_click_marked", new_callable=AsyncMock) as click,
            patch.object(actions, "_dismiss_dialog", new_callable=AsyncMock) as dismiss,
        ):
            result = await actions._submit_invite_dialog(None)

        assert result == (False, False, None)
        click.assert_not_awaited()
        dismiss.assert_awaited_once()


class TestMoreMenuAndFallback:
    """The More-menu path for every state without a visible Connect, the
    click fallback when the deeplink dialog does not submit, and dry_run."""

    TEXT = "Pat\n\n· 2nd\n\nCTO\n\nMessage\nFollow\nMore\n"
    POST = "Pat\n\n· 2nd\n\nCTO\n\nMessage\nPending\nMore\n"
    FOLLOW = _signals(compose=True, labeled_action=True)
    PENDING = _signals(compose=True, labeled_anchor=True, pending_control=True)
    TOP_CONNECT = _signals(compose=True, labeled_anchor=True, connect_control=True)

    def _patches(self, actions, *, signals, menu=None, click=True, submit=None):
        return (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                side_effect=signals,
            ),
            patch.object(
                actions,
                "_open_more_menu",
                new_callable=AsyncMock,
                return_value=menu is not None,
            ),
            patch.object(
                actions,
                "_scan_more_menu",
                new_callable=AsyncMock,
                return_value=menu or {},
            ),
            patch.object(
                actions,
                "_click_connect_target",
                new_callable=AsyncMock,
                return_value=click,
            ),
            patch.object(
                actions,
                "_mark_top_card_connect",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch.object(actions, "_press_escape", new_callable=AsyncMock),
            patch.object(PageNavigator, "_navigate_to_page", new_callable=AsyncMock),
            patch.object(
                actions,
                "_submit_invite_dialog",
                new_callable=AsyncMock,
                side_effect=submit or [(True, False, None)],
            ),
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=True
            ),
            patch.object(
                actions,
                "_probe_invite_note_limit",
                new_callable=AsyncMock,
                return_value=None,
            ),
        )

    async def _run(self, actions, patches, *, on_sent_list=False, **kwargs):
        from contextlib import ExitStack

        with ExitStack() as stack:
            mocks = [stack.enter_context(p) for p in patches]
            stack.enter_context(
                patch.object(
                    actions,
                    "_invitation_is_pending",
                    new_callable=AsyncMock,
                    return_value=on_sent_list,
                )
            )
            result = await actions.connect_with_person("testuser", **kwargs)
        names = [
            "signals",
            "open_more",
            "scan",
            "click",
            "mark_top",
            "escape",
            "nav",
            "submit",
            "dialog",
            "probe",
        ]
        return result, dict(zip(names, mocks, strict=True))

    @pytest.mark.parametrize(
        "first",
        [
            # A labeled anchor that carries no recognised key (unavailable):
            # the old flow never opened More for it.
            _signals(compose=True, labeled_anchor=True),
            # Message only, structurally 1st-degree: Connect in More means not.
            _signals(compose=True),
            # No action root found at all.
            _signals(),
        ],
        ids=["unavailable-labeled-anchor", "reads-connected", "no-action-root"],
    )
    async def test_more_menu_is_tried_whatever_the_state(self, mock_page, first):
        actions = _actions(mock_page, _reads(self.TEXT, self.POST))
        result, m = await self._run(
            actions, self._patches(actions, signals=[first, self.PENDING], menu=_menu())
        )

        assert result["status"] == "connected", result
        m["open_more"].assert_awaited_once()
        m["scan"].assert_awaited_with("testuser", mark=False)
        m["click"].assert_not_awaited()
        m["submit"].assert_awaited_once()
        assert [c.args[0] for c in m["nav"].await_args_list] == [
            "https://www.linkedin.com/preload/custom-invite/?vanityName=testuser",
            "https://www.linkedin.com/in/testuser/",
        ]

    async def test_a_connected_profile_with_no_connect_in_more_is_connected(
        self, mock_page
    ):
        actions = _actions(mock_page, _reads(self.TEXT))
        result, m = await self._run(
            actions,
            self._patches(actions, signals=[_signals(compose=True)], menu=_menu(None)),
        )

        assert result["status"] == "already_connected"
        m["click"].assert_not_awaited()
        m["submit"].assert_not_awaited()

    async def test_pending_in_the_menu_is_pending_and_nothing_is_clicked(
        self, mock_page
    ):
        actions = _actions(mock_page, _reads(self.TEXT))
        result, m = await self._run(
            actions,
            self._patches(actions, signals=[self.FOLLOW], menu=_menu(pending=True)),
        )

        assert result["status"] == "pending"
        m["click"].assert_not_awaited()
        m["nav"].assert_not_awaited()
        m["submit"].assert_not_awaited()

    async def test_dry_run_stops_before_the_connect_click(self, mock_page):
        actions = _actions(mock_page, _reads(self.TEXT))
        result, m = await self._run(
            actions,
            self._patches(actions, signals=[self.FOLLOW], menu=_menu()),
            note="Hi",
            dry_run=True,
        )

        assert result["status"] == "dry_run"
        assert result["dry_run"] is True
        assert result["detection"]["connect_via"] == "more_menu"
        assert result["detection"]["state"] == "follow_only"
        m["scan"].assert_awaited_with("testuser", mark=False)
        m["click"].assert_not_awaited()
        m["submit"].assert_not_awaited()
        m["probe"].assert_not_awaited()
        # The only page it opens is the deeplink, to look at the dialog.
        m["nav"].assert_awaited_once_with(
            "https://www.linkedin.com/preload/custom-invite/?vanityName=testuser"
        )
        assert "invite_dialog" in result["detection"]

    async def test_dry_run_with_connect_in_the_top_card_only_looks_at_the_dialog(
        self, mock_page
    ):
        actions = _actions(mock_page, _reads(self.TEXT))
        result, m = await self._run(
            actions, self._patches(actions, signals=[self.TOP_CONNECT]), dry_run=True
        )

        assert result["status"] == "dry_run"
        assert result["detection"]["connect_via"] == "top_card"
        m["nav"].assert_awaited_once_with(
            "https://www.linkedin.com/preload/custom-invite/?vanityName=testuser"
        )
        m["submit"].assert_not_awaited()
        m["click"].assert_not_awaited()

    async def test_dry_run_reports_pending_and_connected_as_they_are(self, mock_page):
        actions = _actions(mock_page, _reads(self.TEXT))
        result, _ = await self._run(
            actions, self._patches(actions, signals=[self.PENDING]), dry_run=True
        )
        assert (result["status"], result["dry_run"]) == ("pending", True)

    async def test_dry_run_never_accepts_an_incoming_invitation(self, mock_page):
        actions = _actions(mock_page, _reads(self.TEXT))
        with patch.object(
            actions, "_click_incoming_accept", new_callable=AsyncMock
        ) as accept:
            result, _ = await self._run(
                actions,
                self._patches(actions, signals=[_signals(incoming_row=True)]),
                dry_run=True,
            )
        assert result["status"] == "dry_run"
        accept.assert_not_awaited()

    async def test_dry_run_without_connect_anywhere_is_connect_unavailable(
        self, mock_page
    ):
        actions = _actions(mock_page, _reads(self.TEXT))
        result, m = await self._run(
            actions,
            self._patches(actions, signals=[self.FOLLOW], menu=_menu(None)),
            note="Hi",
            dry_run=True,
        )
        assert result["status"] == "connect_unavailable"
        m["probe"].assert_not_awaited()

    async def test_a_deeplink_dialog_that_does_not_submit_falls_back_to_the_menu(
        self, mock_page
    ):
        # jennyungca / cmckewon on 2026-12-05: Connect found, the deeplink's
        # dialog never submitted, and the call gave up.
        actions = _actions(mock_page, _reads(self.TEXT, self.TEXT, self.POST))
        result, m = await self._run(
            actions,
            self._patches(
                actions,
                signals=[self.TOP_CONNECT, self.TOP_CONNECT, self.PENDING],
                menu=_menu(),
                submit=[(False, False, None), (True, False, None)],
            ),
        )

        assert result["status"] == "connected", result
        m["mark_top"].assert_awaited_once()
        m["click"].assert_awaited_once()
        assert m["submit"].await_count == 2
        assert [c.args[0] for c in m["nav"].await_args_list] == [
            "https://www.linkedin.com/preload/custom-invite/?vanityName=testuser",
            "https://www.linkedin.com/in/testuser/",
        ]

    async def test_a_failed_deeplink_that_landed_anyway_is_not_sent_again(
        self, mock_page
    ):
        actions = _actions(mock_page, _reads(self.TEXT, self.POST))
        result, m = await self._run(
            actions,
            self._patches(
                actions,
                signals=[self.TOP_CONNECT, self.PENDING],
                menu=_menu(),
                submit=[(False, False, None)],
            ),
        )

        assert result["status"] == "connected"
        assert "pending" in result["message"]
        m["click"].assert_not_awaited()
        m["open_more"].assert_not_awaited()
        assert m["submit"].await_count == 1

    async def test_a_menu_click_without_a_dialog_that_landed_is_not_resent(
        self, mock_page
    ):
        actions = _actions(mock_page, _reads(self.TEXT, self.TEXT, self.POST))
        patches = self._patches(
            actions,
            signals=[self.FOLLOW, self.FOLLOW, self.PENDING],
            menu=_menu(),
            submit=[(False, False, None)],
        )
        patches = patches[:8] + (
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=False
            ),
            patches[9],
        )
        result, m = await self._run(actions, patches)

        assert result["status"] == "connected"
        assert "without a dialog" in result["message"]
        m["click"].assert_awaited_once()
        m["nav"].assert_awaited_once()  # the deeplink, before the click
        m["submit"].assert_awaited_once()

    async def test_a_menu_click_without_a_dialog_never_reopens_the_deeplink(
        self, mock_page
    ):
        actions = _actions(mock_page, _reads(self.TEXT, self.TEXT, self.TEXT))
        patches = self._patches(
            actions,
            signals=[self.FOLLOW, self.FOLLOW, self.TOP_CONNECT],
            menu=_menu(
                invite_href="https://www.linkedin.com/preload/custom-invite/?vanityName=testuser"
            ),
            submit=[(False, False, None)],
        )
        patches = patches[:8] + (
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=False
            ),
            patches[9],
        )
        result, m = await self._run(actions, patches)

        assert result["status"] == "connect_unavailable"
        m["click"].assert_awaited_once()
        m["nav"].assert_awaited_once_with(
            "https://www.linkedin.com/preload/custom-invite/?vanityName=testuser"
        )
        m["submit"].assert_awaited_once()

    async def test_the_note_limit_is_surfaced_on_the_menu_path(self, mock_page):
        actions = _actions(mock_page, _reads(self.TEXT))
        result, m = await self._run(
            actions,
            self._patches(
                actions,
                signals=[self.FOLLOW],
                menu=_menu(),
                submit=[(False, False, PREMIUM_MESSAGE)],
            ),
            note="Hello",
        )

        assert result["status"] == "custom_note_limit_reached"
        assert result["message"] == PREMIUM_MESSAGE
        assert result["note_sent"] is False

    # The 7 Dec 2026 false sends (anthonypolselli, eila-ogle-a59a12b6, ...):
    # Connect under More, the dialog "submitted", the profile read
    # follow_only afterwards, and the invitation never reached the sent list.
    async def test_a_send_that_reads_follow_only_afterwards_is_unconfirmed(
        self, mock_page
    ):
        actions = _actions(mock_page, _reads(self.TEXT, self.TEXT, self.TEXT))
        result, m = await self._run(
            actions,
            self._patches(
                actions, signals=[self.FOLLOW, self.FOLLOW, self.FOLLOW], menu=_menu()
            ),
        )

        assert result["status"] == "unconfirmed", result
        assert result["state_after_send"] == "follow_only"
        assert "follow_only" in result["message"]
        m["submit"].assert_awaited_once()

    async def test_a_send_on_the_sent_list_is_connected_whatever_the_profile_reads(
        self, mock_page
    ):
        actions = _actions(mock_page, _reads(self.TEXT, self.TEXT, self.TEXT))
        result, _ = await self._run(
            actions,
            self._patches(
                actions, signals=[self.FOLLOW, self.FOLLOW, self.FOLLOW], menu=_menu()
            ),
            on_sent_list=True,
        )

        assert result["status"] == "connected", result
        assert result["state_after_send"] == "pending"

    async def test_a_more_menu_deeplink_that_does_not_submit_falls_back_to_the_click(
        self, mock_page
    ):
        actions = _actions(mock_page, _reads(self.TEXT, self.TEXT, self.POST))
        result, m = await self._run(
            actions,
            self._patches(
                actions,
                signals=[self.FOLLOW, self.FOLLOW, self.PENDING],
                menu=_menu(),
                submit=[(False, False, None), (True, False, None)],
            ),
        )

        assert result["status"] == "connected", result
        assert [c.args[0] for c in m["nav"].await_args_list] == [
            "https://www.linkedin.com/preload/custom-invite/?vanityName=testuser",
            "https://www.linkedin.com/in/testuser/",
        ]
        m["click"].assert_awaited_once()
        assert m["submit"].await_count == 2
        assert m["open_more"].await_count == 2

    async def test_a_more_menu_deeplink_failure_that_landed_is_not_clicked_again(
        self, mock_page
    ):
        actions = _actions(mock_page, _reads(self.TEXT, self.POST))
        result, m = await self._run(
            actions,
            self._patches(
                actions,
                signals=[self.FOLLOW, self.PENDING],
                menu=_menu(),
                submit=[(False, False, None)],
            ),
        )

        assert result["status"] == "connected"
        assert result["state_after_send"] == "pending"
        m["click"].assert_not_awaited()
        assert m["open_more"].await_count == 1

    async def test_top_card_fallback_pending_in_more_menu_returns_connected(
        self, mock_page
    ):
        """Top-card deeplink didn't submit, re-read shows no top-card Connect,
        and the More-menu fallback finds Pending → connected (not connect_unavailable)."""
        actions = _actions(mock_page, _reads(self.TEXT, self.TEXT))
        result, m = await self._run(
            actions,
            self._patches(
                actions,
                signals=[self.TOP_CONNECT, self.FOLLOW],
                menu=_menu(pending=True),
                submit=[(False, False, None)],
            ),
        )

        assert result["status"] == "connected"
        assert result["state_after_send"] == "pending"
        m["click"].assert_not_awaited()

    async def test_more_menu_fallback_pending_on_sent_list_returns_connected(
        self, mock_page
    ):
        """More-menu deeplink didn't submit, retry menu has no Connect/Pending,
        but sent list holds the invitation → connected (not pre-send pending)."""
        actions = _actions(mock_page, _reads(self.TEXT, self.TEXT))
        patches = list(
            self._patches(
                actions,
                signals=[self.FOLLOW, self.FOLLOW],
                menu=_menu(),
                submit=[(False, False, None)],
            )
        )
        # First More-menu scan (mark=False) finds Connect; retry scans (mark=True) see none.
        patches[2] = patch.object(
            actions,
            "_scan_more_menu",
            new_callable=AsyncMock,
            side_effect=lambda _u, *, mark: _menu() if not mark else _menu(None),
        )
        result, m = await self._run(actions, tuple(patches), on_sent_list=True)

        assert result["status"] == "connected"
        assert result["state_after_send"] == "pending"
        m["click"].assert_not_awaited()


class TestVerifySentResilienceAndPostCloseUpsell:
    """M1: _verify_sent tolerates non-operational exceptions on the light re-read;
    M2: a visible upsell after a closed invite dialog verifies before reporting
    custom_note_limit_reached."""

    @pytest.mark.parametrize(
        ("on_sent_list", "expected_status", "expected_state"),
        [
            (False, "unconfirmed", "unknown"),
            (True, "connected", "pending"),
        ],
        ids=["not-on-sent-list", "confirmed-on-sent-list"],
    )
    async def test_verify_sent_catches_playwright_timeout_and_falls_back_to_sent_list(
        self, mock_page, on_sent_list, expected_status, expected_state
    ):
        """A Playwright timeout on the post-send light re-read does not escape;
        it falls through to the sent-list check, returning connected or
        unconfirmed with state_after_send='unknown'."""
        actions = _actions(mock_page, _reads("Jane\n\nConnect\nMore\n"))

        async def nav_side_effect(url: str) -> None:
            if "/in/testuser/" in url:
                raise PlaywrightTimeoutError("profile reload timed out")

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                return_value=_signals(invite=True),
            ),
            patch.object(
                PageNavigator,
                "_navigate_to_page",
                new_callable=AsyncMock,
                side_effect=nav_side_effect,
            ),
            patch.object(
                actions,
                "_submit_invite_dialog",
                new_callable=AsyncMock,
                return_value=(True, False, None),
            ),
            patch.object(
                actions,
                "_invitation_is_pending",
                new_callable=AsyncMock,
                return_value=on_sent_list,
            ) as mock_sent_list,
        ):
            result = await actions.connect_with_person("testuser")

        assert result["status"] == expected_status
        assert result["state_after_send"] == expected_state
        if not on_sent_list:
            assert "unknown" in result["message"]
        mock_sent_list.assert_awaited_once()

    async def test_verify_sent_catches_signal_read_exception_as_unknown(
        self, mock_page
    ):
        """A non-operational error while reading signals falls through to the
        sent list and reports state_after_send='unknown' when not pending."""
        actions = _actions(mock_page, _reads("Jane\n\nConnect\nMore\n"))

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                side_effect=[_signals(invite=True), RuntimeError("detached frame")],
            ),
            patch.object(PageNavigator, "_navigate_to_page", new_callable=AsyncMock),
            patch.object(PageSession, "check_rate_limit", new_callable=AsyncMock),
            patch.object(
                actions,
                "_submit_invite_dialog",
                new_callable=AsyncMock,
                return_value=(True, False, None),
            ),
            _not_on_sent_list(actions),
        ):
            result = await actions.connect_with_person("testuser")

        assert result["status"] == "unconfirmed"
        assert result["state_after_send"] == "unknown"

    @pytest.mark.parametrize(
        "exc",
        [
            AuthenticationError("session expired"),
            AccountRestrictedError(),
            OffLinkedInLandingError("https://portal.invalid"),
        ],
        ids=["auth", "restricted", "off-linkedin"],
    )
    async def test_verify_sent_reraises_operation_errors(self, mock_page, exc):
        """LinkedInOperationError subclasses on the post-send re-read still raise."""
        actions = _actions(mock_page, _reads("Jane\n\nConnect\nMore\n"))

        async def nav_side_effect(url: str) -> None:
            if "/in/testuser/" in url:
                raise exc

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                return_value=_signals(invite=True),
            ),
            patch.object(
                PageNavigator,
                "_navigate_to_page",
                new_callable=AsyncMock,
                side_effect=nav_side_effect,
            ),
            patch.object(
                actions,
                "_submit_invite_dialog",
                new_callable=AsyncMock,
                return_value=(True, False, None),
            ),
            pytest.raises(type(exc)),
        ):
            await actions.connect_with_person("testuser")

    async def test_post_close_upsell_verifies_and_returns_connected_when_pending(
        self, mock_page
    ):
        """When Send closed the dialog and a visible upsell appeared, verify
        first; if LinkedIn shows pending, report connected (not note limit)."""
        actions = _actions(mock_page, _reads("Jane\n\nConnect\nMore\n"))
        textarea = MagicMock()
        textarea.count = AsyncMock(return_value=1)
        mock_page.locator.return_value = textarea
        # Marked invite dialog closes cleanly.
        mock_page.wait_for_selector = AsyncMock(return_value=None)

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                side_effect=[
                    _signals(invite=True),
                    _signals(labeled_anchor=True, pending_control=True),
                ],
            ),
            patch.object(
                PageNavigator, "_navigate_to_page", new_callable=AsyncMock
            ) as mock_nav,
            patch.object(PageSession, "check_rate_limit", new_callable=AsyncMock),
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=True
            ),
            patch.object(
                actions,
                "_fill_dialog_textarea",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                actions,
                "_click_dialog_primary_button",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                actions,
                "_get_premium_upsell_message",
                new_callable=AsyncMock,
                return_value=PREMIUM_MESSAGE,
            ),
            patch.object(actions, "_dismiss_dialog", new_callable=AsyncMock),
        ):
            result = await actions.connect_with_person("testuser", note="Hello")

        assert result["status"] == "connected"
        assert result["note_sent"] is False
        assert result["state_after_send"] == "pending"
        assert [c.args[0] for c in mock_nav.await_args_list][1] == (
            "https://www.linkedin.com/in/testuser/"
        )

    async def test_post_close_upsell_returns_note_limit_when_not_pending(
        self, mock_page
    ):
        """When Send closed the dialog, a visible upsell appeared, and
        verification shows no pending invitation, report custom_note_limit_reached."""
        actions = _actions(mock_page, _reads("Jane\n\nConnect\nMore\n"))
        textarea = MagicMock()
        textarea.count = AsyncMock(return_value=1)
        mock_page.locator.return_value = textarea
        mock_page.wait_for_selector = AsyncMock(return_value=None)

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                side_effect=[
                    _signals(invite=True),
                    _signals(invite=True),
                ],
            ),
            patch.object(
                PageNavigator, "_navigate_to_page", new_callable=AsyncMock
            ) as mock_nav,
            patch.object(PageSession, "check_rate_limit", new_callable=AsyncMock),
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=True
            ),
            patch.object(
                actions,
                "_fill_dialog_textarea",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                actions,
                "_click_dialog_primary_button",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                actions,
                "_get_premium_upsell_message",
                new_callable=AsyncMock,
                return_value=PREMIUM_MESSAGE,
            ),
            patch.object(actions, "_dismiss_dialog", new_callable=AsyncMock),
            _not_on_sent_list(actions) as mock_sent_list,
        ):
            result = await actions.connect_with_person("testuser", note="Hello")

        assert result["status"] == "custom_note_limit_reached"
        assert result["message"] == PREMIUM_MESSAGE
        assert result["note_sent"] is False
        assert result["state_after_send"] == "connectable"
        assert [c.args[0] for c in mock_nav.await_args_list][1] == (
            "https://www.linkedin.com/in/testuser/"
        )
        mock_sent_list.assert_awaited_once()

    async def test_in_place_upsell_when_dialog_did_not_close_skips_verify(
        self, mock_page
    ):
        """When the invite dialog did NOT close and showed the upsell in place,
        custom_note_limit_reached returns immediately without verifying."""
        actions = _actions(mock_page, _reads("Jane\n\nConnect\nMore\n"))
        textarea = MagicMock()
        textarea.count = AsyncMock(return_value=1)
        mock_page.locator.return_value = textarea
        # Close wait times out -> upsell in place, dialog did NOT close.
        mock_page.wait_for_selector = AsyncMock(
            side_effect=PlaywrightTimeoutError("dialog still open")
        )

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                return_value=_signals(invite=True),
            ),
            patch.object(
                PageNavigator, "_navigate_to_page", new_callable=AsyncMock
            ) as mock_nav,
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=True
            ),
            patch.object(
                actions,
                "_fill_dialog_textarea",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                actions,
                "_click_dialog_primary_button",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                actions,
                "_get_premium_upsell_message",
                new_callable=AsyncMock,
                return_value=PREMIUM_MESSAGE,
            ),
            patch.object(actions, "_dismiss_dialog", new_callable=AsyncMock),
            _not_on_sent_list(actions) as mock_sent_list,
        ):
            result = await actions.connect_with_person("testuser", note="Hello")

        assert result["status"] == "custom_note_limit_reached"
        assert result["message"] == PREMIUM_MESSAGE
        assert result["note_sent"] is False
        assert "state_after_send" not in result
        # Only navigated once (to the deeplink); never re-read the profile.
        mock_nav.assert_awaited_once()
        mock_sent_list.assert_not_awaited()


class TestThrottleRaisesRateLimit:
    """Page-level throttling observed during connect_with_person raises
    RateLimitError so error_handler feeds the paging guard instead of masking
    it as a non-confirmed status, while beacon/subresource 429s do not."""

    @staticmethod
    def _record_429(
        page: Any,
        *,
        retry_after: int | None = None,
        resource_type: str = "document",
        main_frame: bool = True,
        url: str = "https://www.linkedin.com/in/testuser/",
    ) -> None:
        headers = {"retry-after": str(retry_after)} if retry_after is not None else {}
        req = MagicMock(resource_type=resource_type)
        frame = page.main_frame if main_frame else MagicMock()
        response = MagicMock(
            status=429,
            url=url,
            headers=headers,
            request=req,
            frame=frame,
        )
        record_throttle(response, page=page)

    async def test_pre_send_section_error_rate_limit_raises(self, mock_page):
        """A main_profile section_error with error_type=='rate_limit' raises
        RateLimitError without the post-send caveat."""
        read = AsyncMock(
            return_value={
                "url": "https://www.linkedin.com/in/testuser/",
                "sections": {},
                "section_errors": {
                    "main_profile": {
                        "error_type": "rate_limit",
                        "error_message": "[Rate limited] blocked",
                    }
                },
            }
        )
        actions = _actions(mock_page, read)

        with pytest.raises(RateLimitError) as caught:
            await actions.connect_with_person("testuser")

        assert caught.value.suggested_wait_time == 300
        assert caught.value.caveat is None

    async def test_pre_send_document_429_raises_with_retry_after(self, mock_page):
        """A main-frame document 429 during pre-send checks raises RateLimitError
        with Retry-After and no post-send caveat."""
        actions = _actions(mock_page, _reads("Jane\n\nFollow\nMore\n"))

        with (
            browser_call_record(),
            _not_on_sent_list(actions),
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                return_value=_signals(),
            ),
            patch.object(
                actions, "_open_more_menu", new_callable=AsyncMock, return_value=False
            ),
        ):
            self._record_429(mock_page, retry_after=90, resource_type="document")
            with pytest.raises(RateLimitError) as caught:
                await actions.connect_with_person("testuser")

        assert caught.value.suggested_wait_time == 90
        assert caught.value.caveat is None

    @pytest.mark.parametrize(
        ("resource_type", "main_frame"),
        [
            ("beacon", True),
            ("fetch", True),
            ("document", False),
        ],
        ids=["beacon", "fetch", "subframe-document"],
    )
    async def test_beacon_or_subframe_429_does_not_raise_pre_send(
        self, mock_page, resource_type, main_frame
    ):
        """Subresource/beacon or subframe 429s alone do not trigger RateLimitError."""
        actions = _actions(mock_page, _reads("Jane\n\nFollow\nMore\n"))

        with (
            browser_call_record(),
            _not_on_sent_list(actions),
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                return_value=_signals(),
            ),
            patch.object(
                actions, "_open_more_menu", new_callable=AsyncMock, return_value=False
            ),
        ):
            self._record_429(
                mock_page,
                retry_after=90,
                resource_type=resource_type,
                main_frame=main_frame,
                url="https://www.linkedin.com/li/track",
            )
            result = await actions.connect_with_person("testuser")

        assert result["status"] == "connect_unavailable"

    async def test_beacon_429_before_send_does_not_raise_on_unconfirmed(
        self, mock_page
    ):
        """A beacon 429 recorded before Send is clicked does not turn a later
        unconfirmed send into a RateLimitError."""
        actions = _actions(mock_page, _reads("Jane\n\nConnect\nMore\n"))
        mock_page.wait_for_selector = AsyncMock(return_value=None)

        with (
            browser_call_record(),
            _not_on_sent_list(actions),
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                side_effect=[
                    _signals(invite=True),
                    _signals(compose=True, labeled_action=True),
                ],
            ),
            patch.object(PageNavigator, "_navigate_to_page", new_callable=AsyncMock),
            patch.object(PageSession, "check_rate_limit", new_callable=AsyncMock),
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=True
            ),
            patch.object(
                actions,
                "_settle_invite_dialog",
                new_callable=AsyncMock,
                return_value={},
            ),
            patch.object(
                actions,
                "_click_dialog_primary_button",
                new_callable=AsyncMock,
                return_value=True,
            ),
        ):
            # Recorded before Send is clicked (e.g. during profile/dialog load).
            self._record_429(
                mock_page,
                retry_after=180,
                resource_type="beacon",
                url="https://www.linkedin.com/li/track",
            )
            result = await actions.connect_with_person("testuser")

        assert result["status"] == "unconfirmed"

    @pytest.mark.parametrize("resource_type", ["xhr", "fetch"], ids=["xhr", "fetch"])
    async def test_xhr_or_fetch_429_after_send_raises_with_caveat(
        self, mock_page, resource_type
    ):
        """An XHR/fetch 429 after Send is clicked (the invite submit request
        itself) raises RateLimitError WITH the post-send caveat, even when a
        pre-send beacon 429 also occurred earlier in the call."""
        actions = _actions(mock_page, _reads("Jane\n\nConnect\nMore\n"))
        mock_page.wait_for_selector = AsyncMock(return_value=None)

        async def click_send_triggers_xhr_429():
            self._record_429(
                mock_page,
                retry_after=180,
                resource_type=resource_type,
                url="https://www.linkedin.com/voyager/api/growth/normInvitations",
            )
            return True

        with (
            browser_call_record(),
            _not_on_sent_list(actions),
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                side_effect=[
                    _signals(invite=True),
                    _signals(compose=True, labeled_action=True),
                ],
            ),
            patch.object(PageNavigator, "_navigate_to_page", new_callable=AsyncMock),
            patch.object(PageSession, "check_rate_limit", new_callable=AsyncMock),
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=True
            ),
            patch.object(
                actions,
                "_settle_invite_dialog",
                new_callable=AsyncMock,
                return_value={},
            ),
            patch.object(
                actions,
                "_click_dialog_primary_button",
                side_effect=click_send_triggers_xhr_429,
            ),
        ):
            # Earlier pre-send beacon 429 must not mask the post-send XHR 429.
            self._record_429(
                mock_page,
                retry_after=60,
                resource_type="beacon",
                url="https://www.linkedin.com/li/track",
            )
            with pytest.raises(RateLimitError) as caught:
                await actions.connect_with_person("testuser")

        assert caught.value.suggested_wait_time == 180
        assert caught.value.caveat == (
            "An invitation may have been sent; check get_sent_invitations before retrying."
        )
        assert "/voyager/api/growth/normInvitations" in str(caught.value)

    async def test_throttle_mark_resets_between_connect_calls(self, mock_page):
        """A send mark from an earlier connect_with_person call does not carry
        over to a later call on the same ConnectionActions instance."""
        actions = _actions(
            mock_page,
            _reads("Jane\n\nConnect\nMore\n", "Bob\n\nConnect\nMore\n"),
        )
        mock_page.wait_for_selector = AsyncMock(return_value=None)

        # Call 1: clicks Send and confirms pending (sets _throttle_mark_at_send = 0).
        with (
            browser_call_record(),
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                side_effect=[
                    _signals(invite=True),
                    _signals(labeled_anchor=True, pending_control=True),
                ],
            ),
            patch.object(PageNavigator, "_navigate_to_page", new_callable=AsyncMock),
            patch.object(PageSession, "check_rate_limit", new_callable=AsyncMock),
            patch.object(
                actions, "_dialog_is_open", new_callable=AsyncMock, return_value=True
            ),
            patch.object(
                actions,
                "_settle_invite_dialog",
                new_callable=AsyncMock,
                return_value={},
            ),
            patch.object(
                actions,
                "_click_dialog_primary_button",
                new_callable=AsyncMock,
                return_value=True,
            ),
        ):
            first = await actions.connect_with_person("jane")
        assert first["status"] == "connected"

        # Call 2: starts a fresh call where the mark is reset; a beacon 429
        # without a Send mark from this call must not raise.
        with (
            browser_call_record(),
            _not_on_sent_list(actions),
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                side_effect=[
                    _signals(invite=True),
                    _signals(compose=True, labeled_action=True),
                ],
            ),
            patch.object(PageNavigator, "_navigate_to_page", new_callable=AsyncMock),
            patch.object(PageSession, "check_rate_limit", new_callable=AsyncMock),
            patch.object(
                actions,
                "_submit_invite_dialog",
                new_callable=AsyncMock,
                return_value=(True, False, None),
            ),
        ):
            self._record_429(
                mock_page,
                retry_after=90,
                resource_type="beacon",
                url="https://www.linkedin.com/li/track",
            )
            second = await actions.connect_with_person("bob")

        assert second["status"] == "unconfirmed"

    @pytest.mark.parametrize(
        "post_signals",
        [_signals(compose=True, labeled_action=True), _signals(invite=True)],
        ids=["unconfirmed", "send_failed"],
    )
    async def test_post_send_document_429_raises_with_caveat(
        self, mock_page, post_signals
    ):
        """A main-frame document 429 during a send that did not confirm raises
        RateLimitError WITH the post-send caveat."""
        actions = _actions(mock_page, _reads("Jane\n\nConnect\nMore\n"))

        async def submit_and_throttle(_note):
            self._record_429(mock_page, retry_after=180, resource_type="document")
            return True, False, None

        with (
            browser_call_record(),
            _not_on_sent_list(actions),
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                side_effect=[_signals(invite=True), post_signals],
            ),
            patch.object(PageNavigator, "_navigate_to_page", new_callable=AsyncMock),
            patch.object(
                actions, "_submit_invite_dialog", side_effect=submit_and_throttle
            ),
        ):
            with pytest.raises(RateLimitError) as caught:
                await actions.connect_with_person("testuser")

        assert caught.value.suggested_wait_time == 180
        assert caught.value.caveat == (
            "An invitation may have been sent; check get_sent_invitations before retrying."
        )

    async def test_post_send_check_rate_limit_attaches_caveat(self, mock_page):
        """A RateLimitError from check_rate_limit during _verify_sent carries
        the post-send caveat."""
        actions = _actions(mock_page, _reads("Jane\n\nConnect\nMore\n"))

        with (
            patch.object(
                actions,
                "_read_action_signals",
                new_callable=AsyncMock,
                return_value=_signals(invite=True),
            ),
            patch.object(PageNavigator, "_navigate_to_page", new_callable=AsyncMock),
            patch.object(
                actions,
                "_submit_invite_dialog",
                new_callable=AsyncMock,
                return_value=(True, False, None),
            ),
            patch.object(
                PageSession,
                "check_rate_limit",
                new_callable=AsyncMock,
                side_effect=RateLimitError("Rate limit page", suggested_wait_time=60),
            ),
            pytest.raises(RateLimitError) as caught,
        ):
            await actions.connect_with_person("testuser")

        assert caught.value.suggested_wait_time == 60
        assert caught.value.caveat == (
            "An invitation may have been sent; check get_sent_invitations before retrying."
        )
