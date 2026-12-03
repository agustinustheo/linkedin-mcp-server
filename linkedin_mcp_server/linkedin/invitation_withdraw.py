"""Withdraw one pending sent invitation from the invitation manager.

The only module that presses anything on the invitation manager; the reader in
``invitations.py`` stays read-only by construction. One call makes at most one
Withdraw click and at most one confirmation click, and never repeats either:
whatever happens after the first click is reported, not retried.

Order of a call:

1. Walk the sent list (the reader's own paced walk) until the card linking
   the member is rendered, or the list ends (``not_found``).
2. Inside that card, mark the one control that opens the confirmation. The
   card is bounded structurally: walking up from the member's link, the
   first ancestor holding a control, and never one linking another entity.
   The control is an anchor back to the invitation manager (measured in
   November 2026: sent cards carry a Withdraw anchor linking to the sent
   page), or failing that one unexpanded button. Anything else is ambiguous
   and nothing is clicked.
3. Click it, then read the dialog that opened *before* confirming: a
   challenge route, a 429/999 response, a frame (CAPTCHA), a Premium link
   (an invitation-limit upsell), a text field, or a warning phrase from the
   per-locale table all stop the call with nothing confirmed.
4. Confirm with the dialog's last button, LinkedIn's primary action, as the
   invite dialog in ``connection_actions.py`` does.
5. Reload the list and walk it again; only a walk that reaches the end
   without the member reports ``withdrawn``.

Detection rests on URL patterns, attribute presence and structural counts,
per the AGENTS.md LinkedIn Page Rules. The one text signal, the warning
phrases, is a table keyed by ``document.documentElement.lang`` and only ever
stops a call, never lets one proceed.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

from patchright.async_api import TimeoutError as PlaywrightTimeoutError

from linkedin_mcp_server.core import throttle
from linkedin_mcp_server.core.destination import linkedin_element
from linkedin_mcp_server.core.exceptions import (
    AccountRestrictedError,
    AuthenticationError,
    LinkedInOperationError,
    OffLinkedInLandingError,
    RateLimitError,
)
from linkedin_mcp_server.core.pacing import (
    PagingGuard,
    PagingHaltedError,
    PagingRefusedError,
    halt_on_barrier,
    paging_guard,
)
from linkedin_mcp_server.linkedin.connection_actions import _DIALOG_SELECTOR
from linkedin_mcp_server.linkedin.identifiers import normalize_person_identifier
from linkedin_mcp_server.linkedin.invitations import (
    INVITATION_MANAGER_URLS,
    InvitationsReader,
)
from linkedin_mcp_server.linkedin.navigation import PageNavigator
from linkedin_mcp_server.linkedin.session import PageSession

logger = logging.getLogger(__name__)

WithdrawStatus = Literal[
    "withdrawn", "not_found", "rate_limited", "checkpoint", "error", "dry_run"
]

#: Attributes the page script sets on the controls it chose, so the click goes
#: through a real locator (trusted events, a LinkedIn-document check) at
#: exactly the element the structural read picked.
_CONTROL_MARK = "data-linkedin-mcp-withdraw"
_CONFIRM_MARK = "data-linkedin-mcp-withdraw-confirm"

#: A walk deep enough to reach any card one call can load; the reader's
#: scroll cap and time budget end it first.
_WHOLE_LIST = 10_000
_DIALOG_TIMEOUT_MS = 5000
_DIALOG_CLOSE_TIMEOUT_MS = 5000
#: Pause after the confirmation before the list is loaded again, so the
#: reload does not race LinkedIn's own write.
_SETTLE_SECONDS = 2.0
#: Share of the tool timeout the first walk may use; verification gets the rest.
_FIND_SHARE = 0.5

#: Words of a LinkedIn warning, per page language. Only ever a reason to stop:
#: a dialog that matches nothing here is still checked structurally first, and
#: a page language with no entry relies on those checks alone. The withdraw
#: confirmation itself ("you won't be able to resend ... for up to 3 weeks")
#: matches none of them.
_WARNING_PHRASES: dict[str, dict[str, tuple[str, ...]]] = {
    "en": {
        "rate_limited": (
            "weekly limit",
            "weekly invitation limit",
            "invitation limit",
            "too many",
            "try again later",
            "slow down",
            "rate limit",
        ),
        "checkpoint": (
            "unusual activity",
            "security verification",
            "verify your identity",
            "let's do a quick security check",
            "captcha",
            "restricted",
        ),
    },
}

# Find the card linking ``key`` and mark its one Withdraw control. Returns
# {state, text?, control?}: state is "marked", "no_card", "linked_other"
# (the walk up met another entity before any control) or "ambiguous".
_MARK_CONTROL_JS = r"""
({ key, mark }) => {
  const canon = (v) => {
    try { return decodeURIComponent(v).replace(/^\/+|\/+$/g, '').toLowerCase(); }
    catch (e) { return v.replace(/^\/+|\/+$/g, '').toLowerCase(); }
  };
  const ENTITY = /^\/(in|company|showcase|school|newsletters)\/[^/]+/;
  const entityKey = (a) => {
    try {
      const m = new URL(a.getAttribute('href'), location.href).pathname.match(ENTITY);
      return m ? m[0] + '/' : null;
    } catch (e) { return null; }
  };
  const main = document.querySelector('main');
  if (!main) return { state: 'no_card' };
  for (const old of document.querySelectorAll(`[${mark}]`)) old.removeAttribute(mark);
  const want = canon(key);
  const own = [...main.querySelectorAll('a[href]')].filter((a) => {
    const k = entityKey(a);
    return k && canon(k) === want;
  });
  if (!own.length) return { state: 'no_card' };
  const isOwn = (a) => { const k = entityKey(a); return !k || canon(k) === want; };
  const managerAnchors = (el) => [...el.querySelectorAll('a[href]')].filter((a) => {
    if (entityKey(a)) return false;
    try {
      return new URL(a.getAttribute('href'), location.href)
        .pathname.startsWith('/mynetwork/invitation-manager/');
    } catch (e) { return false; }
  });
  const plainButtons = (el) =>
    [...el.querySelectorAll('button')].filter((b) => !b.hasAttribute('aria-expanded'));
  let el = own[0];
  while (el && el.parentElement && el !== main) {
    el = el.parentElement;
    if (el === main) break;
    if (![...el.querySelectorAll('a[href]')].every(isOwn)) {
      return { state: 'linked_other' };
    }
    const anchors = managerAnchors(el);
    const buttons = plainButtons(el);
    let picked = null;
    if (anchors.length === 1) picked = anchors[0];
    else if (anchors.length > 1) return { state: 'ambiguous', count: anchors.length };
    else if (buttons.length === 1) picked = buttons[0];
    else if (buttons.length > 1) return { state: 'ambiguous', count: buttons.length };
    if (picked) {
      picked.setAttribute(mark, '1');
      picked.scrollIntoView({ block: 'center' });
      let path = null;
      if (picked.tagName === 'A') {
        try { path = new URL(picked.getAttribute('href'), location.href).pathname; }
        catch (e) { path = null; }
      }
      return {
        state: 'marked',
        text: (el.innerText || '').trim(),
        control: { tag: picked.tagName.toLowerCase(), path },
      };
    }
  }
  return { state: 'no_control' };
}
"""

# Read the open confirmation dialog without touching it, and mark its last
# button. Messaging overlays are excluded by the selector, as for invites.
_READ_DIALOG_JS = r"""
({ selector, mark }) => {
  for (const old of document.querySelectorAll(`[${mark}]`)) old.removeAttribute(mark);
  const dialogs = [...document.querySelectorAll(selector)].filter((d) => {
    const r = d.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  });
  const lang = (document.documentElement.lang || '').toLowerCase();
  if (dialogs.length !== 1) return { dialogs: dialogs.length, lang };
  const d = dialogs[0];
  const buttons = [...d.querySelectorAll('button, [role="button"]')];
  if (buttons.length) buttons[buttons.length - 1].setAttribute(mark, '1');
  return {
    dialogs: 1,
    lang,
    buttons: buttons.length,
    frames: d.querySelectorAll('iframe').length,
    premium: d.querySelectorAll('a[href*="/premium/"]').length,
    fields: d.querySelectorAll('textarea, input:not([type="hidden"]):not([type="checkbox"])').length,
    text: (d.innerText || '').trim().slice(0, 600),
  };
}
"""

# Visible alerts and toasts after the confirmation, for the warning table.
_READ_ALERTS_JS = r"""
() => ({
  lang: (document.documentElement.lang || '').toLowerCase(),
  text: [...document.querySelectorAll('[role="alert"], [role="alertdialog"], [aria-live="assertive"]')]
    .map((el) => (el.innerText || '').trim()).filter(Boolean).join('\n').slice(0, 600),
})
"""


def warning_in(text: str, lang: str) -> Literal["rate_limited", "checkpoint"] | None:
    """Which warning *text* reads as in page language *lang*, if any.

    A page that names no language is held to every table: the phrases can
    only stop a call, so checking more of them is never less safe. A page in
    a language with no table is left to the structural checks.
    """
    code = (lang or "").split("-", 1)[0].lower()
    if code:
        tables = [_WARNING_PHRASES[code]] if code in _WARNING_PHRASES else []
    else:
        tables = list(_WARNING_PHRASES.values())
    if not tables or not text:
        return None
    lowered = text.casefold()
    # Checkpoint first: a challenge that also mentions a limit is a challenge.
    for status in ("checkpoint", "rate_limited"):
        if any(phrase in lowered for table in tables for phrase in table[status]):
            return status
    return None


class _Stop(Exception):
    """End the call with *status*; raised only before the confirmation click."""

    def __init__(self, status: WithdrawStatus, reason: str):
        super().__init__(reason)
        self.status = status
        self.reason = reason


class InvitationWithdrawer:
    """Withdraw one sent invitation, at most one click of each kind per call."""

    def __init__(
        self,
        session: PageSession,
        navigator: PageNavigator,
        reader: InvitationsReader,
    ):
        self._session = session
        self._navigator = navigator
        self._reader = reader

    async def withdraw(
        self,
        profile_url: str,
        *,
        dry_run: bool = False,
        guard: PagingGuard | None = None,
        tool_timeout: float | None = None,
    ) -> dict[str, Any]:
        """Withdraw the pending invitation to *profile_url*.

        Returns:
            ``{url, profile_url, username, status, reason?, entry?}``.
            ``status`` is ``withdrawn``, ``not_found``, ``rate_limited``,
            ``checkpoint``, ``error`` or, with *dry_run*, ``dry_run`` (found,
            control identified, nothing clicked). Every status but
            ``withdrawn`` carries ``reason``. ``confirmed`` says whether the
            confirmation was clicked, so an ``error`` after it is known to
            need a look rather than another call.

        Raises:
            InvalidReferenceError: When *profile_url* names no person.
        """
        username = normalize_person_identifier(profile_url)
        key = f"/in/{username}/"
        guard = guard or paging_guard()
        result: dict[str, Any] = {
            "url": INVITATION_MANAGER_URLS["sent"],
            "profile_url": f"https://www.linkedin.com{key}",
            "username": username,
            "confirmed": False,
        }
        started = self._session.monotonic()
        throttled_before = throttle.throttled_count()

        def remaining() -> float | None:
            if tool_timeout is None:
                return None
            return max(0.0, tool_timeout - (self._session.monotonic() - started))

        try:
            found = await self._find(key, guard, tool_timeout, _FIND_SHARE)
            if found is not None:
                return {**result, **found}
            marked = await self._mark_control(key)
            result["entry"] = marked.get("text", "")
            result["control"] = marked.get("control")
            if dry_run:
                return {
                    **result,
                    "status": "dry_run",
                    "reason": (
                        "Found the pending invitation and its Withdraw control; "
                        "dry_run is set, so nothing was clicked."
                    ),
                }
            await self._click_marked(_CONTROL_MARK, "the Withdraw control")
            await self._check_after_click(guard, throttled_before)
            await self._read_confirmation(guard, throttled_before)
            await self._click_marked(_CONFIRM_MARK, "the confirmation button")
        except _Stop as stop:
            await self._close_dialog()
            return {**result, "status": stop.status, "reason": stop.reason}
        except OffLinkedInLandingError as e:
            return {**result, "status": "error", "reason": str(e)[:300]}

        # From here on the confirmation was clicked: nothing is clicked again.
        result["confirmed"] = True
        after = await self._after_confirm(guard, throttled_before)
        if after is not None:
            return {**result, **after}
        await self._session.delay(_SETTLE_SECONDS)
        verdict = await self._verify(key, guard, remaining())
        return {**result, **verdict}

    async def _find(
        self, key: str, guard: PagingGuard, tool_timeout: float | None, share: float
    ) -> dict[str, Any] | None:
        """Walk the list to *key*; None when its card is rendered, else a status."""
        try:
            walk = await self._reader._walk(
                "sent",
                wanted=_WHOLE_LIST,
                offset=0,
                guard=guard,
                tool_timeout=None if tool_timeout is None else tool_timeout * share,
                until_key=key,
            )
        except LinkedInOperationError as e:
            return _refusal(e)
        if walk.reason == "found":
            return None
        return _walk_status(walk.reason, walk.section_errors, len(walk.cards))

    async def _mark_control(self, key: str) -> dict[str, Any]:
        found = await self._session.run_on_linkedin(
            _MARK_CONTROL_JS, {"key": key, "mark": _CONTROL_MARK}
        )
        state = found.get("state") if isinstance(found, dict) else None
        if state == "marked":
            return found
        reasons = {
            "no_card": "The invitation's card was listed, then could not be found "
            "on the page again.",
            "linked_other": "The invitation's card could not be told apart from "
            "its neighbours.",
            "ambiguous": "The invitation's card holds more than one control that "
            "could be Withdraw.",
            "no_control": "No Withdraw control was found in the invitation's card.",
        }
        raise _Stop(
            "error",
            f"{reasons.get(str(state), 'The card could not be read.')} "
            "Nothing was clicked.",
        )

    async def _click_marked(self, mark: str, what: str) -> None:
        locator = self._session.page.locator(f"[{mark}]")
        try:
            async with linkedin_element(locator.first, timeout=5000) as control:
                await control.click(timeout=5000)
        except OffLinkedInLandingError:
            raise
        except Exception as e:
            confirming = mark == _CONFIRM_MARK
            raise _Stop(
                "error",
                f"Clicking {what} failed ({type(e).__name__}). "
                + (
                    "The confirmation was not clicked."
                    if confirming
                    else "Nothing was clicked."
                ),
            ) from e

    async def _barriers(self, guard: PagingGuard, throttled_before: int) -> None:
        """Raise ``_Stop`` on a challenge, restriction or throttle seen so far."""
        if throttle.throttled_count() > throttled_before:
            guard.note_throttled(throttle.throttled_retry_after())
            raise _Stop(
                "rate_limited",
                "LinkedIn answered with HTTP 429/999 during the call.",
            )
        try:
            await self._session.check_rate_limit()
            await self._navigator._raise_if_auth_barrier(self._session.page.url)
        except LinkedInOperationError as e:
            refusal = _refusal_with_guard(guard, e)
            if refusal is None:
                raise
            raise _Stop(refusal["status"], refusal["reason"]) from e

    async def _check_after_click(
        self, guard: PagingGuard, throttled_before: int
    ) -> None:
        await self._barriers(guard, throttled_before)
        try:
            await self._session.page.wait_for_selector(
                _DIALOG_SELECTOR, state="visible", timeout=_DIALOG_TIMEOUT_MS
            )
        except PlaywrightTimeoutError:
            await self._barriers(guard, throttled_before)
            raise _Stop(
                "error",
                "Withdraw was clicked but no confirmation dialog appeared; "
                "nothing was confirmed. Check the sent list before calling again.",
            ) from None

    async def _read_confirmation(
        self, guard: PagingGuard, throttled_before: int
    ) -> None:
        """Raise ``_Stop`` unless the open dialog is a plain confirmation."""
        await self._barriers(guard, throttled_before)
        info = await self._session.run_on_linkedin(
            _READ_DIALOG_JS, {"selector": _DIALOG_SELECTOR, "mark": _CONFIRM_MARK}
        )
        if not isinstance(info, dict) or info.get("dialogs") != 1:
            count = info.get("dialogs") if isinstance(info, dict) else None
            raise _Stop(
                "error",
                f"Expected one confirmation dialog, found {count}; "
                "nothing was confirmed.",
            )
        warning = warning_in(str(info.get("text") or ""), str(info.get("lang") or ""))
        if info.get("frames"):
            raise _Stop(
                "checkpoint",
                "The dialog holds an embedded frame, as a CAPTCHA does; "
                "nothing was confirmed.",
            )
        if warning == "checkpoint":
            raise _Stop(
                "checkpoint",
                "The dialog reads as a security check; nothing was confirmed.",
            )
        if info.get("premium") or warning == "rate_limited":
            raise _Stop(
                "rate_limited",
                "The dialog reads as a LinkedIn limit warning; nothing was confirmed.",
            )
        if info.get("fields"):
            raise _Stop(
                "error",
                "The dialog asks for input, which a withdraw confirmation does "
                "not; nothing was confirmed.",
            )
        if int(info.get("buttons") or 0) < 2:
            raise _Stop(
                "error",
                "The dialog offers no choice to confirm (fewer than two "
                "buttons); nothing was confirmed.",
            )

    async def _after_confirm(
        self, guard: PagingGuard, throttled_before: int
    ) -> dict[str, Any] | None:
        """A status when the confirmation did not end cleanly, else None."""
        try:
            await self._session.page.wait_for_selector(
                _DIALOG_SELECTOR, state="hidden", timeout=_DIALOG_CLOSE_TIMEOUT_MS
            )
        except PlaywrightTimeoutError:
            await self._close_dialog()
            return {
                "status": "error",
                "reason": "The confirmation was clicked but the dialog stayed "
                "open; it was not clicked again. Check the sent list.",
            }
        try:
            await self._barriers(guard, throttled_before)
            alerts = await self._session.run_on_linkedin(_READ_ALERTS_JS)
        except _Stop as stop:
            return {
                "status": stop.status,
                "reason": f"{stop.reason} This came after the confirmation, "
                "so whether the invitation was withdrawn is unknown.",
            }
        except Exception:
            logger.debug("Reading alerts after withdraw failed", exc_info=True)
            alerts = None
        if isinstance(alerts, dict):
            warning = warning_in(
                str(alerts.get("text") or ""), str(alerts.get("lang") or "")
            )
            if warning is not None:
                if warning == "checkpoint":
                    guard.note_barrier("a security warning after a withdraw")
                else:
                    guard.note_throttled(evidence=False)
                return {
                    "status": warning,
                    "reason": "LinkedIn showed a warning after the confirmation; "
                    "whether the invitation was withdrawn is unknown.",
                }
        return None

    async def _verify(
        self, key: str, guard: PagingGuard, tool_timeout: float | None
    ) -> dict[str, Any]:
        """Reload the list; ``withdrawn`` only if it ends without *key*."""
        found = await self._find(key, guard, tool_timeout, 1.0)
        if found is None:
            return {
                "status": "error",
                "reason": "The confirmation was clicked, but the invitation is "
                "still listed after a reload. It was not clicked again.",
            }
        if found["status"] == "not_found":
            return {"status": "withdrawn"}
        return {
            "status": found["status"]
            if found["status"] in ("rate_limited", "checkpoint")
            else "error",
            "reason": "The confirmation was clicked, but the list could not be "
            f"re-read to verify it: {found['reason']}",
        }

    async def _close_dialog(self) -> None:
        """Press Escape if a dialog is open; never a button."""
        try:
            if await self._session.page.locator(_DIALOG_SELECTOR).count():
                await self._session.page.keyboard.press("Escape")
        except Exception:
            logger.debug("Closing the dialog failed", exc_info=True)


def _refusal(e: LinkedInOperationError) -> dict[str, Any]:
    """The status for an error a walk raised; walks already fed the guard."""
    if isinstance(e, (PagingHaltedError, AuthenticationError, AccountRestrictedError)):
        return {"status": "checkpoint", "reason": str(e)[:300]}
    if isinstance(e, (RateLimitError, PagingRefusedError)):
        return {"status": "rate_limited", "reason": str(e)[:300]}
    return {
        "status": "error",
        "reason": f"{type(e).__name__}: {str(e)[:300]} Nothing was clicked.",
    }


def _refusal_with_guard(
    guard: PagingGuard, e: LinkedInOperationError
) -> dict[str, Any] | None:
    """Feed *guard* what LinkedIn refused, and the status for it, or None."""
    try:
        halt_on_barrier(guard, e)
    except LinkedInOperationError as fed:
        return _refusal(fed)
    return None


def _walk_status(
    reason: str, section_errors: dict[str, dict[str, Any]], loaded: int
) -> dict[str, Any]:
    if reason == "complete":
        return {
            "status": "not_found",
            "reason": f"No pending sent invitation to this member among the "
            f"{loaded} listed.",
        }
    if reason in ("throttled", "budget"):
        detail = section_errors.get("invitations", {}).get("error_message", "")
        return {
            "status": "rate_limited",
            "reason": f"The sent list stopped loading ({reason}). {detail}".strip(),
        }
    detail = section_errors.get("invitations", {}).get("error_message", "")
    return {
        "status": "error",
        "reason": f"The sent list stopped at {loaded} invitations ({reason}) "
        f"before the member was found. {detail}".strip(),
    }
