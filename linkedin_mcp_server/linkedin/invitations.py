"""Read the invitation manager's received and sent lists, without acting on them.

Both lists render ten cards and append more as the last card scrolls into view
(measured: sent grew 10, 20, ... 60 over five scrolls, received 10, 16, 36 ...
96). The list scrolls inside a nested container, not the document, so the
body scroll every other capture uses loads nothing here; bringing the last
card into view is what triggers the next batch, whichever element scrolls.

Read-only by construction: nothing here clicks, focuses or types. The cards
carry Accept, Ignore and Withdraw controls, and the one way to be sure none is
ever pressed is to have no code path that presses anything.

Each load and each batch goes through the process-wide
:class:`~linkedin_mcp_server.core.pacing.PagingGuard`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import unquote, urlparse

from patchright.async_api import TimeoutError as PlaywrightTimeoutError

from linkedin_mcp_server.core import throttle
from linkedin_mcp_server.core.destination import raise_if_off_linkedin
from linkedin_mcp_server.core.exceptions import (
    AccountRestrictedError,
    LinkedInOperationError,
    RateLimitError,
)
from linkedin_mcp_server.core.pacing import (
    MAX_SCROLLS_PER_CALL,
    SCROLL_GAP_SECONDS,
    PagingGuard,
    PagingHaltedError,
    PagingRefusedError,
    PageNotServedError,
    halt_on_barrier,
    paging_guard,
)
from linkedin_mcp_server.linkedin.contracts import rate_limited_section_error
from linkedin_mcp_server.linkedin.link_metadata import Reference, ReferenceKind
from linkedin_mcp_server.linkedin.navigation import PageNavigator
from linkedin_mcp_server.linkedin.session import PageSession

logger = logging.getLogger(__name__)

InvitationDirection = Literal["received", "sent"]

INVITATION_MANAGER_URLS: dict[InvitationDirection, str] = {
    "received": "https://www.linkedin.com/mynetwork/invitation-manager/received/",
    "sent": "https://www.linkedin.com/mynetwork/invitation-manager/sent/",
}

DEFAULT_INVITATION_LIMIT = 50
MAX_INVITATION_LIMIT = 100

#: How long one batch gets to arrive after the last card is brought into view,
#: and how many batches in a row may bring nothing before the list counts as
#: finished. Two, because one slow batch is not the end of a list.
_BATCH_TIMEOUT_SECONDS = 8.0
_BATCH_POLL_SECONDS = 0.5
_EMPTY_BATCHES_TO_FINISH = 2
_FIRST_CARD_TIMEOUT_MS = 10000
#: Share of the tool timeout the walk may spend, like the search walk.
_TIMEOUT_FRACTION = 0.8

_KINDS: dict[str, ReferenceKind] = {
    "in": "person",
    "company": "company",
    "showcase": "company",
    "school": "school",
    "newsletters": "newsletter",
}

# DOM dependency, necessarily: the cards carry no text a locale-independent read
# could split on, and a caller paging with an offset needs one entry per
# invitation. The structural fact every card shares is a link to whom the
# invitation is from or for (measured: exactly one distinct /in/ path per card,
# photo and name both linking to it; mutual connections are plain text).
#
# The list holds cards, empty separators, and wrappers around each appended
# batch, so it is walked recursively: a child linking to more than one entity
# is a wrapper and is split again, a child linking to one is a card, and a
# child linking to none belongs to the card before it. A card that someday
# links its mutual connections would split into one entry per link rather than
# lose any text.
_ENTITY_JS = r"""
const ENTITY_SELECTOR = [
  'a[href*="/in/"]', 'a[href*="/company/"]', 'a[href*="/showcase/"]',
  'a[href*="/school/"]', 'a[href*="/newsletters/"]',
].join(', ');
const entityKey = (anchor) => {
  try {
    const url = new URL(anchor.getAttribute('href'), location.href);
    const match = url.pathname.match(/^\/(in|company|showcase|school|newsletters)\/[^/]+/);
    return match ? match[0] + '/' : null;
  } catch (e) {
    return null;
  }
};
const entityAnchors = (root) =>
  [...root.querySelectorAll(ENTITY_SELECTOR)].filter((a) => entityKey(a));
"""

# "People you may know" cards link one member each, as invitation cards do, so
# a list that shows them (reported for an empty received list) would read them
# as invitations, and a caller "accepting" one with connect_with_person would
# send an invitation instead. Measured in November 2026 on /mynetwork/grow/
# and the received list: every suggestion card holds a connect button keyed
# ``componentkey="ConnectButton..."`` and a ``person-plus`` icon; no received
# invitation card holds either (those carry ``urn:li:invitation:`` keys).
# Neither is text, so the check does not depend on the page language. A card
# is the largest ancestor of its link that links no other entity, the same
# boundary the reader splits on. Only the received list is filtered: the sent
# list's cards were not measured, and its pending button may share the
# component.
_SUGGESTION_JS = r"""
const SUGGESTION_MARK = '[componentkey^="ConnectButton"], svg[id^="person-plus"]';
const cardRoot = (anchor) => {
  const own = entityKey(anchor);
  let el = anchor;
  while (
    el.parentElement && el.parentElement.tagName !== 'MAIN' &&
    [...el.parentElement.querySelectorAll(ENTITY_SELECTOR)].every((b) => {
      const key = entityKey(b);
      return !key || key === own;
    })
  ) el = el.parentElement;
  return el;
};
const isSuggestion = (anchor) => !!cardRoot(anchor).querySelector(SUGGESTION_MARK);
const listedEntityAnchors = (root) =>
  entityAnchors(root).filter((a) => !isSuggestion(a));
const unlistedEntityAnchors = (root) => entityAnchors(root).filter(isSuggestion);
"""

_READ_CARDS_BODY = r"""
  const main = document.querySelector('main');
  if (!main) return [];
  const anchors = listedEntityAnchors(main);
  if (!anchors.length) return [];
  // Text around a suggestion is never part of an invitation's entry.
  const unlisted = unlistedEntityAnchors(main);
  const holdsUnlisted = (el) => unlisted.some((a) => el.contains(a));
  const keysIn = (el, own) => new Set(own.filter((a) => el.contains(a)).map(entityKey));
  const cards = [];
  const split = (container, own) => {
    let current = null;
    for (const kid of container.children) {
      const inside = own.filter((a) => kid.contains(a));
      const keys = keysIn(kid, inside);
      const mixed = holdsUnlisted(kid);
      if (keys.size > 1 || (keys.size === 1 && mixed)) {
        current = null;
        split(kid, inside);
      } else if (keys.size === 1) {
        current = { key: [...keys][0], parts: [kid] };
        cards.push(current);
      } else if (mixed) {
        current = null;
      } else if (current) {
        current.parts.push(kid);
      }
    }
  };
  let root = anchors[0];
  while (root && !anchors.every((a) => root.contains(a))) root = root.parentElement;
  if (!root) return [];
  if (keysIn(root, anchors).size > 1) {
    split(root, anchors);
  } else {
    // One invitation: the common ancestor is inside its card, so the card is
    // read from the highest ancestor below <main> that still holds it alone.
    while (
      root.parentElement && root.parentElement !== main && !holdsUnlisted(root.parentElement)
    ) root = root.parentElement;
    cards.push({ key: entityKey(anchors[0]), parts: [root] });
  }
  return cards.map((card) => ({
    key: card.key,
    text: card.parts.map((p) => (p.innerText || '').trim()).filter(Boolean).join('\n'),
  }));
}"""

_SCROLL_LAST_CARD_BODY = r"""
  const main = document.querySelector('main');
  if (!main) return false;
  const anchors = listedEntityAnchors(main);
  if (!anchors.length) return false;
  anchors[anchors.length - 1].scrollIntoView({ block: 'end' });
  return true;
}"""

_HAS_CARD_BODY = r"""
  const main = document.querySelector('main');
  return !!main && listedEntityAnchors(main).length > 0;
}"""


def _page_script(body: str, direction: InvitationDirection) -> str:
    """*body* as a function expression over the cards *direction* lists."""
    if direction == "received":
        listed = _SUGGESTION_JS
    else:
        listed = (
            "const listedEntityAnchors = entityAnchors;\n"
            "const unlistedEntityAnchors = () => [];\n"
        )
    return "() => {" + _ENTITY_JS + listed + body


_READ_CARDS_JS = {d: _page_script(_READ_CARDS_BODY, d) for d in ("received", "sent")}
_SCROLL_LAST_CARD_JS = {
    d: _page_script(_SCROLL_LAST_CARD_BODY, d) for d in ("received", "sent")
}
_HAS_CARD_JS = {d: _page_script(_HAS_CARD_BODY, d) for d in ("received", "sent")}


def _reference(key: str, text: str, direction: InvitationDirection) -> Reference | None:
    kind = _KINDS.get(key.strip("/").split("/", 1)[0])
    if kind is None:
        return None
    reference: Reference = {
        "kind": kind,
        "url": key,
        "context": f"{direction} invitation",
    }
    name = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if name:
        reference["text"] = name[:200]
    return reference


def _merge(
    known: list[dict[str, str]], latest: list[dict[str, str]]
) -> list[dict[str, str]]:
    """*known* followed by the cards of *latest* it does not hold yet."""
    seen = {card["key"] for card in known}
    return known + [card for card in latest if card["key"] not in seen]


def same_entity(key: str, other: str) -> bool:
    """Whether two ``/in/<slug>/`` style keys name the same member or page.

    Compared percent-decoded and case-folded, since LinkedIn serves the same
    profile under any case of its slug and may encode non-ASCII ones.
    """

    def canonical(value: str) -> str:
        return unquote(value).strip("/").casefold()

    return canonical(key) == canonical(other)


@dataclass
class _Walk:
    """What one load-and-scroll of a list read, before it is windowed."""

    cards: list[dict[str, str]]
    reason: str
    section_errors: dict[str, dict[str, Any]] = field(default_factory=dict)
    card_seen: bool = True


def _entry_text(raw: Any) -> str:
    """One entry's text with no blank line inside it.

    ``innerText`` separates a card's paragraphs with blank lines (measured:
    "Name\n wants to connect\n\nHeadline"), and entries are joined by one,
    so a blank line left inside an entry would read as the start of the next.
    """
    lines = (line.strip() for line in str(raw or "").splitlines())
    return "\n".join(line for line in lines if line)


class InvitationsReader:
    """Own the invitation manager's two read-only lists."""

    def __init__(self, session: PageSession, navigator: PageNavigator):
        self._session = session
        self._navigator = navigator

    async def list_invitations(
        self,
        direction: InvitationDirection,
        *,
        offset: int = 0,
        limit: int = DEFAULT_INVITATION_LIMIT,
        guard: PagingGuard | None = None,
        tool_timeout: float | None = None,
    ) -> dict[str, Any]:
        """Read invitations ``offset`` to ``offset + limit`` of one list.

        Returns:
            ``{url, sections: {invitations: text}, references: {invitations:
            [...]}, section_errors?, pagination: {offset, returned, loaded,
            next_offset, reason}}``. Entries in ``sections`` are separated by
            a blank line and listed in the same order as ``references``.
            ``reason`` is ``complete`` (the list ended), ``limit`` (more may
            follow; continue at ``next_offset``), ``scroll_cap`` (this call's
            batch ceiling was reached first; continue at ``next_offset``),
            ``time_budget`` (the tool timeout was near; continue at
            ``next_offset``), ``depth_limit`` (``offset`` lies beyond what one
            call can load; the cursor ends), ``budget`` (the paging budget ran
            out mid-walk; continue later) or ``throttled``. Pages and cards
            already read are returned whenever a walk stops early; only a
            refusal before anything was read raises.

        Raises:
            PagingHaltedError: On a checkpoint, CAPTCHA or sign-in wall, after
                halting the guard. Never retried, and no login is started.
            AccountRestrictedError, RateLimitError: After halting or pausing
                the guard; never retried here.
            PagingRefusedError: When the guard refuses the walk.
        """
        guard = guard or paging_guard()
        url = INVITATION_MANAGER_URLS[direction]
        walk = await self._walk(
            direction,
            wanted=offset + limit,
            offset=offset,
            guard=guard,
            tool_timeout=tool_timeout,
        )
        cards, reason, section_errors = walk.cards, walk.reason, walk.section_errors
        wanted = offset + limit
        card_seen = walk.card_seen

        window = cards[offset:wanted]
        references = [
            ref
            for card in window
            if (ref := _reference(card["key"], card["text"], direction)) is not None
        ]
        if reason == "depth_limit":
            section_errors["invitations"] = {
                "error_type": "depth_limit",
                "error_message": (
                    f"Only the first {len(cards)} invitations could be loaded "
                    f"within this call's batch and time limits, so offset "
                    f"{offset} is out of reach. LinkedIn offers no way to start "
                    "the list further down."
                ),
            }
        if not card_seen and not cards and reason == "complete":
            section_errors["invitations"] = {
                "error_type": "no_invitations_seen",
                "error_message": (
                    "No invitation appeared within "
                    f"{_FIRST_CARD_TIMEOUT_MS // 1000} seconds. The list is most "
                    "likely empty, but a page slow to load reads the same way."
                ),
            }
        exhausted = reason in {"complete", "depth_limit"}
        next_offset = offset + len(window)
        result: dict[str, Any] = {
            "url": url,
            "sections": (
                {"invitations": "\n\n".join(card["text"] for card in window)}
                if window
                else {}
            ),
            "pagination": {
                "offset": offset,
                "returned": len(window),
                "loaded": len(cards),
                "next_offset": None if exhausted else next_offset,
                "reason": reason,
            },
        }
        if references:
            result["references"] = {"invitations": references}
        if section_errors:
            result["section_errors"] = section_errors
        return result

    async def _walk(
        self,
        direction: InvitationDirection,
        *,
        wanted: int,
        offset: int,
        guard: PagingGuard,
        tool_timeout: float | None,
        until_key: str | None = None,
    ) -> _Walk:
        """Load the list and scroll until *wanted* cards, or *until_key*, loaded.

        ``reason`` is that of :meth:`list_invitations`, or ``found`` once a
        card whose key matches *until_key* (see :func:`same_entity`) is on
        the page; the walk then stops with that card rendered, so a caller
        can act on it without loading anything more.
        """
        url = INVITATION_MANAGER_URLS[direction]
        started = self._session.monotonic()
        budget = None if tool_timeout is None else tool_timeout * _TIMEOUT_FRACTION

        await guard.before_load("page")
        throttled_before = throttle.throttled_count()
        await self._guarded(
            guard, self._navigator._navigate_to_page(url, allow_remember_me=False)
        )
        await self._guarded(guard, self._session.check_rate_limit())
        self._raise_unless_on_the_list(direction)
        card_seen = True
        try:
            await self._interrupted(
                guard,
                url,
                self._session.page.wait_for_function(
                    _HAS_CARD_JS[direction], timeout=_FIRST_CARD_TIMEOUT_MS
                ),
            )
        except PlaywrightTimeoutError:
            card_seen = False
            logger.debug("No invitation card appeared on %s", url)
        # Again, because the wait is long enough for a redirect to land: a
        # challenge that arrived during it would otherwise read as an empty
        # list, and nothing would halt the next call.
        await self._guarded(guard, self._check_barriers(url))

        cards = await self._interrupted(guard, url, self._read_cards(direction))
        reason: str | None = None
        section_errors: dict[str, dict[str, Any]] = {}
        scrolls = 0
        empty_batches = 0
        while True:
            if throttle.throttled_count() > throttled_before:
                guard.note_throttled(throttle.throttled_retry_after())
                section_errors["invitations"] = rate_limited_section_error()
                reason = "throttled"
                break
            if until_key is not None and any(
                same_entity(card["key"], until_key) for card in cards
            ):
                reason = "found"
                break
            if len(cards) >= wanted:
                reason = "limit"
                break
            if not cards or empty_batches >= _EMPTY_BATCHES_TO_FINISH:
                reason = "complete"
                break
            if scrolls >= MAX_SCROLLS_PER_CALL:
                # Short of the offset, a later call would reload the same
                # prefix and stop at the same place, so say so and end the
                # cursor rather than hand back one that cannot advance.
                reason = "scroll_cap" if len(cards) > offset else "depth_limit"
                break
            if (
                budget is not None
                and self._session.monotonic()
                - started
                + (SCROLL_GAP_SECONDS[1] + _BATCH_TIMEOUT_SECONDS)
                > budget
            ):
                # Short of the offset, a repeat would stop at the same place.
                reason = "time_budget" if len(cards) > offset else "depth_limit"
                break
            try:
                await guard.before_load("scroll")
            except PagingRefusedError as e:
                # The cards already loaded cost LinkedIn requests; keep them.
                section_errors["invitations"] = {
                    "error_type": "paging_budget",
                    "error_message": str(e),
                    "retry_after": e.retry_after,
                }
                reason = "budget"
                break
            scrolls += 1
            before = len(cards)
            try:
                await self._interrupted(
                    guard,
                    url,
                    self._session.run_on_linkedin(_SCROLL_LAST_CARD_JS[direction]),
                )
                # Merged, never replaced: a page that changed under the batch
                # (a rate-limit page, a challenge) renders no cards, and
                # replacing would throw away every card already read.
                cards = _merge(
                    cards,
                    await self._interrupted(
                        guard, url, self._await_batch(direction, before)
                    ),
                )
                await self._guarded(guard, self._check_barriers(url))
            except RateLimitError:
                # The guard is already paused; return what was read.
                section_errors["invitations"] = rate_limited_section_error()
                reason = "throttled"
                break
            except (PagingHaltedError, AccountRestrictedError):
                raise
            except Exception as e:
                # Not a refusal: a redirect off LinkedIn, a dropped page, a
                # read that failed. Keep what was read and stop here.
                section_errors["invitations"] = {
                    "error_type": type(e).__name__,
                    "error_message": str(e)[:300],
                }
                reason = "error"
                break
            empty_batches = empty_batches + 1 if len(cards) <= before else 0

        return _Walk(cards, reason or "error", section_errors, card_seen)

    def _raise_unless_on_the_list(self, direction: InvitationDirection) -> None:
        """Refuse a landing that is not the requested invitation list.

        LinkedIn can send a request for the list elsewhere (the feed, My
        Network, an upsell). Every profile link there would otherwise be
        read, and scrolled, as an invitation.
        """
        path = urlparse(self._session.page.url).path
        expected = urlparse(INVITATION_MANAGER_URLS[direction]).path
        if not path.startswith(expected):
            raise PageNotServedError(
                f"LinkedIn did not serve the {direction} invitation list "
                f"(it landed on {path}). Nothing was read, and the cursor ends."
            )

    async def _interrupted(self, guard: PagingGuard, url: str, step: Any) -> Any:
        """Await *step*; if it fails, first ask whether a challenge caused it.

        A redirect landing mid-read destroys the context under the read, so
        the read's own error says nothing about where the page went. A
        challenge there is raised as one (halting the guard), an off-LinkedIn
        landing as itself, and anything else as the original error.
        """
        try:
            return await step
        except (LinkedInOperationError, PlaywrightTimeoutError):
            raise
        except Exception:
            raise_if_off_linkedin(self._session.page.url)
            await self._guarded(guard, self._check_barriers(url))
            raise

    async def _check_barriers(self, url: str) -> None:
        """Raise on a challenge route, a rate-limit page or a sign-in surface."""
        await self._session.check_rate_limit()
        await self._navigator._raise_if_auth_barrier(url)

    async def _guarded(self, guard: PagingGuard, step: Any) -> Any:
        """Await *step*, halting or pausing *guard* on what LinkedIn refused."""
        try:
            return await step
        except LinkedInOperationError as e:
            halt_on_barrier(guard, e)
            raise

    async def _read_cards(self, direction: InvitationDirection) -> list[dict[str, str]]:
        cards = await self._session.run_on_linkedin(_READ_CARDS_JS[direction])
        if not isinstance(cards, list):
            return []
        # The same card can render twice while a batch replaces its placeholder.
        seen: set[str] = set()
        unique: list[dict[str, str]] = []
        for card in cards:
            key = card.get("key") if isinstance(card, dict) else None
            if not key or key in seen:
                continue
            seen.add(key)
            unique.append({"key": key, "text": _entry_text(card.get("text"))})
        return unique

    async def _await_batch(
        self, direction: InvitationDirection, before: int
    ) -> list[dict[str, str]]:
        """Poll until more cards than *before* render, or the batch times out."""
        deadline = self._session.monotonic() + _BATCH_TIMEOUT_SECONDS
        cards = await self._read_cards(direction)
        while len(cards) <= before and self._session.monotonic() < deadline:
            await self._session.delay(_BATCH_POLL_SECONDS)
            cards = await self._read_cards(direction)
        return cards
