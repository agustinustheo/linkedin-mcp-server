"""Invitation actions taken on a loaded person page.

``connection.py`` answers what a profile's action area *says* about the
relationship and stays browser-free; this module is everything that reads
or touches that area: the structural signal probe, the More menu, the
incoming-request Accept click, the invite dialog, the non-submitting
note-quota probe and the verification re-read after a write.

Per the AGENTS.md LinkedIn Page Rules every decision here rests on a URL pattern
(``/preload/custom-invite/?vanityName=USER``, ``/in/USER/edit/intro/``,
``/messaging/compose/``), on the *presence* of an ARIA attribute
(``aria-label`` on a button versus an anchor, ``aria-expanded`` on the menu
opener) or on a structural count. No label value is read anywhere, so a
German or an opaquely labelled page classifies exactly as an English one;
``tests/test_action_signals_dom.py`` holds that line against a real DOM in
all four label sets.

The write gate is the reason the order of the checks below matters: an
invitation is only ever submitted from a dialog opened by a Connect control
LinkedIn exposed for this profile — the top card's (legacy invite anchor or
``componentkey``-keyed control, sent through the custom-invite deeplink, with a
real click on that control as the fallback when the deeplink's dialog does not
submit) or the More menu's Connect item, found by ``MORE_MENU_SCAN_JS`` and
sent the same way, deeplink first. A
Pending item anywhere, or an ambiguous menu, never opens it. The only other
thing that may open the deeplink is the note-quota probe, which never clicks a
primary button. Before any second attempt the profile is re-read, so an
attempt that landed after all is never repeated. A Send counts as sent only
once LinkedIn shows the invitation pending.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import quote_plus, unquote, urlsplit

import asyncio
import logging
import random

from patchright.async_api import TimeoutError as PlaywrightTimeoutError

from linkedin_mcp_server.core.destination import (
    linkedin_element,
    linkedin_handle,
    raise_if_off_linkedin,
)
from linkedin_mcp_server.core.exceptions import (
    LinkedInOperationError,
    OffLinkedInLandingError,
    RateLimitError,
)
from linkedin_mcp_server.core.throttle import (
    document_throttled,
    throttle_evidence,
    throttled_count,
    throttled_retry_after,
)
import linkedin_mcp_server.linkedin.connection as connection
from linkedin_mcp_server.linkedin.connection import ActionSignals
from linkedin_mcp_server.linkedin.identifiers import (
    normalize_person_identifier,
    person_profile_url,
)
from linkedin_mcp_server.linkedin.navigation import PageNavigator
from linkedin_mcp_server.linkedin.session import PageSession

logger = logging.getLogger(__name__)

# A messaging overlay (a minimised chat bubble LinkedIn keeps open across
# pages) is also a dialog. Its composer never belongs to an invite, and its
# buttons would otherwise join the positional picks below: measured live in
# September 2026, the last one was the chat's "Open send options" toggle.
_NOT_MESSAGING = ':not(:has([contenteditable="true"]))'
_DIALOG_SELECTOR = f'dialog[open]{_NOT_MESSAGING}, [role="dialog"]{_NOT_MESSAGING}'
_DIALOG_PREMIUM_LINK_SELECTOR = (
    ':is(dialog[open], [role="dialog"]) a[href*="/premium/"] >> visible=true'
)
_DIALOG_TEXTAREA_SELECTOR = '[role="dialog"] textarea, dialog textarea'
# One selector, not a list: ``>> visible=true`` then applies to every match,
# so a hidden dialog earlier in the document cannot answer for the open one.
_VISIBLE_DIALOG_SELECTOR = (
    f':is(dialog[open], [role="dialog"]){_NOT_MESSAGING} >> visible=true'
)

# Marks the invite-dialog scan sets on the dialog it judged and on the buttons
# it chose, so the click that follows is a real pointer click on exactly that
# element, and the close wait watches exactly that dialog.
INVITE_DIALOG_ATTR = "data-mcp-invite-dialog"
INVITE_PRIMARY_ATTR = "data-mcp-invite-primary"
INVITE_SECONDARY_ATTR = "data-mcp-invite-secondary"
_INVITE_DIALOG_MARK_SELECTOR = f"[{INVITE_DIALOG_ATTR}]"

# The invite dialog renders in steps: its shell (with the dismiss control)
# can be visible before its footer is. A click in that window used to land on
# whatever button came last, which is how a dismiss passed for a Send.
_DIALOG_SETTLE_TIMEOUT_S = 4.0
_DIALOG_SETTLE_INTERVAL_S = 0.3
_DIALOG_OPEN_TIMEOUT_MS = 8000
_DIALOG_CLOSE_TIMEOUT_MS = 8000
_DIALOG_DISMISS_TIMEOUT_MS = 3000
_POST_CLOSE_UPSELL_TIMEOUT_MS = 500
_NOTE_SEND_ENABLE_TIMEOUT_S = 1.0
_NOTE_SEND_ENABLE_INTERVAL_S = 0.1
# Randomized pause before the one light profile re-read that checks whether
# LinkedIn recorded the invitation. Kept as a module constant so tests can
# monkeypatch it to 0 or a narrower range.
_VERIFY_SETTLE_S: tuple[float, float] | float = (2.5, 5.0)

_NON_CONFIRMED_STATUSES = frozenset(
    {"unconfirmed", "send_failed", "unavailable", "connect_unavailable"}
)
_POST_SEND_RATE_LIMIT_CAVEAT = (
    "An invitation may have been sent; check get_sent_invitations before retrying."
)

# Describe the open invite dialog and choose its Send and "Add a note"
# buttons, from structure alone: no label is read. The dialog judged is the
# innermost visible dialog (messaging overlays excluded), the last one
# mounted. Its footer is the row of visible buttons lowest in the lower half
# of the dialog, so the dismiss control in the header never qualifies,
# whatever its place in the markup. Send is the last footer button in
# document order and "Add a note" the one before it; document order rather
# than screen position, because a right-to-left page mirrors the row but not
# the markup. A dialog whose lower half holds no button has no footer yet.
INVITE_DIALOG_SCAN_JS = r"""
((opts) => {
  const { dialogAttr, primaryAttr, secondaryAttr, mark } = opts;
  for (const attr of [dialogAttr, primaryAttr, secondaryAttr]) {
    document.querySelectorAll(`[${attr}]`).forEach((n) => n.removeAttribute(attr));
  }
  const visible = (el) => {
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return false;
    const s = getComputedStyle(el);
    return s.visibility !== 'hidden' && s.display !== 'none';
  };
  const dialogs = [...document.querySelectorAll('dialog[open], [role="dialog"]')]
    .filter((d) => !d.querySelector('[contenteditable="true"]') && visible(d));
  const innermost = dialogs.filter((d) => !dialogs.some((o) => o !== d && d.contains(o)));
  const dialog = innermost[innermost.length - 1];
  if (!dialog) return { found: false, dialogs: 0 };
  const box = dialog.getBoundingClientRect();
  const candidates = [...dialog.querySelectorAll('button, [role="button"]')].filter(visible);
  const buttons = candidates.filter((b) => !candidates.some((o) => o !== b && o.contains(b)));
  const middle = (el) => {
    const r = el.getBoundingClientRect();
    return (r.top + r.bottom) / 2;
  };
  const lower = buttons.filter((b) => middle(b) > box.top + box.height / 2);
  let footer = [];
  if (lower.length) {
    const lowest = lower.reduce((a, b) => (middle(b) > middle(a) ? b : a));
    const tolerance = Math.max(8, lowest.getBoundingClientRect().height / 2);
    footer = lower.filter((b) => Math.abs(middle(b) - middle(lowest)) <= tolerance);
  }
  const shown = (sel) => [...dialog.querySelectorAll(sel)].some(visible);
  const hasTextarea = shown('textarea');
  const primary =
    footer.length >= 2 || (footer.length === 1 && hasTextarea)
      ? footer[footer.length - 1]
      : null;
  const secondary = footer.length >= 2 ? footer[footer.length - 2] : null;
  const disabled = (b) => !!b && (b.disabled || b.getAttribute('aria-disabled') === 'true');
  if (mark) {
    dialog.setAttribute(dialogAttr, '');
    if (primary) primary.setAttribute(primaryAttr, '');
    if (secondary) secondary.setAttribute(secondaryAttr, '');
  }
  return {
    found: true,
    dialogs: innermost.length,
    buttons: buttons.length,
    footer: footer.length,
    primary: !!primary,
    primary_disabled: disabled(primary),
    secondary: !!secondary,
    textarea: hasTextarea,
    email_input: shown('input[type="email"]'),
    premium_link: shown('a[href*="/premium/"]'),
  };
})
"""

# Shared JS function that walks up from any /messaging/compose/ anchor
# inside <main> to find the smallest ancestor that satisfies the
# action-root predicate (>=2 interactive children, >=1 button). This is
# the top-card action row regardless of LinkedIn's class names.
#
# Inlined into both ACTION_SIGNALS_JS and OPEN_MORE_BUTTON_JS so a
# single change to the heuristic propagates to both call sites.
_FIND_ACTION_ROOT_FN_JS = r"""
function findActionRoot(main) {
  const composeAnchors = main.querySelectorAll('a[href*="/messaging/compose/"]');
  for (const a of composeAnchors) {
    let el = a.parentElement;
    while (el && el !== main) {
      const interactive = el.querySelectorAll('button, a').length;
      const buttons = el.querySelectorAll('button').length;
      if (interactive >= 2 && buttons >= 1) {
        return el;
      }
      el = el.parentElement;
    }
  }
  return null;
}
"""

# Shared JS function that fingerprints the incoming-request action row.
# Incoming-request profiles render no Message button in the top card, so
# findActionRoot (compose-anchor walk) cannot locate their action row and
# would mis-anchor on sidebar mutual-connection cards instead. This walk
# anchors on button[aria-expanded] (the More button) and validates the
# smallest multi-button ancestor against the fingerprint verified live
# 2026-06-11 on two German-locale incoming-request profiles:
#
#   [button aria-label (Accept)] [button aria-label (Ignore)]
#   [button aria-expanded, no aria-label (More)]
#
# All checks are attribute presence and structural counts per the
# AGENTS.md LinkedIn Page Rules — no label values are read. Every guard kills
# a known false positive: total-button-count === 3 and labeled === 2
# exclude video-player control bars (play/mute/captions all carry
# aria-label); the unlabeled-expander check excludes player settings
# expanders (the profile More button never carries aria-label); the
# DOM-order guard excludes bars with trailing labeled buttons; the
# compose/invite/labeled-anchor exclusions kill follow_only, pending,
# connected top cards and sidebar cards. The scan continues over ALL
# expander candidates because cover-video profiles render the player's
# expander before the top-card row in DOM order.
#
# The search is scoped to the top card — the first <section> of <main>
# (falling back to main's first child, then main). Profile pages render
# the action row in the top card; feed, "people also viewed", and other
# widgets live in later sections. Without the scope an unrelated widget
# elsewhere in main with the same button shape could be misclassified and
# its first labeled button clicked.
#
# Inlined into ACTION_SIGNALS_JS and CLICK_INCOMING_ACCEPT_JS so a
# single change to the fingerprint propagates to both call sites.
_FIND_INCOMING_ACTION_ROW_FN_JS = r"""
function findIncomingActionRow(main) {
  const scope = main.querySelector('section') || main.firstElementChild || main;
  const matches = [];
  for (const expander of scope.querySelectorAll('button[aria-expanded]')) {
    let el = expander.parentElement;
    while (el && el !== scope && el !== main) {
      if (el.querySelectorAll('button').length >= 2) {
        const buttons = el.querySelectorAll('button');
        const labeled = el.querySelectorAll('button[aria-label]');
        const expanders = el.querySelectorAll('button[aria-expanded]');
        if (
          buttons.length === 3 &&
          labeled.length === 2 &&
          expanders.length === 1 &&
          !expanders[0].hasAttribute('aria-label') &&
          expanders[0].compareDocumentPosition(labeled[1]) &
            Node.DOCUMENT_POSITION_PRECEDING &&
          !el.querySelector('a[href*="/messaging/compose/"]') &&
          !el.querySelector('a[href*="/preload/custom-invite/"]') &&
          !el.querySelector('a[aria-label]')
        ) {
          matches.push(el);
        }
        break;
      }
      el = el.parentElement;
    }
  }
  // Require a unique match: a profile's top card has exactly one action
  // row. Ambiguity (two rows matching the shape) is treated as no match so
  // the irreversible Accept click never fires on a guessed control.
  return matches.length === 1 ? matches[0] : null;
}
"""

# Vanity-name helpers shared by every probe that matches the custom-invite
# deeplink. A vanity name is compared after URL-decoding (LinkedIn has been
# seen to double-encode non-ASCII vanities), lower-casing and trimming
# trailing slashes, and it matches either the username the caller passed or
# the vanity of the profile actually loaded: an old vanity redirects to the
# current one, and the invite anchor names the current one.
_VANITY_FN_JS = r"""
function normVanity(v) {
  if (!v) return '';
  let s = String(v);
  for (let i = 0; i < 3 && /%[0-9a-f]{2}/i.test(s); i++) {
    try { s = decodeURIComponent(s); } catch (e) { break; }
  }
  return s.trim().replace(/\/+$/, '').toLowerCase();
}
function pageVanity() {
  const m = location.pathname.match(/^\/in\/([^/?#]+)/);
  return m ? normVanity(m[1]) : '';
}
function targetNames(username) {
  const names = new Set([normVanity(username), pageVanity()]);
  names.delete('');
  return names;
}
function inviteVanity(href) {
  if (!href) return null;
  try {
    const base = location.href.startsWith('http')
      ? location.href : 'https://www.linkedin.com/';
    const u = new URL(href, base);
    if (!u.pathname.includes('/preload/custom-invite')) return null;
    return normVanity(u.searchParams.get('vanityName'));
  } catch (e) {
    return null;
  }
}
function findInviteAnchor(root, username) {
  const names = targetNames(username);
  for (const a of root.querySelectorAll('a[href*="/preload/custom-invite"]')) {
    const v = inviteVanity(a.getAttribute('href'));
    if (v && names.has(v)) return a;
  }
  return null;
}
"""

# Locale-independent connection-state probe. Returns four booleans;
# per AGENTS.md LinkedIn Page Rules, every signal is based on URL patterns
# or ARIA-attribute *presence* — never on label text values.
#
# - hasInvite: vanityName-scoped invite anchor anywhere in document.
#   Searches document (not main) so a post-More-menu reread sees
#   portal-rendered menu items. The vanityName parameter is unique to
#   the target user, so document-wide search has no false-positive risk.
# - hasComposeInActionRoot: any /messaging/compose/ anchor exists inside
#   the action root. Scoped to main (not document) to avoid the More
#   menu's "Send profile in a message" anchor, which is a compose URL
#   but lives outside the action area.
# - hasEditIntro: edit-intro URL exists, only rendered on own profile.
# - hasLabeledActionButton: at least one <button[aria-label]> inside the
#   action root. Primary action buttons (Follow / Connect /
#   Save in Sales Navigator) carry aria-label for screen readers; the
#   profile More button uses aria-expanded instead and is not counted.
# - hasLabeledActionAnchor: at least one <a[aria-label]> inside the
#   action root. LinkedIn renders the Pending state as an anchor (linking
#   back to the profile URL) carrying aria-label like "Pending, click to
#   withdraw…". The Message anchor has only aria-disabled, so a labeled
#   anchor is the locale-independent Pending signal.
# - hasIncomingActionRow: the incoming-request fingerprint matched (see
#   _FIND_INCOMING_ACTION_ROW_FN_JS). Computed independently of
#   findActionRoot, which cannot locate the top-card row on incoming
#   profiles (no compose anchor there) and would mis-anchor on sidebar
#   cards.
#
# The username is CSS-escaped before interpolation into attribute
# selectors to defend against malformed inputs containing characters
# that would otherwise break the selector syntax (quotes, brackets).
ACTION_SIGNALS_JS = (
    r"""
((username) => {
"""
    + _FIND_ACTION_ROOT_FN_JS
    + _FIND_INCOMING_ACTION_ROW_FN_JS
    + _VANITY_FN_JS
    + r"""
  const main = document.querySelector('main');
  if (!main) return null;

  const safe = CSS.escape(username);
  const editSel = `a[href*="/in/${safe}/edit/intro/"]`;

  const inviteAnchor = findInviteAnchor(document, username);
  const hasInvite = !!inviteAnchor;
  const hasEditIntro = !!main.querySelector(editSel);

  const actionRoot = findActionRoot(main);

  let hasComposeInActionRoot = false;
  let hasLabeledActionButton = false;
  let hasLabeledActionAnchor = false;
  if (actionRoot) {
    hasComposeInActionRoot =
      !!actionRoot.querySelector('a[href*="/messaging/compose/"]');
    // The More expander carries aria-expanded (and lately an aria-label
    // too); it is not a primary action, so it never counts here.
    for (const b of actionRoot.querySelectorAll('button')) {
      if (b.hasAttribute('aria-label') && !b.hasAttribute('aria-expanded')) {
        hasLabeledActionButton = true;
        break;
      }
    }
    for (const a of actionRoot.querySelectorAll('a')) {
      if (a.hasAttribute('aria-label')) {
        hasLabeledActionAnchor = true;
        break;
      }
    }
  }

  // Connect and Pending are both labeled <a>s to the profile URL now; the
  // only non-text difference is the componentkey's invitation-state token
  // (ConnectButtonstate:invitation:urn:li:member:N_connect / _pending).
  // Text cannot be used (AGENTS.md), and the href is the same for both.
  // Scope: the top-card action root, plus an open [role="menu"] portal
  // outside <main> (the profile More menu). Never all of <main>: the
  // "People you may know" cards carry the same keys for other members.
  const keyed = (suffix) =>
    `[componentkey*="state:invitation:"][componentkey$="_${suffix}"]`;
  const menus = [...document.querySelectorAll('[role="menu"]')].filter(
    (m) => !main.contains(m)
  );
  const inScope = (sel) =>
    !!(actionRoot && actionRoot.querySelector(sel)) ||
    menus.some((m) => !!m.querySelector(sel));

  return {
    hasInvite,
    inviteHref: inviteAnchor ? inviteAnchor.href : null,
    hasComposeInActionRoot,
    hasEditIntro,
    hasLabeledActionButton,
    hasLabeledActionAnchor,
    hasIncomingActionRow: !!findIncomingActionRow(main),
    hasConnectControl: inScope(keyed('connect')),
    hasPendingControl: inScope(keyed('pending')),
  };
})
"""
)

# Find the profile's More button (the three-dot menu opener) by structure:
# a ``button[aria-expanded]`` belonging to the top-card action row. The
# action root (smallest container around the Message anchor holding a
# button) is searched first; LinkedIn has been seen to wrap Message + Follow
# in one container and put More in a sibling, so the walk climbs a few
# levels within the top-card section until an expander turns up, preferring
# one that comes *after* the Message anchor (a cover video's player
# expander renders before the action row). A top card without a Message
# anchor has no action root and therefore no More button here: guessing an
# expander elsewhere could open an unrelated menu.
_FIND_MORE_BUTTON_FN_JS = r"""
function findMoreButton(main) {
  const root = findActionRoot(main);
  if (!root) return null;
  const compose = root.querySelector('a[href*="/messaging/compose/"]');
  const after = (b) => !compose ||
    !!(compose.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING);
  let el = root;
  for (let depth = 0; el && el !== main && depth < 4; depth++) {
    const expanders = [...el.querySelectorAll('button[aria-expanded]')];
    const pick = expanders.find(after) || null;
    if (pick) return pick;
    if (el.tagName === 'SECTION') break;
    el = el.parentElement;
  }
  return null;
}
"""

# Open the profile's More button (see ``_FIND_MORE_BUTTON_FN_JS``). Returns
# true iff the click landed; the caller waits for [role='menu'] visibility
# before scanning the menu.
OPEN_MORE_BUTTON_JS = (
    r"""
(() => {
"""
    + _FIND_ACTION_ROOT_FN_JS
    + _FIND_MORE_BUTTON_FN_JS
    + r"""
  const main = document.querySelector('main');
  if (!main) return false;
  const moreBtn = findMoreButton(main);
  if (!moreBtn) return false;
  moreBtn.click();
  return true;
})
"""
)

# The More button's ``aria-expanded`` value ("true"/"false"), or null when
# there is no More button. Read before re-clicking, so an opening menu is
# never toggled shut.
MORE_EXPANDED_JS = (
    r"""
(() => {
"""
    + _FIND_ACTION_ROOT_FN_JS
    + _FIND_MORE_BUTTON_FN_JS
    + r"""
  const main = document.querySelector('main');
  if (!main) return null;
  const moreBtn = findMoreButton(main);
  return moreBtn ? moreBtn.getAttribute('aria-expanded') : null;
})
"""
)

# Bounded retry for a More click that landed before the top card hydrated.
_MORE_OPEN_ATTEMPTS = 3
_MORE_MENU_WAIT_MS = 2500
_MORE_RETRY_WAIT_S = 1.0
_VISIBLE_MENU_SELECTOR = "[role='menu'] >> visible=true"

# Attribute the menu scan and the top-card probe set on the one Connect
# control they chose, so the click that follows lands on exactly that
# element through a real (trusted) pointer click. Removed again after the
# click.
CONNECT_TARGET_ATTR = "data-mcp-connect-target"

# How long the menu scan keeps looking for a late Connect/Pending item.
_MENU_SCAN_RETRIES = 4
_MENU_SCAN_INTERVAL_S = 0.5

# Scan the open profile More menu for its Connect item, structurally.
#
# LinkedIn has rendered that item as an ``<a role="menuitem">`` to the
# profile URL keyed ``…state:invitation:…_connect`` (captured 2026-12-03), as
# a ``div[role="menuitem"]`` with no href at all, and (legacy) as the
# ``/preload/custom-invite/?vanityName=`` anchor. The signals, strongest
# first, none of which reads a word:
#
# * ``key``    — a ``componentkey`` invitation-state token ending ``_connect``
# * ``invite`` — a custom-invite href whose vanity matches the profile
# * ``invite_other_vanity`` — a custom-invite href naming another vanity;
#   inside the viewed profile's own More menu it is still that profile's
# * ``icon``   — the item's icon identifier (``svg#person-plus-…``,
#   ``data-test-icon``, ``li-icon[type]``, ``use[href]``) names a
#   person-plus / connect glyph. Icon ids are asset names, not translated.
#
# An item keyed ``_pending`` makes the whole answer ``pending`` and no
# Connect item is chosen even if one is present: a contradiction never
# opens the write gate. Two items at the strongest level found is
# ambiguity and chooses none. Items whose href leaves the profile
# (messaging, premium, company pages) are never Connect.
#
# Only visible ``[role="menu"]`` elements are scanned; the More menu is the
# one that just opened. With ``mark`` the chosen item's click target gets
# ``CONNECT_TARGET_ATTR``.
MORE_MENU_SCAN_JS = (
    r"""
((args) => {
  const username = args.username;
  const mark = !!args.mark;
  const attr = args.attr;
"""
    + _VANITY_FN_JS
    + r"""
  const names = targetNames(username);
  const visible = (el) => !!(el.getClientRects && el.getClientRects().length);
  const menus = [...document.querySelectorAll('[role="menu"]')].filter(visible);
  const ITEM = '[role="menuitem"], a[href], button, [role="button"]';
  const CONNECT_ICON = /(^|[^a-z])(person-plus|person-add|add-person|connect)(?![a-z])/i;
  const iconTokens = (el) => {
    const out = [];
    const nodes = [el, ...el.querySelectorAll('svg, use, li-icon, [data-test-icon]')];
    for (const n of nodes) {
      const tag = n.tagName.toLowerCase();
      if (tag === 'svg' && n.id) out.push(n.id);
      if (n.hasAttribute('data-test-icon')) out.push(n.getAttribute('data-test-icon'));
      if (tag === 'li-icon' && n.getAttribute('type')) out.push(n.getAttribute('type'));
      if (tag === 'use') {
        const h = n.getAttribute('href') || n.getAttribute('xlink:href') || '';
        if (h) out.push(h.replace(/^#/, ''));
      }
    }
    return out.filter(Boolean);
  };
  const hrefKind = (href) => {
    if (!href) return null;
    try {
      const u = new URL(href, 'https://www.linkedin.com/');
      if (u.pathname.includes('/preload/custom-invite')) return 'custom_invite';
      if (u.pathname.startsWith('/in/')) return 'profile';
      if (u.pathname.startsWith('/messaging/')) return 'messaging';
      if (u.pathname.startsWith('/premium/')) return 'premium';
      return 'other';
    } catch (e) {
      return 'other';
    }
  };
  const items = [];
  for (const menu of menus) {
    const all = [...menu.querySelectorAll(ITEM)];
    // Outermost interactive elements only: an <a role="menuitem"> and the
    // keyed <div> inside it are one item.
    const outer = all.filter((el) => {
      let p = el.parentElement;
      while (p && p !== menu) {
        if (p.matches(ITEM)) return false;
        p = p.parentElement;
      }
      return true;
    });
    for (const el of outer) items.push(el);
  }
  let pending = false;
  const described = items.map((el, index) => {
    const keys = [el, ...el.querySelectorAll('[componentkey]')]
      .map((n) => n.getAttribute('componentkey') || '')
      .filter((k) => k.includes('state:invitation:'));
    const keyed = keys.some((k) => k.endsWith('_connect'))
      ? 'connect'
      : keys.some((k) => k.endsWith('_pending')) ? 'pending' : null;
    if (keyed === 'pending') pending = true;
    const anchors = [el, ...el.querySelectorAll('a[href]')].filter((n) =>
      n.matches('a[href]'));
    let invite = null;
    const kinds = [];
    for (const a of anchors) {
      const href = a.getAttribute('href');
      kinds.push(hrefKind(href));
      const v = inviteVanity(href);
      if (v !== null) invite = names.has(v) ? 'match' : (invite || 'other');
    }
    const leaves = kinds.some((k) => k && k !== 'profile' && k !== 'custom_invite');
    const icons = iconTokens(el);
    const icon = !leaves && icons.some((t) => CONNECT_ICON.test(t));
    let signal = null;
    if (keyed === 'connect') signal = 'key';
    else if (invite === 'match') signal = 'invite';
    else if (invite === 'other') signal = 'invite_other_vanity';
    else if (icon) signal = 'icon';
    const inviteAnchor = anchors.find((a) => inviteVanity(a.getAttribute('href')) !== null);
    return {
      index,
      tag: el.tagName.toLowerCase(),
      role: el.getAttribute('role'),
      href_kind: kinds.find(Boolean) || null,
      keyed,
      icons: icons.slice(0, 3),
      has_aria_label: el.hasAttribute('aria-label'),
      connect_signal: signal,
      invite_href: inviteAnchor ? inviteAnchor.href : null,
    };
  });
  const rank = { key: 4, invite: 3, invite_other_vanity: 2, icon: 1 };
  let best = 0;
  for (const d of described) best = Math.max(best, rank[d.connect_signal] || 0);
  const top = described.filter((d) => best && (rank[d.connect_signal] || 0) === best);
  const chosen = !pending && top.length === 1 ? top[0] : null;
  if (chosen && mark) {
    const el = items[chosen.index];
    const target = el.matches('a[href], button, [role="menuitem"], [role="button"]')
      ? el
      : (el.querySelector('a[href], button, [role="button"]') || el);
    document.querySelectorAll(`[${attr}]`).forEach((n) => n.removeAttribute(attr));
    target.setAttribute(attr, '1');
  }
  return {
    menus: menus.length,
    items: described,
    pending,
    ambiguous: !pending && top.length > 1,
    connect: chosen,
  };
})
"""
)

# Mark the top card's own Connect control for a real click: the keyed
# ``_connect`` control inside the action root, else the vanity-matched
# custom-invite anchor. Used when the deeplink did not produce a usable
# invite dialog, so the dialog is opened the way a person would open it.
MARK_TOP_CARD_CONNECT_JS = (
    r"""
((args) => {
  const username = args.username;
  const attr = args.attr;
"""
    + _FIND_ACTION_ROOT_FN_JS
    + _VANITY_FN_JS
    + r"""
  const main = document.querySelector('main');
  if (!main) return false;
  const root = findActionRoot(main);
  let target = null;
  if (root) {
    const keyed = [...root.querySelectorAll(
      '[componentkey*="state:invitation:"][componentkey$="_connect"]')];
    for (const k of keyed) {
      const t = k.closest('a[href], button, [role="button"]');
      if (t && root.contains(t)) { target = t; break; }
    }
    if (!target) target = findInviteAnchor(root, username);
  }
  if (!target) return false;
  document.querySelectorAll(`[${attr}]`).forEach((n) => n.removeAttribute(attr));
  target.setAttribute(attr, '1');
  return true;
})
"""
)


# Click Accept on an incoming-request profile. Accept is the FIRST labeled
# button in the fingerprinted row — primary actions render first in
# top-card action rows (Connect/Message lead on other profile states; the
# inverse of dialogs, where the primary button renders last). Clicking the
# second button would silently and irreversibly Ignore the request, so the
# click only fires when the full fingerprint matched.
CLICK_INCOMING_ACCEPT_JS = (
    r"""
(() => {
"""
    + _FIND_INCOMING_ACTION_ROW_FN_JS
    + r"""
  const main = document.querySelector('main');
  if (!main) return false;
  const row = findIncomingActionRow(main);
  if (!row) return false;
  row.querySelectorAll('button[aria-label]')[0].click();
  return true;
})
"""
)


def _connection_result(
    url: str,
    status: str,
    message: str,
    *,
    note_sent: bool = False,
    profile: str = "",
    state_after_send: str | None = None,
) -> dict[str, Any]:
    """Build a structured response for a profile connection attempt."""
    result: dict[str, Any] = {
        "url": url,
        "status": status,
        "message": message,
        "note_sent": note_sent,
    }
    if state_after_send is not None:
        result["state_after_send"] = state_after_send
    if profile:
        result["profile"] = profile
    return result


# One main-profile read of one member, by username. The person workflow owns
# that read and this one only ever needs its ``main_profile`` text, so the
# borrow is a callable rather than the reader: this module never learns what
# the facade is, and the day the read moves again only the wiring does.
ReadMainProfile = Callable[[str], Awaitable[dict[str, Any]]]


# LinkedIn can hide the Pending control inside the profile's More menu: when
# the top card carries Message plus a recruiter action, there is no labeled
# Pending anchor in the action root, and the structural signals read as
# ``already_connected`` for a 2nd-degree profile with an invitation
# outstanding. The sent-invitations page lists every outstanding invitation
# with an anchor to the invitee's ``/in/{username}/`` profile, which is a URL
# pattern and so locale-independent. It shows the most recent invitations, so
# an older outstanding one can be missed; a miss keeps the prior state.
SENT_INVITATIONS_URL = "https://www.linkedin.com/mynetwork/invitation-manager/sent/"
_SENT_INVITATION_ANCHOR_SELECTOR = 'main a[href*="/in/"]'
INVITATION_PENDING_JS = (
    r"""
((names) => {
"""
    + _VANITY_FN_JS
    + r"""
  const list = Array.isArray(names) ? names : [names];
  const targets = new Set(list.map(normVanity).filter(Boolean));
  if (!targets.size) return false;
  const base = location.href.startsWith('http')
    ? location.href : 'https://www.linkedin.com/';
  for (const a of document.querySelectorAll('main a[href*="/in/"]')) {
    const href = a.getAttribute('href');
    if (!href) continue;
    try {
      const u = new URL(href, base);
      const m = u.pathname.match(/^\/in\/([^/?#]+)/);
      if (m && targets.has(normVanity(m[1]))) return true;
    } catch (e) {
      continue;
    }
  }
  return false;
})
"""
)


class ConnectionActions:
    """Send, accept and probe invitations for one LinkedIn member."""

    def __init__(
        self,
        session: PageSession,
        navigator: PageNavigator,
        read_main_profile: ReadMainProfile,
    ):
        self._session = session
        self._navigator = navigator
        self._read_main_profile = read_main_profile
        self._throttle_mark_at_send: int | None = None

    async def _dialog_is_open(self, *, timeout: int = 1000) -> bool:
        """Wait up to ``timeout`` ms for a visible invite-capable dialog.

        Waits for one to appear rather than answering from the moment of the
        call: a dialog a click is still mounting used to read as no dialog.
        """
        locator = self._session.page.locator(_VISIBLE_DIALOG_SELECTOR)
        try:
            await locator.first.wait_for(state="visible", timeout=timeout)
            return True
        except Exception:
            return False

    async def _scan_invite_dialog(self, *, mark: bool) -> dict[str, Any]:
        """Describe the open invite dialog (see ``INVITE_DIALOG_SCAN_JS``).

        With ``mark`` the dialog and its chosen buttons are tagged for the
        click and the close wait that follow. Never clicks anything.
        """
        try:
            data = await self._session.run_on_linkedin(
                INVITE_DIALOG_SCAN_JS,
                {
                    "dialogAttr": INVITE_DIALOG_ATTR,
                    "primaryAttr": INVITE_PRIMARY_ATTR,
                    "secondaryAttr": INVITE_SECONDARY_ATTR,
                    "mark": mark,
                },
            )
        except OffLinkedInLandingError:
            raise
        except Exception:
            logger.debug("Invite dialog scan failed", exc_info=True)
            data = None
        if not isinstance(data, dict) or "found" not in data:
            return {"found": False}
        return data

    async def _settle_invite_dialog(self) -> dict[str, Any]:
        """Wait until the open dialog shows a footer that holds still.

        Returns the last scan. Settled means a Send candidate exists and two
        scans in a row agree on the buttons; a dialog that never settles is
        returned as last seen and the click decides from a fresh scan.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _DIALOG_SETTLE_TIMEOUT_S
        previous: dict[str, Any] | None = None
        while True:
            scan = await self._scan_invite_dialog(mark=False)
            if scan.get("found") and scan.get("primary") and scan == previous:
                return scan
            previous = scan
            if loop.time() >= deadline:
                return scan
            await asyncio.sleep(_DIALOG_SETTLE_INTERVAL_S)

    async def _click_marked(self, attr: str, *, timeout: int = 5000) -> bool:
        """Real click on the element a dialog scan tagged with ``attr``."""
        selector = f"[{attr}]"
        try:
            if await self._session.page.locator(selector).count() == 0:
                return False
            async with linkedin_element(
                self._session.page.locator(selector).first, timeout=timeout
            ) as button:
                await button.click(timeout=timeout)
            return True
        except OffLinkedInLandingError:
            raise
        except Exception:
            logger.debug("Invite dialog click on %s failed", attr, exc_info=True)
            return False

    async def _click_dialog_secondary_button(self) -> bool:
        """Click the footer button before Send ("Add a note"), structurally."""
        scan = await self._scan_invite_dialog(mark=True)
        if not scan.get("secondary"):
            return False
        return await self._click_marked(INVITE_SECONDARY_ATTR)

    async def _click_dialog_primary_button(self, *, timeout: int = 5000) -> bool:
        """Click the open invite dialog's Send button.

        Send is the last button of the dialog's footer row (see
        ``INVITE_DIALOG_SCAN_JS``), never simply the last button in the
        markup: that one can be the dismiss control. A disabled Send is not
        clicked. Falls back to Enter on the same button when the click is
        intercepted. Returns whether Send was clicked or pressed.
        """
        scan = await self._scan_invite_dialog(mark=True)
        logger.info("Invite dialog before Send: %s", scan)
        if not scan.get("primary") or scan.get("primary_disabled"):
            return False
        if await self._click_marked(INVITE_PRIMARY_ATTR, timeout=timeout):
            return True
        selector = f"[{INVITE_PRIMARY_ATTR}]"
        try:
            if await self._session.page.locator(selector).count() == 0:
                return False
            # Through the handle, so Enter lands on this button in this
            # document rather than on whatever holds focus.
            async with linkedin_element(
                self._session.page.locator(selector).first
            ) as button:
                if (
                    not await button.is_enabled()
                    or await button.get_attribute("aria-disabled") == "true"
                ):
                    return False
                await button.press("Enter")
            return True
        except OffLinkedInLandingError:
            raise
        except Exception:
            logger.debug("Keyboard submit fallback failed", exc_info=True)
            return False

    async def _wait_invite_dialog_closed(self) -> bool:
        """Whether the dialog Send was clicked in closed in time."""
        try:
            await self._session.page.wait_for_selector(
                _INVITE_DIALOG_MARK_SELECTOR,
                state="hidden",
                timeout=_DIALOG_CLOSE_TIMEOUT_MS,
            )
            return True
        except PlaywrightTimeoutError:
            logger.info("Invite dialog did not close after Send")
            return False
        except OffLinkedInLandingError:
            raise
        except Exception:
            logger.debug("Invite dialog close wait failed", exc_info=True)
            return False

    async def _fill_dialog_textarea(self, value: str, *, timeout: int = 5000) -> bool:
        """Fill the first textarea inside the open dialog (structural)."""
        locator = self._session.page.locator(_DIALOG_TEXTAREA_SELECTOR).first
        try:
            if await self._session.page.locator(_DIALOG_TEXTAREA_SELECTOR).count() == 0:
                return False
            async with linkedin_element(locator, timeout=timeout) as textarea:
                await textarea.fill(value, timeout=timeout)
            return True
        except OffLinkedInLandingError:
            raise
        except Exception:
            logger.debug("Invite note fill failed", exc_info=True)
            return False

    async def _press_escape(self) -> None:
        """Press Escape in the current document, and only if it is LinkedIn's.

        Never through `page.keyboard`, which delivers to whatever document is
        current: a portal that replaced the page runs its own key handlers on
        it. Pressed on the handle of the element that has focus, or the body
        when nothing does: a handle press focuses its element first, so
        pressing on the body would take focus from a dialog whose own handler
        listens for Escape whenever the body can be focused. A document
        replaced after the check detaches the handle and fails the press
        instead of receiving it.

        Raises:
            OffLinkedInLandingError: When the current document is not LinkedIn's.
        """
        focused = await self._session.page.evaluate_handle(
            "() => document.activeElement || document.body"
        )
        element = focused.as_element()
        if element is None:
            await focused.dispose()
            async with linkedin_element(self._session.page.locator("body")) as body:
                await body.press("Escape")
            return
        async with linkedin_handle(element) as target:
            await target.press("Escape")

    async def _dismiss_dialog(self) -> None:
        """Dismiss any open dialog via Escape key (structural)."""
        await self._press_escape()
        try:
            await self._session.page.wait_for_selector(
                _DIALOG_SELECTOR,
                state="hidden",
                timeout=_DIALOG_DISMISS_TIMEOUT_MS,
            )
        except PlaywrightTimeoutError:
            pass

    async def _get_premium_upsell_message(self, *, timeout: int = 2500) -> str | None:
        """Return the raw LinkedIn Premium upsell dialog text when visible.

        LinkedIn intercepts invite-with-note flows with an upsell modal when
        the free personalized-note quota is exhausted. The detector itself is
        locale-independent: the modal links to ``/premium/...``. The returned
        message is the dialog text as rendered by LinkedIn, not a synthesized
        explanation.
        """
        locator = self._session.page.locator(_DIALOG_PREMIUM_LINK_SELECTOR).first
        try:
            await locator.wait_for(state="visible", timeout=timeout)
        except PlaywrightTimeoutError:
            return None
        except Exception:
            try:
                if not await locator.is_visible():
                    return None
            except Exception:
                return None

        try:
            message = await self._session.run_on_linkedin(
                """() => {
                    const visible = (el) => {
                        const r = el.getBoundingClientRect();
                        if (r.width <= 0 || r.height <= 0) return false;
                        const s = getComputedStyle(el);
                        return s.visibility !== 'hidden' && s.display !== 'none';
                    };
                    const links = [...document.querySelectorAll(
                        'dialog[open] a[href*="/premium/"], [role="dialog"] a[href*="/premium/"]'
                    )].filter((a) => {
                        const d = a.closest('dialog[open],[role="dialog"]');
                        return d && visible(d) && visible(a);
                    });
                    const link = links[links.length - 1];
                    if (!link) return '';
                    const dialog = link.closest('dialog[open],[role="dialog"]');
                    return dialog?.innerText || dialog?.textContent || link?.innerText || '';
                }"""
            )
            if isinstance(message, str) and message.strip():
                return message.strip()
        except OffLinkedInLandingError:
            raise
        except Exception:
            logger.debug("Could not read Premium upsell dialog text", exc_info=True)

        # The snapshot above can fail because the page left mid-read, and then
        # neither the link nor the bare fact of a dialog is LinkedIn's. Both
        # are taken only from a page that still is.
        try:
            async with linkedin_element(locator, timeout=timeout) as link:
                link_text = await link.inner_text()
            if link_text.strip():
                return link_text.strip()
        except OffLinkedInLandingError:
            raise
        except Exception:
            pass
        raise_if_off_linkedin(self._session.page.url)
        return "LinkedIn Premium upsell modal detected."

    async def _open_more_menu(self) -> bool:
        """Open the profile's More (three-dot) menu in a locale-independent way.

        Locates the More button structurally (``_FIND_MORE_BUTTON_FN_JS``):
        a ``button[aria-expanded]`` of the top-card action row, never a
        cover video's expander. Returns True iff a ``[role='menu']`` became
        visible.

        A click can land before the menu's trigger is ready, so it is
        retried a bounded number of times. Before each retry the button's
        ``aria-expanded`` is read: a menu that is opening is waited for,
        never clicked again, because a second click would close it.
        """
        for attempt in range(_MORE_OPEN_ATTEMPTS):
            if attempt:
                await asyncio.sleep(_MORE_RETRY_WAIT_S)
                try:
                    expanded = await self._session.run_on_linkedin(MORE_EXPANDED_JS)
                except OffLinkedInLandingError:
                    raise
                except Exception:
                    logger.debug("More button state read failed", exc_info=True)
                    return False
                if expanded is None:
                    return False
                if expanded == "true":
                    if await self._wait_for_menu():
                        return True
                    continue
            try:
                clicked = await self._session.run_on_linkedin(OPEN_MORE_BUTTON_JS)
            except OffLinkedInLandingError:
                raise
            except Exception:
                logger.debug("More button click via JS failed", exc_info=True)
                return False
            if not clicked:
                return False
            if await self._wait_for_menu():
                return True
            logger.debug("More menu did not appear after click %d", attempt + 1)
        return False

    async def _wait_for_menu(self) -> bool:
        """Wait for *a* visible ``[role='menu']``.

        Not ``wait_for_selector("[role='menu']")``: that follows the first
        match only, and a profile with a video carries the player's hidden
        ``[role='menu']`` inside ``<main>``, ahead of the More menu's portal
        in document order. Measured live 2026-12-05 under the launchd
        services' background QoS, where the player mounts first: More was
        open and its menu visible, and the wait still timed out.
        """
        try:
            await self._session.page.wait_for_selector(
                _VISIBLE_MENU_SELECTOR, timeout=_MORE_MENU_WAIT_MS
            )
            return True
        except PlaywrightTimeoutError:
            return False

    async def _click_incoming_accept(self) -> bool:
        """Click Accept on an incoming-request profile, locale-independently.

        Delegates to ``CLICK_INCOMING_ACCEPT_JS``: the click fires only
        when the full incoming-row fingerprint matches, and it targets the
        FIRST labeled button (Accept renders before Ignore — primary
        actions lead in top-card rows). Clicking the second button would
        silently and irreversibly Ignore the request; the strict
        fingerprint plus the caller's verify-after-click are the
        mitigations. Returns True iff the click landed.
        """
        try:
            return bool(await self._session.run_on_linkedin(CLICK_INCOMING_ACCEPT_JS))
        except OffLinkedInLandingError:
            raise
        except Exception:
            logger.debug("Incoming accept click via JS failed", exc_info=True)
            return False

    async def _invitation_is_pending(self, username: str, *aliases: str) -> bool:
        """Report whether the sent-invitations page lists an invitation to
        ``username`` (or any of ``aliases``).

        Used to settle states whose top-card signals do not show Pending
        (e.g. Pending hidden in the More menu or behind a Follow-primary
        layout). Navigates once and checks all names together. Operational
        errors (auth, restriction, rate limit, proxy, off-LinkedIn) propagate;
        transient page read failures report False so the caller keeps its
        structural answer.
        """
        names = [n for n in (username, *aliases) if n]
        if not names:
            return False
        try:
            await self._navigator._navigate_to_page(SENT_INVITATIONS_URL)
            await self._session.check_rate_limit()
            path = urlsplit(self._session.page.url).path
            if not path.startswith("/mynetwork/invitation-manager/sent"):
                return False
            try:
                await self._session.page.wait_for_selector(
                    _SENT_INVITATION_ANCHOR_SELECTOR, timeout=5000
                )
            except PlaywrightTimeoutError:
                return False
            return bool(
                await self._session.run_on_linkedin(INVITATION_PENDING_JS, names)
            )
        except LinkedInOperationError:
            raise
        except Exception:
            logger.debug("Sent-invitations check failed", exc_info=True)
            return False

    async def _read_action_signals(self, username: str) -> ActionSignals:
        """Read locale-independent structural signals for a profile's
        relationship state.

        Detection uses URL patterns and ARIA attribute presence only — never
        text values — per the AGENTS.md LinkedIn Page Rules. The vanityName invite
        anchor is searched document-wide because LinkedIn renders the More
        menu's contents in a portal-mounted ``[role='menu']`` outside ``<main>``;
        the URL is uniquely scoped to the target user, so document-wide
        search introduces no false positives. The compose anchor used for
        action-root discovery is scoped to ``<main>`` to avoid the
        portal-rendered "Send profile in a message" anchor that appears
        inside the More menu after click.
        """
        data = await self._session.run_on_linkedin(ACTION_SIGNALS_JS, username)
        if not isinstance(data, dict):
            return ActionSignals(
                has_invite_anchor=False,
                has_compose_anchor_in_action_root=False,
                has_edit_intro_anchor=False,
                has_labeled_action_button=False,
                has_labeled_action_anchor=False,
                has_incoming_action_row=False,
            )
        return ActionSignals(
            has_invite_anchor=bool(data.get("hasInvite")),
            has_compose_anchor_in_action_root=bool(data.get("hasComposeInActionRoot")),
            has_edit_intro_anchor=bool(data.get("hasEditIntro")),
            has_labeled_action_button=bool(data.get("hasLabeledActionButton")),
            has_labeled_action_anchor=bool(data.get("hasLabeledActionAnchor")),
            has_incoming_action_row=bool(data.get("hasIncomingActionRow")),
            has_connect_control=bool(data.get("hasConnectControl")),
            has_pending_control=bool(data.get("hasPendingControl")),
        )

    async def _wait_primary_enabled(self) -> None:
        """Poll briefly for Send to become enabled after filling a note."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _NOTE_SEND_ENABLE_TIMEOUT_S
        while True:
            scan = await self._scan_invite_dialog(mark=False)
            if (
                not scan.get("found")
                or not scan.get("primary")
                or not scan.get("primary_disabled")
            ):
                return
            if loop.time() >= deadline:
                return
            await asyncio.sleep(_NOTE_SEND_ENABLE_INTERVAL_S)

    async def _submit_invite_dialog(
        self, note: str | None
    ) -> tuple[bool, bool, str | None]:
        """Submit the invite dialog opened by the custom-invite deeplink.

        Returns ``(submitted, note_sent, note_limit_message)``.
        ``submitted`` means Send was clicked and the caller must verify via
        ``_verify_sent`` before concluding whether an invitation went out.

        ``note_sent`` reports *delivery*, not textarea fill — it stays
        False on any pre-close failure path, including a Premium upsell that
        blocks opening/filling the note or replaces the dialog in place
        (``dialog_closed`` is False), and also when a visible Premium dialog
        appears after the invite dialog closes (note delivery is unproven
        when LinkedIn shows the quota upsell). When Send was clicked and the
        invite dialog closed before a visible Premium dialog appeared,
        ``submitted`` is True alongside ``note_limit_message`` so the caller
        verifies first and reports ``custom_note_limit_reached`` only if the
        invitation is not pending.

        All interaction uses structural selectors and the footer geometry
        of ``INVITE_DIALOG_SCAN_JS`` — no localized text matching. Owns dialog cleanup: the dialog is
        dismissed on every failure path, callers must not dismiss again.
        """
        if not await self._dialog_is_open(timeout=_DIALOG_OPEN_TIMEOUT_MS):
            return False, False, None
        await self._settle_invite_dialog()

        note_filled = False
        if note:
            textarea_count = await self._session.page.locator(
                _DIALOG_TEXTAREA_SELECTOR
            ).count()
            if textarea_count == 0:
                # Reveal the note textarea via the secondary action.
                # Two layouts are now in the wild and both place "Add a
                # note" just before Send in the footer row:
                #   * Legacy invite dialog: dismiss (header), secondary
                #     "Add a note", primary "Send".
                #   * "Add a note to your invitation?" gating dialog
                #     (rolled out 2026-05): "Add a note", "Send without a
                #     note" -> the only path that mounts the textarea.
                #     See issue #455.
                # The dismiss control sits in the header, outside that row.
                # If LinkedIn ever serves a one-button footer, there is no
                # secondary to click; the textarea-presence recheck via
                # _fill_dialog_textarea then fails and the caller returns
                # connect_unavailable without sending.
                if await self._click_dialog_secondary_button():
                    textarea_appeared = True
                    try:
                        await self._session.page.wait_for_selector(
                            _DIALOG_TEXTAREA_SELECTOR,
                            state="visible",
                            timeout=3000,
                        )
                    except PlaywrightTimeoutError:
                        logger.debug("Note textarea did not appear")
                        textarea_appeared = False
                    # ponytail: LinkedIn now renders a persistent Premium
                    # nudge banner on this step even when quota is NOT
                    # exhausted (observed: "3 personalized invitations
                    # remaining this month" alongside a live, fillable
                    # textarea). Bailing on banner presence alone false-
                    # positives on every note send. Only treat it as a
                    # real block when the textarea never mounted at all —
                    # the one case where LinkedIn actually replaces the
                    # note UI with the upsell instead of showing both.
                    if not textarea_appeared:
                        note_limit_message = await self._get_premium_upsell_message()
                        if note_limit_message is not None:
                            logger.info(
                                "Premium upsell blocked opening invite note editor"
                            )
                            await self._dismiss_dialog()
                            return False, False, note_limit_message

            note_filled = await self._fill_dialog_textarea(note)
            if not note_filled:
                # Same gate as the reveal step: the Premium nudge banner sits
                # beside a live textarea, so a failed fill is a quota block
                # only once no visible textarea is left. A count that fails
                # proves no absence, so it claims no block either: a false
                # block invites the caller to resend without the note.
                try:
                    textarea_visible = (
                        await self._session.page.locator(
                            f"{_DIALOG_TEXTAREA_SELECTOR} >> visible=true"
                        ).count()
                        > 0
                    )
                except Exception:
                    textarea_visible = True
                if textarea_visible:
                    logger.info(
                        "Invite note fill failed without evidence of a quota block"
                    )
                    await self._dismiss_dialog()
                    return False, False, None
                note_limit_message = await self._get_premium_upsell_message()
                if note_limit_message is not None:
                    logger.info("Premium upsell blocked filling invite note")
                    await self._dismiss_dialog()
                    return False, False, note_limit_message
                await self._dismiss_dialog()
                return False, False, None
            await self._wait_primary_enabled()

        self._throttle_mark_at_send = throttled_count()
        sent = await self._click_dialog_primary_button()
        if not sent:
            self._throttle_mark_at_send = None
            # The Send click can also fail because LinkedIn swapped the
            # invite dialog for the Premium upsell at submit time — the
            # original primary button is then detached or pointer-event
            # covered, so the click raises or times out. Check for the
            # upsell here so we surface the raw note-limit message
            # instead of dismissing silently and returning
            # connect_unavailable.
            if note:
                note_limit_message = await self._get_premium_upsell_message()
                if note_limit_message is not None:
                    logger.info("Premium upsell modal intercepted invite submit click")
                    await self._dismiss_dialog()
                    return False, False, note_limit_message
            await self._dismiss_dialog()
            return False, False, None

        dialog_closed = await self._wait_invite_dialog_closed()

        # LinkedIn may swap the invite dialog for a Premium upsell when the
        # free note quota is exhausted: either in place (the marked dialog
        # fails to close) or by unmounting the invite dialog and mounting a
        # new visible upsell dialog (dialog_closed is True). Because
        # _get_premium_upsell_message matches visible elements only, a benign
        # nudge banner that unmounted with the closed invite dialog is not
        # reported, while a replacement upsell modal is caught.
        if note:
            upsell_timeout = _POST_CLOSE_UPSELL_TIMEOUT_MS if dialog_closed else 2500
            note_limit_message = await self._get_premium_upsell_message(
                timeout=upsell_timeout
            )
            if note_limit_message is not None:
                logger.info("Premium upsell modal intercepted invite submit")
                await self._dismiss_dialog()
                if dialog_closed:
                    return True, False, note_limit_message
                return False, False, note_limit_message

        return True, note_filled, None

    async def _probe_invite_note_limit(self) -> str | None:
        """Open the note editor only to read a Premium note-quota message.

        This is used when the profile did not expose the normal invite anchor.
        Navigating to the custom-invite deeplink and opening the note editor is
        non-destructive, but submitting would weaken the write gate for
        follow-only/unavailable profiles. Therefore this helper never clicks
        the primary Send button: it uses ``_settle_invite_dialog`` and
        ``_click_dialog_secondary_button`` to reveal the note editor, returns
        the raw LinkedIn Premium dialog text if LinkedIn shows it, then
        dismisses the dialog.
        """
        if not await self._dialog_is_open(timeout=5000):
            return None
        note_limit_message = await self._get_premium_upsell_message(timeout=500)
        if note_limit_message is not None:
            await self._dismiss_dialog()
            return note_limit_message

        try:
            textarea_count = await self._session.page.locator(
                _DIALOG_TEXTAREA_SELECTOR
            ).count()
        except Exception:
            textarea_count = 0
        if textarea_count > 0:
            await self._dismiss_dialog()
            return None

        await self._settle_invite_dialog()
        if await self._click_dialog_secondary_button():
            try:
                await self._session.page.wait_for_selector(
                    _DIALOG_TEXTAREA_SELECTOR,
                    state="visible",
                    timeout=3000,
                )
            except PlaywrightTimeoutError:
                logger.debug("Note textarea did not appear during quota probe")

        note_limit_message = await self._get_premium_upsell_message()
        await self._dismiss_dialog()
        return note_limit_message

    def _profile_vanity(self, username: str) -> str:
        """The vanity of the profile the page shows, else ``username``.

        An old or differently cased vanity redirects to the current one, and
        the custom-invite deeplink must name the current one.
        """
        try:
            path = urlsplit(self._session.page.url).path
        except Exception:
            return username
        parts = [p for p in path.split("/") if p]
        if len(parts) >= 2 and parts[0] == "in":
            return unquote(parts[1]) or username
        return username

    async def _close_menu(self) -> None:
        """Close an open More menu before navigating or clicking elsewhere."""
        try:
            await self._press_escape()
        except OffLinkedInLandingError:
            raise
        except Exception:
            logger.debug("Escape after More-menu scan failed", exc_info=True)

    async def _scan_more_menu(self, username: str, *, mark: bool) -> dict[str, Any]:
        """Describe the open More menu and find its Connect item (structural).

        See ``MORE_MENU_SCAN_JS``. With ``mark`` the chosen item is tagged
        for ``_click_connect_target``. Never clicks anything.
        """
        try:
            data = await self._session.run_on_linkedin(
                MORE_MENU_SCAN_JS,
                {"username": username, "mark": mark, "attr": CONNECT_TARGET_ATTR},
            )
        except OffLinkedInLandingError:
            raise
        except Exception:
            logger.debug("More-menu scan failed", exc_info=True)
            data = None
        if not isinstance(data, dict):
            return {"menus": 0, "items": [], "pending": False, "connect": None}
        return data

    async def _mark_top_card_connect(self, username: str) -> bool:
        """Tag the top card's own Connect control for a real click."""
        try:
            return bool(
                await self._session.run_on_linkedin(
                    MARK_TOP_CARD_CONNECT_JS,
                    {"username": username, "attr": CONNECT_TARGET_ATTR},
                )
            )
        except OffLinkedInLandingError:
            raise
        except Exception:
            logger.debug("Top-card Connect probe failed", exc_info=True)
            return False

    async def _click_connect_target(self) -> bool:
        """Click the element a probe tagged as Connect, with a real click."""
        locator = self._session.page.locator(f"[{CONNECT_TARGET_ATTR}]").first
        try:
            if (
                await self._session.page.locator(f"[{CONNECT_TARGET_ATTR}]").count()
                == 0
            ):
                return False
            async with linkedin_element(locator, timeout=5000) as target:
                await target.click(timeout=5000)
            return True
        except OffLinkedInLandingError:
            raise
        except Exception:
            logger.debug("Connect control click failed", exc_info=True)
            return False
        finally:
            try:
                await self._session.page.evaluate(
                    "(attr) => document.querySelectorAll(`[${attr}]`)"
                    ".forEach((n) => n.removeAttribute(attr))",
                    CONNECT_TARGET_ATTR,
                )
            except Exception:
                pass

    async def _probe_more_menu(
        self, username: str, *, mark: bool
    ) -> tuple[dict[str, Any], bool]:
        """Open the More menu and scan it. Returns ``(report, menu_left_open)``.

        The menu is left open only when ``mark`` chose a Connect item, so
        the caller can click it; every other outcome closes it.

        The Connect item sits in its own lazily mounted component inside the
        menu, so a scan that finds neither Connect nor Pending is repeated a
        few times before the menu is taken to have none.
        """
        report: dict[str, Any] = {"opened": False}
        if not await self._open_more_menu():
            return report, False
        report["opened"] = True
        scan = await self._scan_more_menu(username, mark=mark)
        for _ in range(_MENU_SCAN_RETRIES):
            if scan.get("connect") or scan.get("pending") or scan.get("ambiguous"):
                break
            await asyncio.sleep(_MENU_SCAN_INTERVAL_S)
            scan = await self._scan_more_menu(username, mark=mark)
        report.update(scan)
        keep_open = bool(mark and scan.get("connect"))
        if not keep_open:
            await self._close_menu()
        return report, keep_open

    async def _settled_state(self, username: str) -> tuple[str, dict[str, Any]]:
        """Re-read the profile and its structural state after a write attempt.

        Leaves the browser on the profile: the sent-invitations list is not
        consulted here, because it navigates away from the controls the
        caller may still need to click. ``_pending_elsewhere`` does that.
        """
        profile = await self._read_main_profile(username)
        signals = await self._read_action_signals(username)
        return connection.detect_connection_state(signals), profile

    async def _pending_elsewhere(self, username: str, vanity: str) -> bool:
        """Whether the sent-invitations list holds an invitation to them.

        Navigates away from the profile once, checking both ``username`` and
        ``vanity`` together; call it only once nothing on the profile is left
        to click.
        """
        if vanity.lower() != username.lower():
            return await self._invitation_is_pending(username, vanity)
        return await self._invitation_is_pending(username)

    def _raise_if_throttled(
        self,
        *,
        profile: dict[str, Any] | None = None,
        after_send: bool = False,
    ) -> None:
        """Raise ``RateLimitError`` on throttling that explains a failure.

        Pre-send checks require a throttled top-level document navigation
        (``document_throttled``) or a ``main_profile`` section error with
        ``error_type == "rate_limit"``, so pre-send beacon/subresource 429s
        alone do not raise. After Send was clicked (``after_send=True``), any
        new LinkedIn refusal recorded after ``_throttle_mark_at_send``
        (including an XHR/fetch 429/999 on the invite submit request itself)
        also raises with the post-send caveat.
        """
        doc_throttled = document_throttled()
        post_send_throttled = (
            after_send
            and self._throttle_mark_at_send is not None
            and throttled_count() > self._throttle_mark_at_send
        )
        section_error = (
            (profile or {}).get("section_errors", {}).get("main_profile", {})
        )
        section_rate_limited = (
            isinstance(section_error, dict)
            and section_error.get("error_type") == "rate_limit"
        )
        if not doc_throttled and not post_send_throttled and not section_rate_limited:
            return
        evidence = (
            throttle_evidence() if (doc_throttled or post_send_throttled) else None
        )
        message = (
            evidence
            or (
                section_error.get("error_message")
                if isinstance(section_error, dict)
                else None
            )
            or "Rate limit detected while connecting."
        )
        raise RateLimitError(
            message,
            suggested_wait_time=throttled_retry_after() or 300,
            caveat=_POST_SEND_RATE_LIMIT_CAVEAT if after_send else None,
        )

    async def _probe_invite_dialog(self, invite_url: str) -> dict[str, Any]:
        """Open the custom-invite deeplink, describe its dialog, dismiss it.

        The dry run's look at the dialog a send would use. Opening the
        deeplink sends nothing (the note-quota probe relies on the same),
        and nothing in the dialog is clicked: Escape closes it.
        """
        await self._navigator._navigate_to_page(invite_url)
        if not await self._dialog_is_open(timeout=_DIALOG_OPEN_TIMEOUT_MS):
            return {"opened": False}
        scan = await self._settle_invite_dialog()
        await self._dismiss_dialog()
        report = {
            key: scan.get(key)
            for key in (
                "buttons",
                "footer",
                "primary",
                "primary_disabled",
                "secondary",
                "textarea",
                "email_input",
                "premium_link",
            )
        }
        report["opened"] = bool(scan.get("found"))
        report["send_ready"] = bool(
            scan.get("found")
            and scan.get("primary")
            and not scan.get("primary_disabled")
        )
        return report

    @staticmethod
    def _dialog_phrase(report: dict[str, Any]) -> str:
        if report.get("send_ready"):
            return "the invite dialog opened with a usable Send button"
        if report.get("opened"):
            return "the invite dialog opened but shows no usable Send button"
        return "the invite dialog did not open"

    async def _verify_sent(
        self,
        username: str,
        url: str,
        page_text: str,
        note_sent: bool,
        *,
        note_limit_message: str | None = None,
    ) -> dict[str, Any]:
        """Report a clicked Send as sent only once LinkedIn shows it pending.

        Waits a randomized settle delay after Send, then performs one light
        profile re-read (navigate, check_rate_limit, wait for ``main``, read
        action signals — no scrolling, modal dismissal, or URN extraction).
        Non-operational exceptions during that re-read are logged and fall
        through to the sent-list check with ``verified_state == "unknown"``.
        When the profile does not show Pending, falls back to one sent-list
        check. Anything short of pending is not ``connected``: when a Premium
        upsell appeared after the invite dialog closed, reports
        ``custom_note_limit_reached``; otherwise ``send_failed`` while the
        profile still offers Connect, ``unconfirmed`` otherwise, both naming
        the state observed.
        """
        settle = (
            random.uniform(*_VERIFY_SETTLE_S)
            if isinstance(_VERIFY_SETTLE_S, tuple)
            else _VERIFY_SETTLE_S
        )
        await asyncio.sleep(settle)

        verified_state = "unknown"
        try:
            try:
                await self._navigator._navigate_to_page(url)
                await self._session.check_rate_limit()
                try:
                    await self._session.page.wait_for_selector("main", timeout=5000)
                except PlaywrightTimeoutError:
                    logger.debug(
                        "Profile main did not appear during post-send verification"
                    )
                verified_signals = await self._read_action_signals(username)
                verified_state = connection.detect_connection_state(verified_signals)
            except LinkedInOperationError:
                raise
            except Exception:
                logger.debug(
                    "Post-send profile re-read failed; falling back to sent list",
                    exc_info=True,
                )
                verified_state = "unknown"

            if verified_state != "pending" and await self._pending_elsewhere(
                username, self._profile_vanity(username)
            ):
                logger.info(
                    "Invitation to %s is on the sent list although the profile reads %s",
                    username,
                    verified_state,
                )
                verified_state = "pending"
        except RateLimitError as exc:
            if not exc.caveat:
                raise RateLimitError(
                    str(exc),
                    suggested_wait_time=exc.suggested_wait_time,
                    caveat=_POST_SEND_RATE_LIMIT_CAVEAT,
                ) from exc
            raise

        if verified_state == "pending":
            return _connection_result(
                url,
                "connected",
                "Connection request sent. State after send: pending.",
                note_sent=note_sent,
                profile=page_text,
                state_after_send="pending",
            )
        self._raise_if_throttled(after_send=True)
        if note_limit_message is not None:
            return _connection_result(
                url,
                "custom_note_limit_reached",
                note_limit_message,
                note_sent=False,
                profile=page_text,
                state_after_send=verified_state,
            )
        logger.warning(
            "Send clicked for %s but LinkedIn shows no pending invitation "
            "(state after send: %s)",
            username,
            verified_state,
        )
        if verified_state == "connectable":
            return _connection_result(
                url,
                "send_failed",
                "Submitted the invite dialog but the profile still exposes "
                "Connect and the sent list does not hold the invitation. "
                "State after send: connectable.",
                note_sent=note_sent,
                profile=page_text,
                state_after_send=verified_state,
            )
        return _connection_result(
            url,
            "unconfirmed",
            "Send was clicked but LinkedIn does not show the invitation as "
            f"pending. State after send: {verified_state}.",
            note_sent=note_sent,
            profile=page_text,
            state_after_send=verified_state,
        )

    async def connect_with_person(
        self,
        username: str,
        *,
        note: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Send a LinkedIn connection request or accept an incoming one.

        Detection is locale-independent: classification uses URL patterns
        (vanityName invite anchor, edit-intro anchor), ``componentkey``
        invitation-state tokens, icon identifiers and ARIA-attribute presence
        on top-card controls. Nothing is ever sent unless LinkedIn exposed a
        Connect control for this profile, and Pending / already-connected
        profiles never reach a write.

        Order of attempts:

        1. Connect visible in the top card: open the
           ``/preload/custom-invite/?vanityName=`` deeplink and submit its
           dialog. If that dialog is missing or does not submit, re-read the
           profile and, only while it still offers Connect, click the
           top-card Connect control (else the More-menu item) and submit the
           dialog that opens.
        2. No Connect in the top card, whatever state was read: open the More
           menu, find the Connect item structurally, click it and submit the
           dialog (blank Send, or "Add a note" when a note is given). A
           Pending item there reports ``pending``.
        3. Otherwise ``pending`` (sent-invitations list), ``already_connected``
           or ``connect_unavailable``.

        Every send is verified by re-reading the profile for Pending (and the
        sent-invitations list when the profile does not show it); a Send that
        LinkedIn does not show as pending is ``unconfirmed`` or
        ``send_failed``, never ``connected``.

        With ``dry_run`` the same detection runs, the More menu is opened and
        scanned, and the call stops before any Connect, Accept or Send click.
        When Connect is reachable it opens the custom-invite deeplink, which
        sends nothing, describes the dialog (``detection.invite_dialog``) and
        closes it with Escape. It returns ``status: "dry_run"`` (Connect
        reachable) or the state it read, with ``dry_run: true`` and a
        ``detection`` report.
        """
        self._throttle_mark_at_send = None
        username = normalize_person_identifier(username)
        url = person_profile_url(username, "/")
        detection: dict[str, Any] = {}
        latest_profile: dict[str, Any] | None = None

        def result(status: str, message: str, **kwargs: Any) -> dict[str, Any]:
            if status in _NON_CONFIRMED_STATUSES:
                self._raise_if_throttled(profile=latest_profile, after_send=False)
            out = _connection_result(url, status, message, **kwargs)
            if dry_run:
                out["dry_run"] = True
                out["detection"] = detection
            return out

        profile = await self._read_main_profile(username)
        latest_profile = profile
        page_text = profile.get("sections", {}).get("main_profile", "")
        if not page_text:
            return result("unavailable", "Could not read profile page.")

        vanity = self._profile_vanity(username)
        signals = await self._read_action_signals(username)
        state = connection.detect_connection_state(signals)
        detection["state"] = state
        detection["profile_vanity"] = vanity
        detection["top_card_connect"] = connection.offers_connect(signals)
        logger.info(
            "Connection signals for %s: state=%s signals=%s", username, state, signals
        )

        if state == "self_profile":
            return result(
                "connect_unavailable",
                "Cannot send a connection request to your own profile.",
                profile=page_text,
            )
        if state == "pending":
            return result(
                "pending",
                "A connection request is already pending for this profile.",
                profile=page_text,
            )

        if state == "incoming_request":
            if dry_run:
                return result(
                    "dry_run",
                    "Dry run: an incoming invitation would be accepted; "
                    "nothing was clicked.",
                    profile=page_text,
                )
            return await self._accept_incoming(username, url, page_text)

        invite_url = (
            "https://www.linkedin.com/preload/custom-invite/"
            f"?vanityName={quote_plus(vanity)}"
        )

        if connection.offers_connect(signals):
            detection["connect_via"] = "top_card"
            if dry_run:
                dialog = await self._probe_invite_dialog(invite_url)
                detection["invite_dialog"] = dialog
                return result(
                    "dry_run",
                    "Dry run: Connect is visible in the top card; "
                    f"{self._dialog_phrase(dialog)}; nothing was clicked "
                    "in it or sent.",
                    profile=page_text,
                )
            await self._navigator._navigate_to_page(invite_url)
            submitted, note_sent, note_limit_message = await self._submit_invite_dialog(
                note
            )
            if submitted:
                return await self._verify_sent(
                    username,
                    url,
                    page_text,
                    note_sent,
                    note_limit_message=note_limit_message,
                )
            if note_limit_message is not None:
                return result(
                    "custom_note_limit_reached",
                    note_limit_message,
                    note_sent=False,
                    profile=page_text,
                )
            # The deeplink did not give a usable dialog. Before trying again
            # by click, make sure the first attempt did not land after all.
            logger.info(
                "Custom-invite dialog for %s did not submit; falling back to "
                "the Connect control on the profile",
                username,
            )
            state, profile = await self._settled_state(username)
            latest_profile = profile
            page_text = profile.get("sections", {}).get("main_profile", "") or page_text
            if state == "pending":
                return result(
                    "connected",
                    "Connection request sent. State after send: pending.",
                    note_sent=False,
                    profile=page_text,
                    state_after_send="pending",
                )
            if state == "already_connected":
                if await self._pending_elsewhere(username, vanity):
                    return result(
                        "connected",
                        "Connection request sent. State after send: pending.",
                        note_sent=False,
                        profile=page_text,
                        state_after_send="pending",
                    )
                return result(
                    "already_connected",
                    "You are already connected with this profile.",
                    profile=page_text,
                )
            if await self._mark_top_card_connect(vanity):
                if await self._click_connect_target():
                    return await self._finish_click_send(username, url, page_text, note)
            # No top-card control to click: the More menu may hold it.
            report, ready = await self._probe_more_menu(vanity, mark=True)
            detection["more_menu"] = report
            if report.get("pending"):
                return result(
                    "connected",
                    "Connection request sent. State after send: pending.",
                    note_sent=False,
                    profile=page_text,
                    state_after_send="pending",
                )
            if ready and await self._click_connect_target():
                return await self._finish_click_send(username, url, page_text, note)
            if ready:
                await self._close_menu()
            return result(
                "connect_unavailable",
                "LinkedIn did not open a usable invite dialog for this profile.",
                profile=page_text,
            )

        # No Connect in the top card. Whatever state was read, the More menu
        # is the next place LinkedIn puts Connect (and sometimes Pending).
        report, _ = await self._probe_more_menu(vanity, mark=False)
        detection["more_menu"] = report
        logger.info("More-menu scan for %s: %s", username, report)
        if report.get("pending"):
            return result(
                "pending",
                "A connection request is already pending for this profile.",
                profile=page_text,
            )
        chosen = report.get("connect")
        pending_checked = False
        if chosen:
            detection["connect_via"] = "more_menu"
            if chosen.get("invite_href"):
                invite_url = chosen["invite_href"]
            if dry_run:
                dialog = await self._probe_invite_dialog(invite_url)
                detection["invite_dialog"] = dialog
                return result(
                    "dry_run",
                    "Dry run: Connect is reachable in the More menu "
                    f"(signal: {chosen.get('connect_signal')}); "
                    f"{self._dialog_phrase(dialog)}; nothing was clicked in "
                    "it or sent.",
                    profile=page_text,
                )
            # The deeplink first, as for the top card: measured on 7 Dec 2026,
            # every send that reached LinkedIn's pending list went through
            # the deeplink's dialog, and none of the in-page menu clicks did.
            # The menu item stays the fallback, and is clicked only after a
            # re-read shows the deeplink attempt did not land after all.
            await self._navigator._navigate_to_page(invite_url)
            submitted, note_sent, note_limit_message = await self._submit_invite_dialog(
                note
            )
            if submitted:
                return await self._verify_sent(
                    username,
                    url,
                    page_text,
                    note_sent,
                    note_limit_message=note_limit_message,
                )
            if note_limit_message is not None:
                return result(
                    "custom_note_limit_reached",
                    note_limit_message,
                    note_sent=False,
                    profile=page_text,
                )
            logger.info(
                "Custom-invite dialog for %s did not submit; falling back to "
                "the More-menu Connect item",
                username,
            )
            state, profile = await self._settled_state(username)
            latest_profile = profile
            page_text = profile.get("sections", {}).get("main_profile", "") or page_text
            if state == "pending":
                return result(
                    "connected",
                    "Connection request sent. State after send: pending.",
                    note_sent=False,
                    profile=page_text,
                    state_after_send="pending",
                )
            report, ready = await self._probe_more_menu(vanity, mark=True)
            detection["more_menu_retry"] = report
            if report.get("pending"):
                return result(
                    "connected",
                    "Connection request sent. State after send: pending.",
                    note_sent=False,
                    profile=page_text,
                    state_after_send="pending",
                )
            if ready and await self._click_connect_target():
                return await self._finish_click_send(username, url, page_text, note)
            if ready:
                await self._close_menu()
            pending_checked = True
            if await self._pending_elsewhere(username, vanity):
                return result(
                    "connected",
                    "Connection request sent. State after send: pending.",
                    note_sent=False,
                    profile=page_text,
                    state_after_send="pending",
                )

        # Nothing to click. Pending can hide where no probe sees it, so the
        # sent-invitations list settles it before any other answer.
        if not pending_checked and await self._pending_elsewhere(username, vanity):
            return result(
                "pending",
                "A connection request is already pending for this profile.",
                profile=page_text,
            )
        if state == "already_connected":
            return result(
                "already_connected",
                "You are already connected with this profile.",
                profile=page_text,
            )
        if note and not dry_run:
            # Open the deeplink only as a non-submitting probe so the
            # Premium note-quota block can be reported without sending from
            # a profile that exposed no Connect.
            logger.info(
                "No Connect control for %s; probing custom-invite deeplink "
                "because a personalized note was requested",
                username,
            )
            await self._navigator._navigate_to_page(invite_url)
            note_limit_message = await self._probe_invite_note_limit()
            if note_limit_message is not None:
                return result(
                    "custom_note_limit_reached",
                    note_limit_message,
                    note_sent=False,
                    profile=page_text,
                )
        return result(
            "connect_unavailable",
            "LinkedIn did not expose a usable Connect action for this profile.",
            profile=page_text,
        )

    async def _finish_click_send(
        self,
        username: str,
        url: str,
        page_text: str,
        note: str | None,
    ) -> dict[str, Any]:
        """Finish a send after a Connect control was clicked.

        The click normally opens the invite dialog. When it does not, the
        profile is re-read: LinkedIn sometimes sends without a dialog,
        and a profile that already shows Pending must never be sent again.
        """
        if await self._dialog_is_open(timeout=_DIALOG_OPEN_TIMEOUT_MS):
            submitted, note_sent, note_limit_message = await self._submit_invite_dialog(
                note
            )
            if submitted:
                return await self._verify_sent(
                    username,
                    url,
                    page_text,
                    note_sent,
                    note_limit_message=note_limit_message,
                )
            if note_limit_message is not None:
                return _connection_result(
                    url,
                    "custom_note_limit_reached",
                    note_limit_message,
                    note_sent=False,
                    profile=page_text,
                )
            self._raise_if_throttled(after_send=False)
            return _connection_result(
                url,
                "connect_unavailable",
                "LinkedIn did not open a usable invite dialog for this profile.",
                profile=page_text,
            )

        state, profile = await self._settled_state(username)
        text = profile.get("sections", {}).get("main_profile", "") or page_text
        vanity = self._profile_vanity(username)
        if state == "pending" or (
            state != "connectable" and await self._pending_elsewhere(username, vanity)
        ):
            return _connection_result(
                url,
                "connected",
                "Connection request sent without a dialog. State after send: pending.",
                note_sent=False,
                profile=text,
                state_after_send="pending",
            )
        if state == "already_connected":
            return _connection_result(
                url,
                "already_connected",
                "You are already connected with this profile.",
                profile=text,
            )
        self._raise_if_throttled(profile=profile, after_send=False)
        return _connection_result(
            url,
            "connect_unavailable",
            "LinkedIn did not open a usable invite dialog for this profile.",
            profile=text,
        )

    async def _accept_incoming(
        self, username: str, url: str, page_text: str
    ) -> dict[str, Any]:
        """Accept an incoming invitation and verify the 1st-degree transition."""
        # Accept clicks the first labeled button in the fingerprinted
        # row. There is deliberately no locale-text fallback: clicking
        # a button matched by exact text anywhere in the page risks
        # hitting the wrong control (or the Ignore button in another
        # locale), and accepting/ignoring is irreversible. When the
        # fingerprint does not match we report send_failed rather than
        # guess.
        clicked = await self._click_incoming_accept()
        if not clicked:
            self._raise_if_throttled(after_send=False)
            return _connection_result(
                url,
                "send_failed",
                "Could not find or click the Accept button.",
                profile=page_text,
            )
        # LinkedIn propagates the accepted state asynchronously; an
        # immediate re-read can still render the old top card and
        # would report send_failed for a successful accept (observed
        # live 2026-06-11). Verify with one settle retry.
        verified: dict[str, Any] = {}
        verified_text = ""
        verified_state = None
        for attempt in range(2):
            if attempt:
                await asyncio.sleep(3.0)
            verified = await self._read_main_profile(username)
            verified_text = verified.get("sections", {}).get("main_profile", "")
            verified_signals = await self._read_action_signals(username)
            verified_state = connection.detect_connection_state(verified_signals)
            if verified_state == "already_connected":
                break
        if verified_state != "already_connected":
            self._raise_if_throttled(profile=verified, after_send=False)
            return _connection_result(
                url,
                "send_failed",
                "Accepted, but the profile did not transition to 1st-degree.",
                profile=verified_text or page_text,
            )
        return _connection_result(
            url,
            "accepted",
            "Connection request accepted.",
            profile=verified_text,
        )
