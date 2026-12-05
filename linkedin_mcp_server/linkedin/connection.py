"""Locale-independent connection-state detection from action-area DOM signals.

LinkedIn translates every visible label, but the URLs it links to and the
ARIA attributes it sets do not depend on UI language. Detection here uses:

* ``/in/USER/edit/intro/`` anchor → self profile
* ``/preload/custom-invite/?vanityName=USER`` anchor → connectable (legacy)
* ``componentkey`` invitation-state token on the top-card (or More-menu)
  control: ``…state:invitation:…_connect`` → connectable,
  ``…state:invitation:…_pending`` → pending. The key is an internal
  component identifier LinkedIn builds from the member URN and a state
  token; it is not translated, unlike the label beside it.
* ``/messaging/compose/`` anchor presence inside the top-card action root,
  combined with attribute-presence checks on action buttons
  (``aria-label`` set vs. unset on ``<button>``s) → 1st-degree vs. follow-only

Per ``AGENTS.md`` LinkedIn Page Rules, classification logic relies on URL
patterns and attribute *presence* — never on the values of locale-dependent
text labels like "Connect", "Follow", or "1st". Incoming-request detection
is fully structural: the Accept/Ignore action row is fingerprinted by
attribute presence, element counts, and DOM order
(see :attr:`ActionSignals.has_incoming_action_row`), so no text labels are
read for any state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ConnectionState = Literal[
    "already_connected",
    "pending",
    "incoming_request",
    "connectable",
    "follow_only",
    "self_profile",
    "unavailable",
]


@dataclass(frozen=True)
class ActionSignals:
    """Structural signals read from the top-card action area.

    All fields are locale-independent: each is the result of either a URL
    pattern match or the *presence* (not value) of an ARIA attribute.
    Detection downstream never reads the contents of an aria-label —
    only whether it is set on a button — so the verb portion of labels
    like "Follow {Name}" or "Folgen {Name}" is irrelevant.
    """

    has_invite_anchor: bool
    """``a[href*="/preload/custom-invite/?vanityName={user}"]`` exists in
    ``document`` (covers both the in-DOM action area and portal-rendered
    More-menu overlays). vanityName scoping prevents false positives from
    Connect anchors targeting other profiles on the page."""

    has_compose_anchor_in_action_root: bool
    """``a[href*="/messaging/compose/"]`` exists *inside* the action root
    found by walking up from any compose anchor in ``<main>``. This is the
    Message anchor in the top-card action button row."""

    has_edit_intro_anchor: bool
    """``a[href*="/in/{user}/edit/intro/"]`` exists in ``<main>``. Only
    rendered when viewing your own profile."""

    has_labeled_action_button: bool
    """At least one ``<button>`` with an ``aria-label`` attribute and no
    ``aria-expanded`` attribute exists inside the action root. Primary action ``<button>``s (Follow,
    Connect, Save in Sales Navigator) carry ``aria-label`` for screen
    readers. The profile More button carries ``aria-expanded`` (and, since
    late 2026, an ``aria-label`` too) and is not counted here. Absence of any labeled button means there is no
    primary action ``<button>`` targeting this person."""

    has_labeled_action_anchor: bool
    """At least one ``<a>`` with an ``aria-label`` attribute exists
    inside the action root. This is *not* a Pending signal on its own:
    LinkedIn now renders both Connect ("Invite {Name} to connect") and
    Pending ("Pending, click to withdraw…") as labeled ``<a>``s linking
    to the profile URL, so the two differ only in label text and
    ``componentkey``. A labeled anchor that carries neither recognised
    key makes the state ``unavailable`` and the caller confirms Pending
    against the sent-invitations list instead."""

    has_incoming_action_row: bool
    """The top-card action row matches the incoming-request fingerprint:
    exactly three ``<button>``s in the smallest multi-button container
    around a ``button[aria-expanded]`` — two with ``aria-label``
    (Accept, Ignore) preceding one unlabeled expander (More) — and the
    container holds no compose anchor, no invite anchor, and no labeled
    ``<a>``. All checks are attribute presence and structural counts per
    the AGENTS.md LinkedIn Page Rules; no label values are read. Verified
    live 2026-06-11 against two German-locale incoming-request profiles.
    Computed independently of the compose-anchor action-root walk, which
    finds no top-card root on incoming profiles (they have no Message
    button) and would otherwise mis-anchor on sidebar cards."""

    has_connect_control: bool = False
    """An element whose ``componentkey`` carries the invitation-state token
    ending in ``_connect`` (``ConnectButtonstate:invitation:urn:li:member:
    N_connect``) exists inside the action root or inside an open
    ``[role="menu"]`` portal outside ``<main>`` (the profile More menu).
    Since late 2026 LinkedIn renders Connect as ``<a href="/in/USER/"
    aria-label=…>`` (or a menu item of that shape) instead of the
    custom-invite anchor; only this key tells it apart from Pending.
    Sidebar "People you may know" cards carry the same key for *other*
    members, so the search is scoped to the action root and the menu
    portal, never all of ``<main>``. Observed live 2026-12-03."""

    has_pending_control: bool = False
    """Same scope as :attr:`has_connect_control`, key ending in
    ``_pending`` — LinkedIn's Pending/withdraw control for an outgoing
    invitation. Observed live 2026-12-03 on a profile listed on the
    sent-invitations page."""


def detect_connection_state(signals: ActionSignals) -> ConnectionState:
    """Determine the relationship state for a profile from structural signals.

    Resolution order:

    1. ``self_profile`` — edit-intro anchor (URL).
    2. ``connectable`` — vanityName invite anchor (URL, legacy markup) or
       a ``_connect`` invitation-keyed control in the action root / More
       menu.
    3. ``incoming_request`` — structural action-row fingerprint.
    4. ``pending`` — a ``_pending`` invitation-keyed control in the
       action root / More menu (LinkedIn's real Pending control).
    5. ``unavailable`` — a labeled action ``<a>`` that carries neither
       key. A labeled anchor is no longer enough to mean Pending (Connect
       is a labeled anchor too); ``connect_with_person`` confirms Pending
       through the sent-invitations list before reporting this state.
    6. ``already_connected`` — compose anchor present in action root and
       no labeled action button. (1st-degree connections render Message
       as the primary action; there is no Follow/Connect button.)
    7. ``follow_only`` — compose anchor present in action root and at
       least one labeled, non-expander action ``<button>`` (Follow / Save
       in Sales Navigator), but no Connect control. ``connect_with_person``
       opens the More menu, because Connect often sits there — as it does
       for every state without a top-card Connect, not only this one.
    8. ``unavailable`` — fallthrough (e.g. profile pages where the
       action area could not be located at all).
    """
    if signals.has_edit_intro_anchor:
        return "self_profile"
    if offers_connect(signals):
        return "connectable"
    if signals.has_incoming_action_row:
        return "incoming_request"
    if signals.has_pending_control:
        return "pending"
    if signals.has_labeled_action_anchor:
        return "unavailable"
    if signals.has_compose_anchor_in_action_root:
        if signals.has_labeled_action_button:
            return "follow_only"
        return "already_connected"
    return "unavailable"


def offers_connect(signals: ActionSignals) -> bool:
    """Whether the page exposes a Connect action for the target profile.

    Either the legacy vanityName invite anchor or the invitation-keyed
    ``_connect`` control (action root or open More menu). This is the
    write gate ``connect_with_person`` checks before sending, and what its
    post-send verification checks to decide the send did not land.
    """
    return signals.has_invite_anchor or signals.has_connect_control
