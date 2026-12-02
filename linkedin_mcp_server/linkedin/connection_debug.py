"""TEMPORARY read-only diagnostics for connection-state detection.

Enabled only when ``LINKEDIN_MCP_DEBUG_CONNECTION_SIGNALS`` is set. After a
person profile's main page is read, this evaluates the same
``ACTION_SIGNALS_JS`` that ``connect_with_person`` uses plus a markup dump of
the top-card action controls, and writes both to a JSON file. It never
clicks, never opens a menu or dialog, and never navigates.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from linkedin_mcp_server.linkedin.connection import detect_connection_state

logger = logging.getLogger(__name__)

ENV_FLAG = "LINKEDIN_MCP_DEBUG_CONNECTION_SIGNALS"
ENV_DIR = "LINKEDIN_MCP_DEBUG_CONNECTION_DIR"
# Also open the profile's More menu (never a menu item), dump it, press Escape.
ENV_OPEN_MORE = "LINKEDIN_MCP_DEBUG_CONNECTION_OPEN_MORE"

_MENU_JS = r"""
(() => {
  const describe = (el) => ({
    tag: el.tagName.toLowerCase(),
    href: el.getAttribute('href'),
    ariaLabel: el.getAttribute('aria-label'),
    role: el.getAttribute('role'),
    componentkey: el.getAttribute('componentkey'),
    text: (el.innerText || '').trim().replace(/\s+/g, ' ').slice(0, 80),
  });
  const menus = [...document.querySelectorAll('[role="menu"]')];
  const strip = (node) => {
    const c = node.cloneNode(true);
    c.querySelectorAll('script, style, img, code').forEach((n) => n.remove());
    return c.outerHTML.slice(0, 60000);
  };
  return menus.map((m) => ({
    inMain: !!m.closest('main'),
    items: [...m.querySelectorAll('a, button, [role="menuitem"], [componentkey]')].map(describe),
    html: strip(m),
  }));
})
"""

_MARKUP_JS = r"""
((username) => {
  const main = document.querySelector('main');
  if (!main) return null;
  const describe = (el) => ({
    tag: el.tagName.toLowerCase(),
    href: el.getAttribute('href'),
    componentkey: el.getAttribute('componentkey'),
    ariaLabel: el.getAttribute('aria-label'),
    ariaExpanded: el.getAttribute('aria-expanded'),
    ariaDisabled: el.getAttribute('aria-disabled'),
    ariaHidden: el.getAttribute('aria-hidden'),
    role: el.getAttribute('role'),
    type: el.getAttribute('type'),
    text: (el.innerText || '').trim().replace(/\s+/g, ' ').slice(0, 80),
  });
  const compose = main.querySelector('a[href*="/messaging/compose/"]');
  let root = null;
  if (compose) {
    let el = compose.parentElement;
    while (el && el !== main) {
      if (el.querySelectorAll('button, a').length >= 2 &&
          el.querySelectorAll('button').length >= 1) { root = el; break; }
      el = el.parentElement;
    }
  }
  const topCard = main.querySelector('section') || main.firstElementChild || main;
  const strip = (node) => {
    if (!node) return null;
    const c = node.cloneNode(true);
    c.querySelectorAll('script, style, svg, img, code').forEach((n) => n.remove());
    return c.outerHTML.slice(0, 120000);
  };
  const inviteLike = [...document.querySelectorAll('a[href]')]
    .filter((a) => /invite|preload|connect/i.test(a.getAttribute('href')))
    .map(describe);
  const invitationKeyed = [...document.querySelectorAll('[componentkey*="state:invitation"]')]
    .map((el) => ({inMain: !!el.closest('main'), ...describe(el)}));
  return {
    url: location.href,
    invitationKeyed,
    actionRootFound: !!root,
    actionRootControls: root ? [...root.querySelectorAll('a, button')].map(describe) : [],
    topCardControls: [...topCard.querySelectorAll('a, button')].map(describe).slice(0, 80),
    inviteLikeAnchorsDocumentWide: inviteLike.slice(0, 40),
    actionRootHtml: strip(root),
    topCardHtml: root ? null : strip(topCard),
  };
})
"""


def enabled() -> bool:
    return bool(os.environ.get(ENV_FLAG))


async def dump_connection_signals(connection_actions: Any, username: str) -> None:
    """Read-only: evaluate signals + markup on the current page and save them."""
    try:
        signals = await connection_actions._read_action_signals(username)
        state = detect_connection_state(signals)
        markup = await connection_actions._session.run_on_linkedin(_MARKUP_JS, username)
        menu = None
        if os.environ.get(ENV_OPEN_MORE) and state == "follow_only":
            opened = await connection_actions._open_more_menu()
            try:
                menu = {
                    "opened": opened,
                    "menus": await connection_actions._session.run_on_linkedin(
                        _MENU_JS
                    ),
                    "signals_with_menu_open": (
                        await connection_actions._read_action_signals(username)
                    ).__dict__,
                }
            finally:
                await connection_actions._press_escape()
        out_dir = Path(
            os.environ.get(ENV_DIR)
            or Path.home() / "Library/Logs/linkedin-mcp/connection-signals"
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        path = (
            out_dir
            / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{username}.json"
        )
        path.write_text(
            json.dumps(
                {
                    "username": username,
                    "state": state,
                    "signals": signals.__dict__,
                    "markup": markup,
                    "more_menu": menu,
                },
                indent=1,
                ensure_ascii=False,
            )
        )
        logger.warning(
            "DEBUG connection signals for %s: state=%s signals=%s dump=%s",
            username,
            state,
            signals,
            path,
        )
    except Exception:
        logger.warning("DEBUG connection-signal dump failed", exc_info=True)
