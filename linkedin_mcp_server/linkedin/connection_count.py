"""Read the signed-in member's exact connection count from the connections list.

The profile page shows ``500+`` past five hundred; the connections list page
heads its list with the exact number (``1,234 Connections``). One page load
and one read: nothing here clicks, scrolls or types, so the page's Remove and
Message controls are never within reach of a code path.

Finding the header leans on structure first: a heading inside ``main`` whose
text holds exactly one number. The word next to the number is translated, so
it is not what identifies the header. Only when no heading carries a number
does the read fall back to ``main``'s text, and that fallback is the one place
a word is matched, behind the per-locale table below.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from patchright.async_api import TimeoutError as PlaywrightTimeoutError

from linkedin_mcp_server.core.pacing import PageNotServedError
from linkedin_mcp_server.linkedin.navigation import PageNavigator
from linkedin_mcp_server.linkedin.session import PageSession

logger = logging.getLogger(__name__)

CONNECTIONS_URL = "https://www.linkedin.com/mynetwork/invite-connect/connections/"

#: How long the list header gets to render after the load settles. The page
#: is a client-rendered list, so the heading can arrive after ``load``.
_HEADER_TIMEOUT_MS = 10_000

#: Characters LinkedIn's locales use to group thousands: comma (en), dot (de,
#: id, es), apostrophes (de-CH), and the spaces fr and others use, including
#: no-break U+00A0, narrow no-break U+202F and thin U+2009.
_GROUP_SEPARATORS = ",.'\u2019 \u00a0\u202f\u2009"

#: One count: a digit run, optionally grouped in threes. ``[0-9]`` and not
#: ``\d``, which also matches digits of other scripts that ``int`` would read.
_SEP = "[" + re.escape(_GROUP_SEPARATORS) + "]"
_COUNT_RE = re.compile(rf"(?<![0-9])[0-9]{{1,3}}(?:{_SEP}[0-9]{{3}})+(?![0-9])|[0-9]+")

#: A header longer than this is a sentence, not ``N Connections``.
_MAX_HEADER_CHARS = 80

#: Text fallback, used only when no heading in ``main`` names a number. The
#: word is translated, so each locale needs its own entry; a locale missing
#: here reads through the structural path or fails, never guesses.
_FALLBACK_HEADER_WORDS: dict[str, tuple[str, ...]] = {
    "en": ("connection", "connections"),
    "id": ("koneksi",),
    "de": ("kontakt", "kontakte"),
    "fr": ("relation", "relations"),
    "es": ("contacto", "contactos"),
}

#: The list header's SDUI component key, measured 2026-12-06 on an en
#: account: ``<div componentkey="ConnectionsPage_ConnectionsListHeader">``
#: wrapping ``<h2>923<!-- --> connections</h2>``. A component identifier, not
#: a layout class, and still only the first of three ways in.
_HEADER_COMPONENT = "ConnectionsListHeader"

_HEADINGS = 'h1, h2, h3, [role="heading"]'

# Three candidate lists, best first: headings inside the list-header
# component, any heading in main that holds a number, and main's short
# numbered lines for the text fallback. No class names, no words.
_HEADER_CANDIDATES_JS = f"""() => {{
    const main = document.querySelector('main');
    if (!main) return {{ main: false, header: [], headings: [], lines: [] }};
    const squash = (s) => (s || '').replace(/\\s+/g, ' ').trim();
    const numbered = (els) => {{
        const out = [];
        for (const el of els) {{
            const text = squash(el.innerText || el.textContent);
            if (text && text.length <= {_MAX_HEADER_CHARS} && /[0-9]/.test(text)) out.push(text);
        }}
        return out;
    }};
    const header = numbered(
        main.querySelectorAll('[componentkey*="{_HEADER_COMPONENT}"] :is({_HEADINGS})')
    );
    const headings = numbered(main.querySelectorAll('{_HEADINGS}'));
    const lines = (main.innerText || '')
        .split('\\n')
        .map(squash)
        .filter((line) => line && line.length <= {_MAX_HEADER_CHARS} && /[0-9]/.test(line))
        .slice(0, 40);
    return {{ main: true, header, headings, lines }};
}}"""

_HEADER_READY_JS = """() => {
    const main = document.querySelector('main');
    if (!main) return false;
    for (const el of main.querySelectorAll('h1, h2, h3, [role="heading"]')) {
        if (/[0-9]/.test(el.innerText || el.textContent || '')) return true;
    }
    return /[0-9]/.test(main.innerText || '');
}"""


@dataclass(frozen=True, slots=True)
class ConnectionCount:
    """The exact count and the header text it was read from."""

    connections: int
    raw: str


def parse_count(text: str) -> int | None:
    """Read the single count in *text*, whatever separator groups it.

    Answers ``None`` unless exactly one number is present, or when the number
    is a lower bound (``500+``): the caller wants the exact count or nothing.
    A connection count is a whole number, so any separator between groups of
    three is a grouping separator, never a decimal point.
    """
    matches = list(_COUNT_RE.finditer(text))
    if len(matches) != 1:
        return None
    match = matches[0]
    if text[match.end() : match.end() + 1] == "+":
        return None
    return int("".join(ch for ch in match.group(0) if ch.isdigit()))


def _fallback_line(lines: list[str]) -> str | None:
    words = {w for table in _FALLBACK_HEADER_WORDS.values() for w in table}
    for line in lines:
        rest = _COUNT_RE.sub(" ", line).strip().casefold()
        if rest in words and parse_count(line) is not None:
            return line
    return None


def pick_header(candidates: dict[str, Any]) -> ConnectionCount | None:
    """Choose the header among what :data:`_HEADER_CANDIDATES_JS` returned."""
    for heading in [
        *(candidates.get("header") or []),
        *(candidates.get("headings") or []),
    ]:
        count = parse_count(heading)
        if count is not None:
            return ConnectionCount(count, heading)
    line = _fallback_line(list(candidates.get("lines") or []))
    if line is not None:
        count = parse_count(line)
        if count is not None:
            return ConnectionCount(count, line)
    return None


class ConnectionCountReader:
    """Load the connections list once and read its header."""

    def __init__(self, session: PageSession, navigator: PageNavigator):
        self._session = session
        self._navigator = navigator

    async def get_connection_count(self) -> dict[str, Any]:
        await self._navigator._navigate_to_page(
            CONNECTIONS_URL, allow_remember_me=False
        )
        await self._session.check_rate_limit()
        self._raise_unless_on_the_list()
        try:
            await self._session.page.wait_for_function(
                _HEADER_READY_JS, timeout=_HEADER_TIMEOUT_MS
            )
        except PlaywrightTimeoutError:
            logger.debug("No numbered heading appeared on %s", CONNECTIONS_URL)
        # A redirect can land during the wait.
        await self._session.check_rate_limit()
        self._raise_unless_on_the_list()

        candidates = await self._session.run_on_linkedin(_HEADER_CANDIDATES_JS)
        if not isinstance(candidates, dict) or not candidates.get("main"):
            raise PageNotServedError(
                "The connections page has no main content to read. "
                "No count was returned."
            )
        found = pick_header(candidates)
        if found is None:
            raise PageNotServedError(
                "The connections page loaded, but its 'N Connections' header "
                "was not found. No count was returned."
            )
        return {
            "connections": found.connections,
            "raw": found.raw,
            "source_url": CONNECTIONS_URL,
        }

    def _raise_unless_on_the_list(self) -> None:
        path = urlparse(self._session.page.url).path
        expected = urlparse(CONNECTIONS_URL).path
        if not path.startswith(expected):
            raise PageNotServedError(
                "LinkedIn did not serve the connections list "
                f"(it landed on {path}). No count was returned."
            )
