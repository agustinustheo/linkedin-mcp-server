"""Parsing and landing checks of the connection-count reader."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from linkedin_mcp_server.core.exceptions import AuthenticationError
from linkedin_mcp_server.core.pacing import PageNotServedError
from linkedin_mcp_server.linkedin.connection_count import (
    CONNECTIONS_URL,
    ConnectionCount,
    ConnectionCountReader,
    parse_count,
    pick_header,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("923 connections", 923),
        ("1,234 Connections", 1234),
        ("1.234 Kontakte", 1234),
        ("1 234 relations", 1234),
        ("1\u00a0234 relations", 1234),
        ("1\u202f234 relations", 1234),
        ("1\u2009234 relations", 1234),
        ("1'234 Kontakte", 1234),
        ("12,345,678 connections", 12345678),
        ("Connections: 4,321", 4321),
        ("1 connection", 1),
    ],
)
def test_one_count_is_read_through_any_grouping_separator(text, expected):
    assert parse_count(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "500+ connections",  # a lower bound, not the count
        "connections",  # no number
        "3 of 12 connections",  # two numbers
        "1,23 connections",  # not grouped in threes: two numbers
        "\u0661\u0662\u0663 connections",  # non-ASCII digits are not read as ASCII ones
    ],
)
def test_anything_but_one_exact_count_is_refused(text):
    assert parse_count(text) is None


def test_the_header_component_wins_over_other_headings():
    found = pick_header(
        {
            "header": ["1,234 connections"],
            "headings": ["2 new messages", "1,234 connections"],
            "lines": [],
        }
    )
    assert found == ConnectionCount(1234, "1,234 connections")


def test_the_text_fallback_matches_only_a_known_header_word():
    lines = ["Connected on January 1, 2026", "Showing 3 of 9", "1.234 Koneksi"]
    assert pick_header({"header": [], "headings": [], "lines": lines}) == (
        ConnectionCount(1234, "1.234 Koneksi")
    )
    assert pick_header({"header": [], "headings": [], "lines": lines[:2]}) is None


def _reader(url: str, candidates: Any) -> tuple[ConnectionCountReader, MagicMock]:
    page = MagicMock()
    page.url = url
    page.wait_for_function = AsyncMock()
    session = MagicMock()
    session.page = page
    session.check_rate_limit = AsyncMock()
    session.run_on_linkedin = AsyncMock(return_value=candidates)
    navigator = MagicMock()
    navigator._navigate_to_page = AsyncMock()
    return ConnectionCountReader(session, navigator), navigator


async def test_one_plain_load_of_the_connections_list():
    reader, navigator = _reader(
        CONNECTIONS_URL, {"main": True, "header": ["923 connections"]}
    )

    result = await reader.get_connection_count()

    assert result == {
        "connections": 923,
        "raw": "923 connections",
        "source_url": CONNECTIONS_URL,
    }
    navigator._navigate_to_page.assert_awaited_once_with(
        CONNECTIONS_URL, allow_remember_me=False
    )


async def test_a_landing_elsewhere_returns_no_number():
    reader, _ = _reader(
        "https://www.linkedin.com/feed/", {"main": True, "header": ["5 connections"]}
    )

    with pytest.raises(PageNotServedError, match="landed on /feed/"):
        await reader.get_connection_count()


async def test_a_sign_in_wall_is_an_authentication_error():
    reader, navigator = _reader(CONNECTIONS_URL, None)
    navigator._navigate_to_page.side_effect = AuthenticationError("sign in")

    with pytest.raises(AuthenticationError):
        await reader.get_connection_count()


async def test_a_page_without_main_returns_no_number():
    reader, _ = _reader(CONNECTIONS_URL, {"main": False})

    with pytest.raises(PageNotServedError, match="no main content"):
        await reader.get_connection_count()
