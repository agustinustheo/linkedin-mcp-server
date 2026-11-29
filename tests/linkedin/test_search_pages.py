"""Paging a people or company search: cursor, stop reasons and safety stops."""

from __future__ import annotations

import random
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest

from linkedin_mcp_server.core import throttle
from linkedin_mcp_server.core.exceptions import (
    AuthenticationError,
    OffLinkedInLandingError,
    RateLimitError,
)
from linkedin_mcp_server.core.pacing import (
    SOFT_COOLDOWN_SECONDS,
    LoadKind,
    PagingGuard,
    PagingHaltedError,
    PagingRefusedError,
)
from linkedin_mcp_server.linkedin.capture import SectionCapture
from linkedin_mcp_server.linkedin.contracts import (
    RATE_LIMITED_SECTION_TEXT,
    ExtractedSection,
)
from linkedin_mcp_server.linkedin.content import PageContentReader
from linkedin_mcp_server.linkedin.navigation import PageNavigator
from linkedin_mcp_server.linkedin.session import PageSession
from linkedin_mcp_server.linkedin.search_pages import (
    LINKEDIN_LAST_SEARCH_PAGE,
    read_search_pages,
    search_page_url,
)

BASE = "https://www.linkedin.com/search/results/people/?keywords=&network=%5B%22F%22%5D"
PEOPLE = frozenset({"person"})


def _page(first: int, count: int = 10) -> ExtractedSection:
    refs: list[Any] = [
        {"kind": "person", "url": f"/in/member-{i}/", "text": f"Member {i}"}
        for i in range(first, first + count)
    ]
    return ExtractedSection(
        text="\n".join(f"Member {i}" for i in range(first, first + count)),
        references=refs,
    )


_NO_RESULTS = ExtractedSection(text="No results found", references=[])


class _Capture:
    def __init__(self, *pages: Any, landings: list[str] | None = None):
        self.pages = list(pages)
        self.urls: list[str] = []
        self.plans: list[Any] = []
        #: Where each capture lands; by default where it was sent.
        self.landings = list(landings or [])
        self.last_landed_url: str | None = None

    async def capture(self, url: str, *, section_name: str, plan: Any) -> Any:
        self.urls.append(url)
        self.plans.append(plan)
        self.last_landed_url = self.landings.pop(0) if self.landings else url
        page = self.pages.pop(0)
        if isinstance(page, BaseException):
            raise page
        if callable(page):
            return page()
        return page


def _guard() -> PagingGuard:
    async def no_pause(seconds: float) -> None:
        return None

    return PagingGuard(sleep=no_pause, rng=random.Random(1))


async def _walk(capture: _Capture, **kwargs: Any) -> dict[str, Any]:
    return await read_search_pages(
        cast(SectionCapture, capture),
        kwargs.pop("guard", None) or _guard(),
        BASE,
        result_kinds=PEOPLE,
        **kwargs,
    )


def test_page_one_keeps_the_url_a_search_always_had():
    assert search_page_url(BASE, 1) == BASE
    assert search_page_url(BASE, 3) == BASE + "&page=3"
    # An existing page parameter is replaced, never doubled.
    assert search_page_url(BASE + "&page=2", 4) == BASE + "&page=4"


async def test_one_page_by_default_with_a_cursor_to_the_next():
    capture = _Capture(_page(0))

    result = await _walk(capture)

    assert capture.urls == [BASE]
    assert result["pagination"] == {
        "page": 1,
        "pages_fetched": 1,
        "next_page": 2,
        "reason": "max_pages",
    }


async def test_the_cursor_walks_past_page_one_and_stops_at_the_end():
    capture = _Capture(_page(10), _page(20), _NO_RESULTS)

    result = await _walk(capture, page=2, max_pages=5)

    assert capture.urls == [BASE + "&page=2", BASE + "&page=3", BASE + "&page=4"]
    assert result["pagination"] == {
        "page": 2,
        "pages_fetched": 3,
        "next_page": None,
        "reason": "complete",
    }
    urls = [ref["url"] for ref in result["references"]["search_results"]]
    assert urls == [f"/in/member-{i}/" for i in range(10, 30)]
    # Two pages of results, and not the no-results notice from the third.
    assert result["sections"]["search_results"].count("\n---\n") == 1
    assert "No results found" not in result["sections"]["search_results"]


async def test_every_page_keeps_all_its_result_links(mock_page):
    """Ten results interleaved with two mutuals each survive the capture whole.

    Through the real SectionCapture and reference builder, because the cap is
    applied there: the search cap of 15 kept only five of these results.
    """
    raw: list[dict[str, Any]] = []
    for i in range(10):
        raw.append(
            {"href": f"https://www.linkedin.com/in/result-{i}/", "text": f"R {i}"}
        )
        for m in range(2):
            raw.append(
                {
                    "href": f"https://www.linkedin.com/in/mutual-{i}-{m}/",
                    "text": f"Mutual Person {i}{m}",
                }
            )
    mock_page.evaluate = AsyncMock(
        return_value={"source": "root", "text": "Ten results", "references": raw}
    )
    session = PageSession(mock_page)
    navigator = PageNavigator(session)
    capture = SectionCapture(session, navigator, PageContentReader(session))

    async def lands(url: str, **kwargs: Any) -> None:
        mock_page.url = url

    with (
        patch.object(navigator, "_navigate_to_page", AsyncMock(side_effect=lands)),
        patch("linkedin_mcp_server.linkedin.session.scroll_to_bottom", AsyncMock()),
        patch("linkedin_mcp_server.linkedin.session.detect_rate_limit", AsyncMock()),
        patch(
            "linkedin_mcp_server.linkedin.session.handle_modal_close",
            AsyncMock(return_value=False),
        ),
    ):
        result = await read_search_pages(
            capture, _guard(), BASE, result_kinds=PEOPLE, max_pages=1
        )

    urls = {ref["url"] for ref in result["references"]["search_results"]}
    assert len(urls) == 30
    assert {f"/in/result-{i}/" for i in range(10)} <= urls


async def test_a_page_repeating_earlier_results_ends_the_walk():
    capture = _Capture(_page(0), _page(0))

    result = await _walk(capture, max_pages=5)

    assert result["pagination"]["reason"] == "no_new_results"
    assert result["pagination"]["next_page"] is None
    assert len(result["references"]["search_results"]) == 10


async def test_no_page_past_linkedins_hundredth_is_requested():
    capture = _Capture()

    result = await _walk(capture, page=LINKEDIN_LAST_SEARCH_PAGE + 1)

    assert capture.urls == []
    assert result["pagination"]["reason"] == "complete"
    assert result["pagination"]["next_page"] is None


class _RefusesThirdLoad(PagingGuard):
    """A guard whose budget runs out on the third page load."""

    loads: int = 0

    async def before_load(self, kind: LoadKind) -> None:
        self.loads += 1
        if self.loads == 3:
            raise PagingRefusedError("budget spent", retry_after=600)
        await super().before_load(kind)


async def test_a_budget_spent_mid_walk_returns_the_pages_already_read():
    async def no_pause(seconds: float) -> None:
        return None

    guard = _RefusesThirdLoad(sleep=no_pause, rng=random.Random(1))
    capture = _Capture(_page(0), _page(10), _page(20))

    result = await _walk(capture, max_pages=3, guard=guard)

    assert len(capture.urls) == 2
    assert result["pagination"]["reason"] == "budget"
    assert result["pagination"]["next_page"] == 3
    assert result["section_errors"]["search_results"]["retry_after"] == 600
    assert len(result["references"]["search_results"]) == 20


async def test_a_budget_spent_before_any_page_raises():
    guard = _guard()
    guard.note_throttled()

    with pytest.raises(PagingRefusedError):
        await _walk(_Capture(_page(0)), guard=guard)


async def test_a_rate_limit_page_mid_walk_keeps_what_was_read_and_pauses():
    guard = _guard()
    capture = _Capture(_page(0), RateLimitError("slow down", suggested_wait_time=60))

    result = await _walk(capture, max_pages=3, guard=guard)

    assert result["pagination"]["reason"] == "throttled"
    assert result["pagination"]["next_page"] == 2
    with pytest.raises(PagingRefusedError):
        guard.preflight("page")


async def test_a_blank_page_mid_walk_is_an_error_not_the_end():
    capture = _Capture(_page(0), ExtractedSection(text="", references=[]))

    result = await _walk(capture, max_pages=3)

    assert result["pagination"]["reason"] == "error"
    assert result["pagination"]["next_page"] == 2
    assert result["section_errors"]["search_results"]["error_type"] == "empty_page"


async def test_a_redirect_off_linkedin_mid_walk_keeps_the_pages_read():
    capture = _Capture(_page(0), OffLinkedInLandingError("https://portal.example/"))

    result = await _walk(capture, max_pages=3)

    assert result["pagination"]["reason"] == "error"
    assert result["pagination"]["next_page"] == 2
    assert len(result["references"]["search_results"]) == 10


async def test_a_chrome_only_page_without_a_429_pauses_briefly():
    guard = _guard()
    capture = _Capture(ExtractedSection(text=RATE_LIMITED_SECTION_TEXT, references=[]))

    await _walk(capture, guard=guard)

    with pytest.raises(PagingRefusedError) as refused:
        guard.preflight("page")
    assert refused.value.retry_after <= SOFT_COOLDOWN_SECONDS


async def test_a_first_page_that_rendered_nothing_keeps_the_cursor_on_it():
    capture = _Capture(ExtractedSection(text="", references=[]))

    result = await _walk(capture, page=4)

    assert result["pagination"]["reason"] == "empty_page"
    assert result["pagination"]["next_page"] == 4
    assert result["sections"] == {}


async def test_the_hundredth_page_ends_the_cursor():
    capture = _Capture(_page(990))

    result = await _walk(capture, page=LINKEDIN_LAST_SEARCH_PAGE)

    assert result["pagination"]["next_page"] is None
    assert result["pagination"]["reason"] == "complete"


async def test_every_capture_is_strict():
    capture = _Capture(_page(0), _page(10))

    await _walk(capture, max_pages=2)

    assert all(plan.strict for plan in capture.plans)


async def test_linkedins_retry_after_sets_the_cooldown():
    guard = _guard()

    def throttled_page() -> ExtractedSection:
        throttle._record(
            type(
                "R",
                (),
                {
                    "status": 429,
                    "url": "https://www.linkedin.com/voyager/x",
                    "headers": {"retry-after": "7200"},
                    "request": None,
                },
            )()
        )
        return _page(0)

    await _walk(_Capture(throttled_page), guard=guard)

    with pytest.raises(PagingRefusedError) as refused:
        guard.preflight("page")
    assert refused.value.retry_after == 7200


async def test_a_429_stops_the_walk_keeps_what_was_read_and_pauses_paging():
    guard = _guard()

    def throttled_page() -> ExtractedSection:
        # LinkedIn answered 429 to a request this page made.
        throttle._record(
            type(
                "R",
                (),
                {
                    "status": 429,
                    "url": "https://www.linkedin.com/voyager/x",
                    "headers": {},
                    "request": None,
                },
            )()
        )
        return _page(10)

    capture = _Capture(_page(0), throttled_page, _page(20))

    result = await _walk(capture, max_pages=3, guard=guard)

    assert len(capture.urls) == 2
    assert result["pagination"]["reason"] == "throttled"
    assert result["pagination"]["next_page"] == 2
    assert result["section_errors"]["search_results"]["error_type"] == "rate_limit"
    assert len(result["references"]["search_results"]) == 10
    with pytest.raises(PagingRefusedError):
        guard.preflight("page")


async def test_a_chrome_only_page_counts_as_throttled():
    guard = _guard()
    capture = _Capture(ExtractedSection(text=RATE_LIMITED_SECTION_TEXT, references=[]))

    result = await _walk(capture, guard=guard)

    assert result["pagination"]["reason"] == "throttled"
    with pytest.raises(PagingRefusedError):
        guard.preflight("page")


async def test_a_checkpoint_stops_at_once_halts_paging_and_reads_nothing_more():
    guard = _guard()
    capture = _Capture(_page(0), AuthenticationError("checkpoint"), _page(20))

    with pytest.raises(PagingHaltedError):
        await _walk(capture, max_pages=3, guard=guard)

    assert len(capture.urls) == 2
    with pytest.raises(PagingRefusedError) as refused:
        await _walk(_Capture(_page(0)), guard=guard)
    assert refused.value.retry_after > 23 * 3600


async def test_the_walk_stops_before_a_page_the_tool_timeout_cannot_fit(monkeypatch):
    # Start, first page's start, first page's end: a 30s page leaves no room
    # in a 48s budget (80% of 60s) for a second one and its gap.
    readings = [0.0, 0.0, 30.0]

    def monotonic() -> float:
        return readings.pop(0) if len(readings) > 1 else readings[0]

    monkeypatch.setattr(
        "linkedin_mcp_server.linkedin.search_pages.time.monotonic", monotonic
    )
    capture = _Capture(_page(0), _page(10), _page(20))

    result = await _walk(capture, max_pages=3, tool_timeout=60.0)

    assert result["pagination"]["reason"] == "time_budget"
    assert result["pagination"]["next_page"] == 2
    assert len(capture.urls) == 1


async def test_an_unexpected_failure_reports_the_page_to_retry():
    capture = _Capture(_page(0), RuntimeError("layout changed"))

    result = await _walk(capture, max_pages=2)

    assert result["pagination"]["reason"] == "error"
    assert result["pagination"]["next_page"] == 2
    assert "search_results" in result["section_errors"]
    assert len(result["references"]["search_results"]) == 10


async def test_every_page_load_goes_through_the_guard():
    guard = _guard()
    spy = AsyncMock(wraps=guard.before_load)
    guard.before_load = spy
    capture = _Capture(_page(0), _page(10), _page(20))

    await _walk(capture, max_pages=3, guard=guard)

    assert spy.await_count == 3
    assert all(call.args == ("page",) for call in spy.await_args_list)


async def test_a_resumed_call_handed_page_one_again_stops_instead_of_advancing():
    # LinkedIn dropped &page=4 and served page 1.
    capture = _Capture(_page(0), landings=[BASE])

    result = await _walk(capture, page=4)

    assert result["pagination"]["reason"] == "page_not_served"
    assert result["pagination"]["next_page"] is None
    assert result["sections"] == {}
    assert result["section_errors"]["search_results"]["error_type"] == "page_not_served"


async def test_a_redirect_to_another_route_keeps_earlier_pages_and_stops():
    capture = _Capture(
        _page(0),
        _page(10),
        landings=[BASE, "https://www.linkedin.com/feed/"],
    )

    result = await _walk(capture, max_pages=3)

    assert result["pagination"]["reason"] == "page_not_served"
    assert len(result["references"]["search_results"]) == 10


async def test_the_documented_loop_reads_every_page_exactly_once():
    """Follow next_page until it is null, as the tool tells callers to."""
    pages = {n: _page((n - 1) * 10) for n in range(1, 8)}
    seen: list[str] = []
    calls = 0
    page: int | None = 1
    while page is not None:
        calls += 1
        assert calls < 20
        capture = _Capture(*[pages.get(n, _NO_RESULTS) for n in range(page, page + 3)])
        result = await _walk(capture, page=page, max_pages=3)
        seen += [
            r["url"] for r in result.get("references", {}).get("search_results", [])
        ]
        page = result["pagination"]["next_page"]

    assert seen == [f"/in/member-{i}/" for i in range(70)]
