"""Read consecutive pages of a LinkedIn search results list.

People and company searches render ten results per page and page with the
``page`` query parameter (measured: ``&page=2`` serves results 11-20 behind a
``Previous 1 2 ... 10 Next`` control). A call reads ``max_pages`` pages from
``page`` onward and says where the next call should start, so a caller walks
the list to its end across calls without any one call costing more than the
pacing guard allows.

Every page goes through :class:`~linkedin_mcp_server.core.pacing.PagingGuard`:
a randomized gap before it, a rolling budget, a cooldown after a 429 or 999,
and a halt after a checkpoint, CAPTCHA or sign-in wall. A page is never
retried through any of those.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from linkedin_mcp_server.core import throttle
from linkedin_mcp_server.core.exceptions import (
    LinkedInOperationError,
    NetworkError,
    RateLimitError,
)
from linkedin_mcp_server.core.pacing import (
    PAGE_GAP_SECONDS,
    PagingGuard,
    PagingRefusedError,
    halt_on_barrier,
)
from linkedin_mcp_server.error_diagnostics import build_issue_diagnostics
from linkedin_mcp_server.linkedin.capture import (
    CaptureMode,
    CapturePlan,
    SectionCapture,
)
from linkedin_mcp_server.linkedin.contracts import (
    RATE_LIMITED_SECTION_TEXT,
    rate_limited_section_error,
)
from linkedin_mcp_server.linkedin.link_metadata import (
    PAGED_SEARCH_REFERENCE_CAP,
    Reference,
    dedupe_references,
)

logger = logging.getLogger(__name__)

#: LinkedIn serves no search page past the hundredth (1,000 results).
LINKEDIN_LAST_SEARCH_PAGE = 100
#: Share of the tool timeout the walk may spend, like search_jobs.
SEARCH_TIMEOUT_FRACTION = 0.8

StopReason = Literal[
    "complete",
    "max_pages",
    "no_new_results",
    "time_budget",
    "throttled",
    "budget",
    "empty_page",
    "page_not_served",
    "error",
]


def _budget_error(refusal: PagingRefusedError) -> dict[str, Any]:
    return {
        "error_type": "paging_budget",
        "error_message": str(refusal),
        "retry_after": refusal.retry_after,
    }


def search_page_url(base_url: str, page: int) -> str:
    """*base_url* with ``page`` set; page 1 keeps the URL a search always had."""
    if page <= 1:
        return base_url
    parts = urlsplit(base_url)
    query = [
        (k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k != "page"
    ]
    query.append(("page", str(page)))
    return urlunsplit(parts._replace(query=urlencode(query)))


def _landed_url(capture: SectionCapture) -> str | None:
    """Where the last capture landed, or None when it did not navigate."""
    url = getattr(capture, "last_landed_url", None)
    return url if isinstance(url, str) else None


def _served_as_requested(base_url: str, landed: str, page: int) -> bool:
    """Whether *landed* is the search *base_url* names, at results page *page*.

    LinkedIn keeps ``&page=N`` on the address it serves (measured, and past
    the last page too), so a landing without it, or on another route, was not
    the page asked for.
    """
    want, got = urlsplit(base_url), urlsplit(landed)
    if got.path.rstrip("/") != want.path.rstrip("/"):
        return False
    served = dict(parse_qsl(got.query)).get("page", "1")
    return served == str(page)


def _result_urls(references: list[Reference], kinds: frozenset[str]) -> list[str]:
    return [ref["url"] for ref in references if ref.get("kind") in kinds]


async def read_search_pages(
    capture: SectionCapture,
    guard: PagingGuard,
    base_url: str,
    *,
    result_kinds: frozenset[str],
    page: int = 1,
    max_pages: int = 1,
    tool_timeout: float | None = None,
    section_name: str = "search_results",
) -> dict[str, Any]:
    """Read up to *max_pages* search pages starting at *page*.

    Returns ``{url, sections, references?, section_errors?, pagination}`` where
    ``pagination`` is ``{page, pages_fetched, next_page, reason}``.
    ``next_page`` is the cursor for the next call and is ``None`` once the list
    is known to be exhausted: a page came back without results (LinkedIn's
    no-results notice past the last page) or repeated earlier ones. The end is
    found by reading one page past it rather than from the pager, whose
    numbers are a window around the current page and not the last page.

    Raises:
        PagingHaltedError: On a checkpoint, CAPTCHA or sign-in wall, after
            halting the guard. Never retried, and no login is started.
        AccountRestrictedError, RateLimitError: After halting or pausing the
            guard; never retried here.
        PagingRefusedError: When the guard refuses the walk.
    """
    started = time.monotonic()
    budget = None if tool_timeout is None else tool_timeout * SEARCH_TIMEOUT_FRACTION
    slowest = 0.0

    texts: list[str] = []
    references: list[Reference] = []
    section_errors: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    current = page
    pages_fetched = 0
    reason: StopReason | None = None

    for index in range(max_pages):
        if current > LINKEDIN_LAST_SEARCH_PAGE:
            reason = "complete"
            break
        if (
            index > 0
            and budget is not None
            and (time.monotonic() - started) + slowest + PAGE_GAP_SECONDS[1] > budget
        ):
            reason = "time_budget"
            break

        try:
            await guard.before_load("page")
        except PagingRefusedError as e:
            if not texts:
                raise
            # Pages already read cost LinkedIn requests; keep them.
            section_errors[section_name] = _budget_error(e)
            reason = "budget"
            break
        page_started = time.monotonic()
        url = search_page_url(base_url, current)
        throttled_before = throttle.throttled_count()
        try:
            extracted = await capture.capture(
                url,
                section_name=section_name,
                plan=CapturePlan(
                    CaptureMode.SEARCH_RESULTS,
                    reference_cap=PAGED_SEARCH_REFERENCE_CAP,
                    strict=True,
                ),
            )
        except RateLimitError as e:
            guard.note_throttled(getattr(e, "suggested_wait_time", None))
            if not texts:
                raise
            section_errors[section_name] = rate_limited_section_error()
            reason = "throttled"
            break
        except NetworkError as e:
            # A redirect off LinkedIn or a dropped connection, not a refusal:
            # keep the pages read, as any other mid-walk stop does.
            if not texts:
                raise
            section_errors[section_name] = {
                "error_type": type(e).__name__,
                "error_message": str(e),
            }
            reason = "error"
            break
        except LinkedInOperationError as e:
            halt_on_barrier(guard, e)
            raise
        except Exception as e:
            logger.warning("Error on search page %d: %s", current, e)
            section_errors[section_name] = build_issue_diagnostics(
                e, context="search_pages", target_url=url, section_name=section_name
            )
            reason = "error"
            break
        slowest = max(slowest, time.monotonic() - page_started)

        refused = throttle.throttled_count() > throttled_before
        if refused or extracted.text == RATE_LIMITED_SECTION_TEXT:
            # Without a recorded 429/999 a chrome-only page may be a slow
            # render, so the pause is shorter; it is never retried either way.
            guard.note_throttled(throttle.throttled_retry_after(), evidence=refused)
            section_errors[section_name] = rate_limited_section_error()
            reason = "throttled"
            break
        if not extracted.text and extracted.error:
            section_errors[section_name] = extracted.error
            reason = "error"
            break

        landed = _landed_url(capture)
        if landed is not None and not _served_as_requested(base_url, landed, current):
            # A resumed call handed page 1 again would otherwise report it as
            # the page it asked for and advance; a redirect elsewhere would be
            # read as results. Neither is retried, and the cursor ends.
            section_errors[section_name] = {
                "error_type": "page_not_served",
                "error_message": (
                    f"LinkedIn did not serve results page {current} "
                    f"(it landed on {urlsplit(landed).path}); nothing from that "
                    "page was kept."
                ),
            }
            reason = "page_not_served"
            break
        pages_fetched += 1
        if not extracted.text:
            if texts:
                # Mid-walk, a blank page is a failed read, not the end.
                section_errors[section_name] = {
                    "error_type": "empty_page",
                    "error_message": f"Page {current} rendered no text.",
                }
                reason = "error"
                break
            # Nothing rendered at all. A search with no matches renders
            # LinkedIn's notice, so this is an unread page rather than the end:
            # the cursor stays on it. Links without text are dropped, and no
            # section error is added, as a single-page search always did.
            reason = "empty_page"
            break
        urls = _result_urls(extracted.references, result_kinds)
        if not urls:
            # A page past the end renders LinkedIn's no-results notice, which
            # links no result. The first page keeps its text, which is what a
            # search with no matches always answered; a later one is only the
            # notice that the list already ended.
            if not texts:
                texts.append(extracted.text)
                references.extend(extracted.references)
            reason = "complete"
            break
        if not any(u not in seen for u in urls):
            reason = "no_new_results"
            break
        seen.update(urls)
        texts.append(extracted.text)
        references.extend(extracted.references)
        current += 1
    else:
        reason = "max_pages"

    if reason == "max_pages" and current > LINKEDIN_LAST_SEARCH_PAGE:
        # The hundredth page was read: there is no page to continue to.
        reason = "complete"
    exhausted = reason in {"complete", "no_new_results", "page_not_served"}
    pagination: dict[str, Any] = {
        "page": page,
        "pages_fetched": pages_fetched,
        "next_page": None if exhausted else current,
        "reason": reason,
    }

    result: dict[str, Any] = {
        "url": base_url,
        "sections": {section_name: "\n---\n".join(texts)} if texts else {},
        "pagination": pagination,
    }
    if references:
        result["references"] = {section_name: dedupe_references(references)}
    if section_errors:
        result["section_errors"] = section_errors
    return result
