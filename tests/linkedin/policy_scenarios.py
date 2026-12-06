"""Canonical semantic policy-trace scenarios."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager
from difflib import unified_diff
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import asyncio
import inspect
import json
import random

from patchright.async_api import Page
from patchright.async_api import TimeoutError as PlaywrightTimeoutError

from linkedin_mcp_server.callbacks import ProgressCallback
from linkedin_mcp_server.core.pacing import PagingGuard, reset_paging_guard_for_testing
from linkedin_mcp_server.linkedin import capture as capture_module
from linkedin_mcp_server.linkedin import company as company_module
from linkedin_mcp_server.linkedin import feed as feed_module
from linkedin_mcp_server.linkedin import job_pages as job_pages_module
from linkedin_mcp_server.linkedin import jobs as jobs_module
from linkedin_mcp_server.linkedin import navigation as navigation_module
from linkedin_mcp_server.linkedin import person as person_module
from linkedin_mcp_server.linkedin import session as session_module
from linkedin_mcp_server.linkedin import LinkedInExtractor
from linkedin_mcp_server.linkedin.fields import COMPANY_SECTIONS, PERSON_SECTIONS
from linkedin_mcp_server.server import create_mcp_server

from .support import message_payloads
from .support.policy_trace import (
    FakeClock,
    ScriptedPage,
    ScriptedResponse,
    TraceRecorder,
    bind_effective,
)


ROOT = Path(__file__).parents[2]
TRACE_ROOT = ROOT / "tests" / "fixtures" / "policy-traces" / "v1"
_TOOL_SCHEMAS: dict[str, dict[str, Any]] | None = None

_COMMON_ALLOWED = {
    "boundary.auth",
    "boundary.auth_quick",
    "boundary.drain",
    "boundary.modal",
    "boundary.rate_limit",
    "boundary.scroll_body",
    "boundary.scroll_sidebar",
    "boundary.stabilize",
    "boundary.trace",
    "callback.complete",
    "callback.progress",
    "callback.start",
    "evaluate",
    "evaluate_handle",
    "handle.as_element",
    "handle.dispose",
    "handle.evaluate",
    "handle.json_value",
    "keyboard.press",
    "keyboard.type",
    "listener.add",
    "listener.emit",
    "listener.remove",
    "locator.click",
    "locator.count",
    "locator.create",
    "locator.derive",
    "locator.is_visible",
    "locator.scroll_into_view",
    "locator.wait_for",
    "mouse.move",
    "mouse.wheel",
    "navigate",
    "sleep",
    "wait_for_function",
    "wait_for_load_state",
    "wait_for_selector",
}


class TraceCallbacks(ProgressCallback):
    """Record progress callbacks without a mock object."""

    def __init__(self, recorder: TraceRecorder):
        self.recorder = recorder

    async def on_start(self, subject: str, url: str) -> None:
        self.recorder.record("callback.start", operation=subject, url=url)

    async def on_progress(self, message: str, percent: int) -> None:
        self.recorder.record("callback.progress", message=message, percent=percent)

    async def on_complete(self, subject: str, result: Any) -> None:
        self.recorder.record(
            "callback.complete", operation=subject, result_url=result["url"]
        )


@contextmanager
def _diagnostics_bindings(diagnostics: Any) -> Generator[None]:
    """Bind the issue-report boundary in each exercised linkedin module.

    A separate context manager rather than more items in `boundaries`, which
    sat on exactly 20 and is the whole of CPython's static block budget inside
    an async generator: the twenty-first raised `SyntaxError: too many
    statically nested blocks` at import, before any test ran. Each module
    holds its own name for the function, so patching fewer than all of them
    lets the real one write an issue report for a scripted page.
    """

    with (
        patch.object(capture_module, "build_issue_diagnostics", diagnostics),
        patch.object(feed_module, "build_issue_diagnostics", diagnostics),
        patch.object(person_module, "build_issue_diagnostics", diagnostics),
        patch.object(company_module, "build_issue_diagnostics", diagnostics),
        patch.object(job_pages_module, "build_issue_diagnostics", diagnostics),
        patch.object(jobs_module, "build_issue_diagnostics", diagnostics),
    ):
        yield


@asynccontextmanager
async def boundaries(
    recorder: TraceRecorder,
    clock: FakeClock,
    *,
    auth_result: str | None = None,
) -> AsyncGenerator[None]:
    real_scroll_body = session_module.scroll_to_bottom
    real_scroll_sidebar = session_module.scroll_job_sidebar
    real_drain = feed_module.FeedReader._drain_listener_tasks

    async def trace(_page: Any, label: str, *, extra: Any = None) -> None:
        recorder.record("boundary.trace", label=label, extra=extra)

    async def auth_quick(_page: Any) -> None:
        recorder.record("boundary.auth_quick", result=None)
        return None

    async def auth(_page: Any) -> str | None:
        recorder.record("boundary.auth", result=auth_result)
        return auth_result

    async def remember(_page: Any) -> bool:
        return False

    async def stabilize(description: str, _logger: Any) -> None:
        recorder.record(
            "boundary.stabilize",
            description=description,
            result=None,
        )

    async def rate_limit(_page: Any) -> None:
        recorder.record("boundary.rate_limit")

    async def modal(_page: Any) -> bool:
        recorder.record("boundary.modal", dismissed=False)
        return False

    async def scroll_body(*args: Any, **kwargs: Any) -> None:
        values = bind_effective(real_scroll_body, *args, **kwargs)
        values.pop("page")
        recorder.record("boundary.scroll_body", **values, actual_scrolls=2)
        clock.advance(values["pause_time"] * 2)

    async def scroll_sidebar(*args: Any, **kwargs: Any) -> bool:
        values = bind_effective(real_scroll_sidebar, *args, **kwargs)
        values.pop("page")
        recorder.record(
            "boundary.scroll_sidebar", **values, actual_scrolls=2, moved=False
        )
        clock.advance(0.4)
        return False

    async def drain(tasks: list[Any]) -> None:
        # The real drain is what runs; the event only marks where it happens,
        # so swapping it with listener removal shows up as a reordered trace.
        recorder.record("boundary.drain", pending=len(tasks))
        await real_drain(tasks)

    def diagnostics(error: Exception, **values: Any) -> dict[str, Any]:
        return {
            "error_type": type(error).__name__,
            "error_message": str(error),
            "context": values.get("context"),
        }

    with (
        patch.object(navigation_module, "record_page_trace", trace),
        patch.object(navigation_module, "detect_auth_barrier_quick", auth_quick),
        patch.object(navigation_module, "detect_auth_barrier", auth),
        patch.object(navigation_module, "resolve_remember_me_prompt", remember),
        patch.object(navigation_module, "stabilize_navigation", stabilize),
        # Every binding of each shared boundary, because the workflows that
        # reach it are split across the modules mid-relocation: generic
        # capture, the feed, conversation reader and message sender go through
        # `PageSession`, while the job pages import the helper into
        # `job_pages`. Patching one side only lets the real helper loose on a
        # scripted page. The scrolls have no facade binding left at all — the job
        # reader held the last one — and neither has the modal close, whose
        # last facade caller left with the conversation reader.
        patch.object(session_module, "detect_rate_limit", rate_limit),
        patch.object(job_pages_module, "detect_rate_limit", rate_limit),
        patch.object(session_module, "handle_modal_close", modal),
        patch.object(job_pages_module, "handle_modal_close", modal),
        patch.object(session_module, "scroll_to_bottom", scroll_body),
        patch.object(job_pages_module, "scroll_to_bottom", scroll_body),
        patch.object(session_module, "scroll_job_sidebar", scroll_sidebar),
        patch.object(job_pages_module, "scroll_job_sidebar", scroll_sidebar),
        _diagnostics_bindings(diagnostics),
        # `staticmethod`, or the class attribute would bind `self` in front of
        # the pending list and the replacement would never match the call.
        patch.object(
            feed_module.FeedReader,
            "_drain_listener_tasks",
            staticmethod(drain),
        ),
        patch.object(session_module.asyncio, "sleep", clock.sleep),
        patch.object(session_module.time, "monotonic", clock.monotonic),
    ):
        # A fresh guard per scenario, on the scenario's clock and a seeded
        # generator, so its gaps are recorded as sleeps and reproduce exactly.
        reset_paging_guard_for_testing(
            PagingGuard(
                clock=clock.monotonic,
                sleep=clock.sleep,
                rng=random.Random(0),
                # Never the real auth root: the trace checker runs outside
                # pytest, where nothing isolates USER_DATA_DIR.
                state_path=lambda: None,
            )
        )
        yield


def _page(recorder: TraceRecorder, *, url: str = "about:blank") -> ScriptedPage:
    return ScriptedPage(recorder, url=url).script("evaluate:root_content")


def _extractor(page: ScriptedPage) -> LinkedInExtractor:
    return LinkedInExtractor(cast(Page, page))


def _complete_mapping_result(result: dict[str, Any], **derived: Any) -> dict[str, Any]:
    overlap = result.keys() & derived.keys()
    if overlap:
        raise AssertionError(
            f"derived result fields overlap raw result: {sorted(overlap)}"
        )
    return {**result, **derived}


def _root(text: str, references: list[dict[str, str]] | None = None) -> dict[str, Any]:
    return {
        "source": "root",
        "text": text,
        "references": references or [],
    }


async def _generic_capture_scenario(
    name: str, url: str, *, max_scrolls: int | None = None
) -> dict[str, Any]:
    recorder = TraceRecorder(name, _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder).script("evaluate:root_content", _root("Policy content"))
    extractor = _extractor(page)
    async with boundaries(recorder, clock):
        with recorder.context("extract_page", "section"):
            result = await extractor.extract_page(
                url, "section", max_scrolls=max_scrolls
            )
    page.assert_clean()
    return recorder.trace(
        {
            "method": "extract_page",
            "arguments": {
                "url": url,
                "section_name": "section",
                "max_scrolls": max_scrolls,
            },
        },
        {"text": result.text, "references": result.references},
    )


async def _person_sections_scenario() -> dict[str, Any]:
    name = "read_person__all_sections"
    recorder = TraceRecorder(name, _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder)
    # 13 valid company anchors against the documented cap of 12 for a section,
    # so dropping the cap shows up as a fourteenth reference in the trace.
    overflowing = [
        {
            "href": f"https://www.linkedin.com/company/policy-employer-{index}/",
            "text": f"Employer {index}",
        }
        for index in range(13)
    ]
    roots = [
        _root(
            f"{section} content",
            overflowing if section == "experience" else None,
        )
        for section in PERSON_SECTIONS
    ]
    page.script("evaluate:root_content", *roots)
    # skills wheel-loads (issue #590): a list that never grows stops after 3 tries
    page.script("evaluate:wheel_load_text_length", 100, 100, 100, 100)
    _script_profile_target(page)
    page.declare_locator("main button", "show_more")
    page.declare_derived(
        "show_more",
        "filter:^Show (more|all)\\b/re.IGNORECASE|re.UNICODE",
        "show_more.filtered",
    )
    page.script("show_more.filtered.count", *([0] * 9))
    extractor = _extractor(page)
    callbacks = TraceCallbacks(recorder)
    async with boundaries(recorder, clock):
        with recorder.context("read_person"):
            result = await extractor.read_person(
                "ada-lovelace", set(PERSON_SECTIONS), callbacks=callbacks
            )
    page.assert_clean()
    return recorder.trace(
        {
            "method": "read_person",
            "arguments": {
                "username": "ada-lovelace",
                "requested": list(PERSON_SECTIONS),
            },
        },
        _complete_mapping_result(result, section_names=list(result["sections"])),
    )


async def _company_sections_scenario() -> dict[str, Any]:
    name = "read_company__all_sections"
    recorder = TraceRecorder(name, _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder).script(
        "evaluate:root_content",
        *[_root(f"{section} content") for section in COMPANY_SECTIONS],
    )
    extractor = _extractor(page)
    callbacks = TraceCallbacks(recorder)
    async with boundaries(recorder, clock):
        with recorder.context("read_company"):
            result = await extractor.read_company(
                "analytical-engine", set(COMPANY_SECTIONS), callbacks=callbacks
            )
    page.assert_clean()
    return recorder.trace(
        {
            "method": "read_company",
            "arguments": {
                "company_name": "analytical-engine",
                "requested": list(COMPANY_SECTIONS),
            },
        },
        _complete_mapping_result(result, section_names=list(result["sections"])),
    )


async def _job_search_scenario(route: str = "/jobs/search/") -> dict[str, Any]:
    is_alias = "search-results" in route
    name = "search_jobs__route_alias" if is_alias else "search_jobs__baseline"
    recorder = TraceRecorder(name, _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder)
    page.goto_landings.append(f"https://www.linkedin.com{route}?keywords=python")
    ids = ["101", "102"] if is_alias else [str(101 + index) for index in range(16)]
    references = [
        {
            "href": "https://www.linkedin.com/jobs/view/101/",
            "text": "Senior policy engineer",
            "heading": "",
        },
        *[
            {
                "href": f"https://www.linkedin.com/company/company-{index}/",
                "text": f"Company {index}",
                "heading": "",
            }
            for index in range(20)
        ],
    ]
    page.script("evaluate:root_content", _root("Python jobs\n500+ results", references))
    page.script("evaluate:job_total_pages", None)
    page.script("evaluate:job_ids", {"ids": ids, "scoped": True})
    page.script("evaluate:job_promoted_ids", ["102"])
    extractor = _extractor(page)
    async with boundaries(recorder, clock):
        with recorder.context("search_jobs", "search_results"):
            result = await extractor.search_jobs("python", max_pages=1)
    page.assert_clean()
    return recorder.trace(
        {"method": "search_jobs", "arguments": {"keywords": "python", "max_pages": 1}},
        result,
    )


async def _dismiss_job_scenario() -> dict[str, Any]:
    recorder = TraceRecorder("dismiss_job__dismissed", _COMMON_ALLOWED | {"title"})
    clock = FakeClock(recorder)
    page = _page(recorder)
    posting = "https://www.linkedin.com/jobs/view/123/"
    search = (
        "https://www.linkedin.com/jobs/search/"
        "?keywords=Applied+AI+Engineer+Acme&geoId=92000000"
    )
    page.goto_landings.extend([posting, search, search])
    page.script("title", "LinkedIn", "(3) Applied AI Engineer | Acme | LinkedIn")
    page.declare_locator("button[data-mcp-dismiss]", "search_card_dismiss")
    page.script(
        "evaluate:job_search_card",
        {"cards": 25, "matches": 1, "dismiss": 1, "undo": 0},
        {"cards": 25, "matches": 1, "dismiss": 0, "undo": 1},
        # The reload lists the other jobs, and only that makes the job's
        # absence a confirmation.
        {"cards": 24, "matches": 0, "dismiss": 0, "undo": 0},
        {"cards": 24, "matches": 0, "dismiss": 0, "undo": 0},
    )
    page.script("search_card_dismiss.click", None)
    extractor = _extractor(page)
    arguments = {"job_id": "123"}
    async with boundaries(recorder, clock):
        with recorder.context("dismiss_job"):
            result = await extractor.dismiss_job(**arguments)
    page.assert_clean()
    return recorder.trace({"method": "dismiss_job", "arguments": arguments}, result)


async def _job_search_upgrade_scenario() -> dict[str, Any]:
    recorder = TraceRecorder(
        "search_jobs__stopping_page_metadata_upgrade", _COMMON_ALLOWED
    )
    clock = FakeClock(recorder)
    page = _page(recorder)
    first = [
        {
            "href": "https://www.linkedin.com/jobs/view/101/",
            "text": "Job",
            "heading": "",
        }
    ]
    second = [
        {
            "href": "https://www.linkedin.com/jobs/view/101/",
            "text": "Senior policy engineer with richer stopping-page metadata",
            "heading": "",
        }
    ]
    page.script(
        "evaluate:root_content",
        _root("First page", first),
        _root("Stopping page", second),
    )
    page.script("evaluate:job_total_pages", None)
    page.script(
        "evaluate:job_ids",
        {"ids": ["101"], "scoped": True},
        {"ids": ["101"], "scoped": True},
    )
    # Read for the first page only: the stopping page has no new ids to flag.
    page.script("evaluate:job_promoted_ids", [])
    extractor = _extractor(page)
    async with boundaries(recorder, clock):
        with recorder.context("search_jobs", "search_results"):
            result = await extractor.search_jobs("python", max_pages=2)
    page.assert_clean()
    return recorder.trace(
        {"method": "search_jobs", "arguments": {"keywords": "python", "max_pages": 2}},
        result,
    )


async def _saved_jobs_scenario() -> dict[str, Any]:
    name = "get_saved_jobs__redirect_caps_and_upgrade"
    recorder = TraceRecorder(name, _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder)
    page.goto_landings.append("https://www.linkedin.com/jobs-tracker/")
    first_references = [
        *[
            {
                "href": f"https://www.linkedin.com/jobs/view/{100 + index}/",
                "text": f"Job {100 + index}",
                "heading": "",
            }
            for index in range(12)
        ],
        {
            "href": "https://www.linkedin.com/company/cap-boundary/",
            "text": "Cap boundary company",
            "heading": "",
        },
        *[
            {
                "href": f"https://www.linkedin.com/jobs/view/{113 + index}/",
                "text": f"Job {113 + index}",
                "heading": "",
            }
            for index in range(7)
        ],
    ]
    second_references = [
        {
            "href": "https://www.linkedin.com/jobs/view/100/",
            "text": "Senior policy engineer with richer duplicate metadata",
            "heading": "",
        },
        *[
            {
                "href": f"https://www.linkedin.com/jobs/view/{112 + index}/",
                "text": f"Job {112 + index}",
                "heading": "",
            }
            for index in range(19)
        ],
    ]
    page.script(
        "evaluate:root_content",
        _root("Saved jobs page one", first_references),
        _root("Saved jobs page two", second_references),
    )
    page.script("evaluate:saved_job_total_pages", 2)
    page.script(
        "evaluate:job_ids",
        {"ids": [str(100 + index) for index in range(10)], "scoped": False},
        {"ids": [str(110 + index) for index in range(10)], "scoped": False},
    )
    extractor = _extractor(page)
    async with boundaries(recorder, clock):
        with recorder.context("get_saved_jobs", "saved_jobs"):
            result = await extractor.get_saved_jobs(max_pages=2)
    page.assert_clean()
    references = result.get("references", {}).get("saved_jobs", [])
    return recorder.trace(
        {"method": "get_saved_jobs", "arguments": {"max_pages": 2}},
        _complete_mapping_result(result, reference_count=len(references)),
    )


async def _feed_stale_scenario() -> dict[str, Any]:
    name = "extract_feed__stale_stop"
    recorder = TraceRecorder(name, _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder).script("evaluate:root_content", _root("Feed content"))
    page.script("evaluate:feed_post_boundaries", {"posts": []})
    extractor = _extractor(page)
    async with boundaries(recorder, clock):
        with recorder.context("extract_feed", "feed"):
            result = await extractor.extract_feed(num_posts=10)
    page.assert_clean()
    return recorder.trace(
        {"method": "extract_feed", "arguments": {"num_posts": 10}},
        {"references": result.references, "text": result.text},
    )


async def _feed_response_scenario(*, body_failure: bool) -> dict[str, Any]:
    suffix = "body_failure" if body_failure else "body_success"
    recorder = TraceRecorder(
        f"extract_feed__{suffix}",
        _COMMON_ALLOWED | {"response.body.start", "response.body.finish"},
    )
    clock = FakeClock(recorder)
    page = _page(recorder).script("evaluate:root_content", _root("Feed content"))
    body: bytes | BaseException
    if body_failure:
        body = RuntimeError("response body unavailable")
    else:
        body = (
            b'{"postSlugUrl":"https://www.linkedin.com/posts/'
            b'policy-ugcPost-123-example"}'
        )
    response = ScriptedResponse(
        recorder,
        "https://www.linkedin.com/feed/",
        body,
    )
    page.script("mouse.wheel", lambda: page.emit("response", response))
    page.script("evaluate:feed_post_boundaries", {"posts": []})
    extractor = _extractor(page)
    async with boundaries(recorder, clock):
        with recorder.context("extract_feed", "feed"):
            result = await extractor.extract_feed(num_posts=1)
    page.assert_clean()
    return recorder.trace(
        {"method": "extract_feed", "arguments": {"num_posts": 1}},
        {"references": result.references, "text": result.text},
    )


_MESSAGE_PROFILE_URL = "https://www.linkedin.com/in/ada-lovelace/"
_MESSAGE_COMPOSE_URL = (
    "https://www.linkedin.com/messaging/compose/"
    "?recipient=ACoAA-policy&profileUrn=urn%3Ali%3Afsd_profile%3AACoAA-policy"
)
_MESSAGE_ROUTE = "https://www.linkedin.com/messaging/thread/2-policy-thread==/"
_MESSAGE_TARGET = {
    "profilePath": "/in/ada-lovelace/",
    "profileUrn": "ACoAA-policy",
}
_VALID_COMPOSER = {
    "status": "valid",
    "active": False,
    "empty": True,
    "submitCount": 1,
    "submitUsable": True,
}


def _profile_target(
    status: str = "resolved", *, profile_urn: str = "ACoAA-policy"
) -> dict[str, Any]:
    if status == "resolved":
        compose_url = (
            _MESSAGE_COMPOSE_URL
            if profile_urn == "ACoAA-policy"
            else "https://www.linkedin.com/messaging/compose/?recipient=" + profile_urn
        )
        return {
            "status": "resolved",
            "pageUrl": _MESSAGE_PROFILE_URL,
            "displayName": "Ada Lovelace",
            "composeHrefs": [compose_url],
        }
    if status == "unavailable":
        return {"status": "unavailable", "pageUrl": _MESSAGE_PROFILE_URL}
    return {"status": "unresolved"}


def _script_profile_target(
    page: ScriptedPage,
    status: str = "resolved",
    *,
    profile_urn: str = "ACoAA-policy",
) -> None:
    page.script(
        "wait_for_function:profile_message_target_ready",
        None
        if status == "resolved"
        else PlaywrightTimeoutError("profile Message action did not resolve"),
    )
    page.script(
        "evaluate:profile_message_target",
        _profile_target(status, profile_urn=profile_urn),
    )


def _script_message_surface(
    page: ScriptedPage,
    *,
    states: tuple[dict[str, Any], ...],
    route: str = _MESSAGE_ROUTE,
) -> None:
    page.goto_landings.append(_MESSAGE_PROFILE_URL)
    page.goto_landings.append(route)
    _script_profile_target(page)
    page.script("wait_for_function:message_composer_ready", None)
    page.script("evaluate:message_composer_state", *states)


def _script_message_owner(page: ScriptedPage, *, write: str = "written") -> None:
    page.script("evaluate_handle:message_composer_owner", True)
    page.script("handle-1.evaluate:message_composer_write", write)
    page.script("handle-1.evaluate:message_composer_dispose", None)


def _script_confirmation_cleanup(page: ScriptedPage) -> None:
    page.script("evaluate:message_confirmation_dispose", None)


def _script_owned_text_cleanup(page: ScriptedPage, *, removed: bool) -> None:
    page.script("handle-1.evaluate:message_composer_cleanup", removed)


async def _message_target_scenario(status: str) -> dict[str, Any]:
    recorder = TraceRecorder(f"send_message__target_{status}", _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder)
    page.goto_landings.append(_MESSAGE_PROFILE_URL)
    _script_profile_target(page, status)
    extractor = _extractor(page)
    async with boundaries(recorder, clock):
        with recorder.context("send_message", "message"):
            result = await extractor.send_message(
                "ada-lovelace",
                "New text",
                confirm_send=True,
                profile_urn="ACoAA-policy",
            )
    page.assert_clean()
    return recorder.trace(
        {
            "method": "send_message",
            "arguments": {"target_resolution": status, "confirm_send": True},
        },
        result,
    )


async def _messaging_dry_run_scenario() -> dict[str, Any]:
    recorder = TraceRecorder("send_message__dry_run", _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder)
    _script_message_surface(page, states=(_VALID_COMPOSER,))
    extractor = _extractor(page)
    async with boundaries(recorder, clock):
        with recorder.context("send_message", "message"):
            result = await extractor.send_message(
                "ada-lovelace",
                "New text",
                confirm_send=False,
                profile_urn="ACoAA-policy",
            )
    page.assert_clean()
    return recorder.trace(
        {
            "method": "send_message",
            "arguments": {
                "linkedin_username": "ada-lovelace",
                "message": "New text",
                "confirm_send": False,
                "profile_urn": "ACoAA-policy",
            },
        },
        result,
    )


async def _occupied_message_scenario(*, restored_during_write: bool) -> dict[str, Any]:
    suffix = "restored_during_write" if restored_during_write else "existing_draft"
    recorder = TraceRecorder(f"send_message__{suffix}", _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder)
    second_state = (
        _VALID_COMPOSER
        if restored_during_write
        else {**_VALID_COMPOSER, "empty": False}
    )
    _script_message_surface(page, states=(_VALID_COMPOSER, second_state))
    if restored_during_write:
        _script_message_owner(page, write="occupied")
        _script_owned_text_cleanup(page, removed=False)
    extractor = _extractor(page)
    async with boundaries(recorder, clock):
        with recorder.context("send_message", "message"):
            result = await extractor.send_message(
                "ada-lovelace", "New text", confirm_send=True
            )
    page.assert_clean()
    return recorder.trace(
        {
            "method": "send_message",
            "arguments": {
                "confirm_send": True,
                "composer_occupied": suffix,
            },
        },
        result,
    )


async def _messaging_submission_scenario(
    outcome: str, message: str = "New text"
) -> dict[str, Any]:
    recorder = TraceRecorder(f"send_message__{outcome}", _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder)
    _script_message_surface(page, states=(_VALID_COMPOSER, _VALID_COMPOSER))
    _script_message_owner(page)

    if outcome == "pre_submit_cleanup":
        page.script("handle-1.evaluate:message_submit_ready", "invalid")
        _script_owned_text_cleanup(page, removed=True)
    else:
        ready_states = ("disabled", "ready") if outcome == "sent" else ("ready",)
        page.script("handle-1.evaluate:message_submit_ready", *ready_states)
        page.script("evaluate:message_confirmation_prepare", "confirmation-1")
        if outcome == "submission_rejected":
            page.script("handle-1.evaluate:message_submit", "invalid")
            _script_confirmation_cleanup(page)
            _script_owned_text_cleanup(page, removed=True)
        elif outcome == "submission_interrupted":
            page.script(
                "handle-1.evaluate:message_submit",
                RuntimeError("submission round trip interrupted"),
            )
            _script_confirmation_cleanup(page)
        else:
            page.script("handle-1.evaluate:message_submit", "clicked")
            page.script(
                "wait_for_function:message_confirmation_ready",
                {"path": "/messaging/thread/2-policy-thread==/"}
                if outcome == "sent"
                else PlaywrightTimeoutError("same-node transition not observed"),
            )
            _script_confirmation_cleanup(page)

    extractor = _extractor(page)
    async with boundaries(recorder, clock):
        with recorder.context("send_message", "message"):
            result = await extractor.send_message(
                "ada-lovelace", message, confirm_send=True
            )
    page.assert_clean()
    arguments: dict[str, Any] = {"confirm_send": True, "submission_outcome": outcome}
    if message != "New text":
        arguments["message"] = message
    return recorder.trace({"method": "send_message", "arguments": arguments}, result)


async def _messaging_cancellation_scenario() -> dict[str, Any]:
    recorder = TraceRecorder("send_message__confirmation_cancelled", _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder)
    _script_message_surface(page, states=(_VALID_COMPOSER, _VALID_COMPOSER))
    _script_message_owner(page)
    page.script("handle-1.evaluate:message_submit_ready", "ready")
    page.script("evaluate:message_confirmation_prepare", "confirmation-1")
    page.script("handle-1.evaluate:message_submit", "clicked")
    page.script(
        "wait_for_function:message_confirmation_ready", asyncio.CancelledError()
    )
    _script_confirmation_cleanup(page)
    extractor = _extractor(page)
    async with boundaries(recorder, clock):
        with recorder.context("send_message", "message"):
            try:
                await extractor.send_message(
                    "ada-lovelace", "New text", confirm_send=True
                )
            except asyncio.CancelledError:
                result = {"raised": "CancelledError"}
            else:
                raise AssertionError("message confirmation cancellation was swallowed")
    page.assert_clean()
    return recorder.trace(
        {
            "method": "send_message",
            "arguments": {"confirm_send": True, "cancelled_during": "confirmation"},
        },
        result,
    )


async def _invalid_message_scenario(message: str, label: str) -> dict[str, Any]:
    recorder = TraceRecorder(f"send_message__invalid_{label}", _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder)
    extractor = _extractor(page)
    async with boundaries(recorder, clock):
        with recorder.context("send_message", "message"):
            result = await extractor.send_message(
                "ada-lovelace",
                message,
                confirm_send=True,
                profile_urn="ACoAA-policy",
            )
    page.assert_clean()
    return recorder.trace(
        {
            "method": "send_message",
            "arguments": {
                "linkedin_username": "ada-lovelace",
                "message_case": label,
                "confirm_send": True,
            },
        },
        result,
    )


_REPLY_THREAD_ROUTE = "https://www.linkedin.com/messaging/thread/2-policy-thread==/"


async def _reply_scenario(outcome: str) -> dict[str, Any]:
    recorder = TraceRecorder(f"reply_to_conversation__{outcome}", _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder)
    if outcome == "other_thread":
        page.goto_landings.append(
            "https://www.linkedin.com/messaging/thread/2-other-thread/"
        )
    else:
        page.goto_landings.append(_REPLY_THREAD_ROUTE)
        page.script("wait_for_function:message_composer_ready", None)
        states = (_VALID_COMPOSER,) * (1 if outcome == "dry_run" else 2)
        page.script("evaluate:message_composer_state", *states)
        page.script("evaluate:thread_participant", "Ada Lovelace")
    if outcome == "sent":
        _script_message_owner(page)
        page.script("handle-1.evaluate:message_submit_ready", "ready")
        page.script("evaluate:message_confirmation_prepare", "confirmation-1")
        page.script("handle-1.evaluate:message_submit", "clicked")
        page.script(
            "wait_for_function:message_confirmation_ready",
            {"path": "/messaging/thread/2-policy-thread==/"},
        )
        _script_confirmation_cleanup(page)
    extractor = _extractor(page)
    arguments = {
        "thread_id": "2-policy-thread==",
        "message": "New text",
        "confirm_send": outcome == "sent",
    }
    async with boundaries(recorder, clock):
        with recorder.context("reply_to_conversation", "message"):
            result = await extractor.reply_to_conversation(
                arguments["thread_id"],
                arguments["message"],
                confirm_send=arguments["confirm_send"],
            )
    page.assert_clean()
    return recorder.trace(
        {"method": "reply_to_conversation", "arguments": arguments}, result
    )


async def _single_capture_facade_scenario(method: str) -> dict[str, Any]:
    name = f"{method}__baseline"
    recorder = TraceRecorder(name, _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    # A posting is only whole with its description heading; the other
    # facades accept any text.
    text = "About the job\nResult content" if method == "read_job" else "Result content"
    page = _page(recorder).script("evaluate:root_content", _root(text))
    extractor = _extractor(page)
    arguments: dict[str, Any]
    async with boundaries(recorder, clock):
        with recorder.context(method):
            if method == "get_company_employees":
                arguments = {"company_name": "analytical-engine", "keywords": "math"}
                result = await extractor.get_company_employees(**arguments)
            elif method == "read_job":
                arguments = {"job_id": "123"}
                result = await extractor.read_job(**arguments)
            elif method == "search_people":
                arguments = {"keywords": "analyst", "network": ["F"]}
                result = await extractor.search_people(**arguments)
            elif method == "search_companies":
                arguments = {"keywords": "engine"}
                result = await extractor.search_companies(**arguments)
            elif method == "search_posts":
                arguments = {"keywords": "mathematics", "max_pages": 2}
                result = await extractor.search_posts(**arguments)
            else:
                raise AssertionError(method)
    page.assert_clean()
    return recorder.trace(
        {"method": method, "arguments": arguments},
        _complete_mapping_result(result, section_names=list(result["sections"])),
    )


# Everything a read may do, minus every way of acting on a page. A list that
# shows Accept, Ignore and Withdraw beside each entry must not have a code path
# that presses anything, and the recorder refuses any event outside this set.
_READ_ONLY_ALLOWED = _COMMON_ALLOWED - {
    "keyboard.press",
    "keyboard.type",
    "locator.click",
    "mouse.move",
    "mouse.wheel",
}


_LINKEDIN = "https://www.linkedin.com"


def _people_page(first: int) -> dict[str, Any]:
    """One scripted people-search page: ten results, each with one mutual."""
    references: list[dict[str, str]] = []
    lines: list[str] = []
    for index in range(first, first + 10):
        # Absolute, as the browser reports an anchor's href.
        references.append(
            {"href": f"{_LINKEDIN}/in/member-{index}/", "text": f"Member {index}"}
        )
        references.append(
            {"href": f"{_LINKEDIN}/in/mutual-{index}/", "text": f"Mutual {index}"}
        )
        lines.append(f"Member {index} • 1st\nMutual {index} is a mutual connection")
    return _root("\n\n".join(lines), references)


async def _paged_people_search_scenario() -> dict[str, Any]:
    """Pages 2 and 3 have results, page 4 is LinkedIn's no-results page."""
    name = "search_people__paged_to_the_end"
    recorder = TraceRecorder(name, _READ_ONLY_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder).script(
        "evaluate:root_content",
        _people_page(10),
        _people_page(20),
        _root("No results found\nTry shortening or rephrasing your search."),
    )
    extractor = _extractor(page)
    arguments: dict[str, Any] = {
        "keywords": "",
        "network": ["F"],
        "page": 2,
        "max_pages": 5,
    }
    async with boundaries(recorder, clock):
        with recorder.context("search_people"):
            result = await extractor.search_people(**arguments)
    page.assert_clean()
    return recorder.trace(
        {"method": "search_people", "arguments": arguments},
        _complete_mapping_result(result, section_names=list(result["sections"])),
    )


def _invitation_cards(count: int, verb: str) -> list[dict[str, str]]:
    return [
        {
            "key": f"/in/member-{index}/",
            "text": f"Member {index}\nHeadline {index}\n{verb}",
        }
        for index in range(count)
    ]


async def _invitations_scenario(
    direction: str, *, offset: int, limit: int, batches: list[int]
) -> dict[str, Any]:
    """One list read where each scroll renders the next entry of *batches*.

    A batch that repeats the previous count is a scroll that loaded nothing;
    the reader polls it out to the batch timeout before it gives up.
    """
    name = f"get_invitations__{direction}"
    recorder = TraceRecorder(name, _READ_ONLY_ALLOWED)
    clock = FakeClock(recorder)
    verb = "Withdraw" if direction == "sent" else "Ignore\nAccept"
    reads: list[Any] = [_invitation_cards(batches[0], verb)]
    for before, after in zip(batches, batches[1:]):
        if after > before:
            reads.append(_invitation_cards(after, verb))
        else:
            # The first read after the scroll and every poll to the timeout.
            reads.extend(_invitation_cards(after, verb) for _ in range(17))
    page = (
        _page(recorder)
        .script("evaluate:invitation_cards", *reads)
        .script("evaluate:invitation_scroll_last_card", *([True] * (len(batches) - 1)))
    )
    extractor = _extractor(page)
    arguments: dict[str, Any] = {
        "direction": direction,
        "offset": offset,
        "limit": limit,
    }
    async with boundaries(recorder, clock):
        with recorder.context("get_invitations"):
            result = await extractor.get_invitations(**arguments)
    page.assert_clean()
    return recorder.trace(
        {"method": "get_invitations", "arguments": arguments},
        _complete_mapping_result(result, section_names=list(result["sections"])),
    )


_WITHDRAW_ALLOWED = _COMMON_ALLOWED | {"handle.click", "locator.element_handle"}
_WITHDRAW_TARGET = 12
_WITHDRAW_CONTROL = {
    "state": "marked",
    "text": "Member 12\nHeadline 12\nSent 2 months ago\nWithdraw",
    "control": {"tag": "a", "path": "/mynetwork/invitation-manager/sent/"},
}
#: The confirmation as measured: a dismiss, Cancel and the primary Withdraw.
WITHDRAW_CONFIRMATION = {
    "dialogs": 1,
    "lang": "en",
    "buttons": 3,
    "frames": 0,
    "premium": 0,
    "fields": 0,
    "text": "Withdraw invitation\nIf you withdraw now, you won't be able to "
    "resend to Member 12 for up to 3 weeks.\nCancel\nWithdraw",
}


def _sent_cards(indices: Any) -> list[dict[str, str]]:
    return [
        {"key": f"/in/member-{i}/", "text": f"Member {i}\nHeadline {i}\nWithdraw"}
        for i in indices
    ]


def _walk_reads(batches: list[list[int]]) -> list[Any]:
    """Card reads for a walk whose scrolls render *batches* in turn.

    A batch no larger than the one before is a scroll that loaded nothing,
    polled out to the batch timeout (one read, then sixteen polls).
    """
    reads: list[Any] = [_sent_cards(batches[0])]
    for before, after in zip(batches, batches[1:]):
        if len(after) > len(before):
            reads.append(_sent_cards(after))
        else:
            reads.extend(_sent_cards(after) for _ in range(17))
    return reads


async def withdraw_invitation_scenario(
    outcome: str = "withdrawn",
    *,
    dialog: dict[str, Any] | None = None,
    control: dict[str, Any] | None = None,
    find_batches: list[list[int]] | None = None,
    verify_batches: list[list[int]] | None = None,
    dialog_appears: bool = True,
    dialog_closes: bool = True,
    barrier_on_check: int | None = None,
    barrier: BaseException | None = None,
    dry_run: bool = False,
    stop_after: str | None = None,
) -> dict[str, Any]:
    """Withdraw the invitation to member 12 from a scripted sent list.

    The list holds members 0 to 13, ten rendered first and the rest after one
    scroll. *stop_after* names the last step the call is expected to reach
    (``find``, ``click``, ``dialog``, ``confirm``), so only the outcomes
    that step consumes are scripted and ``assert_clean`` holds every
    scenario to exactly the actions it should take. *barrier* is raised by
    the *barrier_on_check*-th rate-limit check of the call.
    """
    recorder = TraceRecorder(f"withdraw_invitation__{outcome}", _WITHDRAW_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder)
    full = list(range(14))
    find_batches = find_batches or [full[:10], full]
    reads = _walk_reads(find_batches)
    steps = ("find", "mark", "click", "dialog", "confirm", "verify")
    reach = steps.index(stop_after or "verify")
    if reach >= steps.index("verify"):
        remaining = [i for i in full if i != _WITHDRAW_TARGET]
        reads += _walk_reads(
            verify_batches or [remaining[:10], remaining, remaining, remaining]
        )
    page.script("evaluate:invitation_cards", *reads)
    scrolls = len(find_batches) - 1
    if reach >= steps.index("verify"):
        scrolls += len(verify_batches or [0, 0, 0, 0]) - 1
    page.script("evaluate:invitation_scroll_last_card", *([True] * scrolls))
    if reach >= steps.index("mark"):
        page.script("evaluate:withdraw_control", control or _WITHDRAW_CONTROL)
    page.declare_locator("[data-linkedin-mcp-withdraw]", "withdraw_control")
    page.declare_derived("withdraw_control", "first", "withdraw_control_first")
    page.declare_locator("[data-linkedin-mcp-withdraw-confirm]", "withdraw_confirm")
    page.declare_derived("withdraw_confirm", "first", "withdraw_confirm_first")
    dialog_waits: list[Any] = []
    if reach >= steps.index("dialog"):
        dialog_waits.append(
            None if dialog_appears else PlaywrightTimeoutError("no dialog")
        )
        if dialog_appears:
            page.script("evaluate:withdraw_dialog", dialog or WITHDRAW_CONFIRMATION)
    if reach >= steps.index("confirm"):
        dialog_waits.append(
            None if dialog_closes else PlaywrightTimeoutError("still open")
        )
        if dialog_closes and barrier_on_check is None:
            page.script("evaluate:withdraw_alerts", {"lang": "en", "text": ""})
    if dialog_waits:
        page.script("wait_for_selector:dialog", *dialog_waits)
    # A stop closes an open dialog with Escape, never a button; it asks first.
    if stop_after == "mark" and not dry_run:
        page.script("dialog.count", 0)
    elif stop_after in ("click", "dialog") or not dialog_closes:
        page.script("dialog.count", 1)
    page.declare_locator(
        'dialog[open]:not(:has([contenteditable="true"])), '
        '[role="dialog"]:not(:has([contenteditable="true"]))',
        "dialog",
    )
    extractor = _extractor(page)
    arguments: dict[str, Any] = {
        "profile_url": "https://www.linkedin.com/in/member-12/"
    }
    if dry_run:
        arguments["dry_run"] = True

    checks = 0

    async def rate_limit(_page: Any) -> None:
        nonlocal checks
        checks += 1
        recorder.record("boundary.rate_limit")
        if barrier is not None and checks == barrier_on_check:
            raise barrier

    async with boundaries(recorder, clock):
        with (
            patch.object(session_module, "detect_rate_limit", rate_limit),
            recorder.context("withdraw_invitation"),
        ):
            result = await extractor.withdraw_invitation(**arguments)
    page.assert_clean()
    return recorder.trace(
        {"method": "withdraw_invitation", "arguments": arguments}, result
    )


async def _single_capture_error_scenario() -> dict[str, Any]:
    recorder = TraceRecorder("read_job__capture_error", _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder).script(
        "evaluate:root_content", RuntimeError("synthetic capture failure")
    )
    extractor = _extractor(page)
    arguments = {"job_id": "123"}
    async with boundaries(recorder, clock):
        with recorder.context("read_job"):
            result = await extractor.read_job(**arguments)
    page.assert_clean()
    return recorder.trace(
        {"method": "read_job", "arguments": arguments},
        _complete_mapping_result(result, section_names=list(result["sections"])),
    )


async def _description_missing_scenario() -> dict[str, Any]:
    recorder = TraceRecorder("read_job__description_missing", _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    # The header and company details rendered, the description panel did not.
    page = _page(recorder).script("evaluate:root_content", _root("Result content"))
    extractor = _extractor(page)
    arguments = {"job_id": "123"}
    async with boundaries(recorder, clock):
        with recorder.context("read_job"):
            result = await extractor.read_job(**arguments)
    page.assert_clean()
    return recorder.trace(
        {"method": "read_job", "arguments": arguments},
        _complete_mapping_result(result, section_names=list(result["sections"])),
    )


async def _job_apply_scenario() -> dict[str, Any]:
    recorder = TraceRecorder("get_job_apply_url__easy_apply", _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder).script(
        "evaluate:job_apply_signals",
        {"easy_apply": True, "external_link": None, "applied": False, "closed": False},
    )
    extractor = _extractor(page)
    arguments = {"job_id": "123"}
    async with boundaries(recorder, clock):
        with recorder.context("get_job_apply_url"):
            result = await extractor.get_job_apply_url(**arguments)
    page.assert_clean()
    return recorder.trace(
        {"method": "get_job_apply_url", "arguments": arguments}, result
    )


async def _easy_apply_form_scenario() -> dict[str, Any]:
    recorder = TraceRecorder("get_easy_apply_form__closed", _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder).script(
        "evaluate:job_apply_signals",
        {"easy_apply": False, "external_link": None, "applied": False, "closed": True},
    )
    extractor = _extractor(page)
    arguments = {"job_id": "123"}
    async with boundaries(recorder, clock):
        with recorder.context("get_easy_apply_form"):
            result = await extractor.get_easy_apply_form(**arguments)
    page.assert_clean()
    return recorder.trace(
        {"method": "get_easy_apply_form", "arguments": arguments}, result
    )


async def _get_my_profile_scenario() -> dict[str, Any]:
    name = "get_my_profile__baseline"
    recorder = TraceRecorder(name, _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder)
    page.goto_landings.append("https://www.linkedin.com/in/ada-lovelace/")
    page.script("evaluate:root_content", _root("Own profile"))
    _script_profile_target(page, profile_urn="ACoAA-self")
    extractor = _extractor(page)
    async with boundaries(recorder, clock):
        with recorder.context("get_my_profile", "main_profile"):
            result = await extractor.get_my_profile()
    page.assert_clean()
    return recorder.trace(
        {"method": "get_my_profile", "arguments": {}},
        result,
    )


async def _get_connection_count_scenario() -> dict[str, Any]:
    name = "get_connection_count__baseline"
    recorder = TraceRecorder(name, _READ_ONLY_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder).script(
        "evaluate:connection_count_header",
        {"main": True, "header": ["1,234 connections"], "headings": [], "lines": []},
    )
    extractor = _extractor(page)
    async with boundaries(recorder, clock):
        with recorder.context("get_connection_count"):
            result = await extractor.get_connection_count()
    page.assert_clean()
    return recorder.trace({"method": "get_connection_count", "arguments": {}}, result)


async def _connect_scenario() -> dict[str, Any]:
    name = "connect_with_person__self_profile"
    recorder = TraceRecorder(name, _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder)
    page.script("evaluate:root_content", _root("Own profile"))
    _script_profile_target(page, "unavailable")
    page.script(
        "evaluate:connection_action_signals",
        {
            "hasInvite": False,
            "hasComposeInActionRoot": False,
            "hasEditIntro": True,
            "hasLabeledActionButton": True,
            "hasLabeledActionAnchor": False,
            "hasIncomingActionRow": False,
        },
    )
    extractor = _extractor(page)
    async with boundaries(recorder, clock):
        with recorder.context("connect_with_person", "main_profile"):
            result = await extractor.connect_with_person("ada-lovelace")
    page.assert_clean()
    return recorder.trace(
        {"method": "connect_with_person", "arguments": {"username": "ada-lovelace"}},
        result,
    )


async def _sidebar_scenario() -> dict[str, Any]:
    name = "get_sidebar_profiles__baseline"
    recorder = TraceRecorder(name, _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder).script(
        "evaluate:sidebar_profiles", {"sections": {}, "showAllUrls": {}}
    )
    extractor = _extractor(page)
    async with boundaries(recorder, clock):
        with recorder.context("get_sidebar_profiles", "sidebar"):
            result = await extractor.get_sidebar_profiles("ada-lovelace")
    page.assert_clean()
    return recorder.trace(
        {"method": "get_sidebar_profiles", "arguments": {"username": "ada-lovelace"}},
        result,
    )


# What the page reports for its zone: the zone message times are rendered in.
PAGE_TIME_ZONE = {"id": "Europe/Berlin", "offsetMinutes": 60}


async def _conversation_scenario(method: str) -> dict[str, Any]:
    name = f"{method}__baseline"
    recorder = TraceRecorder(name, _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder)
    if method != "search_conversations":
        scrolls = 3 if method == "get_conversation" else 1
        page.script("evaluate:scroll_main_region", *([True] * scrolls))
    page.script("evaluate:root_content", _root("Conversation content"))
    if method != "get_conversation":
        page.script(
            "wait_for_selector:conversation_rows",
            PlaywrightTimeoutError("no scripted rows"),
        )
    page.script("evaluate:page_time_zone", PAGE_TIME_ZONE)
    extractor = _extractor(page)
    async with boundaries(recorder, clock):
        with recorder.context(method, "conversation"):
            if method == "get_inbox":
                arguments = {"limit": 10}
                result = await extractor.get_inbox(limit=10)
            elif method == "get_conversation":
                arguments = {"thread_id": "2-abc"}
                result = await extractor.get_conversation(thread_id="2-abc")
            elif method == "search_conversations":
                arguments = {"keywords": "engine", "limit": 10}
                result = await extractor.search_conversations("engine", limit=10)
            else:
                raise AssertionError(method)
    page.assert_clean()
    return recorder.trace(
        {"method": method, "arguments": arguments},
        _complete_mapping_result(result, section_names=list(result["sections"])),
    )


THREAD_OPTIONS = {
    "triggers": 1,
    "name": "Open the options list in your conversation with Ada Lovelace",
}


CONVERSATIONS_RESPONSE_URL = (
    "https://www.linkedin.com/voyager/api/voyagerMessagingGraphQL/graphql"
    "?queryId=messengerConversations.policy&variables=(conversationIds:List(2-abc))"
)


def _conversation_payload(*categories: str) -> bytes:
    """The conversations query's answer for thread ``2-abc`` in ``categories``."""
    conversation = {
        "_type": "com.linkedin.messenger.Conversation",
        "backendUrn": "urn:li:messagingThread:2-abc",
        "categories": list(categories),
    }
    return json.dumps(
        {"data": {"messengerConversationsByIds": [conversation]}}
    ).encode()


async def _archive_conversation_scenario(*, already: bool) -> dict[str, Any]:
    """Archive a thread, or find it archived and leave its menu untouched."""
    outcome = "already_archived" if already else "archived"
    recorder = TraceRecorder(
        f"archive_conversation__{outcome}",
        _COMMON_ALLOWED | {"response.body.start", "response.body.finish"},
    )
    clock = FakeClock(recorder)
    page = _page(recorder)
    thread = "https://www.linkedin.com/messaging/thread/2-abc/"
    folders = [("ARCHIVE",)] if already else [("INBOX", "PRIMARY_INBOX"), ("ARCHIVE",)]
    page.goto_landings.extend([thread] * len(folders))
    page.script(
        "goto",
        *(
            lambda folder=folder: page.emit(
                "response",
                ScriptedResponse(
                    recorder,
                    CONVERSATIONS_RESPONSE_URL,
                    _conversation_payload(*folder),
                ),
            )
            for folder in folders
        ),
    )
    page.script("evaluate:thread_options", THREAD_OPTIONS)
    if not already:
        page.declare_locator("main button[data-mcp-thread-options]", "thread_options")
        page.declare_locator("[data-mcp-thread-archive]", "thread_archive_item")
        page.script("evaluate:thread_menu_survey", {"seen": 0})
        page.script("thread_options.click", None)
        page.script("evaluate:thread_menu_items", {"archive": 1})
        page.script("thread_archive_item.click", None)
    extractor = _extractor(page)
    arguments = {"thread_id": "2-abc"}
    async with boundaries(recorder, clock):
        with recorder.context("archive_conversation"):
            result = await extractor.archive_conversation(**arguments)
    page.assert_clean()
    return recorder.trace(
        {"method": "archive_conversation", "arguments": arguments}, result
    )


MESSAGES_RESPONSE_URL = (
    "https://www.linkedin.com/voyager/api/voyagerMessagingGraphQL/graphql"
    "?queryId=messengerMessages.policy&variables=(conversationUrn:2-abcdefgh)"
)
_ARCHIVE_ALLOWED = _READ_ONLY_ALLOWED | {"response.body.start", "response.body.finish"}


def _message_archive_conversation(index: int) -> dict[str, Any]:
    return message_payloads.conversation(
        f"2-thread{index:04d}",
        [message_payloads.member(f"member-{index}", "Member", str(index))],
        last=1_760_000_000_000 - index * 60_000,
    )


async def _message_list_scenario() -> dict[str, Any]:
    """List conversations: two arrive with the page, one more after a scroll,
    then two scrolls that load nothing end the list."""
    recorder = TraceRecorder("list_message_conversations", _ARCHIVE_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder)

    def answer(*indexes: int) -> None:
        payload = message_payloads.conversations_payload(
            [_message_archive_conversation(i) for i in indexes]
        )
        page.emit(
            "response",
            ScriptedResponse(
                recorder, CONVERSATIONS_RESPONSE_URL, json.dumps(payload).encode()
            ),
        )

    page.goto_landings.append(f"{_LINKEDIN}/messaging/compose/")
    page.script("goto", lambda: answer(0, 1))
    page.script(
        "evaluate:message_list_scroll_end",
        lambda: answer(2) or True,
        True,
        True,
    )
    extractor = _extractor(page)
    arguments: dict[str, Any] = {"limit": 50}
    async with boundaries(recorder, clock):
        with recorder.context("list_message_conversations"):
            result = await extractor.list_message_conversations(**arguments)
    page.assert_clean()
    return recorder.trace(
        {"method": "list_message_conversations", "arguments": arguments}, result
    )


async def _message_history_scenario() -> dict[str, Any]:
    """Read a thread: three messages arrive with the page, two older ones after
    scrolling to the top, then two scrolls that load nothing end it."""
    recorder = TraceRecorder("get_message_history", _ARCHIVE_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder)
    thread = "2-abcdefgh"
    ada = message_payloads.member("ada-lovelace", "Ada", "Lovelace")

    def answer(*numbers: int) -> None:
        messages = [
            message_payloads.message(
                f"m{n}",
                thread,
                ada if n % 2 else message_payloads.ME,
                f"message {n}",
                1_760_000_000_000 + n * 1000,
            )
            for n in numbers
        ]
        for url, payload in (
            (MESSAGES_RESPONSE_URL, message_payloads.messages_payload(messages)),
            (
                CONVERSATIONS_RESPONSE_URL,
                message_payloads.conversations_payload(
                    [message_payloads.conversation(thread, [ada])]
                ),
            ),
        ):
            page.emit(
                "response",
                ScriptedResponse(recorder, url, json.dumps(payload).encode()),
            )

    page.goto_landings.append(f"{_LINKEDIN}/messaging/thread/{thread}/")
    page.script("goto", lambda: answer(2, 3, 4))
    page.script(
        "evaluate:message_thread_scroll_top",
        lambda: answer(0, 1) or True,
        True,
        True,
    )
    extractor = _extractor(page)
    arguments: dict[str, Any] = {"thread_id": thread}
    async with boundaries(recorder, clock):
        with recorder.context("get_message_history"):
            result = await extractor.get_message_history(**arguments)
    page.assert_clean()
    return recorder.trace(
        {"method": "get_message_history", "arguments": arguments}, result
    )


ROW_CLICK_STOPPED_OUTCOME = {
    "rows": [
        {"ariaLabel": "Select conversation with Ada Lovelace", "threadId": "2-ada"}
    ],
    "stoppedAt": {"ariaLabel": "Select conversation with Bob Stall", "position": 1},
    "firstIndexGap": None,
    "startThreadId": None,
}


async def _conversation_row_resolution_scenario() -> dict[str, Any]:
    """`get_inbox` whose compose rows attach and whose second click stalls.

    The scripted page records the submitted row program without running it;
    the browser-DOM suite is what executes it.
    """
    name = "get_inbox__row_click_stopped"
    recorder = TraceRecorder(name, _COMMON_ALLOWED)
    clock = FakeClock(recorder)
    page = _page(recorder)
    page.script("evaluate:scroll_main_region", True, True)
    page.script("evaluate:root_content", _root("Conversation content"))
    page.script("wait_for_selector:conversation_rows", None)
    page.script("evaluate:conversation_thread_refs", ROW_CLICK_STOPPED_OUTCOME)
    page.script("evaluate:page_time_zone", PAGE_TIME_ZONE)
    extractor = _extractor(page)
    async with boundaries(recorder, clock):
        with recorder.context("get_inbox", "conversation"):
            result = await extractor.get_inbox(limit=10)
    page.assert_clean()
    return recorder.trace(
        {"method": "get_inbox", "arguments": {"limit": 10}},
        _complete_mapping_result(result, section_names=list(result["sections"])),
    )


async def _facade_contract_trace() -> dict[str, Any]:
    global _TOOL_SCHEMAS

    methods = {}
    for name in TOOL_FACADE_METHODS | COMPATIBILITY_METHODS:
        member = getattr(LinkedInExtractor, name)
        methods[name] = {
            "signature": str(inspect.signature(member)),
            "coroutine": inspect.iscoroutinefunction(member),
        }
    if _TOOL_SCHEMAS is None:
        tools = await create_mcp_server().list_tools()
        _TOOL_SCHEMAS = {
            tool.name: {
                "input": tool.parameters,
                "output": tool.output_schema,
            }
            for tool in sorted(tools, key=lambda item: item.name)
        }
    return {
        "schema_version": 1,
        "scenario": "facade_contract",
        "call": {"method": "LinkedInExtractor", "arguments": {"constructor": "Page"}},
        "events": [],
        "result": {
            "tool_methods": sorted(TOOL_FACADE_METHODS),
            "compatibility_methods": sorted(COMPATIBILITY_METHODS),
            "methods": methods,
            "tool_schemas": _TOOL_SCHEMAS,
        },
    }


TOOL_FACADE_METHODS = {
    "connect_with_person",
    "dismiss_job",
    "extract_feed",
    "extract_page",
    "get_company_employees",
    "get_connection_count",
    "get_conversation",
    "get_easy_apply_form",
    "get_inbox",
    "get_invitations",
    "get_job_apply_url",
    "get_message_history",
    "get_my_profile",
    "get_saved_jobs",
    "get_sidebar_profiles",
    "list_message_conversations",
    "read_company",
    "read_job",
    "read_person",
    "search_companies",
    "search_conversations",
    "archive_conversation",
    "search_jobs",
    "search_people",
    "search_posts",
    "send_message",
    "reply_to_conversation",
    "withdraw_invitation",
}
COMPATIBILITY_METHODS = {"get_page_text", "click_button_by_text"}


async def build_policy_traces() -> dict[str, dict[str, Any]]:
    traces = {
        "facade-contract.json": await _facade_contract_trace(),
        "generic-ordinary.json": await _generic_capture_scenario(
            "extract_page__ordinary", "https://www.linkedin.com/in/ada-lovelace/"
        ),
        "generic-activity.json": await _generic_capture_scenario(
            "extract_page__activity",
            "https://www.linkedin.com/in/ada-lovelace/recent-activity/all/",
        ),
        "generic-search.json": await _generic_capture_scenario(
            "extract_page__search",
            "https://www.linkedin.com/search/results/people/?keywords=ada",
        ),
        "generic-company-people.json": await _generic_capture_scenario(
            "extract_page__company_people",
            "https://www.linkedin.com/company/analytical-engine/people/",
        ),
        "person-sections.json": await _person_sections_scenario(),
        "company-sections.json": await _company_sections_scenario(),
        "job-search.json": await _job_search_scenario(),
        "job-search-route-alias.json": await _job_search_scenario(
            "/jobs/search-results/"
        ),
        "job-search-metadata-upgrade.json": await _job_search_upgrade_scenario(),
        "saved-jobs.json": await _saved_jobs_scenario(),
        "dismiss-job.json": await _dismiss_job_scenario(),
        "feed-stale.json": await _feed_stale_scenario(),
        "feed-response-success.json": await _feed_response_scenario(body_failure=False),
        "feed-response-failure.json": await _feed_response_scenario(body_failure=True),
        "message-target-unavailable.json": await _message_target_scenario(
            "unavailable"
        ),
        "message-target-unresolved.json": await _message_target_scenario("unresolved"),
        "message-dry-run.json": await _messaging_dry_run_scenario(),
        "message-composer-occupied.json": await _occupied_message_scenario(
            restored_during_write=False
        ),
        "message-composer-restored.json": await _occupied_message_scenario(
            restored_during_write=True
        ),
        "message-pre-submit-cleanup.json": await _messaging_submission_scenario(
            "pre_submit_cleanup"
        ),
        "message-submit-rejected.json": await _messaging_submission_scenario(
            "submission_rejected"
        ),
        "message-submit-interrupted.json": await _messaging_submission_scenario(
            "submission_interrupted"
        ),
        "message-unconfirmed.json": await _messaging_submission_scenario("unconfirmed"),
        "message-sent.json": await _messaging_submission_scenario("sent"),
        "message-multiline-sent.json": await _messaging_submission_scenario(
            "sent", "First\r\n \r\nSecond\n"
        ),
        "message-cancelled.json": await _messaging_cancellation_scenario(),
        "message-blank.json": await _invalid_message_scenario("   ", "blank"),
        "message-c0.json": await _invalid_message_scenario("before\tafter", "c0"),
        "message-del.json": await _invalid_message_scenario("text\x7f", "del"),
        "reply-dry-run.json": await _reply_scenario("dry_run"),
        "reply-sent.json": await _reply_scenario("sent"),
        "reply-other-thread.json": await _reply_scenario("other_thread"),
        "connect.json": await _connect_scenario(),
        "get-my-profile.json": await _get_my_profile_scenario(),
        "get-connection-count.json": await _get_connection_count_scenario(),
        "sidebar-profiles.json": await _sidebar_scenario(),
        "company-employees.json": await _single_capture_facade_scenario(
            "get_company_employees"
        ),
        "read-job.json": await _single_capture_facade_scenario("read_job"),
        "read-job-error.json": await _single_capture_error_scenario(),
        "read-job-description-missing.json": await _description_missing_scenario(),
        "job-apply-url.json": await _job_apply_scenario(),
        "easy-apply-form.json": await _easy_apply_form_scenario(),
        "search-people.json": await _single_capture_facade_scenario("search_people"),
        "search-companies.json": await _single_capture_facade_scenario(
            "search_companies"
        ),
        "search-people-paged.json": await _paged_people_search_scenario(),
        "invitations-sent.json": await _invitations_scenario(
            "sent", offset=5, limit=10, batches=[10, 20]
        ),
        "invitations-received-end.json": await _invitations_scenario(
            "received", offset=0, limit=50, batches=[10, 16, 16, 16]
        ),
        "invitation-withdraw.json": await withdraw_invitation_scenario(),
        "invitation-withdraw-not-found.json": await withdraw_invitation_scenario(
            "not_found",
            find_batches=[[0, 1, 2], [0, 1, 2], [0, 1, 2]],
            stop_after="find",
        ),
        "search-posts.json": await _single_capture_facade_scenario("search_posts"),
        "message-list.json": await _message_list_scenario(),
        "message-history.json": await _message_history_scenario(),
        "inbox.json": await _conversation_scenario("get_inbox"),
        "conversation.json": await _conversation_scenario("get_conversation"),
        "search-conversations.json": await _conversation_scenario(
            "search_conversations"
        ),
        "conversation-row-resolution.json": (
            await _conversation_row_resolution_scenario()
        ),
        "archive-conversation.json": await _archive_conversation_scenario(
            already=False
        ),
        "archive-conversation-already.json": await _archive_conversation_scenario(
            already=True
        ),
    }
    return traces


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def policy_trace_diff(
    generated: dict[str, dict[str, Any]], trace_root: Path = TRACE_ROOT
) -> str:
    """Return one deterministic unified comparison against canonical traces."""

    generated_names = set(generated)
    fixture_names = {path.name for path in trace_root.glob("*.json")}
    chunks = [
        f"missing canonical trace: {trace_root / name}\n"
        for name in sorted(generated_names - fixture_names)
    ]
    chunks.extend(
        f"unexpected canonical trace: {trace_root / name}\n"
        for name in sorted(fixture_names - generated_names)
    )
    for name in sorted(generated_names & fixture_names):
        path = trace_root / name
        expected = path.read_text(encoding="utf-8")
        actual = canonical_json(generated[name])
        chunks.extend(
            unified_diff(
                expected.splitlines(keepends=True),
                actual.splitlines(keepends=True),
                fromfile=str(path),
                tofile=f"generated/{name}",
            )
        )
    return "".join(chunks)
