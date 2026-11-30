"""Read the member's own message history, in the shape of LinkedIn's data export.

LinkedIn's messaging page renders from GraphQL payloads it fetches itself:
``messengerConversations`` for the conversation list (twenty per batch, the
next batch fetched when the list scrolls to its end) and ``messengerMessages``
for an open conversation (the newest messages, older ones fetched when the
message list scrolls to its top). Measured in November 2026, those payloads
carry what the export's ``messages.csv`` holds and the rendered text does not:
the thread id the export uses, millisecond send times, profile links of sender
and recipients, subjects, folders and attachment links.

So this module reads those payloads passively, as
:class:`~linkedin_mcp_server.linkedin.conversations._ThreadFolderListener`
already does for one thread's folder: it listens to responses the page asked
for and never sends a request of its own. What LinkedIn sees is a member
opening the messaging page, scrolling the list, and opening conversations.

Read-only by construction: nothing here clicks, focuses or types. Opening a
conversation is what a member's browser does, so LinkedIn marks it read and
may show its sender a seen receipt, as it would for any open in a browser.
The conversation list shows which conversations are unread, so a caller can
leave those alone.

Every load and every scroll batch goes through the process-wide
:class:`~linkedin_mcp_server.core.pacing.PagingGuard`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import parse_qs, quote, unquote, urlparse

from patchright.async_api import TimeoutError as PlaywrightTimeoutError

from linkedin_mcp_server.core import throttle
from linkedin_mcp_server.core.destination import raise_if_off_linkedin
from linkedin_mcp_server.core.exceptions import LinkedInOperationError
from linkedin_mcp_server.core.pacing import (
    MAX_SCROLLS_PER_CALL,
    SCROLL_GAP_SECONDS,
    PageNotServedError,
    PagingGuard,
    PagingRefusedError,
    halt_on_barrier,
    paging_guard,
)
from linkedin_mcp_server.linkedin.contracts import rate_limited_section_error
from linkedin_mcp_server.linkedin.navigation import PageNavigator
from linkedin_mcp_server.linkedin.session import PageSession

logger = logging.getLogger(__name__)

#: The list page that opens no conversation (bare /messaging/ opens the newest
#: one, which would mark it read).
CONVERSATION_LIST_URL = "https://www.linkedin.com/messaging/compose/"
THREAD_URL = "https://www.linkedin.com/messaging/thread/{thread_id}/"

_GRAPHQL_PATH = "/voyager/api/voyagerMessagingGraphQL/graphql"
_CONVERSATIONS_QUERY = "messengerConversations."
_MESSAGES_QUERY = "messengerMessages."
_CONVERSATION_TYPE = "com.linkedin.messenger.Conversation"
_MESSAGE_TYPE = "com.linkedin.messenger.Message"
_THREAD_URN = "urn:li:messagingThread:"
_MESSAGE_URN = "urn:li:messagingMessage:"

#: The columns of the export's messages.csv, in its order.
EXPORT_COLUMNS: tuple[str, ...] = (
    "CONVERSATION ID",
    "CONVERSATION TITLE",
    "FROM",
    "SENDER PROFILE URL",
    "TO",
    "RECIPIENT PROFILE URLS",
    "DATE",
    "SUBJECT",
    "CONTENT",
    "FOLDER",
    "ATTACHMENTS",
    "IS MESSAGE DRAFT",
    "IS CONVERSATION DRAFT",
)

DEFAULT_CONVERSATION_LIMIT = 100
MAX_CONVERSATION_LIMIT = 500

# Thread ids are base64 with a "2-" prefix (measured); anything else is refused
# before a page loads.
_THREAD_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9+/=_-]{7,199}")

_FIRST_PAYLOAD_TIMEOUT_SECONDS = 15.0
_BATCH_TIMEOUT_SECONDS = 8.0
_POLL_SECONDS = 0.5
_EMPTY_BATCHES_TO_FINISH = 2
_BODY_READ_TIMEOUT_SECONDS = 5.0
_SETTLE_TIMEOUT_SECONDS = 3.0
_TIMEOUT_FRACTION = 0.8

StopReason = Literal[
    "limit", "complete", "scroll_cap", "time_budget", "budget", "throttled"
]


# --- Payload parsing (pure) ---------------------------------------------------


def is_messaging_payload(url: str) -> bool:
    """Whether *url* is a conversation or message query the page made."""
    parsed = urlparse(url)
    if parsed.netloc != "www.linkedin.com" or parsed.path != _GRAPHQL_PATH:
        return False
    return any(
        query_id.startswith((_CONVERSATIONS_QUERY, _MESSAGES_QUERY))
        for query_id in parse_qs(parsed.query).get("queryId", [])
    )


def _nodes(payload: Any) -> Iterator[dict[str, Any]]:
    stack = [payload]
    while stack:
        node = stack.pop()
        if isinstance(node, list):
            stack.extend(node)
        elif isinstance(node, dict):
            yield node
            stack.extend(node.values())


def _text(node: Any) -> str:
    if isinstance(node, str):
        return node
    if isinstance(node, dict) and isinstance(node.get("text"), str):
        return node["text"]
    return ""


@dataclass(frozen=True)
class Participant:
    urn: str
    name: str
    #: A member's profile link; empty for a company page, as in the export.
    url: str


def parse_participant(node: Any) -> Participant | None:
    """A ``MessagingParticipant``, or None when *node* is not one."""
    if not isinstance(node, dict):
        return None
    urn = node.get("hostIdentityUrn") or node.get("entityUrn")
    if not isinstance(urn, str):
        return None
    kind = node.get("participantType")
    kind = kind if isinstance(kind, dict) else {}
    member, organization = kind.get("member"), kind.get("organization")
    if isinstance(member, dict):
        name = " ".join(
            part
            for part in (_text(member.get("firstName")), _text(member.get("lastName")))
            if part
        )
        url = member.get("profileUrl")
        return Participant(urn, name, url if isinstance(url, str) else "")
    if isinstance(organization, dict):
        return Participant(urn, _text(organization.get("name")), "")
    return Participant(urn, "", "")


@dataclass
class Conversation:
    thread_id: str
    categories: list[str]
    title: str
    participants: list[Participant]
    last_activity_at: int | None
    read: bool | None
    unread_count: int | None


@dataclass
class Message:
    message_id: str
    thread_id: str
    delivered_at: int
    sender: Participant | None
    subject: str
    body: str
    attachments: list[str] = field(default_factory=list)


def parse_conversations(payload: Any) -> dict[str, Conversation]:
    """Every conversation *payload* describes, by thread id."""
    found: dict[str, Conversation] = {}
    for node in _nodes(payload):
        urn = node.get("backendUrn")
        if node.get("_type") != _CONVERSATION_TYPE or not isinstance(urn, str):
            continue
        if not urn.startswith(_THREAD_URN):
            continue
        thread_id = urn.removeprefix(_THREAD_URN)
        categories = node.get("categories")
        participants = [
            p
            for p in (
                parse_participant(raw)
                for raw in node.get("conversationParticipants") or []
            )
            if p is not None
        ]
        last = node.get("lastActivityAt")
        unread = node.get("unreadCount")
        read = node.get("read")
        found[thread_id] = Conversation(
            thread_id=thread_id,
            categories=[c for c in categories if isinstance(c, str)]
            if isinstance(categories, list)
            else [],
            title=_text(node.get("title")),
            participants=participants,
            last_activity_at=last if isinstance(last, int) else None,
            read=read if isinstance(read, bool) else None,
            unread_count=unread if isinstance(unread, int) else None,
        )
    return found


def _attachment_url(kind: str, content: Any) -> str | None:
    if not isinstance(content, dict):
        return None
    if kind == "vectorImage":
        root = content.get("rootUrl")
        artifacts = [
            a
            for a in content.get("artifacts") or []
            if isinstance(a, dict)
            and isinstance(a.get("fileIdentifyingUrlPathSegment"), str)
        ]
        if isinstance(root, str) and artifacts:
            largest = max(artifacts, key=lambda a: a.get("width") or 0)
            return root + largest["fileIdentifyingUrlPathSegment"]
        return root if isinstance(root, str) else None
    for node in _nodes(content):
        for key in ("url", "downloadUrl"):
            value = node.get(key)
            if isinstance(value, str) and value.startswith("https://"):
                return value
    return None


_ATTACHMENT_KINDS = ("file", "vectorImage", "video", "audio", "externalMedia")


def parse_messages(payload: Any) -> dict[str, Message]:
    """Every message *payload* holds, by message id."""
    found: dict[str, Message] = {}
    for node in _nodes(payload):
        urn = node.get("backendUrn")
        thread = node.get("backendConversationUrn")
        delivered = node.get("deliveredAt")
        if (
            node.get("_type") != _MESSAGE_TYPE
            or not isinstance(urn, str)
            or not urn.startswith(_MESSAGE_URN)
            or not isinstance(thread, str)
            or not thread.startswith(_THREAD_URN)
            or not isinstance(delivered, int)
        ):
            continue
        attachments: list[str] = []
        for item in node.get("renderContent") or []:
            if not isinstance(item, dict):
                continue
            for kind in _ATTACHMENT_KINDS:
                url = _attachment_url(kind, item.get(kind))
                if url and url not in attachments:
                    attachments.append(url)
        found[urn.removeprefix(_MESSAGE_URN)] = Message(
            message_id=urn.removeprefix(_MESSAGE_URN),
            thread_id=thread.removeprefix(_THREAD_URN),
            delivered_at=delivered,
            sender=parse_participant(node.get("sender")),
            subject=_text(node.get("subject")),
            body=_text(node.get("body")),
            attachments=attachments,
        )
    return found


def folder_of(categories: list[str]) -> str:
    """The export's FOLDER for a conversation's categories."""
    for folder in ("SPAM", "ARCHIVE", "INBOX"):
        if folder in categories:
            return folder
    return ""


def export_date(delivered_at_ms: int) -> str:
    """The export's DATE: ``YYYY-MM-DD HH:MM:SS UTC``."""
    moment = datetime.fromtimestamp(delivered_at_ms / 1000, tz=UTC)
    return moment.strftime("%Y-%m-%d %H:%M:%S UTC")


def export_rows(
    conversation: Conversation | None, messages: list[Message]
) -> list[dict[str, str]]:
    """*messages* as messages.csv rows, newest first, as the export lists them.

    Recipients are the conversation's participants other than the sender.
    """
    participants = conversation.participants if conversation else []
    rows: list[dict[str, str]] = []
    for message in sorted(messages, key=lambda m: m.delivered_at, reverse=True):
        sender = message.sender
        others = [p for p in participants if sender is None or p.urn != sender.urn]
        rows.append(
            {
                "CONVERSATION ID": message.thread_id,
                "CONVERSATION TITLE": conversation.title if conversation else "",
                "FROM": sender.name if sender else "",
                "SENDER PROFILE URL": sender.url if sender else "",
                "TO": ",".join(p.name for p in others if p.name),
                "RECIPIENT PROFILE URLS": ",".join(p.url for p in others if p.url),
                "DATE": export_date(message.delivered_at),
                "SUBJECT": message.subject,
                "CONTENT": message.body,
                "FOLDER": folder_of(conversation.categories) if conversation else "",
                "ATTACHMENTS": ",".join(message.attachments),
                "IS MESSAGE DRAFT": "No",
                "IS CONVERSATION DRAFT": "No",
            }
        )
    return rows


def conversation_summary(conversation: Conversation) -> dict[str, Any]:
    """What the conversation list reports for one conversation."""
    return {
        "thread_id": conversation.thread_id,
        "folder": folder_of(conversation.categories),
        "categories": conversation.categories,
        "title": conversation.title,
        "participants": [
            {"name": p.name, "url": p.url} for p in conversation.participants
        ],
        "last_activity": export_date(conversation.last_activity_at)
        if conversation.last_activity_at is not None
        else None,
        "read": conversation.read,
        "unread_count": conversation.unread_count,
    }


# --- The passive listener -----------------------------------------------------


class MessagingPayloadRecorder:
    """Collect conversations and messages from the payloads the page fetches.

    Installed before a navigation, because the first payloads arrive with the
    page. Reads only responses to the page's own requests.
    """

    def __init__(self, page: Any):
        self._page = page
        self._pending: list[asyncio.Task[None]] = []
        self.conversations: dict[str, Conversation] = {}
        self.messages: dict[str, Message] = {}

    def install(self) -> None:
        self._page.on("response", self._handle_response)

    def remove(self) -> None:
        try:
            self._page.remove_listener("response", self._handle_response)
        except Exception:
            logger.debug("Failed to remove messaging payload recorder", exc_info=True)

    def _handle_response(self, response: Any) -> None:
        if not is_messaging_payload(response.url):
            return

        async def _read() -> None:
            try:
                body = await asyncio.wait_for(
                    response.body(), timeout=_BODY_READ_TIMEOUT_SECONDS
                )
                payload = json.loads(body)
            except Exception:
                return
            # A later payload describes a conversation's current state.
            self.conversations.update(parse_conversations(payload))
            self.messages.update(parse_messages(payload))

        self._pending.append(asyncio.create_task(_read()))

    async def settle(self) -> None:
        """Let reads in flight finish, briefly; cancel any that do not."""
        pending = [task for task in self._pending if not task.done()]
        self._pending = []
        if not pending:
            return
        _, late = await asyncio.wait(pending, timeout=_SETTLE_TIMEOUT_SECONDS)
        for task in late:
            task.cancel()
        if late:
            await asyncio.wait(late, timeout=1.0)

    def messages_of(self, thread_id: str) -> list[Message]:
        return [m for m in self.messages.values() if m.thread_id == thread_id]


# The conversation list is the leftmost scrolling list; on the list page a
# compose pane beside it can hold its own scrolling list of recipient
# suggestions. On a conversation page the message list is the largest
# scrolling region other than the conversation list. Nothing is clicked.
_SCROLL_REGIONS_JS = r"""
  const main = document.querySelector('main') || document.body;
  const scrolls = (el) => {
    const style = getComputedStyle(el);
    return (style.overflowY === 'auto' || style.overflowY === 'scroll') &&
      el.scrollHeight > el.clientHeight + 20;
  };
  const regions = [...main.querySelectorAll('*')].filter(scrolls);
  const lists = regions.filter((el) => el.querySelector('li'));
  lists.sort((a, b) => a.getBoundingClientRect().left - b.getBoundingClientRect().left ||
    b.querySelectorAll('li').length - a.querySelectorAll('li').length);
  const conversationList = lists[0] || null;
"""

_SCROLL_LIST_END_JS = (
    "() => {"
    + _SCROLL_REGIONS_JS
    + r"""
  if (!conversationList) return false;
  conversationList.scrollTop = conversationList.scrollHeight;
  return true;
}"""
)

_SCROLL_THREAD_TOP_JS = (
    "() => {"
    + _SCROLL_REGIONS_JS
    + r"""
  const area = (el) => el.clientWidth * el.clientHeight;
  const panes = regions
    .filter((el) => !conversationList ||
      (el !== conversationList && !el.contains(conversationList) && !conversationList.contains(el)))
    .sort((a, b) => area(b) - area(a));
  if (!panes.length) return false;
  panes[0].scrollTop = 0;
  return true;
}"""
)


class MessageArchiveReader:
    """Read the conversation list and whole conversations, without acting."""

    def __init__(self, session: PageSession, navigator: PageNavigator):
        self._session = session
        self._navigator = navigator

    async def list_conversations(
        self,
        *,
        limit: int = DEFAULT_CONVERSATION_LIMIT,
        guard: PagingGuard | None = None,
        tool_timeout: float | None = None,
    ) -> dict[str, Any]:
        """Read up to *limit* conversations, newest activity first.

        Returns ``{url, conversations: [...], pagination: {returned, loaded,
        scrolls, reason}, section_errors?}``. ``reason`` is ``limit``,
        ``complete`` (the list ended), ``scroll_cap``, ``time_budget``,
        ``budget`` or ``throttled``; the conversations read are returned
        whenever a walk stops early.
        """
        guard = guard or paging_guard()
        recorder = MessagingPayloadRecorder(self._session.page)
        recorder.install()
        try:
            await self._open(guard, CONVERSATION_LIST_URL, "/messaging/")
            throttled_before = throttle.throttled_count()
            await self._wait_for(lambda: bool(recorder.conversations), recorder)
            await self._guarded(guard, self._check_barriers(CONVERSATION_LIST_URL))
            reason, scrolls, errors = await self._walk(
                guard,
                recorder,
                CONVERSATION_LIST_URL,
                count=lambda: len(recorder.conversations),
                enough=lambda: len(recorder.conversations) >= limit,
                script=_SCROLL_LIST_END_JS,
                throttled_before=throttled_before,
                tool_timeout=tool_timeout,
            )
        finally:
            recorder.remove()
            await recorder.settle()
        ordered = sorted(
            recorder.conversations.values(),
            key=lambda c: c.last_activity_at or 0,
            reverse=True,
        )
        result: dict[str, Any] = {
            "url": CONVERSATION_LIST_URL,
            "conversations": [conversation_summary(c) for c in ordered[:limit]],
            "pagination": {
                "returned": min(len(ordered), limit),
                "loaded": len(ordered),
                "scrolls": scrolls,
                "reason": reason,
            },
        }
        if errors:
            result["section_errors"] = errors
        return result

    async def read_conversation(
        self,
        thread_id: str,
        *,
        guard: PagingGuard | None = None,
        tool_timeout: float | None = None,
    ) -> dict[str, Any]:
        """Read one conversation back to its first message.

        Returns ``{url, thread_id, conversation, rows: [...], pagination:
        {messages, scrolls, reason}, section_errors?}`` where ``rows`` are
        messages.csv rows, newest first. ``reason`` is ``complete`` when the
        first message was reached, else why the walk stopped (``scroll_cap``,
        ``time_budget``, ``budget`` or ``throttled``) with the newer messages
        read so far.
        """
        if not _THREAD_ID.fullmatch(thread_id):
            raise ValueError(f"Not a LinkedIn messaging thread id: {thread_id!r}")
        guard = guard or paging_guard()
        url = THREAD_URL.format(thread_id=quote(thread_id, safe="-_="))
        recorder = MessagingPayloadRecorder(self._session.page)
        recorder.install()
        try:
            await self._open(guard, url, None, thread_id=thread_id)
            throttled_before = throttle.throttled_count()
            await self._wait_for(
                lambda: bool(recorder.messages_of(thread_id)), recorder
            )
            await self._guarded(guard, self._check_barriers(url))
            reason, scrolls, errors = await self._walk(
                guard,
                recorder,
                url,
                count=lambda: len(recorder.messages_of(thread_id)),
                enough=lambda: False,
                script=_SCROLL_THREAD_TOP_JS,
                throttled_before=throttled_before,
                tool_timeout=tool_timeout,
            )
        finally:
            recorder.remove()
            await recorder.settle()
        conversation = recorder.conversations.get(thread_id)
        messages = recorder.messages_of(thread_id)
        result: dict[str, Any] = {
            "url": url,
            "thread_id": thread_id,
            "conversation": conversation_summary(conversation)
            if conversation
            else None,
            "rows": export_rows(conversation, messages),
            "pagination": {
                "messages": len(messages),
                "scrolls": scrolls,
                "reason": reason,
            },
        }
        if not messages:
            errors.setdefault(
                "messages",
                {
                    "error_type": "no_messages_seen",
                    "error_message": (
                        "The conversation opened, but LinkedIn loaded no "
                        "message for it within the wait."
                    ),
                },
            )
        if errors:
            result["section_errors"] = errors
        return result

    # --- shared steps -----------------------------------------------------

    async def _open(
        self,
        guard: PagingGuard,
        url: str,
        path_prefix: str | None,
        *,
        thread_id: str | None = None,
    ) -> None:
        await guard.before_load("page")
        await self._guarded(
            guard, self._navigator._navigate_to_page(url, allow_remember_me=False)
        )
        await self._guarded(guard, self._session.check_rate_limit())
        path = urlparse(self._session.page.url).path
        if thread_id is not None:
            match = re.fullmatch(r"/messaging/thread/([^/]+)/?", path)
            served = match is not None and unquote(match.group(1)) == thread_id
        else:
            served = path.startswith(path_prefix or "/")
        if not served:
            raise PageNotServedError(
                f"LinkedIn did not serve {urlparse(url).path} (it landed on "
                f"{path}). Nothing was read."
            )

    async def _wait_for(
        self, ready: Callable[[], bool], recorder: MessagingPayloadRecorder
    ) -> bool:
        deadline = self._session.monotonic() + _FIRST_PAYLOAD_TIMEOUT_SECONDS
        while self._session.monotonic() < deadline:
            await recorder.settle()
            if ready():
                return True
            await self._session.delay(_POLL_SECONDS)
        await recorder.settle()
        return ready()

    async def _walk(
        self,
        guard: PagingGuard,
        recorder: MessagingPayloadRecorder,
        url: str,
        *,
        count: Callable[[], int],
        enough: Callable[[], bool],
        script: str,
        throttled_before: int,
        tool_timeout: float | None,
    ) -> tuple[StopReason, int, dict[str, dict[str, Any]]]:
        """Scroll until *enough*, the end, or a limit; never retried."""
        started = self._session.monotonic()
        budget = None if tool_timeout is None else tool_timeout * _TIMEOUT_FRACTION
        errors: dict[str, dict[str, Any]] = {}
        scrolls = 0
        empty_batches = 0
        while True:
            if throttle.throttled_count() > throttled_before:
                guard.note_throttled(throttle.throttled_retry_after())
                errors["messages"] = rate_limited_section_error()
                return "throttled", scrolls, errors
            if enough():
                return "limit", scrolls, errors
            if count() == 0 or empty_batches >= _EMPTY_BATCHES_TO_FINISH:
                return "complete", scrolls, errors
            if scrolls >= MAX_SCROLLS_PER_CALL:
                return "scroll_cap", scrolls, errors
            if (
                budget is not None
                and self._session.monotonic()
                - started
                + SCROLL_GAP_SECONDS[1]
                + _BATCH_TIMEOUT_SECONDS
                > budget
            ):
                return "time_budget", scrolls, errors
            try:
                await guard.before_load("scroll")
            except PagingRefusedError as e:
                errors["messages"] = {
                    "error_type": "paging_budget",
                    "error_message": str(e),
                    "retry_after": e.retry_after,
                }
                return "budget", scrolls, errors
            scrolls += 1
            before = count()
            await self._interrupted(guard, url, self._session.run_on_linkedin(script))
            deadline = self._session.monotonic() + _BATCH_TIMEOUT_SECONDS
            while self._session.monotonic() < deadline:
                await self._session.delay(_POLL_SECONDS)
                await recorder.settle()
                if count() > before:
                    break
            await self._guarded(guard, self._check_barriers(url))
            empty_batches = empty_batches + 1 if count() <= before else 0

    async def _interrupted(self, guard: PagingGuard, url: str, step: Any) -> Any:
        """Await *step*; if it fails, first ask whether a challenge caused it."""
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
