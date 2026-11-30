"""
Message history tools in the shape of LinkedIn's data export.

Read-only: these tools never send, reply, archive or delete. They read the
member's own conversations from the data LinkedIn's messaging page loads.
"""

import logging
import time
from typing import Annotated, Any

from fastmcp import Context, FastMCP
from pydantic import Field

from linkedin_mcp_server.config.schema import DEFAULT_TOOL_TIMEOUT_SECONDS
from linkedin_mcp_server.core.pacing import paging_guard
from linkedin_mcp_server.dependencies import get_ready_extractor, tool_errors
from linkedin_mcp_server.linkedin.message_archive import (
    DEFAULT_CONVERSATION_LIMIT,
    MAX_CONVERSATION_LIMIT,
)

logger = logging.getLogger(__name__)


def register_message_archive_tools(
    mcp: FastMCP, *, tool_timeout: float = DEFAULT_TOOL_TIMEOUT_SECONDS
) -> None:
    """Register the read-only message history tools."""

    @mcp.tool(
        timeout=tool_timeout,
        title="List Message Conversations",
        annotations={"readOnlyHint": True, "openWorldHint": True},
        tags={"messaging", "export"},
    )
    @tool_errors
    async def list_message_conversations(
        ctx: Context,
        limit: Annotated[
            int, Field(ge=1, le=MAX_CONVERSATION_LIMIT)
        ] = DEFAULT_CONVERSATION_LIMIT,
    ) -> dict[str, Any]:
        """
        List your messaging conversations without opening any of them.

        Read-only, and nothing is marked read: the list page opens no
        conversation. Use the thread_id of an entry with get_message_history.
        Entries with read=false are unread; opening one marks it read.
        The list loads in batches as it scrolls, paced several seconds apart
        and capped per call and per hour to keep the account safe.

        Args:
            ctx: FastMCP context for progress reporting
            limit: Conversations to return (1-500, default 100), newest
                activity first.
        Returns:
            Dict with url, conversations (thread_id, folder INBOX, ARCHIVE or
            SPAM, categories, title, participants with name and profile url,
            last_activity in UTC, read, unread_count) and pagination
            ({returned, loaded, scrolls, reason}). reason is complete (the list
            ended), limit, scroll_cap or time_budget (stopped early; ask for
            fewer or call later), budget (the paging budget ran out) or
            throttled (LinkedIn answered 429/999; wait before continuing).
        """
        paging_guard().preflight("page", count=1)
        started = time.monotonic()
        extractor = await get_ready_extractor(
            ctx, tool_name="list_message_conversations"
        )
        logger.info("Listing message conversations (limit=%d)", limit)
        return await extractor.list_message_conversations(
            limit=limit,
            tool_timeout=max(0.0, tool_timeout - (time.monotonic() - started)),
        )

    @mcp.tool(
        timeout=tool_timeout,
        title="Get Message History",
        annotations={"readOnlyHint": True, "openWorldHint": True},
        tags={"messaging", "export"},
    )
    @tool_errors
    async def get_message_history(
        ctx: Context,
        thread_id: Annotated[str, Field(min_length=8, max_length=200)],
    ) -> dict[str, Any]:
        """
        Read one whole conversation, back to its first message.

        Read-only: never sends, replies or archives. Opening a conversation
        marks it read, as opening it in a browser does, and LinkedIn may show
        the other side a seen receipt; check read in list_message_conversations
        first. Older messages load in batches as the conversation scrolls up,
        paced several seconds apart and capped per call and per hour.

        Args:
            ctx: FastMCP context for progress reporting
            thread_id: A thread_id from list_message_conversations.
        Returns:
            Dict with url, thread_id, conversation (as listed), rows (one per
            message, newest first, with the columns of LinkedIn's data export
            messages.csv: CONVERSATION ID, CONVERSATION TITLE, FROM, SENDER
            PROFILE URL, TO, RECIPIENT PROFILE URLS, DATE, SUBJECT, CONTENT,
            FOLDER, ATTACHMENTS, IS MESSAGE DRAFT, IS CONVERSATION DRAFT) and
            pagination ({messages, scrolls, reason}). reason is complete when
            the first message was reached; scroll_cap, time_budget, budget or
            throttled mean only the newer messages were read.
        """
        paging_guard().preflight("page", count=1)
        started = time.monotonic()
        extractor = await get_ready_extractor(ctx, tool_name="get_message_history")
        logger.info("Reading message history of one conversation")
        return await extractor.get_message_history(
            thread_id,
            tool_timeout=max(0.0, tool_timeout - (time.monotonic() - started)),
        )
