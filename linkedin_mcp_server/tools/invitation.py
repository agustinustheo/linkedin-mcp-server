"""
LinkedIn invitation manager reading tools.

Read-only: these tools list invitations and never accept, ignore, withdraw or
send one.
"""

import logging
import time
from typing import Annotated, Any

from fastmcp import Context, FastMCP
from pydantic import Field

from linkedin_mcp_server.config.schema import DEFAULT_TOOL_TIMEOUT_SECONDS
from linkedin_mcp_server.core.pacing import paging_guard
from linkedin_mcp_server.dependencies import get_ready_extractor, tool_errors
from linkedin_mcp_server.linkedin.invitations import (
    DEFAULT_INVITATION_LIMIT,
    MAX_INVITATION_LIMIT,
    InvitationDirection,
)

logger = logging.getLogger(__name__)


def register_invitation_tools(
    mcp: FastMCP, *, tool_timeout: float = DEFAULT_TOOL_TIMEOUT_SECONDS
) -> None:
    """Register the read-only invitation manager tools."""

    async def _list(
        ctx: Context,
        direction: InvitationDirection,
        tool_name: str,
        offset: int,
        limit: int,
    ) -> dict[str, Any]:
        # Refused before the browser: a walk the guard will not allow must
        # cost LinkedIn nothing at all.
        paging_guard().preflight("page", count=1)
        started = time.monotonic()
        extractor = await get_ready_extractor(ctx, tool_name=tool_name)
        logger.info(
            "Listing %s invitations (offset=%d, limit=%d)", direction, offset, limit
        )
        await ctx.report_progress(
            progress=0, total=100, message=f"Loading {direction} invitations"
        )
        result = await extractor.get_invitations(
            direction,
            offset=offset,
            limit=limit,
            tool_timeout=max(0.0, tool_timeout - (time.monotonic() - started)),
        )
        await ctx.report_progress(progress=100, total=100, message="Complete")
        return result

    @mcp.tool(
        timeout=tool_timeout,
        title="Get Received Invitations",
        annotations={"readOnlyHint": True, "openWorldHint": True},
        tags={"person", "invitations"},
    )
    @tool_errors
    async def get_received_invitations(
        ctx: Context,
        offset: Annotated[int, Field(ge=0, le=1000)] = 0,
        limit: Annotated[
            int, Field(ge=1, le=MAX_INVITATION_LIMIT)
        ] = DEFAULT_INVITATION_LIMIT,
    ) -> dict[str, Any]:
        """
        List the pending connection invitations you have received.

        Read-only: never accepts or ignores an invitation. Before acting on
        an entry with connect_with_person, note that it SENDS an invitation
        when none is pending from that member, so only use it on members this
        list returned. Each entry has the
        sender's name, headline, mutual connections and note, when they wrote
        one. The list loads in batches as it scrolls, paced several seconds
        apart and capped per call and per hour to keep the account safe.

        Args:
            ctx: FastMCP context for progress reporting
            offset: How many invitations to skip, usually the previous call's
                pagination.next_offset (default 0). Every call reloads the list
                from its top, so one call with a larger limit costs LinkedIn
                far less than several chained offsets.
            limit: Invitations to return (1-100, default 50).
        Returns:
            Dict with url, sections (invitations -> raw text, one entry per
            invitation separated by a blank line, newest first as LinkedIn
            lists them), references (invitations -> one entry per invitation,
            in the same order, with the profile URL and name), and pagination
            ({offset, returned, loaded, next_offset, reason}). Continue with
            offset=pagination.next_offset until next_offset is null. reason is
            complete (the list ended), limit (more may follow), scroll_cap
            or time_budget (this call stopped early; continue from
            next_offset), depth_limit (offset is deeper than one call can
            load, about 300 sent or 600 received; next_offset is null), budget
            (the hourly or daily paging budget ran out; continue later),
            throttled (LinkedIn answered 429/999; wait before continuing) or
            error (a read failed mid-walk; the cards read are returned).
            Only invitations from or to members and pages are listed. The LLM
            should parse the raw text of each entry.
        """
        return await _list(ctx, "received", "get_received_invitations", offset, limit)

    @mcp.tool(
        timeout=tool_timeout,
        title="Get Sent Invitations",
        annotations={"readOnlyHint": True, "openWorldHint": True},
        tags={"person", "invitations"},
    )
    @tool_errors
    async def get_sent_invitations(
        ctx: Context,
        offset: Annotated[int, Field(ge=0, le=1000)] = 0,
        limit: Annotated[
            int, Field(ge=1, le=MAX_INVITATION_LIMIT)
        ] = DEFAULT_INVITATION_LIMIT,
    ) -> dict[str, Any]:
        """
        List the connection invitations you have sent that are still pending.

        Read-only: never withdraws or sends an invitation. Each entry has the
        recipient's name, headline, when it was sent, and the note, when one
        was written. The list loads in batches as it scrolls, paced several
        seconds apart and capped per call and per hour to keep the account
        safe.

        Args:
            ctx: FastMCP context for progress reporting
            offset: How many invitations to skip, usually the previous call's
                pagination.next_offset (default 0). Every call reloads the list
                from its top, so one call with a larger limit costs LinkedIn
                far less than several chained offsets.
            limit: Invitations to return (1-100, default 50).
        Returns:
            Dict with url, sections (invitations -> raw text, one entry per
            invitation separated by a blank line, newest first as LinkedIn
            lists them), references (invitations -> one entry per invitation,
            in the same order, with the profile URL and name), and pagination
            ({offset, returned, loaded, next_offset, reason}). Continue with
            offset=pagination.next_offset until next_offset is null. reason is
            complete (the list ended), limit (more may follow), scroll_cap
            or time_budget (this call stopped early; continue from
            next_offset), depth_limit (offset is deeper than one call can
            load, about 300 sent or 600 received; next_offset is null), budget
            (the hourly or daily paging budget ran out; continue later),
            throttled (LinkedIn answered 429/999; wait before continuing) or
            error (a read failed mid-walk; the cards read are returned).
            Only invitations from or to members and pages are listed. The LLM
            should parse the raw text of each entry.
        """
        return await _list(ctx, "sent", "get_sent_invitations", offset, limit)
