"""
LinkedIn invitation manager tools.

The two list tools are read-only: they never accept, ignore, withdraw or send
an invitation. withdraw_invitation is the one write, and withdraws exactly the
invitation it names, at most once per call.
"""

import logging
import time
from typing import Annotated, Any

from fastmcp import Context, FastMCP
from pydantic import Field

from linkedin_mcp_server.config.schema import DEFAULT_TOOL_TIMEOUT_SECONDS
from linkedin_mcp_server.core.pacing import PagingRefusedError, paging_guard
from linkedin_mcp_server.dependencies import get_ready_extractor, tool_errors
from linkedin_mcp_server.linkedin.identifiers import normalize_person_identifier
from linkedin_mcp_server.linkedin.invitations import (
    DEFAULT_INVITATION_LIMIT,
    MAX_INVITATION_LIMIT,
    InvitationDirection,
)

logger = logging.getLogger(__name__)


def register_invitation_tools(
    mcp: FastMCP, *, tool_timeout: float = DEFAULT_TOOL_TIMEOUT_SECONDS
) -> None:
    """Register the invitation manager tools."""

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

    @mcp.tool(
        timeout=tool_timeout,
        title="Withdraw Invitation",
        annotations={
            "readOnlyHint": False,
            "destructiveHint": True,
            "idempotentHint": False,
            "openWorldHint": True,
        },
        tags={"person", "invitations", "actions"},
    )
    @tool_errors
    async def withdraw_invitation(
        ctx: Context,
        profile_url: Annotated[str, Field(min_length=1, max_length=500)],
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """
        Withdraw one pending connection invitation you sent.

        A write: finds the member in your sent-invitations list (loading later
        pages as needed), clicks Withdraw, confirms LinkedIn's dialog, then
        reloads the list to verify the invitation is gone. One attempt per
        call and never retried: if anything after the click goes wrong, the
        call reports it and stops. LinkedIn may not let you invite the same
        member again for up to three weeks. At any LinkedIn warning, limit,
        CAPTCHA or checkpoint it stops without confirming.

        Args:
            ctx: FastMCP context for progress reporting
            profile_url: The member's profile, as a full URL
                (https://www.linkedin.com/in/slug/) or an /in/slug/ path or
                the bare slug. Scheme, www, query and trailing slash are
                ignored.
            dry_run: When true, find the invitation and its Withdraw control
                but click nothing (status dry_run). Default false.
        Returns:
            Dict with url (the sent list), profile_url (normalized), username,
            status, reason (on every status except withdrawn), confirmed
            (whether the confirmation was clicked) and, once the card was
            found, entry (its text, including when it was sent) and control.
            status is withdrawn (confirmed and verified gone), not_found (no
            pending sent invitation to that member), rate_limited (LinkedIn
            throttled or showed a limit warning), checkpoint (CAPTCHA,
            checkpoint, security or restriction page), error (anything else;
            see reason, and do not call again before checking the list when
            confirmed is true) or dry_run.
        """
        username = normalize_person_identifier(profile_url)
        guard = paging_guard()
        try:
            # Two list loads: one to find the card, one to verify it is gone.
            guard.preflight("page", count=2)
        except PagingRefusedError as e:
            return {
                "url": "https://www.linkedin.com/mynetwork/invitation-manager/sent/",
                "profile_url": f"https://www.linkedin.com/in/{username}/",
                "username": username,
                "confirmed": False,
                "status": "checkpoint" if guard.is_halted() else "rate_limited",
                "reason": f"{e} Nothing was opened on LinkedIn.",
            }
        started = time.monotonic()
        extractor = await get_ready_extractor(ctx, tool_name="withdraw_invitation")
        logger.info(
            "Withdrawing the sent invitation to %s (dry_run=%s)", username, dry_run
        )
        await ctx.report_progress(
            progress=0, total=100, message="Finding the sent invitation"
        )
        result = await extractor.withdraw_invitation(
            username,
            dry_run=dry_run,
            tool_timeout=max(0.0, tool_timeout - (time.monotonic() - started)),
        )
        await ctx.report_progress(progress=100, total=100, message="Complete")
        return result
