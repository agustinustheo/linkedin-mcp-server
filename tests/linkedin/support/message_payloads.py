"""Synthetic messaging payloads in the shape measured in November 2026.

Only structure is copied from LinkedIn: type names, field names and nesting of
messengerConversations and messengerMessages responses. Every value is made up.
"""

from __future__ import annotations

import zlib
from typing import Any

PROFILE = "urn:li:fsd_profile:ACoAAAself000000000000000000"


def text(value: str | None) -> dict[str, Any] | None:
    if value is None:
        return None
    return {
        "_type": "com.linkedin.pemberly.text.AttributedText",
        "_recipeType": "x",
        "attributes": [],
        "text": value,
    }


def member(slug: str, first: str, last: str) -> dict[str, Any]:
    urn = f"urn:li:fsd_profile:ACoAA{slug.upper():0<22}"
    return {
        "_type": "com.linkedin.messenger.MessagingParticipant",
        "_recipeType": "x",
        "backendUrn": f"urn:li:member:{zlib.crc32(slug.encode())}",
        "entityUrn": f"urn:li:msg_messagingParticipant:{urn}",
        "hostIdentityUrn": urn,
        "participantType": {
            "member": {
                "_type": "com.linkedin.messenger.MemberParticipantInfo",
                "firstName": text(first),
                "lastName": text(last),
                "headline": text(f"Headline of {first}"),
                "profileUrl": f"https://www.linkedin.com/in/{slug}",
                "distance": "DISTANCE_1",
            },
            "organization": None,
            "agent": None,
            "custom": None,
        },
    }


def company(slug: str, name: str) -> dict[str, Any]:
    urn = f"urn:li:fsd_company:{zlib.crc32(slug.encode())}"
    return {
        "_type": "com.linkedin.messenger.MessagingParticipant",
        "_recipeType": "x",
        "backendUrn": "urn:li:company:1",
        "entityUrn": f"urn:li:msg_messagingParticipant:{urn}",
        "hostIdentityUrn": urn,
        "participantType": {
            "member": None,
            "organization": {
                "_type": "com.linkedin.messenger.OrganizationParticipantInfo",
                "name": text(name),
                "pageUrl": f"https://www.linkedin.com/company/{slug}/",
            },
            "agent": None,
            "custom": None,
        },
    }


ME = member("me-self", "Self", "Member")


def conversation(
    thread_id: str,
    others: list[dict[str, Any]],
    *,
    categories: list[str] | None = None,
    last: int = 1_760_000_000_000,
    read: bool = True,
    title: str | None = None,
    messages: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "_type": "com.linkedin.messenger.Conversation",
        "_recipeType": "x",
        "backendUrn": f"urn:li:messagingThread:{thread_id}",
        "entityUrn": f"urn:li:msg_conversation:({PROFILE},{thread_id})",
        "conversationUrl": f"https://www.linkedin.com/messaging/thread/{thread_id}/",
        "categories": categories
        if categories is not None
        else ["INBOX", "PRIMARY_INBOX"],
        "conversationParticipants": [ME, *others],
        "creator": ME,
        "createdAt": last - 86_400_000,
        "lastActivityAt": last,
        "lastReadAt": last,
        "read": read,
        "unreadCount": 0 if read else 1,
        "groupChat": len(others) > 1,
        "title": title,
        "messages": {
            "_type": "com.linkedin.restli.common.CollectionResponse",
            "elements": messages or [],
        },
    }


def message(
    message_id: str,
    thread_id: str,
    sender: dict[str, Any],
    body: str,
    delivered: int,
    *,
    subject: str | None = None,
    render: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "_type": "com.linkedin.messenger.Message",
        "_recipeType": "x",
        "backendUrn": f"urn:li:messagingMessage:{message_id}",
        "entityUrn": f"urn:li:msg_message:({PROFILE},{message_id})",
        "backendConversationUrn": f"urn:li:messagingThread:{thread_id}",
        "body": text(body),
        "deliveredAt": delivered,
        "sender": sender,
        "actor": sender,
        "subject": subject,
        "renderContent": render or [],
        "reactionSummaries": [],
        "messageBodyRenderFormat": "DEFAULT",
    }


def conversations_payload(conversations: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "data": {
            "messengerConversationsBySyncToken": {
                "_type": "com.linkedin.restli.common.CollectionResponse",
                "elements": conversations,
            }
        }
    }


def messages_payload(messages: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "data": {
            "messengerMessagesBySyncToken": {
                "_type": "com.linkedin.restli.common.CollectionResponse",
                "elements": messages,
            }
        }
    }
