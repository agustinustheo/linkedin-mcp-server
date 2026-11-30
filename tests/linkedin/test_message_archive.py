"""Parsing messaging payloads into messages.csv rows."""

from __future__ import annotations

from linkedin_mcp_server.linkedin.message_archive import (
    EXPORT_COLUMNS,
    export_date,
    export_rows,
    folder_of,
    is_messaging_payload,
    parse_conversations,
    parse_messages,
)
from .support.message_payloads import (
    ME,
    company,
    conversation,
    conversations_payload,
    member,
    message,
    messages_payload,
)

THREAD = "2-ZmFrZVRocmVhZElkMDAwMDAwMDAwMDAwMDAwMDA=="
ADA = member("ada-l", "Ada", "Lovelace")
ALAN = member("alan-t", "Alan", "Turing")


def test_only_the_pages_own_conversation_and_message_queries_are_read():
    base = "https://www.linkedin.com/voyager/api/voyagerMessagingGraphQL/graphql"
    assert is_messaging_payload(
        base + "?queryId=messengerConversations.abc&variables=()"
    )
    assert is_messaging_payload(base + "?queryId=messengerMessages.def&variables=()")
    assert not is_messaging_payload(base + "?queryId=messengerSeenReceipts.x")
    assert not is_messaging_payload(base + "?queryId=messengerMailboxCounts.x")
    assert not is_messaging_payload(
        "https://evil.example/voyager/api/voyagerMessagingGraphQL/graphql"
        "?queryId=messengerMessages.def"
    )


def test_a_conversation_keeps_its_thread_id_folder_and_people():
    payload = conversations_payload(
        [conversation(THREAD, [ADA], categories=["ARCHIVE", "INMAIL"], read=False)]
    )

    found = parse_conversations(payload)[THREAD]

    assert found.categories == ["ARCHIVE", "INMAIL"]
    assert [(p.name, p.url) for p in found.participants] == [
        ("Self Member", "https://www.linkedin.com/in/me-self"),
        ("Ada Lovelace", "https://www.linkedin.com/in/ada-l"),
    ]
    assert found.read is False
    assert found.unread_count == 1


def test_messages_nested_in_a_conversation_are_found():
    nested = message("m1", THREAD, ADA, "hello", 1_700_000_000_123)
    payload = conversations_payload([conversation(THREAD, [ADA], messages=[nested])])

    assert list(parse_messages(payload)) == ["m1"]


def test_rows_follow_the_export_newest_first_with_recipients_and_utc_seconds():
    convo = parse_conversations(
        conversations_payload([conversation(THREAD, [ADA, ALAN], title="Engines")])
    )[THREAD]
    messages = parse_messages(
        messages_payload(
            [
                message("m1", THREAD, ME, "first", 1_700_000_000_999, subject="Hi"),
                message("m2", THREAD, ADA, "second", 1_700_000_100_000),
            ]
        )
    )

    rows = export_rows(convo, list(messages.values()))

    assert [list(row) for row in rows] == [list(EXPORT_COLUMNS)] * 2
    assert [row["CONTENT"] for row in rows] == ["second", "first"]
    newest, oldest = rows
    assert newest["FROM"] == "Ada Lovelace"
    assert newest["SENDER PROFILE URL"] == "https://www.linkedin.com/in/ada-l"
    assert newest["TO"] == "Self Member,Alan Turing"
    assert newest["RECIPIENT PROFILE URLS"] == (
        "https://www.linkedin.com/in/me-self,https://www.linkedin.com/in/alan-t"
    )
    assert oldest["DATE"] == "2023-11-14 22:13:20 UTC"
    assert oldest["SUBJECT"] == "Hi"
    assert oldest["CONVERSATION ID"] == THREAD
    assert oldest["CONVERSATION TITLE"] == "Engines"
    assert oldest["FOLDER"] == "INBOX"
    assert oldest["IS MESSAGE DRAFT"] == oldest["IS CONVERSATION DRAFT"] == "No"


def test_a_company_sender_has_a_name_and_no_profile_url_as_in_the_export():
    acme = company("acme", "Acme Corp")
    convo = parse_conversations(conversations_payload([conversation(THREAD, [acme])]))[
        THREAD
    ]
    messages = parse_messages(
        messages_payload([message("m1", THREAD, acme, "offer", 1_700_000_000_000)])
    )

    (row,) = export_rows(convo, list(messages.values()))

    assert row["FROM"] == "Acme Corp"
    assert row["SENDER PROFILE URL"] == ""
    assert row["TO"] == "Self Member"


def test_attachments_are_listed_as_links():
    render = [
        {
            "file": {
                "_type": "com.linkedin.messenger.File",
                "name": "deck.pdf",
                "url": "https://www.linkedin.com/dms/prv/vid/v2/abc/messaging-attachmentFile/x/0/1?e=1",
            }
        },
        {
            "vectorImage": {
                "rootUrl": "https://media.licdn.com/dms/image/v2/abc/",
                "artifacts": [
                    {"width": 100, "fileIdentifyingUrlPathSegment": "small"},
                    {"width": 800, "fileIdentifyingUrlPathSegment": "large"},
                ],
            }
        },
        {"messageAdRenderContent": {"url": "https://ads.example/"}},
    ]
    messages = parse_messages(
        messages_payload(
            [message("m1", THREAD, ADA, "", 1_700_000_000_000, render=render)]
        )
    )

    assert messages["m1"].attachments == [
        "https://www.linkedin.com/dms/prv/vid/v2/abc/messaging-attachmentFile/x/0/1?e=1",
        "https://media.licdn.com/dms/image/v2/abc/large",
    ]


def test_folders_and_dates():
    assert folder_of(["INBOX", "PRIMARY_INBOX"]) == "INBOX"
    assert folder_of(["ARCHIVE", "INMAIL"]) == "ARCHIVE"
    assert folder_of(["SPAM", "INBOX"]) == "SPAM"
    assert folder_of([]) == ""
    assert export_date(0) == "1970-01-01 00:00:00 UTC"


def test_malformed_nodes_are_skipped():
    payload = {
        "x": [
            {"_type": "com.linkedin.messenger.Message", "backendUrn": 5},
            {
                "_type": "com.linkedin.messenger.Conversation",
                "backendUrn": "urn:li:x:1",
            },
            {**message("m1", THREAD, ADA, "no sender", 1), "sender": None},
        ]
    }

    assert parse_conversations(payload) == {}
    messages = parse_messages(payload)
    assert list(messages) == ["m1"]
    (row,) = export_rows(None, list(messages.values()))
    assert row["FROM"] == "" and row["FOLDER"] == ""
