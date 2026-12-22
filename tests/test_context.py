from __future__ import annotations

import pytest

from tgbot.conversation.context import (
    GENERAL,
    ChatInfo,
    Placement,
    Trigger,
    build_system_prompt,
    decide_trigger,
    history_to_messages,
    mentions_name,
    resolve_placement,
    strip_mention,
)
from tgbot.conversation.service import clean_reply
from tgbot.persona import Persona
from tgbot.storage.db import Memory, StoredMessage


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        # Non-forum groups and private chats: one conversation, no thread.
        ({"is_forum": False, "thread_id": 77, "is_topic_message": False}, Placement(GENERAL, None)),
        # Forum, specific topic: separate history only when enabled; always answer in the topic.
        ({"is_forum": True, "thread_id": 5, "is_topic_message": True}, Placement(GENERAL, 5)),
        ({"is_forum": True, "thread_id": 5, "is_topic_message": True, "separate_topics": True}, Placement(5, 5)),
        # Forum General topic (Telegram may still report a thread id).
        ({"is_forum": True, "thread_id": 1, "is_topic_message": False, "separate_topics": True}, Placement(0, None)),
        # Reply to a message from the classic General area.
        (
            {"is_forum": True, "thread_id": 5, "is_topic_message": True, "separate_topics": True, "is_reply": True},
            Placement(0, None),
        ),
    ],
)
def test_resolve_placement(kwargs: dict, expected: Placement) -> None:
    base = {"separate_topics": False, "is_reply": False, "reply_thread_id": None}
    assert resolve_placement(**{**base, **kwargs}) == expected


def test_decide_trigger_priority() -> None:
    base = {
        "private": False, "activated": False, "reply_to_bot": False, "mentioned": False, "name_mentioned": False,
        "respond_to_name": False, "free_will_enabled": False, "free_will_probability": 0.1, "roll": 0.05,
    }  # fmt: skip
    assert decide_trigger(**base) is Trigger.NONE
    assert decide_trigger(**{**base, "private": True, "mentioned": True}) is Trigger.PRIVATE
    assert decide_trigger(**{**base, "activated": True, "reply_to_bot": True}) is Trigger.ACTIVATED
    assert decide_trigger(**{**base, "name_mentioned": True}) is Trigger.NONE
    assert decide_trigger(**{**base, "name_mentioned": True, "respond_to_name": True}) is Trigger.NAME
    assert decide_trigger(**{**base, "free_will_enabled": True}) is Trigger.FREE_WILL
    assert decide_trigger(**{**base, "free_will_enabled": True, "roll": 0.5}) is Trigger.NONE


def test_name_and_mention_helpers() -> None:
    assert mentions_name("hey nova, look", ["Nova"]) and not mentions_name("supernova", ["Nova"])
    assert strip_mention("@Persona_Bot what's up", "persona_bot") == "what's up"
    assert clean_reply("**Nova**: hi there", ["Nova"]) == "hi there"
    assert clean_reply("Nova (id 999): yo", ["Nova"]) == "yo"
    assert clean_reply("Novaria is a place", ["Nova"]) == "Novaria is a place"


def row(i: int, role: str, content: str, author: str | None = None, uid: int | None = None) -> StoredMessage:
    return StoredMessage(i, role, uid, author, content, None, "2026-01-01")


def test_history_window_budget_and_group_prefix() -> None:
    rows = [
        row(1, "assistant", "earlier reply"),
        row(2, "user", "a" * 50, "Alice", 7),
        row(3, "assistant", "b" * 50),
        row(4, "user", "hi", "Bob", 8),
    ]
    msgs = history_to_messages(rows, group=True, max_chars=10_000)
    assert [m.role for m in msgs] == ["user", "assistant", "user"]  # never starts with the bot
    assert msgs[-1].text == "Bob: hi"
    tight = history_to_messages(rows, group=True, max_chars=20)
    assert [m.text for m in tight] == ["Bob: hi"]
    assert history_to_messages([row(1, "user", "x", "A", 1)], group=False, max_chars=1)[0].text == "x"


def test_system_prompt_contents() -> None:
    persona = Persona(name="Nova", description="Loves stars. Talks to {{user}} warmly.", examples="Nova: hi!")
    rows = [row(1, "user", "hi", "Alice (@al)", 7)]
    memories = [Memory(3, 7, None, "Alice has a cat named Miso", "x")]
    private = build_system_prompt(
        persona, ChatInfo(private=True, partner_name="Alice", partner_id=7), rows=rows, summary="They met.",
        memories=memories, timezone="Europe/Berlin", free_will=False, memory_tool=True,
    )  # fmt: skip
    assert private.startswith("You are Nova.") and "Talks to Alice warmly" in private
    assert "private chat with Alice (id 7)" in private and "Earlier in this chat:\nThey met." in private
    assert "[3] Alice has a cat named Miso" in private and "remember tool" in private
    assert " AI" not in private and "assistant" not in private.lower()
    group = build_system_prompt(
        persona, ChatInfo(private=False, chat_title="Stargazers", topic_name="Memes"), rows=rows, summary=None,
        memories=[], timezone="Nowhere/Invalid", free_will=True, memory_tool=False,
    )  # fmt: skip
    assert 'group "Stargazers", topic "Memes"' in group and "Alice (@al) (id 7)" in group
    assert "Nobody spoke to you directly" in group and "remember" not in group
