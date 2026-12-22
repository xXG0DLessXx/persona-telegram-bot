"""Pure helpers: where a message belongs, whether to answer, and how history becomes model input."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..persona import Persona
from ..providers.base import Message
from ..storage.db import Memory, StoredMessage

GENERAL = 0  # thread id used for "no topic" / the General topic


@dataclass(frozen=True, slots=True)
class Placement:
    history_thread: int  # conversation key (0 = whole chat / General)
    send_thread: int | None  # message_thread_id to answer in


def resolve_placement(
    *,
    is_forum: bool,
    separate_topics: bool,
    thread_id: int | None,
    is_topic_message: bool,
    is_reply: bool,
    reply_thread_id: int | None,
) -> Placement:
    """Port of v1's topic logic. In forums the General topic has no thread id on replies and
    ``is_topic_message`` is False even when Telegram reports a numeric thread id."""
    if not is_forum:
        return Placement(GENERAL, None)
    in_general = not is_topic_message or (is_reply and reply_thread_id is None)
    send_thread = None if in_general else thread_id
    history_thread = GENERAL if (in_general or not separate_topics) else (thread_id or GENERAL)
    return Placement(history_thread, send_thread)


class Trigger(StrEnum):
    NONE = "none"
    PRIVATE = "private"
    ACTIVATED = "activated"
    REPLY = "reply"
    MENTION = "mention"
    NAME = "name"
    FREE_WILL = "free_will"


def decide_trigger(
    *,
    private: bool,
    activated: bool,
    reply_to_bot: bool,
    mentioned: bool,
    name_mentioned: bool,
    respond_to_name: bool,
    free_will_enabled: bool,
    free_will_probability: float,
    roll: float,
) -> Trigger:
    if private:
        return Trigger.PRIVATE
    if activated:
        return Trigger.ACTIVATED
    if reply_to_bot:
        return Trigger.REPLY
    if mentioned:
        return Trigger.MENTION
    if respond_to_name and name_mentioned:
        return Trigger.NAME
    if free_will_enabled and roll < free_will_probability:
        return Trigger.FREE_WILL
    return Trigger.NONE


def mentions_name(text: str, names: list[str]) -> bool:
    for name in names:
        name = name.strip()
        if len(name) < 2:
            continue
        if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.IGNORECASE):
            return True
    return False


def strip_mention(text: str, username: str | None) -> str:
    if not username:
        return text
    return re.sub(rf"\s*@{re.escape(username)}\b\s*", " ", text, flags=re.IGNORECASE).strip()


def history_to_messages(rows: list[StoredMessage], *, group: bool, max_chars: int) -> list[Message]:
    """Turn stored rows into model messages, newest kept within ``max_chars``; starts with a user turn."""
    rendered: list[Message] = []
    for row in rows:
        if row.role == "assistant":
            rendered.append(Message.assistant(row.content))
        else:
            text = f"{row.author}: {row.content}" if group and row.author else row.content
            rendered.append(Message.user(text))
    total = 0
    keep_from = len(rendered)
    for i in range(len(rendered) - 1, -1, -1):
        total += len(rendered[i].text)
        if total > max_chars and keep_from < len(rendered):
            break
        keep_from = i
    window = rendered[keep_from:]
    while window and window[0].role != "user":
        window.pop(0)
    return window


@dataclass(slots=True)
class ChatInfo:
    private: bool
    chat_title: str | None = None
    topic_name: str | None = None
    partner_name: str | None = None  # private chats
    partner_id: int | None = None


def _participants(rows: list[StoredMessage]) -> list[str]:
    seen: dict[int, str] = {}
    for row in rows:
        if row.role == "user" and row.user_id is not None and row.author:
            seen[row.user_id] = row.author
    return [f"{name} (id {uid})" for uid, name in seen.items()]


def now_text(timezone: str) -> str:
    try:
        tz = ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError):
        tz = ZoneInfo("UTC")
    return datetime.now(tz).strftime("%A, %Y-%m-%d %H:%M %Z")


def build_system_prompt(
    persona: Persona,
    chat: ChatInfo,
    *,
    rows: list[StoredMessage],
    summary: str | None,
    memories: list[Memory],
    timezone: str,
    free_will: bool,
    memory_tool: bool,
) -> str:
    user_name = chat.partner_name if chat.private else None
    sections: list[str] = []
    sections.append(persona.render(persona.description, user_name) or f"You are {persona.name}.")
    if persona.description and persona.name.lower() not in persona.description.lower():
        sections[0] = f"You are {persona.name}.\n\n{sections[0]}"
    if persona.scenario:
        sections.append(persona.render(persona.scenario, user_name))

    if chat.private:
        who = chat.partner_name or "someone"
        where = f"You're chatting on Telegram in a private chat with {who}"
        if chat.partner_id is not None:
            where += f" (id {chat.partner_id})"
        where += "."
    else:
        where = f'You\'re in the Telegram group "{chat.chat_title or "unnamed"}"'
        if chat.topic_name:
            where += f', topic "{chat.topic_name}"'
        where += ". Each message starts with the sender's name."
        people = _participants(rows)
        if people:
            where += " People here: " + ", ".join(people) + "."
    where += f" It is {now_text(timezone)}."
    sections.append(where)

    if summary:
        sections.append(f"Earlier in this chat:\n{summary}")
    if memories:
        lines = []
        for m in memories:
            tag = f"[{m.id}]"
            lines.append(f"- {tag} {m.content}")
        sections.append("Things you remember:\n" + "\n".join(lines))
        if memory_tool:
            sections.append("Use the remember tool to keep new lasting facts; forget_memory to drop wrong ones.")
    elif memory_tool:
        sections.append("Use the remember tool to keep lasting facts about people (names, likes, plans).")
    if persona.examples:
        sections.append("Examples of how you talk:\n" + persona.render(persona.examples, user_name))
    if persona.extra_instructions:
        sections.append(persona.render(persona.extra_instructions, user_name))
    if free_will:
        sections.append(
            "Nobody spoke to you directly just now. Join in only with a short, natural reaction to the latest messages."
        )
    return "\n\n".join(s for s in sections if s.strip())
