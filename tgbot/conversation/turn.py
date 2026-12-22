"""A provider- and library-neutral description of an incoming message (or album)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass(slots=True)
class Speaker:
    id: int
    name: str
    username: str | None = None

    @property
    def display(self) -> str:
        return f"{self.name} (@{self.username})" if self.username else self.name


@dataclass(slots=True)
class ReplyInfo:
    message_id: int
    from_self: bool  # replying to one of the bot's messages
    author: str
    text: str
    thread_id: int | None
    is_service: bool = False
    message: Any = None  # the Telegram message, to read its media if needed


@dataclass(slots=True)
class IncomingTurn:
    chat_id: int
    chat_type: str  # private | group | supergroup
    chat_title: str | None
    is_forum: bool
    message_id: int
    thread_id: int | None
    is_topic_message: bool
    speaker: Speaker
    text: str
    date: datetime
    mentioned: bool = False
    reply: ReplyInfo | None = None
    placeholder: str | None = None  # e.g. "[photo]" for content without text
    media_messages: list[Any] = field(default_factory=list)

    @property
    def private(self) -> bool:
        return self.chat_type == "private"
