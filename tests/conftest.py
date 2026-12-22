"""Shared fakes. Nothing here touches the network or a real Telegram bot."""

from __future__ import annotations

import contextlib
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from tgbot.config import Settings, SettingsHolder
from tgbot.conversation.engine import Engine
from tgbot.conversation.service import ChatService
from tgbot.conversation.turn import IncomingTurn, ReplyInfo, Speaker
from tgbot.media.extract import MediaResult
from tgbot.moderation import IgnoreList, RateLimiter
from tgbot.persona import Persona
from tgbot.providers.base import ChatRequest, ChatResponse, Usage
from tgbot.services import Services
from tgbot.storage.db import Database
from tgbot.tools import default_registry

os.environ.setdefault("PTB_TIMEDELTA", "1")  # opt in to timedelta retry_after (future PTB default)

BOT_ID = 999
BOT_USERNAME = "persona_bot"


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {"bot_token": "123456:TEST-TOKEN-NOT-REAL", "llm_api_key": "sk-test"}
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


class FakeProvider:
    """Returns queued responses and records every request."""

    name = "fake"
    model = "fake-model"
    supports_vision = True

    def __init__(self, responses: list[ChatResponse | Exception] | None = None) -> None:
        self.responses = list(responses or [])
        self.requests: list[ChatRequest] = []

    async def chat(self, request: ChatRequest) -> ChatResponse:
        self.requests.append(request)
        if not self.responses:
            return ChatResponse(text="ok", usage=Usage(10, 5), model=self.model)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def aclose(self) -> None:
        pass


@dataclass
class Sent:
    chat_id: int
    text: str
    thread_id: int | None
    reply_to: int | None


@dataclass
class FakeIO:
    sent: list[Sent] = field(default_factory=list)
    photos: list[tuple[int, bytes]] = field(default_factory=list)
    polls: list[tuple[int, str, list[str]]] = field(default_factory=list)
    deleted: list[int] = field(default_factory=list)
    members: dict[int, Any] = field(default_factory=dict)
    restricted: list[int] = field(default_factory=list)
    admins: set[int] = field(default_factory=set)
    _next_id: int = 1000

    async def send_text(self, chat_id: int, text: str, *, thread_id: int | None = None, reply_to: int | None = None,
                        markdown: bool = True) -> list[Any]:  # fmt: skip
        self.sent.append(Sent(chat_id, text, thread_id, reply_to))
        self._next_id += 1
        return [SimpleNamespace(message_id=self._next_id)]

    async def send_photo(self, chat_id: int, photo: bytes, *, thread_id: int | None = None, caption: str | None = None):
        self.photos.append((chat_id, photo))
        return SimpleNamespace(message_id=1)

    async def send_poll(self, chat_id: int, question: str, options: list[str], **kwargs: Any):
        self.polls.append((chat_id, question, options))
        return SimpleNamespace(message_id=2)

    async def delete_message(self, chat_id: int, message_id: int) -> bool:
        self.deleted.append(message_id)
        return True

    async def get_chat_member(self, chat_id: int, user_id: int) -> Any:
        return self.members[user_id]

    async def is_chat_admin(self, chat_id: int, user_id: int) -> bool:
        return user_id in self.admins

    async def restrict_member(self, chat_id: int, user_id: int, until: Any) -> None:
        self.restricted.append(user_id)

    async def download(self, file_id: str) -> bytes:
        return b""

    @contextlib.asynccontextmanager
    async def chat_action(self, chat_id: int, thread_id: int | None, action: str = "typing") -> AsyncIterator[None]:
        yield


class FakeMedia:
    def __init__(self, result: MediaResult | None = None) -> None:
        self.result = result or MediaResult()
        self.read_calls = 0

    async def read(self, message: Any) -> MediaResult:
        self.read_calls += 1
        return self.result


@pytest.fixture
async def db(tmp_path: Path) -> AsyncIterator[Database]:
    database = await Database.open(tmp_path / "bot.db")
    yield database
    await database.close()


@pytest.fixture
async def services(db: Database) -> AsyncIterator[Services]:
    provider = FakeProvider()
    registry = default_registry()
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    svc = Services(
        settings=SettingsHolder(make_settings(bot_owners="1")),
        db=db,
        provider=provider,
        engine=Engine(provider, registry),
        registry=registry,
        persona=Persona(name="Nova", description="Nova is a cheerful astronomer."),
        io=FakeIO(),  # type: ignore[arg-type]
        ignore_list=IgnoreList(db, {}),
        activations=set(),
        http=http,
        media=FakeMedia(),  # type: ignore[arg-type]
        bot_id=BOT_ID,
        bot_username=BOT_USERNAME,
        started_at=datetime.now(UTC),
        rate=RateLimiter(),
    )
    yield svc
    await http.aclose()


@pytest.fixture
def chat(services: Services) -> ChatService:
    return ChatService(services, rng=lambda: 0.99)


def make_turn(
    text: str = "hello",
    *,
    chat_id: int = 42,
    chat_type: str = "private",
    user_id: int = 7,
    name: str = "Alice",
    reply: ReplyInfo | None = None,
    mentioned: bool = False,
    thread_id: int | None = None,
    is_forum: bool = False,
    is_topic_message: bool = False,
    message_id: int = 500,
) -> IncomingTurn:
    return IncomingTurn(
        chat_id=chat_id,
        chat_type=chat_type,
        chat_title=None if chat_type == "private" else "Stargazers",
        is_forum=is_forum,
        message_id=message_id,
        thread_id=thread_id,
        is_topic_message=is_topic_message,
        speaker=Speaker(user_id, name),
        text=text,
        date=datetime.now(UTC),
        mentioned=mentioned,
        reply=reply,
    )
