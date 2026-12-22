"""Telegram layer: Update -> turn translation, albums, rendering/fallbacks and commands."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from telegram import Chat, Message, MessageEntity, Update, User
from telegram.error import BadRequest, RetryAfter

from tgbot.conversation.service import ChatService
from tgbot.telegram import handlers
from tgbot.telegram.adapter import AlbumCollector, turn_from_messages
from tgbot.telegram.io import TelegramIO, render_markdown

from .conftest import BOT_ID, BOT_USERNAME

ALICE = User(7, "Alice", False, username="alice")
OWNER = User(1, "Owner", False)
BOT = User(BOT_ID, "Nova", True, username=BOT_USERNAME)


def msg(text: str = "hi", *, chat: Chat | None = None, user: User = ALICE, message_id: int = 10, **kw: Any) -> Message:
    return Message(message_id, datetime.now(UTC), chat or Chat(42, "private"), from_user=user, text=text, **kw)


def test_turn_from_group_message_with_mention_and_reply() -> None:
    group = Chat(-100, "supergroup", title="Stargazers")
    replied = msg("look at the moon", chat=group, user=BOT, message_id=5)
    text = f"@{BOT_USERNAME} wow"
    m = msg(text, chat=group, entities=(MessageEntity("mention", 0, len(BOT_USERNAME) + 1),), reply_to_message=replied)
    turn = turn_from_messages([m], BOT_USERNAME, BOT_ID)
    assert turn is not None
    assert turn.mentioned and turn.chat_type == "supergroup" and turn.speaker.display == "Alice (@alice)"
    assert turn.reply is not None and turn.reply.from_self and turn.reply.text == "look at the moon"
    other = msg("@someone_else hi", chat=group, entities=(MessageEntity("mention", 0, 13),))
    assert not turn_from_messages([other], BOT_USERNAME, BOT_ID).mentioned


async def test_album_collector_batches_messages() -> None:
    got: list[list[int]] = []

    async def handler(messages: list[Message]) -> None:
        got.append(sorted(m.message_id for m in messages))

    collector = AlbumCollector(handler, delay=0.05)
    for i in (3, 1, 2):
        collector.add(msg(f"p{i}", message_id=i, media_group_id="g1"))
    collector.add(msg("other", message_id=9, media_group_id="g2"))
    await asyncio.sleep(0.15)
    assert sorted(got) == [[1, 2, 3], [9]]
    await collector.close()


def test_render_markdown_uses_entities_and_splits() -> None:
    [(text, entities)] = render_markdown("**bold** and `code`")
    assert text == "bold and code" and [e.type for e in entities] == ["bold", "code"]
    chunks = render_markdown("word " * 2000)
    assert len(chunks) == 3 and all(len(c) <= 4096 for c, _ in chunks)


class FakeBot:
    def __init__(self, failures: list[Exception]) -> None:
        self.failures = failures
        self.calls: list[dict[str, Any]] = []

    async def send_message(self, **kwargs: Any) -> Any:
        self.calls.append(dict(kwargs))
        if self.failures:
            raise self.failures.pop(0)
        return SimpleNamespace(message_id=len(self.calls))


async def test_send_falls_back_to_general_plain_text_and_waits_on_flood() -> None:
    bot = FakeBot([RetryAfter(0), BadRequest("Message thread not found"), BadRequest("Can't parse entities")])
    sent = await TelegramIO(bot).send_text(42, "**hi**", thread_id=5, reply_to=3)  # type: ignore[arg-type]
    assert len(sent) == 1
    assert bot.calls[0]["message_thread_id"] == 5 and bot.calls[2]["message_thread_id"] is None
    assert "entities" in bot.calls[2] and "entities" not in bot.calls[3]
    with pytest.raises(BadRequest):
        await TelegramIO(FakeBot([BadRequest("chat not found")])).send_text(1, "x", markdown=False)  # type: ignore[arg-type]


def make_context(services, chat_service, args: list[str] | None = None) -> Any:
    app = SimpleNamespace(bot_data={"services": services, "chat": chat_service})
    return SimpleNamespace(application=app, args=args or [], bot=SimpleNamespace(first_name="Nova"))


def command_update(text: str, *, user: User = ALICE, chat: Chat | None = None) -> Update:
    return Update(1, message=msg(text, user=user, chat=chat))


async def test_owner_commands_are_owner_only_and_setsetting_persists(services) -> None:
    chat = ChatService(services)
    await handlers.cmd_setsetting(command_update("/setsetting"), make_context(services, chat, ["LLM_MODEL", "x"]))
    assert services.io.sent[-1].text == "Only the bot owner can do that."

    ctx = make_context(services, chat, ["GROUP_FREE_WILL_PROBABILITY", "0.3"])
    await handlers.cmd_setsetting(command_update("/setsetting", user=OWNER), ctx)
    assert services.settings.current.group_free_will_probability == 0.3
    assert (await services.db.load_settings())["GROUP_FREE_WILL_PROBABILITY"] == "0.3"
    for args, error in ((["BOT_TOKEN", "x"], "can't be changed"), (["ACTIVE_TOOLS", "bing"], "Unknown tools")):
        await handlers.cmd_setsetting(command_update("/s", user=OWNER), make_context(services, chat, args))
        assert error in services.io.sent[-1].text

    await handlers.cmd_viewsettings(command_update("/viewsettings", user=OWNER), make_context(services, chat))
    listing = services.io.sent[-1].text
    assert "BOT_TOKEN = (hidden)" in listing and "TEST-TOKEN" not in listing and "sk-test" not in listing

    await handlers.cmd_ignore(command_update("/ignore", user=OWNER), make_context(services, chat, ["7", "1h", "rude"]))
    assert await services.ignore_list.is_ignored(7)
    await handlers.cmd_help(command_update("/help"), make_context(services, chat))  # ignored users get nothing
    assert "Ignoring 7" in services.io.sent[-1].text


async def test_activate_needs_group_admin(services) -> None:
    group = Chat(-100, "supergroup", title="G")
    chat = ChatService(services)
    await handlers.cmd_activate(command_update("/activate", chat=group), make_context(services, chat))
    assert services.io.sent[-1].text == "Only group admins can do that." and services.activations == set()
    services.io.admins.add(ALICE.id)
    await handlers.cmd_activate(command_update("/activate", chat=group), make_context(services, chat))
    assert services.activations == {(-100, 0)} and await services.db.load_activations() == {(-100, 0)}
    await handlers.cmd_deactivate(command_update("/deactivate", chat=group), make_context(services, chat))
    assert services.activations == set()


async def test_newchat_and_memory_commands(services) -> None:
    chat = ChatService(services)
    await services.db.add_message(42, 0, "user", "hello", user_id=7)
    await services.db.add_memory("Likes tea", user_id=7, chat_id=None)
    other = await services.db.add_memory("Bob's secret", user_id=8, chat_id=None)
    await handlers.cmd_newchat(command_update("/newchat"), make_context(services, chat))
    assert await services.db.count_messages(42, 0) == 0 and services.io.sent[-1].text.startswith("Fresh start")
    await handlers.cmd_memories(command_update("/memories"), make_context(services, chat))
    assert "Likes tea" in services.io.sent[-1].text and "secret" not in services.io.sent[-1].text
    await handlers.cmd_forget(command_update("/forget"), make_context(services, chat, [str(other)]))
    assert services.io.sent[-1].text == "No such memory of yours."  # can't delete other people's memories
    await handlers.cmd_forget(command_update("/forget"), make_context(services, chat, ["all"]))
    assert await services.db.memories_for([7], None) == []
