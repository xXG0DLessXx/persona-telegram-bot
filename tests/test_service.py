"""End-to-end turns through ChatService with a fake provider, fake Telegram I/O and a real temp database."""

from __future__ import annotations

import asyncio
from datetime import timedelta

from tgbot.conversation import service as service_module
from tgbot.conversation.service import MODEL_DOWN_TEXT, NO_REPLY_TEXT, ChatService
from tgbot.conversation.summary import maybe_summarise
from tgbot.conversation.turn import ReplyInfo
from tgbot.media.extract import MediaResult
from tgbot.providers.base import ChatResponse, ImagePart, ProviderError, ToolCall, Usage

from .conftest import BOT_ID, FakeMedia, make_turn


async def settle(services) -> None:
    await asyncio.gather(*services.background, return_exceptions=True)


async def test_private_message_is_answered_and_remembered(services, chat) -> None:
    services.provider.responses = [ChatResponse(text="Hi Alice!", usage=Usage(30, 4), model="fake-model")]
    await chat.handle(make_turn("hello"))

    assert [(s.text, s.reply_to) for s in services.io.sent] == [("Hi Alice!", None)]
    request = services.provider.requests[0]
    assert request.messages[-1].text == "hello" and "private chat with Alice" in request.system
    rows = await services.db.recent_messages(42, 0, 10)
    assert [(r.role, r.content) for r in rows] == [("user", "hello"), ("assistant", "Hi Alice!")]
    stats = await services.db.get_stats()
    assert (stats["received"], stats["sent"], stats["llm_calls"], stats["input_tokens"]) == (1, 1, 1, 30)
    await settle(services)


async def test_group_listens_quietly_until_addressed(services, chat) -> None:
    await chat.handle(
        make_turn("anyone seen the eclipse?", chat_id=-100, chat_type="supergroup", user_id=8, name="Bob")
    )
    assert services.io.sent == [] and services.provider.requests == []

    await chat.handle(
        make_turn("@persona_bot did you?", chat_id=-100, chat_type="supergroup", mentioned=True, message_id=9)
    )
    request = services.provider.requests[0]
    assert [m.text for m in request.messages] == ["Bob: anyone seen the eclipse?", "Alice: did you?"]
    assert "Bob (id 8)" in request.system and request.tools == []  # tools are off by default
    assert services.io.sent[0].reply_to == 9  # quotes the message it answers in groups
    await settle(services)


async def test_reply_to_bot_and_media_are_included(services, chat) -> None:
    image = ImagePart(b"img", "image/jpeg")
    services.media = FakeMedia(MediaResult([image], ["[sticker 😂: shown as an image]"], ["[sticker 😂]"]))
    reply = ReplyInfo(message_id=3, from_self=True, author="Nova", text="look up!", thread_id=None)
    turn = make_turn("", chat_id=-100, chat_type="group", reply=reply)
    turn.media_messages = [object()]
    await ChatService(services, rng=lambda: 0.99).handle(turn)

    last = services.provider.requests[0].messages[-1]
    assert last.images == [image]
    assert last.text == 'Alice: (replying to you: "look up!")\n[sticker 😂: shown as an image]'
    stored = (await services.db.recent_messages(-100, 0, 5))[0]
    assert stored.content == '(replying to you: "look up!")\n[sticker 😂]'  # no image data in history
    await settle(services)


async def test_ignored_and_disallowed_users_get_nothing(services, chat) -> None:
    await services.ignore_list.add(7, timedelta(hours=1), "spam")
    await chat.handle(make_turn("hi"))
    services.settings.set("allowed_users", [123])
    await chat.handle(make_turn("hi", user_id=8))
    assert services.io.sent == [] and await services.db.count_messages(42, 0) == 0
    await chat.handle(make_turn("hi", user_id=1))  # owners are always allowed
    assert len(services.io.sent) == 1
    await settle(services)


async def test_free_will_reply_uses_short_context_and_no_tools(services) -> None:
    services.settings.set("group_free_will_enabled", True)
    services.settings.set("enable_tool_use", True)
    services.settings.set("group_free_will_context_messages", 2)
    chat = ChatService(services, rng=lambda: 0.0)
    for i in range(3):
        await services.db.add_message(-5, 0, "user", f"old {i}", user_id=8, author="Bob")
    await chat.handle(make_turn("stars are neat", chat_id=-5, chat_type="group"))
    request = services.provider.requests[0]
    assert request.tools == [] and "Nobody spoke to you directly" in request.system
    assert [m.text for m in request.messages] == ["Bob: old 2", "Alice: stars are neat"]
    await settle(services)


async def test_model_failure_and_empty_reply_messages(services, chat, monkeypatch) -> None:
    from tgbot.conversation import engine

    monkeypatch.setattr(engine, "PROVIDER_RETRY_DELAYS", ())
    services.provider.responses = [ProviderError("down", retryable=True)]
    await chat.handle(make_turn("hi"))
    services.provider.responses = [ChatResponse(text="")] * 3
    await chat.handle(make_turn("hi again"))
    assert [s.text for s in services.io.sent] == [MODEL_DOWN_TEXT, NO_REPLY_TEXT]
    await settle(services)


async def test_rate_limit_drops_and_warns_once(services, chat) -> None:
    services.settings.set("rate_limit_user_per_minute", 1)
    for _ in range(3):
        await chat.handle(make_turn("spam"))
    texts = [s.text for s in services.io.sent]
    assert texts == ["ok", service_module.SLOW_DOWN_TEXT]
    assert await services.db.count_messages(42, 0) == 4  # every message is still part of the history
    await settle(services)


async def test_tool_status_is_shown_then_removed(services, chat) -> None:
    services.settings.set("enable_tool_use", True)
    services.provider.responses = [
        ChatResponse(text="", tool_calls=[ToolCall("1", "remember", {"note": "Likes comets"})]),
        ChatResponse(text="Noted!"),
    ]
    await chat.handle(make_turn("I love comets"))
    assert services.io.sent[0].text.startswith("🛠️ remember") and services.io.deleted == [1001]
    memories = await services.db.memories_for([7], None)
    assert [m.content for m in memories] == ["Likes comets"]
    await chat.handle(make_turn("what do I like?"))
    assert "Likes comets" in services.provider.requests[-1].system
    await settle(services)


async def test_retry_replaces_the_last_reply(services, chat) -> None:
    services.provider.responses = [ChatResponse(text="first"), ChatResponse(text="second")]
    await chat.handle(make_turn("tell me a joke"))
    assert await chat.retry(make_turn("/retry"))
    assert services.io.deleted == [1001]
    rows = await services.db.recent_messages(42, 0, 10)
    assert [r.content for r in rows] == ["tell me a joke", "second"]
    assert services.provider.requests[-1].messages[-1].text == "tell me a joke"
    assert not await ChatService(services).retry(make_turn("/retry", chat_id=1))
    await settle(services)


async def test_summary_folds_old_messages(services) -> None:
    settings = services.settings.current.model_copy(update={"history_max_messages": 4})
    for i in range(30):
        await services.db.add_message(9, 0, "user" if i % 2 == 0 else "assistant", f"m{i}", author="Al")
    services.provider.responses = [ChatResponse(text="Al and Nova talked about m-things.")]
    assert await maybe_summarise(services.db, services.provider, settings, "Nova", 9, 0)
    summary, upto = await services.db.get_summary(9, 0)
    assert summary.startswith("Al and Nova") and upto == 26
    assert "Al: m0" in services.provider.requests[0].messages[0].text
    assert not await maybe_summarise(services.db, services.provider, settings, "Nova", 9, 0)


async def test_mention_only_and_bot_id(services, chat) -> None:
    await chat.handle(make_turn("@persona_bot", chat_id=-1, chat_type="group", mentioned=True))
    assert services.provider.requests[0].messages[-1].text == "Alice: (calls you)"
    assert services.bot_id == BOT_ID
    await settle(services)
