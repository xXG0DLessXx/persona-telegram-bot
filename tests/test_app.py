"""Startup wiring and one message through the real Application, with Telegram and the model faked."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from telegram import Chat, Message, User
from telegram.ext import ExtBot

from tgbot import __main__ as cli
from tgbot.app import build_application, on_shutdown, on_startup
from tgbot.providers.base import ChatResponse
from tgbot.telegram import handlers

from .conftest import BOT_ID, BOT_USERNAME, FakeProvider, make_settings


async def test_startup_and_one_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict[str, Any]] = []

    async def get_me(self: ExtBot, *a: Any, **k: Any) -> User:
        return User(BOT_ID, "Nova", True, username=BOT_USERNAME)

    async def set_my_commands(self: ExtBot, *a: Any, **k: Any) -> bool:
        return True

    async def send_message(self: ExtBot, **kwargs: Any) -> Any:
        sent.append(kwargs)
        return SimpleNamespace(message_id=77)

    async def send_chat_action(self: ExtBot, *a: Any, **k: Any) -> bool:
        return True

    for name, fn in [("get_me", get_me), ("set_my_commands", set_my_commands), ("send_message", send_message),
                     ("send_chat_action", send_chat_action)]:  # fmt: skip
        monkeypatch.setattr(ExtBot, name, fn)
    provider = FakeProvider([ChatResponse(text="Hello **there**")])
    monkeypatch.setattr("tgbot.app.build_provider", lambda settings: provider)

    db_path = tmp_path / "data" / "bot_database.db"
    (tmp_path / "data").mkdir()
    conn = sqlite3.connect(db_path)  # a v1 setting survives and is applied at startup
    conn.execute("CREATE TABLE bot_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute("INSERT INTO bot_settings VALUES ('GROUP_FREE_WILL_PROBABILITY', '0.25')")
    conn.commit()
    conn.close()

    settings = make_settings(database_path=db_path, persona_name="Nova", heartbeat_file=tmp_path / "hb")
    app = build_application(settings)
    await on_startup(app)
    try:
        svc = app.bot_data["services"]
        assert svc.settings.current.group_free_will_probability == 0.25
        assert svc.persona.name == "Nova" and svc.bot_username == BOT_USERNAME

        message = Message(1, datetime.now(UTC), Chat(42, "private"), from_user=User(7, "Alice", False), text="hi")
        await handlers.process_messages(app, [message])
        assert sent[-1]["text"] == "Hello there" and sent[-1]["entities"][0].type == "bold"
        assert provider.requests[0].messages[-1].text == "hi"
    finally:
        await on_shutdown(app)
    assert cli.healthcheck(tmp_path / "hb") == 0
    assert cli.healthcheck(tmp_path / "missing") == 1
