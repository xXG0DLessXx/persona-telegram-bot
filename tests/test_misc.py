"""Persona loading, storage details, the ignore list and logging hygiene."""

from __future__ import annotations

import base64
import json
import logging
from datetime import timedelta
from pathlib import Path

import pytest
from PIL import Image, PngImagePlugin

from tgbot.logging_setup import JsonFormatter, RedactFilter
from tgbot.moderation import RateLimiter, parse_duration
from tgbot.persona import PersonaError, load_persona

from .conftest import make_settings

CARD = {
    "spec": "chara_card_v2",
    "data": {
        "name": "Luna",
        "description": "{{char}} is a night owl who adores {{user}}.",
        "personality": "dreamy",
        "scenario": "",
        "first_mes": "Hi {{user}}!",
        "mes_example": "",
        "nickname": "Lu",
    },
}


def test_persona_sources(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    settings = make_settings(database_path=data_dir / "bot.db")
    assert load_persona(settings, "TgName").name == "TgName"  # nothing configured
    assert (
        load_persona(make_settings(persona_prompt="You are kind.", persona_name="Kim")).description == "You are kind."
    )

    (data_dir / "persona.md").write_text("Nova studies the stars.")
    persona = load_persona(make_settings(database_path=data_dir / "bot.db", persona_name="Nova"), "NovaBot")
    assert (persona.name, persona.source, persona.names) == ("Nova", "persona.md", ["Nova", "NovaBot"])

    (data_dir / "luna.json").write_text(json.dumps(CARD))
    luna = load_persona(make_settings(database_path=data_dir / "bot.db", persona_file="luna.json"))
    assert luna.name == "Luna" and "Lu" in luna.names and luna.render(luna.greeting, "Sam") == "Hi Sam!"
    assert luna.description.endswith("dreamy")

    info = PngImagePlugin.PngInfo()
    info.add_text("chara", base64.b64encode(json.dumps(CARD).encode()).decode())
    Image.new("RGB", (4, 4)).save(data_dir / "card.png", pnginfo=info)
    assert load_persona(make_settings(database_path=data_dir / "bot.db", persona_file="card.png")).name == "Luna"
    with pytest.raises(PersonaError):
        load_persona(make_settings(persona_file=tmp_path / "missing.md"))


async def test_storage_retention_memories_and_chat_migration(db) -> None:
    for i in range(10):
        await db.add_message(-1, 0, "user", f"m{i}")
    await db.prune_conversation(-1, 0, keep=3)
    assert [r.content for r in await db.recent_messages(-1, 0, 10)] == ["m7", "m8", "m9"]
    for i in range(35):
        await db.add_memory(f"fact {i}", user_id=5, chat_id=None)
    await db.add_memory("group fact", user_id=None, chat_id=-1)
    mems = await db.memories_for([5], -1, limit=100)
    assert len(mems) == 31 and mems[0].content == "fact 5" and mems[-1].content == "group fact"
    await db.activate(-1, 0)
    await db.migrate_chat_id(-1, -1001)
    assert await db.load_activations() == {(-1001, 0)} and await db.count_messages(-1001, 0) == 3
    assert [m.content for m in await db.memories_for([], -1001)] == ["group fact"]


async def test_ignore_list_expiry(services) -> None:
    ignore = services.ignore_list
    await ignore.add(5, timedelta(seconds=-1), None)  # already expired
    assert not await ignore.is_ignored(5) and await services.db.load_ignored() == {}
    await ignore.add(6, parse_duration("1w"), "x")
    assert await ignore.is_ignored(6) and 6 in await services.db.load_ignored()
    with pytest.raises(ValueError):
        parse_duration("forever")


def test_rate_limiter_window() -> None:
    rl = RateLimiter(window=60)
    assert [rl.allow("k", 2, now=t) for t in (0, 1, 2, 61)] == [True, True, False, True]
    assert rl.allow("k", 0, now=3)  # 0 disables the limit


def test_logs_never_contain_the_token() -> None:
    record = logging.LogRecord("x", logging.INFO, "", 0, "GET https://api.telegram.org/bot%s/getMe", ("1:SECRETTOKEN",),
                               None)  # fmt: skip
    record.chat_id = 5
    RedactFilter(["1:SECRETTOKEN"]).filter(record)
    out = json.loads(JsonFormatter().format(record))
    assert "SECRETTOKEN" not in out["msg"] and out["chat_id"] == 5
