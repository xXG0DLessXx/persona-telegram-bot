"""v1 databases (both shapes found in the wild) migrate forward in place. All data here is synthetic."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from tgbot.storage.db import Database
from tgbot.storage.migrations import SCHEMA_VERSION, migrate, parse_legacy_user_text

EARLY_V1 = """
CREATE TABLE user_tokens (user_id INTEGER PRIMARY KEY, auth_token TEXT NOT NULL);
CREATE TABLE conversation_histories (chat_id INTEGER NOT NULL, thread_id INTEGER, history_json TEXT NOT NULL,
    last_updated TIMESTAMP NOT NULL, PRIMARY KEY (chat_id, thread_id));
CREATE TABLE activated_topics (chat_id INTEGER NOT NULL, thread_id INTEGER, PRIMARY KEY (chat_id, thread_id));
CREATE TABLE bot_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""
LATE_V1_EXTRA = """
CREATE TABLE ignored_users (user_id INTEGER PRIMARY KEY, ignored_until TIMESTAMP NOT NULL, reason TEXT);
CREATE TABLE message_stats (stat_id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL, chat_title TEXT,
    user_id INTEGER NOT NULL, message_timestamp TIMESTAMP NOT NULL, is_outgoing BOOLEAN NOT NULL);
CREATE TABLE llm_stats (stat_id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TIMESTAMP NOT NULL,
    chat_id INTEGER NOT NULL, user_id INTEGER NOT NULL, model_name TEXT NOT NULL, prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL, total_tokens INTEGER NOT NULL, was_tool_call BOOLEAN NOT NULL,
    request_duration_ms INTEGER NOT NULL, is_premium BOOLEAN NOT NULL DEFAULT 0,
    fallback_used BOOLEAN NOT NULL DEFAULT 0);
"""

HISTORY = [
    {
        "role": "user",
        "content": "[Person 'Alice (@alice)' (ID: 7) on Telegram in a private chat says:]\nhi there",
    },
    {"role": "assistant", "content": "Hello Alice!"},
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "[Person 'Alice (@alice)' (ID: 7) on Telegram in a private chat says:]\nlook"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 5000}},
        ],
    },
    {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function"}]},
    {"role": "tool", "tool_call_id": "c1", "content": "{}"},
    {"role": "assistant", "content": "Nice picture."},
]


def make_v1(path: Path, *, late: bool) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(EARLY_V1 + (LATE_V1_EXTRA if late else ""))
    conn.execute("INSERT INTO user_tokens VALUES (7, 'shapes-token')")
    conn.execute(
        "INSERT INTO conversation_histories VALUES (42, NULL, ?, '2025-08-23 10:00:00.000000')", (json.dumps(HISTORY),)
    )
    conn.execute("INSERT INTO conversation_histories VALUES (-100, 5, 'not json', '2025-08-23 10:00:00')")
    conn.execute("INSERT INTO activated_topics VALUES (-100, NULL)")
    conn.execute("INSERT INTO activated_topics VALUES (-100, 5)")
    conn.execute("INSERT INTO bot_settings VALUES ('GROUP_FREE_WILL_PROBABILITY', '0.2')")
    conn.execute("INSERT INTO bot_settings VALUES ('PERCHANCE_USER_KEY', 'old')")
    if late:
        conn.execute("INSERT INTO ignored_users VALUES (55, '2999-01-01 00:00:00+00:00', 'spam')")
        conn.execute("INSERT INTO message_stats VALUES (NULL, -100, 'Group', 7, '2025-08-23 10:00:00+00:00', 0)")
        conn.execute(
            "INSERT INTO llm_stats VALUES (NULL, '2025-08-23 10:00:00+00:00', 42, 7, 'shapesinc/x', 10, 5, 15, 0,"
            " 900, 0, 0)"
        )
    conn.commit()
    conn.close()


@pytest.mark.parametrize("late", [False, True], ids=["early-v1", "late-v1"])
async def test_v1_database_migrates_in_place(tmp_path: Path, late: bool) -> None:
    path = tmp_path / "bot_database.db"
    make_v1(path, late=late)

    db = await Database.open(path)
    try:
        assert await db.load_settings() == {"GROUP_FREE_WILL_PROBABILITY": "0.2", "PERCHANCE_USER_KEY": "old"}
        assert await db.load_activations() == {(-100, 0), (-100, 5)}
        rows = await db.recent_messages(42, 0, 50)
        assert [(r.role, r.content) for r in rows] == [
            ("user", "hi there"),
            ("assistant", "Hello Alice!"),
            ("user", "look"),
            ("assistant", "Nice picture."),
        ]
        assert rows[0].author == "Alice (@alice)" and rows[0].user_id == 7
        ignored = await db.load_ignored()
        stats = await db.get_stats()
        if late:
            assert ignored[55].reason == "spam"
            assert stats["unique_users"] == 1 and stats["llm_calls"] == 1
        else:
            assert ignored == {} and stats["llm_calls"] == 0
        # The new code writes into the migrated tables.
        await db.log_llm_call(chat_id=1, user_id=2, provider="openai", model="m", input_tokens=1, output_tokens=2,
                              tool_call=False, duration_ms=3)  # fmt: skip
    finally:
        await db.close()

    conn = sqlite3.connect(path)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "user_tokens" not in tables  # dead Shapes credentials are removed
    assert "legacy_conversation_histories" in tables and "conversation_histories" not in tables
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    # Running again is a no-op.
    assert migrate(conn) == SCHEMA_VERSION
    assert conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 4
    conn.close()


def test_fresh_database_and_failed_migration_rolls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tgbot.storage import migrations

    conn = sqlite3.connect(tmp_path / "new.db")

    def broken(c: sqlite3.Connection) -> None:
        c.execute("CREATE TABLE half_done (x)")
        raise RuntimeError("boom")

    monkeypatch.setattr(migrations, "MIGRATIONS", [migrations.migration_1_baseline, broken])
    monkeypatch.setattr(migrations, "SCHEMA_VERSION", 2)
    with pytest.raises(RuntimeError):
        migrations.migrate(conn)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "half_done" not in tables and "bot_settings" in tables
    conn.close()


def test_newer_schema_is_refused(tmp_path: Path) -> None:
    conn = sqlite3.connect(tmp_path / "future.db")
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    with pytest.raises(RuntimeError, match="newer"):
        migrate(conn)
    conn.close()


def test_parse_legacy_user_text_with_reply() -> None:
    text = (
        "[Person 'Bob' (ID: 3) on Telegram in group 'G' in the general chat area says:]\n"
        '[Replying to your previous message which said: "hey"]\nwhat?'
    )
    assert parse_legacy_user_text(text) == ("Bob", 3, '(replying to your previous message: "hey")\nwhat?')
