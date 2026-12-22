"""SQLite storage (aiosqlite, WAL). One database file per bot."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import aiosqlite

from .migrations import migrate, utcnow_text

log = logging.getLogger(__name__)

MAX_MEMORIES_PER_USER = 30


@dataclass(slots=True, frozen=True)
class StoredMessage:
    id: int
    role: str
    user_id: int | None
    author: str | None
    content: str
    tg_message_id: int | None
    created_at: str


@dataclass(slots=True, frozen=True)
class IgnoreEntry:
    until: datetime
    reason: str | None


@dataclass(slots=True, frozen=True)
class Memory:
    id: int
    user_id: int | None
    chat_id: int | None
    content: str
    created_at: str


def parse_timestamp(value: Any) -> datetime:
    dt = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _migrate_file(path: Path) -> int:
    conn = sqlite3.connect(path)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        return migrate(conn)
    finally:
        conn.close()


class Database:
    def __init__(self, conn: aiosqlite.Connection) -> None:
        self.conn = conn

    @classmethod
    async def open(cls, path: Path | str) -> Database:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        version = await asyncio.to_thread(_migrate_file, path)
        log.info("database ready", extra={"path": str(path), "schema_version": version})
        conn = await aiosqlite.connect(path)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode=WAL")
        await conn.execute("PRAGMA busy_timeout=5000")
        await conn.execute("PRAGMA synchronous=NORMAL")
        return cls(conn)

    async def close(self) -> None:
        await self.conn.close()

    async def _write(self, sql: str, params: tuple[Any, ...] = ()) -> aiosqlite.Cursor:
        cur = await self.conn.execute(sql, params)
        await self.conn.commit()
        return cur

    # --- runtime settings ------------------------------------------------------------------------
    async def load_settings(self) -> dict[str, str]:
        async with self.conn.execute("SELECT key, value FROM bot_settings") as cur:
            return {row["key"]: row["value"] for row in await cur.fetchall()}

    async def set_setting(self, key: str, value: str) -> None:
        await self._write("INSERT OR REPLACE INTO bot_settings (key, value) VALUES (?, ?)", (key, value))

    async def delete_setting(self, key: str) -> None:
        await self._write("DELETE FROM bot_settings WHERE key = ?", (key,))

    # --- ignore list -----------------------------------------------------------------------------
    async def load_ignored(self) -> dict[int, IgnoreEntry]:
        out: dict[int, IgnoreEntry] = {}
        async with self.conn.execute("SELECT user_id, ignored_until, reason FROM ignored_users") as cur:
            for row in await cur.fetchall():
                try:
                    out[row["user_id"]] = IgnoreEntry(parse_timestamp(row["ignored_until"]), row["reason"])
                except ValueError:
                    log.warning("skipping unreadable ignore entry for user %s", row["user_id"])
        return out

    async def add_ignored(self, user_id: int, until: datetime, reason: str | None) -> None:
        await self._write(
            "INSERT OR REPLACE INTO ignored_users (user_id, ignored_until, reason) VALUES (?, ?, ?)",
            (user_id, until.astimezone(UTC).isoformat(sep=" "), reason),
        )

    async def remove_ignored(self, user_id: int) -> None:
        await self._write("DELETE FROM ignored_users WHERE user_id = ?", (user_id,))

    # --- activations -----------------------------------------------------------------------------
    async def load_activations(self) -> set[tuple[int, int]]:
        async with self.conn.execute("SELECT chat_id, thread_id FROM activated_topics") as cur:
            return {(row["chat_id"], row["thread_id"]) for row in await cur.fetchall()}

    async def activate(self, chat_id: int, thread_id: int) -> None:
        await self._write(
            "INSERT OR IGNORE INTO activated_topics (chat_id, thread_id) VALUES (?, ?)", (chat_id, thread_id)
        )

    async def deactivate(self, chat_id: int, thread_id: int) -> None:
        await self._write("DELETE FROM activated_topics WHERE chat_id = ? AND thread_id = ?", (chat_id, thread_id))

    # --- forum topic names -----------------------------------------------------------------------
    async def set_topic_name(self, chat_id: int, thread_id: int, name: str) -> None:
        await self._write(
            "INSERT OR REPLACE INTO topic_names (chat_id, thread_id, name) VALUES (?, ?, ?)",
            (chat_id, thread_id, name),
        )

    async def get_topic_name(self, chat_id: int, thread_id: int) -> str | None:
        async with self.conn.execute(
            "SELECT name FROM topic_names WHERE chat_id = ? AND thread_id = ?", (chat_id, thread_id)
        ) as cur:
            row = await cur.fetchone()
        return row["name"] if row else None

    # --- conversation messages -------------------------------------------------------------------
    async def add_message(
        self,
        chat_id: int,
        thread_id: int,
        role: str,
        content: str,
        *,
        user_id: int | None = None,
        author: str | None = None,
        tg_message_id: int | None = None,
    ) -> int:
        cur = await self._write(
            "INSERT INTO messages (chat_id, thread_id, role, user_id, author, content, tg_message_id, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (chat_id, thread_id, role, user_id, author, content, tg_message_id, utcnow_text()),
        )
        return int(cur.lastrowid or 0)

    async def recent_messages(self, chat_id: int, thread_id: int, limit: int, after_id: int = 0) -> list[StoredMessage]:
        async with self.conn.execute(
            "SELECT id, role, user_id, author, content, tg_message_id, created_at FROM messages"
            " WHERE chat_id = ? AND thread_id = ? AND id > ? ORDER BY id DESC LIMIT ?",
            (chat_id, thread_id, after_id, limit),
        ) as cur:
            rows = await cur.fetchall()
        return [StoredMessage(**dict(row)) for row in reversed(rows)]

    async def messages_between(self, chat_id: int, thread_id: int, after_id: int, upto_id: int) -> list[StoredMessage]:
        async with self.conn.execute(
            "SELECT id, role, user_id, author, content, tg_message_id, created_at FROM messages"
            " WHERE chat_id = ? AND thread_id = ? AND id > ? AND id <= ? ORDER BY id",
            (chat_id, thread_id, after_id, upto_id),
        ) as cur:
            rows = await cur.fetchall()
        return [StoredMessage(**dict(row)) for row in rows]

    async def count_messages(self, chat_id: int, thread_id: int, after_id: int = 0) -> int:
        async with self.conn.execute(
            "SELECT COUNT(*) FROM messages WHERE chat_id = ? AND thread_id = ? AND id > ?",
            (chat_id, thread_id, after_id),
        ) as cur:
            row = await cur.fetchone()
        return int(row[0]) if row else 0

    async def delete_message(self, message_id: int) -> None:
        await self._write("DELETE FROM messages WHERE id = ?", (message_id,))

    async def update_message_tg_id(self, message_id: int, tg_message_id: int) -> None:
        await self._write("UPDATE messages SET tg_message_id = ? WHERE id = ?", (tg_message_id, message_id))

    async def clear_conversation(self, chat_id: int, thread_id: int) -> int:
        cur = await self.conn.execute("DELETE FROM messages WHERE chat_id = ? AND thread_id = ?", (chat_id, thread_id))
        await self.conn.execute("DELETE FROM summaries WHERE chat_id = ? AND thread_id = ?", (chat_id, thread_id))
        await self.conn.commit()
        return cur.rowcount

    async def prune_conversation(self, chat_id: int, thread_id: int, keep: int) -> None:
        await self._write(
            "DELETE FROM messages WHERE chat_id = ? AND thread_id = ? AND id <= ("
            " SELECT id FROM messages WHERE chat_id = ? AND thread_id = ? ORDER BY id DESC LIMIT 1 OFFSET ?)",
            (chat_id, thread_id, chat_id, thread_id, keep),
        )

    # --- summaries -------------------------------------------------------------------------------
    async def get_summary(self, chat_id: int, thread_id: int) -> tuple[str, int] | None:
        async with self.conn.execute(
            "SELECT summary, upto_message_id FROM summaries WHERE chat_id = ? AND thread_id = ?",
            (chat_id, thread_id),
        ) as cur:
            row = await cur.fetchone()
        return (row["summary"], row["upto_message_id"]) if row else None

    async def set_summary(self, chat_id: int, thread_id: int, summary: str, upto_message_id: int) -> None:
        await self._write(
            "INSERT OR REPLACE INTO summaries (chat_id, thread_id, summary, upto_message_id, updated_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (chat_id, thread_id, summary, upto_message_id, utcnow_text()),
        )

    # --- long-term memories ----------------------------------------------------------------------
    async def add_memory(self, content: str, *, user_id: int | None, chat_id: int | None) -> int:
        cur = await self.conn.execute(
            "INSERT INTO memories (user_id, chat_id, content, created_at) VALUES (?, ?, ?, ?)",
            (user_id, chat_id, content, utcnow_text()),
        )
        if user_id is not None:
            # Keep only the newest memories per person.
            await self.conn.execute(
                "DELETE FROM memories WHERE user_id = ? AND id NOT IN ("
                " SELECT id FROM memories WHERE user_id = ? ORDER BY id DESC LIMIT ?)",
                (user_id, user_id, MAX_MEMORIES_PER_USER),
            )
        await self.conn.commit()
        return int(cur.lastrowid or 0)

    async def memories_for(self, user_ids: list[int], chat_id: int | None, limit: int = 40) -> list[Memory]:
        clauses, params = [], []
        if user_ids:
            clauses.append(f"user_id IN ({','.join('?' * len(user_ids))})")
            params.extend(user_ids)
        if chat_id is not None:
            clauses.append("(user_id IS NULL AND chat_id = ?)")
            params.append(chat_id)
        if not clauses:
            return []
        async with self.conn.execute(
            f"SELECT id, user_id, chat_id, content, created_at FROM memories WHERE {' OR '.join(clauses)}"
            " ORDER BY id DESC LIMIT ?",
            (*params, limit),
        ) as cur:
            rows = await cur.fetchall()
        return [Memory(**dict(row)) for row in reversed(rows)]

    async def delete_memories(self, *, user_id: int, memory_id: int | None = None) -> int:
        if memory_id is None:
            cur = await self._write("DELETE FROM memories WHERE user_id = ?", (user_id,))
        else:
            cur = await self._write("DELETE FROM memories WHERE user_id = ? AND id = ?", (user_id, memory_id))
        return cur.rowcount

    async def delete_memory(self, memory_id: int) -> int:
        cur = await self._write("DELETE FROM memories WHERE id = ?", (memory_id,))
        return cur.rowcount

    # --- statistics ------------------------------------------------------------------------------
    async def log_message_stat(self, chat_id: int, chat_title: str | None, user_id: int, *, outgoing: bool) -> None:
        await self._write(
            "INSERT INTO message_stats (chat_id, chat_title, user_id, message_timestamp, is_outgoing)"
            " VALUES (?, ?, ?, ?, ?)",
            (chat_id, chat_title, user_id, utcnow_text(), outgoing),
        )

    async def log_llm_call(
        self,
        *,
        chat_id: int,
        user_id: int,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        tool_call: bool,
        duration_ms: int,
    ) -> None:
        await self._write(
            "INSERT INTO llm_stats (timestamp, chat_id, user_id, model_name, prompt_tokens, completion_tokens,"
            " total_tokens, was_tool_call, request_duration_ms, provider) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                utcnow_text(),
                chat_id,
                user_id,
                model,
                input_tokens,
                output_tokens,
                input_tokens + output_tokens,
                tool_call,
                duration_ms,
                provider,
            ),
        )

    async def _scalar(self, sql: str, params: tuple[Any, ...] = ()) -> Any:
        async with self.conn.execute(sql, params) as cur:
            row = await cur.fetchone()
        return row[0] if row else None

    async def get_stats(self, days: int = 30) -> dict[str, Any]:
        since = (datetime.now(UTC) - timedelta(days=days)).isoformat(sep=" ")
        received = await self._scalar(
            "SELECT COUNT(*) FROM message_stats WHERE message_timestamp >= ? AND is_outgoing = 0", (since,)
        )
        sent = await self._scalar(
            "SELECT COUNT(*) FROM message_stats WHERE message_timestamp >= ? AND is_outgoing = 1", (since,)
        )
        async with self.conn.execute(
            "SELECT chat_title, COUNT(*) AS n FROM message_stats WHERE message_timestamp >= ? AND chat_id < 0"
            " AND chat_title IS NOT NULL GROUP BY chat_id ORDER BY n DESC LIMIT 5",
            (since,),
        ) as cur:
            top = [(row["chat_title"], row["n"]) for row in await cur.fetchall()]
        async with self.conn.execute(
            "SELECT model_name, COUNT(*) AS n FROM llm_stats GROUP BY model_name ORDER BY n DESC LIMIT 1"
        ) as cur:
            most = await cur.fetchone()
        return {
            "unique_users": await self._scalar("SELECT COUNT(DISTINCT user_id) FROM message_stats") or 0,
            "groups": await self._scalar("SELECT COUNT(DISTINCT chat_id) FROM message_stats WHERE chat_id < 0") or 0,
            "received": received or 0,
            "sent": sent or 0,
            "top_groups": top,
            "llm_calls": await self._scalar("SELECT COUNT(*) FROM llm_stats") or 0,
            "llm_calls_period": await self._scalar("SELECT COUNT(*) FROM llm_stats WHERE timestamp >= ?", (since,))
            or 0,
            "tool_calls": await self._scalar("SELECT COUNT(*) FROM llm_stats WHERE was_tool_call = 1") or 0,
            "input_tokens": await self._scalar("SELECT COALESCE(SUM(prompt_tokens), 0) FROM llm_stats") or 0,
            "output_tokens": await self._scalar("SELECT COALESCE(SUM(completion_tokens), 0) FROM llm_stats") or 0,
            "last_model": await self._scalar("SELECT model_name FROM llm_stats ORDER BY stat_id DESC LIMIT 1"),
            "most_used_model": (most["model_name"], most["n"]) if most else None,
            "stored_messages": await self._scalar("SELECT COUNT(*) FROM messages") or 0,
            "memories": await self._scalar("SELECT COUNT(*) FROM memories") or 0,
        }

    # --- maintenance -----------------------------------------------------------------------------
    async def migrate_chat_id(self, old_chat_id: int, new_chat_id: int) -> None:
        """A group became a supergroup: move everything to the new chat id."""
        for table in ("messages", "summaries", "memories", "topic_names", "activated_topics"):
            await self.conn.execute(
                f"UPDATE OR IGNORE {table} SET chat_id = ? WHERE chat_id = ?", (new_chat_id, old_chat_id)
            )
        await self.conn.commit()
