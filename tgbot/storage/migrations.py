"""Versioned, in-place schema migrations (``PRAGMA user_version``).

v1 databases exist in two layouts (both with user_version 0): an early one with only
``user_tokens``, ``conversation_histories``, ``activated_topics``, ``bot_settings`` and a later one that also
has ``ignored_users``, ``message_stats`` and ``llm_stats``. Migration 1 normalises both (and creates a fresh
DB); migration 2 adds the v2 tables and imports the readable text of old histories.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime

log = logging.getLogger(__name__)

LEGACY_IMPORT_PER_CONVERSATION = 50
# Histories bigger than this are almost entirely base64 images; parsing them could exceed the container's
# memory limit, so they are left in the legacy table.
LEGACY_MAX_ROW_BYTES = 64 * 1024 * 1024


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _run_script(conn: sqlite3.Connection, script: str) -> None:
    """Run ;-separated statements one by one. (``executescript`` would COMMIT our open transaction.)"""
    for statement in script.split(";"):
        lines = [ln for ln in statement.splitlines() if ln.strip() and not ln.strip().startswith("--")]
        if lines:
            conn.execute("\n".join(lines))


def migration_1_baseline(conn: sqlite3.Connection) -> None:
    """The complete v1 schema (as created by the last v1 bot.py)."""
    _run_script(
        conn,
        """
        CREATE TABLE IF NOT EXISTS user_tokens (
            user_id INTEGER PRIMARY KEY, auth_token TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS conversation_histories (
            chat_id INTEGER NOT NULL, thread_id INTEGER, history_json TEXT NOT NULL,
            last_updated TIMESTAMP NOT NULL, PRIMARY KEY (chat_id, thread_id));
        CREATE TABLE IF NOT EXISTS activated_topics (
            chat_id INTEGER NOT NULL, thread_id INTEGER, PRIMARY KEY (chat_id, thread_id));
        CREATE TABLE IF NOT EXISTS bot_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS ignored_users (
            user_id INTEGER PRIMARY KEY, ignored_until TIMESTAMP NOT NULL, reason TEXT);
        CREATE TABLE IF NOT EXISTS message_stats (
            stat_id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL, chat_title TEXT,
            user_id INTEGER NOT NULL, message_timestamp TIMESTAMP NOT NULL, is_outgoing BOOLEAN NOT NULL);
        CREATE TABLE IF NOT EXISTS llm_stats (
            stat_id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TIMESTAMP NOT NULL, chat_id INTEGER NOT NULL,
            user_id INTEGER NOT NULL, model_name TEXT NOT NULL, prompt_tokens INTEGER NOT NULL,
            completion_tokens INTEGER NOT NULL, total_tokens INTEGER NOT NULL, was_tool_call BOOLEAN NOT NULL,
            request_duration_ms INTEGER NOT NULL, is_premium BOOLEAN NOT NULL DEFAULT 0,
            fallback_used BOOLEAN NOT NULL DEFAULT 0);
        """,
    )
    cols = _columns(conn, "llm_stats")
    for col in ("is_premium", "fallback_used"):
        if col not in cols:
            conn.execute(f"ALTER TABLE llm_stats ADD COLUMN {col} BOOLEAN NOT NULL DEFAULT 0")


_SPEAKER_PREFIX = re.compile(r"^\[Person '(?P<name>.*?)' \(ID: (?P<uid>-?\d+)\)[^\]]*says:\]\s*", re.DOTALL)
_REPLY_PREFIX = re.compile(r"^\[Replying to (?P<who>.*?) which said: \"(?P<quote>.*?)\"\]\s*", re.DOTALL)


def parse_legacy_user_text(text: str) -> tuple[str, int | None, str]:
    """Split the v1 speaker prefix off a stored user turn. Returns (author, user_id, text)."""
    author, uid = "", None
    m = _SPEAKER_PREFIX.match(text)
    if m:
        author, uid = m.group("name"), int(m.group("uid"))
        text = text[m.end() :]
    r = _REPLY_PREFIX.match(text)
    if r:
        quote = r.group("quote").strip()
        if len(quote) > 200:
            quote = quote[:200] + "…"
        text = f'(replying to {r.group("who")}: "{quote}")\n' + text[r.end() :]
    return author, uid, text.strip()


def _import_legacy_histories(conn: sqlite3.Connection) -> int:
    """Copy the text of v1 histories into ``messages``. Images (base64) are left behind; the JSON is
    walked inside SQLite so huge rows are never loaded into Python."""
    if "conversation_histories" not in _tables(conn):
        return 0
    rows = conn.execute(
        """
        SELECT h.chat_id, COALESCE(h.thread_id, 0), CAST(j.key AS INTEGER),
               json_extract(j.value, '$.role'),
               CASE json_type(j.value, '$.content')
                 WHEN 'text' THEN json_extract(j.value, '$.content')
                 WHEN 'array' THEN (
                   SELECT group_concat(json_extract(p.value, '$.text'), char(10))
                   FROM json_each(j.value, '$.content') AS p
                   WHERE json_extract(p.value, '$.type') = 'text')
               END,
               h.last_updated
        FROM conversation_histories AS h, json_each(h.history_json) AS j
        WHERE length(h.history_json) <= ? AND json_valid(h.history_json)
          AND json_extract(j.value, '$.role') IN ('user', 'assistant')
        ORDER BY h.chat_id, COALESCE(h.thread_id, 0), CAST(j.key AS INTEGER)
        """,
        (LEGACY_MAX_ROW_BYTES,),
    ).fetchall()
    skipped = conn.execute(
        "SELECT COUNT(*) FROM conversation_histories WHERE length(history_json) > ?", (LEGACY_MAX_ROW_BYTES,)
    ).fetchone()[0]
    if skipped:
        log.warning("%d very large v1 histories were not imported (kept in the legacy table)", skipped)
    by_conv: dict[tuple[int, int], list[tuple[str, str, int | None, str, str]]] = {}
    for chat_id, thread_id, _idx, role, text, updated in rows:
        if not text or not str(text).strip():
            continue
        author, uid = "", None
        if role == "user":
            author, uid, text = parse_legacy_user_text(str(text))
            if not text:
                continue
        by_conv.setdefault((chat_id, thread_id), []).append((role, author, uid, str(text), str(updated)))
    count = 0
    for (chat_id, thread_id), entries in by_conv.items():
        for role, author, uid, text, updated in entries[-LEGACY_IMPORT_PER_CONVERSATION:]:
            conn.execute(
                "INSERT INTO messages (chat_id, thread_id, role, user_id, author, content, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (chat_id, thread_id, role, uid, author or None, text, updated),
            )
            count += 1
    return count


def migration_2_v2_schema(conn: sqlite3.Connection) -> None:
    _run_script(
        conn,
        """
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id INTEGER NOT NULL,
            thread_id INTEGER NOT NULL DEFAULT 0,
            role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
            user_id INTEGER,
            author TEXT,
            content TEXT NOT NULL,
            tg_message_id INTEGER,
            created_at TEXT NOT NULL
        );
        CREATE INDEX idx_messages_conv ON messages (chat_id, thread_id, id);

        CREATE TABLE summaries (
            chat_id INTEGER NOT NULL,
            thread_id INTEGER NOT NULL DEFAULT 0,
            summary TEXT NOT NULL,
            upto_message_id INTEGER NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (chat_id, thread_id)
        );

        CREATE TABLE memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            chat_id INTEGER,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX idx_memories_user ON memories (user_id);
        CREATE INDEX idx_memories_chat ON memories (chat_id);

        CREATE TABLE topic_names (
            chat_id INTEGER NOT NULL,
            thread_id INTEGER NOT NULL,
            name TEXT NOT NULL,
            PRIMARY KEY (chat_id, thread_id)
        );

        CREATE TABLE activated_topics_v2 (
            chat_id INTEGER NOT NULL,
            thread_id INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (chat_id, thread_id)
        );
        INSERT OR IGNORE INTO activated_topics_v2 (chat_id, thread_id)
            SELECT chat_id, COALESCE(thread_id, 0) FROM activated_topics;
        DROP TABLE activated_topics;
        ALTER TABLE activated_topics_v2 RENAME TO activated_topics;

        ALTER TABLE llm_stats ADD COLUMN provider TEXT;
        CREATE INDEX IF NOT EXISTS idx_message_stats_ts ON message_stats (message_timestamp);
        CREATE INDEX IF NOT EXISTS idx_llm_stats_ts ON llm_stats (timestamp);

        -- v1's login tokens of a discontinued service: the credentials are useless.
        DROP TABLE IF EXISTS user_tokens;
        """,
    )
    imported = _import_legacy_histories(conn)
    conn.execute("ALTER TABLE conversation_histories RENAME TO legacy_conversation_histories")
    if imported:
        log.info("imported %d text messages from v1 conversation histories", imported)


MIGRATIONS: list[Callable[[sqlite3.Connection], None]] = [
    migration_1_baseline,
    migration_2_v2_schema,
]
SCHEMA_VERSION = len(MIGRATIONS)


def migrate(conn: sqlite3.Connection) -> int:
    """Apply pending migrations; each one runs in its own transaction. Returns the new version."""
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version > SCHEMA_VERSION:
        raise RuntimeError(
            f"Database schema version {version} is newer than this bot ({SCHEMA_VERSION}). Update the bot."
        )
    previous_isolation = conn.isolation_level
    conn.isolation_level = None  # manual transaction control
    try:
        for number in range(version + 1, SCHEMA_VERSION + 1):
            log.info("applying database migration %d", number)
            conn.execute("BEGIN IMMEDIATE")
            try:
                MIGRATIONS[number - 1](conn)
                conn.execute(f"PRAGMA user_version = {number}")
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
    finally:
        conn.isolation_level = previous_isolation
    return SCHEMA_VERSION


def utcnow_text() -> str:
    """Timestamp format compatible with the rows v1 wrote (``str(datetime)`` with offset)."""
    return datetime.now(UTC).isoformat(sep=" ")
