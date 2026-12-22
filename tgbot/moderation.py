"""Ignore list (cached), access rules, duration parsing and rate limiting."""

from __future__ import annotations

import re
import time
from collections import deque
from datetime import UTC, datetime, timedelta

from .config import Settings
from .storage.db import Database, IgnoreEntry

_DURATION = re.compile(r"^(\d+)\s*([smhdw])$")
_UNITS = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days", "w": "weeks"}


def parse_duration(text: str) -> timedelta:
    """'30m', '2h', '1d', '1w' -> timedelta."""
    m = _DURATION.match(text.strip().lower())
    if not m:
        raise ValueError("Use a duration like 30m, 2h, 1d or 1w.")
    value = int(m.group(1))
    if value <= 0:
        raise ValueError("Duration must be positive.")
    return timedelta(**{_UNITS[m.group(2)]: value})


def format_remaining(delta: timedelta) -> str:
    seconds = max(0, int(delta.total_seconds()))
    days, rest = divmod(seconds, 86400)
    hours, rest = divmod(rest, 3600)
    minutes = rest // 60
    if days:
        return f"{days}d {hours}h"
    if hours:
        return f"{hours}h {minutes}m"
    return f"{minutes}m"


def is_allowed(settings: Settings, user_id: int, chat_id: int) -> bool:
    if settings.is_owner(user_id):
        return True
    if not settings.allowed_users and not settings.allowed_chats:
        return True
    return user_id in settings.allowed_users or chat_id in settings.allowed_chats


class IgnoreList:
    def __init__(self, db: Database, entries: dict[int, IgnoreEntry]) -> None:
        self.db = db
        self.entries = entries

    @classmethod
    async def load(cls, db: Database) -> IgnoreList:
        return cls(db, await db.load_ignored())

    async def is_ignored(self, user_id: int) -> bool:
        entry = self.entries.get(user_id)
        if entry is None:
            return False
        if datetime.now(UTC) >= entry.until:
            await self.remove(user_id)
            return False
        return True

    async def add(self, user_id: int, duration: timedelta, reason: str | None) -> datetime:
        until = datetime.now(UTC) + duration
        self.entries[user_id] = IgnoreEntry(until, reason)
        await self.db.add_ignored(user_id, until, reason)
        return until

    async def remove(self, user_id: int) -> bool:
        existed = self.entries.pop(user_id, None) is not None
        await self.db.remove_ignored(user_id)
        return existed

    async def active(self) -> dict[int, IgnoreEntry]:
        now = datetime.now(UTC)
        for uid in [uid for uid, e in self.entries.items() if now >= e.until]:
            await self.remove(uid)
        return dict(self.entries)


class RateLimiter:
    """Sliding one-minute window per key. A limit of 0 disables the check."""

    def __init__(self, window: float = 60.0) -> None:
        self.window = window
        self._events: dict[object, deque[float]] = {}

    def allow(self, key: object, limit: int, now: float | None = None) -> bool:
        if limit <= 0:
            return True
        now = time.monotonic() if now is None else now
        events = self._events.setdefault(key, deque())
        while events and now - events[0] >= self.window:
            events.popleft()
        if len(events) >= limit:
            return False
        events.append(now)
        if len(self._events) > 10000:  # keep memory bounded
            self._events = {k: v for k, v in self._events.items() if v and now - v[-1] < self.window}
        return True
