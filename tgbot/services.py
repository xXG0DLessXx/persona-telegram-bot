"""The bot's long-lived objects, created once at startup."""

from __future__ import annotations

import asyncio
import logging
import time
import traceback
import weakref
from collections.abc import Coroutine
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import httpx

from .config import SettingsHolder
from .conversation.engine import Engine
from .media.extract import MediaReader
from .media.transcribe import Transcriber
from .moderation import IgnoreList, RateLimiter
from .persona import Persona
from .providers.base import Provider
from .storage.db import Database
from .telegram.io import TelegramIO
from .tools.base import ToolRegistry
from .tools.image_gen import ImageGenerator

log = logging.getLogger(__name__)


class LockPool:
    """One asyncio.Lock per conversation; unused locks are garbage-collected."""

    def __init__(self) -> None:
        self._locks: weakref.WeakValueDictionary[object, asyncio.Lock] = weakref.WeakValueDictionary()

    def get(self, key: object) -> asyncio.Lock:
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock


class OwnerNotifier:
    """DMs the first owner about errors, at most once per error kind every 10 minutes."""

    def __init__(self, services: Services, cooldown: float = 600.0) -> None:
        self.services = services
        self.cooldown = cooldown
        self._last: dict[str, float] = {}

    async def report(self, exc: BaseException, where: str) -> None:
        settings = self.services.settings.current
        if not settings.notify_owner_on_error or not settings.bot_owners:
            return
        kind = f"{type(exc).__name__}:{str(exc)[:80]}"
        now = time.monotonic()
        if now - self._last.get(kind, -1e9) < self.cooldown:
            return
        self._last[kind] = now
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-2500:]
        token = settings.bot_token.get_secret_value()
        text = f"Error in {where}\n{type(exc).__name__}: {exc}\n\n{tb}".replace(token, "<token>")
        try:
            await self.services.io.send_text(settings.bot_owners[0], text[:4000], markdown=False)
        except Exception:
            log.exception("could not notify owner")


@dataclass(slots=True)
class Services:
    settings: SettingsHolder
    db: Database
    provider: Provider
    engine: Engine
    registry: ToolRegistry
    persona: Persona
    io: TelegramIO
    ignore_list: IgnoreList
    activations: set[tuple[int, int]]
    http: httpx.AsyncClient
    media: MediaReader
    bot_id: int
    bot_username: str
    started_at: datetime
    images: ImageGenerator | None = None
    transcriber: Transcriber | None = None
    rate: RateLimiter = field(default_factory=RateLimiter)
    locks: LockPool = field(default_factory=LockPool)
    background: set[asyncio.Task[Any]] = field(default_factory=set)
    notifier: OwnerNotifier | None = None

    def spawn(self, coro: Coroutine[Any, Any, Any], name: str) -> None:
        """Run a background job, keeping a reference and logging failures."""
        task = asyncio.create_task(coro, name=name)
        self.background.add(task)

        def done(t: asyncio.Task[Any]) -> None:
            self.background.discard(t)
            if not t.cancelled() and t.exception() is not None:
                log.error("background task %s failed", name, exc_info=t.exception())

        task.add_done_callback(done)
