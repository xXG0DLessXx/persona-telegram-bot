"""Wiring: settings -> services -> python-telegram-bot Application."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
from telegram import Update
from telegram.ext import Application, ApplicationBuilder

from .config import Settings, SettingsHolder, apply_overrides
from .conversation.engine import Engine
from .conversation.service import ChatService
from .media.extract import MediaReader
from .media.transcribe import Transcriber
from .moderation import IgnoreList
from .persona import load_persona
from .providers.factory import build_provider
from .services import OwnerNotifier, Services
from .storage.db import Database
from .telegram import handlers
from .telegram.adapter import AlbumCollector
from .telegram.io import TelegramIO
from .tools import default_registry
from .tools.base import USER_AGENT
from .tools.image_gen import ImageGenerator

log = logging.getLogger(__name__)

HEARTBEAT_INTERVAL = 30.0


def warn_about_legacy_env() -> None:
    for name in ("SHAPESINC_API_KEY", "SHAPESINC_APP_ID", "SHAPES_API_BASE_URL", "PERCHANCE_USER_KEY",
                 "BING_AUTH_COOKIE"):  # fmt: skip
        if os.environ.get(name):
            log.warning("%s is no longer used (Shapes.inc/Perchance/Bing are gone); see README 'Migrating'", name)


async def heartbeat(path: Path) -> None:
    """The Docker healthcheck reads this file; it goes stale if the event loop hangs."""
    while True:
        with contextlib.suppress(OSError):
            await asyncio.to_thread(path.write_text, str(time.time()))
        await asyncio.sleep(HEARTBEAT_INTERVAL)


async def on_startup(application: Application) -> None:
    settings: Settings = application.bot_data["settings"]
    db = await Database.open(settings.database_path)
    settings = apply_overrides(settings, await db.load_settings())
    registry = default_registry()
    unknown = registry.unknown_names(settings.active_tools)
    if unknown:
        log.warning("ACTIVE_TOOLS contains unknown tools (ignored): %s", ", ".join(unknown))

    me = await application.bot.get_me()
    provider = build_provider(settings)
    http = httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=8.0), headers={"User-Agent": USER_AGENT},
                             follow_redirects=True)  # fmt: skip
    io = TelegramIO(application.bot)
    transcriber = Transcriber.from_settings(settings)
    svc = Services(
        settings=SettingsHolder(settings),
        db=db,
        provider=provider,
        engine=Engine(provider, registry),
        registry=registry,
        persona=load_persona(settings, me.first_name),
        io=io,
        ignore_list=await IgnoreList.load(db),
        activations=await db.load_activations(),
        http=http,
        media=MediaReader(
            io.download,
            max_bytes=int(settings.max_media_mb * 1024 * 1024),
            max_frames=settings.max_frames,
            max_document_chars=settings.max_document_chars,
            vision=settings.llm_vision,
            transcriber=transcriber,
        ),
        bot_id=me.id,
        bot_username=me.username or "",
        started_at=datetime.now(UTC),
        images=ImageGenerator.from_settings(settings, http),
        transcriber=transcriber,
    )
    svc.notifier = OwnerNotifier(svc)
    application.bot_data["services"] = svc
    application.bot_data["chat"] = ChatService(svc)
    application.bot_data["albums"] = AlbumCollector(lambda messages: handlers.process_messages(application, messages))
    await handlers.publish_commands(application, svc)
    with contextlib.suppress(OSError):
        await asyncio.to_thread(settings.heartbeat_file.write_text, str(time.time()))
    svc.spawn(heartbeat(settings.heartbeat_file), name="heartbeat")
    log.info(
        "bot started",
        extra={
            "bot": me.username,
            "persona": svc.persona.name,
            "provider": provider.name,
            "model": settings.llm_model or provider.model,
            "tools": [t.name for t in registry.select(settings, is_group=True)],
        },
    )


async def on_shutdown(application: Application) -> None:
    svc: Services | None = application.bot_data.get("services")
    albums: AlbumCollector | None = application.bot_data.get("albums")
    if albums is not None:
        await albums.close()
    if svc is None:
        return
    for task in list(svc.background):
        task.cancel()
    await asyncio.gather(*svc.background, return_exceptions=True)
    await svc.provider.aclose()
    await svc.http.aclose()
    await svc.db.close()
    log.info("bot stopped")


def build_application(settings: Settings) -> Application:
    application = (
        ApplicationBuilder()
        .token(settings.bot_token.get_secret_value())
        .concurrent_updates(True)
        .connect_timeout(10.0)
        .read_timeout(60.0)
        .write_timeout(60.0)
        .media_write_timeout(120.0)
        .post_init(on_startup)
        .post_shutdown(on_shutdown)
        .build()
    )
    application.bot_data["settings"] = settings
    handlers.register(application)
    return application


def run(settings: Settings) -> None:
    warn_about_legacy_env()
    application = build_application(settings)
    application.run_polling(
        allowed_updates=Update.ALL_TYPES,
        drop_pending_updates=settings.ignore_old_messages_on_startup,
    )
