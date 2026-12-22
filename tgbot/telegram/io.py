"""All outgoing Telegram calls go through here: topic fallback, flood-control retries, Markdown rendering."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, TypeVar

import telegramify_markdown
from telegram import Bot, ChatPermissions, LinkPreviewOptions, ReplyParameters
from telegram import Message as TgMessage
from telegram import MessageEntity as TgEntity
from telegram.constants import ChatAction
from telegram.error import BadRequest, Forbidden, RetryAfter, TimedOut

log = logging.getLogger(__name__)

T = TypeVar("T")
MAX_MESSAGE = 4096
MAX_CAPTION = 1024
MAX_FLOOD_WAIT = 30.0
NO_PREVIEW = LinkPreviewOptions(is_disabled=True)


def render_markdown(text: str) -> list[tuple[str, list[TgEntity]]]:
    """Markdown -> [(plain text, entities)] chunks that fit one message. No MarkdownV2 escaping involved."""
    try:
        plain, entities = telegramify_markdown.convert(text)
        chunks = telegramify_markdown.split_entities(plain, entities, MAX_MESSAGE)
    except Exception:
        log.exception("markdown conversion failed; sending plain text")
        return [(text[i : i + MAX_MESSAGE], []) for i in range(0, len(text), MAX_MESSAGE)]
    out = []
    for chunk_text, chunk_entities in chunks:
        if not chunk_text.strip():
            continue
        out.append((chunk_text, [TgEntity(**e.to_dict()) for e in chunk_entities]))
    return out


def _thread_missing(exc: BadRequest) -> bool:
    return "thread not found" in exc.message.lower() or "topic_closed" in exc.message.lower()


class TelegramIO:
    def __init__(self, bot: Bot) -> None:
        self.bot = bot

    async def _call(self, fn: Callable[..., Awaitable[T]], **kwargs: Any) -> T:
        """Retry on flood control and timeouts; fall back to the General topic if the thread is gone."""
        for attempt in range(4):
            try:
                return await fn(**kwargs)
            except RetryAfter as exc:
                wait = exc.retry_after if isinstance(exc.retry_after, int | float) else exc.retry_after.total_seconds()
                if wait > MAX_FLOOD_WAIT or attempt == 3:
                    raise
                log.warning("flood control, waiting %.1fs", wait)
                await asyncio.sleep(wait)
            except TimedOut:
                if attempt == 3:
                    raise
                await asyncio.sleep(1.5 * (attempt + 1))
            except BadRequest as exc:
                if kwargs.get("message_thread_id") is not None and _thread_missing(exc):
                    log.warning(
                        "thread %s missing in chat %s, using General",
                        kwargs["message_thread_id"],
                        kwargs.get("chat_id"),
                    )
                    kwargs["message_thread_id"] = None
                    continue
                if "message to be replied not found" in exc.message.lower() and "reply_parameters" in kwargs:
                    kwargs.pop("reply_parameters")
                    continue
                raise
        raise RuntimeError("unreachable")

    async def send_text(
        self,
        chat_id: int,
        text: str,
        *,
        thread_id: int | None = None,
        reply_to: int | None = None,
        markdown: bool = True,
    ) -> list[TgMessage]:
        chunks = (
            render_markdown(text)
            if markdown
            else [(text[i : i + MAX_MESSAGE], []) for i in range(0, len(text), MAX_MESSAGE)]
        )
        sent: list[TgMessage] = []
        for index, (chunk, entities) in enumerate(chunks):
            kwargs: dict[str, Any] = {
                "chat_id": chat_id,
                "text": chunk,
                "message_thread_id": thread_id,
                "link_preview_options": NO_PREVIEW,
            }
            if entities:
                kwargs["entities"] = entities
            if reply_to is not None and index == 0:
                kwargs["reply_parameters"] = ReplyParameters(message_id=reply_to, allow_sending_without_reply=True)
            try:
                message = await self._call(self.bot.send_message, **kwargs)
            except BadRequest as exc:
                if not entities:
                    raise
                log.warning("entities rejected (%s); resending as plain text", exc.message)
                kwargs.pop("entities", None)
                message = await self._call(self.bot.send_message, **kwargs)
            sent.append(message)
            if index < len(chunks) - 1:
                await asyncio.sleep(0.4)
        return sent

    async def send_photo(
        self, chat_id: int, photo: bytes | str, *, thread_id: int | None = None, caption: str | None = None
    ) -> TgMessage:
        return await self._call(
            self.bot.send_photo,
            chat_id=chat_id,
            photo=photo,
            message_thread_id=thread_id,
            caption=caption[:MAX_CAPTION] if caption else None,
        )

    async def send_poll(
        self,
        chat_id: int,
        question: str,
        options: list[str],
        *,
        thread_id: int | None = None,
        anonymous: bool = True,
        multiple: bool = False,
    ) -> TgMessage:
        return await self._call(
            self.bot.send_poll,
            chat_id=chat_id,
            question=question,
            options=options,
            is_anonymous=anonymous,
            allows_multiple_answers=multiple,
            message_thread_id=thread_id,
        )

    async def delete_message(self, chat_id: int, message_id: int) -> bool:
        try:
            return await self.bot.delete_message(chat_id=chat_id, message_id=message_id)
        except (BadRequest, Forbidden) as exc:
            log.info("could not delete message %s in %s: %s", message_id, chat_id, exc)
            return False

    async def get_chat_member(self, chat_id: int, user_id: int) -> Any:
        return await self.bot.get_chat_member(chat_id=chat_id, user_id=user_id)

    async def is_chat_admin(self, chat_id: int, user_id: int) -> bool:
        try:
            member = await self.get_chat_member(chat_id, user_id)
        except (BadRequest, Forbidden):
            return False
        return member.status in ("creator", "administrator")

    async def restrict_member(self, chat_id: int, user_id: int, until: Any) -> None:
        await self.bot.restrict_chat_member(
            chat_id=chat_id,
            user_id=user_id,
            permissions=ChatPermissions(can_send_messages=False),
            until_date=until,
        )

    async def get_chat(self, chat_id: int) -> Any:
        return await self.bot.get_chat(chat_id=chat_id)

    async def get_member_count(self, chat_id: int) -> int:
        return await self.bot.get_chat_member_count(chat_id=chat_id)

    async def profile_photo_count(self, user_id: int) -> int:
        photos = await self.bot.get_user_profile_photos(user_id=user_id, limit=1)
        return photos.total_count

    async def download(self, file_id: str) -> bytes:
        file = await self.bot.get_file(file_id)
        return bytes(await file.download_as_bytearray())

    @contextlib.asynccontextmanager
    async def chat_action(
        self, chat_id: int, thread_id: int | None, action: str = ChatAction.TYPING
    ) -> AsyncIterator[None]:
        """Keep showing "typing…" (refreshed every 4.5 s) while the block runs."""

        async def loop() -> None:
            current_thread = thread_id
            while True:
                try:
                    await self.bot.send_chat_action(chat_id=chat_id, action=action, message_thread_id=current_thread)
                except BadRequest as exc:
                    if current_thread is not None and _thread_missing(exc):
                        current_thread = None
                        continue
                    log.debug("chat action failed: %s", exc)
                except Exception as exc:
                    log.debug("chat action failed: %s", exc)
                await asyncio.sleep(4.5)

        task = asyncio.create_task(loop())
        try:
            yield
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
