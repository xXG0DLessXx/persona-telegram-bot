"""Translate python-telegram-bot objects into IncomingTurn, and collect albums."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable

from telegram import Message as TgMessage
from telegram import MessageEntity, User

from ..conversation.turn import IncomingTurn, ReplyInfo, Speaker
from ..media.extract import describe

log = logging.getLogger(__name__)

SERVICE_ATTRS = (
    "forum_topic_created", "forum_topic_reopened", "forum_topic_edited", "forum_topic_closed",
    "general_forum_topic_hidden", "general_forum_topic_unhidden", "write_access_allowed", "group_chat_created",
    "supergroup_chat_created", "message_auto_delete_timer_changed", "migrate_to_chat_id", "migrate_from_chat_id",
    "pinned_message", "new_chat_members", "left_chat_member", "new_chat_title", "new_chat_photo",
    "delete_chat_photo", "video_chat_scheduled", "video_chat_started", "video_chat_ended",
    "video_chat_participants_invited",
)  # fmt: skip


def speaker_of(user: User) -> Speaker:
    name = user.full_name or user.username or f"User {user.id}"
    return Speaker(id=user.id, name=name, username=user.username)


def is_mentioned(msg: TgMessage, bot_username: str, bot_id: int) -> bool:
    text = msg.text or msg.caption or ""
    entities = msg.entities or msg.caption_entities or ()
    target = f"@{bot_username}".lower()
    for entity in entities:
        if entity.type == MessageEntity.MENTION:
            value = msg.parse_entity(entity) if msg.text else msg.parse_caption_entity(entity)
            if value.lower() == target:
                return True
        elif entity.type == MessageEntity.TEXT_MENTION and entity.user and entity.user.id == bot_id:
            return True
    return target in text.lower()


def reply_info(msg: TgMessage, bot_id: int) -> ReplyInfo | None:
    replied = msg.reply_to_message
    if replied is None:
        return None
    # In forums every topic message "replies" to the topic's creation message; that is not a real reply.
    if replied.forum_topic_created is not None:
        return None
    is_service = any(getattr(replied, attr, None) for attr in SERVICE_ATTRS)
    author = (
        speaker_of(replied.from_user).display
        if replied.from_user
        else (replied.sender_chat.title if replied.sender_chat else "someone")
    )
    text = replied.text or replied.caption or describe(replied) or ""
    if msg.quote and msg.quote.text:
        text = msg.quote.text  # the user highlighted a part: that's what they mean
    return ReplyInfo(
        message_id=replied.message_id,
        from_self=bool(replied.from_user and replied.from_user.id == bot_id),
        author=author,
        text=text,
        thread_id=replied.message_thread_id,
        is_service=is_service,
        message=replied if has_media(replied) else None,
    )


def has_media(msg: TgMessage) -> bool:
    return bool(
        msg.photo
        or msg.sticker
        or msg.animation
        or msg.video
        or msg.video_note
        or msg.voice
        or msg.audio
        or msg.document
    )


def turn_from_messages(messages: list[TgMessage], bot_username: str, bot_id: int) -> IncomingTurn | None:
    """Build a turn from one message or an album (several messages sharing a media_group_id)."""
    messages = sorted(messages, key=lambda m: m.message_id)
    first = messages[0]
    user = first.from_user
    if user is None:
        return None
    chat = first.chat
    texts = [m.text or m.caption or "" for m in messages]
    placeholders = [p for p in (describe(m) for m in messages) if p]
    return IncomingTurn(
        chat_id=chat.id,
        chat_type=chat.type,
        chat_title=chat.title,
        is_forum=bool(chat.is_forum),
        message_id=first.message_id,
        thread_id=first.message_thread_id,
        is_topic_message=bool(first.is_topic_message),
        speaker=speaker_of(user),
        text="\n".join(t for t in texts if t),
        date=first.date,
        mentioned=any(is_mentioned(m, bot_username, bot_id) for m in messages),
        reply=reply_info(first, bot_id),
        placeholder=" ".join(placeholders) or None,
        media_messages=[m for m in messages if has_media(m)],
    )


class AlbumCollector:
    """Telegram delivers an album as separate messages; wait briefly and handle them together."""

    def __init__(self, handler: Callable[[list[TgMessage]], Awaitable[None]], delay: float = 0.8) -> None:
        self.handler = handler
        self.delay = delay
        self._pending: dict[str, list[TgMessage]] = {}
        self._timers: dict[str, asyncio.Task[None]] = {}

    def add(self, msg: TgMessage) -> None:
        group = str(msg.media_group_id)
        self._pending.setdefault(group, []).append(msg)
        timer = self._timers.get(group)
        if timer is not None:
            timer.cancel()
        self._timers[group] = asyncio.create_task(self._flush_later(group))

    async def _flush_later(self, group: str) -> None:
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            return
        self._timers.pop(group, None)
        messages = self._pending.pop(group, [])
        if messages:
            try:
                await self.handler(messages)
            except Exception:
                log.exception("album handling failed")

    async def close(self) -> None:
        for timer in self._timers.values():
            timer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await timer
        self._timers.clear()
