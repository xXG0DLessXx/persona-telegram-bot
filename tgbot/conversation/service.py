"""One incoming turn, end to end: decide, remember, think, answer."""

from __future__ import annotations

import logging
import random
import re
from collections.abc import Callable

from ..media.extract import MediaResult
from ..moderation import is_allowed
from ..providers.base import ChatResponse, ImagePart, Message, ProviderError
from ..services import Services
from ..tools.base import ToolContext
from .context import (
    ChatInfo,
    Placement,
    Trigger,
    build_system_prompt,
    decide_trigger,
    history_to_messages,
    mentions_name,
    resolve_placement,
    strip_mention,
)
from .summary import maybe_summarise
from .turn import IncomingTurn, Speaker

log = logging.getLogger(__name__)

NO_REPLY_TEXT = "Sorry, my thoughts got tangled. Say that again?"
MODEL_DOWN_TEXT = "I can't answer right now, give me a little while and try again."
SLOW_DOWN_TEXT = "Slow down a little, I'm still catching up."
REPLY_QUOTE_CHARS = 300


def clean_reply(text: str, names: list[str]) -> str:
    """Drop a leading "Name:" the model sometimes copies from the group transcript format."""
    text = text.strip()
    for name in names:
        prefix = re.match(rf"^\**{re.escape(name)}\**\s*(\([^)]*\))?\s*:\s*", text, re.IGNORECASE)
        if prefix:
            return text[prefix.end() :].strip()
    return text


def _quote(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= REPLY_QUOTE_CHARS else text[:REPLY_QUOTE_CHARS] + "…"


class ChatService:
    def __init__(self, services: Services, rng: Callable[[], float] = random.random) -> None:
        self.s = services
        self.rng = rng

    # --- entry point -----------------------------------------------------------------------------
    async def handle(self, turn: IncomingTurn) -> None:
        settings = self.s.settings.current
        if await self.s.ignore_list.is_ignored(turn.speaker.id):
            return
        if not is_allowed(settings, turn.speaker.id, turn.chat_id):
            return
        await self.s.db.log_message_stat(turn.chat_id, turn.chat_title, turn.speaker.id, outgoing=False)

        placement = resolve_placement(
            is_forum=turn.is_forum,
            separate_topics=settings.separate_topic_histories,
            thread_id=turn.thread_id,
            is_topic_message=turn.is_topic_message,
            is_reply=turn.reply is not None,
            reply_thread_id=turn.reply.thread_id if turn.reply else None,
        )
        trigger = decide_trigger(
            private=turn.private,
            activated=(turn.chat_id, placement.send_thread or 0) in self.s.activations,
            reply_to_bot=bool(turn.reply and turn.reply.from_self),
            mentioned=turn.mentioned,
            name_mentioned=mentions_name(turn.text, self.s.persona.names),
            respond_to_name=settings.respond_to_name,
            free_will_enabled=settings.group_free_will_enabled,
            free_will_probability=settings.group_free_will_probability,
            roll=self.rng(),
        )
        text = strip_mention(turn.text, self.s.bot_username) if turn.mentioned else turn.text
        lock = self.s.locks.get((turn.chat_id, placement.history_thread))

        if trigger is Trigger.NONE or (trigger is Trigger.FREE_WILL and lock.locked()):
            await self._store_user(turn, placement, self._compose(turn, text, [turn.placeholder]))
            return

        if not settings.is_owner(turn.speaker.id) and not (
            self.s.rate.allow(("user", turn.speaker.id), settings.rate_limit_user_per_minute)
            and self.s.rate.allow(("chat", turn.chat_id), settings.rate_limit_chat_per_minute)
        ):
            await self._store_user(turn, placement, self._compose(turn, text, [turn.placeholder]))
            if turn.private and self.s.rate.allow(("notice", turn.chat_id), 1):
                await self.s.io.send_text(turn.chat_id, SLOW_DOWN_TEXT, markdown=False)
            log.info("rate limited", extra={"chat_id": turn.chat_id, "user_id": turn.speaker.id})
            return

        async with lock:
            media = MediaResult()
            for message in turn.media_messages:
                media.extend(await self.s.media.read(message))
            reply_media = MediaResult()
            if turn.reply and turn.reply.message is not None and not media.images and trigger is not Trigger.FREE_WILL:
                reply_media = await self.s.media.read(turn.reply.message)

            model_text = self._compose(turn, text, media.model_text, reply_media.model_text)
            history_text = self._compose(turn, text, media.history_text or [turn.placeholder])
            if not model_text.strip() and not media.images:
                model_text = history_text = "(calls you)"
            row_id = await self._store_user(turn, placement, history_text)
            await self._respond(
                turn.chat_id,
                placement,
                speaker=turn.speaker,
                chat_info=ChatInfo(
                    private=turn.private,
                    chat_title=turn.chat_title,
                    partner_name=turn.speaker.name if turn.private else None,
                    partner_id=turn.speaker.id if turn.private else None,
                ),
                trigger=trigger,
                current_row=row_id,
                current_text=model_text,
                images=media.images + reply_media.images,
                reply_to=turn.message_id
                if (not turn.private and settings.reply_quote_in_groups and trigger is not Trigger.ACTIVATED)
                else None,
            )

    # --- helpers ---------------------------------------------------------------------------------
    def _compose(
        self,
        turn: IncomingTurn,
        text: str,
        media_lines: list[str | None],
        reply_lines: list[str] | None = None,
    ) -> str:
        parts: list[str] = []
        reply = turn.reply
        if reply is not None and not reply.is_service and (reply.text or reply_lines):
            who = "you" if reply.from_self else reply.author
            quoted = _quote(reply.text) if reply.text else ""
            parts.append(f'(replying to {who}: "{quoted}")' if quoted else f"(replying to {who})")
            parts.extend(f"(in that message) {line}" for line in (reply_lines or []))
        if text.strip():
            parts.append(text.strip())
        parts.extend(line for line in media_lines if line)
        return "\n".join(parts)

    async def _store_user(self, turn: IncomingTurn, placement: Placement, content: str) -> int:
        if not content.strip():
            return 0
        return await self.s.db.add_message(
            turn.chat_id,
            placement.history_thread,
            "user",
            content,
            user_id=turn.speaker.id,
            author=turn.speaker.display,
            tg_message_id=turn.message_id,
        )

    async def _respond(
        self,
        chat_id: int,
        placement: Placement,
        *,
        speaker: Speaker,
        chat_info: ChatInfo,
        trigger: Trigger,
        current_row: int,
        current_text: str | None,
        images: list[ImagePart],
        reply_to: int | None,
    ) -> None:
        settings = self.s.settings.current
        db = self.s.db
        thread = placement.history_thread
        free_will = trigger is Trigger.FREE_WILL
        group = not chat_info.private

        summary = await db.get_summary(chat_id, thread)
        limit = settings.group_free_will_context_messages if free_will else settings.history_max_messages
        rows = await db.recent_messages(chat_id, thread, limit, after_id=summary[1] if summary else 0)
        messages = history_to_messages(rows, group=group, max_chars=settings.history_max_chars)
        if rows and messages and rows[-1].id == current_row and messages[-1].role == "user":
            text = f"{speaker.display}: {current_text}" if group else current_text
            messages[-1] = Message.user(text or "", images)
        if not messages:
            messages = [Message.user(current_text or "(says nothing)", images)]

        if group and chat_info.topic_name is None and placement.history_thread:
            chat_info.topic_name = await db.get_topic_name(chat_id, placement.history_thread)
        memories = []
        if settings.memory_enabled:
            people = sorted({r.user_id for r in rows if r.user_id is not None} | {speaker.id})
            memories = await db.memories_for(people, chat_id if group else None)
        tools = [] if free_will else self.s.registry.select(settings, is_group=group)
        tool_names = {t.name for t in tools}
        system = build_system_prompt(
            self.s.persona,
            chat_info,
            rows=rows,
            summary=summary[0] if summary else None,
            memories=memories,
            timezone=settings.timezone,
            free_will=free_will,
            memory_tool="remember" in tool_names,
        )
        tool_ctx = ToolContext(
            chat_id=chat_id,
            thread_id=placement.send_thread,
            is_group=group,
            speaker_id=speaker.id,
            speaker_name=speaker.name,
            bot_id=self.s.bot_id,
            settings=settings,
            db=db,
            http=self.s.http,
            io=self.s.io,
            ignore_list=self.s.ignore_list,
            images=self.s.images,
        )
        status_messages: list[int] = []

        async def on_llm_call(response: ChatResponse, duration_ms: int, tool_call: bool) -> None:
            await db.log_llm_call(
                chat_id=chat_id,
                user_id=speaker.id,
                provider=self.s.provider.name,
                model=response.model or self.s.provider.model,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                tool_call=tool_call,
                duration_ms=duration_ms,
            )

        async def on_tool_start(names: list[str]) -> None:
            if settings.show_tool_status and not status_messages:
                sent = await self.s.io.send_text(
                    chat_id,
                    "🛠️ " + ", ".join(sorted(set(names))) + "…",
                    thread_id=placement.send_thread,
                    markdown=False,
                )
                status_messages.extend(m.message_id for m in sent)

        try:
            async with self.s.io.chat_action(chat_id, placement.send_thread):
                result = await self.s.engine.run(
                    system=system,
                    messages=messages,
                    tools=tools,
                    tool_ctx=tool_ctx if tools else None,
                    max_tokens=settings.llm_max_tokens,
                    temperature=settings.llm_temperature,
                    model=settings.llm_model,
                    on_llm_call=on_llm_call,
                    on_tool_start=on_tool_start,
                )
        except ProviderError as exc:
            log.warning("model call failed: %s", exc, extra={"chat_id": chat_id})
            if self.s.notifier is not None:
                await self.s.notifier.report(exc, f"chat {chat_id}")
            if not free_will:
                await self.s.io.send_text(chat_id, MODEL_DOWN_TEXT, thread_id=placement.send_thread, markdown=False)
            return
        finally:
            for message_id in status_messages:
                await self.s.io.delete_message(chat_id, message_id)

        reply = clean_reply(result.text, self.s.persona.names)
        if not reply:
            if tool_ctx.side_effects:
                reply = ""  # the image/poll speaks for itself
            elif free_will:
                return
            else:
                reply = NO_REPLY_TEXT
        if reply:
            sent = await self.s.io.send_text(chat_id, reply, thread_id=placement.send_thread, reply_to=reply_to)
            await db.add_message(
                chat_id,
                thread,
                "assistant",
                reply,
                tg_message_id=sent[-1].message_id if sent else None,
            )
        elif tool_ctx.side_effects:
            await db.add_message(chat_id, thread, "assistant", "[" + "; ".join(tool_ctx.side_effects) + "]")
        await db.log_message_stat(chat_id, chat_info.chat_title, speaker.id, outgoing=True)
        if settings.summary_enabled:
            self.s.spawn(
                maybe_summarise(db, self.s.provider, settings, self.s.persona.name, chat_id, thread),
                name=f"summary-{chat_id}-{thread}",
            )

    # --- /retry ----------------------------------------------------------------------------------
    async def retry(self, turn: IncomingTurn) -> bool:
        """Drop the last reply in this conversation and answer the last message again."""
        settings = self.s.settings.current
        placement = resolve_placement(
            is_forum=turn.is_forum,
            separate_topics=settings.separate_topic_histories,
            thread_id=turn.thread_id,
            is_topic_message=turn.is_topic_message,
            is_reply=False,
            reply_thread_id=None,
        )
        async with self.s.locks.get((turn.chat_id, placement.history_thread)):
            rows = await self.s.db.recent_messages(turn.chat_id, placement.history_thread, 2)
            if not rows or rows[-1].role != "assistant":
                return False
            last = rows[-1]
            await self.s.db.delete_message(last.id)
            if last.tg_message_id:
                await self.s.io.delete_message(turn.chat_id, last.tg_message_id)
            remaining = await self.s.db.recent_messages(turn.chat_id, placement.history_thread, 1)
            if not remaining or remaining[-1].role != "user":
                return False
            await self._respond(
                turn.chat_id,
                placement,
                speaker=turn.speaker,
                chat_info=ChatInfo(
                    private=turn.private,
                    chat_title=turn.chat_title,
                    partner_name=turn.speaker.name if turn.private else None,
                    partner_id=turn.speaker.id if turn.private else None,
                ),
                trigger=Trigger.PRIVATE if turn.private else Trigger.MENTION,
                current_row=0,
                current_text=None,
                images=[],
                reply_to=None,
            )
        return True
