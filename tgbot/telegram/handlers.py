"""python-telegram-bot handlers: messages, commands, service updates, errors."""

from __future__ import annotations

import html
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from functools import wraps
from typing import Any

from telegram import BotCommand, BotCommandScopeChat, BotCommandScopeDefault, Update
from telegram.constants import ChatAction
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from ..config import (
    RUNTIME_SETTINGS,
    SettingError,
    format_setting_value,
    is_secret_setting,
    parse_setting_value,
)
from ..conversation.context import GENERAL, resolve_placement
from ..conversation.service import ChatService
from ..moderation import format_remaining, is_allowed, parse_duration
from ..persona import PersonaError, load_persona
from ..services import Services
from ..tools.base import ToolError
from .adapter import AlbumCollector, turn_from_messages

log = logging.getLogger(__name__)

Ctx = ContextTypes.DEFAULT_TYPE
CommandFn = Callable[[Update, Ctx, Services], Awaitable[None]]

USER_COMMANDS = [
    ("start", "Say hello"),
    ("help", "What I can do"),
    ("newchat", "Forget this conversation and start fresh"),
    ("retry", "Answer the last message again"),
    ("memories", "What I remember about you"),
    ("forget", "Forget what I remember about you"),
    ("activate", "(Group admins) Answer every message here"),
    ("deactivate", "(Group admins) Only answer when addressed"),
]
IMAGINE_COMMAND = ("imagine", "Create a picture")
OWNER_COMMANDS = [
    ("stats", "Usage statistics"),
    ("ignore", "Ignore a user: /ignore <id> <30m|2h|1d> [reason]"),
    ("unignore", "Stop ignoring a user"),
    ("listignored", "Ignored users"),
    ("viewsettings", "Current settings"),
    ("setsetting", "Change a setting: /setsetting KEY value"),
    ("persona", "Show the loaded character"),
    ("reloadpersona", "Reload the character file"),
]


def services(context: Ctx) -> Services:
    return context.application.bot_data["services"]


def chat_service(context: Ctx) -> ChatService:
    return context.application.bot_data["chat"]


def _thread(update: Update) -> int | None:
    msg = update.effective_message
    return msg.message_thread_id if msg is not None and msg.is_topic_message else None


async def reply(update: Update, svc: Services, text: str, *, markdown: bool = True) -> None:
    chat = update.effective_chat
    if chat is None:
        return
    await svc.io.send_text(chat.id, text, thread_id=_thread(update), markdown=markdown)


def command(*, owner: bool = False, group_admin: bool = False) -> Callable[[CommandFn], Callable[..., Any]]:
    """Common checks: ignored users, allow-lists, owner-only and group-admin-only commands."""

    def decorate(fn: CommandFn) -> Callable[..., Any]:
        @wraps(fn)
        async def wrapper(update: Update, context: Ctx) -> None:
            svc = services(context)
            user, chat = update.effective_user, update.effective_chat
            if user is None or chat is None or update.effective_message is None:
                return
            settings = svc.settings.current
            if await svc.ignore_list.is_ignored(user.id):
                return
            if owner and not settings.is_owner(user.id):
                await reply(update, svc, "Only the bot owner can do that.", markdown=False)
                return
            if not is_allowed(settings, user.id, chat.id):
                await reply(update, svc, "Sorry, I'm not available here.", markdown=False)
                return
            if group_admin:
                if chat.type == "private":
                    await reply(update, svc, "That only works in groups.", markdown=False)
                    return
                if not settings.is_owner(user.id) and not await svc.io.is_chat_admin(chat.id, user.id):
                    await reply(update, svc, "Only group admins can do that.", markdown=False)
                    return
            await fn(update, context, svc)

        return wrapper

    return decorate


def _placement(update: Update, svc: Services) -> tuple[int, int, int | None]:
    msg = update.effective_message
    chat = update.effective_chat
    assert msg is not None and chat is not None
    placement = resolve_placement(
        is_forum=bool(chat.is_forum),
        separate_topics=svc.settings.current.separate_topic_histories,
        thread_id=msg.message_thread_id,
        is_topic_message=bool(msg.is_topic_message),
        is_reply=False,
        reply_thread_id=None,
    )
    return chat.id, placement.history_thread, placement.send_thread


# --- messages --------------------------------------------------------------------------------------
async def on_message(update: Update, context: Ctx) -> None:
    msg = update.message
    if msg is None or msg.from_user is None:
        return
    svc = services(context)
    settings = svc.settings.current
    if settings.ignore_old_messages_on_startup and msg.date.astimezone(UTC) < svc.started_at:
        return
    if msg.media_group_id:
        collector: AlbumCollector = context.application.bot_data["albums"]
        collector.add(msg)
        return
    await process_messages(context.application, [msg])


async def process_messages(application: Application, messages: list[Any]) -> None:
    svc: Services = application.bot_data["services"]
    turn = turn_from_messages(messages, svc.bot_username, svc.bot_id)
    if turn is None:
        return
    try:
        await application.bot_data["chat"].handle(turn)
    except Exception as exc:
        log.exception("failed to handle message", extra={"chat_id": turn.chat_id})
        if svc.notifier is not None:
            await svc.notifier.report(exc, f"chat {turn.chat_id}")


async def on_topic_event(update: Update, context: Ctx) -> None:
    msg = update.message
    if msg is None or msg.message_thread_id is None:
        return
    topic = msg.forum_topic_created or msg.forum_topic_edited
    name = getattr(topic, "name", None)
    if name:
        await services(context).db.set_topic_name(msg.chat_id, msg.message_thread_id, name)


async def on_migrate(update: Update, context: Ctx) -> None:
    msg = update.message
    if msg is None or msg.migrate_to_chat_id is None:
        return
    svc = services(context)
    await svc.db.migrate_chat_id(msg.chat_id, msg.migrate_to_chat_id)
    svc.activations = {(msg.migrate_to_chat_id if c == msg.chat_id else c, t) for c, t in svc.activations}
    log.info("group %s became supergroup %s", msg.chat_id, msg.migrate_to_chat_id)


# --- user commands ---------------------------------------------------------------------------------
@command()
async def cmd_start(update: Update, context: Ctx, svc: Services) -> None:
    persona = svc.persona
    user = update.effective_user
    if persona.greeting:
        await reply(update, svc, persona.render(persona.greeting, user.first_name if user else None))
    else:
        await reply(update, svc, f"Hi, I'm {persona.name}! Just write to me. /help shows what else I can do.")


@command()
async def cmd_help(update: Update, context: Ctx, svc: Services) -> None:
    settings = svc.settings.current
    chat = update.effective_chat
    group = chat is not None and chat.type != "private"
    lines = ["**Commands**"] + [f"/{name} - {desc}" for name, desc in USER_COMMANDS]
    if svc.images is not None:
        lines.append(f"/{IMAGINE_COMMAND[0]} <description> - {IMAGINE_COMMAND[1]}")
    if update.effective_user and settings.is_owner(update.effective_user.id):
        lines += ["", "**Owner**"] + [f"/{name} - {desc}" for name, desc in OWNER_COMMANDS]
    lines += ["", "Send text, photos, stickers, GIFs, videos, voice messages or documents."]
    if group:
        how = [f"mention @{svc.bot_username}", "reply to one of my messages"]
        if settings.respond_to_name:
            how.append(f"say my name ({svc.persona.name})")
        lines.append("In groups I answer when you " + ", ".join(how) + ", or everywhere after /activate.")
        if settings.group_free_will_enabled:
            lines.append(f"Sometimes I join in on my own (about {settings.group_free_will_probability:.0%}).")
    tools = svc.registry.select(settings, is_group=group)
    if tools:
        lines += ["", "**I can also:** " + ", ".join(t.name.replace("_", " ") for t in tools)]
    await reply(update, svc, "\n".join(lines))


@command()
async def cmd_newchat(update: Update, context: Ctx, svc: Services) -> None:
    chat_id, thread, _ = _placement(update, svc)
    async with svc.locks.get((chat_id, thread)):
        removed = await svc.db.clear_conversation(chat_id, thread)
    text = "Fresh start! I've let go of our conversation here." if removed else "There was nothing to forget here."
    await reply(update, svc, text + " (What I remember about people stays; see /memories.)", markdown=False)


@command()
async def cmd_retry(update: Update, context: Ctx, svc: Services) -> None:
    msg = update.effective_message
    assert msg is not None and msg.from_user is not None
    turn = turn_from_messages([msg], svc.bot_username, svc.bot_id)
    if turn is None or not await chat_service(context).retry(turn):
        await reply(update, svc, "There's no reply of mine to redo here.", markdown=False)


@command()
async def cmd_memories(update: Update, context: Ctx, svc: Services) -> None:
    user = update.effective_user
    assert user is not None
    memories = await svc.db.memories_for([user.id], None)
    if not memories:
        await reply(update, svc, "I don't remember anything special about you yet.", markdown=False)
        return
    lines = [f"What I remember about {user.first_name}:"] + [f"[{m.id}] {m.content}" for m in memories]
    lines.append("\n/forget <id> removes one, /forget all removes everything.")
    await reply(update, svc, "\n".join(lines), markdown=False)


@command()
async def cmd_forget(update: Update, context: Ctx, svc: Services) -> None:
    user = update.effective_user
    assert user is not None
    args = context.args or []
    if not args:
        await reply(update, svc, "Usage: /forget <id> or /forget all (ids are in /memories)", markdown=False)
        return
    if args[0].lower() == "all":
        count = await svc.db.delete_memories(user_id=user.id)
        await reply(update, svc, f"Forgotten ({count}).", markdown=False)
        return
    try:
        memory_id = int(args[0].strip("[]"))
    except ValueError:
        await reply(update, svc, "That's not a memory id.", markdown=False)
        return
    count = await svc.db.delete_memories(user_id=user.id, memory_id=memory_id)
    await reply(update, svc, "Forgotten." if count else "No such memory of yours.", markdown=False)


@command(group_admin=True)
async def cmd_activate(update: Update, context: Ctx, svc: Services) -> None:
    chat_id, _, send_thread = _placement(update, svc)
    key = (chat_id, send_thread or GENERAL)
    where = "this topic" if send_thread else "this chat"
    if key in svc.activations:
        await reply(update, svc, f"I'm already answering everything in {where}.", markdown=False)
        return
    await svc.db.activate(*key)
    svc.activations.add(key)
    await reply(update, svc, f"✅ I'll answer every message in {where} now.", markdown=False)


@command(group_admin=True)
async def cmd_deactivate(update: Update, context: Ctx, svc: Services) -> None:
    chat_id, _, send_thread = _placement(update, svc)
    key = (chat_id, send_thread or GENERAL)
    where = "this topic" if send_thread else "this chat"
    if key not in svc.activations:
        await reply(update, svc, f"I wasn't answering everything in {where} anyway.", markdown=False)
        return
    await svc.db.deactivate(*key)
    svc.activations.discard(key)
    await reply(update, svc, f"💤 Okay, in {where} I'll only answer when someone talks to me.", markdown=False)


@command()
async def cmd_imagine(update: Update, context: Ctx, svc: Services) -> None:
    chat = update.effective_chat
    assert chat is not None
    if svc.images is None:
        await reply(update, svc, "Picture creation isn't set up for me.", markdown=False)
        return
    prompt = " ".join(context.args or []).strip()
    if not prompt:
        await reply(update, svc, "Usage: /imagine <what the picture should show>", markdown=False)
        return
    settings = svc.settings.current
    user = update.effective_user
    if user and not settings.is_owner(user.id) and not svc.rate.allow(("imagine", user.id), 3):
        await reply(update, svc, "One moment, I'm still painting the last ones.", markdown=False)
        return
    try:
        async with svc.io.chat_action(chat.id, _thread(update), ChatAction.UPLOAD_PHOTO):
            data = await svc.images.generate(prompt)
        await svc.io.send_photo(chat.id, data, thread_id=_thread(update), caption=prompt)
    except ToolError as exc:
        await reply(update, svc, str(exc), markdown=False)


# --- owner commands --------------------------------------------------------------------------------
@command(owner=True)
async def cmd_stats(update: Update, context: Ctx, svc: Services) -> None:
    s = await svc.db.get_stats()
    top = "\n".join(f"  {i}. {html.unescape(str(t))} ({n})" for i, (t, n) in enumerate(s["top_groups"], 1))
    most = f"{s['most_used_model'][0]} ({s['most_used_model'][1]}×)" if s["most_used_model"] else "-"
    text = (
        "📊 Statistics\n\n"
        f"Users: {s['unique_users']} · Groups: {s['groups']}\n"
        f"Last 30 days: {s['received']} received, {s['sent']} sent, {s['llm_calls_period']} model calls\n"
        f"Top groups (30 days):\n{top or '  -'}\n\n"
        f"Model calls: {s['llm_calls']} (with tools: {s['tool_calls']})\n"
        f"Tokens: {s['input_tokens']} in / {s['output_tokens']} out\n"
        f"Last model: {s['last_model'] or '-'} · Most used: {most}\n"
        f"Provider: {svc.provider.name} / {svc.settings.current.llm_model or svc.provider.model}\n"
        f"Stored messages: {s['stored_messages']} · Memories: {s['memories']}"
    )
    await reply(update, svc, text, markdown=False)


@command(owner=True)
async def cmd_ignore(update: Update, context: Ctx, svc: Services) -> None:
    args = context.args or []
    if len(args) < 2:
        await reply(update, svc, "Usage: /ignore <user_id> <30m|2h|1d|1w> [reason]", markdown=False)
        return
    try:
        user_id = int(args[0])
        duration = parse_duration(args[1])
    except ValueError as exc:
        await reply(update, svc, f"Invalid input: {exc}", markdown=False)
        return
    if user_id == svc.bot_id or svc.settings.current.is_owner(user_id):
        await reply(update, svc, "I can't ignore myself or an owner.", markdown=False)
        return
    until = await svc.ignore_list.add(user_id, duration, " ".join(args[2:]) or "set by owner")
    await reply(update, svc, f"✅ Ignoring {user_id} until {until:%Y-%m-%d %H:%M} UTC.", markdown=False)


@command(owner=True)
async def cmd_unignore(update: Update, context: Ctx, svc: Services) -> None:
    args = context.args or []
    try:
        user_id = int(args[0])
    except (IndexError, ValueError):
        await reply(update, svc, "Usage: /unignore <user_id>", markdown=False)
        return
    removed = await svc.ignore_list.remove(user_id)
    await reply(update, svc, "✅ No longer ignored." if removed else "That user wasn't ignored.", markdown=False)


@command(owner=True)
async def cmd_listignored(update: Update, context: Ctx, svc: Services) -> None:
    entries = await svc.ignore_list.active()
    if not entries:
        await reply(update, svc, "Nobody is ignored.", markdown=False)
        return
    now = datetime.now(UTC)
    lines = ["Ignored users:"] + [
        f"{uid}: {format_remaining(e.until - now)} left · {e.reason or 'no reason'}" for uid, e in entries.items()
    ]
    await reply(update, svc, "\n".join(lines), markdown=False)


@command(owner=True)
async def cmd_viewsettings(update: Update, context: Ctx, svc: Services) -> None:
    current = svc.settings.current
    lines = ["Settings (* = changeable with /setsetting):"]
    for name in sorted(type(current).model_fields):
        value = getattr(current, name)
        shown = "(hidden)" if is_secret_setting(name) and value else format_setting_value(value) or "-"
        mark = "*" if name in RUNTIME_SETTINGS else " "
        lines.append(f"{mark} {name.upper()} = {shown}")
    await reply(update, svc, "\n".join(lines), markdown=False)


@command(owner=True)
async def cmd_setsetting(update: Update, context: Ctx, svc: Services) -> None:
    args = context.args or []
    if len(args) < 1:
        await reply(
            update,
            svc,
            "Usage: /setsetting KEY value (or KEY default to go back to the env value)",
            markdown=False,
        )
        return
    name = args[0].lower()
    raw = " ".join(args[1:])
    if name not in RUNTIME_SETTINGS:
        await reply(update, svc, f"{name.upper()} can't be changed at runtime.", markdown=False)
        return
    if raw.strip().lower() == "default":
        await svc.db.delete_setting(name.upper())
        await reply(update, svc, f"{name.upper()} will use the env value after the next restart.", markdown=False)
        return
    try:
        value = parse_setting_value(name, raw)
    except SettingError as exc:
        await reply(update, svc, f"❌ {exc}", markdown=False)
        return
    if name == "active_tools":
        unknown = svc.registry.unknown_names(value)
        if unknown:
            await reply(update, svc, f"❌ Unknown tools: {', '.join(unknown)}", markdown=False)
            return
    svc.settings.set(name, value)
    await svc.db.set_setting(name.upper(), format_setting_value(value))
    await reply(update, svc, f"✅ {name.upper()} = {format_setting_value(value) or '-'}", markdown=False)


@command(owner=True)
async def cmd_persona(update: Update, context: Ctx, svc: Services) -> None:
    p = svc.persona
    text = (
        f"Name: {p.name}\nAlso answers to: {', '.join(p.alternate_names) or '-'}\nSource: {p.source}\n"
        f"Description: {len(p.description)} chars · Scenario: {len(p.scenario)} · Examples: {len(p.examples)}\n"
        f"Greeting: {'yes' if p.greeting else 'no'}"
    )
    await reply(update, svc, text, markdown=False)


@command(owner=True)
async def cmd_reloadpersona(update: Update, context: Ctx, svc: Services) -> None:
    try:
        svc.persona = load_persona(svc.settings.current, context.bot.first_name)
    except (PersonaError, OSError) as exc:
        await reply(update, svc, f"❌ {exc}", markdown=False)
        return
    await reply(update, svc, f"✅ Loaded {svc.persona.name} from {svc.persona.source}.", markdown=False)


# --- errors ----------------------------------------------------------------------------------------
async def on_error(update: object, context: Ctx) -> None:
    error = context.error
    if error is None:
        return
    chat_id = update.effective_chat.id if isinstance(update, Update) and update.effective_chat else None
    log.error("unhandled error", exc_info=error, extra={"chat_id": chat_id})
    svc = context.application.bot_data.get("services")
    if svc is not None and svc.notifier is not None:
        await svc.notifier.report(error, f"chat {chat_id}" if chat_id else "update handling")


# --- registration ----------------------------------------------------------------------------------
COMMANDS: dict[str, Callable[..., Any]] = {
    "start": cmd_start,
    "help": cmd_help,
    "newchat": cmd_newchat,
    "reset": cmd_newchat,
    "retry": cmd_retry,
    "memories": cmd_memories,
    "forget": cmd_forget,
    "activate": cmd_activate,
    "deactivate": cmd_deactivate,
    "imagine": cmd_imagine,
    "stats": cmd_stats,
    "ignore": cmd_ignore,
    "unignore": cmd_unignore,
    "listignored": cmd_listignored,
    "viewsettings": cmd_viewsettings,
    "setsetting": cmd_setsetting,
    "persona": cmd_persona,
    "reloadpersona": cmd_reloadpersona,
}

CONTENT = (
    filters.TEXT
    | filters.PHOTO
    | filters.VIDEO
    | filters.VIDEO_NOTE
    | filters.VOICE
    | filters.AUDIO
    | filters.Sticker.ALL
    | filters.Document.ALL
    | filters.ANIMATION
    | filters.LOCATION
    | filters.CONTACT
    | filters.POLL
    | filters.Dice.ALL
)


def register(application: Application) -> None:
    for name, fn in COMMANDS.items():
        application.add_handler(CommandHandler(name, fn))
    application.add_handler(
        MessageHandler(
            filters.StatusUpdate.FORUM_TOPIC_CREATED | filters.StatusUpdate.FORUM_TOPIC_EDITED, on_topic_event
        )
    )
    application.add_handler(MessageHandler(filters.StatusUpdate.MIGRATE, on_migrate))
    application.add_handler(
        MessageHandler(CONTENT & ~filters.COMMAND & ~filters.StatusUpdate.ALL & ~filters.UpdateType.EDITED, on_message)
    )
    application.add_error_handler(on_error)


async def publish_commands(application: Application, svc: Services) -> None:
    user_cmds = [BotCommand(n, d) for n, d in USER_COMMANDS]
    if svc.images is not None:
        user_cmds.append(BotCommand(*IMAGINE_COMMAND))
    try:
        await application.bot.set_my_commands(user_cmds, scope=BotCommandScopeDefault())
        for owner in svc.settings.current.bot_owners:
            await application.bot.set_my_commands(
                user_cmds + [BotCommand(n, d[:256]) for n, d in OWNER_COMMANDS],
                scope=BotCommandScopeChat(owner),
            )
    except Exception as exc:  # an owner who never opened a DM with the bot makes this fail
        log.warning("could not publish command list: %s", exc)
