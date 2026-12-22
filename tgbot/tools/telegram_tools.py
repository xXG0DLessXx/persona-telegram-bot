"""Tools that act inside Telegram: polls, chat/member info, muting and the bot's ignore list."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from telegram.error import BadRequest, Forbidden

from ..moderation import format_remaining, parse_duration
from .base import Tool, ToolContext, ToolError

MAX_IGNORE = timedelta(hours=24)
MAX_MUTE = timedelta(days=7)


async def create_poll(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    question = str(args["question"]).strip()
    options = list(dict.fromkeys(str(o).strip() for o in args["options"] if str(o).strip()))
    if not question or len(question) > 300:
        raise ToolError("The question must be 1-300 characters.")
    if not 2 <= len(options) <= 10:
        raise ToolError("A poll needs 2-10 different options.")
    if any(len(o) > 100 for o in options):
        raise ToolError("Each option can be at most 100 characters.")
    await ctx.io.send_poll(
        ctx.chat_id,
        question,
        options,
        thread_id=ctx.thread_id,
        anonymous=bool(args.get("is_anonymous", True)),
        multiple=bool(args.get("allows_multiple_answers", False)),
    )
    ctx.side_effects.append(f"poll: {question}")
    return {"status": "poll posted", "question": question, "options": options}


async def get_chat_info(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    chat = await ctx.io.get_chat(ctx.chat_id)
    count = await ctx.io.get_member_count(ctx.chat_id)
    return {
        "id": chat.id,
        "title": chat.title,
        "type": chat.type,
        "description": getattr(chat, "description", None),
        "member_count": count,
    }


async def get_user_info(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    user_id = int(args["user_id"])
    try:
        member = await ctx.io.get_chat_member(ctx.chat_id, user_id)
    except BadRequest as exc:
        raise ToolError("That user is not in this chat.") from exc
    user = member.user
    info: dict[str, Any] = {
        "id": user.id,
        "name": user.full_name,
        "username": f"@{user.username}" if user.username else None,
        "is_bot": user.is_bot,
        "is_premium": bool(user.is_premium),
        "language": user.language_code,
        "status": member.status,
    }
    if member.status in ("administrator", "creator"):
        info["title"] = getattr(member, "custom_title", None)
    until = getattr(member, "until_date", None)
    if member.status in ("restricted", "kicked"):
        info["restricted_until"] = until.isoformat() if until else "permanent"
    if args.get("fetch_profile_photos"):
        try:
            info["profile_photo_count"] = await ctx.io.profile_photo_count(user_id)
        except (BadRequest, Forbidden):
            info["profile_photo_count"] = None
    return info


async def restrict_user(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    user_id = int(args["user_id"])
    if user_id == ctx.bot_id:
        raise ToolError("You cannot mute yourself.")
    if ctx.settings.is_owner(user_id):
        raise ToolError("The bot owner cannot be muted.")
    try:
        duration = min(parse_duration(str(args.get("duration") or "1h")), MAX_MUTE)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    me = await ctx.io.get_chat_member(ctx.chat_id, ctx.bot_id)
    if me.status not in ("administrator", "creator") or not getattr(me, "can_restrict_members", False):
        raise ToolError("You need to be an admin with the right to restrict members here.")
    try:
        target = await ctx.io.get_chat_member(ctx.chat_id, user_id)
    except BadRequest as exc:
        raise ToolError("That user is not in this chat.") from exc
    if target.status in ("administrator", "creator"):
        raise ToolError("Admins cannot be muted.")
    until = datetime.now(UTC) + duration
    await ctx.io.restrict_member(ctx.chat_id, user_id, until)
    return {
        "status": "muted",
        "user": target.user.full_name,
        "for": format_remaining(duration),
        "reason": args.get("reason"),
    }


async def manage_ignored_user(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    user_id = int(args["user_id"])
    action = str(args["action"]).lower()
    if user_id == ctx.bot_id:
        raise ToolError("You cannot ignore yourself.")
    if ctx.settings.is_owner(user_id):
        raise ToolError("The bot owner cannot be ignored.")
    if action in ("block", "ignore"):
        try:
            duration = parse_duration(str(args.get("duration") or "24h"))
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        capped = duration > MAX_IGNORE
        duration = min(duration, MAX_IGNORE)
        await ctx.ignore_list.add(user_id, duration, args.get("reason"))
        return {"status": "ignored", "for": format_remaining(duration), "capped_at_24h": capped}
    if action in ("unblock", "unignore"):
        removed = await ctx.ignore_list.remove(user_id)
        return {"status": "unignored" if removed else "was not ignored"}
    raise ToolError("action must be 'block' or 'unblock'.")


TOOLS = [
    Tool(
        name="create_poll_in_chat",
        description="Post a poll in this chat.",
        parameters={
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "Max 300 characters."},
                "options": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 10},
                "is_anonymous": {"type": "boolean", "default": True},
                "allows_multiple_answers": {"type": "boolean", "default": False},
            },
            "required": ["question", "options"],
        },
        handler=create_poll,
    ),
    Tool(
        name="get_chat_info",
        description="Title, type, description and member count of this group.",
        parameters={"type": "object", "properties": {}},
        handler=get_chat_info,
        group_only=True,
    ),
    Tool(
        name="get_user_info",
        description="Profile and status (member, admin, muted...) of someone in this group, by user id.",
        parameters={
            "type": "object",
            "properties": {
                "user_id": {"type": "integer"},
                "fetch_profile_photos": {"type": "boolean", "default": False},
            },
            "required": ["user_id"],
        },
        handler=get_user_info,
        group_only=True,
    ),
    Tool(
        name="restrict_user_in_chat",
        description=("Mute someone in this group for a while (needs admin rights). Keep it short unless it's serious."),
        parameters={
            "type": "object",
            "properties": {
                "user_id": {"type": "integer"},
                "duration": {"type": "string", "description": "e.g. '30m', '2h', '1d' (max 7d). Default 1h."},
                "reason": {"type": "string"},
            },
            "required": ["user_id"],
        },
        handler=restrict_user,
        group_only=True,
    ),
    Tool(
        name="manage_ignored_user",
        description=("Ignore someone's messages everywhere for up to 24h, or stop ignoring them."),
        parameters={
            "type": "object",
            "properties": {
                "user_id": {"type": "integer"},
                "action": {"type": "string", "enum": ["block", "unblock"]},
                "duration": {"type": "string", "description": "e.g. '30m', '5h'. Max 24h. Default 24h."},
                "reason": {"type": "string"},
            },
            "required": ["user_id", "action"],
        },
        handler=manage_ignored_user,
    ),
]
