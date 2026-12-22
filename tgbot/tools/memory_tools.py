"""Long-term memory the character keeps itself (replaces the memory Shapes.inc used to provide)."""

from __future__ import annotations

from typing import Any

from .base import Tool, ToolContext, ToolError

MAX_MEMORY_CHARS = 300


async def remember(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    note = " ".join(str(args["note"]).split())
    if not note:
        raise ToolError("Nothing to remember.")
    if len(note) > MAX_MEMORY_CHARS:
        note = note[:MAX_MEMORY_CHARS].rstrip() + "…"
    about = args.get("about_user_id")
    if about in (None, "", 0):
        about_id: int | None = None if args.get("about_chat") else ctx.speaker_id
    else:
        about_id = int(about)
    memory_id = await ctx.db.add_memory(note, user_id=about_id, chat_id=ctx.chat_id if about_id is None else None)
    return {"status": "saved", "id": memory_id}


async def forget_memory(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    removed = await ctx.db.delete_memory(int(args["memory_id"]))
    return {"status": "forgotten" if removed else "no such memory"}


TOOLS = [
    Tool(
        name="remember",
        description=(
            "Keep a short lasting note: about the person you're talking to (default), someone else by id, or "
            "this group. Use for names, preferences, plans, important events. Not for small talk."
        ),
        parameters={
            "type": "object",
            "properties": {
                "note": {"type": "string", "description": "One short fact, e.g. 'Has a cat named Miso'."},
                "about_user_id": {"type": "integer", "description": "Only if it's about someone else."},
                "about_chat": {"type": "boolean", "description": "True if it's about the group as a whole."},
            },
            "required": ["note"],
        },
        handler=remember,
        available=lambda s: s.memory_enabled,
        timeout=10.0,
    ),
    Tool(
        name="forget_memory",
        description="Delete a remembered note that is wrong or outdated, by its [id].",
        parameters={
            "type": "object",
            "properties": {"memory_id": {"type": "integer"}},
            "required": ["memory_id"],
        },
        handler=forget_memory,
        available=lambda s: s.memory_enabled,
        timeout=10.0,
    ),
]
