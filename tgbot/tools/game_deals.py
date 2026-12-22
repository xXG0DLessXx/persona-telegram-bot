"""Free game giveaways from the GamerPower API (keyless)."""

from __future__ import annotations

from typing import Any

from .base import Tool, ToolContext, ToolError

BASE = "https://www.gamerpower.com/api"
PLATFORMS = [
    "pc", "steam", "epic-games-store", "ubisoft", "gog", "itchio", "ps4", "ps5", "xbox-one", "xbox-series-xs",
    "switch", "android", "ios", "vr", "battlenet", "origin", "drm-free", "xbox-360",
]  # fmt: skip


async def _handler(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    platform, kind = args.get("platform"), args.get("type")
    if platform:
        if platform not in PLATFORMS:
            raise ToolError(f"Unknown platform. Use one of: {', '.join(PLATFORMS)}")
        params["platform"] = platform
    if kind:
        params["type"] = kind
    if args.get("deal_id") is not None:
        resp = await ctx.http.get(f"{BASE}/giveaway", params={"id": int(args["deal_id"])})
        if resp.status_code == 404:
            return {"result": "No giveaway with that id."}
        resp.raise_for_status()
        d = resp.json()
        keys = (
            "id",
            "title",
            "worth",
            "description",
            "instructions",
            "platforms",
            "end_date",
            "open_giveaway_url",
        )
        return {"giveaway": {k: d.get(k) for k in keys}}
    if args.get("fetch_worth"):
        resp = await ctx.http.get(f"{BASE}/worth", params=params)
        resp.raise_for_status()
        return {"worth": resp.json()}
    if args.get("sort_by"):
        params["sort-by"] = args["sort_by"]
    resp = await ctx.http.get(f"{BASE}/giveaways", params=params)
    if resp.status_code == 201:  # GamerPower answers 201 with a status message when nothing matches
        return {"giveaways": [], "note": "No giveaways match."}
    resp.raise_for_status()
    items = resp.json()
    if not isinstance(items, list):
        return {"giveaways": [], "note": "No giveaways match."}
    return {
        "giveaways": [
            {
                "id": i.get("id"),
                "title": i.get("title"),
                "worth": i.get("worth"),
                "platforms": i.get("platforms"),
                "end_date": i.get("end_date"),
                "url": i.get("open_giveaway_url"),
            }
            for i in items[:10]
        ]
    }


TOOL = Tool(
    name="get_game_deals",
    description="Current free game giveaways (list, details of one by id, or total worth of all giveaways).",
    parameters={
        "type": "object",
        "properties": {
            "deal_id": {"type": "integer", "description": "Id from an earlier list, for details."},
            "fetch_worth": {"type": "boolean", "description": "True for count and total USD value instead."},
            "platform": {"type": "string", "enum": PLATFORMS},
            "type": {"type": "string", "enum": ["game", "loot", "beta"]},
            "sort_by": {"type": "string", "enum": ["date", "value", "popularity"]},
        },
    },
    handler=_handler,
)
