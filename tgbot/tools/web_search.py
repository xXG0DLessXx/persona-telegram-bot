"""Web search. v1 scraped duckduckgo.com/html, which now answers bots with an "anomaly" challenge.

Backends, first configured wins:
- SearXNG (``SEARXNG_URL``, self-hosted, JSON output enabled) - free, recommended
- Brave Search API (``BRAVE_SEARCH_API_KEY``)
- Wikipedia search (keyless fallback; encyclopedic topics only)
"""

from __future__ import annotations

import html
import re
from typing import Any

from .base import USER_AGENT, Tool, ToolContext, ToolError

MAX_RESULTS = 5
_TAGS = re.compile(r"<[^>]+>")


def _clean(text: Any) -> str:
    return html.unescape(_TAGS.sub("", str(text or ""))).strip()


def backend_name(ctx_settings: Any) -> str:
    if ctx_settings.searxng_url:
        return "searxng"
    if ctx_settings.brave_search_api_key:
        return "brave"
    return "wikipedia"


async def search_searxng(ctx: ToolContext, query: str, time_range: str | None) -> list[dict[str, str]]:
    assert ctx.settings.searxng_url
    params: dict[str, Any] = {"q": query, "format": "json"}
    if time_range:
        params["time_range"] = time_range
    resp = await ctx.http.get(ctx.settings.searxng_url.rstrip("/") + "/search", params=params)
    if resp.status_code == 403:
        raise ToolError("SearXNG refused JSON output; enable 'json' in search.formats of settings.yml.")
    resp.raise_for_status()
    return [
        {"title": _clean(r.get("title")), "url": str(r.get("url", "")), "snippet": _clean(r.get("content"))}
        for r in (resp.json().get("results") or [])[:MAX_RESULTS]
    ]


async def search_brave(ctx: ToolContext, query: str, time_range: str | None) -> list[dict[str, str]]:
    assert ctx.settings.brave_search_api_key
    params: dict[str, Any] = {"q": query, "count": MAX_RESULTS}
    if time_range:
        params["freshness"] = {"day": "pd", "week": "pw", "month": "pm", "year": "py"}[time_range]
    resp = await ctx.http.get(
        "https://api.search.brave.com/res/v1/web/search",
        params=params,
        headers={
            "Accept": "application/json",
            "X-Subscription-Token": ctx.settings.brave_search_api_key.get_secret_value(),
        },
    )
    resp.raise_for_status()
    results = (resp.json().get("web") or {}).get("results") or []
    return [
        {
            "title": _clean(r.get("title")),
            "url": str(r.get("url", "")),
            "snippet": _clean(r.get("description")),
        }
        for r in results[:MAX_RESULTS]
    ]


async def search_wikipedia(ctx: ToolContext, query: str, language: str) -> list[dict[str, str]]:
    lang = language if re.fullmatch(r"[a-z]{2,3}", language or "") else "en"
    resp = await ctx.http.get(
        f"https://{lang}.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "srlimit": MAX_RESULTS,
        },
        headers={"User-Agent": USER_AGENT},
    )
    resp.raise_for_status()
    hits = (resp.json().get("query") or {}).get("search") or []
    return [
        {
            "title": str(h.get("title", "")),
            "url": f"https://{lang}.wikipedia.org/wiki/" + str(h.get("title", "")).replace(" ", "_"),
            "snippet": _clean(h.get("snippet")),
        }
        for h in hits
    ]


async def _handler(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    query = str(args["query"]).strip()
    if not query:
        raise ToolError("Empty query.")
    site = str(args.get("site") or "").strip()
    if site:
        query = f"{query} site:{site}"
    time_range = args.get("time_range") or None
    if time_range not in (None, "day", "week", "month", "year"):
        time_range = None
    backend = backend_name(ctx.settings)
    if backend == "searxng":
        results = await search_searxng(ctx, query, time_range)
    elif backend == "brave":
        results = await search_brave(ctx, query, time_range)
    else:
        results = await search_wikipedia(ctx, str(args["query"]), str(args.get("language") or "en"))
    if not results:
        return {"query": query, "results": [], "note": "No results."}
    return {"query": query, "source": backend, "results": results}


TOOL = Tool(
    name="web_search",
    description="Search the web for current or unknown information. Returns titles, links and snippets.",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "site": {
                "type": "string",
                "description": "Optional domain to limit results to, e.g. 'reddit.com'.",
            },
            "time_range": {"type": "string", "enum": ["day", "week", "month", "year"]},
            "language": {"type": "string", "description": "Two-letter language code, e.g. 'en', 'de'."},
        },
        "required": ["query"],
    },
    handler=_handler,
)
