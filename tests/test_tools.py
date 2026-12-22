"""Tools with mocked HTTP (httpx.MockTransport) and a fake Telegram."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from tgbot.tools import default_registry
from tgbot.tools.base import ToolContext, ToolError
from tgbot.tools.calculator import evaluate
from tgbot.tools.weather import format_weather

from .conftest import BOT_ID, make_settings


def ctx(services, handler=None, **settings) -> ToolContext:
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler or (lambda r: httpx.Response(500))))
    return ToolContext(
        chat_id=-100, thread_id=3, is_group=True, speaker_id=7, speaker_name="Alice", bot_id=BOT_ID,
        settings=make_settings(bot_owners="1", **settings), db=services.db, http=http, io=services.io,
        ignore_list=services.ignore_list,
    )  # fmt: skip


async def run(services, name, args, handler=None, **settings) -> dict:
    registry = default_registry()
    out = await registry.run(name, ctx(services, handler, **settings), args, {name})
    return json.loads(out)


@pytest.mark.parametrize(
    ("expr", "result"),
    [("2^10", "1024"), ("(5*8-3)/2", "18.5"), ("sqrt(2)**2", "2"), ("10 // 3 + 10 % 3", "4"), ("-0.0", "0")],
)
def test_calculator(expr: str, result: str) -> None:
    assert evaluate(expr) == result


@pytest.mark.parametrize("expr", ["9**9**9", "__import__('os')", "factorial(10000)", "1/0", "a+1", "(1"])
def test_calculator_rejects_dangerous_or_invalid(expr: str) -> None:
    with pytest.raises(ToolError):
        evaluate(expr)


def test_registry_selection(services) -> None:
    registry = default_registry()
    assert registry.select(make_settings(), is_group=True) == []  # ENABLE_TOOL_USE defaults to off
    on = make_settings(enable_tool_use=True)
    group = {t.name for t in registry.select(on, is_group=True)}
    private = {t.name for t in registry.select(on, is_group=False)}
    assert "restrict_user_in_chat" in group and "restrict_user_in_chat" not in private
    assert "generate_image" not in group  # needs IMAGE_MODEL
    legacy = make_settings(enable_tool_use=True, active_tools="calculator,generate_anime_image", image_model="m")
    assert {t.name for t in registry.select(legacy, is_group=False)} == {"calculator", "generate_image"}
    assert registry.unknown_names(["calculator", "bing"]) == ["bing"]


async def test_weather_geocodes_and_formats(services) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding" in request.url.host:
            return httpx.Response(200, json={"results": [
                {"name": "Paris", "country": "United States", "country_code": "US", "latitude": 33.6,
                 "longitude": -95.5},
                {"name": "Paris", "country": "France", "country_code": "FR", "latitude": 48.8, "longitude": 2.3},
            ]})  # fmt: skip
        assert request.url.params["latitude"] == "48.8"
        return httpx.Response(200, json={"timezone": "Europe/Paris", "current": {
            "time": "2026-12-22T10:00", "temperature_2m": 3.1, "apparent_temperature": 0.5,
            "relative_humidity_2m": 80, "precipitation": 0, "wind_speed_10m": 12, "weather_code": 61}})  # fmt: skip

    out = await run(services, "get_weather", {"location": "Paris, France"}, handler)
    assert out["location"] == "Paris, France" and out["current"]["condition"] == "light rain"


def test_weather_hourly_starts_now() -> None:
    hourly = {
        "time": [f"2026-12-22T{h:02d}:00" for h in range(24)],
        "temperature_2m": list(range(24)),
        "precipitation_probability": [0] * 24,
        "weather_code": [0] * 24,
    }
    out = format_weather({"hourly": hourly}, "hourly", "°C", 2, now_hour="2026-12-22T10:00")
    assert out["hourly"] == [
        {"time": "2026-12-22T12:00", "temperature": "12°C", "precipitation_chance": "0%", "condition": "clear"}
    ]


DDG_PAGE = """<div class="result results_links"><div class="links_main links_deep result__body">
<h2 class="result__title"><a rel="nofollow" class="result__a"
 href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fopen-meteo.com%2F&amp;rut=x">Open-Meteo &amp; <b>Weather</b></a></h2>
<a class="result__snippet" href="#">Free <b>weather</b> API</a></div></div>
<div class="result__body"><a class="result__a" href="https://duckduckgo.com/y.js?ad=1">Ad</a></div>"""


async def test_web_search_backends(services) -> None:
    def ddg(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "duckduckgo.com" and request.url.params["kp"] == "-2"
        assert request.headers["User-Agent"].startswith("python-httpx/")
        return httpx.Response(200, text=DDG_PAGE)

    out = await run(services, "web_search", {"query": "weather api"}, ddg)
    assert out["source"] == "duckduckgo" and out["results"] == [
        {"title": "Open-Meteo & Weather", "url": "https://open-meteo.com/", "snippet": "Free weather API"}]  # fmt: skip

    # DuckDuckGo's bot check (HTTP 202): Wikipedia answers instead.
    def wiki(request: httpx.Request) -> httpx.Response:
        if request.url.host == "duckduckgo.com":
            return httpx.Response(202, text="<html>anomaly</html>")
        assert request.url.host == "de.wikipedia.org"
        return httpx.Response(
            200, json={"query": {"search": [{"title": "Komet", "snippet": "<b>Ein</b> K&ouml;rper"}]}}
        )

    out = await run(services, "web_search", {"query": "Komet", "language": "de"}, wiki)
    assert out["source"] == "wikipedia" and out["results"][0] == {
        "title": "Komet", "url": "https://de.wikipedia.org/wiki/Komet", "snippet": "Ein Körper"}  # fmt: skip

    def searx(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/search" and request.url.params["format"] == "json"
        return httpx.Response(200, json={"results": [{"title": "T", "url": "https://x", "content": "c"}]})

    out = await run(
        services, "web_search", {"query": "q", "time_range": "week"}, searx, searxng_url="http://searx:8080"
    )
    assert out["source"] == "searxng" and out["results"][0]["url"] == "https://x"

    def brave(request: httpx.Request) -> httpx.Response:
        assert request.headers["X-Subscription-Token"] == "brave-key"
        return httpx.Response(200, json={"web": {"results": [{"title": "B", "url": "u", "description": "d"}]}})

    out = await run(services, "web_search", {"query": "q"}, brave, brave_search_api_key="brave-key")
    assert out["source"] == "brave"
    out = await run(services, "web_search", {"query": "q"}, lambda r: httpx.Response(503))
    assert out == {"error": "The service could not be reached."}


async def test_game_deals(services) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/worth"):
            return httpx.Response(200, json={"active_giveaways_number": 3, "worth_estimation_usd": "9.99"})
        assert request.url.params["platform"] == "steam"
        return httpx.Response(200, json=[{"id": 1, "title": "Game", "open_giveaway_url": "u", "extra": "x"}])

    out = await run(services, "get_game_deals", {"platform": "steam"}, handler)
    assert out["giveaways"][0]["title"] == "Game" and "extra" not in out["giveaways"][0]
    assert (await run(services, "get_game_deals", {"fetch_worth": True}, handler))["worth"][
        "active_giveaways_number"
    ] == 3
    assert "Unknown platform" in (await run(services, "get_game_deals", {"platform": "amiga"}))["error"]


def member(status: str, user_id: int, **extra) -> SimpleNamespace:
    user = SimpleNamespace(id=user_id, full_name=f"User {user_id}", username=None, is_bot=False, is_premium=False,
                           language_code="en")  # fmt: skip
    return SimpleNamespace(status=status, user=user, **extra)


async def test_moderation_tools_safety(services) -> None:
    services.io.members = {
        BOT_ID: member("administrator", BOT_ID, can_restrict_members=True),
        5: member("member", 5),
        6: member("administrator", 6, can_restrict_members=False, custom_title="mod"),
    }
    assert (await run(services, "restrict_user_in_chat", {"user_id": 5, "duration": "2h"}))["status"] == "muted"
    assert services.io.restricted == [5]
    assert "Admins" in (await run(services, "restrict_user_in_chat", {"user_id": 6}))["error"]
    assert "owner" in (await run(services, "restrict_user_in_chat", {"user_id": 1}))["error"]
    assert "yourself" in (await run(services, "restrict_user_in_chat", {"user_id": BOT_ID}))["error"]

    out = await run(services, "manage_ignored_user", {"user_id": 5, "action": "block", "duration": "3d"})
    assert out["capped_at_24h"] and await services.ignore_list.is_ignored(5)
    assert "owner" in (await run(services, "manage_ignored_user", {"user_id": 1, "action": "block"}))["error"]
    assert (await run(services, "manage_ignored_user", {"user_id": 5, "action": "unblock"}))["status"] == "unignored"

    info = await run(services, "get_user_info", {"user_id": 6})
    assert info["status"] == "administrator" and info["title"] == "mod"


async def test_poll_validation_and_posting(services) -> None:
    out = await run(services, "create_poll_in_chat", {"question": "Tea?", "options": ["yes", "yes", "no"]})
    assert out["options"] == ["yes", "no"] and services.io.polls == [(-100, "Tea?", ["yes", "no"])]
    assert "2-10" in (await run(services, "create_poll_in_chat", {"question": "Q", "options": ["only"]}))["error"]
    assert "Invalid arguments" in (await run(services, "create_poll_in_chat", {"question": "Q"}))["error"]
