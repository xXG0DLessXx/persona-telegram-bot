"""Weather from Open-Meteo (keyless). Geocoding: Open-Meteo first, Nominatim (OpenStreetMap) as fallback."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from .base import USER_AGENT, Tool, ToolContext, ToolError

WEATHER_CODES = {
    0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "freezing fog",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 56: "freezing drizzle", 57: "heavy freezing drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "heavy freezing rain",
    71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light showers", 81: "showers",
    82: "violent showers", 85: "light snow showers", 86: "heavy snow showers", 95: "thunderstorm",
    96: "thunderstorm with hail", 99: "severe thunderstorm",
}  # fmt: skip

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


async def geocode(ctx: ToolContext, location: str) -> tuple[float, float, str]:
    name = location.split(",")[0].strip()
    resp = await ctx.http.get(GEOCODE_URL, params={"name": name, "count": 5, "format": "json"})
    resp.raise_for_status()
    results = resp.json().get("results") or []
    if results:
        # Prefer a hit whose country matches what the user wrote after the comma.
        hint = location.split(",", 1)[1].strip().lower() if "," in location else ""
        best = next(
            (
                r
                for r in results
                if hint and hint in (str(r.get("country", "")) + str(r.get("country_code", ""))).lower()
            ),
            results[0],
        )
        label = ", ".join(str(p) for p in (best.get("name"), best.get("admin1"), best.get("country")) if p)
        return float(best["latitude"]), float(best["longitude"]), label
    resp = await ctx.http.get(
        NOMINATIM_URL,
        params={"q": location, "format": "json", "limit": 1},
        headers={"User-Agent": USER_AGENT},
    )
    resp.raise_for_status()
    data = resp.json()
    if not data:
        raise ToolError(f"Could not find a place called '{location}'.")
    return float(data[0]["lat"]), float(data[0]["lon"]), str(data[0].get("display_name", location))


def _condition(code: Any) -> str:
    try:
        return WEATHER_CODES.get(int(code), "unknown")
    except (TypeError, ValueError):
        return "unknown"


def _local_hour(data: dict[str, Any]) -> str:
    offset = int(data.get("utc_offset_seconds") or 0)
    return (datetime.now(UTC) + timedelta(seconds=offset)).strftime("%Y-%m-%dT%H:00")


def format_weather(
    data: dict[str, Any], timeframe: str, unit_symbol: str, hours: int | None, now_hour: str | None = None
) -> dict[str, Any]:
    out: dict[str, Any] = {"timezone": data.get("timezone")}
    if timeframe == "current":
        cur = data.get("current") or {}
        out["current"] = {
            "time": cur.get("time"),
            "temperature": f"{cur.get('temperature_2m')}{unit_symbol}",
            "feels_like": f"{cur.get('apparent_temperature')}{unit_symbol}",
            "humidity": f"{cur.get('relative_humidity_2m')}%",
            "precipitation": f"{cur.get('precipitation')} mm",
            "wind": f"{cur.get('wind_speed_10m')} km/h",
            "condition": _condition(cur.get("weather_code")),
        }
    elif timeframe == "hourly":
        h = data.get("hourly") or {}
        times = h.get("time") or []
        now_hour = now_hour or _local_hour(data)
        start = next((i for i, t in enumerate(times) if t >= now_hour), 0)
        rows = []
        if hours is not None:
            indices: Any = [start + hours] if start + hours < len(times) else []
        else:
            indices = range(start, min(len(times), start + 48), 3)
        for i in indices:
            rows.append(
                {
                    "time": times[i],
                    "temperature": f"{h['temperature_2m'][i]}{unit_symbol}",
                    "precipitation_chance": f"{h['precipitation_probability'][i]}%",
                    "condition": _condition(h["weather_code"][i]),
                }
            )
        out["hourly"] = rows
    else:
        d = data.get("daily") or {}
        out["daily"] = [
            {
                "date": day,
                "high": f"{d['temperature_2m_max'][i]}{unit_symbol}",
                "low": f"{d['temperature_2m_min'][i]}{unit_symbol}",
                "precipitation_chance": f"{d['precipitation_probability_max'][i]}%",
                "condition": _condition(d["weather_code"][i]),
            }
            for i, day in enumerate(d.get("time") or [])
        ]
    return out


async def _handler(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    location = str(args["location"]).strip()
    if not location:
        raise ToolError("A location is required.")
    timeframe = str(args.get("timeframe") or "current")
    if timeframe not in ("current", "hourly", "daily"):
        raise ToolError("timeframe must be current, hourly or daily.")
    unit = "fahrenheit" if str(args.get("unit", "celsius")).lower().startswith("f") else "celsius"
    days = max(1, min(16, int(args.get("forecast_days") or 1)))
    hours = args.get("hours_ahead")
    hours = int(hours) if hours is not None else None
    if hours is not None:
        hours = max(0, min(hours, 16 * 24 - 1))
        days = min(16, max(days, hours // 24 + 2))

    lat, lon, label = await geocode(ctx, location)
    params: dict[str, Any] = {
        "latitude": lat,
        "longitude": lon,
        "timezone": "auto",
        "forecast_days": days,
        "temperature_unit": unit,
    }
    if timeframe == "current":
        params["current"] = (
            "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weather_code,wind_speed_10m"
        )
    elif timeframe == "hourly":
        params["hourly"] = "temperature_2m,precipitation_probability,weather_code"
    else:
        params["daily"] = "temperature_2m_max,temperature_2m_min,weather_code,precipitation_probability_max"
    resp = await ctx.http.get(FORECAST_URL, params=params)
    resp.raise_for_status()
    result = format_weather(resp.json(), timeframe, "°F" if unit == "fahrenheit" else "°C", hours)
    result["location"] = label
    return result


TOOL = Tool(
    name="get_weather",
    description="Current weather or a forecast (hourly or daily, up to 16 days) for any place.",
    parameters={
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "City, optionally with country, e.g. 'Berlin, Germany'",
            },
            "timeframe": {"type": "string", "enum": ["current", "hourly", "daily"], "default": "current"},
            "hours_ahead": {
                "type": "integer",
                "description": "For hourly: a single hour from now (0 = now).",
            },
            "forecast_days": {"type": "integer", "minimum": 1, "maximum": 16, "default": 1},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "default": "celsius"},
        },
        "required": ["location"],
    },
    handler=_handler,
)
