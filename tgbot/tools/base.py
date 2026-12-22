"""Tool registry and execution."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import httpx

from ..config import Settings
from ..providers.base import ToolSpec

if TYPE_CHECKING:
    from ..moderation import IgnoreList
    from ..storage.db import Database
    from ..telegram.io import TelegramIO
    from .image_gen import ImageGenerator

log = logging.getLogger(__name__)

USER_AGENT = "persona-telegram-bot/2.0"


@dataclass(slots=True)
class ToolContext:
    chat_id: int
    thread_id: int | None
    is_group: bool
    speaker_id: int
    speaker_name: str
    bot_id: int
    settings: Settings
    db: Database
    http: httpx.AsyncClient
    io: TelegramIO
    ignore_list: IgnoreList
    images: ImageGenerator | None = None
    # Things a tool already showed in the chat (images, polls) so the reply can mention them.
    side_effects: list[str] = field(default_factory=list)


Handler = Callable[[ToolContext, dict[str, Any]], Awaitable[Any]]


class ToolError(Exception):
    """An expected failure; the message is shown to the model."""


@dataclass(slots=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Handler
    group_only: bool = False
    timeout: float = 30.0
    available: Callable[[Settings], bool] = lambda _settings: True

    def spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description, self.parameters)


LEGACY_NAMES = {"generate_anime_image": "generate_image"}


def normalise_tool_names(names: list[str] | None) -> set[str] | None:
    if names is None:
        return None
    return {LEGACY_NAMES.get(n, n) for n in names}


class ToolRegistry:
    def __init__(self, tools: list[Tool]) -> None:
        self.tools = {t.name: t for t in tools}

    def select(self, settings: Settings, *, is_group: bool) -> list[Tool]:
        if not settings.enable_tool_use:
            return []
        wanted = normalise_tool_names(settings.active_tools)
        selected = []
        for tool in self.tools.values():
            if wanted is not None and tool.name not in wanted:
                continue
            if tool.group_only and not is_group:
                continue
            if not tool.available(settings):
                continue
            selected.append(tool)
        return selected

    def unknown_names(self, names: list[str] | None) -> list[str]:
        wanted = normalise_tool_names(names) or set()
        return sorted(n for n in wanted if n not in self.tools)

    async def run(self, name: str, ctx: ToolContext, arguments: dict[str, Any], allowed: set[str]) -> str:
        tool = self.tools.get(name)
        if tool is None or name not in allowed:
            return json.dumps({"error": f"Tool '{name}' is not available."})
        if "_invalid_arguments" in arguments:
            return json.dumps({"error": "Arguments were not valid JSON."})
        try:
            result = await asyncio.wait_for(tool.handler(ctx, arguments), timeout=tool.timeout)
        except ToolError as exc:
            return json.dumps({"error": str(exc)})
        except TimeoutError:
            log.warning("tool %s timed out", name)
            return json.dumps({"error": f"'{name}' took too long."})
        except (TypeError, ValueError, KeyError) as exc:
            log.info("tool %s rejected arguments %s: %s", name, arguments, exc)
            return json.dumps({"error": f"Invalid arguments: {exc}"})
        except httpx.HTTPError as exc:
            log.warning("tool %s network error: %s", name, exc)
            return json.dumps({"error": "The service could not be reached."})
        except Exception:
            log.exception("tool %s failed", name)
            return json.dumps({"error": f"'{name}' failed unexpectedly."})
        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False, default=str)
