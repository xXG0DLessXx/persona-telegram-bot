from . import calculator, game_deals, image_gen, memory_tools, telegram_tools, weather, web_search
from .base import Tool, ToolContext, ToolError, ToolRegistry


def default_registry() -> ToolRegistry:
    return ToolRegistry(
        [
            calculator.TOOL,
            weather.TOOL,
            web_search.TOOL,
            game_deals.TOOL,
            *telegram_tools.TOOLS,
            *memory_tools.TOOLS,
            image_gen.TOOL,
        ]
    )


__all__ = ["Tool", "ToolContext", "ToolError", "ToolRegistry", "default_registry"]
