"""Image generation through any OpenAI-compatible images API (replaces Perchance and Bing, both now blocked
for server clients). Enabled when IMAGE_MODEL is set."""

from __future__ import annotations

import base64
import logging
import os
from typing import Any

import httpx
import openai
from openai import AsyncOpenAI

from ..config import Settings
from .base import Tool, ToolContext, ToolError

log = logging.getLogger(__name__)

ORIENTATION_SIZES = {"square": "1024x1024", "portrait": "1024x1536", "landscape": "1536x1024"}


class ImageGenerator:
    def __init__(self, client: AsyncOpenAI, model: str, default_size: str, http: httpx.AsyncClient) -> None:
        self.client = client
        self.model = model
        self.default_size = default_size
        self.http = http

    @classmethod
    def from_settings(cls, settings: Settings, http: httpx.AsyncClient) -> ImageGenerator | None:
        if not settings.image_model:
            return None
        # IMAGE_BASE_URL unset = OpenAI itself; then the OpenAI LLM key can be reused.
        key = settings.image_api_key
        if key is None and settings.image_base_url is None and settings.llm_provider == "openai":
            key = settings.llm_api_key
        api_key = key.get_secret_value() if key else os.environ.get("OPENAI_API_KEY", "not-needed")
        client = AsyncOpenAI(api_key=api_key, base_url=settings.image_base_url, timeout=180.0)
        return cls(client, settings.image_model, settings.image_size, http)

    async def generate(self, prompt: str, orientation: str | None = None) -> bytes:
        size = ORIENTATION_SIZES.get(orientation or "", self.default_size)
        try:
            result = await self.client.images.generate(model=self.model, prompt=prompt, size=size, n=1)
        except openai.BadRequestError as exc:
            raise ToolError(f"The image service refused: {exc.message}") from exc
        except openai.OpenAIError as exc:
            log.warning("image generation failed: %s", exc)
            raise ToolError("The image service is not available right now.") from exc
        if not result.data:
            raise ToolError("No image came back.")
        item = result.data[0]
        if item.b64_json:
            return base64.b64decode(item.b64_json)
        if item.url:
            resp = await self.http.get(item.url)
            resp.raise_for_status()
            return resp.content
        raise ToolError("No image came back.")


async def generate_image(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    if ctx.images is None:
        raise ToolError("Image generation is not configured.")
    prompt = str(args["prompt"]).strip()
    if not prompt:
        raise ToolError("Describe the image.")
    data = await ctx.images.generate(prompt, args.get("orientation"))
    await ctx.io.send_photo(ctx.chat_id, data, thread_id=ctx.thread_id)
    ctx.side_effects.append(f"image: {prompt[:200]}")
    return {"status": "image sent to the chat", "prompt": prompt}


TOOL = Tool(
    name="generate_image",
    description="Create a picture from a description and post it in the chat.",
    parameters={
        "type": "object",
        "properties": {
            "prompt": {"type": "string", "description": "Detailed description of the picture."},
            "orientation": {
                "type": "string",
                "enum": ["square", "portrait", "landscape"],
                "default": "square",
            },
        },
        "required": ["prompt"],
    },
    handler=generate_image,
    timeout=180.0,
    available=lambda s: bool(s.image_model),
)
