"""Native Anthropic Messages API adapter (official ``anthropic`` SDK, API version 2026-10-21).

Note: that API version rejects ``temperature``/``top_p``/``top_k``, so LLM_TEMPERATURE is ignored here.
"""

from __future__ import annotations

import logging
from typing import Any

import anthropic
from anthropic import AsyncAnthropic

from .base import (
    ChatRequest,
    ChatResponse,
    ImagePart,
    Message,
    ProviderError,
    TextPart,
    ToolCall,
    Usage,
    merge_consecutive,
)

log = logging.getLogger(__name__)

ANTHROPIC_IMAGE_TYPES = {"image/jpeg", "image/png", "image/gif", "image/webp"}


def _user_blocks(msg: Message, vision: bool) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for part in msg.parts:
        if isinstance(part, TextPart):
            if part.text.strip():
                blocks.append({"type": "text", "text": part.text})
        elif isinstance(part, ImagePart) and vision and part.mime_type in ANTHROPIC_IMAGE_TYPES:
            blocks.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": part.mime_type, "data": part.b64()},
                }
            )
    return blocks


def to_anthropic_messages(messages: list[Message], vision: bool = True) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in merge_consecutive(messages):
        if msg.role == "tool":
            block = {"type": "tool_result", "tool_use_id": msg.tool_call_id, "content": msg.text or "(empty)"}
            # All results of one assistant turn go into a single user message.
            if out and out[-1]["role"] == "user" and out[-1].get("_tool_results"):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block], "_tool_results": True})
            continue
        if msg.role == "assistant":
            blocks: list[dict[str, Any]] = []
            if msg.text.strip():
                blocks.append({"type": "text", "text": msg.text})
            for call in msg.tool_calls:
                blocks.append({"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments})
            if blocks:
                out.append({"role": "assistant", "content": blocks})
            continue
        blocks = _user_blocks(msg, vision)
        if not blocks:
            continue
        if out and out[-1]["role"] == "user":
            # A user turn right after tool results (or another user turn): append to it.
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": "user", "content": blocks})
    for entry in out:
        entry.pop("_tool_results", None)
    return out


def map_anthropic_error(exc: Exception) -> ProviderError:
    if isinstance(exc, anthropic.APITimeoutError):
        return ProviderError("The model took too long to answer.", retryable=True)
    if isinstance(exc, anthropic.APIConnectionError):
        return ProviderError("Could not reach the model server.", retryable=True)
    if isinstance(exc, anthropic.APIStatusError):
        status = exc.status_code
        retryable = status in (408, 409, 429, 529) or status >= 500
        return ProviderError(f"Anthropic error {status}: {exc.message}", retryable=retryable, status=status)
    return ProviderError(str(exc))


class AnthropicProvider:
    def __init__(
        self,
        *,
        api_key: str | None,
        model: str,
        base_url: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 2,
        vision: bool = True,
        client: AsyncAnthropic | None = None,
    ) -> None:
        self.name = "anthropic"
        self.model = model
        self.supports_vision = vision
        self.client = client or AsyncAnthropic(
            api_key=api_key, base_url=base_url, timeout=timeout, max_retries=max_retries
        )

    async def chat(self, request: ChatRequest) -> ChatResponse:
        params: dict[str, Any] = {
            "model": request.model or self.model,
            "max_tokens": request.max_tokens,
            "messages": to_anthropic_messages(request.messages, self.supports_vision),
        }
        if request.system:
            params["system"] = request.system
        if request.tools:
            params["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters} for t in request.tools
            ]
        try:
            response = await self.client.messages.create(**params)
        except anthropic.AnthropicError as exc:
            raise map_anthropic_error(exc) from exc

        texts: list[str] = []
        calls: list[ToolCall] = []
        for block in response.content:
            if block.type == "text":
                texts.append(block.text)
            elif block.type == "tool_use":
                calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input or {})))
        usage = Usage(response.usage.input_tokens or 0, response.usage.output_tokens or 0)
        return ChatResponse(
            text="".join(texts).strip(),
            tool_calls=calls,
            usage=usage,
            model=response.model or params["model"],
            finish_reason=response.stop_reason,
        )

    async def aclose(self) -> None:
        await self.client.close()
