"""OpenAI Chat Completions adapter. Works with any OpenAI-compatible server (OpenAI, OpenRouter, Groq,
Mistral, xAI, DeepSeek, Together, LM Studio, vLLM, llama.cpp, PersonaForge /v1, ...)."""

from __future__ import annotations

import json
import logging
from typing import Any

import openai
from openai import AsyncOpenAI

from .base import (
    ChatRequest,
    ChatResponse,
    ImagePart,
    Message,
    ProviderError,
    TextPart,
    ToolCall,
    Usage,
    strip_reasoning,
)

log = logging.getLogger(__name__)

OPENAI_DEFAULT_BASE = "https://api.openai.com/v1"


def to_openai_messages(system: str, messages: list[Message], vision: bool = True) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if system:
        out.append({"role": "system", "content": system})
    for msg in messages:
        if msg.role == "tool":
            out.append({"role": "tool", "tool_call_id": msg.tool_call_id, "content": msg.text})
            continue
        if msg.role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": msg.text or None}
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                    }
                    for call in msg.tool_calls
                ]
            elif entry["content"] is None:
                entry["content"] = ""
            out.append(entry)
            continue
        images = msg.images if vision else []
        if not images:
            out.append({"role": "user", "content": msg.text})
            continue
        content: list[dict[str, Any]] = []
        for part in msg.parts:
            if isinstance(part, TextPart):
                content.append({"type": "text", "text": part.text})
            elif isinstance(part, ImagePart):
                content.append({"type": "image_url", "image_url": {"url": part.data_uri()}})
        out.append({"role": "user", "content": content})
    return out


def to_openai_tools(request: ChatRequest) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
        }
        for t in request.tools
    ]


def _parse_arguments(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        log.warning("model sent invalid JSON tool arguments: %.200s", raw)
        return {"_invalid_arguments": raw[:500]}
    return value if isinstance(value, dict) else {"value": value}


def map_openai_error(exc: Exception) -> ProviderError:
    if isinstance(exc, openai.APITimeoutError):
        return ProviderError("The model took too long to answer.", retryable=True)
    if isinstance(exc, openai.APIConnectionError):
        return ProviderError("Could not reach the model server.", retryable=True)
    if isinstance(exc, openai.APIStatusError):
        status = exc.status_code
        retryable = status in (408, 409, 429) or status >= 500
        return ProviderError(f"Model server error {status}: {exc.message}", retryable=retryable, status=status)
    return ProviderError(str(exc))


class OpenAICompatProvider:
    def __init__(
        self,
        *,
        api_key: str | None,
        model: str,
        base_url: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 2,
        vision: bool = True,
        name: str = "openai",
        client: AsyncOpenAI | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self.supports_vision = vision
        self.base_url = base_url
        # Official OpenAI rejects max_tokens on reasoning models; most compatible servers only know max_tokens.
        self._official = base_url is None or base_url.rstrip("/") == OPENAI_DEFAULT_BASE
        self.client = client or AsyncOpenAI(
            api_key=api_key or "not-needed",
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
        )

    async def chat(self, request: ChatRequest) -> ChatResponse:
        params: dict[str, Any] = {
            "model": request.model or self.model,
            "messages": to_openai_messages(request.system, request.messages, self.supports_vision),
        }
        params["max_completion_tokens" if self._official else "max_tokens"] = request.max_tokens
        if request.temperature is not None:
            params["temperature"] = request.temperature
        if request.tools:
            params["tools"] = to_openai_tools(request)
        try:
            response = await self.client.chat.completions.create(**params)
        except openai.OpenAIError as exc:
            raise map_openai_error(exc) from exc

        if not response.choices:
            return ChatResponse(text="", model=response.model or params["model"], finish_reason="empty")
        choice = response.choices[0]
        message = choice.message
        calls = [
            ToolCall(id=tc.id, name=tc.function.name, arguments=_parse_arguments(tc.function.arguments))
            for tc in (message.tool_calls or [])
            if getattr(tc, "function", None) is not None
        ]
        usage = Usage()
        if response.usage:
            usage = Usage(response.usage.prompt_tokens or 0, response.usage.completion_tokens or 0)
        return ChatResponse(
            text=strip_reasoning(message.content or ""),
            tool_calls=calls,
            usage=usage,
            model=response.model or params["model"],
            finish_reason=choice.finish_reason,
        )

    async def aclose(self) -> None:
        await self.client.close()
