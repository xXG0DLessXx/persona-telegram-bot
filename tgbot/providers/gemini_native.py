"""Native Google Gemini adapter (official ``google-genai`` SDK, ``generate_content``).

Function calling is manual (automatic function calling disabled). Within a tool loop the model's own
``Content`` is replayed unchanged so thought signatures survive, as the SDK docs require.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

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


def to_gemini_contents(messages: list[Message], vision: bool = True) -> list[types.Content]:
    contents: list[types.Content] = []
    for msg in merge_consecutive(messages):
        if msg.role == "tool":
            part = types.Part.from_function_response(
                name=msg.name or "tool", response={"result": msg.text}, id=_native_id(msg.tool_call_id)
            )
            if contents and contents[-1].role == "user" and _is_function_response(contents[-1]):
                (contents[-1].parts or []).append(part)
            else:
                contents.append(types.Content(role="user", parts=[part]))
            continue
        if msg.role == "assistant":
            if isinstance(msg.raw, types.Content):
                contents.append(msg.raw)
                continue
            parts: list[types.Part] = []
            if msg.text.strip():
                parts.append(types.Part.from_text(text=msg.text))
            for call in msg.tool_calls:
                parts.append(
                    types.Part(
                        function_call=types.FunctionCall(id=_native_id(call.id), name=call.name, args=call.arguments)
                    )
                )
            if parts:
                contents.append(types.Content(role="model", parts=parts))
            continue
        user_parts: list[types.Part] = []
        for p in msg.parts:
            if isinstance(p, TextPart) and p.text.strip():
                user_parts.append(types.Part.from_text(text=p.text))
            elif isinstance(p, ImagePart) and vision:
                user_parts.append(types.Part.from_bytes(data=p.data, mime_type=p.mime_type))
        if user_parts:
            contents.append(types.Content(role="user", parts=user_parts))
    return contents


_GENERATED = "gen_"


def _native_id(call_id: str | None) -> str | None:
    """Ids we invented for calls the API sent without one must not be sent back."""
    if not call_id or call_id.startswith(_GENERATED):
        return None
    return call_id


def _is_function_response(content: types.Content) -> bool:
    return bool(content.parts) and all(p.function_response is not None for p in content.parts or [])


def map_gemini_error(exc: Exception) -> ProviderError:
    if isinstance(exc, genai_errors.APIError):
        code = int(getattr(exc, "code", 0) or 0)
        retryable = code in (408, 429) or code >= 500
        return ProviderError(f"Gemini error {code}: {exc.message}", retryable=retryable, status=code)
    return ProviderError(str(exc), retryable=True)


class GeminiProvider:
    def __init__(
        self,
        *,
        api_key: str | None,
        model: str,
        base_url: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 2,
        vision: bool = True,
        client: genai.Client | None = None,
    ) -> None:
        self.name = "gemini"
        self.model = model
        self.supports_vision = vision
        if client is None:
            http_options = types.HttpOptions(
                timeout=int(timeout * 1000),
                base_url=base_url,
                retry_options=types.HttpRetryOptions(attempts=max_retries + 1),
            )
            client = genai.Client(api_key=api_key, http_options=http_options)
        self.client = client

    async def chat(self, request: ChatRequest) -> ChatResponse:
        config_kwargs: dict[str, Any] = {
            "max_output_tokens": request.max_tokens,
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
        }
        if request.system:
            config_kwargs["system_instruction"] = request.system
        if request.temperature is not None:
            config_kwargs["temperature"] = request.temperature
        if request.tools:
            config_kwargs["tools"] = [
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=t.name, description=t.description, parameters_json_schema=t.parameters
                        )
                        for t in request.tools
                    ]
                )
            ]
        model = request.model or self.model
        try:
            response = await self.client.aio.models.generate_content(
                model=model,
                contents=to_gemini_contents(request.messages, self.supports_vision),
                config=types.GenerateContentConfig(**config_kwargs),
            )
        except genai_errors.APIError as exc:
            raise map_gemini_error(exc) from exc

        usage = Usage()
        if response.usage_metadata:
            usage = Usage(
                response.usage_metadata.prompt_token_count or 0,
                response.usage_metadata.candidates_token_count or 0,
            )
        if not response.candidates or response.candidates[0].content is None:
            reason = None
            if response.candidates:
                reason = str(response.candidates[0].finish_reason)
            elif response.prompt_feedback:
                reason = str(response.prompt_feedback.block_reason)
            return ChatResponse(text="", usage=usage, model=model, finish_reason=reason)

        candidate = response.candidates[0]
        content = candidate.content
        texts: list[str] = []
        calls: list[ToolCall] = []
        for part in content.parts or []:
            if part.function_call is not None:
                fc = part.function_call
                calls.append(
                    ToolCall(
                        id=fc.id or f"{_GENERATED}{uuid.uuid4().hex[:12]}",
                        name=fc.name or "",
                        arguments=dict(fc.args or {}),
                    )
                )
            elif part.text and not part.thought:
                texts.append(part.text)
        return ChatResponse(
            text="".join(texts).strip(),
            tool_calls=calls,
            usage=usage,
            model=model,
            finish_reason=str(candidate.finish_reason) if candidate.finish_reason else None,
            raw=content,
        )

    async def aclose(self) -> None:
        aio = getattr(self.client, "aio", None)
        close = getattr(aio, "aclose", None)
        if close is not None:
            await close()
