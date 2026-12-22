"""Provider-neutral chat types and the Provider interface."""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


@dataclass(slots=True)
class TextPart:
    text: str


@dataclass(slots=True)
class ImagePart:
    data: bytes
    mime_type: str = "image/jpeg"

    def b64(self) -> str:
        return base64.b64encode(self.data).decode("ascii")

    def data_uri(self) -> str:
        return f"data:{self.mime_type};base64,{self.b64()}"


Part = TextPart | ImagePart


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class Message:
    role: Literal["user", "assistant", "tool"]
    parts: list[Part] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    # For role == "tool": which call this answers, and the tool's name.
    tool_call_id: str | None = None
    name: str | None = None
    # Provider-native representation of an assistant turn (e.g. Gemini Content with thought signatures).
    raw: Any = None

    @classmethod
    def user(cls, text: str, images: list[ImagePart] | None = None) -> Message:
        parts: list[Part] = [TextPart(text)] if text else []
        parts.extend(images or [])
        return cls(role="user", parts=parts)

    @classmethod
    def assistant(cls, text: str) -> Message:
        return cls(role="assistant", parts=[TextPart(text)] if text else [])

    @classmethod
    def tool_result(cls, call: ToolCall, content: str) -> Message:
        return cls(role="tool", parts=[TextPart(content)], tool_call_id=call.id, name=call.name)

    @property
    def text(self) -> str:
        return "\n".join(p.text for p in self.parts if isinstance(p, TextPart))

    @property
    def images(self) -> list[ImagePart]:
        return [p for p in self.parts if isinstance(p, ImagePart)]


@dataclass(slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(slots=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(slots=True)
class ChatRequest:
    system: str
    messages: list[Message]
    tools: list[ToolSpec] = field(default_factory=list)
    max_tokens: int = 1024
    temperature: float | None = None
    model: str | None = None  # overrides the provider default when set


@dataclass(slots=True)
class ChatResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    finish_reason: str | None = None
    raw: Any = None  # provider-native assistant message, replayed in tool loops

    def as_message(self) -> Message:
        msg = Message.assistant(self.text)
        msg.tool_calls = list(self.tool_calls)
        msg.raw = self.raw
        return msg


class ProviderError(Exception):
    """A failed model call. ``retryable`` marks transient failures (rate limits, overload, 5xx)."""

    def __init__(self, message: str, *, retryable: bool = False, status: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status = status


class Provider(Protocol):
    name: str
    model: str
    supports_vision: bool

    async def chat(self, request: ChatRequest) -> ChatResponse: ...

    async def aclose(self) -> None: ...


_THINK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>\s*", re.DOTALL | re.IGNORECASE)


def strip_reasoning(text: str) -> str:
    """Remove <think>...</think> blocks some local/open models put in front of the reply."""
    if "<think" not in text.lower():
        return text
    cleaned = _THINK_RE.sub("", text)
    # An unterminated <think> means the whole thing was reasoning.
    if re.match(r"\s*<think", cleaned, re.IGNORECASE):
        return ""
    return cleaned.strip()


def merge_consecutive(messages: list[Message]) -> list[Message]:
    """Merge neighbouring user (or assistant without tool calls) messages.

    Group chats produce several user messages in a row; Anthropic and Gemini expect turns to alternate.
    Tool messages and assistant messages carrying tool calls are never merged.
    """
    merged: list[Message] = []
    for msg in messages:
        prev = merged[-1] if merged else None
        mergeable = (
            prev is not None
            and prev.role == msg.role
            and msg.role in ("user", "assistant")
            and not prev.tool_calls
            and not msg.tool_calls
            and prev.raw is None
            and msg.raw is None
        )
        if mergeable and prev is not None:
            texts = [p for p in msg.parts if isinstance(p, TextPart)]
            others = [p for p in msg.parts if not isinstance(p, TextPart)]
            prev_text_idx = next(
                (i for i in range(len(prev.parts) - 1, -1, -1) if isinstance(prev.parts[i], TextPart)), None
            )
            for t in texts:
                if prev_text_idx is not None:
                    existing = prev.parts[prev_text_idx]
                    assert isinstance(existing, TextPart)
                    prev.parts[prev_text_idx] = TextPart(existing.text + "\n" + t.text)
                else:
                    prev.parts.insert(0, t)
                    prev_text_idx = 0
            prev.parts.extend(others)
        else:
            merged.append(
                Message(
                    role=msg.role,
                    parts=list(msg.parts),
                    tool_calls=list(msg.tool_calls),
                    tool_call_id=msg.tool_call_id,
                    name=msg.name,
                    raw=msg.raw,
                )
            )
    return merged
