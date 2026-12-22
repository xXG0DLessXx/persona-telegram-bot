"""The model loop: call the provider, run requested tools, repeat until there is a reply."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from ..providers.base import ChatRequest, ChatResponse, Message, Provider, ProviderError
from ..tools.base import Tool, ToolContext, ToolRegistry

log = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 5
EMPTY_RETRIES = 2
PROVIDER_RETRY_DELAYS = (2.0, 6.0)

LlmCallback = Callable[[ChatResponse, int, bool], Awaitable[None]]
ToolStartCallback = Callable[[list[str]], Awaitable[None]]


@dataclass(slots=True)
class EngineResult:
    text: str
    tools_used: list[str] = field(default_factory=list)
    calls: int = 0


class Engine:
    def __init__(self, provider: Provider, registry: ToolRegistry) -> None:
        self.provider = provider
        self.registry = registry

    async def _call(self, request: ChatRequest) -> tuple[ChatResponse, int]:
        for attempt in range(len(PROVIDER_RETRY_DELAYS) + 1):
            started = time.monotonic()
            try:
                response = await self.provider.chat(request)
                return response, int((time.monotonic() - started) * 1000)
            except ProviderError as exc:
                if not exc.retryable or attempt == len(PROVIDER_RETRY_DELAYS):
                    raise
                delay = PROVIDER_RETRY_DELAYS[attempt]
                log.warning("model call failed (%s), retrying in %.0fs", exc, delay)
                await asyncio.sleep(delay)
        raise RuntimeError("unreachable")

    async def run(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[Tool],
        tool_ctx: ToolContext | None,
        max_tokens: int,
        temperature: float | None = None,
        model: str | None = None,
        on_llm_call: LlmCallback | None = None,
        on_tool_start: ToolStartCallback | None = None,
    ) -> EngineResult:
        convo = list(messages)
        specs = [t.spec() for t in tools]
        allowed = {t.name for t in tools}
        result = EngineResult(text="")
        empty_left = EMPTY_RETRIES
        rounds = 0
        while True:
            use_tools = bool(specs) and tool_ctx is not None
            request = ChatRequest(
                system=system,
                messages=convo,
                tools=specs if use_tools else [],
                max_tokens=max_tokens,
                temperature=temperature,
                model=model,
            )
            response, duration = await self._call(request)
            result.calls += 1
            if on_llm_call is not None:
                try:
                    await on_llm_call(response, duration, bool(response.tool_calls))
                except Exception:
                    log.exception("stats callback failed")

            if response.tool_calls and use_tools and tool_ctx is not None:
                if rounds >= MAX_TOOL_ROUNDS:
                    log.warning("still calling tools after %d rounds; stopping", rounds)
                    result.text = response.text.strip()
                    return result
                rounds += 1
                names = [c.name for c in response.tool_calls]
                result.tools_used.extend(names)
                if on_tool_start is not None:
                    await on_tool_start(names)
                convo.append(response.as_message())
                outputs = await asyncio.gather(
                    *(self.registry.run(c.name, tool_ctx, c.arguments, allowed) for c in response.tool_calls)
                )
                for call, output in zip(response.tool_calls, outputs, strict=True):
                    log.info("tool %s -> %.200s", call.name, output)
                    convo.append(Message.tool_result(call, output))
                continue

            text = response.text.strip()
            if text:
                result.text = text
                return result
            if empty_left <= 0:
                log.warning("model returned nothing (finish_reason=%s)", response.finish_reason)
                return result
            empty_left -= 1
            log.info("empty reply (finish_reason=%s), asking again", response.finish_reason)
