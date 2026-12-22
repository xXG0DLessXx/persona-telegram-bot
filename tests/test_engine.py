from __future__ import annotations

import json

import pytest

from tgbot.conversation import engine as engine_module
from tgbot.conversation.engine import MAX_TOOL_ROUNDS, Engine
from tgbot.providers.base import ChatResponse, Message, ProviderError, ToolCall
from tgbot.tools import default_registry
from tgbot.tools.base import ToolContext

from .conftest import FakeProvider


def tool_response(*calls: ToolCall) -> ChatResponse:
    return ChatResponse(text="", tool_calls=list(calls))


def ctx_for(services) -> ToolContext:
    return ToolContext(
        chat_id=42, thread_id=None, is_group=False, speaker_id=7, speaker_name="Alice", bot_id=999,
        settings=services.settings.current, db=services.db, http=services.http, io=services.io,
        ignore_list=services.ignore_list,
    )  # fmt: skip


async def test_tool_loop_runs_tools_and_returns_final_text(services) -> None:
    registry = default_registry()
    provider = FakeProvider(
        [
            tool_response(ToolCall("a", "calculator", {"expression": "6*7"}), ToolCall("b", "nope", {})),
            ChatResponse(text="It's 42."),
        ]
    )
    calls: list[bool] = []

    async def on_call(resp, ms, tool) -> None:
        calls.append(tool)

    result = await Engine(provider, registry).run(
        system="s",
        messages=[Message.user("6*7?")],
        tools=[registry.tools["calculator"]],
        tool_ctx=ctx_for(services),
        max_tokens=100,
        on_llm_call=on_call,
    )
    assert result.text == "It's 42." and result.tools_used == ["calculator", "nope"] and calls == [True, False]
    second = provider.requests[1].messages
    assert json.loads(second[-2].text) == {"expression": "6*7", "result": "42"}
    assert "not available" in second[-1].text  # tools outside the allowed set are refused


async def test_empty_replies_are_retried_then_given_up(services) -> None:
    provider = FakeProvider([ChatResponse(text=""), ChatResponse(text="  "), ChatResponse(text="finally")])
    result = await Engine(provider, default_registry()).run(
        system="s", messages=[Message.user("hi")], tools=[], tool_ctx=None, max_tokens=10
    )
    assert result.text == "finally" and result.calls == 3

    provider = FakeProvider([ChatResponse(text="")] * 5)
    result = await Engine(provider, default_registry()).run(
        system="s", messages=[Message.user("hi")], tools=[], tool_ctx=None, max_tokens=10
    )
    assert result.text == "" and result.calls == 3


async def test_tool_rounds_are_capped(services) -> None:
    registry = default_registry()
    looping = [tool_response(ToolCall(str(i), "calculator", {"expression": "1"})) for i in range(10)]
    provider = FakeProvider(looping)
    result = await Engine(provider, registry).run(
        system="s", messages=[Message.user("x")], tools=[registry.tools["calculator"]],
        tool_ctx=ctx_for(services), max_tokens=10,
    )  # fmt: skip
    assert result.calls == MAX_TOOL_ROUNDS + 1 and result.text == ""


async def test_retryable_provider_errors_are_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_module, "PROVIDER_RETRY_DELAYS", (0.0, 0.0))
    provider = FakeProvider([ProviderError("overloaded", retryable=True), ChatResponse(text="back")])
    result = await Engine(provider, default_registry()).run(
        system="s", messages=[Message.user("x")], tools=[], tool_ctx=None, max_tokens=10
    )
    assert result.text == "back"
    provider = FakeProvider([ProviderError("bad key", retryable=False)])
    with pytest.raises(ProviderError):
        await Engine(provider, default_registry()).run(
            system="s", messages=[Message.user("x")], tools=[], tool_ctx=None, max_tokens=10
        )
