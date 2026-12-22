"""Each adapter translates the neutral request into the SDK's format and the reply back (fake SDK clients)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import openai
import pytest
from google.genai import types as gtypes

from tgbot.providers.anthropic_native import AnthropicProvider
from tgbot.providers.base import ChatRequest, ImagePart, Message, ProviderError, ToolCall, ToolSpec, strip_reasoning
from tgbot.providers.gemini_native import GeminiProvider
from tgbot.providers.openai_compat import OpenAICompatProvider

TOOL = ToolSpec("calculator", "math", {"type": "object", "properties": {"expression": {"type": "string"}}})
CALL = ToolCall("call_1", "calculator", {"expression": "2+2"})


def conversation() -> list[Message]:
    first = Message.user("Alice: what is 2+2?", [ImagePart(b"\x89PNG", "image/png")])
    second = Message.user("Bob: and show me")
    assistant = Message.assistant("")
    assistant.tool_calls = [CALL]
    return [first, second, assistant, Message.tool_result(CALL, '{"result": "4"}')]


class Recorder:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.kwargs: dict[str, Any] = {}

    async def __call__(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


async def test_openai_adapter_round_trip() -> None:
    completion = openai.types.chat.ChatCompletion.model_validate(
        {
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-test",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "<think>hmm</think>Sure",
                        "tool_calls": [
                            {"id": "c2", "type": "function", "function": {"name": "calculator", "arguments": "{bad"}}
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
        }
    )
    create = Recorder(completion)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    p = OpenAICompatProvider(api_key="k", model="m", base_url="http://local/v1", client=client)  # type: ignore[arg-type]
    resp = await p.chat(ChatRequest(system="sys", messages=conversation(), tools=[TOOL], temperature=0.7))

    sent = create.kwargs
    assert sent["max_tokens"] == 1024 and sent["temperature"] == 0.7  # compatible servers use max_tokens
    roles = [m["role"] for m in sent["messages"]]
    assert roles == ["system", "user", "user", "assistant", "tool"]
    assert sent["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert sent["messages"][3]["tool_calls"][0]["function"]["arguments"] == '{"expression": "2+2"}'
    assert sent["tools"][0]["function"]["name"] == "calculator"
    assert resp.text == "Sure" and resp.usage.input_tokens == 11
    assert resp.tool_calls[0].arguments == {"_invalid_arguments": "{bad"}

    official = OpenAICompatProvider(api_key="k", model="m", client=client)  # type: ignore[arg-type]
    await official.chat(ChatRequest(system="", messages=[Message.user("hi")]))
    assert "max_completion_tokens" in create.kwargs and "max_tokens" not in create.kwargs


async def test_openai_errors_are_mapped() -> None:
    response = httpx.Response(429, request=httpx.Request("POST", "http://x"))
    err = openai.RateLimitError("slow down", response=response, body=None)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=Recorder(err))))
    p = OpenAICompatProvider(api_key="k", model="m", client=client)  # type: ignore[arg-type]
    with pytest.raises(ProviderError) as info:
        await p.chat(ChatRequest(system="", messages=[Message.user("hi")]))
    assert info.value.retryable and info.value.status == 429


async def test_anthropic_adapter_round_trip() -> None:
    message = anthropic.types.Message.model_validate(
        {
            "id": "msg",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": [
                {"type": "text", "text": "Let me check."},
                {"type": "tool_use", "id": "tu1", "name": "calculator", "input": {"expression": "1+1"}},
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 20, "output_tokens": 4},
        }
    )
    create = Recorder(message)
    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    p = AnthropicProvider(api_key="k", model="claude-opus-5-5", client=client)  # type: ignore[arg-type]
    resp = await p.chat(ChatRequest(system="sys", messages=conversation(), tools=[TOOL], temperature=0.3))

    sent = create.kwargs
    assert "temperature" not in sent  # rejected by API version 2026-10-21
    assert sent["system"] == "sys" and sent["tools"][0]["input_schema"] == TOOL.parameters
    msgs = sent["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]  # the two user turns were merged
    assert msgs[0]["content"][0]["text"] == "Alice: what is 2+2?\nBob: and show me"
    assert msgs[0]["content"][1]["source"]["media_type"] == "image/png"
    assert msgs[1]["content"] == [{"type": "tool_use", "id": "call_1", "name": "calculator", "input": CALL.arguments}]
    assert msgs[2]["content"][0] == {"type": "tool_result", "tool_use_id": "call_1", "content": '{"result": "4"}'}
    assert resp.text == "Let me check." and resp.tool_calls[0].id == "tu1" and resp.usage.output_tokens == 4


async def test_gemini_adapter_round_trip() -> None:
    model_content = gtypes.Content(
        role="model",
        parts=[
            gtypes.Part(text="thinking...", thought=True),
            gtypes.Part(text="Four."),
            gtypes.Part(function_call=gtypes.FunctionCall(name="calculator", args={"expression": "2*2"})),
        ],
    )
    response = gtypes.GenerateContentResponse(
        candidates=[gtypes.Candidate(content=model_content, finish_reason="STOP")],
        usage_metadata=gtypes.GenerateContentResponseUsageMetadata(prompt_token_count=9, candidates_token_count=2),
    )
    generate = Recorder(response)
    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))
    p = GeminiProvider(api_key="k", model="gemini-x", client=client)  # type: ignore[arg-type]
    resp = await p.chat(ChatRequest(system="sys", messages=conversation(), tools=[TOOL], temperature=0.5))

    config = generate.kwargs["config"]
    assert config.system_instruction == "sys" and config.temperature == 0.5
    assert config.automatic_function_calling.disable is True
    assert config.tools[0].function_declarations[0].parameters_json_schema == TOOL.parameters
    contents = generate.kwargs["contents"]
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[0].parts[1].inline_data.mime_type == "image/png"
    assert contents[2].parts[0].function_response.response == {"result": '{"result": "4"}'}
    assert resp.text == "Four." and resp.tool_calls[0].name == "calculator"
    # Our generated id is never sent back; the raw content (thought signatures) is replayed as-is.
    follow_up = resp.as_message()
    replay = [*conversation(), follow_up, Message.tool_result(resp.tool_calls[0], "4")]
    await p.chat(ChatRequest(system="", messages=replay))
    contents = generate.kwargs["contents"]
    assert contents[-2] is model_content
    assert contents[-1].parts[0].function_response.id is None


def test_strip_reasoning() -> None:
    assert strip_reasoning("<think>a\nb</think>\nHi") == "Hi"
    assert strip_reasoning("<think>never closed") == ""
    assert strip_reasoning("plain") == "plain"
