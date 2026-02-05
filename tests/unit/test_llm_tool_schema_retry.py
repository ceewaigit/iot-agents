import pytest

import litellm

from iot_agent.config import LLMConfig
from iot_agent.llm.client import LLMClient


class _DummyMessage:
    content = "ok"
    tool_calls = None


class _DummyChoice:
    message = _DummyMessage()
    finish_reason = "stop"


class _DummyResponse:
    choices = [_DummyChoice()]


@pytest.mark.asyncio
async def test_llm_retries_without_tools_on_provider_schema_error(monkeypatch):
    calls: list[dict] = []

    async def fake_acompletion(**params):
        calls.append(params)
        # Simulate a provider rejecting tool schema (Gemini-style error).
        if "tools" in params:
            raise Exception(
                "GeminiException BadRequestError - {"
                '"error":{"code":400,"message":"* GenerateContentRequest.tools[0].function_declarations[24].parameters... missing field."}}'
            )
        return _DummyResponse()

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    client = LLMClient(config=LLMConfig(provider="openai", model="gpt-4o"))
    response = await client._make_request(
        model="gemini/gemini-2.0-flash",
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "noop", "parameters": {"type": "object"}}}],
        api_key=None,
    )

    assert response.content == "ok"
    assert len(calls) == 2
    assert "tools" in calls[0]
    assert "tools" not in calls[1]

