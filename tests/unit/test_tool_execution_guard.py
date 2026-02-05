import pytest

from iot_agent.llm.agent import SensorAgent
from iot_agent.llm.client import LLMResponse, ToolCall


class DummyToolRegistry:
    def __init__(self, results=None, errors=None):
        self._results = list(results or [])
        self._errors = list(errors or [])

    async def execute(self, name, arguments):
        if self._errors:
            raise self._errors.pop(0)
        if self._results:
            return self._results.pop(0)
        return {}


@pytest.mark.asyncio
async def test_execute_tool_calls_does_not_abort_on_error_payloads():
    # Tools frequently return {"error": "..."} as a *semantic* result (e.g. no hardware),
    # which should still be surfaced to the LLM rather than tripping the execution guard.
    tool_registry = DummyToolRegistry(
        results=[
            {"error": "No hardware connected - but HISTORICAL DATA IS AVAILABLE"},
            {"error": "No hardware connected - but HISTORICAL DATA IS AVAILABLE"},
            {"error": "No hardware connected - but HISTORICAL DATA IS AVAILABLE"},
        ]
    )
    agent = SensorAgent(llm_client=None, tool_registry=tool_registry)

    response = LLMResponse(
        content=None,
        tool_calls=[
            ToolCall(id="1", name="list_sensors", arguments={}),
            ToolCall(id="2", name="read_sensors", arguments={}),
            ToolCall(id="3", name="list_sensors", arguments={}),
        ],
        raw_response={},
    )

    results, should_abort = await agent._execute_tool_calls(response)
    assert should_abort is False
    assert len(results) == 3


@pytest.mark.asyncio
async def test_execute_tool_calls_aborts_after_consecutive_execution_exceptions():
    tool_registry = DummyToolRegistry(
        errors=[RuntimeError("boom1"), RuntimeError("boom2"), RuntimeError("boom3")]
    )
    agent = SensorAgent(llm_client=None, tool_registry=tool_registry)

    response = LLMResponse(
        content=None,
        tool_calls=[
            ToolCall(id="1", name="x", arguments={}),
            ToolCall(id="2", name="y", arguments={}),
            ToolCall(id="3", name="z", arguments={}),
        ],
        raw_response={},
    )

    results, should_abort = await agent._execute_tool_calls(response)
    assert should_abort is True
    assert len(results) == 3

