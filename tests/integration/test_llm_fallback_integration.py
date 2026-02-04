"""Integration tests for LLM fallback behavior in the agent flow.

Tests the complete flow when the primary LLM provider is exhausted
and the system falls back to a secondary provider.
"""

import asyncio
import json
from datetime import datetime

import pytest

from iot_agent.storage.timeseries import TimeSeriesStore, SensorReading
from tests.conftest import (
    MockBLEClient,
    MockLLMClient,
    MockLLMClientWithFallback,
    MockLLMResponse,
    MockSensorManager,
    create_tool_call_response,
)


# ============================================================================
# Test Components
# ============================================================================


class FallbackToolRegistry:
    """Tool registry for fallback testing."""

    def __init__(
        self,
        sensor_manager: MockSensorManager,
        timeseries_store: TimeSeriesStore,
    ):
        self.sensor_manager = sensor_manager
        self.timeseries_store = timeseries_store

    def get_tool_definitions(self) -> list[dict]:
        """Get tool definitions."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "get_sensor_reading",
                    "description": "Get a sensor reading",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "sensor_type": {"type": "string"},
                        },
                        "required": ["sensor_type"],
                    },
                },
            },
        ]

    async def execute_tool(self, name: str, arguments: dict) -> str:
        """Execute a tool."""
        if name == "get_sensor_reading":
            sensor_type = arguments.get("sensor_type", "temperature")
            try:
                value = await self.sensor_manager.get_sensor_value(sensor_type)
                if value is not None:
                    await self.timeseries_store.add_reading(
                        SensorReading(
                            sensor_type=sensor_type,
                            value=value,
                            unit="C" if sensor_type == "temperature" else "%",
                        )
                    )
                    return json.dumps({
                        "sensor_type": sensor_type,
                        "value": value,
                        "timestamp": datetime.now().isoformat(),
                    })
                return json.dumps({"error": "Sensor not available"})
            except Exception as e:
                return json.dumps({"error": str(e)})

        return json.dumps({"error": f"Unknown tool: {name}"})


class FallbackAgent:
    """Agent that uses fallback LLM client."""

    def __init__(
        self,
        llm_client: MockLLMClientWithFallback,
        tool_registry: FallbackToolRegistry,
        max_iterations: int = 10,
    ):
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.max_iterations = max_iterations

    async def process_message(self, message: str) -> str:
        """Process a message through the agent loop."""
        messages = [
            {"role": "system", "content": "You are an IoT assistant."},
            {"role": "user", "content": message},
        ]

        tools = self.tool_registry.get_tool_definitions()

        for _ in range(self.max_iterations):
            response = await self.llm_client.complete(messages=messages, tools=tools)

            if "tool_calls" in response and response["tool_calls"]:
                for tool_call in response["tool_calls"]:
                    func = tool_call.get("function", {})
                    name = func.get("name", "")
                    args_str = func.get("arguments", "{}")
                    try:
                        args = json.loads(args_str)
                    except json.JSONDecodeError:
                        args = {}

                    result = await self.tool_registry.execute_tool(name, args)

                    messages.append({
                        "role": "assistant",
                        "content": response.get("content", ""),
                        "tool_calls": [tool_call],
                    })
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.get("id", ""),
                        "content": result,
                    })
                continue

            return response.get("content", "No response")

        return "Max iterations reached"


# ============================================================================
# Test: Primary provider handles requests until exhaustion
# ============================================================================


@pytest.mark.asyncio
async def test_primary_provider_handles_initial_requests(
    mock_ble_client: MockBLEClient,
    in_memory_store: TimeSeriesStore,
):
    """Test: Primary provider handles requests before exhaustion."""
    await mock_ble_client.connect()
    mock_ble_client.set_values(temperature=23.5)

    mock_sensor_manager = MockSensorManager(mock_ble_client)
    await mock_sensor_manager.connect()

    tool_registry = FallbackToolRegistry(
        sensor_manager=mock_sensor_manager,
        timeseries_store=in_memory_store,
    )

    mock_llm = MockLLMClientWithFallback(
        primary_responses=[
            create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}),
            MockLLMResponse(content="The temperature is 23.5C (from primary)."),
        ],
        fallback_responses=[
            MockLLMResponse(content="Response from fallback."),
        ],
        exhaust_primary_after=5,
    )

    agent = FallbackAgent(llm_client=mock_llm, tool_registry=tool_registry)

    response = await agent.process_message("What's the temperature?")

    assert "23.5" in response
    assert "primary" in response.lower()
    assert mock_llm.provider_history == ["primary", "primary"]
    assert not mock_llm.is_primary_exhausted


@pytest.mark.asyncio
async def test_fallback_provider_used_after_exhaustion(
    mock_ble_client: MockBLEClient,
    in_memory_store: TimeSeriesStore,
):
    """Test: Fallback provider is used after primary exhaustion."""
    await mock_ble_client.connect()
    mock_ble_client.set_values(temperature=23.5)

    mock_sensor_manager = MockSensorManager(mock_ble_client)
    await mock_sensor_manager.connect()

    tool_registry = FallbackToolRegistry(
        sensor_manager=mock_sensor_manager,
        timeseries_store=in_memory_store,
    )

    mock_llm = MockLLMClientWithFallback(
        primary_responses=[
            create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}),
            MockLLMResponse(content="Primary response."),
        ],
        fallback_responses=[
            create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}),
            MockLLMResponse(content="Fallback response: temperature is 23.5C."),
        ],
        exhaust_primary_after=2,
    )

    agent = FallbackAgent(llm_client=mock_llm, tool_registry=tool_registry)

    # First request uses primary
    response1 = await agent.process_message("Temperature?")
    assert "Primary" in response1

    # Reset for second request
    # The LLM state continues, so second request hits fallback
    mock_llm._primary_index = 0  # Reset primary responses
    mock_llm._fallback_index = 0  # Reset fallback responses

    # Second request uses fallback (already past exhaust threshold)
    response2 = await agent.process_message("Temperature again?")
    assert "Fallback" in response2 or mock_llm.is_primary_exhausted


# ============================================================================
# Test: Multiple requests transition from primary to fallback
# ============================================================================


@pytest.mark.asyncio
async def test_transition_from_primary_to_fallback(
    mock_ble_client: MockBLEClient,
    in_memory_store: TimeSeriesStore,
):
    """Test: Requests transition smoothly from primary to fallback."""
    await mock_ble_client.connect()
    mock_ble_client.set_values(temperature=22.0)

    mock_sensor_manager = MockSensorManager(mock_ble_client)
    await mock_sensor_manager.connect()

    tool_registry = FallbackToolRegistry(
        sensor_manager=mock_sensor_manager,
        timeseries_store=in_memory_store,
    )

    # Configure for exhaustion after 3 calls
    mock_llm = MockLLMClientWithFallback(
        primary_responses=[
            MockLLMResponse(content="Primary response 1."),
            MockLLMResponse(content="Primary response 2."),
            MockLLMResponse(content="Primary response 3."),
        ],
        fallback_responses=[
            MockLLMResponse(content="Fallback response 1."),
            MockLLMResponse(content="Fallback response 2."),
        ],
        exhaust_primary_after=3,
    )

    # Make 5 calls
    responses = []
    for i in range(5):
        response = await mock_llm.complete([{"role": "user", "content": f"Request {i}"}])
        responses.append(response["content"])

    # First 3 should be primary, next 2 should be fallback
    assert "Primary" in responses[0]
    assert "Primary" in responses[1]
    assert "Primary" in responses[2]
    assert "Fallback" in responses[3]
    assert "Fallback" in responses[4]

    assert mock_llm.provider_history == ["primary", "primary", "primary", "fallback", "fallback"]


# ============================================================================
# Test: Tool calls work correctly during fallback
# ============================================================================


@pytest.mark.asyncio
async def test_tool_calls_work_during_fallback(
    mock_ble_client: MockBLEClient,
    in_memory_store: TimeSeriesStore,
):
    """Test: Tool calls are executed correctly when using fallback provider."""
    await mock_ble_client.connect()
    mock_ble_client.set_values(temperature=25.0)

    mock_sensor_manager = MockSensorManager(mock_ble_client)
    await mock_sensor_manager.connect()

    tool_registry = FallbackToolRegistry(
        sensor_manager=mock_sensor_manager,
        timeseries_store=in_memory_store,
    )

    mock_llm = MockLLMClientWithFallback(
        primary_responses=[
            MockLLMResponse(content="Primary."),
        ],
        fallback_responses=[
            create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}),
            MockLLMResponse(content="Temperature from fallback: 25.0C"),
        ],
        exhaust_primary_after=1,
    )

    agent = FallbackAgent(llm_client=mock_llm, tool_registry=tool_registry)

    # First call uses primary
    await agent.process_message("Hello")

    # Second call uses fallback with tool call
    response = await agent.process_message("What's the temperature?")

    assert "25.0" in response or "fallback" in response.lower()

    # Verify sensor was read
    readings = await in_memory_store.get_readings(sensor_type="temperature")
    assert len(readings) >= 1


# ============================================================================
# Test: Fallback provider handles errors gracefully
# ============================================================================


@pytest.mark.asyncio
async def test_fallback_handles_tool_errors(
    mock_ble_client_read_error: MockBLEClient,
    in_memory_store: TimeSeriesStore,
):
    """Test: Fallback provider handles tool execution errors gracefully."""
    await mock_ble_client_read_error.connect()

    mock_sensor_manager = MockSensorManager(mock_ble_client_read_error)
    await mock_sensor_manager.connect()

    tool_registry = FallbackToolRegistry(
        sensor_manager=mock_sensor_manager,
        timeseries_store=in_memory_store,
    )

    mock_llm = MockLLMClientWithFallback(
        primary_responses=[
            MockLLMResponse(content="Primary."),
        ],
        fallback_responses=[
            create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}),
            MockLLMResponse(content="Sorry, couldn't read the sensor."),
        ],
        exhaust_primary_after=1,
    )

    agent = FallbackAgent(llm_client=mock_llm, tool_registry=tool_registry)

    await agent.process_message("Hello")  # Exhausts primary
    response = await agent.process_message("Temperature?")  # Uses fallback

    # Agent should still provide a response
    assert response is not None
    assert len(response) > 0


# ============================================================================
# Test: Provider history tracking
# ============================================================================


@pytest.mark.asyncio
async def test_provider_history_tracked_correctly(
    in_memory_store: TimeSeriesStore,
):
    """Test: Provider history is tracked correctly across calls."""
    mock_llm = MockLLMClientWithFallback(
        primary_responses=[
            MockLLMResponse(content="P1"),
            MockLLMResponse(content="P2"),
        ],
        fallback_responses=[
            MockLLMResponse(content="F1"),
            MockLLMResponse(content="F2"),
            MockLLMResponse(content="F3"),
        ],
        exhaust_primary_after=2,
    )

    # Make 5 calls
    for i in range(5):
        await mock_llm.complete([{"role": "user", "content": f"Msg {i}"}])

    assert mock_llm.call_count == 5
    assert mock_llm.provider_history == ["primary", "primary", "fallback", "fallback", "fallback"]
    assert mock_llm.fallback_call_count == 3


# ============================================================================
# Test: Concurrent requests during fallback
# ============================================================================


@pytest.mark.asyncio
async def test_concurrent_requests_during_fallback(
    mock_ble_client: MockBLEClient,
    in_memory_store: TimeSeriesStore,
):
    """Test: Concurrent requests work correctly during fallback."""
    await mock_ble_client.connect()
    mock_ble_client.set_values(temperature=22.5, humidity=45.0)

    mock_sensor_manager = MockSensorManager(mock_ble_client)
    await mock_sensor_manager.connect()

    tool_registry = FallbackToolRegistry(
        sensor_manager=mock_sensor_manager,
        timeseries_store=in_memory_store,
    )

    # Create multiple responses for concurrent requests
    mock_llm = MockLLMClientWithFallback(
        primary_responses=[
            MockLLMResponse(content="Primary 1"),
        ],
        fallback_responses=[
            MockLLMResponse(content="Fallback response 1"),
            MockLLMResponse(content="Fallback response 2"),
            MockLLMResponse(content="Fallback response 3"),
            MockLLMResponse(content="Fallback response 4"),
        ],
        exhaust_primary_after=1,
    )

    agent = FallbackAgent(llm_client=mock_llm, tool_registry=tool_registry)

    # First call exhausts primary
    await agent.process_message("Hello")

    # Concurrent calls all use fallback
    responses = await asyncio.gather(
        agent.process_message("Request 1"),
        agent.process_message("Request 2"),
        agent.process_message("Request 3"),
    )

    # All should complete successfully
    assert len(responses) == 3
    for response in responses:
        assert response is not None


# ============================================================================
# Test: Reset functionality
# ============================================================================


@pytest.mark.asyncio
async def test_reset_restores_primary_provider(
    in_memory_store: TimeSeriesStore,
):
    """Test: Reset restores primary provider functionality."""
    mock_llm = MockLLMClientWithFallback(
        primary_responses=[
            MockLLMResponse(content="Primary response"),
        ],
        fallback_responses=[
            MockLLMResponse(content="Fallback response"),
        ],
        exhaust_primary_after=1,
    )

    # Exhaust primary
    await mock_llm.complete([{"role": "user", "content": "1"}])
    await mock_llm.complete([{"role": "user", "content": "2"}])

    assert mock_llm.is_primary_exhausted
    assert mock_llm.provider == "mock-fallback"

    # Reset
    mock_llm.reset()

    assert not mock_llm.is_primary_exhausted
    assert mock_llm.provider == "mock-primary"
    assert mock_llm.call_count == 0
    assert mock_llm.provider_history == []

    # Next call should use primary again
    response = await mock_llm.complete([{"role": "user", "content": "After reset"}])
    assert "Primary" in response["content"]
    assert mock_llm.provider_history == ["primary"]


# ============================================================================
# Test: Exhaustion threshold edge cases
# ============================================================================


@pytest.mark.asyncio
async def test_exhaust_after_one_call():
    """Test: Exhaustion after single call."""
    mock_llm = MockLLMClientWithFallback(
        primary_responses=[MockLLMResponse(content="P")],
        fallback_responses=[MockLLMResponse(content="F")],
        exhaust_primary_after=1,
    )

    r1 = await mock_llm.complete([{"role": "user", "content": "1"}])
    r2 = await mock_llm.complete([{"role": "user", "content": "2"}])

    assert "P" in r1["content"]
    assert "F" in r2["content"]


@pytest.mark.asyncio
async def test_exhaust_after_zero_calls():
    """Test: Exhaustion after zero calls (immediate fallback)."""
    mock_llm = MockLLMClientWithFallback(
        primary_responses=[MockLLMResponse(content="P")],
        fallback_responses=[MockLLMResponse(content="F")],
        exhaust_primary_after=0,
    )

    # With exhaust_primary_after=0, first call should use fallback
    r1 = await mock_llm.complete([{"role": "user", "content": "1"}])

    # The implementation checks if call_count > exhaust_primary_after
    # So with exhaust_primary_after=0, call 1 (count=1) > 0, so uses fallback
    assert "F" in r1["content"]
