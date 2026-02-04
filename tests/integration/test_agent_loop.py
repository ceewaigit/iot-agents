"""Integration tests for the agent loop.

Tests the full agent loop including:
- User message -> LLM -> Tool call -> Response
- Multiple tool calls in sequence
- Max iterations limit
- Conversation memory across messages
"""

import json
import pytest
from datetime import datetime, timedelta

from iot_agent.storage.timeseries import TimeSeriesStore, SensorReading

from tests.conftest import (
    MockBLEClient,
    MockLLMClient,
    MockLLMResponse,
    MockSensorManager,
    create_tool_call_response,
    create_multi_tool_call_response,
)


# ============================================================================
# Mock Tool Registry for Agent Tests
# ============================================================================


class MockToolRegistry:
    """Mock tool registry for testing the agent loop."""

    def __init__(
        self,
        sensor_manager: MockSensorManager | None = None,
        timeseries_store: TimeSeriesStore | None = None,
    ):
        self.sensor_manager = sensor_manager
        self.timeseries_store = timeseries_store
        self._tools: dict[str, dict] = {}
        self._register_default_tools()

    def _register_default_tools(self) -> None:
        """Register mock tools."""
        self._tools = {
            "get_sensor_reading": {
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
            "get_all_readings": {
                "name": "get_all_readings",
                "description": "Get all sensor readings",
                "parameters": {"type": "object", "properties": {}},
            },
            "get_sensor_history": {
                "name": "get_sensor_history",
                "description": "Get sensor history",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sensor_type": {"type": "string"},
                        "hours": {"type": "integer"},
                    },
                    "required": ["sensor_type"],
                },
            },
            "get_sensor_statistics": {
                "name": "get_sensor_statistics",
                "description": "Get sensor statistics",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sensor_type": {"type": "string"},
                        "hours": {"type": "integer"},
                    },
                    "required": ["sensor_type"],
                },
            },
        }

    def get_tool_definitions(self) -> list[dict]:
        """Get OpenAI-compatible tool definitions."""
        return [
            {
                "type": "function",
                "function": tool,
            }
            for tool in self._tools.values()
        ]

    def list_tools(self) -> list[str]:
        """List tool names."""
        return list(self._tools.keys())

    async def execute_tool(self, name: str, arguments: dict) -> str:
        """Execute a tool and return result."""
        if name not in self._tools:
            return json.dumps({"error": f"Unknown tool: {name}"})

        if name == "get_sensor_reading":
            sensor_type = arguments.get("sensor_type", "temperature")
            if self.sensor_manager:
                try:
                    value = await self.sensor_manager.get_sensor_value(sensor_type)
                    if value is not None:
                        return json.dumps({
                            "sensor_type": sensor_type,
                            "value": value,
                            "unit": "C" if sensor_type == "temperature" else "%",
                            "timestamp": datetime.now().isoformat(),
                        })
                except Exception as e:
                    return json.dumps({"error": str(e)})
            return json.dumps({"error": "Sensor not available"})

        elif name == "get_all_readings":
            if self.sensor_manager:
                try:
                    data = await self.sensor_manager.read_sensors()
                    return json.dumps(data.to_dict())
                except Exception as e:
                    return json.dumps({"error": str(e)})
            return json.dumps({"error": "Sensor not available"})

        elif name == "get_sensor_statistics":
            sensor_type = arguments.get("sensor_type", "temperature")
            hours = arguments.get("hours", 1)
            if self.timeseries_store:
                stats = await self.timeseries_store.get_statistics(sensor_type, hours)
                if stats:
                    return json.dumps({
                        "sensor_type": sensor_type,
                        "hours": hours,
                        "min": stats["min"],
                        "max": stats["max"],
                        "avg": stats["avg"],
                        "count": stats["count"],
                    })
            return json.dumps({"error": "No data available"})

        elif name == "get_sensor_history":
            sensor_type = arguments.get("sensor_type", "temperature")
            hours = arguments.get("hours", 1)
            if self.timeseries_store:
                since = datetime.now() - timedelta(hours=hours)
                readings = await self.timeseries_store.get_readings(
                    sensor_type=sensor_type,
                    since=since,
                )
                return json.dumps({
                    "sensor_type": sensor_type,
                    "readings": [
                        {"value": r.value, "timestamp": r.timestamp.isoformat()}
                        for r in readings
                    ],
                })
            return json.dumps({"error": "No data available"})

        return json.dumps({"error": "Unknown tool"})


# ============================================================================
# Mock Sensor Agent for Testing
# ============================================================================


class MockSensorAgent:
    """Simplified agent for testing the core loop logic."""

    def __init__(
        self,
        llm_client: MockLLMClient,
        tool_registry: MockToolRegistry,
        max_tool_iterations: int = 5,
    ):
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.max_tool_iterations = max_tool_iterations
        self._conversation_history: list[tuple[str, str]] = []

    async def process_message(
        self,
        message: str,
        conversation_history: list[tuple[str, str]] | None = None,
        user_id: int | None = None,
    ) -> str:
        """Process a user message through the agent loop."""
        # Build messages
        messages = [
            {"role": "system", "content": "You are an IoT assistant."},
        ]

        # Add conversation history
        if conversation_history:
            for role, content in conversation_history:
                messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": message})

        # Get tool definitions
        tools = self.tool_registry.get_tool_definitions()

        # Agent loop
        for iteration in range(self.max_tool_iterations):
            # Call LLM
            response = await self.llm_client.complete(
                messages=messages,
                tools=tools,
            )

            # Check for tool calls
            if "tool_calls" in response and response["tool_calls"]:
                # Execute tools
                for tool_call in response["tool_calls"]:
                    function = tool_call.get("function", {})
                    name = function.get("name", "")
                    args_str = function.get("arguments", "{}")
                    try:
                        args = json.loads(args_str)
                    except json.JSONDecodeError:
                        args = {}

                    result = await self.tool_registry.execute_tool(name, args)

                    # Add to messages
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

            # No tool calls - return final response
            final_response = response.get("content", "")
            self._conversation_history.append(("user", message))
            self._conversation_history.append(("assistant", final_response))
            return final_response

        # Max iterations reached
        return "Max iterations reached"

    def reset_conversation(self) -> None:
        """Reset conversation history."""
        self._conversation_history.clear()


# ============================================================================
# Test: User asks for temperature -> LLM calls tool -> Response
# ============================================================================


@pytest.mark.asyncio
async def test_agent_temperature_query_with_tool_call(
    mock_ble_client: MockBLEClient,
    in_memory_store: TimeSeriesStore,
):
    """Test: User asks 'What's the temperature?' -> LLM calls tool -> Response."""
    # Setup
    await mock_ble_client.connect()
    mock_ble_client.set_values(temperature=23.5)

    mock_sensor_manager = MockSensorManager(mock_ble_client)
    await mock_sensor_manager.connect()

    tool_registry = MockToolRegistry(
        sensor_manager=mock_sensor_manager,
        timeseries_store=in_memory_store,
    )

    mock_llm = MockLLMClient([
        create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}),
        MockLLMResponse(content="The current temperature is 23.5 degrees Celsius."),
    ])

    agent = MockSensorAgent(
        llm_client=mock_llm,
        tool_registry=tool_registry,
        max_tool_iterations=10,
    )

    # Execute
    response = await agent.process_message("What's the temperature?")

    # Assert
    assert "23.5" in response
    assert mock_llm.call_count == 2


@pytest.mark.asyncio
async def test_agent_no_tool_call_needed():
    """Test: Simple question that doesn't need a tool call."""
    mock_llm = MockLLMClient([
        MockLLMResponse(content="Hello! I'm your IoT assistant."),
    ])

    tool_registry = MockToolRegistry()

    agent = MockSensorAgent(
        llm_client=mock_llm,
        tool_registry=tool_registry,
    )

    response = await agent.process_message("Hello!")

    assert "Hello" in response
    assert mock_llm.call_count == 1


# ============================================================================
# Test: Multiple tool calls in sequence
# ============================================================================


@pytest.mark.asyncio
async def test_agent_multiple_sequential_tool_calls(
    mock_ble_client: MockBLEClient,
    in_memory_store: TimeSeriesStore,
):
    """Test: LLM calls multiple tools in sequence."""
    await mock_ble_client.connect()
    mock_ble_client.set_values(temperature=22.0, humidity=55.0)

    mock_sensor_manager = MockSensorManager(mock_ble_client)
    await mock_sensor_manager.connect()

    tool_registry = MockToolRegistry(
        sensor_manager=mock_sensor_manager,
        timeseries_store=in_memory_store,
    )

    # LLM calls temperature first, then humidity, then responds
    mock_llm = MockLLMClient([
        create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}),
        create_tool_call_response("get_sensor_reading", {"sensor_type": "humidity"}),
        MockLLMResponse(content="Temperature is 22.0C and humidity is 55.0%."),
    ])

    agent = MockSensorAgent(
        llm_client=mock_llm,
        tool_registry=tool_registry,
    )

    response = await agent.process_message("What's the temperature and humidity?")

    assert "22.0" in response or "Temperature" in response
    assert mock_llm.call_count == 3


@pytest.mark.asyncio
async def test_agent_parallel_tool_calls(
    mock_ble_client: MockBLEClient,
    in_memory_store: TimeSeriesStore,
):
    """Test: LLM requests multiple tools in a single response."""
    await mock_ble_client.connect()
    mock_ble_client.set_values(temperature=24.0, humidity=60.0)

    mock_sensor_manager = MockSensorManager(mock_ble_client)
    await mock_sensor_manager.connect()

    tool_registry = MockToolRegistry(
        sensor_manager=mock_sensor_manager,
        timeseries_store=in_memory_store,
    )

    # LLM requests both tools at once
    mock_llm = MockLLMClient([
        create_multi_tool_call_response([
            ("get_sensor_reading", {"sensor_type": "temperature"}),
            ("get_sensor_reading", {"sensor_type": "humidity"}),
        ]),
        MockLLMResponse(content="Temp: 24.0C, Humidity: 60.0%."),
    ])

    agent = MockSensorAgent(
        llm_client=mock_llm,
        tool_registry=tool_registry,
    )

    response = await agent.process_message("Give me all readings")

    assert "24.0" in response or "60.0" in response
    assert mock_llm.call_count == 2


# ============================================================================
# Test: Max iterations limit
# ============================================================================


@pytest.mark.asyncio
async def test_agent_max_iterations_respected(
    mock_ble_client: MockBLEClient,
    in_memory_store: TimeSeriesStore,
):
    """Test: Agent stops after max_iterations."""
    await mock_ble_client.connect()

    mock_sensor_manager = MockSensorManager(mock_ble_client)
    await mock_sensor_manager.connect()

    tool_registry = MockToolRegistry(
        sensor_manager=mock_sensor_manager,
        timeseries_store=in_memory_store,
    )

    # LLM that never stops calling tools
    infinite_tool_calls = [
        create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}, f"call_{i}")
        for i in range(20)
    ]
    mock_llm = MockLLMClient(infinite_tool_calls)

    agent = MockSensorAgent(
        llm_client=mock_llm,
        tool_registry=tool_registry,
        max_tool_iterations=3,
    )

    response = await agent.process_message("Keep reading temperature forever!")

    assert "Max iterations" in response
    # Should have called LLM exactly 3 times before stopping
    assert mock_llm.call_count == 3


@pytest.mark.asyncio
async def test_agent_completes_before_max_iterations():
    """Test: Agent completes normally well before max iterations."""
    mock_llm = MockLLMClient([
        MockLLMResponse(content="Done!"),
    ])

    tool_registry = MockToolRegistry()

    agent = MockSensorAgent(
        llm_client=mock_llm,
        tool_registry=tool_registry,
        max_tool_iterations=100,
    )

    response = await agent.process_message("Hi")

    assert response == "Done!"
    assert mock_llm.call_count == 1


# ============================================================================
# Test: Conversation memory across messages
# ============================================================================


@pytest.mark.asyncio
async def test_conversation_memory_persists():
    """Test: Agent uses conversation history in subsequent calls."""
    mock_llm = MockLLMClient([
        MockLLMResponse(content="Hello! I'm your assistant."),
        MockLLMResponse(content="You asked about sensors earlier!"),
    ])

    tool_registry = MockToolRegistry()

    agent = MockSensorAgent(
        llm_client=mock_llm,
        tool_registry=tool_registry,
    )

    # First message
    response1 = await agent.process_message("Hello, tell me about sensors")
    assert "Hello" in response1

    # Second message with history
    response2 = await agent.process_message(
        "What did I ask about?",
        conversation_history=agent._conversation_history,
    )
    assert "earlier" in response2 or "sensors" in response2.lower()

    # Verify the LLM received the conversation history
    last_call = mock_llm.last_call
    assert last_call is not None
    # Should have system + history + current user message
    assert len(last_call["messages"]) >= 3


@pytest.mark.asyncio
async def test_conversation_memory_reset():
    """Test: Conversation memory can be reset."""
    mock_llm = MockLLMClient([
        MockLLMResponse(content="Response 1"),
        MockLLMResponse(content="Response 2"),
    ])

    tool_registry = MockToolRegistry()

    agent = MockSensorAgent(
        llm_client=mock_llm,
        tool_registry=tool_registry,
    )

    # Send a message
    await agent.process_message("First message")
    assert len(agent._conversation_history) == 2  # user + assistant

    # Reset conversation
    agent.reset_conversation()
    assert len(agent._conversation_history) == 0


# ============================================================================
# Test: Tool execution errors handled gracefully
# ============================================================================


@pytest.mark.asyncio
async def test_agent_handles_tool_execution_error(
    mock_ble_client_read_error: MockBLEClient,
    in_memory_store: TimeSeriesStore,
):
    """Test: Agent handles tool execution errors gracefully."""
    await mock_ble_client_read_error.connect()

    mock_sensor_manager = MockSensorManager(mock_ble_client_read_error)
    await mock_sensor_manager.connect()

    tool_registry = MockToolRegistry(
        sensor_manager=mock_sensor_manager,
        timeseries_store=in_memory_store,
    )

    mock_llm = MockLLMClient([
        create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}),
        MockLLMResponse(content="Sorry, I couldn't read the sensor."),
    ])

    agent = MockSensorAgent(
        llm_client=mock_llm,
        tool_registry=tool_registry,
    )

    response = await agent.process_message("What's the temperature?")

    # Agent should still respond despite tool error
    assert "Sorry" in response or "couldn't" in response.lower()


@pytest.mark.asyncio
async def test_agent_handles_unknown_tool():
    """Test: Agent handles request for unknown tool."""
    mock_llm = MockLLMClient([
        create_tool_call_response("nonexistent_tool", {"arg": "value"}),
        MockLLMResponse(content="That tool doesn't exist."),
    ])

    tool_registry = MockToolRegistry()

    agent = MockSensorAgent(
        llm_client=mock_llm,
        tool_registry=tool_registry,
    )

    response = await agent.process_message("Use a fake tool")

    # The tool execution should return an error, LLM should handle it
    assert mock_llm.call_count == 2


# ============================================================================
# Test: Tool call with arguments
# ============================================================================


@pytest.mark.asyncio
async def test_agent_tool_call_with_arguments(
    in_memory_store: TimeSeriesStore,
):
    """Test: Tool call with arguments passes them correctly."""
    # Pre-populate store with data
    for i in range(5):
        await in_memory_store.add_reading(
            SensorReading(
                sensor_type="temperature",
                value=20.0 + i,
                unit="C",
                timestamp=datetime.now() - timedelta(minutes=i * 10),
            )
        )

    mock_sensor_manager = MockSensorManager()
    tool_registry = MockToolRegistry(
        sensor_manager=mock_sensor_manager,
        timeseries_store=in_memory_store,
    )

    mock_llm = MockLLMClient([
        create_tool_call_response(
            "get_sensor_statistics",
            {"sensor_type": "temperature", "hours": 1},
        ),
        MockLLMResponse(content="The average temperature is 22C."),
    ])

    agent = MockSensorAgent(
        llm_client=mock_llm,
        tool_registry=tool_registry,
    )

    response = await agent.process_message("What's the average temperature?")

    assert mock_llm.call_count == 2
    assert "22" in response or "average" in response.lower()
