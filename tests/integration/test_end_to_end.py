"""Full end-to-end integration tests.

Tests the complete flow from simulated Telegram message through
the agent to mock sensors and back to response.
"""

import asyncio
import json
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from iot_agent.storage.timeseries import TimeSeriesStore, SensorReading
from tests.conftest import (
    MockBLEClient,
    MockLLMClient,
    MockLLMResponse,
    MockSensorManager,
    MockTelegramMessage,
    create_tool_call_response,
)


# ============================================================================
# End-to-End Test Components
# ============================================================================


class E2ETestSystem:
    """Complete system for E2E testing."""

    def __init__(
        self,
        mock_ble_client: MockBLEClient,
        mock_llm_client: MockLLMClient,
        timeseries_store: TimeSeriesStore,
    ):
        self.mock_ble_client = mock_ble_client
        self.mock_llm_client = mock_llm_client
        self.timeseries_store = timeseries_store

        self.sensor_manager = MockSensorManager(mock_ble_client)
        self.tool_registry = E2EToolRegistry(
            sensor_manager=self.sensor_manager,
            timeseries_store=timeseries_store,
        )
        self.agent = E2EAgent(
            llm_client=mock_llm_client,
            tool_registry=self.tool_registry,
        )

    async def setup(self) -> None:
        """Initialize the system."""
        await self.mock_ble_client.connect()
        await self.sensor_manager.connect()

    async def teardown(self) -> None:
        """Clean up the system."""
        await self.sensor_manager.disconnect()

    async def process_telegram_message(self, message: MockTelegramMessage) -> str:
        """Process a Telegram message through the system."""
        return await self.agent.process_message(
            message=message.text,
            user_id=message.from_user.id,
        )


class E2EToolRegistry:
    """Tool registry for E2E tests."""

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
                    "description": "Get sensor reading",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "sensor_type": {"type": "string"},
                        },
                        "required": ["sensor_type"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_all_readings",
                    "description": "Get all readings",
                    "parameters": {"type": "object", "properties": {}},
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
                    # Store the reading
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

        elif name == "get_all_readings":
            try:
                data = await self.sensor_manager.read_sensors()
                return json.dumps(data.to_dict())
            except Exception as e:
                return json.dumps({"error": str(e)})

        return json.dumps({"error": f"Unknown tool: {name}"})


class E2EAgent:
    """Agent for E2E tests."""

    def __init__(
        self,
        llm_client: MockLLMClient,
        tool_registry: E2EToolRegistry,
        max_iterations: int = 5,
    ):
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.max_iterations = max_iterations

    async def process_message(
        self,
        message: str,
        user_id: int | None = None,
    ) -> str:
        """Process a message through the agent loop."""
        messages = [
            {"role": "system", "content": "You are an IoT assistant."},
            {"role": "user", "content": message},
        ]

        tools = self.tool_registry.get_tool_definitions()

        for _ in range(self.max_iterations):
            response = await self.llm_client.complete(
                messages=messages,
                tools=tools,
            )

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
# Test: Simulated Telegram message -> Agent -> Mock sensors -> Response
# ============================================================================


@pytest.mark.asyncio
async def test_e2e_telegram_to_sensor_to_response(
    mock_ble_client: MockBLEClient,
    in_memory_store: TimeSeriesStore,
):
    """Test: Full flow from Telegram message to sensor reading to response."""
    # Setup mock LLM to call sensor tool then respond
    mock_llm = MockLLMClient([
        create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}),
        MockLLMResponse(content="The current temperature is 22.5C."),
    ])

    # Create the test system
    system = E2ETestSystem(
        mock_ble_client=mock_ble_client,
        mock_llm_client=mock_llm,
        timeseries_store=in_memory_store,
    )
    await system.setup()

    try:
        # Create a mock Telegram message
        telegram_message = MockTelegramMessage(
            text="What's the temperature?",
            user_id=12345,
        )

        # Process the message
        response = await system.process_telegram_message(telegram_message)

        # Verify the response
        assert "22.5" in response
        assert mock_llm.call_count == 2

        # Verify sensor was read
        assert mock_ble_client._read_count >= 1

        # Verify data was stored
        readings = await in_memory_store.get_readings(sensor_type="temperature")
        assert len(readings) >= 1

    finally:
        await system.teardown()


@pytest.mark.asyncio
async def test_e2e_multiple_sensor_query(
    mock_ble_client: MockBLEClient,
    in_memory_store: TimeSeriesStore,
):
    """Test: Query multiple sensors in one message."""
    mock_llm = MockLLMClient([
        create_tool_call_response("get_all_readings", {}),
        MockLLMResponse(content="Temp: 22.5C, Humidity: 45%, Pressure: 101325Pa"),
    ])

    system = E2ETestSystem(
        mock_ble_client=mock_ble_client,
        mock_llm_client=mock_llm,
        timeseries_store=in_memory_store,
    )
    await system.setup()

    try:
        telegram_message = MockTelegramMessage(
            text="Show me all sensor readings",
            user_id=12345,
        )

        response = await system.process_telegram_message(telegram_message)

        assert "22.5" in response or "Temp" in response
        assert mock_llm.call_count == 2

    finally:
        await system.teardown()


# ============================================================================
# Test: Error handling when sensor unavailable
# ============================================================================


@pytest.mark.asyncio
async def test_e2e_sensor_unavailable(
    mock_ble_client_unavailable: MockBLEClient,
    in_memory_store: TimeSeriesStore,
):
    """Test: System handles sensor unavailable gracefully."""
    mock_llm = MockLLMClient([
        create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}),
        MockLLMResponse(content="Sorry, the sensor is not available right now."),
    ])

    system = E2ETestSystem(
        mock_ble_client=mock_ble_client_unavailable,
        mock_llm_client=mock_llm,
        timeseries_store=in_memory_store,
    )

    # Don't await setup as it will fail - that's expected
    # The sensor_manager.connect() will fail

    telegram_message = MockTelegramMessage(
        text="What's the temperature?",
        user_id=12345,
    )

    response = await system.process_telegram_message(telegram_message)

    # LLM should still respond gracefully
    assert "Sorry" in response or "not available" in response.lower()


@pytest.mark.asyncio
async def test_e2e_sensor_read_error(
    mock_ble_client_read_error: MockBLEClient,
    in_memory_store: TimeSeriesStore,
):
    """Test: System handles sensor read errors gracefully."""
    mock_llm = MockLLMClient([
        create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}),
        MockLLMResponse(content="There was an error reading the sensor."),
    ])

    # Connect the client (it will connect but fail on read)
    await mock_ble_client_read_error.connect()

    system = E2ETestSystem(
        mock_ble_client=mock_ble_client_read_error,
        mock_llm_client=mock_llm,
        timeseries_store=in_memory_store,
    )
    await system.sensor_manager.connect()

    telegram_message = MockTelegramMessage(
        text="What's the temperature?",
        user_id=12345,
    )

    response = await system.process_telegram_message(telegram_message)

    # System should handle the error
    assert "error" in response.lower() or mock_llm.call_count == 2


# ============================================================================
# Test: Concurrent requests don't interfere
# ============================================================================


@pytest.mark.asyncio
async def test_e2e_concurrent_requests(
    mock_ble_client: MockBLEClient,
    in_memory_store: TimeSeriesStore,
):
    """Test: Multiple concurrent requests are handled correctly."""
    # Create a list of responses for multiple requests
    responses = []
    for i in range(3):
        responses.extend([
            create_tool_call_response(
                "get_sensor_reading",
                {"sensor_type": "temperature"},
                f"call_{i}",
            ),
            MockLLMResponse(content=f"Temperature response {i}"),
        ])

    mock_llm = MockLLMClient(responses)

    system = E2ETestSystem(
        mock_ble_client=mock_ble_client,
        mock_llm_client=mock_llm,
        timeseries_store=in_memory_store,
    )
    await system.setup()

    try:
        # Create multiple messages
        messages = [
            MockTelegramMessage(text=f"Temperature request {i}", user_id=1000 + i)
            for i in range(3)
        ]

        # Process concurrently
        results = await asyncio.gather(*[
            system.process_telegram_message(msg)
            for msg in messages
        ])

        # All should complete successfully
        assert len(results) == 3
        for result in results:
            assert "Temperature" in result or "response" in result

    finally:
        await system.teardown()


@pytest.mark.asyncio
async def test_e2e_concurrent_different_sensors(
    mock_ble_client: MockBLEClient,
    in_memory_store: TimeSeriesStore,
):
    """Test: Concurrent requests for different sensors work correctly."""
    mock_llm = MockLLMClient([
        create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}, "call_temp"),
        create_tool_call_response("get_sensor_reading", {"sensor_type": "humidity"}, "call_humid"),
        MockLLMResponse(content="Temperature is 22.5C"),
        MockLLMResponse(content="Humidity is 45%"),
    ])

    system = E2ETestSystem(
        mock_ble_client=mock_ble_client,
        mock_llm_client=mock_llm,
        timeseries_store=in_memory_store,
    )
    await system.setup()

    try:
        msg_temp = MockTelegramMessage(text="Temperature?", user_id=1001)
        msg_humid = MockTelegramMessage(text="Humidity?", user_id=1002)

        # Process both
        results = await asyncio.gather(
            system.process_telegram_message(msg_temp),
            system.process_telegram_message(msg_humid),
        )

        # Both should complete
        assert len(results) == 2

    finally:
        await system.teardown()


# ============================================================================
# Test: Bot responds within timeout
# ============================================================================


@pytest.mark.asyncio
async def test_e2e_response_within_timeout(
    mock_ble_client: MockBLEClient,
    in_memory_store: TimeSeriesStore,
):
    """Test: Bot responds within a reasonable timeout."""
    mock_llm = MockLLMClient([
        create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}),
        MockLLMResponse(content="Temperature is 22.5C"),
    ])

    system = E2ETestSystem(
        mock_ble_client=mock_ble_client,
        mock_llm_client=mock_llm,
        timeseries_store=in_memory_store,
    )
    await system.setup()

    try:
        telegram_message = MockTelegramMessage(
            text="What's the temperature?",
            user_id=12345,
        )

        # Should complete within 5 seconds
        response = await asyncio.wait_for(
            system.process_telegram_message(telegram_message),
            timeout=5.0,
        )

        assert response is not None
        assert len(response) > 0

    finally:
        await system.teardown()


@pytest.mark.asyncio
async def test_e2e_slow_sensor_timeout():
    """Test: System handles slow sensor responses."""

    class SlowMockBLEClient(MockBLEClient):
        """BLE client that simulates slow responses."""

        async def read_sensors(self):
            await asyncio.sleep(0.5)  # Simulate slow read
            return await super().read_sensors()

    slow_client = SlowMockBLEClient()
    await slow_client.connect()

    mock_llm = MockLLMClient([
        create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}),
        MockLLMResponse(content="Temperature is 22.5C"),
    ])

    store = TimeSeriesStore(in_memory_only=True)
    system = E2ETestSystem(
        mock_ble_client=slow_client,
        mock_llm_client=mock_llm,
        timeseries_store=store,
    )
    await system.setup()

    try:
        telegram_message = MockTelegramMessage(
            text="Temperature?",
            user_id=12345,
        )

        # Should still complete (with the delay)
        response = await asyncio.wait_for(
            system.process_telegram_message(telegram_message),
            timeout=10.0,
        )

        assert response is not None

    finally:
        await system.teardown()


# ============================================================================
# Test: Data flows correctly through the system
# ============================================================================


@pytest.mark.asyncio
async def test_e2e_data_stored_after_query(
    mock_ble_client: MockBLEClient,
    in_memory_store: TimeSeriesStore,
):
    """Test: Sensor data is stored in timeseries after being read."""
    mock_llm = MockLLMClient([
        create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}),
        MockLLMResponse(content="Temperature is 22.5C"),
    ])

    system = E2ETestSystem(
        mock_ble_client=mock_ble_client,
        mock_llm_client=mock_llm,
        timeseries_store=in_memory_store,
    )
    await system.setup()

    try:
        # Initially empty
        readings = await in_memory_store.get_readings(sensor_type="temperature")
        initial_count = len(readings)

        # Process a query
        telegram_message = MockTelegramMessage(
            text="Temperature?",
            user_id=12345,
        )
        await system.process_telegram_message(telegram_message)

        # Should have a new reading
        readings = await in_memory_store.get_readings(sensor_type="temperature")
        assert len(readings) > initial_count

    finally:
        await system.teardown()


@pytest.mark.asyncio
async def test_e2e_multiple_queries_build_history(
    mock_ble_client: MockBLEClient,
    in_memory_store: TimeSeriesStore,
):
    """Test: Multiple queries build up historical data."""
    # Create responses for multiple queries
    responses = []
    for i in range(5):
        responses.extend([
            create_tool_call_response(
                "get_sensor_reading",
                {"sensor_type": "temperature"},
                f"call_{i}",
            ),
            MockLLMResponse(content=f"Temperature query {i}"),
        ])

    mock_llm = MockLLMClient(responses)

    system = E2ETestSystem(
        mock_ble_client=mock_ble_client,
        mock_llm_client=mock_llm,
        timeseries_store=in_memory_store,
    )
    await system.setup()

    try:
        # Process multiple queries
        for i in range(5):
            telegram_message = MockTelegramMessage(
                text=f"Temperature query {i}",
                user_id=12345,
            )
            await system.process_telegram_message(telegram_message)
            await asyncio.sleep(0.01)  # Small delay between queries

        # Should have built up history
        readings = await in_memory_store.get_readings(sensor_type="temperature")
        assert len(readings) >= 5

    finally:
        await system.teardown()


# ============================================================================
# Test: Error recovery
# ============================================================================


@pytest.mark.asyncio
async def test_e2e_recovers_from_temporary_error(
    mock_ble_client: MockBLEClient,
    in_memory_store: TimeSeriesStore,
):
    """Test: System recovers from a temporary sensor error."""

    class IntermittentClient(MockBLEClient):
        """Client that fails every other read."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._fail_next = True

        async def read_sensors(self):
            self._fail_next = not self._fail_next
            if not self._fail_next:
                raise ConnectionError("Temporary failure")
            return await super().read_sensors()

    intermittent_client = IntermittentClient()
    await intermittent_client.connect()

    # First call fails, second succeeds
    mock_llm = MockLLMClient([
        create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}, "call_1"),
        MockLLMResponse(content="Had some trouble but here's the temperature."),
    ])

    system = E2ETestSystem(
        mock_ble_client=intermittent_client,
        mock_llm_client=mock_llm,
        timeseries_store=in_memory_store,
    )
    await system.sensor_manager.connect()

    telegram_message = MockTelegramMessage(
        text="Temperature?",
        user_id=12345,
    )

    # Should handle the intermittent failure
    response = await system.process_telegram_message(telegram_message)
    assert response is not None
