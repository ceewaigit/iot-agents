"""Integration tests for dynamic sensor discovery.

Tests the full flow of:
- Discovering available sensors at runtime
- Dynamically adapting to sensor availability changes
- Audio level sensor integration
- Sensor list updates reflecting hardware changes
"""

import asyncio
import json
from datetime import datetime

import pytest

from iot_agent.hardware.base import SensorData
from iot_agent.storage.timeseries import TimeSeriesStore, SensorReading
from tests.conftest import (
    MockBLEClient,
    MockLLMClient,
    MockLLMResponse,
    MockSensorManager,
    create_tool_call_response,
)


# ============================================================================
# Test Components for Dynamic Discovery
# ============================================================================


class DynamicToolRegistry:
    """Tool registry that adapts to available sensors."""

    def __init__(
        self,
        sensor_manager: MockSensorManager,
        timeseries_store: TimeSeriesStore,
    ):
        self.sensor_manager = sensor_manager
        self.timeseries_store = timeseries_store

    def get_tool_definitions(self) -> list[dict]:
        """Get tool definitions based on available sensors."""
        available = self.sensor_manager.get_available_sensor_types()

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "list_available_sensors",
                    "description": "List dynamically discovered sensors",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ]

        # Add read tool for each available sensor
        for sensor_type in available:
            tools.append({
                "type": "function",
                "function": {
                    "name": f"read_{sensor_type}",
                    "description": f"Read {sensor_type} sensor",
                    "parameters": {"type": "object", "properties": {}},
                },
            })

        return tools

    async def execute_tool(self, name: str, arguments: dict) -> str:
        """Execute a tool and return result."""
        if name == "list_available_sensors":
            sensors = await self.sensor_manager.list_sensors()
            active = [s for s in sensors if s["active"]]
            return json.dumps({
                "available_sensors": [s["type"] for s in active],
                "total_discovered": len(active),
                "sensors": active,
            })

        if name.startswith("read_"):
            sensor_type = name[5:]  # Remove "read_" prefix
            try:
                value = await self.sensor_manager.get_sensor_value(sensor_type)
                if value is not None:
                    # Store the reading
                    await self.timeseries_store.add_reading(
                        SensorReading(
                            sensor_type=sensor_type,
                            value=value,
                            unit=self._get_unit(sensor_type),
                        )
                    )
                    return json.dumps({
                        "sensor_type": sensor_type,
                        "value": value,
                        "unit": self._get_unit(sensor_type),
                        "timestamp": datetime.now().isoformat(),
                    })
                return json.dumps({"error": f"Sensor {sensor_type} not available"})
            except Exception as e:
                return json.dumps({"error": str(e)})

        return json.dumps({"error": f"Unknown tool: {name}"})

    def _get_unit(self, sensor_type: str) -> str:
        """Get unit for sensor type."""
        units = {
            "temperature": "C",
            "humidity": "%",
            "pressure": "Pa",
            "light": "lux",
            "motion": "bool",
            "audio_level": "dB",
        }
        return units.get(sensor_type, "")


class DynamicAgent:
    """Agent that uses dynamic sensor discovery."""

    def __init__(
        self,
        llm_client: MockLLMClient,
        tool_registry: DynamicToolRegistry,
        max_iterations: int = 5,
    ):
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.max_iterations = max_iterations

    async def process_message(self, message: str) -> str:
        """Process a message through the agent loop."""
        messages = [
            {"role": "system", "content": "You are an IoT assistant with dynamic sensor discovery."},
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
# Test: Dynamic Sensor Discovery Integration
# ============================================================================


@pytest.mark.asyncio
async def test_dynamic_discovery_lists_available_sensors(
    in_memory_store: TimeSeriesStore,
):
    """Test: Dynamic discovery lists only available sensors."""
    client = MockBLEClient(
        available_sensors=["temperature", "humidity", "audio_level"],
        temperature=22.5,
        humidity=45.0,
        audio_level=55.0,
    )
    manager = MockSensorManager(client)
    await manager.connect()

    mock_llm = MockLLMClient([
        create_tool_call_response("list_available_sensors", {}),
        MockLLMResponse(content="Found temperature, humidity, and audio_level sensors."),
    ])

    tool_registry = DynamicToolRegistry(
        sensor_manager=manager,
        timeseries_store=in_memory_store,
    )
    agent = DynamicAgent(llm_client=mock_llm, tool_registry=tool_registry)

    response = await agent.process_message("What sensors are available?")

    assert "temperature" in response.lower() or mock_llm.call_count == 2


@pytest.mark.asyncio
async def test_dynamic_discovery_reads_audio_level(
    in_memory_store: TimeSeriesStore,
):
    """Test: Dynamic discovery can read audio level sensor."""
    client = MockBLEClient(
        available_sensors=["temperature", "audio_level"],
        temperature=22.5,
        audio_level=65.0,
    )
    manager = MockSensorManager(client)
    await manager.connect()

    mock_llm = MockLLMClient([
        create_tool_call_response("read_audio_level", {}),
        MockLLMResponse(content="The audio level is 65 dB."),
    ])

    tool_registry = DynamicToolRegistry(
        sensor_manager=manager,
        timeseries_store=in_memory_store,
    )
    agent = DynamicAgent(llm_client=mock_llm, tool_registry=tool_registry)

    response = await agent.process_message("What's the audio level?")

    assert "65" in response
    assert mock_llm.call_count == 2

    # Verify data was stored
    readings = await in_memory_store.get_readings(sensor_type="audio_level")
    assert len(readings) == 1
    assert readings[0].value == 65.0


@pytest.mark.asyncio
async def test_dynamic_discovery_adapts_to_changes(
    in_memory_store: TimeSeriesStore,
):
    """Test: Tool definitions adapt when sensor availability changes."""
    client = MockBLEClient(
        available_sensors=["temperature"],
        temperature=22.5,
        audio_level=65.0,
    )
    manager = MockSensorManager(client)
    await manager.connect()

    tool_registry = DynamicToolRegistry(
        sensor_manager=manager,
        timeseries_store=in_memory_store,
    )

    # Initially only temperature available
    tools1 = tool_registry.get_tool_definitions()
    tool_names1 = [t["function"]["name"] for t in tools1]
    assert "read_temperature" in tool_names1
    assert "read_audio_level" not in tool_names1

    # Add audio sensor
    client.set_available_sensors(["temperature", "audio_level"])

    # Tools should now include audio_level
    tools2 = tool_registry.get_tool_definitions()
    tool_names2 = [t["function"]["name"] for t in tools2]
    assert "read_temperature" in tool_names2
    assert "read_audio_level" in tool_names2


@pytest.mark.asyncio
async def test_dynamic_discovery_handles_unavailable_sensor(
    in_memory_store: TimeSeriesStore,
):
    """Test: Agent handles requests for unavailable sensors."""
    client = MockBLEClient(
        available_sensors=["temperature"],  # No audio_level
        temperature=22.5,
        audio_level=65.0,
    )
    manager = MockSensorManager(client)
    await manager.connect()

    mock_llm = MockLLMClient([
        create_tool_call_response("read_audio_level", {}),
        MockLLMResponse(content="The audio sensor is not available."),
    ])

    tool_registry = DynamicToolRegistry(
        sensor_manager=manager,
        timeseries_store=in_memory_store,
    )
    agent = DynamicAgent(llm_client=mock_llm, tool_registry=tool_registry)

    response = await agent.process_message("What's the audio level?")

    # Agent should handle the unavailable sensor gracefully
    assert mock_llm.call_count == 2


# ============================================================================
# Test: Audio Level Sensor Integration
# ============================================================================


@pytest.mark.asyncio
async def test_audio_level_storage_integration(
    in_memory_store: TimeSeriesStore,
):
    """Test: Audio level readings are stored correctly."""
    client = MockBLEClient(
        available_sensors=["audio_level"],
        audio_level=55.0,
    )
    manager = MockSensorManager(client)
    await manager.connect()

    tool_registry = DynamicToolRegistry(
        sensor_manager=manager,
        timeseries_store=in_memory_store,
    )

    # Simulate multiple audio readings
    for expected_level in [55.0, 60.0, 65.0, 70.0, 75.0]:
        client.set_values(audio_level=expected_level)
        await tool_registry.execute_tool("read_audio_level", {})

    # Verify all readings stored
    readings = await in_memory_store.get_readings(sensor_type="audio_level")
    assert len(readings) == 5

    # Check values
    values = [r.value for r in readings]
    assert 55.0 in values
    assert 75.0 in values


@pytest.mark.asyncio
async def test_audio_level_statistics(
    in_memory_store: TimeSeriesStore,
):
    """Test: Audio level statistics calculation."""
    # Add audio readings directly
    for level in [40.0, 50.0, 60.0, 70.0, 80.0]:
        await in_memory_store.add_reading(
            SensorReading(
                sensor_type="audio_level",
                value=level,
                unit="dB",
            )
        )

    stats = await in_memory_store.get_statistics("audio_level", hours=1)

    assert stats is not None
    assert stats["min"] == 40.0
    assert stats["max"] == 80.0
    assert stats["avg"] == 60.0
    assert stats["count"] == 5


# ============================================================================
# Test: Mixed Sensor Discovery
# ============================================================================


@pytest.mark.asyncio
async def test_mixed_environmental_and_audio_sensors(
    in_memory_store: TimeSeriesStore,
):
    """Test: System handles mix of environmental and audio sensors."""
    client = MockBLEClient(
        available_sensors=["temperature", "humidity", "audio_level"],
        temperature=22.5,
        humidity=45.0,
        audio_level=55.0,
    )
    manager = MockSensorManager(client)
    await manager.connect()

    mock_llm = MockLLMClient([
        create_tool_call_response("list_available_sensors", {}),
        create_tool_call_response("read_temperature", {}),
        create_tool_call_response("read_audio_level", {}),
        MockLLMResponse(content="Temperature: 22.5C, Audio: 55dB"),
    ])

    tool_registry = DynamicToolRegistry(
        sensor_manager=manager,
        timeseries_store=in_memory_store,
    )
    agent = DynamicAgent(llm_client=mock_llm, tool_registry=tool_registry)

    response = await agent.process_message("What are all sensor readings?")

    # Verify multiple readings stored
    temp_readings = await in_memory_store.get_readings(sensor_type="temperature")
    audio_readings = await in_memory_store.get_readings(sensor_type="audio_level")

    assert len(temp_readings) == 1
    assert len(audio_readings) == 1


@pytest.mark.asyncio
async def test_sensor_discovery_after_reconnect(
    in_memory_store: TimeSeriesStore,
):
    """Test: Sensor discovery works correctly after reconnection."""
    client = MockBLEClient(
        available_sensors=["temperature"],
        temperature=22.5,
    )
    manager = MockSensorManager(client)

    # Initial connection
    await manager.connect()
    discovered1 = await manager.discover_sensors()
    assert discovered1 == ["temperature"]

    # Disconnect
    await manager.disconnect()

    # Simulate hardware change
    client.set_available_sensors(["temperature", "audio_level"])
    client.set_values(audio_level=60.0)

    # Reconnect
    await manager.connect()
    discovered2 = await manager.discover_sensors()

    assert "temperature" in discovered2
    assert "audio_level" in discovered2


@pytest.mark.asyncio
async def test_list_sensors_shows_inactive_sensors(
    in_memory_store: TimeSeriesStore,
):
    """Test: list_sensors shows all sensor types with correct active status."""
    client = MockBLEClient(
        available_sensors=["temperature", "audio_level"],  # Only 2 active
    )
    manager = MockSensorManager(client)
    await manager.connect()

    sensors = await manager.list_sensors()

    # Should list all sensor types
    assert len(sensors) == 6  # All sensor types

    # Check active status
    sensor_dict = {s["type"]: s for s in sensors}
    assert sensor_dict["temperature"]["active"] is True
    assert sensor_dict["audio_level"]["active"] is True
    assert sensor_dict["humidity"]["active"] is False
    assert sensor_dict["pressure"]["active"] is False
    assert sensor_dict["light"]["active"] is False
    assert sensor_dict["motion"]["active"] is False


# ============================================================================
# Test: Edge Cases
# ============================================================================


@pytest.mark.asyncio
async def test_no_sensors_available():
    """Test: System handles case with no sensors available."""
    client = MockBLEClient(available_sensors=[])
    manager = MockSensorManager(client)
    await manager.connect()

    discovered = await manager.discover_sensors()
    # discovered returns the client's available_sensors list, which is empty
    assert discovered == []

    sensors = await manager.list_sensors()
    active_sensors = [s for s in sensors if s["active"]]
    # No active sensors since available_sensors is empty
    assert len(active_sensors) == 0


@pytest.mark.asyncio
async def test_sensors_not_discovered_when_disconnected():
    """Test: No sensors discovered when not connected."""
    client = MockBLEClient(
        available_sensors=["temperature", "humidity", "audio_level"]
    )
    manager = MockSensorManager(client)
    # Note: Not connecting

    discovered = await manager.discover_sensors()
    # Should return empty list since not connected
    assert discovered == []


@pytest.mark.asyncio
async def test_sensor_becomes_unavailable_during_operation(
    in_memory_store: TimeSeriesStore,
):
    """Test: System handles sensor becoming unavailable."""
    client = MockBLEClient(
        available_sensors=["temperature", "audio_level"],
        temperature=22.5,
        audio_level=55.0,
    )
    manager = MockSensorManager(client)
    await manager.connect()

    tool_registry = DynamicToolRegistry(
        sensor_manager=manager,
        timeseries_store=in_memory_store,
    )

    # Read audio level successfully
    result1 = await tool_registry.execute_tool("read_audio_level", {})
    data1 = json.loads(result1)
    assert "error" not in data1
    assert data1["value"] == 55.0

    # Simulate sensor becoming unavailable
    client.set_available_sensors(["temperature"])

    # Try to read audio level again
    result2 = await tool_registry.execute_tool("read_audio_level", {})
    data2 = json.loads(result2)
    assert "error" in data2 or data2.get("value") is None


@pytest.mark.asyncio
async def test_concurrent_discovery_and_reads(
    in_memory_store: TimeSeriesStore,
):
    """Test: Concurrent sensor discovery and reading operations."""
    client = MockBLEClient(
        available_sensors=["temperature", "humidity", "audio_level"],
        temperature=22.5,
        humidity=45.0,
        audio_level=55.0,
    )
    manager = MockSensorManager(client)
    await manager.connect()

    tool_registry = DynamicToolRegistry(
        sensor_manager=manager,
        timeseries_store=in_memory_store,
    )

    async def discover():
        for _ in range(5):
            await tool_registry.execute_tool("list_available_sensors", {})
            await asyncio.sleep(0.01)

    async def read_temp():
        for _ in range(5):
            await tool_registry.execute_tool("read_temperature", {})
            await asyncio.sleep(0.01)

    async def read_audio():
        for _ in range(5):
            await tool_registry.execute_tool("read_audio_level", {})
            await asyncio.sleep(0.01)

    # Run concurrently
    await asyncio.gather(discover(), read_temp(), read_audio())

    # Verify readings stored
    temp_readings = await in_memory_store.get_readings(sensor_type="temperature")
    audio_readings = await in_memory_store.get_readings(sensor_type="audio_level")

    assert len(temp_readings) == 5
    assert len(audio_readings) == 5
