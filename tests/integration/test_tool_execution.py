"""Integration tests for tool registry and execution.

Tests the tool registry including:
- Tool schema validation
- Tool execution with correct format
- Unknown tool handling
- JSON serialization of results
"""

import json
from datetime import datetime, timedelta

import pytest

from iot_agent.storage.timeseries import TimeSeriesStore, SensorReading
from tests.conftest import MockBLEClient, MockSensorManager


# ============================================================================
# Test Tool Registry Implementation
# ============================================================================


class MockToolRegistryForTests:
    """Tool registry for testing purposes."""

    def __init__(
        self,
        sensor_manager: MockSensorManager | None = None,
        timeseries_store: TimeSeriesStore | None = None,
    ):
        self.sensor_manager = sensor_manager
        self.timeseries_store = timeseries_store
        self._tools: dict[str, dict] = {}
        self._tool_definitions: list[dict] = []
        self._register_tools()

    def _register_tools(self) -> None:
        """Register all available tools."""
        # Get sensor reading tool
        self._register_tool(
            name="get_sensor_reading",
            description="Get the current reading from a specific sensor",
            parameters={
                "type": "object",
                "properties": {
                    "sensor_type": {
                        "type": "string",
                        "enum": ["temperature", "humidity", "pressure", "light", "motion"],
                        "description": "The type of sensor to read",
                    },
                },
                "required": ["sensor_type"],
            },
        )

        # Get all readings tool
        self._register_tool(
            name="get_all_readings",
            description="Get current readings from all available sensors",
            parameters={
                "type": "object",
                "properties": {},
            },
        )

        # Get sensor history tool
        self._register_tool(
            name="get_sensor_history",
            description="Get historical readings for a sensor over a time period",
            parameters={
                "type": "object",
                "properties": {
                    "sensor_type": {
                        "type": "string",
                        "enum": ["temperature", "humidity", "pressure", "light", "motion"],
                        "description": "The type of sensor to query",
                    },
                    "hours": {
                        "type": "integer",
                        "description": "Number of hours to look back",
                        "default": 1,
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of readings",
                        "default": 10,
                    },
                },
                "required": ["sensor_type"],
            },
        )

        # Get sensor statistics tool
        self._register_tool(
            name="get_sensor_statistics",
            description="Get statistical summary for a sensor",
            parameters={
                "type": "object",
                "properties": {
                    "sensor_type": {
                        "type": "string",
                        "enum": ["temperature", "humidity", "pressure", "light", "motion"],
                        "description": "The type of sensor to analyze",
                    },
                    "hours": {
                        "type": "integer",
                        "description": "Number of hours to analyze",
                        "default": 1,
                    },
                },
                "required": ["sensor_type"],
            },
        )

        # List sensors tool
        self._register_tool(
            name="list_sensors",
            description="List all available sensors and their current status",
            parameters={
                "type": "object",
                "properties": {},
            },
        )

    def _register_tool(self, name: str, description: str, parameters: dict) -> None:
        """Register a single tool."""
        self._tools[name] = {
            "name": name,
            "description": description,
            "parameters": parameters,
        }
        self._tool_definitions.append({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        })

    def get_tool_definitions(self) -> list[dict]:
        """Get OpenAI-compatible tool definitions."""
        return self._tool_definitions

    def list_tools(self) -> list[str]:
        """List all tool names."""
        return list(self._tools.keys())

    def get_tool_schema(self, name: str) -> dict | None:
        """Get the schema for a specific tool."""
        if name in self._tools:
            return self._tool_definitions[list(self._tools.keys()).index(name)]
        return None

    async def execute_tool(self, name: str, arguments: dict) -> str:
        """Execute a tool by name."""
        if name not in self._tools:
            return json.dumps({"error": f"Unknown tool: {name}"})

        try:
            if name == "get_sensor_reading":
                return await self._execute_get_sensor_reading(arguments)
            elif name == "get_all_readings":
                return await self._execute_get_all_readings(arguments)
            elif name == "get_sensor_history":
                return await self._execute_get_sensor_history(arguments)
            elif name == "get_sensor_statistics":
                return await self._execute_get_sensor_statistics(arguments)
            elif name == "list_sensors":
                return await self._execute_list_sensors(arguments)
            else:
                return json.dumps({"error": f"Tool not implemented: {name}"})
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def _execute_get_sensor_reading(self, arguments: dict) -> str:
        """Execute get_sensor_reading tool."""
        sensor_type = arguments.get("sensor_type")
        if not sensor_type:
            return json.dumps({"error": "sensor_type is required"})

        if not self.sensor_manager:
            return json.dumps({"error": "Sensor manager not available"})

        value = await self.sensor_manager.get_sensor_value(sensor_type)
        if value is None:
            return json.dumps({"error": f"No reading for {sensor_type}"})

        units = {
            "temperature": "C",
            "humidity": "%",
            "pressure": "Pa",
            "light": "lux",
            "motion": "boolean",
        }

        return json.dumps({
            "sensor_type": sensor_type,
            "value": value,
            "unit": units.get(sensor_type, ""),
            "timestamp": datetime.now().isoformat(),
        })

    async def _execute_get_all_readings(self, arguments: dict) -> str:
        """Execute get_all_readings tool."""
        if not self.sensor_manager:
            return json.dumps({"error": "Sensor manager not available"})

        data = await self.sensor_manager.read_sensors()
        result = data.to_dict()
        result["timestamp"] = datetime.now().isoformat()
        return json.dumps(result)

    async def _execute_get_sensor_history(self, arguments: dict) -> str:
        """Execute get_sensor_history tool."""
        sensor_type = arguments.get("sensor_type")
        hours = arguments.get("hours", 1)
        limit = arguments.get("limit", 10)

        if not self.timeseries_store:
            return json.dumps({"error": "Storage not available"})

        since = datetime.now() - timedelta(hours=hours)
        readings = await self.timeseries_store.get_readings(
            sensor_type=sensor_type,
            since=since,
            limit=limit,
        )

        return json.dumps({
            "sensor_type": sensor_type,
            "hours": hours,
            "readings": [
                {
                    "value": r.value,
                    "unit": r.unit,
                    "timestamp": r.timestamp.isoformat(),
                }
                for r in readings
            ],
        })

    async def _execute_get_sensor_statistics(self, arguments: dict) -> str:
        """Execute get_sensor_statistics tool."""
        sensor_type = arguments.get("sensor_type")
        hours = arguments.get("hours", 1)

        if not self.timeseries_store:
            return json.dumps({"error": "Storage not available"})

        stats = await self.timeseries_store.get_statistics(sensor_type, hours)
        if not stats:
            return json.dumps({
                "sensor_type": sensor_type,
                "error": "No data available",
            })

        units = {
            "temperature": "C",
            "humidity": "%",
            "pressure": "Pa",
            "light": "lux",
            "motion": "detections",
        }

        return json.dumps({
            "sensor_type": sensor_type,
            "hours": hours,
            "unit": units.get(sensor_type, ""),
            "min": round(stats["min"], 2),
            "max": round(stats["max"], 2),
            "average": round(stats["avg"], 2),
            "count": stats["count"],
        })

    async def _execute_list_sensors(self, arguments: dict) -> str:
        """Execute list_sensors tool."""
        if not self.sensor_manager:
            return json.dumps({"error": "Sensor manager not available"})

        sensors = await self.sensor_manager.list_sensors()
        return json.dumps({
            "sensors": sensors,
            "count": len(sensors),
        })


# ============================================================================
# Test: Each sensor tool schema is valid JSON
# ============================================================================


@pytest.mark.asyncio
async def test_tool_schemas_are_valid_json():
    """Test: All tool schemas are valid JSON structures."""
    registry = MockToolRegistryForTests()
    definitions = registry.get_tool_definitions()

    for tool_def in definitions:
        # Should have required structure
        assert "type" in tool_def
        assert tool_def["type"] == "function"
        assert "function" in tool_def

        function = tool_def["function"]
        assert "name" in function
        assert "description" in function
        assert "parameters" in function

        # Parameters should be valid JSON Schema
        params = function["parameters"]
        assert "type" in params
        assert params["type"] == "object"
        assert "properties" in params

        # Should be JSON serializable
        json_str = json.dumps(tool_def)
        parsed = json.loads(json_str)
        assert parsed == tool_def


@pytest.mark.asyncio
async def test_tool_schema_has_required_fields():
    """Test: Tool schemas have all required OpenAI fields."""
    registry = MockToolRegistryForTests()

    for tool_name in registry.list_tools():
        schema = registry.get_tool_schema(tool_name)

        assert schema is not None
        assert schema["type"] == "function"

        func = schema["function"]
        assert isinstance(func["name"], str)
        assert len(func["name"]) > 0
        assert isinstance(func["description"], str)
        assert len(func["description"]) > 0
        assert isinstance(func["parameters"], dict)


@pytest.mark.asyncio
async def test_tool_parameters_have_types():
    """Test: Tool parameters have type definitions."""
    registry = MockToolRegistryForTests()

    for tool_name in registry.list_tools():
        schema = registry.get_tool_schema(tool_name)
        params = schema["function"]["parameters"]

        for prop_name, prop_def in params.get("properties", {}).items():
            assert "type" in prop_def, f"Property {prop_name} in {tool_name} missing type"


# ============================================================================
# Test: Tool execution returns correct format
# ============================================================================


@pytest.mark.asyncio
async def test_get_sensor_reading_returns_json(
    mock_ble_client: MockBLEClient,
):
    """Test: get_sensor_reading returns valid JSON."""
    await mock_ble_client.connect()
    mock_ble_client.set_values(temperature=22.5)

    sensor_manager = MockSensorManager(mock_ble_client)
    await sensor_manager.connect()

    registry = MockToolRegistryForTests(sensor_manager=sensor_manager)

    result = await registry.execute_tool(
        "get_sensor_reading",
        {"sensor_type": "temperature"},
    )

    # Should be valid JSON
    data = json.loads(result)

    assert "sensor_type" in data
    assert data["sensor_type"] == "temperature"
    assert "value" in data
    assert data["value"] == 22.5
    assert "unit" in data
    assert data["unit"] == "C"
    assert "timestamp" in data


@pytest.mark.asyncio
async def test_get_all_readings_returns_json(
    mock_ble_client: MockBLEClient,
):
    """Test: get_all_readings returns valid JSON with all sensor values."""
    await mock_ble_client.connect()
    mock_ble_client.set_values(
        temperature=22.5,
        humidity=45.0,
        pressure=101325,
        light=500.0,
        motion=False,
    )

    sensor_manager = MockSensorManager(mock_ble_client)
    await sensor_manager.connect()

    registry = MockToolRegistryForTests(sensor_manager=sensor_manager)

    result = await registry.execute_tool("get_all_readings", {})

    data = json.loads(result)

    assert "temperature" in data
    assert "humidity" in data
    assert "pressure" in data
    assert "light" in data
    assert "timestamp" in data


@pytest.mark.asyncio
async def test_get_sensor_history_returns_json(
    in_memory_store: TimeSeriesStore,
):
    """Test: get_sensor_history returns valid JSON with readings list."""
    # Add some readings
    for i in range(5):
        await in_memory_store.add_reading(
            SensorReading(
                sensor_type="temperature",
                value=20.0 + i,
                unit="C",
            )
        )

    registry = MockToolRegistryForTests(timeseries_store=in_memory_store)

    result = await registry.execute_tool(
        "get_sensor_history",
        {"sensor_type": "temperature", "hours": 1},
    )

    data = json.loads(result)

    assert "sensor_type" in data
    assert data["sensor_type"] == "temperature"
    assert "readings" in data
    assert isinstance(data["readings"], list)
    assert len(data["readings"]) == 5

    for reading in data["readings"]:
        assert "value" in reading
        assert "timestamp" in reading


@pytest.mark.asyncio
async def test_get_sensor_statistics_returns_json(
    in_memory_store: TimeSeriesStore,
):
    """Test: get_sensor_statistics returns valid JSON with stats."""
    # Add readings
    for i in range(5):
        await in_memory_store.add_reading(
            SensorReading(
                sensor_type="temperature",
                value=20.0 + i,
                unit="C",
            )
        )

    registry = MockToolRegistryForTests(timeseries_store=in_memory_store)

    result = await registry.execute_tool(
        "get_sensor_statistics",
        {"sensor_type": "temperature"},
    )

    data = json.loads(result)

    assert "sensor_type" in data
    assert "min" in data
    assert "max" in data
    assert "average" in data
    assert "count" in data

    assert data["min"] == 20.0
    assert data["max"] == 24.0
    assert data["average"] == 22.0
    assert data["count"] == 5


@pytest.mark.asyncio
async def test_list_sensors_returns_json(
    mock_ble_client: MockBLEClient,
):
    """Test: list_sensors returns valid JSON with sensor list."""
    await mock_ble_client.connect()

    sensor_manager = MockSensorManager(mock_ble_client)
    await sensor_manager.connect()

    registry = MockToolRegistryForTests(sensor_manager=sensor_manager)

    result = await registry.execute_tool("list_sensors", {})

    data = json.loads(result)

    assert "sensors" in data
    assert "count" in data
    assert isinstance(data["sensors"], list)
    assert data["count"] == len(data["sensors"])


# ============================================================================
# Test: Unknown tool raises appropriate error
# ============================================================================


@pytest.mark.asyncio
async def test_unknown_tool_returns_error():
    """Test: Unknown tool returns an error in JSON format."""
    registry = MockToolRegistryForTests()

    result = await registry.execute_tool("nonexistent_tool", {})

    data = json.loads(result)
    assert "error" in data
    assert "Unknown tool" in data["error"]


@pytest.mark.asyncio
async def test_missing_required_argument_returns_error():
    """Test: Missing required argument returns an error."""
    registry = MockToolRegistryForTests()

    # get_sensor_reading requires sensor_type
    result = await registry.execute_tool("get_sensor_reading", {})

    data = json.loads(result)
    assert "error" in data


@pytest.mark.asyncio
async def test_tool_error_returns_json():
    """Test: Tool execution errors return JSON error format."""
    # Create registry without sensor manager
    registry = MockToolRegistryForTests(sensor_manager=None)

    result = await registry.execute_tool(
        "get_sensor_reading",
        {"sensor_type": "temperature"},
    )

    data = json.loads(result)
    assert "error" in data
    assert "not available" in data["error"].lower()


# ============================================================================
# Test: Tool results are JSON serializable
# ============================================================================


@pytest.mark.asyncio
async def test_all_tool_results_are_json_serializable(
    mock_ble_client: MockBLEClient,
    in_memory_store: TimeSeriesStore,
):
    """Test: All tool results can be serialized to JSON."""
    await mock_ble_client.connect()

    sensor_manager = MockSensorManager(mock_ble_client)
    await sensor_manager.connect()

    # Add some data for history/stats tools
    for i in range(5):
        await in_memory_store.add_reading(
            SensorReading(sensor_type="temperature", value=20.0 + i, unit="C")
        )

    registry = MockToolRegistryForTests(
        sensor_manager=sensor_manager,
        timeseries_store=in_memory_store,
    )

    # Test each tool
    test_cases = [
        ("get_sensor_reading", {"sensor_type": "temperature"}),
        ("get_all_readings", {}),
        ("get_sensor_history", {"sensor_type": "temperature", "hours": 1}),
        ("get_sensor_statistics", {"sensor_type": "temperature"}),
        ("list_sensors", {}),
    ]

    for tool_name, arguments in test_cases:
        result = await registry.execute_tool(tool_name, arguments)

        # Should be valid JSON
        parsed = json.loads(result)
        assert isinstance(parsed, dict), f"{tool_name} did not return a dict"

        # Should be re-serializable
        re_serialized = json.dumps(parsed)
        assert re_serialized == result or json.loads(re_serialized) == parsed


@pytest.mark.asyncio
async def test_datetime_values_are_iso_format():
    """Test: Datetime values in results are ISO format strings."""
    mock_client = MockBLEClient()
    await mock_client.connect()

    sensor_manager = MockSensorManager(mock_client)
    await sensor_manager.connect()

    registry = MockToolRegistryForTests(sensor_manager=sensor_manager)

    result = await registry.execute_tool(
        "get_sensor_reading",
        {"sensor_type": "temperature"},
    )

    data = json.loads(result)
    timestamp = data.get("timestamp", "")

    # Should be ISO format
    assert "T" in timestamp  # ISO format has T separator
    # Should be parseable
    datetime.fromisoformat(timestamp)


# ============================================================================
# Test: Tool parameter validation
# ============================================================================


@pytest.mark.asyncio
async def test_invalid_sensor_type_handled():
    """Test: Invalid sensor type is handled gracefully."""
    mock_client = MockBLEClient()
    await mock_client.connect()

    sensor_manager = MockSensorManager(mock_client)
    await sensor_manager.connect()

    registry = MockToolRegistryForTests(sensor_manager=sensor_manager)

    result = await registry.execute_tool(
        "get_sensor_reading",
        {"sensor_type": "invalid_sensor"},
    )

    data = json.loads(result)
    # Should either return error or None value
    assert "error" in data or data.get("value") is None


@pytest.mark.asyncio
async def test_negative_hours_handled():
    """Test: Negative hours parameter is handled."""
    registry = MockToolRegistryForTests(timeseries_store=TimeSeriesStore(in_memory_only=True))

    result = await registry.execute_tool(
        "get_sensor_history",
        {"sensor_type": "temperature", "hours": -1},
    )

    data = json.loads(result)
    # Should return empty list or error
    assert "readings" in data or "error" in data
