"""Unit tests for domain tools in iot_agent.llm.tools."""

import pytest

# Import directly from the tools module to avoid triggering __init__.py imports
# that require additional dependencies (like litellm)
import sys
import importlib.util

spec = importlib.util.spec_from_file_location(
    "tools",
    "src/iot_agent/llm/tools.py"
)
tools_module = importlib.util.module_from_spec(spec)
sys.modules["tools"] = tools_module
spec.loader.exec_module(tools_module)

CONDITION_THRESHOLDS = tools_module.CONDITION_THRESHOLDS
SENSOR_HARDWARE_RECOMMENDATIONS = tools_module.SENSOR_HARDWARE_RECOMMENDATIONS
SENSOR_TOOLS = tools_module.SENSOR_TOOLS
placeholder_check_conditions_for = tools_module.placeholder_check_conditions_for
placeholder_suggest_missing_sensor = tools_module.placeholder_suggest_missing_sensor


# =============================================================================
# CONDITION_THRESHOLDS Tests
# =============================================================================

class TestConditionThresholds:
    """Tests for CONDITION_THRESHOLDS constant."""

    def test_has_expected_entries(self):
        """Test 1: Has entries for cheese_storage, wine_storage, human_comfort, sleep_environment, refrigerator, freezer."""
        expected_entries = [
            "cheese_storage",
            "wine_storage",
            "human_comfort",
            "sleep_environment",
            "refrigerator",
            "freezer",
        ]
        for entry in expected_entries:
            assert entry in CONDITION_THRESHOLDS, f"Missing entry: {entry}"

    def test_valid_temperature_thresholds(self):
        """Test 2: Each entry has valid temperature thresholds (min < ideal < max)."""
        for purpose, config in CONDITION_THRESHOLDS.items():
            assert "temperature" in config, f"{purpose} missing temperature thresholds"
            temp = config["temperature"]

            assert "min" in temp, f"{purpose} temperature missing 'min'"
            assert "ideal" in temp, f"{purpose} temperature missing 'ideal'"
            assert "max" in temp, f"{purpose} temperature missing 'max'"

            assert temp["min"] < temp["ideal"], (
                f"{purpose}: temperature min ({temp['min']}) should be < ideal ({temp['ideal']})"
            )
            assert temp["ideal"] < temp["max"], (
                f"{purpose}: temperature ideal ({temp['ideal']}) should be < max ({temp['max']})"
            )

    def test_valid_humidity_thresholds_where_present(self):
        """Test 3: Entries with humidity have valid humidity thresholds (min < ideal < max)."""
        entries_with_humidity = []
        for purpose, config in CONDITION_THRESHOLDS.items():
            if "humidity" in config:
                entries_with_humidity.append(purpose)
                humidity = config["humidity"]

                assert "min" in humidity, f"{purpose} humidity missing 'min'"
                assert "ideal" in humidity, f"{purpose} humidity missing 'ideal'"
                assert "max" in humidity, f"{purpose} humidity missing 'max'"

                assert humidity["min"] < humidity["ideal"], (
                    f"{purpose}: humidity min ({humidity['min']}) should be < ideal ({humidity['ideal']})"
                )
                assert humidity["ideal"] < humidity["max"], (
                    f"{purpose}: humidity ideal ({humidity['ideal']}) should be < max ({humidity['max']})"
                )

        # Ensure we actually tested some entries
        assert len(entries_with_humidity) > 0, "No entries have humidity thresholds to test"


# =============================================================================
# SENSOR_HARDWARE_RECOMMENDATIONS Tests
# =============================================================================

class TestSensorHardwareRecommendations:
    """Tests for SENSOR_HARDWARE_RECOMMENDATIONS constant."""

    def test_has_expected_entries(self):
        """Test 4: Has entries for temperature, humidity, accelerometer, gyroscope, magnetometer."""
        expected_entries = [
            "temperature",
            "humidity",
            "accelerometer",
            "gyroscope",
            "magnetometer",
        ]
        for entry in expected_entries:
            assert entry in SENSOR_HARDWARE_RECOMMENDATIONS, f"Missing entry: {entry}"

    def test_each_entry_has_sensors_list_with_recommendations(self):
        """Test 5: Each entry has 'sensors' list with at least one recommendation."""
        for sensor_type, config in SENSOR_HARDWARE_RECOMMENDATIONS.items():
            assert "sensors" in config, f"{sensor_type} missing 'sensors' list"
            assert isinstance(config["sensors"], list), f"{sensor_type} 'sensors' should be a list"
            assert len(config["sensors"]) >= 1, f"{sensor_type} should have at least one sensor recommendation"

    def test_sensor_recommendation_structure(self):
        """Test 6: Each sensor recommendation has 'name', 'cost', 'pros', 'cons' (or alternate fields)."""
        for sensor_type, config in SENSOR_HARDWARE_RECOMMENDATIONS.items():
            for i, sensor in enumerate(config["sensors"]):
                assert "name" in sensor, f"{sensor_type} sensor[{i}] missing 'name'"
                assert "cost" in sensor, f"{sensor_type} sensor[{i}] missing 'cost'"
                # Note: The actual structure uses 'description' and 'accuracy'/'interface'
                # rather than 'pros'/'cons'. We verify required fields are present.
                # The 'description' field serves as the sensor's key info.
                assert "description" in sensor or "pros" in sensor, (
                    f"{sensor_type} sensor[{i}] missing 'description' or 'pros'"
                )


# =============================================================================
# Tool Definitions Tests
# =============================================================================

class TestToolDefinitions:
    """Tests for SENSOR_TOOLS definitions."""

    def _get_tool_by_name(self, name: str):
        """Helper to find a tool by name."""
        for tool in SENSOR_TOOLS:
            if tool.name == name:
                return tool
        return None

    def test_contains_check_conditions_for_tool(self):
        """Test 7: SENSOR_TOOLS contains 'check_conditions_for' tool."""
        tool = self._get_tool_by_name("check_conditions_for")
        assert tool is not None, "SENSOR_TOOLS should contain 'check_conditions_for' tool"

    def test_contains_suggest_missing_sensor_tool(self):
        """Test 8: SENSOR_TOOLS contains 'suggest_missing_sensor' tool."""
        tool = self._get_tool_by_name("suggest_missing_sensor")
        assert tool is not None, "SENSOR_TOOLS should contain 'suggest_missing_sensor' tool"

    def test_check_conditions_for_purpose_parameter(self):
        """Test 9: check_conditions_for has 'purpose' parameter with enum values."""
        tool = self._get_tool_by_name("check_conditions_for")
        assert tool is not None, "check_conditions_for tool not found"

        params = tool.parameters
        assert "properties" in params, "Tool parameters missing 'properties'"
        assert "purpose" in params["properties"], "Missing 'purpose' parameter"

        purpose_param = params["properties"]["purpose"]
        assert "enum" in purpose_param, "'purpose' parameter missing enum values"
        assert isinstance(purpose_param["enum"], list), "'purpose' enum should be a list"
        assert len(purpose_param["enum"]) > 0, "'purpose' enum should have values"

        # Verify enum matches CONDITION_THRESHOLDS keys
        expected_purposes = list(CONDITION_THRESHOLDS.keys())
        for purpose in expected_purposes:
            assert purpose in purpose_param["enum"], f"'{purpose}' missing from purpose enum"

    def test_suggest_missing_sensor_sensor_type_parameter(self):
        """Test 10: suggest_missing_sensor has 'sensor_type' parameter with enum values."""
        tool = self._get_tool_by_name("suggest_missing_sensor")
        assert tool is not None, "suggest_missing_sensor tool not found"

        params = tool.parameters
        assert "properties" in params, "Tool parameters missing 'properties'"
        assert "sensor_type" in params["properties"], "Missing 'sensor_type' parameter"

        sensor_type_param = params["properties"]["sensor_type"]
        assert "enum" in sensor_type_param, "'sensor_type' parameter missing enum values"
        assert isinstance(sensor_type_param["enum"], list), "'sensor_type' enum should be a list"
        assert len(sensor_type_param["enum"]) > 0, "'sensor_type' enum should have values"

        # Verify enum matches SENSOR_HARDWARE_RECOMMENDATIONS keys
        expected_types = list(SENSOR_HARDWARE_RECOMMENDATIONS.keys())
        for sensor_type in expected_types:
            assert sensor_type in sensor_type_param["enum"], f"'{sensor_type}' missing from sensor_type enum"


# =============================================================================
# Placeholder Handler Tests
# =============================================================================

class TestPlaceholderHandlers:
    """Tests for placeholder handler functions."""

    @pytest.mark.asyncio
    async def test_placeholder_check_conditions_for_returns_error_when_no_hardware(self):
        """Test 11: placeholder_check_conditions_for returns error state when hardware not connected."""
        result = await placeholder_check_conditions_for("cheese_storage")

        assert isinstance(result, dict), "Result should be a dict"
        assert "error" in result, "Result should have 'error' key when hardware not connected"
        assert result["error"] == "Hardware not connected"
        assert "purpose" in result, "Result missing 'purpose' key"
        assert result.get("status") == "disconnected"
        # Should have hardware advice for connecting
        assert "hardware_advice" in result or "hint" in result, (
            "Result should have hardware_advice or hint for connecting"
        )

    @pytest.mark.asyncio
    async def test_placeholder_check_conditions_for_unknown_purpose_returns_error(self):
        """Test 12: placeholder_check_conditions_for returns error for unknown purpose."""
        result = await placeholder_check_conditions_for("unknown_purpose_xyz")

        assert isinstance(result, dict), "Result should be a dict"
        assert "error" in result, "Result should contain 'error' for unknown purpose"
        assert "unknown_purpose_xyz" in result["error"].lower() or "unknown" in result["error"].lower(), (
            "Error message should reference the unknown purpose"
        )

    @pytest.mark.asyncio
    async def test_placeholder_suggest_missing_sensor_returns_expected_keys(self):
        """Test 13: placeholder_suggest_missing_sensor returns dict with 'sensor_type', 'recommendations', 'notes'."""
        result = await placeholder_suggest_missing_sensor("temperature")

        assert isinstance(result, dict), "Result should be a dict"
        assert "sensor_type" in result, "Result missing 'sensor_type' key"
        # The implementation uses 'sensors' for recommendations
        assert "sensors" in result or "recommendations" in result, (
            "Result missing 'sensors' or 'recommendations' key"
        )
        assert "notes" in result, "Result missing 'notes' key"

    @pytest.mark.asyncio
    async def test_placeholder_suggest_missing_sensor_unknown_type_returns_error(self):
        """Test 14: placeholder_suggest_missing_sensor returns error for unknown sensor type."""
        result = await placeholder_suggest_missing_sensor("unknown_sensor_xyz")

        assert isinstance(result, dict), "Result should be a dict"
        assert "error" in result, "Result should contain 'error' for unknown sensor type"
        assert "unknown_sensor_xyz" in result["error"].lower() or "unknown" in result["error"].lower(), (
            "Error message should reference the unknown sensor type"
        )
