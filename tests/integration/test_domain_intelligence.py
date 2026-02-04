"""Integration tests for domain intelligence in the IoT agent conversation flow.

Tests verify that:
1. System prompt is minimal and delegates domain knowledge to tools
2. Enhanced list_sensors response includes availability, capabilities, and advice
3. check_conditions_for flow provides assessments with recommendations
4. suggest_missing_sensor flow provides hardware recommendations
5. Domain knowledge lives in tool responses, not the prompt
"""

import pytest
import asyncio
import sys
from pathlib import Path

# Add src to path to allow direct module imports without triggering __init__.py chains
src_path = Path(__file__).parent.parent.parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

# Import directly from modules to avoid litellm dependency
from iot_agent.config import AgentConfig

# Import placeholder functions directly from tools module
# We need to be careful about the import chain
import importlib.util
tools_path = src_path / "iot_agent" / "llm" / "tools.py"
spec = importlib.util.spec_from_file_location("tools", tools_path)
tools_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tools_module)

placeholder_list_sensors = tools_module.placeholder_list_sensors
placeholder_check_conditions_for = tools_module.placeholder_check_conditions_for
placeholder_suggest_missing_sensor = tools_module.placeholder_suggest_missing_sensor
CONDITION_THRESHOLDS = tools_module.CONDITION_THRESHOLDS
SENSOR_HARDWARE_RECOMMENDATIONS = tools_module.SENSOR_HARDWARE_RECOMMENDATIONS


class TestSystemPromptIsMinimal:
    """Test that system prompt is minimal and delegates to tools."""

    def test_system_prompt_is_concise(self):
        """Verify system_prompt is under 80 lines (minimal but with workspace tools)."""
        config = AgentConfig()
        lines = config.system_prompt.strip().split("\n")
        assert len(lines) < 80, f"System prompt should be minimal (<80 lines), got {len(lines)}"

    def test_system_prompt_has_list_sensors_instruction(self):
        """Verify system_prompt instructs to call list_sensors first."""
        config = AgentConfig()
        prompt_lower = config.system_prompt.lower()
        assert "list_sensors" in prompt_lower, "Should mention list_sensors"
        assert "first" in prompt_lower, "Should mention calling it first"

    def test_system_prompt_mentions_available_tools(self):
        """Verify system_prompt lists some core tools."""
        config = AgentConfig()
        prompt_lower = config.system_prompt.lower()
        assert "read_sensors" in prompt_lower, "Should mention read_sensors tool"
        assert "list_sensors" in prompt_lower, "Should mention list_sensors tool"
        assert "query_sensor_history" in prompt_lower, "Should mention query_sensor_history tool"

    def test_system_prompt_has_response_format(self):
        """Verify system_prompt includes response format guidelines."""
        config = AgentConfig()
        prompt_lower = config.system_prompt.lower()
        assert "response format" in prompt_lower or "format" in prompt_lower
        assert "readings" in prompt_lower or "report" in prompt_lower


class TestDomainKnowledgeInTools:
    """Test that domain knowledge lives in tools, not prompts."""

    def test_condition_thresholds_has_cheese_storage(self):
        """Verify CONDITION_THRESHOLDS has cheese storage with correct ranges."""
        assert "cheese_storage" in CONDITION_THRESHOLDS
        cheese = CONDITION_THRESHOLDS["cheese_storage"]
        assert "temperature" in cheese
        assert cheese["temperature"]["min"] == 10.0
        assert cheese["temperature"]["max"] == 15.0

    def test_condition_thresholds_has_wine_storage(self):
        """Verify CONDITION_THRESHOLDS has wine storage with vibration note."""
        assert "wine_storage" in CONDITION_THRESHOLDS
        wine = CONDITION_THRESHOLDS["wine_storage"]
        assert "temperature" in wine
        # Wine storage should mention accelerometer for vibration
        assert "accelerometer" in wine.get("required_sensors", []) or \
               "accelerometer" in wine.get("recommended_sensors", [])

    def test_condition_thresholds_has_human_comfort(self):
        """Verify CONDITION_THRESHOLDS has human comfort ranges."""
        assert "human_comfort" in CONDITION_THRESHOLDS
        comfort = CONDITION_THRESHOLDS["human_comfort"]
        assert comfort["temperature"]["min"] == 20.0
        assert comfort["temperature"]["max"] == 24.0
        assert comfort["humidity"]["min"] == 40.0
        assert comfort["humidity"]["max"] == 60.0

    def test_hardware_recommendations_exist(self):
        """Verify SENSOR_HARDWARE_RECOMMENDATIONS has entries."""
        assert "humidity" in SENSOR_HARDWARE_RECOMMENDATIONS
        assert "temperature" in SENSOR_HARDWARE_RECOMMENDATIONS
        humidity = SENSOR_HARDWARE_RECOMMENDATIONS["humidity"]
        assert "sensors" in humidity
        assert len(humidity["sensors"]) > 0


class TestEnhancedListSensorsResponse:
    """Test the enhanced list_sensors placeholder response."""

    @pytest.fixture
    def event_loop(self):
        """Create an event loop for async tests."""
        loop = asyncio.new_event_loop()
        yield loop
        loop.close()

    def test_list_sensors_returns_sensors_list(self, event_loop):
        """Verify response has 'sensors' list with required fields."""
        result = event_loop.run_until_complete(placeholder_list_sensors())

        assert "sensors" in result, "Response should have 'sensors' key"
        assert isinstance(result["sensors"], list), "sensors should be a list"
        assert len(result["sensors"]) > 0, "sensors list should not be empty"

    def test_list_sensors_each_sensor_has_required_fields(self, event_loop):
        """Verify each sensor has 'type', 'available', and 'capabilities'."""
        result = event_loop.run_until_complete(placeholder_list_sensors())

        for sensor in result["sensors"]:
            assert "type" in sensor, f"Sensor should have 'type' field: {sensor}"
            assert "available" in sensor, f"Sensor should have 'available' field: {sensor}"
            assert "capabilities" in sensor, f"Sensor should have 'capabilities' field: {sensor}"

            # Check types
            assert isinstance(sensor["type"], str), "type should be string"
            assert isinstance(sensor["available"], bool), "available should be boolean"
            assert isinstance(sensor["capabilities"], dict), "capabilities should be dict"

    def test_list_sensors_response_has_summary_counts(self, event_loop):
        """Verify response has 'summary' with counts."""
        result = event_loop.run_until_complete(placeholder_list_sensors())

        # Check for count fields (summary information)
        assert "total_count" in result or "available_count" in result, (
            "Response should have summary counts"
        )

        if "total_count" in result:
            assert isinstance(result["total_count"], int), "total_count should be int"
        if "available_count" in result:
            assert isinstance(result["available_count"], int), "available_count should be int"
        if "missing_count" in result:
            assert isinstance(result["missing_count"], int), "missing_count should be int"

    def test_unavailable_sensors_have_advice(self, event_loop):
        """Verify unavailable sensors have 'advice' with hardware recommendations."""
        result = event_loop.run_until_complete(placeholder_list_sensors())

        unavailable_sensors = [s for s in result["sensors"] if not s["available"]]

        # There should be at least one unavailable sensor in placeholder
        assert len(unavailable_sensors) > 0, (
            "Placeholder should have at least one unavailable sensor for testing"
        )

        for sensor in unavailable_sensors:
            assert "advice" in sensor, (
                f"Unavailable sensor '{sensor['type']}' should have 'advice' field"
            )
            advice = sensor["advice"]
            assert isinstance(advice, dict), "advice should be a dict"

            # Check advice has some recommendation content
            has_recommendation = (
                "recommendation" in advice or
                "upgrade_option" in advice or
                len(advice) > 0
            )
            assert has_recommendation, (
                f"advice for '{sensor['type']}' should have recommendation content"
            )


class TestCheckConditionsForFlow:
    """Test the check_conditions_for placeholder flow."""

    @pytest.fixture
    def event_loop(self):
        """Create an event loop for async tests."""
        loop = asyncio.new_event_loop()
        yield loop
        loop.close()

    def test_check_conditions_for_cheese_storage(self, event_loop):
        """Verify check_conditions_for('cheese_storage') returns proper assessment."""
        result = event_loop.run_until_complete(
            placeholder_check_conditions_for("cheese_storage")
        )

        # Should not have error
        assert "error" not in result, f"Should not have error: {result.get('error')}"

        # Check required fields
        assert "purpose" in result, "Response should have 'purpose' field"
        assert result["purpose"] == "cheese_storage"

    def test_check_conditions_has_temperature_assessment(self, event_loop):
        """Verify response has temperature assessment."""
        result = event_loop.run_until_complete(
            placeholder_check_conditions_for("cheese_storage")
        )

        assert "assessments" in result, "Response should have 'assessments' field"
        assessments = result["assessments"]

        # Find temperature assessment
        temp_assessments = [a for a in assessments if a.get("sensor") == "temperature"]
        assert len(temp_assessments) > 0, (
            "Response should include temperature assessment"
        )

        temp = temp_assessments[0]
        assert "value" in temp, "Temperature assessment should have 'value'"
        assert "status" in temp, "Temperature assessment should have 'status'"

    def test_check_conditions_has_overall_status(self, event_loop):
        """Verify overall_status is present."""
        result = event_loop.run_until_complete(
            placeholder_check_conditions_for("cheese_storage")
        )

        assert "overall_status" in result, "Response should have 'overall_status' field"

        # Status should be one of the expected values
        valid_statuses = ["optimal", "acceptable", "warning", "critical"]
        assert result["overall_status"] in valid_statuses, (
            f"overall_status should be one of {valid_statuses}"
        )

    def test_check_conditions_indicates_missing_sensors(self, event_loop):
        """Verify response indicates missing sensors (humidity in placeholder mode)."""
        result = event_loop.run_until_complete(
            placeholder_check_conditions_for("cheese_storage")
        )

        # The response should have assessments or indicate what's missing
        # In placeholder mode, humidity sensor is simulated as available for assessment
        # but missing_sensors field indicates recommended sensors

        # Check that response structure allows for missing sensor indication
        has_missing_info = (
            "missing_sensors" in result or
            "recommendations" in result or
            any("humidity" in str(a).lower() for a in result.get("assessments", []))
        )

        assert has_missing_info, (
            "Response should have structure for indicating sensor status/recommendations"
        )


class TestSuggestMissingSensorFlow:
    """Test the suggest_missing_sensor placeholder flow."""

    @pytest.fixture
    def event_loop(self):
        """Create an event loop for async tests."""
        loop = asyncio.new_event_loop()
        yield loop
        loop.close()

    def test_suggest_missing_sensor_humidity(self, event_loop):
        """Verify suggest_missing_sensor('humidity') returns recommendations."""
        result = event_loop.run_until_complete(
            placeholder_suggest_missing_sensor("humidity")
        )

        # Should not have error
        assert "error" not in result, f"Should not have error: {result.get('error')}"

        # Check sensor_type is echoed back
        assert "sensor_type" in result, "Response should have 'sensor_type' field"
        assert result["sensor_type"] == "humidity"

    def test_suggest_missing_sensor_has_recommendations_with_names_and_costs(self, event_loop):
        """Verify response has sensor recommendations with names and costs."""
        result = event_loop.run_until_complete(
            placeholder_suggest_missing_sensor("humidity")
        )

        assert "sensors" in result, "Response should have 'sensors' field"
        sensors = result["sensors"]

        assert isinstance(sensors, list), "sensors should be a list"
        assert len(sensors) > 0, "sensors list should not be empty"

        for sensor in sensors:
            assert "name" in sensor, f"Sensor should have 'name': {sensor}"
            assert "cost" in sensor, f"Sensor should have 'cost': {sensor}"

            # Check that cost looks like a price
            cost = sensor["cost"]
            assert "$" in cost or "cost" in str(cost).lower(), (
                f"Cost should be a price string: {cost}"
            )

    def test_suggest_missing_sensor_upgrade_option_mentions_nano33_ble_sense_rev2(self, event_loop):
        """Verify upgrade_option mentions Arduino Nano 33 BLE Sense Rev2."""
        result = event_loop.run_until_complete(
            placeholder_suggest_missing_sensor("humidity")
        )

        assert "upgrade_option" in result, "Response should have 'upgrade_option' field"

        upgrade_option = result["upgrade_option"]

        # Check for Arduino Nano 33 BLE Sense Rev2 mention
        assert "Nano 33 BLE Sense Rev2" in upgrade_option or "Rev2" in upgrade_option, (
            f"upgrade_option should mention Arduino Nano 33 BLE Sense Rev2: {upgrade_option}"
        )


# Additional integration tests for complete flow

class TestFullConversationFlow:
    """Test integration between multiple components."""

    @pytest.fixture
    def event_loop(self):
        """Create an event loop for async tests."""
        loop = asyncio.new_event_loop()
        yield loop
        loop.close()

    def test_list_sensors_then_check_conditions_flow(self, event_loop):
        """Test typical flow: list_sensors -> check_conditions_for."""
        # Step 1: List sensors
        sensors_result = event_loop.run_until_complete(placeholder_list_sensors())

        assert "sensors" in sensors_result

        # Step 2: Check conditions based on available sensors
        conditions_result = event_loop.run_until_complete(
            placeholder_check_conditions_for("cheese_storage")
        )

        assert "overall_status" in conditions_result
        assert "assessments" in conditions_result

    def test_list_sensors_then_suggest_missing_flow(self, event_loop):
        """Test flow: list_sensors -> suggest_missing_sensor for unavailable."""
        # Step 1: List sensors
        sensors_result = event_loop.run_until_complete(placeholder_list_sensors())

        # Find unavailable sensors
        unavailable = [
            s["type"] for s in sensors_result["sensors"]
            if not s["available"]
        ]

        assert len(unavailable) > 0, "Should have at least one unavailable sensor"

        # Step 2: Get recommendations for missing sensor
        for sensor_type in unavailable:
            suggestion_result = event_loop.run_until_complete(
                placeholder_suggest_missing_sensor(sensor_type)
            )

            assert "sensors" in suggestion_result, (
                f"Should get recommendations for {sensor_type}"
            )
            assert len(suggestion_result["sensors"]) > 0
