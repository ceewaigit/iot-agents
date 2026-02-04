"""Unit tests for SensorError class and SensorErrorCode enum."""

import json
import pytest

from iot_agent.hardware.sensors import SensorError, SensorErrorCode


class TestSensorErrorCode:
    """Tests for SensorErrorCode enum."""

    def test_enum_has_all_expected_values(self):
        """SensorErrorCode enum should have all expected error codes."""
        expected_codes = [
            "NOT_CONNECTED",
            "NOT_AVAILABLE",
            "READ_ERROR",
            "OUT_OF_RANGE",
            "TIMEOUT",
        ]

        actual_codes = [code.name for code in SensorErrorCode]

        assert set(actual_codes) == set(expected_codes)
        assert len(actual_codes) == len(expected_codes)

    def test_enum_values_are_strings(self):
        """SensorErrorCode values should be lowercase string identifiers."""
        expected_values = {
            "NOT_CONNECTED": "not_connected",
            "NOT_AVAILABLE": "not_available",
            "READ_ERROR": "read_error",
            "OUT_OF_RANGE": "out_of_range",
            "TIMEOUT": "timeout",
        }

        for name, expected_value in expected_values.items():
            code = SensorErrorCode[name]
            assert code.value == expected_value


class TestSensorErrorMessages:
    """Tests for SensorError message generation."""

    def test_not_connected_generates_proper_message(self):
        """NOT_CONNECTED error should generate appropriate message."""
        error = SensorError(SensorErrorCode.NOT_CONNECTED)
        assert "not connected" in str(error).lower()

    def test_not_available_includes_sensor_type(self):
        """NOT_AVAILABLE error should include sensor type in message."""
        error = SensorError(SensorErrorCode.NOT_AVAILABLE, sensor_type="temperature")
        message = str(error)
        assert "temperature" in message.lower()
        assert "not available" in message.lower()

    def test_read_error_includes_sensor_type(self):
        """READ_ERROR should include sensor type in message."""
        error = SensorError(SensorErrorCode.READ_ERROR, sensor_type="humidity")
        message = str(error)
        assert "humidity" in message.lower()

    def test_out_of_range_includes_sensor_type(self):
        """OUT_OF_RANGE error should include sensor type in message."""
        error = SensorError(SensorErrorCode.OUT_OF_RANGE, sensor_type="accelerometer")
        message = str(error)
        assert "accelerometer" in message.lower()
        assert "out of range" in message.lower()

    def test_timeout_includes_sensor_type(self):
        """TIMEOUT error should include sensor type in message."""
        error = SensorError(SensorErrorCode.TIMEOUT, sensor_type="gyroscope")
        message = str(error)
        assert "gyroscope" in message.lower()
        assert "timeout" in message.lower()

    def test_each_error_code_generates_message(self):
        """Each error code should generate a non-empty message."""
        for code in SensorErrorCode:
            error = SensorError(code, sensor_type="test_sensor")
            message = str(error)
            assert message, f"Error code {code} generated empty message"
            assert len(message) > 0


class TestSensorErrorTroubleshooting:
    """Tests for SensorError.get_troubleshooting_steps()."""

    def test_troubleshooting_returns_list(self):
        """get_troubleshooting_steps should return a list."""
        for code in SensorErrorCode:
            error = SensorError(code)
            steps = error.get_troubleshooting_steps()
            assert isinstance(steps, list)

    def test_troubleshooting_non_empty_for_all_codes(self):
        """Each error code should have at least one troubleshooting step."""
        for code in SensorErrorCode:
            error = SensorError(code)
            steps = error.get_troubleshooting_steps()
            assert len(steps) > 0, f"Error code {code} has no troubleshooting steps"

    def test_troubleshooting_steps_are_strings(self):
        """All troubleshooting steps should be strings."""
        for code in SensorErrorCode:
            error = SensorError(code)
            steps = error.get_troubleshooting_steps()
            for step in steps:
                assert isinstance(step, str)
                assert len(step) > 0


class TestSensorErrorToDict:
    """Tests for SensorError.to_dict()."""

    def test_to_dict_returns_dict(self):
        """to_dict should return a dictionary."""
        error = SensorError(SensorErrorCode.NOT_CONNECTED)
        result = error.to_dict()
        assert isinstance(result, dict)

    def test_to_dict_has_all_expected_keys(self):
        """to_dict should contain all expected keys."""
        error = SensorError(SensorErrorCode.NOT_CONNECTED, sensor_type="temperature")
        result = error.to_dict()

        expected_keys = {"error", "sensor_type", "message", "troubleshooting"}
        assert set(result.keys()) == expected_keys

    def test_to_dict_error_is_code_value(self):
        """to_dict 'error' key should be the error code value."""
        for code in SensorErrorCode:
            error = SensorError(code)
            result = error.to_dict()
            assert result["error"] == code.value

    def test_to_dict_sensor_type_matches(self):
        """to_dict 'sensor_type' should match the provided sensor type."""
        error = SensorError(SensorErrorCode.NOT_AVAILABLE, sensor_type="magnetometer")
        result = error.to_dict()
        assert result["sensor_type"] == "magnetometer"

    def test_to_dict_message_matches_str(self):
        """to_dict 'message' should match str(error)."""
        error = SensorError(SensorErrorCode.READ_ERROR, sensor_type="humidity")
        result = error.to_dict()
        assert result["message"] == str(error)

    def test_to_dict_troubleshooting_matches(self):
        """to_dict 'troubleshooting' should match get_troubleshooting_steps()."""
        error = SensorError(SensorErrorCode.TIMEOUT)
        result = error.to_dict()
        assert result["troubleshooting"] == error.get_troubleshooting_steps()

    def test_to_dict_is_json_serializable(self):
        """to_dict result should be JSON serializable."""
        for code in SensorErrorCode:
            error = SensorError(code, sensor_type="test_sensor")
            result = error.to_dict()

            # This should not raise an exception
            json_str = json.dumps(result)
            assert json_str is not None

            # Verify round-trip
            parsed = json.loads(json_str)
            assert parsed == result


class TestSensorErrorCustomMessage:
    """Tests for custom message override."""

    def test_custom_message_overrides_auto_generated(self):
        """Custom message should override the auto-generated one."""
        custom_msg = "This is my custom error message"
        error = SensorError(SensorErrorCode.NOT_CONNECTED, message=custom_msg)
        assert str(error) == custom_msg

    def test_custom_message_appears_in_to_dict(self):
        """Custom message should appear in to_dict output."""
        custom_msg = "Custom timeout message for testing"
        error = SensorError(SensorErrorCode.TIMEOUT, message=custom_msg)
        result = error.to_dict()
        assert result["message"] == custom_msg

    def test_custom_message_with_sensor_type(self):
        """Custom message should work alongside sensor_type."""
        custom_msg = "Specific error for temperature sensor"
        error = SensorError(
            SensorErrorCode.READ_ERROR,
            sensor_type="temperature",
            message=custom_msg
        )
        assert str(error) == custom_msg
        assert error.sensor_type == "temperature"


class TestSensorErrorContext:
    """Tests for context kwargs storage."""

    def test_context_stores_kwargs(self):
        """Context should store additional keyword arguments."""
        error = SensorError(
            SensorErrorCode.NOT_CONNECTED,
            port="/dev/ttyUSB0",
            attempt=3,
            last_seen="2024-01-15T10:30:00"
        )
        assert error.context["port"] == "/dev/ttyUSB0"
        assert error.context["attempt"] == 3
        assert error.context["last_seen"] == "2024-01-15T10:30:00"

    def test_context_is_empty_dict_when_no_kwargs(self):
        """Context should be empty dict when no extra kwargs provided."""
        error = SensorError(SensorErrorCode.NOT_AVAILABLE, sensor_type="humidity")
        assert error.context == {}

    def test_context_with_various_types(self):
        """Context should handle various value types."""
        error = SensorError(
            SensorErrorCode.OUT_OF_RANGE,
            value=150.5,
            expected_range=(0, 100),
            is_recoverable=False,
            extra_data={"detail": "value exceeded maximum"}
        )
        assert error.context["value"] == 150.5
        assert error.context["expected_range"] == (0, 100)
        assert error.context["is_recoverable"] is False
        assert error.context["extra_data"] == {"detail": "value exceeded maximum"}

    def test_context_does_not_affect_message(self):
        """Context kwargs should not affect the error message."""
        error1 = SensorError(SensorErrorCode.READ_ERROR, sensor_type="temp")
        error2 = SensorError(
            SensorErrorCode.READ_ERROR,
            sensor_type="temp",
            extra_info="some data",
            count=5
        )
        assert str(error1) == str(error2)


class TestSensorErrorIsException:
    """Tests that SensorError behaves as a proper Exception."""

    def test_is_exception_subclass(self):
        """SensorError should be a subclass of Exception."""
        assert issubclass(SensorError, Exception)

    def test_can_be_raised_and_caught(self):
        """SensorError should be raisable and catchable."""
        with pytest.raises(SensorError) as exc_info:
            raise SensorError(SensorErrorCode.TIMEOUT, sensor_type="accelerometer")

        assert exc_info.value.code == SensorErrorCode.TIMEOUT
        assert exc_info.value.sensor_type == "accelerometer"

    def test_can_be_caught_as_exception(self):
        """SensorError should be catchable as generic Exception."""
        with pytest.raises(Exception):
            raise SensorError(SensorErrorCode.NOT_AVAILABLE)
