"""Unit tests for sensor probing functionality in SensorManager."""

import asyncio
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest

from iot_agent.hardware.sensors import SensorManager, SensorType


class MockHardwareClient:
    """Mock hardware client for testing sensor probing."""

    def __init__(
        self,
        temperature_available: bool = True,
        humidity_available: bool = True,
        accelerometer_available: bool = True,
        gyroscope_available: bool = True,
        magnetometer_available: bool = True,
        audio_level_available: bool = True,
    ):
        self._is_connected = False
        self._temperature_available = temperature_available
        self._humidity_available = humidity_available
        self._accelerometer_available = accelerometer_available
        self._gyroscope_available = gyroscope_available
        self._magnetometer_available = magnetometer_available
        self._audio_level_available = audio_level_available

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    async def connect(self) -> bool:
        self._is_connected = True
        return True

    async def disconnect(self) -> None:
        self._is_connected = False

    async def read_temperature(self) -> float:
        if not self._temperature_available:
            raise RuntimeError("Sensor not available")
        return 25.0

    async def read_humidity(self) -> float:
        if not self._humidity_available:
            raise RuntimeError("Sensor not available")
        return 50.0

    async def read_accelerometer(self) -> dict[str, float]:
        if not self._accelerometer_available:
            raise RuntimeError("Sensor not available")
        return {"x": 0.0, "y": 0.0, "z": 1.0}

    async def read_gyroscope(self) -> dict[str, float]:
        if not self._gyroscope_available:
            raise RuntimeError("Sensor not available")
        return {"x": 0.0, "y": 0.0, "z": 0.0}

    async def read_magnetometer(self) -> dict[str, float]:
        if not self._magnetometer_available:
            raise RuntimeError("Sensor not available")
        return {"x": 25.0, "y": 25.0, "z": 25.0}

    async def read_audio_level(self) -> float:
        if not self._audio_level_available:
            raise RuntimeError("Sensor not available")
        return 45.0

    async def subscribe_notifications(self, callback) -> None:
        pass


@pytest.fixture
def mock_client():
    """Create a mock hardware client with all sensors available."""
    return MockHardwareClient()


@pytest.fixture
def mock_client_partial():
    """Create a mock hardware client with some sensors unavailable."""
    return MockHardwareClient(
        temperature_available=True,
        humidity_available=True,
        accelerometer_available=False,
        gyroscope_available=False,
        magnetometer_available=False,
        audio_level_available=False,
    )


@pytest.fixture
def sensor_manager(mock_client):
    """Create a SensorManager with mock client."""
    return SensorManager(client=mock_client)


@pytest.fixture
def sensor_manager_partial(mock_client_partial):
    """Create a SensorManager with partial sensor availability."""
    return SensorManager(client=mock_client_partial)


class TestSensorCapabilities:
    """Tests for SENSOR_CAPABILITIES class attribute."""

    def test_sensor_capabilities_has_temperature(self):
        """Test SENSOR_CAPABILITIES has temperature entry."""
        assert SensorType.TEMPERATURE in SensorManager.SENSOR_CAPABILITIES

    def test_sensor_capabilities_has_humidity(self):
        """Test SENSOR_CAPABILITIES has humidity entry."""
        assert SensorType.HUMIDITY in SensorManager.SENSOR_CAPABILITIES

    def test_sensor_capabilities_has_accelerometer(self):
        """Test SENSOR_CAPABILITIES has accelerometer entry."""
        assert SensorType.ACCELEROMETER in SensorManager.SENSOR_CAPABILITIES

    def test_sensor_capabilities_has_gyroscope(self):
        """Test SENSOR_CAPABILITIES has gyroscope entry."""
        assert SensorType.GYROSCOPE in SensorManager.SENSOR_CAPABILITIES

    def test_sensor_capabilities_has_magnetometer(self):
        """Test SENSOR_CAPABILITIES has magnetometer entry."""
        assert SensorType.MAGNETOMETER in SensorManager.SENSOR_CAPABILITIES

    def test_sensor_capabilities_entries_have_description(self):
        """Test all SENSOR_CAPABILITIES entries have description field."""
        for sensor_type, capabilities in SensorManager.SENSOR_CAPABILITIES.items():
            assert "description" in capabilities, f"{sensor_type} missing description"

    def test_sensor_capabilities_entries_have_range(self):
        """Test all SENSOR_CAPABILITIES entries have range field."""
        for sensor_type, capabilities in SensorManager.SENSOR_CAPABILITIES.items():
            assert "range" in capabilities, f"{sensor_type} missing range"

    def test_sensor_capabilities_entries_have_unit(self):
        """Test all SENSOR_CAPABILITIES entries have unit field."""
        for sensor_type, capabilities in SensorManager.SENSOR_CAPABILITIES.items():
            assert "unit" in capabilities, f"{sensor_type} missing unit"


class TestHardwareAdvice:
    """Tests for HARDWARE_ADVICE class attribute."""

    def test_hardware_advice_has_temperature(self):
        """Test HARDWARE_ADVICE has temperature entry."""
        assert SensorType.TEMPERATURE in SensorManager.HARDWARE_ADVICE

    def test_hardware_advice_has_humidity(self):
        """Test HARDWARE_ADVICE has humidity entry."""
        assert SensorType.HUMIDITY in SensorManager.HARDWARE_ADVICE

    def test_hardware_advice_has_accelerometer(self):
        """Test HARDWARE_ADVICE has accelerometer entry."""
        assert SensorType.ACCELEROMETER in SensorManager.HARDWARE_ADVICE

    def test_hardware_advice_has_gyroscope(self):
        """Test HARDWARE_ADVICE has gyroscope entry."""
        assert SensorType.GYROSCOPE in SensorManager.HARDWARE_ADVICE

    def test_hardware_advice_has_magnetometer(self):
        """Test HARDWARE_ADVICE has magnetometer entry."""
        assert SensorType.MAGNETOMETER in SensorManager.HARDWARE_ADVICE

    def test_hardware_advice_entries_are_strings(self):
        """Test all HARDWARE_ADVICE entries are non-empty strings."""
        for sensor_type, advice in SensorManager.HARDWARE_ADVICE.items():
            assert isinstance(advice, str), f"{sensor_type} advice is not string"
            assert len(advice) > 0, f"{sensor_type} advice is empty"


class TestProbeAvailableSensors:
    """Tests for probe_available_sensors method."""

    @pytest.mark.asyncio
    async def test_probe_returns_dict(self, sensor_manager):
        """Test probe_available_sensors returns a dictionary."""
        result = await sensor_manager.probe_available_sensors()
        assert isinstance(result, dict)

    @pytest.mark.asyncio
    async def test_probe_returns_boolean_values(self, sensor_manager):
        """Test probe_available_sensors returns dict with boolean values."""
        result = await sensor_manager.probe_available_sensors()
        for sensor_type, is_available in result.items():
            assert isinstance(is_available, bool), f"{sensor_type} value is not boolean"

    @pytest.mark.asyncio
    async def test_probe_includes_all_sensor_types(self, sensor_manager):
        """Test probe_available_sensors includes all sensor types that the client supports."""
        result = await sensor_manager.probe_available_sensors()
        # The mock client supports 6 sensors including audio_level
        expected_sensors = {"temperature", "humidity", "accelerometer", "gyroscope", "magnetometer", "audio_level"}
        assert set(result.keys()) == expected_sensors

    @pytest.mark.asyncio
    async def test_probe_detects_all_available(self, sensor_manager):
        """Test probe correctly identifies all sensors as available."""
        result = await sensor_manager.probe_available_sensors()
        for sensor_type, is_available in result.items():
            assert is_available is True, f"{sensor_type} should be available"

    @pytest.mark.asyncio
    async def test_probe_detects_unavailable_sensors(self, sensor_manager_partial):
        """Test probe correctly identifies unavailable sensors."""
        result = await sensor_manager_partial.probe_available_sensors()
        assert result["temperature"] is True
        assert result["humidity"] is True
        assert result["accelerometer"] is False
        assert result["gyroscope"] is False
        assert result["magnetometer"] is False


class TestProbeCache:
    """Tests for probe_available_sensors caching behavior."""

    @pytest.mark.asyncio
    async def test_probe_respects_cache_when_use_cache_true(self, sensor_manager):
        """Test probe_available_sensors respects cache when use_cache=True."""
        # First probe populates the cache
        result1 = await sensor_manager.probe_available_sensors(use_cache=True)

        # Modify the client to return different results
        sensor_manager._client._temperature_available = False

        # Second probe should use cache, not re-probe
        result2 = await sensor_manager.probe_available_sensors(use_cache=True)

        # Results should be the same (from cache)
        assert result1 == result2
        assert result2["temperature"] is True  # Cached value, not updated

    @pytest.mark.asyncio
    async def test_probe_ignores_cache_when_use_cache_false(self, sensor_manager):
        """Test probe_available_sensors ignores cache when use_cache=False."""
        # First probe populates the cache
        result1 = await sensor_manager.probe_available_sensors(use_cache=True)
        assert result1["temperature"] is True

        # Modify the client to return different results
        sensor_manager._client._temperature_available = False

        # Second probe with use_cache=False should re-probe
        result2 = await sensor_manager.probe_available_sensors(use_cache=False)

        # Results should be different (fresh probe)
        assert result2["temperature"] is False

    @pytest.mark.asyncio
    async def test_cache_expires_after_ttl(self, sensor_manager):
        """Test cache expires after TTL."""
        # First probe populates the cache
        await sensor_manager.probe_available_sensors(use_cache=True)

        # Manually expire the cache by setting old timestamp
        sensor_manager._availability_cache_time = datetime.now() - timedelta(seconds=120)

        # Modify the client
        sensor_manager._client._temperature_available = False

        # Probe should re-probe because cache is expired
        result = await sensor_manager.probe_available_sensors(use_cache=True)
        assert result["temperature"] is False


class TestInvalidateAvailabilityCache:
    """Tests for invalidate_availability_cache method."""

    @pytest.mark.asyncio
    async def test_invalidate_cache_clears_cache(self, sensor_manager):
        """Test invalidate_availability_cache clears the cache."""
        # First probe populates the cache
        await sensor_manager.probe_available_sensors(use_cache=True)
        assert sensor_manager._availability_cache is not None
        assert sensor_manager._availability_cache_time is not None

        # Invalidate the cache
        sensor_manager.invalidate_availability_cache()

        # Cache should be cleared
        assert sensor_manager._availability_cache is None
        assert sensor_manager._availability_cache_time is None

    @pytest.mark.asyncio
    async def test_invalidate_cache_causes_fresh_probe(self, sensor_manager):
        """Test invalidating cache causes fresh probe on next call."""
        # First probe populates the cache
        result1 = await sensor_manager.probe_available_sensors(use_cache=True)
        assert result1["temperature"] is True

        # Modify the client
        sensor_manager._client._temperature_available = False

        # Invalidate and re-probe
        sensor_manager.invalidate_availability_cache()
        result2 = await sensor_manager.probe_available_sensors(use_cache=True)

        # Should get fresh results
        assert result2["temperature"] is False


class TestGetMissingSensorAdvice:
    """Tests for get_missing_sensor_advice method."""

    def test_get_missing_sensor_advice_returns_dict(self, sensor_manager):
        """Test get_missing_sensor_advice returns a dictionary."""
        result = sensor_manager.get_missing_sensor_advice()
        assert isinstance(result, dict)

    def test_get_missing_sensor_advice_has_all_sensor_types(self, sensor_manager):
        """Test get_missing_sensor_advice includes all sensor types when no arg given."""
        result = sensor_manager.get_missing_sensor_advice()
        # Should include all SensorType enum values
        expected_sensors = {"temperature", "humidity", "accelerometer", "gyroscope", "magnetometer", "audio_level"}
        assert set(result.keys()) == expected_sensors

    def test_get_missing_sensor_advice_entry_has_recommendation(self, sensor_manager):
        """Test each entry has 'recommendation' key."""
        result = sensor_manager.get_missing_sensor_advice()
        for sensor_type, info in result.items():
            assert "recommendation" in info, f"{sensor_type} missing recommendation"

    def test_get_missing_sensor_advice_entry_has_capabilities(self, sensor_manager):
        """Test each entry has 'capabilities' key."""
        result = sensor_manager.get_missing_sensor_advice()
        for sensor_type, info in result.items():
            assert "capabilities" in info, f"{sensor_type} missing capabilities"

    def test_get_missing_sensor_advice_entry_has_upgrade_option(self, sensor_manager):
        """Test each entry has 'upgrade_option' key."""
        result = sensor_manager.get_missing_sensor_advice()
        for sensor_type, info in result.items():
            assert "upgrade_option" in info, f"{sensor_type} missing upgrade_option"

    def test_get_missing_sensor_advice_single_sensor(self, sensor_manager):
        """Test get_missing_sensor_advice for a single sensor type."""
        result = sensor_manager.get_missing_sensor_advice("temperature")
        assert "temperature" in result
        assert len(result) == 1


class TestGetSensorInfo:
    """Tests for get_sensor_info method."""

    @pytest.mark.asyncio
    async def test_get_sensor_info_returns_dict(self, sensor_manager):
        """Test get_sensor_info returns a dictionary."""
        result = await sensor_manager.get_sensor_info()
        assert isinstance(result, dict)

    @pytest.mark.asyncio
    async def test_get_sensor_info_has_sensors_key(self, sensor_manager):
        """Test get_sensor_info returns dict with 'sensors' key."""
        result = await sensor_manager.get_sensor_info()
        assert "sensors" in result

    @pytest.mark.asyncio
    async def test_get_sensor_info_has_summary_keys(self, sensor_manager):
        """Test get_sensor_info returns dict with summary keys."""
        result = await sensor_manager.get_sensor_info()
        assert "total_count" in result
        assert "available_count" in result
        assert "missing_count" in result

    @pytest.mark.asyncio
    async def test_get_sensor_info_has_upgrade_advice(self, sensor_manager_partial):
        """Test get_sensor_info includes upgrade_advice when sensors are missing."""
        result = await sensor_manager_partial.get_sensor_info()
        assert "upgrade_advice" in result
        # Should have upgrade advice since some sensors are unavailable
        assert result["upgrade_advice"] is not None

    @pytest.mark.asyncio
    async def test_get_sensor_info_no_upgrade_advice_when_all_available(self, sensor_manager):
        """Test get_sensor_info returns None upgrade_advice when all available."""
        result = await sensor_manager.get_sensor_info()
        assert result["upgrade_advice"] is None

    @pytest.mark.asyncio
    async def test_get_sensor_info_sensors_list_has_correct_fields(self, sensor_manager):
        """Test sensors list entries have correct fields."""
        result = await sensor_manager.get_sensor_info()
        for sensor in result["sensors"]:
            assert "type" in sensor
            assert "available" in sensor
            assert "capabilities" in sensor

    @pytest.mark.asyncio
    async def test_get_sensor_info_unavailable_sensors_have_advice(self, sensor_manager_partial):
        """Test unavailable sensors include advice in their info."""
        result = await sensor_manager_partial.get_sensor_info()
        for sensor in result["sensors"]:
            if not sensor["available"]:
                assert "advice" in sensor
                assert "recommendation" in sensor["advice"]
                assert "upgrade_option" in sensor["advice"]

    @pytest.mark.asyncio
    async def test_get_sensor_info_counts_are_correct(self, sensor_manager_partial):
        """Test count values are accurate."""
        result = await sensor_manager_partial.get_sensor_info()
        # Total is 6 with audio_level added to SensorType enum
        assert result["total_count"] == 6
        assert result["available_count"] == 2  # temperature and humidity
        assert result["missing_count"] == 4  # accelerometer, gyroscope, magnetometer, audio_level
