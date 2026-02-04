"""Unit tests for dynamic sensor discovery functionality."""

import asyncio
import pytest

from tests.conftest import (
    MockBLEClient,
    MockSensorManager,
)


class TestDynamicSensorDiscovery:
    """Tests for dynamic sensor enumeration."""

    def test_get_available_sensors_returns_list(self):
        """Test get_available_sensors() returns a list."""
        client = MockBLEClient()

        available = client.get_available_sensors()

        assert isinstance(available, list)

    def test_default_sensors_include_all(self):
        """Test default configuration includes all sensor types."""
        client = MockBLEClient()

        available = client.get_available_sensors()

        expected = ["temperature", "humidity", "pressure", "light", "motion", "audio_level"]
        for sensor in expected:
            assert sensor in available

    def test_custom_available_sensors_respected(self):
        """Test custom available sensors list is respected."""
        client = MockBLEClient(
            available_sensors=["temperature", "humidity"]
        )

        available = client.get_available_sensors()

        assert available == ["temperature", "humidity"]

    def test_set_available_sensors_modifies_list(self):
        """Test set_available_sensors() modifies the available list."""
        client = MockBLEClient()

        client.set_available_sensors(["audio_level"])
        available = client.get_available_sensors()

        assert available == ["audio_level"]

    def test_set_available_sensors_to_empty(self):
        """Test set_available_sensors() can set to empty list."""
        client = MockBLEClient()

        client.set_available_sensors([])
        available = client.get_available_sensors()

        assert available == []


class TestSensorDataRespectsDynamicAvailability:
    """Tests that SensorData respects dynamic sensor availability."""

    @pytest.mark.asyncio
    async def test_read_sensors_returns_none_for_unavailable(self):
        """Test read_sensors returns None for unavailable sensors."""
        client = MockBLEClient(
            temperature=25.0,
            humidity=50.0,
            pressure=1000.0,
            available_sensors=["temperature"],
        )
        await client.connect()

        data = await client.read_sensors()

        assert data.temperature == 25.0
        assert data.humidity is None
        assert data.pressure is None

    @pytest.mark.asyncio
    async def test_read_sensors_all_available(self):
        """Test read_sensors returns all values when all available."""
        client = MockBLEClient(
            temperature=25.0,
            humidity=50.0,
            pressure=1000.0,
            available_sensors=["temperature", "humidity", "pressure"],
        )
        await client.connect()

        data = await client.read_sensors()

        assert data.temperature == 25.0
        assert data.humidity == 50.0
        assert data.pressure == 1000.0

    @pytest.mark.asyncio
    async def test_read_sensors_to_dict_excludes_unavailable(self):
        """Test SensorData.to_dict() excludes None (unavailable) sensors."""
        client = MockBLEClient(
            temperature=25.0,
            humidity=50.0,
            available_sensors=["temperature"],
        )
        await client.connect()

        data = await client.read_sensors()
        data_dict = data.to_dict()

        assert "temperature" in data_dict
        assert "humidity" not in data_dict  # None values excluded


class TestSensorManagerDynamicDiscovery:
    """Tests for MockSensorManager dynamic discovery methods."""

    @pytest.mark.asyncio
    async def test_discover_sensors_connected(self):
        """Test discover_sensors() returns list when connected."""
        client = MockBLEClient(available_sensors=["temperature", "humidity"])
        manager = MockSensorManager(client)
        await manager.connect()

        discovered = await manager.discover_sensors()

        assert "temperature" in discovered
        assert "humidity" in discovered
        assert len(discovered) == 2

    @pytest.mark.asyncio
    async def test_discover_sensors_disconnected(self):
        """Test discover_sensors() returns empty when not connected."""
        client = MockBLEClient(available_sensors=["temperature", "humidity"])
        manager = MockSensorManager(client)
        # Not connected

        discovered = await manager.discover_sensors()

        assert discovered == []

    @pytest.mark.asyncio
    async def test_list_sensors_marks_active_correctly(self):
        """Test list_sensors() marks sensors as active/inactive correctly."""
        client = MockBLEClient(available_sensors=["temperature", "audio_level"])
        manager = MockSensorManager(client)
        await manager.connect()

        sensors = await manager.list_sensors()
        sensor_dict = {s["type"]: s for s in sensors}

        assert sensor_dict["temperature"]["active"] is True
        assert sensor_dict["audio_level"]["active"] is True
        assert sensor_dict["humidity"]["active"] is False
        assert sensor_dict["pressure"]["active"] is False

    @pytest.mark.asyncio
    async def test_list_sensors_returns_all_sensor_types(self):
        """Test list_sensors() returns all sensor types (even unavailable)."""
        client = MockBLEClient(available_sensors=["temperature"])
        manager = MockSensorManager(client)
        await manager.connect()

        sensors = await manager.list_sensors()
        sensor_types = [s["type"] for s in sensors]

        # All sensor types should be listed
        assert "temperature" in sensor_types
        assert "humidity" in sensor_types
        assert "pressure" in sensor_types
        assert "light" in sensor_types
        assert "motion" in sensor_types
        assert "audio_level" in sensor_types

    @pytest.mark.asyncio
    async def test_get_status_includes_available_sensors(self):
        """Test get_status() includes the available_sensors field."""
        client = MockBLEClient(available_sensors=["temperature", "humidity"])
        manager = MockSensorManager(client)
        await manager.connect()

        status = await manager.get_status()

        assert "available_sensors" in status
        assert status["available_sensors"] == ["temperature", "humidity"]

    @pytest.mark.asyncio
    async def test_get_status_active_sensors_count_matches(self):
        """Test get_status() active_sensors count matches available."""
        client = MockBLEClient(available_sensors=["temperature", "humidity", "audio_level"])
        manager = MockSensorManager(client)
        await manager.connect()

        status = await manager.get_status()

        assert status["active_sensors"] == 3


class TestDynamicDiscoveryAfterReconnect:
    """Tests for dynamic discovery behavior after reconnection."""

    @pytest.mark.asyncio
    async def test_discovery_updates_after_reconnect(self):
        """Test that discovery reflects changes after reconnect."""
        client = MockBLEClient(available_sensors=["temperature"])
        manager = MockSensorManager(client)

        # Initial connection
        await manager.connect()
        discovered1 = await manager.discover_sensors()
        assert discovered1 == ["temperature"]

        # Simulate hardware change
        client.set_available_sensors(["temperature", "humidity"])

        # After reconnect (or without), discovery should update
        discovered2 = await manager.discover_sensors()
        assert "humidity" in discovered2

    @pytest.mark.asyncio
    async def test_list_sensors_updates_with_availability(self):
        """Test list_sensors() updates when sensor availability changes."""
        client = MockBLEClient(available_sensors=["temperature"])
        manager = MockSensorManager(client)
        await manager.connect()

        # Initial state
        sensors1 = await manager.list_sensors()
        temp_sensor1 = next(s for s in sensors1 if s["type"] == "temperature")
        humidity_sensor1 = next(s for s in sensors1 if s["type"] == "humidity")
        assert temp_sensor1["active"] is True
        assert humidity_sensor1["active"] is False

        # Change availability
        client.set_available_sensors(["temperature", "humidity"])

        # Updated state
        sensors2 = await manager.list_sensors()
        temp_sensor2 = next(s for s in sensors2 if s["type"] == "temperature")
        humidity_sensor2 = next(s for s in sensors2 if s["type"] == "humidity")
        assert temp_sensor2["active"] is True
        assert humidity_sensor2["active"] is True


class TestGetAvailableSensorTypesSync:
    """Tests for synchronous get_available_sensor_types() method."""

    def test_returns_list(self):
        """Test get_available_sensor_types() returns a list."""
        client = MockBLEClient(available_sensors=["temperature"])
        manager = MockSensorManager(client)

        types = manager.get_available_sensor_types()

        assert isinstance(types, list)

    def test_matches_client_available_sensors(self):
        """Test get_available_sensor_types() matches client configuration."""
        client = MockBLEClient(available_sensors=["temperature", "audio_level"])
        manager = MockSensorManager(client)

        types = manager.get_available_sensor_types()

        assert types == ["temperature", "audio_level"]

    def test_works_without_connection(self):
        """Test get_available_sensor_types() works without async connection."""
        client = MockBLEClient(available_sensors=["humidity"])
        manager = MockSensorManager(client)
        # No await manager.connect()

        types = manager.get_available_sensor_types()

        assert types == ["humidity"]


class TestSensorDiscoveryWithMixedSensors:
    """Tests for discovery with various sensor combinations."""

    @pytest.mark.asyncio
    async def test_imu_sensors_only(self):
        """Test configuration with only IMU sensors."""
        client = MockBLEClient(
            available_sensors=["accelerometer", "gyroscope", "magnetometer"]
        )
        # Note: MockBLEClient doesn't implement these yet, but tests the discovery
        await client.connect()

        available = client.get_available_sensors()

        assert "accelerometer" in available
        assert "gyroscope" in available
        assert "magnetometer" in available
        assert "temperature" not in available

    @pytest.mark.asyncio
    async def test_environmental_sensors_only(self):
        """Test configuration with only environmental sensors."""
        client = MockBLEClient(
            available_sensors=["temperature", "humidity", "pressure"]
        )
        await client.connect()

        available = client.get_available_sensors()

        assert "temperature" in available
        assert "humidity" in available
        assert "pressure" in available
        assert "audio_level" not in available

    @pytest.mark.asyncio
    async def test_audio_only_configuration(self):
        """Test configuration with only audio sensor."""
        client = MockBLEClient(
            available_sensors=["audio_level"],
            audio_level=55.0,
        )
        await client.connect()

        available = client.get_available_sensors()
        data = await client.read_sensors()

        assert available == ["audio_level"]
        assert data.audio_level == 55.0
        assert data.temperature is None

    @pytest.mark.asyncio
    async def test_full_sensor_suite(self):
        """Test configuration with all sensors."""
        client = MockBLEClient()  # Default has all sensors
        await client.connect()

        available = client.get_available_sensors()
        data = await client.read_sensors()

        assert len(available) == 6  # All sensors
        assert data.temperature is not None
        assert data.humidity is not None
        assert data.pressure is not None
        assert data.light is not None
        assert data.motion is not None
        assert data.audio_level is not None
