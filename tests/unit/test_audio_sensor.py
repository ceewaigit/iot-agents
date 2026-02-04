"""Unit tests for audio level / microphone sensor functionality."""

import asyncio
from datetime import datetime
import pytest

from tests.conftest import (
    MockBLEClient,
    MockSensorManager,
)


class TestMockBLEClientAudioLevel:
    """Tests for MockBLEClient audio level support."""

    def test_default_audio_level_value(self):
        """Test MockBLEClient has default audio level value."""
        client = MockBLEClient()
        assert hasattr(client, "_audio_level")
        assert client._audio_level == 45.0

    def test_custom_audio_level_value(self):
        """Test MockBLEClient accepts custom audio level value."""
        client = MockBLEClient(audio_level=75.0)
        assert client._audio_level == 75.0

    @pytest.mark.asyncio
    async def test_read_sensors_includes_audio_level(self):
        """Test read_sensors() returns audio_level in SensorData."""
        client = MockBLEClient(audio_level=65.0)
        await client.connect()

        data = await client.read_sensors()

        assert data.audio_level == 65.0

    @pytest.mark.asyncio
    async def test_read_audio_level_method(self):
        """Test read_audio_level() returns audio level value."""
        client = MockBLEClient(audio_level=72.0)
        await client.connect()

        level = await client.read_audio_level()

        assert level == 72.0

    @pytest.mark.asyncio
    async def test_read_audio_level_not_connected_raises(self):
        """Test read_audio_level() raises when not connected."""
        client = MockBLEClient(audio_level=50.0)

        with pytest.raises(ConnectionError):
            await client.read_audio_level()

    @pytest.mark.asyncio
    async def test_read_audio_level_not_available_raises(self):
        """Test read_audio_level() raises when audio sensor not available."""
        client = MockBLEClient(
            audio_level=50.0,
            available_sensors=["temperature", "humidity"],  # No audio
        )
        await client.connect()

        with pytest.raises(RuntimeError):
            await client.read_audio_level()

    def test_set_values_updates_audio_level(self):
        """Test set_values() can update audio level."""
        client = MockBLEClient(audio_level=45.0)

        client.set_values(audio_level=80.0)

        assert client._audio_level == 80.0

    @pytest.mark.asyncio
    async def test_set_values_reflected_in_read(self):
        """Test set_values() changes are reflected in subsequent reads."""
        client = MockBLEClient(audio_level=45.0)
        await client.connect()

        client.set_values(audio_level=90.0)
        data = await client.read_sensors()

        assert data.audio_level == 90.0


class TestMockBLEClientAvailableSensors:
    """Tests for MockBLEClient available sensors (dynamic discovery)."""

    def test_default_available_sensors(self):
        """Test MockBLEClient has all sensors available by default."""
        client = MockBLEClient()

        available = client.get_available_sensors()

        assert "temperature" in available
        assert "humidity" in available
        assert "pressure" in available
        assert "light" in available
        assert "motion" in available
        assert "audio_level" in available

    def test_custom_available_sensors(self):
        """Test MockBLEClient accepts custom available sensors list."""
        client = MockBLEClient(available_sensors=["temperature", "audio_level"])

        available = client.get_available_sensors()

        assert available == ["temperature", "audio_level"]
        assert "humidity" not in available

    def test_set_available_sensors(self):
        """Test set_available_sensors() updates the list."""
        client = MockBLEClient()

        client.set_available_sensors(["humidity", "audio_level"])
        available = client.get_available_sensors()

        assert available == ["humidity", "audio_level"]
        assert "temperature" not in available

    @pytest.mark.asyncio
    async def test_read_sensors_respects_availability(self):
        """Test read_sensors() returns None for unavailable sensors."""
        client = MockBLEClient(
            temperature=25.0,
            humidity=50.0,
            audio_level=60.0,
            available_sensors=["temperature", "audio_level"],
        )
        await client.connect()

        data = await client.read_sensors()

        assert data.temperature == 25.0
        assert data.audio_level == 60.0
        assert data.humidity is None  # Not in available sensors
        assert data.pressure is None
        assert data.light is None


class TestMockSensorManagerAudioLevel:
    """Tests for MockSensorManager audio level support."""

    @pytest.mark.asyncio
    async def test_read_audio_level_method(self):
        """Test MockSensorManager.read_audio_level() returns audio level."""
        client = MockBLEClient(audio_level=55.0)
        manager = MockSensorManager(client)
        await manager.connect()

        level = await manager.read_audio_level()

        assert level == 55.0

    @pytest.mark.asyncio
    async def test_read_audio_level_not_connected_raises(self):
        """Test read_audio_level() raises when not connected."""
        client = MockBLEClient(audio_level=55.0)
        manager = MockSensorManager(client)

        with pytest.raises(ConnectionError):
            await manager.read_audio_level()

    @pytest.mark.asyncio
    async def test_get_sensor_value_audio_level(self):
        """Test get_sensor_value() returns audio level."""
        client = MockBLEClient(audio_level=70.0)
        manager = MockSensorManager(client)
        await manager.connect()

        level = await manager.get_sensor_value("audio_level")

        assert level == 70.0

    @pytest.mark.asyncio
    async def test_list_sensors_includes_audio(self):
        """Test list_sensors() includes audio level sensor."""
        client = MockBLEClient()
        manager = MockSensorManager(client)
        await manager.connect()

        sensors = await manager.list_sensors()
        audio_sensors = [s for s in sensors if s["type"] == "audio_level"]

        assert len(audio_sensors) == 1
        audio = audio_sensors[0]
        assert audio["name"] == "Audio Level"
        assert audio["unit"] == "dB"

    @pytest.mark.asyncio
    async def test_list_sensors_shows_audio_availability(self):
        """Test list_sensors() shows audio sensor availability correctly."""
        client = MockBLEClient(available_sensors=["temperature", "audio_level"])
        manager = MockSensorManager(client)
        await manager.connect()

        sensors = await manager.list_sensors()
        sensor_dict = {s["type"]: s for s in sensors}

        assert sensor_dict["audio_level"]["active"] is True
        assert sensor_dict["temperature"]["active"] is True
        assert sensor_dict["humidity"]["active"] is False


class TestMockSensorManagerDynamicDiscovery:
    """Tests for MockSensorManager dynamic sensor discovery."""

    @pytest.mark.asyncio
    async def test_discover_sensors_returns_list(self):
        """Test discover_sensors() returns list of available sensors."""
        client = MockBLEClient(available_sensors=["temperature", "humidity"])
        manager = MockSensorManager(client)
        await manager.connect()

        discovered = await manager.discover_sensors()

        assert isinstance(discovered, list)
        assert "temperature" in discovered
        assert "humidity" in discovered

    @pytest.mark.asyncio
    async def test_discover_sensors_empty_when_disconnected(self):
        """Test discover_sensors() returns empty list when not connected."""
        client = MockBLEClient(available_sensors=["temperature", "humidity"])
        manager = MockSensorManager(client)

        discovered = await manager.discover_sensors()

        assert discovered == []

    def test_get_available_sensor_types_synchronous(self):
        """Test get_available_sensor_types() works synchronously."""
        client = MockBLEClient(available_sensors=["temperature", "audio_level"])
        manager = MockSensorManager(client)

        types = manager.get_available_sensor_types()

        assert "temperature" in types
        assert "audio_level" in types

    @pytest.mark.asyncio
    async def test_get_status_includes_available_sensors(self):
        """Test get_status() includes available sensors list."""
        client = MockBLEClient(available_sensors=["temperature", "audio_level"])
        manager = MockSensorManager(client)
        await manager.connect()

        status = await manager.get_status()

        assert "available_sensors" in status
        assert "temperature" in status["available_sensors"]
        assert "audio_level" in status["available_sensors"]

    @pytest.mark.asyncio
    async def test_get_status_active_sensors_count(self):
        """Test get_status() shows correct active_sensors count."""
        client = MockBLEClient(available_sensors=["temperature", "audio_level"])
        manager = MockSensorManager(client)
        await manager.connect()

        status = await manager.get_status()

        assert status["active_sensors"] == 2


class TestAudioLevelRanges:
    """Tests for audio level value ranges and interpretation."""

    @pytest.mark.asyncio
    async def test_quiet_room_level(self):
        """Test audio level representing a quiet room (~30 dB)."""
        client = MockBLEClient(audio_level=30.0)
        await client.connect()

        level = await client.read_audio_level()

        assert level < 40.0  # Quiet
        assert level >= 0.0

    @pytest.mark.asyncio
    async def test_normal_conversation_level(self):
        """Test audio level representing normal conversation (~60 dB)."""
        client = MockBLEClient(audio_level=60.0)
        await client.connect()

        level = await client.read_audio_level()

        assert level >= 50.0
        assert level <= 70.0

    @pytest.mark.asyncio
    async def test_loud_environment_level(self):
        """Test audio level representing loud environment (~85 dB)."""
        client = MockBLEClient(audio_level=85.0)
        await client.connect()

        level = await client.read_audio_level()

        assert level >= 80.0
        assert level < 100.0

    @pytest.mark.asyncio
    async def test_audio_level_in_sensor_data_dict(self):
        """Test audio level appears in SensorData.to_dict() output."""
        client = MockBLEClient(audio_level=55.0)
        await client.connect()

        data = await client.read_sensors()
        data_dict = data.to_dict()

        assert "audio_level" in data_dict
        assert data_dict["audio_level"] == 55.0

    @pytest.mark.asyncio
    async def test_audio_level_none_when_unavailable(self):
        """Test audio level is None when sensor unavailable."""
        client = MockBLEClient(
            audio_level=55.0,
            available_sensors=["temperature"],
        )
        await client.connect()

        data = await client.read_sensors()
        data_dict = data.to_dict()

        assert "audio_level" not in data_dict  # None values excluded from dict
        assert data.audio_level is None
