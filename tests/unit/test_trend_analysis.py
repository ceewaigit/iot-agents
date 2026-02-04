"""Unit tests for trend analysis functionality in TimeSeriesStore."""

import json
import pytest
from dataclasses import fields
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from iot_agent.config import StorageConfig
from iot_agent.storage.models import SensorReading, SensorTrend
from iot_agent.storage.timeseries import TimeSeriesStore


class TestSensorTrendDataclass:
    """Tests for SensorTrend dataclass structure and methods."""

    def test_sensor_trend_dataclass_exists_with_required_fields(self):
        """Test that SensorTrend dataclass exists and has all required fields."""
        required_fields = [
            "sensor_type",
            "direction",
            "rate_of_change",
            "confidence",
            "period_hours",
            "first_value",
            "last_value",
        ]

        actual_fields = [f.name for f in fields(SensorTrend)]

        for required_field in required_fields:
            assert required_field in actual_fields, f"Missing required field: {required_field}"

    def test_sensor_trend_to_dict_returns_json_serializable(self):
        """Test that SensorTrend.to_dict() returns a JSON-serializable dict."""
        trend = SensorTrend(
            sensor_type="temperature",
            direction="rising",
            rate_of_change=1.5,
            confidence=0.85,
            period_hours=24.0,
            first_value=20.0,
            last_value=25.0,
        )

        result = trend.to_dict()

        # Check it's a dict
        assert isinstance(result, dict)

        # Check it's JSON serializable (this will raise if not)
        json_str = json.dumps(result)
        assert isinstance(json_str, str)

        # Check expected keys are present
        assert "sensor_type" in result
        assert "direction" in result
        assert "rate_of_change" in result
        assert "confidence" in result
        assert "period_hours" in result
        assert "first_value" in result
        assert "last_value" in result


class TestGetTrendDirection:
    """Tests for get_trend() direction detection."""

    @pytest.fixture
    def temp_storage(self):
        """Create an in-memory TimeSeriesStore for testing."""
        with TemporaryDirectory() as tmpdir:
            config = StorageConfig(
                data_dir=Path(tmpdir),
                auto_persist=False,  # Disable file persistence for tests
                max_buffer_size=10000,
                max_hours=24.0,
            )
            store = TimeSeriesStore(config=config)
            yield store

    @pytest.mark.asyncio
    async def test_get_trend_returns_rising_when_values_increasing(self, temp_storage):
        """Test that get_trend() returns 'rising' when values are increasing."""
        await temp_storage.initialize()

        # Add increasing temperature readings over time
        base_time = datetime.now(timezone.utc) - timedelta(hours=2)
        readings = [
            SensorReading(
                timestamp=base_time + timedelta(minutes=i * 10),
                sensor_type="temperature",
                value=20.0 + i * 2.0,  # 20, 22, 24, 26, 28, 30
                unit="celsius",
            )
            for i in range(6)
        ]

        for reading in readings:
            await temp_storage.add_reading(reading)

        trend = await temp_storage.get_trend("temperature", hours=3.0)

        assert trend.direction == "rising"

    @pytest.mark.asyncio
    async def test_get_trend_returns_falling_when_values_decreasing(self, temp_storage):
        """Test that get_trend() returns 'falling' when values are decreasing."""
        await temp_storage.initialize()

        # Add decreasing temperature readings over time
        base_time = datetime.now(timezone.utc) - timedelta(hours=2)
        readings = [
            SensorReading(
                timestamp=base_time + timedelta(minutes=i * 10),
                sensor_type="temperature",
                value=30.0 - i * 2.0,  # 30, 28, 26, 24, 22, 20
                unit="celsius",
            )
            for i in range(6)
        ]

        for reading in readings:
            await temp_storage.add_reading(reading)

        trend = await temp_storage.get_trend("temperature", hours=3.0)

        assert trend.direction == "falling"

    @pytest.mark.asyncio
    async def test_get_trend_returns_stable_within_stability_threshold(self, temp_storage):
        """Test that get_trend() returns 'stable' when values are within stability_threshold."""
        await temp_storage.initialize()

        # Add readings with very small variation (within 5% default threshold)
        base_time = datetime.now(timezone.utc) - timedelta(hours=2)
        readings = [
            SensorReading(
                timestamp=base_time + timedelta(minutes=i * 10),
                sensor_type="temperature",
                value=25.0 + (i * 0.1),  # Very small changes: 25.0, 25.1, 25.2, etc.
                unit="celsius",
            )
            for i in range(6)
        ]

        for reading in readings:
            await temp_storage.add_reading(reading)

        # Use a larger stability threshold to ensure small changes are considered stable
        trend = await temp_storage.get_trend("temperature", hours=3.0, stability_threshold=0.1)

        assert trend.direction == "stable"

    @pytest.mark.asyncio
    async def test_get_trend_returns_unknown_with_insufficient_data(self, temp_storage):
        """Test that get_trend() returns 'unknown' when there are fewer than 2 readings."""
        await temp_storage.initialize()

        # Add only one reading
        reading = SensorReading(
            timestamp=datetime.now(timezone.utc),
            sensor_type="temperature",
            value=25.0,
            unit="celsius",
        )
        await temp_storage.add_reading(reading)

        trend = await temp_storage.get_trend("temperature", hours=3.0)

        assert trend.direction == "unknown"

    @pytest.mark.asyncio
    async def test_get_trend_returns_unknown_with_no_data(self, temp_storage):
        """Test that get_trend() returns 'unknown' when there are no readings."""
        await temp_storage.initialize()

        # No readings added
        trend = await temp_storage.get_trend("temperature", hours=3.0)

        assert trend.direction == "unknown"


class TestGetTrendRateOfChange:
    """Tests for get_trend() rate of change calculation."""

    @pytest.fixture
    def temp_storage(self):
        """Create an in-memory TimeSeriesStore for testing."""
        with TemporaryDirectory() as tmpdir:
            config = StorageConfig(
                data_dir=Path(tmpdir),
                auto_persist=False,
                max_buffer_size=10000,
                max_hours=24.0,
            )
            store = TimeSeriesStore(config=config)
            yield store

    @pytest.mark.asyncio
    async def test_get_trend_calculates_correct_rate_of_change_per_hour(self, temp_storage):
        """Test that get_trend() calculates correct rate_of_change per hour."""
        await temp_storage.initialize()

        # Add readings: start at 20, end at 30, over exactly 2 hours
        # Expected rate: (30 - 20) / 2 = 5 degrees per hour
        base_time = datetime.now(timezone.utc) - timedelta(hours=2)

        readings = [
            SensorReading(
                timestamp=base_time,
                sensor_type="temperature",
                value=20.0,
                unit="celsius",
            ),
            SensorReading(
                timestamp=base_time + timedelta(hours=2),
                sensor_type="temperature",
                value=30.0,
                unit="celsius",
            ),
        ]

        for reading in readings:
            await temp_storage.add_reading(reading)

        trend = await temp_storage.get_trend("temperature", hours=3.0)

        assert trend.rate_of_change is not None
        # Allow small floating point tolerance
        assert abs(trend.rate_of_change - 5.0) < 0.01


class TestGetTrendMultiAxis:
    """Tests for get_trend() with multi-axis sensors."""

    @pytest.fixture
    def temp_storage(self):
        """Create an in-memory TimeSeriesStore for testing."""
        with TemporaryDirectory() as tmpdir:
            config = StorageConfig(
                data_dir=Path(tmpdir),
                auto_persist=False,
                max_buffer_size=10000,
                max_hours=24.0,
            )
            store = TimeSeriesStore(config=config)
            yield store

    @pytest.mark.asyncio
    async def test_get_trend_handles_multi_axis_sensors(self, temp_storage):
        """Test that get_trend() handles multi-axis sensors (accelerometer with x,y,z)."""
        await temp_storage.initialize()

        # Add accelerometer readings with x, y, z axes
        base_time = datetime.now(timezone.utc) - timedelta(hours=2)
        readings = [
            SensorReading(
                timestamp=base_time + timedelta(minutes=i * 20),
                sensor_type="accelerometer",
                value={"x": 0.1 + i * 0.1, "y": -0.2 + i * 0.05, "z": 1.0 - i * 0.02},
                unit="g",
            )
            for i in range(6)
        ]

        for reading in readings:
            await temp_storage.add_reading(reading)

        trend = await temp_storage.get_trend("accelerometer", hours=3.0)

        # Trend should be detected
        assert trend.direction != "unknown"

        # Rate of change should be a dict with x, y, z keys
        assert isinstance(trend.rate_of_change, dict)
        assert "x" in trend.rate_of_change
        assert "y" in trend.rate_of_change
        assert "z" in trend.rate_of_change

        # First and last values should also be dicts
        assert isinstance(trend.first_value, dict)
        assert isinstance(trend.last_value, dict)


class TestGetTrendConfidence:
    """Tests for get_trend() confidence score."""

    @pytest.fixture
    def temp_storage(self):
        """Create an in-memory TimeSeriesStore for testing."""
        with TemporaryDirectory() as tmpdir:
            config = StorageConfig(
                data_dir=Path(tmpdir),
                auto_persist=False,
                max_buffer_size=10000,
                max_hours=24.0,
            )
            store = TimeSeriesStore(config=config)
            yield store

    @pytest.mark.asyncio
    async def test_confidence_score_is_between_0_and_1(self, temp_storage):
        """Test that confidence score is between 0 and 1."""
        await temp_storage.initialize()

        # Add some readings with consistent trend
        base_time = datetime.now(timezone.utc) - timedelta(hours=2)
        readings = [
            SensorReading(
                timestamp=base_time + timedelta(minutes=i * 10),
                sensor_type="temperature",
                value=20.0 + i * 1.0,
                unit="celsius",
            )
            for i in range(10)
        ]

        for reading in readings:
            await temp_storage.add_reading(reading)

        trend = await temp_storage.get_trend("temperature", hours=3.0)

        assert 0.0 <= trend.confidence <= 1.0

    @pytest.mark.asyncio
    async def test_confidence_is_high_for_consistent_trend(self, temp_storage):
        """Test that confidence is high when values consistently follow the trend."""
        await temp_storage.initialize()

        # Add perfectly consistent rising readings
        base_time = datetime.now(timezone.utc) - timedelta(hours=2)
        readings = [
            SensorReading(
                timestamp=base_time + timedelta(minutes=i * 10),
                sensor_type="temperature",
                value=20.0 + i * 2.0,  # Always increasing
                unit="celsius",
            )
            for i in range(10)
        ]

        for reading in readings:
            await temp_storage.add_reading(reading)

        trend = await temp_storage.get_trend("temperature", hours=3.0)

        # Perfectly consistent trend should have high confidence
        assert trend.confidence >= 0.9

    @pytest.mark.asyncio
    async def test_confidence_is_lower_for_inconsistent_trend(self, temp_storage):
        """Test that confidence is lower when values fluctuate."""
        await temp_storage.initialize()

        # Add readings that overall rise but with fluctuations
        base_time = datetime.now(timezone.utc) - timedelta(hours=2)
        # Values: 20, 25, 22, 27, 24, 29, 26, 31, 28, 33 (zigzag pattern, overall rising)
        values = [20, 25, 22, 27, 24, 29, 26, 31, 28, 33]

        readings = [
            SensorReading(
                timestamp=base_time + timedelta(minutes=i * 10),
                sensor_type="temperature",
                value=float(values[i]),
                unit="celsius",
            )
            for i in range(len(values))
        ]

        for reading in readings:
            await temp_storage.add_reading(reading)

        trend = await temp_storage.get_trend("temperature", hours=3.0)

        # Fluctuating values should have lower confidence
        assert trend.confidence < 0.9
        # But still valid (between 0 and 1)
        assert 0.0 <= trend.confidence <= 1.0
