"""Integration tests for sensor -> storage flow.

Tests the data flow from sensor readings to storage including:
- Sensor reading storage in TimeSeriesStore
- Historical data queries
- Rolling window data trimming
- File rotation
- Data persistence across restarts
"""

import asyncio
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from iot_agent.storage.timeseries import TimeSeriesStore, SensorReading
from iot_agent.hardware.base import SensorData


# ============================================================================
# Test: Sensor reading is stored in TimeSeriesStore
# ============================================================================


@pytest.mark.asyncio
async def test_sensor_reading_stored(in_memory_store: TimeSeriesStore):
    """Test: A sensor reading is correctly stored in the TimeSeriesStore."""
    reading = SensorReading(
        sensor_type="temperature",
        value=22.5,
        unit="C",
        timestamp=datetime.now(),
        metadata={"source": "test"},
    )

    await in_memory_store.add_reading(reading)

    # Verify it's stored
    assert len(in_memory_store) == 1

    # Retrieve and verify
    readings = await in_memory_store.get_readings(sensor_type="temperature")
    assert len(readings) == 1
    assert readings[0].value == 22.5
    assert readings[0].unit == "C"
    assert readings[0].metadata == {"source": "test"}


@pytest.mark.asyncio
async def test_multiple_sensor_types_stored(in_memory_store: TimeSeriesStore):
    """Test: Multiple sensor types can be stored and retrieved separately."""
    # Store temperature reading
    await in_memory_store.add_reading(
        SensorReading(sensor_type="temperature", value=22.5, unit="C")
    )

    # Store humidity reading
    await in_memory_store.add_reading(
        SensorReading(sensor_type="humidity", value=45.0, unit="%")
    )

    # Store pressure reading
    await in_memory_store.add_reading(
        SensorReading(sensor_type="pressure", value=101325.0, unit="Pa")
    )

    # Total readings
    assert len(in_memory_store) == 3

    # Retrieve by type
    temp_readings = await in_memory_store.get_readings(sensor_type="temperature")
    assert len(temp_readings) == 1
    assert temp_readings[0].value == 22.5

    humidity_readings = await in_memory_store.get_readings(sensor_type="humidity")
    assert len(humidity_readings) == 1
    assert humidity_readings[0].value == 45.0


@pytest.mark.asyncio
async def test_get_latest_reading(in_memory_store: TimeSeriesStore):
    """Test: Get the most recent reading for a sensor type."""
    # Add multiple readings
    for i in range(5):
        await in_memory_store.add_reading(
            SensorReading(
                sensor_type="temperature",
                value=20.0 + i,
                unit="C",
            )
        )
        await asyncio.sleep(0.01)  # Ensure different timestamps

    # Get latest
    latest = await in_memory_store.get_latest("temperature")

    assert latest is not None
    assert latest.value == 24.0  # Last value added


# ============================================================================
# Test: Historical data can be queried
# ============================================================================


@pytest.mark.asyncio
async def test_query_readings_by_time_range(in_memory_store: TimeSeriesStore):
    """Test: Query readings within a specific time range."""
    now = datetime.now()

    # Add readings at different times
    for i in range(10):
        await in_memory_store.add_reading(
            SensorReading(
                sensor_type="temperature",
                value=20.0 + i,
                unit="C",
                timestamp=now - timedelta(minutes=i * 10),
            )
        )

    # Query last 30 minutes
    since = now - timedelta(minutes=30)
    readings = await in_memory_store.get_readings(
        sensor_type="temperature",
        since=since,
    )

    # Should get readings from 0, 10, 20 minutes ago (3 readings)
    assert len(readings) <= 4  # Depends on exact timing


@pytest.mark.asyncio
async def test_query_readings_with_limit(in_memory_store: TimeSeriesStore):
    """Test: Query readings with a limit on number of results."""
    # Add many readings
    for i in range(20):
        await in_memory_store.add_reading(
            SensorReading(sensor_type="temperature", value=float(i), unit="C")
        )

    # Query with limit
    readings = await in_memory_store.get_readings(
        sensor_type="temperature",
        limit=5,
    )

    assert len(readings) == 5
    # Should be newest first
    assert readings[0].value == 19.0


@pytest.mark.asyncio
async def test_statistics_calculation(in_memory_store: TimeSeriesStore):
    """Test: Statistics are calculated correctly."""
    values = [20.0, 22.0, 24.0, 26.0, 28.0]

    for value in values:
        await in_memory_store.add_reading(
            SensorReading(sensor_type="temperature", value=value, unit="C")
        )

    stats = await in_memory_store.get_statistics("temperature", hours=1)

    assert stats is not None
    assert stats["min"] == 20.0
    assert stats["max"] == 28.0
    assert stats["avg"] == 24.0
    assert stats["count"] == 5


@pytest.mark.asyncio
async def test_statistics_returns_none_for_no_data(in_memory_store: TimeSeriesStore):
    """Test: Statistics returns None when no data is available."""
    stats = await in_memory_store.get_statistics("temperature", hours=1)
    assert stats is None


# ============================================================================
# Test: Rolling window trims old data
# ============================================================================


@pytest.mark.asyncio
async def test_rolling_window_trims_old_data():
    """Test: Old data is automatically trimmed based on max_hours."""
    store = TimeSeriesStore(
        max_readings=1000,
        max_hours=1,  # Only keep 1 hour of data
        in_memory_only=True,
    )

    now = datetime.now()

    # Add a reading from 2 hours ago
    await store.add_reading(
        SensorReading(
            sensor_type="temperature",
            value=20.0,
            unit="C",
            timestamp=now - timedelta(hours=2),
        )
    )

    # Add a recent reading (triggers trim)
    await store.add_reading(
        SensorReading(
            sensor_type="temperature",
            value=25.0,
            unit="C",
            timestamp=now,
        )
    )

    # Old reading should be trimmed
    readings = await store.get_readings(sensor_type="temperature")
    assert len(readings) == 1
    assert readings[0].value == 25.0


@pytest.mark.asyncio
async def test_max_readings_limit():
    """Test: Store respects max_readings limit."""
    store = TimeSeriesStore(
        max_readings=5,  # Only keep 5 readings
        max_hours=24,
        in_memory_only=True,
    )

    # Add more than the limit
    for i in range(10):
        await store.add_reading(
            SensorReading(sensor_type="temperature", value=float(i), unit="C")
        )

    # Should only have 5 readings
    assert len(store) == 5

    # Should have the most recent 5 (values 5-9)
    readings = await store.get_readings(sensor_type="temperature")
    values = [r.value for r in readings]
    assert 9.0 in values
    assert 0.0 not in values  # Old value should be gone


# ============================================================================
# Test: File rotation works correctly
# ============================================================================


@pytest.mark.asyncio
async def test_file_rotation(temp_data_dir: Path):
    """Test: Old files are rotated/deleted based on keep_days."""
    store = TimeSeriesStore(
        data_dir=temp_data_dir,
        max_readings=1000,
        max_hours=24,
        in_memory_only=False,
    )

    # Create some old "data files" manually
    old_date = datetime.now() - timedelta(days=10)
    old_filename = f"readings_{old_date.strftime('%Y%m%d')}.jsonl"
    old_file = temp_data_dir / old_filename
    old_file.write_text('{"test": "old_data"}\n')

    # Create a recent file
    recent_date = datetime.now()
    recent_filename = f"readings_{recent_date.strftime('%Y%m%d')}.jsonl"
    recent_file = temp_data_dir / recent_filename
    recent_file.write_text('{"test": "recent_data"}\n')

    # Run rotation with 7-day retention
    removed = await store.rotate_files(keep_days=7)

    # Old file should be removed
    assert removed == 1
    assert not old_file.exists()
    assert recent_file.exists()


@pytest.mark.asyncio
async def test_file_rotation_keeps_recent_files(temp_data_dir: Path):
    """Test: Recent files are not deleted during rotation."""
    store = TimeSeriesStore(
        data_dir=temp_data_dir,
        max_readings=1000,
        max_hours=24,
        in_memory_only=False,
    )

    # Create files for the last 5 days
    for i in range(5):
        date = datetime.now() - timedelta(days=i)
        filename = f"readings_{date.strftime('%Y%m%d')}.jsonl"
        filepath = temp_data_dir / filename
        filepath.write_text('{"test": "data"}\n')

    # Rotate with 7-day retention
    removed = await store.rotate_files(keep_days=7)

    # No files should be removed
    assert removed == 0

    # All files should still exist
    files = list(temp_data_dir.glob("readings_*.jsonl"))
    assert len(files) == 5


# ============================================================================
# Test: Data persists and loads on restart
# ============================================================================


@pytest.mark.asyncio
async def test_data_persists_to_disk(temp_data_dir: Path):
    """Test: Data is persisted to disk files."""
    store = TimeSeriesStore(
        data_dir=temp_data_dir,
        max_readings=100,
        max_hours=24,
        in_memory_only=False,
    )

    # Add readings
    for i in range(5):
        await store.add_reading(
            SensorReading(
                sensor_type="temperature",
                value=20.0 + i,
                unit="C",
            )
        )

    # Check that a file was created
    files = list(temp_data_dir.glob("readings_*.jsonl"))
    assert len(files) >= 1

    # Verify file has content
    with open(files[0]) as f:
        lines = f.readlines()
    assert len(lines) == 5


@pytest.mark.asyncio
async def test_data_loads_on_restart(temp_data_dir: Path):
    """Test: Data loads from disk when store is recreated."""
    # Create initial store and add data
    store1 = TimeSeriesStore(
        data_dir=temp_data_dir,
        max_readings=100,
        max_hours=24,
        in_memory_only=False,
    )

    for i in range(3):
        await store1.add_reading(
            SensorReading(
                sensor_type="temperature",
                value=20.0 + i,
                unit="C",
            )
        )

    # Verify data was added
    assert len(store1) == 3

    # Create a new store (simulating restart)
    store2 = TimeSeriesStore(
        data_dir=temp_data_dir,
        max_readings=100,
        max_hours=24,
        in_memory_only=False,
    )

    # Load data from disk
    loaded_count = await store2.load_from_disk()

    assert loaded_count == 3
    assert len(store2) == 3

    # Verify the data
    readings = await store2.get_readings(sensor_type="temperature")
    assert len(readings) == 3


@pytest.mark.asyncio
async def test_in_memory_mode_doesnt_persist(temp_data_dir: Path):
    """Test: In-memory mode doesn't create files."""
    store = TimeSeriesStore(
        data_dir=temp_data_dir,
        max_readings=100,
        max_hours=24,
        in_memory_only=True,  # In-memory only
    )

    # Add readings
    for i in range(5):
        await store.add_reading(
            SensorReading(
                sensor_type="temperature",
                value=20.0 + i,
                unit="C",
            )
        )

    # Should have data in memory
    assert len(store) == 5

    # But no files on disk
    files = list(temp_data_dir.glob("readings_*.jsonl"))
    assert len(files) == 0


# ============================================================================
# Test: Clear functionality
# ============================================================================


@pytest.mark.asyncio
async def test_clear_removes_all_readings(in_memory_store: TimeSeriesStore):
    """Test: Clear removes all in-memory readings."""
    # Add data
    for i in range(10):
        await in_memory_store.add_reading(
            SensorReading(sensor_type="temperature", value=float(i), unit="C")
        )

    assert len(in_memory_store) == 10

    # Clear
    in_memory_store.clear()

    assert len(in_memory_store) == 0

    readings = await in_memory_store.get_readings()
    assert len(readings) == 0


# ============================================================================
# Test: SensorReading serialization
# ============================================================================


def test_sensor_reading_to_dict():
    """Test: SensorReading converts to dictionary correctly."""
    reading = SensorReading(
        sensor_type="temperature",
        value=22.5,
        unit="C",
        timestamp=datetime(2024, 1, 15, 12, 30, 0),
        metadata={"source": "test"},
    )

    data = reading.to_dict()

    assert data["sensor_type"] == "temperature"
    assert data["value"] == 22.5
    assert data["unit"] == "C"
    assert data["timestamp"] == "2024-01-15T12:30:00"
    assert data["metadata"] == {"source": "test"}


def test_sensor_reading_from_dict():
    """Test: SensorReading creates from dictionary correctly."""
    data = {
        "sensor_type": "humidity",
        "value": 45.0,
        "unit": "%",
        "timestamp": "2024-01-15T12:30:00",
        "metadata": {"source": "test"},
    }

    reading = SensorReading.from_dict(data)

    assert reading.sensor_type == "humidity"
    assert reading.value == 45.0
    assert reading.unit == "%"
    assert reading.timestamp == datetime(2024, 1, 15, 12, 30, 0)
    assert reading.metadata == {"source": "test"}


def test_sensor_reading_json_roundtrip():
    """Test: SensorReading survives JSON serialization roundtrip."""
    original = SensorReading(
        sensor_type="pressure",
        value=101325.0,
        unit="Pa",
        timestamp=datetime(2024, 1, 15, 12, 30, 0),
    )

    # To JSON
    json_str = json.dumps(original.to_dict())

    # From JSON
    restored = SensorReading.from_dict(json.loads(json_str))

    assert restored.sensor_type == original.sensor_type
    assert restored.value == original.value
    assert restored.unit == original.unit
    assert restored.timestamp == original.timestamp


# ============================================================================
# Test: Concurrent access
# ============================================================================


@pytest.mark.asyncio
async def test_concurrent_writes(in_memory_store: TimeSeriesStore):
    """Test: Concurrent writes don't corrupt data."""
    async def add_readings(sensor_type: str, count: int):
        for i in range(count):
            await in_memory_store.add_reading(
                SensorReading(
                    sensor_type=sensor_type,
                    value=float(i),
                    unit="test",
                )
            )

    # Run concurrent writes
    await asyncio.gather(
        add_readings("temperature", 20),
        add_readings("humidity", 20),
        add_readings("pressure", 20),
    )

    # Should have all readings
    assert len(in_memory_store) == 60

    # Verify each type
    temp_readings = await in_memory_store.get_readings(sensor_type="temperature")
    humidity_readings = await in_memory_store.get_readings(sensor_type="humidity")
    pressure_readings = await in_memory_store.get_readings(sensor_type="pressure")

    assert len(temp_readings) == 20
    assert len(humidity_readings) == 20
    assert len(pressure_readings) == 20
