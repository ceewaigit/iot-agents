"""Time-series storage for IoT sensor data.

This module provides an async-safe time-series storage system with:
- In-memory buffer using collections.deque
- Daily JSON file rotation
- Automatic compression of old files
- Archive cleanup
"""

import asyncio
import gzip
import json
import logging
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Deque, Dict, List, Optional, Union

import aiofiles
import aiofiles.os

from iot_agent.config import get_config, StorageConfig
from .models import SensorReading, SensorStats, SensorTrend

# Re-export SensorReading for backward compatibility
__all__ = ["TimeSeriesStore", "SensorReading", "SensorStats", "SensorTrend"]

logger = logging.getLogger(__name__)


class TimeSeriesStore:
    """Async-safe time-series storage for sensor readings.

    Features:
    - In-memory buffer with configurable max size
    - Auto-trim by time (configurable max_hours)
    - Daily JSON file rotation (sensor_data_YYYY-MM-DD.json)
    - Compression of old files to .json.gz
    - Archive cleanup (keeps max N files)
    - Thread-safe with asyncio.Lock
    - Loads recent data on startup

    Usage:
        store = TimeSeriesStore()
        await store.initialize()

        # Add readings
        reading = SensorReading(
            timestamp=datetime.now(timezone.utc),
            sensor_type="temperature",
            value=22.5,
            unit="celsius"
        )
        await store.add_reading(reading)

        # Query data
        last_10 = await store.get_last_n(10)
        recent = await store.get_since(hours=1.0)
        temp_data = await store.get_by_sensor("temperature", hours=24.0)
        stats = await store.get_stats("temperature", hours=24.0)
    """

    def __init__(
        self,
        config: Optional[StorageConfig] = None,
        *,
        # Backward-compatible parameters (from old time_series.py)
        data_dir: Optional[Path] = None,
        max_readings: Optional[int] = None,
        max_hours: Optional[Union[int, float]] = None,
        in_memory_only: bool = False,
    ):
        """Initialize the time-series store.

        Args:
            config: Storage configuration. If None, uses global config or builds from other params.
            data_dir: Directory for file persistence (backward-compat param)
            max_readings: Maximum readings to keep in memory (backward-compat param)
            max_hours: Maximum hours of data to retain (backward-compat param)
            in_memory_only: If True, disable file persistence (backward-compat param)
        """
        legacy_params_used = (
            config is None
            and (
                data_dir is not None
                or max_readings is not None
                or max_hours is not None
                or in_memory_only
            )
        )

        # Build config from backward-compatible parameters if no config provided
        if legacy_params_used:
            # Create a StorageConfig from the old-style parameters
            config = StorageConfig(
                data_dir=data_dir or Path("./data"),
                max_buffer_size=max_readings or 10000,
                max_hours=float(max_hours) if max_hours is not None else 24.0,
                auto_persist=not in_memory_only,
                # Old store persisted immediately; keep that behavior for the
                # backward-compatible constructor.
                persist_interval=1,
            )

        self._config = config or get_config().storage
        self._in_memory_only = in_memory_only
        # When callers use the old-style constructor args, also persist a
        # legacy JSONL file (readings_YYYYMMDD.jsonl) for compatibility/tests.
        self._legacy_jsonl = legacy_params_used and (not in_memory_only) and (data_dir is not None)
        self._buffer: Deque[SensorReading] = deque(maxlen=self._config.max_buffer_size)
        self._lock = asyncio.Lock()
        self._init_lock = asyncio.Lock()
        self._initialized = False
        self._pending_writes = 0
        self._current_date: Optional[str] = None

    @property
    def config(self) -> StorageConfig:
        """Get the storage configuration."""
        return self._config

    @property
    def buffer_size(self) -> int:
        """Get the current number of readings in the buffer."""
        return len(self._buffer)

    async def initialize(self) -> None:
        """Initialize the store and load recent data.

        Creates the data directory if it doesn't exist and loads
        recent readings from disk into the in-memory buffer.
        """
        async with self._init_lock:
            if self._initialized:
                return

            if self._in_memory_only:
                self._initialized = True
                logger.info("TimeSeriesStore initialized (in-memory only)")
                return

            # Ensure data directory exists
            self._config.data_dir.mkdir(parents=True, exist_ok=True)

            # Load recent data from disk
            await self._load_recent_data()

            self._initialized = True
            logger.info(
                f"TimeSeriesStore initialized with {len(self._buffer)} readings "
                f"from {self._config.data_dir}"
            )

    async def _load_recent_data(self) -> None:
        """Load recent data from JSON files into the buffer."""
        if self._in_memory_only:
            return

        data_dir = self._config.data_dir

        if not data_dir.exists():
            return

        # Find all data files (both .json and .json.gz)
        json_files = sorted(data_dir.glob("sensor_data_*.json"))
        gz_files = sorted(data_dir.glob("sensor_data_*.json.gz"))
        legacy_jsonl_files = sorted(data_dir.glob("readings_*.jsonl"))

        sensor_data_dates: set[str] = set()
        for filepath in json_files + gz_files:
            # sensor_data_YYYY-MM-DD(.json|.json.gz)
            name = filepath.name
            if name.startswith("sensor_data_"):
                # Strip prefix and suffixes
                date_part = name[len("sensor_data_"):]
                if date_part.endswith(".json.gz"):
                    date_part = date_part[:-len(".json.gz")]
                elif date_part.endswith(".json"):
                    date_part = date_part[:-len(".json")]
                sensor_data_dates.add(date_part)

        # Load from most recent files first, up to max_hours
        cutoff_time = datetime.now(timezone.utc) - timedelta(hours=self._config.max_hours)
        readings_loaded = 0

        # Process uncompressed files first (more recent)
        for filepath in reversed(json_files):
            try:
                readings = await self._load_json_file(filepath)
                for reading in readings:
                    reading.timestamp = self._to_utc(reading.timestamp)
                    if reading.timestamp >= cutoff_time:
                        self._buffer.append(reading)
                        readings_loaded += 1
            except Exception as e:
                logger.warning(f"Failed to load {filepath}: {e}")

        # Process compressed files if needed
        if readings_loaded < self._config.max_buffer_size:
            for filepath in reversed(gz_files):
                try:
                    readings = await self._load_gzip_file(filepath)
                    for reading in readings:
                        reading.timestamp = self._to_utc(reading.timestamp)
                        if reading.timestamp >= cutoff_time:
                            self._buffer.append(reading)
                            readings_loaded += 1
                except Exception as e:
                    logger.warning(f"Failed to load {filepath}: {e}")

        # Load from legacy JSONL files (readings_YYYYMMDD.jsonl) if needed.
        # These files may exist in older versions/tests. Avoid double-loading
        # dates that already have sensor_data_YYYY-MM-DD persisted files.
        if legacy_jsonl_files and readings_loaded < self._config.max_buffer_size:
            for filepath in reversed(legacy_jsonl_files):
                try:
                    date_str = filepath.stem.replace("readings_", "")  # YYYYMMDD
                    if len(date_str) == 8 and date_str.isdigit():
                        iso_date = f"{date_str[0:4]}-{date_str[4:6]}-{date_str[6:8]}"
                        if iso_date in sensor_data_dates:
                            continue

                    async with aiofiles.open(filepath, "r", encoding="utf-8") as f:
                        async for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                data = json.loads(line)
                                reading = SensorReading.from_dict(data)
                            except Exception:
                                continue

                            reading.timestamp = self._to_utc(reading.timestamp)
                            if reading.timestamp >= cutoff_time:
                                self._buffer.append(reading)
                                readings_loaded += 1
                                if readings_loaded >= self._config.max_buffer_size:
                                    break
                except Exception as e:
                    logger.warning(f"Failed to load {filepath}: {e}")

        # Sort buffer by timestamp
        sorted_readings = sorted(self._buffer, key=lambda r: r.timestamp)
        self._buffer.clear()
        for reading in sorted_readings:
            self._buffer.append(reading)

    async def _load_json_file(self, filepath: Path) -> List[SensorReading]:
        """Load readings from a JSON file."""
        async with aiofiles.open(filepath, "r") as f:
            content = await f.read()
            data = json.loads(content)
            return [SensorReading.from_dict(r) for r in data.get("readings", [])]

    async def _load_gzip_file(self, filepath: Path) -> List[SensorReading]:
        """Load readings from a gzipped JSON file."""
        # aiofiles doesn't support gzip directly, so we use run_in_executor
        loop = asyncio.get_event_loop()

        def load_sync():
            with gzip.open(filepath, "rt", encoding="utf-8") as f:
                data = json.load(f)
                return [SensorReading.from_dict(r) for r in data.get("readings", [])]

        return await loop.run_in_executor(None, load_sync)

    async def add_reading(self, reading: SensorReading) -> None:
        """Add a sensor reading to the store.

        Args:
            reading: The sensor reading to add

        The reading is added to the in-memory buffer and persisted
        to disk based on the persist_interval configuration.
        """
        reading.timestamp = self._to_utc(reading.timestamp)
        if not self._initialized:
            await self.initialize()
        async with self._lock:
            # Add to buffer
            self._buffer.append(reading)
            self._pending_writes += 1

            # Auto-trim old readings
            await self._trim_old_readings()

            # Check for date rotation
            current_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            if self._current_date is not None and self._current_date != current_date:
                # Date changed - rotate files
                await self._rotate_files()
            self._current_date = current_date

            # Persist if configured and interval reached
            if self._config.auto_persist and self._pending_writes >= self._config.persist_interval:
                await self._persist_to_disk()
                self._pending_writes = 0

            # Legacy JSONL persistence for backward compatibility
            if self._legacy_jsonl and self._config.auto_persist and not self._in_memory_only:
                await self._append_legacy_jsonl(reading)

    async def add_readings(self, readings: List[SensorReading]) -> None:
        """Add multiple sensor readings to the store.

        Args:
            readings: List of sensor readings to add
        """
        for reading in readings:
            await self.add_reading(reading)

    async def _append_legacy_jsonl(self, reading: SensorReading) -> None:
        """Append a reading to the legacy JSONL daily file.

        Legacy format: readings_YYYYMMDD.jsonl, one JSON dict per line.
        """
        data_dir = self._config.data_dir
        data_dir.mkdir(parents=True, exist_ok=True)
        filename = data_dir / f"readings_{datetime.now(timezone.utc).strftime('%Y%m%d')}.jsonl"

        try:
            async with aiofiles.open(filename, "a", encoding="utf-8") as f:
                await f.write(json.dumps(reading.to_dict()) + "\n")
        except Exception as e:
            logger.warning(f"Failed to append legacy JSONL reading: {e}")

    async def _trim_old_readings(self) -> None:
        """Remove readings older than max_hours from the buffer."""
        if not self._buffer:
            return

        cutoff_time = datetime.now(timezone.utc) - timedelta(hours=self._config.max_hours)

        # Remove old readings from the front of the deque
        while self._buffer and self._buffer[0].timestamp < cutoff_time:
            self._buffer.popleft()

    async def get_last_n(self, n: int) -> List[SensorReading]:
        """Get the last N readings from the buffer.

        Args:
            n: Number of readings to return

        Returns:
            List of the most recent N readings, ordered oldest to newest
        """
        if not self._initialized:
            await self.initialize()
        async with self._lock:
            # Get last N items from deque
            readings = list(self._buffer)[-n:]
            return readings

    async def get_since(self, hours: float) -> List[SensorReading]:
        """Get all readings from the last N hours.

        Args:
            hours: Number of hours to look back

        Returns:
            List of readings from the specified time window
        """
        if not self._initialized:
            await self.initialize()
        async with self._lock:
            cutoff_time = datetime.now(timezone.utc) - timedelta(hours=hours)
            return [r for r in self._buffer if r.timestamp >= cutoff_time]

    async def get_by_sensor(self, sensor_type: str, hours: float) -> List[SensorReading]:
        """Get readings for a specific sensor type from the last N hours.

        Args:
            sensor_type: Type of sensor to filter by
            hours: Number of hours to look back

        Returns:
            List of readings for the specified sensor type
        """
        if not self._initialized:
            await self.initialize()
        async with self._lock:
            cutoff_time = datetime.now(timezone.utc) - timedelta(hours=hours)
            return [
                r for r in self._buffer
                if r.sensor_type == sensor_type and r.timestamp >= cutoff_time
            ]

    async def get_stats(self, sensor_type: str, hours: float) -> SensorStats:
        """Calculate statistics for a sensor type over the specified time window.

        Args:
            sensor_type: Type of sensor to calculate stats for
            hours: Number of hours to look back

        Returns:
            SensorStats object with min, max, avg, count
        """
        readings = await self.get_by_sensor(sensor_type, hours)

        if not readings:
            return SensorStats(
                sensor_type=sensor_type,
                count=0,
                min_value=None,
                max_value=None,
                avg_value=None,
            )

        # Check if single-axis or multi-axis
        first_value = readings[0].value

        if isinstance(first_value, dict):
            # Multi-axis sensor
            return self._calculate_multiaxis_stats(sensor_type, readings)
        else:
            # Single-axis sensor
            return self._calculate_singleaxis_stats(sensor_type, readings)

    def _calculate_singleaxis_stats(
        self, sensor_type: str, readings: List[SensorReading]
    ) -> SensorStats:
        """Calculate stats for a single-axis sensor."""
        values = [float(r.value) for r in readings if isinstance(r.value, (int, float))]

        if not values:
            return SensorStats(
                sensor_type=sensor_type,
                count=0,
                min_value=None,
                max_value=None,
                avg_value=None,
            )

        return SensorStats(
            sensor_type=sensor_type,
            count=len(values),
            min_value=min(values),
            max_value=max(values),
            avg_value=sum(values) / len(values),
            first_timestamp=readings[0].timestamp,
            last_timestamp=readings[-1].timestamp,
        )

    def _calculate_multiaxis_stats(
        self, sensor_type: str, readings: List[SensorReading]
    ) -> SensorStats:
        """Calculate stats for a multi-axis sensor."""
        # Collect values by axis
        axis_values: Dict[str, List[float]] = {}

        for reading in readings:
            if isinstance(reading.value, dict):
                for axis, val in reading.value.items():
                    if isinstance(val, (int, float)):
                        if axis not in axis_values:
                            axis_values[axis] = []
                        axis_values[axis].append(float(val))

        if not axis_values:
            return SensorStats(
                sensor_type=sensor_type,
                count=0,
                min_value=None,
                max_value=None,
                avg_value=None,
            )

        # Calculate stats per axis
        min_values = {axis: min(vals) for axis, vals in axis_values.items()}
        max_values = {axis: max(vals) for axis, vals in axis_values.items()}
        avg_values = {axis: sum(vals) / len(vals) for axis, vals in axis_values.items()}

        return SensorStats(
            sensor_type=sensor_type,
            count=len(readings),
            min_value=min_values,
            max_value=max_values,
            avg_value=avg_values,
            first_timestamp=readings[0].timestamp,
            last_timestamp=readings[-1].timestamp,
        )

    async def get_trend(
        self,
        sensor_type: str,
        hours: float,
        stability_threshold: float = 0.05,
    ) -> "SensorTrend":
        """Calculate trend analysis for a sensor over the specified time window.

        Args:
            sensor_type: Type of sensor to analyze
            hours: Number of hours to look back
            stability_threshold: Threshold for considering values stable (as fraction)

        Returns:
            SensorTrend object with direction, rate, and confidence
        """
        readings = await self.get_by_sensor(sensor_type, hours)

        if len(readings) < 2:
            return SensorTrend(
                sensor_type=sensor_type,
                direction="unknown",
                rate_of_change=None,
                confidence=0.0,
                period_hours=hours,
            )

        first_value = readings[0].value
        last_value = readings[-1].value

        # Calculate time span in hours
        time_span = (readings[-1].timestamp - readings[0].timestamp).total_seconds() / 3600
        if time_span < 0.001:
            time_span = 0.001

        # Handle multi-axis sensors (dict values like accelerometer)
        if isinstance(first_value, dict):
            return self._calculate_multiaxis_trend(
                sensor_type, readings, time_span, stability_threshold, hours
            )
        else:
            return self._calculate_singleaxis_trend(
                sensor_type, readings, time_span, stability_threshold, hours
            )

    def _calculate_singleaxis_trend(
        self,
        sensor_type: str,
        readings: list,
        time_span: float,
        stability_threshold: float,
        hours: float,
    ) -> "SensorTrend":
        """Calculate trend for single-axis sensor (temperature, humidity)."""
        values = [float(r.value) for r in readings if isinstance(r.value, (int, float))]

        if len(values) < 2:
            return SensorTrend(
                sensor_type=sensor_type,
                direction="unknown",
                rate_of_change=None,
                confidence=0.0,
                period_hours=hours,
            )

        first_val = values[0]
        last_val = values[-1]

        change = last_val - first_val
        rate_per_hour = change / time_span

        # Determine direction
        avg_val = sum(values) / len(values)
        relative_change = abs(change) / abs(avg_val) if avg_val != 0 else 0

        if relative_change < stability_threshold:
            direction = "stable"
        elif change > 0:
            direction = "rising"
        else:
            direction = "falling"

        # Calculate confidence (how consistent is the trend)
        consistent_count = 0
        for i in range(1, len(values)):
            step_change = values[i] - values[i-1]
            if direction == "stable":
                consistent_count += 1
            elif (direction == "rising" and step_change >= 0) or \
                 (direction == "falling" and step_change <= 0):
                consistent_count += 1

        confidence = consistent_count / (len(values) - 1) if len(values) > 1 else 0

        return SensorTrend(
            sensor_type=sensor_type,
            direction=direction,
            rate_of_change=round(rate_per_hour, 4),
            confidence=confidence,
            period_hours=hours,
            first_value=first_val,
            last_value=last_val,
        )

    def _calculate_multiaxis_trend(
        self,
        sensor_type: str,
        readings: list,
        time_span: float,
        stability_threshold: float,
        hours: float,
    ) -> "SensorTrend":
        """Calculate trend for multi-axis sensor (accelerometer, gyroscope, magnetometer)."""
        # Collect values by axis
        axis_values: dict[str, list[float]] = {}

        for reading in readings:
            if isinstance(reading.value, dict):
                for axis, val in reading.value.items():
                    if isinstance(val, (int, float)):
                        if axis not in axis_values:
                            axis_values[axis] = []
                        axis_values[axis].append(float(val))

        if not axis_values:
            return SensorTrend(
                sensor_type=sensor_type,
                direction="unknown",
                rate_of_change=None,
                confidence=0.0,
                period_hours=hours,
            )

        axis_directions = {}
        axis_rates = {}
        axis_confidences = []
        first_values = {}
        last_values = {}

        for axis, values in axis_values.items():
            if len(values) < 2:
                continue

            first_val = values[0]
            last_val = values[-1]
            first_values[axis] = first_val
            last_values[axis] = last_val

            change = last_val - first_val
            rate_per_hour = change / time_span
            axis_rates[axis] = round(rate_per_hour, 4)

            avg_val = sum(values) / len(values)
            relative_change = abs(change) / abs(avg_val) if avg_val != 0 else 0

            if relative_change < stability_threshold:
                axis_directions[axis] = "stable"
            elif change > 0:
                axis_directions[axis] = "rising"
            else:
                axis_directions[axis] = "falling"

            # Calculate confidence for this axis
            consistent = sum(
                1 for i in range(1, len(values))
                if (axis_directions[axis] == "stable") or
                   (axis_directions[axis] == "rising" and values[i] >= values[i-1]) or
                   (axis_directions[axis] == "falling" and values[i] <= values[i-1])
            )
            axis_confidences.append(consistent / (len(values) - 1) if len(values) > 1 else 0)

        # Overall direction (majority vote)
        direction_counts = {}
        for d in axis_directions.values():
            direction_counts[d] = direction_counts.get(d, 0) + 1

        if direction_counts:
            overall_direction = max(direction_counts, key=direction_counts.get)
            if direction_counts.get(overall_direction, 0) <= len(axis_directions) / 2:
                overall_direction = "mixed"
        else:
            overall_direction = "unknown"

        avg_confidence = sum(axis_confidences) / len(axis_confidences) if axis_confidences else 0

        return SensorTrend(
            sensor_type=sensor_type,
            direction=overall_direction,
            rate_of_change=axis_rates,
            confidence=avg_confidence,
            period_hours=hours,
            first_value=first_values,
            last_value=last_values,
        )

    async def _persist_to_disk(self) -> None:
        """Persist current buffer to disk."""
        if not self._buffer:
            return

        current_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        filename = f"sensor_data_{current_date}.json"
        filepath = self._config.data_dir / filename

        # Build the JSON structure
        data = {
            "metadata": {
                "device_id": self._config.device_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "count": len(self._buffer),
            },
            "readings": [r.to_dict() for r in self._buffer],
        }

        # Write to file
        json_content = json.dumps(data, indent=2)
        async with aiofiles.open(filepath, "w") as f:
            await f.write(json_content)

        logger.debug(f"Persisted {len(self._buffer)} readings to {filepath}")

    async def _rotate_files(self) -> None:
        """Rotate files when the date changes.

        Compresses the previous day's file and cleans up old archives.
        """
        data_dir = self._config.data_dir

        # Find JSON files that aren't from today
        current_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        for json_file in data_dir.glob("sensor_data_*.json"):
            # Extract date from filename
            filename = json_file.stem  # sensor_data_YYYY-MM-DD
            file_date = filename.replace("sensor_data_", "")

            if file_date != current_date:
                # Compress this file
                await self._compress_file(json_file)

        # Clean up old archives
        await self._cleanup_archives()

    async def _compress_file(self, filepath: Path) -> None:
        """Compress a JSON file to .json.gz and remove the original."""
        gz_path = filepath.with_suffix(".json.gz")

        loop = asyncio.get_event_loop()

        def compress_sync():
            with open(filepath, "rb") as f_in:
                with gzip.open(gz_path, "wb") as f_out:
                    f_out.write(f_in.read())
            filepath.unlink()  # Remove original

        try:
            await loop.run_in_executor(None, compress_sync)
            logger.info(f"Compressed {filepath} to {gz_path}")
        except Exception as e:
            logger.error(f"Failed to compress {filepath}: {e}")

    async def _cleanup_archives(self) -> None:
        """Remove old archive files beyond max_archive_files."""
        data_dir = self._config.data_dir

        # Get all archive files sorted by date (oldest first)
        archives = sorted(data_dir.glob("sensor_data_*.json.gz"))

        # Remove oldest files if we have too many
        while len(archives) > self._config.max_archive_files:
            oldest = archives.pop(0)
            try:
                oldest.unlink()
                logger.info(f"Removed old archive: {oldest}")
            except Exception as e:
                logger.error(f"Failed to remove {oldest}: {e}")

    async def flush(self) -> None:
        """Force persist all pending data to disk."""
        async with self._lock:
            if self._buffer:
                await self._persist_to_disk()
                self._pending_writes = 0

    def clear(self) -> None:
        """Clear all data from the in-memory buffer.

        Note: This does not delete persisted files.
        """
        self._buffer.clear()
        self._pending_writes = 0

    async def get_all(self) -> List[SensorReading]:
        """Get all readings currently in the buffer.

        Returns:
            List of all readings in the buffer
        """
        if not self._initialized:
            await self.initialize()
        async with self._lock:
            return list(self._buffer)

    async def get_sensor_types(self) -> List[str]:
        """Get a list of unique sensor types in the buffer.

        Returns:
            List of unique sensor type names
        """
        if not self._initialized:
            await self.initialize()
        async with self._lock:
            return list(set(r.sensor_type for r in self._buffer))

    def __len__(self) -> int:
        """Return the number of readings in the buffer."""
        return len(self._buffer)

    async def __aenter__(self) -> "TimeSeriesStore":
        """Async context manager entry."""
        await self.initialize()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit - flush pending data."""
        await self.flush()

    def get_readings_in_range(
        self,
        sensor: str,
        start: datetime,
        end: datetime
    ) -> List[SensorReading]:
        """
        Get all readings for sensor in time range.
        Combines memory buffer + daily files.

        Args:
            sensor: The sensor type to filter by (e.g., 'temperature')
            start: Start of the time range (inclusive)
            end: End of the time range (inclusive)

        Returns:
            List of SensorReading objects in the specified range, sorted by timestamp
        """
        start = self._to_utc(start)
        end = self._to_utc(end)

        # First, collect from in-memory buffer
        readings = [
            r for r in self._buffer
            if r.sensor_type == sensor and start <= r.timestamp <= end
        ]

        # Load from daily files if the time range extends beyond buffer
        # Check if we need to load from persisted files
        buffer_min_time = min((r.timestamp for r in self._buffer), default=None)

        if buffer_min_time is None or start < buffer_min_time:
            # Need to check persisted files
            persisted_readings = self._load_readings_from_files(sensor, start, end)
            # Merge with buffer readings, avoiding duplicates by timestamp
            buffer_timestamps = {r.timestamp for r in readings}
            for r in persisted_readings:
                if r.timestamp not in buffer_timestamps:
                    readings.append(r)

        # Sort by timestamp
        readings.sort(key=lambda r: r.timestamp)
        return readings

    def _load_readings_from_files(
        self,
        sensor: str,
        start: datetime,
        end: datetime
    ) -> List[SensorReading]:
        """
        Load readings from persisted daily files within the time range.

        Args:
            sensor: The sensor type to filter by
            start: Start of the time range
            end: End of the time range

        Returns:
            List of SensorReading objects from files
        """
        readings = []
        data_dir = self._config.data_dir

        if not data_dir.exists():
            return readings

        # Generate date range to check
        current_date = start.date()
        end_date = end.date()

        while current_date <= end_date:
            date_str = current_date.strftime("%Y-%m-%d")

            # Check both uncompressed and compressed files
            json_file = data_dir / f"sensor_data_{date_str}.json"
            gz_file = data_dir / f"sensor_data_{date_str}.json.gz"

            for filepath in [json_file, gz_file]:
                if filepath.exists():
                    try:
                        file_readings = self._load_file_sync(filepath)
                        for r in file_readings:
                            r.timestamp = self._to_utc(r.timestamp)
                            if r.sensor_type == sensor and start <= r.timestamp <= end:
                                readings.append(r)
                    except Exception as e:
                        logger.warning(f"Failed to load {filepath}: {e}")

            current_date += timedelta(days=1)

        return readings

    def _load_file_sync(self, filepath: Path) -> List[SensorReading]:
        """
        Synchronously load readings from a JSON or gzip file.

        Args:
            filepath: Path to the file

        Returns:
            List of SensorReading objects
        """
        if filepath.suffix == ".gz":
            with gzip.open(filepath, "rt", encoding="utf-8") as f:
                data = json.load(f)
        else:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)

        readings = [SensorReading.from_dict(r) for r in data.get("readings", [])]
        for r in readings:
            r.timestamp = self._to_utc(r.timestamp)
        return readings

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        """Normalize a datetime to timezone-aware UTC.

        - If naive, interpret as local time.
        - If aware, convert to UTC.
        """
        if dt.tzinfo is None:
            local_tz = datetime.now().astimezone().tzinfo or timezone.utc
            return dt.replace(tzinfo=local_tz).astimezone(timezone.utc)
        return dt.astimezone(timezone.utc)

    async def iterate(
        self,
        sensor: str,
        start: datetime,
        end: datetime,
        batch_size: int = 100
    ) -> AsyncIterator[SensorReading]:
        """
        Async iterator over sensor readings in time range.
        Yields readings in batches for memory efficiency.
        Combines in-memory buffer with persisted daily files.

        Args:
            sensor: The sensor type to iterate over (e.g., 'temperature')
            start: Start of the time range (inclusive)
            end: End of the time range (inclusive)
            batch_size: Number of readings to yield per batch for memory efficiency

        Yields:
            SensorReading objects in chronological order
        """
        if not self._initialized:
            await self.initialize()

        # Get all readings in range (combines buffer + files)
        all_readings = self.get_readings_in_range(sensor, start, end)

        # Yield readings one by one (batching is handled internally for efficiency)
        batch = []
        for reading in all_readings:
            batch.append(reading)
            if len(batch) >= batch_size:
                for r in batch:
                    yield r
                batch = []
                # Allow other tasks to run between batches
                await asyncio.sleep(0)

        # Yield remaining readings
        for r in batch:
            yield r

    def aggregate(
        self,
        sensor: str,
        start: datetime,
        end: datetime,
        func: Callable[[List[SensorReading]], Any]
    ) -> Any:
        """
        Apply aggregation function to readings in range.
        func receives list of readings, returns aggregated result.

        Args:
            sensor: The sensor type to aggregate (e.g., 'temperature')
            start: Start of the time range (inclusive)
            end: End of the time range (inclusive)
            func: Aggregation function that takes a list of SensorReading objects
                  and returns any aggregated result.
                  Example: lambda r: sum(x.value for x in r)/len(r) for average

        Returns:
            The result of applying func to the readings in range.
            Returns None if no readings are found.

        Example:
            # Calculate average temperature
            avg = store.aggregate(
                "temperature",
                start,
                end,
                lambda r: sum(x.value for x in r)/len(r) if r else None
            )

            # Find max value
            max_val = store.aggregate(
                "temperature",
                start,
                end,
                lambda r: max(x.value for x in r) if r else None
            )
        """
        readings = self.get_readings_in_range(sensor, start, end)

        if not readings:
            return None

        return func(readings)

    # =========================================================================
    # Backward-compatible methods (from old time_series.py implementation)
    # =========================================================================

    async def get_readings(
        self,
        sensor_type: Optional[str] = None,
        since: Optional[datetime] = None,
        limit: Optional[int] = None,
    ) -> List[SensorReading]:
        """Get readings with optional filters (backward-compatible method).

        Args:
            sensor_type: Filter by sensor type
            since: Only readings after this time
            limit: Maximum number of readings to return

        Returns:
            List of matching readings, newest first
        """
        if not self._initialized:
            await self.initialize()
        async with self._lock:
            readings = list(self._buffer)

        # Apply filters
        if sensor_type:
            readings = [r for r in readings if r.sensor_type == sensor_type]

        if since:
            # Ensure since is timezone-aware
            if since.tzinfo is None:
                local_tz = datetime.now().astimezone().tzinfo or timezone.utc
                since = since.replace(tzinfo=local_tz).astimezone(timezone.utc)
            readings = [r for r in readings if r.timestamp >= since]

        # Sort newest first
        readings.sort(key=lambda r: r.timestamp, reverse=True)

        if limit:
            readings = readings[:limit]

        return readings

    async def get_latest(self, sensor_type: str) -> Optional[SensorReading]:
        """Get the most recent reading for a sensor type (backward-compatible method).

        Args:
            sensor_type: The sensor type to get the latest reading for

        Returns:
            The most recent SensorReading, or None if no readings exist
        """
        readings = await self.get_readings(sensor_type=sensor_type, limit=1)
        return readings[0] if readings else None

    async def get_statistics(
        self,
        sensor_type: str,
        hours: int = 1,
    ) -> Optional[Dict[str, float]]:
        """Get statistics for a sensor type over a time period (backward-compatible method).

        Args:
            sensor_type: The sensor type to analyze
            hours: Number of hours to look back

        Returns:
            Dictionary with min, max, avg, count, or None if no data
        """
        since = datetime.now(timezone.utc) - timedelta(hours=hours)
        readings = await self.get_readings(sensor_type=sensor_type, since=since)

        if not readings:
            return None

        # Handle both single-value and dict values
        values = []
        for r in readings:
            if isinstance(r.value, (int, float)):
                values.append(float(r.value))
            # Skip dict values (multi-axis sensors) for simple statistics

        if not values:
            return None

        return {
            "min": min(values),
            "max": max(values),
            "avg": sum(values) / len(values),
            "count": len(values),
        }

    async def load_from_disk(self) -> int:
        """Load readings from disk files (backward-compatible method).

        Returns:
            Number of readings loaded
        """
        if self._in_memory_only:
            return 0

        initial_count = len(self._buffer)
        await self.initialize()
        return len(self._buffer) - initial_count

    async def rotate_files(self, keep_days: int = 7) -> int:
        """Remove old data files (backward-compatible method).

        Args:
            keep_days: Number of days of files to keep

        Returns:
            Number of files removed
        """
        if self._in_memory_only:
            return 0

        data_dir = self._config.data_dir
        if not data_dir.exists():
            return 0

        cutoff = datetime.now(timezone.utc) - timedelta(days=keep_days)
        removed = 0

        # Check both .json and .json.gz files
        for pattern in ["sensor_data_*.json", "sensor_data_*.json.gz", "readings_*.jsonl"]:
            for filepath in data_dir.glob(pattern):
                try:
                    # Extract date from filename
                    filename = filepath.stem
                    if filename.endswith(".json"):  # Handle .json.gz case
                        filename = filename[:-5]

                    if filename.startswith("sensor_data_"):
                        date_str = filename.replace("sensor_data_", "")
                        file_date = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                    elif filename.startswith("readings_"):
                        date_str = filename.replace("readings_", "")
                        file_date = datetime.strptime(date_str, "%Y%m%d").replace(tzinfo=timezone.utc)
                    else:
                        continue

                    if file_date < cutoff:
                        filepath.unlink()
                        removed += 1
                        logger.info(f"Removed old data file: {filepath}")
                except (ValueError, IndexError) as e:
                    logger.warning(f"Could not parse date from {filepath}: {e}")
                    continue

        return removed
