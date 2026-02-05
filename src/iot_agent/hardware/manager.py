"""
Sensor Manager for coordinating hardware communication.

This module provides a unified interface for reading sensor data from
various hardware sources (BLE, Serial, or Mock for testing).

Now supports dynamic sensor discovery through the SensorRegistry.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import TYPE_CHECKING, Any, Optional

import structlog

from iot_agent.hardware.base import AudioData, HardwareClient, SensorData
from iot_agent.hardware.sensor_registry import SensorRegistry, get_registry
from iot_agent.storage.timeseries import SensorReading

if TYPE_CHECKING:
    from iot_agent.config import Settings
    from iot_agent.storage.timeseries import TimeSeriesStore

logger = structlog.get_logger()


class MockHardwareClient(HardwareClient):
    """Mock hardware client for testing without real hardware."""

    def __init__(self, available_sensors: Optional[list[str]] = None) -> None:
        self._connected = False
        self._reading_count = 0
        # Default available sensors for mock (can be configured)
        self._available_sensors = available_sensors or [
            "temperature", "humidity", "pressure", "light", "proximity"
        ]

    async def connect(self) -> bool:
        """Simulate connection."""
        await asyncio.sleep(0.1)  # Simulate connection delay
        self._connected = True
        return True

    async def disconnect(self) -> None:
        """Simulate disconnection."""
        self._connected = False

    def is_connected(self) -> bool:
        """Check if connected."""
        return self._connected

    async def discover_sensors(self) -> dict[str, bool]:
        """Return mock sensor availability."""
        all_sensors = [
            "temperature", "humidity", "pressure", "light", "proximity",
            "accelerometer", "gyroscope", "magnetometer", "audio_level"
        ]
        return {
            sensor: sensor in self._available_sensors
            for sensor in all_sensors
        }

    async def read_sensors(self) -> SensorData:
        """Return simulated sensor data."""
        import random

        self._reading_count += 1

        # Generate realistic-looking sensor data with some variation
        base_temp = 22.0 + (self._reading_count % 100) * 0.01
        base_humidity = 45.0 + (self._reading_count % 50) * 0.1

        return SensorData(
            temperature=base_temp + random.uniform(-0.5, 0.5) if "temperature" in self._available_sensors else None,
            humidity=base_humidity + random.uniform(-2, 2) if "humidity" in self._available_sensors else None,
            pressure=101325 + random.randint(-100, 100) if "pressure" in self._available_sensors else None,
            light=random.uniform(100, 1000) if "light" in self._available_sensors else None,
            proximity=random.randint(0, 255) if "proximity" in self._available_sensors else None,
        )


class SensorOrchestrator:
    """
    High-level sensor orchestrator that handles hardware communication and data storage.

    This class coordinates between hardware clients and data storage, selecting
    the appropriate client based on settings.

    Supports multiple hardware backends:
    - BLE (Bluetooth Low Energy)
    - Serial (USB/UART)
    - Mock (for testing, only when USE_MOCK=true is explicitly set)

    When hardware fails to connect and USE_MOCK is not enabled, the orchestrator
    will remain in a disconnected state (is_connected returns False, read_sensors
    raises ConnectionError).

    Note: For lower-level sensor access with probing and caching capabilities,
    see the SensorManager class in sensors.py.
    """

    def __init__(
        self,
        settings: Settings,
        timeseries_store: TimeSeriesStore,
        registry: Optional[SensorRegistry] = None,
    ) -> None:
        """
        Initialize the sensor manager.

        Args:
            settings: Application settings
            timeseries_store: Store for persisting sensor readings
            registry: Optional SensorRegistry for dynamic discovery (uses global if None)
        """
        self.settings = settings
        self.timeseries_store = timeseries_store
        self._registry = registry or get_registry()
        self._client: HardwareClient | None = None
        self._connected = False
        self._last_reading: SensorData | None = None
        self._last_read_time: datetime | None = None
        self._polling_task: asyncio.Task | None = None
        self._polling_interval = 60.0  # seconds
        self._discovered_sensors: dict[str, bool] = {}

    @property
    def is_connected(self) -> bool:
        """Check if hardware is connected."""
        return self._connected

    async def connect(self) -> bool:
        """
        Connect to the configured hardware device.

        Returns:
            True if connection successful
        """
        try:
            # Check if mock mode is forced
            if getattr(self.settings, 'use_mock', False):
                await logger.ainfo("Using mock hardware (USE_MOCK=true)")
                self._client = MockHardwareClient()
                self._connected = await self._client.connect()
                return self._connected

            if self.settings.use_serial:
                # Use serial connection
                from iot_agent.hardware.serial_client import SerialClient

                self._client = SerialClient(
                    port=self.settings.serial_port,
                    baudrate=115200,
                )
            else:
                # Try BLE connection
                from iot_agent.hardware.ble import BLEClient

                self._client = BLEClient(
                    device_name=self.settings.ble_device_name,
                )

            self._connected = await self._client.connect()

            if self._connected:
                connection_details: dict[str, Any] = {}
                # Surface useful connection details in structlog (SerialClient logs may be suppressed).
                for attr in ("port", "baudrate", "device_name"):
                    if hasattr(self._client, attr):
                        try:
                            connection_details[attr] = getattr(self._client, attr)
                        except Exception:
                            pass
                await logger.ainfo(
                    "Connected to hardware",
                    client_type=type(self._client).__name__,
                    **connection_details,
                )
                # Discover available sensors
                await self._discover_sensors()
                # Start background polling
                self._start_polling()
            else:
                await logger.awarning(
                    "Failed to connect to hardware - no hardware available",
                    hint="Set USE_MOCK=true to use simulated sensors",
                )
                self._client = None
                self._connected = False

            return self._connected

        except ImportError as e:
            await logger.aerror(
                "Hardware client not available - missing dependencies",
                error=str(e),
                hint="Set USE_MOCK=true to use simulated sensors",
            )
            self._client = None
            self._connected = False
            return False

        except Exception as e:
            await logger.aerror(
                "Error connecting to hardware - connection failed",
                error=str(e),
                hint="Set USE_MOCK=true to use simulated sensors",
            )
            self._client = None
            self._connected = False
            return False

    async def disconnect(self) -> None:
        """Disconnect from the hardware device."""
        # Stop polling
        if self._polling_task:
            self._polling_task.cancel()
            try:
                await self._polling_task
            except asyncio.CancelledError:
                pass
            self._polling_task = None

        # Disconnect client
        if self._client:
            await self._client.disconnect()
            self._connected = False

    async def _discover_sensors(self) -> dict[str, bool]:
        """Discover available sensors from the connected hardware.

        Updates the internal registry with discovered sensor availability.

        Returns:
            Dictionary mapping sensor types to availability.
        """
        if not self._client:
            return {}

        try:
            # Use the registry to discover sensors from the client
            self._discovered_sensors = await self._registry.discover_from_client(
                self._client,
                force_refresh=True,
            )
            await logger.ainfo(
                "Discovered sensors",
                available=[k for k, v in self._discovered_sensors.items() if v],
                unavailable=[k for k, v in self._discovered_sensors.items() if not v],
            )
            return self._discovered_sensors
        except Exception as e:
            await logger.aerror(
                "Error discovering sensors",
                error=str(e),
            )
            return {}

    def _start_polling(self) -> None:
        """Start background polling task."""
        if self._polling_task is None or self._polling_task.done():
            self._polling_task = asyncio.create_task(self._polling_loop())

    async def _polling_loop(self) -> None:
        """Background loop that periodically reads and stores sensor data."""
        while True:
            try:
                await asyncio.sleep(self._polling_interval)
                await self._read_and_store()
            except asyncio.CancelledError:
                break
            except Exception as e:
                await logger.aerror(
                    "Error in polling loop",
                    error=str(e),
                )

    async def _read_and_store(self) -> SensorData | None:
        """Read sensors and store the data."""
        if not self._client or not self._connected:
            return None

        try:
            data = await self._client.read_sensors()
            self._last_reading = data
            self._last_read_time = datetime.now()

            # Store readings in time series
            await self._store_readings(data)

            return data

        except Exception as e:
            await logger.aerror(
                "Error reading sensors",
                error=str(e),
            )
            return None

    async def _store_readings(self, data: SensorData) -> None:
        """Store sensor readings in the time series store."""
        now = datetime.now()

        if data.temperature is not None:
            await self.timeseries_store.add_reading(
                SensorReading(
                    sensor_type="temperature",
                    value=data.temperature,
                    unit="C",
                    timestamp=now,
                )
            )

        if data.humidity is not None:
            await self.timeseries_store.add_reading(
                SensorReading(
                    sensor_type="humidity",
                    value=data.humidity,
                    unit="%",
                    timestamp=now,
                )
            )

        if data.pressure is not None:
            await self.timeseries_store.add_reading(
                SensorReading(
                    sensor_type="pressure",
                    value=data.pressure,
                    unit="Pa",
                    timestamp=now,
                )
            )

        if data.light is not None:
            await self.timeseries_store.add_reading(
                SensorReading(
                    sensor_type="light",
                    value=data.light,
                    unit="lux",
                    timestamp=now,
                )
            )

        if data.proximity is not None:
            await self.timeseries_store.add_reading(
                SensorReading(
                    sensor_type="proximity",
                    value=float(data.proximity),
                    unit="cm",
                    timestamp=now,
                )
            )

    async def read_sensors(self) -> SensorData:
        """
        Read current sensor values.

        Returns:
            SensorData with current readings

        Raises:
            ConnectionError: If no hardware is connected. This happens when:
                - Hardware failed to connect and USE_MOCK is not enabled
                - disconnect() was called
                - connect() was never called
        """
        if not self._client or not self._connected:
            raise ConnectionError(
                "No hardware connected. Check hardware connection or set USE_MOCK=true "
                "for simulated sensors."
            )

        data = await self._read_and_store()
        if data is None:
            raise ConnectionError("Failed to read sensors from hardware")

        return data

    async def get_status(self) -> dict[str, Any]:
        """
        Get the current status of the sensor manager.

        Returns:
            Dictionary with status information
        """
        client_type = type(self._client).__name__ if self._client else "None"
        is_mock = isinstance(self._client, MockHardwareClient)

        return {
            "connected": self._connected,
            "connection_info": f"{client_type} {'(Mock)' if is_mock else ''}".strip(),
            "last_update": (
                self._last_read_time.isoformat() if self._last_read_time else "Never"
            ),
            "active_sensors": self._count_active_sensors(),
            "polling_interval": self._polling_interval,
        }

    def _count_active_sensors(self) -> int:
        """Count the number of sensors with recent readings."""
        if not self._last_reading:
            return 0

        count = 0
        if self._last_reading.temperature is not None:
            count += 1
        if self._last_reading.humidity is not None:
            count += 1
        if self._last_reading.pressure is not None:
            count += 1
        if self._last_reading.light is not None:
            count += 1
        if self._last_reading.motion is not None:
            count += 1

        return count

    async def list_sensors(self) -> list[dict[str, Any]]:
        """
        List all available sensors with their status.

        Dynamically queries the hardware to discover available sensors,
        rather than returning a hardcoded list.

        Returns:
            List of sensor information dictionaries
        """
        # Re-discover sensors if we haven't already
        if not self._discovered_sensors and self._client:
            await self._discover_sensors()

        sensors = []

        # Get sensor info from the registry
        registry_info = self._registry.get_all_sensor_info()

        for sensor_data in registry_info.get("sensors", []):
            sensor_type = sensor_data["type"]
            capability = sensor_data.get("capabilities", {})

            sensor = {
                "name": sensor_type.replace("_", " ").title(),
                "type": sensor_type,
                "unit": capability.get("unit", ""),
                "active": sensor_data.get("available", False),
                "last_value": None,
                "description": capability.get("description", ""),
            }

            # Add last value from reading if available
            if self._last_reading:
                value = getattr(self._last_reading, sensor_type, None)
                if value is not None:
                    sensor["last_value"] = value

            # Include hardware advice for unavailable sensors
            if not sensor["active"] and "advice" in sensor_data:
                sensor["advice"] = sensor_data["advice"]

            sensors.append(sensor)

        return sensors

    async def get_sensor_info(self) -> dict[str, Any]:
        """
        Get comprehensive sensor information including availability.

        This is the primary method for the MCP/LLM tools to query sensors.

        Returns:
            Dictionary with sensors list and summary statistics.
        """
        # Re-discover sensors if we haven't already
        if not self._discovered_sensors and self._client:
            await self._discover_sensors()

        # Get full info from registry
        info = self._registry.get_all_sensor_info()

        # Add connection status
        client_type = type(self._client).__name__ if self._client else "None"
        is_mock = isinstance(self._client, MockHardwareClient)

        info["connection"] = {
            "connected": self._connected,
            "client_type": client_type,
            "is_mock": is_mock,
        }

        return info

    async def get_sensor_value(self, sensor_type: str) -> float | None:
        """
        Get the current value of a specific sensor.

        Args:
            sensor_type: The type of sensor (temperature, humidity, etc.)

        Returns:
            The current sensor value or None if not available
        """
        # First try to get from latest stored reading
        latest = await self.timeseries_store.get_latest(sensor_type)
        if latest:
            return latest.value

        # Fall back to last hardware reading
        if self._last_reading:
            return getattr(self._last_reading, sensor_type, None)

        # If no cached data, do a fresh read
        try:
            data = await self.read_sensors()
            return getattr(data, sensor_type, None)
        except Exception:
            return None

    async def capture_audio(self, duration_seconds: float) -> AudioData:
        """
        Capture raw audio from the Arduino PDM microphone.

        This method captures raw 16-bit PCM audio samples from the Arduino's
        PDM microphone. The audio can be used for analysis, transcription,
        or other audio processing tasks.

        IMPORTANT: This requires Arduino firmware that supports raw audio
        streaming. The default firmware only sends audio_level (dB).
        See the firmware documentation for enabling raw audio support.

        Args:
            duration_seconds: Duration of audio to capture (0.1 to 10 seconds).
                            BLE connections are limited to 5 seconds max.

        Returns:
            AudioData containing raw PCM samples with metadata.

        Raises:
            ConnectionError: If no hardware client is configured.
            NotImplementedError: If the Arduino firmware doesn't support
                               raw audio capture.
            ValueError: If duration is out of valid range.
        """
        if not self._client:
            raise ConnectionError("No hardware client configured")

        if not hasattr(self._client, 'capture_audio'):
            raise NotImplementedError(
                f"Hardware client {type(self._client).__name__} does not support audio capture"
            )

        await logger.ainfo(
            "Capturing audio",
            duration=duration_seconds,
            client=type(self._client).__name__,
        )

        try:
            audio_data = await self._client.capture_audio(duration_seconds)
            await logger.ainfo(
                "Audio capture complete",
                samples=audio_data.num_samples,
                duration=audio_data.duration_seconds,
            )
            return audio_data
        except NotImplementedError:
            # Re-raise with more context
            raise NotImplementedError(
                "Raw audio capture is not supported by the current Arduino firmware. "
                "The firmware needs to be updated to support the AUDIO command "
                "(serial) or AUDIO_CONTROL/AUDIO_STREAM characteristics (BLE). "
                "See the firmware documentation for instructions."
            )
        except Exception as e:
            await logger.aerror(
                "Audio capture failed",
                error=str(e),
            )
            raise
