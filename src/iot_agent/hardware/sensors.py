"""Sensor abstraction layer for IoT Agent."""

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Optional, Protocol, Union, runtime_checkable

logger = logging.getLogger(__name__)

# BMM150 Magnetometer error detection constants
MAGNETOMETER_ERROR_VALUE = -32768.0
MAGNETOMETER_RANGE = (-4900, 4900)  # Valid range in microtesla (μT)


class SensorType(str, Enum):
    """Enumeration of available sensor types."""
    TEMPERATURE = "temperature"
    HUMIDITY = "humidity"
    ACCELEROMETER = "accelerometer"
    GYROSCOPE = "gyroscope"
    MAGNETOMETER = "magnetometer"
    AUDIO_LEVEL = "audio_level"


class SensorUnit(str, Enum):
    """Units for sensor readings."""
    CELSIUS = "C"
    FAHRENHEIT = "F"
    PERCENT = "%"
    G_FORCE = "g"
    DEGREES_PER_SEC = "deg/s"
    MICROTESLA = "uT"
    AUDIO_LEVEL = "level"


class SensorErrorCode(str, Enum):
    """Error codes for sensor operations."""
    NOT_CONNECTED = "not_connected"
    NOT_AVAILABLE = "not_available"
    READ_ERROR = "read_error"
    OUT_OF_RANGE = "out_of_range"
    TIMEOUT = "timeout"


class SensorError(Exception):
    """User-friendly exception for sensor operations with troubleshooting steps."""

    TROUBLESHOOTING = {
        SensorErrorCode.NOT_CONNECTED: [
            "Check that your Arduino/device is powered on",
            "Verify the USB cable is connected (for Serial) or BLE is enabled",
            "Try restarting the device",
        ],
        SensorErrorCode.NOT_AVAILABLE: [
            "This sensor may not be present on your hardware",
            "Consider upgrading to Arduino Nano 33 BLE Sense Rev2 for all sensors",
        ],
        SensorErrorCode.READ_ERROR: [
            "The sensor returned invalid data",
            "Try power cycling your device",
            "Check sensor wiring if using external sensors",
        ],
        SensorErrorCode.OUT_OF_RANGE: [
            "The sensor reading is outside expected range",
            "This may indicate sensor malfunction or extreme conditions",
        ],
        SensorErrorCode.TIMEOUT: [
            "The sensor did not respond in time",
            "Check device connection and try again",
        ],
    }

    def __init__(self, code: SensorErrorCode, sensor_type: str = None, message: str = None, **context):
        self.code = code
        self.sensor_type = sensor_type
        self.context = context
        self._message = message or self._generate_message()
        super().__init__(self._message)

    def _generate_message(self) -> str:
        base = {
            SensorErrorCode.NOT_CONNECTED: "Device not connected",
            SensorErrorCode.NOT_AVAILABLE: f"Sensor '{self.sensor_type}' is not available",
            SensorErrorCode.READ_ERROR: f"Failed to read {self.sensor_type} sensor",
            SensorErrorCode.OUT_OF_RANGE: f"Sensor {self.sensor_type} reading out of range",
            SensorErrorCode.TIMEOUT: f"Timeout reading {self.sensor_type} sensor",
        }
        return base.get(self.code, str(self.code))

    def get_troubleshooting_steps(self) -> list[str]:
        return self.TROUBLESHOOTING.get(self.code, [])

    def to_dict(self) -> dict:
        return {
            "error": self.code.value,
            "sensor_type": self.sensor_type,
            "message": str(self),
            "troubleshooting": self.get_troubleshooting_steps(),
        }


@dataclass
class SensorReading:
    """Represents a single sensor reading with metadata.

    Attributes:
        sensor_type: Type of sensor that produced this reading.
        value: The sensor value (float for scalar, dict for vector).
        unit: Unit of measurement.
        timestamp: When the reading was taken.
        device_id: Optional identifier for the source device.
        metadata: Additional metadata about the reading.
    """
    sensor_type: SensorType
    value: Union[float, dict[str, float]]
    unit: SensorUnit
    timestamp: datetime = field(default_factory=datetime.now)
    device_id: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert reading to dictionary format.

        Returns:
            Dictionary representation of the reading.
        """
        return {
            'sensor_type': self.sensor_type.value,
            'value': self.value,
            'unit': self.unit.value,
            'timestamp': self.timestamp.isoformat(),
            'device_id': self.device_id,
            'metadata': self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SensorReading":
        """Create a SensorReading from a dictionary.

        Args:
            data: Dictionary with reading data.

        Returns:
            SensorReading instance.
        """
        return cls(
            sensor_type=SensorType(data['sensor_type']),
            value=data['value'],
            unit=SensorUnit(data['unit']),
            timestamp=datetime.fromisoformat(data['timestamp']),
            device_id=data.get('device_id'),
            metadata=data.get('metadata', {}),
        )


@runtime_checkable
class HardwareClient(Protocol):
    """Protocol defining the interface for hardware clients.

    Both BLEClient and SerialClient implement this protocol,
    allowing them to be used interchangeably with SensorManager.
    """

    @property
    def is_connected(self) -> bool:
        """Check if client is connected."""
        ...

    async def connect(self) -> bool:
        """Connect to the device."""
        ...

    async def disconnect(self) -> None:
        """Disconnect from the device."""
        ...

    async def read_temperature(self) -> float:
        """Read temperature value."""
        ...

    async def read_humidity(self) -> float:
        """Read humidity value."""
        ...

    async def read_accelerometer(self) -> dict[str, float]:
        """Read accelerometer values."""
        ...

    async def read_gyroscope(self) -> dict[str, float]:
        """Read gyroscope values."""
        ...

    async def read_magnetometer(self) -> dict[str, float]:
        """Read magnetometer values."""
        ...

    async def read_audio_level(self) -> float:
        """Read audio level from microphone."""
        ...

    async def subscribe_notifications(self, callback: Callable) -> None:
        """Subscribe to sensor notifications."""
        ...


# Protocol for TimeSeriesStore (optional dependency)
@runtime_checkable
class TimeSeriesStore(Protocol):
    """Protocol for time series data storage."""

    async def store(self, reading: SensorReading) -> None:
        """Store a sensor reading."""
        ...


class SensorManager:
    """High-level sensor management with automatic storage.

    SensorManager wraps a hardware client (BLE or Serial) and provides:
    - Unified interface for reading sensors
    - Automatic conversion to SensorReading objects
    - Optional automatic storage to TimeSeriesStore
    - Connection management

    Example:
        # Using factory method
        manager = await SensorManager.create(use_serial=True)

        # Read sensors
        temp = await manager.read_temperature()
        print(f"Temperature: {temp.value}{temp.unit.value}")

        # Read all sensors
        readings = await manager.read_all()
        for sensor_type, reading in readings.items():
            print(f"{sensor_type}: {reading.value}")
    """

    # Mapping of sensor types to their units
    SENSOR_UNITS = {
        SensorType.TEMPERATURE: SensorUnit.CELSIUS,
        SensorType.HUMIDITY: SensorUnit.PERCENT,
        SensorType.ACCELEROMETER: SensorUnit.G_FORCE,
        SensorType.GYROSCOPE: SensorUnit.DEGREES_PER_SEC,
        SensorType.MAGNETOMETER: SensorUnit.MICROTESLA,
        SensorType.AUDIO_LEVEL: SensorUnit.AUDIO_LEVEL,
    }

    SENSOR_CAPABILITIES = {
        SensorType.TEMPERATURE: {"description": "Measures ambient temperature", "range": (-40, 85), "unit": "Celsius"},
        SensorType.HUMIDITY: {"description": "Measures relative humidity", "range": (0, 100), "unit": "Percent"},
        SensorType.ACCELEROMETER: {"description": "Measures acceleration in 3 axes", "range": (-16, 16), "unit": "g-force"},
        SensorType.GYROSCOPE: {"description": "Measures angular velocity in 3 axes", "range": (-2000, 2000), "unit": "degrees/second"},
        SensorType.MAGNETOMETER: {"description": "Measures magnetic field in 3 axes", "range": (-4900, 4900), "unit": "microtesla"},
        SensorType.AUDIO_LEVEL: {"description": "Measures audio level from microphone", "range": (0, 1023), "unit": "level"},
    }

    HARDWARE_ADVICE = {
        SensorType.TEMPERATURE: "Add a DHT22 or DS18B20 sensor (~$5-10)",
        SensorType.HUMIDITY: "Add a DHT22 or SHT31 sensor (~$5-15). Arduino Nano 33 BLE Sense Rev2 includes HS300x.",
        SensorType.ACCELEROMETER: "Add an MPU6050 or LSM6DS3 IMU module (~$3-12)",
        SensorType.GYROSCOPE: "Add an MPU6050 IMU module which includes gyroscope (~$3-8)",
        SensorType.MAGNETOMETER: "Add an HMC5883L magnetometer or LSM303 combo module (~$3-15)",
        SensorType.AUDIO_LEVEL: "Add a microphone module like MAX4466 or MAX9814 (~$5-10). Arduino Nano 33 BLE Sense Rev2 includes MP34DT06JTR.",
    }

    UPGRADE_ADVICE = "Consider Arduino Nano 33 BLE Sense Rev2 which includes temperature, humidity, accelerometer, gyroscope, and magnetometer built-in!"

    def __init__(
        self,
        client: HardwareClient,
        store: Optional[TimeSeriesStore] = None,
        device_id: Optional[str] = None,
        auto_store: bool = True,
    ):
        """Initialize SensorManager.

        Args:
            client: Hardware client (BLEClient or SerialClient).
            store: Optional TimeSeriesStore for automatic storage.
            device_id: Optional device identifier for readings.
            auto_store: Whether to automatically store readings.
        """
        self._client = client
        self._store = store
        self._device_id = device_id
        self._auto_store = auto_store and store is not None
        self._notification_callbacks: list[Callable[[SensorReading], None]] = []
        self._availability_cache: dict[SensorType, bool] | None = None
        self._availability_cache_time: datetime | None = None
        self._availability_cache_ttl: float = 60.0  # seconds

    @property
    def is_connected(self) -> bool:
        """Check if connected to hardware."""
        return self._client.is_connected

    @property
    def client(self) -> HardwareClient:
        """Get the underlying hardware client."""
        return self._client

    async def __aenter__(self) -> "SensorManager":
        """Async context manager entry."""
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        await self.disconnect()

    async def connect(self) -> bool:
        """Connect to the hardware device.

        Returns:
            True if connection successful.
        """
        return await self._client.connect()

    async def disconnect(self) -> None:
        """Disconnect from the hardware device."""
        await self._client.disconnect()

    @classmethod
    async def create(
        cls,
        use_serial: bool = False,
        device_name: Optional[str] = None,
        device_address: Optional[str] = None,
        serial_port: Optional[str] = None,
        store: Optional[TimeSeriesStore] = None,
        device_id: Optional[str] = None,
        auto_connect: bool = True,
    ) -> "SensorManager":
        """Factory method to create a SensorManager with appropriate client.

        Args:
            use_serial: If True, use SerialClient; otherwise use BLEClient.
            device_name: BLE device name (for BLE mode).
            device_address: BLE device address (for BLE mode).
            serial_port: Serial port (for Serial mode).
            store: Optional TimeSeriesStore for automatic storage.
            device_id: Optional device identifier.
            auto_connect: Whether to connect automatically.

        Returns:
            Configured SensorManager instance.
        """
        if use_serial:
            from .serial_client import SerialClient
            client = SerialClient(port=serial_port)
        else:
            from .ble_client import BLEClient
            client = BLEClient(
                device_name=device_name,
                device_address=device_address,
            )

        manager = cls(
            client=client,
            store=store,
            device_id=device_id,
        )

        if auto_connect:
            await manager.connect()

        return manager

    def get_available_sensors(self) -> list[str]:
        """Get list of available sensor types.

        Returns:
            List of sensor type names.
        """
        return [sensor.value for sensor in SensorType]

    async def _create_reading(
        self,
        sensor_type: SensorType,
        value: Union[float, dict[str, float]],
        metadata: Optional[dict] = None,
    ) -> SensorReading:
        """Create a SensorReading and optionally store it.

        Args:
            sensor_type: Type of sensor.
            value: Sensor value.
            metadata: Optional additional metadata.

        Returns:
            SensorReading instance.
        """
        reading = SensorReading(
            sensor_type=sensor_type,
            value=value,
            unit=self.SENSOR_UNITS[sensor_type],
            device_id=self._device_id,
            metadata=metadata or {},
        )

        # Auto-store if configured
        if self._auto_store and self._store is not None:
            try:
                await self._store.store(reading)
            except Exception as e:
                logger.warning(f"Failed to store reading: {e}")

        return reading

    async def read_temperature(self) -> SensorReading:
        """Read temperature sensor.

        Returns:
            SensorReading with temperature value.
        """
        value = await self._client.read_temperature()
        return await self._create_reading(SensorType.TEMPERATURE, value)

    async def read_humidity(self) -> SensorReading:
        """Read humidity sensor.

        Returns:
            SensorReading with humidity value.
        """
        value = await self._client.read_humidity()
        return await self._create_reading(SensorType.HUMIDITY, value)

    async def read_accelerometer(self) -> SensorReading:
        """Read accelerometer sensor.

        Returns:
            SensorReading with x, y, z acceleration values.
        """
        value = await self._client.read_accelerometer()
        return await self._create_reading(SensorType.ACCELEROMETER, value)

    async def read_gyroscope(self) -> SensorReading:
        """Read gyroscope sensor.

        Returns:
            SensorReading with x, y, z angular velocity values.
        """
        value = await self._client.read_gyroscope()
        return await self._create_reading(SensorType.GYROSCOPE, value)

    async def read_magnetometer(self) -> SensorReading:
        """Read magnetometer sensor.

        Returns:
            SensorReading with x, y, z magnetic field values.

        Raises:
            SensorError: If magnetometer returns error value (-32768) or values are out of range.
        """
        value = await self._client.read_magnetometer()

        # Check for BMM150 error value (-32768) on any axis
        for axis in ('x', 'y', 'z'):
            if value.get(axis) == MAGNETOMETER_ERROR_VALUE:
                raise SensorError(
                    SensorErrorCode.READ_ERROR,
                    sensor_type="magnetometer",
                    message="Magnetometer returned error value (-32768) - sensor may need initialization or is disconnected"
                )

        # Validate that values are within the valid range (-4900 to 4900 μT)
        min_range, max_range = MAGNETOMETER_RANGE
        for axis in ('x', 'y', 'z'):
            axis_value = value.get(axis, 0)
            if not (min_range <= axis_value <= max_range):
                raise SensorError(
                    SensorErrorCode.OUT_OF_RANGE,
                    sensor_type="magnetometer",
                    message=f"Magnetometer {axis}-axis value {axis_value} μT is outside valid range ({min_range} to {max_range} μT)"
                )

        return await self._create_reading(SensorType.MAGNETOMETER, value)

    async def read_audio_level(self) -> SensorReading:
        """Read audio level from microphone sensor.

        Returns:
            SensorReading with audio level value.
        """
        value = await self._client.read_audio_level()
        return await self._create_reading(SensorType.AUDIO_LEVEL, value)

    async def read_all(self) -> dict[SensorType, SensorReading]:
        """Read all available sensors.

        Returns:
            Dictionary mapping sensor types to their readings.
        """
        readings = {}

        # Read all sensors concurrently
        results = await asyncio.gather(
            self.read_temperature(),
            self.read_humidity(),
            self.read_accelerometer(),
            self.read_gyroscope(),
            self.read_magnetometer(),
            self.read_audio_level(),
            return_exceptions=True,
        )

        sensor_types = [
            SensorType.TEMPERATURE,
            SensorType.HUMIDITY,
            SensorType.ACCELEROMETER,
            SensorType.GYROSCOPE,
            SensorType.MAGNETOMETER,
            SensorType.AUDIO_LEVEL,
        ]

        for sensor_type, result in zip(sensor_types, results):
            if isinstance(result, Exception):
                logger.warning(f"Failed to read {sensor_type.value}: {result}")
            else:
                readings[sensor_type] = result

        return readings

    async def subscribe_notifications(
        self,
        callback: Callable[[SensorReading], None],
    ) -> None:
        """Subscribe to real-time sensor updates.

        Args:
            callback: Function called with SensorReading for each update.
        """
        self._notification_callbacks.append(callback)

        # Wrapper to convert raw notifications to SensorReadings
        def notification_handler(sensor_name: str, value: Any) -> None:
            try:
                sensor_type = SensorType(sensor_name)
                reading = SensorReading(
                    sensor_type=sensor_type,
                    value=value,
                    unit=self.SENSOR_UNITS[sensor_type],
                    device_id=self._device_id,
                )

                # Call all registered callbacks
                for cb in self._notification_callbacks:
                    try:
                        cb(reading)
                    except Exception as e:
                        logger.error(f"Notification callback error: {e}")

                # Auto-store if configured
                if self._auto_store and self._store is not None:
                    asyncio.create_task(self._store.store(reading))

            except ValueError as e:
                logger.warning(f"Unknown sensor type in notification: {sensor_name}")

        await self._client.subscribe_notifications(notification_handler)

    async def unsubscribe_notifications(self) -> None:
        """Unsubscribe from sensor notifications."""
        self._notification_callbacks.clear()
        if hasattr(self._client, 'unsubscribe_notifications'):
            await self._client.unsubscribe_notifications()

    async def probe_available_sensors(self, timeout: float = 2.0, use_cache: bool = True) -> dict[str, bool]:
        """Probe which sensors are actually available by attempting to read each one."""
        # Check cache
        if use_cache and self._is_cache_valid():
            return {st.value: avail for st, avail in self._availability_cache.items()}

        availability: dict[SensorType, bool] = {}

        # Build read methods dict dynamically based on what the client supports
        read_method_map = {
            SensorType.TEMPERATURE: "read_temperature",
            SensorType.HUMIDITY: "read_humidity",
            SensorType.ACCELEROMETER: "read_accelerometer",
            SensorType.GYROSCOPE: "read_gyroscope",
            SensorType.MAGNETOMETER: "read_magnetometer",
        }

        # Only include audio_level if client supports it
        if hasattr(self._client, 'read_audio_level'):
            read_method_map[SensorType.AUDIO_LEVEL] = "read_audio_level"

        read_methods = {}
        for sensor_type, method_name in read_method_map.items():
            if hasattr(self._client, method_name):
                read_methods[sensor_type] = getattr(self._client, method_name)

        async def probe_one(sensor_type: SensorType, read_fn) -> tuple[SensorType, bool]:
            try:
                await asyncio.wait_for(read_fn(), timeout=timeout)
                return (sensor_type, True)
            except Exception:
                return (sensor_type, False)

        tasks = [probe_one(st, fn) for st, fn in read_methods.items()]
        results = await asyncio.gather(*tasks)

        for sensor_type, is_available in results:
            availability[sensor_type] = is_available

        self._availability_cache = availability
        self._availability_cache_time = datetime.now()

        return {st.value: avail for st, avail in availability.items()}

    def _is_cache_valid(self) -> bool:
        if self._availability_cache is None or self._availability_cache_time is None:
            return False
        age = (datetime.now() - self._availability_cache_time).total_seconds()
        return age < self._availability_cache_ttl

    def invalidate_availability_cache(self) -> None:
        self._availability_cache = None
        self._availability_cache_time = None

    def get_missing_sensor_advice(self, sensor_type: str = None) -> dict:
        """Get advice on how to add missing sensors."""
        result = {}
        sensor_types = [SensorType(sensor_type)] if sensor_type else list(SensorType)

        for st in sensor_types:
            result[st.value] = {
                "recommendation": self.HARDWARE_ADVICE.get(st, "No specific advice available"),
                "capabilities": self.SENSOR_CAPABILITIES.get(st, {}),
                "upgrade_option": self.UPGRADE_ADVICE,
            }
        return result

    async def get_sensor_info(self) -> dict:
        """Get comprehensive sensor info including availability and advice."""
        availability = await self.probe_available_sensors()

        sensors = []
        available_count = 0

        for sensor_type in SensorType:
            is_available = availability.get(sensor_type.value, False)
            if is_available:
                available_count += 1

            sensor_info = {
                "type": sensor_type.value,
                "available": is_available,
                "capabilities": self.SENSOR_CAPABILITIES.get(sensor_type, {}),
            }

            if not is_available:
                sensor_info["advice"] = {
                    "recommendation": self.HARDWARE_ADVICE.get(sensor_type, ""),
                    "upgrade_option": self.UPGRADE_ADVICE,
                }

            sensors.append(sensor_info)

        return {
            "sensors": sensors,
            "total_count": len(SensorType),
            "available_count": available_count,
            "missing_count": len(SensorType) - available_count,
            "upgrade_advice": self.UPGRADE_ADVICE if available_count < len(SensorType) else None,
        }
