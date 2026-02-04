"""Dynamic Sensor Registry for IoT Agent.

This module provides a centralized registry for sensors discovered at runtime,
replacing hardcoded sensor lists throughout the codebase.

The registry supports:
- Dynamic sensor discovery from hardware clients
- Capability registration and querying
- Caching of availability information
- Event-based updates when sensors change
"""

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Optional, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


class SensorType(str, Enum):
    """Enumeration of known sensor types.

    This enum defines the known sensor types, but the registry can also
    track sensors with custom string identifiers for extensibility.
    """
    TEMPERATURE = "temperature"
    HUMIDITY = "humidity"
    PRESSURE = "pressure"
    LIGHT = "light"
    PROXIMITY = "proximity"
    ACCELEROMETER = "accelerometer"
    GYROSCOPE = "gyroscope"
    MAGNETOMETER = "magnetometer"
    AUDIO = "audio"
    AUDIO_LEVEL = "audio_level"


class SensorUnit(str, Enum):
    """Standard units for sensor readings."""
    CELSIUS = "C"
    FAHRENHEIT = "F"
    PERCENT = "%"
    PASCAL = "Pa"
    LUX = "lux"
    BOOLEAN = "bool"
    G_FORCE = "g"
    DEGREES_PER_SEC = "deg/s"
    MICROTESLA = "uT"
    DECIBEL = "dB"


@dataclass
class SensorCapability:
    """Describes the capabilities of a sensor type."""
    sensor_type: str
    description: str
    unit: str
    value_range: tuple[float, float] = (-999999, 999999)
    is_vector: bool = False  # True for sensors returning x,y,z values
    axes: list[str] = field(default_factory=list)  # e.g., ["x", "y", "z"]

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary format."""
        result = {
            "type": self.sensor_type,
            "description": self.description,
            "unit": self.unit,
            "range": self.value_range,
        }
        if self.is_vector:
            result["is_vector"] = True
            result["axes"] = self.axes
        return result


@dataclass
class SensorInfo:
    """Full information about a discovered sensor."""
    sensor_type: str
    available: bool
    capability: SensorCapability
    last_probed: Optional[datetime] = None
    hardware_advice: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary format for API responses."""
        result = {
            "type": self.sensor_type,
            "available": self.available,
            "capabilities": self.capability.to_dict(),
        }
        if not self.available and self.hardware_advice:
            result["advice"] = {
                "recommendation": self.hardware_advice,
                "upgrade_option": SensorRegistry.UPGRADE_ADVICE,
            }
        if self.last_probed:
            result["last_probed"] = self.last_probed.isoformat()
        return result


@runtime_checkable
class DiscoverableClient(Protocol):
    """Protocol for hardware clients that support sensor discovery."""

    @property
    def is_connected(self) -> bool:
        """Check if client is connected."""
        ...

    async def discover_sensors(self) -> dict[str, bool]:
        """Discover which sensors are available.

        Returns:
            Dictionary mapping sensor type names to availability (True/False).
        """
        ...


class SensorRegistry:
    """Central registry for dynamically discovered sensors.

    The SensorRegistry maintains a list of known sensor types with their
    capabilities and dynamically tracks which sensors are actually available
    on connected hardware.

    Example:
        registry = SensorRegistry()

        # Discover sensors from hardware
        await registry.discover_from_client(ble_client)

        # Get available sensors
        available = registry.get_available_sensors()

        # Get all sensor info
        info = registry.get_all_sensor_info()
    """

    # Default capabilities for known sensor types
    DEFAULT_CAPABILITIES: dict[str, SensorCapability] = {
        SensorType.TEMPERATURE.value: SensorCapability(
            sensor_type=SensorType.TEMPERATURE.value,
            description="Measures ambient temperature",
            unit=SensorUnit.CELSIUS.value,
            value_range=(-40, 85),
        ),
        SensorType.HUMIDITY.value: SensorCapability(
            sensor_type=SensorType.HUMIDITY.value,
            description="Measures relative humidity",
            unit=SensorUnit.PERCENT.value,
            value_range=(0, 100),
        ),
        SensorType.PRESSURE.value: SensorCapability(
            sensor_type=SensorType.PRESSURE.value,
            description="Measures atmospheric pressure",
            unit=SensorUnit.PASCAL.value,
            value_range=(30000, 110000),
        ),
        SensorType.LIGHT.value: SensorCapability(
            sensor_type=SensorType.LIGHT.value,
            description="Measures ambient light level",
            unit=SensorUnit.LUX.value,
            value_range=(0, 100000),
        ),
        SensorType.PROXIMITY.value: SensorCapability(
            sensor_type=SensorType.PROXIMITY.value,
            description="Measures proximity/distance to objects",
            unit="",
            value_range=(0, 255),
        ),
        SensorType.ACCELEROMETER.value: SensorCapability(
            sensor_type=SensorType.ACCELEROMETER.value,
            description="Measures acceleration in 3 axes",
            unit=SensorUnit.G_FORCE.value,
            value_range=(-16, 16),
            is_vector=True,
            axes=["x", "y", "z"],
        ),
        SensorType.GYROSCOPE.value: SensorCapability(
            sensor_type=SensorType.GYROSCOPE.value,
            description="Measures angular velocity in 3 axes",
            unit=SensorUnit.DEGREES_PER_SEC.value,
            value_range=(-2000, 2000),
            is_vector=True,
            axes=["x", "y", "z"],
        ),
        SensorType.MAGNETOMETER.value: SensorCapability(
            sensor_type=SensorType.MAGNETOMETER.value,
            description="Measures magnetic field in 3 axes",
            unit=SensorUnit.MICROTESLA.value,
            value_range=(-4900, 4900),
            is_vector=True,
            axes=["x", "y", "z"],
        ),
        SensorType.AUDIO.value: SensorCapability(
            sensor_type=SensorType.AUDIO.value,
            description="Measures ambient sound level",
            unit=SensorUnit.DECIBEL.value,
            value_range=(0, 120),
        ),
        SensorType.AUDIO_LEVEL.value: SensorCapability(
            sensor_type=SensorType.AUDIO_LEVEL.value,
            description="Measures ambient sound level (normalized 0-100)",
            unit=SensorUnit.DECIBEL.value,
            value_range=(0, 100),
        ),
    }

    # Hardware recommendations for adding sensors
    HARDWARE_ADVICE: dict[str, str] = {
        SensorType.TEMPERATURE.value: "Add a DHT22 or DS18B20 sensor (~$5-10). Arduino Nano 33 BLE Sense Rev2 includes HS3003.",
        SensorType.HUMIDITY.value: "Add a DHT22 or SHT31 sensor (~$5-15). Arduino Nano 33 BLE Sense Rev2 includes HS3003.",
        SensorType.PRESSURE.value: "Add a BMP280 or BME280 sensor (~$5-12). Arduino Nano 33 BLE Sense Rev2 includes LPS22HB.",
        SensorType.LIGHT.value: "Add a BH1750 or TSL2561 light sensor (~$3-8). Arduino Nano 33 BLE Sense Rev2 includes APDS9960.",
        SensorType.PROXIMITY.value: "Add a proximity sensor module (~$3-8). Arduino Nano 33 BLE Sense Rev2 includes APDS9960.",
        SensorType.ACCELEROMETER.value: "Add an MPU6050 or LSM6DS3 IMU module (~$3-12). Arduino Nano 33 BLE Sense Rev2 includes BMI270.",
        SensorType.GYROSCOPE.value: "Add an MPU6050 IMU module which includes gyroscope (~$3-8). Arduino Nano 33 BLE Sense Rev2 includes BMI270.",
        SensorType.MAGNETOMETER.value: "Add an HMC5883L magnetometer or LSM303 combo module (~$3-15). Arduino Nano 33 BLE Sense Rev2 includes BMM150.",
        SensorType.AUDIO.value: "Add an electret microphone module (~$2-5). Arduino Nano 33 BLE Sense Rev2 includes MP34DT05.",
        SensorType.AUDIO_LEVEL.value: "Add an electret microphone module (~$2-5). Arduino Nano 33 BLE Sense Rev2 includes MP34DT05.",
    }

    UPGRADE_ADVICE = "Consider Arduino Nano 33 BLE Sense Rev2 which includes temperature, humidity, accelerometer, gyroscope, and magnetometer built-in!"

    def __init__(self):
        """Initialize the sensor registry."""
        self._sensors: dict[str, SensorInfo] = {}
        self._discovery_callbacks: list[Callable[[dict[str, SensorInfo]], None]] = []
        self._cache_ttl: float = 60.0  # seconds
        self._last_discovery: Optional[datetime] = None
        self._lock = asyncio.Lock()

        # Initialize with default sensors (all marked as unavailable until discovered)
        self._initialize_defaults()

    def _initialize_defaults(self) -> None:
        """Initialize registry with default sensor types (unavailable)."""
        for sensor_type, capability in self.DEFAULT_CAPABILITIES.items():
            self._sensors[sensor_type] = SensorInfo(
                sensor_type=sensor_type,
                available=False,
                capability=capability,
                hardware_advice=self.HARDWARE_ADVICE.get(sensor_type),
            )

    def register_capability(self, capability: SensorCapability) -> None:
        """Register a new sensor capability.

        This allows adding custom sensor types not in the default list.

        Args:
            capability: The sensor capability to register.
        """
        sensor_type = capability.sensor_type
        if sensor_type not in self._sensors:
            self._sensors[sensor_type] = SensorInfo(
                sensor_type=sensor_type,
                available=False,
                capability=capability,
                hardware_advice=self.HARDWARE_ADVICE.get(sensor_type),
            )
        else:
            # Update capability for existing sensor
            self._sensors[sensor_type].capability = capability

    def update_availability(self, sensor_type: str, available: bool) -> None:
        """Update the availability status of a sensor.

        Args:
            sensor_type: The sensor type to update.
            available: Whether the sensor is available.
        """
        if sensor_type in self._sensors:
            self._sensors[sensor_type].available = available
            self._sensors[sensor_type].last_probed = datetime.now()
        elif available:
            # Auto-register unknown sensor type if it's available
            logger.info(f"Auto-registering unknown sensor type: {sensor_type}")
            self._sensors[sensor_type] = SensorInfo(
                sensor_type=sensor_type,
                available=True,
                capability=SensorCapability(
                    sensor_type=sensor_type,
                    description=f"Unknown sensor: {sensor_type}",
                    unit="unknown",
                ),
                last_probed=datetime.now(),
            )

    async def discover_from_client(
        self,
        client: Any,
        timeout: float = 2.0,
        force_refresh: bool = False,
    ) -> dict[str, bool]:
        """Discover sensors from a hardware client.

        This method attempts to discover which sensors are available by:
        1. Using the client's discover_sensors() method if available
        2. Falling back to probing each sensor individually

        Args:
            client: Hardware client (BLE, Serial, etc.)
            timeout: Timeout for probing each sensor.
            force_refresh: If True, bypass cache and re-probe.

        Returns:
            Dictionary mapping sensor types to availability.
        """
        async with self._lock:
            # Check cache
            if not force_refresh and self._is_cache_valid():
                return {st: info.available for st, info in self._sensors.items()}

            # Check if client supports native discovery
            if isinstance(client, DiscoverableClient) and hasattr(client, 'discover_sensors'):
                try:
                    availability = await client.discover_sensors()
                    for sensor_type, is_available in availability.items():
                        self.update_availability(sensor_type, is_available)
                    self._last_discovery = datetime.now()
                    self._notify_callbacks()
                    return availability
                except Exception as e:
                    logger.warning(f"Native discovery failed, falling back to probing: {e}")

            # Fall back to probe-based discovery
            availability = await self._probe_sensors(client, timeout)
            self._last_discovery = datetime.now()
            self._notify_callbacks()
            return availability

    async def _probe_sensors(
        self,
        client: Any,
        timeout: float,
    ) -> dict[str, bool]:
        """Probe sensors by attempting to read each one.

        Args:
            client: Hardware client with read methods.
            timeout: Timeout for each probe.

        Returns:
            Dictionary mapping sensor types to availability.
        """
        # Map sensor types to their read methods
        read_methods = {
            SensorType.TEMPERATURE.value: "read_temperature",
            SensorType.HUMIDITY.value: "read_humidity",
            SensorType.PRESSURE.value: "read_pressure",
            SensorType.LIGHT.value: "read_light",
            SensorType.PROXIMITY.value: "read_proximity",
            SensorType.ACCELEROMETER.value: "read_accelerometer",
            SensorType.GYROSCOPE.value: "read_gyroscope",
            SensorType.MAGNETOMETER.value: "read_magnetometer",
            SensorType.AUDIO.value: "read_audio_level",
            SensorType.AUDIO_LEVEL.value: "read_audio_level",
        }

        async def probe_one(sensor_type: str, method_name: str) -> tuple[str, bool]:
            if not hasattr(client, method_name):
                return (sensor_type, False)
            try:
                method = getattr(client, method_name)
                await asyncio.wait_for(method(), timeout=timeout)
                return (sensor_type, True)
            except Exception:
                return (sensor_type, False)

        # Probe all sensors concurrently
        tasks = [
            probe_one(sensor_type, method_name)
            for sensor_type, method_name in read_methods.items()
        ]
        results = await asyncio.gather(*tasks)

        availability = {}
        for sensor_type, is_available in results:
            self.update_availability(sensor_type, is_available)
            availability[sensor_type] = is_available

        return availability

    def _is_cache_valid(self) -> bool:
        """Check if the discovery cache is still valid."""
        if self._last_discovery is None:
            return False
        age = (datetime.now() - self._last_discovery).total_seconds()
        return age < self._cache_ttl

    def invalidate_cache(self) -> None:
        """Invalidate the discovery cache."""
        self._last_discovery = None

    def get_available_sensors(self) -> list[str]:
        """Get list of available sensor types.

        Returns:
            List of sensor type names that are available.
        """
        return [
            sensor_type for sensor_type, info in self._sensors.items()
            if info.available
        ]

    def get_unavailable_sensors(self) -> list[str]:
        """Get list of unavailable sensor types.

        Returns:
            List of sensor type names that are not available.
        """
        return [
            sensor_type for sensor_type, info in self._sensors.items()
            if not info.available
        ]

    def get_sensor_info(self, sensor_type: str) -> Optional[SensorInfo]:
        """Get information about a specific sensor.

        Args:
            sensor_type: The sensor type to query.

        Returns:
            SensorInfo if found, None otherwise.
        """
        return self._sensors.get(sensor_type)

    def get_all_sensor_info(self) -> dict[str, Any]:
        """Get comprehensive information about all sensors.

        Returns:
            Dictionary with sensor list and summary statistics.
        """
        sensors = [info.to_dict() for info in self._sensors.values()]
        available_count = sum(1 for info in self._sensors.values() if info.available)
        total_count = len(self._sensors)

        return {
            "sensors": sensors,
            "total_count": total_count,
            "available_count": available_count,
            "missing_count": total_count - available_count,
            "upgrade_advice": self.UPGRADE_ADVICE if available_count < total_count else None,
            "last_discovery": self._last_discovery.isoformat() if self._last_discovery else None,
        }

    def get_capability(self, sensor_type: str) -> Optional[SensorCapability]:
        """Get the capability information for a sensor type.

        Args:
            sensor_type: The sensor type to query.

        Returns:
            SensorCapability if found, None otherwise.
        """
        info = self._sensors.get(sensor_type)
        return info.capability if info else None

    def is_available(self, sensor_type: str) -> bool:
        """Check if a sensor is available.

        Args:
            sensor_type: The sensor type to check.

        Returns:
            True if the sensor is available, False otherwise.
        """
        info = self._sensors.get(sensor_type)
        return info.available if info else False

    def get_hardware_advice(self, sensor_type: str) -> Optional[str]:
        """Get hardware advice for adding a missing sensor.

        Args:
            sensor_type: The sensor type to get advice for.

        Returns:
            Hardware advice string, or None if not available.
        """
        return self.HARDWARE_ADVICE.get(sensor_type)

    def on_discovery(self, callback: Callable[[dict[str, SensorInfo]], None]) -> None:
        """Register a callback to be called when sensors are discovered.

        Args:
            callback: Function to call with updated sensor info.
        """
        self._discovery_callbacks.append(callback)

    def _notify_callbacks(self) -> None:
        """Notify all registered callbacks of discovery update."""
        for callback in self._discovery_callbacks:
            try:
                callback(self._sensors)
            except Exception as e:
                logger.error(f"Discovery callback error: {e}")

    def get_sensor_types_for_tools(self) -> list[str]:
        """Get sensor types suitable for tool enum definitions.

        Returns only sensors that have been discovered or are in the
        default capability list.

        Returns:
            List of sensor type strings for use in tool definitions.
        """
        return list(self._sensors.keys())

    def get_available_sensor_types_for_tools(self) -> list[str]:
        """Get only available sensor types for tool enum definitions.

        Returns:
            List of available sensor type strings.
        """
        return self.get_available_sensors()


# Global registry instance
_global_registry: Optional[SensorRegistry] = None


def get_registry() -> SensorRegistry:
    """Get the global sensor registry instance.

    Creates a new registry if one doesn't exist.

    Returns:
        The global SensorRegistry instance.
    """
    global _global_registry
    if _global_registry is None:
        _global_registry = SensorRegistry()
    return _global_registry


def set_registry(registry: SensorRegistry) -> None:
    """Set the global sensor registry instance.

    Args:
        registry: The registry to use as the global instance.
    """
    global _global_registry
    _global_registry = registry


def reset_registry() -> None:
    """Reset the global registry to a fresh instance.

    Useful for testing.
    """
    global _global_registry
    _global_registry = None
