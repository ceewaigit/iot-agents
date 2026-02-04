"""Base classes for hardware communication."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional, Protocol


@dataclass
class SensorData:
    """Container for sensor readings from hardware."""

    temperature: Optional[float] = None
    humidity: Optional[float] = None
    pressure: Optional[float] = None
    light: Optional[float] = None
    # Backward-compatible "motion" field used by some test fixtures and prompts.
    # Prefer accelerometer/gyroscope for real motion detection.
    motion: Optional[bool] = None
    proximity: Optional[int] = None  # APDS9960 proximity (0-255)
    accelerometer: Optional[dict[str, float]] = None  # x, y, z
    gyroscope: Optional[dict[str, float]] = None  # x, y, z
    magnetometer: Optional[dict[str, float]] = None  # x, y, z
    audio_level: Optional[float] = None  # Microphone audio level
    timestamp: datetime = field(default_factory=datetime.now)
    raw: Optional[Any] = None  # Raw data from hardware (bytes or string)

    def to_dict(self, include_raw: bool = False) -> dict[str, Any]:
        """Convert to dictionary."""
        result = {"timestamp": self.timestamp.isoformat()}
        if self.temperature is not None:
            result["temperature"] = self.temperature
        if self.humidity is not None:
            result["humidity"] = self.humidity
        if self.pressure is not None:
            result["pressure"] = self.pressure
        if self.light is not None:
            result["light"] = self.light
        if self.motion is not None:
            result["motion"] = self.motion
        if self.proximity is not None:
            result["proximity"] = self.proximity
        if self.accelerometer is not None:
            result["accelerometer"] = self.accelerometer
        if self.gyroscope is not None:
            result["gyroscope"] = self.gyroscope
        if self.magnetometer is not None:
            result["magnetometer"] = self.magnetometer
        if self.audio_level is not None:
            result["audio_level"] = self.audio_level
        if include_raw and self.raw is not None:
            result["raw"] = self.raw
        return result


@dataclass
class AudioData:
    """Container for raw audio capture data."""

    samples: bytes  # Raw 16-bit PCM samples (little-endian)
    sample_rate: int = 16000  # Sample rate in Hz
    channels: int = 1  # Number of audio channels (mono)
    bits_per_sample: int = 16  # Bits per sample
    duration_seconds: float = 0.0  # Actual captured duration
    timestamp: datetime = field(default_factory=datetime.now)

    @property
    def num_samples(self) -> int:
        """Get total number of samples."""
        return len(self.samples) // (self.bits_per_sample // 8)

    def to_numpy(self) -> Any:
        """Convert to numpy array (requires numpy)."""
        import numpy as np
        return np.frombuffer(self.samples, dtype=np.int16)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        import base64
        return {
            "samples_base64": base64.b64encode(self.samples).decode("ascii"),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "bits_per_sample": self.bits_per_sample,
            "duration_seconds": self.duration_seconds,
            "num_samples": self.num_samples,
            "timestamp": self.timestamp.isoformat(),
        }


class HardwareClient(ABC):
    """Abstract base class for hardware communication clients."""

    @abstractmethod
    async def connect(self) -> bool:
        """Connect to the hardware device.

        Returns:
            True if connection successful, False otherwise.
        """
        pass

    @abstractmethod
    async def disconnect(self) -> None:
        """Disconnect from the hardware device."""
        pass

    @abstractmethod
    def is_connected(self) -> bool:
        """Check if currently connected to hardware.

        Returns:
            True if connected, False otherwise.
        """
        pass

    @abstractmethod
    async def read_sensors(self) -> SensorData:
        """Read all available sensor values.

        Returns:
            SensorData containing all sensor readings.

        Raises:
            ConnectionError: If not connected to hardware.
        """
        pass

    async def reconnect(self, max_attempts: int = 3) -> bool:
        """Reconnect to the hardware device.

        Args:
            max_attempts: Maximum number of reconnection attempts.

        Returns:
            True if reconnection successful, False otherwise.
        """
        await self.disconnect()
        for _ in range(max_attempts):
            if await self.connect():
                return True
        return False


class HardwareClientProtocol(Protocol):
    """Protocol for hardware clients (for type checking)."""

    async def connect(self) -> bool: ...
    async def disconnect(self) -> None: ...
    def is_connected(self) -> bool: ...
    async def read_sensors(self) -> SensorData: ...
    async def read_temperature(self) -> float: ...
    async def read_humidity(self) -> float: ...
    async def read_accelerometer(self) -> dict[str, float]: ...
    async def read_gyroscope(self) -> dict[str, float]: ...
    async def read_magnetometer(self) -> dict[str, float]: ...
    async def read_audio_level(self) -> float: ...
    async def capture_audio(self, duration_seconds: float) -> AudioData: ...
