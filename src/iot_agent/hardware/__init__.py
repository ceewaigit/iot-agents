"""Hardware communication module for IoT Agent."""

from .base import AudioData, HardwareClient, SensorData

__all__ = [
    "AudioData",
    "HardwareClient",
    "SensorData",
    "BLEClient",
    "SerialClient",
    "ArduinoCommander",
    "CommandResponse",
    "ScheduledData",
    "SensorManager",
    "SensorOrchestrator",
    "SensorRegistry",
    "get_registry",
]


def __getattr__(name: str):
    """Lazy import to avoid requiring bleak/pyserial at import time."""
    if name == "BLEClient":
        from .ble_client import BLEClient
        return BLEClient
    elif name == "SerialClient":
        from .serial_client import SerialClient
        return SerialClient
    elif name == "ArduinoCommander":
        from .arduino_commander import ArduinoCommander
        return ArduinoCommander
    elif name == "CommandResponse":
        from .arduino_commander import CommandResponse
        return CommandResponse
    elif name == "ScheduledData":
        from .arduino_commander import ScheduledData
        return ScheduledData
    elif name == "SensorManager":
        from .sensors import SensorManager
        return SensorManager
    elif name == "SensorOrchestrator":
        from .manager import SensorOrchestrator
        return SensorOrchestrator
    elif name == "SensorRegistry":
        from .sensor_registry import SensorRegistry
        return SensorRegistry
    elif name == "get_registry":
        from .sensor_registry import get_registry
        return get_registry
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
