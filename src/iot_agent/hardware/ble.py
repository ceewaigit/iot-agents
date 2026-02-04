"""BLE (Bluetooth Low Energy) hardware client."""

import asyncio
import struct
from typing import Callable, Any

from iot_agent.hardware.base import HardwareClient, SensorData


class BLEClient(HardwareClient):
    """BLE client for reading sensor data from Bluetooth devices."""

    # Standard characteristic UUIDs for sensor data
    TEMPERATURE_UUID = "00002a6e-0000-1000-8000-00805f9b34fb"
    HUMIDITY_UUID = "00002a6f-0000-1000-8000-00805f9b34fb"
    SENSOR_DATA_UUID = "0000181a-0000-1000-8000-00805f9b34fb"

    def __init__(
        self,
        device_name: str,
        device_address: str | None = None,
    ):
        """Initialize BLE client.

        Args:
            device_name: Name of the BLE device to connect to
            device_address: Optional MAC address (if known)
        """
        self.device_name = device_name
        self.device_address = device_address
        self._client: Any = None
        self._connected = False

    async def connect(self) -> bool:
        """Connect to the BLE device."""
        try:
            from bleak import BleakClient, BleakScanner

            # Scan for device if address not provided
            if not self.device_address:
                devices = await BleakScanner.discover()
                for device in devices:
                    if device.name == self.device_name:
                        self.device_address = device.address
                        break

            if not self.device_address:
                return False

            self._client = BleakClient(self.device_address)
            await self._client.connect()
            self._connected = self._client.is_connected
            return self._connected
        except Exception:
            self._connected = False
            return False

    async def disconnect(self) -> None:
        """Disconnect from the BLE device."""
        if self._client:
            try:
                await self._client.disconnect()
            except Exception:
                pass
        self._connected = False

    def is_connected(self) -> bool:
        """Check if connected."""
        return self._connected

    async def read_sensors(self) -> SensorData:
        """Read sensor data from BLE device."""
        if not self._connected or not self._client:
            raise ConnectionError("Not connected to BLE device")

        data = SensorData()

        try:
            # Read temperature characteristic
            raw_temp = await self._client.read_gatt_char(self.TEMPERATURE_UUID)
            data.temperature = self.parse_temperature(raw_temp)
            data.raw = raw_temp

            # Read humidity characteristic
            raw_humidity = await self._client.read_gatt_char(self.HUMIDITY_UUID)
            data.humidity = self.parse_humidity(raw_humidity)
        except Exception:
            pass

        return data

    @staticmethod
    def parse_temperature(raw_bytes: bytes) -> float | None:
        """Parse temperature from raw BLE bytes.

        Standard BLE temperature format: int16 in 0.01 degrees Celsius
        """
        if len(raw_bytes) < 2:
            return None
        try:
            # Little-endian signed 16-bit integer, divided by 100
            raw_value = struct.unpack("<h", raw_bytes[:2])[0]
            return raw_value / 100.0
        except struct.error:
            return None

    @staticmethod
    def parse_humidity(raw_bytes: bytes) -> float | None:
        """Parse humidity from raw BLE bytes.

        Standard BLE humidity format: uint16 in 0.01 percent
        """
        if len(raw_bytes) < 2:
            return None
        try:
            # Little-endian unsigned 16-bit integer, divided by 100
            raw_value = struct.unpack("<H", raw_bytes[:2])[0]
            return raw_value / 100.0
        except struct.error:
            return None

    @staticmethod
    def parse_sensor_packet(raw_bytes: bytes) -> SensorData:
        """Parse a complete sensor data packet.

        Expected format:
        - Bytes 0-1: temperature (int16, 0.01 C)
        - Bytes 2-3: humidity (uint16, 0.01 %)
        - Bytes 4-7: pressure (uint32, Pa)
        - Bytes 8-11: light (uint32, lux * 100)
        - Byte 12: motion (0 or 1)
        """
        data = SensorData(raw=raw_bytes)

        if len(raw_bytes) >= 2:
            data.temperature = struct.unpack("<h", raw_bytes[0:2])[0] / 100.0

        if len(raw_bytes) >= 4:
            data.humidity = struct.unpack("<H", raw_bytes[2:4])[0] / 100.0

        if len(raw_bytes) >= 8:
            data.pressure = struct.unpack("<I", raw_bytes[4:8])[0]

        if len(raw_bytes) >= 12:
            data.light = struct.unpack("<I", raw_bytes[8:12])[0] / 100.0

        if len(raw_bytes) >= 13:
            # Byte 12 is a motion flag (0 or 1) for the BLE packet format.
            # Proximity (0-255) is a separate sensor and is not included here.
            data.motion = raw_bytes[12] != 0

        return data
