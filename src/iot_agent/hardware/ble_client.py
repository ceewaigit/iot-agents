"""BLE client for communicating with Arduino sensors using Bleak."""

import asyncio
import logging
import struct
import time
from datetime import datetime
from typing import Callable, Optional, Any

from bleak import BleakClient, BleakScanner
from bleak.exc import BleakError

from iot_agent.hardware.base import AudioData

logger = logging.getLogger(__name__)

# BLE Service and Characteristic UUIDs for Arduino Nano 33 BLE Sense
SERVICE_UUID = "19B10000-E8F2-537E-4F6C-D104768A1214"
TEMP_UUID = "19B10001-E8F2-537E-4F6C-D104768A1214"
HUMID_UUID = "19B10002-E8F2-537E-4F6C-D104768A1214"
ACCEL_UUID = "19B10003-E8F2-537E-4F6C-D104768A1214"
GYRO_UUID = "19B10004-E8F2-537E-4F6C-D104768A1214"
MAG_UUID = "19B10005-E8F2-537E-4F6C-D104768A1214"
AUDIO_UUID = "19B10006-E8F2-537E-4F6C-D104768A1214"
PRESSURE_UUID = "19B10007-E8F2-537E-4F6C-D104768A1214"
LIGHT_UUID = "19B10008-E8F2-537E-4F6C-D104768A1214"
# Audio streaming characteristic for raw audio capture (requires firmware support)
AUDIO_STREAM_UUID = "19B10009-E8F2-537E-4F6C-D104768A1214"
# Audio control characteristic for starting/stopping capture
AUDIO_CONTROL_UUID = "19B1000A-E8F2-537E-4F6C-D104768A1214"

# Mapping of characteristic UUIDs to sensor types
UUID_TO_SENSOR_TYPE = {
    TEMP_UUID: "temperature",
    HUMID_UUID: "humidity",
    ACCEL_UUID: "accelerometer",
    GYRO_UUID: "gyroscope",
    MAG_UUID: "magnetometer",
    AUDIO_UUID: "audio",
    PRESSURE_UUID: "pressure",
    LIGHT_UUID: "light",
}

SENSOR_TYPE_TO_UUID = {v: k for k, v in UUID_TO_SENSOR_TYPE.items()}


class BLEClient:
    """BLE client for connecting to and reading from Arduino sensors.

    This client uses the Bleak library to communicate with an Arduino
    device over Bluetooth Low Energy. It supports reading temperature,
    humidity, accelerometer, gyroscope, and magnetometer data.

    Example:
        async with BLEClient(device_name="Arduino") as client:
            temp = await client.read_temperature()
            print(f"Temperature: {temp}C")
    """

    def __init__(
        self,
        device_name: Optional[str] = None,
        device_address: Optional[str] = None,
        auto_reconnect: bool = True,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ):
        """Initialize BLE client.

        Args:
            device_name: Name of the BLE device to connect to (e.g., "Arduino").
            device_address: MAC address of the device (alternative to name).
            auto_reconnect: Whether to automatically reconnect on disconnect.
            max_retries: Maximum number of connection retry attempts.
            retry_delay: Base delay between retries (uses exponential backoff).
        """
        self.device_name = device_name
        self.device_address = device_address
        self.auto_reconnect = auto_reconnect
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        self._client: Optional[BleakClient] = None
        self._connected = False
        self._notification_callbacks: list[Callable] = []
        self._reconnecting = False

    @property
    def is_connected(self) -> bool:
        """Check if client is currently connected."""
        return self._connected and self._client is not None and self._client.is_connected

    async def __aenter__(self) -> "BLEClient":
        """Async context manager entry."""
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        await self.disconnect()

    async def connect(self) -> bool:
        """Scan for and connect to the BLE device.

        Returns:
            True if connection successful, False otherwise.

        Raises:
            BleakError: If connection fails after all retries.
        """
        for attempt in range(self.max_retries):
            try:
                # Find the device
                device = await self._find_device()
                if device is None:
                    logger.warning(
                        f"Device not found (attempt {attempt + 1}/{self.max_retries})"
                    )
                    await asyncio.sleep(self.retry_delay * (2 ** attempt))
                    continue

                # Connect to the device
                self._client = BleakClient(
                    device,
                    disconnected_callback=self._on_disconnect,
                )
                await self._client.connect()
                self._connected = True

                logger.info(f"Connected to {device.name} ({device.address})")
                return True

            except BleakError as e:
                logger.error(f"Connection error (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay * (2 ** attempt))
                else:
                    raise

        return False

    async def disconnect(self) -> None:
        """Disconnect from the BLE device."""
        self._connected = False
        if self._client is not None:
            try:
                await self._client.disconnect()
            except BleakError as e:
                logger.warning(f"Error during disconnect: {e}")
            finally:
                self._client = None
        logger.info("Disconnected from BLE device")

    async def _find_device(self) -> Optional[Any]:
        """Scan for the target BLE device.

        Returns:
            BLEDevice if found, None otherwise.
        """
        logger.debug("Scanning for BLE devices...")

        if self.device_address:
            # Direct connection by address
            device = await BleakScanner.find_device_by_address(
                self.device_address, timeout=10.0
            )
            return device

        if self.device_name:
            # Scan and filter by name
            devices = await BleakScanner.discover(timeout=10.0)
            for device in devices:
                if device.name and self.device_name.lower() in device.name.lower():
                    return device

        # If no name/address specified, look for device with our service UUID
        devices = await BleakScanner.discover(
            timeout=10.0,
            service_uuids=[SERVICE_UUID],
        )
        if devices:
            return devices[0]

        return None

    def _on_disconnect(self, client: BleakClient) -> None:
        """Callback when device disconnects."""
        self._connected = False
        logger.warning("Device disconnected")

        if self.auto_reconnect and not self._reconnecting:
            asyncio.create_task(self._auto_reconnect())

    async def _auto_reconnect(self) -> None:
        """Attempt to automatically reconnect to the device."""
        if self._reconnecting:
            return

        self._reconnecting = True
        logger.info("Attempting auto-reconnect...")

        try:
            await asyncio.sleep(self.retry_delay)
            await self.connect()

            # Re-subscribe to notifications if there were callbacks
            if self._notification_callbacks:
                for callback in self._notification_callbacks:
                    await self._setup_notifications(callback)

        except BleakError as e:
            logger.error(f"Auto-reconnect failed: {e}")
        finally:
            self._reconnecting = False

    async def _ensure_connected(self) -> None:
        """Ensure client is connected, reconnect if necessary."""
        if not self.is_connected:
            if self.auto_reconnect:
                await self.connect()
            else:
                raise ConnectionError("Not connected to BLE device")

    async def _read_characteristic(self, uuid: str) -> bytes:
        """Read data from a BLE characteristic.

        Args:
            uuid: UUID of the characteristic to read.

        Returns:
            Raw bytes from the characteristic.
        """
        await self._ensure_connected()

        try:
            data = await self._client.read_gatt_char(uuid)
            return data
        except BleakError as e:
            logger.error(f"Error reading characteristic {uuid}: {e}")
            raise

    @staticmethod
    def _parse_float(data: bytes) -> float:
        """Parse bytes to a single float value.

        Args:
            data: Raw bytes (expected 4 bytes, little-endian float).

        Returns:
            Parsed float value.
        """
        if len(data) >= 4:
            return struct.unpack('<f', data[:4])[0]
        raise ValueError(f"Invalid data length for float: {len(data)} bytes")

    @staticmethod
    def _parse_xyz(data: bytes) -> dict[str, float]:
        """Parse bytes to x, y, z float values.

        Args:
            data: Raw bytes (expected 12 bytes, 3 little-endian floats).

        Returns:
            Dictionary with 'x', 'y', 'z' keys.
        """
        if len(data) >= 12:
            x, y, z = struct.unpack('<fff', data[:12])
            return {'x': x, 'y': y, 'z': z}
        raise ValueError(f"Invalid data length for xyz: {len(data)} bytes")

    async def read_temperature(self) -> float:
        """Read temperature sensor value.

        Returns:
            Temperature in degrees Celsius.
        """
        data = await self._read_characteristic(TEMP_UUID)
        return self._parse_float(data)

    async def read_humidity(self) -> float:
        """Read humidity sensor value.

        Returns:
            Relative humidity percentage.
        """
        data = await self._read_characteristic(HUMID_UUID)
        return self._parse_float(data)

    async def read_accelerometer(self) -> dict[str, float]:
        """Read accelerometer sensor values.

        Returns:
            Dictionary with 'x', 'y', 'z' acceleration values in g.
        """
        data = await self._read_characteristic(ACCEL_UUID)
        return self._parse_xyz(data)

    async def read_gyroscope(self) -> dict[str, float]:
        """Read gyroscope sensor values.

        Returns:
            Dictionary with 'x', 'y', 'z' angular velocity in degrees/second.
        """
        data = await self._read_characteristic(GYRO_UUID)
        return self._parse_xyz(data)

    async def read_magnetometer(self) -> dict[str, float]:
        """Read magnetometer sensor values.

        Returns:
            Dictionary with 'x', 'y', 'z' magnetic field values in uT.
        """
        data = await self._read_characteristic(MAG_UUID)
        return self._parse_xyz(data)

    async def read_audio_level(self) -> float:
        """Read audio level from microphone sensor.

        Returns:
            Audio level value (typically 0-1023 or normalized 0-1).
        """
        data = await self._read_characteristic(AUDIO_UUID)
        return self._parse_float(data)

    async def subscribe_notifications(
        self,
        callback: Callable[[str, Any], None],
        characteristics: Optional[list[str]] = None,
    ) -> None:
        """Subscribe to notifications for real-time sensor updates.

        Args:
            callback: Function to call with (sensor_type, value) on updates.
            characteristics: List of characteristic UUIDs to subscribe to.
                           If None, subscribes to all sensor characteristics.
        """
        await self._ensure_connected()

        if characteristics is None:
            characteristics = [TEMP_UUID, HUMID_UUID, ACCEL_UUID, GYRO_UUID, MAG_UUID, AUDIO_UUID]

        self._notification_callbacks.append(callback)
        await self._setup_notifications(callback, characteristics)

    async def _setup_notifications(
        self,
        callback: Callable[[str, Any], None],
        characteristics: Optional[list[str]] = None,
    ) -> None:
        """Set up notification handlers for characteristics."""
        if characteristics is None:
            characteristics = [TEMP_UUID, HUMID_UUID, ACCEL_UUID, GYRO_UUID, MAG_UUID, AUDIO_UUID]

        uuid_to_name = {
            TEMP_UUID: 'temperature',
            HUMID_UUID: 'humidity',
            ACCEL_UUID: 'accelerometer',
            GYRO_UUID: 'gyroscope',
            MAG_UUID: 'magnetometer',
            AUDIO_UUID: 'audio_level',
        }

        for uuid in characteristics:
            sensor_name = uuid_to_name.get(uuid, uuid)

            def make_handler(name: str, is_xyz: bool):
                def handler(sender, data: bytes):
                    try:
                        if is_xyz:
                            value = self._parse_xyz(data)
                        else:
                            value = self._parse_float(data)
                        callback(name, value)
                    except ValueError as e:
                        logger.error(f"Error parsing notification data: {e}")
                return handler

            is_xyz = uuid in (ACCEL_UUID, GYRO_UUID, MAG_UUID)
            handler = make_handler(sensor_name, is_xyz)

            try:
                await self._client.start_notify(uuid, handler)
                logger.debug(f"Subscribed to notifications for {sensor_name}")
            except BleakError as e:
                logger.warning(f"Could not subscribe to {sensor_name}: {e}")

    async def unsubscribe_notifications(
        self,
        characteristics: Optional[list[str]] = None,
    ) -> None:
        """Unsubscribe from notifications.

        Args:
            characteristics: List of characteristic UUIDs to unsubscribe from.
                           If None, unsubscribes from all.
        """
        if not self.is_connected:
            return

        if characteristics is None:
            characteristics = [TEMP_UUID, HUMID_UUID, ACCEL_UUID, GYRO_UUID, MAG_UUID, AUDIO_UUID]

        for uuid in characteristics:
            try:
                await self._client.stop_notify(uuid)
            except BleakError as e:
                logger.warning(f"Error unsubscribing from {uuid}: {e}")

        self._notification_callbacks.clear()

    async def discover_sensors(self, timeout: float = 2.0) -> dict[str, bool]:
        """Discover which sensors are available on the connected device.

        This method checks which BLE characteristics are available on the
        device by examining the GATT services and attempting to read each
        characteristic.

        Args:
            timeout: Timeout for each characteristic read attempt.

        Returns:
            Dictionary mapping sensor type names to availability (True/False).
        """
        await self._ensure_connected()

        availability: dict[str, bool] = {}

        # First, check which characteristics exist in GATT
        available_chars: set[str] = set()
        try:
            for service in self._client.services:
                for char in service.characteristics:
                    available_chars.add(char.uuid.upper())
        except Exception as e:
            logger.warning(f"Error enumerating GATT services: {e}")

        # Check each known sensor characteristic
        for uuid, sensor_type in UUID_TO_SENSOR_TYPE.items():
            uuid_upper = uuid.upper()

            # First check if characteristic exists
            if uuid_upper not in available_chars:
                availability[sensor_type] = False
                logger.debug(f"Sensor {sensor_type} not available (no characteristic)")
                continue

            # Try to read the characteristic to verify it works
            try:
                await asyncio.wait_for(
                    self._client.read_gatt_char(uuid),
                    timeout=timeout,
                )
                availability[sensor_type] = True
                logger.debug(f"Sensor {sensor_type} available")
            except asyncio.TimeoutError:
                availability[sensor_type] = False
                logger.debug(f"Sensor {sensor_type} timed out")
            except BleakError as e:
                availability[sensor_type] = False
                logger.debug(f"Sensor {sensor_type} not available: {e}")
            except Exception as e:
                availability[sensor_type] = False
                logger.warning(f"Unexpected error probing {sensor_type}: {e}")

        return availability

    async def get_available_sensor_types(self) -> list[str]:
        """Get list of available sensor types.

        Returns:
            List of sensor type names that are available on the device.
        """
        availability = await self.discover_sensors()
        return [sensor_type for sensor_type, available in availability.items() if available]

    async def capture_audio(
        self,
        duration_seconds: float,
        sample_rate: int = 16000,
    ) -> AudioData:
        """Capture raw audio from the Arduino PDM microphone via BLE.

        This method uses BLE characteristics for audio streaming:
        - AUDIO_CONTROL_UUID: Write duration to start capture
        - AUDIO_STREAM_UUID: Subscribe to receive audio data chunks

        IMPORTANT: This requires Arduino firmware that supports BLE audio streaming.
        The default firmware only sends audio_level (dB). See the firmware
        documentation for how to enable raw audio streaming.

        Due to BLE MTU limitations, audio is streamed in small chunks.
        This is slower than serial but works wirelessly.

        Args:
            duration_seconds: Duration of audio to capture (0.1 to 5 seconds).
                            BLE is limited to shorter captures due to bandwidth.
            sample_rate: Expected sample rate (default 16000 Hz).

        Returns:
            AudioData containing raw PCM samples.

        Raises:
            ValueError: If duration is out of valid range.
            ConnectionError: If not connected to hardware.
            NotImplementedError: If Arduino firmware doesn't support BLE audio.
            asyncio.TimeoutError: If audio capture times out.
        """
        # Validate duration - BLE has tighter limits due to bandwidth
        if duration_seconds < 0.1:
            raise ValueError("Duration must be at least 0.1 seconds")
        if duration_seconds > 5.0:
            raise ValueError(
                "Duration must be at most 5 seconds for BLE. "
                "Use serial connection for longer captures."
            )

        await self._ensure_connected()

        # Check if audio streaming characteristics exist
        available_chars: set[str] = set()
        try:
            for service in self._client.services:
                for char in service.characteristics:
                    available_chars.add(char.uuid.upper())
        except Exception as e:
            logger.warning(f"Error enumerating GATT services: {e}")

        control_uuid_upper = AUDIO_CONTROL_UUID.upper()
        stream_uuid_upper = AUDIO_STREAM_UUID.upper()

        if control_uuid_upper not in available_chars or stream_uuid_upper not in available_chars:
            raise NotImplementedError(
                "Arduino firmware does not support BLE audio streaming. "
                "The required characteristics (AUDIO_CONTROL, AUDIO_STREAM) are not present. "
                "Either update the firmware or use serial connection for audio capture."
            )

        duration_ms = int(duration_seconds * 1000)
        expected_samples = int(duration_seconds * sample_rate)
        expected_bytes = expected_samples * 2

        logger.info(
            f"Starting BLE audio capture: {duration_seconds}s, "
            f"expecting ~{expected_samples} samples ({expected_bytes} bytes)"
        )

        # Buffer for collecting audio chunks
        audio_buffer = bytearray()
        capture_complete = asyncio.Event()
        capture_error: Optional[Exception] = None

        def audio_notification_handler(sender, data: bytes):
            """Handle incoming audio data chunks."""
            nonlocal capture_error

            try:
                # Check for end marker (4-byte magic: 0xFFFFFFFF)
                if len(data) == 4 and data == b'\xff\xff\xff\xff':
                    capture_complete.set()
                    return

                # Check for error marker (starts with 0xEE)
                if len(data) > 0 and data[0] == 0xEE:
                    error_msg = data[1:].decode('utf-8', errors='ignore')
                    capture_error = RuntimeError(f"Arduino audio error: {error_msg}")
                    capture_complete.set()
                    return

                # Append audio data
                audio_buffer.extend(data)

            except Exception as e:
                logger.error(f"Error in audio notification handler: {e}")
                capture_error = e
                capture_complete.set()

        try:
            # Subscribe to audio stream notifications
            await self._client.start_notify(AUDIO_STREAM_UUID, audio_notification_handler)

            # Send capture command: write duration_ms as 4-byte little-endian int
            command = struct.pack('<I', duration_ms)
            await self._client.write_gatt_char(AUDIO_CONTROL_UUID, command)

            logger.debug(f"Audio capture command sent, waiting for data...")

            # Wait for capture to complete with timeout
            # Timeout = capture duration + 2 seconds overhead
            timeout = duration_seconds + 2.0

            try:
                await asyncio.wait_for(capture_complete.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                logger.warning(
                    f"BLE audio capture timeout after {len(audio_buffer)} bytes "
                    f"(expected {expected_bytes})"
                )

            # Check for errors
            if capture_error:
                raise capture_error

        finally:
            # Always unsubscribe from notifications
            try:
                await self._client.stop_notify(AUDIO_STREAM_UUID)
            except BleakError as e:
                logger.warning(f"Error stopping audio notifications: {e}")

        # Calculate actual duration
        actual_duration = len(audio_buffer) / 2 / sample_rate

        logger.info(
            f"BLE audio capture complete: {len(audio_buffer)} bytes, "
            f"{actual_duration:.2f}s actual duration"
        )

        return AudioData(
            samples=bytes(audio_buffer),
            sample_rate=sample_rate,
            channels=1,
            bits_per_sample=16,
            duration_seconds=actual_duration,
            timestamp=datetime.now(),
        )
