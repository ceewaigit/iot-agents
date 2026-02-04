"""Serial port hardware client for sensor data."""

import asyncio
from typing import Any

from iot_agent.hardware.base import HardwareClient, SensorData


class SerialClient(HardwareClient):
    """Serial port client for reading sensor data."""

    def __init__(
        self,
        port: str,
        baudrate: int = 115200,
        timeout: float = 1.0,
    ):
        """Initialize serial client.

        Args:
            port: Serial port path (e.g., /dev/ttyUSB0)
            baudrate: Communication baud rate
            timeout: Read timeout in seconds
        """
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self._serial: Any = None
        self._connected = False
        self._lock = asyncio.Lock()

    async def connect(self) -> bool:
        """Connect to the serial port."""
        try:
            import serial

            loop = asyncio.get_event_loop()
            self._serial = await loop.run_in_executor(
                None,
                lambda: serial.Serial(
                    port=self.port, baudrate=self.baudrate, timeout=self.timeout
                ),
            )
            self._connected = self._serial.is_open
            return self._connected
        except Exception:
            self._connected = False
            return False

    async def disconnect(self) -> None:
        """Close the serial connection."""
        if self._serial:
            try:
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(None, self._serial.close)
            except Exception:
                pass
        self._connected = False

    def is_connected(self) -> bool:
        """Check if connected."""
        return self._connected and self._serial is not None and self._serial.is_open

    async def read_sensors(self) -> SensorData:
        """Read sensor data from serial port.

        Expects CSV format: temperature,humidity,pressure,light,motion
        Example: 23.5,65.2,101325,450.0,0
        """
        if not self.is_connected():
            raise ConnectionError("Not connected to serial port")

        async with self._lock:
            # Read line in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            line = await asyncio.wait_for(
                loop.run_in_executor(None, self._read_line),
                timeout=5.0,
            )

        if not line:
            raise IOError("No data received from serial port")

        return self.parse_csv_line(line)

    def _read_line(self) -> str:
        """Read a line from serial port (blocking)."""
        if self._serial:
            return self._serial.readline().decode("utf-8").strip()
        return ""

    @staticmethod
    def parse_csv_line(line: str) -> SensorData:
        """Parse CSV sensor data line.

        Expected format: temperature,humidity,pressure,light,motion
        Fields can be empty or 'null' for missing values.
        """
        data = SensorData(raw=line)
        parts = line.split(",")

        try:
            if len(parts) > 0 and parts[0] and parts[0] != "null":
                data.temperature = float(parts[0])

            if len(parts) > 1 and parts[1] and parts[1] != "null":
                data.humidity = float(parts[1])

            if len(parts) > 2 and parts[2] and parts[2] != "null":
                data.pressure = float(parts[2])

            if len(parts) > 3 and parts[3] and parts[3] != "null":
                data.light = float(parts[3])

            if len(parts) > 4 and parts[4] and parts[4] != "null":
                raw_motion = parts[4].strip().lower()
                if raw_motion in ("1", "true", "yes", "on"):
                    data.motion = True
                elif raw_motion in ("0", "false", "no", "off"):
                    data.motion = False
                else:
                    # Fallback: treat non-zero numeric as motion detected
                    data.motion = float(raw_motion) != 0.0
        except (ValueError, IndexError):
            pass

        return data

    async def send_command(self, command: str) -> str:
        """Send a command and read the response.

        Args:
            command: Command string to send

        Returns:
            Response string from device
        """
        if not self.is_connected():
            raise ConnectionError("Not connected to serial port")

        async with self._lock:
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None, self._send_and_receive, command
            )
        return response

    def _send_and_receive(self, command: str) -> str:
        """Send command and receive response (blocking)."""
        if self._serial:
            self._serial.write(f"{command}\n".encode("utf-8"))
            return self._serial.readline().decode("utf-8").strip()
        return ""
