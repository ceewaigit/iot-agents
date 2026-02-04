"""Serial client for communicating with Arduino sensors via USB."""

import asyncio
import json
import logging
import re
import struct
import sys
import time
from datetime import datetime
from typing import Callable, Optional, Any

import serial
import serial.tools.list_ports
from serial import SerialException

from iot_agent.hardware.base import AudioData, SensorData

logger = logging.getLogger(__name__)

# Default serial settings for Arduino
# Note: Arduino Nano 33 BLE uses 115200 baud for serial communication
DEFAULT_BAUDRATE = 115200
DEFAULT_TIMEOUT = 1.0
DEFAULT_READ_RETRIES = 2  # Reduced from 3 to fit within 10s timeout
DEFAULT_READ_TIMEOUT = 1.5  # Reduced from 2.0 to fit within 10s timeout

# Patterns to filter out non-data lines from Arduino
# These are common debug/status messages that should be ignored
NON_DATA_PATTERNS = [
    r'^setup\s*complete',
    r'^waiting\s+for\s+connection',
    r'^initializ',
    r'^ready',
    r'^debug:',
    r'^info:',
    r'^warning:',
    r'^error:',
    r'^connected',
    r'^disconnected',
    r'^starting',
    r'^booting',
    r'^\[',  # Log lines starting with brackets like [INFO]
    r'^#',   # Comment lines
    r'^$',   # Empty lines
]
NON_DATA_REGEX = re.compile('|'.join(NON_DATA_PATTERNS), re.IGNORECASE)


def _is_numeric(s: str) -> bool:
    """Check if a string can be converted to a number."""
    try:
        float(s)
        return True
    except (ValueError, TypeError):
        return False


class SerialClient:
    """Serial client for connecting to and reading from Arduino sensors.

    This client uses pyserial to communicate with an Arduino device
    over USB serial connection. It provides the same interface as
    BLEClient for easy swapping between communication methods.

    The Arduino should send data in CSV format:
    "temp,humid,ax,ay,az,gx,gy,gz,mx,my,mz[,audio_level]"

    Example:
        async with SerialClient(port="/dev/ttyUSB0") as client:
            temp = await client.read_temperature()
            print(f"Temperature: {temp}C")
    """

    def __init__(
        self,
        port: Optional[str] = None,
        baudrate: int = DEFAULT_BAUDRATE,
        timeout: float = DEFAULT_TIMEOUT,
        auto_reconnect: bool = True,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ):
        """Initialize Serial client.

        Args:
            port: Serial port (e.g., "/dev/ttyUSB0", "COM3").
                 If None, will auto-detect Arduino.
            baudrate: Serial communication speed.
            timeout: Read timeout in seconds.
            auto_reconnect: Whether to automatically reconnect on disconnect.
            max_retries: Maximum number of connection retry attempts.
            retry_delay: Base delay between retries (uses exponential backoff).
        """
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.auto_reconnect = auto_reconnect
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        self._serial: Optional[serial.Serial] = None
        self._connected = False
        self._notification_callbacks: list[Callable] = []
        self._notification_task: Optional[asyncio.Task] = None
        self._last_reading: dict[str, Any] = {}
        self._reading_lock = asyncio.Lock()
        self._stop_notifications = False

    @property
    def is_connected(self) -> bool:
        """Check if client is currently connected."""
        return self._connected and self._serial is not None and self._serial.is_open

    async def __aenter__(self) -> "SerialClient":
        """Async context manager entry."""
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        await self.disconnect()

    async def connect(self) -> bool:
        """Connect to the serial port.

        Returns:
            True if connection successful, False otherwise.

        Raises:
            SerialException: If connection fails after all retries.
        """
        for attempt in range(self.max_retries):
            try:
                # Find port if not specified
                port = self.port or await self._find_arduino_port()
                if port is None:
                    logger.warning(
                        f"Arduino not found (attempt {attempt + 1}/{self.max_retries})"
                    )
                    await asyncio.sleep(self.retry_delay * (2 ** attempt))
                    continue

                # Open serial connection in executor to not block
                loop = asyncio.get_event_loop()
                self._serial = await loop.run_in_executor(
                    None,
                    lambda: serial.Serial(
                        port=port,
                        baudrate=self.baudrate,
                        timeout=self.timeout,
                    )
                )

                self._connected = True
                self.port = port  # Store detected port

                # Wait for Arduino to reset after connection
                await asyncio.sleep(2.0)

                # Flush any startup messages
                loop = asyncio.get_event_loop()
                in_waiting = await loop.run_in_executor(None, lambda: self._serial.in_waiting)
                if in_waiting:
                    await loop.run_in_executor(None, self._serial.reset_input_buffer)

                logger.info(f"Connected to {port} at {self.baudrate} baud")
                return True

            except SerialException as e:
                logger.error(f"Connection error (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay * (2 ** attempt))
                else:
                    raise

        return False

    async def disconnect(self) -> None:
        """Disconnect from the serial port."""
        self._connected = False
        self._stop_notifications = True

        # Cancel notification task
        if self._notification_task is not None:
            self._notification_task.cancel()
            try:
                await self._notification_task
            except asyncio.CancelledError:
                pass
            self._notification_task = None

        # Close serial connection
        if self._serial is not None:
            try:
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(None, self._serial.close)
            except SerialException as e:
                logger.warning(f"Error during disconnect: {e}")
            finally:
                self._serial = None

        logger.info("Disconnected from serial device")

    async def _find_arduino_port(self) -> Optional[str]:
        """Auto-detect Arduino serial port.

        Returns:
            Port string if found, None otherwise.
        """
        logger.debug("Scanning for Arduino...")

        loop = asyncio.get_event_loop()
        ports = await loop.run_in_executor(
            None, serial.tools.list_ports.comports
        )

        # Common Arduino identifiers
        arduino_identifiers = [
            'arduino',
            'ch340',  # Common Arduino clone chip
            'ch341',
            'ftdi',
            'usb serial',
            'usbserial',
            'usbmodem',
            'acm',
        ]

        for port in ports:
            port_info = f"{port.device} {port.description} {port.manufacturer or ''}"
            port_lower = port_info.lower()

            for identifier in arduino_identifiers:
                if identifier in port_lower:
                    logger.debug(f"Found Arduino at {port.device}")
                    return port.device

        # On macOS, check for /dev/cu.usbmodem* or /dev/cu.usbserial*
        if sys.platform == 'darwin':
            for port in ports:
                if 'usbmodem' in port.device or 'usbserial' in port.device:
                    return port.device

        # On Linux, check for /dev/ttyACM* or /dev/ttyUSB*
        if sys.platform.startswith('linux'):
            for port in ports:
                if 'ttyACM' in port.device or 'ttyUSB' in port.device:
                    return port.device

        return None

    async def _ensure_connected(self) -> None:
        """Ensure client is connected, reconnect if necessary."""
        if not self.is_connected:
            if self.auto_reconnect:
                await self.connect()
            else:
                raise ConnectionError("Not connected to serial device")

    async def _read_line(self, timeout: Optional[float] = None) -> str:
        """Read a line from serial port asynchronously.

        Args:
            timeout: Optional timeout in seconds. If None, uses DEFAULT_READ_TIMEOUT.

        Returns:
            Decoded string line.

        Raises:
            asyncio.TimeoutError: If read times out.
            SerialException: If serial communication fails.
        """
        await self._ensure_connected()

        timeout = timeout or DEFAULT_READ_TIMEOUT
        loop = asyncio.get_event_loop()

        try:
            line = await asyncio.wait_for(
                loop.run_in_executor(None, self._serial.readline),
                timeout=timeout,
            )
            return line.decode('utf-8').strip()
        except asyncio.TimeoutError:
            logger.warning(f"Serial read timed out after {timeout}s")
            raise
        except SerialException as e:
            logger.error(f"Error reading from serial: {e}")
            self._connected = False
            raise

    async def _read_data_line(
        self,
        timeout: Optional[float] = None,
        max_lines: int = 10,
    ) -> str:
        """Read a line from serial, filtering out debug/status messages.

        This method reads lines from the serial port and filters out
        non-data lines (debug output, status messages, etc.) until it
        finds a valid data line.

        Args:
            timeout: Total time budget (seconds) to find a valid data line.
            max_lines: Maximum number of lines to read before giving up.

        Returns:
            The first valid data line found.

        Raises:
            ValueError: If no valid data line found within max_lines.
            asyncio.TimeoutError: If the overall time budget is exceeded.
        """
        timeout = timeout if timeout is not None else DEFAULT_READ_TIMEOUT
        if timeout <= 0:
            raise asyncio.TimeoutError("No time budget remaining to read a data line")

        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout

        for i in range(max_lines):
            try:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise asyncio.TimeoutError("Timed out waiting for a valid data line")

                line = await self._read_line(timeout=remaining)

                # Skip empty lines
                if not line:
                    logger.debug(f"Skipping empty line (attempt {i+1}/{max_lines})")
                    continue

                # Skip non-data lines (debug output, status messages)
                if self._is_non_data_line(line):
                    logger.debug(f"Skipping non-data line: {line[:50]}...")
                    continue

                # Found a valid data line
                return line

            except asyncio.TimeoutError:
                raise

        raise ValueError(f"No valid data line found after {max_lines} attempts")

    @staticmethod
    def _is_non_data_line(line: str) -> bool:
        """Check if a line is a non-data line (debug output, status message, etc.).

        Args:
            line: The line to check.

        Returns:
            True if the line should be filtered out, False if it's valid data.
        """
        if not line:
            return True

        line = line.strip()
        if not line:
            return True

        # Check against known non-data patterns
        if NON_DATA_REGEX.match(line):
            return True

        # Detect JSON fragments (partial JSON that doesn't start with { or [)
        # These are signs of buffer synchronization issues
        first_char = line[0]
        if first_char in '}]:':
            # Starts with JSON closing/continuation chars - it's a fragment
            return True

        # Check for mid-JSON fragments like '"key":value' or 'value}'
        if first_char == '"' and '":' in line and not line.startswith('{"'):
            # Looks like a JSON key-value in the middle of an object
            return True

        # Valid JSON should start with { or [
        if line.startswith('{') or line.startswith('['):
            return False  # Likely JSON data

        # Valid CSV should start with a digit or minus (for negative numbers)
        if first_char.isdigit() or first_char == '-':
            # But check it's not a JSON fragment
            if '}' in line or '":' in line:
                return True  # It's a fragment like "0.061}"
            if ',' in line:
                # Check if it looks like CSV data
                parts = line.split(',')
                numeric_count = sum(1 for p in parts if _is_numeric(p.strip()))
                if numeric_count >= len(parts) * 0.5:  # At least 50% numeric
                    return False

        # If it doesn't look like valid data start, filter it
        # Lowercase letters at start often indicate mid-word fragments
        if first_char.islower():
            return True

        return False

    async def _send_command(self, command: str) -> None:
        """Send a command to the Arduino.

        Args:
            command: Command string to send.
        """
        await self._ensure_connected()

        loop = asyncio.get_event_loop()
        try:
            await loop.run_in_executor(
                None,
                lambda: self._serial.write(f"{command}\n".encode('utf-8'))
            )
        except SerialException as e:
            logger.error(f"Error writing to serial: {e}")
            self._connected = False
            raise

    async def _drain_buffer(self, quiet_period: float = 0.05, max_drain_time: float = 0.5) -> None:
        """Drain the serial buffer until it's been quiet for a period.

        This aggressively clears any buffered data from continuous streaming
        or leftover responses, ensuring we start fresh.

        Args:
            quiet_period: How long the buffer must be empty (seconds).
            max_drain_time: Maximum time to spend draining (seconds).
        """
        if not self._serial:
            return

        loop = asyncio.get_event_loop()
        start_time = time.time()
        last_data_time = start_time

        while True:
            elapsed = time.time() - start_time
            if elapsed > max_drain_time:
                logger.debug(f"Buffer drain timeout after {elapsed:.2f}s")
                break

            # Check if data is waiting (non-blocking)
            in_waiting = await loop.run_in_executor(None, lambda: self._serial.in_waiting)
            if in_waiting > 0:
                # Read and discard
                try:
                    await loop.run_in_executor(
                        None,
                        lambda: self._serial.read(in_waiting)
                    )
                    last_data_time = time.time()
                    logger.debug(f"Drained {in_waiting} bytes from buffer")
                except SerialException:
                    break
            else:
                # Buffer is empty - check if quiet long enough
                if time.time() - last_data_time >= quiet_period:
                    break

            await asyncio.sleep(0.01)

    async def _request_reading(
        self,
        retries: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        """Request and parse a full sensor reading from Arduino.

        Supports both CSV format: "temp,humid,ax,ay,az,gx,gy,gz,mx,my,mz"
        And JSON format: {"temp_c":..., "accel_g":{...}, ...}

        Args:
            retries: Number of retries on failure. Defaults to DEFAULT_READ_RETRIES.
            timeout: Timeout for each read attempt.

        Returns:
            Dictionary with all sensor values.

        Raises:
            ValueError: If all retries fail to get valid data.
        """
        retries = retries if retries is not None else DEFAULT_READ_RETRIES
        timeout = timeout or DEFAULT_READ_TIMEOUT
        last_error: Optional[Exception] = None

        async with self._reading_lock:
            for attempt in range(retries):
                try:
                    # Drain the buffer to clear any streaming data (reduced from 0.5s to 0.2s)
                    await self._drain_buffer(quiet_period=0.02, max_drain_time=0.2)

                    # Final buffer clear (non-blocking)
                    if self._serial:
                        loop = asyncio.get_event_loop()
                        in_waiting = await loop.run_in_executor(None, lambda: self._serial.in_waiting)
                        if in_waiting:
                            await loop.run_in_executor(None, self._serial.reset_input_buffer)

                    # Send request for data
                    await self._send_command("READ")
                    logger.debug("Sent READ command to Arduino")

                    # Wait for Arduino to process - give it enough time
                    await asyncio.sleep(0.15)

                    # Check what's in buffer before reading
                    if self._serial:
                        in_waiting = await loop.run_in_executor(None, lambda: self._serial.in_waiting)
                        logger.debug(f"Bytes waiting in buffer after READ: {in_waiting}")

                    # Read response, filtering out debug lines
                    line = await self._read_data_line(timeout=timeout)
                    logger.debug(f"Read line from Arduino: {line[:100] if line else 'EMPTY'}")

                    # Check if line looks like a fragment (doesn't start properly)
                    if self._is_fragment(line):
                        logger.warning(f"Received fragment, retrying: {line[:50]}...")
                        raise ValueError(f"Received data fragment: {line[:50]}")

                    # Try to parse - support both JSON and CSV formats
                    result = self._parse_response(line)

                    # Success - return the data
                    if attempt > 0:
                        logger.debug(f"Successfully read data after {attempt + 1} attempts")
                    return result

                except (ValueError, asyncio.TimeoutError) as e:
                    last_error = e
                    logger.warning(
                        f"Read attempt {attempt + 1}/{retries} failed: {e}"
                    )
                    if attempt < retries - 1:
                        # Exponential backoff before retry
                        await asyncio.sleep(0.2 * (2 ** attempt))
                    continue

                except SerialException as e:
                    # Serial errors are more serious - don't retry as aggressively
                    last_error = e
                    logger.error(f"Serial error during read: {e}")
                    self._connected = False
                    raise

            # All retries failed
            raise ValueError(
                f"Failed to read sensor data after {retries} attempts: {last_error}"
            )

    @staticmethod
    def _is_fragment(line: str) -> bool:
        """Check if a line appears to be a fragment of a larger message.

        Fragments typically:
        - Start with lowercase letter (continuation of JSON key)
        - Start with a number without context
        - Start with punctuation like }, ], :, or ,
        - Don't start with { for JSON or a number for CSV

        Args:
            line: The line to check.

        Returns:
            True if the line appears to be a fragment.
        """
        if not line:
            return True

        line = line.strip()
        if not line:
            return True

        first_char = line[0]

        # JSON should start with { or [
        if first_char in '{[':
            return False

        # CSV should start with a digit or minus sign (for negative numbers)
        if first_char.isdigit() or first_char == '-':
            # But check it's not a fragment like "0.061035152524709702}"
            # A valid CSV line shouldn't have JSON punctuation
            if '}' in line or '{' in line or '":' in line:
                return True
            return False

        # Fragments often start with these
        if first_char in '}]:,':
            return True

        # Lowercase start often indicates mid-word (like "gyro_dps":")
        if first_char.islower() and '"' in line:
            return True

        return False

    def _parse_response(self, line: str) -> dict[str, Any]:
        """Parse either JSON or CSV format response from Arduino.

        Args:
            line: Response line from Arduino.

        Returns:
            Dictionary with parsed sensor values.

        Raises:
            ValueError: If the line cannot be parsed.
        """
        line = line.strip()

        # Try JSON first if it looks like JSON
        if line.startswith('{'):
            return self._parse_json(line)

        # Otherwise try CSV
        return self._parse_csv(line)

    @staticmethod
    def _parse_json(line: str) -> dict[str, Any]:
        """Parse JSON format sensor data from Arduino.

        Handles various JSON formats that firmware might send.

        Args:
            line: JSON string from Arduino.

        Returns:
            Dictionary with parsed sensor values in normalized format.

        Raises:
            ValueError: If JSON is invalid or missing required fields.
        """
        try:
            data = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON response: {e}")

        result: dict[str, Any] = {}

        # Handle various JSON field naming conventions
        # Temperature
        for key in ['temperature', 'temp', 'temp_c', 'temperature_c']:
            if key in data:
                result['temperature'] = float(data[key])
                break

        # Humidity
        for key in ['humidity', 'humid', 'humidity_pct', 'rh']:
            if key in data:
                result['humidity'] = float(data[key])
                break

        # Accelerometer - might be nested or flat
        accel_data = None
        for key in ['accelerometer', 'accel', 'accel_g', 'acceleration']:
            if key in data:
                accel_data = data[key]
                break

        if accel_data:
            if isinstance(accel_data, dict):
                result['accelerometer'] = {
                    'x': float(accel_data.get('x', 0)),
                    'y': float(accel_data.get('y', 0)),
                    'z': float(accel_data.get('z', 0)),
                }
            elif isinstance(accel_data, list) and len(accel_data) >= 3:
                result['accelerometer'] = {
                    'x': float(accel_data[0]),
                    'y': float(accel_data[1]),
                    'z': float(accel_data[2]),
                }

        # Gyroscope - might be nested or flat
        gyro_data = None
        for key in ['gyroscope', 'gyro', 'gyro_dps', 'angular_velocity']:
            if key in data:
                gyro_data = data[key]
                break

        if gyro_data:
            if isinstance(gyro_data, dict):
                result['gyroscope'] = {
                    'x': float(gyro_data.get('x', 0)),
                    'y': float(gyro_data.get('y', 0)),
                    'z': float(gyro_data.get('z', 0)),
                }
            elif isinstance(gyro_data, list) and len(gyro_data) >= 3:
                result['gyroscope'] = {
                    'x': float(gyro_data[0]),
                    'y': float(gyro_data[1]),
                    'z': float(gyro_data[2]),
                }

        # Magnetometer - might be nested or flat
        mag_data = None
        for key in ['magnetometer', 'mag', 'mag_ut', 'magnetic_field']:
            if key in data:
                mag_data = data[key]
                break

        if mag_data:
            if isinstance(mag_data, dict):
                result['magnetometer'] = {
                    'x': float(mag_data.get('x', 0)),
                    'y': float(mag_data.get('y', 0)),
                    'z': float(mag_data.get('z', 0)),
                }
            elif isinstance(mag_data, list) and len(mag_data) >= 3:
                result['magnetometer'] = {
                    'x': float(mag_data[0]),
                    'y': float(mag_data[1]),
                    'z': float(mag_data[2]),
                }

        # Audio level
        for key in ['audio_level', 'audio', 'sound_level', 'mic_level']:
            if key in data:
                result['audio_level'] = float(data[key])
                break

        if not result:
            raise ValueError(f"No recognized sensor fields in JSON: {line[:100]}")

        return result

    @staticmethod
    def _parse_csv(line: str) -> dict[str, Any]:
        """Parse CSV format sensor data from Arduino.

        Expected format: "temp,humid,ax,ay,az,gx,gy,gz,mx,my,mz[,audio_level[,pressure[,light[,proximity]]]]"

        Args:
            line: CSV string from Arduino.

        Returns:
            Dictionary with parsed sensor values.

        Raises:
            ValueError: If the line is empty, not valid CSV, or has insufficient values.
        """
        # Check for empty input first
        if not line:
            raise ValueError("Empty response received from Arduino")

        line = line.strip()
        if not line:
            raise ValueError("Empty response received from Arduino (whitespace only)")

        # Check if it looks like a non-data line that slipped through
        if NON_DATA_REGEX.match(line):
            raise ValueError(f"Non-data line received: {line[:50]}")

        try:
            # Split and filter out empty parts (handles trailing commas, extra spaces)
            parts = [v.strip() for v in line.split(',')]
            parts = [v for v in parts if v]  # Remove empty strings

            if not parts:
                raise ValueError("No values found in CSV data")

            # Convert to floats, with better error handling
            values = []
            for i, v in enumerate(parts):
                try:
                    values.append(float(v))
                except ValueError:
                    # Log which specific value failed
                    raise ValueError(
                        f"Could not convert value at position {i} to float: '{v}'"
                    )

            if len(values) < 11:
                raise ValueError(
                    f"Expected at least 11 values, got {len(values)}. "
                    f"Data: {line[:100]}..."
                )

            result = {
                'temperature': values[0],
                'humidity': values[1],
                'accelerometer': {
                    'x': values[2],
                    'y': values[3],
                    'z': values[4],
                },
                'gyroscope': {
                    'x': values[5],
                    'y': values[6],
                    'z': values[7],
                },
                'magnetometer': {
                    'x': values[8],
                    'y': values[9],
                    'z': values[10],
                },
            }

            # BMM150 magnetometer error value detection
            # -32768 indicates sensor error (needs initialization or disconnected)
            # Using debug level since this is expected when magnetometer is not connected
            MAGNETOMETER_ERROR_VALUE = -32768.0
            mag_values = [values[8], values[9], values[10]]
            for i, (axis, val) in enumerate(zip(['x', 'y', 'z'], mag_values)):
                if val == MAGNETOMETER_ERROR_VALUE:
                    logger.debug(
                        f"Magnetometer {axis}-axis returned error value (-32768) - "
                        "sensor may need initialization or is disconnected"
                    )

            # Audio level is optional (12th value, index 11)
            if len(values) >= 12:
                result['audio_level'] = values[11]

            # Pressure is optional (13th value, index 12)
            if len(values) >= 13:
                result['pressure'] = values[12]

            # Light is optional (14th value, index 13)
            if len(values) >= 14:
                result['light'] = values[13]

            # Proximity is optional (15th value, index 14)
            if len(values) >= 15:
                result['proximity'] = values[14]

            return result

        except ValueError:
            # Re-raise ValueError as-is (our custom errors)
            raise
        except IndexError as e:
            logger.error(f"Index error parsing CSV data '{line}': {e}")
            raise ValueError(f"Invalid sensor data format (index error): {line[:100]}")

    async def read_temperature(self) -> float:
        """Read temperature sensor value.

        Returns:
            Temperature in degrees Celsius.
        """
        data = await self._request_reading()
        self._last_reading = data
        return data['temperature']

    async def read_humidity(self) -> float:
        """Read humidity sensor value.

        Returns:
            Relative humidity percentage.
        """
        data = await self._request_reading()
        self._last_reading = data
        return data['humidity']

    async def read_accelerometer(self) -> dict[str, float]:
        """Read accelerometer sensor values.

        Returns:
            Dictionary with 'x', 'y', 'z' acceleration values in g.
        """
        data = await self._request_reading()
        self._last_reading = data
        return data['accelerometer']

    async def read_gyroscope(self) -> dict[str, float]:
        """Read gyroscope sensor values.

        Returns:
            Dictionary with 'x', 'y', 'z' angular velocity in degrees/second.
        """
        data = await self._request_reading()
        self._last_reading = data
        return data['gyroscope']

    async def read_magnetometer(self) -> dict[str, float]:
        """Read magnetometer sensor values.

        Returns:
            Dictionary with 'x', 'y', 'z' magnetic field values in uT.
        """
        data = await self._request_reading()
        self._last_reading = data
        return data['magnetometer']

    async def read_audio_level(self) -> float:
        """Read audio level from microphone sensor.

        Returns:
            Audio level value (typically 0-1023 or normalized 0-1).
        """
        data = await self._request_reading()
        self._last_reading = data
        if 'audio_level' not in data:
            raise ValueError("Audio level not available in sensor data")
        return data['audio_level']

    async def read_pressure(self) -> float:
        """Read pressure sensor value.

        Returns:
            Pressure in Pascals (Pa).
        """
        data = await self._request_reading()
        self._last_reading = data
        if 'pressure' not in data:
            raise ValueError("Pressure not available in sensor data")
        return data['pressure']

    async def read_light(self) -> float:
        """Read light sensor value.

        Returns:
            Light level (approximate lux from APDS9960 color sensor).
        """
        data = await self._request_reading()
        self._last_reading = data
        if 'light' not in data:
            raise ValueError("Light not available in sensor data")
        return data['light']

    async def read_proximity(self) -> int:
        """Read proximity sensor value.

        Returns:
            Proximity value (0-255, lower = closer).
        """
        data = await self._request_reading()
        self._last_reading = data
        if 'proximity' not in data:
            raise ValueError("Proximity not available in sensor data")
        return int(data['proximity'])

    async def read_sensors(
        self,
        retries: int = DEFAULT_READ_RETRIES,
        timeout: Optional[float] = None,
    ) -> SensorData:
        """Read sensor data from serial device.

        Sends READ command to Arduino and parses CSV response into SensorData.
        CSV format: temperature,humidity,accel_x,accel_y,accel_z,gyro_x,gyro_y,gyro_z,mag_x,mag_y,mag_z,audio_level

        Args:
            retries: Number of retries on failure.
            timeout: Timeout for each read attempt.

        Returns:
            SensorData containing all sensor readings.

        Raises:
            ConnectionError: If not connected to hardware.
            ValueError: If reading fails after all retries.
        """
        # Use _request_reading which correctly sends READ command and parses CSV
        data = await self._request_reading(retries=retries, timeout=timeout)

        # Convert dictionary to SensorData
        sensor_data = SensorData(raw=str(data))

        # Map fields from _request_reading response
        if 'temperature' in data:
            sensor_data.temperature = data['temperature']

        if 'humidity' in data:
            sensor_data.humidity = data['humidity']

        if 'accelerometer' in data:
            sensor_data.accelerometer = data['accelerometer']

        if 'gyroscope' in data:
            sensor_data.gyroscope = data['gyroscope']

        if 'magnetometer' in data:
            sensor_data.magnetometer = data['magnetometer']

        if 'audio_level' in data:
            sensor_data.audio_level = data['audio_level']

        if 'pressure' in data:
            sensor_data.pressure = data['pressure']

        if 'light' in data:
            sensor_data.light = data['light']

        if 'proximity' in data:
            sensor_data.proximity = int(data['proximity'])

        # Store last reading for caching
        self._last_reading = data

        return sensor_data

    async def subscribe_notifications(
        self,
        callback: Callable[[str, Any], None],
        interval: float = 0.1,
    ) -> None:
        """Subscribe to notifications for real-time sensor updates.

        This starts a background task that polls the Arduino at the
        specified interval and calls the callback with new data.

        Args:
            callback: Function to call with (sensor_type, value) on updates.
            interval: Polling interval in seconds.
        """
        self._notification_callbacks.append(callback)
        self._stop_notifications = False

        if self._notification_task is None:
            self._notification_task = asyncio.create_task(
                self._notification_loop(interval)
            )

    async def _notification_loop(self, interval: float) -> None:
        """Background loop for polling sensor data."""
        while not self._stop_notifications:
            try:
                data = await self._request_reading()
                self._last_reading = data

                # Call all registered callbacks
                for callback in self._notification_callbacks:
                    for sensor_type, value in data.items():
                        try:
                            callback(sensor_type, value)
                        except Exception as e:
                            logger.error(f"Callback error: {e}")

            except (SerialException, ValueError, ConnectionError) as e:
                logger.warning(f"Notification loop error: {e}")
                if self.auto_reconnect:
                    await asyncio.sleep(self.retry_delay)
                    try:
                        await self.connect()
                    except SerialException:
                        pass
                else:
                    break

            await asyncio.sleep(interval)

    async def unsubscribe_notifications(self) -> None:
        """Unsubscribe from notifications and stop polling."""
        self._stop_notifications = True
        self._notification_callbacks.clear()

        if self._notification_task is not None:
            self._notification_task.cancel()
            try:
                await self._notification_task
            except asyncio.CancelledError:
                pass
            self._notification_task = None

    async def discover_sensors(self, timeout: float = 2.0) -> dict[str, bool]:
        """Discover which sensors are available on the connected Arduino.

        This method sends a DISCOVER command to the Arduino and parses
        the response to determine available sensors. If the Arduino doesn't
        support the DISCOVER command, it falls back to probing each sensor.

        Expected DISCOVER response format (JSON):
        {"sensors": ["temperature", "humidity", "accelerometer", ...]}

        Or CSV format:
        SENSORS:temperature,humidity,accelerometer,...

        Args:
            timeout: Timeout for the discovery command.

        Returns:
            Dictionary mapping sensor type names to availability (True/False).
        """
        await self._ensure_connected()

        # Known sensor types (matching what Nano 33 BLE Sense Rev2 can provide)
        all_sensors = [
            "temperature", "humidity", "pressure", "light", "proximity",
            "accelerometer", "gyroscope", "magnetometer", "audio_level"
        ]
        availability: dict[str, bool] = {s: False for s in all_sensors}

        # Try DISCOVER command first
        try:
            async with self._reading_lock:
                await self._send_command("DISCOVER")

                # Read response with timeout
                loop = asyncio.get_event_loop()
                line = await asyncio.wait_for(
                    loop.run_in_executor(None, self._serial.readline),
                    timeout=timeout,
                )
                line = line.decode('utf-8').strip()

                if line:
                    # Try JSON format first
                    if line.startswith('{'):
                        data = json.loads(line)
                        if "sensors" in data:
                            for sensor in data["sensors"]:
                                if sensor in availability:
                                    availability[sensor] = True
                            return availability

                    # Try CSV format: SENSORS:temp,humid,...
                    if line.upper().startswith("SENSORS:"):
                        sensors_list = line[8:].split(',')
                        for sensor in sensors_list:
                            sensor = sensor.strip().lower()
                            if sensor in availability:
                                availability[sensor] = True
                        return availability

                    # Try to interpret as direct sensor list
                    sensors_list = line.split(',')
                    for sensor in sensors_list:
                        sensor = sensor.strip().lower()
                        if sensor in availability:
                            availability[sensor] = True
                    if any(availability.values()):
                        return availability

        except asyncio.TimeoutError:
            logger.debug("DISCOVER command timed out, falling back to probing")
        except Exception as e:
            logger.debug(f"DISCOVER command failed: {e}, falling back to probing")

        # Fall back to probing individual sensors
        return await self._probe_sensors(timeout)

    async def _probe_sensors(
        self,
        timeout: float = 2.0,
        max_attempts: int = 3,
    ) -> dict[str, bool]:
        """Probe sensors by attempting to read each one.

        This method is resilient to transient failures - it will retry
        multiple times before marking sensors as unavailable.

        Args:
            timeout: Timeout for each probe attempt.
            max_attempts: Maximum number of probe attempts before giving up.

        Returns:
            Dictionary mapping sensor type names to availability.
        """
        all_sensors = [
            "temperature", "humidity", "pressure", "light", "proximity",
            "accelerometer", "gyroscope", "magnetometer", "audio_level"
        ]

        # Try multiple times to get a successful reading
        last_error: Optional[Exception] = None

        for attempt in range(max_attempts):
            try:
                logger.debug(f"Probe attempt {attempt + 1}/{max_attempts}")

                # Clear buffer before probing (non-blocking)
                if self._serial:
                    loop = asyncio.get_event_loop()
                    in_waiting = await loop.run_in_executor(None, lambda: self._serial.in_waiting)
                    if in_waiting:
                        await loop.run_in_executor(None, self._serial.reset_input_buffer)

                data = await asyncio.wait_for(
                    self._request_reading(retries=1, timeout=timeout),
                    timeout=timeout + 1.0,  # Extra time for the wrapper
                )

                # Successfully got data - check which fields are present
                availability: dict[str, bool] = {}
                availability["temperature"] = "temperature" in data
                availability["humidity"] = "humidity" in data
                availability["pressure"] = "pressure" in data
                availability["accelerometer"] = "accelerometer" in data
                availability["gyroscope"] = "gyroscope" in data
                availability["magnetometer"] = "magnetometer" in data
                availability["light"] = "light" in data
                availability["proximity"] = "proximity" in data
                availability["audio_level"] = "audio_level" in data

                # Log what was found
                found = [s for s, v in availability.items() if v]
                if found:
                    logger.info(f"Probe successful. Found sensors: {', '.join(found)}")
                else:
                    logger.warning("Probe returned data but no recognized sensors")

                return availability

            except asyncio.TimeoutError:
                last_error = asyncio.TimeoutError(f"Probe timed out after {timeout}s")
                logger.warning(f"Probe attempt {attempt + 1} timed out")

            except ValueError as e:
                last_error = e
                logger.warning(f"Probe attempt {attempt + 1} got invalid data: {e}")

            except Exception as e:
                last_error = e
                logger.warning(f"Probe attempt {attempt + 1} failed: {e}")

            # Wait before retry with exponential backoff
            if attempt < max_attempts - 1:
                wait_time = 0.5 * (2 ** attempt)
                logger.debug(f"Waiting {wait_time}s before next probe attempt")
                await asyncio.sleep(wait_time)

        # All attempts failed - but don't immediately mark everything as unavailable
        # Instead, assume basic sensors might still be available (optimistic approach)
        logger.warning(
            f"All {max_attempts} probe attempts failed. Last error: {last_error}. "
            "Assuming basic sensors may still be available."
        )

        # Return an optimistic availability - mark common sensors as potentially available
        # This prevents the system from completely giving up on first failure
        availability = {s: False for s in all_sensors}

        # If we're connected, assume the basic sensors might work
        # The actual read methods will handle errors if they don't
        if self.is_connected:
            availability["temperature"] = True
            availability["humidity"] = True
            availability["accelerometer"] = True
            availability["gyroscope"] = True
            availability["magnetometer"] = True
            logger.info(
                "Assuming basic sensors (temperature, humidity, IMU) "
                "are available despite probe failure"
            )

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
        """Capture raw audio from the Arduino PDM microphone.

        This method sends an AUDIO command to the Arduino to initiate
        raw audio capture. The Arduino streams back raw 16-bit PCM samples.

        IMPORTANT: This requires Arduino firmware that supports the AUDIO command.
        The default firmware only sends audio_level (dB). See the firmware
        documentation for how to enable raw audio streaming.

        Protocol:
        1. Send: AUDIO <duration_ms>
        2. Arduino responds: AUDIO_START <num_samples> <sample_rate>
        3. Arduino streams: Binary 16-bit samples in chunks
        4. Arduino finishes: AUDIO_END

        Args:
            duration_seconds: Duration of audio to capture (0.1 to 10 seconds).
            sample_rate: Expected sample rate (default 16000 Hz).

        Returns:
            AudioData containing raw PCM samples.

        Raises:
            ValueError: If duration is out of valid range.
            ConnectionError: If not connected to hardware.
            NotImplementedError: If Arduino firmware doesn't support raw audio.
            asyncio.TimeoutError: If audio capture times out.
        """
        # Validate duration
        if duration_seconds < 0.1:
            raise ValueError("Duration must be at least 0.1 seconds")
        if duration_seconds > 10.0:
            raise ValueError("Duration must be at most 10 seconds")

        await self._ensure_connected()

        duration_ms = int(duration_seconds * 1000)
        expected_samples = int(duration_seconds * sample_rate)
        # 16-bit samples = 2 bytes per sample
        expected_bytes = expected_samples * 2

        logger.info(
            f"Starting audio capture: {duration_seconds}s, "
            f"expecting ~{expected_samples} samples ({expected_bytes} bytes)"
        )

        async with self._reading_lock:
            # Clear any pending data (non-blocking)
            if self._serial:
                loop = asyncio.get_event_loop()
                in_waiting = await loop.run_in_executor(None, lambda: self._serial.in_waiting)
                if in_waiting:
                    await loop.run_in_executor(None, self._serial.reset_input_buffer)

            # Send audio capture command
            await self._send_command(f"AUDIO {duration_ms}")

            # Wait for AUDIO_START response
            loop = asyncio.get_event_loop()
            start_time = time.time()

            # Read the start marker with timeout
            try:
                line = await asyncio.wait_for(
                    loop.run_in_executor(None, self._serial.readline),
                    timeout=2.0,
                )
                line = line.decode('utf-8').strip()
            except asyncio.TimeoutError:
                raise NotImplementedError(
                    "Arduino firmware does not support raw audio capture. "
                    "The AUDIO command timed out. See firmware documentation "
                    "for enabling raw audio streaming support."
                )

            # Check for AUDIO_START or error
            if not line.startswith("AUDIO_START"):
                if "ERROR" in line.upper() or "UNKNOWN" in line.upper():
                    raise NotImplementedError(
                        f"Arduino firmware does not support AUDIO command: {line}. "
                        "Raw audio capture requires firmware update."
                    )
                raise ValueError(f"Unexpected response to AUDIO command: {line}")

            # Parse AUDIO_START response: AUDIO_START <num_samples> <sample_rate>
            parts = line.split()
            if len(parts) >= 3:
                actual_samples = int(parts[1])
                actual_sample_rate = int(parts[2])
            else:
                actual_samples = expected_samples
                actual_sample_rate = sample_rate

            logger.debug(
                f"Audio capture started: {actual_samples} samples at {actual_sample_rate} Hz"
            )

            # Read binary audio data
            # Arduino will send chunks of binary data followed by AUDIO_END
            audio_buffer = bytearray()
            bytes_to_read = actual_samples * 2

            # Calculate timeout based on duration + overhead
            read_timeout = duration_seconds + 2.0

            try:
                while len(audio_buffer) < bytes_to_read:
                    # Check for timeout
                    if time.time() - start_time > read_timeout:
                        logger.warning(
                            f"Audio capture timeout after {len(audio_buffer)} bytes"
                        )
                        break

                    # Check if data is available (non-blocking)
                    in_waiting = await loop.run_in_executor(None, lambda: self._serial.in_waiting)
                    if in_waiting > 0:
                        # Read available data
                        bytes_to_fetch = min(in_waiting, bytes_to_read - len(audio_buffer))
                        chunk = await loop.run_in_executor(
                            None,
                            lambda: self._serial.read(bytes_to_fetch)
                        )

                        # Check for AUDIO_END marker in text
                        # (if it arrives as text instead of after binary)
                        if b"AUDIO_END" in chunk:
                            # Extract any binary data before the marker
                            end_idx = chunk.find(b"AUDIO_END")
                            if end_idx > 0:
                                audio_buffer.extend(chunk[:end_idx])
                            break

                        audio_buffer.extend(chunk)
                    else:
                        # Small delay to avoid busy-waiting
                        await asyncio.sleep(0.01)

                # Try to read AUDIO_END marker
                try:
                    end_line = await asyncio.wait_for(
                        loop.run_in_executor(None, self._serial.readline),
                        timeout=0.5,
                    )
                    end_line = end_line.decode('utf-8', errors='ignore').strip()
                    if "AUDIO_END" in end_line:
                        logger.debug("Audio capture completed successfully")
                except asyncio.TimeoutError:
                    logger.debug("No AUDIO_END marker received (may be embedded in data)")

            except Exception as e:
                logger.error(f"Error during audio capture: {e}")
                raise

        # Calculate actual duration
        actual_duration = len(audio_buffer) / 2 / actual_sample_rate

        logger.info(
            f"Audio capture complete: {len(audio_buffer)} bytes, "
            f"{actual_duration:.2f}s actual duration"
        )

        return AudioData(
            samples=bytes(audio_buffer),
            sample_rate=actual_sample_rate,
            channels=1,
            bits_per_sample=16,
            duration_seconds=actual_duration,
            timestamp=datetime.now(),
        )
