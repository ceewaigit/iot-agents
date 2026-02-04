"""Arduino command interface for bidirectional communication.

This module provides a high-level interface for sending commands to Arduino
and receiving structured responses using the CMD: protocol.

Protocol format:
- Commands: CMD:<action>:<args...>
- Responses: RSP:<action>:<status>:<data>
- Scheduled data: DATA:<sensor>=<value>
"""

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Optional, Union

logger = logging.getLogger(__name__)


class CommandStatus(Enum):
    """Status codes for command responses."""
    OK = "OK"
    ERROR = "ERROR"


@dataclass
class CommandResponse:
    """Structured response from an Arduino command."""

    command: str  # The command that was sent (READ, CONFIG, STATUS, SCHEDULE)
    status: CommandStatus  # OK or ERROR
    data: dict[str, Any] = field(default_factory=dict)  # Parsed data
    raw: str = ""  # Raw response string
    timestamp: datetime = field(default_factory=datetime.now)

    @property
    def success(self) -> bool:
        """Check if command was successful."""
        return self.status == CommandStatus.OK

    @property
    def error_message(self) -> Optional[str]:
        """Get error message if command failed."""
        if self.status == CommandStatus.ERROR:
            return self.data.get("error", self.raw)
        return None


@dataclass
class ScheduledData:
    """Data received from scheduled sensor readings."""

    sensor: str  # Sensor name (temp, humidity, accel, etc.)
    value: Any  # Parsed sensor value
    raw: str = ""  # Raw data string
    timestamp: datetime = field(default_factory=datetime.now)


class ArduinoCommander:
    """High-level command interface for Arduino communication.

    This class provides a structured way to send commands to Arduino
    and receive typed responses. It uses the CMD: protocol for
    bidirectional communication.

    Example:
        async with SerialClient() as serial:
            commander = ArduinoCommander(serial)

            # Read a specific sensor
            result = await commander.read_sensor("temp")
            print(f"Temperature: {result['temp']}C")

            # Get device status
            status = await commander.get_status()
            print(f"Uptime: {status['uptime_ms']}ms")

            # Configure update interval
            await commander.configure("interval", "100")

            # Schedule periodic readings
            await commander.schedule_reading("temp", 1000)
    """

    # Response pattern: RSP:<cmd>:<status>:<data>
    RESPONSE_PATTERN = re.compile(
        r'^RSP:(\w+):(\w+):?(.*)$',
        re.IGNORECASE
    )

    # Scheduled data pattern: DATA:<sensor>=<value>
    DATA_PATTERN = re.compile(
        r'^DATA:(\w+)=(.+)$',
        re.IGNORECASE
    )

    def __init__(
        self,
        serial_client,
        default_timeout: float = 5.0,
        max_retries: int = 3,
    ):
        """Initialize ArduinoCommander.

        Args:
            serial_client: A connected SerialClient instance.
            default_timeout: Default timeout for commands in seconds.
            max_retries: Maximum number of retries for failed commands.
        """
        self._serial = serial_client
        self._default_timeout = default_timeout
        self._max_retries = max_retries
        self._pending_commands: asyncio.Queue[tuple[str, asyncio.Future]] = asyncio.Queue()
        self._data_callbacks: list[Callable[[ScheduledData], None]] = []
        self._command_lock = asyncio.Lock()
        self._listener_task: Optional[asyncio.Task] = None
        self._stop_listener = False

    async def send_command(
        self,
        cmd: str,
        timeout: Optional[float] = None,
    ) -> CommandResponse:
        """Send a command and wait for response.

        Args:
            cmd: Full command string (e.g., "CMD:READ:temp").
            timeout: Timeout in seconds. Defaults to default_timeout.

        Returns:
            CommandResponse with parsed data.

        Raises:
            asyncio.TimeoutError: If response not received within timeout.
            ConnectionError: If not connected to Arduino.
            ValueError: If response cannot be parsed.
        """
        timeout = timeout or self._default_timeout

        # Ensure command has CMD: prefix
        if not cmd.upper().startswith("CMD:"):
            cmd = f"CMD:{cmd}"

        async with self._command_lock:
            # Drain any pending data from buffer
            await self._drain_buffer()

            # Send the command
            await self._serial._send_command(cmd)

            # Wait for response
            start_time = time.time()
            while True:
                elapsed = time.time() - start_time
                if elapsed >= timeout:
                    raise asyncio.TimeoutError(
                        f"Command '{cmd}' timed out after {timeout}s"
                    )

                remaining = timeout - elapsed
                try:
                    line = await asyncio.wait_for(
                        self._read_line(),
                        timeout=min(remaining, 1.0)
                    )

                    if not line:
                        continue

                    # Check for response
                    response = self._parse_response(line, cmd)
                    if response:
                        return response

                    # Check for scheduled data (ignore during command)
                    if line.upper().startswith("DATA:"):
                        # Queue for later processing
                        continue

                    # Skip debug/status lines
                    if self._is_noise_line(line):
                        continue

                except asyncio.TimeoutError:
                    # Inner timeout - keep trying until outer timeout
                    continue

        raise ValueError(f"No valid response received for command: {cmd}")

    async def read_sensor(self, sensor: str) -> dict[str, Any]:
        """Read a specific sensor immediately.

        Args:
            sensor: Sensor name (temp, humidity, pressure, light,
                   magnetometer, accel, gyro, etc.)

        Returns:
            Dictionary with sensor value(s).

        Raises:
            ValueError: If sensor is unavailable or unknown.
        """
        response = await self.send_command(f"READ:{sensor}")

        if not response.success:
            error = response.error_message or "unknown error"
            raise ValueError(f"Failed to read sensor '{sensor}': {error}")

        return response.data

    async def get_status(self) -> dict[str, Any]:
        """Get Arduino device status.

        Returns:
            Dictionary with device status including:
            - uptime_ms: Device uptime in milliseconds
            - sensors: Dict of sensor availability
            - config: Current configuration values
        """
        response = await self.send_command("STATUS")

        if not response.success:
            raise ValueError(f"Failed to get status: {response.error_message}")

        return response.data

    async def schedule_reading(
        self,
        sensor: str,
        interval_ms: int,
    ) -> bool:
        """Schedule hardware-level periodic sensor reads.

        When scheduled, the Arduino will automatically send DATA: messages
        at the specified interval without needing to poll.

        Args:
            sensor: Sensor name to schedule.
            interval_ms: Interval in milliseconds (0 to disable, min 10ms).

        Returns:
            True if scheduling was successful.

        Raises:
            ValueError: If sensor or interval is invalid.
        """
        response = await self.send_command(f"SCHEDULE:{sensor}:{interval_ms}")

        if not response.success:
            raise ValueError(
                f"Failed to schedule '{sensor}': {response.error_message}"
            )

        return True

    async def configure(self, param: str, value: str) -> bool:
        """Set a configuration parameter on the Arduino.

        Available parameters:
        - interval: Sensor update interval in milliseconds (10-60000)

        Args:
            param: Parameter name.
            value: Parameter value as string.

        Returns:
            True if configuration was successful.

        Raises:
            ValueError: If parameter or value is invalid.
        """
        response = await self.send_command(f"CONFIG:{param}:{value}")

        if not response.success:
            raise ValueError(
                f"Failed to set '{param}': {response.error_message}"
            )

        return True

    # =========================================================================
    # Output/Actuator Control Methods
    # =========================================================================

    async def list_outputs(self) -> dict[str, Any]:
        """List available controllable outputs (LEDs, relays, etc.).

        Returns:
            Dictionary with available outputs and their current states.
            Example: {"outputs": [{"name": "led", "type": "binary", "state": "off"}]}

        Raises:
            ValueError: If device doesn't support output listing.
        """
        try:
            response = await self.send_command("LIST_OUTPUTS")
            if not response.success:
                # Device may not support this command yet
                return {"outputs": [], "error": response.error_message}
            return response.data
        except asyncio.TimeoutError:
            return {"outputs": [], "error": "Device did not respond to LIST_OUTPUTS"}

    async def set_output(
        self,
        name: str,
        value: str | int,
    ) -> dict[str, Any]:
        """Set an output to a specific state.

        Args:
            name: Output identifier (e.g., 'led', 'relay1').
            value: Target state ('on', 'off', or numeric 0-255 for PWM).

        Returns:
            Dictionary with new state: {"name": "led", "state": "on"}

        Raises:
            ValueError: If output is unknown or value is invalid.
        """
        response = await self.send_command(f"SET:{name}:{value}")

        if not response.success:
            raise ValueError(
                f"Failed to set '{name}': {response.error_message}"
            )

        return {"name": name, "state": str(value), **response.data}

    async def get_output_state(self, name: str) -> dict[str, Any]:
        """Get current state of an output.

        Args:
            name: Output identifier (e.g., 'led', 'relay1').

        Returns:
            Dictionary with current state: {"name": "led", "state": "on"}

        Raises:
            ValueError: If output is unknown.
        """
        response = await self.send_command(f"GET:{name}")

        if not response.success:
            raise ValueError(
                f"Failed to get '{name}': {response.error_message}"
            )

        return {"name": name, **response.data}

    def subscribe_data(
        self,
        callback: Callable[[ScheduledData], None],
    ) -> None:
        """Subscribe to scheduled data notifications.

        The callback will be called whenever DATA: messages are received
        from scheduled sensor readings.

        Args:
            callback: Function to call with ScheduledData objects.
        """
        self._data_callbacks.append(callback)

    def unsubscribe_data(
        self,
        callback: Callable[[ScheduledData], None],
    ) -> None:
        """Unsubscribe from scheduled data notifications.

        Args:
            callback: Previously registered callback function.
        """
        if callback in self._data_callbacks:
            self._data_callbacks.remove(callback)

    async def start_data_listener(self) -> None:
        """Start background listener for scheduled data.

        This runs a background task that listens for DATA: messages
        and dispatches them to registered callbacks.
        """
        if self._listener_task is not None:
            return  # Already running

        self._stop_listener = False
        self._listener_task = asyncio.create_task(self._data_listener_loop())

    async def stop_data_listener(self) -> None:
        """Stop the background data listener."""
        self._stop_listener = True

        if self._listener_task is not None:
            self._listener_task.cancel()
            try:
                await self._listener_task
            except asyncio.CancelledError:
                pass
            self._listener_task = None

    async def _data_listener_loop(self) -> None:
        """Background loop for listening to scheduled data."""
        while not self._stop_listener:
            try:
                # Only read if we're not in the middle of a command
                if self._command_lock.locked():
                    await asyncio.sleep(0.01)
                    continue

                try:
                    line = await asyncio.wait_for(
                        self._read_line(),
                        timeout=0.1
                    )
                except asyncio.TimeoutError:
                    continue

                if not line:
                    continue

                # Check for DATA: messages
                data = self._parse_data(line)
                if data:
                    for callback in self._data_callbacks:
                        try:
                            callback(data)
                        except Exception as e:
                            logger.error(f"Data callback error: {e}")

            except Exception as e:
                logger.warning(f"Data listener error: {e}")
                await asyncio.sleep(0.1)

    async def _read_line(self, timeout: float = 2.0) -> str:
        """Read a line from the serial port with timeout.

        Args:
            timeout: Timeout in seconds for the read operation.

        Returns:
            Decoded line from serial port.

        Raises:
            asyncio.TimeoutError: If read times out.
        """
        loop = asyncio.get_event_loop()
        line = await asyncio.wait_for(
            loop.run_in_executor(None, self._serial._serial.readline),
            timeout=timeout
        )
        return line.decode('utf-8', errors='ignore').strip()

    async def _drain_buffer(self) -> None:
        """Drain any pending data from the serial buffer."""
        if not self._serial._serial:
            return

        loop = asyncio.get_event_loop()
        while self._serial._serial.in_waiting > 0:
            await loop.run_in_executor(
                None,
                lambda: self._serial._serial.read(self._serial._serial.in_waiting)
            )
            await asyncio.sleep(0.01)

    def _parse_response(
        self,
        line: str,
        expected_cmd: str,
    ) -> Optional[CommandResponse]:
        """Parse a response line into a CommandResponse.

        Args:
            line: Raw response line from Arduino.
            expected_cmd: The command we're expecting a response for.

        Returns:
            CommandResponse if line is a valid response, None otherwise.
        """
        match = self.RESPONSE_PATTERN.match(line)
        if not match:
            return None

        cmd = match.group(1).upper()
        status_str = match.group(2).upper()
        data_str = match.group(3) if match.group(3) else ""

        try:
            status = CommandStatus(status_str)
        except ValueError:
            status = CommandStatus.ERROR

        # Parse the data portion
        data = self._parse_data_string(data_str, status)

        return CommandResponse(
            command=cmd,
            status=status,
            data=data,
            raw=line,
        )

    def _parse_data_string(
        self,
        data_str: str,
        status: CommandStatus,
    ) -> dict[str, Any]:
        """Parse the data portion of a response.

        Args:
            data_str: Data string after RSP:CMD:STATUS:
            status: The response status.

        Returns:
            Dictionary with parsed data.
        """
        if not data_str:
            return {}

        # Check if it's JSON
        if data_str.startswith('{'):
            try:
                return json.loads(data_str)
            except json.JSONDecodeError:
                pass

        # Handle error messages
        if status == CommandStatus.ERROR:
            return {"error": data_str}

        # Parse key=value format (possibly with multiple comma-separated values)
        result = {}

        # Handle sensor=value format
        if '=' in data_str:
            # Find the first = to get the key
            eq_idx = data_str.index('=')
            key = data_str[:eq_idx]
            value_str = data_str[eq_idx + 1:]

            # Check if value is comma-separated (vector data)
            if ',' in value_str:
                try:
                    values = [float(v.strip()) for v in value_str.split(',')]
                    if len(values) == 3:
                        result[key] = {'x': values[0], 'y': values[1], 'z': values[2]}
                    else:
                        result[key] = values
                except ValueError:
                    result[key] = value_str
            else:
                # Try to convert to appropriate type
                result[key] = self._convert_value(value_str)
        else:
            result["raw"] = data_str

        return result

    def _parse_data(self, line: str) -> Optional[ScheduledData]:
        """Parse a DATA: message.

        Args:
            line: Raw data line from Arduino.

        Returns:
            ScheduledData if line is valid DATA: message, None otherwise.
        """
        match = self.DATA_PATTERN.match(line)
        if not match:
            return None

        sensor = match.group(1).lower()
        value_str = match.group(2)

        # Parse the value
        if ',' in value_str:
            # Vector data
            try:
                values = [float(v.strip()) for v in value_str.split(',')]
                if len(values) == 3:
                    value = {'x': values[0], 'y': values[1], 'z': values[2]}
                else:
                    value = values
            except ValueError:
                value = value_str
        else:
            value = self._convert_value(value_str)

        return ScheduledData(
            sensor=sensor,
            value=value,
            raw=line,
        )

    @staticmethod
    def _convert_value(value_str: str) -> Union[int, float, str]:
        """Convert a string value to appropriate type."""
        value_str = value_str.strip()

        # Try int first
        try:
            return int(value_str)
        except ValueError:
            pass

        # Try float
        try:
            return float(value_str)
        except ValueError:
            pass

        # Return as string
        return value_str

    @staticmethod
    def _is_noise_line(line: str) -> bool:
        """Check if a line is debug output or noise."""
        if not line:
            return True

        line_lower = line.lower()
        noise_indicators = [
            '[debug]', '[info]', 'initializing', 'connected',
            'disconnected', 'setup complete', 'waiting for',
            '===', '---', 'firmware'
        ]

        for indicator in noise_indicators:
            if indicator in line_lower:
                return True

        return False
