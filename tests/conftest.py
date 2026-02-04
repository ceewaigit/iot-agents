"""Shared pytest fixtures for IoT Agent tests."""

import asyncio
import json
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from iot_agent.config import Settings
from iot_agent.hardware.base import HardwareClient, SensorData
from iot_agent.storage.timeseries import TimeSeriesStore, SensorReading


# ============================================================================
# Mock Hardware Client
# ============================================================================


class MockBLEClient(HardwareClient):
    """Mock BLE client that returns fake sensor data for testing."""

    def __init__(
        self,
        temperature: float = 22.5,
        humidity: float = 45.0,
        pressure: float = 101325.0,
        light: float = 500.0,
        motion: bool = False,
        audio_level: float = 45.0,
        should_fail_connect: bool = False,
        should_fail_read: bool = False,
        available_sensors: list[str] | None = None,
    ):
        """Initialize mock BLE client with configurable sensor values.

        Args:
            temperature: Fixed temperature value to return
            humidity: Fixed humidity value to return
            pressure: Fixed pressure value to return
            light: Fixed light value to return
            motion: Fixed motion value to return
            audio_level: Fixed audio level (dB) to return from microphone sensor
            should_fail_connect: If True, connect() will return False
            should_fail_read: If True, read_sensors() will raise an error
            available_sensors: List of available sensor types (for dynamic discovery).
                               If None, all sensors are available.
        """
        self._temperature = temperature
        self._humidity = humidity
        self._pressure = pressure
        self._light = light
        self._motion = motion
        self._audio_level = audio_level
        self._should_fail_connect = should_fail_connect
        self._should_fail_read = should_fail_read
        self._connected = False
        self._read_count = 0
        # Default to all sensors if not specified (use `is None` to allow empty list)
        if available_sensors is None:
            self._available_sensors = [
                "temperature", "humidity", "pressure", "light", "motion", "audio_level"
            ]
        else:
            self._available_sensors = available_sensors

    async def connect(self) -> bool:
        """Simulate connection."""
        if self._should_fail_connect:
            return False
        self._connected = True
        return True

    async def disconnect(self) -> None:
        """Simulate disconnection."""
        self._connected = False

    def is_connected(self) -> bool:
        """Check if connected."""
        return self._connected

    async def read_sensors(self) -> SensorData:
        """Return configured sensor data."""
        if self._should_fail_read:
            raise ConnectionError("Mock sensor read failure")

        if not self._connected:
            raise ConnectionError("Not connected")

        self._read_count += 1
        return SensorData(
            temperature=self._temperature if "temperature" in self._available_sensors else None,
            humidity=self._humidity if "humidity" in self._available_sensors else None,
            pressure=self._pressure if "pressure" in self._available_sensors else None,
            light=self._light if "light" in self._available_sensors else None,
            motion=self._motion if "motion" in self._available_sensors else None,
            audio_level=self._audio_level if "audio_level" in self._available_sensors else None,
        )

    async def read_audio_level(self) -> float:
        """Read audio level from microphone sensor.

        Returns:
            Audio level in decibels (dB).

        Raises:
            ConnectionError: If not connected.
            RuntimeError: If audio sensor not available.
        """
        if not self._connected:
            raise ConnectionError("Not connected")
        if "audio_level" not in self._available_sensors:
            raise RuntimeError("Audio sensor not available")
        return self._audio_level

    def get_available_sensors(self) -> list[str]:
        """Return list of available sensor types (dynamic discovery).

        Returns:
            List of sensor type strings.
        """
        return list(self._available_sensors)

    def set_available_sensors(self, sensors: list[str]) -> None:
        """Set which sensors are available (for testing dynamic discovery).

        Args:
            sensors: List of sensor type strings.
        """
        self._available_sensors = sensors

    def set_values(
        self,
        temperature: float | None = None,
        humidity: float | None = None,
        pressure: float | None = None,
        light: float | None = None,
        motion: bool | None = None,
        audio_level: float | None = None,
    ) -> None:
        """Update sensor values for next read."""
        if temperature is not None:
            self._temperature = temperature
        if humidity is not None:
            self._humidity = humidity
        if pressure is not None:
            self._pressure = pressure
        if light is not None:
            self._light = light
        if motion is not None:
            self._motion = motion
        if audio_level is not None:
            self._audio_level = audio_level


# ============================================================================
# Mock LLM Client
# ============================================================================


@dataclass
class MockLLMResponse:
    """Mock LLM response structure."""

    content: str
    tool_calls: list[dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dict format matching LLMClient.complete() output."""
        result: dict[str, Any] = {
            "content": self.content,
            "role": "assistant",
        }
        if self.tool_calls:
            result["tool_calls"] = self.tool_calls
        return result


class MockLLMClient:
    """Mock LLM client for testing without API calls."""

    def __init__(self, responses: list[MockLLMResponse] | None = None):
        """Initialize with a list of canned responses.

        Args:
            responses: List of responses to return in order.
                       If exhausted, returns a default response.
        """
        self._responses = responses or []
        self._response_index = 0
        self._call_history: list[dict[str, Any]] = []
        self.model = "mock-model"
        self.provider = "mock"

    async def complete(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> dict[str, Any]:
        """Return next canned response or default."""
        # Record the call
        self._call_history.append({
            "messages": messages,
            "tools": tools,
            "temperature": temperature,
            "max_tokens": max_tokens,
        })

        # Get next response
        if self._response_index < len(self._responses):
            response = self._responses[self._response_index]
            self._response_index += 1
            return response.to_dict()

        # Default response
        return {"content": "I don't have a response configured.", "role": "assistant"}

    def add_response(self, response: MockLLMResponse) -> None:
        """Add a response to the queue."""
        self._responses.append(response)

    def reset(self) -> None:
        """Reset response index and call history."""
        self._response_index = 0
        self._call_history.clear()

    @property
    def call_count(self) -> int:
        """Number of times complete() was called."""
        return len(self._call_history)

    @property
    def last_call(self) -> dict[str, Any] | None:
        """Get the most recent call arguments."""
        return self._call_history[-1] if self._call_history else None


class MockLLMClientWithFallback:
    """Mock LLM client that simulates provider fallback behavior.

    This client simulates the behavior when a primary provider is exhausted
    (e.g., rate limited) and falls back to a secondary provider.
    """

    def __init__(
        self,
        primary_responses: list[MockLLMResponse] | None = None,
        fallback_responses: list[MockLLMResponse] | None = None,
        exhaust_primary_after: int = 2,
    ):
        """Initialize with primary and fallback responses.

        Args:
            primary_responses: Responses from primary provider.
            fallback_responses: Responses from fallback provider.
            exhaust_primary_after: Number of calls before primary is "exhausted".
        """
        self._primary_responses = primary_responses or []
        self._fallback_responses = fallback_responses or []
        self._primary_index = 0
        self._fallback_index = 0
        self._call_count = 0
        self._exhaust_primary_after = exhaust_primary_after
        self._call_history: list[dict[str, Any]] = []
        self._provider_history: list[str] = []
        self.model = "mock-model"
        self.provider = "mock-primary"
        self._is_primary_exhausted = False

    async def complete(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> dict[str, Any]:
        """Return response, switching to fallback when primary exhausted."""
        self._call_count += 1
        self._call_history.append({
            "messages": messages,
            "tools": tools,
            "temperature": temperature,
            "max_tokens": max_tokens,
        })

        # Check if primary is exhausted
        if self._call_count > self._exhaust_primary_after:
            self._is_primary_exhausted = True
            self.provider = "mock-fallback"
            self._provider_history.append("fallback")

            # Return from fallback responses
            if self._fallback_index < len(self._fallback_responses):
                response = self._fallback_responses[self._fallback_index]
                self._fallback_index += 1
                return response.to_dict()

            return {"content": "Fallback response (exhausted).", "role": "assistant"}

        # Return from primary responses
        self._provider_history.append("primary")
        if self._primary_index < len(self._primary_responses):
            response = self._primary_responses[self._primary_index]
            self._primary_index += 1
            return response.to_dict()

        return {"content": "Primary response (exhausted).", "role": "assistant"}

    @property
    def is_primary_exhausted(self) -> bool:
        """Check if primary provider is exhausted."""
        return self._is_primary_exhausted

    @property
    def call_count(self) -> int:
        """Number of times complete() was called."""
        return self._call_count

    @property
    def provider_history(self) -> list[str]:
        """History of which provider was used for each call."""
        return self._provider_history

    @property
    def fallback_call_count(self) -> int:
        """Number of calls that used the fallback provider."""
        return sum(1 for p in self._provider_history if p == "fallback")

    def reset(self) -> None:
        """Reset all state."""
        self._primary_index = 0
        self._fallback_index = 0
        self._call_count = 0
        self._call_history.clear()
        self._provider_history.clear()
        self._is_primary_exhausted = False
        self.provider = "mock-primary"


def create_tool_call_response(
    tool_name: str,
    arguments: dict[str, Any],
    tool_call_id: str = "call_001",
    content: str = "",
) -> MockLLMResponse:
    """Helper to create a response with a tool call."""
    return MockLLMResponse(
        content=content,
        tool_calls=[
            {
                "id": tool_call_id,
                "type": "function",
                "function": {
                    "name": tool_name,
                    "arguments": json.dumps(arguments),
                },
            }
        ],
    )


def create_multi_tool_call_response(
    tool_calls: list[tuple[str, dict[str, Any]]],
    content: str = "",
) -> MockLLMResponse:
    """Helper to create a response with multiple tool calls."""
    calls = []
    for i, (name, args) in enumerate(tool_calls):
        calls.append({
            "id": f"call_{i:03d}",
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(args),
            },
        })
    return MockLLMResponse(content=content, tool_calls=calls)


# ============================================================================
# Mock Telegram Bot Context
# ============================================================================


class MockTelegramMessage:
    """Mock Telegram message object."""

    def __init__(
        self,
        text: str = "",
        chat_id: int = 12345,
        user_id: int = 67890,
        username: str = "testuser",
    ):
        self.text = text
        self.chat = MagicMock()
        self.chat.id = chat_id
        self.from_user = MagicMock()
        self.from_user.id = user_id
        self.from_user.username = username
        self.bot = MagicMock()
        self.bot.send_chat_action = AsyncMock()
        self._answers: list[str] = []
        self._chat_actions: list[str] = []

    async def answer(self, text: str, **kwargs: Any) -> None:
        """Record answer calls."""
        self._answers.append(text)

    async def answer_chat_action(self, action: str) -> None:
        """Record chat action calls."""
        self._chat_actions.append(action)

    @property
    def answers(self) -> list[str]:
        """Get all recorded answers."""
        return self._answers

    @property
    def chat_actions(self) -> list[str]:
        """Get all recorded chat actions."""
        return self._chat_actions


class MockTelegramBot:
    """Mock Telegram bot for testing."""

    def __init__(self):
        self._sent_messages: list[dict[str, Any]] = []

    async def send_message(
        self,
        chat_id: int,
        text: str,
        **kwargs: Any,
    ) -> MagicMock:
        """Record sent messages."""
        self._sent_messages.append({
            "chat_id": chat_id,
            "text": text,
            **kwargs,
        })
        return MagicMock()

    @property
    def sent_messages(self) -> list[dict[str, Any]]:
        """Get all sent messages."""
        return self._sent_messages


# ============================================================================
# Mock Sensor Manager
# ============================================================================


class MockSensorManager:
    """Mock sensor manager for testing."""

    def __init__(self, mock_client: MockBLEClient | None = None):
        self._client = mock_client or MockBLEClient()
        self._connected = False
        self._last_reading: SensorData | None = None

    async def connect(self) -> bool:
        """Connect to mock hardware."""
        self._connected = await self._client.connect()
        return self._connected

    async def disconnect(self) -> None:
        """Disconnect from mock hardware."""
        await self._client.disconnect()
        self._connected = False

    def is_connected(self) -> bool:
        """Check if connected."""
        return self._connected

    async def read_sensors(self) -> SensorData:
        """Read all sensor values."""
        if not self._connected:
            raise ConnectionError("Not connected")
        data = await self._client.read_sensors()
        self._last_reading = data
        return data

    async def get_sensor_value(self, sensor_type: str) -> float | None:
        """Get a specific sensor value."""
        if not self._connected:
            return None
        data = await self._client.read_sensors()
        return getattr(data, sensor_type, None)

    async def read_audio_level(self) -> float:
        """Read audio level from microphone sensor.

        Returns:
            Audio level in decibels (dB).
        """
        if not self._connected:
            raise ConnectionError("Not connected")
        return await self._client.read_audio_level()

    async def get_status(self) -> dict[str, Any]:
        """Get connection status."""
        available = self._client.get_available_sensors() if self._connected else []
        return {
            "connected": self._connected,
            "connection_info": "MockSensorManager",
            "last_update": datetime.now().isoformat() if self._last_reading else "Never",
            "active_sensors": len(available) if self._connected else 0,
            "polling_interval": 60.0,
            "available_sensors": available,
        }

    async def list_sensors(self) -> list[dict[str, Any]]:
        """List available sensors (dynamic discovery)."""
        available = self._client.get_available_sensors() if self._connected else []

        # Build sensor list based on what's dynamically available
        all_sensors = [
            {"name": "Temperature", "type": "temperature", "unit": "C", "last_value": 22.5},
            {"name": "Humidity", "type": "humidity", "unit": "%", "last_value": 45.0},
            {"name": "Pressure", "type": "pressure", "unit": "Pa", "last_value": 101325},
            {"name": "Light", "type": "light", "unit": "lux", "last_value": 500.0},
            {"name": "Motion", "type": "motion", "unit": "bool", "last_value": False},
            {"name": "Audio Level", "type": "audio_level", "unit": "dB", "last_value": 45.0},
        ]

        # Mark sensors as active based on dynamic discovery
        sensors = []
        for sensor in all_sensors:
            sensor_copy = sensor.copy()
            sensor_copy["active"] = sensor["type"] in available
            sensors.append(sensor_copy)

        return sensors

    async def discover_sensors(self) -> list[str]:
        """Discover available sensors dynamically.

        Returns:
            List of available sensor type strings.
        """
        if not self._connected:
            return []
        return self._client.get_available_sensors()

    def get_available_sensor_types(self) -> list[str]:
        """Get list of available sensor types (synchronous).

        Returns:
            List of sensor type strings.
        """
        return self._client.get_available_sensors()


# ============================================================================
# Pytest Fixtures
# ============================================================================


@pytest.fixture
def mock_ble_client() -> MockBLEClient:
    """Create a mock BLE client with default sensor values."""
    return MockBLEClient(
        temperature=22.5,
        humidity=45.0,
        pressure=101325.0,
        light=500.0,
        motion=False,
        audio_level=45.0,
    )


@pytest.fixture
def mock_ble_client_with_audio() -> MockBLEClient:
    """Create a mock BLE client with audio sensor configured."""
    return MockBLEClient(
        temperature=22.5,
        humidity=45.0,
        pressure=101325.0,
        light=500.0,
        motion=False,
        audio_level=65.0,  # Moderate ambient noise level
        available_sensors=["temperature", "humidity", "audio_level"],
    )


@pytest.fixture
def mock_ble_client_limited_sensors() -> MockBLEClient:
    """Create a mock BLE client with limited sensor availability."""
    return MockBLEClient(
        temperature=22.5,
        humidity=45.0,
        available_sensors=["temperature", "humidity"],  # Only temp and humidity
    )


@pytest.fixture
def mock_ble_client_unavailable() -> MockBLEClient:
    """Create a mock BLE client that fails to connect."""
    return MockBLEClient(should_fail_connect=True)


@pytest.fixture
def mock_ble_client_read_error() -> MockBLEClient:
    """Create a mock BLE client that fails on sensor reads."""
    client = MockBLEClient(should_fail_read=True)
    return client


@pytest.fixture
def mock_llm_client() -> MockLLMClient:
    """Create a mock LLM client."""
    return MockLLMClient()


@pytest.fixture
def mock_llm_with_temperature_tool() -> MockLLMClient:
    """Create a mock LLM that calls get_sensor_reading then responds."""
    client = MockLLMClient([
        create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}),
        MockLLMResponse(content="The current temperature is 22.5 degrees Celsius."),
    ])
    return client


@pytest.fixture
def mock_llm_with_multiple_tools() -> MockLLMClient:
    """Create a mock LLM that calls multiple tools in sequence."""
    client = MockLLMClient([
        create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}),
        create_tool_call_response("get_sensor_reading", {"sensor_type": "humidity"}),
        MockLLMResponse(
            content="The temperature is 22.5C and humidity is 45%."
        ),
    ])
    return client


@pytest.fixture
def mock_llm_with_audio_tool() -> MockLLMClient:
    """Create a mock LLM that calls the audio level tool."""
    client = MockLLMClient([
        create_tool_call_response("get_sensor_reading", {"sensor_type": "audio_level"}),
        MockLLMResponse(content="The current audio level is 65 dB, indicating moderate ambient noise."),
    ])
    return client


@pytest.fixture
def mock_llm_with_fallback() -> MockLLMClientWithFallback:
    """Create a mock LLM client with fallback behavior."""
    return MockLLMClientWithFallback(
        primary_responses=[
            create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}),
            MockLLMResponse(content="Temperature from primary: 22.5C"),
        ],
        fallback_responses=[
            create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}),
            MockLLMResponse(content="Temperature from fallback: 22.5C"),
        ],
        exhaust_primary_after=2,
    )


@pytest.fixture
def mock_telegram_message() -> MockTelegramMessage:
    """Create a mock Telegram message."""
    return MockTelegramMessage(text="What's the temperature?")


@pytest.fixture
def mock_telegram_bot() -> MockTelegramBot:
    """Create a mock Telegram bot."""
    return MockTelegramBot()


@pytest.fixture
def mock_sensor_manager(mock_ble_client: MockBLEClient) -> MockSensorManager:
    """Create a mock sensor manager."""
    return MockSensorManager(mock_client=mock_ble_client)


@pytest.fixture
def temp_data_dir(tmp_path: Path) -> Path:
    """Create a temporary directory for storage tests."""
    data_dir = tmp_path / "test_data"
    data_dir.mkdir()
    return data_dir


@pytest.fixture
def in_memory_store() -> TimeSeriesStore:
    """Create an in-memory only TimeSeriesStore."""
    return TimeSeriesStore(
        data_dir=None,
        max_readings=100,
        max_hours=24,
        in_memory_only=True,
    )


@pytest.fixture
def persistent_store(temp_data_dir: Path) -> TimeSeriesStore:
    """Create a TimeSeriesStore with file persistence."""
    return TimeSeriesStore(
        data_dir=temp_data_dir,
        max_readings=100,
        max_hours=24,
        in_memory_only=False,
    )


@pytest.fixture
def mock_settings(temp_data_dir: Path) -> Settings:
    """Create mock settings for testing."""
    return Settings(
        telegram_bot_token="test_token_12345",  # type: ignore
        llm_provider="openai",
        llm_model="gpt-4o-mini",
        openai_api_key="test_api_key",  # type: ignore
        data_dir=temp_data_dir,
        use_serial=False,
        ble_device_name="TestDevice",
    )


@pytest.fixture
async def store_with_data(in_memory_store: TimeSeriesStore) -> TimeSeriesStore:
    """Create a store pre-populated with test data."""
    # Add some temperature readings
    for i in range(10):
        await in_memory_store.add_reading(
            SensorReading(
                sensor_type="temperature",
                value=20.0 + i * 0.5,
                unit="C",
            )
        )

    # Add some humidity readings
    for i in range(10):
        await in_memory_store.add_reading(
            SensorReading(
                sensor_type="humidity",
                value=40.0 + i,
                unit="%",
            )
        )

    return in_memory_store


# ============================================================================
# Event Loop Fixture
# ============================================================================


@pytest.fixture(scope="session")
def event_loop_policy():
    """Use default event loop policy."""
    return asyncio.DefaultEventLoopPolicy()
