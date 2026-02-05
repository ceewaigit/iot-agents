"""MCP Server for IoT Agent sensors using FastMCP.

Run standalone: python -m iot_agent.mcp_server
Uses STDIO transport (default for Claude Desktop).

This module provides dynamic sensor discovery - when new sensors are added
to hardware, they automatically appear without code changes.

The server uses two levels of sensor registry:
1. Hardware-level registry (sensor_registry.py) - tracks actual hardware capabilities
2. LLM-level registry (tools.py) - tracks sensor metadata for AI interpretation

Additionally provides a Python code execution sandbox for data analysis and visualization.
"""
import random
import sys
import io
import base64
import traceback
import asyncio
import tempfile
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server use
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.figure import Figure

from mcp.server.fastmcp import FastMCP
from iot_agent.hardware.base import AudioData
from iot_agent.external.api_client import get_http_client
from iot_agent.external.discovery import get_api_discovery
from iot_agent.llm.tools import (
    CONDITION_THRESHOLDS,
    SensorRegistry,
    get_sensor_registry,
    dynamic_check_conditions_for,
    _interpret_temperature,
    _interpret_humidity,
    _interpret_audio_level,
    _interpret_pressure,
    _interpret_light,
    _interpret_motion,
    _interpret_accelerometer,
    _interpret_gyroscope,
    _interpret_magnetometer,
)
from iot_agent.hardware.sensor_registry import (
    get_registry as get_hw_registry,
    SensorRegistry as HardwareSensorRegistry,
)
from iot_agent.sandbox import (
    execute_python_code,
    get_libraries_available,
)
from iot_agent.visualization.d3_generator import D3VisualizationGenerator
from iot_agent.visualization.dashboard import (
    EnvironmentDashboardGenerator,
    create_environment_dashboard as _create_env_dashboard,
    SENSOR_CONFIG,
)

mcp = FastMCP("iot-sensors")


@runtime_checkable
class SensorManagerProtocol(Protocol):
    """Protocol for sensor manager injection (enables real hardware support)."""
    async def get_sensor_info(self) -> dict[str, Any]: ...
    async def read_sensors(self, sensor_types: list[str] | None = None) -> dict[str, Any]: ...
    async def probe_available_sensors(self) -> dict[str, bool]: ...
    async def capture_audio(self, duration_seconds: float) -> AudioData: ...


_sensor_manager: SensorManagerProtocol | None = None
_sensor_registry: SensorRegistry = get_sensor_registry()
_hw_registry: HardwareSensorRegistry = get_hw_registry()


def set_sensor_manager(manager: SensorManagerProtocol) -> None:
    """Inject a real SensorManager for hardware access."""
    global _sensor_manager
    _sensor_manager = manager


def set_sensor_registry(registry: SensorRegistry) -> None:
    """Inject a custom SensorRegistry."""
    global _sensor_registry
    _sensor_registry = registry


def set_hardware_registry(registry: HardwareSensorRegistry) -> None:
    """Inject a custom hardware SensorRegistry."""
    global _hw_registry
    _hw_registry = registry


async def _discover_sensors() -> dict[str, bool]:
    """Discover available sensors from hardware.

    Uses hardware-level discovery when a sensor manager is available,
    otherwise returns mock data.

    Returns:
        Dictionary mapping sensor types to availability (True/False).
    """
    if _sensor_manager:
        # Try to get hardware client for direct discovery
        client = getattr(_sensor_manager, '_client', None)
        if client:
            try:
                return await _hw_registry.discover_from_client(client)
            except Exception:
                pass

        # Fall back to sensor manager methods
        if hasattr(_sensor_manager, 'probe_available_sensors'):
            return await _sensor_manager.probe_available_sensors()

    # Mock mode
    mock_available = ["temperature", "accelerometer", "gyroscope", "magnetometer", "audio_level"]
    return {s: s in mock_available for s in _sensor_registry.get_sensor_types()}


def _mock_available() -> list[str]:
    """Mock available sensors - includes audio_level for demo."""
    return ["temperature", "accelerometer", "gyroscope", "magnetometer", "audio_level"]


def _mock_reading(sensor_type: str) -> dict[str, Any]:
    """Generate mock sensor reading with interpretation."""
    r = random.uniform
    timestamp = datetime.now().isoformat()

    sensor_info = _sensor_registry.get_sensor_info(sensor_type)
    if not sensor_info:
        return {"error": f"Unknown sensor type: {sensor_type}"}

    value_type = sensor_info.get('value_type', 'scalar')

    if value_type == 'scalar':
        if sensor_type == "temperature":
            value = round(20.0 + r(-5, 10), 2)
            status, interpretation = _interpret_temperature(value)
            return {"value": value, "unit": "celsius", "status": status, "interpretation": interpretation}
        elif sensor_type == "humidity":
            value = round(50.0 + r(-10, 20), 2)
            status, interpretation = _interpret_humidity(value)
            return {"value": value, "unit": "percent", "status": status, "interpretation": interpretation}
        elif sensor_type == "audio_level":
            value = round(35.0 + r(-15, 30), 2)
            status, interpretation = _interpret_audio_level(value)
            return {"value": value, "unit": "dB", "status": status, "interpretation": interpretation}
        elif sensor_type == "pressure":
            value = round(1013.0 + r(-20, 20), 2)
            status, interpretation = _interpret_pressure(value)
            return {"value": value, "unit": "hPa", "status": status, "interpretation": interpretation}
        elif sensor_type == "light":
            value = round(400.0 + r(-200, 400), 2)
            status, interpretation = _interpret_light(value)
            return {"value": value, "unit": "lux", "status": status, "interpretation": interpretation}
        else:
            # Generic scalar sensor
            range_info = sensor_info.get('range', (0, 100))
            mid = (range_info[0] + range_info[1]) / 2 if range_info else 50
            value = round(mid + r(-mid/4, mid/4), 2)
            return {"value": value, "unit": sensor_info.get('unit', 'unknown')}

    elif value_type == 'vector':
        if sensor_type == "accelerometer":
            x, y = round(r(-0.5, 0.5), 4), round(r(-0.5, 0.5), 4)
            z = round(9.8 + r(-0.1, 0.1), 4)
            status, interpretation = _interpret_accelerometer(x, y, z)
            return {"x": x, "y": y, "z": z, "unit": "m/s^2", "status": status, "interpretation": interpretation}
        elif sensor_type == "gyroscope":
            x, y, z = round(r(-5, 5), 4), round(r(-5, 5), 4), round(r(-5, 5), 4)
            status, interpretation = _interpret_gyroscope(x, y, z)
            return {"x": x, "y": y, "z": z, "unit": "deg/s", "status": status, "interpretation": interpretation}
        elif sensor_type == "magnetometer":
            x = round(20.0 + r(-5, 5), 4)
            y = round(5.0 + r(-3, 3), 4)
            z = round(45.0 + r(-5, 5), 4)
            status, interpretation = _interpret_magnetometer(x, y, z)
            return {"x": x, "y": y, "z": z, "unit": "uT", "status": status, "interpretation": interpretation}
        else:
            # Generic vector sensor
            x, y, z = [round(r(-1, 1), 4) for _ in range(3)]
            return {"x": x, "y": y, "z": z, "unit": sensor_info.get('unit', 'unknown')}

    elif value_type == 'boolean':
        value = random.random() > 0.9
        status, interpretation = _interpret_motion(value)
        return {"value": value, "unit": "boolean", "status": status, "interpretation": interpretation}

    return {"error": f"Unknown value type for sensor: {sensor_type}"}


def _assess(value: float, thresh: dict, margin: float) -> tuple[str, str | None]:
    """Assess value against thresholds. Returns (status, recommendation)."""
    if value < thresh["min"]:
        return ("warning" if thresh["min"] - value < margin else "critical", "Increase")
    if value > thresh["max"]:
        return ("warning" if value - thresh["max"] < margin else "critical", "Decrease")
    ideal = thresh.get("ideal", (thresh["min"] + thresh["max"]) / 2)
    return ("optimal" if abs(value - ideal) <= margin else "acceptable", None)


@mcp.tool()
async def list_sensors() -> dict[str, Any]:
    """List available sensors with their capabilities and availability status.

    This tool dynamically discovers which sensors are actually connected to
    the hardware and returns their current status. Always call this first
    to know what sensors you can use.

    Returns all known sensor types, which are available, and recommendations
    for adding missing sensors. Works dynamically with any sensor type.
    """
    # Try to get comprehensive info from real hardware first
    if _sensor_manager:
        if hasattr(_sensor_manager, 'get_sensor_info'):
            try:
                return await _sensor_manager.get_sensor_info()
            except Exception:
                pass

    # Use dynamic discovery
    availability = await _discover_sensors()
    available = [k for k, v in availability.items() if v]

    # Build sensor list combining hardware registry and LLM registry info
    sensors = []

    # Get hardware registry info (actual capabilities from connected hardware)
    hw_info = _hw_registry.get_all_sensor_info()
    hw_sensors = {s["type"]: s for s in hw_info.get("sensors", [])}

    # Combine with LLM registry info (interpretation metadata)
    for sensor_type, info in _sensor_registry.get_all_sensors().items():
        is_available = sensor_type in available

        # Get hardware-level info if available
        hw_sensor = hw_sensors.get(sensor_type, {})

        sensor_entry = {
            "type": sensor_type,
            "available": is_available,
            "capabilities": {
                "description": hw_sensor.get("capabilities", {}).get("description") or info.get("description", ""),
                "range": hw_sensor.get("capabilities", {}).get("range") or info.get("range"),
                "unit": hw_sensor.get("capabilities", {}).get("unit") or info.get("unit"),
                "value_type": info.get("value_type", "scalar"),
            },
        }

        if not is_available:
            # Include advice for missing sensors
            hw_advice = hw_sensor.get("advice", {})
            llm_hw_rec = _sensor_registry.get_hardware_recommendation(sensor_type)

            if hw_advice:
                sensor_entry["advice"] = hw_advice
            elif llm_hw_rec:
                sensor_entry["advice"] = {
                    "recommendation": llm_hw_rec.get("recommendation", "Check hardware recommendations"),
                    "upgrade_option": _hw_registry.UPGRADE_ADVICE,
                }

        sensors.append(sensor_entry)

    return {
        "sensors": sensors,
        "total": len(sensors),
        "available": len(available),
        "missing": len(sensors) - len(available),
        "discovery_method": "hardware" if _sensor_manager else "mock",
        "upgrade_advice": _hw_registry.UPGRADE_ADVICE if len(available) < len(sensors) else None,
    }


@mcp.tool()
async def read_sensors(sensor_types: list[str] | None = None) -> dict[str, Any]:
    """Read current values from sensors.

    Pass sensor_types to filter specific sensors, or None for all available.
    Works dynamically with any sensor type registered in the system.

    Only reads from sensors that are actually connected and available.
    Use list_sensors first to see what's available.

    Args:
        sensor_types: Optional list of sensor types to read. If None, reads all available.
    """
    if _sensor_manager:
        try:
            data = await _sensor_manager.read_sensors(sensor_types)
            # Handle different return formats
            if isinstance(data, dict):
                return data
            elif hasattr(data, 'to_dict'):
                readings = {}
                data_dict = data.to_dict(include_raw=False)
                for key, value in data_dict.items():
                    if key == 'timestamp':
                        continue
                    if value is not None:
                        sensor_info = _sensor_registry.get_sensor_info(key)
                        unit = sensor_info.get('unit', 'unknown') if sensor_info else 'unknown'
                        readings[key] = {"value": value, "unit": unit}
                return {"timestamp": datetime.now().isoformat(), "readings": readings}
        except Exception as e:
            return {"error": str(e), "timestamp": datetime.now().isoformat()}

    # Mock mode - use dynamic discovery to determine availability
    availability = await _discover_sensors()
    available = [k for k, v in availability.items() if v]

    all_sensor_types = _sensor_registry.get_sensor_types()
    types_to_read = sensor_types if sensor_types else all_sensor_types

    readings = {}
    for stype in types_to_read:
        if stype not in all_sensor_types:
            readings[stype] = {"error": f"Unknown sensor type: {stype}"}
        elif stype not in available:
            hw_rec = _sensor_registry.get_hardware_recommendation(stype)
            advice = hw_rec.get("recommendation", "Add sensor") if hw_rec else "Add sensor"
            readings[stype] = {"error": "Sensor not available", "advice": advice}
        else:
            readings[stype] = _mock_reading(stype)

    return {
        "timestamp": datetime.now().isoformat(),
        "readings": readings,
        "available_sensors": available,
    }


@mcp.tool()
async def check_conditions(purpose: str) -> dict[str, Any]:
    """Check if current conditions are suitable for a specific purpose.

    Works with any sensor that has defined thresholds for the given purpose.
    Dynamically handles new sensor types like audio_level, light, etc.

    Args:
        purpose: The purpose to check conditions for (e.g., 'cheese_storage',
                 'wine_storage', 'human_comfort', 'recording_studio', etc.)
    """
    return await dynamic_check_conditions_for(
        purpose=purpose,
        sensor_manager=_sensor_manager,
        sensor_registry=_sensor_registry,
    )


@mcp.tool()
async def suggest_hardware(sensor_type: str) -> dict[str, Any]:
    """Suggest hardware options for adding a missing sensor type.

    Works dynamically with any sensor type registered in the system.

    Args:
        sensor_type: The type of sensor to get recommendations for.
    """
    recs = _sensor_registry.get_hardware_recommendation(sensor_type)
    if not recs:
        return {
            "error": f"Unknown sensor type: {sensor_type}",
            "available_types": _sensor_registry.get_sensor_types(),
        }
    return {
        "sensor_type": sensor_type,
        "sensors": recs.get("sensors", []),
        "recommendation": recs.get("recommendation", ""),
        "where_to_buy": ["Amazon", "Adafruit", "SparkFun", "AliExpress"],
        "notes": [
            "All listed sensors work with 3.3V and 5V Arduino boards",
            "I2C sensors can share the same bus (easier wiring)",
            "Prices are approximate and may vary by vendor",
        ],
    }


@mcp.tool()
async def get_available_purposes() -> dict[str, Any]:
    """List all available purposes for condition checking.

    Returns all purposes that have defined thresholds and which sensors they use.
    """
    purposes = []
    for purpose_id, config in CONDITION_THRESHOLDS.items():
        # Extract which sensors are used
        sensor_thresholds = []
        for key, value in config.items():
            if isinstance(value, dict) and 'min' in value:
                sensor_thresholds.append({
                    "sensor": key,
                    "min": value["min"],
                    "max": value["max"],
                    "ideal": value.get("ideal"),
                    "unit": value.get("unit"),
                })

        purposes.append({
            "id": purpose_id,
            "name": config.get("name", purpose_id),
            "required_sensors": config.get("required_sensors", []),
            "recommended_sensors": config.get("recommended_sensors", []),
            "thresholds": sensor_thresholds,
        })

    return {
        "purposes": purposes,
        "total": len(purposes),
    }


@mcp.tool()
async def register_sensor(
    sensor_type: str,
    description: str,
    unit: str,
    value_type: str = "scalar",
    range_min: float | None = None,
    range_max: float | None = None,
) -> dict[str, Any]:
    """Register a new sensor type dynamically at runtime.

    This allows adding support for new sensor types without code changes.

    Args:
        sensor_type: Unique identifier for the sensor (e.g., 'co2', 'uv_index')
        description: Human-readable description of what the sensor measures
        unit: Unit of measurement (e.g., 'ppm', 'UV index')
        value_type: Type of value - 'scalar', 'vector', or 'boolean'
        range_min: Minimum expected value (optional)
        range_max: Maximum expected value (optional)
    """
    _sensor_registry.register_sensor(
        sensor_type=sensor_type,
        description=description,
        unit=unit,
        value_type=value_type,
        range_min=range_min,
        range_max=range_max,
    )

    return {
        "status": "registered",
        "sensor_type": sensor_type,
        "description": description,
        "unit": unit,
        "value_type": value_type,
        "range": (range_min, range_max) if range_min is not None else None,
        "message": f"Sensor '{sensor_type}' registered. It will appear in list_sensors and can be used with read_sensors.",
    }


@mcp.tool()
async def capture_audio(duration_seconds: float) -> dict[str, Any]:
    """Capture raw audio from the Arduino PDM microphone.

    Records raw 16-bit PCM audio at 16kHz from the Arduino's built-in
    PDM microphone. The audio data can be used for analysis, speech
    recognition, sound classification, or other audio processing tasks.

    IMPORTANT: This feature requires Arduino firmware that supports raw
    audio streaming. The default firmware only provides audio_level (dB).
    If you get a NotImplementedError, the firmware needs to be updated.

    The audio is returned as base64-encoded raw PCM data along with
    metadata about the recording format.

    Args:
        duration_seconds: Duration to record (0.1 to 10 seconds).
                         BLE connections are limited to 5 seconds max.
                         Serial connections support up to 10 seconds.

    Returns:
        Dictionary containing:
        - samples_base64: Base64-encoded raw 16-bit PCM samples
        - sample_rate: Sample rate in Hz (typically 16000)
        - channels: Number of audio channels (1 for mono)
        - bits_per_sample: Bits per sample (16)
        - duration_seconds: Actual duration captured
        - num_samples: Total number of samples
        - timestamp: ISO timestamp of capture
        - analysis: Basic audio analysis (RMS level, peak amplitude)

        Or error information if capture fails:
        - error: Error message
        - error_type: Type of error (e.g., "NotImplementedError")
        - firmware_info: Instructions for enabling raw audio support

    Example response:
        {
            "samples_base64": "AAAA...",
            "sample_rate": 16000,
            "channels": 1,
            "bits_per_sample": 16,
            "duration_seconds": 1.0,
            "num_samples": 16000,
            "timestamp": "2024-01-15T12:00:00",
            "analysis": {
                "rms_level": 0.15,
                "peak_amplitude": 0.45,
                "estimated_db": 42.5
            }
        }
    """
    # Validate duration
    if duration_seconds < 0.1:
        return {
            "error": "Duration must be at least 0.1 seconds",
            "error_type": "ValueError",
        }
    if duration_seconds > 10.0:
        return {
            "error": "Duration must be at most 10 seconds",
            "error_type": "ValueError",
        }

    # Check if we have a sensor manager
    if not _sensor_manager:
        return _mock_audio_capture(duration_seconds)

    # Check if the sensor manager supports audio capture
    if not hasattr(_sensor_manager, 'capture_audio'):
        return {
            "error": "Sensor manager does not support audio capture",
            "error_type": "NotImplementedError",
            "firmware_info": (
                "Raw audio capture requires Arduino firmware with AUDIO command support. "
                "See the firmware documentation for instructions on enabling this feature."
            ),
        }

    try:
        # Capture audio from hardware
        audio_data = await _sensor_manager.capture_audio(duration_seconds)

        # Convert to response format
        response = audio_data.to_dict()

        # Add basic audio analysis
        response["analysis"] = _analyze_audio(audio_data)

        return response

    except NotImplementedError as e:
        return {
            "error": str(e),
            "error_type": "NotImplementedError",
            "firmware_info": (
                "The Arduino firmware needs to be updated to support raw audio streaming. "
                "Required changes:\n"
                "- Serial: Add AUDIO command handler that streams raw PDM samples\n"
                "- BLE: Add AUDIO_CONTROL and AUDIO_STREAM characteristics\n"
                "See the firmware documentation for detailed instructions."
            ),
        }
    except asyncio.TimeoutError:
        return {
            "error": "Audio capture timed out",
            "error_type": "TimeoutError",
            "suggestion": "Try a shorter duration or check the hardware connection",
        }
    except Exception as e:
        return {
            "error": str(e),
            "error_type": type(e).__name__,
            "timestamp": datetime.now().isoformat(),
        }


def _mock_audio_capture(duration_seconds: float) -> dict[str, Any]:
    """Generate mock audio data for testing without hardware."""
    import struct
    import math

    sample_rate = 16000
    num_samples = int(duration_seconds * sample_rate)

    # Generate a simple test tone (440 Hz sine wave with some noise)
    samples = bytearray()
    for i in range(num_samples):
        t = i / sample_rate
        # 440 Hz sine wave at ~25% amplitude + random noise
        value = int(8192 * math.sin(2 * math.pi * 440 * t))
        # Add some random variation
        value += random.randint(-500, 500)
        # Clamp to 16-bit range
        value = max(-32768, min(32767, value))
        samples.extend(struct.pack('<h', value))

    # Create AudioData-like response
    audio_data = AudioData(
        samples=bytes(samples),
        sample_rate=sample_rate,
        channels=1,
        bits_per_sample=16,
        duration_seconds=duration_seconds,
        timestamp=datetime.now(),
    )

    response = audio_data.to_dict()
    response["analysis"] = _analyze_audio(audio_data)
    response["mock"] = True
    response["note"] = "This is simulated audio data (440 Hz test tone). Connect to real hardware for actual microphone capture."

    return response


def _analyze_audio(audio_data: AudioData) -> dict[str, Any]:
    """Perform basic analysis on captured audio."""
    import struct
    import math

    samples_bytes = audio_data.samples
    num_samples = len(samples_bytes) // 2

    if num_samples == 0:
        return {
            "rms_level": 0.0,
            "peak_amplitude": 0.0,
            "estimated_db": 0.0,
            "error": "No samples to analyze",
        }

    # Unpack samples
    samples = struct.unpack(f'<{num_samples}h', samples_bytes)

    # Calculate RMS (Root Mean Square)
    sum_squares = sum(s * s for s in samples)
    rms = math.sqrt(sum_squares / num_samples)

    # Normalize RMS to 0-1 range (16-bit audio max is 32767)
    rms_normalized = rms / 32767.0

    # Find peak amplitude
    peak = max(abs(s) for s in samples)
    peak_normalized = peak / 32767.0

    # Estimate dB level (using arbitrary reference)
    # This is approximate - proper dB calculation requires calibration
    if rms > 0:
        db_estimate = 20 * math.log10(rms / 100.0)  # Reference level ~100
        db_estimate = max(0, min(100, db_estimate + 50))  # Normalize to 0-100 range
    else:
        db_estimate = 0.0

    return {
        "rms_level": round(rms_normalized, 4),
        "peak_amplitude": round(peak_normalized, 4),
        "estimated_db": round(db_estimate, 1),
        "num_samples_analyzed": num_samples,
    }


# Chart output directory (configurable)
_chart_output_dir: Path | None = None


def set_chart_output_dir(path: Path) -> None:
    """Set the directory for saving chart files."""
    global _chart_output_dir
    _chart_output_dir = path


def _get_chart_output_dir() -> Path:
    """Get the chart output directory, creating it if needed."""
    if _chart_output_dir:
        _chart_output_dir.mkdir(parents=True, exist_ok=True)
        return _chart_output_dir
    # Default to temp directory
    return Path(tempfile.gettempdir())


def _parse_timestamps(timestamps: list[str] | list[float] | None) -> list[datetime] | None:
    """Parse timestamps from various formats to datetime objects."""
    if not timestamps:
        return None

    parsed = []
    for ts in timestamps:
        if isinstance(ts, (int, float)):
            # Unix timestamp
            parsed.append(datetime.fromtimestamp(ts))
        elif isinstance(ts, str):
            # ISO format or other string formats
            try:
                parsed.append(datetime.fromisoformat(ts.replace("Z", "+00:00")))
            except ValueError:
                # Try parsing as a simple date
                try:
                    parsed.append(datetime.strptime(ts, "%Y-%m-%d"))
                except ValueError:
                    parsed.append(datetime.strptime(ts, "%Y-%m-%d %H:%M:%S"))
        elif isinstance(ts, datetime):
            parsed.append(ts)
        else:
            raise ValueError(f"Unsupported timestamp format: {type(ts)}")

    return parsed


@mcp.tool()
async def create_chart(
    data: dict[str, Any],
    chart_type: Literal["line", "bar"] = "line",
    title: str = "Sensor Data",
    x_label: str | None = None,
    y_label: str | None = None,
    output_format: Literal["base64", "file"] = "file",
    filename: str | None = None,
    figsize: tuple[float, float] = (10, 6),
) -> dict[str, Any]:
    """Create a chart/visualization from sensor data.

    Generates line charts for time series data or bar charts for comparisons.
    Supports multiple data series on a single chart.

    Args:
        data: Chart data in one of these formats:
            - Single series: {"values": [1, 2, 3], "timestamps": ["2024-01-01", ...], "label": "Temperature"}
            - Multiple series: {"series": [{"values": [...], "label": "Temp"}, {"values": [...], "label": "Humidity"}], "timestamps": [...]}
            - Bar chart: {"categories": ["A", "B", "C"], "values": [10, 20, 30]} or with multiple series
            - Simplified: {"values": [1, 2, 3]} (auto-generates x-axis)
        chart_type: Type of chart - "line" for time series, "bar" for comparisons
        title: Chart title
        x_label: Label for x-axis (auto-detected if not provided)
        y_label: Label for y-axis (auto-detected if not provided)
        output_format: "base64" returns image as base64 string, "file" saves to disk
        filename: Custom filename (without extension). Auto-generated if not provided.
        figsize: Figure size as (width, height) in inches

    Returns:
        Dictionary with chart info:
        - If output_format="file": {"file_path": "/path/to/chart.png", "success": true}
        - If output_format="base64": {"image_base64": "...", "mime_type": "image/png", "success": true}

    Examples:
        # Line chart with timestamps
        create_chart(
            data={"timestamps": ["2024-01-01T00:00:00", "2024-01-01T01:00:00"],
                  "values": [22.5, 23.1],
                  "label": "Temperature"},
            chart_type="line",
            title="Temperature Over Time",
            y_label="Temperature (C)"
        )

        # Multi-series line chart
        create_chart(
            data={
                "timestamps": ["2024-01-01", "2024-01-02", "2024-01-03"],
                "series": [
                    {"values": [22, 23, 21], "label": "Temperature"},
                    {"values": [45, 50, 48], "label": "Humidity"}
                ]
            },
            chart_type="line",
            title="Environmental Conditions"
        )

        # Bar chart comparing sensors
        create_chart(
            data={"categories": ["Sensor A", "Sensor B", "Sensor C"],
                  "values": [25.5, 24.2, 26.1]},
            chart_type="bar",
            title="Temperature Comparison"
        )
    """
    try:
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)

        if chart_type == "line":
            _create_line_chart(ax, data, x_label, y_label)
        elif chart_type == "bar":
            _create_bar_chart(ax, data, x_label, y_label)
        else:
            return {"error": f"Unsupported chart type: {chart_type}", "success": False}

        # Set title
        ax.set_title(title, fontsize=14, fontweight='bold')

        # Add legend if multiple series
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='best')

        # Improve layout
        plt.tight_layout()

        # Generate output
        if output_format == "base64":
            return _save_chart_as_base64(fig)
        else:
            return _save_chart_as_file(fig, filename)

    except Exception as e:
        return {
            "error": str(e),
            "success": False,
            "traceback": traceback.format_exc(),
        }
    finally:
        plt.close('all')


def _create_line_chart(ax, data: dict[str, Any], x_label: str | None, y_label: str | None) -> None:
    """Create a line chart on the given axes."""
    # Parse timestamps/x-values
    timestamps = data.get("timestamps")
    x_values = _parse_timestamps(timestamps) if timestamps else None

    # Check if we have multiple series
    if "series" in data:
        series_list = data["series"]
        for series in series_list:
            values = series.get("values", [])
            label = series.get("label", "Data")
            color = series.get("color")

            if x_values:
                ax.plot(x_values, values, label=label, color=color, marker='o', markersize=4)
            else:
                ax.plot(values, label=label, color=color, marker='o', markersize=4)
    else:
        # Single series
        values = data.get("values", [])
        label = data.get("label", "Data")
        color = data.get("color")

        if x_values:
            ax.plot(x_values, values, label=label, color=color, marker='o', markersize=4)
        else:
            ax.plot(values, label=label, color=color, marker='o', markersize=4)

    # Format x-axis for datetime
    if x_values and isinstance(x_values[0], datetime):
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    # Set labels
    if x_label:
        ax.set_xlabel(x_label)
    elif x_values and isinstance(x_values[0], datetime):
        ax.set_xlabel("Time")

    if y_label:
        ax.set_ylabel(y_label)
    elif "unit" in data:
        ax.set_ylabel(data["unit"])

    # Add grid
    ax.grid(True, linestyle='--', alpha=0.7)


def _create_bar_chart(ax, data: dict[str, Any], x_label: str | None, y_label: str | None) -> None:
    """Create a bar chart on the given axes."""
    import numpy as np

    categories = data.get("categories", [])

    # Check if we have multiple series
    if "series" in data:
        series_list = data["series"]
        n_series = len(series_list)
        n_categories = len(categories)

        # Calculate bar width and positions
        bar_width = 0.8 / n_series
        x_positions = np.arange(n_categories)

        for i, series in enumerate(series_list):
            values = series.get("values", [])
            label = series.get("label", f"Series {i+1}")
            color = series.get("color")

            offset = (i - n_series / 2 + 0.5) * bar_width
            bars = ax.bar(x_positions + offset, values, bar_width,
                         label=label, color=color)

            # Add value labels on bars
            for bar, val in zip(bars, values):
                height = bar.get_height()
                ax.annotate(f'{val:.1f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom', fontsize=8)

        ax.set_xticks(x_positions)
        ax.set_xticklabels(categories, rotation=45, ha='right')
    else:
        # Single series
        values = data.get("values", [])
        label = data.get("label")
        colors = data.get("colors")  # Optional list of colors per bar

        if not categories:
            categories = [f"Item {i+1}" for i in range(len(values))]

        x_positions = range(len(categories))
        bars = ax.bar(x_positions, values, color=colors, label=label)

        # Add value labels on bars
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.annotate(f'{val:.1f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)

        ax.set_xticks(x_positions)
        ax.set_xticklabels(categories, rotation=45, ha='right')

    # Set labels
    if x_label:
        ax.set_xlabel(x_label)

    if y_label:
        ax.set_ylabel(y_label)
    elif "unit" in data:
        ax.set_ylabel(data["unit"])

    # Add grid on y-axis only
    ax.yaxis.grid(True, linestyle='--', alpha=0.7)


def _save_chart_as_base64(fig: Figure) -> dict[str, Any]:
    """Save chart to base64 encoded PNG string."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
    buffer.close()

    return {
        "success": True,
        "image_base64": image_base64,
        "mime_type": "image/png",
        "encoding": "base64",
    }


def _save_chart_as_file(fig: Figure, filename: str | None) -> dict[str, Any]:
    """Save chart to a PNG file."""
    output_dir = _get_chart_output_dir()

    if not filename:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"chart_{timestamp}"

    # Ensure .png extension
    if not filename.endswith('.png'):
        filename = f"{filename}.png"

    file_path = output_dir / filename
    fig.savefig(file_path, format='png', dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')

    return {
        "success": True,
        "file_path": str(file_path),
        "filename": filename,
        "format": "png",
    }


# =============================================================================
# Code Execution Sandbox Tool
# =============================================================================

@mcp.tool()
async def run_python_code(code: str, output_format: str = "html") -> dict[str, Any]:
    """Execute Python code in a sandboxed environment for data analysis and visualization.

    The sandbox provides access to:
    - matplotlib (plt) for creating charts and visualizations
    - plotly (px, go) for interactive charts - use save_figure(fig, title) to capture
    - pandas (pd) for data manipulation
    - numpy (np) for numerical operations
    - Sensor functions: list_sensors(), read_sensors(), check_conditions(), get_available_purposes()
    - Dashboard: create_dashboard(sensors, title) for Apple Watch Health-style dashboards
    - Color constants: APPLE_COLORS, SENSOR_CONFIG for dashboard customization
    - datetime, math, json, statistics, random modules

    Example usage:
    ```python
    # Read sensor data and create a chart
    data = read_sensors()
    print(f"Temperature: {data['readings']['temperature']['value']}C")

    # Collect multiple readings
    temps = []
    for i in range(5):
        reading = read_sensors(['temperature'])
        temps.append(reading['readings']['temperature']['value'])

    # Create a matplotlib visualization
    plt.figure(figsize=(10, 6))
    plt.plot(temps, marker='o')
    plt.title('Temperature Readings')
    plt.xlabel('Reading #')
    plt.ylabel('Temperature (C)')
    plt.grid(True)

    # Or create an interactive Plotly chart
    import plotly.express as px
    fig = px.line(x=range(len(temps)), y=temps, title='Temperature Trend')
    save_figure(fig, "temperature_trend")

    # Or create an Apple Watch Health-style dashboard
    sensors = [
        {"sensor_type": "temperature", "value": 23.5},
        {"sensor_type": "humidity", "value": 55.0},
        {"sensor_type": "light", "value": 450},
    ]
    result = create_dashboard(sensors, title="Home Environment")
    print(f"Dashboard saved to: {result['file_path']}")
    ```

    Tips:
    - Assign to `result` or `_result` to return a value
    - Matplotlib figures are automatically captured as PNG images
    - For Plotly figures, call save_figure(fig, title) to register them for output
    - For dashboards, use create_dashboard(sensors) - returns file_path and url
    - Use print() to output text (captured in stdout)
    - Avoid infinite loops; there's a timeout limit

    Security note: This sandbox restricts dangerous operations (file I/O, network, etc.)
    but is not fully isolated. Use with trusted code only.

    Args:
        code: Python code to execute. Can be multi-line.
        output_format: Output format for Plotly visualizations - "html" (default, interactive),
                       "png" (static image), or "both". HTML is recommended for MCP/browser clients.

    Returns:
        Dictionary with:
        - stdout: Captured print output
        - stderr: Captured error output
        - result: Value assigned to `result` or `_result` variable
        - images: List of generated images as base64 PNG (matplotlib + Plotly if png/both)
        - html_outputs: List of interactive HTML visualizations (Plotly if html/both)
        - error: Error message if execution failed
        - libraries_available: Which optional libraries are available
    """
    # Create sensor functions dict for the sandbox
    sensor_functions = {
        'list_sensors': list_sensors,
        'read_sensors': read_sensors,
        'check_conditions': check_conditions,
        'get_available_purposes': get_available_purposes,
    }

    # Run the code execution in a thread to not block
    loop = asyncio.get_event_loop()
    output = await loop.run_in_executor(
        None,
        lambda: execute_python_code(code, sensor_functions, output_format=output_format)
    )

    response = {
        'stdout': output.stdout,
        'stderr': output.stderr,
        'result': output.result,
        'images': output.images,
        'html_outputs': output.html_outputs,
        'error': output.error,
        'success': output.error is None,
        'libraries_available': get_libraries_available(),
    }

    # Add image count for convenience
    if output.images:
        response['image_count'] = len(output.images)
        response['images_note'] = "Images are base64-encoded PNG. Decode with base64.b64decode(image['data'])"

    # Add HTML output count for convenience
    if output.html_outputs:
        response['html_count'] = len(output.html_outputs)
        response['html_note'] = "HTML outputs contain interactive Plotly visualizations ready for browser rendering"

    return response


# =============================================================================
# Generic Data Fetching Tools
# =============================================================================

# Global storage instance (injected from main.py)
_time_series_store = None
_time_series_store_init_lock = asyncio.Lock()


async def _ensure_time_series_store():
    """Lazily initialize a TimeSeriesStore when running standalone.

    When the MCP server is run with `python -m iot_agent.mcp_server`, nothing
    injects the global `_time_series_store`. To make `query_sensor_history`
    and visualization tools work out-of-the-box, we create a store using:

    - IOT_AGENT_DATA_DIR (default: ./data)
    - IOT_AGENT_MAX_READINGS_IN_MEMORY (default: 1000)
    - IOT_AGENT_MAX_HOURS_RETENTION (default: 24)
    """
    global _time_series_store
    if _time_series_store is not None:
        return _time_series_store

    async with _time_series_store_init_lock:
        if _time_series_store is not None:
            return _time_series_store

        try:
            from iot_agent.storage.timeseries import TimeSeriesStore

            data_dir = Path(os.environ.get("IOT_AGENT_DATA_DIR", "./data")).expanduser()
            max_readings = int(os.environ.get("IOT_AGENT_MAX_READINGS_IN_MEMORY", "1000"))
            max_hours = float(os.environ.get("IOT_AGENT_MAX_HOURS_RETENTION", "24"))

            store = TimeSeriesStore(
                data_dir=data_dir,
                max_readings=max_readings,
                max_hours=max_hours,
            )
            await store.load_from_disk()
            _time_series_store = store
            return _time_series_store
        except Exception:
            return None


def set_time_series_store(store) -> None:
    """Inject a TimeSeriesStore instance for historical queries."""
    global _time_series_store
    _time_series_store = store


@mcp.tool()
async def fetch_url(
    url: str,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fetch data from any URL (like curl/wget).

    Use this to get data from public APIs, download CSV/JSON datasets,
    or fetch any web resource. The LLM can discover APIs and fetch data
    dynamically, then process it with run_python_code for visualization.

    Examples:
    - Weather: fetch_url("https://api.open-meteo.com/v1/forecast?latitude=1.29&longitude=103.85&current_weather=true")
    - Air quality: fetch_url("https://api.waqi.info/feed/singapore/?token=demo")
    - CSV data: fetch_url("https://example.com/data.csv")
    - Any REST API: fetch_url("https://api.example.com/endpoint", params={"key": "value"})

    Args:
        url: The URL to fetch (must be http or https)
        method: HTTP method - GET or POST (default GET)
        headers: Optional HTTP headers as key-value pairs
        params: Optional query parameters to append to URL

    Returns:
        Dictionary with:
        - success: whether the request succeeded
        - status_code: HTTP status code
        - content_type: response content type
        - data: parsed JSON (if JSON) or raw text
        - url: final URL after any redirects
        - error: error message if failed
    """
    client = get_http_client()
    return await client.fetch(url, method=method, headers=headers, params=params)


@mcp.tool()
async def discover_apis(
    query: str | None = None,
    category: str | None = None,
    auth: str = "No",
) -> dict[str, Any]:
    """Search for public APIs to use for data fetching.

    This is the first step in agentic API usage - discover what APIs exist,
    then use fetch_url to call them. Searches the PublicAPIs.org registry.

    Args:
        query: Search term for API name/description (e.g., "weather", "air quality")
        category: Category filter (Weather, Environment, Science, Health, etc.)
        auth: Authentication type - "No" for free APIs (default), "apiKey", "OAuth"

    Returns:
        List of matching APIs with:
        - name: API name
        - description: What it does
        - url: Documentation/homepage URL
        - auth: Authentication required
        - category: API category

    Example workflow:
    1. discover_apis(category="Weather") -> find weather APIs
    2. Pick one with auth="No"
    3. fetch_url(api_url) -> get data
    4. run_python_code(...) -> visualize
    """
    discovery = get_api_discovery()
    return await discovery.search_apis(query=query, category=category, auth=auth)


@mcp.tool()
async def get_api_categories() -> dict[str, Any]:
    """Get list of available API categories for discovery.

    Use this to see what categories of APIs are available, then use
    discover_apis(category=...) to find specific APIs.

    Returns:
        - categories: All available categories
        - iot_relevant: Categories most useful for IoT projects
    """
    discovery = get_api_discovery()
    return await discovery.get_categories()


@mcp.tool()
async def get_iot_apis() -> dict[str, Any]:
    """Get curated list of APIs specifically useful for IoT/sensor projects.

    Returns pre-vetted, free APIs for:
    - Weather data (Open-Meteo)
    - Air quality (OpenAQ, Open-Meteo Air Quality)
    - Geocoding (coordinates from city names)
    - Time/timezone

    All APIs listed require NO authentication and have example URLs ready to use.
    """
    discovery = get_api_discovery()
    return await discovery.get_suggested_apis_for_iot()


@mcp.tool()
async def query_sensor_history(
    sensor_type: str,
    hours: float = 24.0,
    include_stats: bool = True,
    include_trend: bool = True,
) -> dict[str, Any]:
    """Query historical sensor data from local Arduino storage.

    Returns sensor readings collected over the specified time period.
    Use this to get local data, then combine with external data fetched
    via fetch_url for comparison visualizations.

    Args:
        sensor_type: Type of sensor (temperature, humidity, accelerometer, etc.)
        hours: Number of hours of history to retrieve (default 24)
        include_stats: Include min/max/avg statistics (default True)
        include_trend: Include trend analysis (rising/falling/stable) (default True)

    Returns:
        Dictionary with:
        - readings: List of {timestamp, value, unit} objects
        - count: Number of readings
        - stats: {min, max, avg, count} if include_stats
        - trend: {direction, change_percent, stability} if include_trend
    """
    store = _time_series_store or await _ensure_time_series_store()
    if store is None:
        return {
            "error": "Time series storage not initialized",
            "hint": "Set a TimeSeriesStore via set_time_series_store(...) or set IOT_AGENT_DATA_DIR to a folder with persisted readings.",
        }

    try:
        readings = await store.get_by_sensor(sensor_type, hours)

        if not readings:
            return {
                "sensor_type": sensor_type,
                "hours": hours,
                "count": 0,
                "readings": [],
                "message": f"No {sensor_type} readings found in the last {hours} hours",
            }

        formatted_readings = [
            {"timestamp": r.timestamp.isoformat(), "value": r.value, "unit": r.unit}
            for r in readings
        ]

        response = {
            "sensor_type": sensor_type,
            "hours": hours,
            "count": len(formatted_readings),
            "readings": formatted_readings,
        }

        if include_stats:
            stats = await store.get_stats(sensor_type, hours)
            response["stats"] = {
                "min": stats.min_value,
                "max": stats.max_value,
                "avg": round(stats.avg_value, 2) if stats.avg_value else None,
                "count": stats.count,
            }

        if include_trend:
            trend = await store.get_trend(sensor_type, hours)
            response["trend"] = {
                "direction": trend.direction,
                "change_percent": round(trend.change_percent, 2) if trend.change_percent else None,
                "stability": trend.stability,
            }

        return response

    except Exception as e:
        return {"error": str(e), "sensor_type": sensor_type, "hours": hours}


@mcp.tool()
async def create_visual(
    components: list[dict[str, Any]],
    layout: str = "grid",
    title: str | None = None,
    subtitle: str | None = None,
    theme: str = "dark",
) -> dict[str, Any]:
    """Create an Apple Watch-style visualization image (PNG base64).

    Returns images in an MCP-friendly format:
      - images: [{format: "png", data: "<base64>"}]
    """
    try:
        from iot_agent.visualization.renderer import create_visual as _render_visual

        result = await _render_visual(
            components=components,
            layout=layout,
            title=title,
            subtitle=subtitle,
            theme=theme,
        )

        if not result.get("success"):
            return result

        image_b64 = result.get("image")
        if not image_b64:
            return {"success": False, "error": "Renderer returned no image"}

        return {
            "success": True,
            "format": "png",
            "components_rendered": result.get("components_rendered", len(components)),
            "images": [{"format": "png", "data": image_b64}],
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }


@mcp.tool()
async def create_d3_visualization(
    d3_code: str,
    data: dict[str, Any],
    title: str = "IoT Visualization",
    width: int = 800,
    height: int = 500,
    auto_open: bool = True,
) -> dict[str, Any]:
    """Create an interactive D3.js visualization as an HTML file.

    Use this tool for maximum visualization flexibility when Plotly doesn't meet your needs.
    Generates a self-contained HTML file with D3.js that can be opened in any browser.

    The generated HTML includes:
    - D3.js v7 from CDN
    - Dark/light mode support
    - Responsive container
    - Tooltip helpers

    Your D3 code has access to these globals:
    - DATA: Your embedded data object (passed via 'data' parameter)
    - WIDTH, HEIGHT, MARGIN: Chart dimensions
    - d3: D3.js v7 library
    - showTooltip(html, event), hideTooltip(), moveTooltip(event): Tooltip helpers
    - formatNumber(n), formatDate(d): Formatting utilities

    Args:
        d3_code: D3.js JavaScript code for the visualization.
                 Should create SVG elements in the #chart div.
        data: Data to visualize, embedded as JSON in the HTML.
              Typically includes timestamps and sensor values.
        title: Page title shown in browser tab (default "IoT Visualization")
        width: Chart width in pixels (default 800)
        height: Chart height in pixels (default 500)
        auto_open: If True, opens the HTML file in default browser (default True)

    Returns:
        Dictionary with:
        - success: Whether generation succeeded
        - file_path: Absolute path to the generated HTML file
        - url: file:// URL that can be opened in a browser
        - auto_opened: Whether the file was opened in browser

    Example D3 code for a line chart:
    ```javascript
    const svg = d3.select("#chart")
        .append("svg")
        .attr("width", WIDTH)
        .attr("height", HEIGHT);

    const x = d3.scaleTime()
        .domain(d3.extent(DATA.timestamps, d => new Date(d)))
        .range([MARGIN.left, WIDTH - MARGIN.right]);

    const y = d3.scaleLinear()
        .domain([d3.min(DATA.values), d3.max(DATA.values)])
        .range([HEIGHT - MARGIN.bottom, MARGIN.top]);

    // X axis
    svg.append("g")
        .attr("transform", `translate(0,${HEIGHT - MARGIN.bottom})`)
        .call(d3.axisBottom(x));

    // Y axis
    svg.append("g")
        .attr("transform", `translate(${MARGIN.left},0)`)
        .call(d3.axisLeft(y));

    // Line
    const line = d3.line()
        .x((d, i) => x(new Date(DATA.timestamps[i])))
        .y(d => y(d));

    svg.append("path")
        .datum(DATA.values)
        .attr("fill", "none")
        .attr("stroke", "steelblue")
        .attr("stroke-width", 2)
        .attr("d", line);
    ```
    """
    try:
        # Use temp directory for visualizations
        output_dir = Path(tempfile.gettempdir()) / "iot_agent_visualizations"
        output_dir.mkdir(parents=True, exist_ok=True)

        generator = D3VisualizationGenerator(
            output_dir=output_dir,
            auto_open=auto_open,
        )

        result = await generator.generate_html(
            d3_code=d3_code,
            data=data,
            title=title,
            width=width,
            height=height,
        )

        return result

    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }


@mcp.tool()
async def create_environment_dashboard(
    sensors: list[dict[str, Any]] | None = None,
    title: str = "Environment Dashboard",
    subtitle: str = "Real-time sensor readings",
    show_summary: bool = True,
    show_trends: bool = False,
    auto_open: bool = True,
    use_live_sensors: bool = True,
) -> dict[str, Any]:
    """Create an Apple Watch Health-style environment dashboard.

    Generates a modern, polished dashboard with circular gauges/ring charts
    for each sensor reading. The design is inspired by Apple Watch Health app:
    - Dark background with rounded cards
    - Circular ring charts showing value as percentage of range
    - Color-coded values (green=good, yellow=caution, red=bad)
    - Gradient fills on rings
    - Clean sans-serif fonts (SF Pro style)
    - Responsive grid layout
    - Optional summary section with overall status

    Supported sensor types with auto-thresholds:
    - temperature: 0-50C, good=18-26C
    - humidity: 0-100%, good=40-60%
    - pressure: 950-1050hPa, good=1000-1025hPa
    - light: 0-2000lux, good=300-500lux
    - audio_level: 0-100dB, good=0-50dB, bad>70dB
    - co2: 300-2000ppm, good=0-800ppm, bad>1200ppm
    - air_quality: 0-300 AQI, good=0-50, bad>100
    - uv_index: 0-11, good=0-3, bad>6

    Args:
        sensors: List of sensor readings. Each dict should have:
            - sensor_type: Type of sensor (temperature, humidity, etc.)
            - value: Current value (float)
            - unit: Unit (optional, auto-detected from sensor_type)
            - status: Status string (optional, auto-calculated)
            - interpretation: Human-readable status text (optional)
            - trend_data: List of recent values for mini trend chart (optional)
            If None and use_live_sensors=True, reads from actual sensors.
        title: Dashboard title (default "Environment Dashboard")
        subtitle: Dashboard subtitle
        show_summary: Whether to show overall summary section (default True)
        show_trends: Whether to show mini trend sparklines in cards (default False)
        auto_open: Whether to open dashboard in browser (default True)
        use_live_sensors: If sensors is None, read from live sensors (default True)

    Returns:
        Dictionary with:
        - success: Whether generation succeeded
        - file_path: Absolute path to the HTML file
        - url: file:// URL for opening in browser
        - auto_opened: Whether file was auto-opened
        - sensors_displayed: Number of sensors shown

    Example with custom sensors:
        create_environment_dashboard(
            sensors=[
                {"sensor_type": "temperature", "value": 23.5},
                {"sensor_type": "humidity", "value": 55.0},
                {"sensor_type": "light", "value": 450},
            ],
            title="Living Room",
            subtitle="Home monitoring"
        )

    Example with live sensors:
        create_environment_dashboard(
            title="Current Environment",
            use_live_sensors=True
        )
    """
    try:
        # If no sensors provided, try to read from live sensors
        if sensors is None and use_live_sensors:
            readings = await read_sensors()
            sensors = []

            if "readings" in readings:
                for sensor_type, data in readings["readings"].items():
                    if isinstance(data, dict) and "error" not in data:
                        sensor_entry = {
                            "sensor_type": sensor_type,
                            "value": data.get("value", 0),
                            "unit": data.get("unit", ""),
                        }
                        # Add status if available
                        if "status" in data:
                            sensor_entry["status"] = data["status"]
                        if "interpretation" in data:
                            sensor_entry["interpretation"] = data["interpretation"]
                        sensors.append(sensor_entry)

        if not sensors:
            return {
                "success": False,
                "error": "No sensor data available. Either provide sensors list or ensure live sensors are connected.",
                "hint": "Use list_sensors() to see available sensors, or provide sensors=[{'sensor_type': 'temperature', 'value': 22.5}, ...]",
            }

        # Generate the dashboard
        result = await _create_env_dashboard(
            sensors=sensors,
            title=title,
            subtitle=subtitle,
            show_summary=show_summary,
            show_trends=show_trends,
            auto_open=auto_open,
        )

        # Add helpful info to response
        if result.get("success"):
            result["supported_sensors"] = list(SENSOR_CONFIG.keys())
            result["tip"] = "Open the file_path or url in any browser to view the dashboard"

        return result

    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }


if __name__ == "__main__":
    mcp.run()
