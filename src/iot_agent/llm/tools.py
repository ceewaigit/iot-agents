"""Tool registry for IoT Agent with dynamic sensor discovery."""

import asyncio
import base64
import json
import os
import structlog
import tempfile
from pathlib import Path
from urllib.parse import urlparse
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Awaitable, Optional

from iot_agent.sandbox import execute_python_code, SandboxOutput
from iot_agent.external.api_client import get_http_client
from iot_agent.external.discovery import get_api_discovery
from iot_agent.workspace import WorkspaceManager
try:
    # Normal package import
    from .tool_policies import PolicyEngine, PolicyAction, create_default_policy_engine
except ImportError:  # pragma: no cover
    # Some tests load this module directly via spec_from_file_location("tools", ...),
    # which strips package context and breaks relative imports.
    from iot_agent.llm.tool_policies import PolicyEngine, PolicyAction, create_default_policy_engine

logger = structlog.get_logger()

# Maximum number of data points to return to avoid context window overflow
MAX_SENSOR_HISTORY_POINTS = 50


def downsample_readings(readings: list, max_points: int = MAX_SENSOR_HISTORY_POINTS) -> tuple[list, dict]:
    """
    Downsample a list of sensor readings to avoid context window overflow.

    Args:
        readings: List of reading objects (with to_dict() method) or dicts
        max_points: Maximum number of points to return

    Returns:
        Tuple of (downsampled_readings, metadata) where metadata includes
        original_count, was_downsampled, and sample_interval
    """
    if not readings:
        return [], {"original_count": 0, "was_downsampled": False}

    original_count = len(readings)

    if original_count <= max_points:
        # Convert to dicts if needed
        result = [r.to_dict() if hasattr(r, 'to_dict') else r for r in readings]
        return result, {"original_count": original_count, "was_downsampled": False}

    # Calculate step size for even sampling
    step = original_count / max_points

    # Sample evenly across the data, always including first and last
    indices = [0]  # Always include first
    for i in range(1, max_points - 1):
        indices.append(int(i * step))
    indices.append(original_count - 1)  # Always include last

    # Remove duplicates and sort
    indices = sorted(set(indices))

    sampled = [
        readings[i].to_dict() if hasattr(readings[i], 'to_dict') else readings[i]
        for i in indices
    ]

    return sampled, {
        "original_count": original_count,
        "was_downsampled": True,
        "returned_count": len(sampled),
        "sample_interval": f"~1 per {int(step)} readings",
        "note": f"showing last {len(sampled)} of {original_count} readings"
    }


# Module-level workspace instance (set by ToolRegistry)
_workspace: WorkspaceManager | None = None


def get_workspace() -> WorkspaceManager | None:
    """Get the global workspace manager instance."""
    return _workspace


def set_workspace(workspace: WorkspaceManager) -> None:
    """Set the global workspace manager instance."""
    global _workspace
    _workspace = workspace


# =============================================================================
# Remotion Animation Reference Guide
# =============================================================================

REMOTION_ANIMATION_GUIDE = '''
## Remotion Animation (Condensed)

**Imports:** `import {AbsoluteFill, useCurrentFrame, useVideoConfig, interpolate, spring, Easing} from 'remotion';`

**Core Pattern:**
```tsx
const frame = useCurrentFrame();
const {fps} = useVideoConfig();
const opacity = interpolate(frame, [0, 30], [0, 1], {extrapolateRight: 'clamp'});
const scale = spring({frame, fps, config: {damping: 12, stiffness: 100}});
```

**Common Animations:**
- Fade: `interpolate(frame, [0, 30], [0, 1], {extrapolateRight: 'clamp'})`
- Slide: `interpolate(frame, [0, 30], [50, 0], {extrapolateRight: 'clamp', easing: Easing.out(Easing.cubic)})`
- Spring: `spring({frame, fps, config: {damping: 10, stiffness: 100}})`
- Stagger: `interpolate(frame, [i*5, i*5+15], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'})`
'''


# =============================================================================
# Dynamic Sensor Registry
# =============================================================================

class SensorRegistry:
    """
    Dynamic registry of available sensors and their metadata.

    This registry can be updated at runtime when new sensors are discovered
    or when the hardware configuration changes.
    """

    # Default sensor definitions - can be extended dynamically
    DEFAULT_SENSORS = {
        "temperature": {
            "description": "Measures ambient temperature",
            "range": (-40, 85),
            "unit": "celsius",
            "value_type": "scalar",
            "interpretation_fn": "_interpret_temperature",
        },
        "humidity": {
            "description": "Measures relative humidity",
            "range": (0, 100),
            "unit": "percent",
            "value_type": "scalar",
            "interpretation_fn": "_interpret_humidity",
        },
        "accelerometer": {
            "description": "Measures acceleration in 3 axes",
            "range": (-16, 16),
            "unit": "m/s^2",
            "value_type": "vector",
            "interpretation_fn": "_interpret_accelerometer",
        },
        "gyroscope": {
            "description": "Measures angular velocity in 3 axes",
            "range": (-2000, 2000),
            "unit": "deg/s",
            "value_type": "vector",
            "interpretation_fn": "_interpret_gyroscope",
        },
        "magnetometer": {
            "description": "Measures magnetic field in 3 axes",
            "range": (-4900, 4900),
            "unit": "uT",
            "value_type": "vector",
            "interpretation_fn": "_interpret_magnetometer",
        },
        "audio_level": {
            "description": "Measures ambient sound level from microphone",
            "range": (0, 100),
            "unit": "dB",
            "value_type": "scalar",
            "interpretation_fn": "_interpret_audio_level",
        },
        "pressure": {
            "description": "Measures atmospheric pressure",
            "range": (300, 1100),
            "unit": "hPa",
            "value_type": "scalar",
            "interpretation_fn": "_interpret_pressure",
        },
        "light": {
            "description": "Measures ambient light level",
            "range": (0, 100000),
            "unit": "lux",
            "value_type": "scalar",
            "interpretation_fn": "_interpret_light",
        },
        "motion": {
            "description": "Detects motion/movement",
            "range": (0, 1),
            "unit": "boolean",
            "value_type": "boolean",
            "interpretation_fn": "_interpret_motion",
        },
    }

    # Hardware recommendations for each sensor type
    DEFAULT_HARDWARE_RECOMMENDATIONS = {
        "temperature": {
            "sensors": [
                {"name": "DHT22", "description": "Digital temperature + humidity", "cost": "$5-10", "accuracy": "+/-0.5C"},
                {"name": "BME280", "description": "Temp + humidity + pressure", "cost": "$8-15", "accuracy": "+/-1C"},
                {"name": "DS18B20", "description": "Waterproof temperature probe", "cost": "$3-8", "accuracy": "+/-0.5C"},
            ],
            "recommendation": "DHT22 for general use, DS18B20 for wet/cold environments",
        },
        "humidity": {
            "sensors": [
                {"name": "DHT22", "description": "Digital temperature + humidity", "cost": "$5-10", "accuracy": "+/-2-5%"},
                {"name": "SHT31", "description": "High-accuracy humidity sensor", "cost": "$10-15", "accuracy": "+/-2%"},
                {"name": "BME280", "description": "Temp + humidity + pressure", "cost": "$8-15", "accuracy": "+/-3%"},
            ],
            "recommendation": "DHT22 for budget, SHT31 for accuracy",
        },
        "accelerometer": {
            "sensors": [
                {"name": "MPU6050", "description": "6-axis accel + gyro", "cost": "$3-8", "interface": "I2C"},
                {"name": "ADXL345", "description": "3-axis digital accelerometer", "cost": "$5-10", "interface": "I2C/SPI"},
            ],
            "recommendation": "MPU6050 is most cost-effective (includes gyroscope)",
        },
        "gyroscope": {
            "sensors": [
                {"name": "MPU6050", "description": "6-axis accel + gyro", "cost": "$3-8", "interface": "I2C"},
                {"name": "LSM6DS3", "description": "6-axis IMU", "cost": "$8-12", "interface": "I2C"},
            ],
            "recommendation": "MPU6050 - includes accelerometer for same price",
        },
        "magnetometer": {
            "sensors": [
                {"name": "HMC5883L", "description": "3-axis digital compass", "cost": "$3-8", "interface": "I2C"},
                {"name": "LSM303", "description": "Accel + magnetometer combo", "cost": "$10-15", "interface": "I2C"},
            ],
            "recommendation": "HMC5883L for compass only, LSM303 for combined solution",
        },
        "audio_level": {
            "sensors": [
                {"name": "MAX4466", "description": "Electret microphone amplifier", "cost": "$3-7", "interface": "Analog"},
                {"name": "INMP441", "description": "I2S digital microphone", "cost": "$5-10", "interface": "I2S"},
                {"name": "PDM Microphone", "description": "Built into Arduino Nano 33 BLE Sense", "cost": "Built-in", "interface": "PDM"},
            ],
            "recommendation": "INMP441 for digital quality, MAX4466 for simplicity",
        },
        "pressure": {
            "sensors": [
                {"name": "BMP280", "description": "Barometric pressure sensor", "cost": "$3-8", "accuracy": "+/-1 hPa"},
                {"name": "BME280", "description": "Temp + humidity + pressure", "cost": "$8-15", "accuracy": "+/-1 hPa"},
            ],
            "recommendation": "BME280 for all-in-one environmental sensing",
        },
        "light": {
            "sensors": [
                {"name": "BH1750", "description": "Digital light sensor", "cost": "$3-6", "interface": "I2C"},
                {"name": "TSL2591", "description": "High-dynamic-range light sensor", "cost": "$6-10", "interface": "I2C"},
            ],
            "recommendation": "BH1750 for general use, TSL2591 for precision",
        },
        "motion": {
            "sensors": [
                {"name": "HC-SR501", "description": "PIR motion sensor", "cost": "$2-5", "interface": "Digital"},
                {"name": "RCWL-0516", "description": "Microwave motion sensor", "cost": "$3-6", "interface": "Digital"},
            ],
            "recommendation": "HC-SR501 for simple motion detection",
        },
    }

    def __init__(self):
        self._sensors: dict[str, dict] = dict(self.DEFAULT_SENSORS)
        self._hardware_recommendations: dict[str, dict] = dict(self.DEFAULT_HARDWARE_RECOMMENDATIONS)
        self._available_sensors: set[str] = set()
        self._last_probe_time: datetime | None = None

    def register_sensor(
        self,
        sensor_type: str,
        description: str,
        unit: str,
        value_type: str = "scalar",
        range_min: float = None,
        range_max: float = None,
        interpretation_fn: str = None,
        hardware_recommendations: dict = None,
    ) -> None:
        """
        Register a new sensor type dynamically.

        Args:
            sensor_type: Unique identifier for the sensor (e.g., 'temperature', 'audio_level')
            description: Human-readable description
            unit: Unit of measurement
            value_type: 'scalar', 'vector', or 'boolean'
            range_min: Minimum expected value
            range_max: Maximum expected value
            interpretation_fn: Name of interpretation function
            hardware_recommendations: Optional hardware recommendations dict
        """
        self._sensors[sensor_type] = {
            "description": description,
            "range": (range_min, range_max) if range_min is not None else None,
            "unit": unit,
            "value_type": value_type,
            "interpretation_fn": interpretation_fn,
        }

        if hardware_recommendations:
            self._hardware_recommendations[sensor_type] = hardware_recommendations

        logger.debug(f"Registered sensor type: {sensor_type}")

    def get_sensor_types(self) -> list[str]:
        """Get all known sensor types."""
        return list(self._sensors.keys())

    def get_sensor_info(self, sensor_type: str) -> dict | None:
        """Get info for a specific sensor type."""
        return self._sensors.get(sensor_type)

    def get_all_sensors(self) -> dict[str, dict]:
        """Get all sensor definitions."""
        return dict(self._sensors)

    def get_all_sensor_info(self) -> dict[str, Any]:
        """Get comprehensive information about all sensors.

        Returns:
            Dictionary with sensor list and summary statistics.
            Compatible format with hardware/sensor_registry.py.
        """
        sensors = []
        for sensor_type, info in self._sensors.items():
            is_available = sensor_type in self._available_sensors
            sensor_entry = {
                "type": sensor_type,
                "available": is_available,
                "capabilities": {
                    "type": sensor_type,
                    "description": info.get("description", ""),
                    "unit": info.get("unit", ""),
                    "range": info.get("range", (0, 100)),
                },
            }
            # Add hardware advice for unavailable sensors
            if not is_available:
                hw_rec = self._hardware_recommendations.get(sensor_type)
                if hw_rec:
                    sensor_entry["advice"] = {
                        "recommendation": hw_rec.get("recommendation", ""),
                        "upgrade_option": "Consider Arduino Nano 33 BLE Sense Rev2 which includes many sensors built-in!",
                    }
            sensors.append(sensor_entry)

        available_count = len(self._available_sensors)
        total_count = len(self._sensors)

        return {
            "sensors": sensors,
            "total_count": total_count,
            "available_count": available_count,
            "missing_count": total_count - available_count,
        }

    def set_available_sensors(self, available: list[str]) -> None:
        """Update which sensors are currently available."""
        self._available_sensors = set(available)
        self._last_probe_time = datetime.now()

    def get_available_sensors(self) -> list[str]:
        """Get list of currently available sensors."""
        return list(self._available_sensors)

    def is_available(self, sensor_type: str) -> bool:
        """Check if a sensor is currently available."""
        return sensor_type in self._available_sensors

    def get_hardware_recommendation(self, sensor_type: str) -> dict | None:
        """Get hardware recommendation for a sensor type."""
        return self._hardware_recommendations.get(sensor_type)

    def get_all_hardware_recommendations(self) -> dict[str, dict]:
        """Get all hardware recommendations."""
        return dict(self._hardware_recommendations)


# Global sensor registry instance
_sensor_registry = SensorRegistry()


def get_sensor_registry() -> SensorRegistry:
    """Get the global sensor registry."""
    return _sensor_registry


# =============================================================================
# Condition Thresholds - Now extensible
# =============================================================================

# Domain knowledge constants for condition checking
CONDITION_THRESHOLDS = {
    "cheese_storage": {
        "name": "Cheese Storage (Cave-Aged)",
        "temperature": {"min": 10.0, "max": 15.0, "ideal": 12.0, "unit": "celsius"},
        "humidity": {"min": 80.0, "max": 90.0, "ideal": 85.0, "unit": "percent"},
        "vibration_sensitive": True,
        "required_sensors": ["temperature", "humidity"],
        "recommended_sensors": ["accelerometer"],
    },
    "wine_storage": {
        "name": "Wine Storage (Fine Wine)",
        "temperature": {"min": 12.0, "max": 14.0, "ideal": 13.0, "unit": "celsius"},
        "humidity": {"min": 60.0, "max": 70.0, "ideal": 65.0, "unit": "percent"},
        "vibration_sensitive": True,
        "required_sensors": ["temperature", "humidity"],
        "recommended_sensors": ["accelerometer", "gyroscope"],
    },
    "human_comfort": {
        "name": "Human Comfort (Office/Home)",
        "temperature": {"min": 20.0, "max": 24.0, "ideal": 22.0, "unit": "celsius"},
        "humidity": {"min": 40.0, "max": 60.0, "ideal": 50.0, "unit": "percent"},
        "audio_level": {"min": 0.0, "max": 50.0, "ideal": 30.0, "unit": "dB"},
        "light": {"min": 300.0, "max": 500.0, "ideal": 400.0, "unit": "lux"},
        "required_sensors": ["temperature", "humidity"],
        "recommended_sensors": ["audio_level", "light"],
    },
    "sleep_environment": {
        "name": "Sleep Environment",
        "temperature": {"min": 15.0, "max": 19.0, "ideal": 18.0, "unit": "celsius"},
        "humidity": {"min": 40.0, "max": 60.0, "ideal": 50.0, "unit": "percent"},
        "audio_level": {"min": 0.0, "max": 30.0, "ideal": 20.0, "unit": "dB"},
        "light": {"min": 0.0, "max": 10.0, "ideal": 0.0, "unit": "lux"},
        "required_sensors": ["temperature", "humidity"],
        "recommended_sensors": ["audio_level", "light"],
    },
    "refrigerator": {
        "name": "Refrigerator Storage",
        "temperature": {"min": 1.0, "max": 4.0, "ideal": 3.0, "unit": "celsius"},
        "required_sensors": ["temperature"],
        "recommended_sensors": ["humidity"],
    },
    "freezer": {
        "name": "Freezer Storage",
        "temperature": {"min": -20.0, "max": -15.0, "ideal": -18.0, "unit": "celsius"},
        "required_sensors": ["temperature"],
        "recommended_sensors": [],
    },
    "recording_studio": {
        "name": "Recording Studio",
        "temperature": {"min": 20.0, "max": 24.0, "ideal": 22.0, "unit": "celsius"},
        "humidity": {"min": 40.0, "max": 50.0, "ideal": 45.0, "unit": "percent"},
        "audio_level": {"min": 0.0, "max": 25.0, "ideal": 15.0, "unit": "dB"},
        "required_sensors": ["audio_level"],
        "recommended_sensors": ["temperature", "humidity"],
    },
    "greenhouse": {
        "name": "Greenhouse",
        "temperature": {"min": 18.0, "max": 27.0, "ideal": 24.0, "unit": "celsius"},
        "humidity": {"min": 50.0, "max": 70.0, "ideal": 60.0, "unit": "percent"},
        "light": {"min": 10000.0, "max": 50000.0, "ideal": 25000.0, "unit": "lux"},
        "required_sensors": ["temperature", "humidity", "light"],
        "recommended_sensors": [],
    },
}


# Backwards-compatible, module-level alias expected by some tests/clients.
SENSOR_HARDWARE_RECOMMENDATIONS = SensorRegistry.DEFAULT_HARDWARE_RECOMMENDATIONS


# Type alias for async tool handlers
ToolHandler = Callable[..., Awaitable[Any]]


@dataclass
class Tool:
    """Represents a registered tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Optional[ToolHandler] = None

    def to_schema(self) -> dict[str, Any]:
        """Convert to OpenAI tool schema format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Registry for managing tools available to the LLM with dynamic sensor discovery."""

    @staticmethod
    def _normalize_arguments(arguments: Any) -> dict[str, Any]:
        """Normalize tool arguments into a clean kwargs dict.

        Some providers occasionally wrap arguments in an empty-string key, e.g.
        `{"": {...}}` or `{"": {}}`. This breaks `handler(**kwargs)` because `""`
        is not a valid parameter name. We unwrap/drop that key here.
        """
        if arguments is None:
            return {}
        if not isinstance(arguments, dict):
            return {}

        if "" not in arguments:
            return arguments

        empty_key_value = arguments.get("")
        if len(arguments) == 1 and isinstance(empty_key_value, dict):
            return empty_key_value

        cleaned = dict(arguments)
        cleaned.pop("", None)
        return cleaned

    def __init__(
        self,
        sensor_manager: Any = None,
        timeseries_store: Any = None,
        sensor_registry: SensorRegistry = None,
        workspace: WorkspaceManager = None,
        arduino_commander: Any = None,
        policy_engine: Optional[PolicyEngine] = None,
    ):
        """Initialize the tool registry.

        Args:
            sensor_manager: Optional SensorOrchestrator for real hardware access
            timeseries_store: Optional TimeSeriesStore for historical data
            sensor_registry: Optional SensorRegistry for dynamic sensor types
            workspace: Optional WorkspaceManager for file-based state operations
            arduino_commander: Optional ArduinoCommander for direct Arduino control
            policy_engine: Optional PolicyEngine for tool execution policies
        """
        self._tools: dict[str, Tool] = {}
        self.sensor_manager = sensor_manager
        self.timeseries_store = timeseries_store
        self.sensor_registry = sensor_registry or get_sensor_registry()
        self.workspace = workspace
        self.arduino_commander = arduino_commander
        self.policy_engine = policy_engine
        self._schema_cache: list[dict[str, Any]] | None = None
        self._last_schema_update: datetime | None = None

        # Remotion runtime management (used by render_video tool)
        self._remotion_process: asyncio.subprocess.Process | None = None
        self._remotion_lock = asyncio.Lock()
        self._remotion_log_path = Path(tempfile.gettempdir()) / "iot-agent-remotion.log"

        # Set module-level workspace for handlers
        if workspace is not None:
            set_workspace(workspace)

        # Register default sensor tools
        self._register_default_tools()

    async def _check_remotion_health(self, base_url: str) -> bool:
        import httpx

        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                resp = await client.get(f"{base_url}/health")
                return resp.status_code == 200
        except Exception:
            return False

    async def _ensure_remotion_runtime(
        self,
        base_url: str,
        startup_timeout_seconds: float = 15.0,
    ) -> tuple[bool, str | None]:
        """Ensure the Remotion render API is reachable; optionally auto-start it."""
        if await self._check_remotion_health(base_url):
            return True, None

        auto_start = os.getenv("REMOTION_AUTO_START", "true").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        if not auto_start:
            return (
                False,
                "Remotion render server is not running. Start it with "
                "`cd src/iot_agent/remotion && npm run render` (or set REMOTION_AUTO_START=true).",
            )

        async with self._remotion_lock:
            # Another task may have started it while we waited for the lock.
            if await self._check_remotion_health(base_url):
                return True, None

            # If we previously started a process and it's still alive, just wait for health.
            if self._remotion_process is None or self._remotion_process.returncode is not None:
                remotion_dir = Path(__file__).resolve().parents[1] / "remotion"
                if not remotion_dir.exists():
                    return False, f"Remotion project directory not found at {remotion_dir}"

                parsed = urlparse(base_url)
                port = parsed.port or 3456

                env = os.environ.copy()
                env["REMOTION_PORT"] = str(port)

                log_fh = None
                try:
                    try:
                        log_fh = open(self._remotion_log_path, "ab", buffering=0)
                    except Exception:
                        log_fh = None

                    # Prefer running a compiled JS server (avoids tsx IPC issues in some sandboxes).
                    dist_entry = remotion_dir / "dist" / "render-api.js"
                    src_entry = remotion_dir / "src" / "render-api.ts"
                    needs_build = not dist_entry.exists()
                    if not needs_build and src_entry.exists():
                        try:
                            needs_build = dist_entry.stat().st_mtime < src_entry.stat().st_mtime
                        except OSError:
                            needs_build = True

                    if needs_build:
                        build_proc = await asyncio.create_subprocess_exec(
                            "npm",
                            "run",
                            "build",
                            cwd=str(remotion_dir),
                            env=env,
                            stdout=log_fh or asyncio.subprocess.DEVNULL,
                            stderr=log_fh or asyncio.subprocess.DEVNULL,
                        )
                        build_rc = await build_proc.wait()
                        if build_rc != 0:
                            return (
                                False,
                                f"Failed to build Remotion server (exit_code={build_rc}). Check log: {self._remotion_log_path}",
                            )
                        if not dist_entry.exists():
                            return (
                                False,
                                f"Remotion build succeeded but {dist_entry} was not created. Check log: {self._remotion_log_path}",
                            )

                    self._remotion_process = await asyncio.create_subprocess_exec(
                        "node",
                        str(dist_entry),
                        cwd=str(remotion_dir),
                        env=env,
                        stdout=log_fh or asyncio.subprocess.DEVNULL,
                        stderr=log_fh or asyncio.subprocess.DEVNULL,
                    )
                    logger.info(
                        "Started Remotion render server",
                        base_url=base_url,
                        pid=getattr(self._remotion_process, "pid", None),
                        log_path=str(self._remotion_log_path),
                    )
                except FileNotFoundError:
                    return False, "npm not found. Install Node.js/npm or start the Remotion server manually."
                except Exception as e:
                    return False, f"Failed to start Remotion server: {e}"
                finally:
                    if log_fh is not None:
                        try:
                            log_fh.close()
                        except Exception:
                            pass

            loop = asyncio.get_running_loop()
            deadline = loop.time() + startup_timeout_seconds
            while loop.time() < deadline:
                if await self._check_remotion_health(base_url):
                    return True, None
                if self._remotion_process is not None and self._remotion_process.returncode is not None:
                    return (
                        False,
                        f"Remotion server exited early (code={self._remotion_process.returncode}). "
                        f"Check log: {self._remotion_log_path}",
                    )
                await asyncio.sleep(0.5)

        return False, f"Remotion runtime not available. Make sure the render server is running at {base_url}"

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: Optional[ToolHandler] = None,
    ) -> None:
        """
        Register a tool with the registry.

        Args:
            name: Unique name for the tool.
            description: Description of what the tool does.
            parameters: JSON Schema for the tool parameters.
            handler: Async function to execute when tool is called.
        """
        tool = Tool(
            name=name,
            description=description,
            parameters=parameters,
            handler=handler,
        )
        self._tools[name] = tool
        self._invalidate_schema_cache()
        logger.debug(f"Registered tool: {name}")

    def register_tool(self, tool: Tool) -> None:
        """
        Register a Tool object directly.

        Args:
            tool: Tool object to register.
        """
        self._tools[tool.name] = tool
        self._invalidate_schema_cache()
        logger.debug(f"Registered tool: {tool.name}")

    def unregister(self, name: str) -> None:
        """
        Remove a tool from the registry.

        Args:
            name: Name of the tool to remove.
        """
        if name in self._tools:
            del self._tools[name]
            self._invalidate_schema_cache()
            logger.debug(f"Unregistered tool: {name}")

    def get(self, name: str) -> Optional[Tool]:
        """
        Get a tool by name.

        Args:
            name: Name of the tool.

        Returns:
            Tool object or None if not found.
        """
        return self._tools.get(name)

    def _invalidate_schema_cache(self) -> None:
        """Invalidate the schema cache to force regeneration."""
        self._schema_cache = None

    def _build_dynamic_schemas(self) -> list[dict[str, Any]]:
        """
        Build tool schemas with dynamic sensor types.

        This method updates the enum values in tool schemas based on
        currently known sensor types.
        """
        schemas = []
        sensor_types = self.sensor_registry.get_sensor_types()
        purposes = list(CONDITION_THRESHOLDS.keys())

        for tool in self._tools.values():
            schema = tool.to_schema()

            # Update sensor_types enum dynamically
            if "sensor_types" in schema["function"]["parameters"].get("properties", {}):
                schema["function"]["parameters"]["properties"]["sensor_types"]["items"]["enum"] = sensor_types

            # Update sensor_type enum dynamically
            if "sensor_type" in schema["function"]["parameters"].get("properties", {}):
                prop = schema["function"]["parameters"]["properties"]["sensor_type"]
                if "enum" in prop:
                    prop["enum"] = sensor_types

            # Update purpose enum dynamically
            if "purpose" in schema["function"]["parameters"].get("properties", {}):
                prop = schema["function"]["parameters"]["properties"]["purpose"]
                if "enum" in prop:
                    prop["enum"] = purposes

            schemas.append(schema)

        return schemas

    def get_schemas(self) -> list[dict[str, Any]]:
        """
        Get all tool schemas in OpenAI format with dynamic sensor types.

        Returns:
            List of tool schemas for LLM consumption.
        """
        if self._schema_cache is None:
            self._schema_cache = self._build_dynamic_schemas()
            self._last_schema_update = datetime.now()
        return self._schema_cache

    def refresh_schemas(self) -> list[dict[str, Any]]:
        """
        Force refresh of tool schemas (useful after sensor discovery).

        Returns:
            List of updated tool schemas.
        """
        self._invalidate_schema_cache()
        return self.get_schemas()

    def set_handler(self, name: str, handler: ToolHandler) -> None:
        """
        Set or update the handler for a tool.

        Args:
            name: Name of the tool.
            handler: Async function to handle tool execution.

        Raises:
            KeyError: If tool is not registered.
        """
        if name not in self._tools:
            raise KeyError(f"Tool not registered: {name}")
        self._tools[name].handler = handler

    async def execute(self, name: str, arguments: dict[str, Any]) -> Any:
        """
        Execute a tool by name with given arguments.

        Args:
            name: Name of the tool to execute.
            arguments: Arguments to pass to the tool handler.

        Returns:
            Result from the tool handler.

        Raises:
            KeyError: If tool is not registered.
            ValueError: If tool has no handler.
        """
        # Policy check
        if self.policy_engine:
            action, reason = self.policy_engine.check(name, arguments)
            if action == PolicyAction.DENY:
                return {"error": f"Tool '{name}' execution denied: {reason or 'policy restriction'}"}

        tool = self._tools.get(name)

        if tool is None:
            error_msg = f"Tool not found: {name}"
            logger.error(error_msg)
            raise KeyError(error_msg)

        if tool.handler is None:
            error_msg = f"Tool has no handler: {name}"
            logger.error(error_msg)
            raise ValueError(error_msg)

        normalized_arguments = self._normalize_arguments(arguments)
        logger.debug(f"Executing tool: {name} with args: {normalized_arguments}")

        try:
            result = await tool.handler(**normalized_arguments)
            logger.debug(f"Tool {name} returned: {result}")
            return result
        except Exception as e:
            logger.error(f"Tool execution failed: {name} - {e}")
            raise

    def list_tools(self) -> list[str]:
        """
        List all registered tool names.

        Returns:
            List of tool names.
        """
        return list(self._tools.keys())

    def __len__(self) -> int:
        """Return number of registered tools."""
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        """Check if a tool is registered."""
        return name in self._tools

    async def update_available_sensors(self) -> list[str]:
        """
        Probe the sensor manager and update the registry with available sensors.

        This method uses the hardware client's discovery capabilities when available,
        falling back to probing individual sensors.

        Returns:
            List of available sensor types.
        """
        available = []

        if self.sensor_manager:
            try:
                # First, try to use the hardware registry's discovery
                from iot_agent.hardware.sensor_registry import get_registry as get_hw_registry
                hw_registry = get_hw_registry()

                # Check if sensor_manager has a client we can probe
                client = getattr(self.sensor_manager, '_client', None)
                if client and hasattr(client, 'discover_sensors'):
                    # Use hardware-level discovery
                    availability = await hw_registry.discover_from_client(client, force_refresh=True)
                    available = [k for k, v in availability.items() if v]
                    logger.info(f"Discovered sensors via hardware client: {available}")
                elif hasattr(self.sensor_manager, 'probe_available_sensors'):
                    probe_result = await self.sensor_manager.probe_available_sensors()
                    available = [k for k, v in probe_result.items() if v]
                elif hasattr(self.sensor_manager, 'get_sensor_info'):
                    info = await self.sensor_manager.get_sensor_info()
                    available = [s['type'] for s in info.get('sensors', []) if s.get('available')]
                elif hasattr(self.sensor_manager, 'list_sensors'):
                    sensors = await self.sensor_manager.list_sensors()
                    available = [s['type'] for s in sensors if s.get('active')]
                elif hasattr(self.sensor_manager, 'read_sensors'):
                    # Fall back to reading sensors and checking what comes back
                    data = await self.sensor_manager.read_sensors()
                    if hasattr(data, 'to_dict'):
                        data_dict = data.to_dict()
                        # Filter out non-sensor fields
                        available = [k for k in data_dict.keys()
                                   if k not in ('timestamp', 'raw') and data_dict[k] is not None]
            except Exception as e:
                logger.warning(f"Failed to probe sensors: {e}")

        self.sensor_registry.set_available_sensors(available)
        self._invalidate_schema_cache()

        return available

    def _register_default_tools(self) -> None:
        """Register default sensor tools with dynamic handlers."""

        # Helper to check if we're in mock mode (no real hardware connected)
        def _is_mock_mode() -> bool:
            if not self.sensor_manager:
                return True
            client = getattr(self.sensor_manager, '_client', None)
            if client is None:
                return True
            return type(client).__name__ == 'MockHardwareClient'

        # Create handlers that use the injected dependencies
        async def handle_list_sensors() -> dict:
            # Check if we're in mock mode first
            if _is_mock_mode():
                logger.warning("⚠️ NO HARDWARE CONNECTED - cannot list real sensors")

                # Actually check if historical data exists
                historical_info = {"available": False, "sensor_types": [], "total_readings": 0}
                if self.timeseries_store is not None:
                    try:
                        # Check what data we have stored
                        buffer = self.timeseries_store._buffer
                        if buffer:
                            sensor_types = list(set(r.sensor_type for r in buffer))
                            oldest = min(r.timestamp for r in buffer)
                            newest = max(r.timestamp for r in buffer)
                            historical_info = {
                                "available": True,
                                "sensor_types": sensor_types,
                                "total_readings": len(buffer),
                                "oldest_reading": oldest.isoformat(),
                                "newest_reading": newest.isoformat(),
                            }
                    except Exception as e:
                        logger.warning(f"Error checking historical data: {e}")

                if historical_info["available"]:
                    return {
                        "error": "No hardware connected - but HISTORICAL DATA IS AVAILABLE",
                        "hardware_status": "disconnected",
                        "message": f"Cannot list live sensors (no hardware). BUT I found {historical_info['total_readings']} stored readings!",
                        "historical_data": historical_info,
                        "use_instead": f"Use query_sensor_history to access stored data. Available sensor types: {', '.join(historical_info['sensor_types'])}",
                        "example": f"query_sensor_history(sensor_type='{historical_info['sensor_types'][0] if historical_info['sensor_types'] else 'temperature'}', hours=72)",
                    }
                else:
                    return {
                        "error": "No hardware connected and no historical data found",
                        "hardware_status": "disconnected",
                        "message": "Cannot list sensors - no hardware connected AND no stored historical data available.",
                        "historical_data": historical_info,
                        "suggestions": [
                            "Connect the Arduino/sensor board",
                            "Check if data files exist in ./data/ directory",
                        ],
                    }

            if self.sensor_manager:
                # Try to get comprehensive sensor info
                if hasattr(self.sensor_manager, 'get_sensor_info'):
                    info = await self.sensor_manager.get_sensor_info()
                    info["hardware_status"] = "connected"
                    return info

                # Fallback to list_sensors + status
                sensors = await self.sensor_manager.list_sensors()
                status = await self.sensor_manager.get_status()
                return {
                    "sensors": sensors,
                    "status": status,
                    "timestamp": datetime.now().isoformat(),
                    "hardware_status": "connected",
                }
            return {
                "error": "No sensor manager configured",
                "hardware_status": "not_configured",
            }

        async def handle_read_sensors(sensor_types: list[str] | None = None) -> dict:
            if _is_mock_mode():
                logger.warning("⚠️ NO HARDWARE CONNECTED - cannot read real sensor data")

                # Actually check if historical data exists
                historical_info = {"available": False, "sensor_types": [], "total_readings": 0}
                if self.timeseries_store is not None:
                    try:
                        buffer = self.timeseries_store._buffer
                        if buffer:
                            available_types = list(set(r.sensor_type for r in buffer))
                            oldest = min(r.timestamp for r in buffer)
                            newest = max(r.timestamp for r in buffer)
                            historical_info = {
                                "available": True,
                                "sensor_types": available_types,
                                "total_readings": len(buffer),
                                "oldest_reading": oldest.isoformat(),
                                "newest_reading": newest.isoformat(),
                            }
                    except Exception as e:
                        logger.warning(f"Error checking historical data: {e}")

                if historical_info["available"]:
                    return {
                        "error": "No hardware connected - but HISTORICAL DATA IS AVAILABLE",
                        "hardware_status": "disconnected",
                        "message": f"Cannot read LIVE sensor data (no hardware). BUT I found {historical_info['total_readings']} stored readings from previous sessions!",
                        "historical_data": historical_info,
                        "use_instead": f"Use query_sensor_history to access stored data. Available: {', '.join(historical_info['sensor_types'])}",
                        "example": f"query_sensor_history(sensor_type='{historical_info['sensor_types'][0] if historical_info['sensor_types'] else 'temperature'}', hours=72)",
                    }

                return {
                    "error": "No hardware connected and no historical data found",
                    "hardware_status": "disconnected",
                    "message": "Cannot read sensor data - no hardware connected AND no stored historical data available.",
                    "historical_data": historical_info,
                    "alternative_actions": [
                        "I can fetch weather data from online APIs instead",
                        "I can fetch air quality data from online APIs",
                        "I can help with other non-sensor tasks",
                    ],
                }

            if self.sensor_manager:
                logger.info("📡 READING FROM HARDWARE SENSORS...")
                try:
                    # Add timeout to prevent indefinite hang on serial issues
                    data = await asyncio.wait_for(
                        self.sensor_manager.read_sensors(),
                        timeout=10.0  # 10 second timeout
                    )
                except asyncio.TimeoutError:
                    logger.error("⏱️ SENSOR READ TIMEOUT - hardware not responding")
                    return {
                        "error": "Sensor read timed out after 10 seconds",
                        "hint": "Hardware may be disconnected or unresponsive",
                    }
                except Exception as e:
                    logger.error("❌ SENSOR READ FAILED", error=str(e))
                    status: dict | None = None
                    try:
                        status = await self.sensor_manager.get_status()
                    except Exception:
                        status = None
                    return {
                        "error": "Sensor read failed",
                        "details": str(e),
                        "status": status,
                        "hint": "If you're using serial: verify the correct port, baudrate (115200), and that no other app (Serial Monitor) is holding the port. If you're using BLE: confirm the device is powered and in range.",
                    }
                readings = {}

                # Dynamically extract all available readings from SensorData
                if hasattr(data, 'to_dict'):
                    data_dict = data.to_dict(include_raw=False)
                    for key, value in data_dict.items():
                        if key == 'timestamp':
                            continue
                        if value is not None:
                            sensor_info = self.sensor_registry.get_sensor_info(key)
                            unit = sensor_info.get('unit', 'unknown') if sensor_info else 'unknown'
                            readings[key] = {"value": value, "unit": unit}
                else:
                    # Legacy handling for specific attributes
                    # Must match SensorData fields in hardware/base.py
                    sensor_attrs = [
                        ('temperature', 'celsius'),
                        ('humidity', 'percent'),
                        ('pressure', 'hPa'),
                        ('light', 'lux'),
                        ('proximity', 'cm'),
                        ('accelerometer', 'm/s^2'),
                        ('gyroscope', 'deg/s'),
                        ('magnetometer', 'uT'),
                        ('audio_level', 'dB'),
                    ]
                    for attr, unit in sensor_attrs:
                        val = getattr(data, attr, None)
                        if val is not None:
                            readings[attr] = {"value": val, "unit": unit}

                # Filter by requested types if specified
                if sensor_types:
                    readings = {k: v for k, v in readings.items() if k in sensor_types}

                # Log what we read from hardware
                for sensor, reading in readings.items():
                    value = reading.get("value")
                    unit = reading.get("unit", "")
                    logger.info(f"📊 SENSOR READ: {sensor} = {value} {unit}")

                return {
                    "readings": readings,
                    "timestamp": datetime.now().isoformat(),
                    "hardware_status": "connected",
                }
            # This should not be reached due to mock mode check above, but handle defensively
            logger.warning("⚠️ NO SENSOR MANAGER - returning error state")
            return {
                "error": "No sensor manager configured",
                "hardware_status": "not_configured",
                "message": "The sensor system is not configured. This is an internal error.",
            }

        async def handle_get_sensor_history(sensor_type: str, hours: float, include_stats: bool = False, include_trend: bool = False) -> dict:
            if self.timeseries_store is not None:
                # Calculate the cutoff time for filtering
                since = datetime.now() - timedelta(hours=hours)

                # Use get_readings which filters by sensor_type and since time
                readings = await self.timeseries_store.get_readings(
                    sensor_type=sensor_type,
                    since=since,
                )

                # Downsample to avoid context window overflow
                sampled_readings, sample_meta = downsample_readings(readings)

                result = {
                    "sensor_type": sensor_type,
                    "hours": hours,
                    "count": len(sampled_readings),
                    "readings": sampled_readings,
                }

                # Add downsampling metadata if data was truncated
                if sample_meta.get("was_downsampled"):
                    result["downsampling"] = sample_meta

                # Add statistics if requested
                if include_stats and readings:
                    values = []
                    for r in readings:
                        r_dict = r.to_dict()
                        if 'value' in r_dict:
                            values.append(r_dict['value'])
                        elif 'x' in r_dict:  # For accelerometer/gyroscope/magnetometer
                            # Use magnitude for multi-axis sensors
                            import math
                            x, y, z = r_dict.get('x', 0), r_dict.get('y', 0), r_dict.get('z', 0)
                            values.append(math.sqrt(x*x + y*y + z*z))
                    if values:
                        result["stats"] = {
                            "min": min(values),
                            "max": max(values),
                            "mean": sum(values) / len(values),
                            "count": len(values),
                        }

                # Add trend analysis if requested
                if include_trend and readings and len(readings) >= 2:
                    values = []
                    for r in readings:
                        r_dict = r.to_dict()
                        if 'value' in r_dict:
                            values.append(r_dict['value'])
                        elif 'x' in r_dict:
                            import math
                            x, y, z = r_dict.get('x', 0), r_dict.get('y', 0), r_dict.get('z', 0)
                            values.append(math.sqrt(x*x + y*y + z*z))
                    if len(values) >= 2:
                        # Simple linear trend: compare first half average to second half average
                        mid = len(values) // 2
                        first_half_avg = sum(values[:mid]) / mid if mid > 0 else 0
                        second_half_avg = sum(values[mid:]) / (len(values) - mid) if (len(values) - mid) > 0 else 0
                        if first_half_avg > 0:
                            change_pct = ((second_half_avg - first_half_avg) / first_half_avg) * 100
                        else:
                            change_pct = 0
                        if change_pct > 5:
                            trend_direction = "increasing"
                        elif change_pct < -5:
                            trend_direction = "decreasing"
                        else:
                            trend_direction = "stable"
                        result["trend"] = {
                            "direction": trend_direction,
                            "change_percent": round(change_pct, 2),
                            "first_half_avg": round(first_half_avg, 2),
                            "second_half_avg": round(second_half_avg, 2),
                        }

                return result
            return {"error": "No timeseries store available"}

        async def handle_check_conditions(purpose: str) -> dict:
            return await dynamic_check_conditions_for(
                purpose,
                self.sensor_manager,
                self.sensor_registry
            )

        async def handle_suggest_hardware(sensor_type: str) -> dict:
            return await placeholder_suggest_missing_sensor(sensor_type, self.sensor_registry)

        async def handle_run_code(code: str, output_format: str = "png") -> dict:
            """Execute Python code in a sandboxed environment with sensor access."""
            # Build sensor functions that can be called from the sandbox
            sensor_functions = {}

            # Create async sensor reading function
            async def async_read_sensors(sensor_types: list[str] | None = None) -> dict:
                if self.sensor_manager:
                    data = await self.sensor_manager.read_sensors()
                    readings = {}
                    if hasattr(data, 'to_dict'):
                        data_dict = data.to_dict(include_raw=False)
                        for key, value in data_dict.items():
                            if key != 'timestamp' and value is not None:
                                sensor_info = self.sensor_registry.get_sensor_info(key)
                                unit = sensor_info.get('unit', 'unknown') if sensor_info else 'unknown'
                                readings[key] = {"value": value, "unit": unit}
                    if sensor_types:
                        readings = {k: v for k, v in readings.items() if k in sensor_types}
                    return {"readings": readings, "timestamp": datetime.now().isoformat()}
                return await placeholder_read_sensors(sensor_types, self.sensor_registry)

            async def async_get_sensor_history(sensor_type: str, hours: float) -> dict:
                if self.timeseries_store is not None:
                    since = datetime.now() - timedelta(hours=hours)
                    readings = await self.timeseries_store.get_readings(
                        sensor_type=sensor_type, since=since
                    )
                    # Downsample to avoid context window overflow
                    sampled_readings, sample_meta = downsample_readings(readings)
                    result = {
                        "sensor_type": sensor_type,
                        "hours": hours,
                        "count": len(sampled_readings),
                        "readings": sampled_readings,
                    }
                    if sample_meta.get("was_downsampled"):
                        result["downsampling"] = sample_meta
                    return result
                return await placeholder_get_sensor_history(sensor_type, hours)

            async def async_list_sensors() -> dict:
                if self.sensor_manager:
                    if hasattr(self.sensor_manager, 'get_sensor_info'):
                        return await self.sensor_manager.get_sensor_info()
                    sensors = await self.sensor_manager.list_sensors()
                    status = await self.sensor_manager.get_status()
                    return {"sensors": sensors, "status": status, "timestamp": datetime.now().isoformat()}
                return await placeholder_list_sensors(self.sensor_registry)

            sensor_functions['read_sensors'] = async_read_sensors
            sensor_functions['get_sensor_history'] = async_get_sensor_history
            sensor_functions['list_sensors'] = async_list_sensors

            # Execute the code in the sandbox with historical data and Arduino access
            output: SandboxOutput = execute_python_code(
                code,
                sensor_functions,
                timeseries_store=self.timeseries_store,
                arduino_commander=self.arduino_commander,
                output_format=output_format,
            )

            # Log sandbox output details
            logger.info(
                "[IMAGE DEBUG] Sandbox execution completed",
                success=output.error is None,
                num_images=len(output.images),
                has_stdout=bool(output.stdout),
                has_error=output.error is not None,
                error_msg=output.error[:200] if output.error else None,
                stdout_preview=output.stdout[:100] if output.stdout else None,
            )

            # Build result
            result = {
                "success": output.error is None,
                "stdout": output.stdout if output.stdout else None,
                "stderr": output.stderr if output.stderr else None,
                "error": output.error,
                "result": output.result,
                "images": [],
                "html_outputs": output.html_outputs if output.html_outputs else [],
            }

            # Include any generated images
            for img in output.images:
                img_dict = {
                    "format": img.get("format", "png"),
                    "data": img.get("data"),  # base64-encoded image data
                    "figure_num": img.get("figure_num"),
                }
                result["images"].append(img_dict)
                logger.info(
                    "[IMAGE DEBUG] Added image to result",
                    format=img_dict["format"],
                    figure_num=img_dict["figure_num"],
                    data_length=len(img_dict["data"]) if img_dict["data"] else 0,
                )

            logger.info(
                "[IMAGE DEBUG] run_code returning",
                num_images_in_result=len(result["images"]),
            )
            return result

        # Generic HTTP fetch handler
        async def handle_fetch_url(
            url: str,
            method: str = "GET",
            headers: dict | None = None,
            params: dict | None = None,
        ) -> dict:
            """Fetch data from any URL."""
            client = get_http_client()
            return await client.fetch(url, method=method, headers=headers, params=params)

        # API Discovery handlers
        async def handle_discover_apis(
            query: str | None = None,
            category: str | None = None,
            auth: str = "No",
        ) -> dict:
            """Search for public APIs."""
            discovery = get_api_discovery()
            return await discovery.search_apis(query=query, category=category, auth=auth)

        async def handle_get_api_categories() -> dict:
            """Get available API categories."""
            discovery = get_api_discovery()
            return await discovery.get_categories()

        async def handle_get_iot_apis() -> dict:
            """Get curated IoT-relevant APIs."""
            discovery = get_api_discovery()
            return await discovery.get_suggested_apis_for_iot()

        # Local sensor history handler
        async def handle_query_sensor_history(
            sensor_type: str,
            hours: float = 24.0,
            include_stats: bool = True,
            include_trend: bool = True,
        ) -> dict:
            """Query local sensor history with stats and trend."""
            if self.timeseries_store is None:
                return {
                    "error": "Time series storage not initialized",
                    "hint": "Storage is initialized when running the full application",
                }

            try:
                readings = await self.timeseries_store.get_by_sensor(sensor_type, hours)

                if not readings:
                    return {
                        "sensor_type": sensor_type,
                        "hours": hours,
                        "count": 0,
                        "readings": [],
                        "message": f"No {sensor_type} readings found in the last {hours} hours",
                    }

                # Format readings, then downsample to avoid context window overflow
                formatted_readings = [
                    {"timestamp": r.timestamp.isoformat(), "value": r.value, "unit": r.unit}
                    for r in readings
                ]

                # Downsample if too many points
                if len(formatted_readings) > MAX_SENSOR_HISTORY_POINTS:
                    original_count = len(formatted_readings)
                    step = original_count / MAX_SENSOR_HISTORY_POINTS
                    indices = [0]  # Always include first
                    for i in range(1, MAX_SENSOR_HISTORY_POINTS - 1):
                        indices.append(int(i * step))
                    indices.append(original_count - 1)  # Always include last
                    indices = sorted(set(indices))
                    formatted_readings = [formatted_readings[i] for i in indices]
                    downsampling_info = {
                        "original_count": original_count,
                        "was_downsampled": True,
                        "returned_count": len(formatted_readings),
                        "sample_interval": f"~1 per {int(step)} readings"
                    }
                else:
                    downsampling_info = None

                response = {
                    "sensor_type": sensor_type,
                    "hours": hours,
                    "count": len(formatted_readings),
                    "readings": formatted_readings,
                }

                if downsampling_info:
                    response["downsampling"] = downsampling_info

                if include_stats:
                    stats = await self.timeseries_store.get_stats(sensor_type, hours)
                    response["stats"] = {
                        "min": stats.min_value,
                        "max": stats.max_value,
                        "avg": round(stats.avg_value, 2) if stats.avg_value else None,
                        "count": stats.count,
                    }

                if include_trend:
                    trend = await self.timeseries_store.get_trend(sensor_type, hours)
                    response["trend"] = {
                        "direction": trend.direction,
                        "change_percent": round(trend.change_percent, 2) if trend.change_percent else None,
                        "stability": trend.stability,
                    }

                return response

            except Exception as e:
                return {"error": str(e), "sensor_type": sensor_type, "hours": hours}

        # Build tool definitions with dynamic placeholders
        sensor_types = self.sensor_registry.get_sensor_types()
        purposes = list(CONDITION_THRESHOLDS.keys())

        tools = [
            Tool(
                name="read_sensors",
                description="Read current values from available sensors. Returns temperature, humidity, motion data, audio levels, etc. with units and timestamps. Call list_sensors first to see what's available.",
                parameters={
                    "type": "object",
                    "properties": {
                        "sensor_types": {
                            "type": "array",
                            "items": {"type": "string", "enum": sensor_types},
                            "description": "Specific sensors to read. If omitted, reads all available sensors."
                        }
                    },
                    "required": []
                },
            ),
            Tool(
                name="get_sensor_history",
                description="Retrieve historical readings from a specific sensor over a time period. Returns a list of timestamped readings.",
                parameters={
                    "type": "object",
                    "properties": {
                        "sensor_type": {
                            "type": "string",
                            "enum": sensor_types,
                            "description": "The type of sensor to get history for.",
                        },
                        "hours": {
                            "type": "number",
                            "description": "Number of hours of history to retrieve. Must be positive.",
                            "minimum": 0.1,
                            "maximum": 168,  # 1 week max
                        },
                        "include_stats": {
                            "type": "boolean",
                            "description": "If true, include statistics (min, max, mean) in the response.",
                            "default": False,
                        },
                        "include_trend": {
                            "type": "boolean",
                            "description": "If true, include trend analysis (increasing/decreasing/stable) in the response.",
                            "default": False,
                        },
                    },
                    "required": ["sensor_type", "hours"],
                },
            ),
            Tool(
                name="list_sensors",
                description="List all sensors and their availability status. ALWAYS call this first to know what sensors you can use. Returns which sensors are connected and working, which are missing, their capabilities, and advice for adding missing sensors.",
                parameters={
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            ),
            Tool(
                name="check_conditions_for",
                description="Assess current environmental conditions against optimal ranges for a specific purpose. Works with any sensor that has defined thresholds. Returns readings, status (optimal/warning/critical), and actionable recommendations.",
                parameters={
                    "type": "object",
                    "properties": {
                        "purpose": {
                            "type": "string",
                            "enum": purposes,
                            "description": "The purpose to check conditions for.",
                        },
                    },
                    "required": ["purpose"],
                },
            ),
            Tool(
                name="suggest_missing_sensor",
                description="Get hardware recommendations for adding a missing sensor type. Returns compatible sensors with prices, specifications, and where to buy them.",
                parameters={
                    "type": "object",
                    "properties": {
                        "sensor_type": {
                            "type": "string",
                            "enum": sensor_types,
                            "description": "The type of sensor to get recommendations for.",
                        },
                    },
                    "required": ["sensor_type"],
                },
            ),
            Tool(
                name="run_code",
                description="""*** NOTE: For visualizations (charts, graphs, trends), use create_visual instead - it produces better results automatically. ***

*** NO IMPORTS ALLOWED - plt, np, pd ARE ALREADY AVAILABLE ***

Execute Python code in a sandboxed environment for data analysis and calculations (NOT for visualizations - use create_visual for those).

================ CRITICAL: USE ACTUAL SENSOR VALUES ================
You MUST use the EXACT values returned from read_sensors, NOT placeholder/made-up values!
Using real data is CRITICAL for accurate visualizations - the whole point is to show REAL sensor readings.

WRONG - Using placeholder values (NEVER DO THIS):
    If read_sensors returned temperature=30.76, humidity=65.2
    code="temp=28; humidity=60; ..."  # BAD! These are made-up numbers!

RIGHT - Using actual values from read_sensors:
    If read_sensors returned temperature=30.76, humidity=65.2
    code="temp=30.76; humidity=65.2; ..."  # CORRECT! Exact values from sensor!

Example: If read_sensors returned {"readings": {"temperature": {"value": 30.76}, "humidity": {"value": 65.2}}}
    Use: code="temp=30.76; hum=65.2; plt.bar(['Temperature','Humidity'],[temp,hum]); plt.show()"
    NOT: code="temp=28; hum=50; plt.bar(['Temperature','Humidity'],[temp,hum]); plt.show()"
======================================================================

================ CRITICAL: NO IMPORTS ================
DO NOT write "import" ANYWHERE in your code!
plt, np, pd, px, go are ALREADY LOADED and READY TO USE.

WRONG (will crash):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    plt.bar(['A'], [1])

RIGHT (works):
    plt.bar(['A'], [1])
    plt.show()

The libraries are PRE-INJECTED. Just use them directly:
- plt = matplotlib.pyplot (ALREADY IMPORTED)
- np = numpy (ALREADY IMPORTED)
- pd = pandas (ALREADY IMPORTED)
- px = plotly.express (ALREADY IMPORTED)
- go = plotly.graph_objects (ALREADY IMPORTED)
- Also available: datetime, timezone, ZoneInfo, math, json, statistics, random
======================================================

SANDBOX ISOLATION: You CANNOT call read_sensors(), fetch_url(), or any other tools from within the code. These functions do NOT exist in the sandbox.

CORRECT PATTERN - Get data first, then pass ACTUAL values as literals:
1. Call read_sensors tool to get sensor data
2. Note the EXACT values returned (e.g., temperature: 30.76, not "around 30")
3. Use run_code with those EXACT values embedded in the code

Example workflow:
- First: read_sensors() returns {"readings": {"temperature": {"value": 30.76}}}
- First: fetch_url(url='...weather...') returns {"current_weather": {"temperature": 18.2}}
- Then: run_code with code="indoor=30.76; outdoor=18.2; plt.bar(['Indoor','Outdoor'],[indoor,outdoor]); plt.show()"
  (Note: indoor=30.76 because that's EXACTLY what read_sensors returned, NOT a rounded or placeholder value)

PLOTLY SUPPORT: Use plotly for interactive HTML visualizations.
- Use save_figure(fig) to capture Plotly figures (works like plt.show() for matplotlib)
- Set output_format="html" for interactive charts, "png" for static images, "both" for both
- Example: fig = px.bar(x=['A','B'], y=[1,2]); save_figure(fig)
- Example: fig = go.Figure(go.Scatter(x=[1,2,3], y=[4,5,6])); save_figure(fig)

WRONG (will fail): code="import numpy as np; ..."  # NO IMPORTS - np is already available!
WRONG (will fail): code="temp = read_sensors()['temperature']"  # read_sensors doesn't exist in sandbox
WRONG (inaccurate): code="temp=28; ..."  # When read_sensors returned 30.76 - DO NOT use placeholder values!
RIGHT: code="temp=30.76; plt.plot([temp]); plt.show()"  # Use the EXACT literal value from read_sensors""",
                parameters={
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "Python code to execute. CRITICAL: Use the EXACT literal values from previous read_sensors/fetch_url calls - NOT placeholder or made-up values. If read_sensors returned temperature=30.76, use temp=30.76, NOT temp=28. Example: 'temp=30.76; plt.bar([\"Sensor\"],[temp]); plt.show()'",
                        },
                        "output_format": {
                            "type": "string",
                            "enum": ["png", "html", "both"],
                            "description": "Output format for visualizations. 'png' for static images (default), 'html' for interactive Plotly charts, 'both' for both formats.",
                            "default": "png",
                        },
                    },
                    "required": ["code"],
                },
            ),
            # API Discovery tools
            Tool(
                name="discover_apis",
                description="Search for public APIs. WARNING: Many APIs found here require API keys you don't have. For weather/air quality, use get_iot_apis instead - it has FREE APIs with ready-to-use URLs. Only use discover_apis for non-weather APIs or exploring.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search term for API name/description (e.g., 'weather', 'air quality').",
                        },
                        "category": {
                            "type": "string",
                            "description": "Category filter (Weather, Environment, Science, Health, Geocoding, etc.).",
                        },
                        "auth": {
                            "type": "string",
                            "enum": ["No", "apiKey", "OAuth"],
                            "description": "Authentication type. Use 'No' for free APIs (default).",
                            "default": "No",
                        },
                    },
                    "required": [],
                },
            ),
            Tool(
                name="get_api_categories",
                description="Get list of available API categories. Use this to see what categories exist, then use discover_apis(category=...) to find specific APIs.",
                parameters={
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            ),
            Tool(
                name="get_iot_apis",
                description="PREFERRED for weather/air quality data. Returns curated FREE APIs (Open-Meteo, OpenAQ) with ready-to-use example URLs - NO API keys needed! Use the example URLs directly with fetch_url.",
                parameters={
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            ),
            # Generic data fetching tool
            Tool(
                name="fetch_url",
                description="Fetch data from any URL (like curl/wget). Use AFTER discovering APIs with discover_apis or get_iot_apis. Gets JSON/CSV/text data that you can then visualize with create_visual.",
                parameters={
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "The URL to fetch (http or https). Can include query params in URL or use params argument.",
                        },
                        "method": {
                            "type": "string",
                            "enum": ["GET", "POST"],
                            "description": "HTTP method (default GET).",
                            "default": "GET",
                        },
                        "headers": {
                            "type": "object",
                            "description": "Optional HTTP headers as key-value pairs.",
                        },
                        "params": {
                            "type": "object",
                            "description": "Optional query parameters to append to URL.",
                        },
                    },
                    "required": ["url"],
                },
            ),
            # Local sensor history tool
            Tool(
                name="query_sensor_history",
                description="Query historical sensor data from stored data files (works WITHOUT hardware connected). Returns readings with timestamps, plus stats (min/max/avg) and trend (rising/falling/stable). Use this for past data, trends, insights, and history - it reads from disk storage, not live hardware. Combine with external data from fetch_url for comparison visualizations.",
                parameters={
                    "type": "object",
                    "properties": {
                        "sensor_type": {
                            "type": "string",
                            "enum": sensor_types,
                            "description": "Type of sensor (temperature, humidity, etc.).",
                        },
                        "hours": {
                            "type": "number",
                            "description": "Hours of history to retrieve.",
                            "minimum": 0.1,
                            "maximum": 168,
                            "default": 24,
                        },
                        "include_stats": {
                            "type": "boolean",
                            "description": "Include min/max/avg statistics.",
                            "default": True,
                        },
                        "include_trend": {
                            "type": "boolean",
                            "description": "Include trend analysis (rising/falling/stable).",
                            "default": True,
                        },
                    },
                    "required": ["sensor_type"],
                },
            ),
            # Weather with automatic fallback
            Tool(
                name="fetch_weather",
                description="SMART WEATHER TOOL with automatic fallback. Tries multiple free weather APIs until one succeeds: Open-Meteo (primary) -> wttr.in -> 7timer. Returns standardized weather data (temperature, humidity, conditions, wind, pressure). Use this instead of fetch_url for weather data - it handles API failures automatically!",
                parameters={
                    "type": "object",
                    "properties": {
                        "latitude": {
                            "type": "number",
                            "description": "Latitude (-90 to 90). Required if 'city' not provided.",
                            "minimum": -90,
                            "maximum": 90,
                        },
                        "longitude": {
                            "type": "number",
                            "description": "Longitude (-180 to 180). Required if 'city' not provided.",
                            "minimum": -180,
                            "maximum": 180,
                        },
                        "city": {
                            "type": "string",
                            "description": "City name (e.g., 'Singapore', 'New York'). Will be geocoded to coordinates. Use this OR latitude/longitude.",
                        },
                        "include_raw": {
                            "type": "boolean",
                            "description": "Include raw API response for debugging.",
                            "default": False,
                        },
                    },
                    "required": [],
                },
            ),
            Tool(
                name="fetch_air_quality",
                description="SMART AIR QUALITY TOOL with automatic fallback. Tries Open-Meteo Air Quality first, then OpenAQ for real station data. Returns PM2.5, PM10, AQI, and other pollutant levels. Use this instead of fetch_url for air quality data!",
                parameters={
                    "type": "object",
                    "properties": {
                        "latitude": {
                            "type": "number",
                            "description": "Latitude (-90 to 90). Required if 'city' not provided.",
                            "minimum": -90,
                            "maximum": 90,
                        },
                        "longitude": {
                            "type": "number",
                            "description": "Longitude (-180 to 180). Required if 'city' not provided.",
                            "minimum": -180,
                            "maximum": 180,
                        },
                        "city": {
                            "type": "string",
                            "description": "City name (e.g., 'Singapore', 'Beijing'). Will be geocoded to coordinates.",
                        },
                        "include_raw": {
                            "type": "boolean",
                            "description": "Include raw API response for debugging.",
                            "default": False,
                        },
                    },
                    "required": [],
                },
            ),
            # User memory tool
            Tool(
                name="remember",
                description="Save a note about the user's preferences or important info. Use this when the user says 'remember', 'next time', 'i prefer', 'always use', etc. Examples: 'prefers celsius', 'lives in chiang mai', 'likes detailed charts'.",
                parameters={
                    "type": "object",
                    "properties": {
                        "note": {
                            "type": "string",
                            "description": "The preference or info to remember about this user.",
                        },
                    },
                    "required": ["note"],
                },
            ),
            # =================================================================
            # LLM-as-Middleware Primitive Tools
            # =================================================================
            Tool(
                name="read_state",
                description="Read a file from the agent workspace. Use for checking metrics, behaviors, or stored state.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path relative to workspace (e.g., 'behaviors/daily_summary.md', 'state/user_123/goals.json')",
                        },
                    },
                    "required": ["path"],
                },
            ),
            Tool(
                name="write_state",
                description=(
                    "Write a file to workspace. SCHEDULING: Write to 'behaviors/name.md' with YAML frontmatter to schedule recurring tasks. "
                    "Format: ---\\nschedule: every 1 hour\\nuser_id: <user_id>\\ntimezone: UTC\\ndescription: What it does\\n---\\n<prompt for agent to execute>. "
                    "Use '<user_id>' as placeholder - it will be auto-replaced with the actual user ID. "
                    "Schedules: 'every X minutes/hours', 'every day at HH:MM', 'every monday at 9am'. The prompt runs automatically and results sent to user."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path relative to workspace (e.g., 'behaviors/hourly_viz.md' for scheduling, 'state/user_prefs.json' for data)",
                        },
                        "content": {
                            "type": "string",
                            "description": "Content to write. For behaviors: YAML frontmatter + prompt. For state: any format.",
                        },
                    },
                    "required": ["path", "content"],
                },
            ),
            Tool(
                name="delete_state",
                description="Delete a file from workspace. Use to cancel scheduled behaviors (delete 'behaviors/name.md') or remove state.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path relative to workspace (e.g., 'behaviors/hourly_viz.md' to cancel that schedule)",
                        },
                    },
                    "required": ["path"],
                },
            ),
            Tool(
                name="list_state",
                description="List files in a workspace directory. Use to see available behaviors, metrics, etc.",
                parameters={
                    "type": "object",
                    "properties": {
                        "directory": {
                            "type": "string",
                            "description": "Directory path (e.g., 'behaviors/', 'metrics/')",
                        },
                    },
                    "required": ["directory"],
                },
            ),
            Tool(
                name="schedule_task",
                description=(
                    "Schedule a recurring task. Use when user says 'every hour', 'at 9pm daily', 'remind me', 'schedule', etc. "
                    "The task_prompt will be executed automatically at the scheduled time and results sent to user."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Short name for the task (used as filename, e.g., 'hourly_viz')",
                        },
                        "schedule": {
                            "type": "string",
                            "description": "When to run: 'every 1 hour', 'every 30 minutes', 'every day at 21:00', 'every monday at 9am'",
                        },
                        "task_prompt": {
                            "type": "string",
                            "description": "What to do when triggered (e.g., 'Read sensors, create bar chart of temp/humidity, send to user with casual message')",
                        },
                        "description": {
                            "type": "string",
                            "description": "Brief description of what this scheduled task does",
                        },
                    },
                    "required": ["name", "schedule", "task_prompt", "description"],
                },
            ),
            Tool(
                name="cancel_schedule",
                description="Cancel/delete a scheduled task. Use when user says 'cancel', 'stop', 'remove' a schedule.",
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Name of the scheduled task to cancel (from list_behaviors)",
                        },
                    },
                    "required": ["name"],
                },
            ),
            Tool(
                name="list_behaviors",
                description="List all scheduled tasks showing name, schedule, next run time, and status. Use when user asks 'what's scheduled?', 'my schedules', 'what reminders?'",
                parameters={
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            ),
            Tool(
                name="send_message",
                description="Send a message to the user. For proactive alerts, summaries, or scheduled notifications. Can include images.",
                parameters={
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "Message text to send",
                        },
                        "images": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional base64-encoded PNG images to send",
                        },
                    },
                    "required": ["text"],
                },
            ),
            # =================================================================
            # Output/Actuator Control Tools
            # =================================================================
            Tool(
                name="list_outputs",
                description="List available controllable outputs (LEDs, relays, switches, etc.) and their current states. ALWAYS call this before set_output to see what you can control.",
                parameters={
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            ),
            Tool(
                name="set_output",
                description="Control an output device (turn on/off lights, relays, etc.). Call list_outputs first to see what's available.",
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Output identifier (e.g., 'led', 'relay1', 'light')",
                        },
                        "value": {
                            "type": "string",
                            "description": "Target state: 'on', 'off', or numeric 0-255 for PWM/dimming",
                        },
                    },
                    "required": ["name", "value"],
                },
            ),
            # =================================================================
            # Visualization Middleware Tool
            # =================================================================
            Tool(
                name="create_visual",
                description="""*** USE THIS TOOL for ALL visualization requests (charts, trends, graphs, dashboards) - MANDATORY ***

Create beautiful Apple Watch Health-style visualizations. YOU specify WHAT to show, the middleware handles HOW to render it beautifully.

IMPORTANT: Use EXACT values from read_sensors! If read_sensors returned temperature=30.76, use value=30.76, NOT a rounded value.

NEVER use run_code for visualizations - always use this tool instead.

Component types:
- gauge: Circular ring gauge (best for single metrics with min/max range)
- metric: Simple value display card
- sparkline: Mini trend line from historical values
- bar: Bar chart for comparing multiple values
- status: Status indicator (good/caution/bad)
- card: Information card with title/content

Example - Environment dashboard:
{
  "components": [
    {"type": "gauge", "value": 30.76, "label": "Temperature", "unit": "°C", "min": 0, "max": 50, "sensor_type": "temperature"},
    {"type": "gauge", "value": 65.2, "label": "Humidity", "unit": "%", "min": 0, "max": 100, "sensor_type": "humidity"},
    {"type": "metric", "value": 1013, "label": "Pressure", "unit": "hPa"},
    {"type": "sparkline", "values": [{"value": 28}, {"value": 29}, {"value": 30}, {"value": 29.5}, {"value": 30.76}], "label": "Temp Trend", "sensor_type": "temperature"}
  ],
  "layout": "grid",
  "title": "Environment Summary"
}

Example - Comparison bar chart:
{
  "components": [
    {"type": "bar", "values": [{"label": "Indoor", "value": 30.76}, {"label": "Outdoor", "value": 18.2}]}
  ],
  "title": "Temperature Comparison"
}

The sensor_type field auto-applies correct colors and thresholds (temperature=red ring, humidity=blue ring, etc.).""",
                parameters={
                    "type": "object",
                    "properties": {
                        "components": {
                            "type": "array",
                            "description": "List of visualization components to render",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "type": {
                                        "type": "string",
                                        "enum": ["gauge", "metric", "sparkline", "bar", "status", "card"],
                                        "description": "Component type",
                                    },
                                    "value": {
                                        "type": "number",
                                        "description": "Current value (for gauge, metric)",
                                    },
                                    "values": {
                                        "type": "array",
                                        "description": "Data points for sparklines/bars. Use objects with a required numeric 'value' and optional 'label'. For sparklines, omit 'label'. For bar charts, include both.",
                                        "items": {
                                            "type": "object",
                                            "properties": {
                                                "label": {"type": "string", "description": "Label for a bar (optional for sparkline points)"},
                                                "value": {"type": "number", "description": "Numeric value for this point/bar"},
                                            },
                                            "required": ["value"],
                                        },
                                    },
                                    "label": {
                                        "type": "string",
                                        "description": "Display label",
                                    },
                                    "unit": {
                                        "type": "string",
                                        "description": "Unit string (e.g., '°C', '%', 'hPa')",
                                    },
                                    "min": {
                                        "type": "number",
                                        "description": "Minimum value for gauge scale",
                                    },
                                    "max": {
                                        "type": "number",
                                        "description": "Maximum value for gauge scale",
                                    },
                                    "sensor_type": {
                                        "type": "string",
                                        "description": "Sensor type for auto-coloring (temperature, humidity, pressure, etc.)",
                                    },
                                    "status": {
                                        "type": "string",
                                        "enum": ["good", "caution", "bad", "normal"],
                                        "description": "Force a status for coloring",
                                    },
                                    "color": {
                                        "type": "string",
                                        "description": "Override color (hex code)",
                                    },
                                    "title": {
                                        "type": "string",
                                        "description": "Title for card component",
                                    },
                                    "content": {
                                        "type": "string",
                                        "description": "Content for card component",
                                    },
                                    "message": {
                                        "type": "string",
                                        "description": "Message for status component",
                                    },
                                },
                                "required": ["type"],
                            },
                        },
                        "layout": {
                            "type": "string",
                            "enum": ["grid", "row", "column", "dashboard"],
                            "description": "Layout mode: grid (auto), row (horizontal), column (vertical), dashboard (optimized)",
                            "default": "grid",
                        },
                        "title": {
                            "type": "string",
                            "description": "Optional title for the visualization",
                        },
                        "subtitle": {
                            "type": "string",
                            "description": "Optional subtitle",
                        },
                    },
                    "required": ["components"],
                },
            ),
            # =================================================================
            # Video Generation Tool
            # =================================================================
            Tool(
                name="render_video",
                description=f"""Creates animated videos from Remotion TSX. Animation is MANDATORY - static JSX fails.

{REMOTION_ANIMATION_GUIDE}
WRONG (static): `const MyVideo = () => <h1>Text</h1>;`
RIGHT (animated):
```tsx
const MyVideo = () => {{
  const frame = useCurrentFrame();
  const opacity = interpolate(frame, [0, 30], [0, 1], {{extrapolateRight: 'clamp'}});
  return <AbsoluteFill style={{{{backgroundColor: '#000'}}}}><h1 style={{{{opacity}}}}>Text</h1></AbsoluteFill>;
}};
export default MyVideo;
```
Requirements: default-export component, useCurrentFrame(), interpolate()/spring() for motion.""",
                parameters={
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "Complete Remotion TSX code with ANIMATION. MUST: (1) import useCurrentFrame, interpolate from 'remotion', (2) call useCurrentFrame() to get frame number, (3) use interpolate(frame, ...) or spring() to animate CSS properties. Static JSX without animation hooks is NOT acceptable.",
                        },
                        "duration_seconds": {
                            "type": "number",
                            "description": "Video duration in seconds",
                            "default": 5,
                        },
                        "fps": {
                            "type": "number",
                            "description": "Frames per second",
                            "default": 30,
                        },
                        "width": {
                            "type": "number",
                            "description": "Video width in pixels",
                            "default": 1080,
                        },
                        "height": {
                            "type": "number",
                            "description": "Video height in pixels",
                            "default": 1080,
                        },
                        "format": {
                            "type": "string",
                            "enum": ["mp4", "webm", "gif"],
                            "description": "Output format",
                            "default": "mp4",
                        },
                        "preset": {
                            "type": "string",
                            "enum": ["square", "vertical", "landscape", "preview"],
                            "description": "Convenience render preset.",
                        },
                    },
                    "required": ["code"],
                },
            ),
        ]

        # User memory handler
        async def handle_remember(note: str) -> dict:
            """Save a note about the user."""
            from iot_agent.bot.handlers import current_user_id, add_user_note
            try:
                user_id = current_user_id.get()
                add_user_note(user_id, note)
                return {"saved": True, "note": note}
            except LookupError:
                return {"saved": False, "error": "no user context"}

        # =================================================================
        # LLM-as-Middleware Primitive Tool Handlers
        # =================================================================
        async def handle_read_state(path: str) -> dict:
            """Read a file from the workspace."""
            workspace = self.workspace or get_workspace()
            if workspace is None:
                return {"error": "Workspace not initialized"}

            content = await workspace.read(path)
            if content is None:
                return {"error": f"File not found or could not be read: {path}"}

            return {"path": path, "content": content}

        async def handle_write_state(path: str, content: str) -> dict:
            """Write a file to the workspace.

            For behavior files (behaviors/*.md), automatically injects the current
            user_id if the LLM uses a placeholder like <user_id>.
            """
            workspace = self.workspace or get_workspace()
            if workspace is None:
                return {"error": "Workspace not initialized"}

            # For behavior files, auto-inject the current user_id if placeholder is used
            if path.startswith("behaviors/") and path.endswith(".md"):
                from iot_agent.bot.handlers import current_user_id
                try:
                    user_id = current_user_id.get()
                    # Replace common placeholder patterns with actual user_id
                    content = content.replace("<user_id>", str(user_id))
                    content = content.replace("user_id: <telegram_id>", f"user_id: {user_id}")
                    content = content.replace("<telegram_id>", str(user_id))
                except LookupError:
                    # No user context available - behavior file may fail to parse later
                    logger.warning(
                        "Writing behavior file without user context - user_id placeholder not replaced",
                        path=path,
                    )

            success = await workspace.write(path, content)
            if not success:
                return {"error": f"Failed to write file: {path}"}

            return {"success": True, "path": path, "bytes_written": len(content)}

        async def handle_delete_state(path: str) -> dict:
            """Delete a file from the workspace."""
            workspace = self.workspace or get_workspace()
            if workspace is None:
                return {"error": "Workspace not initialized"}

            success = await workspace.delete(path)
            if not success:
                return {"error": f"Failed to delete file (may not exist): {path}"}

            return {"success": True, "path": path}

        async def handle_list_state(directory: str) -> dict:
            """List files in a workspace directory."""
            workspace = self.workspace or get_workspace()
            if workspace is None:
                return {"error": "Workspace not initialized"}

            entries = await workspace.list(directory)
            return {"directory": directory, "entries": entries, "count": len(entries)}

        async def handle_list_behaviors() -> dict:
            """List all scheduled behaviors with schedule info."""
            from iot_agent.heartbeat.parser import parse_behavior, BehaviorParseError
            from iot_agent.heartbeat.schedule import parse_schedule, get_next_run, format_schedule_human

            workspace = self.workspace or get_workspace()
            if workspace is None:
                return {"error": "Workspace not initialized"}

            # List all behavior files
            entries = await workspace.list("behaviors")
            behaviors = []

            for entry in entries:
                if not entry.endswith(".md"):
                    continue

                path = f"behaviors/{entry}"
                content = await workspace.read(path)
                if content is None:
                    continue

                try:
                    behavior = parse_behavior(content, entry)

                    # Parse the schedule to get next run time
                    schedule_info = {}
                    try:
                        schedule = parse_schedule(behavior.schedule)
                        next_run = get_next_run(schedule)
                        schedule_info = {
                            "type": schedule.type,
                            "human_readable": format_schedule_human(schedule),
                            "next_run": next_run.isoformat() if next_run else None,
                        }
                    except ValueError as e:
                        schedule_info = {"error": str(e)}

                    behaviors.append({
                        "name": behavior.name,
                        "file": entry,
                        "schedule": behavior.schedule,
                        "schedule_info": schedule_info,
                        "description": behavior.description,
                        "user_id": behavior.user_id,
                        "enabled": behavior.enabled,
                        "last_run": behavior.last_run.isoformat() if behavior.last_run else None,
                    })
                except BehaviorParseError as e:
                    logger.warning("Failed to parse behavior file", file=entry, error=str(e))
                    behaviors.append({
                        "file": entry,
                        "error": str(e),
                    })

            return {"behaviors": behaviors, "count": len(behaviors)}

        async def handle_send_message(text: str, images: list[str] | None = None) -> dict:
            """Send a message to the current user."""
            from iot_agent.bot.handlers import current_user_id
            from iot_agent.bot.registry import send_message as bot_send_message
            import base64
            import html

            try:
                user_id = current_user_id.get()
            except LookupError:
                return {"error": "No user context - cannot determine recipient"}

            # Convert base64 images to bytes if provided
            image_bytes = None
            if images:
                image_bytes = []
                for img_b64 in images:
                    try:
                        image_bytes.append(base64.b64decode(img_b64))
                    except Exception as e:
                        logger.warning("Failed to decode image", error=str(e))

            safe_text = html.escape(text)
            success = await bot_send_message(user_id, safe_text, images=image_bytes)

            if not success:
                return {"error": "Failed to send message"}

            return {
                "success": True,
                "user_id": user_id,
                "text_length": len(text),
                "images_sent": len(image_bytes) if image_bytes else 0,
            }

        # Schedule task handler - creates behavior files
        async def handle_schedule_task(
            name: str,
            schedule: str,
            task_prompt: str,
            description: str,
        ) -> dict:
            """Create a scheduled behavior that runs automatically."""
            from iot_agent.bot.handlers import current_user_id

            workspace = self.workspace or get_workspace()
            if workspace is None:
                return {"error": "Workspace not initialized"}

            # Get the current user ID for the behavior
            try:
                user_id = current_user_id.get()
            except LookupError:
                return {"error": "No user context - cannot determine who to send results to"}

            # Sanitize the name for use as filename
            safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in name.lower())
            filename = f"behaviors/{safe_name}.md"

            # Create the behavior file content with YAML frontmatter
            content = f"""---
schedule: {schedule}
user_id: {user_id}
timezone: UTC
description: {description}
---
{task_prompt}
"""

            success = await workspace.write(filename, content)
            if not success:
                return {"error": f"Failed to create schedule file: {filename}"}

            return {
                "success": True,
                "name": name,
                "schedule": schedule,
                "description": description,
                "file": filename,
                "message": f"Scheduled '{name}' to run {schedule}",
            }

        async def handle_cancel_schedule(name: str) -> dict:
            """Cancel a scheduled behavior by deleting its file."""
            workspace = self.workspace or get_workspace()
            if workspace is None:
                return {"error": "Workspace not initialized"}

            # Sanitize the name for use as filename
            safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in name.lower())
            filename = f"behaviors/{safe_name}.md"

            # Check if it exists first
            content = await workspace.read(filename)
            if content is None:
                return {"error": f"No schedule named '{name}' found"}

            success = await workspace.delete(filename)
            if not success:
                return {"error": f"Failed to delete schedule: {filename}"}

            return {
                "success": True,
                "name": name,
                "file": filename,
                "message": f"Cancelled schedule '{name}'",
            }

        # Weather/air quality handlers with fallback
        from iot_agent.external.weather import fetch_weather_with_fallback, fetch_air_quality_with_fallback

        async def handle_fetch_weather(
            latitude: float = None,
            longitude: float = None,
            city: str = None,
            include_raw: bool = False,
        ) -> dict:
            """Fetch weather data with automatic API fallback."""
            return await fetch_weather_with_fallback(
                latitude=latitude,
                longitude=longitude,
                city=city,
                include_raw=include_raw,
            )

        async def handle_fetch_air_quality(
            latitude: float = None,
            longitude: float = None,
            city: str = None,
            include_raw: bool = False,
        ) -> dict:
            """Fetch air quality data with automatic API fallback."""
            return await fetch_air_quality_with_fallback(
                latitude=latitude,
                longitude=longitude,
                city=city,
                include_raw=include_raw,
            )

        # =================================================================
        # Output/Actuator Control Handlers
        # =================================================================
        async def handle_list_outputs() -> dict:
            """List available controllable outputs."""
            if self.arduino_commander is None:
                return {
                    "outputs": [],
                    "message": "No hardware controller connected. Outputs require Arduino connection.",
                }
            try:
                result = await self.arduino_commander.list_outputs()
                return result
            except Exception as e:
                logger.warning("Failed to list outputs", error=str(e))
                return {"outputs": [], "error": str(e)}

        async def handle_set_output(name: str, value: str) -> dict:
            """Set an output to a specific state."""
            if self.arduino_commander is None:
                return {
                    "error": "No hardware controller connected",
                    "hint": "Output control requires Arduino connection",
                }
            try:
                result = await self.arduino_commander.set_output(name, value)
                logger.info(f"🔌 OUTPUT SET: {name} = {value}")
                return {
                    "success": True,
                    "name": name,
                    "state": value,
                    "timestamp": datetime.now().isoformat(),
                    **result,
                }
            except ValueError as e:
                return {"error": str(e), "name": name, "attempted_value": value}
            except Exception as e:
                logger.error("Failed to set output", name=name, value=value, error=str(e))
                return {"error": str(e), "name": name}

        # =================================================================
        # Visualization Middleware Handler
        # =================================================================
        async def handle_create_visual(
            components: list[dict],
            layout: str = "grid",
            title: str = None,
            subtitle: str = None,
        ) -> dict:
            """Create an Apple Watch Health-style visualization."""
            from iot_agent.visualization.renderer import create_visual as render_visual

            def _normalize_components(raw_components: list[dict]) -> list[dict]:
                """Normalize component payloads for renderer compatibility.

                Some providers (notably Gemini) require stricter JSON-schema shapes for tool
                parameters. In particular, `values` is represented as a list of objects
                with a numeric `value`. This normalizes both legacy and strict shapes into
                what the renderer expects.
                """
                normalized: list[dict] = []

                for component in raw_components or []:
                    if not isinstance(component, dict):
                        continue

                    comp = dict(component)
                    comp_type = comp.get("type")
                    values = comp.get("values")

                    if comp_type == "sparkline" and isinstance(values, list):
                        # Allow either [1,2,3] or [{"value":1}, ...]
                        if values and isinstance(values[0], dict):
                            extracted: list[float] = []
                            for item in values:
                                if not isinstance(item, dict):
                                    continue
                                v = item.get("value")
                                if isinstance(v, (int, float)):
                                    extracted.append(float(v))
                            comp["values"] = extracted

                    if comp_type == "bar" and isinstance(values, list):
                        # Allow either [{"label":"A","value":1}] or [1,2,3] (legacy)
                        if values and not isinstance(values[0], dict):
                            converted = []
                            for i, v in enumerate(values):
                                if isinstance(v, (int, float)):
                                    converted.append({"label": f"Item {i+1}", "value": float(v)})
                            comp["values"] = converted
                        elif values and isinstance(values[0], dict):
                            # Ensure required keys exist
                            fixed = []
                            for i, item in enumerate(values):
                                if not isinstance(item, dict):
                                    continue
                                v = item.get("value")
                                if not isinstance(v, (int, float)):
                                    continue
                                label = item.get("label")
                                fixed.append(
                                    {"label": label if isinstance(label, str) and label else f"Item {i+1}", "value": float(v)}
                                )
                            comp["values"] = fixed

                    normalized.append(comp)

                return normalized

            try:
                components = _normalize_components(components)
                result = await render_visual(
                    components=components,
                    layout=layout,
                    title=title,
                    subtitle=subtitle,
                )
                if result.get("success"):
                    logger.info(
                        "🎨 VISUAL CREATED",
                        components=len(components),
                        layout=layout,
                        has_title=bool(title),
                    )
                    # Transform result to match expected image format for Telegram sending
                    # The image handler expects an "images" array with items containing "data" field
                    image_base64 = result.get("image")
                    if image_base64:
                        result["images"] = [{
                            "data": image_base64,
                            "format": result.get("format", "png"),
                            "figure_num": 1,
                        }]
                        logger.info(
                            "[IMAGE DEBUG] create_visual transformed to images array",
                            num_images=1,
                            data_length=len(image_base64),
                        )
                return result
            except Exception as e:
                logger.error("Failed to create visual", error=str(e))
                return {"success": False, "error": str(e)}

        # =================================================================
        # Video Generation Handler
        # =================================================================
        async def handle_render_video(
            code: str,
            duration_seconds: float = 5,
            fps: int = 30,
            width: int = 1080,
            height: int = 1080,
            format: str = "mp4",
            preset: str | None = None,
        ) -> dict:
            """Render a video from Remotion TSX code."""
            import httpx

            try:
                port = int(os.getenv("REMOTION_PORT", "3456"))
                base_url = f"http://localhost:{port}"
                ok, hint = await self._ensure_remotion_runtime(base_url)
                if not ok:
                    logger.error("Remotion runtime not available", base_url=base_url, hint=hint)
                    return {"success": False, "error": "Remotion runtime not available", "hint": hint}

                # Send render request to the Remotion runtime
                async with httpx.AsyncClient(timeout=120.0) as client:
                    response = await client.post(
                        f"{base_url}/render",
                        json={
                            "code": code,
                            "duration": duration_seconds,
                            "fps": fps,
                            "width": width,
                            "height": height,
                            "format": format,
                            "preset": preset,
                        },
                    )

                    if response.status_code != 200:
                        error_text = response.text
                        logger.error(
                            "Remotion render failed",
                            status_code=response.status_code,
                            error=error_text,
                        )
                        return {"success": False, "error": f"Render failed: {error_text}"}

                    result = response.json()

                    if not result.get("success"):
                        return {"success": False, "error": result.get("error", "Unknown render error")}

                    video_path = result.get("video_path")
                    if not video_path:
                        return {"success": False, "error": "No video path returned from renderer"}

                    # Read the video file and encode as base64
                    try:
                        with open(video_path, "rb") as f:
                            video_bytes = f.read()
                        video_base64 = base64.b64encode(video_bytes).decode("utf-8")

                        logger.info(
                            "🎬 VIDEO RENDERED",
                            duration_seconds=duration_seconds,
                            fps=fps,
                            width=width,
                            height=height,
                            video_size_bytes=len(video_bytes),
                        )

                        return {
                            "success": True,
                            "video_base64": video_base64,
                            "format": format,
                        }
                    except FileNotFoundError:
                        return {"success": False, "error": f"Video file not found at {video_path}"}
                    except IOError as e:
                        return {"success": False, "error": f"Failed to read video file: {e}"}

            except httpx.ConnectError:
                logger.error("Remotion runtime not available")
                return {
                    "success": False,
                    "error": f"Remotion runtime not available. Make sure the render server is running at {base_url}",
                }
            except httpx.TimeoutException:
                logger.error("Remotion render timed out")
                return {"success": False, "error": "Video render timed out"}
            except Exception as e:
                logger.error("Failed to render video", error=str(e))
                return {"success": False, "error": str(e)}

        # Register tools with handlers
        handler_map = {
            "list_sensors": handle_list_sensors,
            "read_sensors": handle_read_sensors,
            "get_sensor_history": handle_get_sensor_history,
            "check_conditions_for": handle_check_conditions,
            "suggest_missing_sensor": handle_suggest_hardware,
            "run_code": handle_run_code,
            # API discovery & fetching
            "discover_apis": handle_discover_apis,
            "get_api_categories": handle_get_api_categories,
            "get_iot_apis": handle_get_iot_apis,
            "fetch_url": handle_fetch_url,
            "query_sensor_history": handle_query_sensor_history,
            # Weather/air quality with fallback
            "fetch_weather": handle_fetch_weather,
            "fetch_air_quality": handle_fetch_air_quality,
            # User memory
            "remember": handle_remember,
            # LLM-as-Middleware primitive tools
            "read_state": handle_read_state,
            "write_state": handle_write_state,
            "delete_state": handle_delete_state,
            "list_state": handle_list_state,
            "list_behaviors": handle_list_behaviors,
            "send_message": handle_send_message,
            # Scheduling tools (high-level wrappers)
            "schedule_task": handle_schedule_task,
            "cancel_schedule": handle_cancel_schedule,
            # Output/actuator control
            "list_outputs": handle_list_outputs,
            "set_output": handle_set_output,
            # Visualization middleware
            "create_visual": handle_create_visual,
            # Video generation
            "render_video": handle_render_video,
        }

        for tool in tools:
            tool.handler = handler_map.get(tool.name)
            self.register_tool(tool)


# =============================================================================
# For backwards compatibility - SENSOR_TOOLS list
# =============================================================================

def _create_sensor_tools_list() -> list[Tool]:
    """Create the SENSOR_TOOLS list dynamically."""
    registry = get_sensor_registry()
    sensor_types = registry.get_sensor_types()
    purposes = list(CONDITION_THRESHOLDS.keys())

    return [
        Tool(
            name="read_sensors",
            description="Read current values from available sensors. Returns temperature, humidity, motion data, audio levels, etc. with units and timestamps. Call list_sensors first to see what's available.",
            parameters={
                "type": "object",
                "properties": {
                    "sensor_types": {
                        "type": "array",
                        "items": {"type": "string", "enum": sensor_types},
                        "description": "Specific sensors to read. If omitted, reads all available sensors."
                    }
                },
                "required": []
            },
        ),
        Tool(
            name="get_sensor_history",
            description="Retrieve historical readings from a specific sensor over a time period. Returns a list of timestamped readings.",
            parameters={
                "type": "object",
                "properties": {
                    "sensor_type": {
                        "type": "string",
                        "enum": sensor_types,
                        "description": "The type of sensor to get history for.",
                    },
                    "hours": {
                        "type": "number",
                        "description": "Number of hours of history to retrieve. Must be positive.",
                        "minimum": 0.1,
                        "maximum": 168,
                    },
                    "include_stats": {
                        "type": "boolean",
                        "description": "If true, include statistics (min, max, mean) in the response.",
                        "default": False,
                    },
                    "include_trend": {
                        "type": "boolean",
                        "description": "If true, include trend analysis (increasing/decreasing/stable) in the response.",
                        "default": False,
                    },
                },
                "required": ["sensor_type", "hours"],
            },
        ),
        Tool(
            name="list_sensors",
            description="List all sensors and their availability status. ALWAYS call this first to know what sensors you can use.",
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
            },
        ),
        Tool(
            name="check_conditions_for",
            description="Assess current environmental conditions against optimal ranges for a specific purpose.",
            parameters={
                "type": "object",
                "properties": {
                    "purpose": {
                        "type": "string",
                        "enum": purposes,
                        "description": "The purpose to check conditions for.",
                    },
                },
                "required": ["purpose"],
            },
        ),
        Tool(
            name="suggest_missing_sensor",
            description="Get hardware recommendations for adding a missing sensor type.",
            parameters={
                "type": "object",
                "properties": {
                    "sensor_type": {
                        "type": "string",
                        "enum": sensor_types,
                        "description": "The type of sensor to get recommendations for.",
                    },
                },
                "required": ["sensor_type"],
            },
        ),
    ]


# Lazily initialized for backwards compatibility
SENSOR_TOOLS: list[Tool] = _create_sensor_tools_list()


def create_sensor_tools(
    registry: Optional[ToolRegistry] = None,
    sensor_manager: Any = None,
    timeseries_store: Any = None,
    auto_init_store: bool = True,
    workspace: WorkspaceManager = None,
) -> ToolRegistry:
    """
    Create a ToolRegistry with all sensor tools registered.

    Args:
        registry: Optional existing registry to add tools to.
                  If None, creates a new registry.
        sensor_manager: Optional SensorOrchestrator for real hardware access.
        timeseries_store: Optional TimeSeriesStore for historical data.
                         If None and auto_init_store is True, creates an in-memory store.
        auto_init_store: If True and timeseries_store is None, automatically
                        create an in-memory TimeSeriesStore for the LLM context.
        workspace: Optional WorkspaceManager for file-based state operations.

    Returns:
        ToolRegistry with sensor tools registered.
    """
    # Auto-initialize timeseries_store if requested and not provided
    if timeseries_store is None and auto_init_store:
        try:
            from iot_agent.storage.timeseries import TimeSeriesStore
            timeseries_store = TimeSeriesStore(
                data_dir=None,  # In-memory only
                max_readings=1000,
                max_hours=24,
                in_memory_only=True,
            )
            logger.info("Auto-initialized in-memory TimeSeriesStore for LLM context")
        except ImportError:
            logger.warning("Could not import TimeSeriesStore, historical data unavailable")

    if registry is None:
        registry = ToolRegistry(
            sensor_manager=sensor_manager,
            timeseries_store=timeseries_store,
            workspace=workspace,
        )
    else:
        # Update existing registry with provided dependencies
        if sensor_manager is not None:
            registry.sensor_manager = sensor_manager
        if timeseries_store is not None:
            registry.timeseries_store = timeseries_store
        if workspace is not None:
            registry.workspace = workspace
            set_workspace(workspace)

    # Tools are already registered in __init__, so just return
    return registry


# =============================================================================
# Interpretation Functions for Enriched Responses
# =============================================================================


def _interpret_temperature(temp_c: float) -> tuple[str, str]:
    """Interpret temperature reading with status and human-readable interpretation."""
    if temp_c < 0:
        return "critical", "Freezing temperature - risk of frost damage or pipe freezing"
    elif temp_c < 10:
        return "warning", "Cold environment - suitable for refrigeration, too cold for comfort"
    elif temp_c < 15:
        return "normal", "Cool temperature - good for wine/cheese storage, slightly cool for comfort"
    elif temp_c < 18:
        return "normal", "Mild temperature - comfortable for sleep, slightly cool for daytime"
    elif temp_c < 22:
        return "optimal", "Comfortable room temperature - ideal for human activity"
    elif temp_c < 26:
        return "normal", "Warm temperature - acceptable but may feel stuffy"
    elif temp_c < 30:
        return "warning", "Hot environment - uncomfortable, consider cooling"
    else:
        return "critical", "Very hot - risk of heat stress or equipment damage"


def _interpret_humidity(humidity: float) -> tuple[str, str]:
    """Interpret humidity reading with status and human-readable interpretation."""
    if humidity < 20:
        return "critical", "Very dry - risk of static, respiratory discomfort, wood cracking"
    elif humidity < 30:
        return "warning", "Dry environment - may cause dry skin and respiratory irritation"
    elif humidity < 40:
        return "normal", "Slightly dry - acceptable but humidification may help comfort"
    elif humidity < 60:
        return "optimal", "Comfortable humidity - ideal for human health and most storage"
    elif humidity < 70:
        return "normal", "Slightly humid - acceptable, monitor for mold in enclosed spaces"
    elif humidity < 80:
        return "warning", "Humid environment - risk of condensation and mold growth"
    else:
        return "critical", "Very humid - high mold risk, potential for water damage"


def _interpret_accelerometer(x: float, y: float, z: float) -> tuple[str, str]:
    """Interpret accelerometer reading with status and human-readable interpretation."""
    import math

    magnitude = math.sqrt(x**2 + y**2 + z**2)
    gravity_deviation = abs(magnitude - 9.8)
    horizontal = math.sqrt(x**2 + y**2)

    if gravity_deviation > 2.0:
        return "warning", f"Significant acceleration detected ({magnitude:.1f} m/s^2) - device in motion or falling"
    elif horizontal > 1.0:
        return "warning", f"Horizontal movement detected ({horizontal:.2f} m/s^2) - vibration or tilting"
    elif horizontal > 0.3:
        return "normal", "Minor vibration detected - slight movement or environmental vibration"
    elif abs(z - 9.8) < 0.2 and horizontal < 0.1:
        return "optimal", "Device at rest, level orientation - stable conditions"
    else:
        return "normal", f"Device stable with slight tilt - z-axis: {z:.2f} m/s^2"


def _interpret_gyroscope(x: float, y: float, z: float) -> tuple[str, str]:
    """Interpret gyroscope reading with status and human-readable interpretation."""
    import math

    rotation_rate = math.sqrt(x**2 + y**2 + z**2)

    if rotation_rate > 100:
        return "critical", f"Rapid rotation ({rotation_rate:.1f} deg/s) - device spinning or being handled roughly"
    elif rotation_rate > 30:
        return "warning", f"Moderate rotation ({rotation_rate:.1f} deg/s) - device being moved or rotated"
    elif rotation_rate > 5:
        return "normal", "Slight rotation detected - minor movement or vibration"
    else:
        return "optimal", "No rotation - device stationary and stable"


def _interpret_magnetometer(x: float, y: float, z: float) -> tuple[str, str]:
    """Interpret magnetometer reading with status and human-readable interpretation."""
    import math

    field_strength = math.sqrt(x**2 + y**2 + z**2)

    if field_strength < 20:
        return "warning", f"Weak magnetic field ({field_strength:.1f} uT) - possible magnetic shielding or interference"
    elif field_strength < 25:
        return "normal", f"Slightly weak magnetic field ({field_strength:.1f} uT) - near lower bound of Earth's field"
    elif field_strength < 65:
        return "optimal", f"Normal magnetic field ({field_strength:.1f} uT) - within Earth's typical range"
    elif field_strength < 100:
        return "normal", f"Elevated magnetic field ({field_strength:.1f} uT) - nearby metal or electronics may affect readings"
    else:
        return "warning", f"Strong magnetic field ({field_strength:.1f} uT) - significant magnetic interference detected"


def _interpret_audio_level(level_db: float) -> tuple[str, str]:
    """Interpret audio level reading with status and human-readable interpretation."""
    if level_db < 20:
        return "optimal", "Very quiet environment - ideal for concentration and sleep"
    elif level_db < 40:
        return "optimal", "Quiet environment - normal background noise level"
    elif level_db < 55:
        return "normal", "Moderate noise level - typical office or conversation level"
    elif level_db < 70:
        return "warning", "Elevated noise - may affect concentration, prolonged exposure not ideal"
    elif level_db < 85:
        return "warning", "Loud environment - risk of hearing fatigue with extended exposure"
    else:
        return "critical", "Very loud - risk of hearing damage with prolonged exposure"


def _interpret_pressure(pressure_hpa: float) -> tuple[str, str]:
    """Interpret pressure reading with status and human-readable interpretation."""
    if pressure_hpa < 980:
        return "warning", "Low pressure - possible storm approaching or high altitude"
    elif pressure_hpa < 1000:
        return "normal", "Below average pressure - typical for unsettled weather"
    elif pressure_hpa < 1020:
        return "optimal", "Normal atmospheric pressure - stable conditions"
    elif pressure_hpa < 1040:
        return "normal", "Above average pressure - typically indicates fair weather"
    else:
        return "warning", "High pressure - unusual, may indicate measurement error"


def _interpret_light(lux: float) -> tuple[str, str]:
    """Interpret light level reading with status and human-readable interpretation."""
    if lux < 10:
        return "normal", "Very dark - suitable for sleep or dark rooms"
    elif lux < 50:
        return "normal", "Dim lighting - ambient or night light level"
    elif lux < 300:
        return "normal", "Low light - typical for living rooms or evening settings"
    elif lux < 500:
        return "optimal", "Good light - ideal for general activities and reading"
    elif lux < 1000:
        return "normal", "Bright indoor lighting - good for detailed work"
    elif lux < 10000:
        return "normal", "Very bright - typical near windows or shaded outdoor areas"
    else:
        return "warning", "Direct sunlight level - may cause glare or eye strain"


def _interpret_motion(detected: bool) -> tuple[str, str]:
    """Interpret motion reading with status and human-readable interpretation."""
    if detected:
        return "normal", "Motion detected - activity in sensor range"
    else:
        return "optimal", "No motion - area is still"


# =============================================================================
# Dynamic Condition Checking
# =============================================================================

async def dynamic_check_conditions_for(
    purpose: str,
    sensor_manager: Any = None,
    sensor_registry: SensorRegistry = None,
) -> dict[str, Any]:
    """
    Check conditions for a purpose using any sensor that has defined thresholds.

    This function dynamically handles any sensor type that has thresholds defined
    in CONDITION_THRESHOLDS for the given purpose.

    When hardware is not connected, returns an error state rather than simulated data.
    """
    thresholds = CONDITION_THRESHOLDS.get(purpose)
    if not thresholds:
        return {
            "error": f"Unknown purpose: {purpose}",
            "available_purposes": list(CONDITION_THRESHOLDS.keys()),
        }

    registry = sensor_registry or get_sensor_registry()

    # Check if hardware is connected - return error if not
    if not sensor_manager:
        required_sensors = thresholds.get('required_sensors', [])
        recommended_sensors = thresholds.get('recommended_sensors', [])
        all_sensors = list(set(required_sensors + recommended_sensors))

        return {
            "error": "Hardware not connected",
            "status": "disconnected",
            "purpose": purpose,
            "purpose_name": thresholds.get("name", purpose),
            "timestamp": datetime.now().isoformat(),
            "message": f"Cannot check conditions for '{purpose}' - hardware is not connected",
            "required_sensors": required_sensors,
            "recommended_sensors": recommended_sensors,
            "hint": "Connect your Arduino or IoT device to check environmental conditions.",
            "hardware_advice": {
                sensor_type: registry.get_hardware_recommendation(sensor_type)
                for sensor_type in all_sensors
                if registry.get_hardware_recommendation(sensor_type)
            },
        }

    # Get current sensor readings from hardware
    sensor_readings = {}
    try:
        data = await sensor_manager.read_sensors()
        if hasattr(data, 'to_dict'):
            sensor_readings = data.to_dict(include_raw=False)
        else:
            # Fallback for legacy format - must match SensorData fields
            for attr in ['temperature', 'humidity', 'pressure', 'light', 'proximity',
                        'accelerometer', 'gyroscope', 'magnetometer', 'audio_level']:
                val = getattr(data, attr, None)
                if val is not None:
                    sensor_readings[attr] = val
    except Exception as e:
        logger.warning(f"Failed to read sensors: {e}")
        return {
            "error": "Failed to read sensors",
            "status": "error",
            "purpose": purpose,
            "purpose_name": thresholds.get("name", purpose),
            "timestamp": datetime.now().isoformat(),
            "message": f"Cannot check conditions for '{purpose}' - sensor read failed: {e}",
            "hint": "Hardware may be disconnected or unresponsive. Check serial/BLE connection.",
        }

    assessments = []
    overall_status = "optimal"
    recommendations = []
    missing_sensors = []

    # Get margin values for different sensor types
    margins = {
        "temperature": 3.0,
        "humidity": 10.0,
        "audio_level": 5.0,
        "light": 50.0,
        "pressure": 5.0,
    }

    # Check all sensors that have thresholds defined for this purpose
    for sensor_type, threshold in thresholds.items():
        # Skip non-sensor keys
        if sensor_type in ('name', 'required_sensors', 'recommended_sensors', 'vibration_sensitive'):
            continue

        if not isinstance(threshold, dict) or 'min' not in threshold:
            continue

        margin = margins.get(sensor_type, 5.0)

        # Get reading for this sensor
        reading = sensor_readings.get(sensor_type)

        if reading is None:
            # Sensor not available - report as missing (do NOT simulate values)
            is_required = sensor_type in thresholds.get('required_sensors', [])
            missing_sensors.append({
                "sensor": sensor_type,
                "required": is_required,
                "status": "unavailable",
                "reason": "sensor not connected or not reporting data",
                "advice": registry.get_hardware_recommendation(sensor_type),
            })
            # Add to assessments as unavailable (no simulated value)
            assessments.append({
                "sensor": sensor_type,
                "value": None,
                "unit": threshold.get('unit', 'unknown'),
                "status": "unavailable",
                "error": "No reading available - sensor not connected",
                "thresholds": {
                    "min": threshold['min'],
                    "max": threshold['max'],
                    "ideal": threshold.get('ideal'),
                },
            })
            continue

        # Handle vector values (like accelerometer)
        if isinstance(reading, dict):
            # For vector sensors, we might compute magnitude or just skip threshold check
            continue

        # Assess the reading against thresholds
        status, rec = _assess_value(reading, threshold, margin)

        assessment = {
            "sensor": sensor_type,
            "value": round(reading, 1) if isinstance(reading, float) else reading,
            "unit": threshold.get('unit', 'unknown'),
            "status": status,
            "thresholds": {
                "min": threshold['min'],
                "max": threshold['max'],
                "ideal": threshold.get('ideal'),
            },
        }

        assessments.append(assessment)

        if rec:
            recommendations.append(f"{rec} {sensor_type}")
        if status in ["warning", "critical"]:
            if overall_status != "critical":
                overall_status = status

    # Add info about recommended sensors that are missing
    for sensor_type in thresholds.get('recommended_sensors', []):
        if sensor_type not in sensor_readings:
            missing_sensors.append({
                "sensor": sensor_type,
                "required": False,
                "advice": registry.get_hardware_recommendation(sensor_type),
            })

    return {
        "purpose": purpose,
        "purpose_name": thresholds["name"],
        "timestamp": datetime.now().isoformat(),
        "overall_status": overall_status,
        "assessments": assessments,
        "recommendations": recommendations,
        "missing_sensors": missing_sensors,
    }


def _assess_value(value: float, threshold: dict, margin: float) -> tuple[str, str | None]:
    """Assess a value against thresholds. Returns (status, recommendation)."""
    if value < threshold["min"]:
        status = "warning" if threshold["min"] - value < margin else "critical"
        return status, "Increase"
    if value > threshold["max"]:
        status = "warning" if value - threshold["max"] < margin else "critical"
        return status, "Decrease"
    ideal = threshold.get("ideal", (threshold["min"] + threshold["max"]) / 2)
    if abs(value - ideal) <= margin:
        return "optimal", None
    return "acceptable", None


# =============================================================================
# Placeholder Handlers (for testing without hardware)
# =============================================================================

async def placeholder_read_sensors(
    sensor_types: list[str] | None = None,
    sensor_registry: SensorRegistry = None,
) -> dict[str, Any]:
    """
    Placeholder handler for reading sensors when hardware is not connected.

    Returns an error state indicating no hardware is connected, rather than
    returning mock/simulated data which could be misleading.
    """
    registry = sensor_registry or get_sensor_registry()
    timestamp = datetime.now().isoformat()

    # Get known sensor types for reference
    all_sensor_types = registry.get_sensor_types()
    types_requested = sensor_types if sensor_types else all_sensor_types

    return {
        "error": "Hardware not connected",
        "status": "disconnected",
        "timestamp": timestamp,
        "readings": {},
        "message": "No sensor readings available - hardware is not connected",
        "hint": "Connect your Arduino or IoT device to read actual sensor data. "
                "Check serial port connection or BLE pairing.",
        "sensors_requested": types_requested,
        "available_sensor_types": all_sensor_types,
        "advice": {
            "serial": "Verify the correct port, baudrate (115200), and that no other app (Serial Monitor) is holding the port.",
            "ble": "Confirm the device is powered, in range, and BLE is enabled on this machine.",
            "upgrade_option": "Consider Arduino Nano 33 BLE Sense Rev2 which includes many sensors built-in!",
        },
    }


def _generate_mock_reading(sensor_type: str, sensor_info: dict, timestamp: str) -> dict | None:
    """Generate a mock reading for a sensor type."""
    import random

    value_type = sensor_info.get('value_type', 'scalar')
    unit = sensor_info.get('unit', 'unknown')

    if value_type == 'scalar':
        if sensor_type == 'temperature':
            value = 20.0 + random.uniform(-5, 10)
            status, interpretation = _interpret_temperature(value)
        elif sensor_type == 'humidity':
            value = 45.0 + random.uniform(-10, 20)
            status, interpretation = _interpret_humidity(value)
        elif sensor_type == 'audio_level':
            value = 35.0 + random.uniform(-15, 25)
            status, interpretation = _interpret_audio_level(value)
        elif sensor_type == 'pressure':
            value = 1013.0 + random.uniform(-20, 20)
            status, interpretation = _interpret_pressure(value)
        elif sensor_type == 'light':
            value = 400.0 + random.uniform(-200, 400)
            status, interpretation = _interpret_light(value)
        else:
            # Generic scalar
            range_info = sensor_info.get('range', (0, 100))
            mid = (range_info[0] + range_info[1]) / 2
            value = mid + random.uniform(-mid/4, mid/4)
            status, interpretation = "normal", f"Reading within expected range"

        return {
            "sensor": sensor_type,
            "value": round(value, 2),
            "unit": unit,
            "status": status,
            "interpretation": interpretation,
            "timestamp": timestamp,
            "sensor_id": f"{sensor_type}_001",
        }

    elif value_type == 'vector':
        if sensor_type == 'accelerometer':
            x = round(random.uniform(-0.5, 0.5), 4)
            y = round(random.uniform(-0.5, 0.5), 4)
            z = round(9.8 + random.uniform(-0.1, 0.1), 4)
            status, interpretation = _interpret_accelerometer(x, y, z)
        elif sensor_type == 'gyroscope':
            x = round(random.uniform(-5, 5), 4)
            y = round(random.uniform(-5, 5), 4)
            z = round(random.uniform(-5, 5), 4)
            status, interpretation = _interpret_gyroscope(x, y, z)
        elif sensor_type == 'magnetometer':
            x = round(20.0 + random.uniform(-5, 5), 4)
            y = round(5.0 + random.uniform(-3, 3), 4)
            z = round(45.0 + random.uniform(-5, 5), 4)
            status, interpretation = _interpret_magnetometer(x, y, z)
        else:
            x, y, z = [round(random.uniform(-1, 1), 4) for _ in range(3)]
            status, interpretation = "normal", "Vector reading"

        return {
            "sensor": sensor_type,
            "x": x,
            "y": y,
            "z": z,
            "unit": unit,
            "status": status,
            "interpretation": interpretation,
            "timestamp": timestamp,
            "sensor_id": f"{sensor_type}_001",
        }

    elif value_type == 'boolean':
        value = random.random() > 0.9
        status, interpretation = _interpret_motion(value)
        return {
            "sensor": sensor_type,
            "value": value,
            "unit": unit,
            "status": status,
            "interpretation": interpretation,
            "timestamp": timestamp,
            "sensor_id": f"{sensor_type}_001",
        }

    return None


async def placeholder_get_sensor_history(
    sensor_type: str, hours: float, include_stats: bool = False, include_trend: bool = False
) -> dict[str, Any]:
    """
    Placeholder handler for sensor history when hardware is not connected.

    Returns an error state indicating no hardware is connected and no
    historical data is available, rather than returning mock data.
    """
    timestamp = datetime.now().isoformat()

    return {
        "error": "Hardware not connected",
        "status": "disconnected",
        "timestamp": timestamp,
        "sensor_type": sensor_type,
        "hours": hours,
        "reading_count": 0,
        "readings": [],
        "message": f"No historical data available for {sensor_type} - hardware is not connected",
        "hint": "Connect your Arduino or IoT device to collect and query sensor history. "
                "Historical data is only available when hardware has been collecting readings.",
        "advice": {
            "serial": "Verify the correct port, baudrate (115200), and that no other app (Serial Monitor) is holding the port.",
            "ble": "Confirm the device is powered, in range, and BLE is enabled on this machine.",
        },
    }


async def placeholder_list_sensors(
    sensor_registry: SensorRegistry = None,
) -> dict[str, Any]:
    """
    Placeholder handler for listing sensors when hardware is not connected.

    Returns an error state indicating no hardware is connected and lists
    the known sensor types that would be available with hardware.
    """
    registry = sensor_registry or get_sensor_registry()
    timestamp = datetime.now().isoformat()

    # Build list of known sensor types (all unavailable since no hardware)
    sensors = []
    for sensor_type, info in registry.get_all_sensors().items():
        sensor_info = {
            "type": sensor_type,
            "available": False,
            "reason": "hardware not connected",
            "capabilities": {
                "description": info.get("description", ""),
                "range": info.get("range"),
                "unit": info.get("unit"),
            },
        }

        # Add hardware recommendation for each sensor type
        hw_rec = registry.get_hardware_recommendation(sensor_type)
        if hw_rec:
            sensor_info["advice"] = {
                "sensors": hw_rec.get("sensors", []),
                "recommendation": hw_rec.get("recommendation", ""),
            }

        sensors.append(sensor_info)

    return {
        "error": "Hardware not connected",
        "status": "disconnected",
        "timestamp": timestamp,
        "message": "No sensors available - hardware is not connected",
        "sensors": sensors,
        "total_known_types": len(sensors),
        "available_count": 0,
        "hint": "Connect your Arduino or IoT device to access sensors. "
                "Check serial port connection or BLE pairing.",
        "advice": {
            "serial": "Verify the correct port, baudrate (115200), and that no other app (Serial Monitor) is holding the port.",
            "ble": "Confirm the device is powered, in range, and BLE is enabled on this machine.",
            "upgrade_option": "Consider Arduino Nano 33 BLE Sense Rev2 which includes temperature, humidity, accelerometer, gyroscope, magnetometer, and microphone built-in!",
        },
    }


async def placeholder_check_conditions_for(purpose: str) -> dict[str, Any]:
    """Placeholder handler for condition checking - delegates to dynamic handler."""
    return await dynamic_check_conditions_for(purpose)


async def placeholder_suggest_missing_sensor(
    sensor_type: str,
    sensor_registry: SensorRegistry = None,
) -> dict[str, Any]:
    """Placeholder handler for sensor hardware recommendations."""
    registry = sensor_registry or get_sensor_registry()

    recommendations = registry.get_hardware_recommendation(sensor_type)
    if not recommendations:
        return {
            "error": f"Unknown sensor type: {sensor_type}",
            "available_types": registry.get_sensor_types(),
        }

    return {
        "sensor_type": sensor_type,
        "timestamp": datetime.now().isoformat(),
        "sensors": recommendations.get("sensors", []),
        "recommendation": recommendations.get("recommendation", ""),
        "notes": [
            "All listed sensors work with 3.3V and 5V Arduino boards",
            "I2C sensors can share the same bus (easier wiring)",
            "Prices are approximate and may vary by vendor",
        ],
        "where_to_buy": ["Amazon", "Adafruit", "SparkFun", "AliExpress"],
        "upgrade_option": "Arduino Nano 33 BLE Sense Rev2 includes temperature, humidity, accelerometer, gyroscope, magnetometer, and microphone built-in!",
    }


def register_placeholder_handlers(registry: ToolRegistry) -> None:
    """
    Register placeholder handlers for all sensor tools.

    Useful for testing without actual hardware.

    Args:
        registry: ToolRegistry to add handlers to.
    """
    sr = registry.sensor_registry

    async def read_sensors_wrapper(sensor_types: list[str] | None = None):
        return await placeholder_read_sensors(sensor_types, sr)

    async def list_sensors_wrapper():
        return await placeholder_list_sensors(sr)

    async def suggest_wrapper(sensor_type: str):
        return await placeholder_suggest_missing_sensor(sensor_type, sr)

    registry.set_handler("read_sensors", read_sensors_wrapper)
    registry.set_handler("get_sensor_history", placeholder_get_sensor_history)
    registry.set_handler("list_sensors", list_sensors_wrapper)
    registry.set_handler("check_conditions_for", placeholder_check_conditions_for)
    registry.set_handler("suggest_missing_sensor", suggest_wrapper)


# =============================================================================
# Introspection Tool for LLM Self-Awareness
# =============================================================================

def create_introspect_tool(manifest: Any = None) -> Tool:
    """Create tool for LLM to introspect its capabilities.

    This tool allows the LLM to query what sensors, tools, and APIs
    are available before attempting a task. Implements the self-awareness
    pattern for capability-aware agents.

    Args:
        manifest: CapabilityManifest instance. If None, creates a minimal manifest.

    Returns:
        Tool instance for introspection.
    """
    async def introspect_capabilities(aspect: str = "all") -> dict:
        """Introspect the agent's current capabilities.

        Args:
            aspect: What to introspect - "sensors", "tools", "apis", "limitations", or "all"

        Returns:
            Information about available and unavailable capabilities.
        """
        # Import here to avoid circular imports
        from iot_agent.capabilities import CapabilityManifest

        # Use provided manifest or get the global one
        m = manifest
        if m is None:
            from iot_agent.capabilities import get_manifest
            m = get_manifest()

        if aspect == "sensors":
            return {
                "available": m.get_available_sensors(),
                "unavailable": m.get_unavailable_sensors()
            }
        elif aspect == "tools":
            return {"available": m.get_available_tools()}
        elif aspect == "apis":
            return {"available": m.get_available_apis()}
        elif aspect == "limitations":
            # Only report what hardware is missing - no artificial limits
            # The LLM understands it can only use available tools
            return {
                "unavailable_sensors": m.get_unavailable_sensors(),
                "note": "You can do anything your available tools allow"
            }
        else:  # "all"
            # Dynamically derive can_do and cannot_do from actual capabilities
            can_do = _derive_can_do_list(m)
            cannot_do = _derive_cannot_do_list(m)

            return {
                "sensors": {
                    "available": m.get_available_sensors(),
                    "unavailable": m.get_unavailable_sensors()
                },
                "tools": m.get_available_tools(),
                "apis": m.get_available_apis(),
                "can_do": can_do,
                "cannot_do": cannot_do
            }

    def _derive_can_do_list(m) -> list[str]:
        """Derive what the agent can do from actual capabilities."""
        can_do = []

        # Based on sensors
        sensors = m.get_available_sensors()
        if sensors:
            sensor_names = ", ".join(sensors[:5])
            if len(sensors) > 5:
                sensor_names += f" (+{len(sensors) - 5} more)"
            can_do.append(f"read sensor values: {sensor_names}")

        # Based on tools
        tools = m.get_available_tools()
        if any(t in tools for t in ["run_code", "run_python", "execute_code"]):
            can_do.append("execute code and create visualizations")
        if any(t in tools for t in ["fetch_url", "fetch_weather", "fetch_api"]):
            can_do.append("fetch data from external APIs")
        if any(t in tools for t in ["schedule_task", "schedule_reading"]):
            can_do.append("schedule tasks and readings")
        if any(t in tools for t in ["arduino_send", "send_command"]):
            can_do.append("send commands to hardware")
        if any(t in tools for t in ["query_sensor_history", "get_sensor_history"]):
            can_do.append("analyze historical sensor data")

        # Based on APIs
        apis = m.get_available_apis()
        if apis:
            can_do.append(f"query external sources: {', '.join(apis[:3])}")

        if not can_do:
            can_do.append("answer general questions (no sensors or tools connected)")

        return can_do

    def _derive_cannot_do_list(m) -> list[str]:
        """Derive what's not available based on missing hardware only."""
        cannot_do = []

        # Only list missing hardware - no artificial limits
        unavailable = m.get_unavailable_sensors()
        if unavailable:
            cannot_do.append(f"read sensors not connected: {', '.join(unavailable[:5])}")

        return cannot_do

    return Tool(
        name="introspect_capabilities",
        description="Check what sensors, tools, and capabilities are currently available. Use this to understand what you can and cannot do before attempting a task.",
        parameters={
            "type": "object",
            "properties": {
                "aspect": {
                    "type": "string",
                    "enum": ["all", "sensors", "tools", "apis", "limitations"],
                    "description": "What aspect of capabilities to check"
                }
            },
            "required": []
        },
        handler=introspect_capabilities
    )


def register_introspect_tool(registry: ToolRegistry, manifest: Any = None) -> None:
    """Register the introspection tool with a ToolRegistry.

    Args:
        registry: ToolRegistry to add the introspection tool to.
        manifest: Optional CapabilityManifest. If None, uses global manifest.
    """
    tool = create_introspect_tool(manifest)
    registry.register_tool(tool)
