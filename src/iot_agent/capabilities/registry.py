"""Capability Registry for IoT Agent.

This module provides the CapabilityManifest class which aggregates all
runtime-discovered capabilities from sensors, tools, and external APIs.

The manifest supports:
- Dynamic capability discovery from existing registries
- Requirement checking (can_do)
- System prompt generation for LLM context
- A2A Agent Card export format
"""

import asyncio
import logging
from datetime import datetime
from typing import Any, Optional, TYPE_CHECKING

from .models import SensorCapability, ToolCapability, APICapability

if TYPE_CHECKING:
    from iot_agent.hardware.sensor_registry import SensorRegistry
    from iot_agent.llm.tools import ToolRegistry

logger = logging.getLogger(__name__)


class CapabilityManifest:
    """Aggregates all runtime-discovered capabilities.

    The CapabilityManifest serves as a central registry that combines
    capabilities from multiple sources (sensors, tools, APIs) into a
    unified view of what the agent can and cannot do.

    Example:
        manifest = CapabilityManifest()

        # Build from existing registries
        manifest = CapabilityManifest.from_registries(sensor_registry, tool_registry)

        # Check capabilities
        can_do, reason = manifest.can_do("temperature")
        available_tools = manifest.get_available_tools()

        # Generate context for LLM
        context = manifest.get_system_prompt_context()
    """

    # Hardware recommendations for common sensor types
    HARDWARE_ADVICE: dict[str, str] = {
        "temperature": "Add a DHT22 or DS18B20 sensor (~$5-10). Arduino Nano 33 BLE Sense Rev2 includes HS3003.",
        "humidity": "Add a DHT22 or SHT31 sensor (~$5-15). Arduino Nano 33 BLE Sense Rev2 includes HS3003.",
        "pressure": "Add a BMP280 or BME280 sensor (~$5-12). Arduino Nano 33 BLE Sense Rev2 includes LPS22HB.",
        "light": "Add a BH1750 or TSL2561 light sensor (~$3-8). Arduino Nano 33 BLE Sense Rev2 includes APDS9960.",
        "proximity": "Add a proximity sensor module (~$3-8). Arduino Nano 33 BLE Sense Rev2 includes APDS9960.",
        "accelerometer": "Add an MPU6050 or LSM6DS3 IMU module (~$3-12). Arduino Nano 33 BLE Sense Rev2 includes BMI270.",
        "gyroscope": "Add an MPU6050 IMU module which includes gyroscope (~$3-8). Arduino Nano 33 BLE Sense Rev2 includes BMI270.",
        "magnetometer": "Add an HMC5883L magnetometer or LSM303 combo module (~$3-15). Arduino Nano 33 BLE Sense Rev2 includes BMM150.",
        "audio": "Add an electret microphone module (~$2-5). Arduino Nano 33 BLE Sense Rev2 includes MP34DT05.",
        "audio_level": "Add an electret microphone module (~$2-5). Arduino Nano 33 BLE Sense Rev2 includes MP34DT05.",
    }

    UPGRADE_ADVICE = "Consider Arduino Nano 33 BLE Sense Rev2 which includes temperature, humidity, accelerometer, gyroscope, and magnetometer built-in!"

    def __init__(self):
        """Initialize an empty capability manifest."""
        self.sensors: dict[str, SensorCapability] = {}
        self.tools: dict[str, ToolCapability] = {}
        self.apis: dict[str, APICapability] = {}
        self._last_discovery: datetime | None = None
        self._lock = asyncio.Lock()

    @classmethod
    def from_registries(
        cls,
        sensor_registry: Optional["SensorRegistry"] = None,
        tool_registry: Optional["ToolRegistry"] = None,
    ) -> "CapabilityManifest":
        """Build manifest from existing registries.

        Args:
            sensor_registry: SensorRegistry instance to extract sensor capabilities from.
            tool_registry: ToolRegistry instance to extract tool capabilities from.

        Returns:
            A new CapabilityManifest populated with capabilities from the registries.
        """
        manifest = cls()

        # Extract sensor capabilities
        if sensor_registry is not None:
            manifest._extract_sensor_capabilities(sensor_registry)

        # Extract tool capabilities
        if tool_registry is not None:
            manifest._extract_tool_capabilities(tool_registry)

        manifest._last_discovery = datetime.now()
        return manifest

    def _extract_sensor_capabilities(self, sensor_registry: "SensorRegistry") -> None:
        """Extract sensor capabilities from a SensorRegistry.

        Args:
            sensor_registry: The sensor registry to extract from.
        """
        # Get all sensor info from the registry
        all_info = sensor_registry.get_all_sensor_info()

        for sensor_data in all_info.get("sensors", []):
            sensor_type = sensor_data.get("type", "")
            capabilities = sensor_data.get("capabilities", {})

            self.sensors[sensor_type] = SensorCapability(
                sensor_type=sensor_type,
                available=sensor_data.get("available", False),
                description=capabilities.get("description", f"Sensor: {sensor_type}"),
                unit=capabilities.get("unit", ""),
                hardware_advice=self.HARDWARE_ADVICE.get(sensor_type, ""),
            )

    def _extract_tool_capabilities(self, tool_registry: "ToolRegistry") -> None:
        """Extract tool capabilities from a ToolRegistry.

        Args:
            tool_registry: The tool registry to extract from.
        """
        # Get all tool schemas
        for schema in tool_registry.get_schemas():
            function_def = schema.get("function", {})
            name = function_def.get("name", "")
            description = function_def.get("description", "")

            # Determine requirements based on tool name patterns
            requires = self._infer_tool_requirements(name)

            self.tools[name] = ToolCapability(
                name=name,
                description=description,
                requires=requires,
            )

    def _infer_tool_requirements(self, tool_name: str) -> list[str]:
        """Infer requirements for a tool based on its name.

        Args:
            tool_name: Name of the tool.

        Returns:
            List of requirement strings.
        """
        requirements: list[str] = []

        # Sensor-related tools
        sensor_keywords = ["sensor", "read", "temperature", "humidity", "pressure", "light"]
        if any(kw in tool_name.lower() for kw in sensor_keywords):
            requirements.append("sensor:hardware")

        # API-related tools
        api_keywords = ["fetch", "api", "weather", "aqi", "http"]
        if any(kw in tool_name.lower() for kw in api_keywords):
            requirements.append("api:internet")

        # Storage-related tools
        storage_keywords = ["history", "store", "save", "query"]
        if any(kw in tool_name.lower() for kw in storage_keywords):
            requirements.append("storage:timeseries")

        return requirements

    def register_api(
        self,
        name: str,
        description: str,
        available: bool = True,
        health_status: str = "healthy",
    ) -> None:
        """Register an API capability.

        Args:
            name: Unique identifier for the API.
            description: Human-readable description.
            available: Whether the API is available.
            health_status: Health status of the API.
        """
        self.apis[name] = APICapability(
            name=name,
            description=description,
            available=available,
            health_status=health_status,
        )

    def update_api_health(self, name: str, health_status: str) -> None:
        """Update the health status of an API.

        Args:
            name: API identifier.
            health_status: New health status ("healthy", "degraded", "unavailable").
        """
        if name in self.apis:
            self.apis[name].health_status = health_status
            self.apis[name].available = health_status != "unavailable"

    def can_do(self, requirement: str) -> tuple[bool, str]:
        """Check if a requirement can be satisfied.

        Args:
            requirement: A requirement string (sensor type, tool name, or API name).

        Returns:
            Tuple of (can_do, reason_or_alternative).
            - If can_do is True, reason_or_alternative explains how.
            - If can_do is False, reason_or_alternative suggests alternatives.
        """
        # Check sensors
        if requirement in self.sensors:
            sensor = self.sensors[requirement]
            if sensor.available:
                return (True, f"Sensor '{requirement}' is available")
            else:
                advice = sensor.hardware_advice or self.UPGRADE_ADVICE
                return (False, f"Sensor '{requirement}' is not available. {advice}")

        # Check tools
        if requirement in self.tools:
            tool = self.tools[requirement]
            # Check tool dependencies
            missing_deps = []
            for dep in tool.requires:
                dep_type, dep_name = dep.split(":", 1) if ":" in dep else ("", dep)
                if dep_type == "sensor" and not self._has_any_sensor():
                    missing_deps.append(dep)
                elif dep_type == "api" and not self._has_any_api():
                    missing_deps.append(dep)

            if missing_deps:
                return (False, f"Tool '{requirement}' requires: {', '.join(missing_deps)}")
            return (True, f"Tool '{requirement}' is available")

        # Check APIs
        if requirement in self.apis:
            api = self.apis[requirement]
            if api.is_usable:
                status = "healthy" if api.is_healthy else "degraded"
                return (True, f"API '{requirement}' is {status}")
            else:
                return (False, f"API '{requirement}' is unavailable")

        # Check for sensor type prefix
        if requirement.startswith("sensor:"):
            sensor_type = requirement[7:]
            return self.can_do(sensor_type)

        # Unknown requirement
        return (False, f"Unknown requirement: {requirement}")

    def _has_any_sensor(self) -> bool:
        """Check if any sensor is available."""
        return any(s.available for s in self.sensors.values())

    def _has_any_api(self) -> bool:
        """Check if any API is available."""
        return any(a.is_usable for a in self.apis.values())

    def get_available_sensors(self) -> list[str]:
        """Get list of available sensor types.

        Returns:
            List of sensor type names that are currently available.
        """
        return [
            sensor_type
            for sensor_type, capability in self.sensors.items()
            if capability.available
        ]

    def get_unavailable_sensors(self) -> list[str]:
        """Get list of unavailable sensor types.

        Returns:
            List of sensor type names that are not available.
        """
        return [
            sensor_type
            for sensor_type, capability in self.sensors.items()
            if not capability.available
        ]

    def get_available_tools(self) -> list[str]:
        """Get list of available tool names.

        Returns:
            List of tool names.
        """
        return list(self.tools.keys())

    def get_available_apis(self) -> list[str]:
        """Get list of available (usable) API names.

        Returns:
            List of API names that are healthy or degraded.
        """
        return [
            name for name, api in self.apis.items()
            if api.is_usable
        ]

    def get_missing_for_task(self, requirements: list[str]) -> list[str]:
        """Determine what capabilities are missing to accomplish a task.

        Args:
            requirements: List of requirement strings needed for the task.

        Returns:
            List of requirement strings that cannot be satisfied.
        """
        missing = []
        for req in requirements:
            can_do, _ = self.can_do(req)
            if not can_do:
                missing.append(req)
        return missing

    def get_system_prompt_context(self) -> str:
        """Generate dynamic system prompt section describing capabilities.

        Returns:
            A string suitable for inclusion in an LLM system prompt.
        """
        lines = ["## Available Capabilities\n"]

        # Sensors section
        available_sensors = self.get_available_sensors()
        unavailable_sensors = self.get_unavailable_sensors()

        if available_sensors:
            lines.append("### Sensors (Available)")
            for sensor_type in available_sensors:
                sensor = self.sensors[sensor_type]
                lines.append(f"- {sensor_type}: {sensor.description} (unit: {sensor.unit})")
            lines.append("")

        if unavailable_sensors:
            lines.append("### Sensors (Not Available)")
            for sensor_type in unavailable_sensors:
                sensor = self.sensors[sensor_type]
                advice = sensor.hardware_advice or "Hardware upgrade required"
                lines.append(f"- {sensor_type}: {advice}")
            lines.append("")

        # Tools section
        if self.tools:
            lines.append("### Tools")
            for name, tool in self.tools.items():
                req_str = f" [requires: {', '.join(tool.requires)}]" if tool.requires else ""
                lines.append(f"- {name}: {tool.description[:80]}...{req_str}")
            lines.append("")

        # APIs section
        available_apis = self.get_available_apis()
        if available_apis:
            lines.append("### External APIs")
            for name in available_apis:
                api = self.apis[name]
                status = f"[{api.health_status}]"
                lines.append(f"- {name}: {api.description} {status}")
            lines.append("")

        # Summary
        lines.append("### Summary")
        lines.append(f"- Sensors: {len(available_sensors)} available, {len(unavailable_sensors)} unavailable")
        lines.append(f"- Tools: {len(self.tools)} registered")
        lines.append(f"- APIs: {len(available_apis)} available")

        if self._last_discovery:
            lines.append(f"- Last discovery: {self._last_discovery.isoformat()}")

        return "\n".join(lines)

    def to_agent_card(self) -> dict[str, Any]:
        """Export as A2A-compatible Agent Card format.

        Returns:
            Dictionary in A2A Agent Card format describing the agent's capabilities.
        """
        # Build skills list from tools
        skills = []
        for name, tool in self.tools.items():
            skills.append({
                "id": name,
                "name": name,
                "description": tool.description,
                "inputModes": ["text"],
                "outputModes": ["text"],
            })

        # Build capabilities based on what's available
        capabilities = {
            "streaming": False,
            "pushNotifications": False,
            "stateTransitionHistory": False,
        }

        # Build provider info
        provider = {
            "organization": "IoT Agent",
            "url": "",
        }

        # Construct the Agent Card
        agent_card = {
            "name": "IoT Sensor Agent",
            "description": "An AI agent that can read sensors, access external APIs, and help with environmental monitoring",
            "url": "",
            "provider": provider,
            "version": "1.0.0",
            "capabilities": capabilities,
            "skills": skills,
            "defaultInputModes": ["text"],
            "defaultOutputModes": ["text"],
            "authentication": {
                "schemes": [],
            },
            "metadata": {
                "sensors": {
                    "available": self.get_available_sensors(),
                    "unavailable": self.get_unavailable_sensors(),
                },
                "apis": {
                    "available": self.get_available_apis(),
                    "health": {
                        name: api.health_status
                        for name, api in self.apis.items()
                    },
                },
                "lastDiscovery": self._last_discovery.isoformat() if self._last_discovery else None,
            },
        }

        return agent_card

    async def refresh(
        self,
        sensor_registry: Optional["SensorRegistry"] = None,
        tool_registry: Optional["ToolRegistry"] = None,
    ) -> None:
        """Refresh capabilities from registries.

        Args:
            sensor_registry: SensorRegistry to refresh sensor capabilities from.
            tool_registry: ToolRegistry to refresh tool capabilities from.
        """
        async with self._lock:
            if sensor_registry is not None:
                self.sensors.clear()
                self._extract_sensor_capabilities(sensor_registry)

            if tool_registry is not None:
                self.tools.clear()
                self._extract_tool_capabilities(tool_registry)

            self._last_discovery = datetime.now()
            logger.info("Capability manifest refreshed")

    def to_dict(self) -> dict[str, Any]:
        """Convert the entire manifest to a dictionary.

        Returns:
            Dictionary representation of the manifest.
        """
        return {
            "sensors": {k: v.to_dict() for k, v in self.sensors.items()},
            "tools": {k: v.to_dict() for k, v in self.tools.items()},
            "apis": {k: v.to_dict() for k, v in self.apis.items()},
            "last_discovery": self._last_discovery.isoformat() if self._last_discovery else None,
            "summary": {
                "available_sensors": len(self.get_available_sensors()),
                "unavailable_sensors": len(self.get_unavailable_sensors()),
                "total_tools": len(self.tools),
                "available_apis": len(self.get_available_apis()),
            },
        }


# Global manifest instance
_global_manifest: Optional[CapabilityManifest] = None


def get_manifest() -> CapabilityManifest:
    """Get the global capability manifest instance.

    Creates a new manifest if one doesn't exist.

    Returns:
        The global CapabilityManifest instance.
    """
    global _global_manifest
    if _global_manifest is None:
        _global_manifest = CapabilityManifest()
    return _global_manifest


def set_manifest(manifest: CapabilityManifest) -> None:
    """Set the global capability manifest instance.

    Args:
        manifest: The manifest to use as the global instance.
    """
    global _global_manifest
    _global_manifest = manifest


def reset_manifest() -> None:
    """Reset the global manifest to a fresh instance.

    Useful for testing.
    """
    global _global_manifest
    _global_manifest = None
