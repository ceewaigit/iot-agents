"""Capability models for IoT Agent.

This module defines the data models for various capability types:
- SensorCapability: Describes available/unavailable sensors
- ToolCapability: Describes available tools and their dependencies
- APICapability: Describes external API availability and health
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SensorCapability:
    """Describes the capability of a sensor type.

    Attributes:
        sensor_type: Identifier for the sensor (e.g., "temperature", "humidity").
        available: Whether this sensor is currently available.
        description: Human-readable description of what the sensor measures.
        unit: Unit of measurement (e.g., "C", "%", "Pa").
        hardware_advice: Recommendation for hardware to purchase if missing.
    """
    sensor_type: str
    available: bool
    description: str
    unit: str
    hardware_advice: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary format for serialization."""
        result = {
            "sensor_type": self.sensor_type,
            "available": self.available,
            "description": self.description,
            "unit": self.unit,
        }
        if self.hardware_advice:
            result["hardware_advice"] = self.hardware_advice
        return result


@dataclass
class ToolCapability:
    """Describes the capability of a tool.

    Attributes:
        name: Unique identifier for the tool.
        description: Human-readable description of what the tool does.
        requires: List of dependencies (sensors, APIs, etc.) required for this tool.
    """
    name: str
    description: str
    requires: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary format for serialization."""
        return {
            "name": self.name,
            "description": self.description,
            "requires": self.requires,
        }


@dataclass
class APICapability:
    """Describes the capability of an external API.

    Attributes:
        name: Unique identifier for the API.
        description: Human-readable description of the API.
        available: Whether the API is currently accessible.
        health_status: Current health status ("healthy", "degraded", "unavailable").
    """
    name: str
    description: str
    available: bool
    health_status: str = "healthy"  # "healthy", "degraded", "unavailable"

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary format for serialization."""
        return {
            "name": self.name,
            "description": self.description,
            "available": self.available,
            "health_status": self.health_status,
        }

    @property
    def is_healthy(self) -> bool:
        """Check if the API is healthy."""
        return self.available and self.health_status == "healthy"

    @property
    def is_usable(self) -> bool:
        """Check if the API is usable (healthy or degraded)."""
        return self.available and self.health_status in ("healthy", "degraded")
