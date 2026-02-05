"""Data models for sensor readings."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Union


@dataclass
class SensorReading:
    """Represents a single sensor reading with timestamp and metadata.

    Attributes:
        timestamp: When the reading was taken (UTC)
        sensor_type: Type of sensor (e.g., temperature, humidity, accelerometer)
        value: The sensor value - float for single-axis, dict for multi-axis
        unit: Unit of measurement (e.g., celsius, %, m/s^2)
        metadata: Optional additional metadata (e.g., sensor_id, location)
    """

    sensor_type: str  # temperature, humidity, accelerometer, etc.
    value: Any  # float or dict for multi-axis sensors
    unit: str
    # Default to naive local time for backward compatibility with older
    # code/tests that expect ISO strings without timezone offsets.
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Optional[Dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self):
        """Validate and normalize the reading."""
        # Ensure metadata is a dict (not None)
        if self.metadata is None:
            self.metadata = {}

    def to_dict(self) -> Dict[str, Any]:
        """Convert the reading to a JSON-serializable dictionary.

        Returns:
            Dictionary representation of the reading with ISO format timestamp.
        """
        return {
            "timestamp": self.timestamp.isoformat(),
            "sensor_type": self.sensor_type,
            "value": self.value,
            "unit": self.unit,
            "metadata": self.metadata if self.metadata else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SensorReading":
        """Create a SensorReading from a dictionary.

        Args:
            data: Dictionary with reading data (e.g., from JSON)

        Returns:
            SensorReading instance
        """
        timestamp = data["timestamp"]
        if isinstance(timestamp, str):
            # Parse ISO format timestamp
            timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))

        return cls(
            timestamp=timestamp,
            sensor_type=data["sensor_type"],
            value=data["value"],
            unit=data["unit"],
            metadata=data.get("metadata"),
        )

    def get_numeric_value(self) -> Optional[float]:
        """Get the numeric value for single-axis sensors.

        Returns:
            Float value if single-axis, None if multi-axis
        """
        if isinstance(self.value, (int, float)):
            return float(self.value)
        return None

    def get_axis_values(self) -> Optional[Dict[str, float]]:
        """Get axis values for multi-axis sensors.

        Returns:
            Dict with axis values if multi-axis, None if single-axis
        """
        if isinstance(self.value, dict):
            return {k: float(v) for k, v in self.value.items() if isinstance(v, (int, float))}
        return None

    def age_seconds(self) -> float:
        """Get the age of this reading in seconds.

        Returns:
            Seconds since the reading was taken
        """
        now = datetime.now(timezone.utc)
        return (now - self.timestamp).total_seconds()

    def age_hours(self) -> float:
        """Get the age of this reading in hours.

        Returns:
            Hours since the reading was taken
        """
        return self.age_seconds() / 3600.0

    def __repr__(self) -> str:
        """Return a readable string representation."""
        return (
            f"SensorReading("
            f"timestamp={self.timestamp.isoformat()}, "
            f"sensor_type='{self.sensor_type}', "
            f"value={self.value}, "
            f"unit='{self.unit}')"
        )


@dataclass
class SensorStats:
    """Statistics for a collection of sensor readings.

    Attributes:
        sensor_type: Type of sensor these stats are for
        count: Number of readings
        min_value: Minimum value (or dict for multi-axis)
        max_value: Maximum value (or dict for multi-axis)
        avg_value: Average value (or dict for multi-axis)
        first_timestamp: Timestamp of oldest reading
        last_timestamp: Timestamp of newest reading
    """

    sensor_type: str
    count: int
    min_value: Union[float, Dict[str, float], None]
    max_value: Union[float, Dict[str, float], None]
    avg_value: Union[float, Dict[str, float], None]
    first_timestamp: Optional[datetime] = None
    last_timestamp: Optional[datetime] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert stats to a JSON-serializable dictionary."""
        return {
            "sensor_type": self.sensor_type,
            "count": self.count,
            "min": self.min_value,
            "max": self.max_value,
            "avg": self.avg_value,
            "first_timestamp": self.first_timestamp.isoformat() if self.first_timestamp else None,
            "last_timestamp": self.last_timestamp.isoformat() if self.last_timestamp else None,
        }


@dataclass
class SensorTrend:
    """Trend analysis for sensor readings over time.

    Attributes:
        sensor_type: Type of sensor
        direction: 'rising', 'falling', 'stable', or 'unknown'
        rate_of_change: Change per hour (float for single-axis, dict for multi-axis)
        confidence: Confidence score 0-1 based on data consistency
        period_hours: Time period analyzed
        first_value: First value in period
        last_value: Last value in period
    """
    sensor_type: str
    direction: str
    rate_of_change: Union[float, Dict[str, float], None]
    confidence: float
    period_hours: float
    first_value: Union[float, Dict[str, float], None] = None
    last_value: Union[float, Dict[str, float], None] = None

    @property
    def change_percent(self) -> Optional[float]:
        """Calculate percentage change from first_value to last_value."""
        if self.first_value is None or self.last_value is None:
            return None
        # Handle dict values (multi-axis sensors) - use average change
        if isinstance(self.first_value, dict) and isinstance(self.last_value, dict):
            changes = []
            for key in self.first_value:
                if key in self.last_value and self.first_value[key] != 0:
                    change = ((self.last_value[key] - self.first_value[key]) / abs(self.first_value[key])) * 100
                    changes.append(change)
            return sum(changes) / len(changes) if changes else None
        # Handle scalar values
        if isinstance(self.first_value, (int, float)) and isinstance(self.last_value, (int, float)):
            if self.first_value == 0:
                return None
            return ((self.last_value - self.first_value) / abs(self.first_value)) * 100
        return None

    @property
    def stability(self) -> str:
        """Derive stability from confidence score."""
        if self.confidence >= 0.8:
            return "stable"
        elif self.confidence >= 0.5:
            return "moderate"
        else:
            return "unstable"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sensor_type": self.sensor_type,
            "direction": self.direction,
            "rate_of_change": self.rate_of_change,
            "rate_of_change_unit": "per hour",
            "confidence": round(self.confidence, 2),
            "period_hours": self.period_hours,
            "first_value": self.first_value,
            "last_value": self.last_value,
            "change_percent": round(self.change_percent, 2) if self.change_percent is not None else None,
            "stability": self.stability,
        }
