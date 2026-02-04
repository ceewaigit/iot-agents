"""Feasibility Assessor for IoT Agent.

This module provides pre-execution feasibility checking to determine
if a task can be accomplished before attempting to execute it.

The assessor:
- Checks for out-of-scope requests (medical, legal, etc.)
- Extracts required capabilities from task descriptions
- Matches requirements against available capabilities
- Integrates with reflection memory for historical context
- Builds helpful decline messages when tasks aren't feasible
"""

import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .registry import CapabilityManifest
    from .memory import ReflectionMemory

logger = logging.getLogger(__name__)


@dataclass
class FeasibilityResult:
    """Result of feasibility assessment.

    Attributes:
        feasible: Whether the task can be accomplished.
        confidence: Confidence score from 0.0 to 1.0.
        available: List of capabilities we have for this task.
        missing: List of capabilities we need but don't have.
        partial_capability: Whether we can do part of the task.
        suggestions: Hardware/setup suggestions for missing capabilities.
        decline_message: Pre-built graceful response if not feasible.
    """

    feasible: bool
    confidence: float  # 0.0 to 1.0
    available: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    partial_capability: bool = False
    suggestions: list[str] = field(default_factory=list)
    decline_message: Optional[str] = None

    def __post_init__(self):
        """Validate confidence is in range."""
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be between 0.0 and 1.0, got {self.confidence}")


class FeasibilityAssessor:
    """Assess if a task can be accomplished before execution.

    This assessor uses fast keyword-based extraction to determine
    required capabilities without making LLM calls for simple cases.
    It integrates with the capability manifest to check hardware
    availability and with reflection memory to learn from past failures.

    Example:
        assessor = FeasibilityAssessor(manifest)
        result = await assessor.assess("what's the temperature?")
        if result.feasible:
            # proceed with task
        else:
            print(result.decline_message)
    """

    # Keywords that indicate out-of-scope requests
    OUT_OF_SCOPE_INDICATORS = [
        "medical",
        "diagnose",
        "cure",
        "treatment",
        "prescription",
        "legal",
        "lawsuit",
        "attorney",
        "financial advice",
        "invest",
        "stock tips",
        "hack",
        "exploit",
        "vulnerability",
        "password",
        "credential",
        "personal data",
        "social security",
        "credit card",
        "bank account",
        "illegal",
        "weapon",
        "drug",
    ]

    # Task requirements mapping (extensible)
    # Maps capability names to keywords that indicate need for that capability
    REQUIREMENT_PATTERNS: dict[str, list[str]] = {
        "temperature": ["temp", "hot", "cold", "warm", "heat", "cool", "celsius", "fahrenheit", "degrees"],
        "humidity": ["humid", "moisture", "dry", "wet", "damp", "muggy"],
        "pressure": ["pressure", "barometric", "altitude", "elevation", "pascal", "hpa"],
        "light": ["light", "bright", "dark", "lux", "lumens", "illumination", "dim"],
        "motion": ["motion", "movement", "accelero", "gyro", "shake", "tilt", "orientation"],
        "weather": ["weather", "forecast", "rain", "sunny", "cloudy", "storm", "snow"],
        "air_quality": ["air quality", "aqi", "pollution", "pm2.5", "pm10", "smog", "particulate"],
        "proximity": ["proximity", "distance", "near", "close", "object detection"],
        "audio": ["sound", "noise", "audio", "loud", "quiet", "volume", "decibel"],
        "magnetometer": ["magnetic", "compass", "north", "heading", "magnetometer"],
    }

    # Hardware suggestions for missing capabilities
    HARDWARE_SUGGESTIONS: dict[str, str] = {
        "temperature": "Add a DHT22 or DS18B20 sensor (~$5-10), or upgrade to Arduino Nano 33 BLE Sense Rev2",
        "humidity": "Add a DHT22 or SHT31 sensor (~$5-15), or upgrade to Arduino Nano 33 BLE Sense Rev2",
        "pressure": "Add a BMP280 or BME280 sensor (~$5-12), or upgrade to Arduino Nano 33 BLE Sense Rev2",
        "light": "Add a BH1750 or TSL2561 light sensor (~$3-8), or upgrade to Arduino Nano 33 BLE Sense Rev2",
        "motion": "Add an MPU6050 IMU module (~$3-8), or upgrade to Arduino Nano 33 BLE Sense Rev2",
        "weather": "Weather data requires internet access - check your connection",
        "air_quality": "Air quality data requires internet access or a PMS5003 sensor (~$15-25)",
        "proximity": "Add a proximity sensor module (~$3-8), or upgrade to Arduino Nano 33 BLE Sense Rev2",
        "audio": "Add a microphone module (~$2-5), or upgrade to Arduino Nano 33 BLE Sense Rev2",
        "magnetometer": "Add an HMC5883L magnetometer (~$3-10), or upgrade to Arduino Nano 33 BLE Sense Rev2",
    }

    # Out-of-scope decline message templates (use {capabilities} placeholder)
    OUT_OF_SCOPE_TEMPLATES: dict[str, str] = {
        "medical": "I'm not able to provide medical advice - please consult a healthcare professional. {capabilities}",
        "legal": "I'm not able to provide legal advice - please consult an attorney. {capabilities}",
        "financial": "I'm not able to provide financial advice - please consult a financial advisor. {capabilities}",
        "security": "I'm not able to help with security exploits or unauthorized access. {capabilities}",
        "personal": "I'm not able to access or handle sensitive personal data. {capabilities}",
    }

    def __init__(
        self,
        manifest: Optional["CapabilityManifest"] = None,
        memory: Optional["ReflectionMemory"] = None,
    ):
        """Initialize the feasibility assessor.

        Args:
            manifest: Capability manifest describing available capabilities.
                     If None, all capabilities are assumed available.
            memory: Reflection memory for checking historical failures.
                   Optional - assessor works without it.
        """
        self.manifest = manifest
        self.memory = memory

    async def assess(self, task: str) -> FeasibilityResult:
        """Assess if a task can be accomplished.

        Steps:
        1. Check for out-of-scope indicators (instant reject)
        2. Extract required capabilities from task
        3. Match against available capabilities
        4. Check memory for similar failed tasks
        5. Build result with graceful decline if needed

        Args:
            task: The task description to assess.

        Returns:
            FeasibilityResult with assessment details.
        """
        task_lower = task.lower()

        # Step 1: Check for out-of-scope indicators
        is_out_of_scope, decline_msg = self._check_out_of_scope(task_lower)
        if is_out_of_scope:
            logger.info(f"Task rejected as out-of-scope: {task[:50]}...")
            return FeasibilityResult(
                feasible=False,
                confidence=1.0,
                available=[],
                missing=[],
                partial_capability=False,
                suggestions=[],
                decline_message=decline_msg,
            )

        # Step 2: Extract required capabilities
        requirements = self._extract_requirements(task_lower)
        logger.debug(f"Extracted requirements: {requirements}")

        # Step 3: Match against available capabilities
        available, missing = self._match_capabilities(requirements)
        logger.debug(f"Available: {available}, Missing: {missing}")

        # Step 4: Check memory for similar failed tasks
        memory_warnings = await self._check_memory(task_lower)

        # Step 5: Calculate confidence and build result
        confidence = self._calculate_confidence(available, missing, memory_warnings)
        partial = len(available) > 0 and len(missing) > 0

        # Determine feasibility
        # Task is feasible if we have all requirements OR no specific requirements detected
        feasible = len(missing) == 0

        # Get suggestions for missing capabilities
        suggestions = self._get_suggestions(missing)

        # Build decline message if not feasible
        decline_message = None
        if not feasible:
            decline_message = self._build_decline_message(task, missing, suggestions)

        return FeasibilityResult(
            feasible=feasible,
            confidence=confidence,
            available=available,
            missing=missing,
            partial_capability=partial,
            suggestions=suggestions,
            decline_message=decline_message,
        )

    def _check_out_of_scope(self, task: str) -> tuple[bool, Optional[str]]:
        """Check if task is fundamentally out of scope.

        Args:
            task: Lowercase task description.

        Returns:
            Tuple of (is_out_of_scope, decline_message).
        """
        # Get capability description to include in decline messages
        capability_hint = self._get_capability_hint()

        def _indicator_matches(text: str, indicator: str) -> bool:
            indicator = indicator.strip().lower()
            if not indicator:
                return False

            # Prefer whole-word-ish matching to avoid false positives like:
            # "secure" matching "cure"
            words = indicator.split()
            if len(words) == 1:
                pattern = r"\b" + re.escape(words[0]) + r"\b"
            else:
                pattern = r"\b" + r"\s+".join(re.escape(w) for w in words) + r"\b"

            return re.search(pattern, text) is not None

        # Check each indicator
        for indicator in self.OUT_OF_SCOPE_INDICATORS:
            if _indicator_matches(task, indicator):
                # Determine the category for a specific decline message
                if indicator in ["medical", "diagnose", "cure", "treatment", "prescription"]:
                    template = self.OUT_OF_SCOPE_TEMPLATES["medical"]
                elif indicator in ["legal", "lawsuit", "attorney"]:
                    template = self.OUT_OF_SCOPE_TEMPLATES["legal"]
                elif indicator in ["financial advice", "invest", "stock tips"]:
                    template = self.OUT_OF_SCOPE_TEMPLATES["financial"]
                elif indicator in ["hack", "exploit", "vulnerability", "password", "credential"]:
                    template = self.OUT_OF_SCOPE_TEMPLATES["security"]
                elif indicator in ["personal data", "social security", "credit card", "bank account"]:
                    template = self.OUT_OF_SCOPE_TEMPLATES["personal"]
                else:
                    return True, f"I'm not able to help with that kind of request. {capability_hint}"

                return True, template.format(capabilities=capability_hint)

        return False, None

    def _get_capability_hint(self) -> str:
        """Generate a hint about what the agent CAN do based on actual capabilities.

        Returns:
            String describing available capabilities, or empty string if no manifest.
        """
        if not self.manifest:
            return ""

        capabilities = []

        # Get available sensors
        sensors = self.manifest.get_available_sensors()
        if sensors:
            if len(sensors) <= 3:
                sensor_text = ", ".join(sensors)
            else:
                sensor_text = f"{sensors[0]}, {sensors[1]}, and {len(sensors) - 2} more sensors"
            capabilities.append(f"read {sensor_text}")

        # Get available tools (summarized)
        tools = self.manifest.get_available_tools()
        if tools:
            tool_capabilities = []
            if any(t in tools for t in ["fetch_url", "fetch_weather"]):
                tool_capabilities.append("fetch online data")
            if any(t in tools for t in ["run_code", "run_python"]):
                tool_capabilities.append("create visualizations")
            if any(t in tools for t in ["schedule_task", "schedule_reading"]):
                tool_capabilities.append("schedule tasks")
            if tool_capabilities:
                capabilities.extend(tool_capabilities)

        if not capabilities:
            return "I currently have no sensors or tools connected."

        return f"However, I can help you {', '.join(capabilities)}."

    def _extract_requirements(self, task: str) -> list[str]:
        """Extract required capabilities from task description.

        Uses keyword matching (fast) - can be enhanced with LLM later.

        Args:
            task: Lowercase task description.

        Returns:
            List of required capability names.
        """
        requirements = []

        for capability, keywords in self.REQUIREMENT_PATTERNS.items():
            for keyword in keywords:
                # Use word boundary matching to avoid partial matches
                # e.g., "temperature" should not match in "temperamental"
                pattern = rf"\b{re.escape(keyword)}\b"
                if re.search(pattern, task):
                    if capability not in requirements:
                        requirements.append(capability)
                    break  # Found this capability, move to next

        return requirements

    def _match_capabilities(self, requirements: list[str]) -> tuple[list[str], list[str]]:
        """Match requirements against available capabilities.

        Args:
            requirements: List of required capability names.

        Returns:
            Tuple of (available, missing) capability lists.
        """
        if not self.manifest:
            # Without a manifest, assume all capabilities are available
            return requirements, []

        available = []
        missing = []

        for req in requirements:
            # Use the manifest's can_do method to check capability
            can_do, _ = self.manifest.can_do(req)
            if can_do:
                available.append(req)
            else:
                missing.append(req)

        return available, missing

    async def _check_memory(self, task: str) -> list[str]:
        """Check if similar tasks have failed before.

        Args:
            task: Lowercase task description.

        Returns:
            List of warning messages from memory.
        """
        if not self.memory:
            return []

        warnings = []

        try:
            # Check for similar failed tasks in memory
            similar_failures = await self.memory.find_similar_failures(task)
            for failure in similar_failures:
                reason = failure.get("reason", "unknown reason")
                warnings.append(f"Similar task failed before: {reason}")
        except Exception as e:
            logger.warning(f"Memory check failed: {e}")

        return warnings

    def _calculate_confidence(
        self,
        available: list[str],
        missing: list[str],
        memory_warnings: list[str],
    ) -> float:
        """Calculate confidence score.

        Args:
            available: List of available capabilities.
            missing: List of missing capabilities.
            memory_warnings: List of warnings from memory.

        Returns:
            Confidence score from 0.0 to 1.0.
        """
        # Base confidence
        if not available and not missing:
            # No specific requirements detected - moderate confidence
            confidence = 0.7
        elif not missing:
            # All requirements available - high confidence
            confidence = 0.95
        elif not available:
            # No requirements available - low confidence
            confidence = 0.1
        else:
            # Partial capability
            total = len(available) + len(missing)
            confidence = len(available) / total * 0.8  # Max 0.8 for partial

        # Reduce confidence based on memory warnings
        confidence -= len(memory_warnings) * 0.1

        # Clamp to valid range
        return max(0.0, min(1.0, confidence))

    def _build_decline_message(
        self,
        task: str,
        missing: list[str],
        suggestions: list[str],
    ) -> str:
        """Build helpful 'I can't X but I can Y' message.

        Pattern: Acknowledge -> Explain missing -> Offer alternatives
        The alternatives are derived dynamically from actual capabilities.

        Args:
            task: Original task description.
            missing: List of missing capabilities.
            suggestions: List of hardware/setup suggestions.

        Returns:
            Friendly decline message with alternatives.
        """
        # Format missing capabilities nicely
        if len(missing) == 1:
            missing_text = missing[0]
        elif len(missing) == 2:
            missing_text = f"{missing[0]} and {missing[1]}"
        else:
            missing_text = ", ".join(missing[:-1]) + f", and {missing[-1]}"

        # Build the message
        parts = [f"I don't have {missing_text} capability right now"]

        # Add suggestions if available
        if suggestions:
            parts.append("here's how to add it:")
            for suggestion in suggestions[:3]:  # Limit to 3 suggestions
                parts.append(f"  - {suggestion}")

        # Offer what we CAN do - dynamically from actual capabilities
        if self.manifest:
            alternatives = self._get_available_alternatives()
            if alternatives:
                parts.append(f"\nbut i can help with: {alternatives}")

        return "\n".join(parts)

    def _get_available_alternatives(self) -> str:
        """Get a description of available alternatives based on actual capabilities.

        Returns:
            String describing what the agent CAN do.
        """
        if not self.manifest:
            return ""

        alternatives = []

        # Sensors - describe what data we can provide
        sensors = self.manifest.get_available_sensors()
        if sensors:
            # Group by type for cleaner output
            sensor_desc = []
            env_sensors = [s for s in sensors if s in {"temperature", "humidity", "pressure", "light"}]
            motion_sensors = [s for s in sensors if s in {"accelerometer", "gyroscope", "magnetometer"}]
            other_sensors = [s for s in sensors if s not in env_sensors and s not in motion_sensors]

            if env_sensors:
                sensor_desc.append(f"{', '.join(env_sensors)} readings")
            if motion_sensors:
                sensor_desc.append("motion/orientation data")
            if other_sensors:
                sensor_desc.append(f"{', '.join(other_sensors)}")

            if sensor_desc:
                alternatives.append(", ".join(sensor_desc))

        # Tools - describe what actions we can take
        tools = self.manifest.get_available_tools()
        if tools:
            if any(t in tools for t in ["fetch_url", "fetch_weather", "fetch_air_quality"]):
                alternatives.append("fetching online data (weather, air quality, etc.)")
            if any(t in tools for t in ["run_code", "run_python"]):
                alternatives.append("creating charts and visualizations")
            if any(t in tools for t in ["query_sensor_history", "get_sensor_history"]):
                alternatives.append("analyzing historical sensor data")

        # APIs
        apis = self.manifest.get_available_apis()
        if apis:
            api_names = [a for a in apis[:3]]  # Limit to 3
            if api_names:
                alternatives.append(f"querying {', '.join(api_names)}")

        if not alternatives:
            return ""

        return ", ".join(alternatives)

    def _get_suggestions(self, missing: list[str]) -> list[str]:
        """Get hardware/setup suggestions for missing capabilities.

        Args:
            missing: List of missing capability names.

        Returns:
            List of suggestion strings.
        """
        suggestions = []
        for cap in missing:
            if cap in self.HARDWARE_SUGGESTIONS:
                suggestions.append(self.HARDWARE_SUGGESTIONS[cap])
        return suggestions

    def add_requirement_pattern(self, capability: str, keywords: list[str]) -> None:
        """Add or extend requirement patterns for a capability.

        Args:
            capability: The capability name.
            keywords: List of keywords that indicate this capability.
        """
        if capability in self.REQUIREMENT_PATTERNS:
            # Extend existing keywords, avoiding duplicates
            existing = set(self.REQUIREMENT_PATTERNS[capability])
            self.REQUIREMENT_PATTERNS[capability] = list(existing | set(keywords))
        else:
            self.REQUIREMENT_PATTERNS[capability] = keywords

    def add_hardware_suggestion(self, capability: str, suggestion: str) -> None:
        """Add a hardware suggestion for a capability.

        Args:
            capability: The capability name.
            suggestion: The hardware/setup suggestion.
        """
        self.HARDWARE_SUGGESTIONS[capability] = suggestion

    def add_out_of_scope_indicator(self, indicator: str) -> None:
        """Add an out-of-scope indicator.

        Args:
            indicator: Keyword/phrase that indicates out-of-scope request.
        """
        if indicator not in self.OUT_OF_SCOPE_INDICATORS:
            self.OUT_OF_SCOPE_INDICATORS.append(indicator)
