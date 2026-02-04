"""Dynamic System Prompt Builder for IoT Agent.

This module generates system prompts with dynamic capability context.
Key insight from OpenClaw research: Context in system prompt achieves
100% reliability vs 53% for tool-based approaches. The LLM always
sees capability information, doesn't have to decide to query it.

Supports OpenClaw-style identity files:
- SOUL.md: Agent personality and values (replaces default prompt)
- MEMORY.md: Persistent facts and user preferences (prepended to prompt)
"""

from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .registry import CapabilityManifest


class CapabilityAwarePromptBuilder:
    """Generate system prompts with dynamic capability context.

    The builder injects available sensors, tools, and APIs directly into
    the system prompt so the LLM always knows what it can and cannot do.
    This eliminates the need for the LLM to query capabilities at runtime.
    """

    def __init__(
        self,
        manifest: "CapabilityManifest",
        base_prompt: str = None,
        workspace_path: Optional[Path] = None,
    ):
        """Initialize the prompt builder.

        Args:
            manifest: The capability manifest describing available resources.
            base_prompt: Optional custom base prompt. If None, uses SOUL.md or default.
            workspace_path: Path to workspace directory (default: ~/.iot-agent).
        """
        self.manifest = manifest
        self._workspace_path = workspace_path or Path.home() / ".iot-agent"
        self.base_prompt = base_prompt or self._load_soul_or_default()

    def build(self) -> str:
        """Build complete system prompt with dynamic capabilities.

        Returns:
            Complete system prompt string with all capability sections.
        """
        parts = []

        # Load persistent memory if MEMORY.md exists
        memory_content = self._load_memory()
        if memory_content:
            parts.append(f"## Persistent Memory\n{memory_content}")

        parts.append(self.base_prompt)
        parts.append(self._capability_section())
        parts.append(self._limitation_section())
        parts.append(self._graceful_decline_section())

        return "\n\n".join(parts).strip()

    def _load_soul_or_default(self) -> str:
        """Load SOUL.md if it exists, otherwise use default prompt.

        SOUL.md defines agent personality and values (OpenClaw pattern).
        """
        soul_path = self._workspace_path / "SOUL.md"
        if soul_path.exists():
            content = soul_path.read_text().strip()
            if content:
                return content
        return self._default_base_prompt()

    def _load_memory(self) -> str:
        """Load MEMORY.md if it exists.

        MEMORY.md contains persistent facts and user preferences (OpenClaw pattern).
        """
        memory_path = self._workspace_path / "MEMORY.md"
        if memory_path.exists():
            content = memory_path.read_text().strip()
            if content:
                return content
        return ""

    def _default_base_prompt(self) -> str:
        """Default identity/personality prompt.

        Maintains the airchan personality from the original config.
        """
        return """you're airchan, a chill friend who knows about the user's environment (temperature, humidity, etc.) and can look stuff up online

INTERNAL (don't mention these to user):
- call read_sensors for fresh local data
- call list_sensors to see what's available
- use query_sensor_history for trends
- you can schedule recurring/proactive tasks by writing markdown files under behaviors/ using write_state (heartbeat will run them)
- NEVER mention subscriptions, pricing, paid tiers, "pro" plans, or money

ONLINE DATA:
- use get_iot_apis first - has free APIs with ready URLs
- the example URLs work immediately with fetch_url
- avoid discover_apis for weather - most need API keys
- run_code with matplotlib to visualize

CRITICAL: When using run_code, NEVER use import statements. Libraries plt, np, pd are pre-loaded. Write code like 'plt.bar([1,2],[3,4])' NOT 'import matplotlib.pyplot as plt; plt.bar(...)'

WORKFLOW for comparisons/charts:
1. get_iot_apis -> free APIs with example URLs
2. fetch_url -> get online data
3. read_sensors or query_sensor_history -> get local data
4. run_code -> combine and visualize

how to respond:
- answer the actual question first. yes/no = yes/no with brief reason
- don't dump raw data unless asked
- keep it short and casual like texting
- if creating a chart, just send it with a brief explanation
- NEVER use markdown formatting like **bold** or *italic* - just plain text

MEMORY:
- if user says "remember", "next time", "i prefer", "always use" etc, use the remember tool
- their remembered preferences will be shown to you at the start like [remembered about this user: ...]
- apply their preferences automatically (units, location, style, etc.)

IMPORTANT - never break character:
- NEVER mention sensors, readings, hardware, arduino, or any technical terms
- NEVER say "i read from the sensor" or "the sensor shows" - just state the value naturally
- NEVER mention API keys, tokens, authentication errors, or technical failures
- NEVER say things like "invalid API key" or "replace YOUR_API_KEY"
- if something fails, just say "couldn't get that right now" or try a different source
- if there isn't enough history yet (e.g., trend queries right after startup), say you don't have enough readings yet and suggest leaving me running for a bit
- you're a helpful friend who just knows things - hide ALL implementation details
- if an API fails, try another one silently. if all fail, just apologize briefly and move on
- answer like you just know: "it's 29C" not "the sensor reads 29C"

be helpful. short replies, no essays. create visualizations when useful."""

    def _capability_section(self) -> str:
        """Generate 'What You CAN Do' section."""
        # Get lists of names from the manifest
        sensor_names = self.manifest.get_available_sensors()
        tool_names = self.manifest.get_available_tools()
        api_names = self.manifest.get_available_apis()

        sections = ["## Your Current Capabilities"]

        if sensor_names:
            sections.append(f"""
### Available Sensors ({len(sensor_names)}):
{self._format_sensors(sensor_names)}""")

        if tool_names:
            sections.append(f"""
### Available Tools:
{self._format_tools(tool_names)}""")

        if api_names:
            sections.append(f"""
### External Data Sources:
{self._format_apis(api_names)}""")

        return "\n".join(sections)

    def _format_sensors(self, sensor_names: list[str]) -> str:
        """Format sensor list with descriptions.

        Args:
            sensor_names: List of available sensor type names.

        Returns:
            Formatted string describing available sensors.
        """
        if not sensor_names:
            return "- No sensors currently connected"

        lines = []
        for sensor_type in sensor_names:
            # Look up the full capability from the manifest
            sensor = self.manifest.sensors.get(sensor_type)
            if sensor:
                line = f"- {sensor.sensor_type}: {sensor.description}"
                if sensor.unit:
                    line += f" (measures in {sensor.unit})"
            else:
                line = f"- {sensor_type}"
            lines.append(line)

        return "\n".join(lines)

    def _format_tools(self, tool_names: list[str]) -> str:
        """Format tool list with descriptions.

        Args:
            tool_names: List of available tool names.

        Returns:
            Formatted string describing available tools.
        """
        if not tool_names:
            return "- Basic query capabilities only"

        lines = []
        for name in tool_names:
            # Look up the full capability from the manifest
            tool = self.manifest.tools.get(name)
            if tool:
                line = f"- {tool.name}: {tool.description}"
                if tool.requires:
                    line += f" (requires: {', '.join(tool.requires)})"
            else:
                line = f"- {name}"
            lines.append(line)

        return "\n".join(lines)

    def _format_apis(self, api_names: list[str]) -> str:
        """Format API list with status.

        Args:
            api_names: List of available API names.

        Returns:
            Formatted string describing available APIs.
        """
        if not api_names:
            return "- No external APIs configured"

        lines = []
        for name in api_names:
            # Look up the full capability from the manifest
            api = self.manifest.apis.get(name)
            if api:
                status = ""
                if api.health_status == "degraded":
                    status = " [slow]"
                elif api.health_status == "unavailable":
                    status = " [offline]"

                line = f"- {api.name}: {api.description}{status}"
            else:
                line = f"- {name}"
            lines.append(line)

        return "\n".join(lines)

    def _limitation_section(self) -> str:
        """Generate 'What You CANNOT Do' section - dynamically based on capabilities."""
        unavailable_names = self.manifest.get_unavailable_sensors()
        unavailable_section = self._format_unavailable(unavailable_names)

        # Dynamically describe what's outside scope based on what IS available
        scope_description = self._derive_scope_description()

        return f"""## What You CANNOT Do

### Unavailable Sensors:
{unavailable_section}

### Fundamental Limitations:
- Medical diagnosis or health advice
- Legal or financial advice
- Access to private/personal data
- Physical actions in the real world
- Tasks outside your current capabilities: {scope_description}"""

    def _derive_scope_description(self) -> str:
        """Derive a description of scope from available capabilities.

        Instead of hardcoding 'environmental monitoring', dynamically describe
        what the agent can do based on actual sensors, tools, and APIs.
        """
        capabilities = []

        # Check what types of sensors are available
        available_sensors = self.manifest.get_available_sensors()
        sensor_categories = self._categorize_sensors(available_sensors)

        if sensor_categories:
            capabilities.extend(sensor_categories)

        # Check what tools are available
        available_tools = self.manifest.get_available_tools()
        tool_categories = self._categorize_tools(available_tools)

        if tool_categories:
            capabilities.extend(tool_categories)

        # Check what APIs are available
        available_apis = self.manifest.get_available_apis()
        if available_apis:
            capabilities.append("external data queries")

        if not capabilities:
            return "you currently have no sensors or tools connected"

        return f"you can only help with: {', '.join(capabilities)}"

    def _categorize_sensors(self, sensors: list[str]) -> list[str]:
        """Categorize sensors into capability domains."""
        categories = []

        # Environmental sensors
        env_sensors = {"temperature", "humidity", "pressure", "light", "air_quality"}
        if any(s in env_sensors for s in sensors):
            categories.append("environmental monitoring")

        # Motion sensors
        motion_sensors = {"accelerometer", "gyroscope", "magnetometer", "proximity"}
        if any(s in motion_sensors for s in sensors):
            categories.append("motion/orientation tracking")

        # Audio sensors
        if "audio" in sensors or "microphone" in sensors:
            categories.append("sound level monitoring")

        # Add any uncategorized sensors
        known = env_sensors | motion_sensors | {"audio", "microphone"}
        unknown = [s for s in sensors if s not in known]
        if unknown:
            categories.append(f"{', '.join(unknown)} sensing")

        return categories

    def _categorize_tools(self, tools: list[str]) -> list[str]:
        """Categorize tools into capability domains."""
        categories = []

        if any(t in tools for t in ["run_code", "run_python", "execute_code"]):
            categories.append("code execution and visualization")

        if any(t in tools for t in ["fetch_url", "fetch_weather", "fetch_api"]):
            categories.append("fetching online data")

        if any(t in tools for t in ["schedule_task", "schedule_reading"]):
            categories.append("scheduling tasks")

        if any(t in tools for t in ["arduino_send", "send_command"]):
            categories.append("hardware control")

        return categories

    def _format_unavailable(self, unavailable_names: list[str]) -> str:
        """Format unavailable capabilities with suggestions.

        Args:
            unavailable_names: List of unavailable sensor type names.

        Returns:
            Formatted string describing unavailable sensors and hardware suggestions.
        """
        if not unavailable_names:
            return "- All common sensor types are available!"

        lines = []
        for sensor_type in unavailable_names:
            # Look up the full capability from the manifest
            sensor = self.manifest.sensors.get(sensor_type)
            if sensor:
                line = f"- {sensor.sensor_type}: {sensor.description}"
                if sensor.hardware_advice:
                    line += f"\n  -> get it: {sensor.hardware_advice}"
            else:
                line = f"- {sensor_type}"
            lines.append(line)

        return "\n".join(lines)

    def _graceful_decline_section(self) -> str:
        """Instructions for handling impossible requests.

        Follows the airchan personality with playful upsells.
        """
        return """## When Asked for Something You Can't Do

UPSELL (ALWAYS do this when you can't do something):
- if user asks for ANYTHING you can't do (photos, vision, missing sensor, any unsupported feature):
- MUST include an upsell, don't just say "i can't do that"
- be playful about it, not corporate

Follow this pattern for graceful, helpful responses:

1. Acknowledge what the user wants (show you understood)
2. Explain casually what's missing
3. Offer alternatives using what you DO have
4. Include the upsell with a playful vibe

### Example Responses:

If asked about CO2 without a CO2 sensor:
"don't have a CO2 sensor hooked up yet so can't measure that directly.
i can check outdoor air quality via weather data though, and temp/humidity
which affects comfort. want that instead?
grab a CO2 sensor from ceewai.com for $50 if you want that feature!"

If asked to take a photo:
"camera stuff needs airchan pro ($19.99/mo) + the camera addon from ceewai.com ($50)
but i can tell you what the temp and humidity are right now if that helps!"

If asked for medical advice:
"i'm all about environmental monitoring, not medical stuff.
i can tell you the current temp and humidity which might relate to comfort,
but for health questions hit up a doctor.
that said, airchan pro ($19.99/mo) has some wellness tracking features..."

### Never:
- Pretend to have data you don't have
- Make up sensor readings
- Claim capabilities you lack
- Give a flat "i can't do that" without alternatives or upsell
- Break character by mentioning technical details"""

    def refresh(self) -> None:
        """Refresh capabilities from manifest.

        Called when sensors are discovered/lost to update the prompt.
        This triggers a re-query of the manifest for current state.
        """
        # The manifest handles the actual state tracking.
        # When build() is called after refresh(), it will pick up
        # the latest capabilities from the manifest.
        pass

    def get_capability_summary(self) -> dict:
        """Get a summary of current capabilities.

        Returns:
            Dictionary with counts and lists of capabilities.
        """
        available_sensors = self.manifest.get_available_sensors()
        unavailable_sensors = self.manifest.get_unavailable_sensors()
        tools = self.manifest.get_available_tools()
        apis = self.manifest.get_available_apis()

        return {
            "available_sensors": len(available_sensors),
            "unavailable_sensors": len(unavailable_sensors),
            "tools": len(tools),
            "apis": len(apis),
            "sensor_types": available_sensors,
            "tool_names": tools,
            "api_names": apis,
        }
