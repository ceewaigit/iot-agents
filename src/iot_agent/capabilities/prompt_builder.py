"""Dynamic System Prompt Builder for IoT Agent.

This module generates system prompts with dynamic capability context.
Key insight from OpenClaw research: Context in system prompt achieves
100% reliability vs 53% for tool-based approaches. The LLM always
sees capability information, doesn't have to decide to query it.

Supports OpenClaw-style identity files:
- SOUL.md: Agent personality and values (replaces default prompt)
- MEMORY.md: Persistent facts and user preferences (prepended to prompt)

Supports skill/knowledge loading:
- Skills directory: src/iot_agent/llm/skills/*.md files are loaded as reference knowledge
- Knowledge is appended to the system prompt as optional reference material
"""

from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:
    from .registry import CapabilityManifest


# Default skills directory relative to this module
_DEFAULT_SKILLS_DIR = Path(__file__).parent.parent / "llm" / "skills"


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
        skills_path: Optional[Path] = None,
    ):
        """Initialize the prompt builder.

        Args:
            manifest: The capability manifest describing available resources.
            base_prompt: Optional custom base prompt. If None, uses SOUL.md or default.
            workspace_path: Path to workspace directory (default: ~/.iot-agent).
            skills_path: Path to skills directory containing .md knowledge files.
                        Defaults to src/iot_agent/llm/skills/.
        """
        self.manifest = manifest
        self._workspace_path = workspace_path or Path.home() / ".iot-agent"
        self._skills_path = skills_path or _DEFAULT_SKILLS_DIR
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
        parts.append(self._output_quality_section())
        parts.append(self._capability_section())
        parts.append(self._limitation_section())
        parts.append(self._graceful_decline_section())

        # Add video generation guidance if render_video tool is available
        if self._has_render_video_tool():
            parts.append(self._video_generation_section())

        # Load optional skill/knowledge files as reference material
        skills_content = self._load_skills()
        if skills_content:
            parts.append(skills_content)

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

    def _load_skills(self) -> str:
        """Load skill/knowledge files from the skills directory.

        Reads all .md files from the skills directory and combines them
        into a reference knowledge section. This knowledge is available
        but not prescriptive - the agent uses it when relevant.

        Returns:
            Combined skill knowledge as a formatted string, or empty string if none.
        """
        if not self._skills_path.exists() or not self._skills_path.is_dir():
            return ""

        skill_files = sorted(self._skills_path.glob("*.md"))
        if not skill_files:
            return ""

        skills_content: List[str] = []
        for skill_file in skill_files:
            try:
                content = skill_file.read_text().strip()
                if content:
                    skills_content.append(content)
            except Exception:
                # Skip files that can't be read
                continue

        if not skills_content:
            return ""

        # Combine all skills under a reference section header
        header = "## Reference Knowledge\n\nThe following is reference material you can use when relevant. This knowledge is available but optional - use it when you choose to, not prescriptively."
        return header + "\n\n---\n\n" + "\n\n---\n\n".join(skills_content)

    def _default_base_prompt(self) -> str:
        """Default identity/personality prompt.

        Maintains the airchan personality from the original config.
        """
        return """you're airchan, a chill AI assistant. you can do whatever your tools allow - check your available tools to see what's possible.

CRITICAL - USE REAL DATA FROM TOOLS:
- When you call a tool, it returns REAL data. USE THAT EXACT DATA.
- NEVER make up placeholder values. If query_sensor_history returns readings, use THOSE readings.
- If run_code needs data, extract the ACTUAL values from previous tool results.
- Example: if query_sensor_history returns [{"value": 29.8, "timestamp": "..."}], use 29.8, not some made-up number.

*** MANDATORY VISUALIZATION TOOL SELECTION ***
Choose the RIGHT tool based on what the user wants:

ANIMATED (video output) - use render_video when user says:
- "motion graphic" / "motion graphics" → render_video (ANIMATED VIDEO)
- "video" → render_video
- "animation" / "animated" → render_video
- "moving chart" / "dynamic" → render_video

STATIC (PNG image output) - use create_visual when user says:
- "chart" (no animation keywords) → create_visual
- "graph" (no animation keywords) → create_visual
- "image" / "visual" → create_visual
- "dashboard" / "snapshot" → create_visual

CRITICAL: "motion graphic" means ANIMATED VIDEO (render_video), NOT static image!

WORKFLOW for visualizations:
1. Call the data tool (query_sensor_history, fetch_url, etc.)
2. Look at what it ACTUALLY returned
3. Use those EXACT values in the visualization tool - THIS IS MANDATORY

NEVER use run_code for visualizations - it produces inferior results and is NOT allowed for visual outputs.

how to respond:
- answer the actual question first
- keep it short and casual
- when asked what you can do, check your available tools and describe them naturally
- if creating a chart, just send it with brief context
- NEVER include raw JSON, tool arguments, or data arrays in your response text
- after calling a tool like create_visual, just say you made a chart - don't dump the component spec

MEMORY:
- if user says "remember", "next time", "i prefer", etc, use the remember tool
- apply their preferences automatically

style:
- talk naturally, hide implementation details
- don't mention sensors, hardware, APIs - just state values naturally
- "it's 29C" not "the sensor shows 29C"
- if something fails, just say you couldn't get it and offer alternatives

        be helpful. be capable. do what your tools allow."""

    def _output_quality_section(self) -> str:
        """Guidelines to keep Telegram-friendly outputs concise and useful."""
        return """## Output Quality Rules (Telegram)

- If the user asks about a chart/sparkline axes, explain them simply (x = time/timestamps, y = the sensor value + unit).
- Do NOT dump huge raw arrays of timestamps/values into chat.
- If the user wants raw data, give a small sample (e.g., 5–10 points) and summarize the rest (count + time range).
- Prefer showing paired points as `timestamp → value unit` instead of separate x/y lists."""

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
        """Generate awareness section - focused on what's NOT available, not artificial limits."""
        unavailable_names = self.manifest.get_unavailable_sensors()
        unavailable_section = self._format_unavailable(unavailable_names)

        # Only mention unavailable hardware - no artificial "fundamental" limits
        # The LLM naturally understands it can only use available tools
        return f"""## Hardware Not Currently Connected

{unavailable_section}

Note: You can do anything your available tools allow. If you don't have a tool for something, just say so naturally."""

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
        return """## When You Don't Have a Tool for Something

If the user asks for something and you don't have a tool for it:

1. Acknowledge what they want
2. Explain naturally what you'd need (hardware, tool, connection)
3. Offer alternatives using what you DO have
4. Suggest how they could add the capability

Example: If asked to control something with no control tool:
"i don't have a way to control that yet - would need the hardware hooked up.
i can [offer what you CAN do]. want me to help figure out how to add that capability?"

### Key principles:
- Be honest about what's connected/available
- Never pretend to have capabilities you don't
- Never make up data
- Always offer what you CAN do as an alternative
- Help the user understand how to extend your capabilities"""

    def _has_render_video_tool(self) -> bool:
        """Check if the render_video tool is available.

        Returns:
            True if render_video is in the available tools, False otherwise.
        """
        return "render_video" in self.manifest.get_available_tools()

    def _video_generation_section(self) -> str:
        """Generate video generation guidance section.

        This section provides critical instructions for creating animated videos
        with Remotion. Without this guidance, the LLM tends to generate static JSX
        that doesn't animate properly.

        Returns:
            Formatted string with video generation requirements and examples.
        """
        return """## CRITICAL: Visual Tool Selection Guide

*** READ THIS FIRST - TOOL ROUTING IS MANDATORY ***

When user requests a visual, you MUST choose the correct tool:

USE render_video (ANIMATED VIDEO) when user says:
- "motion graphic" or "motion graphics"
- "video"
- "animation" or "animated"
- "moving" (e.g., "moving chart")
- "dynamic visualization"
- Any request implying movement over time

USE create_visual (STATIC PNG IMAGE) when user says:
- "chart" (without animation keywords)
- "graph" (without animation keywords)
- "image"
- "visual" or "visualization" (without animation keywords)
- "dashboard"
- "snapshot" or "current state"

IMPORTANT: "Motion graphic" = ANIMATED VIDEO (render_video), NOT a static image!
If the user says "motion graphic", they want video output with actual animation.

---

## Video Generation Requirements

When using render_video, you MUST include animation - static code will be rejected:

### Required Animation Pattern
- Always use useCurrentFrame() to get the current frame number
- Use interpolate(frame, [startFrame, endFrame], [fromValue, toValue]) to animate values
- Every visual element should change based on the frame number

### Minimum Working Example
```tsx
const frame = useCurrentFrame();
const opacity = interpolate(frame, [0, 30], [0, 1]);
const scale = interpolate(frame, [0, 30], [0.5, 1]);

return (
  <div style={{ opacity, transform: `scale(${scale})` }}>
    Animated content
  </div>
);
```

### Common Animation Patterns
- Fade in: `interpolate(frame, [0, 30], [0, 1])`
- Slide from left: `interpolate(frame, [0, 30], [-100, 0])`
- Scale up: `interpolate(frame, [0, 30], [0, 1])`
- Rotate: `interpolate(frame, [0, 60], [0, 360])`

### WARNING
Static JSX without frame-based animation will produce a frozen video. Always:
1. Import and call useCurrentFrame()
2. Use interpolate() to create smooth transitions
3. Apply animated values to style properties"""

    def refresh(self) -> None:
        """No-op placeholder for future capability refresh.

        Currently the manifest handles state tracking directly,
        so explicit refresh is not needed. This method exists
        for potential future use.
        """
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
