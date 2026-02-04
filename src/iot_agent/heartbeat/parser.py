"""Parser for behavior files with YAML frontmatter."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import yaml

import structlog

logger = structlog.get_logger()


@dataclass
class Behavior:
    """Represents a scheduled behavior parsed from a markdown file.

    Attributes:
        name: The behavior name (derived from filename or frontmatter).
        schedule: The schedule specification (e.g., "every day at 21:00").
        user_id: The Telegram user ID to send messages to.
        description: Human-readable description of what this behavior does.
        prompt: The actual instructions/prompt for the LLM agent.
        last_run: When this behavior was last executed, or None if never run.
        enabled: Whether this behavior is currently active (default True).
        timezone: The timezone for schedule interpretation (e.g., "Asia/Singapore").
    """

    name: str
    schedule: str
    user_id: int
    description: str
    prompt: str
    last_run: datetime | None = None
    enabled: bool = True
    timezone: str = "UTC"

    def to_frontmatter(self) -> str:
        """Convert behavior metadata back to YAML frontmatter string.

        Returns:
            YAML frontmatter string (without --- delimiters).
        """
        data: dict[str, Any] = {
            "name": self.name,
            "schedule": self.schedule,
            "user_id": self.user_id,
            "description": self.description,
            "enabled": self.enabled,
        }

        if self.timezone != "UTC":
            data["timezone"] = self.timezone

        if self.last_run is not None:
            data["last_run"] = self.last_run.isoformat()

        return yaml.dump(data, default_flow_style=False, allow_unicode=True)

    def to_markdown(self) -> str:
        """Convert the complete behavior back to markdown format.

        Returns:
            Full markdown string with YAML frontmatter and prompt content.
        """
        frontmatter = self.to_frontmatter()
        return f"---\n{frontmatter}---\n\n{self.prompt}"


class BehaviorParseError(Exception):
    """Raised when a behavior file cannot be parsed."""

    def __init__(self, message: str, filename: str | None = None):
        self.filename = filename
        super().__init__(f"{filename}: {message}" if filename else message)


def parse_behavior(content: str, filename: str | None = None) -> Behavior:
    """Parse a markdown file with YAML frontmatter into a Behavior object.

    The expected format is:

    ```
    ---
    name: Daily Summary (optional, defaults to filename)
    schedule: every day at 21:00
    user_id: 123456789
    description: Send daily sensor summary
    last_run: 2024-01-15T21:00:00 (optional)
    enabled: true (optional, defaults to true)
    ---

    # Behavior Instructions

    Check all sensors and provide a summary of today's readings...
    ```

    Args:
        content: The raw markdown file content.
        filename: Optional filename for error messages and default name.

    Returns:
        Parsed Behavior object.

    Raises:
        BehaviorParseError: If the file format is invalid or required fields are missing.
    """
    # Pattern to match YAML frontmatter between --- delimiters
    frontmatter_pattern = re.compile(
        r"^---\s*\n(.*?)\n---\s*\n?(.*)$",
        re.DOTALL
    )

    match = frontmatter_pattern.match(content)
    if not match:
        raise BehaviorParseError(
            "Missing or invalid YAML frontmatter. "
            "File must start with '---' followed by YAML and another '---'.",
            filename
        )

    yaml_content = match.group(1)
    prompt_content = match.group(2).strip()

    # Parse YAML
    try:
        metadata = yaml.safe_load(yaml_content)
    except yaml.YAMLError as e:
        raise BehaviorParseError(f"Invalid YAML in frontmatter: {e}", filename)

    if not isinstance(metadata, dict):
        raise BehaviorParseError(
            "YAML frontmatter must be a mapping/dictionary.",
            filename
        )

    # Extract required fields
    schedule = metadata.get("schedule")
    if not schedule:
        raise BehaviorParseError("Missing required field: schedule", filename)

    user_id = metadata.get("user_id")
    if user_id is None:
        raise BehaviorParseError("Missing required field: user_id", filename)

    try:
        user_id = int(user_id)
    except (ValueError, TypeError):
        raise BehaviorParseError(
            f"user_id must be an integer, got: {user_id}",
            filename
        )

    # Extract optional fields with defaults
    description = metadata.get("description", "")

    # Name defaults to filename without extension
    name = metadata.get("name")
    if not name and filename:
        # Remove .md extension and convert to readable name
        name = filename.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").title()
    elif not name:
        name = "Unnamed Behavior"

    # Parse last_run timestamp
    last_run = None
    last_run_raw = metadata.get("last_run")
    if last_run_raw:
        if isinstance(last_run_raw, datetime):
            last_run = last_run_raw
        elif isinstance(last_run_raw, str):
            try:
                # Handle ISO format with or without timezone
                last_run = datetime.fromisoformat(last_run_raw.replace("Z", "+00:00"))
            except ValueError:
                logger.warning(
                    "Invalid last_run timestamp, ignoring",
                    filename=filename,
                    value=last_run_raw,
                )

    # Enabled flag defaults to True
    enabled = metadata.get("enabled", True)
    if isinstance(enabled, str):
        enabled = enabled.lower() in ("true", "yes", "1", "on")

    # Timezone defaults to UTC
    tz = metadata.get("timezone", "UTC")
    if not isinstance(tz, str):
        tz = "UTC"

    # Prompt is the content after the frontmatter
    if not prompt_content:
        raise BehaviorParseError(
            "Missing behavior prompt/instructions after frontmatter.",
            filename
        )

    return Behavior(
        name=name,
        schedule=schedule,
        user_id=user_id,
        description=description,
        prompt=prompt_content,
        last_run=last_run,
        enabled=enabled,
        timezone=tz,
    )


def update_last_run(content: str, new_last_run: datetime) -> str:
    """Update the last_run field in a behavior file's frontmatter.

    This function preserves the rest of the file content while updating
    only the last_run timestamp.

    Args:
        content: The original file content.
        new_last_run: The new timestamp to set.

    Returns:
        Updated file content with new last_run timestamp.

    Raises:
        BehaviorParseError: If the file format is invalid.
    """
    behavior = parse_behavior(content)
    behavior.last_run = new_last_run
    return behavior.to_markdown()
