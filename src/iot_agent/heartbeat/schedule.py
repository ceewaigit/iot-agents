"""Schedule parser for natural language schedule specifications.

This module provides parsing and evaluation of schedule strings commonly used
in behavior files. It supports various schedule formats including:

- Daily schedules: "every day at 21:00", "daily at 9pm"
- Weekly schedules: "every monday at 8:00", "weekly on friday at 14:30"
- Interval schedules: "every 30 minutes", "every 2 hours"
- One-time schedules: "in 2 hours", "at 9pm"

The parser handles both 24-hour (21:00) and 12-hour (9pm, 9:00 PM) time formats,
as well as special times like "midnight" and "noon".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Literal
from zoneinfo import ZoneInfo

import structlog

logger = structlog.get_logger()

# =============================================================================
# Constants
# =============================================================================

# Grace period for schedule matching (accounts for heartbeat interval variance)
GRACE_PERIOD_MINUTES = 5

# Days of the week mapping
DAYS_OF_WEEK = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
    # Abbreviations
    "mon": 0,
    "tue": 1,
    "tues": 1,
    "wed": 2,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "fri": 4,
    "sat": 5,
    "sun": 6,
}

# Special time mappings
SPECIAL_TIMES = {
    "midnight": (0, 0),
    "noon": (12, 0),
    "midday": (12, 0),
}


# =============================================================================
# Data Classes
# =============================================================================


@dataclass
class ParsedSchedule:
    """Represents a parsed schedule specification.

    Attributes:
        type: The schedule type (daily, weekly, interval, once).
        hour: Hour of day (0-23) for daily/weekly schedules.
        minute: Minute of hour (0-59) for daily/weekly schedules.
        day_of_week: Day name for weekly schedules (e.g., "monday").
        interval_minutes: Interval in minutes for interval schedules.
        run_at: Specific datetime for one-time schedules.
        original: The original schedule string that was parsed.
    """

    type: Literal["daily", "weekly", "interval", "once"]
    hour: int | None = None
    minute: int | None = None
    day_of_week: str | None = None
    interval_minutes: int | None = None
    run_at: datetime | None = None
    original: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        """Validate the parsed schedule after initialization."""
        if self.type == "daily":
            if self.hour is None or self.minute is None:
                raise ValueError("Daily schedule requires hour and minute")
            if not (0 <= self.hour <= 23):
                raise ValueError(f"Hour must be 0-23, got {self.hour}")
            if not (0 <= self.minute <= 59):
                raise ValueError(f"Minute must be 0-59, got {self.minute}")

        elif self.type == "weekly":
            if self.hour is None or self.minute is None:
                raise ValueError("Weekly schedule requires hour and minute")
            if self.day_of_week is None:
                raise ValueError("Weekly schedule requires day_of_week")
            if self.day_of_week.lower() not in DAYS_OF_WEEK:
                raise ValueError(f"Invalid day of week: {self.day_of_week}")

        elif self.type == "interval":
            if self.interval_minutes is None or self.interval_minutes <= 0:
                raise ValueError("Interval schedule requires positive interval_minutes")

        elif self.type == "once":
            if self.run_at is None:
                raise ValueError("Once schedule requires run_at datetime")


# =============================================================================
# Time Parsing Helpers
# =============================================================================


def _parse_time_string(time_str: str) -> tuple[int, int]:
    """Parse a time string into hour and minute.

    Supports formats:
    - 24-hour: "21:00", "21:30", "9:00"
    - 12-hour: "9pm", "9:30pm", "9 pm", "9:30 PM", "9:00 am"
    - Special: "midnight", "noon", "midday"

    Args:
        time_str: The time string to parse.

    Returns:
        Tuple of (hour, minute) in 24-hour format.

    Raises:
        ValueError: If the time string cannot be parsed.
    """
    time_str = time_str.strip().lower()

    # Check for special times first
    if time_str in SPECIAL_TIMES:
        return SPECIAL_TIMES[time_str]

    # 12-hour format with am/pm: "9pm", "9:30pm", "9 pm", "9:30 PM"
    match_12h = re.match(
        r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)$",
        time_str,
        re.IGNORECASE,
    )
    if match_12h:
        hour = int(match_12h.group(1))
        minute = int(match_12h.group(2)) if match_12h.group(2) else 0
        period = match_12h.group(3).lower()

        if hour < 1 or hour > 12:
            raise ValueError(f"Invalid 12-hour format hour: {hour}")

        # Convert to 24-hour
        if period == "am":
            if hour == 12:
                hour = 0  # 12am = midnight = 0:00
        else:  # pm
            if hour != 12:
                hour += 12  # 1pm = 13:00, but 12pm = 12:00

        return (hour, minute)

    # 24-hour format: "21:00", "9:30", "9"
    match_24h = re.match(r"^(\d{1,2})(?::(\d{2}))?$", time_str)
    if match_24h:
        hour = int(match_24h.group(1))
        minute = int(match_24h.group(2)) if match_24h.group(2) else 0

        if hour < 0 or hour > 23:
            raise ValueError(f"Invalid 24-hour format hour: {hour}")
        if minute < 0 or minute > 59:
            raise ValueError(f"Invalid minute: {minute}")

        return (hour, minute)

    raise ValueError(f"Cannot parse time: {time_str}")


def _parse_duration(value: int, unit: str) -> int:
    """Convert a duration to minutes.

    Args:
        value: The numeric value.
        unit: The unit (minute, hour, day, etc.).

    Returns:
        Duration in minutes.

    Raises:
        ValueError: If the unit is not recognized.
    """
    unit = unit.lower().rstrip("s")  # Normalize: "minutes" -> "minute"

    if unit in ("minute", "min", "m"):
        return value
    elif unit in ("hour", "hr", "h"):
        return value * 60
    elif unit in ("day", "d"):
        return value * 60 * 24
    elif unit in ("week", "wk", "w"):
        return value * 60 * 24 * 7
    else:
        raise ValueError(f"Unknown duration unit: {unit}")


def _get_current_time() -> datetime:
    """Get the current time in UTC.

    This is a separate function to make testing easier.
    """
    return datetime.now(timezone.utc)


# =============================================================================
# Main Parsing Function
# =============================================================================


def parse_schedule(schedule_str: str) -> ParsedSchedule:
    """Parse a natural language schedule string.

    Supported formats:
    - Daily: "every day at 21:00", "daily at 9pm", "every day at midnight"
    - Weekly: "every monday at 8:00", "every friday at 14:30"
    - Interval: "every 30 minutes", "every 2 hours", "every hour"
    - Once: "in 2 hours", "in 30 minutes", "at 9pm" (next occurrence)

    Args:
        schedule_str: The natural language schedule string to parse.

    Returns:
        ParsedSchedule object representing the parsed schedule.

    Raises:
        ValueError: If the schedule string cannot be parsed.

    Examples:
        >>> parse_schedule("every day at 21:00")
        ParsedSchedule(type="daily", hour=21, minute=0)

        >>> parse_schedule("every monday at 8:00")
        ParsedSchedule(type="weekly", day_of_week="monday", hour=8, minute=0)

        >>> parse_schedule("every 30 minutes")
        ParsedSchedule(type="interval", interval_minutes=30)

        >>> parse_schedule("in 2 hours")  # Returns schedule with run_at set
        ParsedSchedule(type="once", run_at=<now + 2 hours>)
    """
    original = schedule_str
    schedule_str = schedule_str.strip().lower()

    if not schedule_str:
        raise ValueError("Empty schedule string")

    # Try each pattern in order of specificity

    # Pattern 1: Weekly - "every monday at 8:00", "every friday at 2pm"
    weekly_pattern = re.compile(
        r"^(?:every\s+)?("
        + "|".join(DAYS_OF_WEEK.keys())
        + r")(?:\s+at\s+|\s+@\s+|\s+)(.+)$",
        re.IGNORECASE,
    )
    match = weekly_pattern.match(schedule_str)
    if match:
        day_name = match.group(1).lower()
        # Normalize abbreviations to full names
        day_of_week = _normalize_day_name(day_name)
        time_str = match.group(2)
        hour, minute = _parse_time_string(time_str)

        return ParsedSchedule(
            type="weekly",
            day_of_week=day_of_week,
            hour=hour,
            minute=minute,
            original=original,
        )

    # Pattern 2: Daily - "every day at 21:00", "daily at 9pm"
    daily_pattern = re.compile(
        r"^(?:every\s+day|daily|everyday)(?:\s+at\s+|\s+@\s+|\s+)(.+)$",
        re.IGNORECASE,
    )
    match = daily_pattern.match(schedule_str)
    if match:
        time_str = match.group(1)
        hour, minute = _parse_time_string(time_str)

        return ParsedSchedule(
            type="daily",
            hour=hour,
            minute=minute,
            original=original,
        )

    # Pattern 3: Interval - "every 30 minutes", "every 2 hours", "every hour"
    interval_pattern = re.compile(
        r"^every\s+(\d+)?\s*(minutes?|mins?|hours?|hrs?|days?|weeks?|wks?)$",
        re.IGNORECASE,
    )
    match = interval_pattern.match(schedule_str)
    if match:
        value = int(match.group(1)) if match.group(1) else 1
        unit = match.group(2)
        interval_minutes = _parse_duration(value, unit)

        return ParsedSchedule(
            type="interval",
            interval_minutes=interval_minutes,
            original=original,
        )

    # Pattern 4: "in X hours/minutes" - one-time relative schedule
    relative_pattern = re.compile(
        r"^in\s+(\d+)\s*(minutes?|mins?|hours?|hrs?|days?|weeks?|wks?)$",
        re.IGNORECASE,
    )
    match = relative_pattern.match(schedule_str)
    if match:
        value = int(match.group(1))
        unit = match.group(2)
        delta_minutes = _parse_duration(value, unit)

        run_at = _get_current_time() + timedelta(minutes=delta_minutes)

        return ParsedSchedule(
            type="once",
            run_at=run_at,
            original=original,
        )

    # Pattern 5: "at 9pm" - one-time absolute schedule (next occurrence)
    at_time_pattern = re.compile(
        r"^(?:at\s+|@\s*)(.+)$",
        re.IGNORECASE,
    )
    match = at_time_pattern.match(schedule_str)
    if match:
        time_str = match.group(1)
        hour, minute = _parse_time_string(time_str)

        # Calculate the next occurrence of this time
        now = _get_current_time()
        run_at = now.replace(hour=hour, minute=minute, second=0, microsecond=0)

        # If this time has already passed today, schedule for tomorrow
        if run_at <= now:
            run_at += timedelta(days=1)

        return ParsedSchedule(
            type="once",
            run_at=run_at,
            hour=hour,
            minute=minute,
            original=original,
        )

    # Pattern 6: Just a time - treat as daily schedule
    try:
        hour, minute = _parse_time_string(schedule_str)
        return ParsedSchedule(
            type="daily",
            hour=hour,
            minute=minute,
            original=original,
        )
    except ValueError:
        pass

    raise ValueError(f"Cannot parse schedule: {schedule_str}")


def _normalize_day_name(day: str) -> str:
    """Normalize day abbreviations to full names.

    Args:
        day: Day name or abbreviation (e.g., "mon", "tuesday").

    Returns:
        Full lowercase day name (e.g., "monday").
    """
    day = day.lower()

    full_names = {
        "monday": "monday",
        "tuesday": "tuesday",
        "wednesday": "wednesday",
        "thursday": "thursday",
        "friday": "friday",
        "saturday": "saturday",
        "sunday": "sunday",
        "mon": "monday",
        "tue": "tuesday",
        "tues": "tuesday",
        "wed": "wednesday",
        "thu": "thursday",
        "thur": "thursday",
        "thurs": "thursday",
        "fri": "friday",
        "sat": "saturday",
        "sun": "sunday",
    }

    return full_names.get(day, day)


# =============================================================================
# Schedule Evaluation Functions
# =============================================================================


def should_run_now(
    schedule: ParsedSchedule,
    last_run: datetime | None,
    now: datetime | None = None,
    grace_period_minutes: int = GRACE_PERIOD_MINUTES,
    timezone_str: str = "UTC",
) -> bool:
    """Determine if a behavior with this schedule should run now.

    This function checks whether the current time falls within the schedule
    window, taking into account the last run time and a grace period to
    handle heartbeat interval variance.

    Args:
        schedule: The parsed schedule to evaluate.
        last_run: When the behavior last ran, or None if never run.
        now: Current time (defaults to UTC now). Used for testing.
        grace_period_minutes: Grace period in minutes (default 5).
        timezone_str: The timezone for schedule interpretation (e.g., "Asia/Singapore").

    Returns:
        True if the behavior should run now, False otherwise.

    Examples:
        >>> schedule = parse_schedule("every day at 21:00")
        >>> should_run_now(schedule, None)  # At 21:03
        True

        >>> should_run_now(schedule, datetime(2024, 1, 1, 21, 0))  # Already ran
        False
    """
    if now is None:
        now = _get_current_time()

    # Ensure now is timezone-aware
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    # Ensure last_run is timezone-aware if provided
    if last_run is not None and last_run.tzinfo is None:
        last_run = last_run.replace(tzinfo=timezone.utc)

    # Convert now to the target timezone for schedule evaluation
    try:
        tz = ZoneInfo(timezone_str)
    except Exception:
        logger.warning("Invalid timezone, using UTC", timezone=timezone_str)
        tz = ZoneInfo("UTC")

    now_in_tz = now.astimezone(tz)

    grace_period = timedelta(minutes=grace_period_minutes)

    if schedule.type == "interval":
        return _should_run_interval(schedule, last_run, now, grace_period)
    elif schedule.type == "daily":
        return _should_run_daily(schedule, last_run, now_in_tz, grace_period)
    elif schedule.type == "weekly":
        return _should_run_weekly(schedule, last_run, now_in_tz, grace_period)
    elif schedule.type == "once":
        return _should_run_once(schedule, last_run, now, grace_period)
    else:
        logger.warning("Unknown schedule type", schedule_type=schedule.type)
        return False


def _should_run_interval(
    schedule: ParsedSchedule,
    last_run: datetime | None,
    now: datetime,
    grace_period: timedelta,
) -> bool:
    """Check if an interval schedule should run.

    For interval schedules, we run if enough time has passed since last_run.
    If never run before, we run immediately.
    """
    if last_run is None:
        return True

    interval = timedelta(minutes=schedule.interval_minutes or 0)
    next_run = last_run + interval

    # Should run if we're within the grace period of the scheduled time
    return now >= (next_run - grace_period)


def _should_run_daily(
    schedule: ParsedSchedule,
    last_run: datetime | None,
    now: datetime,
    grace_period: timedelta,
) -> bool:
    """Check if a daily schedule should run.

    For daily schedules, we run if:
    1. We're within the grace period window of the scheduled time
    2. We haven't already run today (or within the grace period of today's time)
    """
    # Create today's scheduled time
    scheduled_today = now.replace(
        hour=schedule.hour or 0,
        minute=schedule.minute or 0,
        second=0,
        microsecond=0,
    )

    # Define the window: [scheduled_time, scheduled_time + grace_period]
    window_start = scheduled_today
    window_end = scheduled_today + grace_period

    # Are we in the window?
    in_window = window_start <= now <= window_end

    if not in_window:
        return False

    # Check if we already ran within this window
    if last_run is not None:
        # If last_run is after the window start, we already ran
        if last_run >= window_start:
            return False

    return True


def _should_run_weekly(
    schedule: ParsedSchedule,
    last_run: datetime | None,
    now: datetime,
    grace_period: timedelta,
) -> bool:
    """Check if a weekly schedule should run.

    For weekly schedules, we run if:
    1. Today is the correct day of the week
    2. We're within the grace period window of the scheduled time
    3. We haven't already run this week
    """
    if schedule.day_of_week is None:
        return False

    target_weekday = DAYS_OF_WEEK.get(schedule.day_of_week.lower())
    if target_weekday is None:
        logger.warning("Invalid day of week", day=schedule.day_of_week)
        return False

    # Check if today is the correct day
    if now.weekday() != target_weekday:
        return False

    # Use the daily logic for time checking
    return _should_run_daily(schedule, last_run, now, grace_period)


def _should_run_once(
    schedule: ParsedSchedule,
    last_run: datetime | None,
    now: datetime,
    grace_period: timedelta,
) -> bool:
    """Check if a one-time schedule should run.

    For one-time schedules, we run if:
    1. We haven't run yet
    2. The scheduled time has arrived (within grace period)
    """
    if last_run is not None:
        return False  # Already ran

    if schedule.run_at is None:
        return False

    run_at = schedule.run_at
    if run_at.tzinfo is None:
        run_at = run_at.replace(tzinfo=timezone.utc)

    # Should run if we're within the grace period window
    window_start = run_at
    window_end = run_at + grace_period

    return window_start <= now <= window_end


# =============================================================================
# Next Run Calculation
# =============================================================================


def get_next_run(
    schedule: ParsedSchedule,
    from_time: datetime | None = None,
    timezone_str: str = "UTC",
) -> datetime | None:
    """Calculate when this schedule will next trigger.

    Args:
        schedule: The parsed schedule.
        from_time: Calculate from this time (defaults to now).
        timezone_str: The timezone for schedule interpretation (e.g., "Asia/Singapore").

    Returns:
        The next datetime when this schedule will trigger (in UTC),
        or None if the schedule is a one-time schedule that has passed.

    Examples:
        >>> schedule = parse_schedule("every day at 21:00")
        >>> get_next_run(schedule)  # At 10:00
        datetime(2024, 1, 1, 21, 0, 0)

        >>> get_next_run(schedule)  # At 22:00
        datetime(2024, 1, 2, 21, 0, 0)  # Next day
    """
    if from_time is None:
        from_time = _get_current_time()

    # Ensure timezone-aware
    if from_time.tzinfo is None:
        from_time = from_time.replace(tzinfo=timezone.utc)

    # Convert to target timezone for schedule evaluation
    try:
        tz = ZoneInfo(timezone_str)
    except Exception:
        logger.warning("Invalid timezone, using UTC", timezone=timezone_str)
        tz = ZoneInfo("UTC")

    from_time_in_tz = from_time.astimezone(tz)

    if schedule.type == "interval":
        return _get_next_interval(schedule, from_time)
    elif schedule.type == "daily":
        result = _get_next_daily(schedule, from_time_in_tz)
        # Convert back to UTC for consistent storage
        return result.astimezone(timezone.utc) if result else None
    elif schedule.type == "weekly":
        result = _get_next_weekly(schedule, from_time_in_tz)
        # Convert back to UTC for consistent storage
        return result.astimezone(timezone.utc) if result else None
    elif schedule.type == "once":
        return _get_next_once(schedule, from_time)
    else:
        return None


def _get_next_interval(schedule: ParsedSchedule, from_time: datetime) -> datetime:
    """Get next run time for an interval schedule.

    For interval schedules, the next run is always from_time + interval.
    """
    interval = timedelta(minutes=schedule.interval_minutes or 0)
    return from_time + interval


def _get_next_daily(schedule: ParsedSchedule, from_time: datetime) -> datetime:
    """Get next run time for a daily schedule."""
    # Create today's scheduled time
    scheduled = from_time.replace(
        hour=schedule.hour or 0,
        minute=schedule.minute or 0,
        second=0,
        microsecond=0,
    )

    # If this time has passed today, schedule for tomorrow
    if scheduled <= from_time:
        scheduled += timedelta(days=1)

    return scheduled


def _get_next_weekly(schedule: ParsedSchedule, from_time: datetime) -> datetime:
    """Get next run time for a weekly schedule."""
    if schedule.day_of_week is None:
        raise ValueError("Weekly schedule requires day_of_week")

    target_weekday = DAYS_OF_WEEK.get(schedule.day_of_week.lower())
    if target_weekday is None:
        raise ValueError(f"Invalid day of week: {schedule.day_of_week}")

    # Create this week's scheduled time on the target day
    days_ahead = target_weekday - from_time.weekday()

    if days_ahead < 0:
        days_ahead += 7  # Next week

    scheduled = from_time.replace(
        hour=schedule.hour or 0,
        minute=schedule.minute or 0,
        second=0,
        microsecond=0,
    ) + timedelta(days=days_ahead)

    # If this exact time has passed, schedule for next week
    if scheduled <= from_time:
        scheduled += timedelta(weeks=1)

    return scheduled


def _get_next_once(
    schedule: ParsedSchedule,
    from_time: datetime,
) -> datetime | None:
    """Get next run time for a one-time schedule.

    Returns None if the scheduled time has already passed.
    """
    if schedule.run_at is None:
        return None

    run_at = schedule.run_at
    if run_at.tzinfo is None:
        run_at = run_at.replace(tzinfo=timezone.utc)

    # Return None if the time has passed
    if run_at <= from_time:
        return None

    return run_at


# =============================================================================
# Human-Readable Formatting
# =============================================================================


def format_schedule_human(schedule: ParsedSchedule) -> str:
    """Format a schedule for human display.

    Args:
        schedule: The parsed schedule to format.

    Returns:
        Human-readable schedule string.

    Examples:
        >>> format_schedule_human(parse_schedule("every day at 21:00"))
        "Daily at 9:00 PM"

        >>> format_schedule_human(parse_schedule("every monday at 8:00"))
        "Every Monday at 8:00 AM"

        >>> format_schedule_human(parse_schedule("every 30 minutes"))
        "Every 30 minutes"

        >>> format_schedule_human(parse_schedule("every hour"))
        "Every hour"
    """
    if schedule.type == "daily":
        time_str = _format_time_12h(schedule.hour or 0, schedule.minute or 0)
        return f"Daily at {time_str}"

    elif schedule.type == "weekly":
        day = (schedule.day_of_week or "").capitalize()
        time_str = _format_time_12h(schedule.hour or 0, schedule.minute or 0)
        return f"Every {day} at {time_str}"

    elif schedule.type == "interval":
        minutes = schedule.interval_minutes or 0

        if minutes < 60:
            if minutes == 1:
                return "Every minute"
            return f"Every {minutes} minutes"

        hours = minutes // 60
        remaining_minutes = minutes % 60

        if remaining_minutes == 0:
            if hours == 1:
                return "Every hour"
            elif hours == 24:
                return "Every day"
            elif hours == 168:
                return "Every week"
            return f"Every {hours} hours"
        else:
            return f"Every {hours}h {remaining_minutes}m"

    elif schedule.type == "once":
        if schedule.run_at:
            # Format the datetime nicely
            run_at = schedule.run_at
            time_str = _format_time_12h(run_at.hour, run_at.minute)
            date_str = run_at.strftime("%b %d, %Y")
            return f"Once at {time_str} on {date_str}"
        return "Once (time not set)"

    return schedule.original or "Unknown schedule"


def _format_time_12h(hour: int, minute: int) -> str:
    """Format a time in 12-hour format.

    Args:
        hour: Hour in 24-hour format (0-23).
        minute: Minute (0-59).

    Returns:
        Time string like "9:00 AM" or "9:30 PM".
    """
    period = "AM" if hour < 12 else "PM"
    display_hour = hour % 12
    if display_hour == 0:
        display_hour = 12

    if minute == 0:
        return f"{display_hour}:00 {period}"
    else:
        return f"{display_hour}:{minute:02d} {period}"


# =============================================================================
# Convenience Functions for Integration
# =============================================================================


def parse_and_check(
    schedule_str: str,
    last_run: datetime | None,
    now: datetime | None = None,
) -> tuple[ParsedSchedule, bool]:
    """Parse a schedule string and check if it should run now.

    This is a convenience function that combines parse_schedule and should_run_now.

    Args:
        schedule_str: The natural language schedule string.
        last_run: When the behavior last ran, or None if never.
        now: Current time (defaults to UTC now).

    Returns:
        Tuple of (parsed_schedule, should_run_now).

    Raises:
        ValueError: If the schedule string cannot be parsed.
    """
    schedule = parse_schedule(schedule_str)
    should_run = should_run_now(schedule, last_run, now)
    return (schedule, should_run)


def get_schedule_info(schedule_str: str) -> dict:
    """Get comprehensive information about a schedule.

    This is useful for debugging and displaying schedule information.

    Args:
        schedule_str: The natural language schedule string.

    Returns:
        Dictionary with schedule information:
        - type: Schedule type
        - human_readable: Human-friendly description
        - next_run: Next run time (ISO format) or None
        - parsed: The ParsedSchedule object details
    """
    try:
        schedule = parse_schedule(schedule_str)
        next_run = get_next_run(schedule)

        return {
            "type": schedule.type,
            "human_readable": format_schedule_human(schedule),
            "next_run": next_run.isoformat() if next_run else None,
            "parsed": {
                "hour": schedule.hour,
                "minute": schedule.minute,
                "day_of_week": schedule.day_of_week,
                "interval_minutes": schedule.interval_minutes,
                "run_at": schedule.run_at.isoformat() if schedule.run_at else None,
            },
            "error": None,
        }
    except ValueError as e:
        return {
            "type": None,
            "human_readable": None,
            "next_run": None,
            "parsed": None,
            "error": str(e),
        }
