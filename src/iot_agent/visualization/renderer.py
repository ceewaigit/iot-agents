"""Apple Watch Health-style visualization renderer.

This module renders beautiful, dark-themed visualizations in Apple Watch Health style.
The LLM specifies WHAT to visualize (semantic parameters), and this middleware
handles HOW to render it beautifully.

Supported component types:
- gauge: Circular ring gauge with value, label, and color-coded status
- metric: Simple metric card with large value display
- sparkline: Mini trend line chart with Y-axis labels, X-axis time labels, gridlines, and range display
- bar: Horizontal or vertical bar chart
- status: Status indicator with icon and color
- card: Information card with title and content

All components use Apple-style dark theme with:
- Pure black background (#000000)
- Rounded cards and elements
- SF Pro-inspired typography
- Gradient ring gauges
- Color-coded values (green=good, yellow=caution, red=bad)
"""

import io
import base64
import math
from dataclasses import dataclass, field
from typing import Any, Literal, Optional
from datetime import datetime

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server use
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Circle, Wedge
from matplotlib.collections import PatchCollection
import numpy as np

# Apple Watch Health-inspired color palette
APPLE_COLORS = {
    # Status colors
    "good": "#30D158",      # Apple Green
    "caution": "#FFD60A",   # Apple Yellow
    "warning": "#FF9F0A",   # Apple Orange
    "bad": "#FF453A",       # Apple Red

    # Ring colors
    "ring_red": "#FA114F",      # Activity Move ring
    "ring_green": "#92E82A",    # Activity Exercise ring
    "ring_blue": "#00C7FC",     # Activity Stand ring

    # Additional accent colors
    "blue": "#0A84FF",      # Apple Blue
    "cyan": "#64D2FF",
    "purple": "#BF5AF2",
    "pink": "#FF375F",
    "teal": "#6AC4DC",
    "indigo": "#5E5CE6",
    "orange": "#FF9F0A",

    # Background and surface colors
    "background": "#000000",
    "surface": "#1C1C1E",
    "surface_elevated": "#2C2C2E",
    "surface_hover": "#3A3A3C",

    # Text colors
    "text_primary": "#FFFFFF",
    "text_secondary": "#8E8E93",
    "text_tertiary": "#636366",
}

# Sensor-specific color mappings
SENSOR_COLORS = {
    "temperature": APPLE_COLORS["ring_red"],
    "humidity": APPLE_COLORS["ring_blue"],
    "pressure": APPLE_COLORS["purple"],
    "light": APPLE_COLORS["caution"],
    "audio_level": APPLE_COLORS["ring_green"],
    "noise": APPLE_COLORS["ring_green"],
    "co2": APPLE_COLORS["teal"],
    "air_quality": APPLE_COLORS["good"],
    "uv_index": APPLE_COLORS["pink"],
    "motion": APPLE_COLORS["orange"],
    "default": APPLE_COLORS["cyan"],
}

# Default thresholds for determining good/caution/bad status
DEFAULT_THRESHOLDS = {
    "temperature": {"good": (18, 26), "caution": (10, 32)},
    "humidity": {"good": (40, 60), "caution": (30, 70)},
    "pressure": {"good": (1000, 1025), "caution": (990, 1035)},
    "light": {"good": (300, 500), "caution": (100, 1000)},
    "audio_level": {"good": (0, 50), "caution": (50, 70)},
    "noise": {"good": (0, 50), "caution": (50, 70)},
    "co2": {"good": (0, 800), "caution": (800, 1200)},
    "air_quality": {"good": (0, 50), "caution": (50, 100)},
}


def get_status_from_value(value: float, thresholds: dict = None, sensor_type: str = None) -> str:
    """Determine status (good/caution/bad) from value using thresholds."""
    if thresholds is None and sensor_type:
        thresholds = DEFAULT_THRESHOLDS.get(sensor_type, {})

    if not thresholds:
        return "normal"

    good_range = thresholds.get("good", (None, None))
    caution_range = thresholds.get("caution", (None, None))

    if good_range[0] is not None and good_range[1] is not None:
        if good_range[0] <= value <= good_range[1]:
            return "good"

    if caution_range[0] is not None and caution_range[1] is not None:
        if caution_range[0] <= value <= caution_range[1]:
            return "caution"

    return "bad"


def get_status_color(status: str) -> str:
    """Get color for a status string."""
    return {
        "good": APPLE_COLORS["good"],
        "optimal": APPLE_COLORS["good"],
        "normal": APPLE_COLORS["text_primary"],
        "caution": APPLE_COLORS["caution"],
        "warning": APPLE_COLORS["warning"],
        "bad": APPLE_COLORS["bad"],
        "critical": APPLE_COLORS["bad"],
    }.get(status, APPLE_COLORS["text_primary"])


def get_sensor_color(sensor_type: str) -> str:
    """Get the primary color for a sensor type."""
    return SENSOR_COLORS.get(sensor_type.lower(), SENSOR_COLORS["default"])


@dataclass
class Component:
    """Base class for visualization components."""
    type: str

    def render(self, ax: plt.Axes, x: float, y: float, width: float, height: float):
        """Render the component on the given axes."""
        raise NotImplementedError


@dataclass
class GaugeComponent(Component):
    """Circular ring gauge component."""
    type: str = "gauge"
    value: float = 0
    label: str = ""
    unit: str = ""
    min_val: float = 0
    max_val: float = 100
    color: str = None
    status: str = None
    thresholds: dict = None
    sensor_type: str = None

    def render(self, ax: plt.Axes, x: float, y: float, width: float, height: float):
        """Render a circular ring gauge."""
        # Calculate center and radius
        cx = x + width / 2
        cy = y + height / 2
        radius = min(width, height) * 0.35
        ring_width = radius * 0.18

        # Calculate percentage
        pct = (self.value - self.min_val) / (self.max_val - self.min_val)
        pct = max(0, min(1, pct))

        # Determine color
        if self.status:
            color = get_status_color(self.status)
        elif self.color:
            color = self.color
        elif self.sensor_type:
            # Auto-determine status and color from value
            status = get_status_from_value(self.value, self.thresholds, self.sensor_type)
            color = get_status_color(status) if status != "normal" else get_sensor_color(self.sensor_type)
        else:
            color = APPLE_COLORS["cyan"]

        # Draw background ring
        bg_ring = Wedge(
            (cx, cy), radius, 0, 360,
            width=ring_width,
            facecolor=APPLE_COLORS["surface_hover"],
            edgecolor="none"
        )
        ax.add_patch(bg_ring)

        # Draw progress ring (starting from top, going clockwise)
        if pct > 0:
            # Convert to degrees (0 = top, going clockwise)
            start_angle = 90
            end_angle = 90 - (pct * 360)

            progress_ring = Wedge(
                (cx, cy), radius, end_angle, start_angle,
                width=ring_width,
                facecolor=color,
                edgecolor="none"
            )
            ax.add_patch(progress_ring)

        # Calculate font sizes based on figure dimensions (more consistent sizing)
        # Use absolute sizes that scale with the cell dimensions
        value_fontsize = max(8, min(24, width * 5))  # Clamp between 8 and 24
        unit_fontsize = max(6, min(12, width * 2))
        label_fontsize = max(7, min(14, width * 2.5))

        # Draw value text
        value_str = f"{self.value:.1f}" if isinstance(self.value, float) else str(self.value)
        ax.text(
            cx, cy + radius * 0.1,
            value_str,
            fontsize=value_fontsize,
            fontweight='bold',
            color=color,
            ha='center', va='center',
            fontfamily='sans-serif'
        )

        # Draw unit text
        if self.unit:
            ax.text(
                cx, cy - radius * 0.2,
                self.unit,
                fontsize=unit_fontsize,
                color=APPLE_COLORS["text_secondary"],
                ha='center', va='center',
                fontfamily='sans-serif'
            )

        # Draw label below the ring
        if self.label:
            ax.text(
                cx, y + height * 0.08,
                self.label,
                fontsize=label_fontsize,
                fontweight='semibold',
                color=APPLE_COLORS["text_primary"],
                ha='center', va='bottom',
                fontfamily='sans-serif'
            )


@dataclass
class MetricComponent(Component):
    """Simple metric card with large value display."""
    type: str = "metric"
    value: float = 0
    label: str = ""
    unit: str = ""
    color: str = None
    status: str = None
    sensor_type: str = None

    def render(self, ax: plt.Axes, x: float, y: float, width: float, height: float):
        """Render a metric card."""
        # Draw card background
        card = FancyBboxPatch(
            (x + width * 0.05, y + height * 0.05),
            width * 0.9, height * 0.9,
            boxstyle="round,rounding_size=0.1",
            facecolor=APPLE_COLORS["surface"],
            edgecolor="none"
        )
        ax.add_patch(card)

        # Determine color
        if self.status:
            color = get_status_color(self.status)
        elif self.color:
            color = self.color
        elif self.sensor_type:
            color = get_sensor_color(self.sensor_type)
        else:
            color = APPLE_COLORS["text_primary"]

        # Calculate font sizes
        value_fontsize = max(10, min(28, width * 6))
        label_fontsize = max(7, min(12, width * 2.5))

        # Draw value
        cx = x + width / 2
        cy = y + height / 2

        value_str = f"{self.value:.1f}" if isinstance(self.value, float) else str(self.value)
        unit_str = f" {self.unit}" if self.unit else ""

        ax.text(
            cx, cy + height * 0.1,
            f"{value_str}{unit_str}",
            fontsize=value_fontsize,
            fontweight='bold',
            color=color,
            ha='center', va='center',
            fontfamily='sans-serif'
        )

        # Draw label
        if self.label:
            ax.text(
                cx, cy - height * 0.2,
                self.label,
                fontsize=label_fontsize,
                color=APPLE_COLORS["text_secondary"],
                ha='center', va='center',
                fontfamily='sans-serif'
            )


@dataclass
class SparklineComponent(Component):
    """Mini trend line chart with axis labels and gridlines."""
    type: str = "sparkline"
    values: list = field(default_factory=list)
    label: str = ""
    unit: str = ""
    color: str = None
    sensor_type: str = None
    show_endpoints: bool = True
    timestamps: list = None  # Optional list of timestamp strings or datetime objects
    show_gridlines: bool = True
    num_y_ticks: int = 3  # Number of Y-axis tick marks (min, mid, max)

    def render(self, ax: plt.Axes, x: float, y: float, width: float, height: float):
        """Render a sparkline chart with proper axis labels and gridlines."""
        if not self.values or len(self.values) < 2:
            return

        # Draw card background
        card = FancyBboxPatch(
            (x + width * 0.05, y + height * 0.05),
            width * 0.9, height * 0.9,
            boxstyle="round,rounding_size=0.1",
            facecolor=APPLE_COLORS["surface"],
            edgecolor="none"
        )
        ax.add_patch(card)

        # Determine color
        color = self.color or (get_sensor_color(self.sensor_type) if self.sensor_type else APPLE_COLORS["cyan"])

        # Calculate font sizes based on component dimensions
        label_fontsize = max(7, min(12, width * 2.5))
        value_fontsize = max(9, min(16, width * 3.5))
        axis_fontsize = max(5, min(8, width * 1.5))
        current_value_fontsize = max(10, min(18, width * 4))

        # Calculate sparkline coordinates with space for axis labels
        left_padding = 0.22  # More space on left for Y-axis labels
        right_padding = 0.08
        bottom_padding = 0.22  # Space for X-axis labels
        top_padding = 0.25  # Space for label and current value

        chart_x = x + width * left_padding
        chart_y = y + height * bottom_padding
        chart_width = width * (1 - left_padding - right_padding)
        chart_height = height * (1 - bottom_padding - top_padding)

        # Calculate value range with a small padding to avoid edge clipping
        min_val = min(self.values)
        max_val = max(self.values)
        value_range = max_val - min_val if max_val != min_val else 1
        # Add 5% padding to range for visual clarity
        padding_val = value_range * 0.05
        display_min = min_val - padding_val
        display_max = max_val + padding_val
        display_range = display_max - display_min

        xs = np.linspace(chart_x, chart_x + chart_width, len(self.values))
        ys = [chart_y + ((v - display_min) / display_range) * chart_height for v in self.values]

        # Draw horizontal gridlines
        if self.show_gridlines:
            for i in range(self.num_y_ticks):
                grid_frac = i / (self.num_y_ticks - 1) if self.num_y_ticks > 1 else 0.5
                grid_y = chart_y + grid_frac * chart_height
                ax.plot(
                    [chart_x, chart_x + chart_width],
                    [grid_y, grid_y],
                    color=APPLE_COLORS["surface_hover"],
                    linewidth=0.5,
                    linestyle='--',
                    alpha=0.6,
                    zorder=1
                )

        # Draw the line
        ax.plot(xs, ys, color=color, linewidth=2, solid_capstyle='round', zorder=3)

        # Draw filled area under the line
        ax.fill_between(xs, [chart_y] * len(xs), ys, color=color, alpha=0.15, zorder=2)

        # Draw endpoints
        if self.show_endpoints:
            ax.scatter([xs[0], xs[-1]], [ys[0], ys[-1]], color=color, s=25, zorder=5)

        # Highlight the latest point more prominently
        ax.scatter([xs[-1]], [ys[-1]], color=color, s=50, zorder=6, edgecolors='white', linewidths=1)

        # Draw Y-axis labels (min, mid, max values)
        y_label_x = x + width * 0.08
        for i in range(self.num_y_ticks):
            tick_frac = i / (self.num_y_ticks - 1) if self.num_y_ticks > 1 else 0.5
            tick_val = min_val + tick_frac * value_range
            tick_y = chart_y + ((tick_val - display_min) / display_range) * chart_height

            # Format value appropriately
            if abs(tick_val) >= 1000:
                val_str = f"{tick_val:.0f}"
            elif abs(tick_val) >= 100:
                val_str = f"{tick_val:.0f}"
            elif abs(tick_val) >= 10:
                val_str = f"{tick_val:.1f}"
            else:
                val_str = f"{tick_val:.1f}"

            ax.text(
                y_label_x, tick_y,
                val_str,
                fontsize=axis_fontsize,
                color=APPLE_COLORS["text_tertiary"],
                ha='right', va='center',
                fontfamily='sans-serif'
            )

            # Draw small tick mark
            ax.plot(
                [chart_x - width * 0.01, chart_x],
                [tick_y, tick_y],
                color=APPLE_COLORS["text_tertiary"],
                linewidth=0.5
            )

        # Draw X-axis labels (timestamps or start/end)
        x_label_y = y + height * 0.12
        if self.timestamps and len(self.timestamps) >= 2:
            # Format timestamps for display
            start_ts = self._format_timestamp(self.timestamps[0])
            end_ts = self._format_timestamp(self.timestamps[-1])
        else:
            start_ts = "start"
            end_ts = "now"

        # Start label
        ax.text(
            chart_x, x_label_y,
            start_ts,
            fontsize=axis_fontsize,
            color=APPLE_COLORS["text_tertiary"],
            ha='left', va='top',
            fontfamily='sans-serif'
        )

        # End label
        ax.text(
            chart_x + chart_width, x_label_y,
            end_ts,
            fontsize=axis_fontsize,
            color=APPLE_COLORS["text_tertiary"],
            ha='right', va='top',
            fontfamily='sans-serif'
        )

        # Draw label at top
        if self.label:
            ax.text(
                x + width / 2, y + height * 0.92,
                self.label,
                fontsize=label_fontsize,
                fontweight='semibold',
                color=APPLE_COLORS["text_primary"],
                ha='center', va='center',
                fontfamily='sans-serif'
            )

        # Draw current value prominently below label with unit
        current_val = self.values[-1]
        current_str = f"{current_val:.1f}" if isinstance(current_val, float) else str(current_val)
        if self.unit:
            current_str += f" {self.unit}"

        ax.text(
            x + width / 2, y + height * 0.82,
            current_str,
            fontsize=current_value_fontsize,
            fontweight='bold',
            color=color,
            ha='center', va='center',
            fontfamily='sans-serif'
        )

        # Draw range indicator below chart (min-max range)
        range_str = f"Range: {min_val:.1f} - {max_val:.1f}"
        if self.unit:
            range_str += f" {self.unit}"
        ax.text(
            x + width / 2, y + height * 0.05,
            range_str,
            fontsize=max(5, min(7, width * 1.2)),
            color=APPLE_COLORS["text_tertiary"],
            ha='center', va='bottom',
            fontfamily='sans-serif'
        )

    def _format_timestamp(self, ts) -> str:
        """Format a timestamp for display on the X-axis."""
        if ts is None:
            return ""

        # Handle datetime objects
        if isinstance(ts, datetime):
            return ts.strftime("%H:%M")

        # Handle string timestamps
        if isinstance(ts, str):
            try:
                # Try to parse ISO format
                dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                return dt.strftime("%H:%M")
            except (ValueError, AttributeError):
                # Return truncated string if parsing fails
                return ts[:5] if len(ts) > 5 else ts

        # Handle numeric timestamps (Unix time)
        if isinstance(ts, (int, float)):
            try:
                dt = datetime.fromtimestamp(ts)
                return dt.strftime("%H:%M")
            except (ValueError, OSError):
                return str(ts)[:5]

        return str(ts)[:5] if len(str(ts)) > 5 else str(ts)


@dataclass
class BarComponent(Component):
    """Horizontal or vertical bar chart."""
    type: str = "bar"
    values: list = field(default_factory=list)  # List of {"label": str, "value": float}
    orientation: str = "vertical"  # "vertical" or "horizontal"
    colors: list = None
    show_values: bool = True

    def render(self, ax: plt.Axes, x: float, y: float, width: float, height: float):
        """Render a bar chart."""
        if not self.values:
            return

        # Draw card background
        card = FancyBboxPatch(
            (x + width * 0.05, y + height * 0.05),
            width * 0.9, height * 0.9,
            boxstyle="round,rounding_size=0.1",
            facecolor=APPLE_COLORS["surface"],
            edgecolor="none"
        )
        ax.add_patch(card)

        # Calculate font sizes
        label_fontsize = max(7, min(11, width * 2))
        value_fontsize = max(8, min(14, width * 3))

        n_bars = len(self.values)
        padding = 0.15
        chart_x = x + width * padding
        chart_y = y + height * 0.2
        chart_width = width * (1 - 2 * padding)
        chart_height = height * 0.55

        # Default colors
        default_colors = [
            APPLE_COLORS["ring_red"],
            APPLE_COLORS["ring_blue"],
            APPLE_COLORS["ring_green"],
            APPLE_COLORS["purple"],
            APPLE_COLORS["orange"],
            APPLE_COLORS["pink"],
            APPLE_COLORS["teal"],
        ]
        colors = self.colors or default_colors

        # Get max value for scaling
        max_val = max(item.get("value", 0) for item in self.values)
        if max_val == 0:
            max_val = 1

        if self.orientation == "vertical":
            bar_width = chart_width / (n_bars * 1.5)
            spacing = chart_width / n_bars

            for i, item in enumerate(self.values):
                label = item.get("label", "")
                value = item.get("value", 0)
                color = colors[i % len(colors)]

                bar_height = (value / max_val) * chart_height
                bar_x = chart_x + i * spacing + spacing * 0.25
                bar_y = chart_y

                # Draw bar
                bar = FancyBboxPatch(
                    (bar_x, bar_y),
                    bar_width, bar_height,
                    boxstyle="round,rounding_size=0.02",
                    facecolor=color,
                    edgecolor="none"
                )
                ax.add_patch(bar)

                # Draw label below bar
                ax.text(
                    bar_x + bar_width / 2, chart_y - height * 0.05,
                    label,
                    fontsize=label_fontsize,
                    color=APPLE_COLORS["text_secondary"],
                    ha='center', va='top',
                    fontfamily='sans-serif',
                    rotation=45 if len(label) > 8 else 0
                )

                # Draw value above bar
                if self.show_values:
                    val_str = f"{value:.1f}" if isinstance(value, float) else str(value)
                    ax.text(
                        bar_x + bar_width / 2, bar_y + bar_height + height * 0.03,
                        val_str,
                        fontsize=value_fontsize,
                        fontweight='bold',
                        color=color,
                        ha='center', va='bottom',
                        fontfamily='sans-serif'
                    )


@dataclass
class StatusComponent(Component):
    """Status indicator with color and optional icon."""
    type: str = "status"
    status: str = "normal"  # good, caution, bad, normal
    label: str = ""
    message: str = ""

    def render(self, ax: plt.Axes, x: float, y: float, width: float, height: float):
        """Render a status indicator."""
        # Draw card background
        card = FancyBboxPatch(
            (x + width * 0.05, y + height * 0.05),
            width * 0.9, height * 0.9,
            boxstyle="round,rounding_size=0.1",
            facecolor=APPLE_COLORS["surface"],
            edgecolor="none"
        )
        ax.add_patch(card)

        # Calculate font sizes
        label_fontsize = max(9, min(14, width * 3))
        message_fontsize = max(7, min(11, width * 2))

        color = get_status_color(self.status)

        # Draw status dot
        dot_radius = min(width, height) * 0.08
        cx = x + width * 0.15
        cy = y + height / 2
        dot = Circle((cx, cy), dot_radius, facecolor=color, edgecolor="none")
        ax.add_patch(dot)

        # Draw label
        if self.label:
            ax.text(
                x + width * 0.28, cy + height * 0.12,
                self.label,
                fontsize=label_fontsize,
                fontweight='semibold',
                color=APPLE_COLORS["text_primary"],
                ha='left', va='center',
                fontfamily='sans-serif'
            )

        # Draw message
        if self.message:
            ax.text(
                x + width * 0.28, cy - height * 0.1,
                self.message,
                fontsize=message_fontsize,
                color=APPLE_COLORS["text_secondary"],
                ha='left', va='center',
                fontfamily='sans-serif'
            )


@dataclass
class CardComponent(Component):
    """Information card with title and content."""
    type: str = "card"
    title: str = ""
    content: str = ""
    color: str = None

    def render(self, ax: plt.Axes, x: float, y: float, width: float, height: float):
        """Render an information card."""
        # Draw card background
        card = FancyBboxPatch(
            (x + width * 0.05, y + height * 0.05),
            width * 0.9, height * 0.9,
            boxstyle="round,rounding_size=0.1",
            facecolor=APPLE_COLORS["surface"],
            edgecolor="none"
        )
        ax.add_patch(card)

        # Calculate font sizes
        title_fontsize = max(9, min(14, width * 3))
        content_fontsize = max(7, min(11, width * 2.5))

        color = self.color or APPLE_COLORS["text_primary"]

        # Draw title
        if self.title:
            ax.text(
                x + width / 2, y + height * 0.75,
                self.title,
                fontsize=title_fontsize,
                fontweight='semibold',
                color=color,
                ha='center', va='center',
                fontfamily='sans-serif'
            )

        # Draw content
        if self.content:
            ax.text(
                x + width / 2, y + height * 0.4,
                self.content,
                fontsize=content_fontsize,
                color=APPLE_COLORS["text_secondary"],
                ha='center', va='center',
                fontfamily='sans-serif',
                wrap=True
            )


def create_component(spec: dict) -> Component:
    """Create a component from a specification dictionary."""
    comp_type = spec.get("type", "metric")

    if comp_type == "gauge":
        return GaugeComponent(
            value=spec.get("value", 0),
            label=spec.get("label", ""),
            unit=spec.get("unit", ""),
            min_val=spec.get("min", 0),
            max_val=spec.get("max", 100),
            color=spec.get("color"),
            status=spec.get("status"),
            thresholds=spec.get("thresholds"),
            sensor_type=spec.get("sensor_type"),
        )
    elif comp_type == "metric":
        return MetricComponent(
            value=spec.get("value", 0),
            label=spec.get("label", ""),
            unit=spec.get("unit", ""),
            color=spec.get("color"),
            status=spec.get("status"),
            sensor_type=spec.get("sensor_type"),
        )
    elif comp_type == "sparkline":
        return SparklineComponent(
            values=spec.get("values", []),
            label=spec.get("label", ""),
            unit=spec.get("unit", ""),
            color=spec.get("color"),
            sensor_type=spec.get("sensor_type"),
            show_endpoints=spec.get("show_endpoints", True),
            timestamps=spec.get("timestamps"),
            show_gridlines=spec.get("show_gridlines", True),
            num_y_ticks=spec.get("num_y_ticks", 3),
        )
    elif comp_type == "bar":
        return BarComponent(
            values=spec.get("values", []),
            orientation=spec.get("orientation", "vertical"),
            colors=spec.get("colors"),
            show_values=spec.get("show_values", True),
        )
    elif comp_type == "status":
        return StatusComponent(
            status=spec.get("status", "normal"),
            label=spec.get("label", ""),
            message=spec.get("message", ""),
        )
    elif comp_type == "card":
        return CardComponent(
            title=spec.get("title", ""),
            content=spec.get("content", ""),
            color=spec.get("color"),
        )
    else:
        # Default to metric
        return MetricComponent(
            value=spec.get("value", 0),
            label=spec.get("label", ""),
            unit=spec.get("unit", ""),
        )


def calculate_layout(
    n_components: int,
    layout: str = "grid",
    aspect_ratio: float = 16/9
) -> tuple[int, int, float, float]:
    """Calculate grid dimensions and figure size for layout.

    Returns:
        Tuple of (rows, cols, fig_width, fig_height)
    """
    if layout == "row":
        rows, cols = 1, n_components
    elif layout == "column":
        rows, cols = n_components, 1
    elif layout == "dashboard":
        # Dashboard layout: larger gauges on top, smaller elements below
        if n_components <= 2:
            rows, cols = 1, n_components
        elif n_components <= 4:
            rows, cols = 2, 2
        elif n_components <= 6:
            rows, cols = 2, 3
        else:
            rows = (n_components + 2) // 3
            cols = 3
    else:  # grid
        if n_components == 1:
            rows, cols = 1, 1
        elif n_components == 2:
            rows, cols = 1, 2
        elif n_components <= 4:
            rows, cols = 2, 2
        elif n_components <= 6:
            rows, cols = 2, 3
        elif n_components <= 9:
            rows, cols = 3, 3
        else:
            cols = 4
            rows = (n_components + cols - 1) // cols

    # Calculate figure size
    base_size = 3  # Base size per cell
    fig_width = cols * base_size
    fig_height = rows * base_size

    # Adjust for aspect ratio constraints
    max_width = 12
    max_height = 10

    if fig_width > max_width:
        scale = max_width / fig_width
        fig_width = max_width
        fig_height *= scale

    if fig_height > max_height:
        scale = max_height / fig_height
        fig_height = max_height
        fig_width *= scale

    return rows, cols, fig_width, fig_height


def render_visualization(
    components: list[dict],
    layout: str = "grid",
    title: str = None,
    subtitle: str = None,
    theme: str = "dark",  # Always dark, but keep param for compatibility
    dpi: int = 150,
) -> bytes:
    """Render a visualization from component specifications.

    Args:
        components: List of component specifications (dicts with type, value, etc.)
        layout: Layout mode - "grid", "row", "column", or "dashboard"
        title: Optional title for the visualization
        subtitle: Optional subtitle
        theme: Theme (always dark, parameter kept for compatibility)
        dpi: DPI for the output image

    Returns:
        PNG image data as bytes
    """
    if not components:
        raise ValueError("No components provided for visualization")

    n_components = len(components)
    rows, cols, fig_width, fig_height = calculate_layout(n_components, layout)

    # Add space for title if present
    title_height = 0.5 if title else 0
    subtitle_height = 0.3 if subtitle else 0
    total_height = fig_height + title_height + subtitle_height

    # Create figure with dark background
    fig, ax = plt.subplots(figsize=(fig_width, total_height), dpi=dpi)
    fig.patch.set_facecolor(APPLE_COLORS["background"])
    ax.set_facecolor(APPLE_COLORS["background"])

    # Remove axes
    ax.set_xlim(0, fig_width)
    ax.set_ylim(0, total_height)
    ax.axis('off')
    ax.set_aspect('equal')

    # Draw title
    if title:
        ax.text(
            fig_width / 2, total_height - title_height * 0.5,
            title,
            fontsize=16,
            fontweight='bold',
            color=APPLE_COLORS["text_primary"],
            ha='center', va='center',
            fontfamily='sans-serif'
        )

    # Draw subtitle
    if subtitle:
        ax.text(
            fig_width / 2, total_height - title_height - subtitle_height * 0.5,
            subtitle,
            fontsize=10,
            color=APPLE_COLORS["text_secondary"],
            ha='center', va='center',
            fontfamily='sans-serif'
        )

    # Calculate cell dimensions
    cell_width = fig_width / cols
    cell_height = fig_height / rows

    # Render each component
    for i, comp_spec in enumerate(components):
        row = i // cols
        col = i % cols

        # Calculate position (bottom-left corner of cell)
        x = col * cell_width
        y = fig_height - (row + 1) * cell_height  # Invert y for top-to-bottom layout

        # Create and render component
        component = create_component(comp_spec)
        component.render(ax, x, y, cell_width, cell_height)

    # Add timestamp footer
    timestamp = datetime.now().strftime("%H:%M:%S")
    ax.text(
        fig_width / 2, 0.1,
        f"Updated: {timestamp}",
        fontsize=8,
        color=APPLE_COLORS["text_tertiary"],
        ha='center', va='bottom',
        fontfamily='sans-serif'
    )

    # Save to bytes
    buf = io.BytesIO()
    plt.savefig(
        buf,
        format='png',
        dpi=dpi,
        bbox_inches='tight',
        facecolor=fig.get_facecolor(),
        edgecolor='none',
        pad_inches=0.2
    )
    plt.close(fig)

    buf.seek(0)
    return buf.read()


def render_visualization_base64(
    components: list[dict],
    layout: str = "grid",
    title: str = None,
    subtitle: str = None,
    theme: str = "dark",
    dpi: int = 150,
) -> str:
    """Render a visualization and return as base64-encoded PNG.

    Same parameters as render_visualization, but returns base64 string.
    """
    image_bytes = render_visualization(
        components=components,
        layout=layout,
        title=title,
        subtitle=subtitle,
        theme=theme,
        dpi=dpi,
    )
    return base64.b64encode(image_bytes).decode('utf-8')


async def create_visual(
    components: list[dict],
    layout: str = "grid",
    title: str = None,
    subtitle: str = None,
    theme: str = "dark",
) -> dict:
    """Create a beautiful Apple Watch-style visualization.

    This is the main entry point for the LLM to create visualizations.
    The LLM specifies WHAT to visualize (semantic parameters),
    and this function handles HOW to render it.

    Args:
        components: List of component specifications. Each component is a dict with:
            - type: "gauge", "metric", "sparkline", "bar", "status", or "card"

            For gauge:
                - value: Current value (required)
                - label: Display label
                - unit: Unit string (e.g., "°C", "%")
                - min: Minimum value (default 0)
                - max: Maximum value (default 100)
                - color: Override color
                - status: Force status (good/caution/bad)
                - sensor_type: Auto-detect color/thresholds

            For metric:
                - value: Current value (required)
                - label: Display label
                - unit: Unit string
                - color: Override color
                - status: Status for color
                - sensor_type: Auto-detect color

            For sparkline:
                - values: List of values for trend line (required)
                - label: Display label
                - unit: Unit string (e.g., "°C", "%") - shown with current value
                - color: Line color
                - sensor_type: Auto-detect color
                - timestamps: List of timestamps (ISO strings, datetime, or unix) for X-axis
                - show_gridlines: Show horizontal gridlines (default True)
                - num_y_ticks: Number of Y-axis tick marks (default 3: min, mid, max)
                - show_endpoints: Show dots at start/end points (default True)

            For bar:
                - values: List of {"label": str, "value": float} (required)
                - orientation: "vertical" or "horizontal"
                - colors: List of colors
                - show_values: Show value labels (default True)

            For status:
                - status: "good", "caution", "bad", "normal" (required)
                - label: Status label
                - message: Additional message

            For card:
                - title: Card title
                - content: Card content
                - color: Title color

        layout: Layout mode
            - "grid": Auto-arranged grid (default)
            - "row": Single horizontal row
            - "column": Single vertical column
            - "dashboard": Optimized dashboard layout

        title: Optional visualization title
        subtitle: Optional subtitle
        theme: Theme (always dark, kept for compatibility)

    Returns:
        Dict with:
            - success: True if rendering succeeded
            - image: Base64-encoded PNG image
            - format: "png"
            - components_rendered: Number of components
            - error: Error message if failed

    Example:
        result = await create_visual(
            components=[
                {"type": "gauge", "value": 30.76, "label": "Temperature", "unit": "°C", "min": 0, "max": 50, "sensor_type": "temperature"},
                {"type": "gauge", "value": 65, "label": "Humidity", "unit": "%", "sensor_type": "humidity"},
                {"type": "metric", "value": 1013, "label": "Pressure", "unit": "hPa"},
                {"type": "sparkline", "values": [20, 22, 25, 23, 30], "label": "Temp Trend", "unit": "°C",
                 "timestamps": ["2024-01-15T10:00", "2024-01-15T11:00", "2024-01-15T12:00", "2024-01-15T13:00", "2024-01-15T14:00"],
                 "sensor_type": "temperature"},
            ],
            layout="grid",
            title="Environment Summary"
        )
    """
    try:
        image_base64 = render_visualization_base64(
            components=components,
            layout=layout,
            title=title,
            subtitle=subtitle,
            theme=theme,
        )

        return {
            "success": True,
            "image": image_base64,
            "format": "png",
            "components_rendered": len(components),
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "components_rendered": 0,
        }
