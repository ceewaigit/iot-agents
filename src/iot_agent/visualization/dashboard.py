"""Apple Watch Health-style environment dashboard generator.

Creates modern, clean dashboards with:
- Dark background with rounded cards
- Circular gauges/ring charts for metrics
- Clean sans-serif fonts (SF Pro style)
- Color-coded values (green=good, yellow=caution, red=bad)
- Gradient fills
- Multiple sensor readings in a responsive grid layout
"""

import json
import webbrowser
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

# Color schemes inspired by Apple Watch Health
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

# Sensor-specific configurations
SENSOR_CONFIG = {
    "temperature": {
        "label": "Temperature",
        "unit": "°C",
        "icon": "thermometer",
        "color": APPLE_COLORS["ring_red"],
        "gradient": ["#FF453A", "#FF6961"],
        "thresholds": {"good": (18, 26), "caution": (10, 32), "bad": (None, None)},
        "range": (0, 50),
    },
    "humidity": {
        "label": "Humidity",
        "unit": "%",
        "icon": "droplet",
        "color": APPLE_COLORS["ring_blue"],
        "gradient": ["#00C7FC", "#64D2FF"],
        "thresholds": {"good": (40, 60), "caution": (30, 70), "bad": (None, None)},
        "range": (0, 100),
    },
    "pressure": {
        "label": "Pressure",
        "unit": "hPa",
        "icon": "gauge",
        "color": APPLE_COLORS["purple"],
        "gradient": ["#BF5AF2", "#DA8FFF"],
        "thresholds": {"good": (1000, 1025), "caution": (990, 1035), "bad": (None, None)},
        "range": (950, 1050),
    },
    "light": {
        "label": "Light",
        "unit": "lux",
        "icon": "sun",
        "color": APPLE_COLORS["caution"],
        "gradient": ["#FFD60A", "#FFEA80"],
        "thresholds": {"good": (300, 500), "caution": (100, 1000), "bad": (None, None)},
        "range": (0, 2000),
    },
    "audio_level": {
        "label": "Noise",
        "unit": "dB",
        "icon": "waveform",
        "color": APPLE_COLORS["ring_green"],
        "gradient": ["#92E82A", "#B8F56A"],
        "thresholds": {"good": (0, 50), "caution": (50, 70), "bad": (70, None)},
        "range": (0, 100),
    },
    "co2": {
        "label": "CO2",
        "unit": "ppm",
        "icon": "wind",
        "color": APPLE_COLORS["teal"],
        "gradient": ["#6AC4DC", "#9DDCEC"],
        "thresholds": {"good": (0, 800), "caution": (800, 1200), "bad": (1200, None)},
        "range": (300, 2000),
    },
    "air_quality": {
        "label": "Air Quality",
        "unit": "AQI",
        "icon": "leaf",
        "color": APPLE_COLORS["good"],
        "gradient": ["#30D158", "#6DE68A"],
        "thresholds": {"good": (0, 50), "caution": (50, 100), "bad": (100, None)},
        "range": (0, 300),
    },
    "uv_index": {
        "label": "UV Index",
        "unit": "",
        "icon": "sun.max",
        "color": APPLE_COLORS["pink"],
        "gradient": ["#FF375F", "#FF6B87"],
        "thresholds": {"good": (0, 3), "caution": (3, 6), "bad": (6, None)},
        "range": (0, 11),
    },
}


@dataclass
class SensorReading:
    """Represents a single sensor reading for the dashboard."""
    sensor_type: str
    value: float
    unit: str = ""
    label: str = ""
    status: str = "normal"
    interpretation: str = ""
    timestamp: str = ""

    def get_status_color(self) -> str:
        """Get the color based on status."""
        config = SENSOR_CONFIG.get(self.sensor_type, {})
        thresholds = config.get("thresholds", {})

        good_range = thresholds.get("good", (None, None))
        caution_range = thresholds.get("caution", (None, None))

        if good_range[0] is not None and good_range[1] is not None:
            if good_range[0] <= self.value <= good_range[1]:
                return APPLE_COLORS["good"]

        if caution_range[0] is not None and caution_range[1] is not None:
            if caution_range[0] <= self.value <= caution_range[1]:
                return APPLE_COLORS["caution"]

        # Check if value is outside caution range (bad)
        bad_range = thresholds.get("bad", (None, None))
        if bad_range[0] is not None and self.value >= bad_range[0]:
            return APPLE_COLORS["bad"]
        if bad_range[1] is not None and self.value <= bad_range[1]:
            return APPLE_COLORS["bad"]

        # Default to the sensor's primary color
        return config.get("color", APPLE_COLORS["text_primary"])


def get_value_percentage(sensor_type: str, value: float) -> float:
    """Convert sensor value to 0-100 percentage for ring display."""
    config = SENSOR_CONFIG.get(sensor_type, {})
    range_vals = config.get("range", (0, 100))
    min_val, max_val = range_vals

    percentage = ((value - min_val) / (max_val - min_val)) * 100
    return max(0, min(100, percentage))


def get_status_from_value(sensor_type: str, value: float) -> str:
    """Determine status (good/caution/bad) from sensor value."""
    config = SENSOR_CONFIG.get(sensor_type, {})
    thresholds = config.get("thresholds", {})

    good_range = thresholds.get("good", (None, None))
    caution_range = thresholds.get("caution", (None, None))

    if good_range[0] is not None and good_range[1] is not None:
        if good_range[0] <= value <= good_range[1]:
            return "good"

    if caution_range[0] is not None and caution_range[1] is not None:
        if caution_range[0] <= value <= caution_range[1]:
            return "caution"

    return "bad"


# HTML Template for Apple Watch-style dashboard
DASHBOARD_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{{TITLE}}</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        :root {
            --bg-color: #000000;
            --surface-color: #1C1C1E;
            --surface-elevated: #2C2C2E;
            --surface-hover: #3A3A3C;
            --text-primary: #FFFFFF;
            --text-secondary: #8E8E93;
            --text-tertiary: #636366;
            --green: #30D158;
            --yellow: #FFD60A;
            --orange: #FF9F0A;
            --red: #FF453A;
            --blue: #0A84FF;
            --cyan: #64D2FF;
            --purple: #BF5AF2;
            --pink: #FF375F;
            --ring-red: #FA114F;
            --ring-green: #92E82A;
            --ring-blue: #00C7FC;
        }

        body {
            font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'SF Pro Text',
                         'Helvetica Neue', Arial, sans-serif;
            background-color: var(--bg-color);
            color: var(--text-primary);
            min-height: 100vh;
            padding: 24px;
            line-height: 1.4;
        }

        .dashboard-header {
            text-align: center;
            margin-bottom: 32px;
        }

        .dashboard-title {
            font-size: 34px;
            font-weight: 700;
            letter-spacing: -0.5px;
            margin-bottom: 8px;
        }

        .dashboard-subtitle {
            font-size: 15px;
            color: var(--text-secondary);
        }

        .dashboard-timestamp {
            font-size: 13px;
            color: var(--text-tertiary);
            margin-top: 4px;
        }

        .dashboard-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 16px;
            max-width: 1400px;
            margin: 0 auto;
        }

        .sensor-card {
            background: var(--surface-color);
            border-radius: 20px;
            padding: 20px;
            display: flex;
            flex-direction: column;
            align-items: center;
            transition: background-color 0.2s ease, transform 0.2s ease;
        }

        .sensor-card:hover {
            background: var(--surface-elevated);
            transform: translateY(-2px);
        }

        .ring-container {
            position: relative;
            width: 160px;
            height: 160px;
            margin-bottom: 16px;
        }

        .ring-svg {
            width: 100%;
            height: 100%;
            transform: rotate(-90deg);
        }

        .ring-background {
            fill: none;
            stroke: var(--surface-hover);
            stroke-width: 12;
        }

        .ring-progress {
            fill: none;
            stroke-width: 12;
            stroke-linecap: round;
            transition: stroke-dashoffset 1s ease-out;
        }

        .ring-value {
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            text-align: center;
        }

        .value-number {
            font-size: 36px;
            font-weight: 600;
            letter-spacing: -1px;
            line-height: 1;
        }

        .value-unit {
            font-size: 16px;
            color: var(--text-secondary);
            margin-top: 4px;
        }

        .sensor-label {
            font-size: 17px;
            font-weight: 600;
            margin-bottom: 4px;
        }

        .sensor-status {
            font-size: 13px;
            padding: 4px 12px;
            border-radius: 12px;
            background: rgba(255, 255, 255, 0.1);
        }

        .status-good {
            color: var(--green);
            background: rgba(48, 209, 88, 0.15);
        }

        .status-caution {
            color: var(--yellow);
            background: rgba(255, 214, 10, 0.15);
        }

        .status-bad {
            color: var(--red);
            background: rgba(255, 69, 58, 0.15);
        }

        .status-normal {
            color: var(--text-secondary);
            background: rgba(142, 142, 147, 0.15);
        }

        /* Summary Section */
        .summary-section {
            max-width: 1400px;
            margin: 32px auto 0;
            background: var(--surface-color);
            border-radius: 20px;
            padding: 24px;
        }

        .summary-title {
            font-size: 20px;
            font-weight: 600;
            margin-bottom: 16px;
        }

        .summary-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
        }

        .summary-item {
            display: flex;
            align-items: center;
            gap: 12px;
        }

        .summary-icon {
            width: 40px;
            height: 40px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 20px;
        }

        .summary-text {
            flex: 1;
        }

        .summary-label {
            font-size: 13px;
            color: var(--text-secondary);
        }

        .summary-value {
            font-size: 17px;
            font-weight: 600;
        }

        /* Mini Trend Chart */
        .trend-chart {
            width: 100%;
            height: 60px;
            margin-top: 12px;
            opacity: 0.8;
        }

        .trend-line {
            fill: none;
            stroke-width: 2;
            stroke-linecap: round;
            stroke-linejoin: round;
        }

        .trend-area {
            opacity: 0.2;
        }

        /* Footer */
        .dashboard-footer {
            text-align: center;
            margin-top: 32px;
            padding: 16px;
            color: var(--text-tertiary);
            font-size: 12px;
        }

        /* Responsive adjustments */
        @media (max-width: 600px) {
            body {
                padding: 16px;
            }

            .dashboard-title {
                font-size: 28px;
            }

            .dashboard-grid {
                grid-template-columns: 1fr;
            }

            .sensor-card {
                padding: 16px;
            }

            .ring-container {
                width: 140px;
                height: 140px;
            }

            .value-number {
                font-size: 30px;
            }
        }

        /* Animation for rings */
        @keyframes ringFill {
            from {
                stroke-dashoffset: 377;
            }
        }

        .ring-progress {
            animation: ringFill 1.5s ease-out forwards;
        }

        /* Gradient definitions will be added dynamically */
    </style>
</head>
<body>
    <header class="dashboard-header">
        <h1 class="dashboard-title">{{TITLE}}</h1>
        <p class="dashboard-subtitle">{{SUBTITLE}}</p>
        <p class="dashboard-timestamp">Last updated: {{TIMESTAMP}}</p>
    </header>

    <main class="dashboard-grid" id="sensorGrid">
        {{SENSOR_CARDS}}
    </main>

    {{SUMMARY_SECTION}}

    <footer class="dashboard-footer">
        {{FOOTER_TEXT}}
    </footer>

    <script>
        // Animate rings on load
        document.addEventListener('DOMContentLoaded', function() {
            const rings = document.querySelectorAll('.ring-progress');
            rings.forEach(ring => {
                const percentage = parseFloat(ring.dataset.percentage);
                const circumference = 2 * Math.PI * 60; // radius = 60
                const offset = circumference - (percentage / 100) * circumference;
                ring.style.strokeDasharray = circumference;
                ring.style.strokeDashoffset = offset;
            });
        });

        // Optional: Add real-time updates via WebSocket or polling
        // This is a placeholder for future enhancement
        function updateSensorValue(sensorType, value, unit) {
            const card = document.querySelector(`[data-sensor="${sensorType}"]`);
            if (card) {
                const valueEl = card.querySelector('.value-number');
                if (valueEl) {
                    valueEl.textContent = value.toFixed(1);
                }
            }
        }
    </script>
</body>
</html>
"""

# Template for a single sensor card
SENSOR_CARD_TEMPLATE = """
<div class="sensor-card" data-sensor="{{SENSOR_TYPE}}">
    <div class="ring-container">
        <svg class="ring-svg" viewBox="0 0 140 140">
            <defs>
                <linearGradient id="gradient-{{SENSOR_TYPE}}" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" stop-color="{{GRADIENT_START}}"/>
                    <stop offset="100%" stop-color="{{GRADIENT_END}}"/>
                </linearGradient>
            </defs>
            <circle class="ring-background" cx="70" cy="70" r="60"/>
            <circle class="ring-progress" cx="70" cy="70" r="60"
                    stroke="url(#gradient-{{SENSOR_TYPE}})"
                    data-percentage="{{PERCENTAGE}}"
                    style="stroke-dasharray: 377; stroke-dashoffset: {{DASH_OFFSET}};"/>
        </svg>
        <div class="ring-value">
            <div class="value-number" style="color: {{VALUE_COLOR}};">{{VALUE}}</div>
            <div class="value-unit">{{UNIT}}</div>
        </div>
    </div>
    <div class="sensor-label">{{LABEL}}</div>
    <div class="sensor-status status-{{STATUS}}">{{STATUS_TEXT}}</div>
    {{TREND_CHART}}
</div>
"""

# Template for mini trend chart (optional)
TREND_CHART_TEMPLATE = """
<svg class="trend-chart" viewBox="0 0 200 60" preserveAspectRatio="none">
    <defs>
        <linearGradient id="trend-gradient-{{SENSOR_TYPE}}" x1="0%" y1="0%" x2="0%" y2="100%">
            <stop offset="0%" stop-color="{{COLOR}}" stop-opacity="0.4"/>
            <stop offset="100%" stop-color="{{COLOR}}" stop-opacity="0"/>
        </linearGradient>
    </defs>
    <path class="trend-area" d="{{AREA_PATH}}" fill="url(#trend-gradient-{{SENSOR_TYPE}})"/>
    <path class="trend-line" d="{{LINE_PATH}}" stroke="{{COLOR}}"/>
</svg>
"""

# Summary section template
SUMMARY_SECTION_TEMPLATE = """
<section class="summary-section">
    <h2 class="summary-title">Environment Summary</h2>
    <div class="summary-grid">
        {{SUMMARY_ITEMS}}
    </div>
</section>
"""

SUMMARY_ITEM_TEMPLATE = """
<div class="summary-item">
    <div class="summary-icon" style="background: {{ICON_BG}};">
        {{ICON}}
    </div>
    <div class="summary-text">
        <div class="summary-label">{{LABEL}}</div>
        <div class="summary-value" style="color: {{VALUE_COLOR}};">{{VALUE}}</div>
    </div>
</div>
"""


class EnvironmentDashboardGenerator:
    """Generates Apple Watch Health-style environment dashboards."""

    def __init__(self, output_dir: Path, auto_open: bool = True):
        """Initialize the dashboard generator.

        Args:
            output_dir: Directory where generated HTML files will be saved.
            auto_open: Whether to automatically open generated dashboards in browser.
        """
        self.output_dir = Path(output_dir)
        self.auto_open = auto_open
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_dashboard(
        self,
        sensors: list[dict[str, Any]],
        title: str = "Environment Dashboard",
        subtitle: str = "Real-time sensor readings",
        show_summary: bool = True,
        show_trends: bool = False,
        footer_text: str = "Powered by IoT Agent",
    ) -> dict[str, Any]:
        """Generate an Apple Watch Health-style dashboard.

        Args:
            sensors: List of sensor readings. Each dict should have:
                - sensor_type: Type of sensor (temperature, humidity, etc.)
                - value: Current value
                - unit: Unit of measurement (optional, auto-detected)
                - status: Status string (optional, auto-calculated)
                - trend_data: List of recent values for trend chart (optional)
            title: Dashboard title
            subtitle: Dashboard subtitle
            show_summary: Whether to show the summary section
            show_trends: Whether to show mini trend charts in cards
            footer_text: Footer text

        Returns:
            Dictionary with:
                - success: Whether generation succeeded
                - file_path: Absolute path to generated HTML file
                - url: File URL for browser
                - auto_opened: Whether file was opened in browser
        """
        try:
            # Generate sensor cards HTML
            sensor_cards_html = ""
            summary_data = []

            for sensor in sensors:
                sensor_type = sensor.get("sensor_type", "unknown")
                value = sensor.get("value", 0)

                # Get sensor config or use defaults
                config = SENSOR_CONFIG.get(sensor_type, {
                    "label": sensor_type.replace("_", " ").title(),
                    "unit": sensor.get("unit", ""),
                    "color": APPLE_COLORS["text_primary"],
                    "gradient": [APPLE_COLORS["cyan"], APPLE_COLORS["blue"]],
                    "range": (0, 100),
                })

                unit = sensor.get("unit", config.get("unit", ""))
                label = sensor.get("label", config.get("label", sensor_type.title()))

                # Calculate percentage for ring
                percentage = get_value_percentage(sensor_type, value)

                # Calculate dash offset (circumference = 2 * PI * 60 = ~377)
                circumference = 2 * 3.14159 * 60
                dash_offset = circumference - (percentage / 100) * circumference

                # Determine status
                status = sensor.get("status") or get_status_from_value(sensor_type, value)
                status_text = sensor.get("interpretation", status.title())

                # Get colors
                gradient = config.get("gradient", [APPLE_COLORS["cyan"], APPLE_COLORS["cyan"]])

                # Determine value color based on status
                value_color = {
                    "good": APPLE_COLORS["good"],
                    "caution": APPLE_COLORS["caution"],
                    "bad": APPLE_COLORS["bad"],
                    "normal": config.get("color", APPLE_COLORS["text_primary"]),
                }.get(status, config.get("color", APPLE_COLORS["text_primary"]))

                # Format value display
                if isinstance(value, float):
                    value_display = f"{value:.1f}"
                else:
                    value_display = str(value)

                # Generate trend chart if requested
                trend_chart_html = ""
                if show_trends and "trend_data" in sensor:
                    trend_chart_html = self._generate_trend_chart(
                        sensor_type,
                        sensor["trend_data"],
                        config.get("color", APPLE_COLORS["cyan"])
                    )

                # Build sensor card HTML
                card_html = SENSOR_CARD_TEMPLATE
                card_html = card_html.replace("{{SENSOR_TYPE}}", sensor_type)
                card_html = card_html.replace("{{GRADIENT_START}}", gradient[0])
                card_html = card_html.replace("{{GRADIENT_END}}", gradient[1] if len(gradient) > 1 else gradient[0])
                card_html = card_html.replace("{{PERCENTAGE}}", str(percentage))
                card_html = card_html.replace("{{DASH_OFFSET}}", str(dash_offset))
                card_html = card_html.replace("{{VALUE_COLOR}}", value_color)
                card_html = card_html.replace("{{VALUE}}", value_display)
                card_html = card_html.replace("{{UNIT}}", unit)
                card_html = card_html.replace("{{LABEL}}", label)
                card_html = card_html.replace("{{STATUS}}", status)
                card_html = card_html.replace("{{STATUS_TEXT}}", status_text)
                card_html = card_html.replace("{{TREND_CHART}}", trend_chart_html)

                sensor_cards_html += card_html

                # Collect summary data
                summary_data.append({
                    "sensor_type": sensor_type,
                    "label": label,
                    "value": value_display,
                    "unit": unit,
                    "status": status,
                    "color": value_color,
                })

            # Generate summary section
            summary_html = ""
            if show_summary and summary_data:
                summary_html = self._generate_summary_section(summary_data)

            # Build final HTML
            timestamp = datetime.now().strftime("%B %d, %Y at %H:%M")

            html = DASHBOARD_TEMPLATE
            html = html.replace("{{TITLE}}", title)
            html = html.replace("{{SUBTITLE}}", subtitle)
            html = html.replace("{{TIMESTAMP}}", timestamp)
            html = html.replace("{{SENSOR_CARDS}}", sensor_cards_html)
            html = html.replace("{{SUMMARY_SECTION}}", summary_html)
            html = html.replace("{{FOOTER_TEXT}}", footer_text)

            # Save to file
            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_title = "".join(c if c.isalnum() or c in "-_" else "_" for c in title)
            filename = f"{safe_title}_{timestamp_str}.html"
            file_path = self.output_dir / filename

            file_path.write_text(html, encoding="utf-8")

            # Open in browser if requested
            file_url = file_path.as_uri()
            auto_opened = False
            if self.auto_open:
                try:
                    webbrowser.open(file_url)
                    auto_opened = True
                except Exception:
                    pass

            return {
                "success": True,
                "file_path": str(file_path.absolute()),
                "url": file_url,
                "auto_opened": auto_opened,
                "sensors_displayed": len(sensors),
            }

        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "file_path": None,
                "url": None,
            }

    def _generate_trend_chart(
        self,
        sensor_type: str,
        data: list[float],
        color: str,
    ) -> str:
        """Generate SVG path for mini trend chart."""
        if not data or len(data) < 2:
            return ""

        # Normalize data to fit in chart
        min_val = min(data)
        max_val = max(data)
        range_val = max_val - min_val if max_val != min_val else 1

        # Generate path points
        points = []
        width = 200
        height = 60
        padding = 5

        for i, val in enumerate(data):
            x = padding + (i / (len(data) - 1)) * (width - 2 * padding)
            y = height - padding - ((val - min_val) / range_val) * (height - 2 * padding)
            points.append((x, y))

        # Create line path
        line_path = f"M {points[0][0]} {points[0][1]}"
        for x, y in points[1:]:
            line_path += f" L {x} {y}"

        # Create area path (closed polygon)
        area_path = line_path + f" L {points[-1][0]} {height} L {points[0][0]} {height} Z"

        trend_html = TREND_CHART_TEMPLATE
        trend_html = trend_html.replace("{{SENSOR_TYPE}}", sensor_type)
        trend_html = trend_html.replace("{{COLOR}}", color)
        trend_html = trend_html.replace("{{LINE_PATH}}", line_path)
        trend_html = trend_html.replace("{{AREA_PATH}}", area_path)

        return trend_html

    def _generate_summary_section(self, summary_data: list[dict]) -> str:
        """Generate the summary section HTML."""
        summary_items_html = ""

        # Count statuses
        good_count = sum(1 for s in summary_data if s["status"] == "good")
        caution_count = sum(1 for s in summary_data if s["status"] == "caution")
        bad_count = sum(1 for s in summary_data if s["status"] == "bad")
        total = len(summary_data)

        # Overall status
        if bad_count > 0:
            overall_status = "Needs Attention"
            overall_color = APPLE_COLORS["bad"]
        elif caution_count > 0:
            overall_status = "Moderate"
            overall_color = APPLE_COLORS["caution"]
        else:
            overall_status = "Optimal"
            overall_color = APPLE_COLORS["good"]

        # Add overall status item
        item = SUMMARY_ITEM_TEMPLATE
        item = item.replace("{{ICON_BG}}", f"rgba(48, 209, 88, 0.2)")
        item = item.replace("{{ICON}}", "&#x2764;")  # Heart emoji
        item = item.replace("{{LABEL}}", "Overall Status")
        item = item.replace("{{VALUE}}", overall_status)
        item = item.replace("{{VALUE_COLOR}}", overall_color)
        summary_items_html += item

        # Add sensor count
        item = SUMMARY_ITEM_TEMPLATE
        item = item.replace("{{ICON_BG}}", f"rgba(10, 132, 255, 0.2)")
        item = item.replace("{{ICON}}", "&#x1F4CA;")  # Chart emoji
        item = item.replace("{{LABEL}}", "Active Sensors")
        item = item.replace("{{VALUE}}", str(total))
        item = item.replace("{{VALUE_COLOR}}", APPLE_COLORS["cyan"])
        summary_items_html += item

        # Add good count
        if good_count > 0:
            item = SUMMARY_ITEM_TEMPLATE
            item = item.replace("{{ICON_BG}}", f"rgba(48, 209, 88, 0.2)")
            item = item.replace("{{ICON}}", "&#x2705;")  # Check emoji
            item = item.replace("{{LABEL}}", "Optimal Readings")
            item = item.replace("{{VALUE}}", str(good_count))
            item = item.replace("{{VALUE_COLOR}}", APPLE_COLORS["good"])
            summary_items_html += item

        # Add alerts count
        alerts = caution_count + bad_count
        if alerts > 0:
            item = SUMMARY_ITEM_TEMPLATE
            item = item.replace("{{ICON_BG}}", f"rgba(255, 69, 58, 0.2)")
            item = item.replace("{{ICON}}", "&#x26A0;")  # Warning emoji
            item = item.replace("{{LABEL}}", "Alerts")
            item = item.replace("{{VALUE}}", str(alerts))
            item = item.replace("{{VALUE_COLOR}}", APPLE_COLORS["bad"] if bad_count > 0 else APPLE_COLORS["caution"])
            summary_items_html += item

        summary_html = SUMMARY_SECTION_TEMPLATE
        summary_html = summary_html.replace("{{SUMMARY_ITEMS}}", summary_items_html)

        return summary_html


async def create_environment_dashboard(
    sensors: list[dict[str, Any]],
    title: str = "Environment Dashboard",
    subtitle: str = "Real-time sensor readings",
    show_summary: bool = True,
    show_trends: bool = False,
    auto_open: bool = True,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Create an Apple Watch Health-style environment dashboard.

    This is the main entry point for creating dashboards from sensor data.

    Args:
        sensors: List of sensor readings. Each dict should have:
            - sensor_type: Type of sensor (temperature, humidity, pressure,
                          light, audio_level, co2, air_quality, uv_index, etc.)
            - value: Current value (float)
            - unit: Unit of measurement (optional, auto-detected from sensor_type)
            - status: Status string (optional, auto-calculated from thresholds)
            - interpretation: Human-readable status text (optional)
            - trend_data: List of recent values for mini trend chart (optional)
        title: Dashboard title (default "Environment Dashboard")
        subtitle: Dashboard subtitle (default "Real-time sensor readings")
        show_summary: Whether to show the summary section (default True)
        show_trends: Whether to show mini trend charts (default False)
        auto_open: Whether to open in browser automatically (default True)
        output_dir: Custom output directory (default: temp directory)

    Returns:
        Dictionary with:
            - success: Whether generation succeeded
            - file_path: Absolute path to generated HTML file
            - url: File URL for browser
            - auto_opened: Whether file was opened in browser
            - sensors_displayed: Number of sensors shown

    Example:
        sensors = [
            {"sensor_type": "temperature", "value": 23.5},
            {"sensor_type": "humidity", "value": 55.0},
            {"sensor_type": "pressure", "value": 1013.25},
            {"sensor_type": "light", "value": 450},
            {"sensor_type": "audio_level", "value": 42},
        ]
        result = await create_environment_dashboard(sensors, title="Home Environment")
    """
    import tempfile

    if output_dir is None:
        output_path = Path(tempfile.gettempdir()) / "iot_dashboards"
    else:
        output_path = Path(output_dir)

    generator = EnvironmentDashboardGenerator(
        output_dir=output_path,
        auto_open=auto_open,
    )

    return generator.generate_dashboard(
        sensors=sensors,
        title=title,
        subtitle=subtitle,
        show_summary=show_summary,
        show_trends=show_trends,
    )
