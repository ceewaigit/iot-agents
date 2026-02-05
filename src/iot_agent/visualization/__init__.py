"""Visualization module for D3.js, dashboards, and advanced charting."""
from .d3_generator import D3VisualizationGenerator
from .templates import BASE_TEMPLATE, CHART_TEMPLATES
from .dashboard import (
    EnvironmentDashboardGenerator,
    create_environment_dashboard,
    APPLE_COLORS,
    SENSOR_CONFIG,
)
from .renderer import (
    create_visual,
    render_visualization,
    render_visualization_base64,
    APPLE_COLORS as RENDERER_COLORS,
)

__all__ = [
    "D3VisualizationGenerator",
    "BASE_TEMPLATE",
    "CHART_TEMPLATES",
    "EnvironmentDashboardGenerator",
    "create_environment_dashboard",
    "APPLE_COLORS",
    "SENSOR_CONFIG",
    # New renderer exports
    "create_visual",
    "render_visualization",
    "render_visualization_base64",
    "RENDERER_COLORS",
]
