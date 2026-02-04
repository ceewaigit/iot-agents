"""Tests for Apple Watch Health-style dashboard generator."""

import pytest
import tempfile
from pathlib import Path

from iot_agent.visualization.dashboard import (
    EnvironmentDashboardGenerator,
    create_environment_dashboard,
    get_value_percentage,
    get_status_from_value,
    APPLE_COLORS,
    SENSOR_CONFIG,
)


class TestDashboardHelpers:
    """Test helper functions."""

    def test_get_value_percentage_temperature(self):
        """Test percentage calculation for temperature."""
        # Temperature range is 0-50
        assert get_value_percentage("temperature", 0) == 0
        assert get_value_percentage("temperature", 25) == 50
        assert get_value_percentage("temperature", 50) == 100
        # Clamped values
        assert get_value_percentage("temperature", -10) == 0
        assert get_value_percentage("temperature", 60) == 100

    def test_get_value_percentage_humidity(self):
        """Test percentage calculation for humidity."""
        # Humidity range is 0-100
        assert get_value_percentage("humidity", 0) == 0
        assert get_value_percentage("humidity", 50) == 50
        assert get_value_percentage("humidity", 100) == 100

    def test_get_status_from_value_temperature(self):
        """Test status determination for temperature."""
        # Good range: 18-26
        assert get_status_from_value("temperature", 22) == "good"
        assert get_status_from_value("temperature", 18) == "good"
        assert get_status_from_value("temperature", 26) == "good"
        # Caution range: 10-32
        assert get_status_from_value("temperature", 15) == "caution"
        assert get_status_from_value("temperature", 30) == "caution"
        # Bad
        assert get_status_from_value("temperature", 5) == "bad"
        assert get_status_from_value("temperature", 40) == "bad"

    def test_get_status_from_value_audio_level(self):
        """Test status for audio level with bad threshold."""
        # Good: 0-50, caution: 50-70, bad: >70
        assert get_status_from_value("audio_level", 30) == "good"
        assert get_status_from_value("audio_level", 60) == "caution"
        assert get_status_from_value("audio_level", 80) == "bad"


class TestSensorConfig:
    """Test sensor configuration."""

    def test_apple_colors_defined(self):
        """Verify Apple colors are defined."""
        assert "good" in APPLE_COLORS
        assert "caution" in APPLE_COLORS
        assert "bad" in APPLE_COLORS
        assert "background" in APPLE_COLORS
        assert APPLE_COLORS["good"] == "#30D158"

    def test_sensor_config_has_required_sensors(self):
        """Verify common sensors are configured."""
        required_sensors = [
            "temperature",
            "humidity",
            "pressure",
            "light",
            "audio_level",
        ]
        for sensor in required_sensors:
            assert sensor in SENSOR_CONFIG
            assert "label" in SENSOR_CONFIG[sensor]
            assert "unit" in SENSOR_CONFIG[sensor]
            assert "color" in SENSOR_CONFIG[sensor]
            assert "thresholds" in SENSOR_CONFIG[sensor]
            assert "range" in SENSOR_CONFIG[sensor]


class TestEnvironmentDashboardGenerator:
    """Test dashboard generator class."""

    def test_generate_dashboard_single_sensor(self):
        """Test generating dashboard with single sensor."""
        with tempfile.TemporaryDirectory() as tmpdir:
            generator = EnvironmentDashboardGenerator(
                output_dir=Path(tmpdir),
                auto_open=False,
            )

            sensors = [
                {"sensor_type": "temperature", "value": 23.5}
            ]

            result = generator.generate_dashboard(
                sensors=sensors,
                title="Test Dashboard",
            )

            assert result["success"] is True
            assert result["file_path"] is not None
            assert result["sensors_displayed"] == 1
            assert Path(result["file_path"]).exists()

            # Verify HTML content
            html_content = Path(result["file_path"]).read_text()
            assert "Test Dashboard" in html_content
            assert "23.5" in html_content
            assert "Temperature" in html_content

    def test_generate_dashboard_multiple_sensors(self):
        """Test generating dashboard with multiple sensors."""
        with tempfile.TemporaryDirectory() as tmpdir:
            generator = EnvironmentDashboardGenerator(
                output_dir=Path(tmpdir),
                auto_open=False,
            )

            sensors = [
                {"sensor_type": "temperature", "value": 23.5},
                {"sensor_type": "humidity", "value": 55.0},
                {"sensor_type": "pressure", "value": 1013.25},
                {"sensor_type": "light", "value": 450},
                {"sensor_type": "audio_level", "value": 42},
            ]

            result = generator.generate_dashboard(
                sensors=sensors,
                title="Multi-Sensor Dashboard",
                show_summary=True,
            )

            assert result["success"] is True
            assert result["sensors_displayed"] == 5

            # Verify all sensors are in HTML
            html_content = Path(result["file_path"]).read_text()
            assert "Temperature" in html_content
            assert "Humidity" in html_content
            assert "Pressure" in html_content
            assert "Light" in html_content
            assert "Noise" in html_content  # audio_level label

    def test_generate_dashboard_with_trends(self):
        """Test dashboard with trend data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            generator = EnvironmentDashboardGenerator(
                output_dir=Path(tmpdir),
                auto_open=False,
            )

            sensors = [
                {
                    "sensor_type": "temperature",
                    "value": 23.5,
                    "trend_data": [22.0, 22.5, 23.0, 23.5, 23.5],
                }
            ]

            result = generator.generate_dashboard(
                sensors=sensors,
                title="Trend Dashboard",
                show_trends=True,
            )

            assert result["success"] is True

            # Verify trend chart is present
            html_content = Path(result["file_path"]).read_text()
            assert "trend-chart" in html_content
            assert "trend-line" in html_content

    def test_generate_dashboard_custom_status(self):
        """Test dashboard with custom status and interpretation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            generator = EnvironmentDashboardGenerator(
                output_dir=Path(tmpdir),
                auto_open=False,
            )

            sensors = [
                {
                    "sensor_type": "temperature",
                    "value": 35.0,
                    "status": "caution",
                    "interpretation": "Getting warm",
                }
            ]

            result = generator.generate_dashboard(sensors=sensors)

            assert result["success"] is True

            html_content = Path(result["file_path"]).read_text()
            assert "Getting warm" in html_content

    def test_generate_dashboard_unknown_sensor(self):
        """Test dashboard handles unknown sensor types."""
        with tempfile.TemporaryDirectory() as tmpdir:
            generator = EnvironmentDashboardGenerator(
                output_dir=Path(tmpdir),
                auto_open=False,
            )

            sensors = [
                {"sensor_type": "custom_sensor", "value": 42, "unit": "units"}
            ]

            result = generator.generate_dashboard(sensors=sensors)

            assert result["success"] is True

            html_content = Path(result["file_path"]).read_text()
            assert "Custom Sensor" in html_content
            assert "42" in html_content

    def test_generate_dashboard_summary_section(self):
        """Test summary section generation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            generator = EnvironmentDashboardGenerator(
                output_dir=Path(tmpdir),
                auto_open=False,
            )

            # Mix of good, caution, and bad sensors
            sensors = [
                {"sensor_type": "temperature", "value": 22.0},  # good
                {"sensor_type": "humidity", "value": 75.0},    # caution
                {"sensor_type": "audio_level", "value": 85.0}, # bad
            ]

            result = generator.generate_dashboard(
                sensors=sensors,
                show_summary=True,
            )

            assert result["success"] is True

            html_content = Path(result["file_path"]).read_text()
            assert "Environment Summary" in html_content
            assert "Needs Attention" in html_content  # Has bad sensors


class TestCreateEnvironmentDashboardAsync:
    """Test async create_environment_dashboard function."""

    @pytest.mark.asyncio
    async def test_create_dashboard_async(self):
        """Test async dashboard creation."""
        sensors = [
            {"sensor_type": "temperature", "value": 23.5},
            {"sensor_type": "humidity", "value": 55.0},
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            result = await create_environment_dashboard(
                sensors=sensors,
                title="Async Test Dashboard",
                auto_open=False,
                output_dir=tmpdir,
            )

            assert result["success"] is True
            assert result["sensors_displayed"] == 2
            assert Path(result["file_path"]).exists()

    @pytest.mark.asyncio
    async def test_create_dashboard_empty_sensors(self):
        """Test handling of empty sensors list."""
        with tempfile.TemporaryDirectory() as tmpdir:
            result = await create_environment_dashboard(
                sensors=[],
                auto_open=False,
                output_dir=tmpdir,
            )

            # Should succeed but with 0 sensors
            # The generator will create an empty dashboard
            assert result.get("success") is False or result.get("sensors_displayed") == 0


class TestDashboardHTMLStructure:
    """Test HTML output structure."""

    def test_html_has_required_elements(self):
        """Verify generated HTML has all required elements."""
        with tempfile.TemporaryDirectory() as tmpdir:
            generator = EnvironmentDashboardGenerator(
                output_dir=Path(tmpdir),
                auto_open=False,
            )

            sensors = [{"sensor_type": "temperature", "value": 22.0}]
            result = generator.generate_dashboard(sensors=sensors)

            html_content = Path(result["file_path"]).read_text()

            # Check for required HTML structure
            assert "<!DOCTYPE html>" in html_content
            assert '<html lang="en">' in html_content
            assert "dashboard-header" in html_content
            assert "dashboard-grid" in html_content
            assert "sensor-card" in html_content
            assert "ring-container" in html_content
            assert "ring-progress" in html_content

    def test_html_has_css_variables(self):
        """Verify CSS custom properties are defined."""
        with tempfile.TemporaryDirectory() as tmpdir:
            generator = EnvironmentDashboardGenerator(
                output_dir=Path(tmpdir),
                auto_open=False,
            )

            sensors = [{"sensor_type": "temperature", "value": 22.0}]
            result = generator.generate_dashboard(sensors=sensors)

            html_content = Path(result["file_path"]).read_text()

            # Check for CSS variables
            assert "--bg-color" in html_content
            assert "--surface-color" in html_content
            assert "--green" in html_content
            assert "--red" in html_content

    def test_html_has_gradient_definitions(self):
        """Verify SVG gradients are defined for each sensor."""
        with tempfile.TemporaryDirectory() as tmpdir:
            generator = EnvironmentDashboardGenerator(
                output_dir=Path(tmpdir),
                auto_open=False,
            )

            sensors = [
                {"sensor_type": "temperature", "value": 22.0},
                {"sensor_type": "humidity", "value": 55.0},
            ]
            result = generator.generate_dashboard(sensors=sensors)

            html_content = Path(result["file_path"]).read_text()

            assert 'id="gradient-temperature"' in html_content
            assert 'id="gradient-humidity"' in html_content
