"""Code execution sandbox for the IoT Agent MCP server.

Provides a sandboxed Python execution environment with access to:
- matplotlib for creating charts and visualizations
- pandas for data manipulation
- numpy for numerical operations
- Sensor reading functions from the MCP server
- Arduino control via ArduinoCommander
- Historical data via TimeSeriesStore
- datetime, math, json, statistics, random modules

Security note: This sandbox restricts dangerous operations (file I/O, network, etc.)
but is not fully isolated. Use with trusted code only.

For stronger isolation, enable Docker-based sandboxing by setting
USE_DOCKER_SANDBOX=true in the environment.
"""
import sys
import io
import os
import re
import base64
import traceback
import asyncio
import random
import logging
import subprocess
import tempfile
from datetime import datetime, timedelta, date, time as dt_time
from typing import Any, Callable, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from iot_agent.hardware.arduino_commander import ArduinoCommander
    from iot_agent.storage.timeseries import TimeSeriesStore

logger = logging.getLogger(__name__)

# Try to import optional data science libraries
try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend for server use
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    plt = None
    mdates = None
    matplotlib = None
    MATPLOTLIB_AVAILABLE = False

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    pd = None
    PANDAS_AVAILABLE = False

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    np = None
    NUMPY_AVAILABLE = False

try:
    import plotly.graph_objects as go
    import plotly.express as px
    import plotly.io as pio
    PLOTLY_AVAILABLE = True
except ImportError:
    go = None
    px = None
    pio = None
    PLOTLY_AVAILABLE = False

# Import dashboard module
try:
    from iot_agent.visualization.dashboard import (
        EnvironmentDashboardGenerator,
        APPLE_COLORS,
        SENSOR_CONFIG,
    )
    DASHBOARD_AVAILABLE = True
except ImportError:
    EnvironmentDashboardGenerator = None
    APPLE_COLORS = None
    SENSOR_CONFIG = None
    DASHBOARD_AVAILABLE = False


# =============================================================================
# Docker-based Sandbox
# =============================================================================

class DockerSandbox:
    """Docker-based sandbox for secure code execution.

    Provides stronger isolation than the in-process sandbox by running
    code in a Docker container with:
    - No network access
    - Memory and CPU limits
    - Read-only filesystem (except /tmp)
    - Timeout enforcement
    """

    DOCKER_IMAGE = "python:3.11-slim"
    TIMEOUT_SECONDS = 30
    MEMORY_LIMIT = "256m"
    CPU_LIMIT = "0.5"

    def __init__(self, enabled: bool = False):
        """Initialize Docker sandbox.

        Args:
            enabled: Whether Docker execution is enabled
        """
        self.enabled = enabled
        self._docker_available: Optional[bool] = None

    def is_available(self) -> bool:
        """Check if Docker is available on the system."""
        if self._docker_available is None:
            try:
                result = subprocess.run(
                    ["docker", "version"],
                    capture_output=True,
                    timeout=5,
                )
                self._docker_available = result.returncode == 0
            except (subprocess.TimeoutExpired, FileNotFoundError):
                self._docker_available = False
        return self._docker_available

    async def execute(self, code: str, timeout: int = None) -> dict:
        """Execute code in Docker container.

        Args:
            code: Python code to execute
            timeout: Execution timeout in seconds (default: TIMEOUT_SECONDS)

        Returns:
            dict with keys: stdout, stderr, returncode, success, error (if any)
        """
        if not self.enabled or not self.is_available():
            return {"error": "Docker sandbox not available", "success": False}

        timeout = timeout or self.TIMEOUT_SECONDS

        # Write code to temp file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(code)
            code_file = f.name

        try:
            # Run in Docker with limits
            cmd = [
                "docker", "run", "--rm",
                "--network", "none",  # No network access
                "--memory", self.MEMORY_LIMIT,
                "--cpus", self.CPU_LIMIT,
                "--read-only",
                "--tmpfs", "/tmp:size=64m",
                "-v", f"{code_file}:/code.py:ro",
                self.DOCKER_IMAGE,
                "python", "/code.py"
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                timeout=timeout,
                text=True,
            )

            return {
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.returncode,
                "success": result.returncode == 0,
            }

        except subprocess.TimeoutExpired:
            return {"error": f"Execution timed out after {timeout}s", "success": False}
        except Exception as e:
            return {"error": str(e), "success": False}
        finally:
            os.unlink(code_file)


# Module-level Docker sandbox instance
_docker_sandbox = DockerSandbox(enabled=os.environ.get("USE_DOCKER_SANDBOX", "").lower() == "true")


class SandboxOutput:
    """Captures output from code execution."""

    def __init__(self):
        self.stdout = ""
        self.stderr = ""
        self.images: list[dict[str, str]] = []  # List of {format, data} dicts for PNG images
        self.html_outputs: list[dict[str, str]] = []  # List of {format, data, title} for HTML visualizations
        self.result = None
        self.error: str | None = None


def create_sync_sensor_wrapper(async_func: Callable) -> Callable:
    """Create a synchronous wrapper for an async sensor function."""
    def sync_wrapper(*args, **kwargs):
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(async_func(*args, **kwargs))
        finally:
            loop.close()
    sync_wrapper.__doc__ = async_func.__doc__
    sync_wrapper.__name__ = async_func.__name__
    return sync_wrapper


def create_sync_wrapper(async_func: Callable) -> Callable:
    """Create a synchronous wrapper for any async function.

    This is a generalized version used for ArduinoCommander and TaskScheduler methods.
    """
    def sync_wrapper(*args, **kwargs):
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(async_func(*args, **kwargs))
        finally:
            loop.close()
    sync_wrapper.__doc__ = async_func.__doc__
    if hasattr(async_func, '__name__'):
        sync_wrapper.__name__ = async_func.__name__
    return sync_wrapper


# =============================================================================
# Arduino Control Wrappers
# =============================================================================

def _create_arduino_send(commander: "ArduinoCommander") -> Callable:
    """Create arduino_send wrapper for sandbox."""
    async def _async_send(cmd: str) -> dict:
        response = await commander.send_command(cmd)
        return {
            "command": response.command,
            "status": response.status.value,
            "success": response.success,
            "data": response.data,
            "raw": response.raw,
            "timestamp": response.timestamp.isoformat(),
        }

    def arduino_send(cmd: str) -> dict:
        """Send command to Arduino. Returns response dict.

        Args:
            cmd: Command string to send (e.g., "READ:temp", "STATUS")

        Returns:
            dict with keys: command, status, success, data, raw, timestamp
        """
        return create_sync_wrapper(_async_send)(cmd)

    return arduino_send


def _create_arduino_read_sensor(commander: "ArduinoCommander") -> Callable:
    """Create arduino_read_sensor wrapper for sandbox."""
    async def _async_read(sensor: str) -> dict:
        return await commander.read_sensor(sensor)

    def arduino_read_sensor(sensor: str) -> dict:
        """Read sensor from Arduino.

        Args:
            sensor: Sensor name (temp, humidity, pressure, light,
                   magnetometer, accel, gyro, etc.)

        Returns:
            dict with sensor value(s)
        """
        return create_sync_wrapper(_async_read)(sensor)

    return arduino_read_sensor


def _create_arduino_schedule(commander: "ArduinoCommander") -> Callable:
    """Create arduino_schedule wrapper for sandbox."""
    async def _async_schedule(sensor: str, interval_ms: int) -> bool:
        return await commander.schedule_reading(sensor, interval_ms)

    def arduino_schedule(sensor: str, interval_ms: int) -> bool:
        """Schedule hardware-level periodic reads on Arduino.

        Args:
            sensor: Sensor name to schedule
            interval_ms: Interval in milliseconds (0 to disable, min 10ms)

        Returns:
            True if scheduling was successful
        """
        return create_sync_wrapper(_async_schedule)(sensor, interval_ms)

    return arduino_schedule


# =============================================================================
# Historical Data Wrappers
# =============================================================================

def _create_iterate_readings(store: "TimeSeriesStore") -> Callable:
    """Create iterate_readings wrapper for sandbox."""
    def iterate_readings(sensor: str, start: datetime, end: datetime) -> list:
        """Get readings for sensor in time range.

        Args:
            sensor: Sensor type to query (e.g., 'temperature')
            start: Start of time range (datetime)
            end: End of time range (datetime)

        Returns:
            List of reading dicts with keys: timestamp, sensor_type, value, unit
        """
        # Use the synchronous get_readings_in_range method
        readings = store.get_readings_in_range(sensor, start, end)
        # Convert SensorReading objects to dicts for sandbox use
        return [
            {
                "timestamp": r.timestamp.isoformat(),
                "sensor_type": r.sensor_type,
                "value": r.value,
                "unit": r.unit,
            }
            for r in readings
        ]

    return iterate_readings


def _create_aggregate_readings(store: "TimeSeriesStore") -> Callable:
    """Create aggregate_readings wrapper for sandbox."""
    def aggregate_readings(sensor: str, start: datetime, end: datetime, func: Callable) -> Any:
        """Aggregate readings with custom function.

        Args:
            sensor: Sensor type to aggregate (e.g., 'temperature')
            start: Start of time range (datetime)
            end: End of time range (datetime)
            func: Aggregation function that takes list of readings and returns result.
                  Each reading is a SensorReading object with: timestamp, sensor_type,
                  value, unit attributes.

        Returns:
            Result of applying func to the readings in range (or None if no readings)

        Example:
            # Calculate average temperature
            avg = aggregate_readings(
                "temperature",
                start,
                end,
                lambda r: sum(x.value for x in r)/len(r) if r else None
            )
        """
        # Use the synchronous aggregate method
        return store.aggregate(sensor, start, end, func)

    return aggregate_readings


def _noop_show(*args, **kwargs) -> None:
    """No-op replacement for plt.show() in sandbox.

    In the sandbox, we use the Agg backend which doesn't display windows.
    The original plt.show() would close figures after display, preventing
    capture. This no-op ensures figures remain open for capture_matplotlib_figures().
    """
    # Log current figure state when show() is called
    if MATPLOTLIB_AVAILABLE:
        fig_nums = plt.get_fignums()
        logger.info(f"[SANDBOX DEBUG] plt.show() called - {len(fig_nums)} figure(s) open: {fig_nums}")
    else:
        logger.debug("[SANDBOX DEBUG] plt.show() called but matplotlib not available")


class _SandboxPlt:
    """Wrapper around matplotlib.pyplot that overrides show() to preserve figures.

    This ensures that when LLM-generated code calls plt.show(), figures are not
    closed and can be captured after execution completes.
    """

    def __init__(self, real_plt):
        self._real_plt = real_plt
        logger.debug("[SANDBOX DEBUG] _SandboxPlt wrapper initialized")

    def __getattr__(self, name: str):
        if name == 'show':
            logger.debug("[SANDBOX DEBUG] plt.show attribute accessed - returning noop")
            return _noop_show
        # Log key function calls that create figures
        if name in ('figure', 'subplot', 'subplots', 'plot', 'bar', 'scatter', 'hist', 'pie'):
            logger.debug(f"[SANDBOX DEBUG] plt.{name} accessed")
        return getattr(self._real_plt, name)


def build_sandbox_globals(
    sensor_functions: dict[str, Callable] | None = None,
    arduino_commander: Optional["ArduinoCommander"] = None,
    timeseries_store: Optional["TimeSeriesStore"] = None,
    output_format: str = "png",
) -> dict[str, Any]:
    """Build the globals dict for the sandbox execution environment.

    Args:
        sensor_functions: Optional dict of sensor functions to include.
                         Keys are function names, values are async functions.
        arduino_commander: Optional ArduinoCommander instance for direct hardware control.
        timeseries_store: Optional TimeSeriesStore instance for historical data access.
        output_format: Output format for visualizations: "png", "html", or "both".

    Returns:
        Dictionary of globals for use with exec().
    """
    # Start with restricted builtins
    safe_builtins = {
        # Basic types
        'None': None,
        'True': True,
        'False': False,
        'int': int,
        'float': float,
        'str': str,
        'bool': bool,
        'list': list,
        'dict': dict,
        'set': set,
        'tuple': tuple,
        'frozenset': frozenset,
        'bytes': bytes,
        'bytearray': bytearray,

        # Math and iteration
        'abs': abs,
        'round': round,
        'min': min,
        'max': max,
        'sum': sum,
        'len': len,
        'range': range,
        'enumerate': enumerate,
        'zip': zip,
        'map': map,
        'filter': filter,
        'sorted': sorted,
        'reversed': reversed,
        'all': all,
        'any': any,

        # Type checking
        'type': type,
        'isinstance': isinstance,
        'issubclass': issubclass,
        'callable': callable,
        'hasattr': hasattr,
        'getattr': getattr,

        # String operations
        'chr': chr,
        'ord': ord,
        'repr': repr,
        'format': format,

        # Collections
        'iter': iter,
        'next': next,
        'slice': slice,

        # Exceptions (for handling)
        'Exception': Exception,
        'ValueError': ValueError,
        'TypeError': TypeError,
        'KeyError': KeyError,
        'IndexError': IndexError,
        'ZeroDivisionError': ZeroDivisionError,

        # Printing (will be captured)
        'print': print,
    }

    sandbox_globals = {'__builtins__': safe_builtins}

    # Add data science libraries
    if MATPLOTLIB_AVAILABLE:
        # Wrap plt to override show() - prevents figures from being closed
        # before capture_matplotlib_figures() can capture them
        sandbox_globals['plt'] = _SandboxPlt(plt)
        sandbox_globals['matplotlib'] = matplotlib
        sandbox_globals['mdates'] = mdates

    if PANDAS_AVAILABLE:
        sandbox_globals['pd'] = pd
        sandbox_globals['pandas'] = pd

    if NUMPY_AVAILABLE:
        sandbox_globals['np'] = np
        sandbox_globals['numpy'] = np

    # Add Plotly libraries
    if PLOTLY_AVAILABLE:
        sandbox_globals['go'] = go
        sandbox_globals['px'] = px
        sandbox_globals['plotly'] = pio
        sandbox_globals['_plotly_figures'] = []  # Collection point for figures
        sandbox_globals['_output_format'] = output_format

        def save_figure(fig, title: str = "chart") -> None:
            """Register a Plotly figure for output.

            Call this after creating a Plotly figure to include it in the output.
            The figure will be rendered as PNG, HTML, or both based on output_format.

            Args:
                fig: Plotly figure object (go.Figure or px result)
                title: Title for the visualization (used in filenames)

            Example:
                fig = px.line(df, x='timestamp', y='value', title='Temperature')
                save_figure(fig, "temperature_trend")
            """
            sandbox_globals['_plotly_figures'].append({
                'figure': fig,
                'title': title,
            })
            logger.debug(f"[SANDBOX DEBUG] Plotly figure '{title}' registered for output")

        sandbox_globals['save_figure'] = save_figure

    # Add datetime utilities
    # Note: imports are blocked in the sandbox, so provide the *module* too.
    import datetime as _datetime  # stdlib, safe
    sandbox_globals['datetime'] = _datetime
    sandbox_globals['timedelta'] = timedelta
    sandbox_globals['date'] = date
    sandbox_globals['time'] = dt_time
    sandbox_globals['timezone'] = _datetime.timezone
    try:
        from zoneinfo import ZoneInfo  # stdlib, safe
        sandbox_globals['ZoneInfo'] = ZoneInfo
    except Exception:
        pass

    # Add math module (safe)
    import math
    sandbox_globals['math'] = math

    # Add json for data manipulation
    import json
    sandbox_globals['json'] = json

    # Add statistics module
    try:
        import statistics
        sandbox_globals['statistics'] = statistics
    except ImportError:
        pass

    # Add random (useful for simulations)
    sandbox_globals['random'] = random

    # Add sensor functions (wrapped as synchronous)
    if sensor_functions:
        for name, async_func in sensor_functions.items():
            sandbox_globals[name] = create_sync_sensor_wrapper(async_func)

    # Add Arduino control functions
    if arduino_commander is not None:
        sandbox_globals['arduino_send'] = _create_arduino_send(arduino_commander)
        sandbox_globals['arduino_read_sensor'] = _create_arduino_read_sensor(arduino_commander)
        sandbox_globals['arduino_schedule'] = _create_arduino_schedule(arduino_commander)

    # Add historical data functions
    if timeseries_store is not None:
        sandbox_globals['iterate_readings'] = _create_iterate_readings(timeseries_store)
        sandbox_globals['aggregate_readings'] = _create_aggregate_readings(timeseries_store)

    # Add Apple Watch-style dashboard generator
    if DASHBOARD_AVAILABLE:
        import tempfile
        from pathlib import Path

        sandbox_globals['APPLE_COLORS'] = APPLE_COLORS
        sandbox_globals['SENSOR_CONFIG'] = SENSOR_CONFIG
        sandbox_globals['_dashboard_outputs'] = []  # Collection point for dashboards

        def create_dashboard(
            sensors: list,
            title: str = "Environment Dashboard",
            subtitle: str = "Real-time sensor readings",
            show_summary: bool = True,
            show_trends: bool = False,
        ) -> dict:
            """Create an Apple Watch Health-style environment dashboard.

            Generates a modern, polished HTML dashboard with circular gauges
            for each sensor reading.

            Args:
                sensors: List of sensor dicts, each with:
                    - sensor_type: Type (temperature, humidity, pressure, light, etc.)
                    - value: Current value (float)
                    - unit: Optional unit string
                    - status: Optional status (good/caution/bad)
                    - trend_data: Optional list of recent values for sparkline
                title: Dashboard title
                subtitle: Dashboard subtitle
                show_summary: Whether to show overall status summary
                show_trends: Whether to show mini trend charts

            Returns:
                Dict with file_path, url, and success status

            Example:
                sensors = [
                    {"sensor_type": "temperature", "value": 23.5},
                    {"sensor_type": "humidity", "value": 55.0},
                    {"sensor_type": "light", "value": 450},
                ]
                result = create_dashboard(sensors, title="My Room")
                print(f"Dashboard saved to: {result['file_path']}")
            """
            output_dir = Path(tempfile.gettempdir()) / "iot_dashboards"
            generator = EnvironmentDashboardGenerator(
                output_dir=output_dir,
                auto_open=False,  # Don't auto-open from sandbox
            )
            result = generator.generate_dashboard(
                sensors=sensors,
                title=title,
                subtitle=subtitle,
                show_summary=show_summary,
                show_trends=show_trends,
            )
            if result.get("success"):
                sandbox_globals['_dashboard_outputs'].append(result)
                logger.debug(f"[SANDBOX DEBUG] Dashboard created: {result.get('file_path')}")
            return result

        sandbox_globals['create_dashboard'] = create_dashboard

    return sandbox_globals


def capture_matplotlib_figures() -> list[dict[str, str]]:
    """Capture all open matplotlib figures as base64-encoded PNG images."""
    images = []

    if not MATPLOTLIB_AVAILABLE:
        logger.debug("matplotlib not available, skipping figure capture")
        return images

    # Get all figure numbers
    fig_nums = plt.get_fignums()
    logger.info(f"[CAPTURE DEBUG] Capturing matplotlib figures: found {len(fig_nums)} open figure(s)")
    logger.debug(f"[CAPTURE DEBUG] Figure numbers: {fig_nums}")

    for fig_num in fig_nums:
        try:
            fig = plt.figure(fig_num)
            logger.debug(f"[CAPTURE DEBUG] Processing figure {fig_num}: size={fig.get_size_inches()}, dpi={fig.dpi}")

            # Check if figure has any axes/content
            axes = fig.get_axes()
            logger.debug(f"[CAPTURE DEBUG] Figure {fig_num} has {len(axes)} axes")
            for i, ax in enumerate(axes):
                logger.debug(f"[CAPTURE DEBUG]   Axis {i}: {len(ax.lines)} lines, {len(ax.patches)} patches, {len(ax.texts)} texts")

            # Save to bytes buffer
            buf = io.BytesIO()
            logger.debug(f"[CAPTURE DEBUG] Calling savefig for figure {fig_num}...")
            fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
            buf.seek(0)

            # Check buffer size
            raw_data = buf.read()
            raw_size = len(raw_data)
            logger.debug(f"[CAPTURE DEBUG] Figure {fig_num} raw PNG size: {raw_size} bytes")

            # Encode as base64
            img_base64 = base64.b64encode(raw_data).decode('utf-8')
            base64_size = len(img_base64)
            logger.info(f"[CAPTURE DEBUG] Figure {fig_num} captured: raw={raw_size} bytes, base64={base64_size} chars")

            images.append({
                'format': 'png',
                'data': img_base64,
                'figure_num': fig_num,
            })

            buf.close()
            logger.debug(f"[CAPTURE DEBUG] Successfully captured figure {fig_num}")

        except Exception as e:
            logger.error(f"[CAPTURE DEBUG] Error capturing figure {fig_num}: {type(e).__name__}: {e}")
            import traceback
            logger.error(f"[CAPTURE DEBUG] Traceback: {traceback.format_exc()}")

    # Close all figures to free memory
    plt.close('all')

    logger.info(f"[CAPTURE DEBUG] Total captured: {len(images)} matplotlib figure(s)")
    return images


def capture_plotly_figures(
    plotly_figures: list[dict],
    output_format: str = "png",
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Capture registered Plotly figures as PNG and/or HTML.

    Args:
        plotly_figures: List of dicts with 'figure' and 'title' keys
        output_format: "png", "html", or "both"

    Returns:
        Tuple of (images_list, html_outputs_list)
    """
    images = []
    html_outputs = []

    if not PLOTLY_AVAILABLE:
        logger.debug("Plotly not available, skipping figure capture")
        return images, html_outputs

    if not plotly_figures:
        logger.debug("No Plotly figures to capture")
        return images, html_outputs

    logger.info(f"[CAPTURE DEBUG] Capturing {len(plotly_figures)} Plotly figure(s), format={output_format}")

    for idx, fig_data in enumerate(plotly_figures):
        fig = fig_data.get('figure')
        title = fig_data.get('title', f'chart_{idx}')

        if fig is None:
            logger.warning(f"[CAPTURE DEBUG] Plotly figure {idx} is None, skipping")
            continue

        try:
            # Capture as PNG if requested
            if output_format in ("png", "both"):
                try:
                    # Use kaleido for PNG export (must be installed)
                    img_bytes = fig.to_image(format="png", scale=2, engine="kaleido")
                    img_base64 = base64.b64encode(img_bytes).decode('utf-8')
                    images.append({
                        'format': 'png',
                        'data': img_base64,
                        'title': title,
                        'library': 'plotly',
                        'figure_num': idx + 1,
                    })
                    logger.info(f"[CAPTURE DEBUG] Plotly figure '{title}' captured as PNG: {len(img_base64)} chars")
                except Exception as e:
                    logger.error(f"[CAPTURE DEBUG] Failed to capture Plotly figure '{title}' as PNG: {e}")
                    # Fallback: try without kaleido (will fail but log properly)
                    logger.warning("Ensure 'kaleido' is installed for Plotly PNG export")

            # Capture as HTML if requested
            if output_format in ("html", "both"):
                try:
                    html_str = fig.to_html(
                        include_plotlyjs='cdn',  # Use CDN for smaller file size
                        full_html=True,
                        include_mathjax=False,
                    )
                    html_outputs.append({
                        'format': 'html',
                        'data': html_str,
                        'title': title,
                        'library': 'plotly',
                        'figure_num': idx + 1,
                    })
                    logger.info(f"[CAPTURE DEBUG] Plotly figure '{title}' captured as HTML: {len(html_str)} chars")
                except Exception as e:
                    logger.error(f"[CAPTURE DEBUG] Failed to capture Plotly figure '{title}' as HTML: {e}")

        except Exception as e:
            logger.error(f"[CAPTURE DEBUG] Error processing Plotly figure {idx}: {type(e).__name__}: {e}")

    logger.info(f"[CAPTURE DEBUG] Total captured: {len(images)} PNG(s), {len(html_outputs)} HTML(s)")
    return images, html_outputs


def execute_python_code(
    code: str,
    sensor_functions: dict[str, Callable] | None = None,
    timeout_seconds: float = 30.0,
    arduino_commander: Optional["ArduinoCommander"] = None,
    timeseries_store: Optional["TimeSeriesStore"] = None,
    output_format: str = "png",
    use_docker: bool = False,
) -> SandboxOutput:
    """Execute Python code in a sandboxed environment.

    Args:
        code: Python code to execute
        sensor_functions: Optional dict of async sensor functions to include
        timeout_seconds: Maximum execution time (default 30s)
        arduino_commander: Optional ArduinoCommander instance for direct hardware control.
                          Exposes: arduino_send(), arduino_read_sensor(), arduino_schedule()
        timeseries_store: Optional TimeSeriesStore instance for historical data access.
                         Exposes: iterate_readings(), aggregate_readings()
        output_format: Output format for visualizations: "png" (Telegram), "html" (browser), or "both"
        use_docker: If True and Docker is available, execute code in Docker container.
                   Falls back to in-process sandbox if Docker is unavailable.
                   Note: Docker sandbox does not have access to sensor_functions,
                   arduino_commander, or timeseries_store.

    Returns:
        SandboxOutput with stdout, stderr, images, html_outputs, and any errors
    """
    logger.info("[EXECUTE DEBUG] execute_python_code called")
    logger.debug(f"[EXECUTE DEBUG] Code to execute:\n{code[:500]}{'...' if len(code) > 500 else ''}")

    # Try Docker execution if requested
    if use_docker and _docker_sandbox.enabled and _docker_sandbox.is_available():
        logger.info("[EXECUTE DEBUG] Using Docker sandbox for execution")
        output = SandboxOutput()

        # Run async Docker execution in a new event loop
        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(
                _docker_sandbox.execute(code, timeout=int(timeout_seconds))
            )
        finally:
            loop.close()

        output.stdout = result.get("stdout", "")
        output.stderr = result.get("stderr", "")
        if not result.get("success", False):
            output.error = result.get("error", "Docker execution failed")
        return output
    elif use_docker:
        logger.warning("[EXECUTE DEBUG] Docker requested but not available, falling back to in-process sandbox")

    output = SandboxOutput()

    # Build sandbox globals
    sandbox_globals = build_sandbox_globals(
        sensor_functions=sensor_functions,
        arduino_commander=arduino_commander,
        timeseries_store=timeseries_store,
        output_format=output_format,
    )
    sandbox_locals = {}
    logger.debug(f"[EXECUTE DEBUG] Sandbox globals include plt: {'plt' in sandbox_globals}")

    # Check initial matplotlib state
    if MATPLOTLIB_AVAILABLE:
        initial_figs = plt.get_fignums()
        logger.debug(f"[EXECUTE DEBUG] Initial open figures before exec: {initial_figs}")

    # Capture stdout and stderr
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    captured_stdout = io.StringIO()
    captured_stderr = io.StringIO()

    try:
        sys.stdout = captured_stdout
        sys.stderr = captured_stderr

        # Preprocess: Strip import statements as a safety net
        # This catches cases where the LLM generates imports despite being told not to
        import_pattern = r'^\s*(import\s+\w+(\s*,\s*\w+)*(\s+as\s+\w+)?|from\s+\w+(\.\w+)*\s+import\s+.+)\s*$'
        original_lines = code.split('\n')
        filtered_lines = []
        stripped_imports = []
        for line in original_lines:
            if re.match(import_pattern, line):
                stripped_imports.append(line.strip())
            else:
                filtered_lines.append(line)

        if stripped_imports:
            logger.warning(f"[EXECUTE DEBUG] Stripped {len(stripped_imports)} import statement(s): {stripped_imports}")
            # Log the stripped imports but continue with filtered code
            # The sandbox already provides pre-imported modules (plt, np, pd, etc.)

        # Rebuild code from filtered lines (imports removed)
        code = '\n'.join(filtered_lines)
        logger.debug(f"[EXECUTE DEBUG] Filtered code (imports stripped):\n{code[:500]}{'...' if len(code) > 500 else ''}")

        # Execute the filtered code
        # Note: In a production environment, you'd want to use multiprocessing
        # with a timeout, or a proper sandbox like RestrictedPython
        logger.debug("[EXECUTE DEBUG] Starting exec()...")
        exec(code, sandbox_globals, sandbox_locals)
        logger.debug("[EXECUTE DEBUG] exec() completed successfully")

        # Check for a result variable
        if '_result' in sandbox_locals:
            output.result = sandbox_locals['_result']
        elif 'result' in sandbox_locals:
            output.result = sandbox_locals['result']

    except Exception as e:
        output.error = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
        logger.error(f"[EXECUTE DEBUG] Execution error: {output.error}")

    finally:
        # Restore stdout/stderr
        sys.stdout = old_stdout
        sys.stderr = old_stderr

        # Capture output
        output.stdout = captured_stdout.getvalue()
        output.stderr = captured_stderr.getvalue()
        logger.debug(f"[EXECUTE DEBUG] Captured stdout length: {len(output.stdout)}")
        logger.debug(f"[EXECUTE DEBUG] Captured stderr length: {len(output.stderr)}")

        # Check matplotlib state before capture
        if MATPLOTLIB_AVAILABLE:
            pre_capture_figs = plt.get_fignums()
            logger.info(f"[EXECUTE DEBUG] Open figures before capture: {pre_capture_figs}")

        # Capture any matplotlib figures
        logger.info("[EXECUTE DEBUG] Calling capture_matplotlib_figures()...")
        output.images = capture_matplotlib_figures()
        logger.info(f"[EXECUTE DEBUG] Captured {len(output.images)} matplotlib images")

        # Capture any Plotly figures
        plotly_figures = sandbox_globals.get('_plotly_figures', [])
        if plotly_figures:
            logger.info(f"[EXECUTE DEBUG] Calling capture_plotly_figures() with {len(plotly_figures)} figures...")
            plotly_images, plotly_html = capture_plotly_figures(plotly_figures, output_format)
            output.images.extend(plotly_images)
            output.html_outputs.extend(plotly_html)
            logger.info(f"[EXECUTE DEBUG] Captured {len(plotly_images)} Plotly PNG(s), {len(plotly_html)} HTML(s)")

        # Log image details
        for i, img in enumerate(output.images):
            logger.info(f"[EXECUTE DEBUG] Image {i}: format={img.get('format')}, "
                       f"lib={img.get('library', 'matplotlib')}, "
                       f"fig_num={img.get('figure_num')}, "
                       f"data_length={len(img.get('data', ''))}")

    return output


def get_libraries_available() -> dict[str, bool]:
    """Return which optional libraries are available."""
    return {
        'matplotlib': MATPLOTLIB_AVAILABLE,
        'pandas': PANDAS_AVAILABLE,
        'numpy': NUMPY_AVAILABLE,
        'plotly': PLOTLY_AVAILABLE,
        'dashboard': DASHBOARD_AVAILABLE,
    }
