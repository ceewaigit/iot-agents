"""
IoT Agent Entry Point

This module initializes all components and runs the Telegram bot.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from typing import TYPE_CHECKING

import structlog

from iot_agent.config import Settings, get_settings
from iot_agent.workspace import WorkspaceManager
from iot_agent.bot.registry import register_bot, unregister_bot
from iot_agent.heartbeat import HeartbeatLoop

if TYPE_CHECKING:
    from aiogram import Dispatcher


def configure_logging(log_level: str = "INFO") -> None:
    """Configure structlog for async-friendly structured logging."""
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.dev.set_exc_info,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(colors=True),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            structlog.stdlib.NAME_TO_LEVEL.get(log_level.upper(), 20)
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


logger = structlog.get_logger()

# Global flag for force exit - must be module-level for signal handler
_force_exit_flag = False


class GracefulShutdown:
    """Handler for graceful shutdown on SIGINT/SIGTERM."""

    def __init__(self) -> None:
        self.shutdown_event = asyncio.Event()
        self._tasks: list[asyncio.Task] = []
        self._dispatcher: Dispatcher | None = None
        self._shutting_down = False
        self._loop: asyncio.AbstractEventLoop | None = None

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Set the event loop for thread-safe operations."""
        self._loop = loop

    def register_task(self, task: asyncio.Task) -> None:
        """Register a task to be cancelled on shutdown."""
        self._tasks.append(task)

    def register_dispatcher(self, dispatcher: Dispatcher) -> None:
        """Register the aiogram dispatcher for proper shutdown."""
        self._dispatcher = dispatcher

    def trigger_shutdown(self) -> None:
        """Trigger shutdown from signal handler."""
        global _force_exit_flag

        if self._shutting_down:
            # Second signal - force immediate exit using os._exit
            # sys.exit() doesn't work reliably from signal handlers in asyncio
            print("\nForced shutdown - killing process immediately", file=sys.stderr)
            _force_exit_flag = True
            # os._exit bypasses all cleanup and exits immediately
            os._exit(1)

        self._shutting_down = True
        print("\nReceived shutdown signal, stopping gracefully... (press Ctrl+C again to force)", file=sys.stderr)

        # Set the shutdown event
        self.shutdown_event.set()

        # Stop dispatcher polling - this is the key to breaking the polling loop
        if self._dispatcher is not None and self._loop is not None:
            # Schedule stop_polling in the event loop
            self._loop.call_soon_threadsafe(self._schedule_stop)

    def _schedule_stop(self) -> None:
        """Schedule the dispatcher stop in the event loop."""
        if self._dispatcher is not None:
            asyncio.create_task(self._stop_dispatcher_safe())

    async def _stop_dispatcher_safe(self) -> None:
        """Stop the dispatcher polling with error handling."""
        try:
            if self._dispatcher is not None:
                await self._dispatcher.stop_polling()
        except Exception as e:
            print(f"Error stopping dispatcher: {e}", file=sys.stderr)

    async def wait_for_shutdown(self) -> None:
        """Wait for shutdown signal."""
        await self.shutdown_event.wait()

    async def cleanup(self, timeout: float = 5.0) -> None:
        """Cancel all registered tasks with a timeout."""
        # First, try to stop dispatcher again if it's still running
        if self._dispatcher is not None:
            try:
                await asyncio.wait_for(self._dispatcher.stop_polling(), timeout=2.0)
            except (asyncio.TimeoutError, Exception):
                pass

        # Cancel all tasks
        for task in self._tasks:
            if not task.done():
                task.cancel()

        # Wait for all tasks with a timeout
        if self._tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*self._tasks, return_exceptions=True),
                    timeout=timeout
                )
            except asyncio.TimeoutError:
                print("Timeout waiting for tasks to cancel, forcing shutdown", file=sys.stderr)


async def main() -> None:
    """
    Main entry point for the IoT Agent.

    Initializes all components in order:
    0. Initialize workspace (file-based state)
    1. Create TimeSeriesStore
    2. Create SensorManager (connect to hardware)
    3. Create ToolRegistry with sensor tools
    4. Create LLMClient
    5. Create SensorAgent
    6. Create and run Telegram bot (register in global registry)
    7. Start heartbeat loop for scheduled behaviors
    """
    # Load settings
    try:
        settings = get_settings()
    except Exception as e:
        print(f"Failed to load settings: {e}")
        print("Please ensure TELEGRAM_BOT_TOKEN is set in environment or .env file")
        sys.exit(1)

    # Configure logging
    configure_logging("INFO")

    await logger.ainfo("Starting IoT Agent")

    # Set up graceful shutdown using asyncio's loop signal handling
    shutdown = GracefulShutdown()
    loop = asyncio.get_running_loop()
    shutdown.set_loop(loop)

    # Use loop.add_signal_handler for proper asyncio signal handling
    # This ensures the signal handler runs in the event loop context
    # Note: add_signal_handler is only available on Unix systems
    if sys.platform != "win32":
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, shutdown.trigger_shutdown)
    else:
        # Fallback for Windows - use signal.signal
        # This is less reliable but provides basic functionality
        def _win_signal_handler(signum: int, frame: object) -> None:
            shutdown.trigger_shutdown()

        signal.signal(signal.SIGINT, _win_signal_handler)
        signal.signal(signal.SIGTERM, _win_signal_handler)

    # Initialize components
    timeseries_store = None
    sensor_manager = None
    workspace = None
    heartbeat = None

    try:
        # 0. Initialize agent workspace (file-based state)
        await logger.ainfo("Initializing workspace")
        workspace = WorkspaceManager()  # Defaults to ~/.iot-agent
        await workspace.ensure_dirs()
        await logger.ainfo("Workspace ready", path=str(workspace.base_path))

        # 1. Create TimeSeriesStore for sensor data persistence
        await logger.ainfo("Initializing TimeSeriesStore")
        from iot_agent.storage.timeseries import TimeSeriesStore

        timeseries_store = TimeSeriesStore(
            data_dir=settings.data_dir,
            max_readings=settings.max_readings_in_memory,
            max_hours=settings.max_hours_retention,
        )
        # Load any existing data from disk
        loaded = await timeseries_store.load_from_disk()
        await logger.ainfo("Loaded readings from disk", count=loaded)

        # 2. Create SensorManager for hardware communication
        await logger.ainfo(
            "Initializing SensorManager",
            use_serial=settings.use_serial,
            ble_device=settings.ble_device_name,
        )
        from iot_agent.hardware.manager import SensorOrchestrator

        sensor_manager = SensorOrchestrator(
            settings=settings,
            timeseries_store=timeseries_store,
        )
        connected = await sensor_manager.connect()

        # Check if we got real hardware or mock fallback
        client = getattr(sensor_manager, '_client', None)
        is_mock = client is not None and type(client).__name__ == 'MockHardwareClient'

        if connected and not is_mock:
            await logger.ainfo("Sensor manager connected successfully to real hardware")
        elif is_mock:
            await logger.awarning(
                "No hardware connected - running without sensor hardware. "
                "Sensor-related queries will return an error. "
                "Other features (weather, air quality, code execution) still work."
            )
        else:
            await logger.awarning(
                "Sensor manager failed to connect - running in degraded mode"
            )

        # 3. Create ToolRegistry with sensor tools
        await logger.ainfo("Setting up ToolRegistry")
        from iot_agent.llm.tools import ToolRegistry

        tool_registry = ToolRegistry(
            sensor_manager=sensor_manager,
            timeseries_store=timeseries_store,
            workspace=workspace,
        )

        # 4. Create LLMClient
        await logger.ainfo(
            "Initializing LLMClient",
            provider=settings.llm_provider,
            model=settings.llm_model,
        )
        from iot_agent.llm.client import LLMClient
        from iot_agent.config import LLMConfig

        # Create LLMConfig from settings
        llm_config = LLMConfig(
            provider=settings.llm_provider,
            model=settings.llm_model,
            openai_api_key=settings.openai_api_key.get_secret_value() if settings.openai_api_key else None,
            anthropic_api_key=settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None,
            cerebras_api_key=settings.cerebras_api_key.get_secret_value() if settings.cerebras_api_key else None,
            gemini_api_key=settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None,
            ollama_base_url=settings.ollama_base_url,
        )
        llm_client = LLMClient(config=llm_config)

        # 5. Create SensorAgent (context guard disabled - Cerebras handles context natively)
        await logger.ainfo("Creating SensorAgent")
        from iot_agent.llm.agent import SensorAgent

        sensor_agent = SensorAgent(
            llm_client=llm_client,
            tool_registry=tool_registry,
            context_guard=None,
        )

        # 6. Create and run Telegram bot
        await logger.ainfo("Creating Telegram bot")
        from iot_agent.bot.app import create_bot, run_bot

        # Get token as string
        token = settings.telegram_bot_token.get_secret_value()

        bot, dispatcher = await create_bot(
            token=token,
            sensor_agent=sensor_agent,
            sensor_manager=sensor_manager,
        )

        # Register bot in global registry for proactive messaging
        register_bot(bot)
        await logger.ainfo("Bot registered in global registry")

        # Register dispatcher for proper shutdown
        shutdown.register_dispatcher(dispatcher)

        await logger.ainfo("Starting bot polling")

        # Run bot in background task
        bot_task = asyncio.create_task(run_bot(bot, dispatcher))
        shutdown.register_task(bot_task)

        # 7. Start heartbeat loop for scheduled behaviors
        await logger.ainfo(
            "Starting heartbeat loop",
            interval_seconds=settings.heartbeat_interval_seconds,
        )
        # Import bot registry module for HeartbeatLoop (it expects the module, not instance)
        from iot_agent.bot import registry as bot_registry_module

        heartbeat = HeartbeatLoop(
            workspace=workspace,
            agent=sensor_agent,
            bot_registry=bot_registry_module,
            interval_seconds=settings.heartbeat_interval_seconds,
        )
        heartbeat_task = await heartbeat.start()
        shutdown.register_task(heartbeat_task)
        await logger.ainfo("Heartbeat loop started")

        # Wait for shutdown signal
        await shutdown.wait_for_shutdown()

        await logger.ainfo("Shutting down...")

    except ImportError as e:
        await logger.aerror(
            "Failed to import required module",
            error=str(e),
            hint="Please ensure all dependencies are installed",
        )
        sys.exit(1)

    except Exception as e:
        await logger.aerror(
            "Failed to initialize components",
            error=str(e),
            exc_info=True,
        )
        sys.exit(1)

    finally:
        # Cleanup with timeout to ensure we don't hang
        await logger.ainfo("Cleaning up resources")

        # Stop heartbeat loop gracefully
        if heartbeat is not None:
            await logger.ainfo("Stopping heartbeat loop")
            try:
                await heartbeat.stop_and_wait(timeout=10.0)
                await logger.ainfo("Heartbeat loop stopped")
            except asyncio.TimeoutError:
                await logger.awarning("Heartbeat loop did not stop within timeout")

        # Unregister bot from global registry
        unregister_bot()

        await shutdown.cleanup(timeout=5.0)

        # Close connections
        if sensor_manager is not None:
            await sensor_manager.disconnect()

        # Rotate old log files
        if timeseries_store is not None:
            removed = await timeseries_store.rotate_files(keep_days=7)
            if removed > 0:
                await logger.ainfo("Removed old data files", count=removed)

        await logger.ainfo("IoT Agent stopped")


def run() -> None:
    """Entry point for the CLI."""
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        # This catches any KeyboardInterrupt that escapes the signal handler
        print("\nShutdown complete", file=sys.stderr)
    except SystemExit:
        # Allow SystemExit to propagate
        raise
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    run()
