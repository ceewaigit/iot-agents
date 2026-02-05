"""Heartbeat loop for executing scheduled behaviors."""

from __future__ import annotations

import asyncio
import html
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import structlog

from .parser import Behavior, BehaviorParseError, parse_behavior, update_last_run
from .schedule import parse_schedule, should_run_now as schedule_should_run_now

if TYPE_CHECKING:
    from iot_agent.llm.agent import SensorAgent
    from iot_agent.workspace import WorkspaceManager

logger = structlog.get_logger()


# =============================================================================
# Schedule Checking
# =============================================================================

def should_run_now(
    schedule: str,
    last_run: datetime | None,
    timezone: str = "UTC",
) -> bool:
    """Check if a behavior should run based on its schedule.

    This function parses the schedule string and determines if the behavior
    should execute at the current time, considering the last run timestamp.

    Args:
        schedule: The schedule specification (e.g., "every day at 21:00").
        last_run: When the behavior was last executed, or None if never.
        timezone: The timezone for schedule interpretation (e.g., "Asia/Singapore").

    Returns:
        True if the behavior should run now, False otherwise.

    Supported schedule formats:
        - "every day at 21:00" or "daily at 9pm"
        - "every monday at 8:00"
        - "every hour" or "every 30 minutes"
        - "in 2 hours" (one-time relative)
        - "at 9pm" (one-time absolute)
    """
    try:
        parsed_schedule = parse_schedule(schedule)
        return schedule_should_run_now(parsed_schedule, last_run, timezone_str=timezone)
    except ValueError as e:
        logger.warning(
            "Failed to parse schedule",
            schedule=schedule,
            error=str(e),
        )
        return False


# =============================================================================
# Bot Registry Protocol
# =============================================================================

@runtime_checkable
class BotRegistry(Protocol):
    """Protocol for bot registry that enables proactive messaging.

    The bot registry provides access to the Telegram bot instance
    for sending messages to users outside of the normal request/response flow.
    """

    async def send_message(self, user_id: int, message: str) -> bool:
        """Send a message to a specific user.

        Args:
            user_id: The Telegram user ID to send to.
            message: The message text to send.

        Returns:
            True if the message was sent successfully, False otherwise.
        """
        ...

    async def send_photo(
        self,
        user_id: int,
        photo_data: bytes | str,
        caption: str | None = None,
    ) -> bool:
        """Send a photo to a specific user.

        Args:
            user_id: The Telegram user ID to send to.
            photo_data: Either bytes of the image or a file path.
            caption: Optional caption for the photo.

        Returns:
            True if the photo was sent successfully, False otherwise.
        """
        ...


# =============================================================================
# Heartbeat Loop
# =============================================================================

class HeartbeatLoop:
    """Core heartbeat loop for executing scheduled proactive behaviors.

    The heartbeat loop runs continuously in the background, periodically
    checking for behaviors that should be executed based on their schedules.
    When a behavior is due, it runs the LLM agent with the behavior's prompt
    and sends any output to the configured user.

    Attributes:
        workspace: The workspace manager for accessing behavior files.
        agent: The LLM agent to execute behaviors with.
        bot_registry: The bot registry for sending proactive messages.
        interval_seconds: How often to check for due behaviors.
    """

    def __init__(
        self,
        workspace: WorkspaceManager,
        agent: SensorAgent,
        bot_registry: BotRegistry,
        interval_seconds: int = 300,  # Default 5 minutes
    ):
        """Initialize the heartbeat loop.

        Args:
            workspace: Workspace manager for file-based state.
            agent: The LLM agent to run behaviors.
            bot_registry: Registry for sending proactive messages.
            interval_seconds: How often to check behaviors (default 5 minutes).
        """
        self.workspace = workspace
        self.agent = agent
        self.bot_registry = bot_registry
        self.interval_seconds = interval_seconds

        self._stopped = False
        self._running = False
        self._task: asyncio.Task[None] | None = None
        self._execution_lock = asyncio.Lock()

        logger.info(
            "HeartbeatLoop initialized",
            interval_seconds=interval_seconds,
        )

    @property
    def is_running(self) -> bool:
        """Check if the heartbeat loop is currently running."""
        return self._running and not self._stopped

    async def start(self) -> asyncio.Task[None]:
        """Start the heartbeat loop as a background task.

        Returns:
            The asyncio task running the loop.

        Raises:
            RuntimeError: If the loop is already running.
        """
        if self._running:
            raise RuntimeError("HeartbeatLoop is already running")

        self._stopped = False
        self._task = asyncio.create_task(self.run(), name="heartbeat-loop")
        return self._task

    async def run(self) -> None:
        """Main heartbeat loop - runs forever until stopped.

        This method runs continuously, sleeping for the configured interval
        between behavior checks. It handles errors gracefully, ensuring
        that individual behavior failures don't stop the entire loop.
        """
        self._running = True
        logger.info(
            "HeartbeatLoop started",
            interval_seconds=self.interval_seconds,
        )

        try:
            while not self._stopped:
                # Sleep first, then check behaviors
                # This gives the system time to start up before first check
                try:
                    await asyncio.sleep(self.interval_seconds)
                except asyncio.CancelledError:
                    logger.info("HeartbeatLoop sleep cancelled")
                    break

                if self._stopped:
                    break

                try:
                    await self._check_behaviors()
                except Exception as e:
                    # Log but don't crash the loop on behavior check errors
                    logger.error(
                        "Error in behavior check cycle",
                        error=str(e),
                        exc_info=True,
                    )

        finally:
            self._running = False
            logger.info("HeartbeatLoop stopped")

    async def _check_behaviors(self) -> None:
        """Check all behaviors and execute those that are due.

        This method lists all behavior files in the workspace, parses them,
        and executes any that should run based on their schedule.
        """
        logger.debug("Checking scheduled behaviors")

        try:
            behavior_files = await self.workspace.list("behaviors/")
        except Exception as e:
            logger.warning(
                "Failed to list behaviors directory",
                error=str(e),
            )
            return

        if not behavior_files:
            logger.debug("No behavior files found")
            return

        for filename in behavior_files:
            if filename.endswith(".md"):
                try:
                    await self._maybe_execute(filename)
                except Exception as e:
                    # Log and continue - one bad behavior shouldn't stop others
                    logger.error(
                        "Error processing behavior file",
                        filename=filename,
                        error=str(e),
                        exc_info=True,
                    )

    async def _maybe_execute(self, filename: str) -> None:
        """Check if a behavior should run and execute if due.

        Args:
            filename: The behavior file name (without path prefix).
        """
        filepath = f"behaviors/{filename}"

        try:
            content = await self.workspace.read(filepath)
        except Exception as e:
            logger.warning(
                "Failed to read behavior file",
                filename=filename,
                error=str(e),
            )
            return

        try:
            behavior = parse_behavior(content, filename)
        except BehaviorParseError as e:
            logger.warning(
                "Failed to parse behavior file",
                filename=filename,
                error=str(e),
            )
            return

        # Skip disabled behaviors
        if not behavior.enabled:
            logger.debug(
                "Skipping disabled behavior",
                name=behavior.name,
                filename=filename,
            )
            return

        # Check if behavior should run now
        if should_run_now(behavior.schedule, behavior.last_run, behavior.timezone):
            logger.info(
                "Behavior is due, executing",
                name=behavior.name,
                schedule=behavior.schedule,
                last_run=behavior.last_run,
                timezone=behavior.timezone,
            )
            await self._execute_behavior(behavior, filename)
        else:
            logger.debug(
                "Behavior not due",
                name=behavior.name,
                schedule=behavior.schedule,
                last_run=behavior.last_run,
                timezone=behavior.timezone,
            )

    async def _execute_behavior(self, behavior: Behavior, filename: str) -> None:
        """Run the LLM agent with the behavior's prompt.

        This method:
        1. Sets up the execution context (user_id for messaging)
        2. Runs the agent with the behavior's prompt
        3. Sends the result to the user via the bot registry
        4. Updates the last_run timestamp in the behavior file
        5. Logs the execution

        Args:
            behavior: The parsed behavior to execute.
            filename: The behavior file name (for updating last_run).
        """
        # Use lock to prevent concurrent executions of the same behavior
        async with self._execution_lock:
            start_time = datetime.now(timezone.utc)

            logger.info(
                "Executing behavior",
                name=behavior.name,
                user_id=behavior.user_id,
                description=behavior.description,
            )

            try:
                # Create a context message that includes the behavior instructions
                context_prompt = (
                    f"[SCHEDULED BEHAVIOR: {behavior.name}]\n"
                    f"[Description: {behavior.description}]\n\n"
                    f"{behavior.prompt}"
                )

                # Run the agent with the behavior's prompt
                response = await self.agent.run(context_prompt)

                if not response.success:
                    logger.error(
                        "Behavior execution failed",
                        name=behavior.name,
                        error=response.error,
                    )
                    # Still update last_run to prevent repeated failures
                    await self._update_last_run(filename, start_time)
                    return

                # Send the result to the user
                if response.content:
                    safe_content = html.escape(response.content)
                    success = await self.bot_registry.send_message(
                        behavior.user_id,
                        safe_content,
                    )

                    if not success:
                        logger.warning(
                            "Failed to send behavior result to user",
                            name=behavior.name,
                            user_id=behavior.user_id,
                        )

                # Send any images generated by the agent
                for image in response.images:
                    try:
                        if image.has_path:
                            await self.bot_registry.send_photo(
                                behavior.user_id,
                                image.path,
                            )
                        elif image.has_base64:
                            import base64
                            image_bytes = base64.b64decode(image.base64)
                            await self.bot_registry.send_photo(
                                behavior.user_id,
                                image_bytes,
                            )
                    except Exception as e:
                        logger.warning(
                            "Failed to send behavior image",
                            name=behavior.name,
                            error=str(e),
                        )

                # Update last_run timestamp
                await self._update_last_run(filename, start_time)

                execution_time = (datetime.now(timezone.utc) - start_time).total_seconds()
                logger.info(
                    "Behavior executed successfully",
                    name=behavior.name,
                    user_id=behavior.user_id,
                    execution_time_seconds=execution_time,
                    tool_calls=len(response.tool_calls_made),
                    iterations=response.iterations,
                )

            except Exception as e:
                logger.error(
                    "Unexpected error executing behavior",
                    name=behavior.name,
                    error=str(e),
                    exc_info=True,
                )
                # Still update last_run to prevent rapid retry loops
                await self._update_last_run(filename, start_time)

    async def _update_last_run(
        self,
        filename: str,
        run_time: datetime,
    ) -> None:
        """Update the last_run timestamp in a behavior file.

        Args:
            filename: The behavior file name.
            run_time: The timestamp to set as last_run.
        """
        filepath = f"behaviors/{filename}"

        try:
            content = await self.workspace.read(filepath)
            updated_content = update_last_run(content, run_time)
            await self.workspace.write(filepath, updated_content)

            logger.debug(
                "Updated behavior last_run",
                filename=filename,
                last_run=run_time.isoformat(),
            )

        except Exception as e:
            logger.warning(
                "Failed to update behavior last_run",
                filename=filename,
                error=str(e),
            )

    def stop(self) -> None:
        """Stop the heartbeat loop gracefully.

        This method signals the loop to stop after completing its current
        iteration. The loop will exit cleanly without interrupting any
        ongoing behavior execution.
        """
        logger.info("Stopping HeartbeatLoop")
        self._stopped = True

        # Cancel the task if it's waiting in sleep
        if self._task and not self._task.done():
            self._task.cancel()

    async def stop_and_wait(self, timeout: float = 30.0) -> None:
        """Stop the heartbeat loop and wait for it to finish.

        Args:
            timeout: Maximum seconds to wait for the loop to stop.

        Raises:
            asyncio.TimeoutError: If the loop doesn't stop within timeout.
        """
        self.stop()

        if self._task:
            try:
                await asyncio.wait_for(self._task, timeout=timeout)
            except asyncio.CancelledError:
                pass  # Expected when cancelling
            except asyncio.TimeoutError:
                logger.warning(
                    "HeartbeatLoop did not stop within timeout",
                    timeout=timeout,
                )
                raise

    async def run_behavior_now(self, filename: str) -> bool:
        """Manually trigger a specific behavior to run immediately.

        This is useful for testing or manual intervention.

        Args:
            filename: The behavior file name (e.g., "daily_summary.md").

        Returns:
            True if the behavior was found and executed, False otherwise.
        """
        if not filename.endswith(".md"):
            filename = f"{filename}.md"

        filepath = f"behaviors/{filename}"

        try:
            content = await self.workspace.read(filepath)
        except Exception as e:
            logger.error(
                "Failed to read behavior for manual execution",
                filename=filename,
                error=str(e),
            )
            return False

        try:
            behavior = parse_behavior(content, filename)
        except BehaviorParseError as e:
            logger.error(
                "Failed to parse behavior for manual execution",
                filename=filename,
                error=str(e),
            )
            return False

        await self._execute_behavior(behavior, filename)
        return True

    async def list_behaviors(self) -> list[dict[str, Any]]:
        """List all behaviors with their current status.

        Returns:
            List of behavior info dictionaries containing:
            - name: The behavior name
            - filename: The file name
            - schedule: The schedule specification
            - enabled: Whether the behavior is enabled
            - last_run: ISO timestamp of last execution or None
            - user_id: The target user ID
            - description: The behavior description
        """
        behaviors = []

        try:
            behavior_files = await self.workspace.list("behaviors/")
        except Exception:
            return behaviors

        for filename in behavior_files:
            if not filename.endswith(".md"):
                continue

            try:
                content = await self.workspace.read(f"behaviors/{filename}")
                behavior = parse_behavior(content, filename)

                behaviors.append({
                    "name": behavior.name,
                    "filename": filename,
                    "schedule": behavior.schedule,
                    "enabled": behavior.enabled,
                    "last_run": behavior.last_run.isoformat() if behavior.last_run else None,
                    "user_id": behavior.user_id,
                    "description": behavior.description,
                    "timezone": behavior.timezone,
                })

            except Exception as e:
                logger.warning(
                    "Failed to parse behavior for listing",
                    filename=filename,
                    error=str(e),
                )
                behaviors.append({
                    "filename": filename,
                    "error": str(e),
                })

        return behaviors
