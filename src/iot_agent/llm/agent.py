"""Agentic loop for IoT Sensor Agent."""

import json
import random
from datetime import datetime
from pathlib import Path

import aiofiles
import structlog
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from iot_agent.config import AgentConfig, get_config
from iot_agent.capabilities import (
    CapabilityManifest,
    FeasibilityAssessor,
    CapabilityAwarePromptBuilder,
    ReflectionMemory,
)
from .client import LLMClient, LLMResponse
from .tools import ToolRegistry, create_sensor_tools
from .context_guard import ContextGuard, create_context_guard

logger = structlog.get_logger()


@dataclass
class ToolExecutionGuard:
    """Prevent runaway failures and orphaned tool calls.

    Based on OpenClaw patterns:
    - Track consecutive errors and abort after threshold
    - Ensure every tool_call has a matching tool_result
    - Inject synthetic results for orphaned calls
    """

    max_consecutive_errors: int = 3
    _consecutive_errors: int = field(default=0, init=False)
    _pending_calls: set[str] = field(default_factory=set, init=False)
    _error_messages: list[str] = field(default_factory=list, init=False)

    def on_tool_call(self, call_id: str, tool_name: str):
        """Record that a tool call is pending."""
        self._pending_calls.add(call_id)

    def on_tool_result(self, call_id: str, success: bool, error_msg: str = None):
        """Record tool result and track consecutive errors."""
        self._pending_calls.discard(call_id)

        if success:
            self._consecutive_errors = 0
        else:
            self._consecutive_errors += 1
            if error_msg:
                self._error_messages.append(error_msg)

    def should_abort(self) -> bool:
        """Check if we should abort due to repeated failures."""
        return self._consecutive_errors >= self.max_consecutive_errors

    def get_abort_reason(self) -> str:
        """Get explanation for why we're aborting."""
        return f"Aborting after {self._consecutive_errors} consecutive tool failures. Recent errors: {self._error_messages[-3:]}"

    def get_orphaned_calls(self) -> set[str]:
        """Get tool calls that never received results."""
        return self._pending_calls.copy()

    def reset(self):
        """Reset state for new conversation turn."""
        self._consecutive_errors = 0
        self._pending_calls.clear()
        self._error_messages.clear()

    def inject_synthetic_results(self, orphaned_ids: set[str]) -> list[dict]:
        """Generate synthetic error results for orphaned tool calls.

        This prevents transcript corruption from missing tool_results.
        """
        return [
            {
                "tool_call_id": call_id,
                "content": json.dumps({"error": "Tool call timed out or was interrupted"})
            }
            for call_id in orphaned_ids
        ]


# Status message variations for tools - randomly selected for natural feel

TOOL_STATUS_VARIATIONS = {
    "fetch_url": [
        "lemme check online real quick",
        "checking that now",
        "one sec, looking it up",
        "grabbing that info",
        "hold on, checking",
    ],
    "run_code": [
        "making you a chart",
        "putting together a visual",
        "lemme draw that out",
        "creating something for you",
        "working on a chart",
    ],
    "discover_apis": [
        "looking for data sources",
        "finding where to get that",
        "searching around",
    ],
    "get_iot_apis": [
        "checking what data i can get",
        "looking for sources",
        "finding the right api",
    ],
    "get_api_categories": [
        "seeing what's available",
        "checking options",
    ],
    "read_sensors": [
        "reading the sensors",
        "checking your sensors now",
        "getting fresh readings",
        "one sec, reading",
    ],
    "list_sensors": [
        "seeing what sensors you have",
        "checking what's connected",
    ],
    "get_sensor_history": [
        "looking at the history",
        "checking past readings",
        "pulling up the data",
    ],
    "query_sensor_history": [
        "looking through the history",
        "checking what happened",
        "digging through past data",
    ],
    "check_conditions_for": [
        "checking on that",
        "looking into it",
    ],
    "suggest_missing_sensor": [
        "thinking about that",
        "let me think",
    ],
    "fetch_weather": [
        "checking the weather",
        "looking up the weather",
        "getting weather info",
    ],
    "fetch_air_quality": [
        "checking air quality",
        "looking at air conditions",
    ],
}

# Sometimes just send a single emoji - more human
LONE_EMOJIS = ["🚀", "💯", "🔥", "👀", "🙏", "✨", "🫡", "👍", "🤙", "⚡", "😎", "🫠", "🍆"]


def get_tool_status(tool_name: str) -> str | None:
    """Get a random status message for a tool."""
    variations = TOOL_STATUS_VARIATIONS.get(tool_name)
    if not variations:
        return None

    # ~25% chance to just send a single emoji
    if random.random() < 0.25:
        return random.choice(LONE_EMOJIS)

    return random.choice(variations)

# Type for the callback
ToolCallCallback = Callable[[str, str], Awaitable[None]]  # (tool_name, status_message)


@dataclass
class ImageData:
    """Image data generated by a tool."""

    path: Optional[str] = None
    base64: Optional[str] = None
    tool_name: Optional[str] = None

    @property
    def has_path(self) -> bool:
        """Check if image has a file path."""
        return self.path is not None

    @property
    def has_base64(self) -> bool:
        """Check if image has base64 data."""
        return self.base64 is not None


@dataclass
class AgentResponse:
    """Response from the agent after processing a user message."""

    content: str
    tool_calls_made: list[dict[str, Any]] = field(default_factory=list)
    iterations: int = 0
    error: Optional[str] = None
    images: list[ImageData] = field(default_factory=list)

    @property
    def success(self) -> bool:
        """Check if agent completed successfully."""
        return self.error is None

    @property
    def has_images(self) -> bool:
        """Check if response includes generated images."""
        return len(self.images) > 0


class ConversationMemory:
    """Manages conversation history with a rolling window."""

    def __init__(self, max_size: int = 20, system_prompt: Optional[str] = None):
        """
        Initialize conversation memory.

        Args:
            max_size: Maximum number of messages to keep (excluding system).
            system_prompt: Optional system prompt to always include first.
        """
        self.max_size = max_size
        self.system_prompt = system_prompt
        self._messages: list[dict[str, Any]] = []

    def add(self, message: dict[str, Any]) -> None:
        """
        Add a message to the conversation.

        Args:
            message: Message dict with 'role' and 'content'.
        """
        self._messages.append(message)
        self._trim()

    def add_many(self, messages: list[dict[str, Any]]) -> None:
        """
        Add multiple messages to the conversation.

        Args:
            messages: List of message dicts.
        """
        self._messages.extend(messages)
        self._trim()

    def _trim(self) -> None:
        """Trim messages to max_size, keeping most recent.

        Ensures tool call sequences are not split - a tool response message
        must always be preceded by its corresponding assistant message with
        tool_calls. This prevents errors when falling back to providers like
        Gemini that validate tool call/response pairing.
        """
        if len(self._messages) > self.max_size:
            # Start with the basic trim
            start_idx = len(self._messages) - self.max_size

            # Find a safe cut point that doesn't orphan tool messages
            # Move forward until we find a message that isn't a tool response
            # (i.e., find the first message that can safely start a conversation)
            while start_idx < len(self._messages):
                msg = self._messages[start_idx]
                if msg.get("role") != "tool":
                    # Also check if this is an assistant message with tool_calls
                    # If so, we need to include any following tool responses
                    if msg.get("role") == "assistant" and msg.get("tool_calls"):
                        # This assistant message has tool_calls - it's safe to start here
                        # as long as the following tool responses are included
                        break
                    else:
                        # Safe to start here (user message, or assistant without tool_calls)
                        break
                # This is a tool response - skip it to find a safe start point
                start_idx += 1

            # If we've moved past all messages, just keep the last few
            if start_idx >= len(self._messages):
                start_idx = len(self._messages) - self.max_size
                # As a fallback, at least skip orphaned tool messages at the start
                while start_idx < len(self._messages) - 1:
                    if self._messages[start_idx].get("role") != "tool":
                        break
                    start_idx += 1

            self._messages = self._messages[start_idx:]

    def get_messages(self) -> list[dict[str, Any]]:
        """
        Get all messages including system prompt.

        Returns:
            List of messages for LLM consumption.
        """
        messages = []

        # Add system prompt if configured
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        messages.extend(self._messages)
        return messages

    def clear(self) -> None:
        """Clear all messages (keeps system prompt)."""
        self._messages.clear()

    def __len__(self) -> int:
        """Return number of messages (excluding system)."""
        return len(self._messages)


class SensorAgent:
    """
    Agentic loop for processing user queries about IoT sensors.

    The agent uses an LLM to understand user queries and automatically
    calls sensor tools to gather data, then synthesizes responses.
    """

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        tool_registry: Optional[ToolRegistry] = None,
        config: Optional[AgentConfig] = None,
        on_tool_call: Optional[ToolCallCallback] = None,
        context_guard: Optional[ContextGuard] = None,
    ):
        """
        Initialize the sensor agent.

        Args:
            llm_client: LLM client for chat completions. Creates default if None.
            tool_registry: Tool registry with sensor tools. Creates default if None.
            config: Agent configuration. Uses default if None.
            on_tool_call: Optional callback when a tool is called.
                          Receives (tool_name, status_message) for sending progress updates.
            context_guard: Optional context guard for token limit management.
        """
        self.config = config or get_config().agent
        self.llm_client = llm_client or LLMClient()
        self.tool_registry = tool_registry or create_sensor_tools()
        self.memory = ConversationMemory(
            max_size=self.config.memory_size,
            system_prompt=self.config.system_prompt,
        )
        self.on_tool_call = on_tool_call
        self.execution_guard = ToolExecutionGuard()
        self.context_guard = context_guard

        # Capability system - initialized lazily via _initialize_capabilities
        self.capability_manifest = CapabilityManifest()
        self.reflection_memory = ReflectionMemory()
        self.feasibility_assessor = FeasibilityAssessor(
            self.capability_manifest,
            self.reflection_memory
        )
        self.prompt_builder = CapabilityAwarePromptBuilder(self.capability_manifest)
        self._capabilities_initialized = False

    async def _log_transcript(self, session_id: str, user_message: str, response: "AgentResponse", tool_calls: list[dict] | None = None):
        """Log conversation turn to JSONL transcript."""
        transcript_dir = Path("data/transcripts")
        transcript_dir.mkdir(parents=True, exist_ok=True)

        entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "session_id": session_id,
            "user_message": user_message,
            "response": response.content,
            "tool_calls": tool_calls or [],
            "iterations": getattr(response, 'iterations', 0),
            "success": getattr(response, 'success', True),
        }

        async with aiofiles.open(transcript_dir / f"{session_id}.jsonl", "a") as f:
            await f.write(json.dumps(entry) + "\n")

    @property
    def max_iterations(self) -> int:
        """Maximum iterations for the agentic loop."""
        return self.config.max_iterations

    async def _initialize_capabilities(self):
        """Initialize capability system from registries.

        This method builds the capability manifest from existing sensor and tool
        registries, initializes reflection memory, and sets up the dynamic prompt
        builder. It's called lazily on the first run() call.
        """
        if self._capabilities_initialized:
            return

        # Initialize reflection memory (creates database if needed)
        await self.reflection_memory.initialize()

        # Build manifest from registries
        # Get sensor_registry from tool_registry if available
        sensor_registry = getattr(self.tool_registry, 'sensor_registry', None)
        self.capability_manifest = CapabilityManifest.from_registries(
            sensor_registry,
            self.tool_registry
        )

        # Update feasibility assessor with new manifest
        self.feasibility_assessor = FeasibilityAssessor(
            self.capability_manifest,
            self.reflection_memory
        )

        # Update prompt builder with new manifest
        self.prompt_builder = CapabilityAwarePromptBuilder(self.capability_manifest)

        # Register introspection tool with the manifest
        from .tools import register_introspect_tool
        register_introspect_tool(self.tool_registry, self.capability_manifest)

        self._capabilities_initialized = True
        logger.info("Capability system initialized",
                   sensors=len(self.capability_manifest.sensors),
                   tools=len(self.capability_manifest.tools))

    def _extract_images_from_result(
        self, result: Any, tool_name: str
    ) -> list[ImageData]:
        """
        Extract image data from a tool result.

        Args:
            result: The tool execution result.
            tool_name: Name of the tool that produced the result.

        Returns:
            List of ImageData objects extracted from the result.
        """
        images = []

        if not isinstance(result, dict):
            return images

        # Check for image_path
        if "image_path" in result and result["image_path"]:
            images.append(
                ImageData(
                    path=result["image_path"],
                    tool_name=tool_name,
                )
            )

        # Check for image_base64
        if "image_base64" in result and result["image_base64"]:
            images.append(
                ImageData(
                    base64=result["image_base64"],
                    tool_name=tool_name,
                )
            )

        # Check for images array (e.g., from run_code tool)
        # Format: {"images": [{"data": "base64...", "format": "png", "figure_num": 1}, ...]}
        if "images" in result and isinstance(result["images"], list):
            for img in result["images"]:
                if isinstance(img, dict) and "data" in img and img["data"]:
                    images.append(
                        ImageData(
                            base64=img["data"],
                            tool_name=tool_name,
                        )
                    )

        return images

    async def run(self, user_message: str) -> AgentResponse:
        """
        Process a user message through the agentic loop.

        The loop:
        1. Initialize capabilities if needed
        2. Pre-execution feasibility check
        3. Sends the message to the LLM with tool schemas
        4. If LLM returns tool calls, executes them
        5. Sends tool results back to the LLM
        6. Repeats until no more tool calls or max iterations
        7. Record reflection and return the final text response

        Args:
            user_message: The user's input message.

        Returns:
            AgentResponse with the final content and metadata.
        """
        # Initialize capabilities if needed
        await self._initialize_capabilities()

        # 1. Pre-execution feasibility check
        feasibility = await self.feasibility_assessor.assess(user_message)

        if not feasibility.feasible and feasibility.confidence > 0.8:
            # High confidence it's impossible - decline gracefully
            logger.info(f"Declining infeasible request: {feasibility.decline_message[:100] if feasibility.decline_message else 'N/A'}...")

            # Record the decline
            await self.reflection_memory.record(
                task=user_message,
                outcome="declined",
                reason=f"Missing: {feasibility.missing}"
            )

            response = AgentResponse(
                content=feasibility.decline_message or "I'm not able to help with that request.",
                tool_calls_made=[],
                iterations=0,
            )
            try:
                session_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
                await self._log_transcript(session_id, user_message, response)
            except Exception as e:
                logger.warning(f"Failed to log transcript: {e}")
            return response

        # 2. Use dynamic system prompt
        # Replace the static system prompt with capability-aware version
        dynamic_prompt = self.prompt_builder.build()
        self.memory.system_prompt = dynamic_prompt

        # Add user message to memory
        self.memory.add({"role": "user", "content": user_message})

        tool_calls_made: list[dict[str, Any]] = []
        collected_images: list[ImageData] = []
        iterations = 0

        try:
            while iterations < self.max_iterations:
                iterations += 1
                logger.debug(f"Agent iteration {iterations}/{self.max_iterations}")

                # Get current messages and tool schemas
                messages = self.memory.get_messages()

                # Trim messages if context guard is configured
                if self.context_guard:
                    messages = self.context_guard.trim_messages(messages)

                tools = self.tool_registry.get_schemas()

                # Call LLM
                response = await self.llm_client.chat(messages, tools=tools)

                # Add assistant response to memory
                assistant_message = self.llm_client.format_assistant_message(response)
                self.memory.add(assistant_message)

                # If no tool calls, we're done
                if not response.has_tool_calls:
                    logger.debug("No tool calls, finishing agent loop")
                    # Record successful completion reflection
                    await self.reflection_memory.record(
                        task=user_message,
                        outcome="success",
                        reason="Completed successfully"
                    )
                    agent_response = AgentResponse(
                        content=response.content or "",
                        tool_calls_made=tool_calls_made,
                        iterations=iterations,
                        images=collected_images,
                    )
                    try:
                        session_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
                        await self._log_transcript(session_id, user_message, agent_response, tool_calls_made)
                    except Exception as e:
                        logger.warning(f"Failed to log transcript: {e}")
                    return agent_response

                # Execute tool calls
                tool_results, should_abort = await self._execute_tool_calls(response)

                # Track tool calls made and extract images
                for tc, result in zip(response.tool_calls, tool_results):
                    tool_calls_made.append(
                        {
                            "name": tc.name,
                            "arguments": tc.arguments,
                            "result": result,
                        }
                    )
                    # Extract any images from the result
                    images = self._extract_images_from_result(result, tc.name)
                    if images:
                        logger.debug(
                            f"Extracted {len(images)} image(s) from tool {tc.name}"
                        )
                        collected_images.extend(images)

                # Add tool results to memory
                for tc, result in zip(response.tool_calls, tool_results):
                    tool_message = self.llm_client.format_tool_result(tc.id, result)
                    self.memory.add(tool_message)

                # Handle orphaned calls by injecting synthetic results
                orphaned = self.execution_guard.get_orphaned_calls()
                if orphaned:
                    synthetic_results = self.execution_guard.inject_synthetic_results(orphaned)
                    for synthetic in synthetic_results:
                        self.memory.add({
                            "role": "tool",
                            "tool_call_id": synthetic["tool_call_id"],
                            "content": synthetic["content"],
                        })

                # If we should abort due to consecutive failures, exit the loop
                if should_abort:
                    logger.warning("Exiting agent loop due to consecutive tool failures")
                    # Record failure reflection
                    await self.reflection_memory.record(
                        task=user_message,
                        outcome="failure",
                        reason=self.execution_guard.get_abort_reason()
                    )
                    agent_response = AgentResponse(
                        content="I encountered repeated tool failures and had to stop. Please try again or rephrase your request.",
                        tool_calls_made=tool_calls_made,
                        iterations=iterations,
                        error=self.execution_guard.get_abort_reason(),
                        images=collected_images,
                    )
                    try:
                        session_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
                        await self._log_transcript(session_id, user_message, agent_response, tool_calls_made)
                    except Exception as e:
                        logger.warning(f"Failed to log transcript: {e}")
                    return agent_response

            # Max iterations reached
            logger.warning(f"Agent reached max iterations ({self.max_iterations})")

            # Get final response without tools
            messages = self.memory.get_messages()

            # Trim messages if context guard is configured
            if self.context_guard:
                messages = self.context_guard.trim_messages(messages)

            final_response = await self.llm_client.chat(messages, tools=None)
            self.memory.add(
                self.llm_client.format_assistant_message(final_response)
            )

            # Record partial completion reflection
            await self.reflection_memory.record(
                task=user_message,
                outcome="partial",
                reason=f"Reached max iterations ({self.max_iterations})"
            )

            agent_response = AgentResponse(
                content=final_response.content or "I was unable to complete the request within the iteration limit.",
                tool_calls_made=tool_calls_made,
                iterations=iterations,
                images=collected_images,
            )
            try:
                session_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
                await self._log_transcript(session_id, user_message, agent_response, tool_calls_made)
            except Exception as e:
                logger.warning(f"Failed to log transcript: {e}")
            return agent_response

        except Exception as e:
            logger.error(f"Agent error: {e}")
            # Record failure reflection
            await self.reflection_memory.record(
                task=user_message,
                outcome="failure",
                reason=str(e)
            )
            agent_response = AgentResponse(
                content="",
                tool_calls_made=tool_calls_made,
                iterations=iterations,
                error=str(e),
                images=collected_images,
            )
            try:
                session_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
                await self._log_transcript(session_id, user_message, agent_response, tool_calls_made)
            except Exception as log_e:
                logger.warning(f"Failed to log transcript: {log_e}")
            return agent_response

    async def _execute_tool_calls(
        self, response: LLMResponse
    ) -> tuple[list[Any], bool]:
        """
        Execute all tool calls from an LLM response.

        Args:
            response: LLM response containing tool calls.

        Returns:
            Tuple of (results list, should_abort bool).
            Results may be partial if aborting due to consecutive failures.
        """
        results = []

        # Reset guard for this batch of tool calls
        self.execution_guard.reset()

        for tool_call in response.tool_calls:
            call_id = tool_call.id
            tool_name = tool_call.name

            # Track pending call
            self.execution_guard.on_tool_call(call_id, tool_name)

            logger.info(
                "🔧 LLM calling tool",
                tool=tool_name,
                arguments=tool_call.arguments,
            )

            # Send status callback if configured
            if self.on_tool_call:
                status_msg = get_tool_status(tool_name)
                if status_msg:
                    try:
                        await self.on_tool_call(tool_name, status_msg)
                    except Exception as e:
                        logger.warning(f"Status callback failed: {e}")

            try:
                result = await self.tool_registry.execute(
                    tool_name, tool_call.arguments
                )
                # Determine success based on result content
                success = "error" not in result if isinstance(result, dict) else True
                self.execution_guard.on_tool_result(call_id, success)
                logger.info(
                    "✅ Tool executed successfully",
                    tool=tool_name,
                )
                results.append(result)
            except Exception as e:
                error_msg = str(e)
                self.execution_guard.on_tool_result(call_id, False, error_msg)
                logger.error(
                    "❌ Tool execution error",
                    tool=tool_name,
                    error=error_msg,
                )
                results.append({"error": error_msg})

            # Check if we should abort due to consecutive failures
            if self.execution_guard.should_abort():
                logger.warning(self.execution_guard.get_abort_reason())
                # Add error results for remaining tool calls
                remaining_calls = response.tool_calls[len(results):]
                for remaining_tc in remaining_calls:
                    self.execution_guard.on_tool_call(remaining_tc.id, remaining_tc.name)
                    results.append({"error": "Aborted due to consecutive tool failures"})
                    self.execution_guard.on_tool_result(remaining_tc.id, False, "Aborted")
                return results, True

        # Check for orphaned calls and inject synthetic results if needed
        orphaned = self.execution_guard.get_orphaned_calls()
        if orphaned:
            logger.warning(f"Found {len(orphaned)} orphaned tool calls, injecting synthetic results")
            # Note: synthetic results are for memory injection, not returned here
            # The caller should handle adding them to memory if needed

        return results, False

    async def run_stream(self, user_message: str):
        """
        Process a user message with streaming response.

        Note: Streaming is only applied to the final response,
        tool calls are still executed synchronously.

        Args:
            user_message: The user's input message.

        Yields:
            Chunks of the response as they arrive.
        """
        # Initialize capabilities if needed
        await self._initialize_capabilities()

        # Pre-execution feasibility check
        feasibility = await self.feasibility_assessor.assess(user_message)

        if not feasibility.feasible and feasibility.confidence > 0.8:
            # High confidence it's impossible - decline gracefully
            await self.reflection_memory.record(
                task=user_message,
                outcome="declined",
                reason=f"Missing: {feasibility.missing}"
            )
            yield feasibility.decline_message or "I'm not able to help with that request."
            return

        # Use dynamic system prompt
        dynamic_prompt = self.prompt_builder.build()
        self.memory.system_prompt = dynamic_prompt

        # Add user message to memory
        self.memory.add({"role": "user", "content": user_message})

        iterations = 0

        try:
            while iterations < self.max_iterations:
                iterations += 1

                messages = self.memory.get_messages()

                # Trim messages if context guard is configured
                if self.context_guard:
                    messages = self.context_guard.trim_messages(messages)

                tools = self.tool_registry.get_schemas()

                response = await self.llm_client.chat(messages, tools=tools)
                assistant_message = self.llm_client.format_assistant_message(response)
                self.memory.add(assistant_message)

                if not response.has_tool_calls:
                    # Final response - could implement streaming here
                    yield response.content or ""
                    return

                # Execute tool calls (non-streaming)
                tool_results, should_abort = await self._execute_tool_calls(response)

                for tc, result in zip(response.tool_calls, tool_results):
                    tool_message = self.llm_client.format_tool_result(tc.id, result)
                    self.memory.add(tool_message)

                # Handle orphaned calls by injecting synthetic results
                orphaned = self.execution_guard.get_orphaned_calls()
                if orphaned:
                    synthetic_results = self.execution_guard.inject_synthetic_results(orphaned)
                    for synthetic in synthetic_results:
                        self.memory.add({
                            "role": "tool",
                            "tool_call_id": synthetic["tool_call_id"],
                            "content": synthetic["content"],
                        })

                # If we should abort due to consecutive failures, exit
                if should_abort:
                    yield "I encountered repeated tool failures and had to stop. Please try again."
                    return

            # Max iterations - yield final response
            messages = self.memory.get_messages()

            # Trim messages if context guard is configured
            if self.context_guard:
                messages = self.context_guard.trim_messages(messages)

            final_response = await self.llm_client.chat(messages, tools=None)
            self.memory.add(
                self.llm_client.format_assistant_message(final_response)
            )
            yield final_response.content or ""

        except Exception as e:
            logger.error(f"Agent streaming error: {e}")
            yield f"Error: {e}"

    def clear_memory(self) -> None:
        """Clear conversation memory."""
        self.memory.clear()

    def get_conversation_history(self) -> list[dict[str, Any]]:
        """
        Get the current conversation history.

        Returns:
            List of messages in the conversation.
        """
        return self.memory.get_messages()


async def create_agent(
    use_placeholder_handlers: bool = True,
    sensor_manager: Any = None,
    timeseries_store: Any = None,
    auto_init_store: bool = True,
    **config_kwargs,
) -> SensorAgent:
    """
    Factory function to create a configured SensorAgent.

    Args:
        use_placeholder_handlers: If True, register placeholder handlers
                                   for testing without hardware.
        sensor_manager: Optional SensorOrchestrator for real hardware access.
        timeseries_store: Optional TimeSeriesStore for historical data.
                         If None and auto_init_store is True, creates an in-memory store.
        auto_init_store: If True and timeseries_store is None, automatically
                        create an in-memory TimeSeriesStore for the LLM context.
        **config_kwargs: Additional configuration options.

    Returns:
        Configured SensorAgent instance.
    """
    from iot_agent.config import configure
    from .tools import register_placeholder_handlers

    # Update configuration if needed
    if config_kwargs:
        configure(**config_kwargs)

    # Create tool registry with sensor tools and timeseries_store
    registry = create_sensor_tools(
        sensor_manager=sensor_manager,
        timeseries_store=timeseries_store,
        auto_init_store=auto_init_store,
    )

    # Register placeholder handlers if requested
    if use_placeholder_handlers:
        register_placeholder_handlers(registry)

    # Create and return agent
    return SensorAgent(tool_registry=registry)


# =============================================================================
# Convenience function for simple usage
# =============================================================================

async def ask(question: str, agent: Optional[SensorAgent] = None) -> str:
    """
    Simple interface to ask the sensor agent a question.

    Args:
        question: The question to ask.
        agent: Optional agent instance. Creates new one if None.

    Returns:
        The agent's response text.

    Example:
        >>> import asyncio
        >>> from iot_agent.llm.agent import ask
        >>> response = asyncio.run(ask("What's the current temperature?"))
        >>> print(response)
    """
    if agent is None:
        agent = await create_agent()

    response = await agent.run(question)

    if not response.success:
        raise RuntimeError(f"Agent error: {response.error}")

    return response.content
