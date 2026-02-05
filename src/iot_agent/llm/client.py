"""LiteLLM wrapper for IoT Agent."""

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Optional

import litellm
import json_repair

from iot_agent.config import LLMConfig, get_config
from iot_agent.llm.key_rotator import KeyRotator
from iot_agent.llm.model_rotator import ModelRotator, CEREBRAS_MODELS

logger = logging.getLogger(__name__)


@dataclass
class ToolCall:
    """Represents a tool call from the LLM."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    """Standardized response from the LLM."""

    content: Optional[str]
    tool_calls: Optional[list[ToolCall]]
    raw_response: Any
    finish_reason: Optional[str] = None

    @property
    def has_tool_calls(self) -> bool:
        """Check if response contains tool calls."""
        return self.tool_calls is not None and len(self.tool_calls) > 0


class LLMClient:
    """LiteLLM wrapper supporting multiple providers."""

    @staticmethod
    def _sanitize_messages_for_gemini(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Sanitize message history for Gemini's strict ordering requirements.

        Gemini requires:
        1. A function_call (assistant with tool_calls) must come immediately after
           a user message or a function response (tool message)
        2. No consecutive assistant messages
        3. Tool results must follow their corresponding tool calls

        This method restructures the conversation history to comply with these rules
        by condensing or removing problematic message sequences.

        Args:
            messages: Original message list in OpenAI format.

        Returns:
            Sanitized message list compatible with Gemini.
        """
        if not messages:
            return messages

        sanitized: list[dict[str, Any]] = []

        for i, msg in enumerate(messages):
            role = msg.get("role")

            # Always include system messages
            if role == "system":
                sanitized.append(msg)
                continue

            # Always include user messages
            if role == "user":
                # If previous message was an assistant without tool_calls,
                # and the one before that was also assistant, we're fine.
                # User messages are always valid.
                sanitized.append(msg)
                continue

            # Handle assistant messages
            if role == "assistant":
                has_tool_calls = bool(msg.get("tool_calls"))

                # Find the last non-system message in sanitized
                last_non_system = None
                last_non_system_idx = None
                for j in range(len(sanitized) - 1, -1, -1):
                    if sanitized[j].get("role") != "system":
                        last_non_system = sanitized[j]
                        last_non_system_idx = j
                        break

                if has_tool_calls:
                    # Assistant with tool_calls must come after user or tool message
                    if last_non_system is None:
                        # No previous message - skip this (shouldn't happen normally)
                        logger.warning(
                            "Gemini sanitizer: Skipping orphaned assistant tool_calls at start"
                        )
                        continue

                    last_role = last_non_system.get("role")

                    if last_role in ("user", "tool"):
                        # Valid position - include it
                        sanitized.append(msg)
                    elif last_role == "assistant":
                        # Consecutive assistant messages - merge or condense
                        # If the previous assistant has content, combine them
                        prev_content = last_non_system.get("content") or ""
                        curr_content = msg.get("content") or ""

                        # Replace the previous assistant with one that has tool_calls
                        # Gemini cares more about tool_calls placement than content continuity
                        combined_content = prev_content
                        if curr_content and prev_content:
                            combined_content = f"{prev_content}\n{curr_content}"
                        elif curr_content:
                            combined_content = curr_content

                        merged_msg = {
                            "role": "assistant",
                            "content": combined_content or None,
                            "tool_calls": msg.get("tool_calls"),
                        }
                        sanitized[last_non_system_idx] = merged_msg
                        logger.debug(
                            "Gemini sanitizer: Merged consecutive assistant messages"
                        )
                    else:
                        # Unexpected role - include anyway
                        sanitized.append(msg)
                else:
                    # Assistant without tool_calls
                    if last_non_system and last_non_system.get("role") == "assistant":
                        # Consecutive assistant messages without tool_calls
                        # Merge content into the previous one
                        prev_content = last_non_system.get("content") or ""
                        curr_content = msg.get("content") or ""

                        if curr_content:
                            combined = f"{prev_content}\n{curr_content}" if prev_content else curr_content
                            sanitized[last_non_system_idx] = {
                                "role": "assistant",
                                "content": combined,
                                "tool_calls": last_non_system.get("tool_calls"),
                            }
                            logger.debug(
                                "Gemini sanitizer: Merged assistant content into previous"
                            )
                        # If no current content, just keep the previous one as-is
                    else:
                        sanitized.append(msg)
                continue

            # Handle tool messages
            if role == "tool":
                # Tool messages must follow an assistant with tool_calls
                # Find if there's a pending tool_call we're responding to
                last_non_system = None
                for j in range(len(sanitized) - 1, -1, -1):
                    if sanitized[j].get("role") != "system":
                        last_non_system = sanitized[j]
                        break

                if last_non_system is None:
                    # No previous message - skip orphaned tool result
                    logger.warning(
                        "Gemini sanitizer: Skipping orphaned tool result at start"
                    )
                    continue

                last_role = last_non_system.get("role")

                if last_role == "assistant" and last_non_system.get("tool_calls"):
                    # Valid - tool result following assistant with tool_calls
                    sanitized.append(msg)
                elif last_role == "tool":
                    # Multiple tool results in a row is fine (parallel tool calls)
                    sanitized.append(msg)
                else:
                    # Tool result without preceding tool_call - skip it
                    logger.warning(
                        f"Gemini sanitizer: Skipping orphaned tool result (last_role={last_role})"
                    )
                    continue

                continue

            # Unknown role - include as-is
            sanitized.append(msg)

        # Final validation pass: ensure we don't end with an orphaned state
        # If we end with assistant+tool_calls but no tool results, that's okay
        # (Gemini will understand we're asking it to make tool calls)

        # However, ensure we have at least one user message for valid conversation
        has_user = any(m.get("role") == "user" for m in sanitized)
        if not has_user:
            logger.warning(
                "Gemini sanitizer: No user message found, conversation may be invalid"
            )

        return sanitized

    @staticmethod
    def _extract_json_payload_from_content(content: str) -> str | None:
        """Extract a JSON payload from model content.

        Some models/providers don't support native tool calling and instead
        emit JSON tool-call objects as plain text (sometimes in ```json fences).
        """
        if not content:
            return None

        text = content.strip()
        if not text:
            return None

        if text.startswith("```"):
            # Support ```json\n{...}\n``` and ```\n{...}\n```
            first_newline = text.find("\n")
            if first_newline == -1:
                return None
            # Find closing fence from the end
            closing = text.rfind("```")
            if closing <= first_newline:
                return None
            inner = text[first_newline + 1 : closing].strip()
            return inner or None

        return text

    @staticmethod
    def _parse_tool_calls_from_content(content: str) -> Optional[list[ToolCall]]:
        """Best-effort parse of tool calls encoded as JSON in `content`."""
        payload = LLMClient._extract_json_payload_from_content(content)
        if not payload:
            return None

        if not (payload.startswith("{") or payload.startswith("[")):
            return None

        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            # Try json_repair for malformed payloads
            try:
                data = json_repair.repair_json(payload, return_objects=True)
                if isinstance(data, str):
                    data = json.loads(data)
            except Exception:
                return None

        def _coerce_args(value: Any) -> dict[str, Any] | None:
            """Coerce arguments to dict, returning None if parsing fails completely."""
            if value is None:
                return {}
            if isinstance(value, dict):
                return value
            if isinstance(value, str):
                # Try standard parsing first
                try:
                    parsed = json.loads(value)
                    return parsed if isinstance(parsed, dict) else {}
                except json.JSONDecodeError:
                    pass
                # Try json_repair for malformed JSON
                try:
                    repaired = json_repair.repair_json(value, return_objects=True)
                    if isinstance(repaired, dict):
                        return repaired
                    if isinstance(repaired, str):
                        parsed = json.loads(repaired)
                        return parsed if isinstance(parsed, dict) else {}
                except Exception:
                    pass
                # Return None to indicate unparseable (caller can decide to skip)
                return None
            return {}

        def _extract_call(obj: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
            # Common "manual tool call" formats we want to tolerate:
            # 1) {"type":"function","name":"list_behaviors","parameters":{...}}
            # 2) {"type":"function","function":{"name":"list_behaviors","arguments":"{...}"}}
            # 3) {"tool_calls":[{"type":"function","function":{...}}, ...]}
            # Returns (name, args) where args is None if parsing failed completely
            name = None
            args: dict[str, Any] | None = {}

            if isinstance(obj.get("function"), dict):
                fn = obj["function"]
                name = fn.get("name") if isinstance(fn.get("name"), str) else None
                args = _coerce_args(fn.get("arguments"))
            else:
                if isinstance(obj.get("name"), str):
                    name = obj["name"]
                elif isinstance(obj.get("tool_name"), str):
                    name = obj["tool_name"]
                args = _coerce_args(obj.get("arguments"))
                # Only try parameters if arguments was empty dict (not None which means parse failure)
                if args is not None and not args:
                    args = _coerce_args(obj.get("parameters"))

            # Require explicit intent to call a function/tool
            if obj.get("type") not in (None, "function", "tool"):
                return (None, {})

            return (name, args)

        objects: list[dict[str, Any]] = []
        if isinstance(data, dict) and isinstance(data.get("tool_calls"), list):
            objects = [o for o in data["tool_calls"] if isinstance(o, dict)]
        elif isinstance(data, dict):
            objects = [data]
        elif isinstance(data, list):
            objects = [o for o in data if isinstance(o, dict)]
        else:
            return None

        tool_calls: list[ToolCall] = []
        for idx, obj in enumerate(objects):
            name, args = _extract_call(obj)
            if not name:
                continue
            # Skip tool calls with unparseable arguments (args is None)
            if args is None:
                logger.warning(
                    f"Skipping tool call '{name}' from content due to unparseable arguments"
                )
                continue
            tool_calls.append(
                ToolCall(
                    id=f"content_tool_call_{idx}",
                    name=name,
                    arguments=args,
                )
            )

        return tool_calls or None

    def __init__(self, config: Optional[LLMConfig] = None):
        """
        Initialize the LLM client.

        Args:
            config: LLM configuration. Uses default config if not provided.
        """
        self.config = config or get_config().llm
        self._key_rotator: KeyRotator | None = None
        self._model_rotator: ModelRotator | None = None

        if self.config.provider == "cerebras":
            # Initialize key rotator for API key rotation (30s base cooldown with exponential backoff)
            try:
                self._key_rotator = KeyRotator("CEREBRAS_API_KEY", cooldown_seconds=30.0)
                logger.info(f"Loaded {self._key_rotator.total_count} Cerebras API keys for rotation")
            except (ValueError, RuntimeError):
                # Fall back to single key from config
                pass

            # Initialize model rotator for model cycling on rate limits
            self._model_rotator = ModelRotator(cooldown_seconds=30.0)
            logger.info(f"Loaded {self._model_rotator.total_count} Cerebras models for rotation: {', '.join(self._model_rotator.all_models)}")

        # Configure fallback providers (used when primary provider fails)
        self._fallback_providers: list[str] = []
        if self.config.gemini_api_key:
            self._fallback_providers.append("gemini/gemini-3-flash-preview")

        self._configure_litellm()

        # Pre-warm fallback providers for instant failover
        self._prewarm_fallbacks()

    def _configure_litellm(self) -> None:
        """Configure LiteLLM based on provider settings."""
        # Set API keys
        if self.config.openai_api_key:
            litellm.openai_key = self.config.openai_api_key

        if self.config.anthropic_api_key:
            litellm.anthropic_key = self.config.anthropic_api_key

        # Configure Ollama if needed
        if self.config.provider == "ollama":
            litellm.api_base = self.config.ollama_base_url

        # Configure Cerebras if needed
        if self.config.cerebras_api_key:
            os.environ["CEREBRAS_API_KEY"] = self.config.cerebras_api_key

        # Configure Gemini if needed
        if self.config.gemini_api_key:
            os.environ["GEMINI_API_KEY"] = self.config.gemini_api_key

        # Enable verbose logging in debug mode
        litellm.set_verbose = logger.isEnabledFor(logging.DEBUG)

    def _prewarm_fallbacks(self) -> None:
        """Pre-warm fallback provider clients for instant failover.

        Initializes the Gemini client eagerly (instead of lazily) so that
        failover to Gemini is instant when the primary provider is exhausted.
        """
        if self.config.gemini_api_key and "gemini/gemini-3-flash-preview" in self._fallback_providers:
            try:
                # Pre-initialize the Gemini client by accessing litellm's internal client cache
                # This triggers lazy initialization now rather than at failover time
                import google.generativeai as genai
                genai.configure(api_key=self.config.gemini_api_key)
                logger.info("Pre-warmed Gemini fallback client for instant failover")
            except ImportError:
                logger.debug("google-generativeai not installed, Gemini warmup skipped")
            except Exception as e:
                logger.warning(f"Failed to pre-warm Gemini client: {e}")

    def _parse_tool_calls(self, response: Any) -> Optional[list[ToolCall]]:
        """
        Parse tool calls from LLM response.

        Uses json_repair to handle malformed JSON from LLMs (common with code
        arguments containing unescaped newlines, special characters, etc.).

        If parsing still fails after repair, the tool call is SKIPPED rather
        than called with empty arguments (which would cause "missing required
        argument" errors).

        Args:
            response: Raw LiteLLM response.

        Returns:
            List of ToolCall objects or None if no tool calls.
        """
        message = response.choices[0].message

        if not hasattr(message, "tool_calls") or message.tool_calls is None:
            return None

        tool_calls = []
        for tc in message.tool_calls:
            # Parse arguments from JSON string
            args = self._parse_json_arguments(tc.function.arguments, tc.function.name)

            # Skip tool calls where argument parsing failed completely
            # This prevents calling tools with empty {} when required args are missing
            if args is None:
                logger.warning(
                    f"Skipping tool call '{tc.function.name}' due to unparseable arguments"
                )
                continue

            tool_calls.append(
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=args,
                )
            )

        return tool_calls if tool_calls else None

    def _parse_json_arguments(self, raw_args: str, tool_name: str) -> Optional[dict[str, Any]]:
        """
        Parse JSON arguments with robust error recovery.

        Uses a multi-stage approach:
        1. Try standard json.loads first (fastest path for valid JSON)
        2. Use json_repair library for malformed JSON (handles LLM quirks)
        3. Try manual repairs for common issues (unescaped newlines in strings)
        4. Return None if all attempts fail (caller should skip the tool call)

        Args:
            raw_args: Raw JSON string from LLM tool call
            tool_name: Name of the tool (for logging)

        Returns:
            Parsed arguments dict, or None if parsing failed completely
        """
        if not raw_args or raw_args.strip() == "":
            return {}

        # Stage 1: Try standard parsing first (handles 95%+ of cases)
        try:
            result = json.loads(raw_args)
            if isinstance(result, dict):
                return result
            logger.warning(
                f"Tool '{tool_name}' arguments parsed to non-dict type: {type(result)}"
            )
            return {}
        except json.JSONDecodeError:
            pass

        # Stage 2: Use json_repair library (designed for LLM output)
        # This handles: missing quotes, trailing commas, unescaped chars, etc.
        try:
            repaired = json_repair.repair_json(raw_args, return_objects=True)
            if isinstance(repaired, dict):
                logger.info(
                    f"Successfully repaired malformed JSON for tool '{tool_name}'"
                )
                return repaired
            elif isinstance(repaired, str):
                # repair_json returned a string, try to parse it
                result = json.loads(repaired)
                if isinstance(result, dict):
                    logger.info(
                        f"Successfully repaired malformed JSON for tool '{tool_name}'"
                    )
                    return result
        except Exception as e:
            logger.debug(f"json_repair failed for tool '{tool_name}': {e}")

        # Stage 3: Manual repair for specific patterns
        # Handle literal newlines in string values (common in code arguments)
        try:
            # Fix unescaped newlines inside JSON strings
            fixed = self._fix_unescaped_newlines_in_strings(raw_args)
            if fixed != raw_args:
                result = json.loads(fixed)
                if isinstance(result, dict):
                    logger.info(
                        f"Fixed unescaped newlines in JSON for tool '{tool_name}'"
                    )
                    return result
        except Exception as e:
            logger.debug(f"Manual newline fix failed for tool '{tool_name}': {e}")

        # Stage 4: All parsing attempts failed
        # Log the first 500 chars for debugging (truncate to avoid log spam)
        preview = raw_args[:500] + "..." if len(raw_args) > 500 else raw_args
        logger.error(
            f"Failed to parse tool arguments for '{tool_name}' after all repair attempts. "
            f"Raw args preview: {preview}"
        )
        return None

    def _fix_unescaped_newlines_in_strings(self, json_str: str) -> str:
        """
        Fix unescaped newlines that appear inside JSON string values.

        LLMs sometimes output JSON with literal newlines in string values instead
        of escaped \\n. This function attempts to fix that while preserving the
        JSON structure.

        Args:
            json_str: Raw JSON string that may have unescaped newlines

        Returns:
            JSON string with newlines properly escaped inside string values
        """
        # Strategy: Find string values and escape any literal newlines within them
        # This is a simplified approach that handles the most common case:
        # {"code": "line1\nline2"} where the newline is literal

        result = []
        in_string = False
        escape_next = False
        i = 0

        while i < len(json_str):
            char = json_str[i]

            if escape_next:
                result.append(char)
                escape_next = False
                i += 1
                continue

            if char == '\\':
                result.append(char)
                escape_next = True
                i += 1
                continue

            if char == '"':
                in_string = not in_string
                result.append(char)
                i += 1
                continue

            # If we're inside a string and hit a literal newline, escape it
            if in_string and char == '\n':
                result.append('\\n')
                i += 1
                continue

            if in_string and char == '\r':
                # Handle \r\n (Windows) or lone \r
                if i + 1 < len(json_str) and json_str[i + 1] == '\n':
                    result.append('\\n')
                    i += 2
                    continue
                else:
                    result.append('\\n')
                    i += 1
                    continue

            # Handle tab characters inside strings
            if in_string and char == '\t':
                result.append('\\t')
                i += 1
                continue

            result.append(char)
            i += 1

        return ''.join(result)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
    ) -> LLMResponse:
        """
        Send a chat completion request to the LLM.

        Uses a two-level rotation strategy for Cerebras:
        1. Outer loop: Rotate through models (llama-3.3-70b, qwen-3-32b, etc.)
        2. Inner loop: Rotate through API keys for each model

        When rate limited on all keys for a model, moves to next model.
        When all models exhausted, falls back to other providers (Gemini).

        Args:
            messages: List of message dicts with 'role' and 'content'.
            tools: Optional list of tool schemas in OpenAI format.

        Returns:
            Standardized LLMResponse object.

        Raises:
            Exception: If all providers fail.
        """
        last_error = None

        # For Cerebras with model rotation
        if self.config.provider == "cerebras" and self._model_rotator:
            result = await self._chat_with_model_rotation(messages, tools)
            if result is not None:
                return result
            # If None returned, all models exhausted - fall through to fallbacks

        # For non-Cerebras or single model fallback
        elif not self._model_rotator:
            model = self.config.get_model_string()
            max_retries = self._key_rotator.total_count if self._key_rotator else 1

            for attempt in range(max_retries):
                api_key = None
                if self._key_rotator:
                    try:
                        api_key = self._key_rotator.get_next_key()
                    except RuntimeError as e:
                        logger.warning(f"All API keys exhausted: {e}")
                        break

                try:
                    response = await self._make_request(model, messages, tools, api_key)
                    # Reset backoff counter for the successful key
                    if self._key_rotator and api_key:
                        self._key_rotator.mark_success(api_key)
                    return response
                except Exception as e:
                    last_error = e
                    error_str = str(e).lower()
                    is_rate_limit = "rate" in error_str or "traffic" in error_str or "capacity" in error_str
                    # Treat server errors (502, 503, 504) as transient and retryable
                    is_server_error = "502" in error_str or "503" in error_str or "504" in error_str or "bad gateway" in error_str or "service unavailable" in error_str

                    if (is_rate_limit or is_server_error) and self._key_rotator and api_key:
                        self._key_rotator.mark_exhausted(api_key)
                        error_type = "rate limited" if is_rate_limit else "server error"
                        logger.warning(f"{error_type.capitalize()} on key, trying next ({self._key_rotator.available_count} keys remaining)")
                        continue
                    elif is_server_error:
                        # Server error without key rotation - break to try fallbacks
                        logger.warning(f"Server error on primary provider: {e}")
                        break
                    else:
                        # Non-retryable error - break to try fallbacks
                        logger.error(f"LLM request failed: {e}")
                        break

        # All primary options exhausted - try fallback providers
        logger.warning("All Cerebras models/keys exhausted, trying fallback providers")

        for fallback_model in self._fallback_providers:
            try:
                logger.info(f"Trying fallback provider: {fallback_model}")

                # Sanitize messages for Gemini's strict ordering requirements
                if fallback_model.startswith("gemini/"):
                    sanitized_messages = self._sanitize_messages_for_gemini(messages)
                    logger.debug(
                        f"Sanitized {len(messages)} messages to {len(sanitized_messages)} for Gemini"
                    )
                else:
                    sanitized_messages = messages

                return await self._make_request(fallback_model, sanitized_messages, tools, api_key=None)
            except Exception as fallback_error:
                last_error = fallback_error
                logger.warning(f"Fallback provider {fallback_model} failed: {fallback_error}")
                continue

        # All fallbacks exhausted
        logger.error("All providers exhausted (primary and fallbacks)")
        if last_error:
            raise last_error
        raise RuntimeError("All LLM providers exhausted")

    async def _chat_with_model_rotation(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
    ) -> Optional[LLMResponse]:
        """Try Cerebras models with key rotation for each model.

        Returns:
            LLMResponse on success, None if all models exhausted.
        """
        models_tried = 0
        max_models = self._model_rotator.total_count
        waited_for_recovery = False

        while models_tried < max_models:
            # Get current model
            try:
                current_model_name = self._model_rotator.get_current_model()
            except RuntimeError as e:
                recovery = getattr(self._model_rotator, "earliest_recovery_seconds", 0.0)
                if (
                    not waited_for_recovery
                    and isinstance(recovery, (int, float))
                    and recovery > 0.0
                    and recovery <= 20.0
                ):
                    waited_for_recovery = True
                    logger.warning(
                        "All models exhausted; waiting briefly for recovery",
                        extra={"wait_seconds": round(float(recovery), 2)},
                    )
                    await asyncio.sleep(float(recovery) + 0.1)
                    continue

                logger.warning(f"All models exhausted: {e}")
                return None

            model_string = f"cerebras/{current_model_name}"
            logger.info(f"Trying model: {current_model_name} ({self._model_rotator.available_count}/{max_models} available)")

            # Reset key rotator for fresh attempt with this model
            # (keys may have recovered or we're starting fresh with new model)
            if self._key_rotator:
                self._key_rotator.reset()

            # Try all keys for this model
            max_key_retries = self._key_rotator.total_count if self._key_rotator else 1
            keys_exhausted_for_model = 0

            for key_attempt in range(max_key_retries):
                api_key = None
                if self._key_rotator:
                    try:
                        api_key = self._key_rotator.get_next_key()
                    except RuntimeError:
                        # All keys exhausted for this model
                        keys_exhausted_for_model = max_key_retries
                        break

                try:
                    response = await self._make_request(model_string, messages, tools, api_key)
                    # Success! Reset any exhausted status for this model
                    self._model_rotator.reset_model(current_model_name)
                    # Reset backoff counter for the successful key
                    if self._key_rotator and api_key:
                        self._key_rotator.mark_success(api_key)
                    return response

                except Exception as e:
                    error_str = str(e).lower()
                    is_rate_limit = "rate" in error_str or "traffic" in error_str or "capacity" in error_str
                    # Treat server errors (502, 503, 504) as transient and retryable
                    is_server_error = "502" in error_str or "503" in error_str or "504" in error_str or "bad gateway" in error_str or "service unavailable" in error_str

                    if is_rate_limit or is_server_error:
                        if self._key_rotator and api_key:
                            self._key_rotator.mark_exhausted(api_key)
                            remaining = self._key_rotator.available_count
                            error_type = "rate limited" if is_rate_limit else "server error"
                            logger.warning(
                                f"{error_type.capitalize()} on {current_model_name} key, "
                                f"{remaining} keys remaining"
                            )
                            if remaining == 0:
                                keys_exhausted_for_model = max_key_retries
                                break
                            continue
                        else:
                            # No key rotation, model itself has an error - try next model
                            keys_exhausted_for_model = max_key_retries
                            break
                    else:
                        # Non-retryable error - log and try fallbacks instead of raising
                        logger.error(f"LLM request failed (non-retryable): {e}")
                        # Mark model as exhausted and continue to try other models/fallbacks
                        keys_exhausted_for_model = max_key_retries
                        break

            # All keys exhausted for this model - mark model as exhausted and try next
            if keys_exhausted_for_model >= max_key_retries:
                self._model_rotator.mark_exhausted(current_model_name)
                logger.warning(
                    f"All keys exhausted for {current_model_name}, "
                    f"marking model as exhausted. {self._model_rotator.available_count} models remaining"
                )
                models_tried += 1

                # Try to advance to next model
                try:
                    self._model_rotator.advance_to_next_model()
                except RuntimeError:
                    # No more models available
                    return None

        return None

    async def _make_request(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]],
        api_key: Optional[str],
    ) -> LLMResponse:
        """Make a single LLM request.

        Args:
            model: Model string (e.g., "cerebras/llama-3.3-70b")
            messages: Chat messages
            tools: Optional tool schemas
            api_key: Optional API key override

        Returns:
            LLMResponse on success

        Raises:
            Exception: On failure
        """
        params: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if api_key:
            params["api_key"] = api_key

        if tools:
            params["tools"] = tools
            params["tool_choice"] = "auto"

        logger.debug(f"Sending request to {model}")
        def _looks_like_tool_schema_error(exc: Exception) -> bool:
            # Providers differ, but schema issues tend to mention tool/function declarations.
            text = str(exc) or ""
            markers = (
                "GenerateContentRequest.tools",
                "function_declarations",
                "function_declaration",
                "INVALID_ARGUMENT",
                "function call schema",
                "tool schema",
                "missing field",
            )
            return any(m in text for m in markers)

        try:
            response = await litellm.acompletion(**params)
        except Exception as e:
            # Some providers (notably Gemini) have a stricter function-calling JSON schema
            # and will hard-fail the request if any tool schema is incompatible.
            if tools and _looks_like_tool_schema_error(e):
                logger.warning(
                    "Provider rejected tool schema; retrying without tools (model=%s, error=%s)",
                    model,
                    str(e),
                )
                params.pop("tools", None)
                params.pop("tool_choice", None)
                response = await litellm.acompletion(**params)
            else:
                raise

        content = response.choices[0].message.content
        tool_calls = self._parse_tool_calls(response)
        if tool_calls is None and content:
            # Fallback for providers/models that emit tool calls as plain JSON text.
            tool_calls = self._parse_tool_calls_from_content(content)
            if tool_calls:
                content = None
        finish_reason = response.choices[0].finish_reason

        logger.debug(
            f"Received response from {model}: content_length={len(content) if content else 0}, "
            f"tool_calls={len(tool_calls) if tool_calls else 0}, "
            f"finish_reason={finish_reason}"
        )

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            raw_response=response,
            finish_reason=finish_reason,
        )

    async def chat_stream(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
    ):
        """
        Send a streaming chat completion request.

        Args:
            messages: List of message dicts.
            tools: Optional list of tool schemas.

        Yields:
            Chunks of the response as they arrive.
        """
        model = self.config.get_model_string()

        params: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": True,
        }

        if tools:
            params["tools"] = tools
            params["tool_choice"] = "auto"

        try:
            response = await litellm.acompletion(**params)

            async for chunk in response:
                yield chunk

        except Exception as e:
            logger.error(f"Streaming LLM request failed: {e}")
            raise

    def format_tool_result(
        self, tool_call_id: str, result: Any
    ) -> dict[str, Any]:
        """
        Format a tool result for sending back to the LLM.

        Args:
            tool_call_id: The ID of the tool call.
            result: The result from executing the tool.

        Returns:
            Message dict in the correct format for tool results.
        """
        # Convert result to string if needed
        if isinstance(result, dict):
            content = json.dumps(result)
        elif isinstance(result, str):
            content = result
        else:
            content = str(result)

        return {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": content,
        }

    def format_assistant_message(self, response: LLMResponse) -> dict[str, Any]:
        """
        Format an assistant response as a message for conversation history.

        Args:
            response: The LLM response to format.

        Returns:
            Message dict for conversation history.
        """
        message: dict[str, Any] = {
            "role": "assistant",
            "content": response.content,
        }

        if response.has_tool_calls:
            message["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in response.tool_calls
            ]

        return message
