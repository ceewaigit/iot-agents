"""LiteLLM wrapper for IoT Agent."""

import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Optional

import litellm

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
            return None

        def _coerce_args(value: Any) -> dict[str, Any]:
            if value is None:
                return {}
            if isinstance(value, dict):
                return value
            if isinstance(value, str):
                try:
                    parsed = json.loads(value)
                    return parsed if isinstance(parsed, dict) else {}
                except json.JSONDecodeError:
                    return {}
            return {}

        def _extract_call(obj: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
            # Common "manual tool call" formats we want to tolerate:
            # 1) {"type":"function","name":"list_behaviors","parameters":{...}}
            # 2) {"type":"function","function":{"name":"list_behaviors","arguments":"{...}"}}
            # 3) {"tool_calls":[{"type":"function","function":{...}}, ...]}
            name = None
            args: dict[str, Any] = {}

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
                if not args:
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
            self._fallback_providers.append("gemini/gemini-2.0-flash")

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
        if self.config.gemini_api_key and "gemini/gemini-2.0-flash" in self._fallback_providers:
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
            try:
                args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                logger.warning(
                    f"Failed to parse tool arguments: {tc.function.arguments}"
                )
                args = {}

            tool_calls.append(
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=args,
                )
            )

        return tool_calls if tool_calls else None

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

                    if is_rate_limit and self._key_rotator and api_key:
                        self._key_rotator.mark_exhausted(api_key)
                        logger.warning(f"Rate limited on key, trying next ({self._key_rotator.available_count} keys remaining)")
                        continue
                    else:
                        logger.error(f"LLM request failed: {e}")
                        raise

        # All primary options exhausted - try fallback providers
        logger.warning("All Cerebras models/keys exhausted, trying fallback providers")

        for fallback_model in self._fallback_providers:
            try:
                logger.info(f"Trying fallback provider: {fallback_model}")
                return await self._make_request(fallback_model, messages, tools, api_key=None)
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

        while models_tried < max_models:
            # Get current model
            try:
                current_model_name = self._model_rotator.get_current_model()
            except RuntimeError as e:
                logger.warning(f"All models exhausted: {e}")
                return None

            model_string = f"cerebras/{current_model_name}"
            logger.info(f"Trying model: {current_model_name} ({self._model_rotator.available_count}/{max_models} available)")

            # Reset key rotator for fresh attempt with this model
            # (keys may have recovered or we're starting fresh with new model)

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

                    if is_rate_limit:
                        if self._key_rotator and api_key:
                            self._key_rotator.mark_exhausted(api_key)
                            remaining = self._key_rotator.available_count
                            logger.warning(
                                f"Rate limited on {current_model_name} key, "
                                f"{remaining} keys remaining"
                            )
                            if remaining == 0:
                                keys_exhausted_for_model = max_key_retries
                                break
                            continue
                        else:
                            # No key rotation, model itself is rate limited
                            keys_exhausted_for_model = max_key_retries
                            break
                    else:
                        # Non-rate-limit error - don't retry
                        logger.error(f"LLM request failed (non-rate-limit): {e}")
                        raise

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

        response = await litellm.acompletion(**params)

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
