"""Context window management with token counting and auto-summarization."""

from dataclasses import dataclass, field
from typing import Optional
import json
import structlog

logger = structlog.get_logger()


@dataclass
class ContextConfig:
    """Configuration for context window management."""
    max_tokens: int = 32000  # Default conservative limit
    target_utilization: float = 0.8  # Trigger action at 80%
    reserve_tokens: int = 4000  # Reserve for response
    chars_per_token: float = 4.0  # Rough estimate


# Known model context limits
MODEL_CONTEXT_LIMITS: dict[str, int] = {
    # OpenAI
    "gpt-4o": 128000,
    "gpt-4o-mini": 128000,
    "gpt-4-turbo": 128000,
    "gpt-4": 8192,
    "gpt-3.5-turbo": 16385,
    # Anthropic
    "claude-3-opus": 200000,
    "claude-3-sonnet": 200000,
    "claude-3-haiku": 200000,
    "claude-3-5-sonnet": 200000,
    # Cerebras
    "llama-3.3-70b": 8192,
    "llama3.1-8b": 8192,
    # Gemini
    "gemini-1.5-flash": 1000000,
    "gemini-1.5-pro": 2000000,
    # Local
    "llama3": 8192,
    "mistral": 8192,
}


@dataclass
class ContextGuard:
    """
    Guards against context window overflow.

    Uses character-based estimation for speed (avoids tiktoken dependency).
    """

    model: str = "gpt-4o"
    config: ContextConfig = field(default_factory=ContextConfig)

    def __post_init__(self):
        # Look up model limit, fall back to config default
        self._max_tokens = MODEL_CONTEXT_LIMITS.get(
            self.model,
            self.config.max_tokens
        )
        self._threshold = int(self._max_tokens * self.config.target_utilization)

    def estimate_tokens(self, text: str) -> int:
        """Estimate token count from text length."""
        return int(len(text) / self.config.chars_per_token)

    def estimate_messages_tokens(self, messages: list[dict]) -> int:
        """Estimate total tokens in a message list."""
        total = 0
        for msg in messages:
            # Count role
            total += 4  # Overhead per message
            # Count content
            content = msg.get("content", "")
            if isinstance(content, str):
                total += self.estimate_tokens(content)
            elif isinstance(content, list):
                # Handle multimodal content
                for part in content:
                    if isinstance(part, dict) and "text" in part:
                        total += self.estimate_tokens(part["text"])
            # Count tool calls if present
            if "tool_calls" in msg:
                total += self.estimate_tokens(json.dumps(msg["tool_calls"]))
        return total

    def should_trim(self, messages: list[dict]) -> bool:
        """Check if messages need trimming."""
        tokens = self.estimate_messages_tokens(messages)
        should = tokens > self._threshold
        if should:
            logger.warning(
                "context_threshold_exceeded",
                estimated_tokens=tokens,
                threshold=self._threshold,
                max_tokens=self._max_tokens,
            )
        return should

    def get_safe_message_count(self, messages: list[dict], keep_recent: int = 6) -> int:
        """
        Calculate how many messages to keep to stay under threshold.

        Always keeps at least system prompt + keep_recent messages.
        """
        if len(messages) <= keep_recent + 1:
            return len(messages)

        # Start from the end and work backwards
        total_tokens = 0
        safe_count = 0

        for i in range(len(messages) - 1, -1, -1):
            msg_tokens = self.estimate_messages_tokens([messages[i]])
            if total_tokens + msg_tokens > self._threshold - self.config.reserve_tokens:
                break
            total_tokens += msg_tokens
            safe_count += 1

        # Ensure we keep at least system + recent
        return max(safe_count, min(keep_recent + 1, len(messages)))

    def trim_messages(self, messages: list[dict], keep_recent: int = 6) -> list[dict]:
        """
        Trim messages to fit within context window.

        Strategy: Keep system prompt + most recent messages.
        """
        if not self.should_trim(messages):
            return messages

        safe_count = self.get_safe_message_count(messages, keep_recent)

        if safe_count >= len(messages):
            return messages

        # Keep system prompt (first message) + last N messages
        if messages and messages[0].get("role") == "system":
            trimmed = [messages[0]] + messages[-(safe_count - 1):]
        else:
            trimmed = messages[-safe_count:]

        logger.info(
            "context_trimmed",
            original_count=len(messages),
            trimmed_count=len(trimmed),
            estimated_tokens=self.estimate_messages_tokens(trimmed),
        )

        return trimmed

    @property
    def max_tokens(self) -> int:
        """Get the max tokens for current model."""
        return self._max_tokens

    @property
    def available_tokens(self) -> int:
        """Get available tokens after reserve."""
        return self._max_tokens - self.config.reserve_tokens


def create_context_guard(model: str, config: Optional[ContextConfig] = None) -> ContextGuard:
    """Factory function to create a context guard for a model."""
    return ContextGuard(model=model, config=config or ContextConfig())
