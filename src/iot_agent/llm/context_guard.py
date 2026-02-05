"""Context window management with token counting and auto-summarization."""

from dataclasses import dataclass, field
from typing import Optional
import json
import re
import structlog
import litellm

logger = structlog.get_logger()


@dataclass
class ContextConfig:
    """Configuration for context window management."""
    max_tokens: int = 180000  # Default conservative limit
    target_utilization: float = 0.8  # Trigger action at 80%
    reserve_tokens: int = 4000  # Reserve for response


@dataclass
class ContextGuard:
    """
    Guards against context window overflow.

    Uses litellm for accurate token counting and model context limits.
    Falls back to character-based estimation if litellm fails.
    """

    model: str = "gpt-4o"
    config: ContextConfig = field(default_factory=ContextConfig)

    def __post_init__(self):
        # Look up model limit using litellm, fall back to config default
        try:
            self._max_tokens = litellm.get_max_tokens(self.model)
        except Exception:
            # Fall back to config default if litellm doesn't recognize the model
            self._max_tokens = self.config.max_tokens
        self._threshold = int(self._max_tokens * self.config.target_utilization)

    def estimate_tokens(self, text: str) -> int:
        """Estimate token count from text using litellm's token counter."""
        try:
            return litellm.token_counter(self.model, text=text)
        except Exception:
            # Fall back to character-based estimation (4 chars per token)
            return int(len(text) / 4.0)

    def estimate_messages_tokens(self, messages: list[dict]) -> int:
        """Estimate total tokens in a message list using litellm's token counter."""
        try:
            return litellm.token_counter(self.model, messages=messages)
        except Exception:
            # Fall back to manual estimation if litellm fails
            total = 0
            for msg in messages:
                # Count role overhead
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

    def _compress_tool_output(self, content: str, max_chars: int = 500) -> str:
        """Compress tool output content if it exceeds max_chars."""
        if not isinstance(content, str) or len(content) <= max_chars:
            return content

        original_len = len(content)
        # Keep first 200 chars + "..." + last 100 chars
        compressed = content[:200] + "..." + content[-100:]
        compressed += f" [compressed from {original_len} chars]"
        return compressed

    def _extract_tool_signature(self, msg: dict) -> Optional[str]:
        """Extract a signature for tool calls to detect duplicates."""
        if msg.get("role") == "tool":
            tool_call_id = msg.get("tool_call_id", "")
            # Extract tool name from ID if possible (format: call_xxx_toolname)
            return f"tool:{tool_call_id}"
        elif msg.get("role") == "function":
            name = msg.get("name", "unknown")
            return f"function:{name}"
        elif msg.get("role") == "assistant" and msg.get("tool_calls"):
            # Extract tool names and args for deduplication
            signatures = []
            for tc in msg.get("tool_calls", []):
                func = tc.get("function", {})
                name = func.get("name", "")
                args = func.get("arguments", "")
                signatures.append(f"{name}:{args[:100]}")
            return "|".join(signatures)
        return None

    def _detect_sensor_reading(self, content: str) -> Optional[str]:
        """Detect if content is a sensor reading and extract sensor ID."""
        if not isinstance(content, str):
            return None
        # Common patterns for sensor readings
        patterns = [
            r'"sensor[_-]?id"\s*:\s*"([^"]+)"',
            r'"device[_-]?id"\s*:\s*"([^"]+)"',
            r'sensor[_-]?([a-zA-Z0-9_-]+)',
            r'"temperature"|"humidity"|"pressure"|"motion"',
        ]
        for pattern in patterns:
            match = re.search(pattern, content, re.IGNORECASE)
            if match:
                return match.group(1) if match.lastindex else "generic_sensor"
        return None

    def _create_summary_block(self, messages: list[dict]) -> str:
        """Create a template-based summary of a conversation chunk."""
        user_topics = []
        assistant_actions = []
        tool_results = []

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")

            if role == "user" and isinstance(content, str):
                # Extract first 50 chars as topic hint
                topic = content[:50].strip()
                if topic:
                    user_topics.append(topic + ("..." if len(content) > 50 else ""))
            elif role == "assistant":
                if msg.get("tool_calls"):
                    for tc in msg.get("tool_calls", []):
                        func_name = tc.get("function", {}).get("name", "unknown")
                        assistant_actions.append(f"called {func_name}")
                elif isinstance(content, str) and content:
                    action = content[:30].strip()
                    if action:
                        assistant_actions.append(action + ("..." if len(content) > 30 else ""))
            elif role in ("tool", "function"):
                name = msg.get("name", "tool")
                tool_results.append(f"{name} returned data")

        summary_parts = []
        if user_topics:
            summary_parts.append(f"User asked about: {'; '.join(user_topics[:3])}")
        if assistant_actions:
            summary_parts.append(f"Assistant: {'; '.join(assistant_actions[:3])}")
        if tool_results:
            summary_parts.append(f"Tools: {'; '.join(tool_results[:3])}")

        if summary_parts:
            return "[Earlier: " + " | ".join(summary_parts) + "]"
        return "[Earlier conversation summarized]"

    def compact_messages(
        self,
        messages: list[dict],
        target_reduction: float = 0.5,
        keep_recent: int = 6
    ) -> list[dict]:
        """
        Intelligently reduce context size through compression strategies.

        Strategies applied in order:
        1. Compress tool outputs (> 500 chars -> first 200 + last 100)
        2. Merge consecutive same-role messages
        3. Summarize old conversation chunks into summary blocks
        4. Remove redundant info (duplicate tool calls, sensor readings)

        Args:
            messages: List of message dicts
            target_reduction: Target reduction ratio (0.5 = reduce by 50%)
            keep_recent: Number of recent messages to never touch

        Returns:
            Compacted message list
        """
        if not messages:
            return messages

        # Make a copy to avoid mutating original
        result = [msg.copy() for msg in messages]

        # Identify system message and protected recent messages
        has_system = result and result[0].get("role") == "system"
        system_msg = result[0] if has_system else None
        start_idx = 1 if has_system else 0

        # Calculate protection boundary - never touch the last keep_recent messages
        protect_idx = max(start_idx, len(result) - keep_recent)

        # Work only on compactable region
        compactable = result[start_idx:protect_idx]
        protected = result[protect_idx:]

        if not compactable:
            return result

        # Strategy 1: Compress tool outputs
        for i, msg in enumerate(compactable):
            if msg.get("role") in ("tool", "function"):
                content = msg.get("content", "")
                compressed = self._compress_tool_output(content)
                if compressed != content:
                    compactable[i] = {**msg, "content": compressed}

        # Strategy 4: Remove redundant tool calls and sensor readings
        # Track seen tool signatures and sensor readings (keep latest)
        seen_tools: dict[str, int] = {}  # signature -> last index
        seen_sensors: dict[str, int] = {}  # sensor_id -> last index

        for i, msg in enumerate(compactable):
            sig = self._extract_tool_signature(msg)
            if sig:
                seen_tools[sig] = i

            content = msg.get("content", "")
            sensor_id = self._detect_sensor_reading(content)
            if sensor_id and msg.get("role") in ("tool", "function"):
                seen_sensors[sensor_id] = i

        # Mark duplicates for removal (keep only the latest)
        indices_to_remove = set()

        # Find duplicate tool calls (same signature, keep latest)
        tool_indices_by_sig: dict[str, list[int]] = {}
        for i, msg in enumerate(compactable):
            sig = self._extract_tool_signature(msg)
            if sig:
                tool_indices_by_sig.setdefault(sig, []).append(i)

        for sig, indices in tool_indices_by_sig.items():
            if len(indices) > 1:
                # Keep only the latest, mark others for removal
                for idx in indices[:-1]:
                    indices_to_remove.add(idx)

        # Find duplicate sensor readings (keep latest)
        sensor_indices_by_id: dict[str, list[int]] = {}
        for i, msg in enumerate(compactable):
            if msg.get("role") in ("tool", "function"):
                content = msg.get("content", "")
                sensor_id = self._detect_sensor_reading(content)
                if sensor_id:
                    sensor_indices_by_id.setdefault(sensor_id, []).append(i)

        for sensor_id, indices in sensor_indices_by_id.items():
            if len(indices) > 1:
                for idx in indices[:-1]:
                    indices_to_remove.add(idx)

        # Remove duplicates
        compactable = [msg for i, msg in enumerate(compactable) if i not in indices_to_remove]

        # Strategy 2: Merge consecutive same-role messages
        merged = []
        i = 0
        while i < len(compactable):
            current = compactable[i]
            role = current.get("role")

            # Only merge assistant or tool messages (not user messages)
            if role in ("assistant", "tool", "function"):
                # Collect consecutive messages with same role
                consecutive = [current]
                j = i + 1
                while j < len(compactable) and compactable[j].get("role") == role:
                    consecutive.append(compactable[j])
                    j += 1

                if len(consecutive) > 1:
                    # Merge the consecutive messages
                    merged_content = []
                    for msg in consecutive:
                        content = msg.get("content", "")
                        if isinstance(content, str) and content:
                            merged_content.append(content)

                    merged_msg = {
                        **consecutive[-1],  # Use last message as base
                        "content": "\n---\n".join(merged_content) if merged_content else ""
                    }
                    merged.append(merged_msg)
                    i = j
                else:
                    merged.append(current)
                    i += 1
            else:
                merged.append(current)
                i += 1

        compactable = merged

        # Strategy 3: Summarize old conversation chunks
        # Group older messages into summary blocks if we have enough messages
        summary_threshold = 10  # Create summaries for chunks of 10+ messages
        if len(compactable) > summary_threshold:
            # Take older messages and summarize them
            chunk_size = len(compactable) // 2  # Summarize first half
            old_chunk = compactable[:chunk_size]
            remaining = compactable[chunk_size:]

            summary = self._create_summary_block(old_chunk)
            summary_msg = {
                "role": "assistant",
                "content": summary
            }
            compactable = [summary_msg] + remaining

        # Reconstruct result
        result = []
        if system_msg:
            result.append(system_msg)
        result.extend(compactable)
        result.extend(protected)

        logger.info(
            "context_compacted",
            original_count=len(messages),
            compacted_count=len(result),
            duplicates_removed=len(indices_to_remove),
        )

        return result

    def trim_messages(self, messages: list[dict], keep_recent: int = 6) -> list[dict]:
        """
        Intelligently trim messages based on importance scores.

        Strategy (in order):
        1. Compact messages (compress long outputs, merge duplicates)
        2. Score all messages by importance
        3. Remove lowest-scoring messages until under threshold
        4. Always preserve: system prompt, recent messages, high-importance messages
        """
        if not self.should_trim(messages):
            return messages

        # Phase 1: Compact first
        working = self.compact_messages(messages, keep_recent=keep_recent)
        if not self.should_trim(working):
            return working

        # Phase 2: Score and selectively remove
        # Build list of (index, message, score)
        scored = []
        for i, msg in enumerate(working):
            score = self.score_message_importance(msg, i, len(working))
            scored.append((i, msg, score))

        # Protect: system prompt (index 0 if role=system), last keep_recent messages
        protected_indices = set()
        if working and working[0].get("role") == "system":
            protected_indices.add(0)
        for i in range(max(0, len(working) - keep_recent), len(working)):
            protected_indices.add(i)

        # Sort non-protected by score (lowest first = remove first)
        removable = [(i, m, s) for i, m, s in scored if i not in protected_indices]
        removable.sort(key=lambda x: x[2])  # Sort by score ascending

        # Remove lowest-scoring until under threshold
        removed_indices = set()
        for i, msg, score in removable:
            if not self.should_trim([m for j, m in enumerate(working) if j not in removed_indices]):
                break
            removed_indices.add(i)

        # Build final list preserving order
        result = [msg for i, msg in enumerate(working) if i not in removed_indices]

        logger.info(
            "context_smart_trimmed",
            original=len(messages),
            after_compact=len(working),
            final=len(result),
            removed=len(removed_indices),
        )

        return result

    def score_message_importance(self, msg: dict, index: int, total: int) -> float:
        """
        Score a message's importance for context trimming decisions.

        Returns a score from 0.0 to 1.0 based on:
        - Role priority (system highest, tool/function lowest)
        - Recency (newer messages score higher)
        - Content signals (errors, keywords, length)
        - Tool call pairing (tool responses inherit importance from their calls)

        Args:
            msg: The message dict with 'role' and 'content' keys
            index: Position in the message list (0-indexed)
            total: Total number of messages

        Returns:
            Importance score between 0.0 and 1.0
        """
        # 1. Role priority (base score)
        role = msg.get("role", "")
        role_scores = {
            "system": 1.0,      # Never remove
            "user": 0.8,        # High priority - contains intent
            "assistant": 0.6,   # Medium - contains reasoning
            "tool": 0.3,        # Low - bulky outputs
            "function": 0.3,    # Low - bulky outputs (legacy format)
        }
        base_score = role_scores.get(role, 0.5)

        # 2. Recency decay: newer messages score higher
        # Avoid division by zero
        recency = (index + 1) / total if total > 0 else 1.0

        # 3. Content signals (bonus points)
        bonuses = 0.0
        content = msg.get("content", "")

        # Handle non-string content (e.g., multimodal content or None)
        if content is None:
            content = ""
        elif isinstance(content, list):
            # Extract text from multimodal content
            text_parts = []
            for part in content:
                if isinstance(part, dict) and "text" in part:
                    text_parts.append(part["text"])
            content = " ".join(text_parts)
        elif not isinstance(content, str):
            content = str(content)

        content_lower = content.lower()

        # Error signals: +0.2 (keep errors visible)
        error_keywords = ["error", "failed", "exception", "traceback", "failure"]
        if any(kw in content_lower for kw in error_keywords):
            bonuses += 0.2

        # Important markers: +0.1
        important_keywords = ["important", "remember", "note", "critical", "warning"]
        if any(kw in content_lower for kw in important_keywords):
            bonuses += 0.1

        # Length-based adjustments
        content_len = len(content)
        if content_len < 50:
            bonuses += 0.1   # Very short - cheap to keep
        elif content_len > 2000:
            bonuses -= 0.2   # Very long - expensive

        # 4. Tool call pairing: assistant with tool_calls gets a boost
        # (the following tool response will naturally follow in sequence)
        if role == "assistant" and msg.get("tool_calls"):
            bonuses += 0.1  # Slight boost for tool-calling messages

        # Calculate final score: base * recency + bonuses
        final_score = base_score * recency + bonuses

        # Clamp to [0.0, 1.0]
        return max(0.0, min(1.0, final_score))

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
