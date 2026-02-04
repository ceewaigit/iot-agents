"""Unit tests for ConversationMemory class.

Tests the conversation memory trimming behavior, especially ensuring
tool call/tool result sequences are not split during trimming.
"""

import pytest

from iot_agent.llm.agent import ConversationMemory


class TestConversationMemoryBasic:
    """Basic tests for ConversationMemory."""

    def test_add_single_message(self):
        """Test adding a single message."""
        memory = ConversationMemory(max_size=10)
        memory.add({"role": "user", "content": "Hello"})

        messages = memory.get_messages()
        assert len(messages) == 1
        assert messages[0]["role"] == "user"

    def test_add_many_messages(self):
        """Test adding multiple messages at once."""
        memory = ConversationMemory(max_size=10)
        memory.add_many([
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ])

        messages = memory.get_messages()
        assert len(messages) == 2

    def test_system_prompt_included(self):
        """Test system prompt is included in messages."""
        memory = ConversationMemory(max_size=10, system_prompt="You are helpful.")
        memory.add({"role": "user", "content": "Hi"})

        messages = memory.get_messages()
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == "You are helpful."

    def test_clear_removes_messages(self):
        """Test clear removes all messages."""
        memory = ConversationMemory(max_size=10)
        memory.add({"role": "user", "content": "Hi"})
        memory.clear()

        assert len(memory) == 0

    def test_len_returns_message_count(self):
        """Test __len__ returns message count."""
        memory = ConversationMemory(max_size=10)
        memory.add({"role": "user", "content": "1"})
        memory.add({"role": "assistant", "content": "2"})

        assert len(memory) == 2


class TestConversationMemoryTrimming:
    """Tests for conversation memory trimming behavior."""

    def test_basic_trimming(self):
        """Test basic trimming when max_size is exceeded."""
        memory = ConversationMemory(max_size=3)

        for i in range(5):
            memory.add({"role": "user", "content": f"Message {i}"})

        # Should keep only the last 3 messages
        messages = memory.get_messages()
        assert len(messages) == 3
        assert messages[0]["content"] == "Message 2"
        assert messages[2]["content"] == "Message 4"

    def test_trim_does_not_orphan_tool_message(self):
        """Test: Trimming does not leave an orphaned tool message at the start."""
        memory = ConversationMemory(max_size=3)

        # Add messages that will cause trim to land on a tool message
        messages = [
            {"role": "user", "content": "Old message"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "test"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "Tool result"},
            {"role": "assistant", "content": "Response"},
            {"role": "user", "content": "New question"},
            {"role": "assistant", "content": "New response"},
        ]

        for msg in messages:
            memory.add(msg)

        # The naive trim (keep last 3) would start at "tool" message
        # Our fix should move forward to not start with tool message
        result = memory.get_messages()

        # First message should NOT be a tool message
        assert result[0]["role"] != "tool", "First message should not be an orphaned tool message"

    def test_trim_preserves_tool_call_sequence(self):
        """Test: Trimming keeps assistant+tool_calls with its tool responses."""
        memory = ConversationMemory(max_size=4)

        messages = [
            {"role": "user", "content": "Old message 1"},
            {"role": "user", "content": "Old message 2"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1"}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "Result 1"},
            {"role": "assistant", "content": "Final response"},
            {"role": "user", "content": "Next question"},
        ]

        for msg in messages:
            memory.add(msg)

        result = memory.get_messages()

        # Check that if there's a tool message, its assistant+tool_calls precedes it
        for i, msg in enumerate(result):
            if msg.get("role") == "tool":
                # There must be a preceding assistant message with tool_calls
                assert i > 0, "Tool message should not be first"
                preceding = result[i - 1]
                assert preceding.get("role") == "assistant", "Tool message should follow assistant"
                assert preceding.get("tool_calls"), "Preceding assistant should have tool_calls"

    def test_trim_with_multiple_tool_calls(self):
        """Test: Trimming handles multiple consecutive tool messages."""
        memory = ConversationMemory(max_size=4)

        messages = [
            {"role": "user", "content": "Old"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}, {"id": "c2"}]},
            {"role": "tool", "tool_call_id": "c1", "content": "R1"},
            {"role": "tool", "tool_call_id": "c2", "content": "R2"},
            {"role": "assistant", "content": "Done"},
            {"role": "user", "content": "New question"},
            {"role": "assistant", "content": "New answer"},
        ]

        for msg in messages:
            memory.add(msg)

        result = memory.get_messages()

        # First message should not be a tool message
        assert result[0]["role"] != "tool"

    def test_trim_skips_orphaned_tool_messages(self):
        """Test: If trim would start at tool, it skips to next non-tool message."""
        memory = ConversationMemory(max_size=2)

        messages = [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "tool_call_id": "c1", "content": "Result"},
            {"role": "assistant", "content": "Response"},
            {"role": "user", "content": "New"},
        ]

        for msg in messages:
            memory.add(msg)

        # With max_size=2, naive trim starts at tool message
        # Fix should skip to assistant "Response" or user "New"
        result = memory.get_messages()

        assert result[0]["role"] != "tool", "Should not start with tool message"

    def test_trim_with_only_tool_messages_remaining(self):
        """Test: Edge case where most recent messages are mostly tool messages."""
        memory = ConversationMemory(max_size=2)

        messages = [
            {"role": "user", "content": "Query"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}, {"id": "c2"}, {"id": "c3"}]},
            {"role": "tool", "tool_call_id": "c1", "content": "R1"},
            {"role": "tool", "tool_call_id": "c2", "content": "R2"},
            {"role": "tool", "tool_call_id": "c3", "content": "R3"},
        ]

        for msg in messages:
            memory.add(msg)

        result = memory.get_messages()

        # Should not crash and should not start with orphaned tool
        # Best we can do is start at assistant with tool_calls
        assert len(result) > 0
        # If it starts with assistant+tool_calls, that's valid
        if result[0].get("role") == "assistant":
            assert result[0].get("tool_calls"), "If starts with assistant, should have tool_calls"

    def test_no_trim_needed(self):
        """Test: No trimming when under max_size."""
        memory = ConversationMemory(max_size=10)

        messages = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "tool_call_id": "c1", "content": "Result"},
            {"role": "assistant", "content": "Done"},
        ]

        for msg in messages:
            memory.add(msg)

        result = memory.get_messages()
        assert len(result) == 4

    def test_trim_finds_safe_start_at_user_message(self):
        """Test: Trim finds user message as safe start point."""
        memory = ConversationMemory(max_size=3)

        messages = [
            {"role": "user", "content": "Old question"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "tool_call_id": "c1", "content": "Result"},
            {"role": "user", "content": "New question"},
            {"role": "assistant", "content": "New answer"},
        ]

        for msg in messages:
            memory.add(msg)

        result = memory.get_messages()

        # Should start at a user or assistant message, not tool
        assert result[0]["role"] in ("user", "assistant")
        if result[0]["role"] == "assistant":
            # If assistant, should not have tool_calls without subsequent tool messages
            pass

    def test_trim_allows_assistant_with_tool_calls_at_start(self):
        """Test: An assistant message with tool_calls at start is valid if followed by tool messages."""
        memory = ConversationMemory(max_size=4)

        messages = [
            {"role": "user", "content": "Old"},
            {"role": "user", "content": "Query"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "tool_call_id": "c1", "content": "Result"},
            {"role": "assistant", "content": "Final"},
        ]

        for msg in messages:
            memory.add(msg)

        result = memory.get_messages()

        # Starting at assistant with tool_calls is fine if tool messages follow
        # (which they do in this case)
        assert len(result) <= 4
        # Verify no orphaned tool at start
        assert result[0]["role"] != "tool"


class TestConversationMemoryEdgeCases:
    """Edge case tests for ConversationMemory."""

    def test_empty_memory(self):
        """Test empty memory returns empty list (or just system prompt)."""
        memory = ConversationMemory(max_size=10)
        assert memory.get_messages() == []

    def test_empty_with_system_prompt(self):
        """Test empty memory with system prompt returns just system prompt."""
        memory = ConversationMemory(max_size=10, system_prompt="System")
        result = memory.get_messages()
        assert len(result) == 1
        assert result[0]["role"] == "system"

    def test_max_size_one(self):
        """Test with max_size of 1."""
        memory = ConversationMemory(max_size=1)
        memory.add({"role": "user", "content": "1"})
        memory.add({"role": "assistant", "content": "2"})

        result = memory.get_messages()
        assert len(result) == 1
        assert result[0]["content"] == "2"

    def test_max_size_zero(self):
        """Test with max_size of 0 (edge case)."""
        memory = ConversationMemory(max_size=0)
        memory.add({"role": "user", "content": "Test"})

        # Should handle gracefully (may keep nothing or just avoid crash)
        result = memory.get_messages()
        # Implementation-dependent behavior, just ensure no crash
        assert isinstance(result, list)
