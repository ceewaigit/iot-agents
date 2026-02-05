"""Unit tests for LLM fallback behavior when primary provider is exhausted."""

import asyncio
import pytest

from tests.conftest import (
    MockLLMClient,
    MockLLMClientWithFallback,
    MockLLMResponse,
    create_tool_call_response,
)


class TestMockLLMClientWithFallbackInitialization:
    """Tests for MockLLMClientWithFallback initialization."""

    def test_default_initialization(self):
        """Test default initialization with no responses."""
        client = MockLLMClientWithFallback()

        assert client.provider == "mock-primary"
        assert client.call_count == 0
        assert not client.is_primary_exhausted

    def test_initialization_with_responses(self):
        """Test initialization with primary and fallback responses."""
        primary = [MockLLMResponse(content="Primary")]
        fallback = [MockLLMResponse(content="Fallback")]

        client = MockLLMClientWithFallback(
            primary_responses=primary,
            fallback_responses=fallback,
            exhaust_primary_after=1,
        )

        assert len(client._primary_responses) == 1
        assert len(client._fallback_responses) == 1
        assert client._exhaust_primary_after == 1


class TestFallbackBehavior:
    """Tests for fallback behavior when primary is exhausted."""

    @pytest.mark.asyncio
    async def test_uses_primary_initially(self):
        """Test that primary provider is used initially."""
        client = MockLLMClientWithFallback(
            primary_responses=[MockLLMResponse(content="Primary response")],
            fallback_responses=[MockLLMResponse(content="Fallback response")],
            exhaust_primary_after=5,
        )

        response = await client.complete([{"role": "user", "content": "Hello"}])

        assert "Primary" in response["content"]
        assert client.provider_history[-1] == "primary"

    @pytest.mark.asyncio
    async def test_switches_to_fallback_after_exhaustion(self):
        """Test that fallback is used after primary exhaustion."""
        client = MockLLMClientWithFallback(
            primary_responses=[
                MockLLMResponse(content="Primary 1"),
                MockLLMResponse(content="Primary 2"),
            ],
            fallback_responses=[MockLLMResponse(content="Fallback response")],
            exhaust_primary_after=2,
        )

        # Use primary twice
        await client.complete([{"role": "user", "content": "1"}])
        await client.complete([{"role": "user", "content": "2"}])

        # Third call should use fallback
        response = await client.complete([{"role": "user", "content": "3"}])

        assert "Fallback" in response["content"]
        assert client.is_primary_exhausted
        assert client.provider_history[-1] == "fallback"

    @pytest.mark.asyncio
    async def test_provider_history_tracks_all_calls(self):
        """Test that provider_history tracks which provider was used."""
        client = MockLLMClientWithFallback(
            primary_responses=[MockLLMResponse(content="P1")],
            fallback_responses=[MockLLMResponse(content="F1")],
            exhaust_primary_after=1,
        )

        await client.complete([{"role": "user", "content": "1"}])
        await client.complete([{"role": "user", "content": "2"}])

        assert client.provider_history == ["primary", "fallback"]

    @pytest.mark.asyncio
    async def test_fallback_call_count(self):
        """Test fallback_call_count property."""
        client = MockLLMClientWithFallback(
            primary_responses=[MockLLMResponse(content="P")],
            fallback_responses=[
                MockLLMResponse(content="F1"),
                MockLLMResponse(content="F2"),
            ],
            exhaust_primary_after=1,
        )

        await client.complete([{"role": "user", "content": "1"}])
        await client.complete([{"role": "user", "content": "2"}])
        await client.complete([{"role": "user", "content": "3"}])

        assert client.call_count == 3
        assert client.fallback_call_count == 2


class TestFallbackWithToolCalls:
    """Tests for fallback behavior with tool calls."""

    @pytest.mark.asyncio
    async def test_primary_tool_call_followed_by_fallback_response(self):
        """Test tool call on primary, then response from fallback."""
        client = MockLLMClientWithFallback(
            primary_responses=[
                create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}),
            ],
            fallback_responses=[
                MockLLMResponse(content="Temperature is 22.5C (from fallback)"),
            ],
            exhaust_primary_after=1,
        )

        # First call - tool call from primary
        response1 = await client.complete([{"role": "user", "content": "Temperature?"}])
        assert "tool_calls" in response1
        assert client.provider_history[-1] == "primary"

        # Second call - response from fallback
        response2 = await client.complete([{"role": "user", "content": "Result"}])
        assert "fallback" in response2["content"].lower()
        assert client.provider_history[-1] == "fallback"

    @pytest.mark.asyncio
    async def test_both_providers_make_tool_calls(self):
        """Test both primary and fallback making tool calls."""
        client = MockLLMClientWithFallback(
            primary_responses=[
                create_tool_call_response("get_sensor_reading", {"sensor_type": "temperature"}),
                MockLLMResponse(content="Primary result"),
            ],
            fallback_responses=[
                create_tool_call_response("get_sensor_reading", {"sensor_type": "humidity"}),
                MockLLMResponse(content="Fallback result"),
            ],
            exhaust_primary_after=2,
        )

        # Primary tool call
        r1 = await client.complete([{"role": "user", "content": "1"}])
        assert "tool_calls" in r1

        # Primary response
        r2 = await client.complete([{"role": "user", "content": "2"}])
        assert "Primary" in r2["content"]

        # Fallback tool call
        r3 = await client.complete([{"role": "user", "content": "3"}])
        assert "tool_calls" in r3

        # Fallback response
        r4 = await client.complete([{"role": "user", "content": "4"}])
        assert "Fallback" in r4["content"]


class TestFallbackReset:
    """Tests for resetting fallback client state."""

    @pytest.mark.asyncio
    async def test_reset_clears_all_state(self):
        """Test reset() clears all client state."""
        client = MockLLMClientWithFallback(
            primary_responses=[MockLLMResponse(content="P")],
            fallback_responses=[MockLLMResponse(content="F")],
            exhaust_primary_after=1,
        )

        await client.complete([{"role": "user", "content": "1"}])
        await client.complete([{"role": "user", "content": "2"}])
        assert client.is_primary_exhausted

        client.reset()

        assert client.call_count == 0
        assert client.provider_history == []
        assert not client.is_primary_exhausted
        assert client.provider == "mock-primary"

    @pytest.mark.asyncio
    async def test_reset_allows_reuse(self):
        """Test client can be reused after reset."""
        client = MockLLMClientWithFallback(
            primary_responses=[
                MockLLMResponse(content="P1"),
                MockLLMResponse(content="P2"),
            ],
            fallback_responses=[MockLLMResponse(content="F")],
            exhaust_primary_after=1,
        )

        # Exhaust primary
        await client.complete([{"role": "user", "content": "1"}])
        await client.complete([{"role": "user", "content": "2"}])
        assert client.is_primary_exhausted

        # Reset and reuse
        client.reset()
        response = await client.complete([{"role": "user", "content": "After reset"}])

        assert client.provider_history[-1] == "primary"
        assert "P1" in response["content"]


class TestFallbackExhaustionThresholds:
    """Tests for different exhaustion thresholds."""

    @pytest.mark.asyncio
    async def test_exhaust_after_one(self):
        """Test exhaustion after just one call."""
        client = MockLLMClientWithFallback(
            primary_responses=[MockLLMResponse(content="P")],
            fallback_responses=[MockLLMResponse(content="F")],
            exhaust_primary_after=1,
        )

        r1 = await client.complete([{"role": "user", "content": "1"}])
        r2 = await client.complete([{"role": "user", "content": "2"}])

        assert "P" in r1["content"]  # Primary
        assert "F" in r2["content"]  # Fallback

    @pytest.mark.asyncio
    async def test_exhaust_after_many(self):
        """Test exhaustion after many calls."""
        client = MockLLMClientWithFallback(
            primary_responses=[MockLLMResponse(content=f"P{i}") for i in range(5)],
            fallback_responses=[MockLLMResponse(content="F")],
            exhaust_primary_after=5,
        )

        # Make 5 primary calls
        for i in range(5):
            r = await client.complete([{"role": "user", "content": str(i)}])
            assert "P" in r["content"]

        # 6th call should be fallback
        r6 = await client.complete([{"role": "user", "content": "6"}])
        assert "F" in r6["content"] or "Fallback" in r6["content"]

    @pytest.mark.asyncio
    async def test_never_exhaust(self):
        """Test with very high exhaustion threshold (effectively never)."""
        client = MockLLMClientWithFallback(
            primary_responses=[MockLLMResponse(content="P") for _ in range(10)],
            fallback_responses=[MockLLMResponse(content="F")],
            exhaust_primary_after=100,
        )

        for _ in range(10):
            r = await client.complete([{"role": "user", "content": "test"}])
            # Should always be primary
            assert client.provider_history[-1] == "primary"


class TestFallbackResponseExhaustion:
    """Tests for when fallback responses are also exhausted."""

    @pytest.mark.asyncio
    async def test_fallback_exhausted_returns_default(self):
        """Test default response when fallback responses are exhausted."""
        client = MockLLMClientWithFallback(
            primary_responses=[MockLLMResponse(content="P")],
            fallback_responses=[MockLLMResponse(content="F")],
            exhaust_primary_after=1,
        )

        await client.complete([{"role": "user", "content": "1"}])  # Primary
        await client.complete([{"role": "user", "content": "2"}])  # Fallback
        r3 = await client.complete([{"role": "user", "content": "3"}])  # Default

        assert "exhausted" in r3["content"].lower() or "fallback" in r3["content"].lower()

    @pytest.mark.asyncio
    async def test_primary_exhausted_returns_default(self):
        """Test default response when primary responses are exhausted but not threshold."""
        client = MockLLMClientWithFallback(
            primary_responses=[MockLLMResponse(content="P")],
            fallback_responses=[MockLLMResponse(content="F")],
            exhaust_primary_after=5,  # Won't be reached
        )

        r1 = await client.complete([{"role": "user", "content": "1"}])  # P
        r2 = await client.complete([{"role": "user", "content": "2"}])  # Default primary

        assert "P" in r1["content"]
        assert "exhausted" in r2["content"].lower() or "Primary" in r2["content"]


class TestFallbackProviderProperty:
    """Tests for the provider property during fallback."""

    @pytest.mark.asyncio
    async def test_provider_changes_on_fallback(self):
        """Test that provider property changes when fallback is used."""
        client = MockLLMClientWithFallback(
            primary_responses=[MockLLMResponse(content="P")],
            fallback_responses=[MockLLMResponse(content="F")],
            exhaust_primary_after=1,
        )

        assert client.provider == "mock-primary"

        await client.complete([{"role": "user", "content": "1"}])
        assert client.provider == "mock-primary"

        await client.complete([{"role": "user", "content": "2"}])
        assert client.provider == "mock-fallback"


class TestGeminiMessageSanitization:
    """Tests for Gemini message sanitization logic."""

    def test_empty_messages(self):
        """Test sanitization of empty message list."""
        from iot_agent.llm.client import LLMClient

        result = LLMClient._sanitize_messages_for_gemini([])
        assert result == []

    def test_simple_conversation(self):
        """Test sanitization of a simple user-assistant conversation."""
        from iot_agent.llm.client import LLMClient

        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "How are you?"},
            {"role": "assistant", "content": "I'm good!"},
        ]
        result = LLMClient._sanitize_messages_for_gemini(messages)
        assert len(result) == 5
        assert result == messages

    def test_consecutive_assistant_messages_merged(self):
        """Test that consecutive assistant messages are merged."""
        from iot_agent.llm.client import LLMClient

        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "First response"},
            {"role": "assistant", "content": "Second response"},
        ]
        result = LLMClient._sanitize_messages_for_gemini(messages)
        assert len(result) == 2
        assert result[0]["role"] == "user"
        assert result[1]["role"] == "assistant"
        assert "First response" in result[1]["content"]
        assert "Second response" in result[1]["content"]

    def test_tool_call_after_user(self):
        """Test that tool_calls after user message are preserved."""
        from iot_agent.llm.client import LLMClient

        messages = [
            {"role": "user", "content": "What's the temperature?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_1", "function": {"name": "get_temp"}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "22.5"},
        ]
        result = LLMClient._sanitize_messages_for_gemini(messages)
        assert len(result) == 3
        assert result[1].get("tool_calls") is not None
        assert result[2]["role"] == "tool"

    def test_tool_call_after_tool_response(self):
        """Test that tool_calls after tool response are preserved."""
        from iot_agent.llm.client import LLMClient

        messages = [
            {"role": "user", "content": "Get me all sensor data"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_1", "function": {"name": "get_temp"}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "22.5"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_2", "function": {"name": "get_humidity"}}],
            },
            {"role": "tool", "tool_call_id": "call_2", "content": "65%"},
        ]
        result = LLMClient._sanitize_messages_for_gemini(messages)
        assert len(result) == 5
        # All messages should be preserved as-is since this is valid ordering

    def test_consecutive_assistants_with_tool_calls(self):
        """Test consecutive assistant messages where second has tool_calls."""
        from iot_agent.llm.client import LLMClient

        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Let me check that for you."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_1", "function": {"name": "search"}}],
            },
        ]
        result = LLMClient._sanitize_messages_for_gemini(messages)
        # Should merge the two assistant messages
        assert len(result) == 2
        assert result[1]["role"] == "assistant"
        assert result[1].get("tool_calls") is not None
        assert "Let me check" in (result[1].get("content") or "")

    def test_orphaned_tool_result_skipped(self):
        """Test that orphaned tool results are skipped."""
        from iot_agent.llm.client import LLMClient

        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"},
            # Orphaned tool result - no preceding tool_calls
            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
        ]
        result = LLMClient._sanitize_messages_for_gemini(messages)
        assert len(result) == 2
        assert result[0]["role"] == "user"
        assert result[1]["role"] == "assistant"

    def test_parallel_tool_calls(self):
        """Test that parallel tool calls and results are preserved."""
        from iot_agent.llm.client import LLMClient

        messages = [
            {"role": "user", "content": "Get temp and humidity"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "function": {"name": "get_temp"}},
                    {"id": "call_2", "function": {"name": "get_humidity"}},
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "22.5"},
            {"role": "tool", "tool_call_id": "call_2", "content": "65%"},
            {"role": "assistant", "content": "Temperature is 22.5C, humidity is 65%."},
        ]
        result = LLMClient._sanitize_messages_for_gemini(messages)
        assert len(result) == 5
        # All should be preserved
        assert result[2]["role"] == "tool"
        assert result[3]["role"] == "tool"

    def test_system_message_preserved(self):
        """Test that system messages are always preserved."""
        from iot_agent.llm.client import LLMClient

        messages = [
            {"role": "system", "content": "You are an IoT assistant."},
            {"role": "user", "content": "Hello"},
        ]
        result = LLMClient._sanitize_messages_for_gemini(messages)
        assert len(result) == 2
        assert result[0]["role"] == "system"

    def test_complex_mid_conversation_fallback_scenario(self):
        """Test a complex scenario like what happens in mid-conversation fallback."""
        from iot_agent.llm.client import LLMClient

        # This simulates a conversation where Cerebras made some tool calls,
        # then we fall back to Gemini mid-stream
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "What's the weather?"},
            {
                "role": "assistant",
                "content": "Let me check the weather for you.",
                "tool_calls": [{"id": "call_1", "function": {"name": "get_weather"}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temp": 22}'},
            # Now imagine Cerebras crashed and we're falling back
            # The agent loop might add another assistant message
            {"role": "assistant", "content": "Based on the weather data..."},
            # And potentially another tool call attempt
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_2", "function": {"name": "get_forecast"}}],
            },
        ]
        result = LLMClient._sanitize_messages_for_gemini(messages)

        # The two consecutive assistant messages at the end should be merged
        roles = [m["role"] for m in result]
        # Check no consecutive assistants (except system which is separate)
        non_system = [r for r in roles if r != "system"]
        for i in range(len(non_system) - 1):
            if non_system[i] == "assistant" and non_system[i + 1] == "assistant":
                # This should not happen after sanitization
                pytest.fail("Found consecutive assistant messages after sanitization")

        # Verify tool_calls are in valid positions
        for i, msg in enumerate(result):
            if msg.get("tool_calls"):
                # Find previous non-system message
                prev_role = None
                for j in range(i - 1, -1, -1):
                    if result[j]["role"] != "system":
                        prev_role = result[j]["role"]
                        break
                assert prev_role in ("user", "tool"), (
                    f"tool_calls at index {i} follows {prev_role}, should be user or tool"
                )
