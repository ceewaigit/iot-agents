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
