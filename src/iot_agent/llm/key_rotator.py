"""Thread-safe API key rotation with cooldown for rate-limited keys."""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from itertools import cycle
from typing import Iterator, Callable


@dataclass
class KeyState:
    """Track state for an individual API key."""
    consecutive_failures: int = 0
    cooldown_until: datetime | None = None


class KeyRotator:
    """Rotate API keys with automatic cooldown recovery for rate-limited keys.

    Discovers environment variables matching a pattern like:
    - PREFIX (e.g., CEREBRAS_API_KEY)
    - PREFIX_2, PREFIX_3, etc.

    Provides thread-safe round-robin rotation with cooldown tracking.
    """

    # Exponential backoff settings
    BASE_COOLDOWN = 30.0  # First failure cooldown (seconds)
    MAX_COOLDOWN = 120.0  # Maximum cooldown cap (seconds)

    def __init__(
        self,
        prefix: str,
        cooldown_seconds: float = 30.0,
        on_all_keys_exhausted: Callable[[], None] | None = None,
    ):
        """Discover all env vars matching PREFIX, PREFIX_2, PREFIX_3, etc.

        Args:
            prefix: Environment variable prefix (e.g., 'CEREBRAS_API_KEY')
            cooldown_seconds: Base cooldown duration for exhausted keys (default 30s)
            on_all_keys_exhausted: Optional callback when all keys are exhausted
        """
        self._prefix = prefix
        self._default_cooldown = cooldown_seconds
        self._lock = threading.Lock()
        self._on_all_keys_exhausted = on_all_keys_exhausted

        # Discover keys from environment
        self._keys: list[str] = self._discover_keys()
        if not self._keys:
            raise RuntimeError(f"No API keys found matching pattern {prefix}[_N]")

        # Track state per key (consecutive failures, cooldown)
        self._key_state: dict[str, KeyState] = {key: KeyState() for key in self._keys}

        # Track exhausted keys: key -> expiry timestamp (kept for backward compatibility)
        self._exhausted: dict[str, float] = {}

        # Round-robin iterator
        self._cycle: Iterator[str] = cycle(self._keys)

    def _discover_keys(self) -> list[str]:
        """Find all environment variables matching the prefix pattern."""
        keys: list[str] = []
        pattern = re.compile(rf"^{re.escape(self._prefix)}(_\d+)?$")

        for var_name in sorted(os.environ.keys()):
            if pattern.match(var_name):
                value = os.environ.get(var_name, "").strip()
                if value:
                    keys.append(value)

        return keys

    def _recover_expired(self) -> None:
        """Remove keys from exhausted set if cooldown has expired."""
        now = time.time()
        expired = [k for k, expiry in self._exhausted.items() if now >= expiry]
        for k in expired:
            del self._exhausted[k]

    def get_next_key(self) -> str:
        """Get next available key in rotation.

        Returns:
            An API key string

        Raises:
            RuntimeError: If all keys are currently exhausted
        """
        with self._lock:
            self._recover_expired()

            # Try up to total_count times to find an available key
            for _ in range(len(self._keys)):
                key = next(self._cycle)
                if key not in self._exhausted:
                    return key

            # All keys exhausted
            raise RuntimeError(
                f"All {len(self._keys)} API keys are exhausted. "
                f"Earliest recovery in {self._earliest_recovery():.1f}s"
            )

    def _earliest_recovery(self) -> float:
        """Return seconds until the next key recovers."""
        if not self._exhausted:
            return 0.0
        now = time.time()
        return max(0.0, min(self._exhausted.values()) - now)

    def _calculate_backoff_cooldown(self, consecutive_failures: int) -> float:
        """Calculate cooldown based on consecutive failures with exponential backoff.

        Args:
            consecutive_failures: Number of consecutive failures for this key

        Returns:
            Cooldown duration in seconds (30s, 60s, 120s capped)
        """
        # Exponential backoff: 30s * 2^(failures-1), capped at 120s
        # failures=1 -> 30s, failures=2 -> 60s, failures=3+ -> 120s
        if consecutive_failures <= 0:
            return self.BASE_COOLDOWN
        multiplier = 2 ** (consecutive_failures - 1)
        cooldown = self.BASE_COOLDOWN * multiplier
        return min(cooldown, self.MAX_COOLDOWN)

    def mark_exhausted(self, key: str, cooldown_seconds: float | None = None):
        """Mark a key as exhausted after hitting rate limit.

        Uses exponential backoff based on consecutive failures unless
        cooldown_seconds is explicitly provided.

        Args:
            key: The API key to mark as exhausted
            cooldown_seconds: Override calculated cooldown duration
        """
        with self._lock:
            if key in self._keys:
                # Increment consecutive failures
                state = self._key_state.get(key)
                if state is None:
                    state = KeyState()
                    self._key_state[key] = state

                state.consecutive_failures += 1

                # Calculate cooldown with exponential backoff
                if cooldown_seconds is not None:
                    cooldown = cooldown_seconds
                else:
                    cooldown = self._calculate_backoff_cooldown(state.consecutive_failures)

                expiry = time.time() + cooldown
                self._exhausted[key] = expiry
                state.cooldown_until = datetime.fromtimestamp(expiry)

    def mark_success(self, key: str):
        """Mark a key as successful, resetting its backoff counter.

        Call this when a request using this key succeeds.

        Args:
            key: The API key that succeeded
        """
        with self._lock:
            if key in self._keys:
                state = self._key_state.get(key)
                if state is not None:
                    state.consecutive_failures = 0
                    state.cooldown_until = None

    def get_key_state(self, key: str) -> KeyState | None:
        """Get the current state for a key.

        Args:
            key: The API key to check

        Returns:
            KeyState or None if key not found
        """
        with self._lock:
            return self._key_state.get(key)

    def reset(self) -> None:
        """Reset all keys to available state.

        Clears exhausted status and resets failure counters for all keys.
        Use when transitioning to a new model to give all keys a fresh start.
        """
        with self._lock:
            self._exhausted.clear()
            for key in self._keys:
                self._key_state[key] = KeyState()

    @property
    def available_count(self) -> int:
        """Number of non-exhausted keys currently available."""
        with self._lock:
            self._recover_expired()
            return len(self._keys) - len(self._exhausted)

    @property
    def total_count(self) -> int:
        """Total number of discovered keys."""
        return len(self._keys)
