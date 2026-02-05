"""Thread-safe Cerebras model rotation with cooldown for rate-limited models."""

from __future__ import annotations

import threading
import time
from itertools import cycle
from typing import Iterator


# Available Cerebras models in order of preference
CEREBRAS_MODELS = [
    "gpt-oss-120b",             # Large model
    "qwen-3-32b",               # Good balance
    "zai-glm-4.7",              # Alternative
]


class ModelRotator:
    """Rotate Cerebras models with automatic cooldown recovery for rate-limited models.

    When a model is rate-limited, it's marked as exhausted and the rotator moves
    to the next available model. After a cooldown period, exhausted models
    are recovered and can be used again.
    """

    def __init__(
        self,
        models: list[str] | None = None,
        cooldown_seconds: float = 60.0,
    ):
        """Initialize model rotator.

        Args:
            models: List of model names to rotate through. Uses CEREBRAS_MODELS if None.
            cooldown_seconds: Default cooldown duration for exhausted models.
        """
        self._models = models or CEREBRAS_MODELS.copy()
        if not self._models:
            raise ValueError("At least one model is required")

        self._default_cooldown = cooldown_seconds
        self._lock = threading.Lock()

        # Track exhausted models: model -> expiry timestamp
        self._exhausted: dict[str, float] = {}

        # Current model index
        self._current_index = 0

    def _recover_expired(self) -> None:
        """Remove models from exhausted set if cooldown has expired."""
        now = time.time()
        expired = [m for m, expiry in self._exhausted.items() if now >= expiry]
        for m in expired:
            del self._exhausted[m]

    def get_current_model(self) -> str:
        """Get the current model without advancing.

        Returns:
            The current model name.

        Raises:
            RuntimeError: If all models are currently exhausted.
        """
        with self._lock:
            self._recover_expired()

            # Find first non-exhausted model starting from current index
            for i in range(len(self._models)):
                idx = (self._current_index + i) % len(self._models)
                model = self._models[idx]
                if model not in self._exhausted:
                    self._current_index = idx
                    return model

            # All models exhausted
            raise RuntimeError(
                f"All {len(self._models)} Cerebras models are exhausted. "
                f"Earliest recovery in {self._earliest_recovery():.1f}s"
            )

    def advance_to_next_model(self) -> str:
        """Advance to the next available model.

        Returns:
            The next model name.

        Raises:
            RuntimeError: If all models are currently exhausted.
        """
        with self._lock:
            self._recover_expired()

            # Start from after current index
            for i in range(1, len(self._models) + 1):
                idx = (self._current_index + i) % len(self._models)
                model = self._models[idx]
                if model not in self._exhausted:
                    self._current_index = idx
                    return model

            # All models exhausted
            raise RuntimeError(
                f"All {len(self._models)} Cerebras models are exhausted. "
                f"Earliest recovery in {self._earliest_recovery():.1f}s"
            )

    def _earliest_recovery(self) -> float:
        """Return seconds until the next model recovers."""
        if not self._exhausted:
            return 0.0
        now = time.time()
        return max(0.0, min(self._exhausted.values()) - now)

    def mark_exhausted(self, model: str, cooldown_seconds: float | None = None):
        """Mark a model as exhausted after hitting rate limit.

        Args:
            model: The model name to mark as exhausted.
            cooldown_seconds: Override default cooldown duration.
        """
        cooldown = cooldown_seconds if cooldown_seconds is not None else self._default_cooldown
        with self._lock:
            if model in self._models:
                self._exhausted[model] = time.time() + cooldown

    def reset_model(self, model: str):
        """Reset a model's exhausted status (e.g., after successful use).

        Args:
            model: The model name to reset.
        """
        with self._lock:
            if model in self._exhausted:
                del self._exhausted[model]

    @property
    def earliest_recovery_seconds(self) -> float:
        """Seconds until the next exhausted model recovers."""
        with self._lock:
            self._recover_expired()
            return self._earliest_recovery()

    @property
    def available_count(self) -> int:
        """Number of non-exhausted models currently available."""
        with self._lock:
            self._recover_expired()
            return len(self._models) - len(self._exhausted)

    @property
    def total_count(self) -> int:
        """Total number of models in rotation."""
        return len(self._models)

    @property
    def all_models(self) -> list[str]:
        """List of all models in rotation order."""
        return self._models.copy()

    @property
    def exhausted_models(self) -> list[str]:
        """List of currently exhausted models."""
        with self._lock:
            self._recover_expired()
            return list(self._exhausted.keys())
