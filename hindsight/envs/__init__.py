"""Environments. Every env follows the contract in ``CounterfactualEnv``."""
from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from gymnasium.spaces import Box


@runtime_checkable
class CounterfactualEnv(Protocol):
    """Contract every hindsight env satisfies (gymnasium-style, pixel observations).

    ``reset`` draws a source state and a hidden disturbance; ``step`` applies
    one action and returns the outcome frame. ``snapshot`` and ``restore``
    replay the same source state under the same realized disturbance, which is
    what paired rollouts need (rho estimation, counterfactual ground truth).
    ``reset(options={"state": s})`` starts from state ``s`` and draws a fresh
    disturbance, which is how paired rollouts vary the disturbance under a
    fixed source state.
    """

    observation_space: "Box"
    action_space: "Box"

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        """Start an episode: returns ``(frame, info)``; ``info["state"]`` is the physical-state label."""

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Apply one action: returns ``(frame, reward, terminated, truncated, info)``."""

    def snapshot(self) -> dict:
        """Full simulator state: dynamics state, realized disturbance and RNG state."""

    def restore(self, state: dict) -> None:
        """Return to a snapshot, disturbance and RNG included."""
