"""JEPA predictor: architecture + training loop.

``mu`` is an ordinary factual predictor over frozen encoder features. It
predicts the displacement ``d(H, a)`` with squared loss against
``z_{t+1} - z_t``, so that ``mu(H, a) = z_t + d(H, a)``. It is never trained
on a counterfactual outcome.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .encoders import FrozenEncoder
    from .envs import CounterfactualEnv

Action = np.ndarray
"""Action vectors are plain numpy arrays in the env's action space."""


@dataclass
class Transition:
    """One factual transition as logged by the env.

    Attributes:
        frames: ``(k, H, W, 3)`` uint8 context frames, oldest first;
            ``frames[-1]`` is the source frame at time ``t``.
        action: factual action taken at time ``t``.
        next_frame: ``(H, W, 3)`` uint8 outcome frame at time ``t + 1``.
        past_actions: ``(k - 1, A)`` actions between the context frames;
            ``None`` when ``k = 1``.
        state: physical-state label at time ``t``, or ``None``.
        next_state: physical-state label at time ``t + 1``, or ``None``.
    """

    frames: np.ndarray
    action: Action
    next_frame: np.ndarray
    past_actions: Action | None = None
    state: np.ndarray | None = None
    next_state: np.ndarray | None = None


@dataclass
class PredictorConfig:
    """Training recipe. Defaults are the paper's predictor spec."""

    context_frames: int = 1  # k in {1, 2, 3}
    width: int = 1024
    n_blocks: int = 2  # self-attention blocks
    peak_lr: float = 3e-4
    warmup_frac: float = 0.05  # linear warmup, then cosine decay to 1% of peak
    weight_decay: float = 0.0  # AdamW
    grad_clip: float = 1.0
    batch_size: int = 64
    dtype: str = "bf16"
    seed: int = 0


@dataclass
class Predictor:
    """A fitted factual predictor: frozen encoder, ``mu`` network, frozen readout."""

    config: PredictorConfig
    encoder_name: str = "dinov2-s"
    factual_holdout_loss: float = float("nan")  # set by fit_predictor

    def encode(self, frames: np.ndarray, batch_size: int = 16) -> np.ndarray:
        """Frozen-encoder embeddings: ``(N, H, W, 3)`` uint8 -> ``(N, dim)`` float32."""
        raise NotImplementedError("skeleton: not implemented yet")

    def mu(
        self,
        z_t: np.ndarray,
        action: Action,
        *,
        context: np.ndarray | None = None,
        past_actions: Action | None = None,
    ) -> np.ndarray:
        """Predicted next-feature embedding: ``mu(H, a) = z_t + d(H, a)``.

        Args:
            z_t: ``(N, dim)`` embeddings of the source frame.
            action: ``(N, A)`` query actions.
            context: ``(k - 1, N, dim)`` embeddings of the older frames.
            past_actions: ``(N, k - 1, A)`` actions between the context frames.
        """
        raise NotImplementedError("skeleton: not implemented yet")

    def readout(self, z: np.ndarray) -> np.ndarray:
        """Frozen readout ``pi``: feature embeddings -> physical-state estimate."""
        raise NotImplementedError("skeleton: not implemented yet")


def fit_predictor(
    env: "CounterfactualEnv",
    encoder: str = "dinov2-s",
    n_episodes: int = 8000,
    context_frames: int = 1,
    seed: int = 0,
) -> Predictor:
    """Collect factual episodes from ``env`` and fit the predictor and readout on them.

    The data-collection policy must not react to the hidden disturbance, and
    the action that was actually taken is always logged. Training and model
    selection use factual transitions only: checkpoints are chosen by factual
    holdout loss. The encoder is frozen. The readout ``pi`` is an MLP fitted
    on factual frames that carry physical-state labels.

    Args:
        env: environment following ``hindsight.envs.CounterfactualEnv``.
        encoder: key of ``hindsight.encoders.ENCODERS``.
        n_episodes: number of factual episodes to collect.
        context_frames: ``k``, the number of source frames the predictor sees.
        seed: seeds collection, initialization and training.

    Returns:
        The fitted ``Predictor``.
    """
    raise NotImplementedError("skeleton: not implemented yet")
