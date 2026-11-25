"""Counterfactual correction: eq. 6 (feature space) and eq. 7 (after readout)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .predictor import Action

if TYPE_CHECKING:
    from .predictor import Predictor, Transition


def fit_readout(embeddings: np.ndarray, states: np.ndarray, *, seed: int = 0):
    """Fit the readout ``pi`` (an MLP) on factual frames with physical-state labels.

    Args:
        embeddings: ``(N, dim)`` frozen-encoder embeddings of factual frames.
        states: ``(N, S)`` physical-state labels of the same frames.
    """
    raise NotImplementedError("skeleton: not implemented yet")


def counterfactual(
    predictor: "Predictor",
    transition: "Transition",
    alt_action: Action,
    mode: str = "readout",
) -> np.ndarray:
    """Outcome of ``alt_action`` under the transition's realized disturbance.

    The observed outcome carries the realized disturbance; the world model
    carries the action. The transition's action must be the one that was
    actually taken.

    ``mode="feature"`` (eq. 6, needs no state labels)::

        z_hat = z_{t+1} + mu(z_t, a') - mu(z_t, a)

    ``mode="readout"`` (eq. 7, needs the fitted readout ``pi``)::

        s_hat = pi(z_{t+1}) + pi(mu(z_t, a')) - pi(mu(z_t, a))

    Args:
        predictor: fitted predictor with its frozen encoder and readout.
        transition: one factual transition (source frame, factual action, outcome frame).
        alt_action: the alternative action ``a'``.
        mode: ``"readout"`` or ``"feature"``.

    Returns:
        Feature embedding (``mode="feature"``) or physical-state estimate
        (``mode="readout"``).
    """
    raise NotImplementedError("skeleton: not implemented yet")
