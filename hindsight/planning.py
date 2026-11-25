"""Hindsight planning by cross-entropy search."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .predictor import Action

if TYPE_CHECKING:
    from .predictor import Predictor, Transition


def hindsight_plan(
    predictor: "Predictor",
    transition: "Transition",
    goal: np.ndarray,
    n_iters: int = 3,
    n_candidates: int = 64,
) -> Action:
    """Action that would have reached ``goal`` under the transition's realized disturbance.

    The search starts from the transition's source state and realized
    disturbance, scores candidate actions with ``hindsight.counterfactual``,
    and refines them with the cross-entropy method: ``n_iters`` iterations of
    ``n_candidates`` samples, keeping the elites of each iteration.

    Args:
        predictor: fitted predictor.
        transition: one factual transition.
        goal: target physical state, in the readout's coordinates.
        n_iters: number of cross-entropy iterations.
        n_candidates: samples per iteration.

    Returns:
        The best action found, in the env's action space.
    """
    raise NotImplementedError("skeleton: not implemented yet")
