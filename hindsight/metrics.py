"""Counterfactual R2 harness and baselines.

The correction and every baseline are scored on the same held-out events: a
factual transition, an alternative action, and the true outcome of that
alternative under the realized disturbance.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .predictor import Action  # noqa: F401  (shared action type)

if TYPE_CHECKING:
    from .predictor import Predictor, Transition


def counterfactual_r2(
    predictor: "Predictor",
    transitions: "list[Transition]",
    alt_actions: np.ndarray,
    outcomes: np.ndarray,
    *,
    mode: str = "readout",
) -> dict:
    """Score the correction and its baselines on held-out events.

    Args:
        predictor: fitted predictor.
        transitions: the factual transitions of the events.
        alt_actions: ``(N, A)`` alternative actions.
        outcomes: ``(N, S)`` true outcomes of the alternative actions under
            the realized disturbance (counterfactual ground truth).
        mode: passed to ``hindsight.counterfactual``.

    Returns keys (each a scalar R2 unless noted):
        counterfactual: the correction under test.
        no_outcome_predictor: the world model alone, ``pi(mu(z_t, a'))``.
        factual_copying: the observed outcome, with no action contrast.
        shuffled_outcomes: the correction with outcomes re-paired across
            events; must collapse, otherwise the correction is cheating.
        relative_risk: counterfactual squared error divided by that of the
            oracle predictor without the outcome (the simulator with the
            disturbance replaced by its mean).
        n_events: number of events scored.
    """
    raise NotImplementedError("skeleton: not implemented yet")
