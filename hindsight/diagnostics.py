"""Diagnostics: interaction ratio rho and the shuffle test.

    rho(a, a') = tr Var[Y(a') - Y(a)] / tr Var[Y(a')]

``Y(a)`` and ``Y(a')`` are paired outcomes: the same source state and the same
realized disturbance, two actions. The variance is taken over disturbance
draws and ``tr Var`` sums it over coordinates. The numerator is the risk of
residual reuse with exact factual means; the denominator is the minimum risk
of any predictor without the observed outcome. So ``rho < 1`` iff residual
reuse beats the best no-outcome predictor, and ``rho = 0`` is exact.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .envs import CounterfactualEnv
    from .predictor import Predictor, Transition


def diagnose(
    env: "CounterfactualEnv",
    predictor: "Predictor",
    n_events: int = 200,
) -> dict:
    """Estimate the interaction ratio rho from paired rollouts of ``env``.

    Each event restores the same source state and the same realized
    disturbance and rolls out two actions; outcomes are scored in the
    predictor's readout coordinates. Counterfactual outcomes are used for
    this diagnostic only, never for training or model selection.

    Args:
        env: environment following ``hindsight.envs.CounterfactualEnv``.
        predictor: fitted predictor (supplies the readout coordinates).
        n_events: number of paired events.

    Returns keys:
        rho: the estimate.
        rho_se: standard error of the estimate.
        numerator: ``tr Var[Y(a') - Y(a)]``.
        denominator: ``tr Var[Y(a')]``.
        per_coordinate: ``(2, S)`` numerator and denominator per coordinate.
        n_events: number of events.
        residual_reuse_valid: ``rho < 1``.
    """
    raise NotImplementedError("skeleton: not implemented yet")


def shuffle_test(
    predictor: "Predictor",
    transitions: "list[Transition]",
    alt_actions: np.ndarray,
    outcomes: np.ndarray,
    *,
    n_shuffles: int = 20,
    seed: int = 0,
) -> dict:
    """Sanity check that the correction uses the realized outcome.

    Each source is re-paired with another event's outcome. Counterfactual
    accuracy must collapse under the shuffled pairing; if it does not, the
    model is cheating.

    Returns keys: ``r2_true``, ``r2_shuffled``, ``n_shuffles``.
    """
    raise NotImplementedError("skeleton: not implemented yet")
