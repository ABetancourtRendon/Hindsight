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

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from .metrics import score_events

if TYPE_CHECKING:
    from .envs import CounterfactualEnv
    from .predictor import Predictor, Transition

BOOTSTRAP_RESAMPLES = 400


def estimate_rho(
    env: "CounterfactualEnv",
    n_events: int = 200,
    n_repeats: int = 8,
    readout: Callable[[np.ndarray], np.ndarray] | None = None,
    seed: int = 0,
) -> dict:
    """Interaction ratio rho from paired rollouts of ``env``.

    Each event draws a source state and a pair of actions ``(a, a')``. The
    source state is then started ``n_repeats`` times with a fresh disturbance,
    and both actions are rolled out under each disturbance from the same
    snapshot, which gives the paired outcomes ``Y(a)`` and ``Y(a')`` that the
    definition of rho needs. Counterfactual outcomes are used for this
    diagnostic only, never for training or model selection.

    Args:
        env: follows ``hindsight.envs.CounterfactualEnv``.
        n_events: number of events, each with its own source state and action pair.
        n_repeats: disturbance draws per event; at least 2.
        readout: maps an outcome frame to the coordinates rho is computed in.
            ``None`` uses the simulator's own state label ``info["state"]``.
        seed: seeds the env and the action sampling.

    Returns keys:
        rho: the estimate.
        rho_se: standard error of the estimate (bootstrap over events).
        numerator: ``tr Var[Y(a') - Y(a)]``, averaged over events.
        denominator: ``tr Var[Y(a')]``, averaged over events.
        per_coordinate: ``(2, S)`` numerator and denominator per coordinate.
        n_events, n_repeats: sample sizes.
        residual_reuse_valid: ``rho < 1``.
    """
    if n_repeats < 2:
        raise ValueError("n_repeats must be at least 2 to estimate a variance")
    env.reset(seed=seed)
    env.action_space.seed(seed)

    def outcome(action: np.ndarray) -> np.ndarray:
        frame, _, _, _, info = env.step(action)
        state = readout(frame) if readout is not None else info["state"]
        return np.asarray(state, dtype=np.float64)

    events = []
    for _ in range(n_events):
        _, info = env.reset()
        state = info["state"]
        factual_action = env.action_space.sample()
        alt_action = env.action_space.sample()
        repeats = []
        for _ in range(n_repeats):
            env.reset(options={"state": state})
            snapshot = env.snapshot()
            factual = outcome(factual_action)
            env.restore(snapshot)
            repeats.append([factual, outcome(alt_action)])
        events.append(repeats)
    paired = np.asarray(events)  # (E, R, 2, S): [..., 0, :] is Y(a), [..., 1, :] is Y(a')

    # Unbiased sample variance over the disturbance draws of each event.
    factor = n_repeats / (n_repeats - 1)

    def squared_deviations(values: np.ndarray) -> np.ndarray:
        """(E, R, S) -> (E, R, S): squared deviations from each event's mean, scaled to be unbiased."""
        return factor * (values - values.mean(axis=1, keepdims=True)) ** 2

    difference = paired[:, :, 1] - paired[:, :, 0]
    numerator = squared_deviations(difference).sum(axis=2).mean(axis=1)
    denominator = squared_deviations(paired[:, :, 1]).sum(axis=2).mean(axis=1)

    def ratio(index: np.ndarray) -> float:
        return float(numerator[index].sum() / denominator[index].sum())

    rng = np.random.default_rng(seed)
    bootstrap = np.array(
        [ratio(rng.integers(0, n_events, n_events)) for _ in range(BOOTSTRAP_RESAMPLES)]
    )
    rho = ratio(np.arange(n_events))
    # Averaged over events and draws; summed over coordinates it reproduces the two traces.
    per_coordinate = np.stack(
        [squared_deviations(difference), squared_deviations(paired[:, :, 1])]
    ).mean(axis=(1, 2))
    return {
        "rho": rho,
        "rho_se": float(bootstrap.std(ddof=1)),
        "numerator": float(numerator.mean()),
        "denominator": float(denominator.mean()),
        "per_coordinate": per_coordinate,
        "n_events": n_events,
        "n_repeats": n_repeats,
        "residual_reuse_valid": rho < 1.0,
    }


def diagnose(
    env: "CounterfactualEnv",
    predictor: "Predictor",
    n_events: int = 200,
) -> dict:
    """Estimate the interaction ratio rho in the predictor's readout coordinates.

    Runs ``estimate_rho`` on paired rollouts of ``env``, scoring each outcome
    frame with the predictor's encoder and readout. Counterfactual outcomes
    are used for this diagnostic only, never for training or model selection.

    Args:
        env: environment following ``hindsight.envs.CounterfactualEnv``.
        predictor: fitted predictor (supplies the readout coordinates).
        n_events: number of paired events.

    Returns: the keys documented on ``estimate_rho``.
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

    The correction is scored by ``hindsight.metrics.score_events`` in
    ``mode="readout"``. ``r2_true`` is the R2 of the correction on the true
    pairing and ``r2_shuffled`` the R2 pooled over the ``n_shuffles``
    re-pairings, each of which gives every event another event's outcome.
    With ``0`` re-pairings ``r2_shuffled`` is ``None``.

    Returns keys: ``r2_true``, ``r2_shuffled``, ``n_shuffles``.
    """
    scored = score_events(predictor, transitions, alt_actions, outcomes, n_shuffles=n_shuffles, seed=seed)
    return {
        "r2_true": scored["r2"]["counterfactual"],
        "r2_shuffled": scored["shuffled_outcomes"],
        "n_shuffles": n_shuffles,
    }
