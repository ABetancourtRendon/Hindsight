"""Counterfactual R2 harness and baselines.

The correction and every baseline are scored on the same held-out events: a
factual transition, an alternative action, and the true outcome of that
alternative under the realized disturbance.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .counterfactual import correction_terms
from .predictor import Action  # noqa: F401  (shared action type)

if TYPE_CHECKING:
    from .predictor import Predictor, Transition


def joint_r2(estimates: np.ndarray, outcomes: np.ndarray) -> float:
    """R2 pooled over events and coordinates: ``1 - SSE / SST``.

    ``SSE`` sums the squared errors of the estimates and ``SST`` the squared
    deviations of the true outcomes from their mean, over every event and every
    coordinate of the scored set. Non-finite inputs raise instead of silently
    flowing a NaN into a report.
    """
    estimates = np.asarray(estimates, dtype=np.float64)
    outcomes = np.asarray(outcomes, dtype=np.float64)
    if estimates.shape != outcomes.shape:
        raise ValueError(f"estimates and outcomes must have the same shape, got {estimates.shape} and {outcomes.shape}")
    if not (np.all(np.isfinite(estimates)) and np.all(np.isfinite(outcomes))):
        raise ValueError(
            "R2 is undefined for non-finite values: a NaN or Inf in the estimates or the outcomes "
            "means a model or an event diverged, and the score would silently be NaN"
        )
    total = float(((outcomes - outcomes.mean(axis=0)) ** 2).sum())
    if total <= 0.0:
        raise ValueError("R2 is undefined: the true outcomes have no variance")
    return float(1.0 - ((estimates - outcomes) ** 2).sum() / total)


def _event_embeddings(predictor: "Predictor", transitions: "list[Transition]") -> tuple[np.ndarray, np.ndarray]:
    """Source and outcome embeddings of the events, ``(N, dim)`` each.

    Each distinct frame is embedded once, however many events share it.
    """
    index: dict[bytes, int] = {}
    frames: list[np.ndarray] = []
    rows: list[list[int]] = [[], []]
    for transition in transitions:
        pairs = ((np.asarray(transition.frames)[-1], rows[0]), (np.asarray(transition.next_frame), rows[1]))
        for frame, event_rows in pairs:
            frame = np.ascontiguousarray(frame)
            key = frame.tobytes()
            if key not in index:
                index[key] = len(frames)
                frames.append(frame)
            event_rows.append(index[key])
    embeddings = predictor.encode(np.stack(frames))
    return embeddings[rows[0]], embeddings[rows[1]]


def _re_pairings(n_events: int, n_shuffles: int, seed: int) -> np.ndarray:
    """``n_shuffles`` random re-pairings of ``n_events`` outcomes: ``(n_shuffles, n_events)``.

    Row ``k`` says which event's outcome event ``i`` receives in shuffle ``k``.
    The pairings come from numpy's ``default_rng(seed)``. A permutation with a
    fixed point would leave an event with its own outcome, so those are drawn
    again.
    """
    if n_events < 2:
        raise ValueError("re-pairing outcomes needs at least two events")
    rng = np.random.default_rng(seed)
    identity = np.arange(n_events)
    pairings = []
    while len(pairings) < n_shuffles:
        permutation = rng.permutation(n_events)
        if not np.any(permutation == identity):
            pairings.append(permutation)
    return np.reshape(np.asarray(pairings, dtype=np.int64), (n_shuffles, n_events))


def score_events(
    predictor: "Predictor",
    transitions: "list[Transition]",
    alt_actions: np.ndarray,
    outcomes: np.ndarray,
    *,
    mode: str = "readout",
    oracle: np.ndarray | None = None,
    n_shuffles: int = 20,
    seed: int = 0,
) -> dict:
    """Squared errors, R2 and estimates of the correction and its baselines.

    The arguments are those of ``counterfactual_r2``. The result holds:

    - ``estimates``: the ``(N, S)`` state estimates of ``counterfactual``,
      ``no_outcome_predictor`` and ``factual_copying``.
    - ``squared_error``, ``r2``: their sums of squared errors and their R2.
    - ``outcome_term``, ``contrast``: the correction is
      ``outcome_term + contrast``; in ``mode="readout"`` both are state
      estimates, in ``mode="feature"`` embeddings.
    - ``shuffled_r2``: the R2 of each of the ``n_shuffles`` re-pairings.
    - ``shuffled_outcomes``: the R2 pooled over the re-pairings.
    - ``oracle_squared_error``, ``relative_risk``: ``None`` without ``oracle``.
    - ``total_sum_of_squares``, ``n_events``.
    """
    n = len(transitions)
    alt_actions = np.asarray(alt_actions, dtype=np.float32)
    outcomes = np.asarray(outcomes, dtype=np.float64)
    if (
        alt_actions.ndim != 2 or len(alt_actions) != n
        or outcomes.ndim != 2 or len(outcomes) != n or n == 0
    ):
        raise ValueError(
            f"alt_actions must have shape ({n}, A) and outcomes ({n}, S); got {alt_actions.shape} and {outcomes.shape}"
        )
    if oracle is not None and np.asarray(oracle).shape != outcomes.shape:
        raise ValueError(f"oracle must have shape {outcomes.shape}, got {np.asarray(oracle).shape}")
    if not np.all(np.isfinite(alt_actions)):
        raise ValueError("alt_actions must be finite; a NaN or Inf reached the scorer")
    if not np.all(np.isfinite(outcomes)):
        raise ValueError("outcomes must be finite; a NaN or Inf reached the scorer")
    z_t, z_next = _event_embeddings(predictor, transitions)
    action = np.stack([np.asarray(transition.action, dtype=np.float32) for transition in transitions])
    outcome_term, alternative, factual = correction_terms(predictor, z_t, z_next, action, alt_actions, mode)
    contrast = alternative - factual

    def correction(terms: np.ndarray) -> np.ndarray:
        """The correction for outcome terms of shape ``(..., N, S)``."""
        corrected = terms + contrast
        if mode == "feature":
            # eq. 6 gives an embedding; it is read out, like every other estimate.
            flat = corrected.reshape(-1, corrected.shape[-1])
            states = predictor.readout(flat)
            return np.asarray(states).reshape(corrected.shape[:-1] + (np.shape(states)[-1],))
        return corrected

    estimates = {
        "counterfactual": correction(outcome_term),
        "no_outcome_predictor": alternative if mode == "readout" else predictor.readout(alternative),
        "factual_copying": outcome_term if mode == "readout" else predictor.readout(z_next),
    }
    squared_error = {
        name: float(((np.asarray(estimate, dtype=np.float64) - outcomes) ** 2).sum())
        for name, estimate in estimates.items()
    }
    r2 = {name: joint_r2(estimate, outcomes) for name, estimate in estimates.items()}
    total = float(((outcomes - outcomes.mean(axis=0)) ** 2).sum())

    shuffled_r2 = None
    shuffled_outcomes = None
    if n_shuffles > 0:
        shuffled_estimates = correction(outcome_term[_re_pairings(n, n_shuffles, seed)])  # (n_shuffles, N, S)
        shuffled_r2 = [joint_r2(estimate, outcomes) for estimate in shuffled_estimates]
        shuffled_squared_error = float(((shuffled_estimates - outcomes) ** 2).sum()) / n_shuffles
        shuffled_outcomes = float(1.0 - shuffled_squared_error / total)

    oracle_squared_error = None
    relative_risk = None
    if oracle is not None:
        oracle_squared_error = float(((np.asarray(oracle, dtype=np.float64) - outcomes) ** 2).sum())
        relative_risk = squared_error["counterfactual"] / oracle_squared_error
    return {
        "estimates": estimates,
        "squared_error": squared_error,
        "r2": r2,
        "outcome_term": outcome_term,
        "contrast": contrast,
        "shuffled_r2": shuffled_r2,
        "shuffled_outcomes": shuffled_outcomes,
        "oracle_squared_error": oracle_squared_error,
        "relative_risk": relative_risk,
        "total_sum_of_squares": total,
        "n_events": n,
    }


def counterfactual_r2(
    predictor: "Predictor",
    transitions: "list[Transition]",
    alt_actions: np.ndarray,
    outcomes: np.ndarray,
    *,
    mode: str = "readout",
    oracle: np.ndarray | None = None,
    n_shuffles: int = 20,
    seed: int = 0,
) -> dict:
    """Score the correction and its baselines on held-out events.

    Args:
        predictor: fitted predictor.
        transitions: the factual transitions of the events.
        alt_actions: ``(N, A)`` alternative actions.
        outcomes: ``(N, S)`` true outcomes of the alternative actions under
            the realized disturbance (counterfactual ground truth).
        mode: passed to ``hindsight.counterfactual``. In ``mode="feature"``
            the embedding of eq. 6 is read out with ``pi`` before it is scored,
            so every estimate is a state.
        oracle: optional, keyword-only, default ``None``; ``(N, S)``. The
            predictions of the oracle predictor without the outcome: the
            simulator started from the true source state with the disturbance
            replaced by its mean. The metrics have no simulator, so the caller
            supplies these. Without them ``relative_risk`` is ``None``.
        n_shuffles: optional, keyword-only, default 20. The number of random
            re-pairings behind ``shuffled_outcomes``. Each re-pairing is a
            permutation of the events without a fixed point, so no event keeps
            its own outcome. ``0`` skips the test and ``shuffled_outcomes`` is
            ``None``.
        seed: optional, keyword-only, default 0. The seed of the generator that
            draws the re-pairings; the same seed draws the same re-pairings. It
            has no effect on the other keys.

    Returns keys (each a scalar R2 unless noted):
        counterfactual: the correction under test.
        no_outcome_predictor: the world model alone, ``pi(mu(z_t, a'))``.
        factual_copying: the observed outcome, with no action contrast.
        shuffled_outcomes: the correction with outcomes re-paired across
            events; must collapse, otherwise the correction is cheating. Each
            re-pairing gives every event the outcome of another event; the
            squared errors of the ``n_shuffles`` re-pairings are pooled.
        relative_risk: counterfactual squared error divided by that of the
            oracle predictor without the outcome (the simulator with the
            disturbance replaced by its mean).
        n_events: number of events scored.

    Every R2 is pooled over events and coordinates (``joint_r2``).
    """
    scored = score_events(
        predictor, transitions, alt_actions, outcomes,
        mode=mode, oracle=oracle, n_shuffles=n_shuffles, seed=seed,
    )
    return {
        "counterfactual": scored["r2"]["counterfactual"],
        "no_outcome_predictor": scored["r2"]["no_outcome_predictor"],
        "factual_copying": scored["r2"]["factual_copying"],
        "shuffled_outcomes": scored["shuffled_outcomes"],
        "relative_risk": scored["relative_risk"],
        "n_events": scored["n_events"],
    }
