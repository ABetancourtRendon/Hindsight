"""Hindsight planning by cross-entropy search."""
from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from .predictor import Action

if TYPE_CHECKING:
    from .predictor import Predictor, Transition

ACTION_LOW, ACTION_HIGH = -1.0, 1.0
"""The search space, the unit box ``[ACTION_LOW, ACTION_HIGH]^A``: the action space of the hindsight envs."""

ELITE_FRACTION = 0.2
"""Share of an iteration's samples that refit the sampling distribution; at least 2 of them."""

STD_FLOOR = 1e-3
"""Smallest standard deviation of the sampling distribution, per axis."""

BATCH_SIZE = 512
"""Candidates per batch through the predictor."""

Score = Callable[[np.ndarray], np.ndarray]
"""``(N, A)`` candidate actions -> ``(N,)`` numbers to minimize."""


def search_seed(goal: np.ndarray, factual_action: np.ndarray) -> int:
    """Seed of the search for one planning call: a digest of the goal and the factual action.

    ``hindsight_plan`` has no seed argument, so its candidates are made
    reproducible from the inputs of the call: the same transition and goal
    always draw the same candidates, in whatever order the calls come. A
    planner that scores the same transition differently, such as one without
    the outcome, draws the same first candidates when it uses this seed.
    """
    material = np.asarray(goal, dtype=np.float64).tobytes() + np.asarray(factual_action, dtype=np.float32).tobytes()
    return int.from_bytes(hashlib.blake2b(material, digest_size=8).digest(), "little")


def counterfactual_states(predictor: "Predictor", transition: "Transition", candidates: np.ndarray) -> np.ndarray:
    """eq. 7 for a batch of candidate actions: ``(N, S)`` state estimates.

    This is ``hindsight.counterfactual`` in ``mode="readout"`` for every
    candidate at once. The source and outcome frames are embedded once, the
    term ``pi(mu(z_t, a))`` of the factual action is computed once, and only
    ``pi(mu(z_t, a'))`` is computed per candidate, ``BATCH_SIZE`` at a time.

    The state labels of the transition are never read.
    """
    candidates = np.asarray(candidates, dtype=np.float32)
    if candidates.ndim == 1:
        candidates = candidates[None]
    frames = np.asarray(transition.frames)
    if frames.ndim != 4:
        raise ValueError("transition.frames must have shape (k, H, W, 3)")
    action = np.asarray(transition.action, dtype=np.float32)
    if candidates.ndim != 2 or candidates.shape[1:] != action.shape:
        raise ValueError(f"candidates must have shape (N, {action.shape}), got {candidates.shape}")
    # The source frame at time t is the last context frame.
    z_t = predictor.encode(np.ascontiguousarray(frames[-1:]))[0]
    z_next = predictor.encode(np.ascontiguousarray(transition.next_frame, dtype=np.uint8)[None])[0]
    factual = predictor.readout(predictor.mu(z_t, action))
    outcome = predictor.readout(z_next)
    estimates = np.empty((len(candidates), np.shape(outcome)[-1]), dtype=np.result_type(outcome, np.float32))
    for start in range(0, len(candidates), BATCH_SIZE):
        query = candidates[start:start + BATCH_SIZE]
        alternative = predictor.readout(predictor.mu(np.tile(z_t, (len(query), 1)), query))
        estimates[start:start + len(query)] = outcome + alternative - factual
    return estimates


def cross_entropy_search(
    score: Score,
    action_dim: int,
    n_iters: int = 3,
    n_candidates: int = 64,
    seed: int = 0,
) -> tuple[Action, float]:
    """Cross-entropy search for the action with the lowest ``score`` in the unit box.

    ``score`` maps ``(N, A)`` candidate actions to ``(N,)`` numbers to
    minimize. Each of the ``n_iters`` iterations draws ``n_candidates`` samples
    from a normal distribution and clips them to the box. The best
    ``ELITE_FRACTION`` of them are the elites; their mean and standard
    deviation are the next iteration's distribution. The first distribution is
    centered on the box with unit standard deviation per axis, so its samples
    cover the box.

    Args:
        score: the candidates' scores.
        action_dim: ``A``, the width of an action.
        n_iters: number of iterations.
        n_candidates: samples per iteration.
        seed: seed of the generator that draws the samples.

    Returns:
        ``(action, score)``: the best action among the samples of every
        iteration and the final distribution's mean, with its score.
    """
    if action_dim < 1:
        raise ValueError(f"action_dim must be at least 1, got {action_dim}")
    if n_iters < 1:
        raise ValueError(f"n_iters must be at least 1, got {n_iters}")
    if n_candidates < 2:
        raise ValueError(f"n_candidates must be at least 2, got {n_candidates}")
    n_elites = min(n_candidates, max(2, round(ELITE_FRACTION * n_candidates)))
    rng = np.random.default_rng(seed)
    mean = np.zeros(action_dim)
    std = np.ones(action_dim)
    best_action, best_score = None, math.inf

    def evaluate(actions: np.ndarray) -> np.ndarray:
        """The scores of ``actions``, keeping the best action found so far."""
        nonlocal best_action, best_score
        scores = np.asarray(score(actions), dtype=np.float64).reshape(len(actions))
        if not np.all(np.isfinite(scores)):
            raise ValueError("the score of a candidate is not finite")
        best = int(np.argmin(scores))
        if scores[best] < best_score:
            best_action, best_score = actions[best].copy(), float(scores[best])
        return scores

    for _ in range(n_iters):
        samples = np.clip(rng.normal(mean, std, size=(n_candidates, action_dim)), ACTION_LOW, ACTION_HIGH)
        elites = samples[np.argsort(evaluate(samples), kind="stable")[:n_elites]]
        mean = elites.mean(axis=0)
        std = np.maximum(elites.std(axis=0), STD_FLOOR)
    evaluate(mean[None])
    return best_action, best_score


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

    The search space is the unit box ``[-1, 1]^A``, ``A`` being the width of
    the transition's action. A candidate ``a'`` scores the squared distance of
    eq. 7 to the goal,
    ``hindsight.counterfactual(predictor, transition, a')``; the candidates
    of an iteration are scored in one batch (``counterfactual_states``). The
    call has no seed argument, so the candidates are drawn from a seed derived
    from the goal and the factual action (``search_seed``): the same call
    always returns the same action. The state labels of the transition are
    never read.
    """
    goal = np.asarray(goal, dtype=np.float64)
    if goal.ndim != 1 or goal.size == 0:
        raise ValueError(f"goal must be a vector of state coordinates, got shape {goal.shape}")
    action = np.asarray(transition.action, dtype=np.float32)
    if action.ndim != 1 or action.size == 0:
        raise ValueError(f"transition.action must be a vector, got shape {action.shape}")

    def score(candidates: np.ndarray) -> np.ndarray:
        estimates = counterfactual_states(predictor, transition, candidates)
        if estimates.shape[-1] != goal.shape[0]:
            raise ValueError(f"goal must have the readout's width {estimates.shape[-1]}, got {goal.shape[0]}")
        return ((estimates - goal) ** 2).sum(axis=1)

    best, _ = cross_entropy_search(score, len(action), n_iters, n_candidates, search_seed(goal, action))
    return best
