"""The planner: cross-entropy search on known landscapes, eq. 7 scored in batches, the public contract."""
from __future__ import annotations

import numpy as np
import pytest

import hindsight
from hindsight.planning import ACTION_HIGH, ACTION_LOW, counterfactual_states, cross_entropy_search, search_seed
from hindsight.predictor import Transition
from test_counterfactual import (
    A,
    Z_NEXT,
    SyntheticPredictor,
    frame,
    real_predictor,
    real_transition,
    transition,
)

D = np.array([0.25, 0.5])  # the realized disturbance of the synthetic world
Z_T_PLAN = np.array([1.0, 1.0])
FACTUAL = np.array([0.2, -0.4])
OPTIMUM = np.array([0.6, -0.5])  # the action the planner has to find


def linear(action):
    return np.asarray(action, dtype=np.float64)


def curved(action):
    """An effect that is not linear in the action: ``f(a) = [a0, a1 + 0.4 * a0^2]``."""
    action = np.asarray(action, dtype=np.float64)
    return np.stack([action[..., 0], action[..., 1] + 0.4 * action[..., 0] ** 2], axis=-1)


class CurvedPredictor(SyntheticPredictor):
    """``mu(z, a) = z + f(a)`` with the curved ``f``; the world below is exact for it."""

    def mu(self, z_t, action, **_):
        return np.asarray(z_t, dtype=np.float64) + curved(action)


def exact_world(predictor, effect):
    """An exact world: the outcome of ``a'`` is ``z_t + f(a') + d``; ``OPTIMUM`` reaches ``goal``."""
    z_next = Z_T_PLAN + effect(FACTUAL) + D
    goal = Z_T_PLAN + effect(OPTIMUM) + D
    return transition(Z_T_PLAN, FACTUAL, z_next), goal


@pytest.mark.parametrize(
    "predictor, effect",
    [
        pytest.param(SyntheticPredictor(scale=1.0), linear, id="linear"),
        pytest.param(CurvedPredictor(scale=1.0), curved, id="curved"),
    ],
)
def test_hindsight_plan_recovers_a_known_optimum(predictor, effect):
    tr, goal = exact_world(predictor, effect)
    action = hindsight.hindsight_plan(predictor, tr, goal)
    assert action.shape == (2,) and np.all(np.isfinite(action))
    assert np.all(action >= ACTION_LOW) and np.all(action <= ACTION_HIGH)
    np.testing.assert_allclose(action, OPTIMUM, atol=0.05)
    # A larger budget gets closer to the optimum.
    finer = hindsight.hindsight_plan(predictor, tr, goal, n_iters=8, n_candidates=256)
    np.testing.assert_allclose(finer, OPTIMUM, atol=0.01)


def test_cross_entropy_search_recovers_the_optimum_of_a_quadratic_and_stops_at_the_box():
    optimum = np.array([0.3, -0.6])
    action, value = cross_entropy_search(lambda actions: ((actions - optimum) ** 2).sum(axis=1), 2, seed=0)
    np.testing.assert_allclose(action, optimum, atol=0.03)
    assert value == pytest.approx(((action - optimum) ** 2).sum())
    # An optimum outside the box: the best action in the box is the clipped corner.
    outside = np.array([1.5, 0.3])
    action, _ = cross_entropy_search(lambda actions: ((actions - outside) ** 2).sum(axis=1), 2, seed=0)
    np.testing.assert_allclose(action, [ACTION_HIGH, 0.3], atol=0.03)


def test_the_seed_decides_the_candidates_and_the_best_sample_wins():
    seen = []

    def score(actions):
        seen.append(actions.copy())
        return ((actions - OPTIMUM) ** 2).sum(axis=1)

    action, value = cross_entropy_search(score, 2, n_iters=2, n_candidates=16, seed=7)
    # The first iteration samples a unit normal around the center of the box and clips it.
    first = np.clip(np.random.default_rng(7).normal(0.0, 1.0, size=(16, 2)), ACTION_LOW, ACTION_HIGH)
    np.testing.assert_array_equal(seen[0], first)
    evaluated = np.concatenate(seen)
    assert value == pytest.approx(((evaluated - OPTIMUM) ** 2).sum(axis=1).min())
    np.testing.assert_array_equal(action, evaluated[((evaluated - OPTIMUM) ** 2).sum(axis=1).argmin()])


def test_batched_estimates_equal_the_public_counterfactual_for_every_candidate():
    predictor = real_predictor()
    rng = np.random.default_rng(3)
    z_t, z_next = rng.uniform(0.5, 2.0, size=(2, 8))
    factual, alt = rng.uniform(-1.0, 1.0, size=(2, 2))
    tr = real_transition(z_t, factual, z_next)
    candidates = rng.uniform(-1.0, 1.0, size=(600, 2))  # more than one batch
    batched = counterfactual_states(predictor, tr, candidates)
    assert batched.shape == (600, 2)
    one_at_a_time = np.array([hindsight.counterfactual(predictor, tr, candidate) for candidate in candidates])
    np.testing.assert_allclose(batched, one_at_a_time, rtol=1e-4, atol=1e-5)


def test_plan_on_a_real_predictor_is_the_search_over_eq7():
    predictor = real_predictor()
    rng = np.random.default_rng(4)
    z_t, z_next = rng.uniform(0.5, 2.0, size=(2, 8))
    factual = rng.uniform(-1.0, 1.0, size=2)
    goal = rng.uniform(0.5, 2.5, size=2)
    tr = real_transition(z_t, factual, z_next)
    action = hindsight.hindsight_plan(predictor, tr, goal)
    expected, _ = cross_entropy_search(
        lambda candidates: ((counterfactual_states(predictor, tr, candidates) - goal) ** 2).sum(axis=1),
        2, 3, 64, search_seed(goal, factual),
    )
    np.testing.assert_array_equal(action, expected)
    # By the public counterfactual, the chosen action is at least as close to the goal as random actions.
    distance = lambda a: np.linalg.norm(hindsight.counterfactual(predictor, tr, a) - goal)  # noqa: E731
    random = rng.uniform(-1.0, 1.0, size=(200, 2))
    assert distance(action) <= min(distance(a) for a in random) + 1e-4


def test_the_same_call_returns_the_same_action():
    tr, goal = exact_world(CurvedPredictor(scale=1.0), curved)
    predictor = CurvedPredictor(scale=1.0)
    first = hindsight.hindsight_plan(predictor, tr, goal)
    hindsight.hindsight_plan(predictor, tr, goal + np.array([0.1, 0.0]))  # another call in between
    np.testing.assert_array_equal(hindsight.hindsight_plan(predictor, tr, goal), first)
    # The candidates belong to the call: another goal draws others.
    assert search_seed(goal, FACTUAL) != search_seed(goal + np.array([0.1, 0.0]), FACTUAL)


def test_the_action_stays_in_the_action_space_for_an_unreachable_goal():
    predictor = real_predictor()
    rng = np.random.default_rng(5)
    tr = real_transition(rng.uniform(0.5, 2.0, size=8), rng.uniform(-1.0, 1.0, size=2), rng.uniform(0.5, 2.0, size=8))
    action = hindsight.hindsight_plan(predictor, tr, np.array([50.0, -50.0]))
    assert action.shape == (2,) and np.all(np.isfinite(action))
    assert np.all(np.abs(action) <= 1.0)


def test_state_labels_of_the_transition_are_never_read():
    class Label:
        def __array__(self, *args, **kwargs):
            raise AssertionError("a state label was read")

    tr, goal = exact_world(SyntheticPredictor(scale=1.0), linear)
    tr.state, tr.next_state = Label(), Label()
    np.testing.assert_allclose(hindsight.hindsight_plan(SyntheticPredictor(scale=1.0), tr, goal), OPTIMUM, atol=0.05)


def test_candidates_of_another_width_than_the_factual_action_are_rejected():
    tr, _ = exact_world(SyntheticPredictor(scale=1.0), linear)
    with pytest.raises(ValueError, match=r"candidates must have shape \(N, \(2,\)\)"):
        counterfactual_states(SyntheticPredictor(scale=1.0), tr, np.zeros((3, 3)))
    single_frame = Transition(frames=np.zeros((3, 3, 3), dtype=np.uint8), action=A, next_frame=frame(Z_NEXT))
    with pytest.raises(ValueError, match="transition.frames must have shape"):
        counterfactual_states(SyntheticPredictor(scale=1.0), single_frame, np.zeros((3, 2)))


@pytest.mark.parametrize("kwargs", [{"n_iters": 0}, {"n_candidates": 1}])
def test_degenerate_searches_are_rejected(kwargs):
    tr, goal = exact_world(SyntheticPredictor(scale=1.0), linear)
    with pytest.raises(ValueError, match="must be at least"):
        hindsight.hindsight_plan(SyntheticPredictor(scale=1.0), tr, goal, **kwargs)


def test_a_goal_that_is_not_a_vector_of_the_readout_width_is_rejected():
    tr, goal = exact_world(SyntheticPredictor(scale=1.0), linear)
    with pytest.raises(ValueError, match="goal must be a vector"):
        hindsight.hindsight_plan(SyntheticPredictor(scale=1.0), tr, np.zeros((2, 2)))
    with pytest.raises(ValueError, match="readout's width 2"):
        hindsight.hindsight_plan(SyntheticPredictor(scale=1.0), tr, np.zeros(3))


def test_a_mismatched_factual_action_is_rejected_by_the_predictor():
    predictor = real_predictor()  # fitted for actions of width 2
    tr = real_transition(np.ones(8), np.ones(3), np.full(8, 2.0))
    with pytest.raises(ValueError, match="actions of width 2"):
        hindsight.hindsight_plan(predictor, tr, np.ones(2))
