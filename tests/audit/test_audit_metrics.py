"""Adversarial numerics for the scoring harness: what a buyer's auditor would try first.

These tests demand the contract an audit needs: bad inputs are rejected loudly,
never silently scored, and the reported numbers cannot be quietly corrupted.
"""
from __future__ import annotations

import numpy as np
import pytest

from hindsight.metrics import _re_pairings, joint_r2, score_events
from hindsight.predictor import Transition

A = np.array([1.0, -1.0])
A_PRIME = np.array([0.5, 0.5])

FRAME_SCALE = 80.0  # a frame holds an embedding as uint8: pixel value = 80 * coordinate


class SyntheticPredictor:
    """``mu(z, a) = z + scale * a`` on 2-d features; the readout is the identity."""

    def encode(self, frames, batch_size: int = 16):
        return np.asarray(frames, dtype=np.float64).reshape(len(frames), -1)[:, :2] / FRAME_SCALE

    def mu(self, z_t, action, **_):
        return np.asarray(z_t, dtype=np.float64) + self.scale * np.asarray(action, dtype=np.float64)

    def readout(self, z):
        return np.asarray(z, dtype=np.float64)

    def __init__(self, scale: float = 1.0):
        self.scale = scale


def transition(z_t, action, z_next):
    return Transition(
        frames=np.round(z_t * FRAME_SCALE).astype(np.uint8)[None, None, None, :],
        action=np.asarray(action, dtype=np.float32),
        next_frame=np.round(z_next * FRAME_SCALE).astype(np.uint8)[None, None, :],
    )


# ---------------------------------------------------------------- joint R2


def test_r2_perfect_is_one_and_constant_beats_nothing():
    outcomes = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 0.0]])
    assert joint_r2(outcomes, outcomes) == 1.0
    # predicting the coordinate-wise mean must give exactly 0
    mean = outcomes.mean(axis=0)
    assert joint_r2(np.tile(mean, (3, 1)), outcomes) == pytest.approx(0.0, abs=1e-12)


def test_r2_worse_than_the_mean_is_negative():
    outcomes = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 0.0]])
    terrible = np.full_like(outcomes, 100.0)
    assert joint_r2(terrible, outcomes) < 0.0


def test_r2_rejects_silent_nan_and_inf():
    """A NaN or Inf estimate must raise, not flow into a report as a number."""
    outcomes = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="finite"):
        joint_r2(np.array([[np.nan, 2.0], [3.0, 4.0]]), outcomes)
    with pytest.raises(ValueError, match="finite"):
        joint_r2(np.array([[np.inf, 2.0], [3.0, 4.0]]), outcomes)
    with pytest.raises(ValueError, match="finite"):
        joint_r2(outcomes, np.array([[np.nan, 2.0], [3.0, 4.0]]))


def test_r2_rejects_zero_variance_outcomes():
    with pytest.raises(ValueError):
        joint_r2(np.zeros((2, 2)), np.zeros((2, 2)))  # R2 is undefined without outcome variance


def test_r2_rejects_shape_mismatch_but_accepts_integer_truth():
    outcomes = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="same shape"):
        joint_r2(np.zeros((3, 2)), outcomes)
    assert joint_r2(outcomes, outcomes.astype(np.int64)) == 1.0


def test_r2_matches_a_hand_computed_value():
    outcomes = np.array([[0.0, 0.0], [2.0, 4.0]])
    estimates = np.array([[1.0, 0.0], [1.0, 4.0]])
    # coordinate-wise means are (1, 2): TSS = 1+1+4+4 = 10 ; SSE = 1+0+1+0 = 2 ; R2 = 1 - 2/10
    assert joint_r2(estimates, outcomes) == pytest.approx(0.8)


# ---------------------------------------------------------------- re-pairings


def test_repairings_are_true_derangements():
    pairings = _re_pairings(n_events=64, n_shuffles=50, seed=0)
    assert pairings.shape == (50, 64)
    identity = np.arange(64)
    for permutation in pairings:
        assert not np.any(permutation == identity), "an event kept its own outcome: the control leaks"


def test_repairings_are_seed_reproducible():
    a = _re_pairings(16, 10, seed=123)
    b = _re_pairings(16, 10, seed=123)
    c = _re_pairings(16, 10, seed=124)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert np.asarray(a).dtype == np.int64


def test_repairings_reject_a_single_event():
    with pytest.raises(ValueError):
        _re_pairings(1, 5, seed=0)


# ---------------------------------------------------------------- score_events guards


def test_score_events_rejects_non_finite_alt_actions():
    predictor = SyntheticPredictor(scale=0.5)
    transitions = [transition(np.array([1.0, 2.0]), A, np.array([1.5, 1.0]))]
    outcomes = np.array([[1.0, 1.0]])
    with pytest.raises(ValueError):
        score_events(predictor, transitions, np.array([[np.nan, 0.0]]), outcomes, n_shuffles=0)


def test_score_events_rejects_nan_outcomes():
    predictor = SyntheticPredictor(scale=0.5)
    transitions = [transition(np.array([1.0, 2.0]), A, np.array([1.5, 1.0]))]
    with pytest.raises(ValueError):
        score_events(predictor, transitions, np.asarray([A_PRIME]), np.array([[np.nan, 1.0]]), n_shuffles=0)


def test_score_events_reports_consistent_bookkeeping():
    predictor = SyntheticPredictor(scale=0.5)
    rng = np.random.default_rng(3)
    n = 24
    transitions, alt, truth = [], [], []
    factual = np.array([0.5, -0.5])  # keep every frame value non-negative for the uint8 ride
    for _ in range(n):
        z_t = rng.uniform(0.55, 0.9, size=2)
        z_next = z_t + 0.5 * factual + rng.normal(0, 0.01, size=2)
        transitions.append(transition(z_t, factual, z_next))
        alt.append(rng.uniform(-1, 1, size=2))
        truth.append(z_next + 0.5 * alt[-1] - 0.5 * factual)
    scored = score_events(predictor, transitions, np.asarray(alt), np.asarray(truth), n_shuffles=5, seed=0)
    assert scored["n_events"] == n
    # the world is linear-additive: the correction is exact up to uint8 quantization
    assert scored["r2"]["counterfactual"] > 0.99
    assert scored["squared_error"]["counterfactual"] <= scored["squared_error"]["no_outcome_predictor"]
    assert scored["squared_error"]["counterfactual"] <= scored["squared_error"]["factual_copying"]
    # a broken pairing must collapse clearly below the real answer: with a narrow
    # outcome distribution re-pairing is a weak control, so demand a decisive gap
    assert scored["shuffled_outcomes"] < scored["r2"]["counterfactual"] - 0.1
    assert scored["total_sum_of_squares"] > 0.0
