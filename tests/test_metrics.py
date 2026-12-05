"""The counterfactual R2 harness against hand-computed values.

The world behind the numbers: an embedding is a 2-d vector, the outcome of a
step is ``z_t + a + d`` (``d`` the realized disturbance), the world model is
``mu(z, a) = z + scale * a`` and the readout is a function. The literals were
derived by hand from the definitions and re-computed with exact fractions.
"""
from __future__ import annotations

import numpy as np
import pytest

from hindsight.metrics import _re_pairings, counterfactual_r2, joint_r2, score_events
from hindsight.predictor import Transition

FRAME_SCALE = 80.0  # a frame holds an embedding as uint8: pixel value = 80 * coordinate

# Three events. OUTCOME_EMBEDDING is z_{t+1}; TRUTH is the outcome of ALT_ACTION
# under the same DISTURBANCE, z_t + a' + d.
SOURCE = np.array([[0.5, 0.5], [1.0, 1.0], [2.0, 0.5]])
ACTION = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
ALT_ACTION = np.array([[0.0, 1.0], [1.0, 1.0], [0.5, 0.5]])
DISTURBANCE = np.array([[0.5, 0.0], [0.0, 0.5], [0.5, 0.5]])
OUTCOME_EMBEDDING = SOURCE + ACTION + DISTURBANCE
TRUTH = SOURCE + ALT_ACTION + DISTURBANCE
TOTAL_SUM_OF_SQUARES = 8 / 3  # of TRUTH, over the three events and both coordinates
ORACLE = SOURCE + ALT_ACTION  # the simulator with the disturbance replaced by its mean, zero

RESULT_KEYS = {"counterfactual", "no_outcome_predictor", "factual_copying", "shuffled_outcomes", "relative_risk", "n_events"}


class World:
    """``mu(z, a) = z + scale * a`` on 2-d features; ``encode`` reads an embedding back from a frame."""

    def __init__(self, scale: float = 1.0, readout=None):
        self.scale = scale
        self.readout_fn = readout or (lambda z: z)
        self.frames_encoded = 0

    def encode(self, frames, batch_size: int = 16):
        frames = np.asarray(frames)
        self.frames_encoded += len(frames)
        return frames.reshape(len(frames), -1)[:, :2].astype(np.float64) / FRAME_SCALE

    def mu(self, z_t, action, **_):
        return np.asarray(z_t, dtype=np.float64) + self.scale * np.asarray(action, dtype=np.float64)

    def readout(self, z):
        return self.readout_fn(np.asarray(z, dtype=np.float64))


def frame(z: np.ndarray) -> np.ndarray:
    return np.round(np.asarray(z, dtype=np.float64) * FRAME_SCALE).astype(np.uint8)


def transitions(labels=None) -> list[Transition]:
    """The three events; ``labels`` (if given) is used as every state label."""
    return [
        Transition(
            frames=frame(source)[None, None, None, :], action=action, next_frame=frame(outcome)[None, None, :],
            state=labels, next_state=labels,
        )
        for source, action, outcome in zip(SOURCE, ACTION, OUTCOME_EMBEDDING)
    ]


TRANSITIONS = transitions()


def test_exact_world_model_scores_the_hand_computed_values():
    result = counterfactual_r2(World(), TRANSITIONS, ALT_ACTION, TRUTH, oracle=ORACLE)
    assert set(result) == RESULT_KEYS
    assert result["n_events"] == 3
    assert result["counterfactual"] == pytest.approx(1.0)  # no squared error
    assert result["no_outcome_predictor"] == pytest.approx(5 / 8)  # squared error 1
    assert result["factual_copying"] == pytest.approx(-29 / 16)  # squared error 15/2
    assert result["shuffled_outcomes"] == pytest.approx(-7 / 2)  # both re-pairings: squared error 12
    assert result["relative_risk"] == pytest.approx(0.0)  # no squared error against the oracle's 1


def test_default_mode_is_readout_and_feature_mode_agrees_for_a_linear_readout():
    given = counterfactual_r2(World(), TRANSITIONS, ALT_ACTION, TRUTH)
    feature = counterfactual_r2(World(), TRANSITIONS, ALT_ACTION, TRUTH, mode="feature")
    np.testing.assert_array_equal(given["n_events"], feature["n_events"])
    for key in RESULT_KEYS - {"n_events", "relative_risk"}:
        assert feature[key] == pytest.approx(given[key])


def test_a_halved_action_effect_is_scored_against_the_hand_computed_values():
    result = counterfactual_r2(World(scale=0.5), TRANSITIONS, ALT_ACTION, TRUTH, oracle=ORACLE)
    assert result["counterfactual"] == pytest.approx(19 / 64)  # squared error 15/8
    assert result["no_outcome_predictor"] == pytest.approx(-5 / 64)  # squared error 23/8
    assert result["factual_copying"] == pytest.approx(-29 / 16)  # squared error 15/2
    assert result["relative_risk"] == pytest.approx(15 / 8)  # 15/8 against the oracle's 1


def test_the_two_modes_differ_once_the_readout_is_not_linear():
    squared = lambda z: z**2  # noqa: E731
    readout = counterfactual_r2(World(readout=squared), TRANSITIONS, ALT_ACTION, TRUTH, mode="readout")
    feature = counterfactual_r2(World(readout=squared), TRANSITIONS, ALT_ACTION, TRUTH, mode="feature")
    assert readout["counterfactual"] == pytest.approx(-1813 / 128)  # eq. 7: squared error 647/16
    assert feature["counterfactual"] == pytest.approx(-2521 / 128)  # eq. 6 through pi: squared error 883/16
    # The baselines read the same embeddings out in both modes.
    assert readout["no_outcome_predictor"] == feature["no_outcome_predictor"] == pytest.approx(-745 / 128)
    assert readout["factual_copying"] == feature["factual_copying"] == pytest.approx(-1237 / 128)


def test_shuffled_outcomes_follow_the_documented_pairing_procedure():
    """``default_rng(seed)`` draws, permutations with a fixed point drawn again, errors pooled."""
    world = World(scale=0.5)  # here the two re-pairings of three events do not score alike
    for seed in (0, 1, 2):
        result = counterfactual_r2(world, TRANSITIONS, ALT_ACTION, TRUTH, n_shuffles=5, seed=seed)
        rng = np.random.default_rng(seed)
        pairings = []
        while len(pairings) < 5:
            permutation = rng.permutation(3)
            if np.all(permutation != np.arange(3)):
                pairings.append(permutation)
        pooled = 0.0
        for pairing in pairings:
            for event, donor in enumerate(pairing):
                # The estimate of ``event`` with the outcome frame of ``donor``: z_donor + (z_t + a'/2) - (z_t + a/2).
                estimate = OUTCOME_EMBEDDING[donor] + 0.5 * (ALT_ACTION[event] - ACTION[event])
                pooled += ((estimate - TRUTH[event]) ** 2).sum()
        assert result["shuffled_outcomes"] == pytest.approx(1 - pooled / 5 / TOTAL_SUM_OF_SQUARES)


def test_every_re_pairing_of_three_events_is_one_of_the_two_hand_computed_ones():
    scored = score_events(World(scale=0.5), TRANSITIONS, ALT_ACTION, TRUTH, n_shuffles=7, seed=0)
    assert len(scored["shuffled_r2"]) == 7
    # The cycles (1 2 0) and (2 0 1) have squared errors 71/8 and 79/8.
    hand_computed = [-149 / 64, -173 / 64]
    assert {round(min(scored["shuffled_r2"]), 9), round(max(scored["shuffled_r2"]), 9)} == {round(v, 9) for v in hand_computed}
    assert all(any(value == pytest.approx(expected) for expected in hand_computed) for value in scored["shuffled_r2"])
    assert scored["shuffled_outcomes"] == pytest.approx(np.mean(scored["shuffled_r2"]))


def test_score_events_exposes_the_estimates_and_the_oracle_error():
    scored = score_events(World(), TRANSITIONS, ALT_ACTION, TRUTH, oracle=ORACLE, n_shuffles=0)
    np.testing.assert_allclose(scored["estimates"]["counterfactual"], TRUTH)
    np.testing.assert_allclose(scored["estimates"]["no_outcome_predictor"], ORACLE)
    np.testing.assert_allclose(scored["estimates"]["factual_copying"], OUTCOME_EMBEDDING)
    np.testing.assert_allclose(scored["contrast"], ALT_ACTION - ACTION)  # mu(z, a') - mu(z, a) for an exact model
    assert scored["oracle_squared_error"] == pytest.approx(1.0)
    assert scored["relative_risk"] == pytest.approx(0.0)
    assert scored["total_sum_of_squares"] == pytest.approx(TOTAL_SUM_OF_SQUARES)
    assert scored["n_events"] == 3
    assert scored["shuffled_r2"] is None and scored["shuffled_outcomes"] is None  # n_shuffles=0


def test_relative_risk_is_undefined_without_the_oracle():
    assert counterfactual_r2(World(), TRANSITIONS, ALT_ACTION, TRUTH)["relative_risk"] is None
    scored = score_events(World(), TRANSITIONS, ALT_ACTION, TRUTH)
    assert scored["relative_risk"] is None and scored["oracle_squared_error"] is None
    assert scored["shuffled_outcomes"] == pytest.approx(-7 / 2)  # the default is 20 re-pairings, seed 0


def test_each_distinct_frame_is_embedded_once():
    world = World()
    counterfactual_r2(world, TRANSITIONS, ALT_ACTION, TRUTH)
    assert world.frames_encoded == 5  # six frames, one picture twice
    assert frame(SOURCE[2]).tobytes() == frame(OUTCOME_EMBEDDING[0]).tobytes()  # the shared picture


def test_joint_r2_is_pooled_over_events_and_coordinates():
    estimates = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    outcomes = np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0]])
    assert joint_r2(estimates, outcomes) == pytest.approx(11 / 14)  # squared error 2 against 28/3
    assert joint_r2(outcomes, outcomes) == 1.0
    assert joint_r2(estimates + 5.0, outcomes + 5.0) == pytest.approx(11 / 14)  # a common offset on both changes nothing


def test_joint_r2_rejects_undefined_inputs():
    with pytest.raises(ValueError, match="no variance"):
        joint_r2(np.zeros((3, 2)), np.zeros((3, 2)))
    with pytest.raises(ValueError, match="same shape"):
        joint_r2(np.zeros((3, 2)), np.zeros((3, 1)))


def test_re_pairings_are_fixed_point_free_permutations_that_depend_on_the_seed():
    pairings = _re_pairings(600, 20, 0)
    assert pairings.shape == (20, 600) and pairings.dtype == np.int64
    assert not np.any(pairings == np.arange(600))  # no event keeps its own outcome
    np.testing.assert_array_equal(np.sort(pairings, axis=1), np.broadcast_to(np.arange(600), (20, 600)))
    np.testing.assert_array_equal(pairings, _re_pairings(600, 20, 0))  # the same seed, the same pairings
    assert not np.array_equal(pairings, _re_pairings(600, 20, 1))
    with pytest.raises(ValueError, match="at least two events"):
        _re_pairings(1, 20, 0)


@pytest.mark.parametrize(
    "alt_actions, outcomes",
    [
        (ALT_ACTION[:2], TRUTH),  # one action per event
        (ALT_ACTION, TRUTH[:, :1]),  # outcome width
        (ALT_ACTION.ravel(), TRUTH),  # not two-dimensional
        (np.zeros((0, 2)), np.zeros((0, 2))),  # no events
    ],
)
def test_mismatched_event_arrays_are_rejected(alt_actions, outcomes):
    with pytest.raises(ValueError):
        counterfactual_r2(World(), TRANSITIONS, alt_actions, outcomes)


def test_a_wrongly_shaped_oracle_is_rejected():
    with pytest.raises(ValueError, match="oracle must have shape"):
        counterfactual_r2(World(), TRANSITIONS, ALT_ACTION, TRUTH, oracle=ORACLE[:, :1])


def test_state_labels_are_never_read():
    class Label:
        def __array__(self, *args, **kwargs):
            raise AssertionError("a state label was read")

    for mode in ("readout", "feature"):
        result = counterfactual_r2(World(), transitions(Label()), ALT_ACTION, TRUTH, mode=mode)
        assert result["counterfactual"] == pytest.approx(1.0)
