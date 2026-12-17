"""The interaction ratio rho, measured against values known in closed form."""
from __future__ import annotations

import numpy as np
import pytest

from hindsight import metrics as metrics_module
from hindsight.diagnostics import estimate_rho, shuffle_test
from hindsight.envs.boat import BoatConfig, BoatEnv
from test_counterfactual import SyntheticPredictor, transition

FAULT = (0.0, 1.0)  # motor gain drawn uniformly in [0, 1]


def test_rho_is_zero_when_action_and_disturbance_simply_add():
    report = estimate_rho(BoatEnv(), n_events=60, n_repeats=4)
    assert report["rho"] < 1e-20
    assert report["residual_reuse_valid"]
    # Var(current) = (2 * 0.15)^2 / 12 per coordinate, summed over two coordinates.
    assert report["denominator"] == pytest.approx(0.015, rel=0.25)
    numerator, denominator = report["per_coordinate"]
    assert numerator.sum() / denominator.sum() == pytest.approx(report["rho"])


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        pytest.param(BoatConfig(gain_range=FAULT), 0.153846, id="fault-with-default-current"),
        pytest.param(BoatConfig(current_speed=0.03, gain_range=FAULT), 1.351351, id="fault-with-weak-current"),
        pytest.param(BoatConfig(current_speed=0.0, gain_range=FAULT), 2.0, id="fault-is-the-only-disturbance"),
    ],
)
def test_rho_matches_the_analytic_value_for_a_motor_fault(config, expected):
    report = estimate_rho(BoatEnv(config), n_events=120, n_repeats=6)
    assert abs(report["rho"] - expected) < 4 * report["rho_se"]
    assert report["residual_reuse_valid"] == (expected < 1.0)


def test_rho_does_not_depend_on_the_scale_of_the_coordinates():
    env = BoatEnv(BoatConfig(current_speed=0.03, gain_range=FAULT))
    plain = estimate_rho(env, n_events=40, n_repeats=4)
    scaled = estimate_rho(env, n_events=40, n_repeats=4, readout=lambda frame: 10.0 * env._info()["state"])
    assert scaled["rho"] == pytest.approx(plain["rho"], rel=1e-9)
    assert scaled["denominator"] == pytest.approx(100 * plain["denominator"], rel=1e-9)


def test_at_least_two_disturbance_draws_are_required():
    with pytest.raises(ValueError):
        estimate_rho(BoatEnv(), n_events=2, n_repeats=1)


def exact_world_events(n_events: int = 40, seed: int = 0):
    """Events of an exact world, ``z_next = z_t + a + d``: the correction recovers every outcome."""
    rng = np.random.default_rng(seed)
    sources = rng.uniform(1.0, 2.0, size=(n_events, 2))
    factual = rng.uniform(-0.5, 0.5, size=(n_events, 2))
    alt = rng.uniform(-0.5, 0.5, size=(n_events, 2))
    disturbances = rng.uniform(-0.3, 0.3, size=(n_events, 2))
    transitions = [transition(z, a, z + a + d) for z, a, d in zip(sources, factual, disturbances)]
    return transitions, alt, sources + alt + disturbances


def test_shuffle_test_is_a_wrapper_over_the_re_pairing_of_the_metrics(monkeypatch):
    transitions, alt, outcomes = exact_world_events()
    calls = []
    re_pairings = metrics_module._re_pairings

    def spy(n_events, n_shuffles, seed):
        calls.append((n_events, n_shuffles, seed))
        return re_pairings(n_events, n_shuffles, seed)

    monkeypatch.setattr(metrics_module, "_re_pairings", spy)
    report = shuffle_test(SyntheticPredictor(scale=1.0), transitions, alt, outcomes, n_shuffles=5, seed=3)
    assert calls == [(40, 5, 3)]  # the existing re-pairing logic, with the arguments passed on
    assert set(report) == {"r2_true", "r2_shuffled", "n_shuffles"} and report["n_shuffles"] == 5
    reference = metrics_module.counterfactual_r2(
        SyntheticPredictor(scale=1.0), transitions, alt, outcomes, n_shuffles=5, seed=3
    )
    assert report["r2_true"] == reference["counterfactual"]
    assert report["r2_shuffled"] == reference["shuffled_outcomes"]


def test_shuffle_test_keeps_the_true_pairing_and_collapses_under_a_shuffled_one():
    transitions, alt, outcomes = exact_world_events()
    report = shuffle_test(SyntheticPredictor(scale=1.0), transitions, alt, outcomes)
    assert report["r2_true"] > 0.99  # the exact world, up to the rounding of a frame
    assert report["r2_shuffled"] < 0.0  # another event's outcome is no use: worse than the mean
    assert report["n_shuffles"] == 20  # the default


def test_shuffle_test_skips_the_re_pairings_when_asked():
    transitions, alt, outcomes = exact_world_events()
    report = shuffle_test(SyntheticPredictor(scale=1.0), transitions, alt, outcomes, n_shuffles=0)
    assert report == {"r2_true": pytest.approx(1.0, abs=1e-3), "r2_shuffled": None, "n_shuffles": 0}
