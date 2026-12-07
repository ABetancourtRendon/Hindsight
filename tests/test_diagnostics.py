"""The interaction ratio rho, measured against values known in closed form."""
from __future__ import annotations

import numpy as np
import pytest

from hindsight.diagnostics import estimate_rho
from hindsight.envs.boat import BoatConfig, BoatEnv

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
