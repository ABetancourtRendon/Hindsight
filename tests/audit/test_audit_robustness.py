"""Attack the seams: environment invariants, search degeneracies, artifact roundtrips.

Every property here is one a customer could break by accident — extreme actions,
degenerate searches, a checkpoint saved and reloaded, a schedule pushed to its ends.
"""
from __future__ import annotations

import numpy as np
import pytest

from hindsight.counterfactual import Readout, fit_readout
from hindsight.planning import cross_entropy_search, search_seed
from hindsight.predictor import PredictorConfig, RunSettings, learning_rate, train_predictor

from fixture_boat import BoatHarness

harness = BoatHarness()


# ---------------------------------------------------------------- boat env under abuse


def test_env_survives_extreme_and_degenerate_actions():
    for action in ([1e9, -1e9], [0.0, 0.0]):
        outcome, frame, info = harness.step_once(np.array(action, dtype=np.float64))
        state = np.asarray(info["state"], dtype=np.float64)
        assert np.all(np.isfinite(state)), "clipped extreme commands must stay finite"
        assert np.all((state >= 0.0) & (state <= 1.0)), "the boat must stay in the arena"


def test_env_rejects_non_finite_commands_instead_of_poisoning_the_state():
    """A NaN command must be rejected loudly, never laundered into a NaN position."""
    with pytest.raises(ValueError, match="finite"):
        harness.step_once(np.array([np.nan, 0.0]))
    with pytest.raises(ValueError, match="finite"):
        harness.step_once(np.array([np.inf, 0.0]))


def test_disturbance_is_always_in_declared_bounds():
    currents, gains = harness.disturbance_bounds(n=300)
    assert np.all(np.abs(currents) <= 0.15 + 1e-12)
    assert np.all((gains >= 1.0) & (gains <= 1.0))


def test_env_rejects_a_config_that_can_leave_the_square():
    with pytest.raises(ValueError):
        harness.invalid_config_env()


def test_snapshot_restore_roundtrip_replays_exactly():
    first, replay = harness.snapshot_replay()
    np.testing.assert_array_equal(first, replay)


# ---------------------------------------------------------------- cross-entropy search


def test_search_rejects_degenerate_arguments():
    quadratic = lambda a: (a ** 2).sum(axis=1)  # noqa: E731
    with pytest.raises(ValueError):
        cross_entropy_search(quadratic, action_dim=0)
    with pytest.raises(ValueError):
        cross_entropy_search(quadratic, action_dim=2, n_iters=0)
    with pytest.raises(ValueError):
        cross_entropy_search(quadratic, action_dim=2, n_candidates=1)


def test_search_rejects_non_finite_scores():
    with pytest.raises(ValueError, match="finite"):
        cross_entropy_search(lambda a: np.full(len(a), np.nan), action_dim=2, n_iters=1, n_candidates=4)


def test_search_is_seed_deterministic():
    quadratic = lambda a: (a ** 2).sum(axis=1)  # noqa: E731
    action_a, score_a = cross_entropy_search(quadratic, 2, n_iters=3, n_candidates=32, seed=7)
    action_b, score_b = cross_entropy_search(quadratic, 2, n_iters=3, n_candidates=32, seed=7)
    np.testing.assert_array_equal(action_a, action_b)
    assert score_a == score_b


def test_search_refines_across_iterations():
    """A unimodal bowl must be solved better than one random draw can explain."""
    def quadratic(actions):
        actions = np.atleast_2d(np.asarray(actions, dtype=np.float64))
        return ((actions - np.array([0.6, -0.4])) ** 2).sum(axis=1)

    rng = np.random.default_rng(0)
    random_draws = [float(quadratic(rng.uniform(-1, 1, size=2))) for _ in range(2000)]
    action, score = cross_entropy_search(quadratic, 2, n_iters=4, n_candidates=64, seed=0)
    assert score <= np.quantile(random_draws, 0.01) + 1e-6
    assert np.all(np.abs(action) <= 1.0)


def test_search_seed_is_a_pure_function_of_its_inputs():
    goal = np.array([0.5, 0.5])
    action = np.array([0.2, -0.2], dtype=np.float32)
    assert search_seed(goal, action) == search_seed(goal.copy(), action.copy())
    assert search_seed(goal, action) != search_seed(goal + 0.01, action)
    assert 0 <= search_seed(goal, action) < 2 ** 64


# ---------------------------------------------------------------- learning-rate schedule


def test_learning_rate_warms_up_linearly_then_decays():
    config = PredictorConfig(peak_lr=3e-4, warmup_frac=0.1, final_lr_frac=0.01)
    horizon = 1000
    warmup_steps = int(config.warmup_frac * horizon)
    first = learning_rate(0, config, horizon)
    at_peak = learning_rate(warmup_steps, config, horizon)
    assert first == pytest.approx(config.peak_lr / warmup_steps)
    assert at_peak == pytest.approx(config.peak_lr, rel=1e-3)
    tail = [learning_rate(step, config, horizon) for step in range(warmup_steps, horizon, 25)]
    assert all(b <= a + 1e-12 for a, b in zip(tail, tail[1:])), "cosine decay must not rise after warmup"
    assert learning_rate(horizon, config, horizon) <= config.peak_lr * config.final_lr_frac * 1.01


# ---------------------------------------------------------------- training guardrails


def test_training_rejects_nan_embeddings_instead_of_silently_training():
    """NaN features must abort the run, never deliver a predictor trained on NaN."""
    rng = np.random.default_rng(0)
    z = rng.normal(size=(40, 4)).astype(np.float32)
    z_next = z + rng.normal(size=(40, 4)).astype(np.float32)
    actions = rng.uniform(-1, 1, size=(40, 2)).astype(np.float32)
    train = np.ones(40, dtype=bool)
    holdout = np.zeros(40, dtype=bool)
    holdout[:8] = True
    z_bad = z.copy()
    z_bad[0, 0] = np.nan
    with pytest.raises(Exception) as error:
        train_predictor(
            z_bad, z_next, actions, train, holdout,
            PredictorConfig(width=16, n_blocks=1, n_heads=2, batch_size=8),
            run=RunSettings(max_steps=10, eval_every=5, patience_evals=3, checkpoint_root=None),
        )
    assert "finite" in str(error.value) or "NaN" in str(error.value)


def test_training_rejects_an_empty_holdout():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(40, 4)).astype(np.float32)
    actions = rng.uniform(-1, 1, size=(40, 2)).astype(np.float32)
    with pytest.raises(ValueError):
        train_predictor(
            z, z, actions, np.ones(40, dtype=bool), np.zeros(40, dtype=bool),
            PredictorConfig(width=16, n_blocks=1, n_heads=2, batch_size=8),
            run=RunSettings(max_steps=2, eval_every=1, checkpoint_root=None),
        )


# ---------------------------------------------------------------- readout artifacts


def test_readout_state_roundtrip_reproduces_outputs_bitwise():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(256, 8)).astype(np.float32)
    y = np.tanh(x[:, :2]).astype(np.float32) * 3.0 + 1.0
    readout = fit_readout(x, y, seed=0, epochs=5)
    restored = Readout(readout.to_state())
    probe = rng.normal(size=(32, 8)).astype(np.float32)
    np.testing.assert_array_equal(readout(probe), restored(probe))


def test_readout_single_row_equals_batch_row():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(128, 6)).astype(np.float32)
    y = x[:, :3].astype(np.float32)
    readout = fit_readout(x, y, seed=0, epochs=3)
    probe = rng.normal(size=(16, 6)).astype(np.float32)
    batched = readout(probe)
    for row in range(4):
        np.testing.assert_allclose(readout(probe[row]), batched[row], rtol=0, atol=1e-6)


def test_readout_rejects_wrong_width_and_non_2d():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(64, 4)).astype(np.float32)
    y = x[:, :2].astype(np.float32)
    readout = fit_readout(x, y, seed=0, epochs=2)
    with pytest.raises(ValueError):
        readout(rng.normal(size=(8, 5)).astype(np.float32))
    with pytest.raises(ValueError):
        readout(rng.normal(size=(2, 2, 4)).astype(np.float32))


def test_readout_propagates_non_finite_inputs_as_an_error():
    """A NaN embedding must not become a NaN state estimate in a shipped report."""
    rng = np.random.default_rng(4)
    x = rng.normal(size=(64, 4)).astype(np.float32)
    y = x[:, :2].astype(np.float32)
    readout = fit_readout(x, y, seed=0, epochs=2)
    bad = rng.normal(size=(4, 4)).astype(np.float32)
    bad[1, 2] = np.nan
    with pytest.raises(ValueError, match="finite"):
        readout(bad)
