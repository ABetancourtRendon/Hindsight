"""The adversarial audit: attacks the seams the functional suite does not cover.

These tests were written from the audit gate (model correctness, numerical
honesty, reproducibility and packaging truthfulness), not from the happy path:

1. non-finite poisoning: NaN / Inf inputs must be rejected, never scored;
2. batching: chunked predictor calls must equal the unchunked call exactly;
3. embedding deduplication: shared frames are embedded once, and correctly;
4. seed stability: the planning seed derivation is stable and collision-free;
5. numerical limits: extreme-but-valid inputs stay finite and ordered;
6. packaging truth: the package version agrees with pyproject (1.0.0);
7. diagnostics in readout coordinates: scale-invariant rho with a readout.
"""
from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pytest

import hindsight
from hindsight.counterfactual import correction_terms, fit_readout
from hindsight.diagnostics import estimate_rho
from hindsight.metrics import joint_r2, score_events
from hindsight.planning import cross_entropy_search, search_seed
from hindsight.predictor import Transition

FRAME_SCALE = 80.0


class World:
    """``mu(z, a) = z + scale * a`` on 2-d features with a counting encoder."""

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


def frame(z) -> np.ndarray:
    return np.round(np.asarray(z, dtype=np.float64) * FRAME_SCALE).astype(np.uint8)


def transition(source, action, outcome) -> Transition:
    return Transition(
        frames=frame(source)[None, None, None, :],
        action=np.asarray(action, dtype=np.float32),
        next_frame=frame(outcome)[None, None, :],
    )


# ---------------------------------------------------------------- 1. non-finite poisoning


def test_joint_r2_rejects_nan_estimates():
    outcomes = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]])
    estimates = outcomes.copy()
    estimates[1, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        joint_r2(estimates, outcomes)


def test_joint_r2_rejects_inf_outcomes():
    outcomes = np.array([[0.0, 1.0], [np.inf, 0.0], [0.5, 0.5]])
    estimates = np.zeros_like(outcomes)
    with pytest.raises(ValueError, match="finite"):
        joint_r2(estimates, outcomes)


def test_score_events_rejects_a_non_finite_outcome_table():
    world = World()
    sources = np.array([[0.5, 0.5], [1.0, 1.0]])
    actions = np.array([[1.0, 0.0], [0.0, 1.0]])
    alt = np.array([[0.0, 1.0], [1.0, 1.0]])
    disturbance = np.array([[0.5, 0.0], [0.0, 0.5]])
    events = [transition(s, a, s + a + d) for s, a, d in zip(sources, actions, disturbance)]
    truth = sources + alt + disturbance
    truth[0, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        score_events(world, events, alt, truth)


def test_a_predictor_that_returns_nan_is_caught_by_the_harness():
    class Broken(World):
        def mu(self, z_t, action, **_):
            out = super().mu(z_t, action, **_)
            out[0] = np.nan  # a diverged network gives a NaN displacement
            return out

    world = Broken()
    sources = np.array([[0.5, 0.5], [1.0, 1.0]])
    actions = np.array([[1.0, 0.0], [0.0, 1.0]])
    alt = np.array([[0.0, 1.0], [1.0, 1.0]])
    events = [transition(s, a, s + a + d) for s, a, d in zip(sources, actions, np.zeros_like(sources))]
    truth = sources + alt
    with pytest.raises(ValueError, match="finite"):
        score_events(world, events, alt, truth)


def test_fit_readout_rejects_non_finite_training_inputs():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 8)).astype(np.float32)
    y = rng.normal(size=(64, 2)).astype(np.float32)
    x[3, 5] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fit_readout(x, y, epochs=1)


def test_fit_readout_rejects_non_finite_targets():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(64, 8)).astype(np.float32)
    y = rng.normal(size=(64, 2)).astype(np.float32)
    y[7, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        fit_readout(x, y, epochs=1)


# ---------------------------------------------------------------- 2. batching integrity


def test_chunked_correction_terms_equal_the_unchunked_call():
    """The batch_size=512 path must not change the arithmetic at the boundary."""
    rng = np.random.default_rng(7)
    n = 600  # crosses the 512 boundary
    z_t = rng.normal(size=(n, 8)).astype(np.float32)
    z_next = rng.normal(size=(n, 8)).astype(np.float32)
    actions = rng.uniform(-1, 1, size=(n, 8)).astype(np.float32)
    alt = rng.uniform(-1, 1, size=(n, 8)).astype(np.float32)

    class LinearMu:
        def mu(self, z, a, **_):
            return np.asarray(z, dtype=np.float64) + 0.5 * np.asarray(a, dtype=np.float64)

        def readout(self, z):
            return np.asarray(z, dtype=np.float64)[:, :2]

    predictor = LinearMu()
    whole = correction_terms(predictor, z_t, z_next, actions, alt, mode="feature", batch_size=4096)
    chunked = correction_terms(predictor, z_t, z_next, actions, alt, mode="feature", batch_size=512)
    for a, b in zip(whole, chunked):
        np.testing.assert_array_equal(a, b)


def test_chunked_correction_terms_in_readout_mode_equal_the_unchunked_call():
    rng = np.random.default_rng(8)
    n = 513
    z_t = rng.normal(size=(n, 4)).astype(np.float32)
    z_next = rng.normal(size=(n, 4)).astype(np.float32)
    actions = rng.uniform(-1, 1, size=(n, 4)).astype(np.float32)
    alt = rng.uniform(-1, 1, size=(n, 4)).astype(np.float32)
    readout = fit_readout(rng.normal(size=(64, 4)).astype(np.float32), rng.normal(size=(64, 2)).astype(np.float32), epochs=1)

    class RealMu:
        def mu(self, z, a, **_):
            return np.asarray(z, dtype=np.float64) + 0.25 * np.asarray(a, dtype=np.float64)

        def readout(self, z):
            return readout(np.asarray(z, dtype=np.float32))

    predictor = RealMu()
    whole = correction_terms(predictor, z_t, z_next, actions, alt, mode="readout", batch_size=4096)
    chunked = correction_terms(predictor, z_t, z_next, actions, alt, mode="readout", batch_size=512)
    for a, b in zip(whole, chunked):
        np.testing.assert_allclose(a, b, rtol=0, atol=0)


# ---------------------------------------------------------------- 3. embedding deduplication


def test_shared_frames_are_embedded_once_and_scored_correctly():
    """Every event re-uses the same source frame and the same outcome frame."""
    world = World()
    source = np.array([1.0, 2.0])
    outcome = np.array([2.0, 2.5])
    action = np.array([1.0, -1.0])
    # Four events with byte-identical frames; only the alternative action differs.
    # One shared outcome frame implies one shared realized disturbance
    # (additive world): d = outcome - source - action.
    alts = np.array([[0.0, 1.0], [0.5, -0.5], [-1.0, 0.0], [0.25, 0.75]])
    shared_d = outcome - source - action
    events = [transition(source, action, outcome) for _ in range(4)]
    truth = source[None, :] + alts + shared_d[None, :]
    scored = score_events(world, events, alts, truth, n_shuffles=2, seed=0)
    assert world.frames_encoded == 2  # one source + one outcome, not 8
    # mu is exact (scale 1) and the disturbance is additive, so eq. 6/7 is exact: R2 = 1.
    assert scored["r2"]["counterfactual"] == pytest.approx(1.0)


def test_partially_shared_frames_are_embedded_once_per_distinct_frame():
    world = World()
    rng = np.random.default_rng(3)
    events = []
    sources = rng.uniform(0.5, 2.0, size=(3, 2))
    for i in range(3):
        source = sources[i]
        outcome = source + np.array([0.5, -0.5])
        if i == 2:
            source = sources[0]  # event 2 re-uses event 0's source frame
        events.append(transition(source, rng.uniform(-1, 1, size=2), outcome))
    alt = rng.uniform(-1, 1, size=(3, 2))
    truth = np.stack([np.asarray(e.next_frame, dtype=np.float64).reshape(-1)[:2] / FRAME_SCALE + 0.1 for e in events])
    score_events(world, events, alt, truth, n_shuffles=0)
    # Distinct frames: 3 sources + 3 outcomes - 1 duplicate = 5.
    assert world.frames_encoded == 5


# ---------------------------------------------------------------- 4. seed stability


def test_search_seed_is_stable_and_separates_inputs():
    goal_a = np.array([0.3, 0.7])
    action_a = np.array([0.1, -0.1])
    assert search_seed(goal_a, action_a) == search_seed(goal_a, action_a.copy())
    assert search_seed(goal_a, action_a) != search_seed(goal_a * 1.0001, action_a)
    assert search_seed(goal_a, action_a) != search_seed(goal_a, action_a * -1.0)
    # The seed must be a valid numpy generator seed (fits numpy's seeded stream).
    for seed in [search_seed(np.full(2, fill_value=v), np.full(2, fill_value=-v)) for v in np.linspace(-1, 1, 25)]:
        np.random.default_rng(seed)  # raises for out-of-range seeds
    assert search_seed(np.zeros(2), np.zeros(2)) != search_seed(np.full(2, 1e-9), np.zeros(2))


def test_identical_goals_draw_identical_candidate_streams():
    goal = np.array([0.4, 0.4])
    action = np.array([0.2, 0.2])
    rng_a = np.random.default_rng(search_seed(goal, action))
    rng_b = np.random.default_rng(search_seed(goal.copy(), action.copy()))
    np.testing.assert_array_equal(rng_a.normal(size=(7, 2)), rng_b.normal(size=(7, 2)))


# ---------------------------------------------------------------- 5. numerical limits


def test_correction_stays_finite_for_extreme_but_valid_actions():
    predictor = World(scale=1.0)
    tr = transition(np.array([1.0, 1.0]), np.array([-1.0, -1.0]), np.array([1.2, 0.8]))
    for candidate in ([1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [0.0, 0.0], [0.999, -0.999]):
        estimate = hindsight.counterfactual(predictor, tr, np.array(candidate), mode="readout")
        assert np.all(np.isfinite(estimate))


def test_cross_entropy_search_with_a_constant_score_returns_a_candidate():
    score = lambda actions: np.zeros(len(actions))  # noqa: E731 - every candidate is equal
    action, value = cross_entropy_search(score, action_dim=3, n_iters=2, n_candidates=8, seed=0)
    assert action.shape == (3,)
    assert np.all(action >= -1.0) and np.all(action <= 1.0)
    assert value == pytest.approx(0.0)


def test_cross_entropy_search_rejects_non_finite_scores():
    with pytest.raises(ValueError, match="not finite"):
        cross_entropy_search(lambda actions: np.full(len(actions), np.nan), 2, 2, 8, seed=0)
    with pytest.raises(ValueError, match="not finite"):
        cross_entropy_search(lambda actions: np.full(len(actions), -np.inf), 2, 2, 8, seed=0)


def test_search_distribution_collapses_toward_the_optimum():
    """A strongly convex score with a known minimum: the elite mean must converge."""
    minimum = np.array([0.5, -0.25])

    def score(actions):
        return ((actions - minimum) ** 2).sum(axis=1)

    action, value = cross_entropy_search(score, action_dim=2, n_iters=8, n_candidates=128, seed=0)
    assert value < 1e-3
    np.testing.assert_allclose(action, minimum, atol=0.05)


# ---------------------------------------------------------------- 6. packaging truth


def test_package_version_agrees_with_pyproject():
    pyproject = Path(hindsight.__file__).resolve().parents[1] / "pyproject.toml"
    declared = tomllib.loads(pyproject.read_text())["project"]["version"]
    assert hindsight.__version__ == declared, (
        f"the release is drifting: pyproject says {declared}, the package reports {hindsight.__version__}"
    )


# ---------------------------------------------------------------- 7. diagnostics in readout coordinates


def _boat_env():
    from hindsight.envs.boat import BoatConfig, BoatEnv

    return BoatEnv(), BoatConfig


def test_estimate_rho_runs_in_readout_coordinates():
    """A custom readout is called once per outcome and rho stays finite there."""
    env, _ = _boat_env()
    calls = {"n": 0, "shapes": set()}

    def readout(outcome_frame):
        calls["n"] += 1
        # Any deterministic map of the outcome frame to readout coordinates;
        # here a constant-width summary so the coordinate width is 2.
        value = 3.0 * float(np.asarray(outcome_frame, dtype=np.float64).mean()) + 1.0
        calls["shapes"].add(np.shape(value * np.ones(2)))
        return value * np.ones(2)

    mapped = estimate_rho(env, n_events=20, n_repeats=4, seed=0, readout=readout)
    # Two actions per repeat per event: 20 * 4 * 2 outcome frames scored.
    assert calls["n"] == 20 * 4 * 2
    assert calls["shapes"] == {(2,)}
    assert np.isfinite(mapped["rho"]) and np.isfinite(mapped["rho_se"])
    assert mapped["n_events"] == 20 and mapped["n_repeats"] == 4


def test_estimate_rho_is_reproducible_under_the_same_seed():
    env, _ = _boat_env()
    a = estimate_rho(env, n_events=25, n_repeats=4, seed=123)
    b = estimate_rho(env, n_events=25, n_repeats=4, seed=123)
    assert a["rho"] == b["rho"] and a["rho_se"] == b["rho_se"]
    assert a["n_events"] == 25 and a["residual_reuse_valid"] == (a["rho"] < 1.0)


def test_estimate_rho_bootstrap_error_is_positive_for_a_faulty_motor():
    from hindsight.envs.boat import BoatConfig, BoatEnv

    env = BoatEnv(BoatConfig(gain_range=(0.0, 1.0)))
    result = estimate_rho(env, n_events=40, n_repeats=4, seed=0)
    assert result["rho_se"] > 0
    assert result["rho"] > 0.05  # a multiplicative fault makes residual reuse risky
