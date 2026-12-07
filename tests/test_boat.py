"""The boat environment: dynamics, paired rollouts and rendering."""
from __future__ import annotations

import numpy as np
import pytest

from hindsight.envs import CounterfactualEnv
from hindsight.envs.boat import BOAT_FILL, BOAT_RADIUS, BUOYS, DOCK, BoatConfig, BoatEnv


def boat_pixels(frame: np.ndarray) -> np.ndarray:
    """Mask of the boat's orange fill; the dark outline and the water are excluded."""
    return (
        (frame[..., 0] > 200)
        & (frame[..., 1] > BOAT_FILL[1] - 30)
        & (frame[..., 1] < BOAT_FILL[1] + 30)
        & (frame[..., 2] < BOAT_FILL[2] + 40)
    )


def test_spaces_and_labels():
    env = BoatEnv()
    frame, info = env.reset(seed=0)
    assert env.observation_space.contains(frame)
    assert frame.shape == (224, 224, 3) and frame.dtype == np.uint8
    assert env.action_space.shape == (2,)
    assert isinstance(env, CounterfactualEnv)
    assert info["state"].shape == (2,) and info["disturbance"].shape == (3,)


def test_outcome_is_source_plus_command_plus_current():
    env = BoatEnv()
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(50):
        _, info = env.reset()
        action = rng.uniform(-1.0, 1.0, size=2)
        _, _, _, _, next_info = env.step(action)
        expected = info["state"] + env.cfg.command_speed * action + info["disturbance"][:2]
        np.testing.assert_allclose(next_info["state"], expected, atol=1e-12)


def test_actions_outside_the_space_are_clipped():
    env = BoatEnv()
    env.reset(seed=0)
    env.reset()
    snapshot = env.snapshot()
    far = env.step(np.array([5.0, -5.0]))[4]["state"]
    env.restore(snapshot)
    edge = env.step(np.array([1.0, -1.0]))[4]["state"]
    np.testing.assert_array_equal(far, edge)


def test_restore_replays_position_disturbance_and_frame():
    env = BoatEnv()
    env.reset(seed=3)
    source, _ = env.reset()
    snapshot = env.snapshot()
    outcome_frame, _, _, _, outcome_info = env.step(np.array([0.5, -0.5]))
    env.step(np.array([-1.0, 1.0]))  # move on, so the env is no longer in the snapshot state
    env.restore(snapshot)
    np.testing.assert_array_equal(env._render(), source)
    replay_frame, _, _, _, replay_info = env.step(np.array([0.5, -0.5]))
    np.testing.assert_array_equal(replay_frame, outcome_frame)
    np.testing.assert_array_equal(replay_info["state"], outcome_info["state"])
    np.testing.assert_array_equal(replay_info["disturbance"], outcome_info["disturbance"])


def test_same_seed_gives_the_same_episode():
    def episode():
        env = BoatEnv()
        frame, info = env.reset(seed=11)
        env.action_space.seed(11)
        next_frame, _, _, _, next_info = env.step(env.action_space.sample())
        return frame, info["state"], info["disturbance"], next_info["state"]

    for first, second in zip(episode(), episode()):
        np.testing.assert_array_equal(first, second)


def test_forced_state_redraws_the_disturbance():
    env = BoatEnv()
    env.reset(seed=0)
    _, info = env.reset()
    state = info["state"]
    currents = set()
    for _ in range(20):
        _, forced = env.reset(options={"state": state})
        np.testing.assert_array_equal(forced["state"], state)
        currents.add(tuple(forced["disturbance"][:2]))
    assert len(currents) == 20


def test_boat_stays_inside_the_unit_square():
    env = BoatEnv()
    env.reset(seed=0)
    env.action_space.seed(0)
    for _ in range(200):
        _, info = env.reset()
        _, _, _, _, next_info = env.step(env.action_space.sample())
        for state in (info["state"], next_info["state"]):
            assert (state >= 0.0).all() and (state <= 1.0).all()


def test_invalid_config_is_rejected():
    with pytest.raises(ValueError):
        BoatEnv(BoatConfig(command_speed=0.5))


def test_frame_shows_the_boat_at_the_state():
    env = BoatEnv()
    env.reset(seed=0)
    size = env.cfg.frame_size
    minimum_pixels = np.pi * (0.6 * BOAT_RADIUS * size) ** 2
    for _ in range(10):
        frame, info = env.reset()
        rows, cols = np.nonzero(boat_pixels(frame))
        # Pixel (i, j) has its centre at (j + 0.5, i + 0.5) and rows grow downwards.
        x, y = info["state"]
        np.testing.assert_allclose([cols.mean() + 0.5, size - (rows.mean() + 0.5)], [x * size, y * size], atol=0.75)
        assert len(cols) > minimum_pixels


def test_scene_holds_the_landmarks_and_the_depth_shading():
    env = BoatEnv()
    scene = np.asarray(env._scene)
    size = scene.shape[0]
    for colour, (x, y) in BUOYS.items():
        np.testing.assert_array_equal(scene[round((1.0 - y) * size), round(x * size)], colour)
    np.testing.assert_array_equal(scene[round(0.5 * size), round(0.025 * size)], DOCK)
    np.testing.assert_allclose(scene[0, 0], [14, 130, 150], atol=1)
    np.testing.assert_allclose(scene[size - 1, size - 1], [58, 70, 120], atol=1)


def test_frames_change_with_position():
    env = BoatEnv()
    low = env.reset(options={"state": (0.3, 0.3)})[0]
    high = env.reset(options={"state": (0.6, 0.6)})[0]
    assert np.abs(low.astype(int) - high.astype(int)).max() > 100
