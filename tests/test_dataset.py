"""Factual dataset collection and storage."""
from __future__ import annotations

import numpy as np

from hindsight.dataset import ARRAY_FIELDS, collect, load, save
from hindsight.envs.boat import BoatEnv


def test_collection_records_the_taken_action_and_its_outcome():
    data = collect(BoatEnv(), n_episodes=25, seed=0)
    assert len(data) == 25 and data.meta["n_transitions"] == 25
    assert data.frames.shape == (25, 224, 224, 3) and data.frames.dtype == np.uint8
    assert data.next_frames.shape == data.frames.shape
    assert data.actions.shape == (25, 2) and data.states.shape == (25, 2)
    assert data.next_states.shape == (25, 2) and data.disturbances.shape == (25, 3)
    assert ((data.actions >= -1.0) & (data.actions <= 1.0)).all()
    np.testing.assert_allclose(
        data.next_states,
        data.states + 0.15 * data.actions + data.disturbances[:, :2],
        atol=1e-12,
    )
    assert data.meta["env"] == "BoatEnv" and data.meta["seed"] == 0


def test_collection_is_reproducible():
    first = collect(BoatEnv(), n_episodes=5, seed=7)
    second = collect(BoatEnv(), n_episodes=5, seed=7)
    for name in ARRAY_FIELDS:
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
    other_seed = collect(BoatEnv(), n_episodes=5, seed=8)
    assert not np.array_equal(first.actions, other_seed.actions)


def test_every_transition_of_a_multi_step_episode_is_kept():
    data = collect(BoatEnv(max_steps=3), n_episodes=4, seed=0)
    assert len(data) == 12 and data.meta["n_episodes"] == 4
    # Within an episode, the outcome of one step is the source of the next.
    np.testing.assert_array_equal(data.next_frames[0], data.frames[1])
    np.testing.assert_array_equal(data.next_frames[1], data.frames[2])
    assert not np.array_equal(data.next_frames[2], data.frames[3])


def test_save_and_load_round_trip(tmp_path):
    data = collect(BoatEnv(), n_episodes=3, seed=0)
    save(data, tmp_path / "set")
    reloaded = load(tmp_path / "set")
    assert reloaded.meta == data.meta
    for name in ARRAY_FIELDS:
        np.testing.assert_array_equal(np.asarray(getattr(reloaded, name)), getattr(data, name))
