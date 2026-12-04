"""Factual episode collection and storage.

A dataset holds the factual transitions of complete episodes: a source frame,
the action that was actually taken, and the outcome frame, with the
simulator's state labels attached for fitting the readout. Datasets are
regenerated from a seed, never authored by hand.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .envs import CounterfactualEnv


@dataclass
class TransitionDataset:
    """Factual transitions of one environment, in collection order.

    Attributes:
        frames: ``(N, H, W, 3)`` uint8 source frames.
        actions: ``(N, A)`` actions that were taken.
        next_frames: ``(N, H, W, 3)`` uint8 outcome frames.
        states: ``(N, S)`` state labels at the source.
        next_states: ``(N, S)`` state labels at the outcome.
        disturbances: ``(N, D)`` realized disturbances; ground truth for
            evaluation only, never an input of a model. ``(N, 0)`` when the
            env does not report one.
        meta: how the dataset was collected.
    """

    frames: np.ndarray
    actions: np.ndarray
    next_frames: np.ndarray
    states: np.ndarray
    next_states: np.ndarray
    disturbances: np.ndarray
    meta: dict

    def __len__(self) -> int:
        return len(self.actions)


ARRAY_FIELDS = tuple(field.name for field in fields(TransitionDataset) if field.name != "meta")


def collect(env: "CounterfactualEnv", n_episodes: int, seed: int = 0) -> TransitionDataset:
    """Collect ``n_episodes`` factual episodes with a random policy.

    The policy samples actions uniformly from the action space and never sees
    the disturbance, so the data is factual: only the action that was taken is
    logged, together with its outcome.

    Args:
        env: follows ``hindsight.envs.CounterfactualEnv``.
        n_episodes: number of episodes; every transition of an episode is kept.
        seed: seeds the env and the policy.

    Returns:
        The collected transitions, grouped by episode.
    """
    env.reset(seed=seed)
    env.action_space.seed(seed)
    rows = []
    for _ in range(n_episodes):
        frame, info = env.reset()
        terminated = truncated = False
        while not (terminated or truncated):
            action = env.action_space.sample()
            next_frame, _, terminated, truncated, next_info = env.step(action)
            rows.append(
                (
                    frame,
                    np.asarray(action, dtype=np.float64),
                    next_frame,
                    np.asarray(info["state"], dtype=np.float64),
                    np.asarray(next_info["state"], dtype=np.float64),
                    np.asarray(next_info.get("disturbance", ()), dtype=np.float64),
                )
            )
            frame, info = next_frame, next_info

    columns = list(zip(*rows))
    has_disturbance = len(columns[5][0]) > 0
    config = getattr(env, "cfg", None)
    # JSON-native, so that the metadata survives a save and load unchanged.
    config = json.loads(json.dumps(asdict(config))) if is_dataclass(config) else None
    return TransitionDataset(
        frames=np.stack(columns[0]),
        actions=np.stack(columns[1]),
        next_frames=np.stack(columns[2]),
        states=np.stack(columns[3]),
        next_states=np.stack(columns[4]),
        disturbances=np.stack(columns[5]) if has_disturbance else np.zeros((len(rows), 0)),
        meta={
            "env": type(env).__name__,
            "config": config,
            "n_episodes": n_episodes,
            "n_transitions": len(rows),
            "seed": seed,
            "policy": "uniform random over the action space",
        },
    )


def save(dataset: TransitionDataset, path: str | Path) -> None:
    """Write the dataset to a directory, one uncompressed ``.npy`` per array.

    Uncompressed arrays let ``load`` memory-map the frames instead of reading
    them into memory.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    for name in ARRAY_FIELDS:
        np.save(path / f"{name}.npy", getattr(dataset, name))
    (path / "meta.json").write_text(json.dumps(dataset.meta, indent=2))


def load(path: str | Path, mmap: bool = True) -> TransitionDataset:
    """Read a dataset written by ``save``. ``mmap`` memory-maps the arrays."""
    path = Path(path)
    arrays = {
        name: np.load(path / f"{name}.npy", mmap_mode="r" if mmap else None)
        for name in ARRAY_FIELDS
    }
    return TransitionDataset(**arrays, meta=json.loads((path / "meta.json").read_text()))
