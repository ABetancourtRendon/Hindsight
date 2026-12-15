"""Task 5 (stretch-goal sprint): the readout on averaged embeddings.

The world model is trained to predict ``z_{t+1} - z_t`` from the source frame
and the action. The hidden current is not in the frame, so the best a source at
``s`` with a command displacement ``v`` allows is the mean embedding over the
current's range, ``blur(s + v) = E_w[z(s + v + w)]``. A readout fitted on single
frames has never seen such an average. This script measures that average for
every factual holdout episode: ``s + v`` is where the boat ends up under the
scheme's action with the current replaced by its mean, and ``DRAWS`` frames are
rendered around it at ``s + v + w`` for a stratified grid of fresh draws ``w``
of the current. No action is taken.

The scheme is ``factual`` (the factual action ``a``, the position the world
model is trained to predict), ``negated`` (the negated action ``-a``) or
``uniform`` (the two uniform alternative actions of the frozen evaluation
scheme, 400 positions); the last two are the alternative actions whose
contrast eq. 7 has to supply.

The frames are rendered and encoded in batches and not stored; the mean
embedding of every episode, with its samples' spread, is written to one file
per scheme. ``scripts/analyze_counterfactual.py`` reads them when they are
there.

Evaluation only: nothing is trained, selected or written into the checkpoint.
The rendered positions are ground truth for a diagnostic, like the oracle of
the evaluation, and no model is fitted on them.

Usage:
    .venv/bin/python scripts/probe_blur_embedding.py [factual|negated|uniform] [draws per side]
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))

_spec = importlib.util.spec_from_file_location("evaluate_counterfactual", ROOT / "scripts" / "evaluate_counterfactual.py")
evaluation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluation)

from hindsight.dataset import load  # noqa: E402
from hindsight.encoders import get_encoder  # noqa: E402
from hindsight.envs.boat import BoatEnv  # noqa: E402

DATASET = evaluation.DATASET
OUTPUT = ROOT / "data" / "boat_n2000_seed0" / "blur_probe_{scheme}.npz"
SEED = 0
ENCODER = "dinov2-s"
SCHEMES = {
    "factual": "the factual action a: the boat's position under a with the current replaced by its mean",
    "negated": "the negated action -a, the third alternative of the frozen scheme: no realized current is involved",
    "uniform": "the two uniform alternative actions of the frozen scheme, 400 positions",
}


def probe(dataset_dir=DATASET, scheme: str = "factual", draws_per_side: int = 8, output=OUTPUT, seed=SEED) -> dict:
    """Mean embedding of ``draws_per_side ** 2`` stratified draws of the current around every holdout episode's ``scheme`` position."""
    start = time.perf_counter()
    data = load(Path(dataset_dir))
    simulator = evaluation.StateSpaceBoat(BoatEnv())
    mean_disturbance = simulator.mean_disturbance()
    renderer = BoatEnv()
    current_speed = float(renderer.cfg.current_speed)
    frozen = get_encoder(ENCODER)
    episodes = evaluation.holdout_episodes(len(data))
    states = np.asarray(data.states[episodes], dtype=np.float64)
    actions = np.asarray(data.actions[episodes], dtype=np.float64)
    if scheme == "negated":
        actions = -actions
    elif scheme == "uniform":
        n_uniform = evaluation.UNIFORM_ACTIONS_PER_EPISODE
        actions = evaluation.sample_alt_actions(actions, seed)[:, :n_uniform].reshape(-1, actions.shape[1])
        states, episodes = np.tile(states, (n_uniform, 1)), np.tile(episodes, n_uniform)
    centres = np.asarray([simulator.outcome(s, mean_disturbance, a) for s, a in zip(states, actions)])
    rng = np.random.default_rng(seed)
    half_cell = 1.0 / draws_per_side
    axis = (np.arange(draws_per_side) + 0.5) / draws_per_side * 2.0 - 1.0
    grid = np.array([[x, y] for x in axis for y in axis])
    blur = np.empty((len(episodes), frozen.dim), dtype=np.float32)
    spread = np.empty(len(episodes), dtype=np.float64)
    for index, centre in enumerate(centres):
        offsets = (grid + rng.uniform(-half_cell, half_cell, size=grid.shape)) * current_speed
        samples = np.empty((len(offsets), frozen.dim), dtype=np.float32)
        for begin in range(0, len(offsets), 16):
            batch = centre[None, :] + offsets[begin:begin + 16]
            frames = np.stack([renderer.reset(options={"state": position})[0] for position in batch])
            samples[begin:begin + len(batch)] = frozen.encode(frames, batch_size=16)
        blur[index] = samples.mean(axis=0)
        spread[index] = float(((samples - blur[index]) ** 2).sum(axis=1).mean())
        if (index + 1) % 20 == 0:
            print(f"{index + 1}/{len(episodes)} episodes, {time.perf_counter() - start:.0f} s", flush=True)
    output = Path(str(output).format(scheme=scheme))
    np.savez(output, blur=blur, spread=spread, centres=centres, episodes=episodes, draws_per_side=draws_per_side, seed=seed,
             current_speed=current_speed, encoder=ENCODER, scheme=scheme)
    return {"scheme": scheme, "output": str(output), "n_episodes": int(len(episodes)), "draws_per_episode": int(len(grid)),
            "mean_spread": float(spread.mean()), "elapsed_s": round(time.perf_counter() - start, 1)}


def main() -> None:
    scheme = sys.argv[1] if len(sys.argv) > 1 else "factual"
    draws = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    print(json.dumps(probe(scheme=scheme, draws_per_side=draws)))


if __name__ == "__main__":
    main()
