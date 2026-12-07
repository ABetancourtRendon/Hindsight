"""Task 2: collect the factual boat dataset.

Usage:
    .venv/bin/python scripts/collect_boat.py [--episodes 2000] [--seed 0] [--out data]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from hindsight.dataset import ARRAY_FIELDS, collect, load, save
from hindsight.envs.boat import BoatEnv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data")
    args = parser.parse_args()

    start = time.perf_counter()
    dataset = collect(BoatEnv(), n_episodes=args.episodes, seed=args.seed)
    collect_s = time.perf_counter() - start

    out = Path(args.out) / f"boat_n{args.episodes}_seed{args.seed}"
    save(dataset, out)
    reloaded = load(out)
    displacement = dataset.next_states - dataset.states
    size_mb = sum(path.stat().st_size for path in out.iterdir()) / 1e6
    print(
        json.dumps(
            {
                "path": str(out),
                "episodes": args.episodes,
                "transitions": len(reloaded),
                "shapes": {name: list(getattr(reloaded, name).shape) for name in ARRAY_FIELDS},
                "collect_s": round(collect_s, 2),
                "size_mb": round(size_mb, 1),
                "frames_per_second": round(2 * len(dataset) / collect_s, 1),
                "action_min": dataset.actions.min(axis=0).round(4).tolist(),
                "action_max": dataset.actions.max(axis=0).round(4).tolist(),
                "state_min": dataset.states.min(axis=0).round(4).tolist(),
                "state_max": dataset.states.max(axis=0).round(4).tolist(),
                "next_state_min": dataset.next_states.min(axis=0).round(4).tolist(),
                "next_state_max": dataset.next_states.max(axis=0).round(4).tolist(),
                "displacement_mean": displacement.mean(axis=0).round(5).tolist(),
                "displacement_std": displacement.std(axis=0).round(5).tolist(),
                "disturbance_mean": dataset.disturbances.mean(axis=0).round(5).tolist(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
