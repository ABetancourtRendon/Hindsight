"""Renders a montage of boat frames: one row of source frames, one row of outcomes.

Usage:
    .venv/bin/python scripts/render_boat_frames.py [--out data/boat_frames.png]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from hindsight.envs.boat import BoatEnv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/boat_frames.png")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--columns", type=int, default=4)
    args = parser.parse_args()

    env = BoatEnv()
    env.reset(seed=args.seed)
    env.action_space.seed(args.seed)
    sources, outcomes, labels = [], [], []
    for _ in range(args.columns):
        frame, _ = env.reset()
        action = env.action_space.sample()
        next_frame, _, _, _, info = env.step(action)
        sources.append(frame)
        outcomes.append(next_frame)
        labels.append(f"action ({action[0]:+.2f}, {action[1]:+.2f})")

    size = env.cfg.frame_size
    montage = np.concatenate([np.concatenate(sources, axis=1), np.concatenate(outcomes, axis=1)])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(montage).save(out)
    print(f"saved {out} ({montage.shape[1]}x{montage.shape[0]} px, frame size {size})")
    for label in labels:
        print(label)


if __name__ == "__main__":
    main()
