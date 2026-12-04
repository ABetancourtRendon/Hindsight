"""Task 2 probe: how smoothly do DINOv2-S features follow the boat position?

Sweeps the boat along one line in half-pixel steps and measures how far the
embedding moves between neighbouring positions, separating steps that cross a
boundary of the encoder's patch grid from those that do not. Also reports how
much of the embedding variance the position explains through a linear and a
quadratic readout, using the embeddings cached by ``scripts/probe_boat.py``.

Usage:
    .venv/bin/python scripts/probe_boat_smoothness.py [--dataset data/boat_n2000_seed0]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
# The checkpoint cache stays inside the project; set before transformers is imported.
os.environ.setdefault("HF_HOME", str(root / "data" / "hf_cache"))

from hindsight.dataset import load  # noqa: E402
from hindsight.envs.boat import BoatEnv  # noqa: E402
from hindsight.encoders import get_encoder  # noqa: E402
from scripts.probe_boat import ridge_fit  # noqa: E402

PATCH_PX = 14  # DINOv2-S divides the image into 14 px patches


def explained_variance(predictor, x, y):
    """Fraction of the total squared variation of ``y`` that ``predictor(x)`` reproduces."""
    residual = ((y - predictor(x)) ** 2).sum()
    total = ((y - y.mean(axis=0)) ** 2).sum()
    return float(1.0 - residual / total)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/boat_n2000_seed0")
    args = parser.parse_args()

    data = load(args.dataset)
    n = len(data)
    embeddings = np.load(Path(args.dataset) / "embeddings_dinov2-s.npy")
    position = np.concatenate([data.states, data.next_states])
    train = np.arange(2 * n) < 2 * int(0.8 * n)  # episodes, not frames, are held out
    x, y = position[:, 0], position[:, 1]
    quadratic = np.stack([x, y, x * x, x * y, y * y], axis=1)
    z = embeddings
    variance_explained = {
        "linear": explained_variance(ridge_fit(position[train], z[train]), position[~train], z[~train]),
        "quadratic": explained_variance(ridge_fit(quadratic[train], z[train]), quadratic[~train], z[~train]),
    }

    env = BoatEnv()
    size = env.cfg.frame_size
    step = 1.0 / (size * env.cfg.supersample)  # half a pixel of the final frame
    xs = 0.400 + step * np.arange(28)  # 13.5 px wide, so it crosses the patch boundary at x = 0.4375
    frames = np.stack([env.reset(options={"state": (value, 0.5)})[0] for value in xs])
    sweep = get_encoder("dinov2-s").encode(frames)
    moves = np.linalg.norm(sweep[1:] - sweep[:-1], axis=1)
    columns = xs * size
    crosses = np.floor(columns[1:] / PATCH_PX) != np.floor(columns[:-1] / PATCH_PX)

    step_norms = np.linalg.norm(embeddings[n:] - embeddings[:n], axis=1)
    spread = np.linalg.norm(embeddings - embeddings.mean(axis=0), axis=1).mean()
    print(
        json.dumps(
            {
                "variance_of_features_explained_by_position": {
                    name: round(value, 4) for name, value in variance_explained.items()
                },
                "sweep_step_px": step * size,
                "embedding_move_within_a_patch_median": round(float(np.median(moves[~crosses])), 4),
                "embedding_move_crossing_a_patch_boundary": [round(float(v), 4) for v in moves[crosses]],
                "boundary_over_within_ratio": round(float(moves[crosses].max() / np.median(moves[~crosses])), 2),
                "distinct_frames_in_sweep": int(len({frame.tobytes() for frame in frames})),
                "sweep_frames": int(len(frames)),
                "dataset_step_norm_mean": round(float(step_norms.mean()), 4),
                "dataset_step_norm_median": round(float(np.median(step_norms)), 4),
                "dataset_step_norm_min": round(float(step_norms.min()), 4),
                "dataset_spread_mean": round(float(spread), 4),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
