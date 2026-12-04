"""Task 2 probe: can a linear readout of DINOv2-S features decode the boat state?

Fits ridge regression from the CLS embedding to the position label on the
training episodes and scores it on held-out episodes. It also decodes the
one-step displacement from the difference of two embeddings, which is the
quantity the predictor has to learn in feature space. No predictor is trained.

Usage:
    .venv/bin/python scripts/probe_boat.py [--dataset data/boat_n2000_seed0] [--encoder dinov2-s]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

# The checkpoint cache stays inside the project; set before transformers is imported.
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / "data" / "hf_cache"))

from hindsight.dataset import load  # noqa: E402
from hindsight.encoders import get_encoder  # noqa: E402


def ridge_fit(x: np.ndarray, y: np.ndarray, penalty: float = 1e-2):
    """Least squares with a ridge penalty on standardized inputs. Returns a predictor."""
    x_mean, x_std = x.mean(axis=0), x.std(axis=0) + 1e-8
    y_mean = y.mean(axis=0)
    standardized = (x - x_mean) / x_std
    gram = standardized.T @ standardized + penalty * len(x) * np.eye(x.shape[1])
    weights = np.linalg.solve(gram, standardized.T @ (y - y_mean))
    return lambda z: ((z - x_mean) / x_std) @ weights + y_mean


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    residual = ((y_true - y_pred) ** 2).sum(axis=0)
    total = ((y_true - y_true.mean(axis=0)) ** 2).sum(axis=0)
    return 1.0 - residual / total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/boat_n2000_seed0")
    parser.add_argument("--encoder", default="dinov2-s")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    args = parser.parse_args()

    data = load(args.dataset)
    n = len(data)
    cache = Path(args.dataset) / f"embeddings_{args.encoder}.npy"
    encode_s = None
    if cache.exists():
        embeddings = np.load(cache)
    else:
        encoder = get_encoder(args.encoder)
        encoder.encode(data.frames[:1])  # loads the checkpoint and warms up
        start = time.perf_counter()
        embeddings = np.concatenate(
            [
                encoder.encode(data.frames, batch_size=args.batch),
                encoder.encode(data.next_frames, batch_size=args.batch),
            ]
        )
        encode_s = time.perf_counter() - start
        np.save(cache, embeddings)
    z_t, z_next = embeddings[:n], embeddings[n:]

    # Episodes, not frames, are split, so no outcome frame leaks into training.
    train = np.arange(n) < int(args.train_fraction * n)
    test = ~train
    frame_size = data.frames.shape[1]

    position = ridge_fit(
        np.concatenate([z_t[train], z_next[train]]),
        np.concatenate([data.states[train], data.next_states[train]]),
    )
    position_true = np.concatenate([data.states[test], data.next_states[test]])
    position_pred = position(np.concatenate([z_t[test], z_next[test]]))
    position_rmse = np.sqrt(((position_true - position_pred) ** 2).mean(axis=0))

    displacement_train = data.next_states[train] - data.states[train]
    displacement = ridge_fit(z_next[train] - z_t[train], displacement_train)
    displacement_true = data.next_states[test] - data.states[test]
    displacement_pred = displacement(z_next[test] - z_t[test])

    # Baseline that does not see any frame: the action alone, which cannot know the current.
    action_only = ridge_fit(data.actions[train], displacement_train)

    def cosine(a, b):
        return (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))

    centered = embeddings - embeddings.mean(axis=0)
    print(
        json.dumps(
            {
                "dataset": str(args.dataset),
                "encoder": args.encoder,
                "n_frames_encoded": int(len(embeddings)),
                "encode_s": None if encode_s is None else round(encode_s, 1),
                "ms_per_frame": None if encode_s is None else round(1e3 * encode_s / len(embeddings), 1),
                "n_train_episodes": int(train.sum()),
                "n_test_episodes": int(test.sum()),
                "embedding_std": round(float(embeddings.std()), 4),
                "position_r2": r2(position_true, position_pred).round(5).tolist(),
                "position_rmse": position_rmse.round(5).tolist(),
                "position_rmse_px": (position_rmse * frame_size).round(3).tolist(),
                "displacement_r2_from_feature_difference": r2(displacement_true, displacement_pred).round(5).tolist(),
                "displacement_r2_from_action_alone": r2(displacement_true, action_only(data.actions[test])).round(5).tolist(),
                "cosine_same_episode": round(float(cosine(z_t, z_next).mean()), 5),
                "cosine_random_pairs": round(float(cosine(z_t, z_next[np.random.default_rng(0).permutation(n)]).mean()), 5),
                "step_norm_over_spread": round(
                    float(np.linalg.norm(z_next - z_t, axis=1).mean() / np.linalg.norm(centered, axis=1).mean()), 5
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
