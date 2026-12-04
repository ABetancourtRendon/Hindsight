"""Task 1 check: DINOv2-S loads on CPU and embeds a batch of 16.

Usage:
    HF_HOME=<cache dir> python scripts/check_encoder.py [--batch 16] [--repeats 5]
"""
from __future__ import annotations

import argparse
import json
import resource
import time

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def normalize(frames: np.ndarray) -> np.ndarray:
    """(N, H, W, 3) uint8 -> (N, 3, H, W) float32, ImageNet-normalized."""
    x = frames.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def timed(fn, *args) -> float:
    start = time.perf_counter()
    fn(*args)
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="facebook/dinov2-small")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoModel

    start = time.perf_counter()
    model = AutoModel.from_pretrained(args.model)
    load_s = time.perf_counter() - start
    model.eval().requires_grad_(False)
    config = model.config

    def embed(frames: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            out = model(torch.from_numpy(normalize(frames)))
        return out.last_hidden_state[:, 0].float().numpy()

    rng = np.random.default_rng(0)
    single = rng.integers(0, 256, (1, 224, 224, 3), dtype=np.uint8)
    batch = rng.integers(0, 256, (args.batch, 224, 224, 3), dtype=np.uint8)

    single_first_s = timed(embed, single)
    single_warm_s = min(timed(embed, single) for _ in range(3))
    embed(batch)  # warm-up: one-time kernel and memory setup
    batch_s = [timed(embed, batch) for _ in range(args.repeats)]

    report = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "model": args.model,
        "class": type(model).__name__,
        "n_params_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "hidden_size": config.hidden_size,
        "num_hidden_layers": config.num_hidden_layers,
        "patch_size": config.patch_size,
        "embedding_shape": list(embed(single).shape),
        "embedding_std": round(float(embed(single).std()), 4),
        "load_s": round(load_s, 2),
        "single_first_call_s": round(single_first_s, 3),
        "single_warm_s": round(single_warm_s, 3),
        "batch": args.batch,
        "batch_s_mean": round(float(np.mean(batch_s)), 3),
        "batch_s_min": round(float(np.min(batch_s)), 3),
        "batch_s_max": round(float(np.max(batch_s)), 3),
        "ms_per_frame": round(1e3 * float(np.mean(batch_s)) / args.batch, 1),
        "threads": torch.get_num_threads(),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
