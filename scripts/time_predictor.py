"""Task 1 check: predictor step time on CPU with the spec architecture.

Random weights, k = 1 (one frame token and one query-action token), batch 64.
Reports the forward pass and a measured training step (forward + backward +
AdamW) for each width.

The tokenizer is not pinned down by the spec, so this script fixes a
representative instance: heads of width 64, feed-forward width 4x, GELU,
pre-norm blocks, and the displacement read from the query-action token.

Usage:
    python scripts/time_predictor.py [--widths 1024 512] [--batch 64] [--steps 30]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from torch import nn


class SpecPredictor(nn.Module):
    """Displacement d(H, a) from k frame tokens and one query-action token."""

    def __init__(
        self, frame_dim: int = 384, action_dim: int = 4, width: int = 1024, n_blocks: int = 2
    ):
        super().__init__()
        self.frame_proj = nn.Linear(frame_dim, width)
        self.action_proj = nn.Linear(action_dim, width)
        self.type_emb = nn.Parameter(torch.zeros(3, width))  # frame, past action, query action
        self.pos_emb = nn.Parameter(torch.zeros(4, width))
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=width,
                nhead=width // 64,
                dim_feedforward=4 * width,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(n_blocks)
        )
        self.norm = nn.LayerNorm(width)
        self.head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, frame_dim))

    def forward(self, frames: torch.Tensor, query_action: torch.Tensor) -> torch.Tensor:
        """(B, k, D) context frames and (B, A) query action -> (B, D)."""
        k = frames.shape[1]
        tokens = [
            self.frame_proj(frames[:, i]) + self.type_emb[0] + self.pos_emb[i]
            for i in range(k)
        ]
        tokens.append(self.action_proj(query_action) + self.type_emb[2] + self.pos_emb[3])
        x = torch.stack(tokens, dim=1)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x[:, -1]))


def time_steps(fn, steps: int, warmup: int = 5) -> dict:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(steps):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return {
        "ms_mean": round(1e3 * float(np.mean(times)), 1),
        "ms_min": round(1e3 * float(np.min(times)), 1),
        "ms_max": round(1e3 * float(np.max(times)), 1),
    }


def measure(width: int, batch: int, steps: int) -> dict:
    torch.manual_seed(0)
    model = SpecPredictor(width=width)
    frames = torch.randn(batch, 1, 384)
    action = torch.randn(batch, 4)
    target = torch.randn(batch, 384)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.0)

    def forward():
        with torch.inference_mode():
            model(frames, action)

    def train_step(autocast: bool):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            loss = ((model(frames, action) - target) ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    forward_ms = time_steps(forward, steps)
    fp32_ms = time_steps(lambda: train_step(False), steps)
    bf16_ms = time_steps(lambda: train_step(True), steps)
    return {
        "width": width,
        "heads": width // 64,
        "n_params_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "forward_ms": forward_ms,
        "train_step_fp32_ms": fp32_ms,
        "train_step_bf16_ms": bf16_ms,
        "fwd_bwd_estimate_3x_forward_ms": round(3 * forward_ms["ms_mean"], 1),
        "passes_1s_gate": fp32_ms["ms_mean"] < 1000 and bf16_ms["ms_mean"] < 1000,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", type=int, nargs="+", default=[1024, 512])
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()

    results = [measure(width, args.batch, args.steps) for width in args.widths]
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "threads": torch.get_num_threads(),
                "batch": args.batch,
                "context_frames": 1,
                "bf16_supported": torch.backends.cpu.get_cpu_capability(),
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
