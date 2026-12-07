"""Task 2 probe: is the linear readout of DINOv2-S features the limit, or does an MLP decode better?

Fits a small MLP from the cached CLS embeddings to the boat position and
compares it with the ridge readout of ``scripts/probe_boat.py`` on the same
held-out episodes. The epoch is chosen on a validation split, never on the
test split. No predictor is trained.

Usage:
    .venv/bin/python scripts/probe_boat_readout.py [--dataset data/boat_n2000_seed0]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

import torch  # noqa: E402
from torch import nn  # noqa: E402

from hindsight.dataset import load  # noqa: E402
from scripts.probe_boat import ridge_fit, r2  # noqa: E402


def train_mlp(x_train, y_train, x_val, y_val, seed, epochs=300):
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(x_train.shape[1], 512), nn.GELU(),
        nn.Linear(512, 256), nn.GELU(),
        nn.Linear(256, y_train.shape[1]),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(seed),
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-3, total_steps=epochs * len(loader)
    )
    x_val_t, y_val_t = torch.from_numpy(x_val), torch.from_numpy(y_val)
    best = (float("inf"), None)
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = ((model(xb) - yb) ** 2).mean()
            loss.backward()
            optimizer.step()
            scheduler.step()
        model.eval()
        with torch.inference_mode():
            val_loss = float(((model(x_val_t) - y_val_t) ** 2).mean())
        if val_loss < best[0]:
            best = (val_loss, {k: v.clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/boat_n2000_seed0")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    data = load(args.dataset)
    n = len(data)
    embeddings = np.load(Path(args.dataset) / "embeddings_dinov2-s.npy")
    z = np.concatenate([embeddings[:n], embeddings[n:]])
    position = np.concatenate([data.states, data.next_states])
    frame_size = data.frames.shape[1]

    # Episodes, not frames, are split: 70% train, 10% validation, 20% test.
    episode = np.tile(np.arange(n), 2)
    train = episode < int(0.7 * n)
    val = (episode >= int(0.7 * n)) & (episode < int(0.8 * n))
    test = episode >= int(0.8 * n)

    x_mean, x_std = z[train].mean(axis=0), z[train].std(axis=0) + 1e-8
    y_mean, y_std = position[train].mean(axis=0), position[train].std(axis=0) + 1e-8

    def standard(values):
        return ((values - x_mean) / x_std).astype(np.float32)

    def predict(model, values):
        with torch.inference_mode():
            scaled = model(torch.from_numpy(standard(values))).numpy()
        return scaled * y_std + y_mean

    ridge = ridge_fit(z[train], position[train])
    ridge_test = ridge(z[test])
    results = []
    for seed in args.seeds:
        model = train_mlp(
            standard(z[train]), ((position[train] - y_mean) / y_std).astype(np.float32),
            standard(z[val]), ((position[val] - y_mean) / y_std).astype(np.float32),
            seed,
        )
        mlp_test = predict(model, z[test])
        results.append(
            {
                "seed": seed,
                "position_r2": r2(position[test], mlp_test).round(5).tolist(),
                "position_rmse_px": (np.sqrt(((position[test] - mlp_test) ** 2).mean(axis=0)) * frame_size).round(3).tolist(),
            }
        )
    print(
        json.dumps(
            {
                "n_train_frames": int(train.sum()),
                "n_validation_frames": int(val.sum()),
                "n_test_frames": int(test.sum()),
                "ridge": {
                    "position_r2": r2(position[test], ridge_test).round(5).tolist(),
                    "position_rmse_px": (np.sqrt(((position[test] - ridge_test) ** 2).mean(axis=0)) * frame_size).round(3).tolist(),
                },
                "mlp": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
