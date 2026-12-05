"""Task 3: train the canonical factual predictor for BoatEnv at dev scale.

Usage:
    .venv/bin/python scripts/train_boat.py

Uses the dataset data/boat_n2000_seed0 (2,000 one-step episodes, seed 0), holds
out every tenth episode, trains mu with the frozen recipe and fits the readout.
An interrupted run resumes from latest.pt.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
# The checkpoint cache stays inside the project; set before transformers is imported.
os.environ.setdefault("HF_HOME", str(root / "data" / "hf_cache"))

from hindsight.envs.boat import BoatEnv  # noqa: E402
from hindsight.predictor import fit_predictor  # noqa: E402


def main() -> None:
    start = time.perf_counter()
    predictor = fit_predictor(BoatEnv(), n_episodes=2000, context_frames=1, seed=0)
    info = predictor.run_info
    print("\nconfig")
    print(json.dumps(predictor.config.__dict__, indent=2))
    print("\nholdout curve")
    print(f"{'step':>6}  {'train_loss':>12}  {'holdout_loss':>13}  {'lr':>10}  {'elapsed_s':>9}  best")
    for entry in info["history"]:
        train_loss = "n/a" if entry["train_loss"] is None else f"{entry['train_loss']:.6f}"
        print(f"{entry['step']:>6}  {train_loss:>12}  {entry['holdout_loss']:>13.6f}  {entry['lr']:>10.3e}  "
              f"{entry['elapsed_s']:>9.1f}  {'yes' if entry['best'] else ''}")
    print("\nrun")
    print(json.dumps({key: info[key] for key in (
        "dtype_used", "stopped_by", "best_step", "best_holdout_loss", "elapsed_s", "resumed_from",
        "n_train", "n_holdout", "encode_s", "dataset_loaded",
    )}, indent=2))
    print("\nreadout")
    print(json.dumps(info["readout_fits"], indent=2))
    print(f"\nbest checkpoint: {info['checkpoint']}")
    print(f"total wall-clock {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
