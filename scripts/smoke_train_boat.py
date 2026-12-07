"""Short smoke test of the real training pipeline, in a separate checkpoint directory.

Usage:
    .venv/bin/python scripts/smoke_train_boat.py [--steps 40]
"""
from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(root / "data" / "hf_cache"))

from hindsight import predictor  # noqa: E402
from hindsight.envs.boat import BoatEnv  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=40)
    args = parser.parse_args()
    smoke = root / "data" / "checkpoints_smoke"
    predictor.RUN = predictor.RunSettings(
        max_steps=args.steps, eval_every=10, checkpoint_every=1000, patience_evals=100,
        extra_readout_frames=0, checkpoint_root=smoke,
    )
    start = time.perf_counter()
    fitted = predictor.fit_predictor(BoatEnv(), n_episodes=2000, context_frames=1, seed=0)
    history = fitted.run_info["history"]
    trained = [entry for entry in history if entry["train_loss"] is not None]
    per_step = history[-1]["elapsed_s"] / history[-1]["step"]
    print(f"smoke run: {history[-1]['step']} steps, {per_step * 1e3:.0f} ms per step, dtype {fitted.run_info['dtype_used']}")
    print("train losses:", [round(entry["train_loss"], 5) for entry in trained])
    print("holdout losses:", [round(entry["holdout_loss"], 5) for entry in history])
    print(f"total {time.perf_counter() - start:.0f} s")
    shutil.rmtree(smoke, ignore_errors=True)
    print("smoke checkpoint directory removed")


if __name__ == "__main__":
    main()
