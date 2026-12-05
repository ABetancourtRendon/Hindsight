"""Factual-only accuracy of a trained predictor: is the readout or the model the bottleneck?

Uses the factual holdout transitions and the actions that were actually taken.
No alternative action is evaluated, so no counterfactual outcome is computed.

Three errors, in pixels per axis:
- readout: pi(z) against the state label of the same frame.
- factual prediction: pi(mu(z_t, a_t)) against the true next state. It contains the
  hidden current, which no model can know, so it is compared with the spread of the
  current (0.15 / sqrt(3) per axis for the boat).
- action effect: the predicted displacement pi(mu(z_t, a_t)) - pi(z_t) against the
  commanded displacement 0.15 * a_t, which is the expected displacement of the boat.

Usage:
    .venv/bin/python scripts/evaluate_factual_predictor.py [checkpoint]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(root / "data" / "hf_cache"))

from hindsight.dataset import load  # noqa: E402
from hindsight.envs.boat import BoatEnv  # noqa: E402
from hindsight.predictor import load_predictor  # noqa: E402

CHECKPOINT = root / "data" / "checkpoints" / "boat_n2000_seed0_k1" / "best.pt"
DATASET = root / "data" / "boat_n2000_seed0"


def rms_px(error: np.ndarray, frame_size: int) -> list[float]:
    return (np.sqrt((error**2).mean(axis=0)) * frame_size).round(2).tolist()


def main() -> None:
    checkpoint = Path(sys.argv[1]) if len(sys.argv) > 1 else CHECKPOINT
    predictor = load_predictor(checkpoint)
    data = load(DATASET)
    n = len(data)
    embeddings = np.load(DATASET / "embeddings_dinov2-s.npy")
    z_t, z_next = embeddings[:n], embeddings[n:]
    holdout = np.arange(n) % 10 == 0
    frame_size = int(data.frames.shape[1])
    env = BoatEnv()
    command = env.cfg.command_speed

    source, outcome, action = z_t[holdout], z_next[holdout], data.actions[holdout]
    state, next_state = data.states[holdout], data.next_states[holdout]

    readout_frames = np.concatenate([source, outcome])
    readout_error = predictor.readout(readout_frames) - np.concatenate([state, next_state])

    predicted_next_feature = predictor.mu(source, action)
    predicted_next_state = predictor.readout(predicted_next_feature)
    factual_error = predicted_next_state - next_state

    predicted_displacement = predicted_next_state - predictor.readout(source)
    action_error = predicted_displacement - command * action

    current_spread_px = command / np.sqrt(3.0) * frame_size
    factual_px = np.array(rms_px(factual_error, frame_size))
    implied = np.sqrt(np.maximum(factual_px**2 - current_spread_px**2, 0.0))
    report = {
        "checkpoint": str(checkpoint),
        "factual_holdout_loss": predictor.factual_holdout_loss,
        "n_holdout_transitions": int(holdout.sum()),
        "readout_error_px": rms_px(readout_error, frame_size),
        "factual_prediction_error_px": factual_px.tolist(),
        "current_spread_px_per_axis": round(current_spread_px, 2),
        "factual_error_beyond_the_current_px": implied.round(2).tolist(),
        "action_effect_error_px": rms_px(action_error, frame_size),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
