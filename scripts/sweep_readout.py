"""Task 5 (stretch-goal sprint), step 3: readout capacity and training sweep.

The encoder, the world model and the delivered checkpoint are not touched.
Every candidate is a readout fitted with ``fit_readout`` on the delivered
fitting set: the source and outcome frames of the training episodes, the
20,000 extra factual frames with free state labels that the delivered run
added (its readout is the second fit of ``fit_predictor``), the same 360
validation frames that choose the epoch, seed 0, AdamW with learning rate
1e-3 and weight decay 1e-4, batches of 128. Only the hidden widths and the
number of passes vary; ``GRID`` below is the whole sweep.

This script selects on factual data only. It never reads how the episodes
were disturbed (the counterfactual ground truth), never builds an alternative
action and never computes a counterfactual outcome. The two rules were fixed
before the first run:

- rule A, the readout's factual holdout loss: the mean squared error of the
  readout on the factual holdout frames (source and outcome frames of the 200
  holdout episodes, with their state labels). The lowest wins.
- rule B, the decoded factual holdout loss: the mean squared error of
  ``pi(mu(z_t, a))`` against the factual next state over the 200 holdout
  transitions. The lowest wins among the candidates whose factual calibration
  error (``pi`` on the holdout outcome frames against the true outcome state)
  stays within the target of 2 px per axis.

The selection is written to ``data/logs/sweep_readout_selection.json``, then
every fitted readout is saved to ``data/logs/sweep_readout_candidates.pt`` and
the two chosen ones as predictor files (the delivered weights of ``mu`` with
the chosen readout) under ``data/checkpoints/``. The delivered checkpoint is
read and never written. ``scripts/evaluate_readout_sweep.py`` scores the saved
readouts on the frozen Task 4 events afterwards.

Usage:
    .venv/bin/python scripts/sweep_readout.py [--time-steps | --time-delivered]
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))

_spec = importlib.util.spec_from_file_location("evaluate_counterfactual", ROOT / "scripts" / "evaluate_counterfactual.py")
evaluation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluation)

from hindsight.counterfactual import fit_readout  # noqa: E402
from hindsight.dataset import load  # noqa: E402
from hindsight.predictor import load_predictor, save_predictor  # noqa: E402

CHECKPOINT = evaluation.CHECKPOINT
DATASET = evaluation.DATASET
SELECTION_LOG = ROOT / "data" / "logs" / "sweep_readout_selection.json"
OUTPUT = ROOT / "data" / "logs" / "sweep_readout.json"
CANDIDATES_FILE = ROOT / "data" / "logs" / "sweep_readout_candidates.pt"
SWEEP_DIR = ROOT / "data" / "checkpoints" / "boat_n2000_seed0_k1_readout_sweep"
DELIVERED = {"hidden": (512, 256), "epochs": 300}
EXTRA_FRAMES = 20000
HIDDEN_WIDTHS = ((), (32,), (64,), (128, 64), (256, 128), (512, 256), (1024, 512))
LONGER_RUNS = ((64,), (128, 64), (256, 128), (512, 256))  # also fitted for 1000 passes
# Decided before the first fit, from the pass timing only (0.69 s per pass for the delivered
# configuration): the narrow readouts are the cheap ones and the plausible near-linear
# candidates, so they also get the longer training; the widest network gets one run.
GRID = tuple({"hidden": hidden, "epochs": 300} for hidden in HIDDEN_WIDTHS) + tuple(
    {"hidden": hidden, "epochs": 1000} for hidden in LONGER_RUNS
)
CALIBRATION_LIMIT_PX = evaluation.CRITERIA["target"]["calibration_error_px_max"]


def candidate_name(hidden: tuple[int, ...], epochs: int) -> str:
    return f"hidden {'x'.join(str(width) for width in hidden) or 'none'}, {epochs} passes"


def per_axis_px(error, frame_size: int) -> list[float]:
    return (np.sqrt((error ** 2).mean(axis=0)) * frame_size).tolist()


def fitting_split(n_episodes: int) -> tuple[np.ndarray, np.ndarray]:
    """The episode masks ``fit_predictor`` fits the readout with: fitting and validation episodes of the training split."""
    train = np.arange(n_episodes) % 10 != 0
    rank = np.cumsum(train) - 1
    validation = train & (rank % 10 == 9)
    return train & ~validation, validation


def frames_and_labels(embeddings, states, next_states, mask):
    """Source and outcome frames of the episodes in ``mask``, in the order ``fit_predictor`` uses."""
    n = len(states)
    return (np.concatenate([embeddings[:n][mask], embeddings[n:][mask]]),
            np.concatenate([states[mask], next_states[mask]]))


def load_factual(checkpoint=CHECKPOINT, dataset_dir=DATASET):
    """The delivered predictor and the factual frames: fitting, validation and holdout sets. No alternative action, no disturbance."""
    checkpoint, dataset_dir = Path(checkpoint), Path(dataset_dir)
    predictor = load_predictor(checkpoint)
    data = load(dataset_dir)
    embeddings = np.load(dataset_dir / "embeddings_dinov2-s.npy")
    n = len(data)
    states, next_states = np.asarray(data.states, dtype=np.float64), np.asarray(data.next_states, dtype=np.float64)
    fitting, validation = fitting_split(n)
    fit = list(frames_and_labels(embeddings, states, next_states, fitting))
    stem = dataset_dir / f"readout_extra_n{EXTRA_FRAMES}_seed0_dinov2-s"
    if not (stem.with_name(stem.name + "_embeddings.npy").exists() and stem.with_name(stem.name + "_states.npy").exists()):
        raise FileNotFoundError(f"the extra readout frames of the delivered run are missing: {stem}_*.npy")
    fit[0] = np.concatenate([fit[0], np.load(stem.with_name(stem.name + "_embeddings.npy"))])
    fit[1] = np.concatenate([fit[1], np.load(stem.with_name(stem.name + "_states.npy"))])
    val = frames_and_labels(embeddings, states, next_states, validation)
    holdout = frames_and_labels(embeddings, states, next_states, np.arange(n) % 10 == 0)
    episodes = evaluation.holdout_episodes(n)
    transitions = {
        "z_t": np.asarray(embeddings[episodes], dtype=np.float64), "z_next": np.asarray(embeddings[n + episodes], dtype=np.float64),
        "next_states": next_states[episodes], "factual_actions": np.asarray(data.actions[episodes], dtype=np.float64),
    }
    return predictor, tuple(fit), val, holdout, transitions, int(data.frames.shape[1])


def fit_candidate(settings: dict, fit, val) -> tuple[object, float]:
    """One readout, fitted like the delivered one with the candidate's widths and passes."""
    start = time.perf_counter()
    readout = fit_readout(*fit, val_embeddings=val[0], val_states=val[1], seed=0, epochs=settings["epochs"], hidden=settings["hidden"])
    return readout, time.perf_counter() - start


def factual_criteria(readout, predictor, holdout, transitions, frame_size: int) -> dict:
    """The three factual quantities the selection rules use, on factual holdout data only."""
    outcome_error = np.asarray(readout(transitions["z_next"]), dtype=np.float64) - transitions["next_states"]
    decoded = np.asarray(readout(predictor.mu(transitions["z_t"], transitions["factual_actions"])), dtype=np.float64)
    frame_error = np.asarray(readout(holdout[0]), dtype=np.float64) - holdout[1]
    calibration = per_axis_px(outcome_error, frame_size)
    return {
        "frame_mse": float((frame_error ** 2).mean()),
        "frame_error_px": per_axis_px(frame_error, frame_size),
        "calibration_error_px": calibration,
        "calibration_within_target": bool(max(calibration) <= CALIBRATION_LIMIT_PX),
        "decoded_mse": float(((decoded - transitions["next_states"]) ** 2).mean()),
        "decoded_error_px": per_axis_px(decoded - transitions["next_states"], frame_size),
    }


def weights_are_equal(first: dict, second: dict) -> bool:
    return all(np.array_equal(weight, second[name]) for name, weight in first.items())


def sweep(checkpoint=CHECKPOINT, dataset_dir=DATASET, output=OUTPUT) -> dict:
    """Fit every candidate, write the selection by the two factual rules, save the readouts."""
    start = time.perf_counter()
    digest_before = evaluation.sha256(checkpoint)
    predictor, fit, val, holdout, transitions, frame_size = load_factual(checkpoint, dataset_dir)
    delivered = predictor.readout_model

    candidates = []
    for settings in GRID:
        readout, seconds = fit_candidate(settings, fit, val)
        entry = {
            "name": candidate_name(settings["hidden"], settings["epochs"]), **settings,
            "fit_seconds": round(seconds, 1), "best_epoch": readout.state["best_epoch"],
            "validation_mse": readout.state["validation_mse"], "weights_equal_delivered": None,
            **factual_criteria(readout, predictor, holdout, transitions, frame_size),
        }
        if settings == DELIVERED:
            entry["weights_equal_delivered"] = weights_are_equal(readout.state["weights"], delivered.state["weights"])
        candidates.append((entry, readout.state))
        print(f"{entry['name']:<36} {entry['fit_seconds']:>7.1f} s  best epoch {entry['best_epoch']:>4}  "
              f"frame error {np.round(entry['frame_error_px'], 3).tolist()} px  calibration {np.round(entry['calibration_error_px'], 3).tolist()} px  "
              f"decoded error {np.round(entry['decoded_error_px'], 2).tolist()} px", flush=True)

    # The selection, from the factual quantities only.
    admissible = [index for index, (entry, _) in enumerate(candidates) if entry["calibration_within_target"]]
    rule_a = min(range(len(candidates)), key=lambda index: candidates[index][0]["frame_mse"])
    rule_b = min(admissible, key=lambda index: candidates[index][0]["decoded_mse"])
    selection = {
        "rule_a_readout_holdout_loss": {"candidate": candidates[rule_a][0]["name"], "frame_mse": candidates[rule_a][0]["frame_mse"]},
        "rule_b_decoded_holdout_loss": {"candidate": candidates[rule_b][0]["name"], "decoded_mse": candidates[rule_b][0]["decoded_mse"],
                                        "admissible_candidates": len(admissible), "calibration_limit_px": CALIBRATION_LIMIT_PX},
        "delivered_candidate": candidate_name(**DELIVERED),
        "fitting_frames": int(len(fit[0])), "validation_frames": int(len(val[0])), "holdout_frames": int(len(holdout[0])),
        "grid": [dict(settings, name=candidate_name(**settings)) for settings in GRID],
        "counterfactual_outcomes_computed_by_this_script": False,
    }
    SELECTION_LOG.parent.mkdir(parents=True, exist_ok=True)
    SELECTION_LOG.write_text(json.dumps(selection, indent=2, default=str) + "\n")
    print(f"\nselection written to {SELECTION_LOG}:\n{json.dumps(selection, indent=2, default=str)}", flush=True)

    import torch

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save([{"name": entry["name"], "hidden": entry["hidden"], "epochs": entry["epochs"], "state": state} for entry, state in candidates], CANDIDATES_FILE)
    official_paths = {}
    for rule, index in (("rule_a", rule_a), ("rule_b", rule_b)):
        entry, state = candidates[index]
        if entry["weights_equal_delivered"]:
            official_paths[rule] = None  # the rule chose the delivered readout itself; its evaluation is the delivered one
            continue
        variant = copy.copy(predictor)
        variant.readout_model = delivered.__class__(state)
        variant.run_info = {**predictor.run_info, "readout_sweep": {"rule": rule, **{k: entry[k] for k in ("hidden", "epochs", "best_epoch")}}}
        path = SWEEP_DIR / f"{rule}.pt"
        save_predictor(variant, path)
        official_paths[rule] = str(path)

    digest_after = evaluation.sha256(checkpoint)
    result = {
        "checkpoint": str(checkpoint), "checkpoint_sha256_before": digest_before, "checkpoint_sha256_after": digest_after,
        "checkpoint_unchanged": digest_before == digest_after, "dataset": str(dataset_dir),
        "fitting_frames": int(len(fit[0])), "validation_frames": int(len(val[0])), "holdout_frames": int(len(holdout[0])),
        "delivered_readout_factual": factual_criteria(delivered, predictor, holdout, transitions, frame_size),
        "candidates": [entry for entry, _ in candidates],
        "selection": selection, "candidates_file": str(CANDIDATES_FILE), "selected_predictor_files": official_paths,
        "elapsed_s": round(time.perf_counter() - start, 1), "output": str(output),
    }
    output.write_text(json.dumps(result, indent=2, default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value)) + "\n")
    print(f"\nelapsed {result['elapsed_s']} s; full result in {output}")
    return result


def main() -> None:
    if "--time-steps" in sys.argv:  # five passes of the delivered configuration, to size the grid; nothing is selected
        import torch

        _, fit, val, _, _, _ = load_factual()
        for threads in (1, 2):
            torch.set_num_threads(threads)
            readout, seconds = fit_candidate({**DELIVERED, "epochs": 5}, fit, val)
            print(json.dumps({"torch_threads": threads, "seconds_per_pass": round(seconds / 5, 2), "steps_per_pass": -(-len(fit[0]) // 128)}), flush=True)
        return
    if "--time-delivered" in sys.argv:  # the delivered configuration only: its fit time and whether it reproduces the delivered readout
        predictor, fit, val, holdout, transitions, frame_size = load_factual()
        readout, seconds = fit_candidate(DELIVERED, fit, val)
        print(json.dumps({"seconds": round(seconds, 1), "best_epoch": readout.state["best_epoch"], "delivered_best_epoch": predictor.readout_model.state["best_epoch"],
                          "weights_equal_delivered": weights_are_equal(readout.state["weights"], predictor.readout_model.state["weights"]),
                          "refit": factual_criteria(readout, predictor, holdout, transitions, frame_size),
                          "delivered": factual_criteria(predictor.readout_model, predictor, holdout, transitions, frame_size)}, default=str))
        return
    sweep()


if __name__ == "__main__":
    main()
