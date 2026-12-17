"""Task 5 (stretch-goal sprint), step 3: the swept readouts on the frozen counterfactual events.

Scores every readout that ``scripts/sweep_readout.py`` fitted, and the
delivered one, on the frozen Task 4 events with the unchanged ``score_events``:
the same holdout episodes, alternative actions, ground truth and oracle as
``scripts/evaluate_counterfactual.py``. The readouts chosen by the two factual
rules are then scored by that script, unchanged, from their predictor files,
into output files of their own.

Evaluation only. The selection was written to
``data/logs/sweep_readout_selection.json`` before this script ran; nothing
here fits, selects or changes a readout. The ``disturbances`` array is read
for the ground truth of the events and for nothing else.

Usage:
    .venv/bin/python scripts/evaluate_readout_sweep.py
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


evaluation = _load("evaluate_counterfactual")
analysis = _load("analyze_counterfactual")

from hindsight.counterfactual import Readout  # noqa: E402
from hindsight.dataset import load  # noqa: E402
from hindsight.metrics import score_events  # noqa: E402
from hindsight.predictor import load_predictor  # noqa: E402

CHECKPOINT, DATASET, SEED = evaluation.CHECKPOINT, evaluation.DATASET, evaluation.SEED
CRITERIA = evaluation.CRITERIA
SELECTION_LOG = ROOT / "data" / "logs" / "sweep_readout_selection.json"
SWEEP_RESULT = ROOT / "data" / "logs" / "sweep_readout.json"
CANDIDATES_FILE = ROOT / "data" / "logs" / "sweep_readout_candidates.pt"
OUTPUT = ROOT / "data" / "logs" / "evaluate_readout_sweep.json"


def checks(scored: dict, frame_size: int) -> dict:
    """The frozen evaluation's checks for one readout, from its scores on the four buckets."""
    gate = scored["gate"]
    calibration = np.asarray(scored["calibration"]["calibration_error"], dtype=np.float64) * frame_size
    calibration_px = [float(np.sqrt((calibration[:, k] ** 2).mean())) for k in range(calibration.shape[1])]
    return {
        "ship_blocking": {
            "eq7_joint_r2_ge_0.70": bool(gate["r2"] >= CRITERIA["ship_blocking"]["eq7_joint_r2_min"]),
            "shuffled_outcomes_r2_le_0": bool(gate["shuffled_outcomes_r2"] <= CRITERIA["ship_blocking"]["shuffled_outcomes_r2_max"]),
        },
        "target": {
            "eq7_joint_r2_ge_0.85": bool(gate["r2"] >= CRITERIA["target"]["eq7_joint_r2_min"]),
            "calibration_error_le_2_px": bool(max(calibration_px) <= CRITERIA["target"]["calibration_error_px_max"]),
        },
        "stretch": {
            "eq7_joint_r2_ge_0.95": bool(gate["r2"] >= CRITERIA["stretch"]["eq7_joint_r2_min"]),
            "relative_risk_le_0.05": bool(gate["relative_risk"] <= CRITERIA["stretch"]["relative_risk_max"]),
        },
        "calibration_error_px": calibration_px,
    }


def score_readout(predictor, readout, events: dict, seed: int, frame_size: int) -> dict:
    """The readout as ``pi`` of eq. 7 on the four frozen buckets."""
    variant = copy.copy(predictor)
    variant.readout_model = readout
    scored = {}
    for name, (rows, actions) in events["buckets"].items():
        result = score_events(variant, [events["transitions"][r] for r in rows], actions, events["outcomes"][name],
                              mode="readout", oracle=events["oracles"][name], seed=seed)
        scored[name] = {
            "r2": result["r2"]["counterfactual"], "relative_risk": result["relative_risk"],
            "no_outcome_r2": result["r2"]["no_outcome_predictor"], "factual_copying_r2": result["r2"]["factual_copying"],
            "shuffled_outcomes_r2": result["shuffled_outcomes"],
            "squared_error_px2": float(result["squared_error"]["counterfactual"]) * frame_size ** 2,
            "calibration_error": result["estimates"]["counterfactual"] - events["outcomes"][name],
        }
    return scored


def evaluate(checkpoint=CHECKPOINT, dataset_dir=DATASET, output=OUTPUT, seed=SEED) -> dict:
    """Score the delivered readout and every swept one on the frozen events; score the chosen ones with the frozen evaluation."""
    import torch

    start = time.perf_counter()
    checkpoint, dataset_dir, output = Path(checkpoint), Path(dataset_dir), Path(output)
    if not SELECTION_LOG.exists():
        raise FileNotFoundError(f"{SELECTION_LOG} is missing: the selection is written before any readout is scored")
    selection = json.loads(SELECTION_LOG.read_text())
    sweep_result = json.loads(SWEEP_RESULT.read_text())
    predictor = load_predictor(checkpoint)
    data = load(dataset_dir)
    embeddings = np.load(dataset_dir / "embeddings_dinov2-s.npy")
    frame_size = int(data.frames.shape[1])
    events = analysis.build_events(predictor, data, embeddings, seed)

    rows = [{"name": "delivered readout", "hidden": None, "epochs": None, "chosen_by": [],
             "counterfactual": score_readout(predictor, predictor.readout_model, events, seed, frame_size)}]
    for candidate in torch.load(CANDIDATES_FILE, weights_only=False):
        chosen = [rule for rule, key in (("rule_a", "rule_a_readout_holdout_loss"), ("rule_b", "rule_b_decoded_holdout_loss"))
                  if selection[key]["candidate"] == candidate["name"]]
        rows.append({"name": candidate["name"], "hidden": candidate["hidden"], "epochs": candidate["epochs"], "chosen_by": chosen,
                     "counterfactual": score_readout(predictor, Readout(candidate["state"]), events, seed, frame_size)})
    for row in rows:
        row["checks"] = checks(row["counterfactual"], frame_size)
        gate = row["counterfactual"]["gate"]
        print(f"{row['name']:<36} {' '.join(row['chosen_by']):<16} gate R2 {gate['r2']:.4f}  relative risk {gate['relative_risk']:.4f}  "
              f"uniform R2 {row['counterfactual']['uniform']['r2']:.4f}  negated R2 {row['counterfactual']['negated']['r2']:.4f}  "
              f"shuffled {gate['shuffled_outcomes_r2']:.4f}  calibration {np.round(row['checks']['calibration_error_px'], 3).tolist()} px", flush=True)

    # The chosen readouts through the frozen evaluation, from their predictor files.
    official = {}
    for rule in ("rule_a", "rule_b"):
        path = sweep_result.get("selected_predictor_files", {}).get(rule)
        if not path:
            official[rule] = {"candidate": selection[f"{rule}_readout_holdout_loss" if rule == "rule_a" else "rule_b_decoded_holdout_loss"]["candidate"],
                              "same_readout_as_delivered": True}
            continue
        result = evaluation.evaluate(checkpoint=Path(path), output=ROOT / "data" / "logs" / f"evaluate_counterfactual_readout_sweep_{rule}.json")
        row = next(r for r in rows if rule in r["chosen_by"])
        gate = result["metrics"]["gate"]["readout"]
        official[rule] = {
            "candidate": row["name"], "same_readout_as_delivered": False, "checkpoint": path, "output": result["output"],
            "gate_r2": gate["counterfactual"], "gate_relative_risk": gate["relative_risk"], "checks": result["checks"],
            "checkpoint_sha256_before": result.get("checkpoint_sha256_before"), "checkpoint_sha256_after": result.get("checkpoint_sha256_after"),
            "agrees_with_this_scoring": bool(abs(gate["counterfactual"] - row["counterfactual"]["gate"]["r2"]) < 1e-9
                                             and abs(gate["relative_risk"] - row["counterfactual"]["gate"]["relative_risk"]) < 1e-9),
        }
        evaluation.print_report(result)

    result = {
        "checkpoint": str(checkpoint), "checkpoint_sha256": evaluation.sha256(checkpoint), "dataset": str(dataset_dir), "seed": seed,
        "selection": selection, "rows": rows, "official_evaluation_of_selected": official, "output": str(output),
        "elapsed_s": round(time.perf_counter() - start, 1),
    }
    output.write_text(json.dumps(result, indent=2, default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value)) + "\n")
    print(f"\nelapsed {result['elapsed_s']} s; full result in {output}")
    return result


if __name__ == "__main__":
    evaluate()
