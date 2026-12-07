"""Task 4: counterfactual evaluation of the delivered predictor.

Evaluation only. The checkpoint is read and never written; nothing is trained,
selected or refit, and no counterfactual outcome feeds back into the model.

Events come from the 200 factual holdout episodes (index % 10 == 0) of
data/boat_n2000_seed0. The alt-action scheme is frozen in ``sample_alt_actions``:
for each holdout episode, in ascending episode index,

- two alternative actions drawn uniformly from the action space [-1, 1]^2 with
  numpy's ``default_rng(0)``, episode-major;
- the negated factual action ``-a``.

These three events per episode are the 600 gate events. A fourth event with
``a' = a`` is the calibration bucket (200 events); it is reported in its own row
and left out of the gates.

Ground truth is the simulator. Each episode's source state and realized
disturbance are restored and ``a'`` is stepped with the env's own step, with
rendering switched off. The ``disturbances`` array is read here, for this ground
truth only.

Features are the dataset's cached embeddings, the ones the predictor was
trained on. They are served through ``predictor.encode`` by ``CachedEncoder``,
so the frozen encoder is not run.

Usage:
    .venv/bin/python scripts/evaluate_counterfactual.py [checkpoint]
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(root / "data" / "hf_cache"))

from hindsight.dataset import load  # noqa: E402
from hindsight.envs.boat import BoatEnv  # noqa: E402
from hindsight.metrics import counterfactual_r2, score_events  # noqa: E402
from hindsight.predictor import Transition, load_predictor  # noqa: E402

CHECKPOINT = root / "data" / "checkpoints" / "boat_n2000_seed0_k1" / "best.pt"
DATASET = root / "data" / "boat_n2000_seed0"
OUTPUT = root / "data" / "logs" / "evaluate_counterfactual.json"
SEED = 0
UNIFORM_ACTIONS_PER_EPISODE = 2
MODES = ("readout", "feature")  # eq. 7 is the primary estimate, eq. 6 read out through pi is the secondary one
CRITERIA = {  # frozen before the first run
    "ship_blocking": {"eq7_joint_r2_min": 0.70, "shuffled_outcomes_r2_max": 0.0},
    "target": {"eq7_joint_r2_min": 0.85, "calibration_error_px_max": 2.0},
    "stretch": {"eq7_joint_r2_min": 0.95, "relative_risk_max": 0.05},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class CachedEncoder:
    """Answers ``predictor.encode`` from the dataset's embedding cache; the encoder is never run.

    The cache holds the frozen encoder's embeddings of the dataset's ``2N``
    frames in episode order: rows ``0..N-1`` are the source frames and rows
    ``N..2N-1`` the outcome frames. A frame is found by a digest of its bytes.
    Pictures that repeat in the dataset (an episode may start where another one
    ended) share one embedding; their rows are checked to agree.
    """

    def __init__(self, frames: np.ndarray, next_frames: np.ndarray, embeddings: np.ndarray):
        self._embeddings = np.asarray(embeddings)
        if len(self._embeddings) != len(frames) + len(next_frames):
            raise ValueError("the embedding cache and the dataset frames do not correspond")
        self._rows: dict[bytes, int] = {}
        for row, frame in enumerate(frames):
            self._remember(row, frame)
        for row, frame in enumerate(next_frames, start=len(frames)):
            self._remember(row, frame)

    def _remember(self, row: int, frame: np.ndarray) -> None:
        """Row ``row`` holds ``frame``; a picture seen before must carry the same embedding there."""
        digest = self._digest(frame)
        first = self._rows.get(digest)
        if first is None:
            self._rows[digest] = row
        elif not np.array_equal(self._embeddings[first], self._embeddings[row]):
            raise ValueError(f"rows {first} and {row} hold the same picture with different embeddings")

    @staticmethod
    def _digest(frame: np.ndarray) -> bytes:
        return hashlib.blake2b(np.ascontiguousarray(frame).tobytes(), digest_size=16).digest()

    @property
    def dim(self) -> int:
        return int(self._embeddings.shape[1])

    def encode(self, frames: np.ndarray, batch_size: int = 16) -> np.ndarray:
        frames = np.asarray(frames)
        if frames.ndim == 3:
            frames = frames[None]
        rows = []
        for frame in frames:
            try:
                rows.append(self._rows[self._digest(frame)])
            except KeyError:
                raise KeyError("a frame is not in the dataset's embedding cache; this evaluation does not run the encoder") from None
        return self._embeddings[rows].copy()


class StateSpaceBoat:
    """The boat's own dynamics with rendering switched off.

    ``step`` still applies the env's update rule, but it draws no frame, so the
    outcomes are exact positions in state space.
    """

    def __init__(self, env: BoatEnv | None = None):
        self.env = copy.deepcopy(env or BoatEnv())
        self.env._render = lambda: None  # no frame is drawn

    def outcome(self, state: np.ndarray, disturbance: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Position after ``action`` started from ``state`` under ``disturbance`` ``(current_x, current_y, gain)``."""
        env = self.env
        env.reset(options={"state": np.asarray(state, dtype=np.float64)})
        snapshot = env.snapshot()
        snapshot["current"] = np.asarray(disturbance[:2], dtype=np.float64)
        snapshot["gain"] = float(disturbance[2])
        snapshot["t"] = 0
        env.restore(snapshot)
        _, _, _, _, info = env.step(np.asarray(action, dtype=np.float64))
        return np.asarray(info["state"], dtype=np.float64)

    def mean_disturbance(self) -> np.ndarray:
        """The disturbance replaced by its mean: no current and the mean motor gain."""
        return np.array([0.0, 0.0, float(np.mean(self.env.cfg.gain_range))])


def holdout_episodes(n_episodes: int) -> np.ndarray:
    """Episodes with index % 10 == 0, the factual holdout of the training run."""
    return np.flatnonzero(np.arange(n_episodes) % 10 == 0)


def sample_alt_actions(factual_actions: np.ndarray, seed: int = SEED) -> np.ndarray:
    """The frozen alt-action scheme: ``(E, 3, 2)`` for ``E`` holdout episodes.

    Row ``e`` holds, for holdout episode ``e`` in ascending episode index, two
    actions drawn uniformly from ``[-1, 1]^2`` with ``default_rng(seed)``
    (episode-major), followed by the negated factual action.
    """
    factual_actions = np.asarray(factual_actions, dtype=np.float64)
    rng = np.random.default_rng(seed)
    uniform = rng.uniform(-1.0, 1.0, size=(len(factual_actions), UNIFORM_ACTIONS_PER_EPISODE, factual_actions.shape[1]))
    return np.concatenate([uniform, -factual_actions[:, None, :]], axis=1)


def rms_px(error: np.ndarray, frame_size: int) -> dict:
    """RMS error per axis and pooled over both axes, in pixels."""
    per_axis = np.sqrt((error ** 2).mean(axis=0)) * frame_size
    pooled = float(np.sqrt((error ** 2).mean()) * frame_size)
    return {"x": round(float(per_axis[0]), 3), "y": round(float(per_axis[1]), 3), "joint": round(pooled, 3)}


def evaluate(checkpoint: Path = CHECKPOINT, dataset_dir: Path = DATASET, output: Path = OUTPUT, seed: int = SEED) -> dict:
    """Score the correction on the holdout events and write the full result to ``output``."""
    start = time.perf_counter()
    checkpoint, dataset_dir, output = Path(checkpoint), Path(dataset_dir), Path(output)
    digest_before = sha256(checkpoint)
    predictor = load_predictor(checkpoint)
    data = load(dataset_dir)
    n = len(data)
    embeddings = np.load(dataset_dir / "embeddings_dinov2-s.npy")
    if embeddings.shape != (2 * n, predictor.frame_dim):
        raise ValueError(f"the embedding cache has shape {embeddings.shape}, expected {(2 * n, predictor.frame_dim)}")
    predictor._encoder = CachedEncoder(data.frames, data.next_frames, embeddings)

    episodes = holdout_episodes(n)
    frame_size = int(data.frames.shape[1])
    simulator = StateSpaceBoat(BoatEnv())
    mean_disturbance = simulator.mean_disturbance()
    command_speed = simulator.env.cfg.command_speed

    # Ground truth for the evaluation only.
    states = np.asarray(data.states[episodes], dtype=np.float64)
    next_states = np.asarray(data.next_states[episodes], dtype=np.float64)
    disturbances = np.asarray(data.disturbances[episodes], dtype=np.float64)
    factual_actions = np.asarray(data.actions[episodes], dtype=np.float64)
    z_t, z_next = embeddings[episodes], embeddings[n + episodes]

    # The restored snapshots must replay the logged factual steps.
    replay = np.array([simulator.outcome(s, w, a) for s, w, a in zip(states, disturbances, factual_actions)])
    replay_max_abs_diff = float(np.abs(replay - next_states).max())
    if replay_max_abs_diff > 1e-12:
        raise AssertionError(f"restoring the logged state and disturbance does not replay the factual step (max diff {replay_max_abs_diff})")
    # The cached embeddings must be the features the checkpoint was selected on.
    holdout_loss_recomputed = float(((predictor.mu(z_t, factual_actions) - z_next) ** 2).mean())

    # No state labels: the correction works from frames and the factual action only.
    transitions = [
        Transition(
            frames=np.asarray(data.frames[episode], dtype=np.uint8)[None],
            action=np.asarray(data.actions[episode], dtype=np.float32),
            next_frame=np.asarray(data.next_frames[episode], dtype=np.uint8),
        )
        for episode in episodes
    ]
    alt = sample_alt_actions(factual_actions, seed)
    n_uniform = UNIFORM_ACTIONS_PER_EPISODE
    n_holdout = len(episodes)
    uniform = np.concatenate([alt[:, k] for k in range(n_uniform)])
    uniform_rows = np.tile(np.arange(n_holdout), n_uniform)
    buckets = {
        "uniform": (uniform_rows, uniform),
        "negated": (np.arange(n_holdout), alt[:, n_uniform]),
        "gate": (np.concatenate([uniform_rows, np.arange(n_holdout)]), np.concatenate([uniform, alt[:, n_uniform]])),
        "calibration": (np.arange(n_holdout), factual_actions),
    }

    metrics, scores, outcomes, oracles = {}, {}, {}, {}
    for name, (rows, actions) in buckets.items():
        outcomes[name] = np.array([simulator.outcome(states[r], disturbances[r], a) for r, a in zip(rows, actions)])
        # The oracle predictor without the outcome: the simulator with the disturbance replaced by its mean.
        oracles[name] = np.array([simulator.outcome(states[r], mean_disturbance, a) for r, a in zip(rows, actions)])
        bucket_transitions = [transitions[r] for r in rows]
        metrics[name], scores[name] = {}, {}
        for mode in MODES:
            metrics[name][mode] = counterfactual_r2(
                predictor, bucket_transitions, actions, outcomes[name], mode=mode, oracle=oracles[name], seed=seed
            )
            scores[name][mode] = score_events(
                predictor, bucket_transitions, actions, outcomes[name], mode=mode, oracle=oracles[name], seed=seed
            )

    gate_rows, gate_actions = buckets["gate"]
    gate, gate_feature = scores["gate"]["readout"], scores["gate"]["feature"]
    estimates = gate["estimates"]
    y = outcomes["gate"]
    true_contrast = y - next_states[gate_rows]
    calibration_error = scores["calibration"]["readout"]["estimates"]["counterfactual"] - outcomes["calibration"]
    decomposition_error = {
        "readout_floor_pi_of_outcome_frame": estimates["factual_copying"] - next_states[gate_rows],
        "calibration_eq7": calibration_error,
        "action_contrast_model": gate["contrast"] - true_contrast,
        "action_contrast_exact_dynamics": true_contrast - command_speed * (gate_actions - factual_actions[gate_rows]),
        "eq7": estimates["counterfactual"] - y,
        "eq6_through_pi": gate_feature["estimates"]["counterfactual"] - y,
        "no_outcome_predictor": estimates["no_outcome_predictor"] - y,
        "factual_copying": estimates["factual_copying"] - y,
        "oracle_without_outcome": oracles["gate"] - y,
    }
    decomposition = {name: rms_px(error, frame_size) for name, error in decomposition_error.items()}
    decomposition["action_contrast_exact_dynamics"]["max_abs"] = round(
        float(np.abs(decomposition_error["action_contrast_exact_dynamics"]).max() * frame_size), 6
    )

    gate_metrics = metrics["gate"]["readout"]
    checks = {
        "ship_blocking": {
            "eq7_joint_r2_ge_0.70": bool(gate_metrics["counterfactual"] >= CRITERIA["ship_blocking"]["eq7_joint_r2_min"]),
            "counterfactual_beats_no_outcome_predictor_in_squared_error": bool(
                gate["squared_error"]["counterfactual"] < gate["squared_error"]["no_outcome_predictor"]
            ),
            "shuffled_outcomes_r2_le_0": bool(gate_metrics["shuffled_outcomes"] <= CRITERIA["ship_blocking"]["shuffled_outcomes_r2_max"]),
            "no_counterfactual_information_in_training_or_selection": "guarded by the test suite, see pytest",
        },
        "target": {
            "eq7_joint_r2_ge_0.85": bool(gate_metrics["counterfactual"] >= CRITERIA["target"]["eq7_joint_r2_min"]),
            "calibration_error_le_2_px": bool(
                max(decomposition["calibration_eq7"]["x"], decomposition["calibration_eq7"]["y"])
                <= CRITERIA["target"]["calibration_error_px_max"]
            ),
        },
        "stretch": {
            "eq7_joint_r2_ge_0.95": bool(gate_metrics["counterfactual"] >= CRITERIA["stretch"]["eq7_joint_r2_min"]),
            "relative_risk_le_0.05": bool(gate_metrics["relative_risk"] <= CRITERIA["stretch"]["relative_risk_max"]),
        },
    }

    digest_after = sha256(checkpoint)
    result = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256_before": digest_before,
        "checkpoint_sha256_after": digest_after,
        "checkpoint_unchanged": digest_before == digest_after,
        "factual_holdout_loss_stored": predictor.factual_holdout_loss,
        "factual_holdout_loss_recomputed": holdout_loss_recomputed,
        "dataset": str(dataset_dir),
        "n_episodes": int(n),
        "holdout_rule": "index % 10 == 0",
        "n_holdout_episodes": int(n_holdout),
        "factual_replay_max_abs_diff": replay_max_abs_diff,
        "alt_action_scheme": {
            "seed": seed,
            "uniform_actions_per_episode": n_uniform,
            "uniform_sampler": "numpy default_rng(seed).uniform(-1, 1, size=(holdout episodes, 2, 2)), episode-major",
            "third_action": "the negated factual action -a",
            "calibration_action": "the factual action a",
        },
        "mean_disturbance": mean_disturbance.tolist(),
        "sample_mean_disturbance_holdout": np.mean(disturbances, axis=0).round(5).tolist(),
        "n_shuffles": 20,
        "modes": {"readout": "eq. 7 (primary)", "feature": "eq. 6 read out through pi (secondary)"},
        "metrics": metrics,
        "squared_error_px2": {
            name: {mode: {k: round(v * frame_size**2, 1) for k, v in scores[name][mode]["squared_error"].items()} for mode in MODES}
            for name in buckets
        },
        "shuffled_r2_range": {
            name: {
                mode: [round(min(scores[name][mode]["shuffled_r2"]), 6), round(max(scores[name][mode]["shuffled_r2"]), 6)]
                for mode in MODES
            }
            for name in buckets
        },
        "decomposition_gate_px": decomposition,
        "checks": checks,
        "criteria": CRITERIA,
        "output": str(output),
        "elapsed_s": round(time.perf_counter() - start, 1),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def rmse_px(squared_error_px2: float, n_events: int) -> float:
    """Pooled RMS error in px from a sum of squared errors over ``n_events`` events and two axes."""
    return (squared_error_px2 / (2 * n_events)) ** 0.5


def print_report(result: dict) -> None:
    """The evaluation tables, as markdown."""
    print(f"\ncheckpoint {result['checkpoint']}")
    print(f"sha256 {result['checkpoint_sha256_before']} (unchanged after the run: {result['checkpoint_unchanged']})")
    print(f"factual holdout loss: stored {result['factual_holdout_loss_stored']:.10f}, recomputed on the cache {result['factual_holdout_loss_recomputed']:.10f}")
    print(f"factual replay of the 200 holdout steps, max abs diff {result['factual_replay_max_abs_diff']}")
    print("\neval table (R2 pooled over events and coordinates; RMSE in px, pooled over both axes)")
    print(f"{'bucket':<12} {'n':>4}  {'eq7 R2':>8}  {'eq6->pi R2':>10}  {'no-outcome R2':>13}  {'factual-copy R2':>15}  {'shuffled R2':>11}  {'relative risk':>13}  {'eq7 RMSE':>8}  {'eq6->pi RMSE':>12}")
    for name, modes in result["metrics"].items():
        eq7, eq6 = modes["readout"], modes["feature"]
        px = result["squared_error_px2"][name]
        print(
            f"{name:<12} {eq7['n_events']:>4}  {eq7['counterfactual']:>8.4f}  {eq6['counterfactual']:>10.4f}  "
            f"{eq7['no_outcome_predictor']:>13.4f}  {eq7['factual_copying']:>15.4f}  {eq7['shuffled_outcomes']:>11.4f}  "
            f"{eq7['relative_risk']:>13.4f}  {rmse_px(px['readout']['counterfactual'], eq7['n_events']):>8.2f}  "
            f"{rmse_px(px['feature']['counterfactual'], eq7['n_events']):>12.2f}"
        )
    print("\nerror decomposition, gate bucket (RMS error in px per axis)")
    print(f"{'quantity':<34} {'x':>8}  {'y':>8}  {'joint':>8}")
    for name, values in result["decomposition_gate_px"].items():
        print(f"{name:<34} {values['x']:>8.2f}  {values['y']:>8.2f}  {values['joint']:>8.2f}")
    print("\ncriteria")
    for group, checks in result["checks"].items():
        for name, passed in checks.items():
            print(f"{group:<13} {name:<62} {passed}")
    print(f"\nelapsed {result['elapsed_s']} s; full result in {result['output']}")


def main() -> None:
    checkpoint = Path(sys.argv[1]) if len(sys.argv) > 1 else CHECKPOINT
    print_report(evaluate(checkpoint))


if __name__ == "__main__":
    main()
