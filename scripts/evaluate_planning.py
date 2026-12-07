"""Task 5: hindsight planning against its no-outcome and shuffled-outcome baselines.

Evaluation only. The checkpoint is read and never written; nothing is trained,
selected or refit. The planning search uses counterfactual predictions, which
is its job; no counterfactual outcome enters the model.

Protocol, frozen in the commit that adds this file, before any scoring run:

- Events: the 200 factual holdout episodes (index % 10 == 0) of
  data/boat_n2000_seed0, two goals each: 400 planning events. Event ``2 * e + j``
  belongs to holdout episode ``e``, in ascending episode index, and is goal ``j``.
- Goals: goal ``j`` of episode ``e`` is the true outcome of an action ``g'`` drawn
  uniformly from the action space [-1, 1]^2 with numpy's ``default_rng(0)``,
  episode-major (shape ``(episodes, 2, 2)``), stepped from the episode's source
  state under its realized disturbance. Every goal is exactly reachable, so the
  comparison measures aiming alone.
- Planners, with the same cross-entropy budget of 3 iterations x 64 samples and
  the same candidates (the seed of a search is derived from the goal and the
  factual action):
    hindsight         eq. 7: ``hindsight.hindsight_plan`` on the factual transition;
    no_outcome        ``pi(mu(z_t, a))``, the world model without the outcome;
    shuffled_outcome  eq. 7 on the transition whose outcome frame is the outcome
                      frame of another holdout episode; 5 re-pairings drawn with
                      ``hindsight.metrics._re_pairings(200, 5, 0)``, one outcome
                      frame per episode, so no event keeps its own outcome.
- Ground truth: the simulator in state space, as in
  scripts/evaluate_counterfactual.py. The distance of an event is
  ``||outcome(action) - goal||_2`` in pixels, 224 px per unit; a success at a
  tolerance is a distance of at most that many pixels.
- Anchors: the optimal action ``g'`` (0 px by construction) and the
  mean-dynamics aim ``clip((goal - s_t) / (command_speed * mean gain), -1, 1)``,
  the action that reaches the goal under the mean disturbance; its error is the
  realized current wherever it is not clipped.
- Criteria, on the 400 events; the improvement is ``1 - mean(hindsight) / mean(no_outcome)``
  of the true distance in px:
    ship-blocking  hindsight mean and median below the no-outcome baseline;
                   improvement >= 0.20;
                   shuffled-outcome mean >= 0.9 x no-outcome mean;
                   checkpoint sha256 unchanged;
                   no counterfactual information in training or selection.
    target         improvement >= 0.35; success at 5 px >= 2 x the baseline's.
    stretch        improvement >= 0.60; success at 10 px >= 0.40.
- Budget: 30 minutes. The cost of one run is timed before planning; when the
  projection exceeds the cap, the fixed subset of 100 events,
  ``sort(default_rng(0).choice(400, 100, replace=False))``, is planned instead
  and the output says so.

The strategist's forecast, recorded before the run: improvement of 45 to 55 %,
success at 5 px near 13 % against 3 %.

The ``disturbances`` array is read here, for the goals and the ground truth only.

Usage:
    .venv/bin/python scripts/evaluate_planning.py [checkpoint]
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(root / "data" / "hf_cache"))

from hindsight import hindsight_plan  # noqa: E402
from hindsight.dataset import load  # noqa: E402
from hindsight.envs.boat import BoatConfig, BoatEnv  # noqa: E402
from hindsight.metrics import _re_pairings  # noqa: E402
from hindsight.planning import counterfactual_states, cross_entropy_search, search_seed  # noqa: E402
from hindsight.predictor import Transition, load_predictor  # noqa: E402

CHECKPOINT = root / "data" / "checkpoints" / "boat_n2000_seed0_k1" / "best.pt"
DATASET = root / "data" / "boat_n2000_seed0"
OUTPUT = root / "data" / "logs" / "evaluate_planning.json"
SEED = 0
GOALS_PER_EPISODE = 2
N_ITERS, N_CANDIDATES = 3, 64
N_SHUFFLES, SHUFFLE_SEED = 5, 0
TOLERANCES_PX = (5, 10)
CAP_MINUTES = 30
SUBSET_SIZE, SUBSET_SEED = 100, 0
TIMING_MARGIN = 1.25  # the projection allows this multiple of the timed cost
PLANNERS = ("hindsight", "no_outcome", "shuffled_outcome")
BUCKETS = ("all", "goal_1", "goal_2")
ANCHORS = ("optimal_action", "mean_dynamics_aim")
CRITERIA = {  # frozen before the first run
    "ship_blocking": {"mean_improvement_min": 0.20, "shuffled_mean_ratio_min": 0.90},
    "target": {"mean_improvement_min": 0.35, "success_5px_ratio_min": 2.0},
    "stretch": {"mean_improvement_min": 0.60, "success_10px_min": 0.40},
}
FORECAST = {  # the strategist's, recorded before the run
    "mean_improvement": [0.45, 0.55],
    "success_5px": {"hindsight": 0.13, "no_outcome": 0.03},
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


def sample_goal_actions(n_episodes: int, seed: int = SEED) -> np.ndarray:
    """The frozen goal scheme: ``(E, 2, 2)`` actions ``g'`` for ``E`` holdout episodes.

    Row ``e`` holds, for holdout episode ``e`` in ascending episode index, two
    actions drawn uniformly from ``[-1, 1]^2`` with ``default_rng(seed)``,
    episode-major.
    """
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.0, 1.0, size=(n_episodes, GOALS_PER_EPISODE, 2))


def shuffled_transitions(transitions: "list[Transition]", n_shuffles: int = N_SHUFFLES, seed: int = SHUFFLE_SEED) -> list[list[Transition]]:
    """``n_shuffles`` re-pairings of the outcome frames: ``[k][e]`` is transition ``e`` with another transition's outcome frame.

    The re-pairings come from ``hindsight.metrics._re_pairings``: each gives
    every transition the outcome frame of another one.
    """
    pairings = _re_pairings(len(transitions), n_shuffles, seed)
    return [
        [
            Transition(frames=transition.frames, action=transition.action, next_frame=transitions[donor].next_frame)
            for transition, donor in zip(transitions, pairing)
        ]
        for pairing in pairings
    ]


def plan_without_outcome(predictor, transition: Transition, goal: np.ndarray, n_iters: int = N_ITERS, n_candidates: int = N_CANDIDATES):
    """The planner without the outcome: the same search over the same candidates, scoring ``pi(mu(z_t, a))``.

    Returns the action and the search's score, the squared distance to the goal
    in state units.
    """
    z_t = predictor.encode(np.ascontiguousarray(np.asarray(transition.frames)[-1:]))[0]

    def score(candidates):
        states = predictor.readout(predictor.mu(np.tile(z_t, (len(candidates), 1)), candidates))
        return ((states - goal) ** 2).sum(axis=1)

    return cross_entropy_search(score, len(transition.action), n_iters, n_candidates, search_seed(goal, transition.action))


def believed_sq_distance(predictor, transition: Transition, goal: np.ndarray, action: np.ndarray) -> float:
    """The hindsight planner's own squared distance of its action to the goal, by eq. 7, in state units."""
    estimate = counterfactual_states(predictor, transition, action[None])[0]
    return float(((estimate - goal) ** 2).sum())


def inference_seconds(predictor, repeats: int = 3) -> float:
    """Seconds of the predictor calls of one planning run: three batches of candidates and the final action."""
    z = np.zeros((N_CANDIDATES, predictor.frame_dim), dtype=np.float32)
    a = np.zeros((N_CANDIDATES, predictor.action_dim), dtype=np.float32)
    predictor.readout(predictor.mu(z, a))  # warm up
    start = time.perf_counter()
    for _ in range(repeats):
        for _ in range(N_ITERS):
            predictor.readout(predictor.mu(z, a))
        predictor.readout(predictor.mu(z[:1], a[:1]))
    return (time.perf_counter() - start) / repeats


def choose_events(n_events: int, seconds_per_run: float, cap_seconds: float) -> tuple[np.ndarray, dict]:
    """The events to plan: all of them when the projection fits the cap, otherwise the fixed subset.

    Every event is planned ``2 + N_SHUFFLES`` times; the projection allows
    ``TIMING_MARGIN`` times the timed cost of one run. The subset is the frozen
    ``SUBSET_SIZE`` events drawn with ``default_rng(SUBSET_SEED)``.
    """
    runs = n_events * (2 + N_SHUFFLES)
    projected_s = runs * seconds_per_run * TIMING_MARGIN
    timing = {"seconds_per_run": round(seconds_per_run, 4), "runs_projected": runs, "projected_s": round(projected_s, 1), "cap_s": cap_seconds}
    if projected_s <= cap_seconds or n_events <= SUBSET_SIZE:
        return np.arange(n_events), {**timing, "subset_used": False, "subset_size": 0}
    subset = np.sort(np.random.default_rng(SUBSET_SEED).choice(n_events, SUBSET_SIZE, replace=False))
    return subset, {**timing, "subset_used": True, "subset_size": int(len(subset))}


def summarize(distances_px: np.ndarray, believed_px: np.ndarray | None = None) -> dict:
    """Distance to the goal in px: count, mean, median, RMS, maximum and success at the tolerances."""
    distances = np.asarray(distances_px, dtype=np.float64).reshape(-1)
    summary = {
        "n": int(len(distances)),
        "mean_px": round(float(distances.mean()), 3),
        "median_px": round(float(np.median(distances)), 3),
        "rms_px": round(float(np.sqrt((distances ** 2).mean())), 3),
        "max_px": round(float(distances.max()), 3),
        "success": {str(t): round(float((distances <= t).mean()), 4) for t in TOLERANCES_PX},
    }
    if believed_px is not None:
        summary["believed_mean_px"] = round(float(np.mean(believed_px)), 3)
    return summary


def protocol_commit() -> str | None:
    """The commit the script runs at, for the record; ``None`` outside a git checkout."""
    done = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else None


def evaluate(
    checkpoint: Path = CHECKPOINT,
    dataset_dir: Path = DATASET,
    output: Path = OUTPUT,
    max_minutes: float = CAP_MINUTES,
    seed: int = SEED,
) -> dict:
    """Plan every event with every planner, score the actions in the simulator and write the result to ``output``."""
    start = time.perf_counter()
    cap_seconds = 60.0 * max_minutes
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
    # The simulator is the env the dataset was collected with.
    config = dict(data.meta["config"])
    config["gain_range"] = tuple(config["gain_range"])  # a list after the round trip through JSON
    simulator = StateSpaceBoat(BoatEnv(BoatConfig(**config)))

    # Ground truth for the evaluation only.
    states = np.asarray(data.states[episodes], dtype=np.float64)
    disturbances = np.asarray(data.disturbances[episodes], dtype=np.float64)
    factual_actions = np.asarray(data.actions[episodes], dtype=np.float64)
    next_states = np.asarray(data.next_states[episodes], dtype=np.float64)

    # The restored snapshots must replay the logged factual steps.
    replay = np.array([simulator.outcome(s, w, a) for s, w, a in zip(states, disturbances, factual_actions)])
    replay_max_abs_diff = float(np.abs(replay - next_states).max())
    if replay_max_abs_diff > 1e-12:
        raise AssertionError(f"restoring the logged state and disturbance does not replay the factual step (max diff {replay_max_abs_diff})")
    # The cached embeddings must be the features the checkpoint was selected on.
    holdout_loss_recomputed = float(((predictor.mu(embeddings[episodes], factual_actions) - embeddings[n + episodes]) ** 2).mean())

    # No state labels: the planners work from frames and the factual action only.
    transitions = [
        Transition(
            frames=np.asarray(data.frames[episode], dtype=np.uint8)[None],
            action=np.asarray(data.actions[episode], dtype=np.float32),
            next_frame=np.asarray(data.next_frames[episode], dtype=np.uint8),
        )
        for episode in episodes
    ]
    n_holdout = len(episodes)
    goal_actions = sample_goal_actions(n_holdout, seed)
    g_prime = goal_actions.reshape(-1, 2)
    rows = np.repeat(np.arange(n_holdout), GOALS_PER_EPISODE)  # the holdout episode of every event
    goal_index = np.tile(np.arange(GOALS_PER_EPISODE), n_holdout)
    goals = np.array([simulator.outcome(states[r], disturbances[r], g) for r, g in zip(rows, g_prime)])
    n_events = len(rows)

    # Anchors. The mean-dynamics aim reaches the goal when the disturbance is its mean.
    command_reach = simulator.env.cfg.command_speed * simulator.mean_disturbance()[2]
    aim = np.clip((goals - states[rows]) / command_reach, -1.0, 1.0)
    anchor_actions = {"optimal_action": g_prime, "mean_dynamics_aim": aim}

    def true_distances(actions: np.ndarray) -> np.ndarray:
        outcomes = np.array([simulator.outcome(states[r], disturbances[r], a) for r, a in zip(rows, actions)])
        return np.linalg.norm(outcomes - goals, axis=1) * frame_size

    anchor_distances = {name: true_distances(actions) for name, actions in anchor_actions.items()}
    optimal_max_px = float(anchor_distances["optimal_action"].max())
    if optimal_max_px > 1e-9:
        raise AssertionError(f"the optimal action does not reach its goal (max distance {optimal_max_px} px)")

    seconds_per_run = inference_seconds(predictor)
    selected, timing = choose_events(n_events, seconds_per_run, cap_seconds)

    # Every event is planned by hindsight, without the outcome, and by hindsight on each re-pairing of the outcome frames.
    re_pairings = _re_pairings(n_holdout, N_SHUFFLES, SHUFFLE_SEED)
    donor_frames = [
        [np.asarray(data.next_frames[episodes[donor]], dtype=np.uint8) for donor in pairing] for pairing in re_pairings
    ]
    shape = {"shuffled_outcome": (N_SHUFFLES, n_events)}
    distances = {name: np.full(shape.get(name, (1, n_events)), np.nan) for name in PLANNERS}
    believed = {name: np.full_like(distances[name], np.nan) for name in PLANNERS}
    for event in selected:
        if time.perf_counter() - start > cap_seconds:
            raise RuntimeError(f"the planning evaluation exceeded its cap of {max_minutes} minutes")
        row = rows[event]
        transition, goal = transitions[row], goals[event]

        def record(name: str, k: int, used: Transition, action: np.ndarray, believed_sq: float) -> None:
            outcome = simulator.outcome(states[row], disturbances[row], action)
            distances[name][k, event] = float(np.linalg.norm(outcome - goal)) * frame_size
            believed[name][k, event] = believed_sq ** 0.5 * frame_size

        action = hindsight_plan(predictor, transition, goal, n_iters=N_ITERS, n_candidates=N_CANDIDATES)
        record("hindsight", 0, transition, action, believed_sq_distance(predictor, transition, goal, action))
        action, squared = plan_without_outcome(predictor, transition, goal)
        record("no_outcome", 0, transition, action, squared)
        for k in range(N_SHUFFLES):
            shuffled = Transition(frames=transition.frames, action=transition.action, next_frame=donor_frames[k][row])
            action = hindsight_plan(predictor, shuffled, goal, n_iters=N_ITERS, n_candidates=N_CANDIDATES)
            record("shuffled_outcome", k, shuffled, action, believed_sq_distance(predictor, shuffled, goal, action))

    planned = {name: values[:, selected] for name, values in distances.items()}
    believed_planned = {name: values[:, selected] for name, values in believed.items()}
    anchor_planned = {name: values[selected] for name, values in anchor_distances.items()}
    goals_planned = goal_index[selected]

    table = {}
    for bucket in BUCKETS:
        mask = np.ones(len(selected), dtype=bool) if bucket == "all" else goals_planned == int(bucket[-1]) - 1
        table[bucket] = {}
        for name in PLANNERS:
            table[bucket][name] = summarize(planned[name][:, mask], believed_planned[name][:, mask])
        table[bucket]["shuffled_outcome"]["per_shuffle"] = [summarize(row[mask]) for row in planned["shuffled_outcome"]]
        for name in ANCHORS:
            table[bucket][name] = summarize(anchor_planned[name][mask])

    hindsight_row, baseline_row, shuffled_row = (table["all"][name] for name in PLANNERS)
    improvement = {
        "mean_distance": round(1.0 - hindsight_row["mean_px"] / baseline_row["mean_px"], 4),
        "median_distance": round(1.0 - hindsight_row["median_px"] / baseline_row["median_px"], 4),
    }
    ship, target, stretch = (CRITERIA[name] for name in CRITERIA)
    digest_after = sha256(checkpoint)
    checks = {
        "ship_blocking": {
            "hindsight_mean_below_no_outcome_mean": bool(hindsight_row["mean_px"] < baseline_row["mean_px"]),
            "hindsight_median_below_no_outcome_median": bool(hindsight_row["median_px"] < baseline_row["median_px"]),
            "mean_distance_improvement_ge_0.20": bool(improvement["mean_distance"] >= ship["mean_improvement_min"]),
            "shuffled_mean_ge_0.9_times_no_outcome_mean": bool(shuffled_row["mean_px"] >= ship["shuffled_mean_ratio_min"] * baseline_row["mean_px"]),
            "checkpoint_sha256_unchanged": bool(digest_before == digest_after),
            "no_counterfactual_information_in_training_or_selection": "guarded by the test suite, see pytest",
        },
        "target": {
            "mean_distance_improvement_ge_0.35": bool(improvement["mean_distance"] >= target["mean_improvement_min"]),
            "success_5px_ge_2_times_no_outcome": bool(hindsight_row["success"]["5"] >= target["success_5px_ratio_min"] * baseline_row["success"]["5"]),
        },
        "stretch": {
            "mean_distance_improvement_ge_0.60": bool(improvement["mean_distance"] >= stretch["mean_improvement_min"]),
            "success_10px_ge_0.40": bool(hindsight_row["success"]["10"] >= stretch["success_10px_min"]),
        },
    }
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
        "protocol_commit": protocol_commit(),
        "protocol": {
            "seed": seed,
            "n_events": int(n_events),
            "event_order": "event 2 * e + j is goal j of holdout episode e, in ascending episode index",
            "goal_sampler": "numpy default_rng(seed).uniform(-1, 1, size=(holdout episodes, 2, 2)), episode-major; the goal is the true outcome of the action under the episode's realized disturbance",
            "n_iters": N_ITERS,
            "n_candidates": N_CANDIDATES,
            "candidate_seed": "hindsight.planning.search_seed(goal, factual action), the same for every planner of an event",
            "planners": {
                "hindsight": "eq. 7, hindsight.hindsight_plan on the factual transition",
                "no_outcome": "pi(mu(z_t, a)): the same search, scoring the world model without the outcome",
                "shuffled_outcome": "eq. 7 on the transition with the outcome frame of another holdout episode",
            },
            "n_shuffles": N_SHUFFLES,
            "shuffle_seed": SHUFFLE_SEED,
            "distance": "||true outcome of the action - goal||_2 in px, 224 px per unit; success: distance <= tolerance",
            "tolerances_px": list(TOLERANCES_PX),
            "anchors": {
                "optimal_action": "g', the action the goal was made from",
                "mean_dynamics_aim": "clip((goal - s_t) / (command_speed * mean gain), -1, 1); error = current where unclipped",
            },
            "criteria": CRITERIA,
            "cap_minutes": max_minutes,
            "subset": {"size": SUBSET_SIZE, "seed": SUBSET_SEED, "rule": "sort(default_rng(seed).choice(n_events, size, replace=False))"},
        },
        "timing": {**timing, "elapsed_s": round(time.perf_counter() - start, 1)},
        "events_planned": {"n_total": int(n_events), "n": int(len(selected)), "indices": selected.tolist()},
        "anchors_px": {
            "optimal_action_max_px": optimal_max_px,
            "mean_dynamics_aim_unclipped_fraction": round(float(np.mean(np.abs((goals - states[rows]) / command_reach) <= 1.0)), 4),
            "realized_current_rms_px": round(float(np.sqrt((disturbances[:, :2] ** 2).sum(axis=1).mean()) * frame_size), 3),
        },
        "improvement": improvement,
        "forecast": FORECAST,
        "table": table,
        "distances_px": {
            **{name: np.round(values, 4).tolist() for name, values in planned.items()},
            **{name: np.round(values, 4).tolist() for name, values in anchor_planned.items()},
        },
        "checks": checks,
        "output": str(output),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def print_report(result: dict) -> None:
    """The planning tables, as markdown."""
    planned = result["events_planned"]
    timing = result["timing"]
    print(f"\ncheckpoint {result['checkpoint']}")
    print(f"sha256 {result['checkpoint_sha256_before']} (unchanged after the run: {result['checkpoint_unchanged']})")
    print(f"factual holdout loss: stored {result['factual_holdout_loss_stored']:.10f}, recomputed on the cache {result['factual_holdout_loss_recomputed']:.10f}")
    print(f"factual replay of the {result['n_holdout_episodes']} holdout steps, max abs diff {result['factual_replay_max_abs_diff']}")
    print(f"\nevents planned: {planned['n']} of {planned['n_total']} ({timing['seconds_per_run'] * 1e3:.0f} ms per run, "
          f"projection {timing['projected_s']:.0f} s for {timing['runs_projected']} runs, cap {timing['cap_s']:.0f} s"
          f"{'; FIXED SUBSET used, the projection exceeded the cap' if timing['subset_used'] else ''})")
    print(f"protocol commit {result['protocol_commit']}; elapsed {timing['elapsed_s']} s")
    for bucket in BUCKETS:
        table = result["table"][bucket]
        print(f"\nplanning table, bucket {bucket}: true distance to the goal in px")
        print(f"{'planner':<34} {'n':>5}  {'mean px':>8}  {'median px':>9}  {'success <=5 px':>13}  {'success <=10 px':>14}  {'believed mean px':>16}")
        for name in PLANNERS + ANCHORS:
            row = table[name]
            believed = f"{row['believed_mean_px']:>16.2f}" if "believed_mean_px" in row else f"{'-':>16}"
            print(f"{name:<34} {row['n']:>5}  {row['mean_px']:>8.2f}  {row['median_px']:>9.2f}  "
                  f"{row['success']['5']:>13.3f}  {row['success']['10']:>14.3f}  {believed}")
        for k, row in enumerate(table["shuffled_outcome"]["per_shuffle"]):
            print(f"{'  shuffle ' + str(k):<34} {row['n']:>5}  {row['mean_px']:>8.2f}  {row['median_px']:>9.2f}  "
                  f"{row['success']['5']:>13.3f}  {row['success']['10']:>14.3f}  {'-':>16}")
    improvement = result["improvement"]
    print(f"\nimprovement of hindsight over no_outcome (all events): mean distance {improvement['mean_distance']:+.1%}, "
          f"median distance {improvement['median_distance']:+.1%}")
    anchors = result["anchors_px"]
    print(f"anchors: the optimal action is at most {anchors['optimal_action_max_px']:.3g} px from its goal; the mean-dynamics aim is "
          f"unclipped for {anchors['mean_dynamics_aim_unclipped_fraction']:.1%} of the events, where its error is the current "
          f"(RMS norm of the realized current on these episodes: {anchors['realized_current_rms_px']:.2f} px)")
    print("\ncriteria")
    for group, checks in result["checks"].items():
        for name, passed in checks.items():
            print(f"{group:<13} {name:<58} {passed}")
    forecast = result["forecast"]
    print(f"\nforecast: improvement {forecast['mean_improvement'][0]:.0%} to {forecast['mean_improvement'][1]:.0%}, "
          f"success at 5 px {forecast['success_5px']['hindsight']:.0%} against {forecast['success_5px']['no_outcome']:.0%}")
    print(f"full result in {result['output']}")


def main() -> None:
    checkpoint = Path(sys.argv[1]) if len(sys.argv) > 1 else CHECKPOINT
    print_report(evaluate(checkpoint))


if __name__ == "__main__":
    main()
