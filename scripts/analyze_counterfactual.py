"""Task 5 (stretch-goal sprint), steps 1, 2 and 4: where the eq. 7 error lives.

Evaluation only, like ``scripts/evaluate_counterfactual.py``: the checkpoint is
read and never written, nothing is selected or refit, and no counterfactual
outcome feeds back into a model. The events are the frozen Task 4 events,
rebuilt with the same functions and checked against the stored result before
anything else is computed.

- Step 1, per-event error: scheme, episode, source position, action magnitude,
  contrast magnitude, disturbance, frame border and landmarks. The ten worst
  events and the share of the squared error they carry.
- Step 2, the eq. 6 -> eq. 7 gap: Jacobians of the readout on and off the
  manifold of real frames, the estimates linearised at those points, linear
  decoders fitted on the same factual frames (a diagnostic, not a candidate),
  the rank of the position information in the encoder coordinates, the readout
  on the midpoint of two frames, and, when ``scripts/probe_blur_embedding.py``
  has run, the readout on the mean embedding over the current's range.
- Step 4, relative risk: by contrast magnitude, the gain from the true contrast
  to the model's, bootstrap confidence intervals at 400 and 600 events, and a
  sensitivity run over the size of the alternative actions (the frozen scheme
  itself is not changed).

Usage:
    .venv/bin/python scripts/analyze_counterfactual.py [checkpoint] [reference json]
"""
from __future__ import annotations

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

from hindsight.dataset import load  # noqa: E402
from hindsight.envs.boat import BOAT_RADIUS, BUOY_RADIUS, BUOYS, BoatEnv  # noqa: E402
from hindsight.metrics import score_events  # noqa: E402
from hindsight.predictor import Transition, load_predictor  # noqa: E402

CHECKPOINT = evaluation.CHECKPOINT
DATASET = evaluation.DATASET
REFERENCE = ROOT / "data" / "logs" / "evaluate_counterfactual.json"
OUTPUT = ROOT / "data" / "logs" / "analyze_counterfactual.json"
SEED = evaluation.SEED
MODES = evaluation.MODES
N_BOOTSTRAP = 10_000
CONTRAST_SCALES = (0.25, 0.5, 0.75, 1.0)  # alternative actions scaled by this factor; 1.0 is the frozen uniform bucket
COMPONENT_COUNTS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 384)
DOCK = (0.0, 0.05, 0.40, 0.60)  # x0, x1, y0, y1 of the dock in the unit square


def rms(values) -> float:
    """Root mean square over every entry, without rounding."""
    values = np.asarray(values, dtype=np.float64)
    return float(np.sqrt((values ** 2).mean()))


def norm_of_rows(vectors) -> float:
    """RMS over rows of the Euclidean norm of each row."""
    vectors = np.asarray(vectors, dtype=np.float64)
    return float(np.sqrt(np.mean(np.sum(vectors ** 2, axis=1))))


def per_axis_px(error, frame_size: int) -> list[float]:
    """RMS error per axis in px, unrounded."""
    error = np.asarray(error, dtype=np.float64)
    return (np.sqrt((error ** 2).mean(axis=0)) * frame_size).tolist()


def spearman(x, y) -> float:
    """Rank correlation of two samples."""
    rank_x, rank_y = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rank_x, rank_y)[0, 1])


def linear_fit(X, Y):
    """Least squares ``Y ~ 1 + X``. Returns the fitted values, the coefficients and the pooled R2."""
    design = np.column_stack([np.ones(len(X)), np.asarray(X, dtype=np.float64)])
    coefficients, *_ = np.linalg.lstsq(design, np.asarray(Y, dtype=np.float64), rcond=None)
    fitted = design @ coefficients
    total = ((Y - Y.mean(axis=0)) ** 2).sum()
    return fitted, coefficients, float(1.0 - ((Y - fitted) ** 2).sum() / total)


def quantile_bins(values, n_bins: int = 5) -> np.ndarray:
    """Bin edges at quantiles; the last bin includes its upper edge."""
    values = np.asarray(values, dtype=np.float64)
    return np.unique(np.quantile(values, np.linspace(0.0, 1.0, n_bins + 1)))


def binned_table(values, squared_error, oracle_squared_error, edges, error_scale: float) -> list[dict]:
    """Per bin: the range of ``values`` in their own unit, the events, the RMS error in px, the share of the squared error and the relative risk inside the bin."""
    rows = []
    total = float(squared_error.sum())
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (values >= lo) & ((values <= hi) if hi == edges[-1] else (values < hi))
        count = int(mask.sum())
        rows.append({
            "range": [float(lo), float(hi)], "n_events": count,
            "rms_px": float(np.sqrt(squared_error[mask].sum() / max(1, 2 * count)) * error_scale),
            "share_of_squared_error": float(squared_error[mask].sum() / total),
            "relative_risk": float(squared_error[mask].sum() / max(1e-300, oracle_squared_error[mask].sum())),
        })
    return rows


def landmark_clearance(position) -> float:
    """Distance from the boat's edge to the nearest landmark edge; negative means the boat overlaps it."""
    x, y = float(position[0]), float(position[1])
    x0, x1, y0, y1 = DOCK
    dock = np.hypot(max(0.0, x0 - x, x - x1), max(0.0, y0 - y, y - y1))
    buoy = min(np.hypot(x - bx, y - by) for bx, by in BUOYS.values()) - BUOY_RADIUS
    return float(min(dock, buoy) - BOAT_RADIUS)


def border_clearance(position) -> float:
    """Distance from the boat's edge to the frame border; negative means the boat is cut off."""
    x, y = float(position[0]), float(position[1])
    return float(min(x, 1.0 - x, y, 1.0 - y) - BOAT_RADIUS)


def build_events(predictor, data, embeddings: np.ndarray, seed: int) -> dict:
    """The frozen Task 4 events: the lines of ``evaluate`` up to the scoring, with the same functions."""
    n = len(data)
    predictor._encoder = evaluation.CachedEncoder(data.frames, data.next_frames, embeddings)
    episodes = evaluation.holdout_episodes(n)
    simulator = evaluation.StateSpaceBoat(BoatEnv())
    states = np.asarray(data.states[episodes], dtype=np.float64)
    next_states = np.asarray(data.next_states[episodes], dtype=np.float64)
    disturbances = np.asarray(data.disturbances[episodes], dtype=np.float64)
    factual_actions = np.asarray(data.actions[episodes], dtype=np.float64)
    transitions = [
        Transition(
            frames=np.asarray(data.frames[episode], dtype=np.uint8)[None],
            action=np.asarray(data.actions[episode], dtype=np.float32),
            next_frame=np.asarray(data.next_frames[episode], dtype=np.uint8),
        )
        for episode in episodes
    ]
    alt = evaluation.sample_alt_actions(factual_actions, seed)
    n_uniform, n_holdout = evaluation.UNIFORM_ACTIONS_PER_EPISODE, len(episodes)
    uniform = np.concatenate([alt[:, k] for k in range(n_uniform)])
    uniform_rows = np.tile(np.arange(n_holdout), n_uniform)
    buckets = {
        "uniform": (uniform_rows, uniform),
        "negated": (np.arange(n_holdout), alt[:, n_uniform]),
        "gate": (np.concatenate([uniform_rows, np.arange(n_holdout)]), np.concatenate([uniform, alt[:, n_uniform]])),
        "calibration": (np.arange(n_holdout), factual_actions),
    }
    outcomes, oracles = {}, {}
    mean_disturbance = simulator.mean_disturbance()
    for name, (rows, actions) in buckets.items():
        outcomes[name] = np.array([simulator.outcome(states[r], disturbances[r], a) for r, a in zip(rows, actions)])
        oracles[name] = np.array([simulator.outcome(states[r], mean_disturbance, a) for r, a in zip(rows, actions)])
    return {
        "episodes": episodes, "simulator": simulator, "mean_disturbance": mean_disturbance,
        "states": states, "next_states": next_states, "disturbances": disturbances, "factual_actions": factual_actions,
        "z_t": np.asarray(embeddings[episodes], dtype=np.float64), "z_next": np.asarray(embeddings[n + episodes], dtype=np.float64),
        "transitions": transitions, "alt": alt, "buckets": buckets, "outcomes": outcomes, "oracles": oracles,
    }


def factual_split(n_episodes: int) -> tuple[np.ndarray, np.ndarray]:
    """The masks ``fit_predictor`` fits the readout with: fitting and validation episodes of the training split."""
    train = np.arange(n_episodes) % 10 != 0
    rank = np.cumsum(train) - 1
    validation = train & (rank % 10 == 9)
    return train & ~validation, validation


def split_frames(embeddings: np.ndarray, states: np.ndarray, next_states: np.ndarray, mask: np.ndarray):
    """Source and outcome frames of the episodes in ``mask``, in the order ``fit_predictor`` uses."""
    n = len(states)
    return (np.concatenate([embeddings[:n][mask], embeddings[n:][mask]]),
            np.concatenate([states[mask], next_states[mask]]))


class RidgeDecoder:
    """``z -> state`` by ridge regression on standardized embeddings, the linear counterpart of the readout.

    The penalty is a multiple of the number of fitting frames and is chosen on
    the validation frames, the same split that chooses the readout's epoch.
    """

    def __init__(self, embeddings, states, val_embeddings, val_states, penalties=10.0 ** np.arange(-4.0, 2.01, 0.25)):
        x = np.asarray(embeddings, dtype=np.float64)
        y = np.asarray(states, dtype=np.float64)
        self.x_mean, self.x_std = x.mean(axis=0), x.std(axis=0) + 1e-8
        standardized = (x - self.x_mean) / self.x_std
        self.y_mean = y.mean(axis=0)
        gram, cross = standardized.T @ standardized, standardized.T @ (y - self.y_mean)
        val_x = (np.asarray(val_embeddings, dtype=np.float64) - self.x_mean) / self.x_std
        val_y = np.asarray(val_states, dtype=np.float64)
        best = None
        for penalty in penalties:
            weights = np.linalg.solve(gram + penalty * len(x) * np.eye(gram.shape[0]), cross)
            error = float(((val_x @ weights + self.y_mean - val_y) ** 2).mean())
            if best is None or error < best[0]:
                best = (error, float(penalty), weights)
        self.validation_mse, self.penalty, self.weights = best

    def __call__(self, embeddings: np.ndarray) -> np.ndarray:
        z = np.atleast_2d(np.asarray(embeddings, dtype=np.float64))
        return ((z - self.x_mean) / self.x_std) @ self.weights + self.y_mean


class PrincipalComponentDecoder:
    """``z -> state`` by least squares on the first ``k`` standardized principal components of the fitting frames."""

    def __init__(self, k: int, x_mean, x_std, components, scores, states):
        self.k, self.x_mean, self.x_std, self.components = k, x_mean, x_std, components[:k]
        design = np.column_stack([np.ones(len(scores)), scores[:, :k]])
        self.coefficients, *_ = np.linalg.lstsq(design, np.asarray(states, dtype=np.float64), rcond=None)

    def __call__(self, embeddings: np.ndarray) -> np.ndarray:
        z = np.atleast_2d(np.asarray(embeddings, dtype=np.float64))
        return np.column_stack([np.ones(len(z)), ((z - self.x_mean) / self.x_std) @ self.components.T]) @ self.coefficients


def readout_jacobians(readout, points: np.ndarray) -> np.ndarray:
    """``dpi/dz`` at every point: ``(N, S, dim)`` in state units per embedding unit."""
    import torch

    model = readout._load()
    jacobians = np.empty((len(points), readout.output_dim, readout.input_dim), dtype=np.float64)
    for index, point in enumerate(points):
        z = torch.from_numpy(np.asarray(point, dtype=np.float32)[None]).requires_grad_(True)
        output = model((z - readout._x_mean) / readout._x_std) * readout._y_std
        for coordinate in range(readout.output_dim):
            gradient = torch.autograd.grad(output[0, coordinate], z, retain_graph=True)[0]
            jacobians[index, coordinate] = gradient.numpy()[0]
    return jacobians


def principal_angle_degrees(a: np.ndarray, b: np.ndarray) -> float:
    """Largest principal angle between the row spaces of two ``2 x dim`` matrices."""
    qa = np.linalg.qr(np.asarray(a).T)[0][:, :2]
    qb = np.linalg.qr(np.asarray(b).T)[0][:, :2]
    cosine = np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False).min(), 0.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def bootstrap_relative_risk(squared_error, oracle_squared_error, clusters, n_resamples: int, seed: int) -> dict:
    """Percentile intervals of the relative risk, resampling single events and resampling whole episodes."""
    rng = np.random.default_rng(seed)
    labels = np.unique(clusters)
    members = np.stack([np.flatnonzero(clusters == label) for label in labels])  # equally many events per episode
    result = {}
    for name in ("events", "episodes"):
        if name == "events":
            index = rng.integers(0, len(squared_error), size=(n_resamples, len(squared_error)))
        else:
            chosen = rng.integers(0, len(members), size=(n_resamples, len(members)))
            index = np.concatenate([members[chosen[:, k]] for k in range(len(members))], axis=1)
        risk = squared_error[index].sum(axis=1) / oracle_squared_error[index].sum(axis=1)
        low, high = (float(np.quantile(risk, q)) for q in (0.025, 0.975))
        result[name] = {
            "relative_risk_95": [low, high], "relative_risk_half_width": float(0.5 * (high - low)),
            "fraction_of_resamples_at_or_below_0.05": float((risk <= 0.05).mean()),
        }
    return result


def summarize(name: str, error, outcomes, oracle, frame_size: int) -> dict:
    """RMS per axis, R2 and relative risk of one estimate's ``error`` against the ``outcomes``."""
    total = float(((outcomes - outcomes.mean(axis=0)) ** 2).sum())
    squared = float((error ** 2).sum())
    oracle_squared = float(((oracle - outcomes) ** 2).sum())
    return {
        "name": name, "rms_px": per_axis_px(error, frame_size), "r2": float(1.0 - squared / total),
        "relative_risk": float(squared / oracle_squared),
    }


def decoder_summary(name: str, decoder, gate: dict, hold_x, hold_y, frame_size: int) -> dict:
    """A linear decoder on the gate events: its error on factual holdout frames, the two parts of its eq. 6 = eq. 7 estimate, and a hybrid.

    The hybrid keeps the MLP readout's outcome term and takes the action contrast
    from the linear decoder; it is not eq. 7 and is reported as a diagnostic.
    """
    y, oracle = gate["y"], gate["oracle"]
    estimate = decoder(gate["z_next"] + gate["delta"])
    contrast = decoder(gate["m_alt"]) - decoder(gate["m"])
    hybrid = gate["outcome_term"] + contrast
    return {
        "name": name,
        "holdout_frame_error_px": per_axis_px(decoder(hold_x) - hold_y, frame_size),
        "outcome_frame_part_px": per_axis_px(decoder(gate["z_next"]) - gate["s_next"], frame_size),
        "action_contrast_part_px": per_axis_px(contrast - gate["true_contrast"], frame_size),
        "eq6_eq7": summarize("eq. 6 = eq. 7", estimate - y, y, oracle, frame_size),
        "hybrid": summarize("MLP outcome term + linear action contrast", hybrid - y, y, oracle, frame_size),
        "linearity_max_abs": float(np.abs(estimate - decoder(gate["z_next"]) - contrast).max()) * frame_size ** 2,
    }


def analyze(checkpoint=CHECKPOINT, dataset_dir=DATASET, reference=REFERENCE, output=OUTPUT, seed=SEED) -> dict:
    """Run steps 1, 2 and 4 and write the full result to ``output``."""
    start = time.perf_counter()
    checkpoint, dataset_dir, output = Path(checkpoint), Path(dataset_dir), Path(output)
    digest_before = evaluation.sha256(checkpoint)
    predictor = load_predictor(checkpoint)
    data = load(dataset_dir)
    n = len(data)
    embeddings = np.load(dataset_dir / "embeddings_dinov2-s.npy")
    frame_size = int(data.frames.shape[1])
    scale = float(frame_size)
    events = build_events(predictor, data, embeddings, seed)
    buckets, outcomes, oracles = events["buckets"], events["outcomes"], events["oracles"]

    scores = {
        name: {
            mode: score_events(
                predictor, [events["transitions"][r] for r in rows], actions, outcomes[name],
                mode=mode, oracle=oracles[name], seed=seed,
            )
            for mode in MODES
        }
        for name, (rows, actions) in buckets.items()
    }

    # The recomputed events are the stored ones: every squared error of the Task 4 result, to its rounding.
    stored = json.loads(Path(reference).read_text()) if Path(reference).exists() else None
    agreement = {"reference": str(reference) if stored else None, "squared_errors_compared": 0, "max_abs_diff_px2": 0.0, "all_agree": None}
    if stored:
        diffs = [
            abs(value * scale ** 2 - stored["squared_error_px2"][name][mode][key])
            for name in buckets for mode in MODES for key, value in scores[name][mode]["squared_error"].items()
        ]
        agreement.update(squared_errors_compared=len(diffs), max_abs_diff_px2=float(max(diffs)), all_agree=bool(max(diffs) <= 0.0501))

    # ---------------------------------------------------------------- step 1: per-event error
    rows, actions = buckets["gate"]
    gate, gate_feature = scores["gate"]["readout"], scores["gate"]["feature"]
    y, oracle = outcomes["gate"], oracles["gate"]
    s, s_next = events["states"][rows], events["next_states"][rows]
    w, a = events["disturbances"][rows], events["factual_actions"][rows]
    z_t, z_next = events["z_t"][rows], events["z_next"][rows]
    estimates = gate["estimates"]
    error = {key: value - y for key, value in estimates.items()}
    error["eq6_through_pi"] = gate_feature["estimates"]["counterfactual"] - y
    error["oracle_without_outcome"] = oracle - y
    true_contrast = y - s_next
    model_contrast = np.asarray(gate["contrast"], dtype=np.float64)
    contrast_error = model_contrast - true_contrast
    floor_error = estimates["factual_copying"] - s_next
    m = np.asarray(predictor.mu(z_t, a), dtype=np.float64)
    m_alt = np.asarray(predictor.mu(z_t, actions), dtype=np.float64)
    contrast_identity = float(np.abs((predictor.readout(m_alt) - predictor.readout(m)) - model_contrast).max())
    factual_decoding = np.asarray(
        predictor.readout(predictor.mu(events["z_t"], events["factual_actions"])), dtype=np.float64
    ) - oracles["calibration"]
    alternative_decoding = estimates["no_outcome_predictor"] - oracle  # pi(mu(z_t, a')) - (source + command displacement)
    factual_error = factual_decoding[rows]
    error_identity = float(np.abs((alternative_decoding - factual_error) - contrast_error).max())

    squared = {key: (value ** 2).sum(axis=1) for key, value in error.items()}
    oracle_squared = ((oracle - y) ** 2).sum(axis=1)
    total = float(squared["counterfactual"].sum())
    order = np.argsort(-squared["counterfactual"])
    cumulative = np.cumsum(squared["counterfactual"][order]) / total
    scheme = np.where(np.arange(len(rows)) < len(buckets["uniform"][0]), "uniform", "negated")
    contrast_norm = np.linalg.norm(actions - a, axis=1)
    covariates = {
        "alt_action_norm": np.linalg.norm(actions, axis=1),
        "factual_action_norm": np.linalg.norm(a, axis=1),
        "contrast_norm": contrast_norm,
        "contrast_length_px": np.linalg.norm(true_contrast, axis=1) * scale,
        "current_norm_px": np.linalg.norm(w[:, :2], axis=1) * scale,
        "source_x_px": s[:, 0] * scale, "source_y_px": s[:, 1] * scale,
        "target_x_px": y[:, 0] * scale, "target_y_px": y[:, 1] * scale,
        "target_border_clearance_px": np.array([border_clearance(p) for p in y]) * scale,
        "target_landmark_clearance_px": np.array([landmark_clearance(p) for p in y]) * scale,
    }
    correlations = {name: spearman(values, squared["counterfactual"]) for name, values in covariates.items()}

    def by_mask(mask, label):
        count = int(mask.sum())
        return {
            "group": label, "n_events": count,
            "rms_px": per_axis_px(error["counterfactual"][mask], frame_size),
            "share_of_squared_error": float(squared["counterfactual"][mask].sum() / total),
            "relative_risk": float(squared["counterfactual"][mask].sum() / oracle_squared[mask].sum()),
            "mean_contrast_length_px": float(covariates["contrast_length_px"][mask].mean()),
            "rms_contrast_error_px": rms(contrast_error[mask]) * scale,
        }

    per_scheme = [by_mask(scheme == name, name) for name in ("uniform", "negated")]
    bins = {
        name: binned_table(values, squared["counterfactual"], oracle_squared, quantile_bins(values), scale)
        for name, values in covariates.items()
        if name not in ("target_x_px", "target_y_px")
    }
    source_grid = []
    for i in range(4):
        for j in range(4):
            mask = ((s[:, 0] >= 0.3 + 0.1 * i) & (s[:, 0] < 0.4 + 0.1 * i)
                    & (s[:, 1] >= 0.3 + 0.1 * j) & (s[:, 1] < 0.4 + 0.1 * j))
            source_grid.append({"i": i, "j": j, "n_events": int(mask.sum()),
                                "rms_contrast_error_px": float(np.sqrt((contrast_error[mask] ** 2).mean()) * scale) if mask.any() else None})

    regressors = {
        "actions a' and a": np.concatenate([actions, a], axis=1),
        "actions and source position": np.concatenate([actions, a, s], axis=1),
        "actions, source position and current": np.concatenate([actions, a, s, w[:, :2]], axis=1),
    }
    explained = {name: linear_fit(matrix, contrast_error)[2] for name, matrix in regressors.items()}

    def split_squared(values):
        """Squared sum split into a grand-mean part, a per-episode mean part and the rest, in px2."""
        grand = values.mean(axis=0)
        n_episodes = len(events["episodes"])
        per_episode = np.stack([values[rows == rank].mean(axis=0) for rank in range(n_episodes)])
        counts = np.bincount(rows, minlength=n_episodes)
        episode_part = float((counts[:, None] * (per_episode - grand) ** 2).sum())
        total_sum = float((values ** 2).sum())
        return {"total_px2": total_sum * scale ** 2, "grand_mean_px": (grand * scale).tolist(),
                "grand_mean_share": float(len(values) * (grand ** 2).sum() / total_sum),
                "per_episode_mean_share": episode_part / total_sum}

    worst = []
    for rank, index in enumerate(order[:10], start=1):
        worst.append({
            "rank": rank, "scheme": str(scheme[index]), "episode": int(events["episodes"][rows[index]]),
            "source_xy": s[index].round(5).tolist(), "target_xy": y[index].round(5).tolist(),
            "action": a[index].round(4).tolist(), "alt_action": actions[index].round(4).tolist(),
            "contrast_length_px": float(covariates["contrast_length_px"][index]),
            "current_norm_px": float(covariates["current_norm_px"][index]),
            "error_xy_px": (error["counterfactual"][index] * scale).round(2).tolist(),
            "squared_error_px2": float(squared["counterfactual"][index] * scale ** 2),
            "share": float(squared["counterfactual"][index] / total),
            "cumulative_share": float(cumulative[rank - 1]),
        })
    concentration = {f"top_{k}_events": {"n_events": int(min(k, len(order))), "share": float(cumulative[min(k, len(order)) - 1])}
                     for k in (10, 30, 60, 150, 300)}

    step1 = {
        "gate_rms_px": {key: per_axis_px(value, frame_size) for key, value in error.items()},
        "gate_squared_error_px2": {key: float(value.sum() * scale ** 2) for key, value in squared.items()},
        "error_identity_max_abs": error_identity,
        "model_contrast_identity_max_abs": contrast_identity,
        "error_split_px2": {
            "outcome_term": float((floor_error ** 2).sum() * scale ** 2),
            "action_contrast": float((contrast_error ** 2).sum() * scale ** 2),
            "cross_term": float(2.0 * (floor_error * contrast_error).sum() * scale ** 2),
        },
        "per_scheme": per_scheme,
        "rank_correlation_with_squared_error": correlations,
        "bins": bins,
        "source_position_grid": source_grid,
        "contrast_error_explained_by_linear_regressors_r2": explained,
        "decoding_error_of_model_outputs": {
            "description": "pi(mu(z_t, a)) - (source + command displacement): for the factual action of every holdout episode, and for the alternative action of every gate event",
            "factual_action_rms_px": per_axis_px(factual_decoding, frame_size),
            "alternative_action_rms_px": per_axis_px(alternative_decoding, frame_size),
            "factual_action_mean_px": (factual_decoding.mean(axis=0) * scale).tolist(),
            "alternative_action_mean_px": (alternative_decoding.mean(axis=0) * scale).tolist(),
            "alternative_action_split": split_squared(alternative_decoding),
            "contrast_error_split": split_squared(contrast_error),
        },
        "worst_10_events": worst,
        "concentration": concentration,
    }

    # ---------------------------------------------------------------- step 2: eq. 6 against eq. 7
    fitting, validation = factual_split(n)
    states_all, next_states_all = np.asarray(data.states, dtype=np.float64), np.asarray(data.next_states, dtype=np.float64)
    fit_x, fit_y = split_frames(embeddings, states_all, next_states_all, fitting)
    val_x, val_y = split_frames(embeddings, states_all, next_states_all, validation)
    hold_x, hold_y = split_frames(embeddings, states_all, next_states_all, np.arange(n) % 10 == 0)
    ridge = RidgeDecoder(fit_x, fit_y, val_x, val_y)
    x_mean, x_std = ridge.x_mean, ridge.x_std
    standardized = (fit_x - x_mean) / x_std
    singular, components = np.linalg.svd(standardized, full_matrices=False)[1:]
    scores_fit = standardized @ components.T
    variance_share = np.cumsum(singular ** 2) / (singular ** 2).sum()

    outcome_term = np.asarray(estimates["factual_copying"], dtype=np.float64)
    delta = m_alt - m
    gate_inputs = {"y": y, "oracle": oracle, "s_next": s_next, "true_contrast": true_contrast,
                   "z_next": z_next, "delta": delta, "outcome_term": outcome_term, "m": m, "m_alt": m_alt}
    decoders = [decoder_summary("ridge", ridge, gate_inputs, hold_x, hold_y, frame_size)]
    rank_curve = []
    for k in COMPONENT_COUNTS:
        decoder = PrincipalComponentDecoder(k, x_mean, x_std, components, scores_fit, fit_y)
        entry = decoder_summary(f"first {k} principal components", decoder, gate_inputs, hold_x, hold_y, frame_size)
        entry["components"], entry["share_of_embedding_variance"] = k, float(variance_share[k - 1])
        rank_curve.append(entry)
    ridge_summary = decoders[0]
    ridge_summary["penalty"] = ridge.penalty

    base_points = {"outcome frames z_next": z_next, "source frames z_t": z_t, "model outputs mu(z_t, a)": m,
                   "model outputs mu(z_t, a')": m_alt, "eq. 6 embeddings z_next + mu' - mu": z_next + delta}
    jacobians = {name: readout_jacobians(predictor.readout_model, points) for name, points in base_points.items()}
    ridge_weights = (ridge.weights / x_std[:, None]).T  # state units per embedding unit, (2, dim)
    jacobian_summary = {}
    for name, values in jacobians.items():
        singular_values = np.array([np.linalg.svd(j, compute_uv=False) for j in values[::5]]) * scale
        in_standardized_space = values[::5] * x_std[None, None, :]
        energy = np.sum(in_standardized_space ** 2, axis=(1, 2))
        jacobian_summary[name] = {
            "singular_values_px_per_embedding_unit_median": np.median(singular_values, axis=0).tolist(),
            "angle_to_ridge_decoder_degrees_median": float(np.median([principal_angle_degrees(j, ridge_weights) for j in values[::5]])),
            "share_of_gain_in_first_16_components": float(np.median(
                np.sum((in_standardized_space @ components[:16].T) ** 2, axis=(1, 2)) / energy)),
            "share_of_gain_in_first_64_components": float(np.median(
                np.sum((in_standardized_space @ components[:64].T) ** 2, axis=(1, 2)) / energy)),
        }
    estimates_linear = {
        "eq7_readout_mlp": error["counterfactual"] + y,
        "eq7_linearised_at_mu(z_t, a)": outcome_term + np.einsum("nij,nj->ni", jacobians["model outputs mu(z_t, a)"], delta),
        "eq7_linearised_at_z_t": outcome_term + np.einsum("nij,nj->ni", jacobians["source frames z_t"], delta),
        "eq6_through_readout_mlp": error["eq6_through_pi"] + y,
        "eq6_linearised_at_z_next": outcome_term + np.einsum("nij,nj->ni", jacobians["outcome frames z_next"], delta),
    }
    nonlinear_terms = {
        "eq6_minus_eq6_linearised": rms(estimates_linear["eq6_through_readout_mlp"] - estimates_linear["eq6_linearised_at_z_next"]) * scale,
        "eq7_minus_eq7_linearised_at_mu": rms(estimates_linear["eq7_readout_mlp"] - estimates_linear["eq7_linearised_at_mu(z_t, a)"]) * scale,
        "eq6_minus_eq7": rms(estimates_linear["eq6_through_readout_mlp"] - estimates_linear["eq7_readout_mlp"]) * scale,
    }
    events_where_eq6_is_better = int((((error["eq6_through_pi"]) ** 2).sum(axis=1) < (error["counterfactual"] ** 2).sum(axis=1)).sum())

    # The readout on the midpoint of two real frames, by the distance between them.
    left, right = np.triu_indices(len(hold_x), k=1)
    midpoint, midpoint_target = 0.5 * (hold_x[left] + hold_x[right]), 0.5 * (hold_y[left] + hold_y[right])
    pair_distance = np.linalg.norm(hold_y[left] - hold_y[right], axis=1) * scale
    midpoint_error = {"readout MLP": np.asarray(predictor.readout(midpoint), dtype=np.float64) - midpoint_target,
                      "ridge decoder": ridge(midpoint) - midpoint_target}
    distance_edges = np.array([0.0, 22.4, 44.8, 67.2, 100.8, 134.4, 179.2, 224.0])  # 0.1, 0.2, ... domain units
    midpoint_table = []
    for lo, hi in zip(distance_edges[:-1], distance_edges[1:]):
        mask = (pair_distance >= lo) & (pair_distance < hi)
        if not mask.any():
            continue
        entry = {"distance_px": [float(lo), float(hi)], "n_pairs": int(mask.sum())}
        for name, values in midpoint_error.items():
            entry[name] = rms(values[mask]) * scale
        midpoint_table.append(entry)

    # The readout on the measured mean embedding over the current's range, when the probes have run.
    blur_probe, measured, ideal_estimates = {}, {}, {}
    n_holdout = len(events["episodes"])
    for name in ("factual", "negated", "uniform"):
        path = dataset_dir / f"blur_probe_{name}.npz"
        if not path.exists():
            continue
        probe = np.load(path)
        blur, centres = np.asarray(probe["blur"], dtype=np.float64), np.asarray(probe["centres"], dtype=np.float64)
        draws = int(probe["draws_per_side"]) ** 2
        probe_rows, probe_actions = buckets[name] if name == "uniform" else (
            np.arange(n_holdout), events["factual_actions"] if name == "factual" else events["alt"][:, 2]
        )
        model_output = np.asarray(predictor.mu(events["z_t"][probe_rows], probe_actions), dtype=np.float64)
        on_blur, on_model = predictor.readout(blur) - centres, predictor.readout(model_output) - centres
        entry = {
            "n_positions": int(len(centres)), "draws_per_position": draws,
            "rms_norm_of_the_sampling_error_of_the_mean": float(np.sqrt(np.mean(np.asarray(probe["spread"], dtype=np.float64) / draws))),
            "rms_norm_model_output_minus_blur": norm_of_rows(model_output - blur),
            "rms_norm_model_output_minus_realized_outcome_frame": norm_of_rows(model_output - events["z_next"][probe_rows]),
            "rms_norm_blur_minus_realized_outcome_frame": norm_of_rows(blur - events["z_next"][probe_rows]),
            "readout_error_on_blur_px": per_axis_px(on_blur, frame_size),
            "readout_error_on_model_output_px": per_axis_px(on_model, frame_size),
            "readout_error_on_blur_minus_on_model_output_px": per_axis_px(on_blur - on_model, frame_size),
            "correlation_of_the_two_errors_per_axis": [float(np.corrcoef(on_blur[:, k], on_model[:, k])[0, 1]) for k in range(2)],
            "ridge_error_on_blur_px": per_axis_px(ridge(blur) - centres, frame_size),
        }
        measured[name] = (blur, centres)
        if name != "factual" and "factual" in measured:
            # An ideal world model: both terms of the action contrast are measured means.
            factual_blur, factual_centres = measured["factual"][0][probe_rows], measured["factual"][1][probe_rows]
            ideal_contrast = predictor.readout(blur) - predictor.readout(factual_blur)
            true = centres - factual_centres
            ideal_estimates[name] = np.asarray(scores[name]["readout"]["estimates"]["factual_copying"], dtype=np.float64) + ideal_contrast
            delivered = np.asarray(scores[name]["readout"]["estimates"]["counterfactual"], dtype=np.float64)
            entry["ideal_world_model"] = {
                "contrast_error_px": per_axis_px(ideal_contrast - true, frame_size),
                "true_contrast_error_of_the_delivered_model_px": per_axis_px(np.asarray(gate["contrast"], dtype=np.float64)[probe_rows] - true, frame_size)
                if name == "uniform" else per_axis_px(np.asarray(scores["negated"]["readout"]["contrast"], dtype=np.float64) - true, frame_size),
                "eq7_with_the_ideal_model": summarize(f"eq. 7, ideal world model, {name}", ideal_estimates[name] - outcomes[name],
                                                      outcomes[name], oracles[name], frame_size),
                "eq7_with_the_delivered_model": summarize(f"eq. 7, delivered world model, {name}", delivered - outcomes[name],
                                                          outcomes[name], oracles[name], frame_size),
                "ridge_contrast_error_px": per_axis_px(ridge(blur) - ridge(factual_blur) - true, frame_size),
            }
        blur_probe[name] = entry
    if len(ideal_estimates) == 2:
        blur_probe["gate"] = summarize("eq. 7, ideal world model, gate", np.concatenate([ideal_estimates["uniform"], ideal_estimates["negated"]]) - y,
                                       y, oracle, frame_size)

    step2 = {
        "decoding_error_on_factual_holdout_frames_px": {"readout_mlp": per_axis_px(predictor.readout(hold_x) - hold_y, frame_size)},
        "feature_norms": {
            "z_next_minus_z_t": norm_of_rows(z_next - z_t),
            "model_displacement_mu(z_t, a)_minus_z_t": norm_of_rows(m - z_t),
            "contrast_mu(z_t, a')_minus_mu(z_t, a)": norm_of_rows(delta),
            "model_error_mu(z_t, a)_minus_z_next": norm_of_rows(m - z_next),
        },
        "jacobians": jacobian_summary,
        "ridge_decoder_singular_values_px_per_embedding_unit": (np.linalg.svd(ridge_weights, compute_uv=False) * scale).tolist(),
        "estimates": [summarize(name, estimate - y, y, oracle, frame_size) for name, estimate in estimates_linear.items()],
        "nonlinear_terms_rms_px": nonlinear_terms,
        "events_where_eq6_beats_eq7": events_where_eq6_is_better,
        "linear_decoders": {"ridge": ridge_summary, "principal_components": rank_curve},
        "midpoint_of_two_frames": midpoint_table,
        "blur_probe": blur_probe,
        "frames_used_to_fit_the_decoders": int(len(fit_x)),
    }

    # ---------------------------------------------------------------- step 4: relative risk
    gain_matrix, *_ = np.linalg.lstsq(true_contrast, model_contrast, rcond=None)  # no intercept
    rescaled = outcome_term + true_contrast @ gain_matrix
    slope_per_axis = [float((true_contrast[:, k] * model_contrast[:, k]).sum() / (model_contrast[:, k] ** 2).sum()) for k in range(2)]
    boot = {}
    for name, (rows_b, _) in buckets.items():  # the events of one holdout episode share its source frame and its current
        estimate_b = np.asarray(scores[name]["readout"]["estimates"]["counterfactual"], dtype=np.float64)
        boot[name] = bootstrap_relative_risk(
            ((estimate_b - outcomes[name]) ** 2).sum(axis=1), ((oracles[name] - outcomes[name]) ** 2).sum(axis=1),
            rows_b, N_BOOTSTRAP, seed,
        )
    sensitivity = []
    simulator = events["simulator"]
    uniform_rows = buckets["uniform"][0]
    for factor in CONTRAST_SCALES:
        scaled = buckets["uniform"][1] * factor
        outcome_s = np.array([simulator.outcome(events["states"][r], events["disturbances"][r], act) for r, act in zip(uniform_rows, scaled)])
        oracle_s = np.array([simulator.outcome(events["states"][r], events["mean_disturbance"], act) for r, act in zip(uniform_rows, scaled)])
        scored = score_events(predictor, [events["transitions"][r] for r in uniform_rows], scaled, outcome_s,
                              mode="readout", oracle=oracle_s, n_shuffles=0)
        entry = summarize(f"alt actions scaled by {factor}", scored["estimates"]["counterfactual"] - outcome_s, outcome_s, oracle_s, frame_size)
        entry["mean_contrast_length_px"] = float(np.linalg.norm(outcome_s - s_next[uniform_rows], axis=1).mean() * scale)
        entry["model_contrast_gain"] = float((np.asarray(scored["contrast"]) * (outcome_s - s_next[uniform_rows])).sum()
                                             / ((outcome_s - s_next[uniform_rows]) ** 2).sum())
        sensitivity.append(entry)
    oracle_rms = rms(oracle - y) * scale
    step4 = {
        "gain_from_true_contrast_to_model_contrast": gain_matrix.tolist(),
        "gain_singular_values": np.linalg.svd(gain_matrix, compute_uv=False).tolist(),
        "gain_fit_r2": float(1.0 - ((model_contrast - true_contrast @ gain_matrix) ** 2).sum() / ((model_contrast - model_contrast.mean(axis=0)) ** 2).sum()),
        "slope_of_true_on_model_contrast_per_axis": slope_per_axis,
        "relative_risk_with_oracle_rescaled_contrast": float(((rescaled - y) ** 2).sum() / oracle_squared.sum()),
        "relative_risk_with_exact_contrast_outcome_term_only": float((floor_error ** 2).sum() / oracle_squared.sum()),
        "relative_risk_with_exact_outcome_term_contrast_only": float(((s_next + model_contrast - y) ** 2).sum() / oracle_squared.sum()),
        "rms_error_needed_for_relative_risk_0.05_px": float(np.sqrt(evaluation.CRITERIA["stretch"]["relative_risk_max"]) * oracle_rms),
        "rms_error_needed_for_r2_0.95_px": float(np.sqrt(1.0 - evaluation.CRITERIA["stretch"]["eq7_joint_r2_min"])
                                                 * np.sqrt(((y - y.mean(axis=0)) ** 2).sum() / (2 * len(y))) * scale),
        "oracle_rms_px": float(oracle_rms),
        "relative_risk_by_contrast_norm": binned_table(contrast_norm, squared["counterfactual"], oracle_squared, quantile_bins(contrast_norm), scale),
        "bootstrap": boot,
        "alt_action_scale_sensitivity": sensitivity,
    }

    digest_after = evaluation.sha256(checkpoint)
    result = {
        "checkpoint": str(checkpoint), "checkpoint_sha256_before": digest_before, "checkpoint_sha256_after": digest_after,
        "checkpoint_unchanged": digest_before == digest_after, "dataset": str(dataset_dir), "reference": str(reference),
        "agreement_with_reference": agreement, "step1_per_event": step1, "step2_eq6_eq7": step2, "step4_relative_risk": step4,
        "n_bootstrap": N_BOOTSTRAP, "output": str(output), "elapsed_s": round(time.perf_counter() - start, 1),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value)) + "\n")
    return result


def print_report(result: dict) -> None:
    """The tables of the three steps, as text."""
    print(f"checkpoint {result['checkpoint']}")
    print(f"sha256 {result['checkpoint_sha256_before']} (unchanged after the run: {result['checkpoint_unchanged']})")
    agreement = result["agreement_with_reference"]
    print(f"\nagreement with {agreement['reference']}: {agreement['squared_errors_compared']} squared errors compared, "
          f"max abs diff {agreement['max_abs_diff_px2']:.4f} px2, all agree {agreement['all_agree']}")
    step1 = result["step1_per_event"]
    print("\nstep 1: gate bucket, RMS error in px per axis")
    for name, values in step1["gate_rms_px"].items():
        print(f"  {name:<26} x {values[0]:7.3f}  y {values[1]:7.3f}  joint {np.sqrt(np.mean(np.square(values))):7.3f}")
    print(f"  error identities: |eq7 - outcome term - contrast error| <= {step1['error_identity_max_abs']:.2e}, "
          f"|readout contrast - stored| <= {step1['model_contrast_identity_max_abs']:.2e}")
    split = step1["error_split_px2"]
    print(f"  squared error split, px2: outcome term {split['outcome_term']:.1f}, action contrast {split['action_contrast']:.1f}, "
          f"cross term {split['cross_term']:.1f}")
    print("\n  per scheme")
    for entry in step1["per_scheme"]:
        print(f"  {entry['group']:<9} n {entry['n_events']:>3}  RMS x {entry['rms_px'][0]:6.2f}  y {entry['rms_px'][1]:6.2f}  "
              f"share {entry['share_of_squared_error']:.3f}  relative risk {entry['relative_risk']:.3f}  "
              f"mean contrast {entry['mean_contrast_length_px']:.1f} px  contrast error {entry['rms_contrast_error_px']:.2f} px")
    print("\n  share of the squared error")
    for key, entry in step1["concentration"].items():
        print(f"  {key:<16} {entry['share']:.3f}")
    print("\n  ten worst events (positions in domain units, lengths in px)")
    print(f"  {'#':>2} {'scheme':<8} {'episode':>7} {'source':>17} {'target':>17} {'a':>17} {'a prime':>17} {'contrast':>8} "
          f"{'current':>7} {'error px':>17} {'px2':>7} {'share':>6} {'cum':>6}")
    for entry in step1["worst_10_events"]:
        print(f"  {entry['rank']:>2} {entry['scheme']:<8} {entry['episode']:>7} {str(entry['source_xy']):>17} {str(entry['target_xy']):>17} "
              f"{str(entry['action']):>17} {str(entry['alt_action']):>17} {entry['contrast_length_px']:>8.1f} "
              f"{entry['current_norm_px']:>7.1f} {str(entry['error_xy_px']):>17} {entry['squared_error_px2']:>7.0f} "
              f"{entry['share']:>6.3f} {entry['cumulative_share']:>6.3f}")
    print("\n  rank correlation of the per-event squared error with")
    for name, value in step1["rank_correlation_with_squared_error"].items():
        print(f"  {name:<30} {value:+.3f}")
    print("\n  RMS error, share of the squared error and relative risk inside quintile bins")
    for name, table in step1["bins"].items():
        print(f"  by {name} (action norms in action units, lengths in px)")
        for entry in table:
            print(f"    {entry['range'][0]:>9.2f} to {entry['range'][1]:>9.2f}  n {entry['n_events']:>3}  RMS {entry['rms_px']:6.2f} px  "
                  f"share {entry['share_of_squared_error']:.3f}  relative risk {entry['relative_risk']:.3f}")
    print("\n  RMS contrast error by source position cell (4 x 4 over [0.3, 0.7]^2), px")
    grid = step1["source_position_grid"]
    for j in range(3, -1, -1):
        cells = sorted((entry for entry in grid if entry["j"] == j), key=lambda entry: entry["i"])
        print(f"    y {0.3 + 0.1 * j:.1f}  " + "  ".join(f"{entry['rms_contrast_error_px']:6.2f}" for entry in cells))
    print("           " + "  ".join(f"{'x ' + format(0.3 + 0.1 * i, '.1f'):>6}" for i in range(4)))
    print(f"\n  contrast error explained by linear regressors (R2): "
          + ", ".join(f"{name} {value:.3f}" for name, value in step1["contrast_error_explained_by_linear_regressors_r2"].items()))
    decoding = step1["decoding_error_of_model_outputs"]
    print(f"  decoding error of model outputs, factual action: RMS px per axis {np.round(decoding['factual_action_rms_px'], 2).tolist()}, "
          f"mean px {np.round(decoding['factual_action_mean_px'], 2).tolist()}")
    print(f"  decoding error of model outputs, alternative action: RMS px per axis {np.round(decoding['alternative_action_rms_px'], 2).tolist()}, "
          f"mean px {np.round(decoding['alternative_action_mean_px'], 2).tolist()}")
    for key in ("alternative_action_split", "contrast_error_split"):
        entry = decoding[key]
        print(f"  {key}: total {entry['total_px2']:.1f} px2, grand mean share {entry['grand_mean_share']:.3f}, "
              f"per-episode mean share {entry['per_episode_mean_share']:.3f}")

    step2 = result["step2_eq6_eq7"]
    print("\nstep 2: eq. 6 against eq. 7, gate bucket")
    print(f"  decoding error on factual holdout frames, px per axis: {step2['decoding_error_on_factual_holdout_frames_px']}")
    print(f"  feature norms, RMS over events of the embedding distance: "
          + ", ".join(f"{name} {value:.3f}" for name, value in step2["feature_norms"].items()))
    print("  readout Jacobians")
    for name, entry in step2["jacobians"].items():
        print(f"    {name:<34} singular values px per unit {np.round(entry['singular_values_px_per_embedding_unit_median'], 2).tolist()}  "
              f"angle to the ridge decoder {entry['angle_to_ridge_decoder_degrees_median']:.1f} deg  "
              f"gain in the first 16 components {entry['share_of_gain_in_first_16_components']:.3f}, in the first 64 {entry['share_of_gain_in_first_64_components']:.3f}")
    print(f"  ridge decoder: penalty {step2['linear_decoders']['ridge']['penalty']}, singular values px per unit "
          f"{np.round(step2['ridge_decoder_singular_values_px_per_embedding_unit'], 2).tolist()}")
    print("  estimates")
    for entry in step2["estimates"]:
        print(f"    {entry['name']:<32} RMS x {entry['rms_px'][0]:6.2f}  y {entry['rms_px'][1]:6.2f}  R2 {entry['r2']:.4f}  "
              f"relative risk {entry['relative_risk']:.4f}")
    print("  nonlinearity terms, RMS px: " + ", ".join(f"{name} {value:.2f}" for name, value in step2["nonlinear_terms_rms_px"].items()))
    print(f"  events where eq. 6 beats eq. 7: {step2['events_where_eq6_beats_eq7']} of 600")
    print("  linear decoders fitted on the same factual frames")
    print(f"    {'decoder':<36} {'frame error':>14} {'outcome part':>14} {'contrast part':>14} {'eq6=eq7 RMS':>12} {'R2':>8} {'risk':>8} {'hybrid RMS':>11} {'risk':>8}")
    for entry in [step2["linear_decoders"]["ridge"]] + step2["linear_decoders"]["principal_components"]:
        label = entry["name"] if "components" not in entry else f"first {entry['components']} components"
        hybrid = entry["hybrid"]
        print(f"    {label:<36} {str(np.round(entry['holdout_frame_error_px'], 2).tolist()):>14} "
              f"{str(np.round(entry['outcome_frame_part_px'], 2).tolist()):>14} {str(np.round(entry['action_contrast_part_px'], 2).tolist()):>14} "
              f"{entry['eq6_eq7']['rms_px'][0]:>6.2f}/{entry['eq6_eq7']['rms_px'][1]:<5.2f} {entry['eq6_eq7']['r2']:>8.4f} {entry['eq6_eq7']['relative_risk']:>8.4f} "
              f"{hybrid['rms_px'][0]:>5.2f}/{hybrid['rms_px'][1]:<5.2f} {hybrid['relative_risk']:>8.4f}")
    print("  embedding variance in the first k principal components: "
          + ", ".join(f"k {e['components']}: {e['share_of_embedding_variance']:.3f}" for e in step2["linear_decoders"]["principal_components"]))
    print("  error on the midpoint of two holdout frames, RMS px, by the distance between them")
    for entry in step2["midpoint_of_two_frames"]:
        print(f"    {entry['distance_px'][0]:>6.1f} to {entry['distance_px'][1]:>6.1f} px  pairs {entry['n_pairs']:>6}  "
              f"readout MLP {entry['readout MLP']:6.2f}  ridge {entry['ridge decoder']:6.2f}")
    for name, entry in step2["blur_probe"].items():
        if name == "gate":
            print(f"  an ideal world model on the gate bucket: {entry['name']}: RMS x {entry['rms_px'][0]:6.2f}  y {entry['rms_px'][1]:6.2f}  "
                  f"R2 {entry['r2']:.4f}  relative risk {entry['relative_risk']:.4f}")
            continue
        print(f"  measured mean embedding over the current's range, {name} action, {entry['n_positions']} positions, "
              f"{entry['draws_per_position']} draws each")
        print(f"    embedding distance, RMS over positions: model output to mean {entry['rms_norm_model_output_minus_blur']:.3f}, "
              f"model output to the realized outcome frame {entry['rms_norm_model_output_minus_realized_outcome_frame']:.3f}, "
              f"mean to the realized outcome frame {entry['rms_norm_blur_minus_realized_outcome_frame']:.3f}, "
              f"sampling error of the mean {entry['rms_norm_of_the_sampling_error_of_the_mean']:.3f}")
        print(f"    readout error, px per axis: on the mean {np.round(entry['readout_error_on_blur_px'], 2).tolist()}, "
              f"on the model output {np.round(entry['readout_error_on_model_output_px'], 2).tolist()}, "
              f"difference {np.round(entry['readout_error_on_blur_minus_on_model_output_px'], 2).tolist()}, "
              f"ridge decoder on the mean {np.round(entry['ridge_error_on_blur_px'], 2).tolist()}")
        print(f"    correlation of the two readout errors over positions, per axis: {np.round(entry['correlation_of_the_two_errors_per_axis'], 3).tolist()}")
        if "ideal_world_model" in entry:
            ideal = entry["ideal_world_model"]
            print(f"    an ideal world model (both terms of the action contrast are measured means): contrast error px per axis "
                  f"{np.round(ideal['contrast_error_px'], 2).tolist()}, delivered model {np.round(ideal['true_contrast_error_of_the_delivered_model_px'], 2).tolist()}, "
                  f"ridge decoder {np.round(ideal['ridge_contrast_error_px'], 2).tolist()}")
            for key in ("eq7_with_the_ideal_model", "eq7_with_the_delivered_model"):
                print(f"      {ideal[key]['name']:<40} RMS x {ideal[key]['rms_px'][0]:6.2f}  y {ideal[key]['rms_px'][1]:6.2f}  "
                      f"R2 {ideal[key]['r2']:.4f}  relative risk {ideal[key]['relative_risk']:.4f}")

    step4 = result["step4_relative_risk"]
    print("\nstep 4: relative risk")
    print(f"  gain from the true contrast to the model contrast: {np.round(step4['gain_from_true_contrast_to_model_contrast'], 4).tolist()}, "
          f"singular values {np.round(step4['gain_singular_values'], 4).tolist()}, R2 of the fit {step4['gain_fit_r2']:.4f}")
    print(f"  slope of the true contrast on the model contrast, per axis: {np.round(step4['slope_of_true_on_model_contrast_per_axis'], 4).tolist()}")
    print(f"  relative risk with an oracle-rescaled contrast {step4['relative_risk_with_oracle_rescaled_contrast']:.4f}; "
          f"exact contrast, outcome term only {step4['relative_risk_with_exact_contrast_outcome_term_only']:.4f}; "
          f"exact outcome term, contrast only {step4['relative_risk_with_exact_outcome_term_contrast_only']:.4f}")
    print(f"  oracle RMS {step4['oracle_rms_px']:.3f} px; the estimate must be below {step4['rms_error_needed_for_relative_risk_0.05_px']:.3f} px "
          f"for relative risk 0.05 and below {step4['rms_error_needed_for_r2_0.95_px']:.3f} px for R2 0.95")
    print("  by contrast norm |a' - a| (action units)")
    for entry in step4["relative_risk_by_contrast_norm"]:
        print(f"    {entry['range'][0]:>5.3f} to {entry['range'][1]:>5.3f}  n {entry['n_events']:>3}  RMS {entry['rms_px']:6.2f} px  "
              f"share {entry['share_of_squared_error']:.3f}  relative risk {entry['relative_risk']:.3f}")
    print("  bootstrap of relative risk, 95% percentile intervals")
    for name, entry in step4["bootstrap"].items():
        print(f"    {name:<12} events [{entry['events']['relative_risk_95'][0]:.4f}, {entry['events']['relative_risk_95'][1]:.4f}]  "
              f"episodes [{entry['episodes']['relative_risk_95'][0]:.4f}, {entry['episodes']['relative_risk_95'][1]:.4f}]  "
              f"at or below 0.05 in {entry['events']['fraction_of_resamples_at_or_below_0.05']:.4f} of the event resamples")
    print("  sensitivity: alternative actions of the uniform bucket scaled by a factor")
    for entry in step4["alt_action_scale_sensitivity"]:
        print(f"    {entry['name']:<30} mean contrast {entry['mean_contrast_length_px']:5.1f} px  RMS {entry['rms_px'][0]:6.2f} px  "
              f"R2 {entry['r2']:.4f}  relative risk {entry['relative_risk']:.4f}  contrast gain {entry['model_contrast_gain']:.3f}")
    print(f"\nelapsed {result['elapsed_s']} s; full result in {result['output']}")


def main() -> None:
    checkpoint = Path(sys.argv[1]) if len(sys.argv) > 1 else CHECKPOINT
    reference = Path(sys.argv[2]) if len(sys.argv) > 2 else REFERENCE
    print_report(analyze(checkpoint, reference=reference))


if __name__ == "__main__":
    main()
