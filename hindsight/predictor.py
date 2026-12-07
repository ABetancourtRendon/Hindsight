"""JEPA predictor: architecture + training loop.

``mu`` is an ordinary factual predictor over frozen encoder features. It
predicts the displacement ``d(H, a)`` with squared loss against
``z_{t+1} - z_t``, so that ``mu(H, a) = z_t + d(H, a)``. It is trained and
selected on factual transitions only: the delivered step is the one with the
lowest factual holdout loss, and no counterfactual outcome is ever computed.
"""
from __future__ import annotations

import copy
import json
import math
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from . import dataset
from .encoders import get_encoder

if TYPE_CHECKING:
    from .encoders import FrozenEncoder
    from .envs import CounterfactualEnv

Action = np.ndarray
"""Action vectors are plain numpy arrays in the env's action space."""

DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
"""Datasets, encoder caches and checkpoints. Gitignored, regenerated from code and seed."""


@dataclass
class Transition:
    """One factual transition as logged by the env.

    Attributes:
        frames: ``(k, H, W, 3)`` uint8 context frames, oldest first;
            ``frames[-1]`` is the source frame at time ``t``.
        action: factual action taken at time ``t``.
        next_frame: ``(H, W, 3)`` uint8 outcome frame at time ``t + 1``.
        past_actions: ``(k - 1, A)`` actions between the context frames;
            ``None`` when ``k = 1``.
        state: physical-state label at time ``t``, or ``None``.
        next_state: physical-state label at time ``t + 1``, or ``None``.
    """

    frames: np.ndarray
    action: Action
    next_frame: np.ndarray
    past_actions: Action | None = None
    state: np.ndarray | None = None
    next_state: np.ndarray | None = None


@dataclass
class PredictorConfig:
    """Architecture and optimizer recipe. The defaults are the frozen training values."""

    context_frames: int = 1  # k in {1, 2, 3}; only 1 is implemented so far
    width: int = 1024
    n_blocks: int = 2  # pre-norm self-attention blocks
    n_heads: int = 16  # head width 64 at width 1024
    peak_lr: float = 3e-4
    warmup_frac: float = 0.05  # linear warmup, then cosine decay to the final fraction
    final_lr_frac: float = 0.01
    weight_decay: float = 0.0  # AdamW
    grad_clip: float = 1.0
    batch_size: int = 64
    dtype: str = "bf16"  # bf16 autocast; fp32 is the fallback
    seed: int = 0


@dataclass
class RunSettings:
    """Limits of one training run and where its checkpoints go."""

    max_steps: int = 30_000
    max_seconds: float = 2.5 * 3600.0
    schedule_steps: int | None = None  # steps the cosine decay is spread over; default max_steps
    eval_every: int = 500
    checkpoint_every: int = 1000
    patience_evals: int = 10  # early stop after this many evaluations without improvement
    fallback_evals: int = 4  # bf16 is abandoned if the holdout loss has not improved by then
    extra_readout_frames: int = 20_000  # factual frames for the readout refit, when its holdout error is above 1 px
    readout_error_limit_px: float = 1.0
    checkpoint_root: Path = DATA_ROOT / "checkpoints"


RUN = RunSettings()
"""The settings ``fit_predictor`` uses. Tests replace them with a small instance."""


_MODEL_CLASS: Any = None


def _predictor_class():
    """The torch module, built on first use so that the package imports without torch."""
    global _MODEL_CLASS
    if _MODEL_CLASS is None:
        import torch
        from torch import nn

        class DisplacementPredictor(nn.Module):
            """``d(H, a)``: k frame tokens, k - 1 past-action tokens and one query-action token.

            Every token is a linear projection plus a type embedding and a position
            embedding. Two pre-norm transformer blocks follow; the displacement is read
            from the query-action token through a two-layer GELU head.
            """

            def __init__(self, frame_dim: int, action_dim: int, width: int = 1024, n_blocks: int = 2, n_heads: int = 16):
                super().__init__()
                self.frame_proj = nn.Linear(frame_dim, width)
                self.action_proj = nn.Linear(action_dim, width)
                self.type_emb = nn.Parameter(0.02 * torch.randn(3, width))  # frame, past action, query action
                self.pos_emb = nn.Parameter(0.02 * torch.randn(6, width))  # at most 2k tokens with k <= 3
                self.blocks = nn.ModuleList(
                    nn.TransformerEncoderLayer(
                        d_model=width,
                        nhead=n_heads,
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

            def forward(self, frames, past_actions, query_action):
                """``frames`` (B, k, D), ``past_actions`` (B, k - 1, A) or None, ``query_action`` (B, A) -> (B, D)."""
                k = frames.shape[1]
                tokens = [self.frame_proj(frames[:, i]) + self.type_emb[0] + self.pos_emb[i] for i in range(k)]
                if past_actions is not None:
                    tokens += [
                        self.action_proj(past_actions[:, j]) + self.type_emb[1] + self.pos_emb[k + j]
                        for j in range(k - 1)
                    ]
                tokens.append(self.action_proj(query_action) + self.type_emb[2] + self.pos_emb[2 * k - 1])
                hidden = torch.stack(tokens, dim=1)
                for block in self.blocks:
                    hidden = block(hidden)
                return self.head(self.norm(hidden[:, -1]))

        _MODEL_CLASS = DisplacementPredictor
    return _MODEL_CLASS


class _TrainingAborted(Exception):
    """Abandons one training attempt: a loss is not finite, or bf16 made no progress."""


@dataclass
class TrainResult:
    """Outcome of one training run."""

    model: Any  # torch module holding the weights of the best step
    history: list[dict]  # one entry per evaluation, in order
    best_step: int
    best_holdout_loss: float
    dtype_used: str
    stopped_by: str  # "patience", "max_steps" or "time_cap"
    elapsed_s: float
    resumed_from: int | None


def learning_rate(step: int, config: PredictorConfig, horizon: int) -> float:
    """Learning rate after ``step`` optimizer steps: linear warmup over ``warmup_frac`` of ``horizon`` steps, then a cosine decay to ``final_lr_frac`` of the peak."""
    warmup_steps = max(1, int(config.warmup_frac * horizon))
    if step < warmup_steps:
        return config.peak_lr * (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, horizon - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.peak_lr * (config.final_lr_frac + (1.0 - config.final_lr_frac) * cosine)


def train_predictor(
    z_t: np.ndarray,
    z_next: np.ndarray,
    actions: np.ndarray,
    train: np.ndarray,
    holdout: np.ndarray,
    config: PredictorConfig,
    *,
    run: RunSettings | None = None,
    checkpoint_dir: str | Path | None = None,
    resume: bool = True,
    log: Callable[[dict], None] | None = None,
) -> TrainResult:
    """Train ``mu`` on factual transitions; keep the step with the lowest factual holdout loss.

    The loss is the mean squared error between ``d(z_t, a)`` and ``z_next - z_t`` over
    the training transitions. The holdout transitions are only evaluated. Every
    ``run.eval_every`` steps the holdout loss is measured and logged; ``run.patience_evals``
    evaluations without improvement stop the run. ``latest.pt`` is written every
    ``run.checkpoint_every`` steps, and an interrupted run resumes from it.

    Args:
        z_t: ``(N, D)`` embeddings of the source frames.
        z_next: ``(N, D)`` embeddings of the outcome frames.
        actions: ``(N, A)`` factual actions.
        train: ``(N,)`` boolean mask of the training transitions.
        holdout: ``(N,)`` boolean mask of the factual holdout transitions.
        config: architecture and optimizer recipe.
        run: step and time caps, evaluation and checkpoint intervals, early stopping.
        checkpoint_dir: where ``latest.pt`` is written and resumed from; ``None`` disables both.
        resume: continue from ``latest.pt`` when it exists.
        log: receives one dictionary per event (eval, fallback, done).

    Returns:
        The trained model with the best weights, the evaluation history and run facts.
    """
    import torch

    run = run or RUN
    emit = log or (lambda entry: None)
    frame_dim, action_dim = int(z_t.shape[1]), int(actions.shape[1])
    source = torch.from_numpy(np.ascontiguousarray(z_t, dtype=np.float32))
    target = torch.from_numpy(np.ascontiguousarray(z_next, dtype=np.float32)) - source
    action_tensor = torch.from_numpy(np.ascontiguousarray(actions, dtype=np.float32))
    train_index = torch.from_numpy(np.flatnonzero(train).astype(np.int64))
    holdout_index = torch.from_numpy(np.flatnonzero(holdout).astype(np.int64))
    n_train = len(train_index)
    if n_train < config.batch_size or len(holdout_index) == 0:
        raise ValueError("training needs at least one batch and a non-empty holdout set")
    horizon = run.schedule_steps or run.max_steps

    latest = Path(checkpoint_dir) / "latest.pt" if checkpoint_dir is not None else None
    if latest is not None:
        latest.parent.mkdir(parents=True, exist_ok=True)

    def attempt(use_bf16: bool) -> dict:
        dtype = "bf16" if use_bf16 else "fp32"
        torch.manual_seed(config.seed)
        generator = np.random.default_rng(config.seed)
        model = _predictor_class()(frame_dim, action_dim, config.width, config.n_blocks, config.n_heads)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.peak_lr, weight_decay=config.weight_decay)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: learning_rate(step, config, horizon) / config.peak_lr)
        state = {
            "step": 0, "elapsed_s": 0.0, "best": math.inf, "best_step": 0, "best_state": None,
            "history": [], "no_improve": 0, "resumed_from": None, "stopped_by": None, "order": None, "cursor": 0,
        }
        if resume and latest is not None and latest.exists():
            saved = torch.load(latest, map_location="cpu", weights_only=False)
            if saved["config"] != asdict(config):
                raise ValueError("latest.pt was written for another config")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            torch.set_rng_state(saved["torch_rng"])
            generator.bit_generator.state = saved["numpy_rng"]
            state.update(
                step=saved["step"], elapsed_s=saved["elapsed_s"], best=saved["best_holdout_loss"],
                best_step=saved["best_step"], best_state=saved["best_state"], history=saved["history"],
                no_improve=saved["evals_without_improvement"], resumed_from=saved["step"],
                stopped_by=saved["stopped_by"] if saved.get("finished") else None,
                order=saved.get("order"), cursor=saved.get("cursor", 0),
            )
        session_start = time.perf_counter()

        def elapsed() -> float:
            return state["elapsed_s"] + time.perf_counter() - session_start

        def evaluate() -> float:
            model.eval()
            total = 0.0
            with torch.inference_mode():
                for start in range(0, len(holdout_index), 256):
                    index = holdout_index[start:start + 256]
                    prediction = model(source[index][:, None, :], None, action_tensor[index])
                    total += float(((prediction - target[index]) ** 2).mean()) * len(index)
            return total / len(holdout_index)

        def record(train_loss: float | None) -> None:
            loss = evaluate()
            if not math.isfinite(loss):
                raise _TrainingAborted(f"the holdout loss is not finite at step {state['step']}")
            improved = loss < state["best"]
            if improved:
                state.update(best=loss, best_step=state["step"], no_improve=0)
                state["best_state"] = copy.deepcopy(model.state_dict())
            else:
                state["no_improve"] += 1
            entry = {
                "event": "eval", "step": state["step"], "train_loss": train_loss, "holdout_loss": loss,
                "lr": float(optimizer.param_groups[0]["lr"]), "elapsed_s": round(elapsed(), 1),
                "best": improved, "dtype": dtype,
            }
            state["history"].append(entry)
            emit(entry)

        def save_latest() -> None:
            if latest is None:
                return
            payload = {
                "format": "hindsight-latest-1", "config": asdict(config), "dtype": dtype,
                "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "step": state["step"], "elapsed_s": elapsed(), "best_holdout_loss": state["best"],
                "best_step": state["best_step"], "best_state": state["best_state"], "history": state["history"],
                "evals_without_improvement": state["no_improve"],
                "order": state["order"], "cursor": state["cursor"],
                "torch_rng": torch.get_rng_state(), "numpy_rng": generator.bit_generator.state,
                "finished": state["stopped_by"] is not None, "stopped_by": state["stopped_by"],
            }
            temporary = latest.with_name(latest.name + ".tmp")
            torch.save(payload, temporary)
            os.replace(temporary, latest)

        emit({"event": "resume", "step": state["resumed_from"], "dtype": dtype} if state["resumed_from"] is not None
             else {"event": "start", "dtype": dtype})
        order, cursor = state["order"], state["cursor"]
        if state["stopped_by"] is None:
            if state["step"] == 0:
                record(None)
            window: list[float] = []
            while state["stopped_by"] is None:
                if state["step"] >= run.max_steps:
                    state["stopped_by"] = "max_steps"
                    break
                if elapsed() >= run.max_seconds:
                    state["stopped_by"] = "time_cap"
                    break
                if order is None or cursor + config.batch_size > n_train:
                    order = torch.from_numpy(generator.permutation(n_train))  # a new pass over the training set
                    cursor = 0
                index = train_index[order[cursor:cursor + config.batch_size]]
                cursor += config.batch_size
                state["order"], state["cursor"] = order, cursor
                model.train()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                    prediction = model(source[index][:, None, :], None, action_tensor[index])
                    loss = ((prediction.float() - target[index]) ** 2).mean()
                if not bool(torch.isfinite(loss)):
                    raise _TrainingAborted(f"the training loss is not finite at step {state['step'] + 1}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                optimizer.step()
                scheduler.step()
                state["step"] += 1
                window.append(float(loss.detach()))
                if state["step"] % run.eval_every == 0:
                    record(sum(window) / len(window))
                    window = []
                    if state["no_improve"] >= run.patience_evals:
                        state["stopped_by"] = "patience"
                    elif use_bf16 and state["best_step"] == 0 and state["step"] >= run.fallback_evals * run.eval_every:
                        raise _TrainingAborted(f"the holdout loss has not improved after {state['step']} bf16 steps")
                if state["step"] % run.checkpoint_every == 0:
                    save_latest()
        state["elapsed_s"] = elapsed()
        save_latest()
        return {"model": model, **state}

    dtype_used = "bf16" if config.dtype == "bf16" else "fp32"
    try:
        outcome = attempt(dtype_used == "bf16")
    except _TrainingAborted as error:
        if dtype_used != "bf16":
            raise
        emit({"event": "fallback", "reason": str(error), "dtype": "fp32"})
        if latest is not None and latest.exists():
            latest.unlink()
        dtype_used = "fp32"
        outcome = attempt(False)
    model = outcome["model"]
    if outcome["best_state"] is not None:
        model.load_state_dict(outcome["best_state"])
    model.eval().requires_grad_(False)
    emit({
        "event": "done", "best_step": outcome["best_step"], "best_holdout_loss": outcome["best"],
        "stopped_by": outcome["stopped_by"], "dtype": dtype_used, "steps": outcome["step"],
        "elapsed_s": round(outcome["elapsed_s"], 1),
    })
    return TrainResult(
        model=model, history=outcome["history"], best_step=outcome["best_step"],
        best_holdout_loss=outcome["best"], dtype_used=dtype_used, stopped_by=outcome["stopped_by"],
        elapsed_s=outcome["elapsed_s"], resumed_from=outcome["resumed_from"],
    )


def _dataset_name(env: "CounterfactualEnv") -> str:
    name = type(env).__name__
    return name.lower().removesuffix("env") or name.lower()


def _load_or_collect(env: "CounterfactualEnv", n_episodes: int, seed: int):
    """The saved dataset of this env, size and seed when it exists; otherwise a newly collected one."""
    path = DATA_ROOT / f"{_dataset_name(env)}_n{n_episodes}_seed{seed}"
    if (path / "meta.json").exists():
        data = dataset.load(path)
        if (data.meta.get("env") == type(env).__name__ and data.meta.get("n_episodes") == n_episodes
                and data.meta.get("seed") == seed):
            return data, path, True
        print(f"hindsight: {path} holds a different dataset; collecting {n_episodes} episodes with seed {seed}")
    else:
        print(f"hindsight: no dataset at {path}; collecting {n_episodes} episodes with seed {seed}")
    data = dataset.collect(env, n_episodes=n_episodes, seed=seed)
    dataset.save(data, path)
    return data, path, False


def _episode_index(data) -> np.ndarray:
    """Index of the episode of every transition. One-step episodes only, so far."""
    if data.meta.get("n_transitions") == data.meta.get("n_episodes"):
        return np.arange(len(data))
    raise NotImplementedError("the holdout split by episode index needs one-step episodes; this dataset has several steps per episode")


def _embeddings(data, encoder: str, cache: Path):
    """Source and outcome embeddings as ``(2N, dim)``: rows 0..N-1 are the source frames.

    The frozen encoder runs in fp32 with batches of 16. A cache that matches the
    dataset is used; otherwise the frames are encoded and cached.
    """
    n = len(data)
    if cache.exists():
        embeddings = np.load(cache)
        if embeddings.ndim == 2 and embeddings.shape[0] == 2 * n and embeddings.dtype == np.float32:
            return embeddings, None
        print(f"hindsight: {cache} does not match the dataset; encoding the frames again")
    start = time.perf_counter()
    frozen = get_encoder(encoder)
    embeddings = np.concatenate([
        frozen.encode(data.frames, batch_size=16),
        frozen.encode(data.next_frames, batch_size=16),
    ]).astype(np.float32)
    seconds = time.perf_counter() - start
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, embeddings)
    print(f"hindsight: encoded {2 * n} frames in {seconds:.0f} s ({1e3 * seconds / (2 * n):.0f} ms per frame)")
    return embeddings, seconds


def _extra_readout_frames(env, n: int, seed: int, cache_dir: Path, encoder: str, margin: float = 0.04):
    """Up to ``n`` factual frames with free state labels, for the readout. No action is taken.

    States are uniform over the unit square minus ``margin``, so they cover it.
    The frames are rendered and encoded in batches and not stored; the embeddings
    and their labels are cached next to the dataset.
    """
    stem = cache_dir / f"readout_extra_n{n}_seed{seed}_{encoder}"
    embeddings_path, states_path = stem.with_name(stem.name + "_embeddings.npy"), stem.with_name(stem.name + "_states.npy")
    if embeddings_path.exists() and states_path.exists():
        return np.load(embeddings_path), np.load(states_path), 0.0
    renderer = copy.deepcopy(env)
    frozen = get_encoder(encoder)
    states = np.random.default_rng(seed + 1).uniform(margin, 1.0 - margin, size=(n, 2))
    embeddings = np.empty((n, frozen.dim), dtype=np.float32)
    start = time.perf_counter()
    for begin in range(0, n, 16):
        batch = states[begin:begin + 16]
        frames = np.stack([renderer.reset(options={"state": state})[0] for state in batch])
        embeddings[begin:begin + len(batch)] = frozen.encode(frames, batch_size=16)
    seconds = time.perf_counter() - start
    np.save(embeddings_path, embeddings)
    np.save(states_path, states)
    print(f"hindsight: rendered and encoded {n} extra readout frames in {seconds:.0f} s")
    return embeddings, states, seconds


def _readout_metrics(readout, embeddings: np.ndarray, states: np.ndarray, frame_size: int) -> dict:
    """Error in pixels per axis and R2 per axis of a readout on labelled frames."""
    predicted = readout(embeddings)
    error = np.sqrt(((states - predicted) ** 2).mean(axis=0))
    residual = ((states - predicted) ** 2).sum(axis=0)
    total = ((states - states.mean(axis=0)) ** 2).sum(axis=0)
    return {"error_px": (error * frame_size).round(3).tolist(), "r2": (1.0 - residual / total).round(5).tolist()}


@dataclass
class Predictor:
    """A fitted factual predictor: frozen encoder, ``mu`` network, frozen readout."""

    config: PredictorConfig
    encoder_name: str = "dinov2-s"
    factual_holdout_loss: float = float("nan")  # set by fit_predictor
    model: Any = None  # torch module with the weights of the best step
    readout_model: Any = None  # hindsight.counterfactual.Readout
    action_dim: int = 0
    frame_dim: int = 0
    run_info: dict = field(default_factory=dict)
    _encoder: Any = field(default=None, repr=False, compare=False)

    def encode(self, frames: np.ndarray, batch_size: int = 16) -> np.ndarray:
        """Frozen-encoder embeddings: ``(N, H, W, 3)`` uint8 -> ``(N, dim)`` float32."""
        if self._encoder is None:
            self._encoder = get_encoder(self.encoder_name)
        return self._encoder.encode(frames, batch_size=batch_size)

    def mu(
        self,
        z_t: np.ndarray,
        action: Action,
        *,
        context: np.ndarray | None = None,
        past_actions: Action | None = None,
    ) -> np.ndarray:
        """Predicted next-feature embedding: ``mu(H, a) = z_t + d(H, a)``.

        Args:
            z_t: ``(N, dim)`` or ``(dim,)`` embeddings of the source frame.
            action: ``(N, A)`` or ``(A,)`` query actions.
            context, past_actions: the older frames and actions when ``k > 1`` (not implemented yet).
        """
        import torch

        if self.model is None:
            raise RuntimeError("this Predictor holds no trained model")
        if context is not None or past_actions is not None or self.config.context_frames != 1:
            raise NotImplementedError("context_frames 2 and 3 need multi-step episodes; only k = 1 is trained so far")
        z = np.asarray(z_t, dtype=np.float32)
        a = np.asarray(action, dtype=np.float32)
        single = z.ndim == 1
        z = z[None] if single else z
        a = a[None] if a.ndim == 1 else a
        if z.shape[-1] != self.frame_dim or a.shape[-1] != self.action_dim:
            raise ValueError(f"expected embeddings of width {self.frame_dim} and actions of width {self.action_dim}")
        with torch.inference_mode():
            displacement = self.model(torch.from_numpy(z)[:, None, :], None, torch.from_numpy(a)).numpy()
        mu = z + displacement
        return mu[0] if single else mu

    def readout(self, z: np.ndarray) -> np.ndarray:
        """Frozen readout ``pi``: feature embeddings -> physical-state estimate."""
        if self.readout_model is None:
            raise RuntimeError("this Predictor holds no fitted readout")
        return self.readout_model(z)


def save_predictor(predictor: Predictor, path: str | Path) -> None:
    """Write a predictor: best weights, readout and run information."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "hindsight-predictor-1", "config": asdict(predictor.config), "encoder": predictor.encoder_name,
        "action_dim": predictor.action_dim, "frame_dim": predictor.frame_dim,
        "factual_holdout_loss": predictor.factual_holdout_loss, "model": predictor.model.state_dict(),
        "readout": predictor.readout_model.to_state(), "run_info": predictor.run_info,
    }
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_predictor(path: str | Path) -> Predictor:
    """Read a predictor written by ``save_predictor``."""
    import torch

    from .counterfactual import Readout

    saved = torch.load(path, map_location="cpu", weights_only=False)
    config = PredictorConfig(**saved["config"])
    model = _predictor_class()(saved["frame_dim"], saved["action_dim"], config.width, config.n_blocks, config.n_heads)
    model.load_state_dict(saved["model"])
    model.eval().requires_grad_(False)
    return Predictor(
        config=config, encoder_name=saved["encoder"], factual_holdout_loss=saved["factual_holdout_loss"],
        model=model, readout_model=Readout(saved["readout"]), action_dim=saved["action_dim"],
        frame_dim=saved["frame_dim"], run_info=saved.get("run_info", {}),
    )


def fit_predictor(
    env: "CounterfactualEnv",
    encoder: str = "dinov2-s",
    n_episodes: int = 8000,
    context_frames: int = 1,
    seed: int = 0,
) -> Predictor:
    """Train the factual predictor and its readout on factual episodes of ``env``.

    The dataset ``data/<env>_n<n_episodes>_seed<seed>`` is loaded when it exists
    and collected otherwise. Every tenth episode, by index, is the factual
    holdout; the others train. The frames are embedded by the frozen encoder
    (a cache sits next to the dataset). ``mu`` is trained with the recipe in
    ``PredictorConfig`` and the limits in ``RUN``; the delivered step has the
    lowest factual holdout loss. The readout is an MLP fitted on the source and
    outcome frames of the training episodes, with a tenth of them choosing the
    epoch.

    The data-collection policy never reacts to the hidden disturbance, the
    ``disturbances`` array is never read, and no counterfactual outcome is
    computed. Checkpoints and the JSONL log go to ``RUN.checkpoint_root``; when
    ``latest.pt`` exists there, the run resumes from it.

    Args:
        env: environment following ``hindsight.envs.CounterfactualEnv``.
        encoder: key of ``hindsight.encoders.ENCODERS``.
        n_episodes: number of factual episodes.
        context_frames: ``k``, the number of source frames the predictor sees.
        seed: seeds collection, initialization, shuffling and the readout.

    Returns:
        The fitted ``Predictor``.
    """
    from .counterfactual import fit_readout

    run = RUN
    if context_frames != 1:
        raise NotImplementedError("context_frames 2 and 3 need multi-step episodes; only k = 1 is trained so far")
    config = PredictorConfig(context_frames=context_frames, seed=seed)
    data, data_path, loaded = _load_or_collect(env, n_episodes, seed)
    episode = _episode_index(data)
    holdout = episode % 10 == 0
    train = ~holdout
    n = len(data)
    embeddings, encode_s = _embeddings(data, encoder, data_path / f"embeddings_{encoder}.npy")
    name = _dataset_name(env)
    checkpoint_dir = run.checkpoint_root / f"{name}_n{n_episodes}_seed{seed}_k{context_frames}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_path = checkpoint_dir / "log.jsonl"

    def log(entry: dict) -> None:
        with log_path.open("a") as handle:
            handle.write(json.dumps(entry) + "\n")
        if entry.get("event") == "eval":
            shown = "n/a" if entry["train_loss"] is None else f"{entry['train_loss']:.5f}"
            print(f"step {entry['step']:>6}  train {shown}  holdout {entry['holdout_loss']:.5f}  "
                  f"lr {entry['lr']:.2e}  {entry['elapsed_s']:.0f} s", flush=True)

    run_settings = {key: (str(value) if isinstance(value, Path) else value) for key, value in asdict(run).items()}
    log({"event": "config", "config": asdict(config), "run": run_settings, "data": str(data_path),
         "dataset_loaded": loaded, "encode_s": encode_s, "n_train": int(train.sum()),
         "n_holdout": int(holdout.sum())})
    result = train_predictor(
        embeddings[:n], embeddings[n:], data.actions, train, holdout, config,
        run=run, checkpoint_dir=checkpoint_dir, log=log,
    )

    # The readout is fitted on the source and outcome frames of the training episodes.
    # Every tenth training episode, by rank, is the validation split that chooses the epoch.
    rank = np.cumsum(train) - 1
    validation = train & (rank % 10 == 9)
    fitting = train & ~validation

    def frames(mask):
        return np.concatenate([embeddings[:n][mask], embeddings[n:][mask]])

    def labels(mask):
        return np.concatenate([data.states[mask], data.next_states[mask]])

    frame_size = int(data.frames.shape[1])
    readout = fit_readout(
        frames(fitting), labels(fitting), val_embeddings=frames(validation), val_states=labels(validation), seed=seed
    )
    x_holdout, y_holdout = frames(holdout), labels(holdout)
    fits = [dict(fit=1, train_frames=int(2 * fitting.sum()), validation_frames=int(2 * validation.sum()),
                 extra_frames=0, **_readout_metrics(readout, x_holdout, y_holdout, frame_size))]
    if max(fits[0]["error_px"]) > run.readout_error_limit_px and run.extra_readout_frames > 0:
        # Factual frames with free state labels join the fitting set only; validation and holdout stay as they are.
        extra_x, extra_y, extra_s = _extra_readout_frames(env, run.extra_readout_frames, seed, data_path, encoder)
        readout = fit_readout(
            np.concatenate([frames(fitting), extra_x]), np.concatenate([labels(fitting), extra_y]),
            val_embeddings=frames(validation), val_states=labels(validation), seed=seed,
        )
        fits.append(dict(fit=2, train_frames=int(2 * fitting.sum()) + len(extra_x),
                         validation_frames=int(2 * validation.sum()), extra_frames=len(extra_x),
                         extra_encode_s=round(extra_s, 1), **_readout_metrics(readout, x_holdout, y_holdout, frame_size)))
    for entry in fits:
        log({"event": "readout", **entry})

    predictor = Predictor(
        config=config, encoder_name=encoder, factual_holdout_loss=result.best_holdout_loss, model=result.model,
        readout_model=readout, action_dim=int(data.actions.shape[1]), frame_dim=int(embeddings.shape[1]),
        run_info={
            "data": str(data_path), "dataset_loaded": loaded, "encode_s": encode_s,
            "n_train": int(train.sum()), "n_holdout": int(holdout.sum()), "dtype_used": result.dtype_used,
            "stopped_by": result.stopped_by, "best_step": result.best_step,
            "best_holdout_loss": result.best_holdout_loss, "elapsed_s": round(result.elapsed_s, 1),
            "resumed_from": result.resumed_from, "history": result.history, "readout_fits": fits,
            "checkpoint": str(checkpoint_dir / "best.pt"),
        },
    )
    save_predictor(predictor, checkpoint_dir / "best.pt")
    (checkpoint_dir / "summary.json").write_text(json.dumps(
        {"config": asdict(predictor.config), "run": run_settings, "run_info": predictor.run_info}, indent=2
    ))
    print(f"hindsight: best factual holdout loss {result.best_holdout_loss:.5f} at step {result.best_step} "
          f"({result.dtype_used}, stopped by {result.stopped_by}, {result.elapsed_s:.0f} s); "
          f"checkpoint {checkpoint_dir / 'best.pt'}", flush=True)
    for entry in fits:
        print(f"hindsight: readout fit {entry['fit']}: holdout error {entry['error_px']} px, R2 {entry['r2']}", flush=True)
    return predictor
