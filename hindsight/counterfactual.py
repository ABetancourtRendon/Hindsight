"""Counterfactual correction: eq. 6 (feature space) and eq. 7 (after readout).

The readout ``pi`` that eq. 7 needs is fitted here as well, on factual frames
that carry physical-state labels.
"""
from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING

import numpy as np

from .predictor import Action

if TYPE_CHECKING:
    from .predictor import Predictor, Transition


DEFAULT_HIDDEN = (512, 256)
"""Hidden widths of the readout. An empty tuple is a linear readout."""


def _readout_mlp(input_dim: int, output_dim: int, hidden: tuple[int, ...] = DEFAULT_HIDDEN):
    """``in -> hidden[0] -> ... -> out`` with GELU between the layers; the default is in -> 512 -> 256 -> out.

    torch is imported here so the package loads without it.
    """
    import torch
    from torch import nn

    layers: list = []
    width = input_dim
    for hidden_width in hidden:
        layers += [nn.Linear(width, hidden_width), nn.GELU()]
        width = hidden_width
    layers.append(nn.Linear(width, output_dim))
    return nn.Sequential(*layers)


class Readout:
    """Frozen readout ``pi``: an MLP from a feature embedding to a physical-state estimate.

    Inputs and outputs are standardized with the statistics of the fitting
    frames. Call it with ``(N, dim)`` or ``(dim,)`` arrays; it returns ``(N, S)``
    or ``(S,)`` float32 arrays. ``state`` is what ``to_state`` returns.
    """

    def __init__(self, state: dict):
        self.state = copy.deepcopy(state)
        self._model = None

    @property
    def input_dim(self) -> int:
        return int(len(self.state["x_mean"]))

    @property
    def output_dim(self) -> int:
        return int(len(self.state["y_mean"]))

    def _load(self):
        if self._model is None:
            import torch

            self._model = _readout_mlp(self.input_dim, self.output_dim, tuple(self.state.get("hidden", DEFAULT_HIDDEN)))
            weights = {name: torch.from_numpy(np.asarray(weight)) for name, weight in self.state["weights"].items()}
            self._model.load_state_dict(weights)
            self._model.eval().requires_grad_(False)
            self._x_mean = torch.from_numpy(np.asarray(self.state["x_mean"], dtype=np.float32))
            self._x_std = torch.from_numpy(np.asarray(self.state["x_std"], dtype=np.float32))
            self._y_mean = torch.from_numpy(np.asarray(self.state["y_mean"], dtype=np.float32))
            self._y_std = torch.from_numpy(np.asarray(self.state["y_std"], dtype=np.float32))
        return self._model

    def __call__(self, embeddings: np.ndarray) -> np.ndarray:
        import torch

        model = self._load()
        z = np.asarray(embeddings, dtype=np.float32)
        single = z.ndim == 1
        if single:
            z = z[None]
        if z.ndim != 2 or z.shape[-1] != self.input_dim:
            raise ValueError(f"expected embeddings with shape (N, {self.input_dim}) or ({self.input_dim},)")
        if not np.all(np.isfinite(z)):
            raise ValueError("the readout needs finite embeddings; a NaN or Inf reached it")
        with torch.inference_mode():
            standardized = (torch.from_numpy(z) - self._x_mean) / self._x_std
            output = model(standardized) * self._y_std + self._y_mean
        output = output.numpy()
        return output[0] if single else output

    def to_state(self) -> dict:
        """Weights and standardization constants as plain arrays; ``Readout(state)`` restores it."""
        return copy.deepcopy(self.state)


def fit_readout(
    embeddings: np.ndarray,
    states: np.ndarray,
    *,
    val_embeddings: np.ndarray | None = None,
    val_states: np.ndarray | None = None,
    seed: int = 0,
    epochs: int = 300,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    hidden: tuple[int, ...] = DEFAULT_HIDDEN,
) -> Readout:
    """Fit the readout ``pi``: an MLP on standardized inputs and standardized outputs.

    Architecture in -> 512 -> 256 -> out with GELU (other widths with ``hidden``);
    AdamW with learning rate 1e-3 and weight decay 1e-4; 300 passes over the
    frames. With a validation split, the epoch with the lowest validation
    squared error is kept; without one, the last epoch is kept. Only factual
    frames with state labels are used. The widths are stored with the weights,
    so ``Readout(state)`` rebuilds the same network.

    Args:
        embeddings: ``(N, dim)`` frozen-encoder embeddings of factual frames.
        states: ``(N, S)`` physical-state labels of the same frames.
        val_embeddings, val_states: the validation split that chooses the epoch.
        seed: seeds initialization and shuffling.
        hidden: widths of the hidden layers; ``()`` is a linear readout.
    """
    import torch

    x = np.asarray(embeddings, dtype=np.float32)
    y = np.asarray(states, dtype=np.float32)
    if x.shape[0] != y.shape[0]:
        raise ValueError("embeddings and states must hold the same number of frames")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError(
            "fit_readout needs finite values: a NaN or Inf in the embeddings or the state labels "
            "would poison the weights and every later prediction silently"
        )
    # A variance floor, not an epsilon: a constant input dimension (std = 0 + 1e-8)
    # would amplify any out-of-distribution jitter through standardization by ~1e8.
    x_mean, x_std = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
    y_mean, y_std = y.mean(axis=0), np.maximum(y.std(axis=0), 1e-6)

    def standardized_inputs(values):
        return torch.from_numpy((np.asarray(values, dtype=np.float32) - x_mean) / x_std)

    def standardized_outputs(values):
        return torch.from_numpy((np.asarray(values, dtype=np.float32) - y_mean) / y_std)

    torch.manual_seed(seed)
    model = _readout_mlp(x.shape[1], y.shape[1], tuple(int(width) for width in hidden))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(standardized_inputs(x), standardized_outputs(y)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    has_validation = val_embeddings is not None and val_states is not None
    if has_validation:
        val_x, val_y = standardized_inputs(val_embeddings), torch.from_numpy(np.asarray(val_states, dtype=np.float32))
    best = (math.inf, None, epochs - 1)
    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = ((model(batch_x) - batch_y) ** 2).mean()
            loss.backward()
            optimizer.step()
        if has_validation:
            model.eval()
            with torch.inference_mode():
                prediction = model(val_x) * torch.from_numpy(y_std) + torch.from_numpy(y_mean)
                validation = float(((prediction - val_y) ** 2).mean())
            if validation < best[0]:
                best = (validation, copy.deepcopy(model.state_dict()), epoch)
    if best[1] is not None:
        model.load_state_dict(best[1])
    state = {
        "weights": {name: weight.detach().numpy().copy() for name, weight in model.state_dict().items()},
        "hidden": tuple(int(width) for width in hidden),
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
        "epochs": epochs,
        "n_frames": int(len(x)),
        "best_epoch": best[2] if has_validation else epochs - 1,
        "validation_mse": best[0] if has_validation else None,
    }
    return Readout(state)


MODES = ("feature", "readout")


def correction_terms(
    predictor: "Predictor",
    z_t: np.ndarray,
    z_next: np.ndarray,
    action: Action,
    alt_action: Action,
    mode: str = "readout",
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The three terms of the correction for ``(N, dim)`` embeddings and ``(N, A)`` actions.

    The correction is ``outcome + alternative - factual`` in both modes. Which
    space the terms live in is what sets the modes apart:

    - ``mode="feature"`` (eq. 6): embeddings
      ``(z_{t+1}, mu(z_t, a'), mu(z_t, a))``.
    - ``mode="readout"`` (eq. 7): state estimates, each term read out on its own,
      ``(pi(z_{t+1}), pi(mu(z_t, a')), pi(mu(z_t, a)))``.

    ``hindsight.counterfactual`` is this function for one transition.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    z_t = np.asarray(z_t, dtype=np.float32)
    action = np.asarray(action, dtype=np.float32)
    alt_action = np.asarray(alt_action, dtype=np.float32)
    if action.shape != alt_action.shape or len(action) != len(z_t):
        raise ValueError("z_t, action and alt_action must hold the same number of events")

    def predicted(query: np.ndarray) -> np.ndarray:
        return np.concatenate([
            predictor.mu(z_t[start:start + batch_size], query[start:start + batch_size])
            for start in range(0, len(z_t), batch_size)
        ])

    factual = predicted(action)
    alternative = predicted(alt_action)
    if mode == "feature":
        return z_next, alternative, factual
    return predictor.readout(z_next), predictor.readout(alternative), predictor.readout(factual)


def counterfactual(
    predictor: "Predictor",
    transition: "Transition",
    alt_action: Action,
    mode: str = "readout",
) -> np.ndarray:
    """Outcome of ``alt_action`` under the transition's realized disturbance.

    The observed outcome carries the realized disturbance; the world model
    carries the action. The transition's action must be the one that was
    actually taken.

    ``mode="feature"`` (eq. 6, needs no state labels)::

        z_hat = z_{t+1} + mu(z_t, a') - mu(z_t, a)

    ``mode="readout"`` (eq. 7, needs the fitted readout ``pi``)::

        s_hat = pi(z_{t+1}) + pi(mu(z_t, a')) - pi(mu(z_t, a))

    Args:
        predictor: fitted predictor with its frozen encoder and readout.
        transition: one factual transition (source frame, factual action, outcome frame).
        alt_action: the alternative action ``a'``.
        mode: ``"readout"`` or ``"feature"``.

    Returns:
        Feature embedding (``mode="feature"``) or physical-state estimate
        (``mode="readout"``).

    Only the frames and the factual action of the transition are used; its
    state labels are never read.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    frames = np.asarray(transition.frames)
    if frames.ndim != 4:
        raise ValueError("transition.frames must have shape (k, H, W, 3)")
    action = np.asarray(transition.action, dtype=np.float32)
    alt_action = np.asarray(alt_action, dtype=np.float32)
    if action.shape != alt_action.shape:
        raise ValueError(f"alt_action must have shape {action.shape}, got {alt_action.shape}")
    # The source frame at time t is the last context frame.
    z_t = predictor.encode(np.ascontiguousarray(frames[-1:]))[0]
    z_next = predictor.encode(np.ascontiguousarray(transition.next_frame, dtype=np.uint8)[None])[0]
    outcome, alternative, factual = correction_terms(
        predictor, z_t[None], z_next[None], action[None], alt_action[None], mode
    )
    return (outcome + alternative - factual)[0]
