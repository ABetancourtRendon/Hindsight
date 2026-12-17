"""The correction on synthetic and real predictors: eq. 6 in feature space, eq. 7 after the readout."""
from __future__ import annotations

import numpy as np
import pytest
import torch

import hindsight
from hindsight.counterfactual import Readout, correction_terms, fit_readout
from hindsight.predictor import Predictor, PredictorConfig, Transition, _predictor_class

FRAME_SCALE = 80.0  # a frame holds an embedding as uint8: pixel value = 80 * coordinate


class SyntheticPredictor:
    """``mu(z, a) = z + scale * a`` on 2-d features and a readout given as a function.

    ``encode`` turns a ``(1, 1, 1, 2)`` uint8 frame into its two values over 80,
    so a test can state an embedding exactly.
    """

    def __init__(self, scale: float = 1.0, readout=None):
        self.scale = scale
        self.readout_fn = readout or (lambda z: z)

    def encode(self, frames, batch_size: int = 16):
        return np.asarray(frames, dtype=np.float64).reshape(len(frames), -1)[:, :2] / FRAME_SCALE

    def mu(self, z_t, action, **_):
        return np.asarray(z_t, dtype=np.float64) + self.scale * np.asarray(action, dtype=np.float64)

    def readout(self, z):
        return self.readout_fn(np.asarray(z, dtype=np.float64))


def frame(z) -> np.ndarray:
    """The uint8 frame whose embedding is ``z``."""
    return np.round(np.asarray(z, dtype=np.float64) * FRAME_SCALE).astype(np.uint8)


def transition(z_t, action, z_next) -> Transition:
    return Transition(
        frames=frame(z_t)[None, None, None, :],
        action=np.asarray(action, dtype=np.float32),
        next_frame=frame(z_next)[None, None, :],
    )


Z_T, A, A_PRIME, Z_NEXT = np.array([1.0, 2.0]), np.array([1.0, -1.0]), np.array([0.5, 0.5]), np.array([1.5, 2.5])
# mu(z, a) = z + 0.5 a on this transition.
MU_FACTUAL = np.array([1.5, 1.5])
MU_ALT = np.array([1.25, 2.25])


def test_feature_mode_is_equation_6():
    estimate = hindsight.counterfactual(SyntheticPredictor(scale=0.5), transition(Z_T, A, Z_NEXT), A_PRIME, mode="feature")
    np.testing.assert_allclose(estimate, Z_NEXT + MU_ALT - MU_FACTUAL)
    np.testing.assert_allclose(estimate, [1.25, 3.25])


def test_readout_mode_is_equation_7():
    affine = lambda z: 2.0 * z + 1.0  # noqa: E731
    predictor = SyntheticPredictor(scale=0.5, readout=affine)
    estimate = hindsight.counterfactual(predictor, transition(Z_T, A, Z_NEXT), A_PRIME, mode="readout")
    np.testing.assert_allclose(estimate, affine(Z_NEXT) + affine(MU_ALT) - affine(MU_FACTUAL))
    np.testing.assert_allclose(estimate, [3.5, 7.5])


def test_default_mode_is_readout():
    predictor = SyntheticPredictor(scale=0.5, readout=lambda z: 2.0 * z + 1.0)
    given = hindsight.counterfactual(predictor, transition(Z_T, A, Z_NEXT), A_PRIME)
    explicit = hindsight.counterfactual(predictor, transition(Z_T, A, Z_NEXT), A_PRIME, mode="readout")
    np.testing.assert_array_equal(given, explicit)


def test_exact_world_is_recovered_in_both_modes():
    """``z_next = z_t + a + d``: the outcome of ``a'`` under the same ``d`` is ``z_t + a' + d``."""
    d = np.array([0.25, -0.5])
    z_next = Z_T + A + d
    predictor = SyntheticPredictor(scale=1.0)  # exact: mu(z, a) = z + a
    tr = transition(Z_T, A, z_next)
    expected = Z_T + A_PRIME + d
    np.testing.assert_allclose(hindsight.counterfactual(predictor, tr, A_PRIME, mode="feature"), expected)
    np.testing.assert_allclose(hindsight.counterfactual(predictor, tr, A_PRIME, mode="readout"), expected)
    np.testing.assert_allclose(expected, [1.75, 2.0])


@pytest.mark.parametrize("mode", ["embedding", "READOUT", None])
def test_unknown_mode_is_rejected(mode):
    with pytest.raises(ValueError, match="mode must be one of"):
        hindsight.counterfactual(SyntheticPredictor(), transition(Z_T, A, Z_NEXT), A_PRIME, mode=mode)


def test_mismatched_alt_action_is_rejected():
    with pytest.raises(ValueError, match="alt_action must have shape"):
        hindsight.counterfactual(SyntheticPredictor(), transition(Z_T, A, Z_NEXT), np.zeros(3))


def test_state_labels_of_the_transition_are_never_read():
    class Label:
        def __array__(self, *args, **kwargs):
            raise AssertionError("a state label was read")

    tr = transition(Z_T, A, Z_NEXT)
    tr.state, tr.next_state = Label(), Label()
    predictor = SyntheticPredictor(scale=1.0)
    for mode in ("feature", "readout"):
        # z_next + mu(z_t, a') - mu(z_t, a) = z_next + a' - a for the exact model.
        np.testing.assert_allclose(hindsight.counterfactual(predictor, tr, A_PRIME, mode=mode), Z_NEXT + A_PRIME - A)


class FrameEncoder:
    """Stands in for the frozen encoder: the first 8 values of a frame over 80."""

    dim = 8

    def encode(self, frames, batch_size: int = 16):
        return np.asarray(frames, dtype=np.float32).reshape(len(frames), -1)[:, : self.dim] / FRAME_SCALE


def real_predictor(seed: int = 0) -> Predictor:
    """A small real predictor: a width-64 ``mu`` network and a readout fitted on random labelled embeddings."""
    torch.manual_seed(seed)
    config = PredictorConfig(width=64, n_heads=1)
    frame_dim, action_dim = 8, 2
    model = _predictor_class()(frame_dim, action_dim, config.width, config.n_blocks, config.n_heads)
    model.eval().requires_grad_(False)
    rng = np.random.default_rng(seed)
    readout = fit_readout(rng.normal(size=(200, frame_dim)).astype(np.float32), rng.normal(size=(200, 2)).astype(np.float32), epochs=5)
    predictor = Predictor(
        config=config, model=model, readout_model=readout, action_dim=action_dim, frame_dim=frame_dim,
        factual_holdout_loss=0.0,
    )
    predictor._encoder = FrameEncoder()
    return predictor


def real_transition(z_t: np.ndarray, action: np.ndarray, z_next: np.ndarray) -> Transition:
    return Transition(
        frames=frame(z_t)[None, None, None, :], action=np.asarray(action, dtype=np.float32), next_frame=frame(z_next)[None, None, :]
    )


@pytest.mark.parametrize("hidden", [(), (64,), (256, 128, 64)])
def test_a_readout_keeps_its_hidden_widths(hidden):
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(200, 16)).astype(np.float32), rng.normal(size=(200, 2)).astype(np.float32)
    readout = fit_readout(x, y, epochs=2, hidden=hidden)
    assert readout.state["hidden"] == hidden
    assert [type(layer).__name__ for layer in readout._load()][::2] == ["Linear"] * (len(hidden) + 1)
    restored = Readout(readout.to_state())
    np.testing.assert_array_equal(restored(x), readout(x))


def test_a_readout_state_without_hidden_widths_is_the_default_network():
    # checkpoints written before the widths were stored
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(200, 16)).astype(np.float32), rng.normal(size=(200, 2)).astype(np.float32)
    readout = fit_readout(x, y, epochs=2)
    state = readout.to_state()
    del state["hidden"]
    restored = Readout(state)
    assert [layer.out_features for layer in restored._load() if isinstance(layer, torch.nn.Linear)] == [512, 256, 2]
    np.testing.assert_array_equal(restored(x), readout(x))


@pytest.mark.parametrize("mode, width", [("feature", 8), ("readout", 2)])
def test_public_api_on_a_real_predictor_matches_the_vectorised_terms(mode, width):
    predictor = real_predictor()
    rng = np.random.default_rng(1)
    z_t, z_next = rng.uniform(0.5, 2.0, size=(2, 8))
    action, alt_action = rng.uniform(-1.0, 1.0, size=(2, 2))
    estimate = hindsight.counterfactual(predictor, real_transition(z_t, action, z_next), alt_action, mode=mode)
    assert estimate.shape == (width,) and np.all(np.isfinite(estimate))
    encoded_t, encoded_next = predictor.encode(frame(z_t)[None]), predictor.encode(frame(z_next)[None])
    outcome, alternative, factual = correction_terms(
        predictor, encoded_t, encoded_next, action[None], alt_action[None], mode
    )
    np.testing.assert_allclose(estimate, (outcome + alternative - factual)[0], rtol=1e-5, atol=1e-6)


def test_the_factual_action_leaves_the_observed_outcome_unchanged():
    """With ``a' = a`` the two action terms of eq. 7 cancel and the estimate is ``pi(z_{t+1})``."""
    predictor = real_predictor()
    rng = np.random.default_rng(2)
    z_t, z_next = rng.uniform(0.5, 2.0, size=(2, 8))
    action = rng.uniform(-1.0, 1.0, size=2)
    tr = real_transition(z_t, action, z_next)
    estimate = hindsight.counterfactual(predictor, tr, tr.action, mode="readout")
    observed = predictor.readout(predictor.encode(tr.next_frame[None]))[0]
    np.testing.assert_allclose(estimate, observed, rtol=1e-5, atol=1e-6)  # up to the rounding of x + y - y
