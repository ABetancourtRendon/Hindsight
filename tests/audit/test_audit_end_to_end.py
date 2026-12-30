"""End-to-end ground-truth audit: the whole pipeline must recover a world whose
counterfactuals are known exactly, and planning on it must beat the bare model.

This is the strongest single check the audit can make: not "the loss went down"
but "the delivered product answers known-right answers with known-right numbers".
A real torch ``mu`` network is trained on a linear-additive world whose exact
counterfactual is computable in closed form; the frozen encoder is a stand-in
that carries the state in the frame, as ``test_counterfactual`` does.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from hindsight.counterfactual import counterfactual, fit_readout
from hindsight.metrics import counterfactual_r2
from hindsight.planning import hindsight_plan
from hindsight.predictor import Predictor, PredictorConfig, RunSettings, Transition, _predictor_class, train_predictor

FRAME_SCALE = 80.0  # frames carry the state as uint8: pixel value = 80 * coordinate
COMMAND_SPEED = 0.12  # displacement of a full command, in state units
NOISE = 0.05  # the realized disturbance, independent of the action; the regime eq. 7 targets
# (with a negligible disturbance the bare world model is nearly as good as the
# correction — its advantage exists exactly when the hidden disturbance matters)


class StateEncoder:
    """Stands in for the frozen encoder: dims 0-1 carry the state, dims 2-7 carry
    a varied low signal so no embedding dimension is constant (a dead dimension
    makes the readout's input standardization degenerate)."""

    dim = 8

    def encode(self, frames, batch_size: int = 16):
        flat = np.asarray(frames, dtype=np.float64).reshape(len(frames), -1)[:, :2] / FRAME_SCALE
        varied = np.tile(0.05 * flat + 0.02 * np.sin(7.0 * flat + np.arange(len(flat))[:, None]), (1, 3))
        return np.concatenate([flat, varied], axis=1).astype(np.float32)


def _frame(state: np.ndarray) -> np.ndarray:
    padded = np.zeros(8, dtype=np.float64)
    padded[:2] = state
    return np.round(padded * FRAME_SCALE).astype(np.uint8)


def _linear_world(rng: np.random.Generator, n: int):
    """A world where the exact counterfactual is known in closed form.

    ``z_next(a) = z_t + command_speed * a + disturbance``: the outcome of ``a'``
    under the same disturbance is ``z_next(a) + command_speed * (a' - a)``.
    """
    z_t = rng.uniform(0.2, 0.8, size=(n, 2)).astype(np.float32)
    actions = rng.uniform(-1, 1, size=(n, 2)).astype(np.float32)
    disturbance = rng.normal(0.0, NOISE, size=(n, 2)).astype(np.float32)
    z_next = z_t + COMMAND_SPEED * actions + disturbance
    return z_t, actions, z_next


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    rng = np.random.default_rng(0)
    n = 512
    z_t, actions, z_next = _linear_world(rng, n)
    holdout = np.arange(n) % 10 == 0
    train = ~holdout
    encoder = StateEncoder()

    def embeddings(rows):
        return encoder.encode(np.stack([_frame(row) for row in rows]))

    z_t_emb, z_next_emb = embeddings(z_t), embeddings(z_next)
    config = PredictorConfig(width=32, n_blocks=1, n_heads=1, dtype="fp32", seed=0)
    result = train_predictor(
        z_t_emb, z_next_emb, actions, train, holdout, config,
        run=RunSettings(max_steps=200, eval_every=50, patience_evals=4, fallback_evals=100,
                        checkpoint_root=tmp_path_factory.mktemp("ckpt")),
    )
    assert result.best_holdout_loss < NOISE ** 2 * 4, (
        f"the predictor failed to learn a linear world: holdout {result.best_holdout_loss}"
    )
    # readout: the embedding carries the state in its first two dims, so fitting
    # (embedding -> state) yields the identity on states
    train_rows = np.flatnonzero(train)
    readout = fit_readout(
        np.concatenate([z_t_emb[train_rows], z_next_emb[train_rows]]),
        np.concatenate([z_t[train_rows], z_next[train_rows]]),
        val_embeddings=z_t_emb[holdout], val_states=z_t[holdout],
        seed=0, epochs=60,
    )
    model = result.model
    predictor = Predictor(
        config=config, factual_holdout_loss=result.best_holdout_loss, model=model,
        readout_model=readout, action_dim=2, frame_dim=8,
    )
    predictor._encoder = StateEncoder()
    return predictor, rng, np.flatnonzero(holdout), z_t, z_next, actions


def _transition_of(z_t_row, action_row, z_next_row) -> Transition:
    return Transition(
        frames=_frame(z_t_row)[None, None, None, :],
        action=np.asarray(action_row, dtype=np.float32),
        next_frame=_frame(z_next_row)[None, None, :],
    )


def test_counterfactual_r2_on_known_truth_exceeds_0_95(fitted):
    predictor, rng, holdout, z_t, z_next, actions = fitted
    n = len(holdout)
    alt_actions = rng.uniform(-1, 1, size=(n, 2)).astype(np.float32)
    transitions = [_transition_of(z_t[i], actions[i], z_next[i]) for i in holdout]
    truth = z_next[holdout] + COMMAND_SPEED * (alt_actions - actions[holdout])
    report = counterfactual_r2(predictor, transitions, alt_actions, truth, mode="readout", n_shuffles=5, seed=0)
    assert report["counterfactual"] > 0.95, f"eq.7 failed on a world with known answers: R2={report['counterfactual']:.4f}"
    assert report["counterfactual"] > report["no_outcome_predictor"], "the correction must beat the world model alone"
    assert report["counterfactual"] > report["factual_copying"], "the correction must beat copying the observed outcome"
    assert report["shuffled_outcomes"] < 0.0, "wrong pairings must collapse below zero: the correction is not cheating"


def test_single_event_counterfactual_matches_the_closed_form(fitted):
    predictor, rng, holdout, z_t, z_next, actions = fitted
    i = int(holdout[3])
    alt = rng.uniform(-1, 1, size=2).astype(np.float32)
    estimate = counterfactual(predictor, _transition_of(z_t[i], actions[i], z_next[i]), alt, mode="readout")
    exact = z_next[i] + COMMAND_SPEED * (alt - actions[i])
    assert np.linalg.norm(estimate - exact) < 0.05, f"estimate {estimate} vs exact {exact}"


def test_planning_reaches_a_known_goal_and_beats_the_bare_model(fitted):
    predictor, rng, holdout, z_t, z_next, actions = fitted
    chosen = holdout[:24]
    hindsight_px, model_px = [], []
    for i in chosen:
        transition = _transition_of(z_t[i], actions[i], z_next[i])
        alt_optimum = rng.uniform(-1, 1, size=2).astype(np.float32)
        goal = (z_next[i] + COMMAND_SPEED * (alt_optimum - actions[i])).astype(np.float64)
        plan = hindsight_plan(predictor, transition, goal, n_iters=3, n_candidates=32)
        # where the hindsight plan actually ends up in the true world
        truth = z_next[i] + COMMAND_SPEED * (plan - actions[i])
        hindsight_px.append(224 * float(np.linalg.norm(np.asarray(truth, dtype=np.float64) - goal)))
        # the bare model's belief about the same plan, scored the same way
        z_t_embed = predictor.encode(_frame(z_t[i])[None, None, None, :])[0]
        believed = predictor.readout(predictor.mu(z_t_embed, plan))
        model_px.append(224 * float(np.linalg.norm(np.asarray(believed, dtype=np.float64) - goal)))
    mean_hindsight, mean_model = float(np.mean(hindsight_px)), float(np.mean(model_px))
    assert mean_hindsight < 15.0, f"the planner must reach a known goal: {mean_hindsight:.1f} px off on average"
    assert mean_hindsight < mean_model, (
        f"hindsight planning must beat the bare model on known truth: {mean_hindsight:.1f} px vs {mean_model:.1f} px"
    )
