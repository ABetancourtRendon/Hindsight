"""Training loop, checkpoints, resume and the cardinal rule of the factual predictor."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from hindsight import dataset as datasets
from hindsight import predictor as module
from hindsight.counterfactual import fit_readout
from hindsight.envs.boat import BoatEnv
from hindsight.predictor import (
    Predictor,
    PredictorConfig,
    RunSettings,
    fit_predictor,
    learning_rate,
    load_predictor,
    save_predictor,
    train_predictor,
)


def tiny_data(n: int = 100, dim: int = 8, seed: int = 0):
    """Embeddings of source and outcome frames and factual actions of ``n`` synthetic transitions."""
    rng = np.random.default_rng(seed)
    z_t = rng.normal(size=(n, dim)).astype(np.float32)
    z_next = z_t + rng.normal(scale=0.1, size=(n, dim)).astype(np.float32)
    actions = rng.uniform(-1.0, 1.0, size=(n, 2)).astype(np.float32)
    return z_t, z_next, actions


def split(n: int):
    """Every tenth transition is the holdout, as in the canonical split."""
    holdout = np.arange(n) % 10 == 0
    return ~holdout, holdout


def small_run(tmp_path, **overrides) -> RunSettings:
    settings = dict(
        max_steps=6, eval_every=2, checkpoint_every=3, patience_evals=100, fallback_evals=100, checkpoint_root=tmp_path
    )
    settings.update(overrides)
    return RunSettings(**settings)


def small_config() -> PredictorConfig:
    return PredictorConfig(width=64, n_heads=1, dtype="fp32", seed=0)


def test_training_loop_shapes_history_and_finite_loss(tmp_path):
    z_t, z_next, actions = tiny_data()
    train, holdout = split(len(z_t))
    result = train_predictor(
        z_t, z_next, actions, train, holdout, small_config(), run=small_run(tmp_path), checkpoint_dir=tmp_path / "run"
    )
    displacement = result.model(torch.from_numpy(z_t[:5])[:, None, :], None, torch.from_numpy(actions[:5]))
    assert displacement.shape == (5, 8)  # d(H, a) has the width of an embedding
    assert math.isfinite(result.best_holdout_loss)
    assert [entry["step"] for entry in result.history] == [0, 2, 4, 6]
    for entry in result.history:
        assert {"step", "train_loss", "holdout_loss", "lr", "elapsed_s"} <= set(entry)
        assert math.isfinite(entry["holdout_loss"]) and math.isfinite(entry["lr"])
    assert result.history[0]["train_loss"] is None and result.history[1]["train_loss"] is not None
    assert result.stopped_by == "max_steps" and result.dtype_used == "fp32" and result.resumed_from is None
    assert (tmp_path / "run" / "latest.pt").exists()


def test_learning_rate_warms_up_then_decays_to_one_percent():
    config = PredictorConfig()
    peak = config.peak_lr
    assert learning_rate(0, config, 1000) == pytest.approx(peak / 50)  # 5% of 1000 steps of warmup
    assert learning_rate(25, config, 1000) == pytest.approx(peak * 26 / 50)
    assert learning_rate(50, config, 1000) == pytest.approx(peak)
    assert learning_rate(525, config, 1000) == pytest.approx(peak * (0.01 + 0.99 * 0.5), rel=1e-3)
    assert learning_rate(999, config, 1000) < peak * 0.011  # the decay ends at 1% of the peak


def test_checkpoint_round_trip_preserves_predictions(tmp_path):
    z_t, z_next, actions = tiny_data()
    train, holdout = split(len(z_t))
    result = train_predictor(z_t, z_next, actions, train, holdout, small_config(), run=small_run(tmp_path))
    readout = fit_readout(z_t[train], z_t[train, :2], epochs=2)
    predictor = Predictor(
        config=small_config(), factual_holdout_loss=result.best_holdout_loss, model=result.model,
        readout_model=readout, action_dim=2, frame_dim=8, run_info={"note": "test"},
    )
    path = tmp_path / "best.pt"
    save_predictor(predictor, path)
    assert not (tmp_path / "best.pt.tmp").exists()
    loaded = load_predictor(path)
    np.testing.assert_allclose(loaded.mu(z_t[:3], actions[:3]), predictor.mu(z_t[:3], actions[:3]), rtol=1e-6)
    assert loaded.mu(z_t[0], actions[0]).shape == (8,)
    np.testing.assert_allclose(loaded.readout(z_t[:3]), readout(z_t[:3]), rtol=1e-6)
    assert loaded.run_info == {"note": "test"}
    assert loaded.factual_holdout_loss == pytest.approx(result.best_holdout_loss)


def test_resume_after_interrupt_matches_an_uninterrupted_run(tmp_path):
    z_t, z_next, actions = tiny_data()
    train, holdout = split(len(z_t))
    limits = dict(max_steps=8, eval_every=2, checkpoint_every=4, schedule_steps=8)
    whole = train_predictor(
        z_t, z_next, actions, train, holdout, small_config(), run=small_run(tmp_path, **limits),
        checkpoint_dir=tmp_path / "whole",
    )
    # First leg: the same schedule, stopped by the step cap at step 4. A kill right after the
    # checkpoint would leave the same file, except that the run is not marked finished.
    first = train_predictor(
        z_t, z_next, actions, train, holdout, small_config(),
        run=small_run(tmp_path, **{**limits, "max_steps": 4}), checkpoint_dir=tmp_path / "split",
    )
    assert first.stopped_by == "max_steps"
    saved = torch.load(tmp_path / "split" / "latest.pt", weights_only=False)
    assert saved["step"] == 4 and saved["finished"]
    saved.update(finished=False, stopped_by=None)
    torch.save(saved, tmp_path / "split" / "latest.pt")
    second = train_predictor(
        z_t, z_next, actions, train, holdout, small_config(), run=small_run(tmp_path, **limits),
        checkpoint_dir=tmp_path / "split",
    )
    assert second.resumed_from == 4 and second.stopped_by == "max_steps"
    assert [entry["step"] for entry in second.history] == [0, 2, 4, 6, 8]
    for uninterrupted, resumed in zip(whole.model.state_dict().values(), second.model.state_dict().values()):
        assert torch.equal(uninterrupted, resumed)


def test_finished_run_is_not_trained_again(tmp_path):
    z_t, z_next, actions = tiny_data()
    train, holdout = split(len(z_t))
    first = train_predictor(
        z_t, z_next, actions, train, holdout, small_config(), run=small_run(tmp_path), checkpoint_dir=tmp_path / "run"
    )
    again = train_predictor(
        z_t, z_next, actions, train, holdout, small_config(), run=small_run(tmp_path), checkpoint_dir=tmp_path / "run"
    )
    assert again.resumed_from == first.history[-1]["step"]
    for before, after in zip(first.model.state_dict().values(), again.model.state_dict().values()):
        assert torch.equal(before, after)


class _Poison:
    """Stands in for the disturbances array; any access is a failure of the cardinal rule."""

    def __getattr__(self, name):
        raise AssertionError("the disturbances array was read")

    def __len__(self):
        raise AssertionError("the disturbances array was read")

    def __getitem__(self, item):
        raise AssertionError("the disturbances array was read")


class _FakeEncoder:
    """Stands in for the frozen encoder: 16 features per frame, without loading a checkpoint."""

    dim = 16

    def encode(self, frames, batch_size: int = 16):
        frames = np.asarray(frames)
        return frames.reshape(len(frames), -1)[:, :16].astype(np.float32) / 255.0


def _refuse(*args, **kwargs):
    raise AssertionError("fit_predictor rolled out, snapshotted or restored the environment")


def test_fit_predictor_reads_neither_disturbances_nor_rollouts(tmp_path, monkeypatch):
    datasets.save(datasets.collect(BoatEnv(), n_episodes=80, seed=0), tmp_path / "boat_n80_seed0")
    real_load = datasets.load

    def poisoned_load(path, mmap=True):
        loaded = real_load(path, mmap=mmap)
        loaded.disturbances = _Poison()
        return loaded

    monkeypatch.setattr(datasets, "load", poisoned_load)
    monkeypatch.setattr(module, "get_encoder", lambda name, device="cpu": _FakeEncoder())
    monkeypatch.setattr(module, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(module, "RUN", small_run(
        tmp_path, max_steps=4, eval_every=2, checkpoint_every=2, extra_readout_frames=8,
    ))
    env = BoatEnv()
    env.step = env.snapshot = env.restore = _refuse  # training must use the saved factual data only
    predictor = fit_predictor(env, n_episodes=80, context_frames=1, seed=0)
    assert predictor.run_info["dataset_loaded"] and math.isfinite(predictor.factual_holdout_loss)
    checkpoint = tmp_path / "boat_n80_seed0_k1"  # the run directory under the checkpoint root set above
    assert (checkpoint / "best.pt").exists() and (checkpoint / "log.jsonl").exists()
    lines = [json.loads(line) for line in (checkpoint / "log.jsonl").read_text().splitlines()]
    evaluations = [line for line in lines if line["event"] == "eval"]
    assert evaluations and all({"step", "train_loss", "holdout_loss", "lr", "elapsed_s"} <= set(line) for line in evaluations)
    assert [line["fit"] for line in lines if line["event"] == "readout"] == [1, 2]  # the refit with extra frames ran
    assert "disturbance" not in json.dumps(lines)
    assert predictor.run_info["readout_fits"][1]["extra_frames"] == 8
    assert load_predictor(checkpoint / "best.pt").readout_model.output_dim == 2


def test_context_frames_above_one_are_not_implemented():
    with pytest.raises(NotImplementedError):
        fit_predictor(BoatEnv(), n_episodes=80, context_frames=2)
