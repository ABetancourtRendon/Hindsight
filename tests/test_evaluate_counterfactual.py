"""The counterfactual evaluation script: frozen alt-action scheme, exact ground truth, frozen checkpoint."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hindsight import dataset as datasets
from hindsight import predictor as predictor_module
from hindsight.counterfactual import fit_readout
from hindsight.envs.boat import BoatEnv
from hindsight.predictor import Predictor, PredictorConfig, _predictor_class, save_predictor

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location("evaluate_counterfactual", ROOT / "scripts" / "evaluate_counterfactual.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


evaluation = load_script()


def test_alt_action_scheme_is_the_frozen_one():
    factual = np.linspace(-0.45, 0.5, 20).reshape(10, 2)
    alt = evaluation.sample_alt_actions(factual, seed=0)
    assert alt.shape == (10, 3, 2)
    np.testing.assert_array_equal(alt, evaluation.sample_alt_actions(factual, seed=0))  # deterministic
    assert np.all(np.abs(alt[:, :2]) <= 1.0)  # drawn from the action space [-1, 1]^2
    # Two uniform draws per episode, episode-major, from default_rng(seed).
    np.testing.assert_array_equal(alt[:, :2], np.random.default_rng(0).uniform(-1.0, 1.0, size=(10, 2, 2)))
    np.testing.assert_array_equal(alt[:, 2], -factual)  # then the negated factual action
    other = evaluation.sample_alt_actions(factual, seed=1)
    assert not np.array_equal(other[:, :2], alt[:, :2]) and np.array_equal(other[:, 2], alt[:, 2])


def test_holdout_rule_and_frozen_constants():
    assert evaluation.holdout_episodes(2000).tolist() == list(range(0, 2000, 10))
    assert evaluation.SEED == 0 and evaluation.UNIFORM_ACTIONS_PER_EPISODE == 2
    assert evaluation.MODES == ("readout", "feature")
    assert evaluation.CRITERIA == {
        "ship_blocking": {"eq7_joint_r2_min": 0.70, "shuffled_outcomes_r2_max": 0.0},
        "target": {"eq7_joint_r2_min": 0.85, "calibration_error_px_max": 2.0},
        "stretch": {"eq7_joint_r2_min": 0.95, "relative_risk_max": 0.05},
    }


def test_state_space_outcome_follows_the_env_update_rule():
    simulator = evaluation.StateSpaceBoat(BoatEnv())
    state, disturbance, action = np.array([0.3, 0.6]), np.array([0.05, -0.1, 0.9]), np.array([0.5, -1.0])
    expected = state + 0.15 * 0.9 * action + disturbance[:2]  # pos + command_speed * gain * action + current
    np.testing.assert_allclose(simulator.outcome(state, disturbance, action), expected, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(simulator.mean_disturbance(), [0.0, 0.0, 1.0])  # no current, the mean gain


def test_state_space_steps_draw_no_frame(monkeypatch):
    drawn = []
    monkeypatch.setattr(BoatEnv, "_render", lambda self: drawn.append(self))
    simulator = evaluation.StateSpaceBoat(BoatEnv())
    simulator.outcome(np.array([0.3, 0.6]), np.zeros(3), np.array([0.5, -1.0]))
    assert drawn == []


def test_restored_states_and_disturbances_replay_the_logged_steps():
    data = datasets.collect(BoatEnv(), n_episodes=25, seed=0)
    simulator = evaluation.StateSpaceBoat(BoatEnv())
    replay = np.array([simulator.outcome(s, w, a) for s, w, a in zip(data.states, data.disturbances, data.actions)])
    np.testing.assert_allclose(replay, data.next_states, rtol=0.0, atol=1e-12)
    # The outcome of another action under the same disturbance differs by the command difference only.
    alt = np.tile(np.array([0.5, -0.5]), (25, 1))
    outcome = np.array([simulator.outcome(s, w, a) for s, w, a in zip(data.states, data.disturbances, alt)])
    np.testing.assert_allclose(outcome - data.next_states, 0.15 * (alt - data.actions), rtol=0.0, atol=1e-12)


def test_cached_encoder_answers_by_frame_content_and_refuses_unknown_frames():
    frames = np.arange(54, dtype=np.uint8).reshape(2, 3, 3, 3)
    next_frames = frames[..., ::-1].copy()  # other pictures
    embeddings = np.arange(20, dtype=np.float32).reshape(4, 5)
    encoder = evaluation.CachedEncoder(frames, next_frames, embeddings)
    assert encoder.dim == 5
    np.testing.assert_array_equal(encoder.encode(frames), embeddings[:2])
    np.testing.assert_array_equal(encoder.encode(frames[0]), embeddings[[0]])  # one 3-d frame: a batch of one
    np.testing.assert_array_equal(encoder.encode(np.stack([next_frames[1], frames[0]])), embeddings[[3, 0]])
    with pytest.raises(KeyError, match="embedding cache"):
        encoder.encode(np.zeros((1, 3, 3, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="do not correspond"):
        evaluation.CachedEncoder(frames, next_frames, embeddings[:3])


def test_cached_encoder_accepts_a_repeated_picture_with_one_embedding():
    # Episode 1 starts where episode 0 ended: the same picture sits in rows 1 and 2.
    frames = np.zeros((2, 3, 3, 3), dtype=np.uint8)
    frames[1] = 7
    next_frames = np.zeros((2, 3, 3, 3), dtype=np.uint8)
    next_frames[0] = 7
    next_frames[1] = 9
    embeddings = np.array([[0, 0], [1, 1], [1, 1], [2, 2]], dtype=np.float32)
    encoder = evaluation.CachedEncoder(frames, next_frames, embeddings)
    np.testing.assert_array_equal(encoder.encode(frames[1]), embeddings[[1]])  # either row holds it
    np.testing.assert_array_equal(encoder.encode(next_frames[0]), embeddings[[1]])
    # The same picture with two different embeddings is not a cache of one encoder.
    with pytest.raises(ValueError, match="same picture with different embeddings"):
        evaluation.CachedEncoder(frames, next_frames, np.array([[0, 0], [1, 1], [1, 1.5], [2, 2]], dtype=np.float32))


def tiny_evaluation(tmp_path: Path) -> tuple[Path, Path]:
    """A collected dataset with a cache of made-up features, and a saved predictor for them."""
    data = datasets.collect(BoatEnv(), n_episodes=40, seed=0)
    dataset_dir = tmp_path / "boat_n40_seed0"
    datasets.save(data, dataset_dir)
    frame_dim = 8

    def features(states):
        return np.concatenate([states, np.zeros((len(states), frame_dim - 2))], axis=1).astype(np.float32)

    z_t, z_next = features(data.states), features(data.next_states)
    np.save(dataset_dir / "embeddings_dinov2-s.npy", np.concatenate([z_t, z_next]))
    torch.manual_seed(0)
    config = PredictorConfig(width=64, n_heads=1)
    model = _predictor_class()(frame_dim, 2, config.width, config.n_blocks, config.n_heads)
    model.eval().requires_grad_(False)
    holdout = np.arange(len(data)) % 10 == 0
    with torch.inference_mode():
        predicted = model(torch.from_numpy(z_t[holdout])[:, None, :], None, torch.from_numpy(np.asarray(data.actions[holdout], dtype=np.float32)))
        holdout_loss = float(((predicted - torch.from_numpy(z_next[holdout])) ** 2).mean())
    predictor = Predictor(
        config=config, factual_holdout_loss=holdout_loss,
        model=model, readout_model=fit_readout(z_t, data.states, epochs=20), action_dim=2, frame_dim=frame_dim,
    )
    checkpoint = tmp_path / "boat_n40_seed0_k1" / "best.pt"
    save_predictor(predictor, checkpoint)
    return checkpoint, dataset_dir


def state_of(path: Path):
    return evaluation.sha256(path), path.stat().st_mtime_ns, sorted(p.name for p in path.parent.iterdir())


def test_evaluation_runs_on_a_tiny_setup_and_leaves_the_checkpoint_untouched(tmp_path, monkeypatch, capsys):
    checkpoint, dataset_dir = tiny_evaluation(tmp_path)
    before = state_of(checkpoint)

    def refuse(*args, **kwargs):
        raise AssertionError("the evaluation ran the frozen encoder")

    monkeypatch.setattr(predictor_module, "get_encoder", refuse)
    output = tmp_path / "logs" / "evaluation.json"
    result = evaluation.evaluate(checkpoint, dataset_dir, output)
    assert state_of(checkpoint) == before  # content, mtime and neighbours
    assert result["checkpoint_unchanged"] and result["checkpoint_sha256_before"] == before[0]
    assert json.loads(output.read_text()) == result
    assert result["n_episodes"] == 40 and result["n_holdout_episodes"] == 4
    sizes = {name: modes["readout"]["n_events"] for name, modes in result["metrics"].items()}
    assert sizes == {"uniform": 8, "negated": 4, "gate": 12, "calibration": 4}
    assert result["factual_replay_max_abs_diff"] <= 1e-12
    assert result["decomposition_gate_px"]["action_contrast_exact_dynamics"]["max_abs"] < 1e-6
    for modes in result["metrics"].values():
        for mode in evaluation.MODES:
            assert set(modes[mode]) == {"counterfactual", "no_outcome_predictor", "factual_copying", "shuffled_outcomes", "relative_risk", "n_events"}
    assert result["alt_action_scheme"] == {
        "seed": 0, "uniform_actions_per_episode": 2,
        "uniform_sampler": "numpy default_rng(seed).uniform(-1, 1, size=(holdout episodes, 2, 2)), episode-major",
        "third_action": "the negated factual action -a", "calibration_action": "the factual action a",
    }
    assert result["n_shuffles"] == 20
    decided = [v for group in result["checks"].values() for v in group.values() if v != "guarded by the test suite, see pytest"]
    assert decided and all(isinstance(v, bool) for v in decided)
    assert set(result["checks"]["ship_blocking"]) == {
        "eq7_joint_r2_ge_0.70", "counterfactual_beats_no_outcome_predictor_in_squared_error",
        "shuffled_outcomes_r2_le_0", "no_counterfactual_information_in_training_or_selection",
    }
    evaluation.print_report(result)
    assert "eval table" in capsys.readouterr().out


def test_rmse_px_is_pooled_over_both_axes():
    assert evaluation.rmse_px(4 * 2 * 81.0, 4) == pytest.approx(9.0)  # 4 events, two axes, 9 px each
