"""The planning evaluation script: frozen goal scheme and criteria, exact ground truth, frozen checkpoint."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import hindsight
import hindsight.planning as planning
from hindsight import dataset as datasets
from hindsight import predictor as predictor_module
from hindsight.envs.boat import BoatEnv
from hindsight.metrics import _re_pairings
from hindsight.predictor import Transition
from test_counterfactual import real_predictor, real_transition
from test_evaluate_counterfactual import tiny_evaluation

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location("evaluate_planning", ROOT / "scripts" / "evaluate_planning.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


evaluation = load_script()


def test_goal_scheme_and_frozen_constants():
    goals = evaluation.sample_goal_actions(200, seed=0)
    assert goals.shape == (200, 2, 2)  # two goals per holdout episode, episode-major
    np.testing.assert_array_equal(goals, np.random.default_rng(0).uniform(-1.0, 1.0, size=(200, 2, 2)))
    assert np.all(np.abs(goals) <= 1.0)  # drawn from the action space [-1, 1]^2
    assert evaluation.SEED == 0 and evaluation.GOALS_PER_EPISODE == 2
    assert (evaluation.N_ITERS, evaluation.N_CANDIDATES) == (3, 64)
    assert (evaluation.N_SHUFFLES, evaluation.SHUFFLE_SEED) == (5, 0)
    assert evaluation.TOLERANCES_PX == (5, 10) and evaluation.CAP_MINUTES == 30
    assert (evaluation.SUBSET_SIZE, evaluation.SUBSET_SEED) == (100, 0)
    assert evaluation.PLANNERS == ("hindsight", "no_outcome", "shuffled_outcome")
    assert evaluation.BUCKETS == ("all", "goal_1", "goal_2")
    assert evaluation.CRITERIA == {
        "ship_blocking": {"mean_improvement_min": 0.20, "shuffled_mean_ratio_min": 0.90},
        "target": {"mean_improvement_min": 0.35, "success_5px_ratio_min": 2.0},
        "stretch": {"mean_improvement_min": 0.60, "success_10px_min": 0.40},
    }
    assert evaluation.FORECAST == {"mean_improvement": [0.45, 0.55], "success_5px": {"hindsight": 0.13, "no_outcome": 0.03}}


def test_shuffled_transitions_are_the_re_pairings_of_the_outcome_frames():
    pictures = np.arange(6 * 2 * 2 * 3, dtype=np.uint8).reshape(6, 2, 2, 3)
    transitions = [
        Transition(frames=pictures[i][None], action=np.full(2, i, dtype=np.float32), next_frame=pictures[(i + 1) % 6])
        for i in range(6)
    ]
    shuffled = evaluation.shuffled_transitions(transitions)
    assert len(shuffled) == 5 and all(len(row) == 6 for row in shuffled)
    for row, pairing in zip(shuffled, _re_pairings(6, 5, 0)):
        for i, transition in enumerate(row):
            assert pairing[i] != i  # no transition keeps its own outcome
            np.testing.assert_array_equal(transition.next_frame, transitions[pairing[i]].next_frame)
            np.testing.assert_array_equal(transition.frames, transitions[i].frames)  # the source frame stays
            np.testing.assert_array_equal(transition.action, transitions[i].action)  # and so does the factual action


def test_all_events_are_planned_under_the_cap_and_the_fixed_subset_over_it():
    all_events, timing = evaluation.choose_events(400, seconds_per_run=0.1, cap_seconds=1800.0)
    np.testing.assert_array_equal(all_events, np.arange(400))  # 2800 runs, projected to 350 s
    assert timing["runs_projected"] == 2800 and timing["projected_s"] == pytest.approx(350.0) and not timing["subset_used"]
    subset, timing = evaluation.choose_events(400, seconds_per_run=1.0, cap_seconds=1800.0)  # projected to 3500 s
    np.testing.assert_array_equal(subset, np.sort(np.random.default_rng(0).choice(400, 100, replace=False)))
    assert len(subset) == 100 and len(set(subset)) == 100 and timing["subset_used"] and timing["subset_size"] == 100
    # Fewer events than the subset: all of them are planned.
    np.testing.assert_array_equal(evaluation.choose_events(8, seconds_per_run=1.0, cap_seconds=1800.0)[0], np.arange(8))


def test_the_planner_without_outcome_is_the_same_search_over_the_same_candidates(monkeypatch):
    predictor = real_predictor()
    rng = np.random.default_rng(6)
    z_t, z_next = rng.uniform(0.5, 2.0, size=(2, 8))
    tr = real_transition(z_t, rng.uniform(-1.0, 1.0, size=2), z_next)
    goal = rng.uniform(0.5, 2.5, size=2)
    seen = {}
    search = planning.cross_entropy_search

    def spy(where):
        def record(score, action_dim, n_iters=3, n_candidates=64, seed=0):
            seen[where] = (action_dim, n_iters, n_candidates, seed)
            return search(score, action_dim, n_iters, n_candidates, seed)
        return record

    monkeypatch.setattr(planning, "cross_entropy_search", spy("hindsight"))
    monkeypatch.setattr(evaluation, "cross_entropy_search", spy("no_outcome"))
    hindsight.hindsight_plan(predictor, tr, goal)
    action, squared = evaluation.plan_without_outcome(predictor, tr, goal)
    assert seen["hindsight"] == seen["no_outcome"] == (2, 3, 64, planning.search_seed(goal, tr.action))
    # It scores the world model without the outcome: pi(mu(z_t, a)).
    z_source = predictor.encode(tr.frames[-1:])[0]

    def distance(candidate):
        return ((predictor.readout(predictor.mu(z_source, candidate)) - goal) ** 2).sum()

    assert squared == pytest.approx(distance(action))
    assert distance(action) <= min(distance(candidate) for candidate in rng.uniform(-1.0, 1.0, size=(200, 2))) + 1e-4


def test_summarize_reports_mean_median_and_success_at_the_tolerances():
    summary = evaluation.summarize(np.array([0.0, 4.9, 5.0, 5.1, 10.0, 20.0]), np.ones(6))
    assert summary == {
        "n": 6, "mean_px": 7.5, "median_px": 5.05, "rms_px": round(float(np.sqrt(575.02 / 6)), 3), "max_px": 20.0,
        "success": {"5": 0.5, "10": 0.8333}, "believed_mean_px": 1.0,
    }
    assert "believed_mean_px" not in evaluation.summarize(np.zeros(3))


def state_of(path: Path):
    return evaluation.sha256(path), path.stat().st_mtime_ns, sorted(p.name for p in path.parent.iterdir())


def test_evaluation_runs_on_a_tiny_setup_and_leaves_the_checkpoint_untouched(tmp_path, monkeypatch, capsys):
    checkpoint, dataset_dir = tiny_evaluation(tmp_path)
    before = state_of(checkpoint)

    def refuse(*args, **kwargs):
        raise AssertionError("the evaluation ran the frozen encoder")

    monkeypatch.setattr(predictor_module, "get_encoder", refuse)
    output = tmp_path / "logs" / "planning.json"
    result = evaluation.evaluate(checkpoint, dataset_dir, output)
    assert state_of(checkpoint) == before  # content, mtime and neighbours
    assert result["checkpoint_unchanged"] and result["checkpoint_sha256_before"] == before[0]
    assert json.loads(output.read_text()) == result
    assert result["n_holdout_episodes"] == 4 and result["protocol"]["n_events"] == 8
    assert result["events_planned"] == {"n_total": 8, "n": 8, "indices": list(range(8))}
    assert result["timing"]["subset_used"] is False and result["factual_replay_max_abs_diff"] <= 1e-12

    for bucket, n in (("all", 8), ("goal_1", 4), ("goal_2", 4)):
        table = result["table"][bucket]
        sizes = {name: table[name]["n"] for name in evaluation.PLANNERS + evaluation.ANCHORS}
        assert sizes == {"hindsight": n, "no_outcome": n, "shuffled_outcome": 5 * n, "optimal_action": n, "mean_dynamics_aim": n}
        assert [row["n"] for row in table["shuffled_outcome"]["per_shuffle"]] == [n] * 5
        for name in evaluation.PLANNERS + evaluation.ANCHORS:
            assert table[name]["mean_px"] >= 0.0 and table[name]["success"]["5"] <= table[name]["success"]["10"]

    distances = result["distances_px"]
    assert {name: np.shape(values) for name, values in distances.items()} == {
        "hindsight": (1, 8), "no_outcome": (1, 8), "shuffled_outcome": (5, 8), "optimal_action": (8,), "mean_dynamics_aim": (8,),
    }
    assert np.isfinite(np.concatenate([np.asarray(values).reshape(-1) for values in distances.values()])).all()

    # The anchors in closed form.
    assert result["anchors_px"]["optimal_action_max_px"] <= 1e-9  # g' reaches its goal exactly
    data = datasets.load(dataset_dir)
    episodes = evaluation.holdout_episodes(len(data))
    simulator = evaluation.StateSpaceBoat(BoatEnv())
    states = np.repeat(np.asarray(data.states[episodes], dtype=np.float64), 2, axis=0)
    disturbances = np.repeat(np.asarray(data.disturbances[episodes], dtype=np.float64), 2, axis=0)
    g_prime = evaluation.sample_goal_actions(len(episodes)).reshape(-1, 2)
    goals = np.array([simulator.outcome(s, w, g) for s, w, g in zip(states, disturbances, g_prime)])
    aim = np.clip((goals - states) / 0.15, -1.0, 1.0)
    # outcome(aim) - goal = command_speed * (aim - g'): the aim is off by the current, unless it is clipped.
    expected = np.linalg.norm(0.15 * (aim - g_prime), axis=1) * 224
    np.testing.assert_allclose(distances["mean_dynamics_aim"], np.round(expected, 4), atol=1e-4)
    np.testing.assert_allclose(distances["optimal_action"], 0.0, atol=1e-9)

    decided = [v for group in result["checks"].values() for v in group.values() if v != "guarded by the test suite, see pytest"]
    assert decided and all(isinstance(v, bool) for v in decided)
    assert set(result["checks"]["ship_blocking"]) == {
        "hindsight_mean_below_no_outcome_mean", "hindsight_median_below_no_outcome_median", "mean_distance_improvement_ge_0.20",
        "shuffled_mean_ge_0.9_times_no_outcome_mean", "checkpoint_sha256_unchanged",
        "no_counterfactual_information_in_training_or_selection",
    }
    assert result["improvement"]["mean_distance"] == pytest.approx(
        1.0 - result["table"]["all"]["hindsight"]["mean_px"] / result["table"]["all"]["no_outcome"]["mean_px"], abs=1e-4
    )
    evaluation.print_report(result)
    assert "planning table, bucket all" in capsys.readouterr().out
