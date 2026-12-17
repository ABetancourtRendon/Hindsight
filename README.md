# hindsight

The counterfactual layer for world models.

A world model trained on factual transitions alone cannot say what a *different*
action would have done under the disturbance that actually occurred. `hindsight`
answers it by reusing the observed outcome and swapping in the world model's
action contrast, and tells you where that reuse is valid.

## For agents

Read `AGENTS.md` first. In short: `bash scripts/setup_cpu.sh`, then run everything
with `.venv/bin/python`. `.venv/bin/python -m hindsight.verify` is the gate and
`.venv/bin/python -m pytest -q` the tests. `scripts/train_boat.py` trains the
canonical predictor, `scripts/evaluate_factual_predictor.py` its factual accuracy
and `scripts/evaluate_counterfactual.py` the counterfactual correction on the
factual holdout (it reads the checkpoint and writes nothing to it).
`scripts/evaluate_planning.py` plans towards reachable goals with
`hindsight.hindsight_plan`, with the world model alone and with a re-paired
outcome as baselines, and scores the actions in the simulator.
Counterfactual outcomes are never used for training or model
selection; the factual holdout loss decides.

```python
import hindsight

predictor = hindsight.fit_predictor(env, encoder="dinov2-s", n_episodes=8000)
s_hat = hindsight.counterfactual(predictor, transition, alt_action, mode="readout")
action = hindsight.hindsight_plan(predictor, transition, goal, n_iters=3, n_candidates=64)
rho = hindsight.diagnostics.estimate_rho(env)["rho"]  # where residual reuse is valid
```

## Status

v1.0.0 (released). Implemented: the boat environment, factual dataset
collection, the DINOv2-S encoder wrapper, the interaction-ratio estimator
(`hindsight.diagnostics.estimate_rho`), factual predictor training
(`hindsight.fit_predictor`), the counterfactual correction (`hindsight.counterfactual`,
eq. 6 and eq. 7) and its metrics (`hindsight.metrics.counterfactual_r2`), hindsight
planning (`hindsight.hindsight_plan`, a cross-entropy search scored by eq. 7) and the
shuffle test (`hindsight.diagnostics.shuffle_test`).
`hindsight.diagnostics.diagnose` and the reaching env are declared with their
contracts and raise `NotImplementedError`.

Final v1.0.0 numbers (frozen seeds, preregistered criteria, audit-reproduced):

- Factual: holdout loss 0.02749837 (best step 1000, bf16, patience stop at 6000);
  readout calibration 0.792 px joint; boat_rho 1.5e-31 / 0.153.
- eq. 7 counterfactual: joint R2 0.9585 >= 0.95 preregistered target with the
  longer-trained narrow readout (hidden 32, 300 passes; preregistered rule B
  result (i) REACHED; delivered was 0.933). Relative risk 0.1284 (delivered
  0.2013); shuffled-outcome control R2 <= -0.55; checkpoint sha256 unchanged.
  Official counterfactual record: `results/evaluate_planning_summary.json` plus
  the regenerable `data/logs/` result JSONs.
- Diagnostics gate: 4.2908 px/axis at stretch RR <= 0.05, information-limited
  (64-PC decoder floor 4.33 px/axis).
- Planning (frozen protocol of 8f17de3, 400/400 events): hindsight 10.23 px mean
  goal distance vs 25.04 px for the world model alone -> mean-distance improvement
  0.5915 (median 0.6447); success@5px 25.0 % vs 3.3 %; success@10px 54.5 % vs
  11.0 %; shuffled-outcome control 39.28 px. Preregistered criteria: ship-blocking
  PASS, target PASS, stretch improvement 0.5915 vs 0.60 (missed by 0.0085;
  success@10px 0.545 >= 0.40). Beat the preregistered forecast (45-55 %
  improvement, 13 % success@5px) on both axes.
- Cardinal rule: counterfactual outcomes never used for training, model selection
  or gate-keeping; `tests/test_cardinal_rule.py` passes at every phase.

## Install (CPU)

```bash
bash scripts/setup_cpu.sh
```

This creates `.venv` (gitignored) with the CPU-only versions pinned in
`scripts/requirements-cpu.txt`. The venv is self-contained and lives under the
project directory, so it survives a sandbox recycle; if it is missing, run the
setup script again.

## Test

```bash
.venv/bin/python -m pytest
```

## Publish

Commits are pushed to GitHub after every completed phase (owner instruction
2026-12-16; see WORKORDER.md, which supersedes the earlier approval clause),
through `scripts/publish.sh`. The token is read from the `GITHUB_TOKEN`
environment variable for that one command and is never stored in a file or a
remote URL.

## Layout

```
hindsight/            the SDK
  envs/boat.py        boat in a hidden current
  envs/reach.py       2D reaching arm
  dataset.py          factual episode collection and storage
  encoders.py         frozen encoder wrappers (DINOv2-S first)
  predictor.py        JEPA predictor: architecture + training loop
  counterfactual.py   eq. 6 and eq. 7 + readout fitting
  planning.py         cross-entropy hindsight search
  diagnostics.py      rho estimation, shuffle test
  metrics.py          counterfactual R2 harness and baselines
demos/                Gradio apps
examples/             notebooks
tests/
scripts/              setup and measurement scripts
```

## Reference

Balestriero, LeCun, Varaku. *Counterfactual World Models: JEPAs That Reason About
"What If"*. arXiv:2611.24778.
