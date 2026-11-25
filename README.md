# hindsight

The counterfactual layer for world models.

A world model trained on factual transitions alone cannot say what a *different*
action would have done under the disturbance that actually occurred. `hindsight`
answers it by reusing the observed outcome and swapping in the world model's
action contrast, and tells you where that reuse is valid.

```python
import hindsight

predictor = hindsight.fit_predictor(env, encoder="dinov2-s", n_episodes=8000)
s_hat = hindsight.counterfactual(predictor, transition, alt_action, mode="readout")
action = hindsight.hindsight_plan(predictor, transition, goal, n_iters=3, n_candidates=64)
report = hindsight.diagnose(env, predictor, n_events=200)  # interaction ratio rho
```

## Status

Skeleton (v0.0.1). The public functions are declared with their contracts and
raise `NotImplementedError`.

## Install (CPU)

```bash
bash scripts/setup_cpu.sh
```

## Test

```bash
python -m pytest
```

## Layout

```
hindsight/            the SDK
  envs/boat.py        boat in a hidden current
  envs/reach.py       2D reaching arm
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
