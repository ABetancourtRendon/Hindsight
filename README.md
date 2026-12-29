# hindsight

**The counterfactual layer for world models.**

v1.0.0 · released · CPU-only · MIT License

[![Deploy with Vercel](https://vercel.com/button)](https://vercel.com/new/clone?repository-url=https%3A%2F%2Fgithub.com%2FABetancourtRendon%2FHindsight&root-directory=apps%2Fconsole)

## What is this?

A world model is trained only on what actually happened — factual transitions.
That means, by construction, it cannot say what a *different* action would have
done under the disturbance that actually occurred. `hindsight` answers that
question: it reuses the observed outcome and swaps in the world model's own
action contrast — the eq. 6 / eq. 7 counterfactual correction of *Counterfactual
World Models: JEPAs That Reason About "What If"* (arXiv:2611.24778) — and,
critically, it tells you *where* that reuse is valid instead of silently
guessing.

Concretely, this repository is a complete, reproducible evaluation stack:

- a **boat simulator** navigating a hidden ocean current (the "disturbance");
- a **frozen DINOv2-S visual encoder** and a **JEPA predictor** trained on
  factual episodes only;
- the **counterfactual correction** (eq. 6 + eq. 7), with its readout fitted on
  factual frames only;
- **hindsight planning**: cross-entropy search scored by the eq. 7 contrast;
- **diagnostics** (`estimate_rho`, shuffle test) that measure where outcome
  reuse is valid, against information-limit baselines;
- **preregistered gates and an anti-leakage audit** enforcing one rule: the
  counterfactual outcome is evaluated, never trained on.

## The Console — the tangible product

A Claude-style chat app that makes this stack usable without writing any code
lives in [`apps/console`](apps/console): ask in plain English, and a faithful
TypeScript port of the boat world, the eq. 6 / eq. 7 correction, the rho and
shuffle diagnostics and CEM planning runs **entirely in your browser** —
live in every sense: a fresh seed per run so the numbers genuinely move, on-demand
what-if simulations of whole new worlds, and a seed/sample/runtime provenance line
on every answer. Pin a seed any time ('seed 42') when you need an exact
reproduction.

- **Deploy on Vercel (free, one setting):** import this repo at
  [vercel.com/new](https://vercel.com/new) and set **Root Directory** to
  `apps/console` — no environment variables needed — or use the one-click
  deploy button at the top of this file. Full steps in
  [`apps/console/README.md`](apps/console/README.md).
  **Important:** deploying the repository *root* fails by design — the root is
  the Python research stack (no `requirements.txt`, no web entrypoint), not a
  web app. If Vercel shows the **Python** preset or fails with
  `PYTHON_ENTRYPOINT_NOT_FOUND`, the Root Directory is still `./` — switch it
  to `apps/console` and redeploy.
- **Install on your PC:** the Console is an installable PWA (standalone window,
  works offline), or run it from source with `npm install && npm run build &&
  npm start` — see the Install page in the app.
- **Privacy by construction:** no server-side computation, no database, no
  telemetry — sessions live in your browser's local storage only.

## What we achieved in v1.0.0

All numbers are frozen-seed, preregistered, and audit-reproduced (or beaten) —
never tuned towards.

| Question | Result | Criterion |
| --- | --- | --- |
| Does the predictor model the world? | factual holdout loss **0.02749837** (bit-exact vs audit); readout calibration 0.792 px joint | reproduce the independent audit — yes, exactly |
| Can it answer "what if"? | eq. 7 joint R2 **0.9585**; relative risk 0.1284; shuffled-outcome control R2 <= -0.55 | preregistered target R2 >= 0.95 → **REACHED** (rule B (i)) |
| Does it help decisions, not just predictions? | hindsight planning mean goal distance **10.23 px vs 25.04 px** for the world model alone → improvement **0.5915** (median 0.6447); success@5px **25.0 % vs 3.3 %**; success@10px **54.5 % vs 11.0 %** | ship-blocking + target criteria → **PASS**; beat the preregistered forecast (45-55 % improvement, 13 % success@5px) on both axes |
| Is the outcome signal real? | shuffled-outcome control degrades to 39.28 px; all 5 re-pairings worse than no outcome | the control must fail → it does |
| Where is reuse valid? | diagnostics gate **4.2908 px/axis** at RR <= 0.05, information-limited (64-PC decoder floor 4.33 px/axis) | matches audit |
| Is anything leaking? | cardinal rule: counterfactual outcomes never used for training, model selection or gate-keeping; `tests/test_cardinal_rule.py` passing at every phase | anti-leakage audit |
| Gates and tests | `hindsight.verify` PASS 5/5 (predictor timing 213.4 ms vs 1000 ms limit); pytest **113 passed / 0 skipped** | required for release |

## What this is useful for

- **Auditing a world model before you rely on it.** Model-based agents and
  controllers are trusted to simulate actions they never took. This stack
  measures — with controls — whether the model's latent state actually contains
  enough information to answer those counterfactual questions, before deployment
  rather than after failure.
- **A template for evaluating counterfactual claims.** Preregistered criteria,
  frozen seeds, shuffled-outcome controls and information-limit baselines are
  all in the repo, so the same protocol can judge any world model, not just
  this one.
- **A reference implementation** of the eq. 6 / eq. 7 correction and
  outcome-conditioned hindsight planning for JEPA-style world models, running
  on CPU only.
- **Knowing when *not* to trust the answer.** The `rho` estimator and the
  shuffle test tell you where residual reuse is valid — i.e., when a
  counterfactual answer is trustworthy and when you must collect new data
  instead.
- **A starting point to extend.** The declared-but-not-implemented pieces
  (`hindsight.diagnostics.diagnose`, the reaching arm `envs/reach.py`) are the
  natural next milestones.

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
apps/
  console/            the Console — Claude-style chat product (Next.js;
                      the whole audit engine runs in the browser)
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
