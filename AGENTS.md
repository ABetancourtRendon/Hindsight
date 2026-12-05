# AGENTS.md

Agent contract for the `hindsight` repository.

## Install

```bash
bash scripts/setup_cpu.sh
```

This creates `.venv` with the CPU-only versions pinned in `scripts/requirements-cpu.txt`.
Run everything through `.venv/bin/python`.

## Verify

```bash
.venv/bin/python -m hindsight.verify
```

One line per check with its measured value, then `RESULT PASS` or `RESULT FAIL`.
The exit code is non-zero on any failure. A check that cannot run prints `SKIP`
with the reason; a skip is never a pass. The full measurements stay in `scripts/`.

## Test

```bash
.venv/bin/python -m pytest -q
```

## Cardinal rule

Counterfactual outcomes are never computed, logged or used in training or model
selection. Selection is by factual holdout loss only. The `disturbances` array of a
dataset is evaluation-only. The encoder is never fine-tuned. The readout is fitted
on factual frames only.

## Frozen settings

Do not change the env dynamics, the scene, the data seed, the holdout split or the
spec hyperparameters to improve a number. If an instruction cannot be followed,
stop and report it under "Prompt instructions not implemented".

## Data and checkpoints

`data/` is gitignored. It holds datasets, encoder caches and checkpoints, all
regenerated from code and seed. Never commit anything under `data/`, never commit
`.env` or a token.

## Commits and reports

Conventional commits, one logical commit per step, nothing pushed before approval.
After every task deliver a REPORT with these sections: Goal, What I built,
Decisions, Open, Next steps, Verification, Changed files vs main, and "Prompt
instructions not implemented". Append a BUNDLE with the full content of every new or
changed file.
