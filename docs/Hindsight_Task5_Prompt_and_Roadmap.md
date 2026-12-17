# Hindsight — Task 5 Prompt, Final-Product Roadmap, and Buyer List

## 1. Next-step prompt (Task 5 — paste into a fresh session)

```text
Task 5 — Stretch-goal sprint: eq.7 joint R² >= 0.95 and relative_risk <= 0.05.

Repository: hindsight. Read AGENTS.md first and follow it strictly: the cardinal
rule (counterfactual outcomes are never used for training or model selection;
the encoder is never fine-tuned; the readout is fitted on factual frames only)
and the frozen settings (no changing env dynamics, scene, data seed, holdout
split or spec hyperparameters to improve a number). If an instruction cannot
be followed, stop and report it under "Prompt instructions not implemented".

State you start from (all verified in Task 4, see
upload/hindsight_counterfactual_evaluation.json):
- Checkpoint data/checkpoints/boat_n2000_seed0_k1/best.pt, SHA256 unchanged
  before/after eval; factual holdout loss stored = recomputed = 0.02749837;
  factual replay max abs diff = 0.0. Reproducibility is closed, do not touch it.
- Every ship_blocking and target check passes (R² >= 0.85, beats
  no_outcome_predictor, shuffled_outcomes <= 0, calibration error 0.79 px
  <= 2 px).
- Two stretch items FAIL:
  1) eq.7 joint counterfactual R² = 0.933 vs target >= 0.95
     (per-scheme readout: uniform 0.948, gate 0.933, negated 0.902; uniform
     feature 0.933). Squared-error decomposition: eq.7 joint 9.71 px,
     eq.6 10.95 px, no_outcome 20.1 px, factual 31.0 px.
  2) relative_risk on alt-action schemes = 0.20-0.37 (best: uniform readout
     0.201; gate readout 0.256; negated 0.366) vs target <= 0.05. The
     calibration scheme passes (0.0017), the target scheme does not.

Goal: reach both stretch items without breaking any currently passing check.
If a stretch item is not reachable under the frozen rules, that is an
acceptable result — deliver the measured evidence of why it is a floor, not a
rule violation.

Plan:
1. Per-event error analysis of the existing evaluation output: where do the
   9.71 px live (scheme, episode, action magnitude, disturbance)? Report the
   10 worst events and what fraction of total squared error they carry.
2. Explain the eq.6 -> eq.7 gap (~1.2 px): does the readout pi truncate
   outcome information available in feature space? Rank/conditioning analysis
   of readout vs encoder coordinates.
3. Readout capacity and training sweep, selected by factual holdout loss
   only (wider/deeper head, more readout epochs). If readout capacity is a
   frozen spec hyperparameter, stop and report instead of sweeping.
4. Relative-risk analysis: is 0.20+ an artifact of gate thresholds / readout
   conservatism (correction pulled toward the factual outcome)? Where allowed,
   sweep gate parameters; also bootstrap a confidence interval on
   relative_risk at n_events = 400 to show whether <= 0.05 is even measurable.
5. Re-run scripts/evaluate_counterfactual.py (writes
   data/logs/evaluate_counterfactual.json, ~10 s), then
   .venv/bin/python -m hindsight.verify and .venv/bin/python -m pytest -q.
6. Acceptance: ship_blocking and target checks still PASS; each stretch item
   either PASSES with the new numbers, or FAILS with a quantified floor
   explanation. Nothing that passed before may regress.

Deliverables: Task 5 REPORT with sections Goal, What I built, Decisions, Open,
Next steps, Verification, Changed files vs main, Prompt instructions not
implemented; append the BUNDLE with full content of every new or changed file.
Updated data/logs/evaluate_counterfactual.json. A one-paragraph verdict per
stretch item: REACHED, or NOT REACHABLE + evidence.
```

## 2. Remaining actions until final product (simple)

1. **Task 5 — Stretch sprint.** Push eq.7 joint R² from 0.933 to 0.95+ and
   relative_risk from ~0.20–0.26 to 0.05, or prove a measured floor. 
2. **Task 6 — Diagnostics skeletons.** Implement
   `hindsight.diagnostics.shuffle_test` and `hindsight.diagnostics.diagnose`
   (reuse the shuffle logic already proven in the evaluation harness).
3. **Task 7 — Planning.** Implement `hindsight.hindsight_plan` (cross-entropy
   search over the counterfactual correction) — this completes the public API.
4. **Scope call (decide, don't build by default).** `envs/reach.py` skeleton
   and k=2/3 multi-step context frames: in v1 or out? Recommend: out of v1.
5. **Final verification.** `hindsight.verify` PASS + `pytest -q` green, README
   status updated from v0.0.1 to v1.0.0.
6. **Ship.** Publish through `scripts/publish.sh` after approval; final
   REPORT + BUNDLE; tag release.

That is the whole path: two fixes, two functions, one scope call, verify, ship.

## 3. Businesses that can buy us / use us

What we sell: the counterfactual layer for world models — "what would a
different action have done under the disturbance that actually occurred",
with validity guarantees (rho estimation, shuffle tests, calibration).

### Could buy us (acquirers)

| Category | Names | Why |
| --- | --- | --- |
| Frontier AI labs | Google DeepMind, Meta FAIR, Microsoft, Anthropic, Apple AIML | World models and agent safety evals are core research bets |
| Robotics foundation-model startups | Physical Intelligence, Skild AI, Figure AI, 1X, Covariant | Need off-policy "what if action B" from robot logs |
| Autonomous driving | Waymo, Zoox, Pony.ai, Aurora, Mobileye | Counterfactual replay of near-misses; off-policy evaluation |
| Simulation platforms | NVIDIA (Omniverse/Isaac), Siemens, Ansys, MathWorks | A counterfactual layer is a natural add-on to world simulators |
| Quant finance | Citadel, Two Sigma, Jane Street, Man Group | Counterfactual strategy evaluation = their daily problem |
| Big tech robotics/ops | Amazon Robotics, Tesla (Optimus) | Warehouse and fleet world models at scale |

### Could use us (customers)

- Robot learning teams — safe policy improvement from logged data.
- AV / autonomy teams — off-policy evaluation and near-miss analysis.
- Industrial process control (ABB, Rockwell, Honeywell) — "what if the
  operator had done X" incident analysis.
- Energy grid operators — disturbance counterfactuals for dispatch review.
- Quant and trading teams — strategy counterfactuals without live risk.
- Insurance — what-if scenario pricing and attribution.
- Game studios — NPC world-model evaluation.
- Health-tech (offline RL from patient histories) — later, with regulation.

Best first targets: robotics foundation-model startups and AV teams — they
have the data, the pain, and the budgets today.
