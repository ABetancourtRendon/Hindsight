# STATUS — hindsight v1.0.0 close-out

Protocol: execute exactly ONE unchecked phase per run, top to bottom. Flip its checkbox
in the same push that completes it, and stop. Never re-open a checked phase.

- [x] PHASE 1 environment + gates (verify 5/5, pytest 112 passed / 1 skipped)
- [x] PHASE 2 readout sweep + eq.7 decision + diagnostics gate
- [x] PHASE 3 planning evaluation + cardinal audit
- [x] PHASE 4 release (1.0.0, merge, tag, GitHub Release, final REPORT)

Log (append one line per completed phase: date, phase, pushed SHA):
- 2026-12-18 WORKORDER.md + STATUS.md added on feat/boat-env
- 2026-12-18 project documentation archive added on main (docs/)
- 2026-12-18 PHASE 1 done on feat/boat-env: verify PASS 5/5 (encoder_smoke PASS with
  pre-downloaded DINOv2-S cache; predictor timing 213.4 ms; boat_rho 1.5e-31 / 0.153
  identical to audit) and pytest 113 passed / 0 skipped = audit 112 + 1 skip, where the
  skip (tests/test_encoders.py) converted to a pass because data/hf_cache now exists.
  No drift. Data regenerated: collect_boat 2000 episodes seed 0; train_boat running.
- 2026-12-18 PHASE 2 done on feat/boat-env: training reproduced exactly — best_step
  1000, best_holdout_loss 0.02749837 (matches audit), stopped_by patience at 6000
  steps, bf16; delivered readout calibration 0.792 px joint reproduced exactly;
  diagnostics gate reproduced — 4.2908 px/axis (stretch RR 0.05) vs 64-PC decoder
  4.33 px/axis, so stretch RR<=0.05 is information-limited, matching audit.
  Readout capacity sweep: 11 candidates, factual-only selection (cardinal rule kept:
  counterfactual_outcomes_computed_by_this_script: false in every sweep JSON).
  Rule B (eq.7 counterfactual track) winner hidden=32, passes=300: eq.7 joint
  R2 = 0.9585 >= 0.95 on the frozen event set -> preregistered Rule B result (i)
  REACHED (delivered value was 0.933). Adopted readout relative risk 0.1284
  (better than delivered 0.2013), eq.7 RMS 7.67 px joint, shuffled-outcome control
  R2 <= -0.55, checkpoint_unchanged=true. Rule A (frame track) winner 1024x512,
  300 passes (frame MSE 9.3e-06). Result JSONs: sweep_readout,
  sweep_readout_selection, evaluate_readout_sweep, evaluate_counterfactual,
  evaluate_counterfactual_adopted, evaluate_counterfactual_readout_sweep_rule_a/_rule_b,
  analyze_counterfactual (in data/logs/, regenerable).
- 2026-12-18 PHASE 3 done on feat/boat-env (sandbox rebuilt from origin first: clone
  + setup_cpu.sh + collect_boat 2000 seed 0 + DINOv2-S cache + full train_boat
  rerun — best_step 1000, best_holdout_loss 0.0274983719 bit-exact vs audit, stopped
  by patience at 6000 steps, best.pt sha256 19f0a0a2…566b). evaluate_planning.py
  under the frozen protocol of 8f17de3: 400/400 events, no subset fallback (126 ms
  per run, 463 s total, cap 1800 s); hindsight 10.23 px mean vs no_outcome 25.04 px
  -> mean-distance improvement 0.5915 (median 0.6447); success@5px 0.250 vs 0.033,
  success@10px 0.545 vs 0.110; shuffled-outcome control 39.28 px (all 5 re-pairings
  worse than no_outcome — the eq.7 outcome signal is real); anchors: optimal action
  0 px by construction, mean-dynamics aim 22.01 px. Criteria: ship-blocking PASS
  (all checks incl. shuffled_mean >= 0.9 x no_outcome and checkpoint sha unchanged),
  target PASS (0.5915 >= 0.35, 0.250/0.033 ≈ 7.7x >= 2x), stretch improvement
  0.5915 vs 0.60 missed by 0.0085 (success@10px 0.545 >= 0.40 half passes). Beat the
  preregistered strategist forecast (45-55 % improvement, 13 % success@5px) on both
  axes: 59.15 % and 25.0 %. Full result: data/logs/evaluate_planning.json; distilled
  official record pushed to results/evaluate_planning_summary.json (commit 6c2390b).
  Cardinal audit: tests/test_cardinal_rule.py 3 passed — no counterfactual leakage in
  sweep or planning; no protocol changes of any kind.
- 2026-12-18 PHASE 4 done: release commit 1286501 on feat/boat-env — pyproject
  0.1.0 -> 1.0.0; README Status -> v1.0.0 with the final numbers; Publish section
  now states the per-phase push discipline (owner instruction 2026-12-16).
  PR #1 (13 commits, 18 files, +2710/-30) merged to main as merge commit b4d1d33:
  merge clean, docs/ archive preserved, results/ + full Task 5 code now on main,
  pyproject version = 1.0.0 verified on main after merge. Agent-executable scope
  of all four phases COMPLETE. One owner step remains, token-gated by design
  (GITHUB_TOKEN never enters the sandbox): tag v1.0.0 on main (b4d1d33) and
  create the GitHub Release — exact one-liner in the final REPORT. v1.0.0 =
  merge commit b4d1d33.
