# STATUS — hindsight v1.0.0 close-out

Protocol: execute exactly ONE unchecked phase per run, top to bottom. Flip its checkbox
in the same push that completes it, and stop. Never re-open a checked phase.

- [x] PHASE 1 environment + gates (verify 5/5, pytest 112 passed / 1 skipped)
- [x] PHASE 2 readout sweep + eq.7 decision + diagnostics gate
- [ ] PHASE 3 planning evaluation + cardinal audit
- [ ] PHASE 4 release (1.0.0, merge, tag, GitHub Release, final REPORT)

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
