# Task 5 stretch sprint — independent audit of `hindsight_task5_stretch.bundle`

Audited 2026-12-15, in this sandbox, from the uploaded bundle only (refs `feat/boat-env → f3bab99`, `main → 455b55b`, exactly as the resume states). Purpose: replace the missing archive cross-check with direct verification, settle the open Task 6/7 question, and fix the interpretation rules for the sweep results **before** anyone reads them.

---

## 1. What was verified directly (measured here, on the bundle tip)

| Check | Result |
| --- | --- |
| Bundle refs | `feat/boat-env f3bab99`, `main 455b55b` — match the resume exactly |
| Commits `main..feat/boat-env` | 6 commits: `130e3ad`, `8f17de3`, `7577d7f`, `80de7ef`, `fa823f0`, `f3bab99` — messages match the resume list one for one |
| Diff vs main | 14 files, +2537/−25 (planning, diagnostics, 4 new scripts, 4 test files, README) |
| venv | rebuilt from pinned `scripts/setup_cpu.sh` (Python 3.12.16, torch 2.15.0 CPU) |
| `pytest -q` | **112 passed, 1 skipped, 22.6 s** — the missing final test result now exists; the skip is `tests/test_encoders.py:37` ("the checkpoint is not cached"), documented, not a fake pass |
| `python -m hindsight.verify` | **RESULT PASS (4 of 5)**, exit 0: `import_without_torch` PASS, `encoder_smoke` SKIP (no HF cache here), `predictor_timing` **215.7 ms** (limit 1000), `boat_rho` PASS (1.5e-31 / 0.153), `git_hygiene` PASS |

Two loose ends from the earlier partial report are thereby closed:

- **predictor_timing**: 215.7 ms idle on the same 2-core-class machine. The earlier 2002.8 ms was pure load contention (two encoder jobs at once), not a regression. No re-run on an "idle machine" needed for evidence — though the build sandbox should still record its own verbatim output for the report.
- **final pytest**: green at `f3bab99`, including the updated cardinal-rule tests.

## 2. Implementation status — the Task 6/7 open question is settled

| Feature | Status on `feat/boat-env` |
| --- | --- |
| `hindsight.hindsight_plan` (Task 7) | **Implemented.** Cross-entropy search over eq. 7; candidates scored in batches (`counterfactual_states`, eq. 7 for N candidates with one shared outcome term); deterministic seed derived from (goal, factual action); transition state labels never read; finite-score and shape guards |
| `scripts/evaluate_planning.py` (Task 7 eval) | **Implemented, protocol pre-registered in the commit itself**: 400 events (200 holdout episodes × 2 reachable goals), baselines `no_outcome` and `shuffled_outcome` (5 re-pairings, shared candidates), anchors (optimal action, mean-dynamics aim), criteria frozen: ship-blocking improvement ≥ 0.20, target ≥ 0.35, stretch ≥ 0.60; 30-min budget with a pre-declared 100-event fallback subset; the strategist forecast (45–55%) recorded before any run |
| `hindsight.diagnostics.shuffle_test` (Task 6) | **Implemented** — `score_events` in readout mode, returns `r2_true` / `r2_shuffled` / `n_shuffles` |
| `hindsight.diagnostics.diagnose` (Task 6) | **Still a skeleton** (`NotImplementedError`, diagnostics.py:140) — honestly declared in README |
| Reaching env (`envs/reach.py`) | Still a skeleton — consistent with the v1 scope decision to exclude it |
| Readout widths (`7577d7f`) | Backward compatible: hidden widths stored in readout state, default unchanged (512, 256); old checkpoints load unchanged |

Net: **Task 7 is done on the branch; Task 6 is half done** (shuffle_test yes, diagnose no). The v1 roadmap narrows to: Task 5 closure → `diagnose` → range decision → final verify/pytest → version bump.

## 3. Cardinal-rule audit — PASS, and mechanized

- `scripts/sweep_readout.py`: selection is factual-only. Rules A and B are fixed in the docstring *before the first run*; the selection JSON is written before any scoring and contains `"counterfactual_outcomes_computed_by_this_script": false`; the checkpoint SHA256 is recorded before and after and must be unchanged.
- `tests/test_cardinal_rule.py`: the allowlist of scripts allowed to read `disturbances` is machine-checked, and a dedicated test text-scans `sweep_readout.py` for forbidden identifiers (`disturbances`, `build_events`, `sample_alt_actions`, `score_events`, `counterfactual_r2`, `oracles`). The rule is no longer a promise; it is a test.
- `scripts/evaluate_readout_sweep.py`: evaluation only — scores the delivered readout and all 11 candidates on the frozen Task 4 buckets, then runs the frozen evaluation itself on the two selected readouts from their predictor files, cross-checking that both scorings agree to 1e-9 and the checkpoint is untouched.

## 4. How to read the sweep results — interpretation rules, fixed now

The grid is 11 candidates: 7 widths × 300 passes plus 4 narrower widths × 1000 passes, sized from the pass timing (0.69 s/pass at 2 threads, 182 steps/pass) before the first fit.

**Rule B is the decision-relevant rule.** Rule A selects on frame reconstruction loss alone; rule B selects on `pi(mu(z_t, a))` decoded loss among candidates whose calibration stays ≤ 2 px/axis — and eq. 7's decode is exactly the `pi(mu(z_t, a'))` path, so B's factual decoded loss is the direct factual proxy of the quantity that matters. A can favor a frame-reconstructor that decodes poorly.

Verdicts (write these into the report before opening the result JSONs):

1. **Rule B picks a non-delivered candidate and its official eval reaches gate R² ≥ 0.95** → the eq. 7 stretch is reached by readout capacity alone. Report the candidate name, both result JSONs, and the unchanged checkpoint SHA.
2. **Rule B picks the delivered readout (`weights_equal_delivered`)** → readout capacity is not the bottleneck; the binding constraint is the world model. The required quantified bottom line is the blur-probe ceiling.
3. **Rule B improves R² but stays below 0.95** → with the probe files present, the analysis yields the ideal-world-model (blur-contrast) decode error; report "remaining error is world-model error; best achievable eq. 7 R² ≈ X under the frozen checkpoint" as the stretch-goal evidence. Do not chase the last points by touching the checkpoint.
4. **relative_risk ≤ 0.05**: frozen arithmetic from the earlier run says this needs decoded RMS ≈ ≤ 4.29 px/axis, and the best diagnostic decoder reached only 4.33 px/axis, with bootstrap CI [0.229, 0.286] for the risk. Decision rule: unless the rule-B candidate's factual `decoded_error_px` is ≤ ~4.3 px/axis, close this stretch as **structurally blocked by the world model**, citing those numbers. Readout width will not move it.

Guardrail: any post-hoc change (relaxing the 2 px calibration gate to admit a candidate, re-weighting the rules after seeing counterfactual scores) would void the pre-registration. If the numbers tempt such a change, report a conflict instead.

## 5. Remaining work, in order

1. **Probes** in the build sandbox: `factual` and `negated`, 8 draws/side, each pinned to a core (~20–36 min). Needed for the ideal-world-model contrast.
2. **Final chain** on the idle machine: `analyze_counterfactual.py`, `evaluate_counterfactual.py`, `hindsight.verify`, `pytest -q`. Verify + pytest are now known green at `f3bab99` (Section 1); the build sandbox still runs them so the REPORT carries its own verbatim output.
3. **If rule B (or A) chose a non-delivered readout**: `analyze_selected_readout.py` on that `rule_*.pt` with its rule evaluation JSON.
4. **Check `evaluate_planning.json` exists** in the build sandbox's `data/logs/`. The planning evaluation is pre-registered and committed but is not in the bundle, and nothing uploaded shows its numbers. If it never ran, it belongs in the final chain (30-min budget, built-in 100-event fallback); if it ran, its numbers go into the report.
5. **Report**: run the numbers script, rewrite the report header with the new commit hashes (the old bundle README still names `c298575`/`c936d5b`/`eb76a5c`, which no longer exist), then `make_bundle.py`.
6. **Push protocol unchanged and still blocked**: main was never pushed (GH007, email privacy). Fix the GitHub setting, then push main once and confirm `git ls-remote origin refs/heads/main`, then `feat/boat-env` per the approved protocol. Nothing in Task 5 changes SHAs, so no rewrite is needed.

## 6. What this audit could not check (not in the bundle)

- The sweep result files (`sweep_readout_selection.json`, `sweep_readout.json`, `evaluate_readout_sweep.json`, the rule A/B evaluations), the caches, the helpers, the timing and restore logs — they live in the build sandbox. Everything said about them above is code-level, not result-level.
- The planning-evaluation numbers (same reason).
- Byte-level identity of the recreated commits `130e3ad`/`8f17de3` against the lost `c298575`/`c936d5b`/`eb76a5c` — the resume claims identical content; the green suite and coherent diffstat support it, but the lost objects are unrecoverable for a true diff.

## 7. Security note — act on this

The GitHub personal access token was pasted in plaintext into this chat and re-appears in three of the pasted task files. Nothing in the repository stores it (`git_hygiene` guards that), but the transcript now contains it. After the push is unblocked: revoke and rotate the token (GitHub → Settings → Developer settings), issue a fine-grained replacement scoped to contents:write on this repository only with a short expiry, and prefer exporting `GITHUB_TOKEN` in the sandbox over pasting it into chat. Never put it in a commit, file, remote URL, or the report — that rule held; keep holding it.
