# WORK ORDER — hindsight v1.0.0 close-out (Task 5 to release)

Read `AGENTS.md` first; it is the base contract (install, verify, test, cardinal rule,
frozen settings). This file adds the owner deltas and the remaining steps. Progress is
tracked in `STATUS.md`: execute exactly ONE unchecked PHASE per run, then update
STATUS.md, commit, push, and stop.

## Cost discipline (hard rules)
- One phase per session. Keep every reply under ~15 lines.
- Full logs go to `data/logs/` (gitignored). Print only last lines (`| tail -n 5`).
- Batch related shell commands into single invocations.
- Never cat whole large files into context; use `grep -n` with small `-A/-B` windows.
- No subagents, no web search, no extra tools. Never re-run gates already checked off in STATUS.md.
- If the clone already exists in the workspace: `git fetch origin && git pull --ff-only`. Do not re-clone.
- If a step fails twice, stop and report the failure in <= 10 lines.

## Owner deltas to AGENTS.md
- Identity (repo-local, required for pushes):

```bash
git config user.name "ABetancourtRendon"
git config user.email "319635360+ABetancourtRendon@users.noreply.github.com"
```

- Token: arrives ONLY as the env var `GITHUB_TOKEN`, entered by the owner via
  `read -rs GITHUB_TOKEN && export GITHUB_TOKEN` in the SAME shell as the push.
  Never print it, never write it to a file or a remote URL or a report. Helper:

```bash
git config credential.helper '!f() { printf "username=x-access-token\npassword=%s\n" "$GITHUB_TOKEN"; }; f'
```

- Push after EVERY completed phase (owner instruction 2026-12-16 supersedes the
  AGENTS.md approval clause). Verify with `git ls-remote origin`. Never force-push,
  never amend, never rewrite history. On push refusal: check identity first, else STOP.
- Recovery: `git fetch origin` first; rebuild from origin, no other source.
- Never change frozen settings, seeds, splits, budgets or criteria to improve a number.
- Never use counterfactual outcomes for training or model selection; the encoder is
  never fine-tuned; the readout is fitted on factual frames only;
  `tests/test_cardinal_rule.py` must pass at every phase.
- Report sections after each phase (1-3 lines each): Goal / What I built / Decisions /
  Open / Next steps / Verification / Changed files / "Prompt instructions not implemented".

## Verified origin state (2026-12-18)
`main` = 455b55b + docs archive commits (docs/). `feat/boat-env` holds all Task 5 code
through f3bab99 + WORKORDER/STATUS docs: full SDK, 14 test files (incl.
test_cardinal_rule.py, test_evaluate_planning.py), scripts incl. train_boat,
collect_boat, evaluate_factual_predictor, evaluate_counterfactual, evaluate_planning
(frozen protocol, 8f17de3), sweep_readout + evaluate_readout_sweep (fa823f0, f3bab99),
probe_blur_embedding, setup_cpu.sh.
Audit targets to reproduce or beat (never tune towards): pytest 112 passed/1 skipped;
verify PASS 4/5 (encoder_smoke SKIP: HF cache missing); predictor timing 215.7 ms
(limit 1000); boat_rho 1.5e-31 / 0.153; holdout loss 0.02749837; calibration 0.792 px;
eq.7 joint R2 0.933 (target >= 0.95); relative risk 0.20-0.37, CI [0.229, 0.286];
diagnostics gate RMS <= 4.29 px/axis vs best decoder 4.33 px/axis.

## PHASE 1 — environment + gates
Clone, `git switch feat/boat-env`, apply identity + helper, `bash scripts/setup_cpu.sh`.
Regenerate data/caches from code and seed (collect_boat, train_boat as verify requires);
pre-download DINOv2-S into the local HF cache. Run verify (expect PASS 5/5) and pytest
(expect 112 passed, 1 skipped). Compare with the audit targets; drift beyond noise ->
STOP and report. Update STATUS.md, push.

## PHASE 2 — readout sweep + eq.7 decision
Run the committed sweep (`scripts/sweep_readout.py`, `scripts/evaluate_readout_sweep.py`),
selection on factual data only. Decide by preregistered rule B: (i) non-delivery candidate
+ official gate passes -> REACHED; (ii) delivery candidate -> report world-model bottleneck
+ blur-probe ceiling (`scripts/probe_blur_embedding.py`); (iii) between -> NOT REACHED +
measured floor. The 2 px calibration gate is never relaxed.
Then eq.7 joint R2 (0.933, target >= 0.95): adopt a longer-trained narrow readout
(supported by commit 7577d7f, hidden widths) if it clears the target on factual data and
re-run `evaluate_counterfactual.py`; else document the blur-probe ceiling. Confirm the
diagnostics gate RMS <= 4.29 px/axis still holds. Update STATUS.md, push.

## PHASE 3 — planning evaluation + cardinal audit
Run `scripts/evaluate_planning.py` under the frozen protocol of commit 8f17de3: 400 events
= 200 holdout episodes x 2 goals; goals = true outcomes of uniformly drawn actions
(default_rng(0), episode-major) under the realized disturbance; CE 3 iters x 64 samples
for every planner; hindsight (eq.7) vs no_outcome pi(mu(z_t,a)) vs shuffled-outcome
(5 re-pairings, seed 0); distances in the simulator; anchors = optimal action and
mean-dynamics aim; criteria: ship-blocking >= 0.20, target >= 0.35, stretch >= 0.60 +
success@10px >= 0.40; 30-min cap with the fixed 100-event subset fallback. No protocol
changes of any kind. Run `tests/test_cardinal_rule.py` and confirm no counterfactual
leakage in the sweep or the planning. Update STATUS.md, push.

## PHASE 4 — release
Bump pyproject to 1.0.0; README Status -> v1.0.0 with the final numbers (note pushes
follow this file's push discipline). Merge feat/boat-env -> main (a merge commit is
fine; main also carries the docs/ archive - preserve it, do not delete it). Tag v1.0.0,
push the tag. Create the GitHub Release "v1.0.0" (notes = final REPORT summary). Final
REPORT. Update STATUS.md all done, push.
