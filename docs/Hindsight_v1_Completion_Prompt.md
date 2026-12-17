# Hindsight — Final Work Order: Task 5 closure, then v1.0.0

How to use: paste the block below, unchanged, into the agent session that owns
`/home/z/my-project/hindsight` (the build sandbox). It is self-contained. At
session start you hand the agent exactly one live item: the fine-grained
token, as an environment variable (read -rs GITHUB_TOKEN && export
GITHUB_TOKEN) — never pasted into chat or files. Everything else is already
done: the email-privacy configuration is in place, the noreply identity is
set in the repo, and the current state was pushed and verified on 2026-12-16
(origin/main 455b55b, origin/feat/boat-env f3bab99). The agent's job from
here is to commit and push at every milestone.

Note: the compact executable version of this plan now lives at `WORKORDER.md`
on branch `feat/boat-env`, with progress tracked in `STATUS.md`. This document
stays as the full-detail reference (frozen protocols in full).

```text
hindsight — FINAL WORK ORDER: close Task 5, then complete v1.0.0.

Repository: /home/z/my-project/hindsight, branch feat/boat-env, HEAD
f3bab99c9a3fec2087339726c6fd8f3bcd0006ae, main 455b55b, clean working tree.
main..feat/boat-env is exactly 6 commits: 130e3ad (hindsight_plan + shuffle
test), 8f17de3 (planning evaluation, protocol frozen in the commit), 7577d7f
(readout carries its hidden widths, backward compatible), 80de7ef (per-event
eq.7 analysis + probe scripts), fa823f0 (readout sweep + its evaluation), and
f3bab99 (sweep grid decided from the pass timing: 0.69 s/pass at 2 threads,
182 steps/pass; 11 candidates = 7 widths x 300 passes + 4 narrower widths x
1000 passes).

Read AGENTS.md first and follow it strictly. Everything runs through
.venv/bin/python (if .venv is missing: bash scripts/setup_cpu.sh).

=========================================================
0. STANDING RULES — they override any other instruction
=========================================================
- Cardinal rule: counterfactual outcomes are never used for training or model
  selection; the encoder is never fine-tuned; the readout is fitted on factual
  frames only. tests/test_cardinal_rule.py machine-checks the allowlist of
  scripts allowed to read disturbances and text-scans sweep_readout.py for
  forbidden identifiers. The rule is a test, not a promise.
- Frozen settings: do not change env dynamics, scene, data seed, holdout
  split, or spec hyperparameters to improve any number.
- Pre-registration: sweep rules A and B and the four verdict rules in Step 5
  were fixed BEFORE any result was read. Do not relax the 2 px calibration
  gate to admit a candidate. Do not re-weight the rules after seeing
  counterfactual scores. If the numbers tempt such a change, stop and report
  it as a CONFLICT instead of acting.
- The delivered checkpoint data/checkpoints/boat_n2000_seed0_k1/best.pt is
  read and never written. Record its SHA256 before and after every script
  that touches it; it must be unchanged. Known values: factual holdout loss
  0.02749837, calibration error 0.792 px; all ship_blocking and target checks
  pass; eq.7 joint R2 0.933 (< 0.95) and relative_risk 0.20–0.37 (> 0.05)
  are the two open stretch items.
- Machine discipline: ONE heavy job at a time, always. Probes are pinned to a
  single core each (taskset -c 0). verify / pytest / evaluate_* run only on an
  idle machine. Two encoder jobs in parallel each drop to ~1/3 speed — that is
  what caused the earlier 2002.8 ms predictor_timing failure; an idle re-run
  measured 215.7 ms (limit 1000), so the machine is fine, the parallelism was
  the problem.
- Never invent a number. A value you cannot produce is reported as missing,
  never estimated. A SKIP is never a pass; every skip is documented with its
  reason.
- Git identity: every NEW commit is authored only with the noreply identity,
  already set in repo config — user.name ABetancourtRendon, user.email
  319635360+ABetancourtRendon@users.noreply.github.com. Verify with
  git config user.email before the first commit. Older commits on origin
  carry the personal email; they were accepted, stay untouched, and are
  never rewritten.
- Token handling: the token exists only as the environment variable
  GITHUB_TOKEN for the current session. The ephemeral credential helper in
  .git/config reads it at push time; the token itself is never printed,
  stored in a file, committed, embedded in a remote URL, or written into
  the report. unset GITHUB_TOKEN when the session ends.
- Commit-and-push discipline: commit after every completed step with a
  clear message, then push immediately and verify:
    git push origin feat/boat-env
    git ls-remote origin refs/heads/feat/boat-env   (remote SHA == local HEAD)
  Never leave more than one milestone unpushed. Never force-push, never
  amend or rewrite a commit that origin already has.

=========================================================
1. IF THE SANDBOX WAS ROLLED BACK — RECOVER FIRST
=========================================================
origin (github.com/ABetancourtRendon/Hindsight) now holds both branches:
main 455b55b and feat/boat-env f3bab99c9a3fec2087339726c6fd8f3bcd0006ae.
If git log does not show f3bab99 on feat/boat-env, recover in this order:
  a. Primary — fetch from origin (GITHUB_TOKEN exported; the credential
     helper in .git/config authenticates fetch as well):
       cd /home/z/my-project/hindsight && git fetch origin
         && git checkout -f -B feat/boat-env origin/feat/boat-env
         && git branch -f main origin/main
  b. Fallback — the uploaded bundle (exists at
     /home/z/my-project/upload/hindsight_task5_stretch.bundle):
       git fetch /home/z/my-project/upload/hindsight_task5_stretch.bundle
         feat/boat-env:refs/remotes/bundle/feat/boat-env main:refs/remotes/bundle/main
         && git checkout -f -B feat/boat-env bundle/feat/boat-env
         && git branch -f main bundle/main
  c. Restore the push setup if .git/config lost it:
       git config user.name "ABetancourtRendon"
       git config user.email "319635360+ABetancourtRendon@users.noreply.github.com"
       git config credential.helper '!f() { printf "username=x-access-token\npassword=%s\n" "$GITHUB_TOKEN"; }; f'
  bash scripts/setup_cpu.sh
  If a caches_task5_stretch directory exists under /home/z/my-project/upload/
  or /home/z/my-project/download/, copy its *.npy into data/boat_n2000_seed0/;
  if not, the embedding caches rebuild on first use (slower, no rule change).
Then confirm: git rev-parse HEAD = f3bab99… and git status is clean.
If a helper script is missing (run_probes_chain.sh, run_final_chain.sh,
analyze_selected_readout.py, task5_stretch_report_numbers.py, make_bundle.py,
task5_stretch_report_header.md), rebuild it from its saved copy if one
exists, otherwise recreate it from its description in
/home/z/my-project/download/Task5_Audit_and_Next_Steps.md and note the
recreation in the report.

=========================================================
2. STEP 0 — INVENTORY: DO NOT REDO FINISHED WORK
=========================================================
Before running anything, check what already exists:
- data/boat_n2000_seed0/blur_probe_factual.npz and
  data/boat_n2000_seed0/blur_probe_negated.npz — if both exist and contain
  draws_per_side=8, seed 0, skip Step 1 entirely.
- data/logs/evaluate_planning.json — if it exists, skip Step 2 and copy its
  numbers into the report.
- data/logs/sweep_readout_selection.json, data/logs/sweep_readout.json,
  data/logs/evaluate_readout_sweep.json,
  data/logs/evaluate_counterfactual_readout_sweep_rule_a.json and _rule_b.json
  — these are the sweep outputs. Confirm each parses as complete JSON (no
  truncation). If the two rule evaluations are absent or truncated, re-run
  .venv/bin/python scripts/evaluate_readout_sweep.py on an idle machine
  (it is evaluation-only; the selection file must predate it).
List your inventory at the top of the report: exists / missing per file.

=========================================================
3. PHASE 1 — TASK 5 CLOSURE (strict order)
=========================================================

STEP 1 — Probes (only if missing from Step 0)
  bash /home/z/my-project/scripts/run_probes_chain.sh
Fallback, one job at a time, each pinned to its own core:
  taskset -c 0 .venv/bin/python scripts/probe_blur_embedding.py factual 8
  taskset -c 1 .venv/bin/python scripts/probe_blur_embedding.py negated 8
~20–36 minutes total. Outputs:
  data/boat_n2000_seed0/blur_probe_factual.npz
  data/boat_n2000_seed0/blur_probe_negated.npz
Both are required for the ideal-world-model contrast (the blur-probe ceiling)
in the analysis. The factual probe is a permitted re-use of the mean-embedding
machinery; it uses no counterfactual outcome.

STEP 2 — Planning evaluation (only if missing from Step 0; idle machine)
  .venv/bin/python scripts/evaluate_planning.py
The protocol is frozen in the commit that added the script — change nothing:
- 400 events = the 200 factual holdout episodes (index % 10 == 0) x 2 goals;
  goals are true outcomes of rng(0)-drawn actions, every goal exactly
  reachable, so the comparison measures aiming alone.
- Planners, same cross-entropy budget 3 iters x 64 samples, same candidates:
  hindsight (eq. 7 via hindsight.hindsight_plan), no_outcome
  (pi(mu(z_t, a))), shuffled_outcome (5 re-pairings via
  hindsight.metrics._re_pairings(200, 5, 0); no event keeps its own outcome).
- Anchors: the optimal action g' (0 px) and the mean-dynamics aim.
- Criteria (improvement = 1 - mean(hindsight)/mean(no_outcome) of true
  distance in px): ship-blocking = hindsight mean AND median below no_outcome,
  improvement >= 0.20, shuffled_outcome mean >= 0.9 x no_outcome mean,
  checkpoint sha256 unchanged; target = improvement >= 0.35 and success at
  5 px >= 2 x the baseline's; stretch = improvement >= 0.60 and success at
  10 px >= 0.40.
- Budget 30 minutes; if the pre-run projection exceeds it, the script plans
  the fixed 100-event subset instead and says so in the output.
- The recorded forecast, made before any run: improvement 45–55%, success at
  5 px near 13% against 3%.
Copy the JSON and the verbatim stdout into the report with the criteria table.
IF SHIP-BLOCKING FAILS: STOP here and report — that is a release blocker.
Do not tune anything; the criteria are frozen.

STEP 3 — Final chain (idle machine, exactly this order)
Capture the verbatim stdout of every command into the report.
  a. .venv/bin/python scripts/analyze_counterfactual.py
     (folds the negated probe in; produces the ideal-world-model contrast)
  b. .venv/bin/python scripts/evaluate_counterfactual.py
     (writes data/logs/evaluate_counterfactual.json, ~10 s)
  c. .venv/bin/python -m hindsight.verify
     Expected: RESULT PASS with all 5 checks measured on this machine
     (encoder_smoke needs the HF cache; if it SKIPs, record the reason —
     known reference values from the audit machine: predictor_timing
     215.7 ms, boat_rho 1.5e-31 / 0.153).
  d. .venv/bin/python -m pytest -q
     Expected: green; the known skip is tests/test_encoders.py:37 when the
     checkpoint is not cached. Any other failure: report it, do not mask it.
Record the checkpoint SHA256 before and after (a) and (b).

STEP 4 — Conditional selected-readout analysis
Read data/logs/sweep_readout_selection.json.
- If rule B selected the delivered readout (weights_equal_delivered true):
  skip this step and state in the report that readout capacity is not the
  bottleneck — the binding constraint is the world model.
- Otherwise run:
  .venv/bin/python /home/z/my-project/scripts/analyze_selected_readout.py .
    data/checkpoints/boat_n2000_seed0_k1_readout_sweep/rule_b.pt
    data/logs/evaluate_counterfactual_readout_sweep_rule_b.json
    data/logs/analyze_counterfactual_rule_b.json
- Do the same for rule A only if its candidate also differs from the
  delivered readout (rule_a.pt with
  evaluate_counterfactual_readout_sweep_rule_a.json, output
  data/logs/analyze_counterfactual_rule_a.json).

STEP 5 — Verdicts (write these BEFORE touching the report header)
Verdict 1 — eq.7 joint R2 >= 0.95, per the pre-registered rules:
  1. Rule B picked a NON-delivered candidate and its official evaluation
     reaches R2 >= 0.95 -> REACHED by readout capacity alone. Report the
     candidate name, both result JSONs, and the unchanged checkpoint SHA.
  2. Rule B picked the delivered readout -> capacity is not the bottleneck;
     the required quantified bottom line is the blur-probe ceiling: report
     the ideal-world-model decode error from the probes + analysis.
  3. Rule B improves R2 but stays below 0.95 -> with the probe files present,
     report the blur-contrast decode error and the line "remaining error is
     world-model error; best achievable eq. 7 R2 ~= X under the frozen
     checkpoint". Close as NOT REACHED with that measured floor. Do not chase
     the last points by touching the checkpoint.
Verdict 2 — relative_risk <= 0.05:
  Reaching it needs decoded RMS <= 4.29 px/axis; the best diagnostic decoder
  reached 4.33 px/axis; the bootstrap CI on the risk is [0.229, 0.286].
  Decision rule: unless the rule-B candidate's factual decoded_error_px is
  <= ~4.3 px/axis, close this stretch as NOT REACHABLE — structurally blocked
  by the world model — citing 4.29 vs 4.33 and the CI, and report the best
  risk achieved. Readout width will not move it.
Guardrail: any post-hoc change (relaxing the 2 px calibration gate,
re-weighting the rules after seeing counterfactual scores) voids the
pre-registration. If tempted, report a CONFLICT.
Each verdict is one paragraph: REACHED, or NOT REACHABLE + evidence.

STEP 6 — Report and bundle
  python3 -I /home/z/my-project/scripts/task5_stretch_report_numbers.py
    /home/z/my-project/hindsight
  → rewrite /home/z/my-project/scripts/task5_stretch_report_header.md with the
    TRUE hashes: main 455b55b; feat/boat-env 130e3ad, 8f17de3, 7577d7f,
    80de7ef, fa823f0, f3bab99. The old header still names c298575, c936d5b,
    eb76a5c — those commits no longer exist; replace every occurrence.
  → python3 -I /home/z/my-project/scripts/make_bundle.py feat/boat-env
    /home/z/my-project/download/Task5_stretch_REPORT_BUNDLE.md
    /home/z/my-project/scripts/task5_stretch_report_header.md
Report sections, unchanged: Goal, What I built, Decisions, Open, Next steps,
Verification, Changed files vs main, Prompt instructions not implemented.
The Verification section carries the verbatim outputs of Step 3 and the
planning criteria table. The BUNDLE carries the full content of every new or
changed file. No placeholders anywhere.

STEP 7 — Push (DONE for the current state; keep doing it at every milestone)
Verified live on 2026-12-16: origin/main = 455b55b and origin/feat/boat-env =
f3bab99c9a3fec2087339726c6fd8f3bcd0006ae — identical to local. The initial
push went through WITHOUT a GH007 rejection; there is nothing left to push
right now. From here, after every completed step (per the standing rules):
  git push origin feat/boat-env
  git ls-remote origin refs/heads/feat/boat-env   (must equal local HEAD)
When main also moves (Phase 2 release commit):
  git merge-base --is-ancestor origin/main main   (must succeed; if not,
     the histories diverged — STOP and report, do not force-push)
  git push origin main
Token for the session: the user provides it as the environment variable
(read -rs GITHUB_TOKEN && export GITHUB_TOKEN). The credential helper in
.git/config consumes it at push time. Never print it, never write it into
a file, commit, remote URL, or report; unset GITHUB_TOKEN when finished.
If a push is rejected with GH007 ("email privacy"): run git config
user.email — it must print
319635360+ABetancourtRendon@users.noreply.github.com; then make sure the
rejected commit was authored with it and push again. Never rewrite or
force-push history origin already has. If the push is still rejected after
that check, STOP and report the exact error.
Nothing is amended, nothing is force-pushed. Do NOT tag v1.0.0 yet — that
happens in Phase 2 after the version bump.

Phase 1 deliverables: blur_probe_factual.npz, blur_probe_negated.npz,
data/logs/evaluate_planning.json, updated
data/logs/analyze_counterfactual.json and evaluate_counterfactual.json,
conditional analyze_counterfactual_rule_b.json, the completed report +
bundle with true hashes, the two verdict paragraphs, verbatim verify and
pytest outputs.

=========================================================
4. PHASE 2 — v1.0.0 CLOSURE (only after Phase 1 deliverables exist)
=========================================================

STEP 8 — Implement hindsight.diagnostics.diagnose (the last skeleton)
Its contract is already written in its docstring; keep it exactly:
  diagnose(env, predictor, n_events=200) runs estimate_rho on paired rollouts
  of env, scoring each outcome frame with the predictor's encoder and
  readout; returns the keys documented on estimate_rho; counterfactual
  outcomes are used for this diagnostic only, never for training or model
  selection.
Evaluation-only: reuse estimate_rho in the same module; no training, no
selection. Add a test beside the other diagnostics tests; keep the whole
suite green. If it turns out to need more than a thin wrapper or any new
training, STOP and report instead of expanding scope.

STEP 9 — Scope decisions (record, do not build)
- envs/reach.py: OUT of v1. Keep the skeleton, honestly declared.
- k=2/3 multi-step context frames: OUT of v1.
State both decisions with a one-line rationale in the report's Decisions
section.

STEP 10 — Version bump
- pyproject.toml: version = "1.0.0".
- README.md: rewrite the status paragraph from "v0.1.0. Implemented so
  far: …" to v1.0.0, listing: the boat environment, the frozen DINOv2-s
  encoder, the world model + readout, the counterfactual correction
  (eq. 6 / eq. 7) with counterfactual R2, shuffle_test, diagnose,
  hindsight_plan, verify; one sentence per stretch-goal verdict; what is
  declared out of v1. Keep the "For agents" section accurate.
- Commit Phase 2 changes with a clear message.

STEP 11 — Final gate and final bundle (idle machine)
  .venv/bin/python -m hindsight.verify   → RESULT PASS, all 5 checks measured
  .venv/bin/python -m pytest -q          → green
Then rebuild the bundle so the report reflects the release commit:
  python3 -I /home/z/my-project/scripts/make_bundle.py feat/boat-env
    /home/z/my-project/download/Task5_stretch_REPORT_BUNDLE.md
    /home/z/my-project/scripts/task5_stretch_report_header.md

STEP 12 — Tag and publish (both gated on explicit user approval)
  git tag -a v1.0.0 -m "hindsight v1.0.0"   (on the release commit)
  Push the tag and the release commit ONLY after the user approves, using
  the session's GITHUB_TOKEN environment variable (the credential helper in
  .git/config authenticates both automatically):
    git push origin v1.0.0
    git push origin main
  Hygiene afterwards: unset GITHUB_TOKEN (or close the shell). This token
  was pasted into chat once, so it is single-session: the user revokes it
  (Settings → Developer settings → Personal access tokens) once the work
  is confirmed, and any future session gets a fresh fine-grained token
  scoped to ABetancourtRendon/Hindsight, Contents read+write, short expiry.

=========================================================
5. STOP-AND-REPORT GATES
=========================================================
Stop and report immediately (do not improvise) if any of these happens:
- The planning evaluation fails a ship-blocking criterion.
- verify or pytest fails and the fix would touch frozen settings.
- You feel tempted to relax a pre-registered rule (report as CONFLICT).
- diagnose needs more than a thin wrapper.
- A push is rejected (GH007 or non-fast-forward) and the identity /
  ancestor checks in Step 7 do not resolve it (report the exact error;
  never force-push).
- Any instruction here cannot be followed → record it under "Prompt
  instructions not implemented" and continue with what can be done.

=========================================================
6. NEVER-DO LIST
=========================================================
- Never train on or select with counterfactual outcomes; never fine-tune the
  encoder; never fit the readout on anything but factual frames.
- Never write the delivered checkpoint; record its SHA256 before/after.
- Never change env dynamics, scene, data seed, holdout split, or spec
  hyperparameters to improve a number.
- Never relax the 2 px calibration gate or re-weight rules A/B after seeing
  results.
- Never run two heavy jobs in parallel; probes get one pinned core each;
  verify/pytest/evaluations run on an idle machine.
- Never put a token in chat, files, commits, remote URLs, or the report.
- Never invent, extrapolate, or round a number you did not measure; never
  leave a placeholder in the report; a SKIP is never a pass.

=========================================================
7. FINAL DELIVERABLES CHECKLIST
=========================================================
Phase 1: both probe .npz files; evaluate_planning.json; updated
analyze_counterfactual.json and evaluate_counterfactual.json; conditional
analyze_counterfactual_rule_b.json; completed REPORT + BUNDLE with true
hashes and both verdict paragraphs; verbatim verify + pytest outputs; every
milestone commit pushed and verified (origin/feat/boat-env == local HEAD).
Phase 2: diagnose implemented + tested; reach.py/k-context decisions recorded;
pyproject 1.0.0 + README v1.0.0; final verify PASS + pytest green (verbatim);
final bundle; release commit pushed; tag v1.0.0 pushed after approval.
Report format for both phases: Goal, What I built, Decisions, Open, Next
steps, Verification, Changed files vs main, Prompt instructions not
implemented; BUNDLE appended with full file contents.
```
