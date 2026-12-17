# Hindsight — Task 5 Continuation Prompt and Adjusted Roadmap

## 1. Paste-ready continuation prompt (adjusted after full archive review)

```text
Task 5 continuation — run the readout sweep and close the stretch verdicts.

Repository: hindsight, branch feat/boat-env at eb76a5c. Read AGENTS.md and
Task5_stretch_README.md first; the report's state and rules stand. Cardinal
rule and frozen settings unchanged. Selection stays on factual data only.

1. Restart or wait out the two background jobs from the README
   (restore_readout_frames.py, probe_blur_embedding.py negated 8).
2. .venv/bin/python scripts/sweep_readout.py --time-steps to size the grid;
   decide the grid (allowed only before the first fit), then run
   .venv/bin/python scripts/sweep_readout.py and
   .venv/bin/python scripts/evaluate_readout_sweep.py.
3. Re-run scripts/analyze_counterfactual.py to fold in the negated probe
   (the ideal-world-model contrast).
4. On an IDLE machine: .venv/bin/python scripts/evaluate_counterfactual.py,
   then .venv/bin/python -m hindsight.verify and .venv/bin/python -m pytest -q.
   The previous timing failure (2002.8 ms vs 1000 ms) was machine load; a
   clean re-run is required before it counts.
5. Acceptance, with two expectations set by review:
   - Item 1 (eq.7 joint R^2 >= 0.95, RMS <= 8.42 px) is the win condition.
     A candidate near-linear on model outputs while keeping calibration
     <= 2 px plausibly lands near 5.6 px RMS (R^2 ~ 0.977).
   - Item 2 (relative_risk <= 0.05, RMS <= 4.29 px) is likely structurally
     blocked with the frozen world model: even PCA-128-level contrast
     accuracy gives ~0.087, and the oracle-gain floor is 0.151. If the sweep
     confirms this, close the item NOT REACHABLE with the measured floor
     evidence and report the best risk achieved. Do not bend frozen
     settings to chase it.
   - Nothing that currently passes (ship_blocking, target checks,
     calibration 0.79 px) may regress.
6. Rebuild the report with make_bundle.py (README step 7) and deliver the
   REPORT + BUNDLE with the same sections as before.

Deliverables: data/logs/sweep_readout_selection.json, the updated
data/logs/evaluate_counterfactual.json, the completed Task 5 report, and a
one-paragraph verdict per stretch item: REACHED or NOT REACHABLE + evidence.
```

## 2. Remaining actions until final product (adjusted)

Confirmed by the full BUNDLE (Part B): `hindsight_plan` and
`shuffle_test` are already implemented on the branch, with
`evaluate_planning.py` and their tests. The old roadmap's Tasks 6-7 are done.

1. Run the Task 5 continuation above — the sweep is the only unmeasured
   question left in the whole project.
2. Scope calls: `diagnose` stays a simulator-only skeleton (per Task 2, C1 it
   is outside the public API) — leave it or implement the ~15-line wrapper;
   `envs/reach.py` and k=2/3 context frames — recommend out of v1.
3. README status bump to v1.0.0 (planning and shuffle_test no longer raise
   NotImplementedError on the branch).
4. Idle-machine verify PASS + full pytest green.
5. Push (needs your GITHUB_TOKEN, your side) and tag the release.

## 3. Transfer alternatives if the chat refuses an upload again

1. Paste as plain text in the message body — proven to work; large pastes
   land in the sandbox as files.
2. Push to GitHub (github.com/ABetancourtRendon/Hindsight) — I have GitHub
   access in this session and can read files, commits and diffs directly.
3. Any URL — a secret GitHub gist, Dropbox or Drive link; I fetch it.
4. Retry as a single .zip attachment — often passes when text files fail.
5. Or hand the continuation to me: I have the repo at Task 4 state, every
   Task 5 file's full content, and data/ regenerates from code + seed.
