# Hindsight — DeepSeek Harness (DSH) Migration & Configuration Guide

Purpose: move the Hindsight build (close Task 5, then complete v1.0.0) from the
GLM web sandbox to DeepSeekV4.1 Flash 1214 on the DeepSeek Harness desktop,
with zero loss of frozen protocol. The FINAL WORK ORDER
(`Hindsight_v1_Completion_Prompt.md`) is platform-agnostic and stays the
authority; this guide only wires the platform around it.

Division of labor: DSH executes the work order; this chat remains the
coordinator/auditor (paste DSH outputs here for verification against the work
order whenever you are unsure).

---

## 0. MIGRATION STEP 0 — SECURE THE NON-GIT ARTIFACTS (do this FIRST)

Git only carries code. The build also needs artifacts that were never in git.
Inventory of what exists where today:

| Artifact | Needed for | In your `upload/` here? | In GitHub? |
| --- | --- | --- | --- |
| `data/checkpoints/boat_n2000_seed0_k1/best.pt` | EVERYTHING (all evaluations) | NO — **NOT SECURED ANYWHERE** | No (gitignored) |
| embedding caches `*.npy` (3 files) | speed only (rebuild automatically) | No | No |
| `hindsight_task5_stretch.bundle` | git recovery fallback | YES | (origin now serves both branches) |
| `Task5_stretch_REPORT_BUNDLE.md` | report numbers reference | YES | No |
| `analyze_counterfactual.json`, `evaluate_counterfactual_stretch.json`, `verify_stretch.txt`, `Task5_stretch_README.md` | audit reference | YES | No |

Action, in order:
1. Search every machine/backup you have for `best.pt`
   (path pattern: `data/checkpoints/boat_n2000_seed0_k1/best.pt`).
2. If found: copy it into the new clone at exactly
   `data/checkpoints/boat_n2000_seed0_k1/best.pt`, then record its SHA256
   (`sha256sum`) in the report header area — the work order's before/after
   SHA rule now uses THIS value.
3. If NOT found: the checkpoint must be retrained with the frozen recipe
   (same env, seed 0, n=2000, k=1 — recipe documented in AGENTS.md/README and
   the Task 3 report bundle). This is a user-approved decision: STOP at
   Step 0 of the work order, report, get approval, retrain, then re-anchor
   the "known values" (holdout loss, calibration px) by re-running
   `scripts/evaluate_factual_predictor.py` on the new checkpoint. Frozen
   settings are preserved because the recipe is identical; only the numbers'
   provenance changes.

Everything else in the table above: download the YES items from this chat's
`upload/` folder onto the new machine now (paths in Section 1 below).

---

## 1. HOST SETUP — EXACT COMMANDS

Target layout: replicate the sandbox paths so the FINAL WORK ORDER works
VERBATIM (it references `/home/z/my-project/...` absolute paths ~10 times).

### 1.1 If the host is Windows
Run everything inside WSL2 (Ubuntu). The work order uses `taskset`, `bash
scripts/...`, and POSIX paths — native Windows PowerShell will fight all of
them. One-time: install WSL2 (`wsl --install`), then do all steps below
inside the Ubuntu shell. If you must stay native Windows, replace `taskset`
discipline with strict one-job-at-a-time and expect to sed-replace paths.

### 1.2 Prerequisites (Linux / WSL2 Ubuntu)
```bash
sudo apt update
sudo apt install -y git python3 python3-venv curl
# GitHub CLI (for auth + the PR/worktree plugin):
sudo apt install -y gh          # or: winget install GitHub.cli (Windows), brew install gh (macOS)
gh --version && git --version && python3 --version
```

### 1.3 Create the path layout (makes the work order work verbatim)
```bash
sudo mkdir -p /home/z/my-project/download /home/z/my-project/upload
sudo chown -R "$USER:$USER" /home/z/my-project
```
Then copy from this chat into them:
- `/home/z/my-project/download/`: `Hindsight_v1_Completion_Prompt.md`,
  `Task5_Audit_and_Next_Steps.md`, `Task5_stretch_REPORT_BUNDLE.md`,
  `Task5_stretch_README.md`, `analyze_counterfactual.json`,
  `evaluate_counterfactual_stretch.json`, `verify_stretch.txt`
- `/home/z/my-project/upload/`: `hindsight_task5_stretch.bundle`
- plus `best.pt` if you found it (Section 0) — into the clone after 1.4.

### 1.4 Clone and verify (the SHAs must match exactly)
```bash
cd /home/z/my-project
gh repo clone ABetancourtRendon/Hindsight hindsight
cd hindsight
git checkout feat/boat-env
git rev-parse main feat/boat-env
# MUST print:
#   455b55b9430d07a66b2b7adb43fb1e3054db14a1
#   f3bab99c9a3fec2087339726c6fd8f3bcd0006ae
git status --short   # must be empty
```

### 1.5 Auth (replaces the token-in-env-var dance on your own machine)
```bash
gh auth login          # choose HTTPS + browser (or paste a PAT when prompted)
gh auth setup-git      # gh becomes the credential helper for github.com
git ls-remote origin refs/heads/main refs/heads/feat/boat-env
# expect 455b55b... and f3bab99... — proves authenticated read works
```
With this, `git push origin <branch>` just works: no token in env vars, no
token in files, nothing to revoke later. The work order's `GITHUB_TOKEN`
env-var steps are satisfied by gh (addendum note in Section 5 covers this).

### 1.6 Per-clone git identity (a fresh clone does NOT inherit it)
```bash
git config user.name "ABetancourtRendon"
git config user.email "319635360+ABetancourtRendon@users.noreply.github.com"
git config user.email   # must print the noreply address
```
All NEW commits carry the noreply — GH007 stays impossible. Old commits on
origin already carry the personal email; accepted, never rewritten.

### 1.7 Python environment + baseline
```bash
bash scripts/setup_cpu.sh          # builds .venv from requirements-cpu.txt
.venv/bin/python -m pytest -q      # baseline: expect green with SKIPS
```
Expected on a fresh clone: tests that need the checkpoint / caches SKIP
(never fail). The encoder weights (DINOv2-s) download on first use — the
machine needs internet for that once; afterwards `encoder_smoke` in
`hindsight.verify` will measure instead of SKIP.
Place `best.pt` (if recovered) at
`data/checkpoints/boat_n2000_seed0_k1/best.pt` BEFORE the baseline, then:
```bash
sha256sum data/checkpoints/boat_n2000_seed0_k1/best.pt   # record this value
```

### 1.8 Threading discipline
The measured sweet spot is 2 threads (0.69 s/pass, 182 steps/pass). Probes
get one pinned core each. Export before heavy jobs:
```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2   # sweep / training jobs
# probes: taskset -c 0 / taskset -c 1 as written in work order Step 1
```

---

## 2. DSH HARNESS SETTINGS — WHAT TO SET AND WHY

Settings to apply once, before the first build session:

| DSH setting | Recommended value | Why (project-specific) |
| --- | --- | --- |
| Linked workspace ("Espacio de trabajo vinculado") | the folder containing the clone (`/home/z/my-project` on Linux/WSL2) | automations and the agent resolve the repo and `download/` files correctly |
| Shell ("Concha") — per-command timeout | the MAXIMUM offered; must cover ≥ 45–60 min | probes 20–36 min, planning eval ≤ 30 min budget, sweep candidate ~12–70 min. A default 2–10 min limit will kill mid-run jobs |
| Shell — output limit | moderate (a few MB) | scripts tee their own logs to `data/logs/`; the agent tails files instead of flooding context |
| Subagent ("Subagente") — recursion depth | 1 | the build is a single sequential chain; no recursive fan-out |
| Subagent — count | 1–2, read-only roles | reviews only; NEVER launch training/probes/pytest (Section 5 addendum) |
| Agent loop ("Bucle de agente") | the most conservative option available | deliberate execution; combined with auto-review below |
| Web search ("búsqueda web") | enabled, DeepSeek provider default | occasional doc lookups (gh docs, HF model card); harmless offline project |
| Agent teams ("Equipos de agentes") | **OFF during the build** | parallel teammates are exactly what caused the 2002.8 ms predictor_timing failure; one heavy job at a time is a standing rule |
| Auto-review ("Revisión de autorización automática") | **ON** | a model checks every tool call against the request — a second pair of eyes over the never-do list (no force-push, no checkpoint writes) |
| PRs & worktrees ("Solicitudes de cambio y árboles de trabajo") | ON, **but single-clone rule** (Section 5) | useful to watch the feat/boat-env PR; requires `gh` installed + logged in (Section 1.5). Worktrees are for review only — never build there (`.venv` and `data/` live only in the main clone) |
| Voice input | your choice (irrelevant to the build) | — |
| Custom plugin indexes ("Índices de complementos personalizados") | OFF | minimal supply-chain surface; nothing to discover for this project |
| Add plugin ("Agregar complemento", npm) | **install NOTHING** for this project | git + gh + the built-ins cover 100% of the flow; plugins run with your permissions |

---

## 3. AUTOMATIONS — EXACT FIELD VALUES

Global choices for all three:
- "Ejecutar en": **Crear una conversación y reutilizarla** — name it
  `Hindsight build`. All Hindsight automations share it, so context accumulates.
- "Espacio de trabajo vinculado": the project workspace from Section 1.3.
- Zona horaria: UTC-05:00 Colombia (already your system default).
- Schedule heavy jobs at 02:00–05:00 (idle machine is a standing rule).
- Never let two automations overlap; each instruction below checks first.

### 3.1 Automation A — Night 1: Task 5 Step 1 probes (repeat: ONCE)
- Nombre: `Hindsight — Tarea 5 Paso 1: sondas blur (nocturno)`
- Fecha/hora: tonight or tomorrow, 02:00
- Instrucción (paste verbatim):
```text
Work only inside the git clone at /home/z/my-project/hindsight, branch
feat/boat-env. The file /home/z/my-project/download/Hindsight_v1_Completion_Prompt.md
is the authority; its Section 0 standing rules override everything.
Execute ONLY its Step 0 inventory and Step 1 (blur probes). If
data/boat_n2000_seed0/blur_probe_factual.npz and
data/boat_n2000_seed0/blur_probe_negated.npz already exist with
draws_per_side=8 and seed 0, do nothing and report that fact. Otherwise run
the probes one at a time, each pinned to a single core, on an otherwise idle
machine (no other heavy process may run). Verify both .npz outputs exist and
record their keys. Then commit with a clear message, git push origin
feat/boat-env, and verify with git ls-remote that the remote SHA equals
local HEAD. Report: inventory list, probe runtimes, output paths, push
confirmation. Do not run any other step. Change no frozen setting.
```

### 3.2 Automation B — Daily repo watchdog (repeat: DAILY, 08:00, read-only)
- Nombre: `Hindsight — vigilancia diaria del repo`
- Instrucción (paste verbatim):
```text
Read-only daily check of /home/z/my-project/hindsight. Report: branch and
HEAD SHA of feat/boat-env and main; git status (must be clean); comparison
of git ls-remote origin vs local for both branches (flag any drift);
uncommitted or unpushed commits; whether any python/heavy process is
running; free disk space. Do NOT push, pull, merge, rebase, fetch with
side effects, or modify anything. Do NOT run pytest, training, probes, or
evaluations. If drift or an unclean tree exists, report the exact commands
the main session should run — nothing else.
```

### 3.3 Automation C — Sweep nights, ONE candidate per night (only if the
sweep outputs are missing per Step 0; repeat: DAILY, 02:00, disable when done)
- Nombre: `Hindsight — barrido readout, un candidato por noche`
- Instrucción (paste verbatim):
```text
Work only inside /home/z/my-project/hindsight, branch feat/boat-env, under
the FINAL WORK ORDER standing rules. Read data/logs/sweep_readout_selection.json
and the Step 0 sweep output list; determine the next unfinished sweep
candidate. If all candidates are present and parse as complete JSON, reply
"sweep complete — nothing to run" and stop. Otherwise run exactly ONE
candidate of scripts/sweep_readout.py tonight on an idle machine (single
job, 2 threads, nothing else running), writing its JSON output atomically.
Do not re-select, re-weight, or re-order candidates — the selection JSON is
immutable. Commit, git push origin feat/boat-env, verify with ls-remote.
Report: candidate name, passes, wall time, output path, pushed SHA.
```

---

## 4. FIRST BUILD SESSION (after host setup)

Paste into the `Hindsight build` conversation, unchanged:
1. The FINAL WORK ORDER (`Hindsight_v1_Completion_Prompt.md`) — the whole
   ```text block.
2. Immediately after it, the DSH ADDENDUM below (Section 5).
3. Then: `Export GITHUB_TOKEN is replaced by gh on this machine — see the
   addendum. Begin with Section 1 (recovery check) and Section 2 (Step 0
   inventory). Stop at every gate the work order defines.`

The agent should re-verify, in order: SHAs match Section 1.4 → identity
noreply → inventory of probe/sweep/planning outputs → then Phase 1 steps.

---

## 5. DSH ADDENDUM — paste this right after the work order

```text
DSH ADDENDUM — platform notes for the DeepSeek Harness session.
Section 0 of the work order still overrides everything below.

- Auth: this machine authenticates GitHub via gh CLI (gh auth setup-git).
  The GITHUB_TOKEN environment-variable steps in Step 7 / Step 12 are
  satisfied by gh; a plain "git push origin <branch>" is correct here. Only
  if a push still asks for credentials: export GITHUB_TOKEN with a
  fine-grained PAT scoped to ABetancourtRendon/Hindsight (Contents
  read+write, short expiry) and use the Step 7 ephemeral credential helper.
- Shell limits: if the harness caps a single command below ~45 minutes,
  run long jobs detached and poll instead:
    nohup <command> > data/logs/<name>.log 2>&1 & echo $! > data/logs/<name>.pid
  A job counts as done ONLY when its output file exists and parses (JSON
  loads, npz keys readable). Never start a second heavy job while one is
  alive; check "ps aux | grep python" before each launch.
- Identity: this clone's git config was set at migration time. Verify
  git config user.email prints
  319635360+ABetancourtRendon@users.noreply.github.com before the FIRST
  commit; if not, set it (Section 1.c of the work order recovery).
- Subagents and agent teams: read-only review and report-checking only.
  A subagent must never launch training, probes, sweep, planning eval,
  pytest, or any git write.
- Worktrees: never build inside a harness worktree. The single clone at
  /home/z/my-project/hindsight is the only build location — it is where
  .venv and data/ live. Review PRs read-only from worktrees.
- Checkpoint: if data/checkpoints/boat_n2000_seed0_k1/best.pt is missing
  at Step 0, STOP and report. Retraining is a user-approved decision;
  after an approved retrain, re-anchor the "known values" line (holdout
  loss, calibration px) from a fresh evaluate_factual_predictor.py run and
  record the new SHA256 — do not reuse the old numbers.
- Everything else in the work order is unchanged: frozen settings,
  pre-registered rules, stop-and-report gates, never-do list.
```

---

## 6. WHAT NOT TO DO ON THE NEW PLATFORM

- Do not let "teams"/multi-agent features parallelize heavy jobs.
- Do not install npm plugins for this project; if ever needed, official
  registry only, one at a time, reviewed.
- Do not open a PR or merge to main before the work order's own gates say
  so (GitHub already offers the PR link for feat/boat-env — ignore it until
  Phase 1 verdicts exist; the release merge to main is Step 12, approved).
- Do not re-run anything Step 0 finds complete; do not "improve" numbers.
- Do not paste the gh OAuth token or any PAT into chat — on this machine
  gh keeps credentials in its own secure store.

## 7. STATUS SNAPSHOT TO CARRY OVER (for the new session's first report)

- origin: github.com/ABetancourtRendon/Hindsight
- main = 455b55b9430d07a66b2b7adb43fb1e3054db14a1 (pushed, verified 2026-12-16)
- feat/boat-env = f3bab99c9a3fec2087339726c6fd8f3bcd0006ae (pushed, verified)
- main..feat/boat-env = exactly 6 commits (130e3ad, 8f17de3, 7577d7f,
  80de7ef, fa823f0, f3bab99)
- Completion estimate before Task 5 closure: 77.6% (measurement closure is
  the biggest gap: probes, planning-eval numbers, final chain, rule B/A
  analysis, verdicts, report header with true hashes, then Phase 2 v1.0.0).
- Known audit values (valid only if the SAME checkpoint was migrated):
  pytest 112 passed / 1 skipped; verify PASS 4/5 (encoder_smoke needs HF
  cache); predictor_timing 215.7 ms (limit 1000); boat_rho 1.5e-31 / 0.153;
  holdout loss 0.02749837; calibration 0.792 px; eq.7 joint R2 0.933;
  relative_risk 0.20–0.37, bootstrap CI [0.229, 0.286]; decoded RMS best
  4.33 px/axis vs required 4.29.
