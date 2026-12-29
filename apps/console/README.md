# Hindsight Console

[![Deploy with Vercel](https://vercel.com/button)](https://vercel.com/new/clone?repository-url=https%3A%2F%2Fgithub.com%2FABetancourtRendon%2FHindsight&root-directory=apps%2Fconsole)

A chat-first, **local-first** console for counterfactual audits of world models — the Hindsight idea (arXiv:2611.24778) turned into a tangible product you can use, install, and demo.

Claude-style interface, plain-language verdicts, and an audit engine that runs **entirely in your browser**, live: every press of a button re-computes with a fresh random seed, every free-text reply is parsed and computed, and every answer carries a provenance line (seed · sample · runtime). Nothing is uploaded, ever.

This app lives in the main [Hindsight](https://github.com/ABetancourtRendon/Hindsight) repository under `apps/console`. The engine is a faithful TypeScript port of the v1.0.0 stack's concepts (boat world, eq. 6/eq. 7 correction, rho + shuffle diagnostics, CEM planning) — fresh-seeded per run, reproducible on demand (pin a seed or use Settings → Lock seed), and honest about its own limits.

## What it does

The built-in world is a boat on water with a **hidden current** (and an optional hidden motor fault). Ask in plain English and the engine runs four checks on demand, each with a plain-language verdict:

| Check | Question it answers |
| --- | --- |
| **Factual baseline** | How wrong is the plain model on its own? |
| **Counterfactual audit** | "Where would the boat have ended with a different push?" — naive vs hindsight-corrected, with scatter plot and gate check (5 px/axis) |
| **Trust diagnostics** | `rho` gauge + **shuffle test**: is the shortcut real, and does accuracy collapse under deliberately wrong pairings? |
| **Docking test** | The same answers turned into decisions: CEM planner with/without the correction, success@5px / @10px, one episode drawn on a harbour map |

Every number is **computed live** with a fresh seed per run — re-pressing a button gives new Monte-Carlo draws, which is exactly what a real audit does. Need an exact reproduction? Type `seed 42, run the full audit` or toggle **Lock seed** in Settings: the same seed always produces the same audit, and exported reports record the seed, sample size and runtime of every result so they can be re-verified offline.

**The chat is a real engine interface, not a script.** It parses free text for intent, magnitude, targets and overrides:
- `what if the current doubles?` → simulates the new world on the spot and A/Bs it against the current one with identical draws;
- `make the current 0.22 and run the full audit` → applies the change and runs in one line;
- standalone proposals (`what if the motor fault is on?`) are answered with live numbers, then applied on `yes`;
- `seed 42, run the diagnostics` → pinned, reproducible;
- `run the counterfactual audit with 400 situations` → larger sample in one line;
- `compare the last two runs` → separates Monte-Carlo noise from a real change;
- `explain the results` → a read-out grounded in the session's actual numbers.

## Run it locally

```bash
git clone https://github.com/ABetancourtRendon/Hindsight.git
cd Hindsight/apps/console
npm install
npm run dev        # http://localhost:3000
```

Production:

```bash
npm run build
npm start
```

## Deploy on Vercel

1. Go to [vercel.com/new](https://vercel.com/new) and import the `Hindsight` repository.
2. In the project configuration, set **Root Directory** to `apps/console`.
3. Leave everything else at the defaults (framework: Next.js) and click **Deploy**.

That is the whole setup — no backend, no environment variables, no database. The free tier is enough. (Or use the Deploy button at the top of this page.) Every push to `main` redeploys automatically.

## Install / desktop

- **Desktop app (PWA):** open the deployed URL in Chrome/Edge → install icon in the address bar. Standalone window, own taskbar icon, works offline.
- **Fully offline:** after `npm run build` the app needs no internet at all — see `/install` in the app for the step-by-step.

## Privacy & security

- The engine runs in the browser tab; no server-side computation, no database, no API keys.
- Sessions live in `localStorage` (`hindsight.console.v1`) only; wipe with one click in Settings.
- No accounts, cookies, telemetry, third-party scripts or web fonts.
- Hardened headers (`nosniff`, `SAMEORIGIN`, `no-referrer`, locked `Permissions-Policy`).

See `/privacy` in the app for the full statement.

## Layout

```
apps/console/
  src/
    app/            Console (/), Privacy (/privacy), Install (/install)
    components/     Chat UI, result cards (metrics, bars, gauge, scatter, episode map)
    lib/
      engine/       TS port of the Hindsight core: boat world, corrections,
                    diagnostics (rho, shuffle), CEM planning, audit orchestration
      store.ts      Session persistence + world settings
  scripts/          gen-icons.mjs — deterministic PWA icon generator (runs prebuild)
  public/           PWA manifest, service worker (icons are generated at build time)
```

## Tuning the world (Settings, in-app)

Hidden current strength · sensor noise · hidden motor fault (the case that breaks the correction — watch rho climb and verdicts flip) · sample sizes · random seed.

## License

MIT — same as the main [Hindsight](https://github.com/ABetancourtRendon/Hindsight) repository.
