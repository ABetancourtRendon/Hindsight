// The live conversational layer.
//
// There are no canned responses in here. Every reply is either (a) computed
// from fresh engine runs executed at the moment of the question, (b) grounded
// in the actual numbers sitting in this session's results, or (c) a definition
// from the small concept glossary (which is legitimate static content, like
// documentation). Free text is parsed for intent, magnitude, target and
// overrides, so the user can steer the world and the sample sizes in chat.

import { runBaseline } from "./audit";
import { DEFAULT_CONFIG, effectiveCurrentLimit, type BoatConfig } from "./boat";
import { counterfactualAudit } from "./counterfactual";
import { estimateRho } from "./diagnostics";
import { answerQuestion } from "./knowledge";
import type { ResultPayload, Settings } from "@/lib/store";

// ---------------------------------------------------------------- types

export type TaskKind = "full" | "baseline" | "counterfactual" | "diagnostics" | "planning";

export interface PendingChange {
  settings: Partial<Settings>;
  label: string;
  thenRun: TaskKind | null;
}

/** One computed result in the session, with its provenance. */
export interface SessionResult {
  payload: ResultPayload;
  seed?: number;
  cfg?: BoatConfig;
}

export interface ChatContext {
  settings: Settings;
  /** results already computed in this session, most recent first */
  results: SessionResult[];
  pending: PendingChange | null;
}

export interface ChatReply {
  kind: "text";
  text: string;
  /** provenance for what-if replies: they really ran the engine just now */
  meta?: { seed?: number; n?: number; ms?: number };
  chips?: string[];
  /** a proposed world change the user can accept with "yes" */
  propose?: PendingChange;
  clearPending?: boolean;
}

export interface RunDirective {
  kind: "run";
  task: TaskKind;
  seed?: number;
  n?: number;
  note?: string;
  applySettings?: Partial<Settings>;
}

export type ChatOutcome = ChatReply | RunDirective;

// ---------------------------------------------------------------- helpers

export function freshSeed(): number {
  return 1000 + Math.floor(Math.random() * 8_999_000);
}

const fmt = (x: number, d = 1) => x.toFixed(d);
const pctStr = (x: number, d = 0) => `${(100 * x).toFixed(d)}%`;

const listJoin = (items: string[]): string => items.join("\n");

const taskLabel = (t: TaskKind): string => (t === "full" ? "full audit" : t);

// ---------------------------------------------------------------- run detection

function matchRunTask(q: string): TaskKind | null {
  if (/\b(counterfactual|what-?if audit|cf audit)\b/.test(q)) return "counterfactual";
  if (/\b(baseline|factual)\b/.test(q)) return "baseline";
  if (/\bdiag|\brho\b|\bshuffle\b|\btrust\b/.test(q)) return "diagnostics";
  if (/\b(planning|dock|docking|goal|cem|reach)\b/.test(q)) return "planning";
  if (/\b(full|complete|everything|run all|whole|audit)\b/.test(q)) return "full";
  return null;
}

function parseSeedOverride(q: string): number | null {
  // Up to 10 digits so a too-large seed is rejected outright, never truncated:
  // "seed 9999999999" must not quietly become 999999999.
  const m = q.match(/seed\s*(?:=|:)?\s*(\d{1,10})/) || q.match(/seed\s+(?:it\s+)?(?:to|at)\s+(\d{1,10})/);
  if (!m) return null;
  const value = Number(m[1]);
  return value <= 999_999_999 ? value : null;
}

function parseNOverride(q: string): number | null {
  const m =
    q.match(/(\d{2,4})\s*(?:situations?|events?|episodes?|samples?|questions?|draws?)/) ||
    q.match(/\bwith\s+(\d{2,4})\b/) ||
    q.match(/\bn\s*(?:=|:)?\s*(\d{2,4})\b/);
  if (!m) return null;
  const n = Number(m[1]);
  return n >= 20 && n <= 2000 ? n : null;
}

function looksLikeRunRequest(q: string): boolean {
  return /\b(run|execute|do|start|launch|again|repeat|rerun|re-run|give me|show me|test|check|audit)\b/.test(q);
}

// ---------------------------------------------------------------- world-change parsing

type Target = "current" | "noise" | "motor" | "push";

function parseTarget(q: string): Target | null {
  if (/\bmotor\b|\bfault\b|\bgain\b|\bactuator\b/.test(q)) return "motor";
  if (/\bnoise\b|\bsensor\b|\bmeasurement|\binstrument\b|\bnoisier\b|\bcleaner\b/.test(q)) return "noise";
  if (/\bcurrent\b|\bflow\b|\bdrift\b|\bstream\b|\bsea\b|\btide\b/.test(q)) return "current";
  if (/\bpush\b|\bcommand\b|\bengine\b|\bpower\b|\bthrust\b|\brow\b/.test(q)) return "push";
  return null;
}

function parseDirection(q: string): "up" | "down" | null {
  if (
    /\b(stronger|strongest|more|higher|faster|bigger|larger|harsher|rougher|increas\w*|raised?|boost\w*|heavier|max)\b/.test(q) ||
    /\d+(?:\.\d+)?\s*(?:x|×|times)\b/.test(q) ||
    /(?:x|×)\s*\d/.test(q) ||
    /\btwice\b|doubl|tripl/.test(q)
  )
    return "up";
  if (
    /\b(weaker|weakest|less|lower|slower|smaller|reduc\w*|decreas\w*|calm\w*|gentl\w*|smooth\w*|softer|quieter|lighter|cleaner|more accurate|less noisy)\b/.test(q) ||
    /halv|quarter/.test(q)
  )
    return "down";
  return null;
}

function parseMultiplier(q: string, dir: "up" | "down" | null): number | null {
  const x = q.match(/(\d+(?:\.\d+)?)\s*(?:x|×|times)\b/);
  if (x) return Number(x[1]);
  const xPre = q.match(/(?:x|×)\s*(\d+(?:\.\d+)?)/);
  if (xPre) return Number(xPre[1]);
  const pc = q.match(/(\d+(?:\.\d+)?)\s*%/);
  if (pc) {
    const p = Number(pc[1]) / 100;
    return dir === "down" ? 1 - p : 1 + p;
  }
  if (/\btwice\b|doubl/.test(q)) return 2;
  if (/tripl/.test(q)) return 3;
  if (/\bhalf\b|halv/.test(q)) return 0.5;
  if (/quarter/.test(q)) return 0.25;
  if (/\b(much|way|far|a lot|drastically|dramatically)\b/.test(q)) return dir === "down" ? 0.4 : 2.5;
  if (/\b(slightly|a bit|a little|somewhat|mildly)\b/.test(q)) return dir === "down" ? 0.8 : 1.25;
  if (dir === "up") return 1.5;
  if (dir === "down") return 1 / 1.5;
  return null;
}

function parseAbsolute(q: string): number | null {
  // "to 0.2", "at 0.02", or a bare decimal after the target ("current 0.22").
  const anchored = q.match(/\b(?:to|at|of)\s*(0?\.\d{1,3})\b/);
  if (anchored) return Number(anchored[1]);
  const bare = q.match(/\b(0\.\d{1,3})\b/);
  return bare ? Number(bare[1]) : null;
}

function wantsFaultOn(q: string): boolean {
  return /\b(on|enable|enabled|turn on|switch on|break|broken|flaw|defect|faulty|malfunction)\b/.test(q);
}

function wantsFaultOff(q: string): boolean {
  return /\b(off|disable|disabled|turn off|switch off|remove|fix|fixed|healthy|repaired|no fault|without (?:a |the )?fault)\b/.test(q);
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

const ratioLabel = (mult: number): string =>
  mult >= 1 ? `× ${mult}` : `÷ ${(1 / mult).toFixed(2)}`;

interface WorldChange {
  label: string;
  apply: (s: Settings) => Settings;
}

/**
 * Parse a proposed change to the world: "what if the current doubles?",
 * "make the sensor noise 0.02 and run the diagnostics", "motor fault on".
 * Returns null when the text does not propose a concrete change.
 */
function parseWorldChange(q: string): WorldChange | null {
  const target = parseTarget(q);
  const whatIfPhrasing = /\b(what if|suppose|imagine|if the|if we|would)\b/.test(q);
  const imperative =
    /\b(set|make|turn|switch|increase|decrease|reduce|raise|lower|bump|double|halve|change)\b/.test(q) ||
    /\bmotor fault\b/.test(q);
  if (!target || (!whatIfPhrasing && !imperative)) return null;

  if (target === "motor") {
    if (wantsFaultOff(q)) {
      return { label: "hidden motor fault OFF", apply: (s) => ({ ...s, motorFault: false }) };
    }
    if (wantsFaultOn(q) || whatIfPhrasing) {
      return { label: "hidden motor fault ON (true gain 0.6–1.6)", apply: (s) => ({ ...s, motorFault: true }) };
    }
    return null;
  }

  const dir = parseDirection(q);
  if (!dir && !/\b\d/.test(q)) return null;

  if (target === "current") {
    const abs = parseAbsolute(q);
    const mult = abs ? null : parseMultiplier(q, dir);
    if (!abs && (!mult || Math.abs(mult - 1) < 1e-9)) return null;
    return {
      label: abs ? `current strength → ${abs}` : `current strength ${ratioLabel(mult!)}`,
      apply: (s) => ({ ...s, currentStrength: clamp(abs ?? s.currentStrength * mult!, 0.05, 0.25) }),
    };
  }

  if (target === "noise") {
    const abs = parseAbsolute(q);
    const mult = abs ? null : parseMultiplier(q, dir);
    if (!abs && (!mult || Math.abs(mult - 1) < 1e-9)) return null;
    return {
      label: abs ? `sensor noise → ${abs}` : `sensor noise ${ratioLabel(mult!)}`,
      apply: (s) => ({ ...s, noiseSigma: clamp(abs ?? s.noiseSigma * mult!, 0, 0.03) }),
    };
  }

  // push
  const mult = parseMultiplier(q, dir);
  if (!mult || Math.abs(mult - 1) < 1e-9) return null;
  return {
    label: `command strength × ${mult}`,
    apply: (s) => ({ ...s, commandSpeed: clamp((s.commandSpeed ?? DEFAULT_CONFIG.commandSpeed) * mult, 0.05, 0.4) }),
  };
}

// ---------------------------------------------------------------- live what-if simulation

function simulateChange(
  baseCfg: BoatConfig,
  baseSettings: Settings,
  change: WorldChange,
  seed: number,
): { text: string; newSettings: Settings; ms: number; n: number } {
  const t0 = performance.now();
  const newSettings = change.apply(baseSettings);
  const newCfg: BoatConfig = {
    ...baseCfg,
    currentSpeed: newSettings.currentStrength,
    noiseSigma: newSettings.noiseSigma,
    gainLo: newSettings.motorFault ? 0.6 : 1,
    gainHi: newSettings.motorFault ? 1.6 : 1,
    commandSpeed: newSettings.commandSpeed ?? DEFAULT_CONFIG.commandSpeed,
  };

  // Same seeds in both worlds => identical situation draws => a fair A/B.
  const nBase = 240;
  const nCF = 120;
  const bA = runBaseline(baseCfg, { n: nBase, seed });
  const bB = runBaseline(newCfg, { n: nBase, seed });
  const cA = counterfactualAudit(baseCfg, { nEvents: nCF, seed: seed + 17 });
  const cB = counterfactualAudit(newCfg, { nEvents: nCF, seed: seed + 17 });
  const rA = estimateRho(baseCfg, { nEvents: 80, nRepeats: 8, seed: seed + 41 });
  const rB = estimateRho(newCfg, { nEvents: 80, nRepeats: 8, seed: seed + 41 });
  const ms = performance.now() - t0;

  const lines: string[] = [];
  lines.push(
    `I just ran it — ${nBase} situations per world for the baseline, ${nCF} what-if questions, trust check on both, same random draws (seed ${seed}) in each world so the A/B is fair.`,
  );
  lines.push("");
  lines.push(
    `**Plain model:** average miss ${fmt(bA.meanPx)} px → **${fmt(bB.meanPx)} px** (${
      bB.meanPx >= bA.meanPx ? "+" : ""
    }${fmt(bB.meanPx - bA.meanPx)} px) under ${change.label}.`,
  );
  lines.push(
    `**Hindsight-corrected answers:** ${fmt(cA.correctedPerAxisPx, 2)} px → **${fmt(cB.correctedPerAxisPx, 2)} px per axis** (${cB.gatePx} px/axis gate: ${
      cB.gatePass ? "still met" : "no longer met"
    }; it was ${cA.gatePass ? "met" : "not met"} before).`,
  );
  lines.push(
    "**Trust (rho):** " + rA.rho.toFixed(2) + " → **" + rB.rho.toFixed(2) + "** — " + (
      rB.rho < 0.6
        ? "still well below 1, so reusing the observed outcome stays the smart move"
        : rB.rho < 1
          ? "getting thin: treat what-if answers as directionally right, not exact"
          : "at or above 1 — the shortcut is no longer safe in this world"
    ) + ".",
  );

  const plainDelta = bB.meanPx - bA.meanPx;
  const corrDelta = cB.correctedPerAxisPx - cA.correctedPerAxisPx;
  lines.push("");
  if (Math.abs(plainDelta) < 0.5 && Math.abs(corrDelta) < 0.25) {
    lines.push(
      `Honestly? Barely any movement — and that is a real result too: this knob does not live in the blind spot of the plain model, so neither it nor the correction cares much.`,
    );
  } else if (plainDelta > 0.5 && corrDelta < 1) {
    lines.push(
      `So the answer is: the correction absorbs ${change.label} almost entirely. The plain model eats ${fmt(plainDelta)} px more error; the hindsight answers give up almost none. That gap is exactly the product claim.`,
    );
  } else if (corrDelta >= 1 && cB.correctedPerAxisPx > cB.gatePx) {
    lines.push(
      `Here the change breaks the shortcut: corrected answers now miss by ${fmt(cB.correctedPerAxisPx, 2)} px per axis — over the ${cB.gatePx} px gate — and rho confirms the anchor is biased. This is the configuration to show a skeptical buyer.`,
    );
  } else {
    lines.push(
      `Net effect: plain ${plainDelta >= 0 ? "+" : ""}${fmt(plainDelta)} px, corrected ${corrDelta >= 0 ? "+" : ""}${fmt(corrDelta, 2)} px per axis — the correction keeps most of its edge.`,
    );
  }

  const cap = effectiveCurrentLimit(newCfg);
  if (newSettings.currentStrength > cap) {
    lines.push("");
    lines.push(
      `One honesty note: I capped the usable current at ${fmt(cap, 2)} — the harbour walls leave no room for more without the boat leaving the arena, so anything stronger was clamped.`,
    );
  } else if (
    change.label.toLowerCase().includes("fault") &&
    change.label.toLowerCase().includes("on") &&
    effectiveCurrentLimit(baseCfg) > cap
  ) {
    lines.push("");
    lines.push(
      `One honesty note: with the fault on I also had to calm the hidden current from ${fmt(effectiveCurrentLimit(baseCfg), 2)} to ${fmt(cap, 2)} — a stronger motor plus the old current could push the boat out of the harbour. Both worlds stay comparable, but the current is part of the change you just saw.`,
    );
  }

  return { text: lines.join("\n"), newSettings, ms, n: nBase * 2 + nCF * 4 + 80 * 8 * 2 };
}

// ---------------------------------------------------------------- grounded explanations

function describeResult(r: ResultPayload): string[] {
  const lines: string[] = [];
  if (r.type === "baseline") {
    lines.push(
      `The baseline ran on ${r.data.n} unseen situations: the plain model misses by ${fmt(r.data.meanPx)} px on average, ${fmt(r.data.p90Px)} px on a bad day (90th percentile), ${fmt(r.data.perAxisPx, 2)} px per axis. That miss is the hidden current the model is never told about.`,
    );
  } else if (r.type === "counterfactual") {
    lines.push(
      `The counterfactual audit asked ${r.data.nEvents} what-if questions. Plain model: ${fmt(r.data.naivePx)} px average miss. Hindsight: ${fmt(r.data.correctedPx)} px — ${pctStr(r.data.improvement)} of the error removed, answer quality R² ${r.data.r2Corrected.toFixed(3)}, ${(r.data.success10Corrected * 100).toFixed(0)}% of answers within 10 px (plain: ${(r.data.success10Naive * 100).toFixed(0)}%). The ${r.data.gatePx} px per-axis gate is ${r.data.gatePass ? "met" : "not met"}.`,
    );
  } else if (r.type === "diagnostics") {
    const verdictLine =
      r.rho.verdict === "strong" || r.rho.verdict === "ok"
        ? "reusing the observed outcome is the smart move in this world"
        : r.rho.verdict === "risky"
          ? "the shortcut still helps but the margin is thin"
          : "the shortcut is not safe in this world as configured";
    const shuffleLine = r.shuffle.pass
      ? "it collapses, so the correction genuinely uses the outcome rather than cheating"
      : "it does not collapse enough — the classic cheating signature; do not ship this configuration";
    lines.push(
      "Diagnostics: rho " + r.rho.rho.toFixed(3) + " (± " + r.rho.rhoSe.toFixed(3) + ', verdict "' + r.rho.verdict + '") — ' + verdictLine
        + ". Shuffle test: answer quality " + r.shuffle.r2True.toFixed(3)
        + " with correct pairings vs " + r.shuffle.r2Shuffled.toFixed(3)
        + " with deliberately wrong ones — " + shuffleLine + ".",
    );
  } else if (r.type === "planning") {
    lines.push(
      `The docking test planned ${r.data.nEpisodes} approaches. Plain-model plans end ${fmt(r.data.naiveDistPx)} px from the berth; hindsight plans ${fmt(r.data.correctedDistPx)} px — ${pctStr(r.data.improvement)} closer. Tight-berth success (5 px): ${(r.data.success5Corrected * 100).toFixed(0)}% vs ${(r.data.success5Naive * 100).toFixed(0)}%.`,
    );
  } else {
    const d = r.data;
    lines.push(
      `The full audit (seed ${d.seed}) ran all four checks. Baseline: ${fmt(d.baseline.meanPx)} px average miss. Counterfactual: plain ${fmt(d.counterfactual.naivePx)} px vs hindsight ${fmt(d.counterfactual.correctedPx)} px (${pctStr(d.counterfactual.improvement)} better, R² ${d.counterfactual.r2Corrected.toFixed(3)}, ${d.counterfactual.gatePass ? "gate met" : "gate not met"}). Trust: rho ${d.rho.rho.toFixed(2)} ("${d.rho.verdict}"), shuffle ${d.shuffle.r2True.toFixed(2)} → ${d.shuffle.r2Shuffled.toFixed(2)} (${d.shuffle.pass ? "pass" : "fail"}). Planning: ${fmt(d.planning.naiveDistPx)} px → ${fmt(d.planning.correctedDistPx)} px to berth (${pctStr(d.planning.improvement)} closer).`,
    );
  }
  return lines;
}

function groundedExplain(ctx: ChatContext): ChatReply {
  if (!ctx.results.length) {
    return {
      kind: "text",
      text: listJoin([
        "Nothing has been computed in this session yet, so there is nothing to read — I will not make numbers up.",
        "",
        "Say **run the full audit** and I will execute all four checks right now, then explain exactly what your numbers mean.",
      ]),
      chips: ["Run the full audit", "What if the motor fault is on?", "What is Hindsight?"],
    };
  }
  const latest = ctx.results[0].payload;
  const lines = ["Here is what your results actually say:", ""];
  lines.push(...describeResult(latest));
  if (latest.type === "full") {
    const d = latest.data;
    lines.push("");
    lines.push(
      d.counterfactual.gatePass && d.rho.rho < 1
        ? `Bottom line: in this world the what-if answers are trustworthy (${d.counterfactual.correctedPerAxisPx.toFixed(2)} px per axis, rho ${d.rho.rho.toFixed(2)}) — that is the artifact a buyer or auditor cares about.`
        : `Bottom line: this configuration breaks the shortcut (${d.counterfactual.correctedPerAxisPx.toFixed(2)} px per axis, rho ${d.rho.rho.toFixed(2)}). Model the fault too, or turn it off and watch the verdicts flip back.`,
    );
  } else {
    lines.push("");
    lines.push(`Suggested next step: run the full audit to see all four checks together, or ask me what any single number means.`);
  }
  return { kind: "text", text: lines.join("\n"), chips: ["Run the full audit", "Compare the last two runs", "What if the motor fault is on?"] };
}

function compareRuns(ctx: ChatContext): ChatReply {
  if (ctx.results.length < 2) {
    return {
      kind: "text",
      text: listJoin([
        "I need at least two runs in this session to compare — every number I quote is computed, so I have nothing to diff yet.",
        "",
        "Run the same check twice: with a fresh seed each time the numbers will move a little. That movement is Monte-Carlo noise, and comparing is exactly how you see it.",
      ]),
      chips: ["Run the counterfactual audit", "Run the counterfactual audit again"],
    };
  }
  const a = ctx.results[0];
  const b = ctx.results.slice(1).find((r) => r.payload.type === a.payload.type) ?? ctx.results[1];
  const lines: string[] = [];
  const pa = a.payload;
  const pb = b.payload;
  const labelOf = (p: ResultPayload) => (p.type === "full" ? "full audit" : p.type);
  if (pa.type === pb.type && pa.type === "baseline" && pb.type === "baseline") {
    const d = pb.data.meanPx - pa.data.meanPx;
    lines.push(`Baseline runs (${pa.data.n} vs ${pb.data.n} situations): mean miss ${fmt(pa.data.meanPx)} px → ${fmt(pb.data.meanPx)} px (${d >= 0 ? "+" : ""}${fmt(d)} px).`);
  } else if (pa.type === pb.type && pa.type === "counterfactual" && pb.type === "counterfactual") {
    const dImp = pb.data.improvement - pa.data.improvement;
    lines.push(`Counterfactual runs: improvement ${pctStr(pa.data.improvement, 1)} → ${pctStr(pb.data.improvement, 1)} (${dImp >= 0 ? "+" : ""}${(dImp * 100).toFixed(1)} pts), hindsight error ${fmt(pa.data.correctedPx, 2)} → ${fmt(pb.data.correctedPx, 2)} px, R² ${pa.data.r2Corrected.toFixed(3)} → ${pb.data.r2Corrected.toFixed(3)}.`);
  } else if (pa.type === pb.type && pa.type === "diagnostics" && pb.type === "diagnostics") {
    lines.push(`Diagnostics runs: rho ${pa.rho.rho.toFixed(3)} → ${pb.rho.rho.toFixed(3)}, shuffle R² ${pa.shuffle.r2True.toFixed(3)} → ${pb.shuffle.r2True.toFixed(3)} (true pairing) / ${pa.shuffle.r2Shuffled.toFixed(3)} → ${pb.shuffle.r2Shuffled.toFixed(3)} (shuffled).`);
  } else if (pa.type === pb.type && pa.type === "planning" && pb.type === "planning") {
    lines.push(`Docking runs: hindsight distance ${fmt(pa.data.correctedDistPx, 2)} → ${fmt(pb.data.correctedDistPx, 2)} px, improvement ${pctStr(pa.data.improvement, 1)} → ${pctStr(pb.data.improvement, 1)}.`);
  } else if (pa.type === pb.type && pa.type === "full" && pb.type === "full") {
    lines.push(`Full audits: baseline ${fmt(pa.data.baseline.meanPx)} → ${fmt(pb.data.baseline.meanPx)} px, improvement ${pctStr(pa.data.counterfactual.improvement, 1)} → ${pctStr(pb.data.counterfactual.improvement, 1)}, rho ${pa.data.rho.rho.toFixed(3)} → ${pb.data.rho.rho.toFixed(3)}.`);
  } else {
    lines.push(
      `You asked me to compare a ${labelOf(pa)} with a ${labelOf(pb)} — they measure different things, so I will not pretend they line up. Run the same check twice, or run the full audit and compare its internal checks.`,
    );
  }
  if (pa.type === pb.type && a.cfg && b.cfg) {
    const sameWorld = JSON.stringify(a.cfg) === JSON.stringify(b.cfg);
    lines.push("");
    lines.push(
      sameWorld
        ? `Same world settings, different random draws — so this spread is the honest Monte-Carlo noise of the audit, not a change in reality. If the gap matters for a decision, raise the sample size in Settings.`
        : `The world settings changed between these runs, so the difference you see is the settings, not luck.`,
    );
  }
  return { kind: "text", text: lines.join("\n"), chips: ["Run the full audit", "Explain the results"] };
}

// ---------------------------------------------------------------- small talk & fallback

function liveIntro(ctx: ChatContext): string {
  const s = ctx.settings;
  return listJoin([
    `Hello — I am the live engine behind this Console, not a scripted bot. Every number I quote is computed at the moment you ask, and you can see the seed and runtime on every answer.`,
    "",
    `Current world: hidden current ${s.currentStrength.toFixed(2)}, sensor noise ${s.noiseSigma.toFixed(3)}, motor fault ${s.motorFault ? "on" : "off"}.`,
    `Try **run the full audit**, or push me with a what-if: **what if the current doubles?**`,
  ]);
}

function dynamicFallback(ctx: ChatContext): ChatReply {
  if (!ctx.results.length) {
    return {
      kind: "text",
      text: listJoin([
        "I did not recognize that as something I can compute — and I would rather say so than fake an answer.",
        "",
        "What I can genuinely do right now:",
        "- **Run the full audit** — four checks, live numbers, verdicts",
        "- **What if the current doubles?** — I simulate a second world on the spot and A/B it against this one",
        "- **Explain the results** — after any run, a read-out grounded in your actual numbers",
      ]),
      chips: ["Run the full audit", "What if the motor fault is on?", "What is rho?"],
    };
  }
  const latest = ctx.results[0].payload;
  const snippet =
    latest.type === "full"
      ? `improvement ${pctStr(latest.data.counterfactual.improvement)}, rho ${latest.data.rho.rho.toFixed(2)}`
      : latest.type === "counterfactual"
        ? `improvement ${pctStr(latest.data.improvement)}, R² ${latest.data.r2Corrected.toFixed(3)}`
        : latest.type === "diagnostics"
          ? `rho ${latest.rho.rho.toFixed(2)}`
          : latest.type === "planning"
            ? `${pctStr(latest.data.improvement)} closer to berth`
            : `${fmt(latest.data.meanPx)} px average miss`;
  return {
    kind: "text",
    text: listJoin([
      `I did not recognize that one — and I will not invent an answer.`,
      "",
      `Your last computed result shows ${snippet}. Things I can do with real computation right now:`,
      `- re-run anything with a **fresh seed** (the numbers genuinely move) or pin one: **seed 42, run the full audit**`,
      `- simulate a change on the spot: **what if the sensor noise doubles?**`,
      `- **compare the last two runs** to separate signal from Monte-Carlo noise`,
    ]),
    chips: ["What if the sensor noise doubles?", "Seed 42, run the full audit", "Compare the last two runs"],
  };
}

function helpReply(ctx: ChatContext): ChatReply {
  const s = ctx.settings;
  return {
    kind: "text",
    text: listJoin([
      `Everything below runs the real engine — live numbers, fresh seed each run (unless you pin one):`,
      "",
      `**Checks**`,
      `- 'Run the full audit' — all four checks with verdicts`,
      `- 'Run the baseline' / 'Run the counterfactual audit' / 'Run the diagnostics' / 'Run the docking test'`,
      "",
      `**Steer the world in chat**`,
      `- 'What if the current doubles?' — I simulate the new world on the spot and A/B it against this one, same draws`,
      `- 'What if the sensor noise is halved?' / 'What if the motor fault is on?' / 'What if we push twice as hard?'`,
      `- 'Make the current 0.22 and run the full audit' — apply and run in one line; you confirm standalone proposals with yes/no`,
      "",
      `**Provenance & sampling**`,
      `- 'Seed 42, run the diagnostics' — pinned, fully reproducible`,
      `- 'Run the counterfactual audit with 400 situations' — bigger sample, steadier numbers`,
      `- 'Compare the last two runs' — separates Monte-Carlo noise from a real change`,
      `- 'Explain the results' — a read-out grounded in your actual numbers, not a template`,
      "",
      `Current world: current ${s.currentStrength.toFixed(2)}, noise ${s.noiseSigma.toFixed(3)}, fault ${s.motorFault ? "on" : "off"}, seed ${s.lockSeed ? `locked at ${s.seed}` : `free (base ${s.seed})`}.`,
    ]),
    chips: ["Run the full audit", "What if the motor fault is on?", "Seed 42, run the diagnostics"],
  };
}

// ---------------------------------------------------------------- main entry

export function respond(text: string, ctx: ChatContext): ChatOutcome {
  const q = text.toLowerCase().trim().replace(/\s+/g, " ");
  if (!q) {
    return { kind: "text", text: "Say the word — 'run the full audit' is the 30-second tour." };
  }

  // 1. Pending world-change confirmation ("yes" / "do it" / "no").
  const affirmative = /^(yes|y|yeah|yep|yup|sure|ok|okay|do it|go ahead|apply (?:it|that)|sounds good|please do|let'?s do it|switch it)\b/.test(q);
  const negative = /^(no|n|nope|nah|cancel|never ?mind|not now|forget it|leave it|keep it)\b/.test(q);
  if (ctx.pending && affirmative) {
    const p = ctx.pending;
    return {
      kind: "run",
      task: p.thenRun ?? "full",
      applySettings: p.settings,
      note: `Applied ${p.label} to the world. Running the ${taskLabel(p.thenRun ?? "full")} on the new configuration — fresh seed, live numbers.`,
    };
  }
  if (ctx.pending && negative) {
    return {
      kind: "text",
      clearPending: true,
      text: `Kept the world as it was. ${ctx.pending.label} was not applied — nothing changed.`,
    };
  }

  // 2. Overrides that can ride along any run request.
  const seedOverride = parseSeedOverride(q);
  const nOverride = parseNOverride(q);
  const task = matchRunTask(q);
  const change = parseWorldChange(q);

  // 3. Change + explicit run in one sentence: apply and run immediately.
  if (change && task && looksLikeRunRequest(q)) {
    return {
      kind: "run",
      task,
      applySettings: change.apply(ctx.settings),
      seed: seedOverride ?? undefined,
      n: nOverride ?? undefined,
      note: `World changed: ${change.label}. Running the ${taskLabel(task)} on it now.`,
    };
  }

  // 4. Change without an explicit run: simulate it live, then propose applying it.
  const whatIfPhrasing = /\b(what if|suppose|imagine|would|happens?|happen if)\b/.test(q);
  if (change && (whatIfPhrasing || !task)) {
    const seed = freshSeed();
    const sim = simulateChange(settingsToCfg(ctx.settings), ctx.settings, change, seed);
    return {
      kind: "text",
      text: sim.text,
      meta: { seed, n: sim.n, ms: sim.ms },
      propose: { settings: sim.newSettings, label: change.label, thenRun: task ?? "full" },
      chips: [
        `Yes — apply it and run the ${taskLabel(task ?? "full")}`,
        "No, keep this world",
        "What if the motor fault is on?",
      ],
    };
  }

  // 5. Plain run request (fresh seed by default; pinned if locked or given).
  // Strong run verbs decide; an explanation intent without one ("explain the
  // counterfactual audit") is a question about results, not a rerun request —
  // the generic word "audit" alone must not decide it.
  const explanationIntent = /\b(explain|summar\w*|interpret|walk me through|read the results|what do the numbers)\b/.test(q);
  const strongRun = /\b(run|execute|launch|rerun|re-run|again|repeat|give me|show me)\b/.test(q);
  if (task && (strongRun || (!q.endsWith("?") && !explanationIntent))) {
    const locked = ctx.settings.lockSeed && seedOverride === null;
    const seed = seedOverride ?? (locked ? ctx.settings.seed : freshSeed());
    const note = seedOverride
      ? `Seed pinned to ${seed} — same seed, same numbers, fully reproducible.`
      : undefined;
    return { kind: "run", task, seed, n: nOverride ?? undefined, note };
  }

  // 6. Seed or sample size alone: acknowledge and run the full audit with it.
  if (seedOverride && !task) {
    return {
      kind: "run",
      task: "full",
      seed: seedOverride,
      n: nOverride ?? undefined,
      note: `Seed pinned to ${seedOverride}. Pinning makes every run reproducible — same seed, same numbers, every time.`,
    };
  }
  if (nOverride && !task) {
    return {
      kind: "run",
      task: "full",
      n: nOverride,
      seed: seedOverride ?? undefined,
      note: `Running with ${nOverride} situations per check — larger sample, steadier numbers, same engine.`,
    };
  }

  // 7. Comparison requests.
  if (/\b(compare|difference between|did the numbers? change|same as last|changed between)\b/.test(q)) {
    return compareRuns(ctx);
  }

  // 8. Grounded explanation of the actual results.
  if (
    /\b(explain|summar|read the results|so what|what do the numbers|interpret|the story|walk me through|how did (?:we|it) do|is it (?:good|bad|safe|trustworthy)|should i (?:trust|use|buy)|how good|how bad)\b/.test(q)
  ) {
    return groundedExplain(ctx);
  }

  // 8.5. Capability help.
  if (/\b(help|commands|what can (?:you|we) do|how do i use|usage)\b/.test(q)) {
    return helpReply(ctx);
  }

  // 9. Concept questions from the glossary (definitions, not results).
  const kb = answerQuestion(text);
  if (kb) {
    return { kind: "text", text: `${kb.title}\n\n${kb.answer}`, chips: ["Run the full audit", "What if the motor fault is on?"] };
  }

  // 10. Small talk.
  if (/^(?:hi+|hello|hey+|good (?:morning|afternoon|evening)|yo)\b[\s!.?]*$/.test(q)) {
    return { kind: "text", text: liveIntro(ctx), chips: ["Run the full audit", "What if the motor fault is on?", "What is this?"] };
  }
  if (/^(?:thanks?|thank you|thx|ty|nice|cool|great|impressive|wow)\b[\s!.?]*$/.test(q)) {
    const latest = ctx.results.length
      ? `Your latest run is right above — every number there was computed in your browser, and you can re-run it with a fresh seed any time.`
      : `Nothing has been computed yet in this session — say 'run the full audit' and I will earn that thanks with real numbers.`;
    return { kind: "text", text: `You're welcome. ${latest}` };
  }

  // 11. Honest fallback with live, session-aware suggestions.
  const fallback = dynamicFallback(ctx);
  if (ctx.pending) {
    fallback.text += `\n\n(Still on the table: ${ctx.pending.label} — **yes** applies it, **no** drops it.)`;
  }
  return fallback;
}

// Convert settings to the engine config (kept in sync with store.settingsToConfig).
function settingsToCfg(s: Settings): BoatConfig {
  return {
    commandSpeed: s.commandSpeed ?? DEFAULT_CONFIG.commandSpeed,
    currentSpeed: s.currentStrength,
    gainLo: s.motorFault ? 0.6 : 1,
    gainHi: s.motorFault ? 1.6 : 1,
    margin: DEFAULT_CONFIG.margin,
    noiseSigma: s.noiseSigma,
  };
}
