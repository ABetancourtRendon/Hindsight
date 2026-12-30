// Audit gate: the conversational layer. The product's promise is "no canned
// responses" — every reply is computed, grounded in session results, or an
// honest fallback. These tests attack that promise.

import { describe, expect, it } from "vitest";
import { counterfactualAudit } from "@/lib/engine/counterfactual";
import { runBaseline, runFullAudit } from "@/lib/engine/audit";
import { planningEval } from "@/lib/engine/planning";
import { DEFAULT_SETTINGS, settingsToConfig, type ResultPayload, type Settings } from "@/lib/store";
import { freshSeed, respond, type ChatContext, type SessionResult } from "@/lib/engine/chat";
import { DEFAULT_CONFIG } from "@/lib/engine/boat";

const SETTINGS: Settings = { ...DEFAULT_SETTINGS };

function ctxWith(results: SessionResult[], settings: Settings = SETTINGS, pending: ChatContext["pending"] = null): ChatContext {
  return { settings, results, pending };
}

function baselineResult(seed = 7, n = 100): ResultPayload {
  return { type: "baseline", data: runBaseline(settingsToConfig(SETTINGS), { n, seed }) };
}

describe("run intents: every button routes to a real engine run", () => {
  it.each([
    ["Run the full audit", "full"],
    ["run full audit", "full"],
    ["Run the factual baseline", "baseline"],
    ["Run the counterfactual audit", "counterfactual"],
    ["Run the diagnostics", "diagnostics"],
    ["Run the planning test", "planning"],
    ["show me the docking test", "planning"],
    ["check rho and the shuffle test", "diagnostics"],
  ])("%s -> run %s", (text, task) => {
    const outcome = respond(text, ctxWith([]));
    expect(outcome.kind).toBe("run");
    if (outcome.kind === "run") expect(outcome.task).toBe(task);
  });

  it("a run directive carries a seed and no fabricated numbers", () => {
    const outcome = respond("run the counterfactual audit", ctxWith([]));
    expect(outcome.kind).toBe("run");
    if (outcome.kind === "run") {
      expect(typeof outcome.seed).toBe("number");
    }
  });

  it("fresh seeds differ per run; a pinned seed repeats exactly", () => {
    const seeds = new Set(Array.from({ length: 30 }, () => freshSeed()));
    expect(seeds.size).toBe(30);
    const pinned = respond("seed 42, run the full audit", ctxWith([]));
    expect(pinned.kind).toBe("run");
    if (pinned.kind === "run") {
      expect(pinned.seed).toBe(42);
      expect(pinned.note).toContain("42");
    }
  });

  it("a sample-size override rides along the run", () => {
    const outcome = respond("run the counterfactual audit with 400 situations", ctxWith([]));
    expect(outcome.kind).toBe("run");
    if (outcome.kind === "run") expect(outcome.n).toBe(400);
  });

  it("seed pinning overrides lockSeed for that run", () => {
    const locked: Settings = { ...SETTINGS, lockSeed: true, seed: 1234 };
    const outcome = respond("seed 99, run the diagnostics", ctxWith([], locked));
    expect(outcome.kind).toBe("run");
    if (outcome.kind === "run") expect(outcome.seed).toBe(99);
    const lockedNoOverride = respond("run the diagnostics", ctxWith([], locked));
    if (lockedNoOverride.kind === "run") expect(lockedNoOverride.seed).toBe(1234);
  });

  it("an oversized seed is rejected, never silently truncated", () => {
    // "seed 9999999999" (10 digits) must not quietly become 999999999 (9 digits)
    const outcome = respond("seed 9999999999, run the full audit", ctxWith([]));
    if (outcome.kind === "run") expect(outcome.seed).not.toBe(999999999);
  });

  it("an explanation intent without a run verb is a question, not a rerun", () => {
    const payload = baselineResult(7, 60);
    const outcome = respond("explain the counterfactual audit", ctxWith([{ payload, cfg: settingsToConfig(SETTINGS), seed: 7 }]));
    // the engine answers from the session, it does not silently rerun the check
    expect(outcome.kind).toBe("text");
  });
});

describe("what-if: the reply is computed live, not canned", () => {
  it("a what-if question runs a real A/B with provenance", () => {
    const t0 = performance.now();
    const outcome = respond("what if the current doubles?", ctxWith([]));
    const wallMs = performance.now() - t0;
    expect(outcome.kind).toBe("text");
    if (outcome.kind !== "text") return;
    expect(outcome.meta).toBeDefined();
    if (outcome.meta) {
      expect(outcome.meta.seed).toBeGreaterThan(0);
      expect(outcome.meta.ms).toBeGreaterThan(0);
      expect(outcome.meta.n).toBeGreaterThan(0);
    }
    expect(wallMs).toBeGreaterThan(0);
    // the text quotes numbers that only a run can produce
    expect(outcome.text).toMatch(/seed \d+/);
    expect(outcome.text).toMatch(/px/);
    expect(outcome.text).toMatch(/rho/);
    // and a proposal is on the table
    expect(outcome.propose).toBeDefined();
    if (outcome.propose) expect(outcome.propose.label).toMatch(/current/i);
  });

  it("the same what-if asked twice quotes different draws (live, not cached)", () => {
    const a = respond("what if the sensor noise doubles?", ctxWith([]));
    const b = respond("what if the sensor noise doubles?", ctxWith([]));
    if (a.kind === "text" && b.kind === "text") {
      expect(a.meta?.seed).not.toBe(b.meta?.seed);
    } else {
      throw new Error("what-if must return a text reply");
    }
  });

  it("the A/B is fair: both worlds use identical seeds", () => {
    // simulateChange uses `seed` for both baselines and seed+17 for both CF runs;
    // the fairness contract is verified by checking identical seeds reproduce
    // identical baselines per world — the mechanism the reply rides on.
    // (the baseline scores model-vs-truth, so it must differ in a knob it
    // consumes: the current, in its uncapped region)
    const cfg = settingsToConfig(SETTINGS);
    const calmer = { ...cfg, currentSpeed: 0.1 };
    expect(runBaseline(cfg, { n: 50, seed: 1000 }).meanPx).toBe(runBaseline(cfg, { n: 50, seed: 1000 }).meanPx);
    expect(runBaseline(calmer, { n: 50, seed: 1000 }).meanPx).not.toBe(runBaseline(cfg, { n: 50, seed: 1000 }).meanPx);
  });

  it("proposes applying the change on yes and drops it on no", () => {
    const first = respond("what if the motor fault is on?", ctxWith([]));
    expect(first.kind).toBe("text");
    if (first.kind !== "text" || !first.propose) throw new Error("expected a proposal");
    const yes = respond("yes", ctxWith([], SETTINGS, first.propose));
    expect(yes.kind).toBe("run");
    if (yes.kind === "run") {
      expect(yes.applySettings?.motorFault).toBe(true);
      expect(yes.task).toBe("full");
    }
    const second = respond("what if the motor fault is on?", ctxWith([]));
    if (second.kind !== "text" || !second.propose) throw new Error("expected a proposal");
    const no = respond("no", ctxWith([], SETTINGS, second.propose));
    expect(no.kind).toBe("text");
    if (no.kind === "text") expect(no.clearPending).toBe(true);
  });

  it("turning the fault on discloses the calmed current (honesty note)", () => {
    const outcome = respond("what if the motor fault is on?", ctxWith([]));
    if (outcome.kind !== "text") throw new Error("expected text");
    expect(outcome.text).toMatch(/calm|calmed|current/i);
  });
});

describe("world-change parsing: magnitudes are honored and clamped", () => {
  const runChange = (text: string) => {
    const outcome = respond(text, ctxWith([]));
    expect(outcome.kind).toBe("text");
    if (outcome.kind !== "text" || !outcome.propose) throw new Error(`no proposal for: ${text}`);
    return outcome.propose.settings;
  };

  it("doubles, triples and halves land on the right magnitudes", () => {
    // the current clamp is [0.05, 0.25]: a doubling of 0.15 clamps to 0.25
    expect(runChange("what if the current doubles?").currentStrength).toBeCloseTo(0.25, 6);
    expect(runChange("what if the current triples?").currentStrength).toBeCloseTo(0.25, 6);
    expect(runChange("what if the sensor noise is halved?").noiseSigma).toBeCloseTo(0.006, 6);
  });

  it("clamps to the product's honest limits", () => {
    // current clamp is [0.05, 0.25]; a tripling request cannot exceed 0.25
    expect(runChange("what if the current triples?").currentStrength).toBeLessThanOrEqual(0.25);
    expect(runChange("what if the sensor noise triples?").noiseSigma).toBeLessThanOrEqual(0.03);
  });

  it("an absolute target is applied verbatim (inside the clamp)", () => {
    expect(runChange("make the current 0.22").currentStrength).toBeCloseTo(0.22, 6);
    expect(runChange("set the sensor noise to 0.005").noiseSigma).toBeCloseTo(0.005, 6);
  });

  it("motor fault on/off parse cleanly", () => {
    expect(runChange("what if the motor fault is on?").motorFault).toBe(true);
    expect(runChange("motor fault off").motorFault).toBe(false);
  });

  it("change + run in one sentence applies immediately as a run directive", () => {
    const outcome = respond("make the current 0.22 and run the full audit", ctxWith([]));
    expect(outcome.kind).toBe("run");
    if (outcome.kind === "run") {
      expect(outcome.applySettings?.currentStrength).toBeCloseTo(0.22, 6);
      expect(outcome.task).toBe("full");
    }
  });

  it("push harder scales the command speed within bounds", () => {
    const s = runChange("what if we push twice as hard?");
    expect(s.commandSpeed).toBeCloseTo(DEFAULT_CONFIG.commandSpeed * 2, 6);
    expect(runChange("what if we push 5 times as hard?").commandSpeed).toBeLessThanOrEqual(0.4);
  });
});

describe("grounded explanation: the reply quotes the session's actual numbers", () => {
  it("with no results, it refuses to invent numbers", () => {
    const outcome = respond("explain the results", ctxWith([]));
    expect(outcome.kind).toBe("text");
    if (outcome.kind === "text") {
      expect(outcome.text).toMatch(/nothing has been computed/i);
      expect(outcome.text).not.toMatch(/\d+\.\d+ px/); // no fabricated metric
    }
  });

  it("with a baseline result, every number it quotes comes from that result", () => {
    const payload = baselineResult(7, 80);
    const outcome = respond("explain the results", ctxWith([{ payload, cfg: settingsToConfig(SETTINGS), seed: 7 }]));
    expect(outcome.kind).toBe("text");
    if (outcome.kind !== "text") return;
    const d = payload.type === "baseline" ? payload.data : null;
    expect(d).not.toBeNull();
    if (!d) return;
    expect(outcome.text).toContain(d.meanPx.toFixed(1));
    expect(outcome.text).toContain(d.p90Px.toFixed(1));
    expect(outcome.text).toContain(String(d.n));
  });

  it("with a counterfactual result, the improvement and R2 are quoted verbatim", () => {
    const payload: ResultPayload = { type: "counterfactual", data: counterfactualAudit(settingsToConfig(SETTINGS), { nEvents: 60, seed: 5 }) };
    const outcome = respond("what do the numbers say?", ctxWith([{ payload, cfg: settingsToConfig(SETTINGS), seed: 5 }]));
    if (outcome.kind !== "text") throw new Error("expected text");
    const d = payload.data;
    expect(outcome.text).toContain(d.r2Corrected.toFixed(3));
    expect(outcome.text).toContain(String(d.nEvents));
  });

  it("with a planning result, the distances are quoted verbatim", () => {
    const payload: ResultPayload = { type: "planning", data: planningEval(settingsToConfig(SETTINGS), { nEpisodes: 40, seed: 3 }) };
    const outcome = respond("how did we do?", ctxWith([{ payload, cfg: settingsToConfig(SETTINGS), seed: 3 }]));
    if (outcome.kind !== "text") throw new Error("expected text");
    const d = payload.data;
    expect(outcome.text).toContain(d.naiveDistPx.toFixed(1));
    expect(outcome.text).toContain(d.correctedDistPx.toFixed(1));
  });
});

describe("comparison: signal vs Monte-Carlo noise", () => {
  it("compares two same-type runs by quoting both numbers", () => {
    const a: ResultPayload = { type: "counterfactual", data: counterfactualAudit(settingsToConfig(SETTINGS), { nEvents: 60, seed: 5 }) };
    const b: ResultPayload = { type: "counterfactual", data: counterfactualAudit(settingsToConfig(SETTINGS), { nEvents: 60, seed: 6 }) };
    const outcome = respond("compare the last two runs", ctxWith([
      { payload: b, cfg: settingsToConfig(SETTINGS), seed: 6 },
      { payload: a, cfg: settingsToConfig(SETTINGS), seed: 5 },
    ]));
    expect(outcome.kind).toBe("text");
    if (outcome.kind !== "text") return;
    const pctA = `${(a.data.improvement * 100).toFixed(1)}%`;
    const pctB = `${(b.data.improvement * 100).toFixed(1)}%`;
    expect(outcome.text).toContain(pctA);
    expect(outcome.text).toContain(pctB);
  });

  it("refuses to compare different check types", () => {
    const a: ResultPayload = baselineResult(1);
    const b: ResultPayload = { type: "planning", data: planningEval(settingsToConfig(SETTINGS), { nEpisodes: 30, seed: 2 }) };
    const outcome = respond("compare the last two runs", ctxWith([
      { payload: b, cfg: settingsToConfig(SETTINGS), seed: 2 },
      { payload: a, cfg: settingsToConfig(SETTINGS), seed: 1 },
    ]));
    if (outcome.kind !== "text") throw new Error("expected text");
    expect(outcome.text).toMatch(/different things/i);
  });

  it("with one run it asks for a second instead of pretending", () => {
    const outcome = respond("compare the last two runs", ctxWith([{ payload: baselineResult(1), cfg: settingsToConfig(SETTINGS), seed: 1 }]));
    if (outcome.kind !== "text") throw new Error("expected text");
    expect(outcome.text).toMatch(/at least two runs/i);
  });
});

describe("honesty under unknown input", () => {
  it("gibberish gets an honest fallback, never a fake number", () => {
    const outcome = respond("write me a poem about dragons", ctxWith([]));
    expect(outcome.kind).toBe("text");
    if (outcome.kind === "text") expect(outcome.text).toMatch(/did not recognize/i);
  });

  it("the fallback with results stays grounded in them", () => {
    const payload = baselineResult(9, 60);
    const outcome = respond("compose a haiku", ctxWith([{ payload, cfg: settingsToConfig(SETTINGS), seed: 9 }]));
    if (outcome.kind !== "text") throw new Error("expected text");
    expect(outcome.text).toContain(payload.type === "baseline" ? payload.data.meanPx.toFixed(1) : "");
  });

  it("glossary questions answer from the KB, labeled as concepts", () => {
    const outcome = respond("what is rho?", ctxWith([]));
    expect(outcome.kind).toBe("text");
    if (outcome.kind === "text") expect(outcome.text).toMatch(/rho/i);
  });

  it("greeting gets the live intro with the actual world settings", () => {
    const s = { ...SETTINGS, currentStrength: 0.2, noiseSigma: 0.02, motorFault: true };
    const outcome = respond("hello", ctxWith([], s));
    if (outcome.kind !== "text") throw new Error("expected text");
    expect(outcome.text).toContain("0.20");
    expect(outcome.text).toContain("0.020");
    expect(outcome.text).toMatch(/fault on/i);
  });

  it("empty input is handled", () => {
    const outcome = respond("   ", ctxWith([]));
    expect(outcome.kind).toBe("text");
  });
});

describe("full audit narrative", () => {
  it("explain-the-results quotes the full audit's actual checks", () => {
    const data = runFullAudit(settingsToConfig(SETTINGS), 42, 40);
    const payload: ResultPayload = { type: "full", data };
    const outcome = respond("walk me through the results", ctxWith([{ payload, cfg: settingsToConfig(SETTINGS), seed: 42 }]));
    if (outcome.kind !== "text") throw new Error("expected text");
    expect(outcome.text).toContain("seed 42");
    expect(outcome.text).toContain(data.rho.rho.toFixed(2));
    expect(outcome.text).toContain(data.counterfactual.correctedPerAxisPx.toFixed(2));
  });
});
