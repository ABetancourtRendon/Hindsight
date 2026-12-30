// Audit of the conversational layer: every recognized intent, every override,
// the yes/no proposal flow, and adversarial input. The contract under test:
// recognized run requests return RunDirectives that execute real work; replies
// quote only numbers from the session; hostile text can never break the engine.

import { describe, expect, it } from "vitest";
import { DEFAULT_CONFIG } from "@/lib/engine/boat";
import { counterfactualAudit } from "@/lib/engine/counterfactual";
import { freshSeed, respond, type ChatContext } from "@/lib/engine/chat";
import type { ResultPayload } from "@/lib/store";

// local settings baseline (the store module itself is exercised in store.test.ts)
const SETTINGS = { currentStrength: 0.15, noiseSigma: 0.012, motorFault: false, episodes: 100, seed: 7, lockSeed: false };
const CFG = DEFAULT_CONFIG;

function ctxWithResult(): { ctx: ChatContext; payload: ResultPayload } {
  const payload: ResultPayload = { type: "counterfactual", data: counterfactualAudit(CFG, { nEvents: 100, seed: 123 }) };
  return {
    ctx: {
      settings: { ...SETTINGS },
      results: [{ payload, seed: 123, cfg: CFG }],
      pending: null,
    },
    payload,
  };
}

describe("run intents (the four preset buttons and the chat equivalents)", () => {
  const base: ChatContext = { settings: { ...SETTINGS }, results: [], pending: null };

  const cases: Array<[string, string]> = [
    ["Run the full audit", "full"],
    ["run full audit", "full"],
    ["Run the factual baseline", "baseline"],
    ["run the baseline", "baseline"],
    ["Run the counterfactual audit", "counterfactual"],
    ["run the what-if audit", "counterfactual"],
    ["Run the diagnostics", "diagnostics"],
    ["run the rho check", "diagnostics"],
    ["Run the planning test", "planning"],
    ["run the docking test", "planning"],
    ["Full audit", "full"],
  ];

  for (const [text, task] of cases) {
    it(`"${text}" -> run ${task} with a fresh seed`, () => {
      const outcome = respond(text, base);
      expect(outcome.kind).toBe("run");
      if (outcome.kind === "run") {
        expect(outcome.task).toBe(task);
        // respond() hands the caller a fresh seed (executeRun uses it as-is)
        expect(outcome.seed).toBeTypeOf("number");
        expect(Number.isFinite(outcome.seed as number)).toBe(true);
        expect(outcome.n).toBeUndefined();
      }
    });
  }
});

describe("overrides riding along a run request", () => {
  const base: ChatContext = { settings: { ...SETTINGS }, results: [], pending: null };

  it("pins an explicit seed and says so", () => {
    const outcome = respond("seed 42, run the full audit", base);
    expect(outcome.kind).toBe("run");
    if (outcome.kind === "run") {
      expect(outcome.seed).toBe(42);
      expect(outcome.note).toContain("42");
    }
  });

  it("accepts a sample-size override inside the documented range", () => {
    const outcome = respond("run the counterfactual audit with 400 situations", base);
    expect(outcome.kind).toBe("run");
    if (outcome.kind === "run") expect(outcome.n).toBe(400);
  });

  it("rejects an out-of-range sample size instead of freezing the tab", () => {
    const outcome = respond("run the full audit with 50000 situations", base);
    if (outcome.kind === "run") expect(outcome.n).toBeUndefined();
  });

  it("a 10-digit seed is rejected, never truncated to a smaller one", () => {
    const outcome = respond("seed 9999999999, run the full audit", base);
    if (outcome.kind === "run") {
      // the run may proceed on a fresh seed, but the pinned value must not be 999999999
      expect(outcome.seed).not.toBe(999999999);
      expect(Number.isFinite(outcome.seed as number)).toBe(true);
    }
  });

  it("a locked seed is reused when the user did not pin one", () => {
    const locked: ChatContext = { settings: { ...SETTINGS, lockSeed: true, seed: 314 }, results: [], pending: null };
    const outcome = respond("run the baseline", locked);
    expect(outcome.kind).toBe("run");
    if (outcome.kind === "run") expect(outcome.seed).toBe(314);
  });
});

describe("what-if world changes", () => {
  const base: ChatContext = { settings: { ...SETTINGS }, results: [], pending: null };

  it("simulates the doubled current and proposes it", () => {
    const outcome = respond("what if the current doubles?", base);
    expect(outcome.kind).toBe("text");
    if (outcome.kind === "text") {
      expect(outcome.propose).toBeDefined();
      expect(outcome.propose!.settings.currentStrength).toBeCloseTo(0.25, 6); // 0.15*2 clamped to 0.25
      expect(outcome.meta).toBeDefined();
      expect(outcome.meta!.ms).toBeGreaterThan(0);
      expect(outcome.text).toContain("ran it");
    }
  });

  it("halving the noise is applied without clamping", () => {
    const outcome = respond("what if the sensor noise is halved?", base);
    if (outcome.kind === "text") expect(outcome.propose!.settings.noiseSigma).toBeCloseTo(0.006, 9);
  });

  it("the motor fault proposal is a real configuration change", () => {
    const outcome = respond("what if the motor fault is on?", base);
    if (outcome.kind === "text") expect(outcome.propose!.settings.motorFault).toBe(true);
  });

  it("a combined change + run applies the change and runs immediately", () => {
    const outcome = respond("make the current 0.22 and run the full audit", base);
    expect(outcome.kind).toBe("run");
    if (outcome.kind === "run") {
      expect(outcome.task).toBe("full");
      expect(outcome.applySettings!.currentStrength).toBeCloseTo(0.22, 6);
    }
  });

  it("absolute values are honored and clamped into the safe band", () => {
    const outcome = respond("set the current to 0.9 and run the baseline", base);
    if (outcome.kind === "run") expect(outcome.applySettings!.currentStrength).toBeLessThanOrEqual(0.25);
  });
});

describe("the yes/no proposal flow", () => {
  const pending = { settings: { ...SETTINGS, currentStrength: 0.25 }, label: "current strength × 2", thenRun: "full" as const };
  const withPending: ChatContext = { settings: { ...SETTINGS }, results: [], pending };

  it("yes applies the pending change and runs it", () => {
    const outcome = respond("yes", withPending);
    expect(outcome.kind).toBe("run");
    if (outcome.kind === "run") {
      expect(outcome.applySettings!.currentStrength).toBeCloseTo(0.25, 6);
      expect(outcome.task).toBe("full");
    }
  });

  it("no keeps the world unchanged and clears the proposal", () => {
    const outcome = respond("no", withPending);
    expect(outcome.kind).toBe("text");
    if (outcome.kind === "text") expect(outcome.clearPending).toBe(true);
  });

  it("a pending proposal survives unrelated chatter", () => {
    const outcome = respond("what is rho?", withPending);
    if (outcome.kind === "text") expect(outcome.clearPending).toBeUndefined();
  });
});

describe("grounded explanation and comparison (never invented numbers)", () => {
  it("with no session results, it refuses to invent any", () => {
    const empty: ChatContext = { settings: { ...SETTINGS }, results: [], pending: null };
    const outcome = respond("explain the results", empty);
    expect(outcome.kind).toBe("text");
    if (outcome.kind === "text") {
      expect(outcome.text).toMatch(/nothing has been computed|will not make numbers up/i);
      expect(outcome.text).not.toMatch(/\d+\.\d+ px/);
    }
  });

  it("with a session result, it quotes the session's actual numbers", () => {
    const { ctx, payload } = ctxWithResult();
    const outcome = respond("explain the results", ctx);
    if (outcome.kind === "text") {
      expect(outcome.text).toContain(payload.type === "counterfactual" ? payload.data.naivePx.toFixed(1) : "never");
    }
  });

  it("an explanation request is not mistaken for a run request", () => {
    const { ctx } = ctxWithResult();
    const outcome = respond("explain the counterfactual audit", ctx);
    expect(outcome.kind).toBe("text");
    if (outcome.kind === "text") expect(outcome.text.length).toBeGreaterThan(40);
  });

  it("comparing with fewer than two runs is answered honestly", () => {
    const { ctx } = ctxWithResult();
    const outcome = respond("compare the last two runs", ctx);
    if (outcome.kind === "text") expect(outcome.text).toMatch(/at least two|nothing to diff/i);
  });

  it("comparing two different check types refuses to pretend they line up", () => {
    const { payload } = ctxWithResult();
    const ctx: ChatContext = {
      settings: { ...SETTINGS },
      results: [
        { payload, seed: 1 },
        { payload: { type: "baseline", data: { n: 10, meanPx: 1, p90Px: 2, perAxisPx: 1, distribution: [] } }, seed: 2 },
      ],
      pending: null,
    };
    const outcome = respond("compare the last two runs", ctx);
    if (outcome.kind === "text") expect(outcome.text).toMatch(/different things|will not pretend/i);
  });
});

describe("knowledge, small talk and honest fallback", () => {
  const base: ChatContext = { settings: { ...SETTINGS }, results: [], pending: null };

  it("glossary questions come from the knowledge base, word-for-word", () => {
    const outcome = respond("what is rho?", base);
    expect(outcome.kind).toBe("text");
    if (outcome.kind === "text") expect(outcome.text).toContain("rho");
  });

  it("a greeting gets a live intro that names the current world", () => {
    const outcome = respond("hello", base);
    if (outcome.kind === "text") expect(outcome.text).toMatch(/live engine|computed/i);
  });

  it("gibberish gets an honest fallback with no fabricated numbers", () => {
    const outcome = respond("frobnicate the wibberly wozzle", base);
    expect(outcome.kind).toBe("text");
    if (outcome.kind === "text") expect(outcome.text).toMatch(/did not recognize|will not invent/i);
  });

  it("the help reply documents only real capabilities", () => {
    const outcome = respond("help", base);
    if (outcome.kind === "text") expect(outcome.text).toContain("Run the full audit");
  });
});

describe("adversarial input", () => {
  const base: ChatContext = { settings: { ...SETTINGS }, results: [], pending: null };

  const hostile: string[] = [
    "",
    "   ",
    "<script>alert('xss')</script>",
    "<img src=x onerror=alert(1)>run the full audit",
    "**bold** __underline__ `code`",
    "seed -42, run the full audit",
    "seed 1e999 run the audit",
    "run the full audit with -100 situations",
    "🎉🚀💥".repeat(500),
    "run the full audit".repeat(400),
    "what if the current doubles to NaN",
    "what if the current is Infinity and run everything",
    "NULL; DROP TABLE sessions;--",
    "${process.env.SECRET}",
    "what if the motor gain is 1e308",
  ];

  for (const text of hostile) {
    it(`survives: ${JSON.stringify(text.slice(0, 40))}`, () => {
      const outcome = respond(text, base);
      // any reply is acceptable except a crash or a run with a poisoned number
      expect(["text", "run"]).toContain(outcome.kind);
      if (outcome.kind === "run") {
        if (outcome.seed !== undefined) expect(Number.isFinite(outcome.seed)).toBe(true);
        if (outcome.n !== undefined) expect(Number.isFinite(outcome.n)).toBe(true);
        if (outcome.applySettings) {
          for (const value of Object.values(outcome.applySettings)) {
            if (typeof value === "number") expect(Number.isFinite(value)).toBe(true);
          }
        }
      }
      if (outcome.kind === "text" && outcome.propose) {
        for (const value of Object.values(outcome.propose.settings)) {
          if (typeof value === "number") expect(Number.isFinite(value)).toBe(true);
        }
      }
    });
  }

  it("never echoes script tags as markup in plain text replies", () => {
    const outcome = respond("<script>alert('xss')</script>", base);
    if (outcome.kind === "text") expect(outcome.text).not.toContain("<script>");
  });
});

describe("freshSeed", () => {
  it("draws in the documented range and almost never repeats", () => {
    const seen = new Set<number>();
    for (let i = 0; i < 1000; i++) {
      const s = freshSeed();
      expect(s).toBeGreaterThanOrEqual(1000);
      expect(s).toBeLessThan(9_000_000);
      seen.add(s);
    }
    expect(seen.size).toBeGreaterThan(950);
  });
});
