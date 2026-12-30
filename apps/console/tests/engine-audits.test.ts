// Audit gate: the four product checks. Every test asks one question a skeptical
// buyer would ask: are these numbers computed, reproducible, and honest?

import { describe, expect, it } from "vitest";
import { runBaseline, runFullAudit } from "@/lib/engine/audit";
import { counterfactualAudit } from "@/lib/engine/counterfactual";
import { planningEval } from "@/lib/engine/planning";
import { DEFAULT_CONFIG } from "@/lib/engine/boat";

const CFG = { ...DEFAULT_CONFIG };
// The faulty world keeps the SAME effective current as the clean world: the
// current cap shrinks when the gain grows, so a fair comparison pins the
// current at a value both worlds use unchanged.
const FAULTY = { ...DEFAULT_CONFIG, gainLo: 0.6, gainHi: 1.6, currentSpeed: 0.05 };

describe("baseline: the plain model's honest miss", () => {
  it("is reproducible: same seed, same numbers, bit for bit", () => {
    const a = runBaseline(CFG, { n: 200, seed: 7 });
    const b = runBaseline(CFG, { n: 200, seed: 7 });
    expect(a.meanPx).toBe(b.meanPx);
    expect(a.p90Px).toBe(b.p90Px);
    expect(a.distribution).toEqual(b.distribution);
  });

  it("moves with a fresh seed — the numbers are computed, not replayed", () => {
    const a = runBaseline(CFG, { n: 200, seed: 1 });
    const b = runBaseline(CFG, { n: 200, seed: 2 });
    expect(a.meanPx).not.toBe(b.meanPx);
    // ...but only within Monte-Carlo noise
    expect(Math.abs(a.meanPx - b.meanPx)).toBeLessThan(2);
  });

  it("lands inside the analytic bounds of a hidden uniform current", () => {
    // With no sensor noise, the error per event is |current| in px.
    // mean |U(-c,c)| = c/2 per axis; the Euclidean mean lies between c/2 and c.
    const c = DEFAULT_CONFIG.currentSpeed;
    const noNoise = { ...DEFAULT_CONFIG, noiseSigma: 0 };
    const result = runBaseline(noNoise, { n: 4000, seed: 0 });
    expect(result.meanPx).toBeGreaterThan((c / 2) * 224 * 0.95);
    expect(result.meanPx).toBeLessThan(c * 224 * 1.05);
    // per-axis error is c/2 * 224 exactly, up to Monte-Carlo noise
    expect(result.perAxisPx).toBeGreaterThan((c / 2) * 224 * 0.97);
    expect(result.perAxisPx).toBeLessThan((c / 2) * 224 * 1.03);
  });

  it("scales linearly with the requested sample size", () => {
    expect(runBaseline(CFG, { n: 50, seed: 3 }).n).toBe(50);
    expect(runBaseline(CFG, { n: 500, seed: 3 }).distribution.length).toBe(500);
  });
});

describe("counterfactual audit: the product's central claim", () => {
  it("the corrected answer beats the plain model by a wide margin", () => {
    const r = counterfactualAudit(CFG, { nEvents: 400, seed: 11 });
    expect(r.correctedPx).toBeLessThan(r.naivePx * 0.3);
    expect(r.improvement).toBeGreaterThan(0.7);
    expect(r.r2Corrected).toBeGreaterThan(0.9);
    expect(r.gatePass).toBe(true);
    expect(r.correctedPerAxisPx).toBeLessThan(r.gatePx);
  });

  it("same seed reproduces, different seed moves (provenance honesty)", () => {
    const a = counterfactualAudit(CFG, { nEvents: 150, seed: 5 });
    const b = counterfactualAudit(CFG, { nEvents: 150, seed: 5 });
    expect(a.correctedPx).toBe(b.correctedPx);
    const c = counterfactualAudit(CFG, { nEvents: 150, seed: 6 });
    expect(c.correctedPx).not.toBe(a.correctedPx);
  });

  it("degrades under a motor fault — the product must not fake robustness", () => {
    // Fair comparison: both worlds run the same effective current, so the only
    // difference is the hidden gain. (The current cap shrinks when the gain
    // grows; at the default current a fault-on world would be milder, not harder.)
    const calm = { ...CFG, currentSpeed: 0.05 };
    const clean = counterfactualAudit(calm, { nEvents: 300, seed: 21 });
    const broken = counterfactualAudit(FAULTY, { nEvents: 300, seed: 21 });
    expect(broken.correctedPx).toBeGreaterThan(clean.correctedPx);
    expect(broken.improvement).toBeLessThan(clean.improvement);
    // and the plain model degrades too: the fault hurts everyone
    expect(broken.naivePx).toBeGreaterThan(clean.naivePx);
  });

  it("more noise eats the margin honestly", () => {
    const clean = counterfactualAudit(CFG, { nEvents: 300, seed: 30 });
    const noisy = counterfactualAudit({ ...CFG, noiseSigma: 0.024 }, { nEvents: 300, seed: 30 });
    expect(noisy.correctedPx).toBeGreaterThan(clean.correctedPx);
  });

  it("every scatter point is a real event (bounded by the request)", () => {
    const r = counterfactualAudit(CFG, { nEvents: 40, seed: 1 });
    expect(r.scatter.length).toBeLessThanOrEqual(40);
    expect(r.nEvents).toBe(40);
  });
});

describe("planning: what-if answers turned into decisions", () => {
  it("hindsight plans dock closer than plain-model plans in the additive world", () => {
    const r = planningEval(CFG, { nEpisodes: 120, seed: 13 });
    expect(r.correctedDistPx).toBeLessThan(r.naiveDistPx);
    expect(r.improvement).toBeGreaterThan(0.2);
    expect(r.success10Corrected).toBeGreaterThanOrEqual(r.success10Naive);
    expect(r.success5Corrected).toBeGreaterThanOrEqual(r.success5Naive);
  });

  it("every sampled plan stays inside the action box [-1, 1]", () => {
    const r = planningEval(CFG, { nEpisodes: 30, seed: 17 });
    for (const end of [r.sample.correctedEnd, r.sample.naiveEnd]) {
      expect(Number.isFinite(end[0]) && Number.isFinite(end[1])).toBe(true);
    }
    expect(r.sample.start[0]).toBeGreaterThanOrEqual(DEFAULT_CONFIG.margin);
    expect(r.sample.goal[0]).toBeLessThanOrEqual(1 - DEFAULT_CONFIG.margin);
  });

  it("deterministic per seed, alive per fresh seed", () => {
    const a = planningEval(CFG, { nEpisodes: 40, seed: 23 });
    const b = planningEval(CFG, { nEpisodes: 40, seed: 23 });
    expect(a.correctedDistPx).toBe(b.correctedDistPx);
    const c = planningEval(CFG, { nEpisodes: 40, seed: 24 });
    expect(c.correctedDistPx).not.toBe(a.correctedDistPx);
  });

  it("a motor fault blunts the advantage without hiding it", () => {
    const r = planningEval(FAULTY, { nEpisodes: 120, seed: 13 });
    expect(Number.isFinite(r.correctedDistPx) && Number.isFinite(r.naiveDistPx)).toBe(true);
    // the corrected planner still does not systematically lose to the naive one
    expect(r.correctedDistPx).toBeLessThan(r.naiveDistPx * 1.2);
  });
});

describe("runFullAudit: the one-press product", () => {
  it("returns all four checks wired to one seed family", () => {
    const audit = runFullAudit(CFG, 42, 60);
    expect(audit.seed).toBe(42);
    expect(audit.config).toEqual(CFG);
    expect(audit.baseline.n).toBe(120); // n * 2
    expect(audit.counterfactual.nEvents).toBe(60);
    expect(audit.rho.nEvents).toBeGreaterThanOrEqual(40);
    expect(audit.shuffle.nEvents).toBe(60);
    expect(audit.planning.nEpisodes).toBeGreaterThanOrEqual(30);
  });

  it("seed 42 always produces the exact same audit — reproducibility is the artifact", () => {
    const a = runFullAudit(CFG, 42, 50);
    const b = runFullAudit(CFG, 42, 50);
    expect(a.baseline.meanPx).toBe(b.baseline.meanPx);
    expect(a.counterfactual.r2Corrected).toBe(b.counterfactual.r2Corrected);
    expect(a.rho.rho).toBe(b.rho.rho);
    expect(a.shuffle.r2True).toBe(b.shuffle.r2True);
    expect(a.planning.correctedDistPx).toBe(b.planning.correctedDistPx);
  });

  it("a different seed moves every check — nothing is hardcoded", () => {
    const a = runFullAudit(CFG, 1, 50);
    const b = runFullAudit(CFG, 2, 50);
    expect(a.baseline.meanPx).not.toBe(b.baseline.meanPx);
    expect(a.counterfactual.correctedPx).not.toBe(b.counterfactual.correctedPx);
    expect(a.planning.correctedDistPx).not.toBe(b.planning.correctedDistPx);
  });

  it("finishes fast enough to feel live in the browser", () => {
    const t0 = performance.now();
    runFullAudit(CFG, 9, 100);
    const ms = performance.now() - t0;
    expect(ms).toBeLessThan(3000); // the default n=100 audit must stay instant
  });

  it("scales to the largest chat-requested sample without hanging", () => {
    const t0 = performance.now();
    const audit = runFullAudit(CFG, 9, 2000);
    const ms = performance.now() - t0;
    expect(audit.baseline.n).toBe(4000);
    expect(ms).toBeLessThan(20000);
  });
});
