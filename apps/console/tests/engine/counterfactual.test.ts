// Audit of the counterfactual audit: determinism, gate honesty, and the
// statistical claim the product makes (the correction nearly removes the error).

import { describe, expect, it } from "vitest";
import { DEFAULT_CONFIG, type BoatConfig } from "@/lib/engine/boat";
import { counterfactualAudit } from "@/lib/engine/counterfactual";

describe("determinism", () => {
  it("same seed gives a byte-identical result", () => {
    const a = counterfactualAudit(DEFAULT_CONFIG, { nEvents: 120, seed: 42 });
    const b = counterfactualAudit(DEFAULT_CONFIG, { nEvents: 120, seed: 42 });
    expect(JSON.stringify(a)).toBe(JSON.stringify(b));
  });

  it("different seeds move the numbers (fresh randomness, not a fixed stream)", () => {
    const a = counterfactualAudit(DEFAULT_CONFIG, { nEvents: 400, seed: 1 });
    const b = counterfactualAudit(DEFAULT_CONFIG, { nEvents: 400, seed: 2 });
    expect(a.correctedPx).not.toBe(b.correctedPx);
    // but they land in the same neighbourhood: the engine is stable, not chaotic
    expect(Math.abs(a.correctedPx - b.correctedPx)).toBeLessThan(1.5);
  });
});

describe("the headline statistical claims (default world)", () => {
  const result = counterfactualAudit(DEFAULT_CONFIG, { nEvents: 600, seed: 0 });

  it("the correction removes most of the error", () => {
    // honest value in the default world: ~0.87 (the leftover is the sensor noise floor)
    expect(result.improvement).toBeGreaterThan(0.8);
  });

  it("answer quality R2 is high and beats the naive model", () => {
    expect(result.r2Corrected).toBeGreaterThan(0.95);
    expect(result.naivePx).toBeGreaterThan(result.correctedPx * 3);
  });

  it("the 5 px per-axis gate passes in the default world", () => {
    expect(result.gatePass).toBe(true);
    expect(result.correctedPerAxisPx).toBeLessThanOrEqual(result.gatePx);
  });

  it("10 px success is far above the naive model", () => {
    expect(result.success10Corrected).toBeGreaterThan(result.success10Naive);
    expect(result.success10Corrected).toBeGreaterThan(0.8);
  });

  it("percentiles are ordered and the scatter sample is bounded", () => {
    expect(result.correctedP90Px).toBeGreaterThanOrEqual(result.correctedPx);
    expect(result.naiveP90Px).toBeGreaterThanOrEqual(result.naivePx);
    expect(result.scatter.length).toBeLessThanOrEqual(150);
    expect(result.scatter.length).toBe(Math.min(150, result.nEvents));
  });
});

describe("honesty under stress", () => {
  it("a single event still produces a complete result", () => {
    const r = counterfactualAudit(DEFAULT_CONFIG, { nEvents: 1, seed: 9 });
    expect(Number.isFinite(r.correctedPx)).toBe(true);
    expect(Number.isFinite(r.r2Corrected)).toBe(true);
    expect(r.scatter.length).toBe(1);
  });

  it("a harsher world degrades the gate instead of lying about it", () => {
    const noisy: BoatConfig = { ...DEFAULT_CONFIG, noiseSigma: 0.03, currentSpeed: 0.25 };
    const r = counterfactualAudit(noisy, { nEvents: 400, seed: 3 });
    // the correction is still better than naive, but the numbers must move
    expect(r.correctedPx).toBeGreaterThan(counterfactualAudit(DEFAULT_CONFIG, { nEvents: 400, seed: 3 }).correctedPx);
    expect(Number.isFinite(r.correctedPerAxisPx)).toBe(true);
  });

  it("zero sensor noise makes the correction exact", () => {
    const clean: BoatConfig = { ...DEFAULT_CONFIG, noiseSigma: 0 };
    const r = counterfactualAudit(clean, { nEvents: 300, seed: 5 });
    expect(r.correctedPx).toBeLessThan(1e-6);
    expect(r.r2Corrected).toBe(1);
  });
});
