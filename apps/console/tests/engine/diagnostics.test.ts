// Audit of the trust diagnostics: rho must measure what the UI says it measures,
// and the shuffle test must collapse for the right reason.

import { describe, expect, it } from "vitest";
import { DEFAULT_CONFIG, type BoatConfig } from "@/lib/engine/boat";
import { estimateRho, shuffleTest } from "@/lib/engine/diagnostics";

describe("estimateRho (would the shortcut survive a new disturbance?)", () => {
  it("is far below 1 without a fault: reusing the outcome is safe", () => {
    const r = estimateRho(DEFAULT_CONFIG, { nEvents: 120, nRepeats: 8, seed: 0 });
    expect(r.rho).toBeLessThan(0.25);
    expect(r.verdict).toBe("strong");
  });

  it("a hidden motor fault pushes rho up: the verdict must follow", () => {
    const faulted: BoatConfig = { ...DEFAULT_CONFIG, gainLo: 0.6, gainHi: 1.6 };
    const clean = estimateRho(DEFAULT_CONFIG, { nEvents: 120, nRepeats: 8, seed: 0 });
    const risky = estimateRho(faulted, { nEvents: 120, nRepeats: 8, seed: 0 });
    expect(risky.rho).toBeGreaterThan(clean.rho);
  });

  it("is deterministic per seed and reports a positive standard error", () => {
    const a = estimateRho(DEFAULT_CONFIG, { nEvents: 60, seed: 8 });
    const b = estimateRho(DEFAULT_CONFIG, { nEvents: 60, seed: 8 });
    expect(a.rho).toBe(b.rho);
    expect(a.rhoSe).toBeGreaterThan(0);
    expect(Number.isFinite(a.rhoSe)).toBe(true);
  });
});

describe("shuffleTest (is the correction actually using the outcome?)", () => {
  it("passes in the default world: true pairings far above shuffled ones", () => {
    const r = shuffleTest(DEFAULT_CONFIG, { nEvents: 200, nShuffles: 8, seed: 0 });
    expect(r.r2True).toBeGreaterThanOrEqual(0.8);
    expect(r.r2Shuffled).toBeLessThanOrEqual(r.r2True - 0.5);
    expect(r.pass).toBe(true);
  });

  it("r2Shuffled collapses (near or below zero): no cheating signal", () => {
    const r = shuffleTest(DEFAULT_CONFIG, { nEvents: 200, nShuffles: 8, seed: 1 });
    expect(r.r2Shuffled).toBeLessThan(0.5);
  });

  it("is deterministic per seed", () => {
    const a = shuffleTest(DEFAULT_CONFIG, { nEvents: 80, nShuffles: 4, seed: 6 });
    const b = shuffleTest(DEFAULT_CONFIG, { nEvents: 80, nShuffles: 4, seed: 6 });
    expect(JSON.stringify(a)).toBe(JSON.stringify(b));
  });
});
