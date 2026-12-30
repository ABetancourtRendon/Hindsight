// Audit of the docking test: the plans are scored in the true world, the
// advantage must be real, and nothing may depend on hidden information.

import { describe, expect, it } from "vitest";
import { DEFAULT_CONFIG, type BoatConfig } from "@/lib/engine/boat";
import { planningEval } from "@/lib/engine/planning";

describe("determinism", () => {
  it("same seed replays the identical episode set", () => {
    const a = planningEval(DEFAULT_CONFIG, { nEpisodes: 40, seed: 11 });
    const b = planningEval(DEFAULT_CONFIG, { nEpisodes: 40, seed: 11 });
    expect(JSON.stringify(a)).toBe(JSON.stringify(b));
  });
});

describe("the planning claim (default world)", () => {
  const result = planningEval(DEFAULT_CONFIG, { nEpisodes: 200, seed: 0 });

  it("hindsight plans end meaningfully closer to the berth", () => {
    expect(result.improvement).toBeGreaterThan(0.3);
    expect(result.correctedDistPx).toBeLessThan(result.naiveDistPx);
  });

  it("tight-berth success dominates the naive planner", () => {
    expect(result.success5Corrected).toBeGreaterThan(result.success5Naive * 2);
    expect(result.success10Corrected).toBeGreaterThan(result.success10Naive);
  });

  it("the worked sample is fully inside the arena", () => {
    const s = result.sample;
    for (const p of [s.start, s.goal, s.naiveEnd, s.correctedEnd]) {
      expect(p[0]).toBeGreaterThanOrEqual(-0.01);
      expect(p[0]).toBeLessThanOrEqual(1.01);
      expect(p[1]).toBeGreaterThanOrEqual(-0.01);
      expect(p[1]).toBeLessThanOrEqual(1.01);
    }
    expect(s.factualAction.every((a) => a >= -1 && a <= 1)).toBe(true);
  });
});

describe("honesty under stress", () => {
  it("a motor fault blunts but does not invert the advantage", () => {
    const faulted: BoatConfig = { ...DEFAULT_CONFIG, gainLo: 0.7, gainHi: 1.3 };
    const r = planningEval(faulted, { nEpisodes: 200, seed: 4 });
    expect(r.improvement).toBeGreaterThan(0);
    expect(r.improvement).toBeLessThan(planningEval(DEFAULT_CONFIG, { nEpisodes: 200, seed: 4 }).improvement + 1e-9);
  });

  it("a tiny episode count still returns finite numbers", () => {
    const r = planningEval(DEFAULT_CONFIG, { nEpisodes: 3, seed: 2 });
    expect(Number.isFinite(r.correctedDistPx)).toBe(true);
    expect(Number.isFinite(r.improvement)).toBe(true);
  });
});
