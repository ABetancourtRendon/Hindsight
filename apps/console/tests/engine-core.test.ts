// Audit gate: the deterministic core. Same seed => same numbers, forever.
// The boat formulas are checked against the Python reference in hindsight/envs/boat.py
// and hindsight/counterfactual.py, by hand-computed values.

import { describe, expect, it } from "vitest";
import { gaussian, mulberry32, shuffled, uniform } from "@/lib/engine/rng";
import {
  DEFAULT_CONFIG,
  effectiveCurrentLimit,
  drawState,
  hindsightEstimate,
  naivePredict,
  observe,
  trueStep,
  type BoatState,
} from "@/lib/engine/boat";
import { dist, mean, quantile, r2Score, successRate, toPx } from "@/lib/engine/metrics";

describe("rng: determinism is the provenance contract", () => {
  it("mulberry32 replays the same stream for the same seed", () => {
    const a = mulberry32(42);
    const b = mulberry32(42);
    const streamA = Array.from({ length: 100 }, () => a());
    const streamB = Array.from({ length: 100 }, () => b());
    expect(streamA).toEqual(streamB);
  });

  it("different seeds give different streams", () => {
    const a = Array.from({ length: 50 }, () => mulberry32(1)());
    const b = Array.from({ length: 50 }, () => mulberry32(2)());
    expect(a.some((v, i) => v !== b[i])).toBe(true);
  });

  it("uniform stays inside [lo, hi] and covers it", () => {
    const r = mulberry32(7);
    const xs = Array.from({ length: 2000 }, () => uniform(r, -0.15, 0.15));
    expect(Math.min(...xs)).toBeGreaterThanOrEqual(-0.15);
    expect(Math.max(...xs)).toBeLessThanOrEqual(0.15);
    expect(mean(xs)).toBeCloseTo(0, 1);
    // mean |U(-c, c)| = c / 2 — an analytic check of the sampler
    expect(mean(xs.map(Math.abs))).toBeCloseTo(0.15 / 2, 2);
  });

  it("gaussian is approximately standard normal", () => {
    const r = mulberry32(123);
    const xs = Array.from({ length: 20000 }, () => gaussian(r));
    const m = mean(xs);
    const sd = Math.sqrt(mean(xs.map((x) => (x - m) ** 2)));
    expect(Math.abs(m)).toBeLessThan(0.05);
    expect(Math.abs(sd - 1)).toBeLessThan(0.05);
  });

  it("shuffled keeps every element and is seed-reproducible", () => {
    const arr = Array.from({ length: 30 }, (_, i) => i);
    const once = shuffled(arr, mulberry32(9));
    const twice = shuffled(arr, mulberry32(9));
    expect(once.slice().sort((x, y) => x - y)).toEqual(arr);
    expect(once).toEqual(twice);
  });
});

describe("boat world: parity with hindsight/envs/boat.py", () => {
  const cfg = { ...DEFAULT_CONFIG };

  it("trueStep is pos + commandSpeed*gain*action + current (hand-computed)", () => {
    const s: BoatState = { pos: [0.4, 0.6], current: [0.05, -0.02], gain: 1.0 };
    expect(trueStep(s, [1.0, -1.0], cfg)).toEqual([
      0.4 + 0.15 * 1.0 * 1.0 + 0.05,
      0.6 + 0.15 * 1.0 * -1.0 - 0.02,
    ]);
    // A motor gain scales the command, not the current (the Python model's fault).
    const faulty: BoatState = { pos: [0.4, 0.6], current: [0.05, -0.02], gain: 0.5 };
    expect(trueStep(faulty, [1.0, 0.0], cfg)).toEqual([
      0.4 + 0.15 * 0.5 + 0.05,
      0.6 - 0.02,
    ]);
  });

  it("naivePredict ignores current and gain: pos + commandSpeed*action", () => {
    const p = naivePredict([0.3, 0.3], [0.5, -0.5], cfg);
    expect(p[0]).toBeCloseTo(0.375, 12);
    expect(p[1]).toBeCloseTo(0.225, 12);
  });

  it("hindsightEstimate is the eq. 7 contrast on the observed outcome", () => {
    // observed + commandSpeed*(a' - a), per axis
    expect(hindsightEstimate([2.0, 1.0], [0.5, 0.5], [-0.5, 1.0], cfg)).toEqual([
      2.0 + 0.15 * (-1.0),
      1.0 + 0.15 * 0.5,
    ]);
  });

  it("in the additive world the correction is exact on a clean outcome", () => {
    const r = mulberry32(31);
    for (let i = 0; i < 200; i++) {
      const st = drawState(r, cfg);
      const aF: [number, number] = [2 * r() - 1, 2 * r() - 1];
      const aA: [number, number] = [2 * r() - 1, 2 * r() - 1];
      const truth = trueStep(st, aA, cfg);
      const clean = trueStep(st, aF, cfg); // no sensor noise
      const estimate = hindsightEstimate(clean, aF, aA, cfg);
      expect(dist(estimate, truth)).toBeLessThan(1e-12);
    }
  });

  it("with a motor fault the same correction is biased — the honest failure mode", () => {
    const faulty = { ...cfg, gainLo: 0.6, gainHi: 1.6 };
    const r = mulberry32(31);
    let worst = 0;
    for (let i = 0; i < 200; i++) {
      const st = drawState(r, faulty);
      const aF: [number, number] = [2 * r() - 1, 2 * r() - 1];
      const aA: [number, number] = [2 * r() - 1, 2 * r() - 1];
      const truth = trueStep(st, aA, faulty);
      const clean = trueStep(st, aF, faulty);
      worst = Math.max(worst, dist(hindsightEstimate(clean, aF, aA, faulty), truth));
    }
    expect(worst).toBeGreaterThan(0.01); // > 2 px: the anchor is genuinely biased
  });

  it("observe adds sensor noise of the configured sigma", () => {
    const cfgNoisy = { ...DEFAULT_CONFIG, noiseSigma: 0.02 };
    const r = mulberry32(5);
    const errs = Array.from({ length: 5000 }, () => {
      const p: [number, number] = [0.5, 0.5];
      const o = observe(p, r, cfgNoisy);
      return dist(o, p);
    });
    expect(mean(errs)).toBeGreaterThan(0);
    expect(mean(errs)).toBeLessThan(0.1); // far below the current's size
  });

  it("effectiveCurrentLimit keeps the worst-case boat inside the square", () => {
    for (const currentSpeed of [0.05, 0.1, 0.15, 0.2, 0.25]) {
      const c = { ...DEFAULT_CONFIG, currentSpeed, gainLo: 0.6, gainHi: 1.6 };
      const lim = effectiveCurrentLimit(c);
      // worst case: pos at margin, full command, gain at max, current at limit
      const worst = c.margin + c.commandSpeed * c.gainHi + lim;
      expect(worst).toBeLessThanOrEqual(1.0);
      expect(lim).toBeLessThanOrEqual(currentSpeed);
    }
    // no fault: the limit is the configured current (Python parity, boundary case)
    expect(effectiveCurrentLimit(DEFAULT_CONFIG)).toBeCloseTo(DEFAULT_CONFIG.currentSpeed, 12);
  });

  it("drawState honors a fixed position and redraws the disturbance", () => {
    const r = mulberry32(3);
    const fixed: [number, number] = [0.55, 0.45];
    const currents = new Set<string>();
    for (let i = 0; i < 20; i++) {
      const st = drawState(r, DEFAULT_CONFIG, fixed);
      expect(st.pos).toEqual(fixed);
      currents.add(JSON.stringify(st.current));
    }
    expect(currents.size).toBe(20); // fresh disturbance every draw (Python parity)
  });
});

describe("metrics: every number is auditable by hand", () => {
  it("toPx and dist are exact", () => {
    expect(toPx(0.5)).toBe(112);
    expect(dist([0, 0], [3, 4])).toBe(5);
  });

  it("r2Score: perfect, mean-level and worse-than-mean by hand", () => {
    const truth = [
      [0, 0],
      [2, 4],
      [4, 2],
    ];
    expect(r2Score(truth, truth)).toBe(1);
    // predicting the mean gives R2 = 0
    const meanPred = [
      [2, 2],
      [2, 2],
      [2, 2],
    ];
    expect(r2Score(truth, meanPred)).toBeCloseTo(0, 12);
    // a constant wrong answer scores below 0
    const wrong = [
      [10, 10],
      [10, 10],
      [10, 10],
    ];
    expect(r2Score(truth, wrong)).toBeLessThan(0);
    // a perfect answer on zero-variance truth is 1, a wrong one is 0 — never Infinity
    expect(r2Score([[1, 1], [1, 1]], [[1, 1], [1, 1]])).toBe(1);
    expect(r2Score([[1, 1], [1, 1]], [[5, 5], [2, 2]])).toBe(0);
    expect(r2Score([], [])).toBe(0);
  });

  it("quantile hits the edges and the middle", () => {
    expect(quantile([], 0.5)).toBe(0);
    expect(quantile([3, 1, 2], 0)).toBe(1);
    expect(quantile([3, 1, 2], 1)).toBe(3);
    expect(quantile([3, 1, 2], 0.5)).toBe(2);
    expect(quantile([1, 2, 3, 4], 0.9)).toBe(4);
  });

  it("successRate counts within-threshold events", () => {
    expect(successRate([], 5)).toBe(0);
    expect(successRate([3, 6, 1], 5)).toBeCloseTo(2 / 3, 12);
    expect(successRate([5, 5.0001], 5)).toBeCloseTo(0.5, 12);
  });

  it("mean of an empty list is 0, never NaN", () => {
    expect(mean([])).toBe(0);
  });
});
