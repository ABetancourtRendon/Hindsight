// Audit of the scoring helpers: every headline number in the UI passes through
// here, so each function is checked against hand-computed values.

import { describe, expect, it } from "vitest";
import { dist, mean, quantile, r2Score, successRate, toPx } from "@/lib/engine/metrics";

describe("toPx / dist / mean", () => {
  it("converts units to the 224 px frame", () => {
    expect(toPx(1)).toBe(224);
    expect(toPx(0.01)).toBeCloseTo(2.24, 10);
  });

  it("dist is the euclidean distance", () => {
    expect(dist([0, 0], [3, 4])).toBe(5);
    expect(dist([1, 1], [1, 1])).toBe(0);
  });

  it("mean of an empty list is 0, not NaN", () => {
    expect(mean([])).toBe(0);
  });
});

describe("quantile", () => {
  it("returns the min at q=0 and the max at q=1", () => {
    expect(quantile([3, 1, 2], 0)).toBe(1);
    expect(quantile([3, 1, 2], 1)).toBe(3);
  });

  it("median of an odd-sized list is the middle value", () => {
    expect(quantile([5, 1, 9, 3, 7], 0.5)).toBe(5);
  });

  it("an empty list gives 0 instead of NaN", () => {
    expect(quantile([], 0.9)).toBe(0);
  });
});

describe("r2Score", () => {
  const truth = [
    [0, 0],
    [2, 4],
  ];

  it("a perfect prediction scores 1", () => {
    expect(r2Score(truth, truth)).toBe(1);
  });

  it("predicting the per-coordinate mean scores 0", () => {
    const meanPred = [
      [1, 2],
      [1, 2],
    ];
    expect(r2Score(truth, meanPred)).toBeCloseTo(0, 12);
  });

  it("matches a hand-computed pooled value (SSE 2, TSS 10)", () => {
    const pred = [
      [1, 0],
      [1, 4],
    ];
    expect(r2Score(truth, pred)).toBeCloseTo(0.8, 12);
  });

  it("worse than the mean is negative", () => {
    const terrible = [
      [100, 100],
      [100, 100],
    ];
    expect(r2Score(truth, terrible)).toBeLessThan(0);
  });

  it("zero-variance truth returns 0 instead of Infinity", () => {
    const flat = [
      [1, 1],
      [1, 1],
    ];
    expect(r2Score(flat, flat)).toBe(1); // perfect prediction on flat truth
    expect(r2Score(flat, [
      [2, 2],
      [2, 2],
    ])).toBe(0);
  });
});

describe("successRate", () => {
  it("counts hits at the threshold (inclusive)", () => {
    expect(successRate([1, 5, 10, 20], 10)).toBe(0.75);
    expect(successRate([], 10)).toBe(0);
  });
});
