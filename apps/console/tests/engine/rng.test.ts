// Audit of the seeded randomness layer: reproducibility is a product promise
// ("same seed, same numbers"), so the RNG gets its own adversarial pass.

import { describe, expect, it } from "vitest";
import { gaussian, mulberry32, shuffled, uniform, uniformVec } from "@/lib/engine/rng";

describe("mulberry32 determinism", () => {
  it("same seed gives the identical stream", () => {
    const a = mulberry32(1234);
    const b = mulberry32(1234);
    for (let i = 0; i < 1000; i++) expect(a()).toBe(b());
  });

  it("different seeds give different streams", () => {
    const a = mulberry32(1);
    const b = mulberry32(2);
    const firstA = [a(), a(), a()];
    const firstB = [b(), b(), b()];
    expect(firstA).not.toEqual(firstB);
  });

  it("is stable across modular-wrap seeds (>>> 0 semantics)", () => {
    const draw = (seed: number, k: number) => {
      const r = mulberry32(seed);
      return Array.from({ length: k }, () => r());
    };
    const a = draw(4294967295, 5);
    const wrapped = draw(4294967296, 5); // wraps to 0
    expect(a.every((x) => typeof x === "number" && Number.isFinite(x))).toBe(true);
    expect(wrapped).not.toEqual(a);
    expect(draw(4294967295, 5)).toEqual(a); // still reproducible
  });

  it("outputs stay in [0, 1) over a long stream", () => {
    const r = mulberry32(7);
    for (let i = 0; i < 50_000; i++) {
      const x = r();
      expect(x).toBeGreaterThanOrEqual(0);
      expect(x).toBeLessThan(1);
    }
  });
});

describe("uniform", () => {
  it("stays inside the requested bounds", () => {
    const r = mulberry32(11);
    for (let i = 0; i < 5000; i++) {
      const x = uniform(r, -0.15, 0.15);
      expect(x).toBeGreaterThanOrEqual(-0.15);
      expect(x).toBeLessThanOrEqual(0.15);
    }
  });

  it("a degenerate range returns the endpoint", () => {
    const r = mulberry32(1);
    expect(uniform(r, 0.5, 0.5)).toBe(0.5);
  });
});

describe("gaussian", () => {
  it("has zero mean and near-unit standard deviation", () => {
    const r = mulberry32(42);
    const n = 20_000;
    let sum = 0;
    let sumSq = 0;
    for (let i = 0; i < n; i++) {
      const x = gaussian(r);
      sum += x;
      sumSq += x * x;
    }
    const mean = sum / n;
    const std = Math.sqrt(sumSq / n - mean * mean);
    expect(Math.abs(mean)).toBeLessThan(0.05);
    expect(std).toBeGreaterThan(0.95);
    expect(std).toBeLessThan(1.05);
  });

  it("never draws exactly zero uniforms (log safety)", () => {
    const r = mulberry32(3);
    for (let i = 0; i < 10_000; i++) {
      const x = gaussian(r);
      expect(Number.isFinite(x)).toBe(true);
    }
  });
});

describe("shuffled", () => {
  it("keeps every element and deterministically permutes", () => {
    const r1 = mulberry32(9);
    const r2 = mulberry32(9);
    const base = Array.from({ length: 100 }, (_, i) => i);
    const a = shuffled(base, r1);
    const b = shuffled(base, r2);
    expect(a).toEqual(b);
    expect([...a].sort((x, y) => x - y)).toEqual(base);
    expect(a.some((x, i) => x !== base[i])).toBe(true); // actually permutes
  });
});
