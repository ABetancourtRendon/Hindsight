// Audit of the boat world itself: the physics, the hidden disturbance bounds,
// the hindsight correction's exactness regime, and the deliberate contract that
// a multiplicative motor fault is what breaks it.

import { describe, expect, it } from "vitest";
import {
  DEFAULT_CONFIG,
  drawState,
  effectiveCurrentLimit,
  hindsightEstimate,
  makeRng,
  naivePredict,
  observe,
  trueStep,
  type BoatConfig,
} from "@/lib/engine/boat";

describe("trueStep (the hidden ground truth)", () => {
  it("adds command, gain and current exactly as documented", () => {
    const cfg = { ...DEFAULT_CONFIG };
    const s = { pos: [0.5, 0.5] as [number, number], current: [0.1, -0.05] as [number, number], gain: 1 };
    const end = trueStep(s, [1, -1], cfg);
    expect(end[0]).toBeCloseTo(0.5 + 0.15 + 0.1, 12);
    expect(end[1]).toBeCloseTo(0.5 - 0.15 - 0.05, 12);
  });

  it("a motor gain scales the command, never the current", () => {
    const cfg = { ...DEFAULT_CONFIG };
    const s = { pos: [0.5, 0.5] as [number, number], current: [0.0, 0.0] as [number, number], gain: 0.6 };
    const end = trueStep(s, [1, 0], cfg);
    expect(end[0]).toBeCloseTo(0.5 + 0.15 * 0.6, 12);
  });
});

describe("drawState and the current limit", () => {
  it("keeps positions inside the margins and currents inside the effective limit", () => {
    const r = makeRng(5);
    for (let i = 0; i < 2000; i++) {
      const s = drawState(r, DEFAULT_CONFIG);
      expect(s.pos[0]).toBeGreaterThanOrEqual(DEFAULT_CONFIG.margin);
      expect(s.pos[0]).toBeLessThanOrEqual(1 - DEFAULT_CONFIG.margin);
      const lim = effectiveCurrentLimit(DEFAULT_CONFIG);
      expect(Math.abs(s.current[0])).toBeLessThanOrEqual(lim + 1e-12);
      expect(Math.abs(s.current[1])).toBeLessThanOrEqual(lim + 1e-12);
      expect(s.gain).toBeGreaterThanOrEqual(DEFAULT_CONFIG.gainLo);
      expect(s.gain).toBeLessThanOrEqual(DEFAULT_CONFIG.gainHi);
    }
  });

  it("a fixed position still draws a fresh disturbance (paired rollouts)", () => {
    const r = makeRng(2);
    const s1 = drawState(r, DEFAULT_CONFIG, [0.4, 0.6]);
    const s2 = drawState(r, DEFAULT_CONFIG, [0.4, 0.6]);
    expect(s1.pos).toEqual([0.4, 0.6]);
    expect(s1.current).not.toEqual(s2.current);
  });

  it("the effective current cap shrinks when a motor fault widens", () => {
    const faulted: BoatConfig = { ...DEFAULT_CONFIG, gainHi: 1.6 };
    expect(effectiveCurrentLimit(faulted)).toBeLessThan(effectiveCurrentLimit(DEFAULT_CONFIG));
    // and never goes below the safety floor
    const extreme: BoatConfig = { ...DEFAULT_CONFIG, commandSpeed: 0.29, gainHi: 1.6 };
    expect(effectiveCurrentLimit(extreme)).toBeGreaterThanOrEqual(0.02);
  });
});

describe("hindsightEstimate (the eq. 7 idea in plain arithmetic)", () => {
  it("is exact up to sensor noise when the disturbance is additive (no fault)", () => {
    const r = makeRng(17);
    let worst = 0;
    for (let e = 0; e < 500; e++) {
      const st = drawState(r, DEFAULT_CONFIG);
      const aF: [number, number] = [2 * r() - 1, 2 * r() - 1];
      const aA: [number, number] = [2 * r() - 1, 2 * r() - 1];
      const yObs = observe(trueStep(st, aF, DEFAULT_CONFIG), r, DEFAULT_CONFIG);
      const estimate = hindsightEstimate(yObs, aF, aA, DEFAULT_CONFIG);
      const truth = trueStep(st, aA, DEFAULT_CONFIG);
      worst = Math.max(worst, Math.hypot(estimate[0] - truth[0], estimate[1] - truth[1]));
    }
    // every bit of leftover error is the sensor noise (sigma 0.012 per axis), never the current
    expect(worst).toBeLessThan(6 * DEFAULT_CONFIG.noiseSigma);
  });

  it("a multiplicative motor fault biases it by commandSpeed * (gain-1) * (aF - aA)", () => {
    const cfg: BoatConfig = { ...DEFAULT_CONFIG, gainLo: 0.6, gainHi: 1.6 };
    const r = makeRng(23);
    const errors: number[] = [];
    for (let e = 0; e < 2000; e++) {
      const st = drawState(r, cfg);
      const aF: [number, number] = [1, 1]; // fixed so the bias formula is readable
      const aA: [number, number] = [-1, -1];
      const yObs = observe(trueStep(st, aF, cfg), r, cfg);
      const estimate = hindsightEstimate(yObs, aF, aA, cfg);
      const truth = trueStep(st, aA, cfg);
      errors.push(Math.hypot(estimate[0] - truth[0], estimate[1] - truth[1]));
    }
    const meanBias = errors.reduce((s, x) => s + x, 0) / errors.length;
    // error = 0.15 * (gain-1) * (aF - aA) = 0.3*(gain-1); E|gain-1| = 0.25 on [0.6, 1.6]
    expect(meanBias).toBeGreaterThan(0.04);
    expect(meanBias).toBeLessThan(0.14);
  });

  it("the correction never moves the answer further than the naive model under a fault", () => {
    // statistical, not absolute: over many events the corrected answer must win on average
    const cfg: BoatConfig = { ...DEFAULT_CONFIG, gainLo: 0.8, gainHi: 1.2, noiseSigma: 0.004 };
    const r = makeRng(31);
    let naiveTotal = 0;
    let correctedTotal = 0;
    for (let e = 0; e < 3000; e++) {
      const st = drawState(r, cfg);
      const aF: [number, number] = [2 * r() - 1, 2 * r() - 1];
      const aA: [number, number] = [2 * r() - 1, 2 * r() - 1];
      const yObs = observe(trueStep(st, aF, cfg), r, cfg);
      const truth = trueStep(st, aA, cfg);
      const naive = naivePredict(st.pos, aA, cfg);
      const corrected = hindsightEstimate(yObs, aF, aA, cfg);
      naiveTotal += Math.hypot(naive[0] - truth[0], naive[1] - truth[1]);
      correctedTotal += Math.hypot(corrected[0] - truth[0], corrected[1] - truth[1]);
    }
    expect(correctedTotal).toBeLessThan(naiveTotal);
  });
});

describe("observe (the instruments)", () => {
  it("adds bounded zero-mean noise", () => {
    const r = makeRng(77);
    let sum = 0;
    for (let i = 0; i < 8000; i++) {
      const [x] = observe([0.5, 0.5], r, DEFAULT_CONFIG);
      expect(Math.abs(x - 0.5)).toBeLessThan(6 * DEFAULT_CONFIG.noiseSigma);
      sum += x - 0.5;
    }
    expect(Math.abs(sum / 8000)).toBeLessThan(0.004);
  });
});
