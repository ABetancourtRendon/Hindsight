// Audit gate: the trust diagnostics. rho and the shuffle test are the product's
// credibility — they must detect real structure, real faults, and real cheating.

import { describe, expect, it } from "vitest";
import {
  DEFAULT_CONFIG,
  drawState,
  hindsightEstimate,
  makeRng,
  naivePredict,
  observe,
  trueStep,
} from "@/lib/engine/boat";
import { estimateRho, shuffleTest } from "@/lib/engine/diagnostics";
import { dist, mean, r2Score, toPx } from "@/lib/engine/metrics";

const CFG = { ...DEFAULT_CONFIG };
const FAULTY = { ...DEFAULT_CONFIG, gainLo: 0.6, gainHi: 1.6 };

describe("estimateRho: the trust gauge", () => {
  it("is ~0 in the additive world: outcome reuse is safe there", () => {
    const r = estimateRho(CFG, { nEvents: 80, nRepeats: 8, seed: 0 });
    expect(r.rho).toBeLessThan(0.05);
    expect(r.verdict).toBe("strong");
    expect(r.rhoSe).toBeGreaterThanOrEqual(0);
  });

  it("climbs under a motor fault — the gauge must see the danger", () => {
    const clean = estimateRho(CFG, { nEvents: 80, nRepeats: 8, seed: 0 });
    const broken = estimateRho(FAULTY, { nEvents: 80, nRepeats: 8, seed: 0 });
    expect(broken.rho).toBeGreaterThan(clean.rho + 0.1);
    expect(broken.rho).toBeGreaterThan(0.1);
  });

  it("is reproducible per seed", () => {
    const a = estimateRho(CFG, { nEvents: 40, nRepeats: 4, seed: 77 });
    const b = estimateRho(CFG, { nEvents: 40, nRepeats: 4, seed: 77 });
    expect(a.rho).toBe(b.rho);
    expect(a.rhoSe).toBe(b.rhoSe);
  });

  it("keeps the requested sample sizes in the provenance", () => {
    const r = estimateRho(CFG, { nEvents: 55, nRepeats: 6, seed: 1 });
    expect(r.nEvents).toBe(55);
    expect(r.nRepeats).toBe(6);
  });
});

// --- the shuffle test must catch a cheater -------------------------------
//
// A cheater answers what-if questions WITHOUT the observed outcome — for
// example by re-using the situation itself (a leak). Under wrong pairings its
// answers cannot collapse, because they never depended on the pairing.
// This is exactly what the product promises to catch.

interface Event {
  truth: [number, number];
  observed: [number, number];
  factual: [number, number];
  alt: [number, number];
}

function collectEvents(cfg: typeof CFG, n: number, seed: number): Event[] {
  const r = makeRng(seed);
  const events: Event[] = [];
  for (let e = 0; e < n; e++) {
    const st = drawState(r, cfg);
    const aF: [number, number] = [2 * r() - 1, 2 * r() - 1];
    const aA: [number, number] = [2 * r() - 1, 2 * r() - 1];
    const truthF = trueStep(st, aF, cfg);
    const yObs = observe(truthF, r, cfg);
    events.push({
      truth: trueStep(st, aA, cfg),
      observed: yObs,
      factual: aF,
      alt: aA,
    });
  }
  return events;
}

function derangement(n: number, r: () => number): number[] {
  const perm = Array.from({ length: n }, (_, i) => i);
  let fixed = true;
  while (fixed) {
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(r() * (i + 1));
      [perm[i], perm[j]] = [perm[j], perm[i]];
    }
    fixed = perm.some((p, i) => p === i);
  }
  return perm;
}

function pooledShuffledR2(events: Event[], estimate: (observedOfOther: [number, number], own: Event) => [number, number], shuffles: number, seed: number): number {
  const truth = events.map((e) => e.truth);
  const tss = (() => {
    const m = [mean(truth.map((t) => t[0])), mean(truth.map((t) => t[1]))];
    return truth.reduce((s, t) => s + (t[0] - m[0]) ** 2 + (t[1] - m[1]) ** 2, 0);
  })();
  const r = makeRng(seed);
  let sse = 0;
  for (let k = 0; k < shuffles; k++) {
    const perm = derangement(events.length, r);
    for (let i = 0; i < events.length; i++) {
      // exactly what the product does: event i keeps its own situation and
      // actions, and receives another event's observed outcome
      const est = estimate(events[perm[i]].observed, events[i]);
      sse += (truth[i][0] - est[0]) ** 2 + (truth[i][1] - est[1]) ** 2;
    }
  }
  return 1 - sse / (shuffles * tss);
}

describe("shuffleTest: the anti-cheating control", () => {
  it("the real correction collapses under wrong pairings — and the test says pass", () => {
    const r = shuffleTest(CFG, { nEvents: 150, nShuffles: 8, seed: 4 });
    expect(r.r2True).toBeGreaterThan(0.8);
    expect(r.r2Shuffled).toBeLessThan(r.r2True - 0.5);
    expect(r.pass).toBe(true);
  });

  it("a situation-leaking cheater does NOT collapse — and the test says fail", () => {
    // The cheater "predicts" the alternative's outcome from the situation alone
    // (a leak: it never uses the observed outcome), so breaking the outcome
    // pairing must leave its score unchanged. If shuffleTest collapsed for it
    // too, the control would be worthless.
    const events = collectEvents(CFG, 150, 4);
    const cheaterEstimate = (e: Event): [number, number] => naivePredict([0.5, 0.5], e.alt, CFG); // ignores the outcome entirely
    const cheaterTrue = r2Score(
      events.map((e) => e.truth),
      events.map(cheaterEstimate),
    );
    const cheaterShuffled = pooledShuffledR2(events, (_observedOfOther, own) => cheaterEstimate(own), 8, 99);
    expect(Math.abs(cheaterShuffled - cheaterTrue)).toBeLessThan(0.05); // no collapse: cheating
    // the real correction, on the same events, collapses hard
    const honestEstimate = (e: Event): [number, number] => hindsightEstimate(e.observed, e.factual, e.alt, CFG);
    const honestTrue = r2Score(
      events.map((e) => e.truth),
      events.map(honestEstimate),
    );
    const honestShuffled = pooledShuffledR2(events, (observedOfOther, own) => hindsightEstimate(observedOfOther, own.factual, own.alt, CFG), 8, 99);
    expect(honestShuffled).toBeLessThan(honestTrue - 0.5);
    expect(honestTrue).toBeGreaterThan(cheaterTrue + 0.3); // the honest method is also better
  });

  it("reports the pixel errors the card shows, in px units", () => {
    const r = shuffleTest(CFG, { nEvents: 100, nShuffles: 4, seed: 8 });
    expect(r.correctedPx).toBeLessThan(r.naivePx);
    expect(r.correctedPerAxisPx).toBeLessThan(r.correctedPx);
    expect(r.naivePx).toBeGreaterThan(5); // the hidden current is real
  });

  it("reproducible per seed", () => {
    const a = shuffleTest(CFG, { nEvents: 60, nShuffles: 4, seed: 3 });
    const b = shuffleTest(CFG, { nEvents: 60, nShuffles: 4, seed: 3 });
    expect(a.r2True).toBe(b.r2True);
    expect(a.r2Shuffled).toBe(b.r2Shuffled);
  });
});

describe("consistency between the checks (cross-card honesty)", () => {
  it("the correction's mean error is consistent across diagnostics and counterfactual runs", () => {
    const cfg = CFG;
    const cf = (function () {
      // same event stream as shuffleTest uses: identical draws, identical math
      const r = makeRng(4);
      const events: Event[] = [];
      for (let e = 0; e < 100; e++) {
        const st = drawState(r, cfg);
        const aF: [number, number] = [2 * r() - 1, 2 * r() - 1];
        const aA: [number, number] = [2 * r() - 1, 2 * r() - 1];
        const truthF = trueStep(st, aF, cfg);
        const yObs = observe(truthF, r, cfg);
        events.push({ truth: trueStep(st, aA, cfg), observed: yObs, factual: aF, alt: aA });
      }
      return mean(events.map((e) => toPx(dist(e.truth, hindsightEstimate(e.observed, e.factual, e.alt, cfg)))));
    })();
    const sh = shuffleTest(cfg, { nEvents: 100, nShuffles: 1, seed: 4 });
    expect(sh.correctedPx).toBeCloseTo(cf, 6); // one engine, one truth, no card lying to another
  });
});
