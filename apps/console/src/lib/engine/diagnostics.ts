// Diagnostics, ported from hindsight/diagnostics.py:
//  - estimateRho : would reusing the observed outcome survive a change of disturbance?
//  - shuffleTest : does the correction truly use the observed outcome (vs cheating)?

import {
  drawState,
  hindsightEstimate,
  makeRng,
  naivePredict,
  observe,
  trueStep,
  type BoatConfig,
} from "./boat";
import { dist, mean, r2Score, toPx } from "./metrics";

export interface RhoResult {
  rho: number;
  rhoSe: number;
  nEvents: number;
  nRepeats: number;
  verdict: "strong" | "ok" | "risky" | "invalid";
}

/**
 * rho = (risk of reusing the observed outcome) / (best risk without it).
 * 0 is perfect reuse; below 1 means reuse still beats any model that never
 * looks at the outcome; at or above 1 the shortcut is not safe here.
 */
export function estimateRho(
  cfg: BoatConfig,
  opts: { nEvents?: number; nRepeats?: number; seed?: number } = {},
): RhoResult {
  const nEvents = opts.nEvents ?? 80;
  const nRepeats = opts.nRepeats ?? 8;
  const seed = opts.seed ?? 0;
  const r = makeRng(seed);

  const nums: number[] = [];
  const dens: number[] = [];
  for (let e = 0; e < nEvents; e++) {
    const pos: [number, number] = [
      cfg.margin + (1 - 2 * cfg.margin) * r(),
      cfg.margin + (1 - 2 * cfg.margin) * r(),
    ];
    const a: [number, number] = [2 * r() - 1, 2 * r() - 1];
    const b: [number, number] = [2 * r() - 1, 2 * r() - 1];

    const diffs: number[][] = [];
    const alts: number[][] = [];
    for (let rep = 0; rep < nRepeats; rep++) {
      const st = drawState(r, cfg, pos); // fresh disturbance, same position
      const ya = trueStep(st, a, cfg);
      const yb = trueStep(st, b, cfg);
      diffs.push([yb[0] - ya[0], yb[1] - ya[1]]);
      alts.push(yb);
    }
    nums.push(trVar(diffs));
    dens.push(trVar(alts));
  }

  const sumNum = nums.reduce((s, x) => s + x, 0);
  const sumDen = dens.reduce((s, x) => s + x, 0);
  const rho = sumDen > 0 ? sumNum / sumDen : 0;

  // bootstrap the standard error over events
  const rb = makeRng(seed + 1);
  const boots: number[] = [];
  for (let b = 0; b < 200; b++) {
    let n = 0;
    let d = 0;
    for (let i = 0; i < nEvents; i++) {
      const k = Math.floor(rb() * nEvents);
      n += nums[k];
      d += dens[k];
    }
    boots.push(d > 0 ? n / d : 0);
  }
  const m = mean(boots);
  const se = Math.sqrt(mean(boots.map((x) => (x - m) ** 2)));

  const verdict: RhoResult["verdict"] =
    rho < 0.25 ? "strong" : rho < 0.6 ? "ok" : rho < 1 ? "risky" : "invalid";
  return { rho, rhoSe: se, nEvents, nRepeats, verdict };
}

/** Unbiased variance summed over coordinates. */
function trVar(rows: number[][]): number {
  const n = rows.length;
  if (n < 2) return 0;
  const dims = rows[0].length;
  const m: number[] = new Array(dims).fill(0);
  for (const row of rows) for (let d = 0; d < dims; d++) m[d] += row[d] / n;
  let total = 0;
  for (const row of rows) for (let d = 0; d < dims; d++) total += ((row[d] - m[d]) ** 2) * (n / (n - 1));
  return total;
}

export interface ShuffleResult {
  r2True: number;
  r2Shuffled: number;
  naivePx: number;
  correctedPx: number;
  correctedPerAxisPx: number;
  nEvents: number;
  pass: boolean;
}

/**
 * Re-pair each source with another event's observed outcome. A correction
 * that genuinely uses the outcome must collapse when the pairing is broken.
 */
export function shuffleTest(
  cfg: BoatConfig,
  opts: { nEvents?: number; nShuffles?: number; seed?: number } = {},
): ShuffleResult {
  const nEvents = opts.nEvents ?? 100;
  const nShuffles = opts.nShuffles ?? 8;
  const seed = opts.seed ?? 0;
  const r = makeRng(seed);

  const truth: [number, number][] = [];
  const corrected: [number, number][] = [];
  const naive: [number, number][] = [];
  const observed: [number, number][] = [];
  const factualActs: [number, number][] = [];
  const altActs: [number, number][] = [];

  for (let e = 0; e < nEvents; e++) {
    const st = drawState(r, cfg);
    const aF: [number, number] = [2 * r() - 1, 2 * r() - 1];
    const aA: [number, number] = [2 * r() - 1, 2 * r() - 1];
    const truthF = trueStep(st, aF, cfg);
    const yObs = observe(truthF, r, cfg);
    const truthA = trueStep(st, aA, cfg);
    truth.push(truthA);
    observed.push(yObs);
    factualActs.push(aF);
    altActs.push(aA);
    corrected.push(hindsightEstimate(yObs, aF, aA, cfg));
    naive.push(naivePredict(st.pos, aA, cfg));
  }

  const r2True = r2Score(truth, corrected);

  // shuffled pairings: event i gets event perm[i]'s observed outcome.
  // Like hindsight/metrics.py, a permutation with a fixed point is drawn again,
  // so no event ever keeps its own outcome (that would leave real signal in
  // the "wrong" pairing and weaken the anti-cheating control).
  let sse = 0;
  for (let k = 0; k < nShuffles; k++) {
    const perm: number[] = Array.from({ length: nEvents }, (_, i) => i);
    let hasFixedPoint = true;
    while (hasFixedPoint) {
      for (let i = nEvents - 1; i > 0; i--) {
        const j = Math.floor(r() * (i + 1));
        [perm[i], perm[j]] = [perm[j], perm[i]];
      }
      hasFixedPoint = perm.some((p, i) => p === i);
    }
    for (let i = 0; i < nEvents; i++) {
      const j = perm[i];
      const est = hindsightEstimate(observed[j], factualActs[i], altActs[i], cfg);
      for (let d = 0; d < 2; d++) {
        sse += (truth[i][d] - est[d]) ** 2;
      }
    }
  }
  const tss = (() => {
    const dims = 2;
    const m: number[] = new Array(dims).fill(0);
    for (const t of truth) for (let d = 0; d < dims; d++) m[d] += t[d] / truth.length;
    let total = 0;
    for (const t of truth) for (let d = 0; d < dims; d++) total += (t[d] - m[d]) ** 2;
    return total;
  })();
  // Pooled R2 over the re-pairings, exactly as hindsight/metrics.py computes
  // it: 1 - SSE_total / (nShuffles * TSS), TSS summed over events AND axes.
  const r2ShuffledPooled = tss > 0 && nShuffles > 0 ? 1 - sse / (nShuffles * tss) : 0;

  const naiveErr = mean(naive.map((p, i) => toPx(dist(truth[i], p))));
  const corrErr = mean(corrected.map((p, i) => toPx(dist(truth[i], p))));
  const corrAxis = mean(corrected.map((p, i) => toPx(Math.abs(truth[i][0] - p[0])) + toPx(Math.abs(truth[i][1] - p[1])))) / 2;

  return {
    r2True,
    r2Shuffled: r2ShuffledPooled,
    naivePx: naiveErr,
    correctedPx: corrErr,
    correctedPerAxisPx: corrAxis,
    nEvents,
    pass: r2True >= 0.8 && r2ShuffledPooled <= r2True - 0.5,
  };
}
