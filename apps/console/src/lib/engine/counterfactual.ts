// Counterfactual audit: "the boat took action A and ended at Y — where would
// it have ended with action A' instead?" Naive model vs hindsight-corrected.

import {
  drawState,
  hindsightEstimate,
  makeRng,
  naivePredict,
  observe,
  trueStep,
  type BoatConfig,
} from "./boat";
import { dist, mean, quantile, r2Score, successRate, toPx } from "./metrics";

export interface CounterfactualResult {
  nEvents: number;
  naivePx: number;
  correctedPx: number;
  naiveP90Px: number;
  correctedP90Px: number;
  correctedPerAxisPx: number;
  improvement: number; // 1 - corrected/naive
  r2Corrected: number;
  success10Naive: number;
  success10Corrected: number;
  gatePx: number;
  gatePass: boolean;
  scatter: { truthPx: number; naivePx: number; correctedPx: number }[];
}

export function counterfactualAudit(
  cfg: BoatConfig,
  opts: { nEvents?: number; seed?: number } = {},
): CounterfactualResult {
  const nEvents = opts.nEvents ?? 100;
  const seed = opts.seed ?? 0;
  const r = makeRng(seed);

  const truth: number[][] = [];
  const naive: number[][] = [];
  const corrected: number[][] = [];
  const naiveD: number[] = [];
  const corrD: number[] = [];

  for (let e = 0; e < nEvents; e++) {
    const st = drawState(r, cfg);
    const aF: [number, number] = [2 * r() - 1, 2 * r() - 1];
    const aA: [number, number] = [2 * r() - 1, 2 * r() - 1];
    const truthF = trueStep(st, aF, cfg);
    const yObs = observe(truthF, r, cfg);
    const truthA = trueStep(st, aA, cfg);
    const nEst = naivePredict(st.pos, aA, cfg);
    const cEst = hindsightEstimate(yObs, aF, aA, cfg);
    truth.push(truthA);
    naive.push(nEst);
    corrected.push(cEst);
    naiveD.push(toPx(dist(truthA, nEst)));
    corrD.push(toPx(dist(truthA, cEst)));
  }

  const naivePx = mean(naiveD);
  const correctedPx = mean(corrD);
  const axis =
    mean(corrected.map((p, i) => toPx(Math.abs(truth[i][0] - p[0])))) +
    mean(corrected.map((p, i) => toPx(Math.abs(truth[i][1] - p[1]))));
  const perAxis = axis / 2;
  const gatePx = 5;
  const scatter = truth.slice(0, 150).map((t, i) => ({
    truthPx: toPx(t[0]),
    naivePx: toPx(naive[i][0]),
    correctedPx: toPx(corrected[i][0]),
  }));

  return {
    nEvents,
    naivePx,
    correctedPx,
    naiveP90Px: quantile(naiveD, 0.9),
    correctedP90Px: quantile(corrD, 0.9),
    correctedPerAxisPx: perAxis,
    improvement: naivePx > 0 ? 1 - correctedPx / naivePx : 0,
    r2Corrected: r2Score(truth, corrected),
    success10Naive: successRate(naiveD, 10),
    success10Corrected: successRate(corrD, 10),
    gatePx,
    gatePass: perAxis <= gatePx,
    scatter,
  };
}
