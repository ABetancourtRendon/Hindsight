// Planning evaluation, ported from hindsight/planning.py:
// cross-entropy search for the action that reaches a goal, scored either by
// the naive model or by the hindsight-corrected estimate (uses the outcome
// of one factual action). Plans are then scored in the true world.

import {
  drawState,
  hindsightEstimate,
  makeRng,
  naivePredict,
  observe,
  trueStep,
  type BoatConfig,
} from "./boat";
import { dist, mean, successRate, toPx } from "./metrics";
import { gaussian, type RNG } from "./rng";

export interface EpisodeSample {
  start: [number, number];
  goal: [number, number];
  factualAction: [number, number];
  naiveEnd: [number, number];
  correctedEnd: [number, number];
}

export interface PlanningResult {
  nEpisodes: number;
  naiveDistPx: number;
  correctedDistPx: number;
  improvement: number;
  success5Naive: number;
  success5Corrected: number;
  success10Naive: number;
  success10Corrected: number;
  sample: EpisodeSample;
}

function cem(
  score: (candidates: number[][]) => number[],
  dim: number,
  iters: number,
  nCands: number,
  r: RNG,
): number[] {
  const eliteCount = Math.max(2, Math.round(0.2 * nCands));
  let mu = new Array(dim).fill(0);
  let sigma = new Array(dim).fill(1);
  let best: number[] | null = null;
  let bestScore = Infinity;
  for (let it = 0; it < iters; it++) {
    const cands: number[][] = [];
    for (let i = 0; i < nCands; i++) {
      const c = mu.map((m, d) => Math.max(-1, Math.min(1, m + sigma[d] * gaussian(r))));
      cands.push(c);
    }
    const scores = score(cands);
    const order = cands
      .map((c, i) => ({ c, s: scores[i] }))
      .sort((a, b) => a.s - b.s);
    if (order[0].s < bestScore) {
      bestScore = order[0].s;
      best = order[0].c;
    }
    const elites = order.slice(0, eliteCount).map((o) => o.c);
    mu = elites[0].map((_, d) => {
      const col = elites.map((e) => e[d]);
      const m = col.reduce((s, x) => s + x, 0) / col.length;
      const v = col.reduce((s, x) => s + (x - m) ** 2, 0) / col.length;
      return m;
    });
    sigma = elites[0].map((_, d) => {
      const col = elites.map((e) => e[d]);
      const m = col.reduce((s, x) => s + x, 0) / col.length;
      const v = col.reduce((s, x) => s + (x - m) ** 2, 0) / col.length;
      return Math.max(1e-3, Math.sqrt(v));
    });
  }
  // Like cross_entropy_search in hindsight/planning.py, the final distribution
  // mean is scored too: on a smooth landscape the mean often beats every
  // sample, and the port must not be systematically weaker than the reference.
  const meanScore = score([mu.map((m) => Math.max(-1, Math.min(1, m)))])[0];
  if (meanScore < bestScore) {
    bestScore = meanScore;
    best = mu.map((m) => Math.max(-1, Math.min(1, m)));
  }
  return best ?? mu.map((m) => Math.max(-1, Math.min(1, m)));
}

export function planningEval(
  cfg: BoatConfig,
  opts: { nEpisodes?: number; seed?: number } = {},
): PlanningResult {
  const nEpisodes = opts.nEpisodes ?? 60;
  const seed = opts.seed ?? 0;
  const r = makeRng(seed);

  const naiveD: number[] = [];
  const corrD: number[] = [];
  let sample: EpisodeSample | null = null;

  for (let ep = 0; ep < nEpisodes; ep++) {
    const st = drawState(r, cfg);
    const goal: [number, number] = [
      cfg.margin + (1 - 2 * cfg.margin) * r(),
      cfg.margin + (1 - 2 * cfg.margin) * r(),
    ];
    const aF: [number, number] = [2 * r() - 1, 2 * r() - 1];

    // observe what actually happened under the factual action
    const truthF = trueStep(st, aF, cfg);
    const yObs = observe(truthF, r, cfg);

    const scoreNaive = (cands: number[][]) =>
      cands.map((a) => {
        const p = naivePredict(st.pos, [a[0], a[1]], cfg);
        return (p[0] - goal[0]) ** 2 + (p[1] - goal[1]) ** 2;
      });
    const scoreHs = (cands: number[][]) =>
      cands.map((a) => {
        const p = hindsightEstimate(yObs, aF, [a[0], a[1]], cfg);
        return (p[0] - goal[0]) ** 2 + (p[1] - goal[1]) ** 2;
      });

    const aNaive = cem(scoreNaive, 2, 3, 64, r);
    const aHs = cem(scoreHs, 2, 3, 64, r);

    const endNaive = trueStep(st, [aNaive[0], aNaive[1]], cfg);
    const endHs = trueStep(st, [aHs[0], aHs[1]], cfg);
    naiveD.push(toPx(dist(goal, endNaive)));
    corrD.push(toPx(dist(goal, endHs)));

    if (ep === 0) {
      sample = {
        start: st.pos,
        goal,
        factualAction: aF,
        naiveEnd: endNaive,
        correctedEnd: endHs,
      };
    }
  }

  const nd = mean(naiveD);
  const cd = mean(corrD);
  return {
    nEpisodes,
    naiveDistPx: nd,
    correctedDistPx: cd,
    improvement: nd > 0 ? 1 - cd / nd : 0,
    success5Naive: successRate(naiveD, 5),
    success5Corrected: successRate(corrD, 5),
    success10Naive: successRate(naiveD, 10),
    success10Corrected: successRate(corrD, 10),
    sample: sample as EpisodeSample,
  };
}
