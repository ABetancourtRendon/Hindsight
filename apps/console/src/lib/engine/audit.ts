// Audit orchestrator: one place that runs every check and returns plain data.

import { DEFAULT_CONFIG, drawState, makeRng, naivePredict, observe, trueStep, type BoatConfig } from "./boat";
import { counterfactualAudit, type CounterfactualResult } from "./counterfactual";
import { estimateRho, shuffleTest, type RhoResult, type ShuffleResult } from "./diagnostics";
import { dist, mean, quantile, toPx } from "./metrics";
import { planningEval, type PlanningResult } from "./planning";

export interface BaselineResult {
  n: number;
  meanPx: number;
  p90Px: number;
  perAxisPx: number;
  distribution: number[]; // per-event error in px, for a strip plot
}

export function runBaseline(cfg: BoatConfig, opts: { n?: number; seed?: number } = {}): BaselineResult {
  const n = opts.n ?? 200;
  const r = makeRng(opts.seed ?? 0);
  const errs: number[] = [];
  let axis = 0;
  for (let i = 0; i < n; i++) {
    const st = drawState(r, cfg);
    const a: [number, number] = [2 * r() - 1, 2 * r() - 1];
    const truth = trueStep(st, a, cfg);
    const pred = naivePredict(st.pos, a, cfg);
    errs.push(toPx(dist(truth, pred)));
    axis += toPx(Math.abs(truth[0] - pred[0])) + toPx(Math.abs(truth[1] - pred[1]));
  }
  return { n, meanPx: mean(errs), p90Px: quantile(errs, 0.9), perAxisPx: axis / (2 * n), distribution: errs };
}

export interface FullAudit {
  config: BoatConfig;
  seed: number;
  baseline: BaselineResult;
  counterfactual: CounterfactualResult;
  rho: RhoResult;
  shuffle: ShuffleResult;
  planning: PlanningResult;
}

export function runFullAudit(cfg: BoatConfig, seed: number, n: number): FullAudit {
  return {
    config: cfg,
    seed,
    baseline: runBaseline(cfg, { n: n * 2, seed }),
    counterfactual: counterfactualAudit(cfg, { nEvents: n, seed: seed + 1 }),
    rho: estimateRho(cfg, { nEvents: Math.max(40, Math.round(n * 0.8)), nRepeats: 8, seed: seed + 2 }),
    shuffle: shuffleTest(cfg, { nEvents: n, nShuffles: 8, seed: seed + 3 }),
    planning: planningEval(cfg, { nEpisodes: Math.max(30, Math.round(n * 0.6)), seed: seed + 4 }),
  };
}

export { DEFAULT_CONFIG };
export type { BoatConfig, CounterfactualResult, PlanningResult, RhoResult, ShuffleResult };
