// Scoring helpers: everything ends up in pixels so results feel tangible.

export const toPx = (units: number): number => units * 224;

export function dist(a: [number, number], b: [number, number]): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

export function mean(xs: number[]): number {
  return xs.length ? xs.reduce((s, x) => s + x, 0) / xs.length : 0;
}

export function quantile(xs: number[], q: number): number {
  if (!xs.length) return 0;
  const s = xs.slice().sort((a, b) => a - b);
  const idx = Math.min(s.length - 1, Math.max(0, Math.round(q * (s.length - 1))));
  return s[idx];
}

/** R2: how much better than "always guess the average" is this estimator. 1 = perfect. */
export function r2Score(truth: number[][], pred: number[][]): number {
  let sse = 0;
  let tss = 0;
  const n = truth.length;
  if (!n) return 0;
  const dims = truth[0].length;
  const m: number[] = new Array(dims).fill(0);
  for (const t of truth) for (let d = 0; d < dims; d++) m[d] += t[d] / n;
  for (let i = 0; i < n; i++) {
    for (let d = 0; d < dims; d++) {
      sse += (truth[i][d] - pred[i][d]) ** 2;
      tss += (truth[i][d] - m[d]) ** 2;
    }
  }
  // A perfect prediction is 1 even on zero-variance truth; anything else on
  // zero-variance truth is 0 (never Infinity).
  return sse === 0 ? 1 : tss > 0 ? 1 - sse / tss : 0;
}

export function successRate(distsPx: number[], thresholdPx: number): number {
  if (!distsPx.length) return 0;
  return distsPx.filter((d) => d <= thresholdPx).length / distsPx.length;
}

export const pct = (x: number): string => `${(100 * x).toFixed(1)}%`;
export const px = (x: number): string => `${x.toFixed(1)} px`;
export const px2 = (x: number): string => `${x.toFixed(2)} px`;
