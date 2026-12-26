// Seeded RNG utilities — deterministic audits, same seed = same numbers.

export type RNG = () => number;

/** mulberry32: tiny, fast, good-enough PRNG. Same seed => same stream. */
export function mulberry32(seed: number): RNG {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function uniform(r: RNG, lo: number, hi: number): number {
  return lo + (hi - lo) * r();
}

export function uniformVec(r: RNG, lo: number, hi: number, dim: number): number[] {
  return Array.from({ length: dim }, () => uniform(r, lo, hi));
}

/** Standard normal via Box-Muller. */
export function gaussian(r: RNG): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = r();
  while (v === 0) v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/** Shuffle a copy of an array (Fisher-Yates). */
export function shuffled<T>(arr: readonly T[], r: RNG): T[] {
  const out = arr.slice();
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}
