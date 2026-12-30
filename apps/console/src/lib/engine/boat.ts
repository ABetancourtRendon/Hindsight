// The boat-in-a-hidden-current world, ported from hindsight/envs/boat.py (one-step form).
// A commanded push moves the boat; a hidden current and a (optional) hidden motor
// gain also move it. The model is never told the current or the gain.

import { gaussian, mulberry32, uniform, type RNG } from "./rng";

export const PX_PER_UNIT = 224; // the paper's frame size; 1.0 unit = 224 px

export interface BoatConfig {
  /** displacement per full command on one axis */
  commandSpeed: number;
  /** the hidden current is drawn in [-limit, limit] per axis */
  currentSpeed: number;
  /** hidden motor gain range; (1, 1) means no fault */
  gainLo: number;
  gainHi: number;
  /** start/goal positions are drawn in [margin, 1 - margin] */
  margin: number;
  /** sensor noise (std) added to the observed outcome, per axis, in units */
  noiseSigma: number;
}

export const DEFAULT_CONFIG: BoatConfig = {
  commandSpeed: 0.15,
  currentSpeed: 0.15,
  gainLo: 1,
  gainHi: 1,
  margin: 0.3,
  noiseSigma: 0.012,
};

export interface BoatState {
  pos: [number, number];
  current: [number, number];
  gain: number;
}

/** Keep the boat inside the square: cap the current when the motor fault grows.
 *  Parity with hindsight/envs/boat.py: the env allows the boundary case
 *  command_speed * max(gain) + current == start_margin exactly, so the cap is
 *  used as-is (no extra safety factor). A config that would push the boat out
 *  of the square clamps the current instead of being rejected (the Python env
 *  rejects the config; the Console stays usable and the chat says so). */
export function effectiveCurrentLimit(cfg: BoatConfig): number {
  const cap = cfg.margin - cfg.commandSpeed * cfg.gainHi;
  const allowed = cap > 0 ? cap : 0.02;
  return Math.max(0.02, Math.min(cfg.currentSpeed, allowed));
}

/** Draw one situation: a position (optionally fixed) with a fresh hidden disturbance. */
export function drawState(r: RNG, cfg: BoatConfig, fixedPos?: [number, number]): BoatState {
  const pos: [number, number] = fixedPos ?? [
    uniform(r, cfg.margin, 1 - cfg.margin),
    uniform(r, cfg.margin, 1 - cfg.margin),
  ];
  const lim = effectiveCurrentLimit(cfg);
  return {
    pos,
    current: [uniform(r, -lim, lim), uniform(r, -lim, lim)],
    gain: uniform(r, cfg.gainLo, cfg.gainHi),
  };
}

/** The true one-step outcome (ground truth, used only to score answers). */
export function trueStep(s: BoatState, action: [number, number], cfg: BoatConfig): [number, number] {
  return [
    s.pos[0] + cfg.commandSpeed * s.gain * action[0] + s.current[0],
    s.pos[1] + cfg.commandSpeed * s.gain * action[1] + s.current[1],
  ];
}

/** What our instruments actually see of the outcome (truth + sensor noise). */
export function observe(pos: [number, number], r: RNG, cfg: BoatConfig): [number, number] {
  return [
    pos[0] + gaussian(r) * cfg.noiseSigma,
    pos[1] + gaussian(r) * cfg.noiseSigma,
  ];
}

/** The naive world model: knows the command speed, assumes a perfect motor, ignores the current. */
export function naivePredict(pos: [number, number], action: [number, number], cfg: BoatConfig): [number, number] {
  return [pos[0] + cfg.commandSpeed * action[0], pos[1] + cfg.commandSpeed * action[1]];
}

/**
 * The hindsight correction (the eq. 7 idea, in plain arithmetic):
 * observed outcome + model(a') - model(a). With an additive disturbance
 * this is exact; a multiplicative motor fault is what breaks it.
 */
export function hindsightEstimate(
  observed: [number, number],
  factualAction: [number, number],
  candidateAction: [number, number],
  cfg: BoatConfig,
): [number, number] {
  const d0 = cfg.commandSpeed * (candidateAction[0] - factualAction[0]);
  const d1 = cfg.commandSpeed * (candidateAction[1] - factualAction[1]);
  return [observed[0] + d0, observed[1] + d1];
}

export function makeRng(seed: number): RNG {
  return mulberry32(seed);
}
