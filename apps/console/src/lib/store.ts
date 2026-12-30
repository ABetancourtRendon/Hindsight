// Session persistence: everything stays in this browser's localStorage.

import { DEFAULT_CONFIG, type BoatConfig } from "./engine/boat";
import type { BaselineResult, FullAudit } from "./engine/audit";
import type { CounterfactualResult } from "./engine/counterfactual";
import type { RhoResult, ShuffleResult } from "./engine/diagnostics";
import type { PlanningResult } from "./engine/planning";

export interface Settings {
  currentStrength: number;
  noiseSigma: number;
  motorFault: boolean;
  episodes: number;
  seed: number;
  /** true = every run reuses `seed` (reproducible); false = fresh seed per run (live) */
  lockSeed: boolean;
  /** command displacement per full push; chat-only knob (what-if "push harder") */
  commandSpeed?: number;
}

export const DEFAULT_SETTINGS: Settings = {
  currentStrength: DEFAULT_CONFIG.currentSpeed,
  noiseSigma: DEFAULT_CONFIG.noiseSigma,
  motorFault: false,
  episodes: 100,
  seed: 7,
  lockSeed: false,
};

export function settingsToConfig(s: Settings): BoatConfig {
  return {
    commandSpeed: s.commandSpeed ?? DEFAULT_CONFIG.commandSpeed,
    currentSpeed: s.currentStrength,
    gainLo: s.motorFault ? 0.6 : 1,
    gainHi: s.motorFault ? 1.6 : 1,
    margin: DEFAULT_CONFIG.margin,
    noiseSigma: s.noiseSigma,
  };
}

export type ResultPayload =
  | { type: "baseline"; data: BaselineResult }
  | { type: "counterfactual"; data: CounterfactualResult }
  | { type: "diagnostics"; rho: RhoResult; shuffle: ShuffleResult }
  | { type: "planning"; data: PlanningResult }
  | { type: "full"; data: FullAudit };

export interface MessageMeta {
  seed?: number;
  n?: number;
  ms?: number;
  /** JSON snapshot of the world config used for this run (provenance) */
  cfg?: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  kind: "text" | "result";
  text?: string;
  result?: ResultPayload;
  /** provenance of the computation behind this message (live engine run) */
  meta?: MessageMeta;
  /** suggested follow-ups the user can tap */
  chips?: string[];
  ts: number;
}

export interface Session {
  id: string;
  title: string;
  createdAt: number;
  messages: ChatMessage[];
}

const KEY = "hindsight.console.v1";

export interface StoreShape {
  sessions: Session[];
  settings: Settings;
  activeId: string | null;
}

export function loadStore(): StoreShape {
  if (typeof window === "undefined") return { sessions: [], settings: DEFAULT_SETTINGS, activeId: null };
  try {
    const raw = window.localStorage.getItem(KEY);
    if (!raw) throw new Error("empty");
    const parsed = JSON.parse(raw) as StoreShape;
    if (!Array.isArray(parsed.sessions)) throw new Error("bad");
    return { ...parsed, settings: sanitizeSettings(parsed.settings) };
  } catch {
    return { sessions: [], settings: DEFAULT_SETTINGS, activeId: null };
  }
}

/** Reject tampered or corrupted settings: every field is type-checked and
 * clamped to its production range, so a poisoned localStorage entry can never
 * steer a run into NaN territory. */
export function sanitizeSettings(raw: unknown): Settings {
  const merged = { ...DEFAULT_SETTINGS, ...(typeof raw === "object" && raw !== null ? raw : {}) } as Record<string, unknown>;
  const num = (value: unknown, fallback: number, lo: number, hi: number): number =>
    typeof value === "number" && Number.isFinite(value) ? Math.min(hi, Math.max(lo, value)) : fallback;
  const bool = (value: unknown, fallback: boolean): boolean =>
    typeof value === "boolean" ? value : fallback;
  const commandSpeed = merged.commandSpeed;
  return {
    currentStrength: num(merged.currentStrength, DEFAULT_SETTINGS.currentStrength, 0.02, 0.25),
    noiseSigma: num(merged.noiseSigma, DEFAULT_SETTINGS.noiseSigma, 0, 0.03),
    motorFault: bool(merged.motorFault, DEFAULT_SETTINGS.motorFault),
    episodes: Math.round(num(merged.episodes, DEFAULT_SETTINGS.episodes, 20, 2000)),
    seed: Math.round(num(merged.seed, DEFAULT_SETTINGS.seed, 0, 999_999_999)),
    lockSeed: bool(merged.lockSeed, DEFAULT_SETTINGS.lockSeed),
    commandSpeed:
      typeof commandSpeed === "number" && Number.isFinite(commandSpeed)
        ? Math.min(0.4, Math.max(0.05, commandSpeed))
        : undefined,
  };
}

export function saveStore(shape: StoreShape): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(KEY, JSON.stringify(shape));
  } catch {
    // storage full or blocked: the app still works in-memory
  }
}

export function clearStore(): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.removeItem(KEY);
  } catch {
    // ignore
  }
}

let uidCounter = 0;

/** Collision-proof id: crypto.randomUUID when the platform has it, otherwise a
 * monotonic counter seeded with time and randomness. Date.now + Math.random
 * alone collided under bursts (two ids in the same millisecond), which would
 * silently overwrite a message in the session list. */
function rawId(prefix: string): string {
  const c = globalThis as { crypto?: { randomUUID?: () => string } };
  if (typeof c.crypto?.randomUUID === "function") {
    return `${prefix}_${c.crypto.randomUUID()}`;
  }
  uidCounter += 1;
  return `${prefix}_${Date.now().toString(36)}_${uidCounter.toString(36)}_${Math.floor(Math.random() * 1e9).toString(36)}`;
}

export function newSession(): Session {
  return {
    id: rawId("s"),
    title: "New audit",
    createdAt: Date.now(),
    messages: [],
  };
}

export function uid(): string {
  return rawId("m");
}
