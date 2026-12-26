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
}

export const DEFAULT_SETTINGS: Settings = {
  currentStrength: DEFAULT_CONFIG.currentSpeed,
  noiseSigma: DEFAULT_CONFIG.noiseSigma,
  motorFault: false,
  episodes: 100,
  seed: 7,
};

export function settingsToConfig(s: Settings): BoatConfig {
  return {
    commandSpeed: DEFAULT_CONFIG.commandSpeed,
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

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  kind: "text" | "result";
  text?: string;
  result?: ResultPayload;
  ts: number;
}

export interface Session {
  id: string;
  title: string;
  createdAt: number;
  messages: ChatMessage[];
}

const KEY = "hindsight.console.v1";

interface StoreShape {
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
    return { ...parsed, settings: { ...DEFAULT_SETTINGS, ...parsed.settings } };
  } catch {
    return { sessions: [], settings: DEFAULT_SETTINGS, activeId: null };
  }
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

export function newSession(): Session {
  return {
    id: `s_${Date.now()}_${Math.floor(Math.random() * 1e6)}`,
    title: "New audit",
    createdAt: Date.now(),
    messages: [],
  };
}

export function uid(): string {
  return `m_${Date.now()}_${Math.floor(Math.random() * 1e6)}`;
}
