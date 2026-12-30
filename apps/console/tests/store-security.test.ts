// Audit gate: storage, configuration mapping, and source-level security scans.
// The console promises privacy by construction — these tests hold it to that.

import { describe, expect, it, beforeEach } from "vitest";
import { readFileSync } from "node:fs";
import path from "node:path";
import {
  DEFAULT_SETTINGS,
  clearStore,
  loadStore,
  newSession,
  saveStore,
  sanitizeSettings,
  settingsToConfig,
  uid,
  type StoreShape,
} from "@/lib/store";
import { DEFAULT_CONFIG } from "@/lib/engine/boat";

// A minimal localStorage stand-in for the node environment.
class MemoryStorage {
  private map = new Map<string, string>();
  getItem(k: string) {
    return this.map.has(k) ? this.map.get(k)! : null;
  }
  setItem(k: string, v: string) {
    this.map.set(k, String(v));
  }
  removeItem(k: string) {
    this.map.delete(k);
  }
  clear() {
    this.map.clear();
  }
}

beforeEach(() => {
  (globalThis as { window?: unknown }).window = { localStorage: new MemoryStorage() } as unknown;
});

const SRC = path.resolve(__dirname, "..", "src");

describe("settingsToConfig: the settings → world mapping", () => {
  it("maps the default settings to the default world", () => {
    const cfg = settingsToConfig(DEFAULT_SETTINGS);
    expect(cfg).toEqual({
      commandSpeed: DEFAULT_CONFIG.commandSpeed,
      currentSpeed: DEFAULT_SETTINGS.currentStrength,
      gainLo: 1,
      gainHi: 1,
      margin: DEFAULT_CONFIG.margin,
      noiseSigma: DEFAULT_SETTINGS.noiseSigma,
    });
  });

  it("motor fault on means true gain 0.6–1.6 — the chat's honest claim", () => {
    const cfg = settingsToConfig({ ...DEFAULT_SETTINGS, motorFault: true });
    expect(cfg.gainLo).toBe(0.6);
    expect(cfg.gainHi).toBe(1.6);
  });

  it("keeps the chat's commandSpeed override (push harder)", () => {
    const cfg = settingsToConfig({ ...DEFAULT_SETTINGS, commandSpeed: 0.3 });
    expect(cfg.commandSpeed).toBe(0.3);
  });
});

describe("sanitizeSettings: tampered storage can never steer a run", () => {
  it("clamps poisoned numeric fields into their production ranges", () => {
    const s = sanitizeSettings({
      currentStrength: 5,
      noiseSigma: -1,
      episodes: 100000,
      seed: -42,
      commandSpeed: 99,
    });
    expect(s.currentStrength).toBeLessThanOrEqual(0.25);
    expect(s.noiseSigma).toBe(0); // clamped to the floor, not kept negative
    expect(s.episodes).toBeLessThanOrEqual(2000);
    expect(s.episodes).toBeGreaterThanOrEqual(20);
    expect(s.seed).toBeGreaterThanOrEqual(0);
    expect(s.commandSpeed).toBeLessThanOrEqual(0.4);
  });

  it("rejects wrong-typed fields and NaN, never propagates them", () => {
    const s = sanitizeSettings({
      currentStrength: "fast",
      motorFault: "yes",
      episodes: Number.NaN,
      seed: Infinity,
      lockSeed: 1,
    });
    expect(s.currentStrength).toBe(DEFAULT_SETTINGS.currentStrength);
    expect(s.motorFault).toBe(DEFAULT_SETTINGS.motorFault);
    expect(s.episodes).toBe(DEFAULT_SETTINGS.episodes);
    expect(s.seed).toBe(DEFAULT_SETTINGS.seed);
    expect(s.lockSeed).toBe(DEFAULT_SETTINGS.lockSeed);
    expect(Number.isFinite(s.currentStrength + s.episodes + s.seed)).toBe(true);
  });

  it("keeps a valid override and drops an invalid commandSpeed", () => {
    expect(sanitizeSettings({ commandSpeed: 0.3 }).commandSpeed).toBeCloseTo(0.3, 10);
    expect(sanitizeSettings({ commandSpeed: "hard" }).commandSpeed).toBeUndefined();
    expect(sanitizeSettings({}).commandSpeed).toBeUndefined();
  });

  it("a tampered localStorage entry loads into safe settings", () => {
    (globalThis as { window?: unknown }).window = {
      localStorage: {
        getItem: () =>
          JSON.stringify({
            sessions: [{ id: "x" }],
            settings: { currentStrength: 99, noiseSigma: "high", episodes: -5, seed: Number.NaN },
          }),
        setItem: () => {},
        removeItem: () => {},
      },
    } as unknown;
    const loaded = loadStore();
    expect(loaded.settings.currentStrength).toBeLessThanOrEqual(0.25);
    expect(loaded.settings.noiseSigma).toBe(DEFAULT_SETTINGS.noiseSigma);
    expect(loaded.settings.episodes).toBeGreaterThanOrEqual(20);
    expect(Number.isFinite(loaded.settings.seed)).toBe(true);
  });
});

describe("localStorage: private, resilient, wipeable", () => {
  it("round-trips sessions and settings", () => {
    const shape: StoreShape = {
      sessions: [newSession()],
      settings: { ...DEFAULT_SETTINGS, episodes: 250 },
      activeId: null,
    };
    saveStore(shape);
    const loaded = loadStore();
    expect(loaded.sessions.length).toBe(1);
    expect(loaded.settings.episodes).toBe(250);
  });

  it("corrupted JSON falls back to defaults instead of crashing the app", () => {
    (globalThis as { window?: unknown }).window = {
      localStorage: {
        getItem: () => "{not json at all",
        setItem: () => {},
        removeItem: () => {},
      },
    } as unknown;
    const loaded = loadStore();
    expect(loaded.settings).toEqual(DEFAULT_SETTINGS);
    expect(loaded.sessions).toEqual([]);
  });

  it("a settings object missing keys is merged over the defaults", () => {
    (globalThis as { window?: unknown }).window = {
      localStorage: {
        getItem: () => JSON.stringify({ sessions: [], settings: { episodes: 42 } }),
        setItem: () => {},
        removeItem: () => {},
      },
    } as unknown;
    const loaded = loadStore();
    expect(loaded.settings.episodes).toBe(42);
    expect(loaded.settings.noiseSigma).toBe(DEFAULT_SETTINGS.noiseSigma); // the rest is defaulted
  });

  it("clearStore wipes everything", () => {
    saveStore({ sessions: [newSession()], settings: DEFAULT_SETTINGS, activeId: null });
    clearStore();
    expect(loadStore().sessions).toEqual([]);
  });

  it("new sessions and messages get unique ids", () => {
    const ids = new Set(Array.from({ length: 500 }, () => uid()));
    expect(ids.size).toBe(500);
    expect(newSession().id).toMatch(/^s_/);
  });
});

describe("source security scans (the cardinal-rule pattern, applied to the console)", () => {
  function walk(dir: string): string[] {
    const { readdirSync, statSync } = require("node:fs") as typeof import("node:fs");
    const out: string[] = [];
    for (const name of readdirSync(dir)) {
      const full = path.join(dir, name);
      if (statSync(full).isDirectory()) out.push(...walk(full));
      else if (full.endsWith(".tsx") || full.endsWith(".ts")) out.push(full);
    }
    return out;
  }

  const files = () => walk(SRC);

  it("no dangerouslySetInnerHTML outside the one allow-listed constant", () => {
    // layout.tsx injects the module-level `themeInit` constant (hardcoded
    // string, no user data) to set the theme before first paint — the standard
    // Next.js anti-flash pattern. Any other usage, or any non-constant payload,
    // is a finding.
    for (const file of files()) {
      const text = readFileSync(file, "utf8");
      if (!text.includes("dangerouslySetInnerHTML")) continue;
      expect(file, "only src/app/layout.tsx may inject HTML").toBe(path.join(SRC, "app", "layout.tsx"));
      // the injected payload must be a plain identifier reference, not an expression
      expect(text).toMatch(/dangerouslySetInnerHTML=\{\{\s*__html:\s*themeInit\s*\}\}/);
      // and the constant must be a self-contained literal with no interpolation
      expect(text).toMatch(/const themeInit\s*=\s*`[^`]*`;/);
    }
  });

  it("no eval / new Function / document.write in the console sources", () => {
    for (const file of files()) {
      const text = readFileSync(file, "utf8");
      expect(text, `${file} must not use eval`).not.toMatch(/\beval\s*\(/);
      expect(text, `${file} must not use new Function`).not.toMatch(/new\s+Function\s*\(/);
      expect(text, `${file} must not use document.write`).not.toMatch(/document\s*\.\s*write\s*\(/);
    }
  });

  it("no network calls: the engine never leaves the browser (privacy by construction)", () => {
    for (const file of files()) {
      const text = readFileSync(file, "utf8");
      expect(text, `${file} must not fetch`).not.toMatch(/\bfetch\s*\(/);
      expect(text, `${file} must not use XMLHttpRequest`).not.toMatch(/XMLHttpRequest/);
      expect(text, `${file} must not send beacons`).not.toMatch(/sendBeacon/);
      expect(text, `${file} must not embed WebSocket`).not.toMatch(/WebSocket/);
    }
  });

  it("no hardcoded secrets or tokens in the console sources", () => {
    const secretLike = /(api[_-]?key|secret|password|token)\s*[:=]\s*["'][^"']{8,}["']/i;
    for (const file of files()) {
      const text = readFileSync(file, "utf8");
      expect(text, `${file} looks like it embeds a credential`).not.toMatch(secretLike);
    }
  });
});
