// Audit of session persistence: a poisoned localStorage entry must never steer
// a run into NaN territory. This file runs under jsdom (see vitest.config.ts).

// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from "vitest";
import { DEFAULT_CONFIG } from "@/lib/engine/boat";
import { clearStore, loadStore, sanitizeSettings, saveStore, settingsToConfig, DEFAULT_SETTINGS } from "@/lib/store";

beforeEach(() => {
  clearStore();
});

describe("sanitizeSettings (the corrupted-storage contract)", () => {
  it("passes a valid settings object through unchanged", () => {
    const valid = { currentStrength: 0.2, noiseSigma: 0.01, motorFault: true, episodes: 400, seed: 42, lockSeed: true };
    const out = sanitizeSettings(valid);
    expect(out).toEqual(valid);
  });

  it("replaces a NaN strength with the default instead of poisoning every run", () => {
    const out = sanitizeSettings({ ...DEFAULT_SETTINGS, currentStrength: NaN });
    expect(out.currentStrength).toBe(DEFAULT_SETTINGS.currentStrength);
  });

  it("replaces Infinity noise with the default", () => {
    const out = sanitizeSettings({ ...DEFAULT_SETTINGS, noiseSigma: Infinity });
    expect(out.noiseSigma).toBe(DEFAULT_SETTINGS.noiseSigma);
  });

  it("clamps out-of-range values into the production bands", () => {
    const out = sanitizeSettings({ currentStrength: 99, noiseSigma: -5, episodes: 100000, seed: -3, commandSpeed: 50 });
    expect(out.currentStrength).toBeLessThanOrEqual(0.25);
    expect(out.noiseSigma).toBeGreaterThanOrEqual(0);
    expect(out.episodes).toBeLessThanOrEqual(2000);
    expect(out.seed).toBeGreaterThanOrEqual(0);
    expect(out.commandSpeed).toBeLessThanOrEqual(0.4);
  });

  it("a string where a number belongs falls back to the default", () => {
    const out = sanitizeSettings({ ...DEFAULT_SETTINGS, episodes: "lots" as unknown as number, motorFault: "yes" as unknown as boolean });
    expect(out.episodes).toBe(DEFAULT_SETTINGS.episodes);
    expect(out.motorFault).toBe(false);
  });

  it("null or non-object input yields the defaults entirely", () => {
    expect(sanitizeSettings(null)).toEqual(DEFAULT_SETTINGS);
    expect(sanitizeSettings(undefined)).toEqual(DEFAULT_SETTINGS);
    expect(sanitizeSettings(42)).toEqual(DEFAULT_SETTINGS);
  });
});

describe("loadStore against a tampered localStorage", () => {
  it("corrupted JSON resets to a clean store", () => {
    window.localStorage.setItem("hindsight.console.v1", "{not json at all");
    const store = loadStore();
    expect(store.sessions).toEqual([]);
    expect(store.settings).toEqual(DEFAULT_SETTINGS);
  });

  it("a tampered numeric field is sanitized, not trusted", () => {
    window.localStorage.setItem(
      "hindsight.console.v1",
      JSON.stringify({ sessions: [], activeId: null, settings: { ...DEFAULT_SETTINGS, currentStrength: "attack" } }),
    );
    const store = loadStore();
    expect(store.settings.currentStrength).toBe(DEFAULT_SETTINGS.currentStrength);
  });

  it("a tampered boolean field is sanitized", () => {
    window.localStorage.setItem(
      "hindsight.console.v1",
      JSON.stringify({ sessions: [], activeId: null, settings: { ...DEFAULT_SETTINGS, lockSeed: 1 } }),
    );
    expect(loadStore().settings.lockSeed).toBe(false);
  });

  it("a roundtrip through saveStore preserves valid settings", () => {
    const shape = { sessions: [], activeId: null, settings: { ...DEFAULT_SETTINGS, episodes: 500 } };
    saveStore(shape);
    expect(loadStore().settings.episodes).toBe(500);
  });
});

describe("config derivation", () => {
  it("the motor fault widens the gain range the engine actually uses", () => {
    const clean = settingsToConfig({ ...DEFAULT_SETTINGS, motorFault: false });
    const faulted = settingsToConfig({ ...DEFAULT_SETTINGS, motorFault: true });
    expect(clean.gainLo).toBe(1);
    expect(faulted.gainLo).toBeLessThan(1);
    expect(faulted.gainHi).toBeGreaterThan(1);
    expect(faulted.margin).toBe(DEFAULT_CONFIG.margin);
  });
});
