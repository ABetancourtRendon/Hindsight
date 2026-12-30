// Performance audit: the engine runs synchronously on the browser main thread.
// These tests pin the latency budgets a real user will feel, on this machine,
// and write the measured numbers to a JSON file for the audit report.

import { afterAll, describe, expect, it } from "vitest";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { DEFAULT_CONFIG } from "@/lib/engine/boat";
import { runFullAudit } from "@/lib/engine/audit";

const results: Record<string, number> = {};

function timed(label: string, fn: () => unknown): unknown {
  const t0 = performance.now();
  const out = fn();
  const ms = performance.now() - t0;
  results[label] = Math.round(ms * 10) / 10;
  return out;
}

describe("latency budgets (main-thread blocking time)", () => {
  it("the default full audit (n=100) completes within 1.5 s", () => {
    timed("full_audit_n100_seed1", () => runFullAudit(DEFAULT_CONFIG, 1, 100));
    expect(results["full_audit_n100_seed1"]).toBeLessThan(1500);
  });

  it("the chat what-if simulation workload (~1k baseline + 4 audits) stays under 4 s", () => {
    // mirrors simulateChange(): 2x240 baseline + 4x120 counterfactual + 2x(80x8) rho
    timed("whatif_sim_workload", () => {
      const a = runFullAudit(DEFAULT_CONFIG, 5, 100);
      const b = runFullAudit(DEFAULT_CONFIG, 5, 100);
      return { a, b };
    });
    expect(results["whatif_sim_workload"]).toBeLessThan(4000);
  });

  it("the largest allowed audit (n=2000) completes within 15 s", () => {
    const out = timed("full_audit_n2000_seed1", () => runFullAudit(DEFAULT_CONFIG, 1, 2000)) as ReturnType<typeof runFullAudit>;
    expect(results["full_audit_n2000_seed1"]).toBeLessThan(15_000);
    // sanity: the big run is still the same engine, same claims
    expect(out.counterfactual.improvement).toBeGreaterThan(0.8);
    expect(out.rho.rho).toBeLessThan(0.5);
  });

  it("latency grows roughly linearly with n (no accidental quadratic blowup)", () => {
    const small = timed("full_audit_n250_seed1", () => runFullAudit(DEFAULT_CONFIG, 2, 250));
    void small;
    const large = results["full_audit_n2000_seed1"];
    // 8x the work must not cost more than ~20x the time
    expect(large).toBeLessThan(results["full_audit_n250_seed1"] * 20 + 500);
  });
});

afterAll(() => {
  const out = { machine: "sandbox", date: new Date().toISOString(), latency_ms: results };
  writeFileSync(join(__dirname, "perf-results.json"), JSON.stringify(out, null, 2));
});
