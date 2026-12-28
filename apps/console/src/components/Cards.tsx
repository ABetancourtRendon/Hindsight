"use client";

// Rich result cards: metrics, comparison bars, gauge, scatter, episode map, verdict.

import type { EpisodeSample } from "@/lib/engine/planning";

export function Metric({ val, lab, sub, tone }: { val: string; lab: string; sub?: string; tone?: "good" | "warn" | "bad" | "text" | "accent" }) {
  const cls = tone ? `tone-${tone}` : "tone-text";
  return (
    <div className="metric">
      <div className={`m-val ${cls}`}>{val}</div>
      <div className="m-lab">{lab}</div>
      {sub ? <div className="m-sub">{sub}</div> : null}
    </div>
  );
}

export function MetricGrid({ children }: { children: React.ReactNode }) {
  return <div className="metric-grid">{children}</div>;
}

export function Card({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="card">
      <div className="card-title">{title}</div>
      {children}
    </div>
  );
}

export function BarCompare({
  rows,
  max,
  unit,
}: {
  rows: { label: string; value: number; color: string }[];
  max?: number;
  unit?: string;
}) {
  const rawMax = Math.max(...rows.map((r) => r.value)) * 1.08;
  const m = max ?? (rawMax > 0 ? rawMax : 1);
  return (
    <div className="bars">
      {rows.map((r) => (
        <div className="bar-row" key={r.label}>
          <div className="bar-label">{r.label}</div>
          <div className="bar-track">
            <div className="bar-fill" style={{ width: `${Math.min(100, (r.value / m) * 100)}%`, background: r.color }} />
          </div>
          <div className="bar-val">
            {r.value.toFixed(r.value >= 100 ? 0 : 1)}
            {unit ? ` ${unit}` : ""}
          </div>
        </div>
      ))}
    </div>
  );
}

export function Verdict({ pass, tone, title, children }: { pass?: boolean; tone: "pass" | "warn" | "fail"; title: string; children: React.ReactNode }) {
  void pass;
  return (
    <div className={`verdict v-${tone}`}>
      <span className="v-badge">{tone === "pass" ? "Pass" : tone === "warn" ? "Caution" : "Fail"}</span>
      <div className="v-body">
        <b>{title}</b> — {children}
      </div>
    </div>
  );
}

export function RawTable({ rows }: { rows: [string, string][] }) {
  return (
    <details className="raw-details">
      <summary>Show the exact numbers</summary>
      <table className="raw-table">
        <tbody>
          {rows.map(([k, v]) => (
            <tr key={k}>
              <th>{k}</th>
              <td>{v}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </details>
  );
}

export function ScatterCF({ points }: { points: { truthPx: number; naivePx: number; correctedPx: number }[] }) {
  const size = 260;
  const pts = points ?? [];
  const all = pts.flatMap((p) => [p.truthPx, p.naivePx, p.correctedPx]);
  const hi = Math.min(224, Math.max(10, ...all) * 1.05);
  const sx = (v: number) => 8 + (v / hi) * (size - 16);
  const diag: [number, number][] = [
    [sx(0), size - sx(0)],
    [sx(hi), size - sx(hi)],
  ];
  return (
    <div className="chart-box">
      <svg width="100%" viewBox={`0 0 ${size} ${size}`} role="img" aria-label="Estimated versus true x position">
        <line x1={diag[0][0]} y1={diag[0][1]} x2={diag[1][0]} y2={diag[1][1]} stroke="var(--dim)" strokeDasharray="4 4" strokeWidth="1" />
        {pts.map((p, i) => (
          <g key={i}>
            <circle cx={sx(p.naivePx)} cy={size - sx(p.truthPx)} r={2.6} fill="none" stroke="var(--dim)" strokeWidth="1.2" opacity={0.9} />
            <circle cx={sx(p.correctedPx)} cy={size - sx(p.truthPx)} r={2.2} fill="var(--text)" opacity={0.85} />
          </g>
        ))}
        <text x={10} y={14} fill="var(--faint)" fontSize="10">
          true position (px)
        </text>
        <text x={size - 100} y={size - 6} fill="var(--faint)" fontSize="10">
          estimate (px)
        </text>
      </svg>
      <div className="chart-caption">
        Each dot is one what-if question: hollow = plain model answer, solid = hindsight-corrected answer. Perfect answers sit on the dashed line.
      </div>
    </div>
  );
}

export function EpisodeMap({ sample }: { sample: EpisodeSample }) {
  const size = 260;
  const s = (v: number) => Math.max(6, Math.min(size - 6, v * size));
  const arrow = (from: [number, number], to: [number, number], color: string, dash?: string) => {
    const x1 = s(from[0]);
    const y1 = size - s(from[1]);
    const x2 = s(to[0]);
    const y2 = size - s(to[1]);
    const ang = Math.atan2(y2 - y1, x2 - x1);
    const head = 7;
    return (
      <g key={`${color}-${dash ?? "s"}`}>
        <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={color} strokeWidth="1.8" strokeDasharray={dash} />
        <path
          d={`M ${x2} ${y2} L ${x2 - head * Math.cos(ang - 0.45)} ${y2 - head * Math.sin(ang - 0.45)} L ${x2 - head * Math.cos(ang + 0.45)} ${y2 - head * Math.sin(ang + 0.45)} Z`}
          fill={color}
        />
      </g>
    );
  };
  return (
    <div className="chart-box">
      <svg width="100%" viewBox={`0 0 ${size} ${size}`} role="img" aria-label="One docking episode drawn on the harbour map">
        <defs>
          <linearGradient id="water" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="var(--panel-3)" />
            <stop offset="100%" stopColor="var(--panel-2)" />
          </linearGradient>
        </defs>
        <rect x="0" y="0" width={size} height={size} rx="10" fill="url(#water)" />
        <rect x={0} y={size * 0.4} width={size * 0.05} height={size * 0.2} fill="var(--border-strong)" />
        <circle cx={s(0.15)} cy={size - s(0.2)} r="4" fill="var(--faint)" />
        <circle cx={s(0.85)} cy={size - s(0.8)} r="4" fill="none" stroke="var(--faint)" strokeWidth="1.4" />
        <circle cx={s(0.2)} cy={size - s(0.85)} r="4" fill="var(--border-strong)" />
        {arrow(sample.start, sample.naiveEnd, "var(--faint)", "5 4")}
        {arrow(sample.start, sample.correctedEnd, "var(--text)")}
        <circle cx={s(sample.start[0])} cy={size - s(sample.start[1])} r="5" fill="var(--text)" />
        <g>
          <circle cx={s(sample.goal[0])} cy={size - s(sample.goal[1])} r="8" fill="none" stroke="var(--text)" strokeWidth="1.4" strokeDasharray="3 3" />
          <circle cx={s(sample.goal[0])} cy={size - s(sample.goal[1])} r="2.5" fill="var(--text)" />
        </g>
      </svg>
      <div className="chart-caption">
        One episode, drawn: solid dot = start, dashed circle = requested berth, thin dashed arrow = where the plain-model plan actually landed, solid arrow = where the hindsight plan landed.
      </div>
    </div>
  );
}
