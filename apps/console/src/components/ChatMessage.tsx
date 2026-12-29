"use client";

// Renders one chat message: plain text or a rich result with narrative + cards + verdict.
// Text messages type out live; every message can carry provenance (seed · sample · runtime)
// and tappable follow-up chips.

import { useEffect, useId, useState } from "react";
import type { ChatMessage } from "@/lib/store";
import type { BaselineResult, CounterfactualResult, FullAudit, PlanningResult, RhoResult, ShuffleResult } from "@/lib/engine/audit";
import { BarCompare, Card, EpisodeMap, Metric, MetricGrid, RawTable, ScatterCF, Verdict } from "./Cards";

// Monochrome palette: all chart ink comes from CSS variables in globals.css,
// so charts invert cleanly between light and dark mode.
const BAR_PLAIN = "var(--bar-plain)";
const BAR_GOOD = "var(--bar-good)";

export function ResultView({ payload }: { payload: NonNullable<ChatMessage["result"]> }) {
  if (payload.type === "baseline") return <BaselineView data={payload.data} />;
  if (payload.type === "counterfactual") return <CounterfactualView data={payload.data} />;
  if (payload.type === "diagnostics") return <DiagnosticsView rho={payload.rho} shuffle={payload.shuffle} />;
  if (payload.type === "planning") return <PlanningView data={payload.data} />;
  return <FullAuditView data={payload.data} />;
}

function BaselineView({ data }: { data: BaselineResult }) {
  const tone = data.meanPx > 30 ? "bad" : data.meanPx > 15 ? "warn" : "text";
  return (
    <>
      <Card title="Baseline — how wrong is the plain model on its own">
        <MetricGrid>
          <Metric val={`${data.meanPx.toFixed(1)} px`} lab="average miss" sub={`across ${data.n} unseen situations`} tone={tone as never} />
          <Metric val={`${data.p90Px.toFixed(1)} px`} lab="worst 10% miss" sub="the bad days" />
          <Metric val={`${data.perAxisPx.toFixed(1)} px`} lab="average miss per axis" />
        </MetricGrid>
        <RawTable
          rows={[
            ["Situations tested", String(data.n)],
            ["Mean error (px)", data.meanPx.toFixed(2)],
            ["90th percentile (px)", data.p90Px.toFixed(2)],
            ["Mean per-axis error (px)", data.perAxisPx.toFixed(2)],
          ]}
        />
      </Card>
      <Verdict tone={data.meanPx > 15 ? "warn" : "pass"} title="Reading">
        This is the honest starting point: the model alone misses the boat by about <b>{data.meanPx.toFixed(0)} px</b> on average,
        because a hidden current pushes it and the model is never told about it. Everything Hindsight does next is about
        shrinking this number without ever being shown the current.
      </Verdict>
    </>
  );
}

function CounterfactualView({ data }: { data: CounterfactualResult }) {
  const tone = data.gatePass && data.improvement > 0.5 ? "pass" : data.improvement > 0.2 ? "warn" : "fail";
  return (
    <>
      <Card title="Counterfactual audit — 'where would the boat have ended with a different push?'">
        <MetricGrid>
          <Metric val={`${data.naivePx.toFixed(1)} px`} lab="plain model answer" sub="average miss" tone="bad" />
          <Metric val={`${data.correctedPx.toFixed(1)} px`} lab="hindsight answer" sub="average miss" tone={data.correctedPx < 8 ? "good" : "warn"} />
          <Metric val={`${(data.improvement * 100).toFixed(0)}%`} lab="error removed" tone={data.improvement > 0.5 ? "good" : "warn"} />
          <Metric val={data.r2Corrected.toFixed(3)} lab="answer quality (R2)" sub="1.0 = perfect" tone={data.r2Corrected > 0.9 ? "good" : "warn"} />
        </MetricGrid>
        <div style={{ marginTop: 12 }}>
          <BarCompare
            unit="px"
            max={Math.max(data.naivePx, data.correctedPx) * 1.15}
            rows={[
              { label: "Plain model", value: data.naivePx, color: BAR_PLAIN },
              { label: "Hindsight-corrected", value: data.correctedPx, color: BAR_GOOD },
            ]}
          />
        </div>
        <div style={{ marginTop: 12 }}>
          <ScatterCF points={data.scatter} />
        </div>
        <RawTable
          rows={[
            ["What-if questions tested", String(data.nEvents)],
            ["Plain model mean error (px)", data.naivePx.toFixed(2)],
            ["Hindsight mean error (px)", data.correctedPx.toFixed(2)],
            ["Hindsight 90th pct (px)", data.correctedP90Px.toFixed(2)],
            ["Hindsight per-axis error (px)", data.correctedPerAxisPx.toFixed(2)],
            ["Plain model within 10 px", `${(data.success10Naive * 100).toFixed(1)}%`],
            ["Hindsight within 10 px", `${(data.success10Corrected * 100).toFixed(1)}%`],
            ["Gate", `${data.gatePx} px per axis: ${data.gatePass ? "met" : "not met"}`],
          ]}
        />
      </Card>
      <Verdict tone={tone} title="Verdict">
        {data.gatePass && data.improvement > 0.5 ? (
          <>
            The correction answers what-if questions <b>{(data.improvement * 100).toFixed(0)}% more accurately</b> than the plain
            model, at <b>{data.correctedPerAxisPx.toFixed(1)} px per axis</b> — inside the {data.gatePx} px gate. This is the
            product-grade result: trustworthy what-if answers without knowing the disturbance.
          </>
        ) : data.improvement > 0.2 ? (
          <>
            The correction helps ({(data.improvement * 100).toFixed(0)}% of the error removed) but the per-axis error
            ({data.correctedPerAxisPx.toFixed(1)} px) is close to or beyond the {data.gatePx} px gate. Check sensor noise and the
            hidden motor fault in Settings — that is usually what eats the margin.
          </>
        ) : (
          <>
            The correction is not buying much here ({(data.improvement * 100).toFixed(0)}% improvement). Most likely a hidden
            motor fault is on: the shortcut needs disturbances that add up the same way for both actions. See the diagnostics.
          </>
        )}
      </Verdict>
    </>
  );
}

function DiagnosticsView({ rho, shuffle }: { rho: RhoResult; shuffle: ShuffleResult }) {
  const hatchId = useId().replace(/:/g, "");
  const rhoTone = rho.verdict === "strong" || rho.verdict === "ok" ? "pass" : rho.verdict === "risky" ? "warn" : "fail";
  const gaugeMax = Math.max(1.2, rho.rho * 1.1);
  const gx = (v: number) => 20 + (Math.min(v, gaugeMax) / gaugeMax) * 220;
  return (
    <>
      <Card title="Diagnostics — can you trust the what-if answers here?">
        <div className="chart-box" style={{ marginBottom: 12 }}>
          <svg width="100%" viewBox="0 0 260 74" role="img" aria-label="Trust gauge for rho">
            <defs>
              <pattern id={`${hatchId}-hatch`} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                <line x1="0" y1="0" x2="0" y2="6" stroke="var(--dim)" strokeWidth="1.6" opacity="0.55" />
              </pattern>
            </defs>
            <rect x={gx(0)} y="18" width={gx(1) - gx(0)} height="14" rx="4" fill="var(--panel-3)" />
            <rect x={gx(1)} y="18" width={gx(gaugeMax) - gx(1)} height="14" rx="4" fill={`url(#${hatchId}-hatch)`} />
            <line x1={gx(1)} y1="14" x2={gx(1)} y2="36" stroke="var(--text)" strokeWidth="1.5" />
            <circle cx={gx(rho.rho)} cy="25" r="7" fill="var(--text)" stroke="var(--bg)" strokeWidth="2" />
            <text x={gx(0)} y="60" fill="var(--faint)" fontSize="10">0 — fully trustworthy</text>
            <text x={gx(1) + 4} y="60" fill="var(--faint)" fontSize="10">1 — not safe</text>
            <text x={Math.min(200, gx(rho.rho) + 10)} y="29" fill="var(--text)" fontSize="11" fontFamily="var(--mono)">
              rho {rho.rho.toFixed(2)}
            </text>
          </svg>
          <div className="chart-caption">
            The trust gauge: how much leaning on the observed outcome actually buys you, compared to the best answer that never
            looks at it. Left of the marker line = safe to use.
          </div>
        </div>
        <div style={{ marginBottom: 12 }}>
          <BarCompare
            unit="px"
            max={Math.max(shuffle.naivePx, shuffle.correctedPx) * 1.15}
            rows={[
              { label: "Plain model", value: shuffle.naivePx, color: BAR_PLAIN },
              { label: "Hindsight (true pairing)", value: shuffle.correctedPx, color: BAR_GOOD },
            ]}
          />
        </div>
        <MetricGrid>
          <Metric val={shuffle.r2True.toFixed(3)} lab="answer quality, correct pairing" sub="should stay high" tone={shuffle.r2True >= 0.8 ? "good" : "warn"} />
          <Metric val={shuffle.r2Shuffled === undefined ? "—" : shuffle.r2Shuffled.toFixed(3)} lab="answer quality, shuffled" sub="must collapse" tone={shuffle.r2Shuffled < 0.3 ? "good" : "bad"} />
        </MetricGrid>
        <RawTable
          rows={[
            ["rho", `${rho.rho.toFixed(3)} (± ${rho.rhoSe.toFixed(3)})`],
            ["rho sample size", `${rho.nEvents} situations × ${rho.nRepeats} disturbance draws`],
            ["Shuffle score, correct pairing", shuffle.r2True.toFixed(3)],
            ["Shuffle score, wrong pairing", shuffle.r2Shuffled.toFixed(3)],
            ["Shuffled situations", String(shuffle.nEvents)],
            ["Gate (5 px per axis)", `${shuffle.correctedPerAxisPx.toFixed(2)} px: ${shuffle.correctedPerAxisPx <= 5 ? "met" : "not met"}`],
          ]}
        />
      </Card>
      <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        <Verdict tone={rhoTone} title="Trust check (rho)">
          {rhoTone === "pass"
            ? "The shortcut is safe in this world: leaning on the observed outcome beats anything that ignores it, with room to spare. Clear to use what-if answers."
            : rhoTone === "warn"
              ? "Usable but thin: the shortcut still helps, yet the margin is small. Treat what-if answers as directionally right, not exact."
              : "Not safe here: something in this world (usually a hidden motor fault) breaks the shortcut. Fix the fault model before trusting what-if answers."}
        </Verdict>
        <Verdict tone={shuffle.pass ? "pass" : "fail"} title="Anti-cheating check (shuffle test)">
          {shuffle.pass
            ? "With correct pairings the answers stay strong; with deliberately wrong pairings they collapse. The correction genuinely uses the observed outcome — it is not faking it."
            : "The answers did not collapse enough under wrong pairings. That is the classic signature of a method that is not really using the outcome. Do not ship this configuration."}
        </Verdict>
      </div>
    </>
  );
}

function PlanningView({ data }: { data: PlanningResult }) {
  const tone = data.improvement > 0.3 && data.success10Corrected >= 0.5 ? "pass" : data.improvement > 0.1 ? "warn" : "fail";
  return (
    <>
      <Card title="Docking test — what-if answers turned into decisions">
        <MetricGrid>
          <Metric val={`${data.naiveDistPx.toFixed(1)} px`} lab="plain-model plan" sub="distance to berth" tone="bad" />
          <Metric val={`${data.correctedDistPx.toFixed(1)} px`} lab="hindsight plan" sub="distance to berth" tone={data.correctedDistPx < 10 ? "good" : "warn"} />
          <Metric val={`${(data.improvement * 100).toFixed(0)}%`} lab="closer to berth" tone={data.improvement > 0.3 ? "good" : "warn"} />
        </MetricGrid>
        <div style={{ marginTop: 12, display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
          <div>
            <div className="chart-caption" style={{ marginBottom: 8, marginTop: 0 }}>Docking success rate</div>
            <BarCompare
              unit="%"
              max={100}
              rows={[
                { label: "Within 10 px — plain", value: data.success10Naive * 100, color: BAR_PLAIN },
                { label: "Within 10 px — hindsight", value: data.success10Corrected * 100, color: BAR_GOOD },
                { label: "Within 5 px — plain", value: data.success5Naive * 100, color: BAR_PLAIN },
                { label: "Within 5 px — hindsight", value: data.success5Corrected * 100, color: BAR_GOOD },
              ]}
            />
          </div>
          <EpisodeMap sample={data.sample} />
        </div>
        <RawTable
          rows={[
            ["Episodes", String(data.nEpisodes)],
            ["Mean distance, plain plan (px)", data.naiveDistPx.toFixed(2)],
            ["Mean distance, hindsight plan (px)", data.correctedDistPx.toFixed(2)],
            ["Success within 5 px, plain / hindsight", `${(data.success5Naive * 100).toFixed(1)}% / ${(data.success5Corrected * 100).toFixed(1)}%`],
            ["Success within 10 px, plain / hindsight", `${(data.success10Naive * 100).toFixed(1)}% / ${(data.success10Corrected * 100).toFixed(1)}%`],
          ]}
        />
      </Card>
      <Verdict tone={tone} title="Verdict">
        {tone === "pass" ? (
          <>
            The hindsight plan docks <b>{(data.improvement * 100).toFixed(0)}% closer</b> and succeeds far more often
            ({(data.success5Corrected * 100).toFixed(0)}% within the tight 5 px berth vs {(data.success5Naive * 100).toFixed(0)}%).
            Same boat, same hidden current — the only difference is anchoring the plan on what actually happened.
          </>
        ) : tone === "warn" ? (
          <>
            The hindsight plan helps ({(data.improvement * 100).toFixed(0)}% closer) but does not dominate. Check the trust
            diagnostics: a noisy or fault-ridden world blunts the advantage.
          </>
        ) : (
          <>
            No meaningful gain in this configuration — usually a hidden motor fault is distorting the anchor. Run the
            diagnostics with the fault off to confirm.
          </>
        )}
      </Verdict>
    </>
  );
}

function FullAuditView({ data }: { data: FullAudit }) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <BaselineView data={data.baseline} />
      <CounterfactualView data={data.counterfactual} />
      <DiagnosticsView rho={data.rho} shuffle={data.shuffle} />
      <PlanningView data={data.planning} />
      <Verdict tone="pass" title="Audit complete">
        Configuration: current strength <b>{data.config.currentSpeed.toFixed(2)}</b>, sensor noise {" "}
        <b>{data.config.noiseSigma.toFixed(3)}</b>, motor fault <b>{data.config.gainLo === 1 ? "off" : `on (${data.config.gainLo}–${data.config.gainHi})`}</b>, seed{" "}
        <b>{data.seed}</b>. Every number above was computed live by the engine — re-run with the same seed to reproduce it exactly. Export
        the report from the top bar to share or archive it.
      </Verdict>
    </div>
  );
}

// --- rich text & liveness ---------------------------------------------

/** Minimal **bold** renderer with real line breaks. */
function renderRich(text: string) {
  return text.split("\n").map((line, li) => (
    <span key={li}>
      {li > 0 ? <br /> : null}
      {line.split(/(\*\*[^*]+\*\*)/g).map((part, pi) =>
        part.startsWith("**") && part.endsWith("**") && part.length > 4 ? (
          <b key={pi}>{part.slice(2, -2)}</b>
        ) : (
          <span key={pi}>{part}</span>
        ),
      )}
    </span>
  ));
}

/** Types fresh assistant text out character by character; old messages render instantly. */
function TypedText({ text, live }: { text: string; live: boolean }) {
  const [shown, setShown] = useState(live ? 0 : text.length);
  useEffect(() => {
    if (!live) return;
    let i = 0;
    const chunk = Math.max(3, Math.ceil(text.length / 80));
    const t = window.setInterval(() => {
      i = Math.min(text.length, i + chunk);
      setShown(i);
      if (i >= text.length) window.clearInterval(t);
    }, 16);
    return () => window.clearInterval(t);
  }, [text, live]);
  const visible = live ? text.slice(0, shown) : text;
  return (
    <div className="assistant-text">
      {renderRich(visible)}
      {live && shown < text.length ? <span className="type-caret" aria-hidden="true" /> : null}
    </div>
  );
}

/** Provenance line: proof that a real computation produced this message. */
function RunMetaLine({ meta, kind }: { meta: NonNullable<ChatMessage["meta"]>; kind: "text" | "result" }) {
  const bits: string[] = [];
  if (meta.seed != null) bits.push(`seed ${meta.seed.toLocaleString("en-US")}`);
  if (meta.n != null) bits.push(kind === "result" ? `sample ${meta.n.toLocaleString("en-US")}` : `~${meta.n.toLocaleString("en-US")} simulations`);
  if (meta.ms != null) bits.push(`${Math.round(meta.ms)} ms`);
  if (!bits.length) return null;
  return <div className="run-meta">{bits.join(" · ")} · computed live in your browser</div>;
}

export function AssistantMessage({ msg, onChip }: { msg: ChatMessage; onChip?: (text: string) => void }) {
  const fresh = Date.now() - msg.ts < 6000;
  return (
    <div className="msg-assistant">
      <div className="assistant-mark" aria-hidden="true" />
      <div className="assistant-body">
        {msg.text ? (
          msg.kind === "text" ? (
            <TypedText text={msg.text} live={fresh} />
          ) : (
            <div className="assistant-title">{msg.text}</div>
          )
        ) : null}
        {msg.result ? <ResultView payload={msg.result} /> : null}
        {msg.meta ? <RunMetaLine meta={msg.meta} kind={msg.kind} /> : null}
        {msg.chips?.length && onChip ? (
          <div className="reply-chips">
            {msg.chips.map((c) => (
              <button key={c} className="chip" onClick={() => onChip(c)}>
                {c}
              </button>
            ))}
          </div>
        ) : null}
      </div>
    </div>
  );
}
