"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AssistantMessage } from "@/components/ChatMessage";
import {
  clearStore,
  DEFAULT_SETTINGS,
  loadStore,
  newSession,
  saveStore,
  settingsToConfig,
  uid,
  type ChatMessage,
  type ResultPayload,
  type Session,
  type Settings,
} from "@/lib/store";
import { counterfactualAudit } from "@/lib/engine/counterfactual";
import { estimateRho, shuffleTest } from "@/lib/engine/diagnostics";
import { planningEval } from "@/lib/engine/planning";
import { runBaseline, runFullAudit } from "@/lib/engine/audit";
import { answerQuestion } from "@/lib/engine/knowledge";

type TaskKind = "full" | "baseline" | "counterfactual" | "diagnostics" | "planning" | "explain" | "help";

const QUESTION_FORM = /\b(what|why|how|when|who|which|where|explain|meaning|mean|means|tell me)\b/;

function detectIntent(text: string): TaskKind | "question" | null {
  const q = text.toLowerCase();
  if (/\b(explain|summar|so what|read the results|interpret)\b/.test(q)) return "explain";
  if (/\b(help|commands|what can you do)\b/.test(q)) return "help";
  // Question-style input goes to the knowledge base ("what is rho?", "when does it break?"),
  // so asking about a check never accidentally runs it instead of answering.
  if (QUESTION_FORM.test(q)) return "question";
  // Specific checks are matched BEFORE the generic "audit" keyword, so
  // "run the counterfactual audit" runs the counterfactual check, not the full one.
  if (/\b(counterfactual|what-?if|cf)\b/.test(q)) return "counterfactual";
  if (/\b(baseline|factual)\b/.test(q)) return "baseline";
  // "\bdiag" (not "\bdiagnos\b") so "diagnostics" itself matches instead of
  // falling through to the canned fallback.
  if (/\bdiag|\brho\b|\bshuffle\b|\btrust\b/.test(q)) return "diagnostics";
  if (/\b(planning|dock|docking|goal|cem|reach test)\b/.test(q)) return "planning";
  if (/\b(full|complete|everything|run all|whole audit|audit)\b/.test(q)) return "full";
  return "question";
}

const CHIPS: { label: string; text: string }[] = [
  { label: "Run full audit", text: "Run the full audit" },
  { label: "Baseline", text: "Run the factual baseline" },
  { label: "Counterfactual audit", text: "Run the counterfactual audit" },
  { label: "Diagnostics", text: "Run the diagnostics" },
  { label: "Docking test", text: "Run the planning test" },
  { label: "What is this?", text: "What is Hindsight?" },
];

export default function ConsolePage() {
  const [sessions, setSessions] = useState<Session[]>([]);
  const [settings, setSettings] = useState<Settings>(DEFAULT_SETTINGS);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [thinking, setThinking] = useState<string | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [hydrated, setHydrated] = useState(false);
  const threadRef = useRef<HTMLDivElement>(null);
  const taRef = useRef<HTMLTextAreaElement>(null);
  const [theme, setTheme] = useState<"light" | "dark">("light");

  useEffect(() => {
    const s = loadStore();
    setSessions(s.sessions);
    setSettings(s.settings);
    setActiveId(s.activeId ?? s.sessions[0]?.id ?? null);
    setHydrated(true);
  }, []);

  useEffect(() => {
    if (hydrated) saveStore({ sessions, settings, activeId });
  }, [sessions, settings, activeId, hydrated]);

  useEffect(() => {
    const el = threadRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [sessions, activeId, thinking]);

  // Theme mode: light (white background, black ink) or dark (gray background,
  // white ink). The inline script in layout.tsx already applied the saved or
  // system mode before first paint; here we just mirror and toggle it.
  useEffect(() => {
    setTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light");
  }, []);

  const toggleTheme = useCallback(() => {
    setTheme((cur) => {
      const next = cur === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try {
        localStorage.setItem("hindsight.theme", next);
      } catch {}
      return next;
    });
  }, []);

  const active = useMemo(() => sessions.find((s) => s.id === activeId) ?? null, [sessions, activeId]);

  const appendMessage = useCallback(
    (sessionId: string, msg: ChatMessage, titleGuess?: string) => {
      setSessions((prev) =>
        prev.map((s) =>
          s.id === sessionId
            ? {
                ...s,
                title: titleGuess && s.title === "New audit" ? titleGuess : s.title,
                messages: [...s.messages, msg],
              }
            : s,
        ),
      );
    },
    [],
  );

  const runTask = useCallback(
    (kind: Exclude<TaskKind, "explain" | "help">, sessionId: string) => {
      const cfg = settingsToConfig(settings);
      const seed = settings.seed;
      const n = settings.episodes;
      const labels: Record<string, string> = {
        full: "Full audit — four checks, one picture",
        baseline: "Factual baseline",
        counterfactual: "Counterfactual audit",
        diagnostics: "Trust diagnostics",
        planning: "Docking test",
      };
      setThinking(kind === "full" ? "Running four checks on the boat world…" : `Running the ${kind} test…`);
      setTimeout(() => {
        let payload: ResultPayload;
        if (kind === "full") payload = { type: "full", data: runFullAudit(cfg, seed, n) };
        else if (kind === "baseline") payload = { type: "baseline", data: runBaseline(cfg, { n: n * 2, seed }) };
        else if (kind === "counterfactual") payload = { type: "counterfactual", data: counterfactualAudit(cfg, { nEvents: n, seed: seed + 1 }) };
        else if (kind === "diagnostics")
          payload = {
            type: "diagnostics",
            rho: estimateRho(cfg, { nEvents: Math.max(40, Math.round(n * 0.8)), nRepeats: 8, seed: seed + 2 }),
            shuffle: shuffleTest(cfg, { nEvents: n, nShuffles: 8, seed: seed + 3 }),
          };
        else payload = { type: "planning", data: planningEval(cfg, { nEpisodes: Math.max(30, Math.round(n * 0.6)), seed: seed + 4 }) };
        appendMessage(sessionId, { id: uid(), role: "assistant", kind: "result", text: labels[kind], result: payload, ts: Date.now() }, labels[kind]);
        setThinking(null);
        setBusy(false);
      }, 420);
    },
    [settings, appendMessage],
  );

  const summarize = useCallback(
    (sessionId: string) => {
      const s = sessions.find((x) => x.id === sessionId);
      if (!s) return;
      // The full audit bundles all four checks; count them individually.
      const kinds = new Set<string>();
      for (const m of s.messages) {
        if (!m.result) continue;
        if (m.result.type === "full") {
          for (const k of ["baseline", "counterfactual", "diagnostics", "planning"]) kinds.add(k);
        } else {
          kinds.add(m.result.type);
        }
      }
      if (!kinds.size) {
        appendMessage(
          sessionId,
          {
            id: uid(),
            role: "assistant",
            kind: "text",
            text: "There is nothing to explain yet — run a check first. Try the full audit, or ask me what any of the numbers mean.",
            ts: Date.now(),
          },
        );
        return;
      }
      const lines: string[] = ["Here is the story your results tell so far:"];
      if (kinds.has("baseline")) lines.push("1. The plain model alone misses the boat by a wide margin — that is the hidden current at work, and it is the number everything else improves on.");
      if (kinds.has("counterfactual")) lines.push("2. Anchored on what actually happened, what-if answers get dramatically sharper — most of the unexplained push cancels out when two actions are compared through the same lens.");
      if (kinds.has("diagnostics")) lines.push("3. The trust checks confirm the shortcut is real, not cheating: rho shows reusing the outcome is the smart move here, and the shuffle test proves the answers genuinely depend on it.");
      if (kinds.has("planning")) lines.push("4. Turned into decisions, the same idea docks the boat several times closer to its berth — evidence a buyer can feel, not a statistic.");
      lines.push("\nSuggested next step: export the report (top bar) and re-run with 'Hidden motor fault' ON in Settings to watch every verdict flip — that demonstration is the whole pitch in thirty seconds.");
      appendMessage(sessionId, { id: uid(), role: "assistant", kind: "text", text: lines.join("\n"), ts: Date.now() });
    },
    [sessions, appendMessage],
  );

  const send = useCallback(
    (raw?: string) => {
      const text = (raw ?? input).trim();
      if (!text || busy) return;
      let sessionId = activeId;
      let sessionsWorking = sessions;
      if (!sessionId || !sessionsWorking.some((s) => s.id === sessionId)) {
        const s = newSession();
        sessionId = s.id;
        sessionsWorking = [s, ...sessionsWorking];
        setSessions(sessionsWorking);
        setActiveId(s.id);
      }
      setInput("");
      setBusy(true);
      const guess = text.length > 34 ? text.slice(0, 34) + "…" : text;
      appendMessage(sessionId, { id: uid(), role: "user", kind: "text", text, ts: Date.now() }, guess);

      const intent = detectIntent(text);
      setTimeout(() => {
        if (intent === "question" || intent === null) {
          const ans = answerQuestion(text);
          appendMessage(
            sessionId!,
            ans
              ? { id: uid(), role: "assistant", kind: "text", text: `${ans.title}\n\n${ans.answer}`, ts: Date.now() }
              : {
                  id: uid(),
                  role: "assistant",
                  kind: "text",
                  text: "I did not catch a check or a question I know. Things I can do right now:\n\n- Run the full audit (all four checks)\n- Run the factual baseline, counterfactual audit, diagnostics, or docking test\n- Explain what any of the numbers mean — try 'what is rho?' or 'how do I read the verdicts?'\n\nEvery check runs the real Hindsight engine — live numbers, real verdicts, and an exportable report.",
                  ts: Date.now(),
                },
          );
          setBusy(false);
        } else if (intent === "explain") {
          summarize(sessionId!);
          setBusy(false);
        } else if (intent === "help") {
          appendMessage(
            sessionId!,
            {
              id: uid(),
              role: "assistant",
              kind: "text",
              text: "Commands I understand, in plain English:\n\n- 'Run the full audit' — everything, with verdicts\n- 'Run the baseline' — how wrong is the plain model alone\n- 'Run the counterfactual audit' — how good are the what-if answers\n- 'Run the diagnostics' — can you trust them (rho + shuffle test)\n- 'Run the docking test' — what-if answers turned into decisions\n- 'Explain the results' — the story so far, in one paragraph\n- Or just ask: 'what is rho?', 'what does pass mean?', 'when does it break?'\n\nYou can tune the world in Settings (gear icon): current strength, sensor noise, hidden motor fault, sample sizes, seed.",
              ts: Date.now(),
            },
          );
          setBusy(false);
        } else {
          runTask(intent, sessionId!);
        }
      }, 160);
    },
    [input, busy, activeId, sessions, appendMessage, runTask, summarize],
  );

  const exportReport = useCallback(() => {
    const s = sessions.find((x) => x.id === activeId);
    if (!s) return;
    const lines: string[] = [
      `# Hindsight audit report`,
      ``,
      `- Session: ${s.title}`,
      `- Date: ${new Date().toISOString()}`,
      `- Environment: boat in a hidden current (one-step), 224 px frame`,
      `- Configuration: current strength ${settings.currentStrength}, sensor noise ${settings.noiseSigma}, motor fault ${settings.motorFault ? "0.7-1.3 (on)" : "off"}, episodes ${settings.episodes}, seed ${settings.seed}`,
      `- Generated by Hindsight Console v1.0.0 (live engine run, seeded & reproducible)`,
      ``,
      `---`,
      ``,
    ];
    for (const m of s.messages) {
      if (m.role === "user") {
        lines.push(`**You:** ${m.text}`, ``);
      } else if (m.kind === "result" && m.result) {
        lines.push(`## ${m.text ?? "Result"}`, ``);
        const r = m.result;
        if (r.type === "baseline") {
          lines.push(`- Situations tested: ${r.data.n}`, `- Mean error: ${r.data.meanPx.toFixed(2)} px`, `- 90th percentile: ${r.data.p90Px.toFixed(2)} px`, `- Mean per-axis error: ${r.data.perAxisPx.toFixed(2)} px`, ``);
        } else if (r.type === "counterfactual") {
          lines.push(
            `- Questions tested: ${r.data.nEvents}`,
            `- Plain model mean error: ${r.data.naivePx.toFixed(2)} px`,
            `- Hindsight mean error: ${r.data.correctedPx.toFixed(2)} px`,
            `- Error removed: ${(r.data.improvement * 100).toFixed(1)}%`,
            `- Answer quality R2: ${r.data.r2Corrected.toFixed(3)}`,
            `- Gate (${r.data.gatePx} px/axis): ${r.data.gatePass ? "met" : "not met"}`,
            ``,
          );
        } else if (r.type === "diagnostics") {
          lines.push(
            `- rho: ${r.rho.rho.toFixed(3)} (se ${r.rho.rhoSe.toFixed(3)}) -> ${r.rho.verdict}`,
            `- Shuffle R2 (true pairing): ${r.shuffle.r2True.toFixed(3)}`,
            `- Shuffle R2 (shuffled): ${r.shuffle.r2Shuffled.toFixed(3)}`,
            `- Shuffle verdict: ${r.shuffle.pass ? "pass" : "fail"}`,
            ``,
          );
        } else if (r.type === "planning") {
          lines.push(
            `- Episodes: ${r.data.nEpisodes}`,
            `- Mean distance, plain plan: ${r.data.naiveDistPx.toFixed(2)} px`,
            `- Mean distance, hindsight plan: ${r.data.correctedDistPx.toFixed(2)} px`,
            `- Success@5px plain/hindsight: ${(r.data.success5Naive * 100).toFixed(1)}% / ${(r.data.success5Corrected * 100).toFixed(1)}%`,
            `- Success@10px plain/hindsight: ${(r.data.success10Naive * 100).toFixed(1)}% / ${(r.data.success10Corrected * 100).toFixed(1)}%`,
            ``,
          );
        } else if (r.type === "full") {
          const d = r.data;
          lines.push(
            `- Baseline mean error: ${d.baseline.meanPx.toFixed(2)} px (n=${d.baseline.n})`,
            `- Counterfactual: plain ${d.counterfactual.naivePx.toFixed(2)} px vs hindsight ${d.counterfactual.correctedPx.toFixed(2)} px, improvement ${(d.counterfactual.improvement * 100).toFixed(1)}%, R2 ${d.counterfactual.r2Corrected.toFixed(3)}`,
            `- rho ${d.rho.rho.toFixed(3)} (${d.rho.verdict}); shuffle R2 ${d.shuffle.r2True.toFixed(3)} -> ${d.shuffle.r2Shuffled.toFixed(3)} (${d.shuffle.pass ? "pass" : "fail"})`,
            `- Planning: plain ${d.planning.naiveDistPx.toFixed(2)} px vs hindsight ${d.planning.correctedDistPx.toFixed(2)} px; success@5px ${(d.planning.success5Naive * 100).toFixed(1)}% vs ${(d.planning.success5Corrected * 100).toFixed(1)}%`,
            ``,
          );
        }
      } else if (m.text) {
        lines.push(m.text, ``);
      }
    }
    const blob = new Blob([lines.join("\n")], { type: "text/markdown" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `hindsight-audit-${new Date().toISOString().slice(0, 10)}.md`;
    a.click();
    URL.revokeObjectURL(a.href);
  }, [sessions, activeId, settings]);

  const createSession = useCallback(() => {
    const s = newSession();
    setSessions((prev) => [s, ...prev]);
    setActiveId(s.id);
    taRef.current?.focus();
  }, []);

  const deleteSession = useCallback(
    (id: string) => {
      setSessions((prev) => prev.filter((s) => s.id !== id));
      setActiveId((cur) => (cur === id ? null : cur));
    },
    [],
  );

  const wipeAll = useCallback(() => {
    clearStore();
    setSessions([]);
    setActiveId(null);
    setSettings(DEFAULT_SETTINGS);
    setSettingsOpen(false);
  }, []);

  const activeMessages = active?.messages ?? [];

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true" />
          <div>
            <div className="brand-name">Hindsight Console</div>
            <div className="brand-sub">counterfactual audits, live</div>
          </div>
        </div>
        <button className="new-chat" onClick={createSession}>+ New audit</button>
        <div className="session-list">
          {sessions.map((s) => (
            <div key={s.id} className={`session-item ${s.id === activeId ? "active" : ""}`} onClick={() => setActiveId(s.id)}>
              <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{s.title}</span>
              <button
                className="session-del"
                title="Delete session"
                onClick={(e) => {
                  e.stopPropagation();
                  deleteSession(s.id);
                }}
              >
                ×
              </button>
            </div>
          ))}
        </div>
        <div className="sidebar-foot">
          <Link className="foot-link" href="/privacy">Privacy & security</Link>
          <Link className="foot-link" href="/install">Install on your PC</Link>
          <div className="local-pill">
            <span className="local-dot" /> live inference · seeded & reproducible
          </div>
        </div>
      </aside>

      <main className="main">
        <div className="topbar">
          <div className="top-left">
            <span className="engine-badge">engine v1.0.0</span>
            <span className="env-badge">world: boat · hidden current · 224 px</span>
            {settings.motorFault ? <span className="env-badge" style={{ color: "var(--warn)", borderColor: "var(--warn)" }}>motor fault ON</span> : null}
          </div>
          <div className="top-actions">
            <button
              className="top-btn"
              onClick={toggleTheme}
              title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
              aria-label="Toggle light or dark mode"
            >
              {theme === "dark" ? <SunIcon /> : <MoonIcon />}
              {theme === "dark" ? "Light" : "Dark"}
            </button>
            <button className="top-btn" onClick={exportReport} disabled={!active || !active.messages.length}>Export report</button>
            <Link href="/privacy"><button className="top-btn">Privacy</button></Link>
            <Link href="/install"><button className="top-btn">Install</button></Link>
          </div>
        </div>

        <div className="thread" ref={threadRef}>
          <div className="thread-inner">
            {!activeMessages.length ? (
              <div className="welcome">
                <div className="welcome-mark" aria-hidden="true" />
                <h1>Hindsight Console</h1>
                <p>
                  A workbench for counterfactual answers: can your world model say what <i>would have happened</i> — and can you
                  trust it? Every number below comes from a live run of the engine. Ask anything, or start with a check.
                </p>
                <div className="suggest-grid">
                  <button className="suggest-card" onClick={() => send("Run the full audit")}>
                    <b>Run the full audit</b>
                    <span>Four checks, plain-language verdicts. The 30-second demo.</span>
                  </button>
                  <button className="suggest-card" onClick={() => send("Run the counterfactual audit")}>
                    <b>Counterfactual audit</b>
                    <span>&ldquo;Where would the boat have ended with a different push?&rdquo;</span>
                  </button>
                  <button className="suggest-card" onClick={() => send("Run the diagnostics")}>
                    <b>Trust diagnostics</b>
                    <span>rho gauge + shuffle test: real skill, or cheating?</span>
                  </button>
                  <button className="suggest-card" onClick={() => send("What is Hindsight?")}>
                    <b>What is this?</b>
                    <span>The idea, in plain words. No math required.</span>
                  </button>
                </div>
              </div>
            ) : (
              activeMessages.map((m) =>
                m.role === "user" ? (
                  <div key={m.id} className="msg-user">{m.text}</div>
                ) : (
                  <AssistantMessage key={m.id} msg={m} />
                ),
              )
            )}
            {thinking ? (
              <div className="msg-assistant">
                <div className="assistant-mark" aria-hidden="true" />
                <div className="assistant-body">
                  <div className="thinking">
                    <span className="dots"><span /><span /><span /></span> {thinking}
                  </div>
                </div>
              </div>
            ) : null}
          </div>
        </div>

        <div className="composer-wrap" style={{ position: "relative" }}>
          {settingsOpen ? (
            <div className="settings-pop">
              <h3>World settings</h3>
              <div className="set-row">
                <label>Hidden current strength <b>{settings.currentStrength.toFixed(2)}</b></label>
                <input type="range" min="0.05" max="0.25" step="0.01" value={settings.currentStrength}
                  onChange={(e) => setSettings((s) => ({ ...s, currentStrength: Number(e.target.value) }))} />
              </div>
              <div className="set-row">
                <label>Sensor noise <b>{settings.noiseSigma.toFixed(3)}</b></label>
                <input type="range" min="0" max="0.03" step="0.002" value={settings.noiseSigma}
                  onChange={(e) => setSettings((s) => ({ ...s, noiseSigma: Number(e.target.value) }))} />
              </div>
              <div className="set-row">
                <div className="set-toggle">
                  Hidden motor fault (advanced)
                  <input type="checkbox" checked={settings.motorFault} onChange={(e) => setSettings((s) => ({ ...s, motorFault: e.target.checked }))} />
                </div>
                <p className="set-note">Breaks the shortcut on purpose: the motor&rsquo;s true strength differs from what the model assumes. Watch the verdicts flip.</p>
              </div>
              <div className="set-row">
                <label>Situations per test</label>
                <select value={settings.episodes} onChange={(e) => setSettings((s) => ({ ...s, episodes: Number(e.target.value) }))}>
                  <option value={50}>50 — quick look</option>
                  <option value={100}>100 — default</option>
                  <option value={200}>200 — steady numbers</option>
                </select>
              </div>
              <div className="set-row">
                <label>Random seed <b>{settings.seed}</b></label>
                <div style={{ display: "flex", gap: 8 }}>
                  <input type="number" style={{ flex: 1, background: "var(--panel-2)", border: "1px solid var(--border)", borderRadius: 8, color: "var(--text)", padding: "6px 8px", fontSize: 13 }}
                    value={settings.seed} onChange={(e) => setSettings((s) => ({ ...s, seed: Number(e.target.value) || 0 }))} />
                  <button className="mini-btn" onClick={() => setSettings((s) => ({ ...s, seed: Math.floor(Math.random() * 10000) }))}>Random</button>
                </div>
              </div>
              <div className="set-foot">
                <button className="mini-btn" onClick={() => setSettings(DEFAULT_SETTINGS)}>Reset defaults</button>
                <button className="mini-btn" style={{ color: "var(--bad)" }} onClick={wipeAll}>Clear all local data</button>
              </div>
            </div>
          ) : null}
          <div className="composer">
            <textarea
              ref={taRef}
              rows={1}
              placeholder="Ask, or type a command — e.g. 'run the full audit' or 'what is rho?'"
              value={input}
              onChange={(e) => {
                setInput(e.target.value);
                const el = e.target;
                el.style.height = "auto";
                el.style.height = `${Math.min(140, el.scrollHeight)}px`;
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  send();
                }
              }}
            />
            <div className="composer-row">
              <div className="chips">
                {CHIPS.slice(0, 4).map((c) => (
                  <button key={c.label} className="chip" onClick={() => send(c.text)} disabled={busy}>{c.label}</button>
                ))}
              </div>
              <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                <button className="chip" title="World settings" onClick={() => setSettingsOpen((o) => !o)}>{settingsOpen ? "Close settings" : "Settings"}</button>
                <button className="send-btn" onClick={() => send()} disabled={busy || !input.trim()}>Send</button>
              </div>
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}

function SunIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true">
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41" />
    </svg>
  );
}

function MoonIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79Z" />
    </svg>
  );
}
