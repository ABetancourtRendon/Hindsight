// Plain-language answers. No math beyond a comparison. Keyword-matched.

export interface KbEntry {
  keys: string[];
  title: string;
  answer: string;
}

export const KB: KbEntry[] = [
  {
    keys: ["what is hindsight", "about hindsight", "who are you", "what are you", "what is this"],
    title: "What Hindsight is",
    answer:
      "Hindsight is a way to test whether a world model can answer 'what would have happened if we had done something else' — using what actually happened as a reference point.\n\nIn this Console, the world is a small boat on water with a hidden current pushing it. The model knows how the engine responds to commands, but the current is never shown to it. That is exactly the situation most real models are in: something in the world moves things, and the model cannot see it.\n\nYou can ask me to run a baseline, a counterfactual audit, the trust diagnostics, or a docking test — or just run the full audit and I will walk you through everything.",
  },
  {
    keys: ["counterfactual", "what-if", "what if", "what would have"],
    title: "What a counterfactual question is",
    answer:
      "A counterfactual question sounds like this: 'The boat pushed east and ended up near the buoy. Where would it have ended up if we had pushed north-east instead?'\n\nAnswering this well matters everywhere: a doctor asking 'what if we had started treatment a week earlier', a factory asking 'what if we had slowed the line', a trader asking 'what if we had sized the position differently'.\n\nThe trick Hindsight uses: you only get to see the outcome of the action that was actually taken. The correction compares the two actions through the model, anchored on the observed outcome. When the hidden disturbance adds up in the same way for both actions, most of the unknown washes out. The audit measures how much error is left.",
  },
  {
    keys: ["rho", "trust", "trustworthy", "safe to use", "residual"],
    title: "What rho (the trust number) tells you",
    answer:
      "rho answers one question: is it safe to reuse what actually happened as the anchor for what-if answers?\n\nThink of it as a ratio. The bottom of the ratio is the best error any model could achieve without ever looking at the observed outcome. The top of the ratio is the error you get when you lean on the observed outcome. If the ratio is well below 1, leaning on the outcome is the smarter move — that is the green light. Near or above 1, the shortcut is not buying you anything and could hurt.\n\nIn this Console: no motor fault keeps rho near 0 (green). Turn on the hidden motor fault in Settings and rho climbs — that is the tool honestly telling you the shortcut is unsafe for that world.",
  },
  {
    keys: ["shuffle", "cheating", "sanity", "leak"],
    title: "What the shuffle test proves",
    answer:
      "The shuffle test catches a model that fakes good what-if answers.\n\nHow it works: we deliberately pair each situation with the WRONG outcome — the outcome observed in a different, unrelated situation. If the method truly uses the observed outcome of its own situation, its accuracy must collapse under this wrong pairing. If the numbers stay good, the method was never really using the outcome — it was cheating (for example leaking answers from the situation itself).\n\nA clean result looks like: strong score with correct pairings, collapse with shuffled pairings. You will see both bars in the diagnostics card.",
  },
  {
    keys: ["baseline", "factual", "how wrong", "how bad"],
    title: "What the baseline measures",
    answer:
      "The baseline is the honest starting point: the plain world model, no tricks, asked to predict what actually happened in situations it has never seen.\n\nBecause the boat is pushed by a hidden current the model cannot see, it is wrong by a meaningful margin — the errors in the card are in pixels on the boat's camera view (the view is 224 px wide, so the whole square is 224 px across).\n\nEvery later card compares against this baseline: the question Hindsight answers is 'how much of this error can we remove without ever being told the current?'",
  },
  {
    keys: ["planning", "dock", "docking", "goal", "reach", "cem", "controller"],
    title: "What the docking test shows",
    answer:
      "The docking test turns what-if answers into decisions.\n\nEach situation gives the planner a goal berth. The planner searches for the push command that gets the boat closest to that berth. We compare two planners side by side: one trusts the plain model (which ignores the current), one uses the hindsight-corrected what-if answer (which anchors on what actually happened under a first, throwaway push).\n\nBoth plans are then executed in the true world — hidden current and all — and we measure how far the boat ended from the berth, plus how often it got within 5 px (a tight berth) or 10 px (an acceptable berth).",
  },
  {
    keys: ["pixel", "px", "unit", "distance", "measure"],
    title: "What the numbers mean (pixels)",
    answer:
      "Everything is measured in pixels of the boat's camera view. The view is a 224 px square.\n\n- 5 px: a tight docking tolerance.\n- 10 px: an acceptable docking tolerance.\n- 25 px: about the width of the whole harbour area you start in — very rough.\n\nFor scale: the default audit has the naive model off by roughly 20-30 px on average, and the corrected answers off by a few px.",
  },
  {
    keys: ["privacy", "data", "local", "telemetry", "secure", "security"],
    title: "Where your data goes",
    answer:
      "Your sessions and reports are stored only in this browser's local storage — the Console has no accounts, no tracking cookies, no analytics and no third-party scripts, so there is nothing to leak.\n\n- Results are computed inside your browser tab, which is why they appear instantly.\n- You can wipe everything in one click: use 'Clear all local data' in Settings, or see the Privacy page for the full list.",
  },
  {
    keys: ["install", "desktop", "pc", "app", "offline", "download"],
    title: "Installing on your PC",
    answer:
      "Two ways, both on the Install page:\n\n1. Install as a desktop app — open this site in Chrome or Edge, click the install icon in the address bar, and the Console becomes a standalone window that works offline.\n2. Run it from source — clone the project, run npm install and npm start, and it serves on your machine with no internet needed at all.",
  },
  {
    keys: ["verdict", "pass", "fail", "result", "meaning", "interpret"],
    title: "How to read the verdicts",
    answer:
      "Every check ends with a verdict banner:\n\n- GREEN (pass): the check met its bar — for example corrected answers under 5 px per axis, or accuracy collapsing under the shuffle test as it should.\n- AMBER (caution): usable, but with a caveat worth reading.\n- RED (fail): the shortcut is not safe in the configured world — usually because a hidden motor fault is on. The fix is not to ignore it; it is to model that fault too.\n\nVerdicts are computed from fixed bars, not vibes: the gate is 5 px per axis, the trust bar is rho below 1, the collapse bar is a drop of at least 0.5 in score under shuffling.",
  },
  {
    keys: ["limitation", "motor", "fault", "when does it break", "fail case"],
    title: "When the correction breaks",
    answer:
      "One hidden detail breaks the shortcut: a motor whose strength differs from what the model assumes (a multiplicative fault).\n\nWith the fault on, the hidden disturbance no longer adds up the same way for the real action and the imagined one, so the correction's anchor is biased. You will see it immediately: rho climbs toward 1, corrected errors grow, and verdicts flip to amber or red.\n\nThat is a feature, not a bug: the point of the diagnostics is to tell you exactly when you may and may not trust what-if answers in your own world.",
  },
  {
    keys: ["business", "why", "value", "use case", "who cares"],
    title: "Why anyone pays for this",
    answer:
      "Three concrete pitches:\n\n1. Pre-registered proof for regulated AI: a signed, reproducible audit showing a model's what-if answers are trustworthy — the artifact a hospital, bank or insurer can put in front of an auditor.\n2. Acceptance testing before deployment: run the audit on a vendor's world model in your own simulated environment before you sign.\n3. Model debugging: find out whether a simulator's hidden disturbance breaks your planner — before it breaks your robot, trial or plant.\n\nAll three are services that can start this quarter, because the audit is a report, not a platform migration.",
  },
];

export function answerQuestion(q: string): { title: string; answer: string } | null {
  const norm = q.toLowerCase();
  let best: { entry: KbEntry; score: number } | null = null;
  for (const entry of KB) {
    let score = 0;
    for (const k of entry.keys) {
      if (norm.includes(k)) score += k.length;
    }
    if (score > 0 && (!best || score > best.score)) best = { entry, score };
  }
  return best ? { title: best.entry.title, answer: best.entry.answer } : null;
}
