import Link from "next/link";

export const metadata = {
  title: "Privacy & security — Hindsight Console",
};

export default function PrivacyPage() {
  return (
    <div className="page">
      <Link className="back-link" href="/">← Back to the Console</Link>
      <h1>Privacy &amp; security</h1>
      <p className="lead">
        The Console is local-first by construction — that is not a policy promise, it is the architecture. This page states
        exactly what happens to your data, in plain language.
      </p>

      <h2>What leaves your device</h2>
      <p><b>Nothing.</b> The audit engine (the boat world, the corrections, the diagnostics) runs entirely inside your browser tab.
      There is no server call when you run a check — you can watch the network tab stay silent. Opening this site downloads the
      app; using it transmits nothing.</p>

      <h2>What is stored, and where</h2>
      <ul>
        <li><b>Your sessions and settings</b> live in this browser&rsquo;s <code>localStorage</code>, under the key{" "}
        <code>hindsight.console.v1</code>. They never sync anywhere.</li>
        <li><b>Exported reports</b> are generated in your browser and handed straight to your Downloads folder.</li>
        <li><b>To wipe everything</b>: open Settings (gear icon in the Console) and click <i>Clear all local data</i>. One click,
        gone — no account to delete, no request form.</li>
      </ul>

      <h2>What the app never does</h2>
      <ul>
        <li>No accounts, no sign-in, no identifiers.</li>
        <li>No analytics, no telemetry, no crash reporting.</li>
        <li>No tracking cookies — it sets none at all.</li>
        <li>No third-party scripts, fonts or CDNs (system fonts only, so it also works fully offline).</li>
        <li>No API keys, no environment secrets in the client.</li>
      </ul>

      <h2>Security posture</h2>
      <ul>
        <li>Hardened headers: <code>X-Content-Type-Options: nosniff</code>, <code>X-Frame-Options: SAMEORIGIN</code>,{" "}
        <code>Referrer-Policy: no-referrer</code>, and a locked-down <code>Permissions-Policy</code>.</li>
        <li>No server-side execution: there is no backend to breach, no database to leak, no credentials to rotate.</li>
        <li>Deterministic, seeded audits: the same seed always reproduces the same numbers, so any result in a report can be
        re-verified by anyone, offline.</li>
      </ul>

      <h2>Deploying it yourself</h2>
      <p>
        If you would rather not use a hosted URL at all, both alternatives keep the same guarantees: install it as a desktop app
        (it then runs from a local, offline copy), or run it from source on your own machine — see the{" "}
        <Link href="/install">Install page</Link>. Enterprises can self-host the static build behind their own SSO without any
        code change.
      </p>

      <h2>Why this matters commercially</h2>
      <p>
        Most AI tooling fails procurement because data must leave the customer&rsquo;s perimeter. The Console inverts that: the
        pilot can start inside the buyer&rsquo;s own laptop or VPC on day one, which removes the longest pole in enterprise
        sales — the security review.
      </p>
    </div>
  );
}
