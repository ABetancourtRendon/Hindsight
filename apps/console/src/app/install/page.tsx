import Link from "next/link";

export const metadata = {
  title: "Install on your PC — Hindsight Console",
};

export default function InstallPage() {
  return (
    <div className="page">
      <Link className="back-link" href="/">← Back to the Console</Link>
      <h1>Install on your PC</h1>
      <p className="lead">
        Three ways to make the Console a tangible thing on your machine — from a one-click desktop app to a fully offline
        self-hosted install. All of them keep the same promise: your data never leaves the device.
      </p>

      <div className="step-card">
        <h3><span className="step-num">1</span> Install as a desktop app (easiest)</h3>
        <p>
          The Console is a PWA — a web app that installs like native software. Works on Windows, macOS, Linux and ChromeOS.
        </p>
        <ol>
          <li><b>Chrome / Edge / Brave:</b> open the Console URL, click the <b>install icon</b> in the address bar (a monitor with
          a down-arrow), and confirm. The Console opens in its own window with no browser chrome.</li>
          <li><b>macOS Safari 17+:</b> open the Console, then <i>File → Add to Dock</i>.</li>
          <li>Once installed it launches offline from its cached copy, keeps its own window and taskbar icon, and stores sessions
          locally exactly as in the browser.</li>
        </ol>
        <p><b>Tip for demos:</b> install it before the meeting. Opening a native-looking window titled &ldquo;Hindsight Console&rdquo;
        lands very differently from opening a browser tab.</p>
      </div>

      <div className="step-card">
        <h3><span className="step-num">2</span> Run it from source, fully offline</h3>
        <p>For teams that want the bits on their own hardware (air-gapped labs, regulated environments):</p>
        <div className="codeblock">{`# one-time setup (Node.js 18.18+ required)
git clone https://github.com/ABetancourtRendon/Hindsight.git
cd Hindsight/apps/console
npm install

# build and serve on http://localhost:3000
npm run build
npm start`}</div>
        <p>
          After <code>npm run build</code>, the app needs no internet at all. Put the folder on a USB stick if you like — it is a
          few megabytes. To publish it on your internal network, run <code>npm start</code> on any box your team can reach.
        </p>
      </div>

      <div className="step-card">
        <h3><span className="step-num">3</span> Deploy to Vercel (shareable, still private)</h3>
        <p>
          The app has no backend, so hosting it on Vercel changes nothing about privacy: the site is static content that
          downloads to the visitor&rsquo;s browser, and computation happens on the visitor&rsquo;s device.
        </p>
        <div className="codeblock">{`# from the project folder
npm i -g vercel
vercel        # preview deploy
vercel --prod # production URL`}</div>
        <p>
          Or import the repository at <b>vercel.com/new</b> — in the project settings set <b>Root Directory</b> to
          <code> apps/console</code>, leave everything else default, and deploy. Free tier is enough. Your URL then serves the
          installable PWA to anyone you share it with.
        </p>
      </div>

      <h2>Desktop packaging (later, when pilots pay)</h2>
      <p>
        The current architecture was chosen so that a native wrapper is a packaging step, not a rewrite: wrapping the same build
        with <b>Tauri</b> (a few MB, Rust-based) or <b>Electron</b> produces a signed <code>.msi</code> / <code>.dmg</code> with
        auto-update and OS-keychain access. That is the moment to do it — after the first paying pilot asks for an installer,
        not before.
      </p>

      <h2>What &ldquo;software, with data privacy&rdquo; means here</h2>
      <ul>
        <li><b>Data residency:</b> sessions live in the app&rsquo;s local storage on the device where the work happened.</li>
        <li><b>No server:</b> there is no backend to breach, no database of customer audits anywhere.</li>
        <li><b>Reproducibility:</b> seeded audits mean a report can be re-verified offline by a third party — the artifact an
        auditor or regulator actually wants.</li>
      </ul>
      <p>Read the full list of guarantees on the <Link href="/privacy">Privacy &amp; security</Link> page.</p>
    </div>
  );
}
