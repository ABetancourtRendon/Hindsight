// Offline-first service worker:
// - navigations and pages: network-first (users always get the latest deploy),
//   falling back to the cache when offline;
// - content-hashed build assets (/_next/static/...): cache-first (they are immutable);
// - other same-origin GETs: stale-while-revalidate.
// v3: monochrome redesign (black/white/gray, light + dark modes, script-H logo).
const CACHE = "hindsight-console-v3";
const SHELL = ["/", "/privacy", "/install", "/manifest.webmanifest", "/logo.svg", "/icon-192.png", "/icon-512.png"];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k)))).then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET" || new URL(req.url).origin !== self.location.origin) return;

  // Immutable, content-hashed build assets: cache-first.
  if (new URL(req.url).pathname.startsWith("/_next/static/")) {
    event.respondWith(
      caches.match(req).then(
        (hit) =>
          hit ||
          fetch(req).then((res) => {
            const copy = res.clone();
            caches.open(CACHE).then((c) => c.put(req, copy)).catch(() => {});
            return res;
          })
      )
    );
    return;
  }

  // Pages and everything else: network-first so deploys are picked up, cache offline.
  event.respondWith(
    fetch(req)
      .then((res) => {
        const copy = res.clone();
        caches.open(CACHE).then((c) => c.put(req, copy)).catch(() => {});
        return res;
      })
      .catch(() => caches.match(req).then((hit) => hit || caches.match("/")))
  );
});
