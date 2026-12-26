"use client";

import { useEffect } from "react";

export function ServiceWorkerRegister() {
  useEffect(() => {
    if (process.env.NODE_ENV !== "production") return; // never let the SW cache in dev
    if (typeof navigator === "undefined" || !("serviceWorker" in navigator)) return;
    try {
      navigator.serviceWorker.register("/sw.js").catch(() => {
        // SW unsupported or blocked (e.g. sandboxed preview): the app works without it.
      });
    } catch {
      // ignore
    }
  }, []);
  return null;
}
