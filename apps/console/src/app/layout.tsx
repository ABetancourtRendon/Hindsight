import type { Metadata, Viewport } from "next";
import { ServiceWorkerRegister } from "@/components/ServiceWorkerRegister";
import "./globals.css";

export const metadata: Metadata = {
  title: "Hindsight Console",
  description:
    "Chat-first console for counterfactual audits of world models. Ask what would have happened — and prove you can trust the answer. Real numbers, live results, exportable reports.",
  manifest: "/manifest.webmanifest",
  icons: {
    icon: [{ url: "/icon-192.png", sizes: "192x192", type: "image/png" }],
    apple: "/icon-192.png",
  },
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#ffffff" },
    { media: "(prefers-color-scheme: dark)", color: "#3a3a3a" },
  ],
  width: "device-width",
  initialScale: 1,
};

// Applies the saved (or system) theme before first paint so there is no flash
// of the wrong mode. Light = white background with black ink; dark = gray
// background with white ink. Nothing else in the palette ever changes.
const themeInit = `(function(){try{var t=localStorage.getItem("hindsight.theme");if(t!=="dark"&&t!=="light"){t=window.matchMedia&&window.matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light";}document.documentElement.setAttribute("data-theme",t);}catch(e){document.documentElement.setAttribute("data-theme","light");}})();`;

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body>
        <script dangerouslySetInnerHTML={{ __html: themeInit }} />
        {children}
        <ServiceWorkerRegister />
      </body>
    </html>
  );
}
