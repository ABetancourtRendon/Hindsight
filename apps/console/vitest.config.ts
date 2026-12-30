import { defineConfig } from "vitest/config";
import path from "node:path";

export default defineConfig({
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "src"),
    },
  },
  test: {
    include: ["tests/**/*.test.ts"],
    environment: "node",
    // Per-file environments are declared with a `// @vitest-environment jsdom`
    // docblock (the store tests need a DOM for localStorage).
    // Guard rails: a hung simulation must fail the suite, not freeze CI.
    testTimeout: 30000,
  },
});
