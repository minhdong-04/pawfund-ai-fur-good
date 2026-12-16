import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "../tests/e2e",
  timeout: 90_000,
  retries: 0,
  use: {
    baseURL: "http://127.0.0.1:3000",
    channel: "chrome",
    viewport: { width: 1280, height: 800 },
    video: "on",
    screenshot: "only-on-failure",
  },
  outputDir: "../reports/demo_video",
  webServer: [
    {
      command: "node scripts/serve-out.mjs",
      url: "http://127.0.0.1:3000",
      reuseExistingServer: true,
      timeout: 30_000,
    },
  ],
});
