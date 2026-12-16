import { mkdirSync } from "node:fs";
import { resolve } from "node:path";
import { expect, test } from "@playwright/test";

const SHOTS_DIR = resolve(__dirname, "../../reports/screenshots");
const DEMO_DIR = resolve(__dirname, "../../web/public/demo");

test("PawFund end-to-end browser ONNX inference, error fallbacks, sanitization, and checkout", async ({
  page,
}) => {
  mkdirSync(SHOTS_DIR, { recursive: true });

  const externalMlCalls: string[] = [];
  page.on("request", (req) => {
    const url = req.url();
    if (/petfinder\.my/i.test(url) || /predict|inference/i.test(url)) {
      externalMlCalls.push(url);
    }
  });

  await page.goto("/");
  await expect(page.getByRole("heading", { name: /Pick the best cover photo/i })).toBeVisible();

  // 1. Corrupt / non-image file fallback
  await page.setInputFiles("#photo-upload", {
    name: "not-an-image.txt",
    mimeType: "text/plain",
    buffer: Buffer.from("hello world"),
  });
  await expect(page.locator(".alert-error")).toContainText(/not a supported image/i);

  // 2. Upload 3 realistic demo photos -> client-side ONNX scores all 3 and differentiates framing tips
  await page.setInputFiles("#photo-upload", [
    resolve(DEMO_DIR, "dog-far.jpg"),
    resolve(DEMO_DIR, "dog-dark-blurry.jpg"),
    resolve(DEMO_DIR, "dog-clear.jpg"),
  ]);
  await expect(page.getByTestId("photo-result")).toHaveCount(3, { timeout: 30_000 });
  await expect(page.getByTestId("photo-result").first()).toContainText(/Best Cover Pick/i);
  await expect(page.getByTestId("photo-result").first()).toContainText(/dog-clear\.jpg/i);
  await expect(page.getByTestId("photo-result").first()).toContainText(
    /No major framing issues detected/i
  );
  await expect(
    page.getByTestId("photo-result").filter({ hasText: "dog-far.jpg" })
  ).toContainText(/Step closer|blocking|eye contact/i);

  // Unlock unlimited checks (test-mode checkout)
  await page.getByRole("button", { name: /Unlock Unlimited Today/i }).click();
  await expect(page.getByText(/Unlimited photo checks are unlocked for today/i)).toBeVisible();
  await page.screenshot({ path: resolve(SHOTS_DIR, "01_photo_booster.png"), fullPage: true });

  // 3. Switch to Sponsor a Pet: score fresh pet profile with blank Age fallback
  await page.getByRole("button", { name: /^Sponsor a Pet$/i }).click();
  await page.fill("#pet-name", "Oren");
  await page.fill("#pet-age", "");
  await page.fill("#pet-desc", "Please transfer to Maybank 123456789012 directly.");

  await page.getByRole("button", { name: /Check Long-Stay Risk/i }).click();
  await expect(page.getByTestId("profile-risk-output")).toContainText(/Long-stay risk:/i, {
    timeout: 30_000,
  });

  // Publish with bank details -> must be rejected by sanitization
  await page.getByRole("button", { name: /Publish Campaign/i }).click();
  await expect(page.locator(".alert-error")).toContainText(/bank|link/i);

  // Publish clean campaign -> succeeds without colliding with seeded Biscuit
  await page.fill("#pet-desc", "Gentle adult dog who loves quiet walks and needs routine vet care.");
  await page.getByRole("button", { name: /Publish Campaign/i }).click();
  await expect(page.getByText(/Campaign published for Oren/i)).toBeVisible();

  // Complete test-mode sponsorship
  await page.getByTestId("campaign-card").first().getByRole("button", { name: /Sponsor/i }).click();
  await expect(page.getByText(/sponsorship of \$15\.00/i)).toBeVisible();
  await page.screenshot({ path: resolve(SHOTS_DIR, "02_sponsor_long_stayer.png"), fullPage: true });

  // 4. Shelter Ledger: verify offline persistence keeps the newly recorded donations
  await page.getByRole("button", { name: /^Shelter Ledger$/i }).click();
  await expect(page.getByRole("heading", { name: /Transparent shelter ledger/i })).toBeVisible();
  await expect(page.getByText("Completed").first()).toBeVisible();
  await page.screenshot({ path: resolve(SHOTS_DIR, "03_transparent_ledger.png"), fullPage: true });

  // Confirm zero live petfinder.my calls or server-side ML calls
  expect(externalMlCalls).toEqual([]);
});
