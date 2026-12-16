import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { Miniflare } from "miniflare";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import worker, { type Env } from "../src/index";
import { sanitizeCampaignText } from "../src/sanitize";

let mf: Miniflare;
let db: D1Database;

async function execSqlFile(database: D1Database, filePath: string): Promise<void> {
  const sql = readFileSync(filePath, "utf-8")
    .replace(/^--.*$/gm, "")
    .trim();
  const statements = sql
    .split(/;\r?\n|;$/)
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
  for (const stmt of statements) {
    await database.prepare(stmt).run();
  }
}

function makeEnv(overrides: Partial<Env> = {}): Env {
  return {
    DB: db,
    DEMO_DAILY_QUOTA: "500",
    ...overrides,
  };
}

async function reqJson(
  path: string,
  init: RequestInit = {},
  envOverrides: Partial<Env> = {}
): Promise<{ status: number; data: any }> {
  const req = new Request(`http://127.0.0.1:8787${path}`, init);
  const res = await worker.fetch(req, makeEnv(envOverrides));
  const data = await res.json();
  return { status: res.status, data };
}

beforeAll(async () => {
  mf = new Miniflare({
    modules: true,
    script: "export default { fetch() { return new Response('ok'); } }",
    d1Databases: { DB: "pawfund-test-db" },
  });
  db = (await mf.getD1Database("DB")) as unknown as D1Database;
  const root = resolve(process.cwd());
  await execSqlFile(db, resolve(root, "schema.sql"));
  await execSqlFile(db, resolve(root, "seed.sql"));
});

afterAll(async () => {
  await mf.dispose();
});

describe("sanitizeCampaignText", () => {
  it("blocks external links and personal bank details", () => {
    expect(sanitizeCampaignText("Healthy dog needing vet care.", "Description").ok).toBe(true);
    expect(sanitizeCampaignText("Donate at https://scam.example.com", "Description").ok).toBe(false);
    expect(sanitizeCampaignText("Transfer to Maybank 123456789012", "Description").ok).toBe(false);
    expect(sanitizeCampaignText("DuitNow 01234567890", "Description").ok).toBe(false);
  });
});

describe("PawFund Worker API", () => {
  it("returns health status and seeded shelters/campaigns", async () => {
    const health = await reqJson("/api/health");
    expect(health.status).toBe(200);
    expect(health.data.ok).toBe(true);
    expect(health.data.mode).toBe("simulated_test");
    expect(health.data.demo_daily_quota).toBe(500);

    const list = await reqJson("/api/campaigns");
    expect(list.status).toBe(200);
    expect(list.data.shelters.length).toBeGreaterThanOrEqual(6);
    expect(list.data.campaigns.length).toBeGreaterThanOrEqual(12);
  });

  it("rejects unsanitized campaign descriptions and accepts clean ones", async () => {
    const bad = await reqJson("/api/campaigns", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Actor-Id": "rescuer-1" },
      body: JSON.stringify({
        pet_name: "Lucky",
        species: 1,
        age_months: 48,
        risk_score: 0.72,
        goal_cents: 15000,
        shelter_id: "shelter-selangor-01",
        description: "Please transfer to Maybank 112233445566 directly.",
      }),
    });
    expect(bad.status).toBe(400);

    const good = await reqJson("/api/campaigns", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Actor-Id": "rescuer-1" },
      body: JSON.stringify({
        pet_name: "Lucky",
        species: 1,
        age_months: 48,
        risk_score: 0.72,
        goal_cents: 15000,
        shelter_id: "shelter-selangor-01",
        description: "Gentle adult mixed-breed dog waiting for a calm home.",
      }),
    });
    expect(good.status).toBe(201);
    expect(good.data.campaign.pet_name).toBe("Lucky");
  });

  it("records simulated Stripe checkout and updates campaign & ledger totals", async () => {
    const paid = await reqJson("/api/checkout", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Actor-Id": "donor-clean-1",
        "X-Device-Hash": "dev-clean-1",
      },
      body: JSON.stringify({
        flow_type: "sponsor_monthly",
        amount_cents: 1500,
        shelter_id: "shelter-selangor-01",
        campaign_id: "demo-dog-1",
        donor_alias: "Amina",
      }),
    });
    expect(paid.status).toBe(201);
    expect(paid.data.simulated).toBe(true);
    expect(paid.data.session_id).toMatch(/^cs_test_/);
    expect(paid.data.donation.status).toBe("simulated_paid");

    const ledger = await reqJson("/api/ledger");
    expect(ledger.status).toBe(200);
    const selangor = ledger.data.totals_by_shelter.find(
      (r: any) => r.shelter_id === "shelter-selangor-01"
    );
    expect(selangor.gross_cents).toBeGreaterThanOrEqual(1500);
    expect(ledger.data.simulated_corporate_match_cents).toBeGreaterThan(0);
  });

  it("holds suspicious micro-donation bursts for review and excludes them from shelter totals", async () => {
    const device = "dev-bot-burst";
    for (let i = 0; i < 4; i++) {
      await reqJson("/api/checkout", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Actor-Id": `bot-acct-${i}`,
          "X-Device-Hash": device,
        },
        body: JSON.stringify({
          flow_type: "pro_pack",
          amount_cents: 100,
          shelter_id: "shelter-kl-02",
        }),
      });
    }

    const beforeLedger = await reqJson("/api/ledger");
    const klBefore = beforeLedger.data.totals_by_shelter.find(
      (r: any) => r.shelter_id === "shelter-kl-02"
    ).gross_cents;

    const fifth = await reqJson("/api/checkout", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Actor-Id": "bot-acct-4",
        "X-Device-Hash": device,
      },
      body: JSON.stringify({
        flow_type: "pro_pack",
        amount_cents: 100,
        shelter_id: "shelter-kl-02",
      }),
    });
    expect(fifth.status).toBe(201);
    expect(fifth.data.donation.status).toBe("held_review");
    expect(fifth.data.risk_reasons.length).toBeGreaterThan(0);

    const afterLedger = await reqJson("/api/ledger");
    const klAfter = afterLedger.data.totals_by_shelter.find(
      (r: any) => r.shelter_id === "shelter-kl-02"
    ).gross_cents;
    expect(klAfter).toBe(klBefore);
  });

  it("enforces DEMO_DAILY_QUOTA and dual IP+actor rate limiting", async () => {
    const quotaResp = await reqJson(
      "/api/checkout",
      {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Actor-Id": "quota-tester" },
        body: JSON.stringify({
          flow_type: "pro_pack",
          amount_cents: 300,
          shelter_id: "shelter-penang-03",
        }),
      },
      { DEMO_DAILY_QUOTA: "1" }
    );
    expect(quotaResp.status).toBe(429);

    let got429 = false;
    for (let i = 0; i < 22; i++) {
      const r = await reqJson("/api/events", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "CF-Connecting-IP": `10.0.0.${i}`,
          "X-Actor-Id": "same-actor-rl",
        },
        body: JSON.stringify({ event_type: "score_photo" }),
      });
      if (r.status === 429) {
        got429 = true;
        break;
      }
    }
    expect(got429).toBe(true);
  });
});
