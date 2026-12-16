/**
 * PawFund Edge API (Cloudflare Workers + D1).
 * Handles campaigns, simulated Stripe test-mode checkout, donation ledger,
 * dual IP+actor rate limiting, daily demo quota, Turnstile verification, and sanitization.
 */

import {
  assessCheckoutRisk,
  consumeDailyQuota,
  enforceDualRateLimit,
  getRemainingDailyQuota,
} from "./ratelimit";
import { sanitizeCampaignText } from "./sanitize";

export interface Env {
  DB: D1Database;
  DEMO_DAILY_QUOTA?: string;
  STRIPE_SECRET_KEY?: string;
  TURNSTILE_SECRET?: string;
}

const CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, X-Actor-Id, X-Device-Hash",
};

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json", ...CORS_HEADERS },
  });
}

function getClientIp(req: Request): string {
  return (
    req.headers.get("CF-Connecting-IP") ||
    req.headers.get("X-Forwarded-For")?.split(",")[0]?.trim() ||
    "127.0.0.1"
  );
}

function getActorHash(req: Request, body?: Record<string, unknown>): string {
  const raw =
    req.headers.get("X-Actor-Id") ||
    (typeof body?.actor_hash === "string" && body.actor_hash) ||
    (typeof body?.donor_alias === "string" && body.donor_alias) ||
    getClientIp(req);
  return String(raw).trim().slice(0, 64) || "anonymous";
}

function getDeviceHash(req: Request, body?: Record<string, unknown>): string {
  const raw =
    req.headers.get("X-Device-Hash") ||
    (typeof body?.device_hash === "string" && body.device_hash) ||
    getClientIp(req);
  return String(raw).trim().slice(0, 64) || "device-default";
}

function parseQuotaLimit(env: Env): number {
  const parsed = Number.parseInt(env.DEMO_DAILY_QUOTA ?? "500", 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : 500;
}

async function verifyTurnstile(env: Env, token: unknown, ip: string): Promise<boolean> {
  if (!env.TURNSTILE_SECRET) {
    return true;
  }
  if (typeof token !== "string" || !token.trim()) {
    return false;
  }
  try {
    const form = new URLSearchParams({
      secret: env.TURNSTILE_SECRET,
      response: token,
      remoteip: ip,
    });
    const resp = await fetch("https://challenges.cloudflare.com/turnstile/v0/siteverify", {
      method: "POST",
      body: form,
    });
    const out = (await resp.json()) as { success?: boolean };
    return Boolean(out.success);
  } catch {
    return false;
  }
}

async function parseJsonBody(req: Request): Promise<Record<string, unknown> | null> {
  try {
    const parsed = await req.json();
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : null;
  } catch {
    return null;
  }
}

export default {
  async fetch(req: Request, env: Env): Promise<Response> {
    if (req.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    const url = new URL(req.url);
    const path = url.pathname;
    const quotaLimit = parseQuotaLimit(env);
    const ip = getClientIp(req);

    if (req.method === "GET" && path === "/api/health") {
      const remaining = await getRemainingDailyQuota(env.DB, quotaLimit);
      return json({
        ok: true,
        mode: "simulated_test",
        demo_daily_quota: quotaLimit,
        quota_remaining: remaining,
      });
    }

    if (req.method === "GET" && path === "/api/campaigns") {
      const shelters = await env.DB.prepare(
        "SELECT id, name, state, verified FROM shelters ORDER BY name ASC"
      ).all();
      const campaigns = await env.DB.prepare(
        "SELECT c.id, c.pet_name, c.species, c.age_months, c.risk_score, c.goal_cents, " +
          "c.raised_cents, c.shelter_id, s.name AS shelter_name, s.state AS state_name, " +
          "c.description, c.status, c.created_at " +
          "FROM campaigns c JOIN shelters s ON s.id = c.shelter_id " +
          "WHERE c.status = 'active' ORDER BY c.risk_score DESC, c.created_at DESC"
      ).all();
      return json({
        shelters: shelters.results ?? [],
        campaigns: campaigns.results ?? [],
      });
    }

    if (req.method === "POST" && path === "/api/campaigns") {
      const body = await parseJsonBody(req);
      if (!body) return json({ ok: false, error: "Invalid JSON payload." }, 400);

      const actorHash = getActorHash(req, body);
      const deviceHash = getDeviceHash(req, body);

      if (!(await verifyTurnstile(env, body.turnstile_token, ip))) {
        return json({ ok: false, error: "Turnstile verification failed." }, 403);
      }
      if (!(await enforceDualRateLimit(env.DB, ip, actorHash))) {
        return json({ ok: false, error: "Rate limit exceeded. Please try again shortly." }, 429);
      }

      const petName = typeof body.pet_name === "string" ? body.pet_name.trim() : "";
      const description = typeof body.description === "string" ? body.description.trim() : "";
      const species = Number(body.species);
      const ageMonths = Number(body.age_months);
      const riskScore = Number(body.risk_score);
      const goalCents = Number(body.goal_cents);
      const shelterId = typeof body.shelter_id === "string" ? body.shelter_id.trim() : "";

      const nameCheck = sanitizeCampaignText(petName, "Pet name");
      if (!nameCheck.ok) return json({ ok: false, error: nameCheck.reason }, 400);

      const descCheck = sanitizeCampaignText(description, "Campaign description");
      if (!descCheck.ok) return json({ ok: false, error: descCheck.reason }, 400);

      if (species !== 1 && species !== 2) {
        return json({ ok: false, error: "species must be 1 (Dog) or 2 (Cat)." }, 400);
      }
      if (!Number.isInteger(ageMonths) || ageMonths < 0 || ageMonths > 360) {
        return json({ ok: false, error: "age_months must be an integer between 0 and 360." }, 400);
      }
      if (!Number.isFinite(riskScore) || riskScore < 0 || riskScore > 1) {
        return json({ ok: false, error: "risk_score must be between 0 and 1." }, 400);
      }
      if (!Number.isInteger(goalCents) || goalCents < 100 || goalCents > 5_000_000) {
        return json({ ok: false, error: "goal_cents must be an integer between 100 and 5000000." }, 400);
      }

      const shelter = await env.DB.prepare("SELECT id, name, state FROM shelters WHERE id = ?")
        .bind(shelterId)
        .first<{ id: string; name: string; state: string }>();
      if (!shelter) {
        return json({ ok: false, error: "Selected shelter_id does not exist." }, 400);
      }

      const id = `cmp_${crypto.randomUUID().slice(0, 12)}`;
      const nowIso = new Date().toISOString();

      await env.DB.prepare(
        "INSERT INTO campaigns (id, pet_name, species, age_months, risk_score, goal_cents, raised_cents, shelter_id, description, status, created_at) " +
          "VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, 'active', ?)"
      )
        .bind(id, petName, species, ageMonths, riskScore, goalCents, shelterId, description, nowIso)
        .run();

      await env.DB.prepare(
        "INSERT INTO events (id, actor_hash, device_hash, event_type, amount_cents, risk_flag, created_at) " +
          "VALUES (?, ?, ?, 'create_campaign', 0, 0, ?)"
      )
        .bind(`ev_${crypto.randomUUID().slice(0, 12)}`, actorHash, deviceHash, nowIso)
        .run();

      return json(
        {
          ok: true,
          campaign: {
            id,
            pet_name: petName,
            species,
            age_months: ageMonths,
            risk_score: riskScore,
            goal_cents: goalCents,
            raised_cents: 0,
            shelter_id: shelter.id,
            shelter_name: shelter.name,
            state_name: shelter.state,
            description,
            status: "active",
            created_at: nowIso,
          },
        },
        201
      );
    }

    if (req.method === "POST" && path === "/api/checkout") {
      const body = await parseJsonBody(req);
      if (!body) return json({ ok: false, error: "Invalid JSON payload." }, 400);

      const actorHash = getActorHash(req, body);
      const deviceHash = getDeviceHash(req, body);

      if (!(await verifyTurnstile(env, body.turnstile_token, ip))) {
        return json({ ok: false, error: "Turnstile verification failed." }, 403);
      }
      if (!(await enforceDualRateLimit(env.DB, ip, actorHash))) {
        return json({ ok: false, error: "Rate limit exceeded. Please try again shortly." }, 429);
      }

      const flowType = typeof body.flow_type === "string" ? body.flow_type : "";
      if (!["pro_pack", "sponsor_onetime", "sponsor_monthly"].includes(flowType)) {
        return json(
          { ok: false, error: "flow_type must be pro_pack, sponsor_onetime, or sponsor_monthly." },
          400
        );
      }

      const amountCents = Number(body.amount_cents);
      if (!Number.isInteger(amountCents) || amountCents < 100 || amountCents > 5_000_000) {
        return json({ ok: false, error: "amount_cents must be an integer between 100 and 5000000." }, 400);
      }

      const shelterId = typeof body.shelter_id === "string" ? body.shelter_id.trim() : "";
      const shelter = await env.DB.prepare("SELECT id FROM shelters WHERE id = ?")
        .bind(shelterId)
        .first<{ id: string }>();
      if (!shelter) {
        return json({ ok: false, error: "Selected shelter_id does not exist." }, 400);
      }

      let campaignId: string | null =
        typeof body.campaign_id === "string" && body.campaign_id.trim() ? body.campaign_id.trim() : null;
      if (flowType !== "pro_pack") {
        if (!campaignId) {
          return json({ ok: false, error: "campaign_id is required for sponsorship flows." }, 400);
        }
        const cmp = await env.DB.prepare("SELECT id FROM campaigns WHERE id = ?")
          .bind(campaignId)
          .first<{ id: string }>();
        if (!cmp) {
          return json({ ok: false, error: "Selected campaign_id does not exist." }, 400);
        }
      }

      if (!(await consumeDailyQuota(env.DB, quotaLimit))) {
        return json({ ok: false, error: "Daily demo checkout quota reached." }, 429);
      }

      const risk = await assessCheckoutRisk(env.DB, actorHash, deviceHash, amountCents);
      const status = risk.flagged ? "held_review" : "simulated_paid";
      const nowIso = new Date().toISOString();

      await env.DB.prepare(
        "INSERT INTO events (id, actor_hash, device_hash, event_type, amount_cents, risk_flag, created_at) " +
          "VALUES (?, ?, ?, 'checkout', ?, ?, ?)"
      )
        .bind(
          `ev_${crypto.randomUUID().slice(0, 12)}`,
          actorHash,
          deviceHash,
          amountCents,
          risk.flagged ? 1 : 0,
          nowIso
        )
        .run();

      const feeCents = Math.round(amountCents * 0.029) + 30;
      const netCents = Math.max(0, amountCents - feeCents);
      const donorAlias =
        typeof body.donor_alias === "string" && body.donor_alias.trim()
          ? body.donor_alias.trim().slice(0, 40)
          : "Kind Supporter";
      const donationId = `don_${crypto.randomUUID().slice(0, 12)}`;
      const sessionId = `cs_test_${crypto.randomUUID().replace(/-/g, "").slice(0, 16)}`;

      await env.DB.prepare(
        "INSERT INTO donations (id, campaign_id, shelter_id, flow_type, amount_cents, fee_cents, net_cents, donor_alias, status, stripe_session_id, created_at) " +
          "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
      )
        .bind(
          donationId,
          campaignId,
          shelterId,
          flowType,
          amountCents,
          feeCents,
          netCents,
          donorAlias,
          status,
          sessionId,
          nowIso
        )
        .run();

      if (campaignId && status === "simulated_paid") {
        await env.DB.prepare("UPDATE campaigns SET raised_cents = raised_cents + ? WHERE id = ?")
          .bind(amountCents, campaignId)
          .run();
      }

      return json(
        {
          ok: true,
          simulated: true,
          session_id: sessionId,
          risk_reasons: risk.reasons,
          donation: {
            id: donationId,
            campaign_id: campaignId,
            shelter_id: shelterId,
            flow_type: flowType,
            amount_cents: amountCents,
            fee_cents: feeCents,
            net_cents: netCents,
            donor_alias: donorAlias,
            status,
            stripe_session_id: sessionId,
            created_at: nowIso,
          },
        },
        201
      );
    }

    if (req.method === "GET" && path === "/api/ledger") {
      const totals = await env.DB.prepare(
        "SELECT s.id AS shelter_id, s.name AS shelter_name, s.state, " +
          "COALESCE(SUM(CASE WHEN d.status = 'simulated_paid' THEN d.amount_cents ELSE 0 END), 0) AS gross_cents, " +
          "COALESCE(SUM(CASE WHEN d.status = 'simulated_paid' THEN d.net_cents ELSE 0 END), 0) AS net_cents, " +
          "COALESCE(SUM(CASE WHEN d.status = 'simulated_paid' THEN 1 ELSE 0 END), 0) AS paid_count " +
          "FROM shelters s LEFT JOIN donations d ON d.shelter_id = s.id " +
          "GROUP BY s.id ORDER BY gross_cents DESC, s.name ASC"
      ).all();

      const recent = await env.DB.prepare(
        "SELECT id, campaign_id, shelter_id, flow_type, amount_cents, fee_cents, net_cents, donor_alias, status, stripe_session_id, created_at " +
          "FROM donations ORDER BY created_at DESC LIMIT 20"
      ).all();

      const paidSum = (totals.results ?? []).reduce(
        (acc, row) => acc + Number((row as { gross_cents?: number }).gross_cents ?? 0),
        0
      );

      // Simulated corporate sponsor matching: 10% up to $250/month cap.
      const simulatedCorporateMatchCents = Math.min(25_000, Math.round(paidSum * 0.1));

      return json({
        simulated: true,
        totals_by_shelter: totals.results ?? [],
        recent_donations: recent.results ?? [],
        simulated_corporate_match_cents: simulatedCorporateMatchCents,
      });
    }

    if (req.method === "POST" && path === "/api/events") {
      const body = await parseJsonBody(req);
      if (!body) return json({ ok: false, error: "Invalid JSON payload." }, 400);

      const actorHash = getActorHash(req, body);
      const deviceHash = getDeviceHash(req, body);
      if (!(await enforceDualRateLimit(env.DB, ip, actorHash))) {
        return json({ ok: false, error: "Rate limit exceeded." }, 429);
      }

      const eventType = typeof body.event_type === "string" ? body.event_type : "";
      if (!["score_photo", "score_profile"].includes(eventType)) {
        return json({ ok: false, error: "event_type must be score_photo or score_profile." }, 400);
      }

      await env.DB.prepare(
        "INSERT INTO events (id, actor_hash, device_hash, event_type, amount_cents, risk_flag, created_at) " +
          "VALUES (?, ?, ?, ?, 0, 0, ?)"
      )
        .bind(`ev_${crypto.randomUUID().slice(0, 12)}`, actorHash, deviceHash, eventType, new Date().toISOString())
        .run();

      return json({ ok: true }, 201);
    }

    return json({ ok: false, error: "Not found." }, 404);
  },
};
