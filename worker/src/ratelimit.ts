/**
 * Dual IP + actor sliding-window rate limiting, daily demo quota, and fraud checks in D1.
 */

export const MAX_REQUESTS_PER_WINDOW = 20;
export const WINDOW_SECONDS = 60;

export async function checkSingleRateLimit(
  db: D1Database,
  rlKey: string,
  nowSec: number,
  maxReq = MAX_REQUESTS_PER_WINDOW
): Promise<boolean> {
  // Single atomic upsert: resets expired windows or increments only while count < maxReq.
  const res = await db
    .prepare(
      "INSERT INTO rate_limits (rl_key, window_start, count) VALUES (?, ?, 1) " +
        "ON CONFLICT(rl_key) DO UPDATE SET " +
        "window_start = CASE WHEN ? - rate_limits.window_start >= ? THEN ? ELSE rate_limits.window_start END, " +
        "count = CASE WHEN ? - rate_limits.window_start >= ? THEN 1 ELSE rate_limits.count + 1 END " +
        "WHERE (? - rate_limits.window_start >= ?) OR (rate_limits.count < ?)"
    )
    .bind(rlKey, nowSec, nowSec, WINDOW_SECONDS, nowSec, nowSec, WINDOW_SECONDS, nowSec, WINDOW_SECONDS, maxReq)
    .run();
  return (res.meta?.changes ?? 0) > 0;
}

export async function enforceDualRateLimit(
  db: D1Database,
  ip: string,
  actorHash: string,
  nowSec = Math.floor(Date.now() / 1000)
): Promise<boolean> {
  const ipOk = await checkSingleRateLimit(db, `ip:${ip}`, nowSec);
  if (!ipOk) return false;
  return checkSingleRateLimit(db, `acct:${actorHash}`, nowSec);
}

export function utcDateString(date = new Date()): string {
  return date.toISOString().slice(0, 10);
}

export async function getRemainingDailyQuota(
  db: D1Database,
  limit: number,
  dateUtc = utcDateString()
): Promise<number> {
  const row = await db
    .prepare("SELECT count FROM daily_quotas WHERE date_utc = ?")
    .bind(dateUtc)
    .first<{ count: number }>();
  return Math.max(0, limit - (row?.count ?? 0));
}

export async function consumeDailyQuota(
  db: D1Database,
  limit: number,
  dateUtc = utcDateString()
): Promise<boolean> {
  if (limit <= 0) return false;
  const res = await db
    .prepare(
      "INSERT INTO daily_quotas (date_utc, count) VALUES (?, 1) " +
        "ON CONFLICT(date_utc) DO UPDATE SET count = daily_quotas.count + 1 " +
        "WHERE daily_quotas.count < ?"
    )
    .bind(dateUtc, limit)
    .run();
  return (res.meta?.changes ?? 0) > 0;
}

/**
 * Deterministic cross-request fraud rules mirroring Model C:
 *  - High velocity (> 20 events in 60s for actor)
 *  - Multi-account device sharing (>= 4 distinct actors on one device in 24h)
 *  - Micro-donation card-testing burst (>= 5 events <= $2.00 in 10 minutes)
 */
export async function assessCheckoutRisk(
  db: D1Database,
  actorHash: string,
  deviceHash: string,
  amountCents: number,
  nowMs = Date.now()
): Promise<{ flagged: boolean; reasons: string[] }> {
  const reasons: string[] = [];
  const oneMinAgo = new Date(nowMs - 60_000).toISOString();
  const tenMinAgo = new Date(nowMs - 600_000).toISOString();
  const oneDayAgo = new Date(nowMs - 86_400_000).toISOString();

  const vel = await db
    .prepare("SELECT COUNT(*) AS cnt FROM events WHERE actor_hash = ? AND created_at >= ?")
    .bind(actorHash, oneMinAgo)
    .first<{ cnt: number }>();
  if ((vel?.cnt ?? 0) >= 20) {
    reasons.push("velocity_burst");
  }

  const dev = await db
    .prepare(
      "SELECT COUNT(DISTINCT actor_hash) AS cnt FROM events WHERE device_hash = ? AND created_at >= ?"
    )
    .bind(deviceHash, oneDayAgo)
    .first<{ cnt: number }>();
  if ((dev?.cnt ?? 0) >= 4) {
    reasons.push("multi_account_device");
  }

  if (amountCents <= 200) {
    const micro = await db
      .prepare(
        "SELECT COUNT(*) AS cnt FROM events " +
          "WHERE (actor_hash = ? OR device_hash = ?) AND amount_cents > 0 AND amount_cents <= 200 AND created_at >= ?"
      )
      .bind(actorHash, deviceHash, tenMinAgo)
      .first<{ cnt: number }>();
    if ((micro?.cnt ?? 0) >= 4) {
      reasons.push("micro_card_testing_burst");
    }
  }

  return { flagged: reasons.length > 0, reasons };
}
