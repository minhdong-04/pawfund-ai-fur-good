/**
 * Thin API client for the PawFund Cloudflare Worker with automatic offline fallback
 * to static /data/demo_pets.json so static hosting works even without a backend.
 */

export interface Shelter {
  id: string;
  name: string;
  state: string;
  verified: number;
}

export interface Campaign {
  id: string;
  pet_name: string;
  species: number;
  age_months: number;
  risk_score: number;
  goal_cents: number;
  raised_cents: number;
  shelter_id: string;
  shelter_name: string;
  state_name: string;
  description: string;
  image_url?: string;
  estimated_monthly_care_usd?: number;
}

export interface DonationRecord {
  id: string;
  campaign_id: string | null;
  shelter_id: string;
  flow_type: string;
  amount_cents: number;
  fee_cents: number;
  net_cents: number;
  donor_alias: string;
  status: string;
  stripe_session_id: string;
  created_at: string;
}

export interface LedgerData {
  simulated: boolean;
  totals_by_shelter: {
    shelter_id: string;
    shelter_name: string;
    state: string;
    gross_cents: number;
    net_cents: number;
    paid_count: number;
  }[];
  recent_donations: DonationRecord[];
  simulated_corporate_match_cents: number;
}

export const API_BASE = (process.env.NEXT_PUBLIC_API_BASE || "").replace(/\/$/, "");

function imageForCampaign(id: string, species: number, idx: number): string {
  const m = id.match(/demo-(dog|cat)-(\d+)/);
  if (m) return `/pets/${m[1]}-${m[2]}.svg`;
  const kind = species === 2 ? "cat" : "dog";
  return `/pets/${kind}-${(idx % 6) + 1}.svg`;
}

export async function fetchCampaignsAndShelters(): Promise<{
  shelters: Shelter[];
  campaigns: Campaign[];
  offline: boolean;
}> {
  if (API_BASE) {
    try {
      const res = await fetch(`${API_BASE}/api/campaigns`);
      if (res.ok) {
        const data = await res.json();
        const campaigns = (data.campaigns || []).map((c: Campaign, idx: number) => ({
          ...c,
          image_url: c.image_url || imageForCampaign(c.id, c.species, idx),
        }));
        return { shelters: data.shelters || [], campaigns, offline: false };
      }
    } catch {
      // Fall through to offline demo dataset.
    }
  }

  const fallback = await fetch("/data/demo_pets.json").then((r) => r.json());
  return {
    shelters: fallback.shelters || [],
    campaigns: (fallback.campaigns || []).sort(
      (a: Campaign, b: Campaign) => b.risk_score - a.risk_score
    ),
    offline: true,
  };
}

export async function fetchLedger(shelters: Shelter[]): Promise<LedgerData> {
  if (API_BASE) {
    try {
      const res = await fetch(`${API_BASE}/api/ledger`);
      if (res.ok) return (await res.json()) as LedgerData;
    } catch {
      // Fall through to empty local ledger.
    }
  }
  return {
    simulated: true,
    totals_by_shelter: shelters.map((s) => ({
      shelter_id: s.id,
      shelter_name: s.name,
      state: s.state,
      gross_cents: 0,
      net_cents: 0,
      paid_count: 0,
    })),
    recent_donations: [],
    simulated_corporate_match_cents: 0,
  };
}

export async function submitCheckout(payload: {
  flow_type: "pro_pack" | "sponsor_onetime" | "sponsor_monthly";
  amount_cents: number;
  shelter_id: string;
  campaign_id?: string;
  donor_alias?: string;
}): Promise<{ ok: boolean; error?: string; donation?: DonationRecord; session_id?: string }> {
  if (API_BASE) {
    try {
      const res = await fetch(`${API_BASE}/api/checkout`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Actor-Id": payload.donor_alias || "web-guest" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) return { ok: false, error: data.error || `Checkout failed (${res.status}).` };
      return { ok: true, donation: data.donation, session_id: data.session_id };
    } catch {
      // Offline fallback below
    }
  }

  const feeCents = Math.round(payload.amount_cents * 0.029) + 30;
  const sessionId = `cs_test_offline_${Date.now().toString(36)}`;
  return {
    ok: true,
    session_id: sessionId,
    donation: {
      id: `don_offline_${Date.now().toString(36)}`,
      campaign_id: payload.campaign_id ?? null,
      shelter_id: payload.shelter_id,
      flow_type: payload.flow_type,
      amount_cents: payload.amount_cents,
      fee_cents: feeCents,
      net_cents: Math.max(0, payload.amount_cents - feeCents),
      donor_alias: payload.donor_alias || "Kind Supporter",
      status: "simulated_paid",
      stripe_session_id: sessionId,
      created_at: new Date().toISOString(),
    },
  };
}

export async function publishCampaign(payload: {
  pet_name: string;
  species: number;
  age_months: number;
  risk_score: number;
  goal_cents: number;
  shelter_id: string;
  description: string;
}): Promise<{ ok: boolean; error?: string; campaign?: Campaign }> {
  if (API_BASE) {
    const res = await fetch(`${API_BASE}/api/campaigns`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Actor-Id": "web-rescuer" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) return { ok: false, error: data.error || `Publish failed (${res.status}).` };
    return {
      ok: true,
      campaign: {
        ...data.campaign,
        image_url: imageForCampaign(data.campaign.id, data.campaign.species, 0),
      },
    };
  }

  // Offline local-only validation mirror
  if (/https?:\/\/|www\.|maybank|cimb|duitnow|iban|\d{10,16}/i.test(payload.description)) {
    return {
      ok: false,
      error: "Campaign description cannot contain external links or personal bank details.",
    };
  }
  return {
    ok: true,
    campaign: {
      id: `cmp_offline_${Date.now().toString(36)}`,
      ...payload,
      raised_cents: 0,
      shelter_name: "Selected Shelter",
      state_name: "Malaysia",
      image_url: `/pets/${payload.species === 2 ? "cat" : "dog"}-1.svg`,
    },
  };
}
