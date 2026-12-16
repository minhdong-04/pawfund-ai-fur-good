"use client";

import { useEffect, useState } from "react";
import {
  type Campaign,
  type LedgerData,
  type Shelter,
  fetchCampaignsAndShelters,
  fetchLedger,
  publishCampaign,
  submitCheckout,
} from "../lib/api";
import {
  type ModelConfig,
  type PetProfileInput,
  type PhotoScoreResult,
  estimateMonthlyCareUsd,
  loadModelConfig,
  scorePetProfileInBrowser,
  scorePhotoInBrowser,
} from "../lib/onnx";

const FREE_DAILY_LIMIT = 3;
const QUOTA_KEY = "pawfund_photo_quota_v1";

function readPhotoQuota(): { date: string; used: number; unlocked: boolean } {
  const today = new Date().toISOString().slice(0, 10);
  if (typeof window === "undefined") return { date: today, used: 0, unlocked: false };
  try {
    const raw = window.localStorage.getItem(QUOTA_KEY);
    if (!raw) return { date: today, used: 0, unlocked: false };
    const parsed = JSON.parse(raw);
    if (parsed.date !== today) return { date: today, used: 0, unlocked: false };
    return {
      date: today,
      used: Number(parsed.used || 0),
      unlocked: Boolean(parsed.unlocked),
    };
  } catch {
    return { date: today, used: 0, unlocked: false };
  }
}

function savePhotoQuota(q: { date: string; used: number; unlocked: boolean }): void {
  if (typeof window !== "undefined") {
    window.localStorage.setItem(QUOTA_KEY, JSON.stringify(q));
  }
}

function formatAge(months: number): string {
  if (months < 12) return `${months} mo`;
  const yrs = Math.floor(months / 12);
  return yrs === 1 ? "1 yr" : `${yrs} yrs`;
}

function formatFlow(flow: string): string {
  if (flow === "pro_pack") return "Photo Booster";
  if (flow === "sponsor_monthly") return "Monthly Sponsor";
  if (flow === "sponsor_onetime") return "One-Time Gift";
  return flow;
}

function formatStatus(status: string): string {
  if (status === "simulated_paid") return "Completed";
  if (status === "held_review") return "Under Review";
  return status;
}

const DEFAULT_PROFILE: PetProfileInput = {
  petName: "",
  species: 1,
  ageMonths: 48,
  breed1: 307,
  breed2: 0,
  gender: 1,
  color1: 2,
  maturitySize: 2,
  furLength: 1,
  vaccinated: 1,
  dewormed: 1,
  sterilized: 1,
  health: 1,
  quantity: 1,
  fee: 0,
  state: 41326,
  videoAmt: 0,
  photoAmt: 2,
  description: "",
  rescuerListingCount: 1,
};

export default function PawFundPage() {
  const [tab, setTab] = useState<"booster" | "sponsor" | "ledger">("booster");
  const [config, setConfig] = useState<ModelConfig | null>(null);
  const [shelters, setShelters] = useState<Shelter[]>([]);
  const [campaigns, setCampaigns] = useState<Campaign[]>([]);
  const [ledger, setLedger] = useState<LedgerData | null>(null);
  const [offlineMode, setOfflineMode] = useState(false);

  // Photo Booster state
  const [photoResults, setPhotoResults] = useState<PhotoScoreResult[]>([]);
  const [photoBusy, setPhotoBusy] = useState(false);
  const [photoError, setPhotoError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [quota, setQuota] = useState(() => readPhotoQuota());
  const [proAmountUsd, setProAmountUsd] = useState("3");
  const [proShelterId, setProShelterId] = useState("shelter-selangor-01");
  const [proNotice, setProNotice] = useState<string | null>(null);

  // Sponsor a Pet state
  const [sponsorMode, setSponsorMode] = useState<"sponsor_onetime" | "sponsor_monthly">(
    "sponsor_monthly"
  );
  const [sponsorAmountUsd, setSponsorAmountUsd] = useState("15");
  const [donorAlias, setDonorAlias] = useState("Amina");
  const [sponsorNotice, setSponsorNotice] = useState<string | null>(null);
  const [sponsorError, setSponsorError] = useState<string | null>(null);

  // New pet profile check & campaign form
  const [profile, setProfile] = useState<PetProfileInput>(DEFAULT_PROFILE);
  const [profileScore, setProfileScore] = useState<{
    riskScore: number;
    estimatedMonthlyCareUsd: number;
  } | null>(null);
  const [profileBusy, setProfileBusy] = useState(false);
  const [publishShelterId, setPublishShelterId] = useState("shelter-selangor-01");
  const [publishGoalUsd, setPublishGoalUsd] = useState("180");
  const [publishStatus, setPublishStatus] = useState<{ ok: boolean; msg: string } | null>(null);

  useEffect(() => {
    setQuota(readPhotoQuota());
    loadModelConfig().then(setConfig).catch(() => {});
    fetchCampaignsAndShelters().then(async ({ shelters: s, campaigns: c, offline }) => {
      setShelters(s);
      setCampaigns(c);
      setOfflineMode(offline);
      if (s.length > 0) {
        setProShelterId(s[0].id);
        setPublishShelterId(s[0].id);
      }
      const l = await fetchLedger(s);
      setLedger(l);
    });
  }, []);

  async function refreshData() {
    if (offlineMode) return;
    const { shelters: s, campaigns: c, offline } = await fetchCampaignsAndShelters();
    setShelters(s);
    setCampaigns(c);
    setOfflineMode(offline);
    const l = await fetchLedger(s);
    setLedger(l);
  }

  function applyOfflineDonation(
    donation: NonNullable<Awaited<ReturnType<typeof submitCheckout>>["donation"]>
  ) {
    if (!offlineMode) return;
    if (donation.campaign_id && donation.status === "simulated_paid") {
      setCampaigns((prev) =>
        prev.map((c) =>
          c.id === donation.campaign_id
            ? { ...c, raised_cents: c.raised_cents + donation.amount_cents }
            : c
        )
      );
    }
    setLedger((prev) => {
      if (!prev) return prev;
      const totals = prev.totals_by_shelter.map((row) =>
        row.shelter_id === donation.shelter_id && donation.status === "simulated_paid"
          ? {
              ...row,
              gross_cents: row.gross_cents + donation.amount_cents,
              net_cents: row.net_cents + donation.net_cents,
              paid_count: row.paid_count + 1,
            }
          : row
      );
      const paidSum = totals.reduce((acc, r) => acc + r.gross_cents, 0);
      return {
        ...prev,
        totals_by_shelter: totals,
        recent_donations: [donation, ...prev.recent_donations].slice(0, 20),
        simulated_corporate_match_cents: Math.min(25_000, Math.round(paidSum * 0.1)),
      };
    });
  }

  async function handlePhotoUpload(files: FileList | null) {
    if (!files || files.length === 0) return;
    setPhotoError(null);
    setProNotice(null);

    const selected = Array.from(files).slice(0, 5);
    const current = readPhotoQuota();
    if (!current.unlocked && current.used + selected.length > FREE_DAILY_LIMIT) {
      setPhotoError(
        `Daily free limit reached. Support a shelter on the right to unlock unlimited photo checks today.`
      );
      return;
    }

    setPhotoBusy(true);
    try {
      const scored: PhotoScoreResult[] = [];
      for (const file of selected) {
        const res = await scorePhotoInBrowser(file);
        scored.push(res);
      }
      // Rank by fewer detected framing issues first (Pawpularity RMSE is ~19.3, so raw 1-2 pt gaps are noise), then Pawpularity score.
      const issueCount = (r: PhotoScoreResult) =>
        r.tips[0] === "No major framing issues detected." ? 0 : r.tips.length;
      scored.sort((a, b) => issueCount(a) - issueCount(b) || b.pawpularity - a.pawpularity);
      photoResults.forEach((r) => URL.revokeObjectURL(r.previewUrl));
      setPhotoResults(scored);

      const nextQuota = { ...current, used: current.used + scored.length };
      setQuota(nextQuota);
      savePhotoQuota(nextQuota);
    } catch (err) {
      setPhotoError(err instanceof Error ? err.message : "Could not score the selected image.");
    } finally {
      setPhotoBusy(false);
    }
  }

  async function handleTrySamplePhotos() {
    setPhotoError(null);
    setProNotice(null);
    setPhotoBusy(true);
    try {
      const names = ["dog-clear.jpg", "dog-far.jpg", "dog-dark-blurry.jpg"];
      const dt = new DataTransfer();
      for (const name of names) {
        const res = await fetch(`/demo/${name}`);
        if (!res.ok) throw new Error(`Could not load sample photo ${name}.`);
        const blob = await res.blob();
        dt.items.add(new File([blob], name, { type: "image/jpeg" }));
      }
      await handlePhotoUpload(dt.files);
    } catch (err) {
      setPhotoError(err instanceof Error ? err.message : "Could not load sample photos.");
      setPhotoBusy(false);
    }
  }

  async function handleProPackCheckout() {
    setPhotoError(null);
    setProNotice(null);
    const cents = Math.round(Number(proAmountUsd) * 100);
    if (!Number.isInteger(cents) || cents < 100) {
      setPhotoError("Please enter at least $1 to support a shelter.");
      return;
    }

    const res = await submitCheckout({
      flow_type: "pro_pack",
      amount_cents: cents,
      shelter_id: proShelterId,
      donor_alias: donorAlias || "Kind Supporter",
    });
    if (!res.ok) {
      setPhotoError(res.error || "Checkout failed. Please try again.");
      return;
    }

    const shelterName = shelters.find((s) => s.id === proShelterId)?.name ?? "your chosen shelter";
    const unlocked = { ...readPhotoQuota(), unlocked: true };
    setQuota(unlocked);
    savePhotoQuota(unlocked);
    setProNotice(
      `Thank you! $${(cents / 100).toFixed(2)} allocated to ${shelterName}. Unlimited photo checks are unlocked for today.`
    );
    if (res.donation) applyOfflineDonation(res.donation);
    await refreshData();
  }

  async function handleSponsor(campaign: Campaign) {
    setSponsorError(null);
    setSponsorNotice(null);
    const cents = Math.round(Number(sponsorAmountUsd) * 100);
    if (!Number.isInteger(cents) || cents < 100) {
      setSponsorError("Please enter at least $1 to sponsor a pet.");
      return;
    }

    const res = await submitCheckout({
      flow_type: sponsorMode,
      amount_cents: cents,
      shelter_id: campaign.shelter_id,
      campaign_id: campaign.id,
      donor_alias: donorAlias || "Kind Supporter",
    });
    if (!res.ok) {
      setSponsorError(res.error || "Sponsorship failed. Please try again.");
      return;
    }

    const label = sponsorMode === "sponsor_monthly" ? "monthly" : "one-time";
    setSponsorNotice(
      `Thank you! Your ${label} sponsorship of $${(cents / 100).toFixed(2)} for ${campaign.pet_name} is recorded.`
    );
    if (res.donation) applyOfflineDonation(res.donation);
    await refreshData();
  }

  async function handleScoreFreshProfile() {
    setPublishStatus(null);
    setProfileBusy(true);
    try {
      const scored = await scorePetProfileInBrowser(profile);
      setProfileScore(scored);
      setPublishGoalUsd(String(Math.max(30, Math.round(scored.estimatedMonthlyCareUsd * 3))));
    } catch (err) {
      setPublishStatus({
        ok: false,
        msg: err instanceof Error ? err.message : "Could not evaluate this pet profile.",
      });
    } finally {
      setProfileBusy(false);
    }
  }

  async function handlePublishCampaign() {
    setPublishStatus(null);
    let scored = profileScore;
    if (!scored) {
      scored = await scorePetProfileInBrowser(profile);
      setProfileScore(scored);
    }

    const res = await publishCampaign({
      pet_name: profile.petName.trim() || "Unnamed Rescue",
      species: profile.species,
      age_months: profile.ageMonths === "" ? 12 : Number(profile.ageMonths),
      risk_score: scored.riskScore,
      goal_cents: Math.max(100, Math.round(Number(publishGoalUsd || 100) * 100)),
      shelter_id: publishShelterId,
      description:
        profile.description.trim() ||
        "Rescue pet awaiting adoption and monthly care sponsorship.",
    });

    if (!res.ok) {
      setPublishStatus({ ok: false, msg: res.error || "Could not publish campaign." });
      return;
    }

    setPublishStatus({
      ok: true,
      msg: `Campaign published for ${res.campaign?.pet_name}.`,
    });
    if (offlineMode && res.campaign) {
      const shelterName = shelters.find((s) => s.id === publishShelterId)?.name ?? "Selected Shelter";
      const stateName = shelters.find((s) => s.id === publishShelterId)?.state ?? "Malaysia";
      const created: Campaign = {
        ...res.campaign,
        shelter_name: shelterName,
        state_name: stateName,
        estimated_monthly_care_usd: scored.estimatedMonthlyCareUsd,
      };
      setCampaigns((prev) => [created, ...prev].sort((a, b) => b.risk_score - a.risk_score));
    }
    await refreshData();
  }

  const totalRaisedCents = (ledger?.totals_by_shelter ?? []).reduce(
    (sum, r) => sum + r.gross_cents,
    0
  );

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <svg width="26" height="26" viewBox="0 0 24 24" fill="none" aria-hidden="true">
            <circle cx="7" cy="8.5" r="2.2" fill="currentColor" />
            <circle cx="12" cy="6.2" r="2.2" fill="currentColor" />
            <circle cx="17" cy="8.5" r="2.2" fill="currentColor" />
            <path
              d="M12 10.5c-3.4 0-6 2.6-6 5.4 0 1.7 1.3 2.9 3 2.9 1.2 0 2-.5 3-.5s1.8.5 3 .5c1.7 0 3-1.2 3-2.9 0-2.8-2.6-5.4-6-5.4z"
              fill="#C85A32"
            />
          </svg>
          PawFund
        </div>
        <nav className="nav" aria-label="Main navigation">
          <button
            type="button"
            className={`nav-btn ${tab === "booster" ? "active" : ""}`}
            onClick={() => setTab("booster")}
          >
            Photo Booster
          </button>
          <button
            type="button"
            className={`nav-btn ${tab === "sponsor" ? "active" : ""}`}
            onClick={() => setTab("sponsor")}
          >
            Sponsor a Pet
          </button>
          <button
            type="button"
            className={`nav-btn ${tab === "ledger" ? "active" : ""}`}
            onClick={() => setTab("ledger")}
          >
            Shelter Ledger
          </button>
        </nav>
      </header>

      <main>
        {tab === "booster" && (
          <section aria-label="Photo Booster">
            <div className="page-head">
              <h1>Pick the best cover photo</h1>
              <p>
                Compare up to five pet photos at once to choose the clearest cover image and get
                quick framing suggestions.
              </p>
            </div>

            <div className="panel">
              <div className="split-2">
                <div>
                  <label
                    htmlFor="photo-upload"
                    className={`dropzone ${dragging ? "dragging" : ""}`}
                    onDragOver={(e) => {
                      e.preventDefault();
                      setDragging(true);
                    }}
                    onDragLeave={() => setDragging(false)}
                    onDrop={(e) => {
                      e.preventDefault();
                      setDragging(false);
                      handlePhotoUpload(e.dataTransfer.files);
                    }}
                  >
                    <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#1B4332" strokeWidth="1.8" aria-hidden="true">
                      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" strokeLinecap="round" strokeLinejoin="round" />
                      <polyline points="17 8 12 3 7 8" strokeLinecap="round" strokeLinejoin="round" />
                      <line x1="12" y1="3" x2="12" y2="15" strokeLinecap="round" />
                    </svg>
                    <span className="dropzone-title">
                      {photoBusy ? "Analyzing your photos..." : "Drop pet photos here or click to browse"}
                    </span>
                    <span className="dropzone-sub">
                      JPG, PNG, or WebP · Up to 5 photos ·{" "}
                      {quota.unlocked
                        ? "Unlimited checks unlocked today"
                        : `${Math.max(0, FREE_DAILY_LIMIT - quota.used)} of ${FREE_DAILY_LIMIT} free checks left today`}
                    </span>
                    <input
                      id="photo-upload"
                      type="file"
                      accept="image/*"
                      multiple
                      disabled={photoBusy}
                      onChange={(e) => handlePhotoUpload(e.target.files)}
                    />
                  </label>
                  <div style={{ marginTop: "0.75rem", display: "flex", justifyContent: "flex-end" }}>
                    <button
                      type="button"
                      className="btn btn-ghost"
                      disabled={photoBusy}
                      onClick={handleTrySamplePhotos}
                    >
                      Try 3 sample photos
                    </button>
                  </div>
                </div>

                <div className="split-divider">
                  <h2 className="section-title">Support a shelter for unlimited checks</h2>
                  <p className="section-sub">
                    Pay what you want to unlock unlimited photo checks today. Net proceeds go
                    straight to the shelter you choose.
                  </p>

                  <div className="chips" role="group" aria-label="Quick contribution amounts">
                    {["3", "5", "10"].map((amt) => (
                      <button
                        key={amt}
                        type="button"
                        className={`chip ${proAmountUsd === amt ? "selected" : ""}`}
                        onClick={() => setProAmountUsd(amt)}
                      >
                        ${amt}
                      </button>
                    ))}
                  </div>

                  <div className="field">
                    <label htmlFor="pro-amount">Custom amount in USD</label>
                    <input
                      id="pro-amount"
                      type="number"
                      min="1"
                      step="1"
                      value={proAmountUsd}
                      onChange={(e) => setProAmountUsd(e.target.value)}
                    />
                  </div>

                  <div className="field">
                    <label htmlFor="pro-shelter">Beneficiary shelter</label>
                    <select
                      id="pro-shelter"
                      value={proShelterId}
                      onChange={(e) => setProShelterId(e.target.value)}
                    >
                      {shelters.map((s) => (
                        <option key={s.id} value={s.id}>
                          {s.name} — {s.state}
                        </option>
                      ))}
                    </select>
                  </div>

                  <button type="button" className="btn" onClick={handleProPackCheckout}>
                    Unlock Unlimited Today
                  </button>
                </div>
              </div>

              {photoError && (
                <div className="alert-error" role="alert">
                  {photoError}
                </div>
              )}
              {proNotice && (
                <div className="alert-ok" role="status">
                  {proNotice}
                </div>
              )}
            </div>

            {photoResults.length > 0 && (
              <div className="grid-3">
                {photoResults.map((item, idx) => (
                  <article key={item.fileName + idx} className="pet-tile" data-testid="photo-result">
                    <img src={item.previewUrl} alt={item.fileName} className="pet-media" />
                    <div className="pet-body">
                      <div className="row-between">
                        <span className="pet-name">
                          {idx === 0 ? "Best Cover Pick" : `Option ${idx + 1}`}
                        </span>
                        <span className={`tag ${idx === 0 ? "tag-top" : ""}`}>
                          {item.pawpularity.toFixed(1)} / 100
                        </span>
                      </div>
                      <div className="meta">{item.fileName}</div>
                      <ul className="tips-list">
                        {item.tips.map((tip) => (
                          <li key={tip}>{tip}</li>
                        ))}
                      </ul>
                    </div>
                  </article>
                ))}
              </div>
            )}
          </section>
        )}

        {tab === "sponsor" && (
          <section aria-label="Sponsor a Pet">
            <div className="page-head">
              <h1>Sponsor the pets most likely to wait longest</h1>
              <p>
                Pets at the top are the ones predicted most likely to remain in a shelter past 100
                days. Choose a monthly or one-time gift to cover food and veterinary care.
              </p>
            </div>

            <div className="toolbar">
              <div className="field">
                <label htmlFor="sponsor-mode">Gift frequency</label>
                <select
                  id="sponsor-mode"
                  value={sponsorMode}
                  onChange={(e) =>
                    setSponsorMode(e.target.value as "sponsor_onetime" | "sponsor_monthly")
                  }
                >
                  <option value="sponsor_monthly">Monthly sponsorship</option>
                  <option value="sponsor_onetime">One-time gift</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="sponsor-amount">Amount in USD</label>
                <input
                  id="sponsor-amount"
                  type="number"
                  min="1"
                  value={sponsorAmountUsd}
                  onChange={(e) => setSponsorAmountUsd(e.target.value)}
                />
              </div>
              <div className="field" style={{ flex: 1 }}>
                <label htmlFor="donor-alias">Name on public ledger</label>
                <input
                  id="donor-alias"
                  value={donorAlias}
                  onChange={(e) => setDonorAlias(e.target.value)}
                />
              </div>
            </div>

            {sponsorError && (
              <div className="alert-error" role="alert" style={{ marginBottom: "1rem" }}>
                {sponsorError}
              </div>
            )}
            {sponsorNotice && (
              <div className="alert-ok" role="status" style={{ marginBottom: "1rem" }}>
                {sponsorNotice}
              </div>
            )}

            <div className="grid-3" style={{ marginBottom: "2rem" }}>
              {campaigns.map((c) => {
                const pct = Math.min(
                  100,
                  Math.round((c.raised_cents / Math.max(1, c.goal_cents)) * 100)
                );
                const careUsd =
                  c.estimated_monthly_care_usd ??
                  (config ? estimateMonthlyCareUsd(config, c.species, c.age_months, 1) : 40);
                return (
                  <article key={c.id} className="pet-tile" data-testid="campaign-card">
                    <img
                      src={c.image_url || `/pets/${c.species === 2 ? "cat" : "dog"}-1.svg`}
                      alt={c.pet_name}
                      className="pet-media"
                    />
                    <div className="pet-body">
                      <div className="row-between">
                        <span className="pet-name">{c.pet_name}</span>
                        <span className="tag">{Math.round(c.risk_score * 100)}% long-stay risk</span>
                      </div>
                      <div className="meta">
                        {c.species === 2 ? "Cat" : "Dog"} · {formatAge(c.age_months)} ·{" "}
                        {c.shelter_name}
                      </div>
                      <p className="desc">{c.description}</p>
                      <div className="progress-track" aria-label="Funding progress">
                        <div className="progress-fill" style={{ width: `${pct}%` }} />
                      </div>
                      <div className="row-between meta">
                        <span>
                          ${(c.raised_cents / 100).toFixed(0)} of ${(c.goal_cents / 100).toFixed(0)}{" "}
                          raised
                        </span>
                        <span>Est. ${careUsd.toFixed(0)}/mo care</span>
                      </div>
                      <button
                        type="button"
                        className="btn btn-warm"
                        style={{ marginTop: "0.35rem" }}
                        onClick={() => handleSponsor(c)}
                      >
                        Sponsor {c.pet_name} · ${sponsorAmountUsd}
                      </button>
                    </div>
                  </article>
                );
              })}
            </div>

            <div className="panel">
              <h2 className="section-title">List a rescue pet for sponsorship</h2>
              <p className="section-sub">
                Estimate how long a pet may wait for adoption and publish a verified shelter
                campaign. External links and personal bank numbers are not allowed.
              </p>

              <div className="grid-form">
                <div className="field">
                  <label htmlFor="pet-name">Pet name</label>
                  <input
                    id="pet-name"
                    value={profile.petName}
                    placeholder="e.g., Milo"
                    onChange={(e) => setProfile({ ...profile, petName: e.target.value })}
                  />
                </div>
                <div className="field">
                  <label htmlFor="pet-species">Species</label>
                  <select
                    id="pet-species"
                    value={profile.species}
                    onChange={(e) => setProfile({ ...profile, species: Number(e.target.value) })}
                  >
                    <option value={1}>Dog</option>
                    <option value={2}>Cat</option>
                  </select>
                </div>
                <div className="field">
                  <label htmlFor="pet-age">Age in months</label>
                  <input
                    id="pet-age"
                    type="number"
                    min="0"
                    value={profile.ageMonths}
                    onChange={(e) =>
                      setProfile({
                        ...profile,
                        ageMonths: e.target.value === "" ? "" : Number(e.target.value),
                      })
                    }
                  />
                </div>
                <div className="field">
                  <label htmlFor="pet-health">Health</label>
                  <select
                    id="pet-health"
                    value={profile.health}
                    onChange={(e) => setProfile({ ...profile, health: Number(e.target.value) })}
                  >
                    <option value={1}>Healthy</option>
                    <option value={2}>Minor care needed</option>
                    <option value={3}>Ongoing medical care</option>
                  </select>
                </div>
                <div className="field">
                  <label htmlFor="pet-shelter">Verified shelter</label>
                  <select
                    id="pet-shelter"
                    value={publishShelterId}
                    onChange={(e) => setPublishShelterId(e.target.value)}
                  >
                    {shelters.map((s) => (
                      <option key={s.id} value={s.id}>
                        {s.name} — {s.state}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="field">
                  <label htmlFor="pet-goal">Funding goal in USD</label>
                  <input
                    id="pet-goal"
                    type="number"
                    min="1"
                    value={publishGoalUsd}
                    onChange={(e) => setPublishGoalUsd(e.target.value)}
                  />
                </div>
              </div>

              <div className="field">
                <label htmlFor="pet-desc">Story and care needs</label>
                <textarea
                  id="pet-desc"
                  rows={2}
                  value={profile.description}
                  placeholder="Share temperament, medical care, and what sponsorship covers..."
                  onChange={(e) => setProfile({ ...profile, description: e.target.value })}
                />
              </div>

              <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap", alignItems: "center" }}>
                <button
                  type="button"
                  className="btn btn-ghost"
                  disabled={profileBusy}
                  onClick={handleScoreFreshProfile}
                >
                  {profileBusy ? "Checking..." : "Check Long-Stay Risk"}
                </button>
                <button type="button" className="btn" onClick={handlePublishCampaign}>
                  Publish Campaign
                </button>
                {profileScore && (
                  <span className="tag" data-testid="profile-risk-output">
                    Long-stay risk: {(profileScore.riskScore * 100).toFixed(1)}% · Est. $
                    {profileScore.estimatedMonthlyCareUsd.toFixed(0)}/mo care
                  </span>
                )}
              </div>

              {publishStatus && (
                <div
                  className={publishStatus.ok ? "alert-ok" : "alert-error"}
                  role={publishStatus.ok ? "status" : "alert"}
                >
                  {publishStatus.msg}
                </div>
              )}
            </div>
          </section>
        )}

        {tab === "ledger" && (
          <section aria-label="Shelter Ledger">
            <div className="page-head">
              <h1>Transparent shelter ledger</h1>
              <p>
                Every completed gift is tracked by verified shelter. Suspicious activity is held
                for review and excluded from totals.
              </p>
            </div>

            <div className="stats-strip">
              <div className="stat-box">
                <div className="stat-label">Total Recorded</div>
                <div className="stat-value">${(totalRaisedCents / 100).toFixed(2)}</div>
              </div>
              <div className="stat-box">
                <div className="stat-label">Partner Matching</div>
                <div className="stat-value">
                  ${((ledger?.simulated_corporate_match_cents ?? 0) / 100).toFixed(2)}
                </div>
              </div>
              <div className="stat-box">
                <div className="stat-label">Verified Shelters</div>
                <div className="stat-value">{shelters.length}</div>
              </div>
            </div>

            <div className="panel">
              <h2 className="section-title">Totals by shelter</h2>
              <table>
                <thead>
                  <tr>
                    <th>Shelter</th>
                    <th>State</th>
                    <th>Gifts</th>
                    <th>Gross</th>
                    <th>Net to Shelter</th>
                  </tr>
                </thead>
                <tbody>
                  {(ledger?.totals_by_shelter ?? []).map((row) => (
                    <tr key={row.shelter_id}>
                      <td>{row.shelter_name}</td>
                      <td>{row.state}</td>
                      <td>{row.paid_count}</td>
                      <td>${(row.gross_cents / 100).toFixed(2)}</td>
                      <td>${(row.net_cents / 100).toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="panel">
              <h2 className="section-title">Recent gifts</h2>
              <table>
                <thead>
                  <tr>
                    <th>Supporter</th>
                    <th>Type</th>
                    <th>Amount</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {(ledger?.recent_donations ?? []).length === 0 ? (
                    <tr>
                      <td colSpan={4} className="meta">
                        No gifts recorded yet. Sponsor a pet or unlock Photo Booster to see entries
                        appear live.
                      </td>
                    </tr>
                  ) : (
                    ledger!.recent_donations.map((d) => (
                      <tr key={d.id}>
                        <td>{d.donor_alias}</td>
                        <td>{formatFlow(d.flow_type)}</td>
                        <td>${(d.amount_cents / 100).toFixed(2)}</td>
                        <td>{formatStatus(d.status)}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </main>

      <footer className="footer-note">
        <span>
          Test-mode demo: payments are simulated with no real charges. Photo tips are visual
          framing guidance and are not proven to increase donations.
        </span>
        <span>Photo and profile checks run in your browser</span>
      </footer>
    </div>
  );
}
