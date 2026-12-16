# PawFund — Client-Side AI Digital Fundraising System for Rescue Pets

> Competition submission for **[PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good)** (Kaggle Research Hackathon, $50,000 total prize pool).
> **Goal:** Deliver a working, purely digital fundraising system powered by honestly validated machine learning that runs inference inside the user's browser at near-zero operating cost (~$1.00/month per 1,000 MAU).

| | |
|---|---|
| **Final Submission Deadline** | **February 28, 2027, 23:59 UTC** (March 1, 2027, 06:59 GMT+7) |
| **Submission Format** | 1 Kaggle Writeup (`<= 1,500` words) per team + YouTube walkthrough (`<= 3 min`) + Public end-to-end Kaggle Notebook + Live working demo link + Public GitHub repository |
| **Anticipated Winners Announcement** | April 30, 2027 |
| **Licenses** | Code: **[MIT](LICENSE)** · Documentation & Writeup: **[CC BY 4.0](LICENSE-docs)** |
| **Target Tracks** | Main Track + **Budget Deployment Award** (secondary fit: Premium Feature Award) |

---

## Table of Contents
1. [Competition Summary](#1-competition-summary)
2. [Mandatory Eligibility Requirements](#2-mandatory-eligibility-requirements)
3. [Scoring Rubric & Strategy](#3-scoring-rubric--strategy)
4. [Product Design: PawFund](#4-product-design-pawfund)
5. [Datasets, Usage Terms & Licensing Risks](#5-datasets-usage-terms--licensing-risks)
6. [Machine Learning Models & Honest Validation](#6-machine-learning-models--honest-validation)
7. [System Architecture](#7-system-architecture)
8. [Repository Structure](#8-repository-structure)
9. [Installation, Training & Running Locally](#9-installation-training--running-locally)
10. [Operating Cost & Unit Economics per 1,000 MAU](#10-operating-cost--unit-economics-per-1000-mau)
11. [Anti-Bot, Anti-Scam & Fraud Safeguards](#11-anti-bot-anti-scam--fraud-safeguards)
12. [Project Roadmap](#12-project-roadmap)
13. [Writeup & Walkthrough Video Plan](#13-writeup--walkthrough-video-plan)
14. [Pre-Submission Checklist](#14-pre-submission-checklist)
15. [Competition Rule Compliance](#15-competition-rule-compliance)
16. [Licenses & Citation](#16-licenses--citation)

---

## 1. Competition Summary

**Challenge:** Build a working digital fundraising system backed by data science or machine learning to help PetFinder.my, animal shelters, and individual rescuers raise funds online sustainably. The system may be a standalone web/mobile app or an integratable component, plugin, or service.

**Prize Tracks**

| Award | Prize | Focus |
|---|---:|---|
| Main Track (1st / 2nd / 3rd) | $20,000 / $10,000 / $5,000 | Highest overall 100-point rubric score |
| **Budget Deployment Award** | $5,000 | Highest-scoring system with near-zero hosting and inference cost (classical ML, browser ONNX/WebGPU, static hosting) |
| Community Engagement Award | $5,000 | Best data-backed system turning verified community engagement into funding with bot/abuse filtering |
| Premium Feature Award | $5,000 | Best digital tool pet owners willingly pay or donate a few dollars to use |

Teams are eligible for both a Main Track prize and a Category Award.

**Judging Process:** Reviewers first screen all eligible entries on their **<= 3-minute demo video** to shortlist the **Top 100** for technical verification, then score shortlisted entries across all five rubric categories.

**Judges:** Andy Koh (Founder & CEO, PetFinder.my), Martyna Plomecka (Research Scientist, Google DeepMind), Kelvin Cheah (General Manager, SPCA Selangor), TP Lim (Founder & President, Jane Goodall's Roots & Shoots Malaysia), Benjamin Minixhofer (PetFinder.my AI Task Force).

---

## 2. Mandatory Eligibility Requirements

Missing any item below makes an entry ineligible:

- **Live Working System:** Publicly accessible link (or judge-gated link if paid APIs are used) that judges can test on fresh inputs through the judging period.
- **Public Kaggle Notebook:** Runs end-to-end (`notebooks/pawfund_kaggle.ipynb`) and contains the data analysis and models backing the system.
- **Purely Digital Fundraising:** No physical merchandise, warehousing, or shipping logistics.
- **No Live Scraping:** Never scrape, crawl, or send automated requests to live `petfinder.my` endpoints, and never copy live listing data.
- **Kaggle Writeup (`<= 1,500` words):** Submitted before the deadline with cover image, product screenshots, YouTube walkthrough (`<= 3 min`), public Notebook, live demo + GitHub links, payer/payout explanation, simulated vs. real disclosure, validation results, and monthly cost per 1,000 MAU vs. projected funds raised.

> **Demo Credentials Security Rule:** Never put API keys, passwords, or secrets in the Writeup or any attached Notebook (attached notebooks become public at close). PawFund's live demo is designed to work **publicly without mandatory login**, protected by rate limits and `DEMO_DAILY_QUOTA`. If judge-only credentials are ever required, place them in a **separate private Kaggle Notebook**, share it with **Mongrel Jedi** and **Martyna Plomecka** as collaborators, and link to it from the Writeup without attaching it.

---

## 3. Scoring Rubric & Strategy

Each category is graded 0–4 and scaled to its weight (`grade / 4 * weight`):

| Category | Weight | How PawFund Addresses It |
|---|---:|---|
| **Data Science & Modeling** | 30% | 4 real models (Pawpularity CNN, Adoption Risk LightGBM, Synthetic Fraud Detector, Monte Carlo Simulator). Strict `GroupKFold(RescuerID)` with zero overlap, baselines, calibration, and honest subgroup error analysis. |
| **Impact & Viability** | 30% | Two direct digital funding paths (PWYW Photo Booster Pro Pack + Sponsor-a-Long-Stayer) plus simulated corporate matching, atomic rate limits, anti-scam text sanitization, and `held_review` fraud quarantine. |
| **Functionality & UX** | 20% | Fresh image uploads and pet profile forms score live in browser memory (`pawpularity.onnx`, `adoption.onnx`), with clean inline fallbacks for corrupt/non-image files, blank numeric inputs, and offline static mode. |
| **Operating Cost & Margin** | 10% | Client-side ONNX Runtime Web inference ($0 GPU/API cost) + Cloudflare Pages/Workers/D1 free tier (~$1.00/mo per 1,000 MAU vs. $95–$683 projected monthly gross). |
| **Writeup & Demo Video** | 10% | Concise English Writeup (`docs/WRITEUP.md`, `<= 1,500` words) paired with a narrated `<= 3 min` walkthrough video (`docs/VIDEO_SCRIPT.md`). |

---

## 4. Product Design: PawFund

### 4.1 Core Insight
A standalone "Donate Now" button rarely inspires action, while small rescues cannot afford recurring GPU or LLM API bills. In PetFinder.my's Adoption Prediction dataset, **28.0% of listed pets (4,197 of 14,993) remain unadopted after 100 days** (`AdoptionSpeed == 4`). PawFund turns zero-cost browser AI tools into direct funding prioritized toward these long-stayers.

### 4.2 Delivered Modules (MVP)

| Module | User | Underlying ML | Fundraising Hook |
|---|---|---|---|
| **1. Photo Booster** | Rescuers & pet owners | `pawpularity.onnx` (4.62 MB INT8 MobileNetV3, browser WASM) — ranks cover-photo candidates and outputs 12-flag visual framing tips | 3 free scores/day; pay-what-you-want **Pro Pack** (suggested $3), 100% of net proceeds routed to a user-selected verified shelter |
| **2. Sponsor-a-Long-Stayer** | Animal lovers & rescuers | `adoption.onnx` (0.38 MB LightGBM, browser WASM) — estimates `P(AdoptionSpeed == 4)` and monthly care cost on fresh profiles | Priority-ranked long-stayer feed with progress bars and one-time or monthly sponsorship checkout |
| **3. Transparent Shelter Ledger** | Donors & shelters | Worker anti-fraud rules mirroring Model C | Public per-shelter gross/net totals (`simulated_paid` only; `held_review` excluded) + simulated 10% corporate matching |

*Deferred scope:* Module 3 (**Story Studio**) from early brainstorming was deliberately deferred under `/ponytail` discipline to keep the product focused and bloat-free.

> **Honest Scope Disclosure:** Photo Booster composition tips reflect visual framing patterns learned from historical page-view engagement. We do **not** claim that photo tips increase donations without controlled experimental evidence.

### 4.3 Payment Flow (Simulated vs. Real)
```mermaid
flowchart LR
    U["Donors & Pet Owners"] -- "Sponsor / Pro Pack" --> P["Stripe Test Mode (SIMULATED)"]
    C["Corporate Sponsor"] -- "10% Matching Pool (SIMULATED)" --> P
    P -- "Minus ~2.9% + $0.30 card fee" --> L["D1 Donation Ledger (REAL)"]
    L -- "Periodic payout (SIMULATED)" --> S["Verified Shelters & Rescuers"]
    L -- "Optional 0-5% sustainability fee" --> PF["PetFinder.my"]
```

---

## 5. Datasets, Usage Terms & Licensing Risks

### 5.1 Local Starter Datasets (Excluded from Git)
- **`petfinder-adoption-prediction/`** — 14,993 labeled train profiles (`train/train.csv`, 24 cols, 5,595 unique `RescuerID`s; `AdoptionSpeed` counts `{0: 410, 1: 3090, 2: 4037, 3: 3259, 4: 4197}`; 84.5% `Fee == 0`), 3,972 test rows, 58,311 train JPGs, Google Vision metadata JSONs, Google NL sentiment JSONs, and Breed/Color/State label CSVs.
- **`petfinder-pawpularity-score/`** — 9,912 train images (`train.csv` with 12 binary composition flags + `Pawpularity` 1–100, mean `38.04`, std `20.59`, median `33`) and 8 sample test images.

### 5.2 Usage Terms & Explicit Licensing Risk Flags
Both Kaggle datasets are governed by **Kaggle Competition Rules** (*competition participation and non-commercial / academic research use only; redistribution prohibited*).
- **Redistribution Risk (Mitigated):** `petfinder-*/` folders are gitignored and never copied to `web/public/`. The web demo uses synthetic profiles (`web/public/data/demo_pets.json`) and local SVG illustrations (`web/public/pets/*.svg`).
- **Commercial Reuse Risk (Flagged):** While PawFund's code is MIT-licensed and PetFinder.my owns its datasets, external organizations deploying PawFund commercially outside PetFinder.my must retrain Model A and Model B on their own licensed data. See [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md) for the full dataset, pretrained weight, and dependency license inventory.

---

## 6. Machine Learning Models & Honest Validation

All hyperparameters, scalers, TF-IDF/SVD transformers, and rescuer counts are fit **strictly inside training folds**. Every figure below is measured in [`reports/metrics.json`](reports/metrics.json) and reproducible via [`notebooks/pawfund_kaggle.ipynb`](notebooks/pawfund_kaggle.ipynb).

### 6.1 Model A — Pawpularity & 12 Composition Flags (`src/pawfund/train_pawpularity.py`)
- **Backbone:** `mobilenetv3_large_100` (`timm`, Apache-2.0), image-only multi-task head (Pawpularity + 12 flags), dynamic INT8 ONNX export (`web/public/models/pawpularity.onnx`, **4.62 MB**, max diff `0.030`).
- **5-Fold StratifiedKFold (10 quantile bins):**
  - Mean baseline RMSE: `20.5912` · RidgeCV (12 ground-truth flags) RMSE: `20.5945`
  - **Model A RMSE: `19.2736`** · Spearman $\rho = 0.3034$ · Pairwise accuracy: **`60.4%`** (10,000 OOF pairs)
  - Subgroup RMSE: Cat proxy `17.00`, Dog proxy `21.03`, `Eyes=1` `18.83`, `Blur=1` `19.49`, `Collage=1` `19.83`, `Human=1` `19.87`.

### 6.2 Model B — Long-Stayer Risk & Adoption Speed (`src/pawfund/train_adoption.py`)
- **CV Invariant:** Strict 5-fold `GroupKFold(RescuerID)` with automated assertion confirming **zero `RescuerID` overlap** between train and validation folds.

| Pipeline (5-Fold `GroupKFold(RescuerID)`) | ROC-AUC | PR-AUC | Brier Score | Ordinal QWK | ONNX Size |
|---|---:|---:|---:|---:|---:|
| Majority-Class Baseline | 0.5000 | — | 0.2020 | 0.0000 | — |
| Logistic Regression Baseline | 0.6810 | 0.4577 | 0.1850 | 0.2062 | — |
| **LightGBM Full Research** (tabular + TF-IDF/SVD + NL + Vision) | **0.7279** | **0.5182** | **0.1746** (ECE 0.0257) | **0.3469** | — |
| **LightGBM Browser** (26 numeric form features) | **0.7336** | **0.5106** | **0.1865** | — | **0.38 MB** (diff `1e-7`) |

Subgroup fairness metrics (Dogs vs. Cats, age buckets, `has_photo`, description length, mixed breed, top Malaysian states) are plotted in `reports/adoption_subgroups.png` and `reports/adoption_calibration.png`.

### 6.3 Model C — Bot & Card-Testing Detection (`src/pawfund/fraud.py`)
Evaluated on **seeded synthetic logs** (`scripts/make_synthetic.py --seed 42`, `is_synthetic: true`, 400 sessions, 15% bots). `IsolationForest` + deterministic velocity/device/micro-burst rules achieve **94.1% precision, 88.9% recall, 0.914 F1, and 0.98% FPR** on the synthetic benchmark.

### 6.4 Model D — Monte Carlo Fundraising Simulation (`src/pawfund/simulate.py`)
10,000 runs per 1,000 MAU (`seed=42`) anchored to M+R Benchmarks 2024 and Blackbaud Institute public reports (see Section 10).

---

## 7. System Architecture

```mermaid
flowchart TD
    subgraph Browser["User Browser (Zero-Cost Client Inference)"]
        UI["Next.js Static Export (web/out)"]
        ORT["ONNX Runtime Web (WASM): pawpularity.onnx, adoption.onnx"]
        UI --> ORT
    end
    subgraph Edge["Cloudflare Free Tier"]
        CDN["Cloudflare Pages: HTML, JS, SVG, ONNX, /ort/ WASM"]
        API["Cloudflare Worker: sanitize, atomic rate limit, fraud rules"]
        DB[("Cloudflare D1: shelters, campaigns, donations, events")]
    end
    PAY["Stripe Test Mode (SIMULATED)"]
    UI --> CDN
    UI --> API
    API --> DB
    API --> PAY
```

---

## 8. Repository Structure

```text
PetFinder/
├── README.md                          # Complete English project & competition guide
├── LICENSE                            # MIT License (source code)
├── LICENSE-docs                       # CC BY 4.0 License (documentation & writeup)
├── .gitignore                         # Excludes petfinder-*/ data, secrets, build outputs
├── pyproject.toml & requirements.txt  # Python ML package & pinned dependencies
├── scripts/
│   └── make_synthetic.py              # Deterministic synthetic shelters, campaigns, bot logs
├── src/pawfund/                       # ML training, ONNX export, fraud, simulation, evaluation
├── notebooks/
│   ├── 01_eda.ipynb                   # Dataset EDA
│   ├── 02_pawpularity_model.ipynb     # Model A validation & baselines
│   ├── 03_adoption_risk_model.ipynb   # Model B GroupKFold validation & fairness
│   ├── 04_fraud_detection.ipynb       # Model C synthetic fraud benchmark
│   ├── 05_fundraising_simulation.ipynb# Model D Monte Carlo unit economics
│   └── pawfund_kaggle.ipynb           # Standalone end-to-end Kaggle notebook
├── worker/                            # Cloudflare Worker API, D1 schema/seed, Miniflare tests
├── web/                               # Next.js static export, browser ONNX, SVG pets, Playwright config
├── tests/                             # pytest (ML, leakage, notebooks, compliance) + Playwright E2E
└── docs/
    ├── WRITEUP.md                     # Kaggle Writeup (<= 1,500 words)
    ├── VIDEO_SCRIPT.md                # Walkthrough script (<= 3 minutes)
    ├── COST_MODEL.md                  # Monthly cost per 1,000 MAU vs. projections
    └── DATA_SOURCES.md                # Dataset terms, risk flags, and license inventory
```

---

## 9. Installation, Training & Running Locally

### 9.1 Prerequisites
- Python 3.10+ (tested on 3.12), Node.js 20+ (tested on 25), optional CUDA GPU (or free Kaggle GPU).
- Local competition folders `petfinder-adoption-prediction/` and `petfinder-pawpularity-score/` placed at the repository root (not committed to git).

### 9.2 ML Pipeline, ONNX Export & Python Tests (PowerShell)
```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .

python scripts/make_synthetic.py --seed 42 --out-dir data/synthetic --demo-out web/public/data/demo_pets.json
python -m pawfund.train_pawpularity --data petfinder-pawpularity-score --folds 5 --epochs 4 --seed 42 --artifacts-dir reports/artifacts
python -m pawfund.train_adoption --data petfinder-adoption-prediction --cv group-rescuer --folds 5 --seed 42 --artifacts-dir reports/artifacts
python -m pawfund.fraud --synthetic-dir data/synthetic --seed 42 --artifacts-dir reports/artifacts
python -m pawfund.simulate --seed 42 --n-sim 10000 --mau 1000 --artifacts-dir reports/artifacts
python -m pawfund.export_onnx --artifacts-dir reports/artifacts --out-dir web/public/models
python -m pawfund.evaluate --artifacts-dir reports/artifacts --out reports/metrics.json --plots-dir reports

$env:PAWFUND_FAST_SMOKE = "1"; pytest -q
```

### 9.3 Worker API, Static Web App & E2E Tests
```powershell
cd worker; npm install; npm test; npm run typecheck
cd ..\web; npm install; npm run build; npm run test:e2e
```
To run the Worker locally with D1: `cd worker; npx wrangler dev --port 8787 --local`.
To run the web dev server: `cd web; npm run dev` (`http://localhost:3000`).

### 9.4 Running on Kaggle
Upload `notebooks/pawfund_kaggle.ipynb` to Kaggle, click **Add Data** to attach `petfinder-ai-fur-good` (or both starter competition datasets), enable GPU, and click **Run All**. Path resolution automatically checks `/kaggle/input/...` and local `./petfinder-*` layouts.

### 9.5 Environment Variables (Never Commit)
- `STRIPE_SECRET_KEY`: leave empty for local simulated Stripe test mode.
- `TURNSTILE_SECRET`: optional Cloudflare Turnstile secret for production deployments.
- `DEMO_DAILY_QUOTA`: hard daily cap on demo checkouts (default `500`).
- `NEXT_PUBLIC_API_BASE`: Worker URL (leave empty for offline static demo).

---

## 10. Operating Cost & Unit Economics per 1,000 MAU

Full breakdown in [`docs/COST_MODEL.md`](docs/COST_MODEL.md).

| Cost Component | Monthly Cost / 1,000 MAU |
|---|---:|
| Cloudflare Pages static hosting + ONNX CDN (browser-cached) | $0.00 |
| Client-side ONNX Runtime Web inference | $0.00 |
| Cloudflare Workers + D1 (~30k req/mo, free tier) + Turnstile | $0.00 |
| Custom domain (~$12/year; $0.00 on `*.pages.dev`) | $1.00 |
| **Total Fixed Infrastructure Cost** | **$1.00 / month** |

**Model D Projected Monthly Funds Raised per 1,000 MAU (10,000 Monte Carlo runs):**
- **Low (1.0% conv, $8.50 avg):** **$95.04** gross mean (`$88.08` net to shelters) — **1.05%** fixed cost ratio
- **Base (2.2% conv, $13.50 avg):** **$332.75** gross mean (`$312.90` net to shelters) — **0.30%** fixed cost ratio
- **High (3.6% conv, $16.50 avg):** **$683.11** gross mean (`$645.91` net to shelters) — **0.15%** fixed cost ratio

---

## 11. Anti-Bot, Anti-Scam & Fraud Safeguards

- **Turnstile + Atomic Dual Rate Limiting:** `worker/src/ratelimit.ts` enforces 20 req/60s per IP *and* per actor via single atomic SQL upserts in D1, plus a hard `DEMO_DAILY_QUOTA`.
- **Cross-Request Fraud Quarantine:** Checkout events trigger velocity (`>= 20/min`), multi-account device sharing (`>= 4` actors/device/24h), and micro-donation card-testing (`>= 5` gifts `<= $2` in 10 min) checks. Flagged gifts are saved as `held_review` and excluded from shelter totals.
- **Anti-Scam Text Sanitization:** `worker/src/sanitize.ts` rejects campaign names or descriptions containing external URLs or personal bank transfer details (Malaysian/international bank names, DuitNow, Touch 'n Go, IBAN/SWIFT, or 10–16 digit account numbers).

---

## 12. Project Roadmap

| Phase | Scope | Status |
|---|---|---|
| **R1 — ML & Notebooks** | Models A/B/C/D, ONNX export, `metrics.json`, plots, 6 notebooks, `pytest` | Completed |
| **R2 — Web, Worker & E2E** | Cloudflare Worker + D1, Next.js static export + browser ONNX, Playwright E2E | Completed |
| **R3–R5 — Docs, Video & Audit** | English `README.md`, `docs/`, MIT/CC-BY-4.0 licenses, compliance tests, `<= 3 min` narrated demo video | Completed |
| **Final Submission** | Deploy Pages/Worker, upload YouTube video & Kaggle Notebook, submit Writeup before Feb 28, 2027 23:59 UTC | User action |

---

## 13. Writeup & Walkthrough Video Plan

- **Kaggle Writeup:** [`docs/WRITEUP.md`](docs/WRITEUP.md) (`<= 1,500` words, verified by `tests/test_compliance.py`).
- **Walkthrough Video Script:** [`docs/VIDEO_SCRIPT.md`](docs/VIDEO_SCRIPT.md) (~2:40 duration, strictly `<= 3:00`).
- **Generated Media Artifacts (local `reports/`):** Screenshots in `reports/screenshots/` and narrated MP4 walkthrough in `reports/demo_video/pawfund_demo_walkthrough.mp4`.

---

## 14. Pre-Submission Checklist

- [ ] Join the competition and accept Rules on Kaggle (single Kaggle account; ensure identity verification is resolved with Kaggle Support).
- [ ] Team size `<= 5` merged before the deadline; submit **1 Writeup** (`<= 1,500` words, status **Submitted**).
- [ ] Upload cover image, product screenshots, and **YouTube video `<= 3 min`** (Public or Unlisted) to Media Gallery.
- [ ] Attach public `notebooks/pawfund_kaggle.ipynb` under Project Files and confirm **Run All** succeeds on Kaggle.
- [x] Push repository to GitHub (`https://github.com/minhdong-04/pawfund-ai-fur-good`) and deploy static demo (`https://pawfund-ai-fur-good.pages.dev`) on Cloudflare Pages free tier; keep live demo online through April 30, 2027.
- [x] Verify `docs/WRITEUP.md` contains live GitHub, demo, and Kaggle Notebook links with zero placeholders.
- [ ] Run `pytest tests/test_compliance.py -q` to verify zero secrets, zero `petfinder.my` calls, and zero tracked dataset files.

---

## 15. Competition Rule Compliance

| Rule | Enforcement in PawFund |
|---|---|
| Competition data non-commercial & no redistribution | `petfinder-*/` gitignored; demo uses synthetic data + local SVGs; risks documented in `docs/DATA_SOURCES.md` |
| No scraping/querying live `petfinder.my` | Verified by `tests/test_compliance.py` and Playwright network interception |
| Purely digital fundraising | Digital photo tool + digital sponsorships only; no physical goods or logistics |
| Winner open-source license | Code licensed under MIT (`LICENSE`); written docs under CC BY 4.0 (`LICENSE-docs`) |
| Reproducibility & obligations | Full training, evaluation, ONNX export, environment specs (`requirements.txt`), and Kaggle notebook included |

---

## 16. Licenses & Citation

- **Source Code:** [MIT License](LICENSE)
- **Documentation & Writeup:** [CC BY 4.0](LICENSE-docs)
- **Competition Data:** Owned by PetFinder.my under Kaggle Competition Rules (not covered by MIT/CC BY 4.0).

**Competition Citation**
> Andy Koh, Addison Howard, and Martyna Plomecka. *PetFinder.my - AI Fur Good.* https://www.kaggle.com/competitions/petfinder-ai-fur-good, 2026. Kaggle.
