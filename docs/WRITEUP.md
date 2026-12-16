# PawFund: Zero-Inference-Cost Digital Fundraising for Rescue Pets

**Competition:** PetFinder.my - AI Fur Good  
**Target Tracks:** Main Track & Budget Deployment Award  
**Code License:** MIT | **Documentation License:** CC BY 4.0

---

## 1. The Problem

PetFinder.my, rescue shelters, and individual rescuers face two structural fundraising barriers: a generic "Donate Now" button rarely motivates everyday pet lovers to give, and subscription AI services often cost more to operate than small rescues raise. Analysis of PetFinder.my's Adoption Prediction dataset (14,993 labeled profiles) reveals that **28.0% of listed pets (4,197 animals) are not adopted after 100 days** (`AdoptionSpeed == 4`). These long-stayers consume the largest share of food, housing, and veterinary budgets, yet receive the least attention online.

---

## 2. Solution Overview & Architecture

**PawFund** is a purely digital fundraising web application (deployable standalone or as a PetFinder.my add-on) powered by **client-side ONNX machine learning**. Instead of calling expensive GPU servers or paid LLM APIs, PawFund runs two compact ONNX models directly inside the user's browser via ONNX Runtime Web (WASM):

1. **Photo Booster (`pawpularity.onnx`, 4.62 MB INT8):** Rescuers and pet owners upload 1–5 fresh photos (or click **Try 3 sample photos**) to receive instant cover-photo rankings and 12-flag visual framing suggestions. Because raw Pawpularity regression has ±19.3 RMSE noise, Photo Booster ranks candidates by fewer detected framing flaws first and uses the Pawpularity head to break ties, while displaying every raw score transparently. Users get 3 free checks per day and can unlock unlimited daily checks via a pay-what-you-want contribution (suggested $3), routing 100% of net proceeds to a verified shelter of their choice. *Disclosure: Photo tips reflect historical page-view engagement patterns and are visual framing guidance only; we do not claim that photo tips increase donations without controlled experimental evidence.*
2. **Sponsor a Pet (`adoption.onnx`, 0.38 MB LightGBM):** Scores fresh pet profiles in the browser to estimate long-stay risk (`P(AdoptionSpeed == 4)`) and monthly care cost, ranking high-risk pets at the top for one-time or monthly sponsorships.
3. **Shelter Ledger & Edge API (Cloudflare Workers + D1):** Tracks completed gifts per verified shelter, enforces atomic IP+actor rate limiting and daily demo quotas, sanitizes campaign text against scams, and holds suspicious bursts for review.

Module 3 (Story Studio) was intentionally deferred to keep the deployed system lean and maintainable.

- **Public GitHub Repository:** https://github.com/minhdong-04/pawfund-ai-fur-good
- **Live Working Demo:** https://pawfund-ai-fur-good.pages.dev (publicly accessible on Cloudflare Pages free tier with zero paid APIs; if judge-only credentials are ever required, they will be placed in a separate private Kaggle Notebook shared with `Mongrel Jedi` and `Martyna Plomecka` rather than attached here)
- **Public Kaggle Notebook:** https://www.kaggle.com/code/choechic/pawfund-end-to-end-ml-validation (attached under Project Links; verified end-to-end on Kaggle GPU T4 across both `/kaggle/input/...` datasets)

---

## 3. Who Pays, Money Flow, and Simulated vs. Real Hooks

**Who pays:**
- **Pet owners & rescuers** paying $1–$5+ (pay-what-you-want) for the Photo Booster Pro Pack.
- **Animal lovers** sponsoring high-risk long-stayers with one-time or recurring monthly gifts.
- **Corporate sponsors** (optional) providing a 10% matching pool (capped at $250/month in our demo).

**How money reaches shelters and PetFinder.my:** Donations flow through Stripe checkout; standard card processing fees (~2.9% + $0.30) are deducted per transaction, and net proceeds are credited to the selected verified shelter's ledger balance for periodic payout, with an optional 0–5% platform sustainability fee for PetFinder.my.

**Explicitly Simulated vs. Real Components:**
- **Simulated:** Stripe checkout (`cs_test_...` test mode, zero real card charges), corporate matching pool calculation, shelter payout settlement, and the 6 demo shelters / 12 demo campaigns (generated with `--seed 42` so no competition records are redistributed).
- **Real:** End-to-end browser ONNX inference on fresh uploaded images and pet profiles, D1 SQL ledger persistence, atomic IP+actor rate limiting, daily quota enforcement, campaign URL/bank-account sanitization, and cross-request fraud hold logic.

---

## 4. Data & Model Validation

All models were trained and validated locally and packaged into our reproducible Kaggle Notebook. Hyperparameters, scalers, TF-IDF/SVD transformers, and rescuer listing counts are fit **strictly inside training folds** to prevent leakage.

### Model A — Pawpularity & Composition Flags (`Photo Booster`)
- **Data:** `petfinder-pawpularity-score` (9,912 images, 12 binary flags, `Pawpularity` 1–100).
- **Method:** Image-only `mobilenetv3_large_100` (`timm`, Apache-2.0) with a multi-task head predicting `Pawpularity/100` + 12 composition flags (flags are unavailable for fresh uploads, so inference uses pixels only). Exported to dynamic INT8 ONNX (`4.62 MB`, max absolute diff `0.030` vs. PyTorch).
- **5-Fold StratifiedKFold (10 quantile bins) Results (verified on Kaggle GPU T4):**
  - Mean baseline RMSE: **20.5912**
  - RidgeCV on 12 ground-truth flags RMSE: **20.5916**
  - **Model A CNN RMSE: 19.2756** | Spearman ρ: **0.3260** | Pairwise cover-selection accuracy: **61.56%** (10,000 OOF pairs; local RTX 3050 run: RMSE `19.2736`, Spearman `0.3034`, pairwise `60.4%`).
  - Subgroup RMSE (Kaggle GPU): `Eyes_1` `18.87`, `Blur_1` `18.95`, `Human_1` `19.65`, `Collage_1` `20.30`.

### Model B — Long-Stayer Risk & Adoption Speed (`Sponsor-a-Long-Stayer`)
- **Data:** `petfinder-adoption-prediction` (14,993 profiles, 5,595 unique `RescuerID`s).
- **Anti-Leakage CV:** Strict 5-fold `GroupKFold(RescuerID)` with an automated assertion verifying **zero rescuer overlap** across train and validation folds.
- **Full Research Pipeline** (tabular + fold-safe rescuer counts + TF-IDF/SVD + NL sentiment + Vision metadata) vs. **Browser Pipeline** (26 numeric form features exported to `adoption.onnx`, `0.38 MB`, max diff `1e-7`):

| Model (5-Fold `GroupKFold(RescuerID)`) | ROC-AUC | PR-AUC | Brier Score | Ordinal QWK |
|---|---:|---:|---:|---:|
| Majority-Class Baseline | 0.5000 | — | 0.2020 | 0.0000 |
| Logistic Regression Baseline | 0.6810 | 0.4577 | 0.1850 | 0.2062 |
| **LightGBM Full Research** | **0.7279** | **0.5182** | **0.1746** (ECE 0.0257) | **0.3469** |
| **LightGBM Browser (26 features, ONNX)** | **0.7336** (Kaggle: 0.7262) | **0.5106** (0.4972) | **0.1865** (0.1922) | 0.2990 |

Subgroup fairness checks show balanced discrimination across Dogs (`0.730` AUC) and Cats (`0.725` AUC), while highlighting lower calibration accuracy on senior pets (`84m+`, mean predicted `0.264` vs. actual `0.350`) and zero-photo listings (`0.643` AUC)—reported openly so shelters do not treat scores as infallible.

### Model C — Bot & Card-Testing Detection (*Synthetic Benchmark*)
Evaluated on seeded synthetic event logs (`scripts/make_synthetic.py --seed 42`, 400 sessions, 15% bots). Combining `IsolationForest` (fit on 70% train sessions) with deterministic velocity, multi-account device sharing, and micro-donation burst rules yields **94.1% precision, 88.9% recall, 0.914 F1, and 0.98% FPR** (*explicitly synthetic*). In the Worker API, flagged transactions are marked `held_review` and excluded from shelter totals.

---

## 5. Operating Cost & Margin per 1,000 MAU

Running inference client-side eliminates GPU and API inference bills entirely:

| Item | Monthly Cost / 1,000 MAU |
|---|---:|
| Cloudflare Pages static hosting + ONNX CDN (cached in browser) | $0.00 |
| Browser ONNX Runtime Web inference | $0.00 |
| Cloudflare Workers + D1 (~30k req/mo, inside free tier) + Turnstile | $0.00 |
| Custom domain (~$12/year; $0.00 on `*.pages.dev`) | $1.00 |
| **Total Fixed Operating Cost** | **$1.00 / month** |

**Model D Monte Carlo Projections (10,000 runs, `seed=42`, 1,000 MAU)** anchored to M+R Benchmarks 2024 (0.8%–2.1% nonprofit conversion) and Blackbaud Institute online giving averages:

| Scenario | Gross Raised (p10 / p50 / Mean / p90) | Net to Shelters (Mean) | Fixed Cost / Gross |
|---|---|---|---|
| **Low** (1.0% conv, $8.50 avg) | $49.71 / $91.84 / **$95.04** / $144.07 | **$88.08** | **1.05%** |
| **Base** (2.2% conv, $13.50 avg) | $221.48 / $327.58 / **$332.75** / $450.21 | **$312.90** | **0.30%** |
| **High** (3.6% conv, $16.50 avg) | $493.20 / $677.15 / **$683.11** / $879.29 | **$645.91** | **0.15%** |

---

## 6. Safeguards, Limitations & Licensing

- **Abuse & Scam Safeguards:** Cloudflare Turnstile hook, atomic D1 IP+actor rate limiting (20 req/60s), `DEMO_DAILY_QUOTA`, campaign text sanitization blocking external URLs and Malaysian/international bank account transfers, and `held_review` fraud quarantine.
- **Compliance & Dataset Terms:** Strictly digital fundraising; zero scraping or querying of live `petfinder.my`; competition datasets are excluded from git and never redistributed. External deployers outside PetFinder.my must retrain models on their own licensed data due to Kaggle non-commercial dataset terms (detailed in `docs/DATA_SOURCES.md`).
- **Honest Limitations:** Pawpularity is an inherently noisy proxy (~19.3 RMSE); Adoption data reflects 2018–2019 Malaysia and needs periodic recalibration; browser ONNX (`0.1865` Brier) trades minor calibration fidelity for zero-server deployment; fraud metrics are synthetic until live traffic is collected.
