# PawFund — Data Sources, Usage Terms, and License Inventory

This document lists every dataset, pretrained weight, public benchmark, and core software dependency used in PawFund, along with its usage terms and any licensing risks.

---

## 1. Competition Starter Datasets & Licensing Risk Flags

| Dataset | Source | Size (Local) | Usage Terms |
|---|---|---|---|
| **PetFinder.my Adoption Prediction** | [Kaggle](https://www.kaggle.com/competitions/petfinder-adoption-prediction/data) | 14,993 train rows, 3,972 test rows, 58,311 train JPGs, Vision & NL JSONs | **Subject to Kaggle Competition Rules**: Competition participation and **non-commercial & academic research** use only. Redistribution to non-participants is strictly prohibited. |
| **PetFinder.my Pawpularity Contest** | [Kaggle](https://www.kaggle.com/competitions/petfinder-pawpularity-score/data) | 9,912 train JPGs + 12 binary composition flags + Pawpularity score (1–100) | **Subject to Kaggle Competition Rules**: Competition participation and **non-commercial & academic research** use only. Redistribution to non-participants is strictly prohibited. |

### Explicit Licensing & Compliance Risk Flags
1. **No Redistribution Risk (Mitigated):** Both datasets forbid redistributing raw CSVs, images, or JSON metadata. `petfinder-adoption-prediction/` and `petfinder-pawpularity-score/` are excluded via `.gitignore`, never committed to git, and never copied into `web/public/`. The web demo uses only synthetic pet records (`web/public/data/demo_pets.json`) and local SVG illustrations (`web/public/pets/*.svg`).
2. **Non-Commercial / Production Deployment Risk (Flagged):** While PawFund's source code is MIT-licensed and PetFinder.my (as competition sponsor and dataset owner) can deploy models trained on its own data commercially or non-profitably, **third-party shelters or external developers** deploying PawFund commercially outside PetFinder.my must retrain Model A and Model B on their own licensed or public-domain pet data rather than relying on weights trained on Kaggle-restricted competition data.
3. **No Live Scraping Rule (Enforced):** PawFund makes zero HTTP requests to live `petfinder.my` endpoints and never copies live listing data. Automated checks in `tests/test_compliance.py` verify zero `petfinder.my` URLs in application/ML code.
4. **Historical Data Drift Risk:** The Adoption Prediction dataset originates from ~2018–2019 Malaysian listings and the Pawpularity dataset from 2021. Post-2021 adoption patterns or non-Malaysian shelters may differ, so periodic recalibration is recommended.

---

## 2. Synthetic Data (`scripts/make_synthetic.py`, `--seed 42`)

- **Shelters & Campaigns (`data/synthetic/shelters.csv`, `campaigns.csv`, `web/public/data/demo_pets.json`):** 6 fictional Malaysian shelters and 12 synthetic long-stayer pet profiles created solely for demonstrating the UI and Worker API without exposing competition records.
- **Event Logs (`data/synthetic/events.csv`):** ~2,000 synthetic events across ~400 sessions (~15% labeled `is_bot=1`) simulating velocity bursts, repeated card-testing failures, multi-account device sharing, and micro-donation bursts. All Model C metrics are explicitly labeled `"is_synthetic": true`.

---

## 3. Public Benchmarks Used for Model D (Monte Carlo Simulation)

| Benchmark | Public Source | Role in Model D |
|---|---|---|
| Nonprofit website visitor-to-donor conversion (~0.8%–2.1%) | M+R Benchmarks 2024 (public annual nonprofit digital report) | Anchors Low (1.0%), Base (2.2%), and High (3.6%) monthly sponsorship conversion priors |
| Online giving & micro-support gift distributions | Blackbaud Institute Charitable Giving Report (public summary) | Anchors right-skewed Gamma gift means ($8.50 / $13.50 / $16.50) and PWYW Pro Pack averages ($2.50–$4.00) |
| Card processing fees | Stripe standard published US/international online card rate (2.9% + $0.30) | Deducted per simulated transaction to compute net shelter proceeds |

---

## 4. Pretrained Weights & Core Dependencies (MIT / Apache-2.0 Compatible)

All code dependencies and pretrained weights permit releasing PawFund under the **MIT License**:

| Component | Version / Artifact | License |
|---|---|---|
| `mobilenetv3_large_100` (`timm`) | `ra_in1k` pretrained ImageNet-1k weights | Apache-2.0 |
| PyTorch / Torchvision | `torch`, `torchvision` | BSD-3-Clause |
| LightGBM | `lightgbm` | MIT |
| scikit-learn / NumPy / SciPy / pandas / matplotlib | Core ML & evaluation stack | BSD-3-Clause |
| ONNX / ONNX Runtime / `onnxmltools` / `skl2onnx` | Model export & dynamic INT8 quantization | Apache-2.0 / MIT |
| Next.js / React / TypeScript / `onnxruntime-web` | Static web app & browser WASM inference | MIT |
| Cloudflare Workers / Wrangler / Vitest / Miniflare / Playwright | Edge API, local D1 testing, E2E testing | Apache-2.0 / MIT |
