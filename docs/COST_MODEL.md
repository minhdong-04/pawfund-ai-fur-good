# PawFund — Operating Cost & Unit Economics Model

This document details PawFund's monthly hosting and inference cost per **1,000 Monthly Active Users (MAU)** compared against projected funds raised across Low, Base, and High scenarios from Model D (`src/pawfund/simulate.py`, 10,000 Monte Carlo runs, `seed=42`, recorded in `reports/metrics.json`).

---

## 1. Monthly Fixed Operating Cost per 1,000 MAU

| Cost Component | Architecture & Assumption | Monthly Cost (1,000 MAU) |
|---|---|---|
| **Static Web Hosting + CDN** | Cloudflare Pages free tier (unlimited static requests). Serves HTML/JS + `pawpularity.onnx` (4.62 MB) + `adoption.onnx` (0.38 MB), cached in browser after first load. | **$0.00** |
| **ML Inference (Photo + Risk)** | **100% client-side** via ONNX Runtime Web (WASM) in the user's browser. Zero GPU servers, zero paid LLM/vision API calls. | **$0.00** |
| **Edge API + Database** | Cloudflare Workers (100,000 req/day free) + Cloudflare D1 (5M reads/day, 100k writes/day free). At ~30 API calls/MAU/month (~30,000 req/month), usage stays well inside the free tier. | **$0.00** (~$0.50 above free tier) |
| **Bot Protection** | Cloudflare Turnstile (free up to 1M requests/month) + in-Worker D1 rate limits + deterministic fraud rules. | **$0.00** |
| **Custom Domain** | Standard `.org` / `.my` domain (~$12/year). Optional: `$0.00` if hosted on `*.pages.dev` or embedded into `PetFinder.my`. | **$1.00** |
| **Total Fixed Infrastructure Cost** | | **$1.00 / month** (`$0.00` without custom domain) |

*Variable payment processing fees:* Standard online card processing (~2.9% + $0.30 per transaction, simulated via Stripe test mode in this demo) is deducted from gross donations — never billed as fixed overhead to shelters.

---

## 2. Projected Funds Raised vs. Operating Cost (1,000 MAU / Month)

Measured directly from `reports/metrics.json["fundraising_simulation"]` (10,000 Monte Carlo iterations, `seed=42`, anchored to M+R Benchmarks 2024 and Blackbaud Institute public reports):

| Scenario | Sponsor Conv. | Mean Gift | Gross Raised (p10 / p50 / Mean / p90) | Est. Stripe Fees | Net to Shelters (Mean) | Fixed Infra | Infra / Gross Ratio |
|---|---:|---:|---|---:|---:|---:|---:|
| **Low** | 1.0% | $8.50 | $49.71 / $91.84 / **$95.04** / $144.07 | $6.96 | **$88.08** | $1.00 | **1.05%** |
| **Base** | 2.2% | $13.50 | $221.48 / $327.58 / **$332.75** / $450.21 | $19.85 | **$312.90** | $1.00 | **0.30%** |
| **High** | 3.6% | $16.50 | $493.20 / $677.15 / **$683.11** / $879.29 | $37.20 | **$645.91** | $1.00 | **0.15%** |

### Scaling Sensitivity (10,000 MAU)
At 10,000 MAU (~300,000 Worker requests/month), inference cost remains **$0.00** because every photo and profile runs on the user's device. Upgrading to Cloudflare Workers Paid ($5/month) brings total fixed cost to **~$6.00/month** against a Base projected gross of **~$3,328/month** (0.18% fixed cost ratio).
