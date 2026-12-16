"""Model D: Monte Carlo fundraising & unit-economics simulation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# Anchored to public nonprofit benchmarks:
# - M+R Benchmarks 2024: nonprofit website visitor-to-donor conversion ~0.8%-2.1%
# - Blackbaud Institute: online giving averages & PWYW micro-support benchmarks
SCENARIO_PRIORS: dict[str, dict[str, float]] = {
    "low": {
        "conversion_mean": 0.010,
        "conversion_std": 0.0025,
        "gift_mean_usd": 8.50,
        "pro_pack_rate": 0.004,
        "pro_pack_usd": 2.50,
    },
    "base": {
        "conversion_mean": 0.022,
        "conversion_std": 0.0040,
        "gift_mean_usd": 13.50,
        "pro_pack_rate": 0.012,
        "pro_pack_usd": 3.00,
    },
    "high": {
        "conversion_mean": 0.036,
        "conversion_std": 0.0060,
        "gift_mean_usd": 16.50,
        "pro_pack_rate": 0.022,
        "pro_pack_usd": 4.00,
    },
}


def run_simulation(
    seed: int = 42,
    n_sim: int = 10000,
    mau: int = 1000,
    artifacts_dir: Path = Path("reports/artifacts"),
    fixed_infra_usd: float = 1.00,
) -> dict[str, object]:
    """Run Monte Carlo fundraising projections across low/base/high scenarios."""
    rng = np.random.default_rng(seed)
    scenarios_out: dict[str, dict[str, float]] = {}

    for name, params in SCENARIO_PRIORS.items():
        conv = np.clip(
            rng.normal(params["conversion_mean"], params["conversion_std"], size=n_sim),
            0.001,
            0.25,
        )
        n_sponsors = rng.binomial(n=mau, p=conv)

        # Gamma shape=4.0 gives realistic right-skewed donor gifts around gift_mean_usd.
        shape = 4.0
        scale = params["gift_mean_usd"] / shape
        sponsor_gross = np.array(
            [rng.gamma(shape, scale, size=k).sum() if k > 0 else 0.0 for k in n_sponsors],
            dtype=np.float64,
        )

        pro_conv = np.clip(
            rng.normal(params["pro_pack_rate"], params["pro_pack_rate"] * 0.25, size=n_sim),
            0.0005,
            0.15,
        )
        n_pro = rng.binomial(n=mau, p=pro_conv)
        pro_gross = n_pro.astype(np.float64) * params["pro_pack_usd"]

        gross = sponsor_gross + pro_gross
        n_tx = n_sponsors + n_pro
        stripe_fees = 0.029 * gross + 0.30 * n_tx.astype(np.float64)
        net_shelter = np.maximum(0.0, gross - stripe_fees)

        gross_mean = float(np.mean(gross))
        cost_ratio = float(fixed_infra_usd / gross_mean) if gross_mean > 0 else 1.0

        scenarios_out[name] = {
            "conversion_mean": params["conversion_mean"],
            "gift_mean_usd": params["gift_mean_usd"],
            "gross_usd_p10": round(float(np.percentile(gross, 10)), 2),
            "gross_usd_mean": round(gross_mean, 2),
            "gross_usd_p50": round(float(np.percentile(gross, 50)), 2),
            "gross_usd_p90": round(float(np.percentile(gross, 90)), 2),
            "stripe_fees_mean_usd": round(float(np.mean(stripe_fees)), 2),
            "net_shelter_usd_mean": round(float(np.mean(net_shelter)), 2),
            "fixed_infra_usd": round(float(fixed_infra_usd), 2),
            "cost_to_funds_ratio": round(cost_ratio, 6),
        }

    result: dict[str, object] = {
        "seed": seed,
        "n_sim": n_sim,
        "mau": mau,
        "fixed_infra_usd": round(float(fixed_infra_usd), 2),
        "sources": [
            "M+R Benchmarks 2024 (nonprofit web visitor-to-donor conversion 0.8%-2.1%)",
            "Blackbaud Institute Charitable Giving Report (online gift averages & micro-giving)",
        ],
        "scenarios": scenarios_out,
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    out_path = artifacts_dir / "simulate_eval.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Model D Monte Carlo fundraising simulation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-sim", type=int, default=10000)
    parser.add_argument("--mau", type=int, default=1000)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("reports/artifacts"))
    args = parser.parse_args()

    result = run_simulation(
        seed=args.seed,
        n_sim=args.n_sim,
        mau=args.mau,
        artifacts_dir=args.artifacts_dir,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
