"""Assemble unified reports/metrics.json and generate validation & simulation plots."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_json(path: Path) -> dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(f"Missing intermediate artifact: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _plot_pawpularity(
    paw_eval: dict[str, object], oof_path: Path, out_path: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    if oof_path.exists():
        data = np.load(oof_path)
        y_true = data["y_true"]
        y_pred = data["y_pred"]
        axes[0].hexbin(y_true, y_pred, gridsize=30, cmap="Blues", mincnt=1)
        axes[0].plot([0, 100], [0, 100], "r--", linewidth=1.2, label="Ideal")
        axes[0].set_xlim(0, 100)
        axes[0].set_ylim(0, 100)
        axes[0].legend(loc="upper left")
    axes[0].set_title(
        f"Model A OOF Pred vs Actual (RMSE={paw_eval['model']['rmse']:.2f}, "
        f"rho={paw_eval['model']['spearman_r']:.3f})"
    )
    axes[0].set_xlabel("Actual Pawpularity")
    axes[0].set_ylabel("Predicted Pawpularity")

    subgroups: dict[str, float | None] = paw_eval["subgroups"]
    baselines: dict[str, float] = paw_eval["baselines"]
    labels = ["Mean Base", "Ridge 12f", "Overall"] + list(subgroups.keys())
    values = [
        baselines["mean_rmse"],
        baselines["ridge_12flags_rmse"],
        paw_eval["model"]["rmse"],
    ] + [float(v) if v is not None else 0.0 for v in subgroups.values()]

    colors = ["#94a3b8", "#64748b", "#2563eb"] + ["#0ea5e9"] * len(subgroups)
    y_pos = np.arange(len(labels))
    axes[1].barh(y_pos, values, color=colors)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(labels)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("RMSE (Lower is Better)")
    axes[1].set_title("Pawpularity Baselines & Subgroup RMSE")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_adoption_calibration(adopt_full: dict[str, object], out_path: Path) -> None:
    bin_metrics = adopt_full["binary_long_stayer"]
    bins = bin_metrics["calibration_bins"]
    prob_pred = [b["prob_pred"] for b in bins]
    prob_true = [b["prob_true"] for b in bins]
    counts = [b["count"] for b in bins]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration")
    axes[0].plot(prob_pred, prob_true, "o-", color="#2563eb", linewidth=2, label="LightGBM Full")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].set_xlabel("Mean Predicted Probability (Long-Stayer)")
    axes[0].set_ylabel("Observed Positive Frequency")
    axes[0].set_title(
        f"Reliability Curve (AUC={bin_metrics['roc_auc']:.3f}, "
        f"Brier={bin_metrics['brier_score']:.4f}, ECE={bin_metrics['ece']:.4f})"
    )
    axes[0].legend(loc="upper left")
    axes[0].grid(alpha=0.25)

    axes[1].bar(prob_pred, counts, width=0.07, color="#0ea5e9", edgecolor="#0369a1")
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel("Predicted Probability Bin")
    axes[1].set_ylabel("Sample Count")
    axes[1].set_title("OOF Predicted Probability Distribution")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_adoption_subgroups(adopt_full: dict[str, object], out_path: Path) -> None:
    subgroups: dict[str, dict[str, float | int | None]] = adopt_full["subgroups"]
    names = list(subgroups.keys())
    aucs = [float(subgroups[k]["roc_auc"] or 0.0) for k in names]
    briers = [float(subgroups[k]["brier_score"] or 0.0) for k in names]

    y_pos = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    axes[0].barh(y_pos, aucs, color="#2563eb")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(names)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.4, 0.9)
    axes[0].set_xlabel("ROC-AUC (Higher is Better)")
    axes[0].set_title("Adoption Long-Stayer Subgroup ROC-AUC")

    axes[1].barh(y_pos, briers, color="#f59e0b")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(names)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Brier Score (Lower is Better)")
    axes[1].set_title("Adoption Long-Stayer Subgroup Brier Score")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_simulation(sim_eval: dict[str, object], out_path: Path) -> None:
    scenarios = sim_eval["scenarios"]
    names = ["low", "base", "high"]
    labels = ["Low Scenario", "Base Scenario", "High Scenario"]
    p10 = [scenarios[n]["gross_usd_p10"] for n in names]
    p50 = [scenarios[n]["gross_usd_p50"] for n in names]
    p90 = [scenarios[n]["gross_usd_p90"] for n in names]
    net = [scenarios[n]["net_shelter_usd_mean"] for n in names]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, p50, width, label="Gross Median (p50)", color="#2563eb")
    ax.errorbar(
        x - width / 2,
        p50,
        yerr=[np.array(p50) - np.array(p10), np.array(p90) - np.array(p50)],
        fmt="none",
        ecolor="#1e3a8a",
        capsize=5,
        label="Gross p10–p90 Range",
    )
    ax.bar(x + width / 2, net, width, label="Net to Shelters (Mean)", color="#10b981")
    ax.axhline(
        float(sim_eval["fixed_infra_usd"]),
        color="#ef4444",
        linestyle="--",
        linewidth=1.5,
        label=f"Fixed Monthly Infra (${sim_eval['fixed_infra_usd']:.2f}/mo)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Monthly USD (1,000 MAU)")
    ax.set_title("Model D Monte Carlo Monthly Fundraising Projections (10,000 Runs)")
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_all(
    artifacts_dir: Path = Path("reports/artifacts"),
    out_path: Path = Path("reports/metrics.json"),
    plots_dir: Path = Path("reports"),
) -> dict[str, object]:
    """Assemble reports/metrics.json from intermediate artifacts and render 4 plots."""
    paw_eval = _load_json(artifacts_dir / "pawpularity_eval.json")
    adopt_eval = _load_json(artifacts_dir / "adoption_eval.json")
    onnx_eval = _load_json(artifacts_dir / "onnx_eval.json")
    fraud_eval = _load_json(artifacts_dir / "fraud_eval.json")
    sim_eval = _load_json(artifacts_dir / "simulate_eval.json")

    adopt_full = adopt_eval["adoption_full"]
    adopt_browser = adopt_eval["adoption_browser"]

    metrics = {
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "seed": int(paw_eval.get("seed", 42)),
        "pawpularity": {
            "cv": paw_eval["cv"],
            "baselines": paw_eval["baselines"],
            "model": {
                **paw_eval["model"],
                "onnx_size_mb": onnx_eval["pawpularity"]["onnx_size_mb"],
                "onnx_max_abs_diff": onnx_eval["pawpularity"]["onnx_max_abs_diff"],
            },
            "subgroups": paw_eval["subgroups"],
        },
        "adoption_full": adopt_full,
        "adoption_browser": {
            "cv": adopt_browser["cv"],
            "zero_rescuer_overlap_verified": adopt_browser["zero_rescuer_overlap_verified"],
            "num_features": adopt_browser["num_features"],
            "roc_auc": adopt_browser["roc_auc"],
            "pr_auc": adopt_browser["pr_auc"],
            "brier_score": adopt_browser["brier_score"],
            "onnx_size_mb": onnx_eval["adoption"]["onnx_size_mb"],
            "onnx_max_abs_diff": onnx_eval["adoption"]["onnx_max_abs_diff"],
        },
        "fraud_synthetic": {
            "is_synthetic": bool(fraud_eval["is_synthetic"]),
            "seed": int(fraud_eval["seed"]),
            "precision": fraud_eval["precision"],
            "recall": fraud_eval["recall"],
            "f1": fraud_eval["f1"],
            "fpr": fraud_eval["fpr"],
        },
        "fundraising_simulation": {
            "seed": int(sim_eval["seed"]),
            "n_sim": int(sim_eval["n_sim"]),
            "mau": int(sim_eval["mau"]),
            "fixed_infra_usd": sim_eval["fixed_infra_usd"],
            "scenarios": sim_eval["scenarios"],
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    plots_dir.mkdir(parents=True, exist_ok=True)
    _plot_pawpularity(
        paw_eval,
        artifacts_dir / "pawpularity_oof.npz",
        plots_dir / "pawpularity_error_analysis.png",
    )
    _plot_adoption_calibration(adopt_full, plots_dir / "adoption_calibration.png")
    _plot_adoption_subgroups(adopt_full, plots_dir / "adoption_subgroups.png")
    _plot_simulation(sim_eval, plots_dir / "fundraising_simulation.png")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble reports/metrics.json and plots.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("reports/artifacts"))
    parser.add_argument("--out", type=Path, default=Path("reports/metrics.json"))
    parser.add_argument("--plots-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    res = evaluate_all(
        artifacts_dir=args.artifacts_dir,
        out_path=args.out,
        plots_dir=args.plots_dir,
    )
    print(json.dumps({"generated_at_utc": res["generated_at_utc"], "out": str(args.out)}))


if __name__ == "__main__":
    main()
