"""Model C: Bot and card-testing fraud evaluation on seeded synthetic event logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SESSION_FEATURE_COLS = [
    "event_count",
    "duration_min",
    "events_per_min",
    "fail_count",
    "fail_rate",
    "micro_burst",
    "distinct_accounts_per_device",
]


def _aggregate_sessions(events_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw events into session-level behavioral features within one split."""
    device_acct_counts = events_df.groupby("device_hash")["actor_hash"].nunique().to_dict()

    grouped = events_df.groupby("session_id", sort=True)
    rows: list[dict[str, object]] = []
    for sess_id, grp in grouped:
        n_ev = int(len(grp))
        ts_min = float(grp["timestamp_sec"].min())
        ts_max = float(grp["timestamp_sec"].max())
        duration_min = max((ts_max - ts_min) / 60.0, 1.0 / 60.0)
        events_per_min = float(n_ev) / duration_min

        is_fail = (grp["card_status"].astype(str) == "fail").astype(int)
        fail_count = int(is_fail.sum())
        fail_rate = float(fail_count) / float(max(n_ev, 1))

        amts = pd.to_numeric(grp["amount_cents"], errors="coerce").fillna(0)
        micro_burst = int(((amts > 0) & (amts <= 200)).sum())

        primary_device = str(grp["device_hash"].iloc[0])
        distinct_accounts = int(device_acct_counts.get(primary_device, 1))
        is_bot = int(grp["is_bot"].max())

        rows.append(
            {
                "session_id": str(sess_id),
                "event_count": float(n_ev),
                "duration_min": float(duration_min),
                "events_per_min": float(events_per_min),
                "fail_count": float(fail_count),
                "fail_rate": float(fail_rate),
                "micro_burst": float(micro_burst),
                "distinct_accounts_per_device": float(distinct_accounts),
                "is_bot": is_bot,
            }
        )

    return pd.DataFrame(rows).sort_values("session_id").reset_index(drop=True)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp) / float(fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "fpr": round(fpr, 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def evaluate_fraud(
    synthetic_dir: Path = Path("data/synthetic"),
    seed: int = 42,
    artifacts_dir: Path = Path("reports/artifacts"),
) -> dict[str, object]:
    """Run session-level 70/30 split, fit IsolationForest on train only, combine with rules."""
    events_path = synthetic_dir / "events.csv"
    if not events_path.exists():
        raise FileNotFoundError(f"Synthetic events file not found: {events_path}")

    events_df = pd.read_csv(events_path)
    sess_meta = (
        events_df.groupby("session_id", sort=True)["is_bot"]
        .max()
        .reset_index()
        .sort_values("session_id")
    )

    train_sess_ids, test_sess_ids = train_test_split(
        sess_meta["session_id"].to_numpy(),
        test_size=0.30,
        stratify=sess_meta["is_bot"].to_numpy(),
        random_state=seed,
    )

    # Aggregate train and test separately so device-sharing counts cannot leak across splits.
    train_events = events_df[events_df["session_id"].isin(train_sess_ids)]
    test_events = events_df[events_df["session_id"].isin(test_sess_ids)]

    train_df = _aggregate_sessions(train_events)
    test_df = _aggregate_sessions(test_events)

    X_train = train_df[SESSION_FEATURE_COLS].to_numpy(dtype=np.float64)
    X_test = test_df[SESSION_FEATURE_COLS].to_numpy(dtype=np.float64)
    y_test = test_df["is_bot"].to_numpy(dtype=int)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    contamination = float(np.clip(train_df["is_bot"].mean(), 0.05, 0.30))
    iso = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=seed,
    )
    iso.fit(X_train_scaled)
    iso_pred = (iso.predict(X_test_scaled) == -1).astype(int)

    rule_pred = (
        (test_df["events_per_min"] > 20.0)
        | (test_df["distinct_accounts_per_device"] >= 4.0)
        | (test_df["micro_burst"] >= 5.0)
    ).to_numpy(dtype=int)

    combined_pred = np.maximum(iso_pred, rule_pred)
    combined_metrics = _compute_metrics(y_test, combined_pred)

    result: dict[str, object] = {
        "is_synthetic": True,
        "seed": seed,
        "n_sessions_total": int(len(sess_meta)),
        "n_sessions_train": int(len(train_df)),
        "n_sessions_test": int(len(test_df)),
        "precision": combined_metrics["precision"],
        "recall": combined_metrics["recall"],
        "f1": combined_metrics["f1"],
        "fpr": combined_metrics["fpr"],
        "confusion": {
            "tp": combined_metrics["tp"],
            "fp": combined_metrics["fp"],
            "tn": combined_metrics["tn"],
            "fn": combined_metrics["fn"],
        },
        "rules_only": _compute_metrics(y_test, rule_pred),
        "isolation_forest_only": _compute_metrics(y_test, iso_pred),
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    out_path = artifacts_dir / "fraud_eval.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Model C fraud detector on synthetic logs.")
    parser.add_argument("--synthetic-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("reports/artifacts"))
    args = parser.parse_args()

    result = evaluate_fraud(
        synthetic_dir=args.synthetic_dir,
        seed=args.seed,
        artifacts_dir=args.artifacts_dir,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
