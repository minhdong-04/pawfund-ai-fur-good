"""Model B: GroupKFold(RescuerID) LightGBM & baseline trainer for Adoption Speed."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pawfund.data import load_adoption, load_adoption_labels
from pawfund.features import FoldFeatureTransformer, build_browser_feature_matrix


def _fit_powell_thresholds(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Optimize 4 ordinal thresholds on inner-validation predictions only."""
    init = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float64)

    def loss_fn(thresh: np.ndarray) -> float:
        ordered = np.sort(thresh)
        preds = np.digitize(y_pred, ordered)
        return -float(cohen_kappa_score(y_true, preds, weights="quadratic"))

    res = minimize(loss_fn, init, method="Powell")
    return np.sort(res.x)


def _calibration_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> tuple[float, list[dict[str, float | int]]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins_out: list[dict[str, float | int]] = []
    ece = 0.0
    n = max(len(y_true), 1)

    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        p_pred = float(np.mean(y_prob[mask]))
        p_true = float(np.mean(y_true[mask]))
        ece += (cnt / n) * abs(p_true - p_pred)
        bins_out.append(
            {
                "bin_lower": round(lo, 2),
                "bin_upper": round(hi, 2),
                "count": cnt,
                "prob_pred": round(p_pred, 4),
                "prob_true": round(p_true, 4),
            }
        )
    return round(float(ece), 4), bins_out


def _subgroup_stats(
    y_bin: np.ndarray, y_prob: np.ndarray, mask: np.ndarray
) -> dict[str, float | int | None]:
    cnt = int(np.sum(mask))
    if cnt == 0:
        return {"count": 0, "positive_rate": 0.0, "mean_pred": 0.0, "roc_auc": None, "brier_score": None}
    yt = y_bin[mask]
    yp = y_prob[mask]
    auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else None
    return {
        "count": cnt,
        "positive_rate": round(float(np.mean(yt)), 4),
        "mean_pred": round(float(np.mean(yp)), 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "brier_score": round(float(brier_score_loss(yt, yp)), 4),
    }


def _lgb_params(objective: str, n_estimators: int, seed: int) -> dict[str, object]:
    return {
        "objective": objective,
        "n_estimators": n_estimators,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 30,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "random_state": seed,
        "n_jobs": -1,
        "verbose": -1,
    }


def train_adoption(
    data_dir: str | Path | None = "petfinder-adoption-prediction",
    cv: str = "group-rescuer",
    folds: int = 5,
    seed: int = 42,
    artifacts_dir: Path = Path("reports/artifacts"),
) -> dict[str, object]:
    """Train 5-fold GroupKFold(RescuerID) full & browser-deployable adoption models."""
    if cv != "group-rescuer":
        raise ValueError(f"Unsupported CV strategy '{cv}'; only 'group-rescuer' is permitted.")

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    df = load_adoption(data_dir=data_dir, split="train", include_json=True)
    labels = load_adoption_labels(data_dir=data_dir)

    y_speed = df["AdoptionSpeed"].to_numpy(dtype=np.int64)
    y_bin = (y_speed == 4).astype(np.int64)
    groups = df["RescuerID"].astype(str).to_numpy()
    n = len(df)

    gkf = GroupKFold(n_splits=folds)
    zero_overlap_verified = True

    oof_prob = np.zeros(n, dtype=np.float64)
    oof_reg = np.zeros(n, dtype=np.float64)
    oof_ord_pred = np.zeros(n, dtype=np.int64)
    oof_browser_prob = np.zeros(n, dtype=np.float64)

    oof_maj_prob = np.zeros(n, dtype=np.float64)
    oof_logreg_prob = np.zeros(n, dtype=np.float64)
    oof_logreg_ord = np.zeros(n, dtype=np.int64)

    browser_best_iters: list[int] = []

    for fold, (train_idx, val_idx) in enumerate(gkf.split(df, y_speed, groups=groups)):
        train_rescuers = set(groups[train_idx])
        val_rescuers = set(groups[val_idx])
        assert train_rescuers.isdisjoint(val_rescuers), f"Rescuer overlap in fold {fold}"

        # Inner group split strictly inside train_idx for early stopping & Powell thresholds.
        gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed + fold)
        inner_tr_rel, inner_es_rel = next(
            gss.split(train_idx, y_speed[train_idx], groups=groups[train_idx])
        )
        inner_tr = train_idx[inner_tr_rel]
        inner_es = train_idx[inner_es_rel]

        # 1. Full research pipeline (inner-tuned, then fit on full outer train fold).
        inner_tx = FoldFeatureTransformer(random_state=seed)
        X_in_tr = inner_tx.fit_transform(df.iloc[inner_tr])
        X_in_es = inner_tx.transform(df.iloc[inner_es])

        bin_inner = lgb.LGBMClassifier(**_lgb_params("binary", 1200, seed + fold))
        bin_inner.fit(
            X_in_tr,
            y_bin[inner_tr],
            eval_set=[(X_in_es, y_bin[inner_es])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        best_bin_iter = max(20, int(bin_inner.best_iteration_ or 100))
        # Fit Platt calibrator strictly on inner_es (unseen rescuers, matching outer val shift).
        es_raw_prob = np.clip(bin_inner.predict_proba(X_in_es)[:, 1], 1e-6, 1.0 - 1e-6)
        platt = LogisticRegression(random_state=seed + fold)
        platt.fit(logit(es_raw_prob).reshape(-1, 1), y_bin[inner_es])

        reg_inner = lgb.LGBMRegressor(**_lgb_params("regression", 1200, seed + fold))
        reg_inner.fit(
            X_in_tr,
            y_speed[inner_tr].astype(np.float32),
            eval_set=[(X_in_es, y_speed[inner_es].astype(np.float32))],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        best_reg_iter = max(20, int(reg_inner.best_iteration_ or 100))
        thresholds = _fit_powell_thresholds(y_speed[inner_es], reg_inner.predict(X_in_es))

        outer_tx = FoldFeatureTransformer(random_state=seed)
        X_tr = outer_tx.fit_transform(df.iloc[train_idx])
        X_va = outer_tx.transform(df.iloc[val_idx])

        bin_full = lgb.LGBMClassifier(**_lgb_params("binary", best_bin_iter, seed + fold))
        bin_full.fit(X_tr, y_bin[train_idx])
        raw_va_prob = np.clip(bin_full.predict_proba(X_va)[:, 1], 1e-6, 1.0 - 1e-6)
        oof_prob[val_idx] = platt.predict_proba(logit(raw_va_prob).reshape(-1, 1))[:, 1]

        reg_full = lgb.LGBMRegressor(**_lgb_params("regression", best_reg_iter, seed + fold))
        reg_full.fit(X_tr, y_speed[train_idx].astype(np.float32))
        val_reg = reg_full.predict(X_va)
        oof_reg[val_idx] = val_reg
        oof_ord_pred[val_idx] = np.digitize(val_reg, thresholds)

        # 2. Fold-aligned baselines
        oof_maj_prob[val_idx] = float(np.mean(y_bin[train_idx]))

        lr_bin = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
            ]
        )
        lr_bin.fit(X_tr, y_bin[train_idx])
        oof_logreg_prob[val_idx] = lr_bin.predict_proba(X_va)[:, 1]

        lr_ord = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
            ]
        )
        lr_ord.fit(X_tr, y_speed[train_idx])
        oof_logreg_ord[val_idx] = lr_ord.predict(X_va)

        # 3. Browser-deployable 26-feature numeric pipeline
        in_counts = {
            str(k): int(v)
            for k, v in df.iloc[inner_tr]["RescuerID"].astype(str).value_counts().items()
        }
        Xb_in_tr = build_browser_feature_matrix(df.iloc[inner_tr], rescuer_counts=in_counts)
        Xb_in_es = build_browser_feature_matrix(df.iloc[inner_es], rescuer_counts=in_counts)

        b_inner = lgb.LGBMClassifier(**_lgb_params("binary", 1200, seed + fold))
        b_inner.fit(
            Xb_in_tr,
            y_bin[inner_tr],
            eval_set=[(Xb_in_es, y_bin[inner_es])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        best_b_iter = max(20, int(b_inner.best_iteration_ or 100))
        browser_best_iters.append(best_b_iter)

        tr_counts = {
            str(k): int(v)
            for k, v in df.iloc[train_idx]["RescuerID"].astype(str).value_counts().items()
        }
        Xb_tr = build_browser_feature_matrix(df.iloc[train_idx], rescuer_counts=tr_counts)
        Xb_va = build_browser_feature_matrix(df.iloc[val_idx], rescuer_counts=tr_counts)

        b_full = lgb.LGBMClassifier(**_lgb_params("binary", best_b_iter, seed + fold))
        b_full.fit(Xb_tr, y_bin[train_idx])
        oof_browser_prob[val_idx] = b_full.predict_proba(Xb_va)[:, 1]

        print(
            f"[Adoption fold {fold}] full_bin_iter={best_bin_iter}, "
            f"browser_iter={best_b_iter}, fold_auc={roc_auc_score(y_bin[val_idx], oof_prob[val_idx]):.4f}",
            flush=True,
        )

    # Fit final browser LightGBM classifier for ONNX export using CV-validated median iteration count.
    full_counts = {
        str(k): int(v) for k, v in df["RescuerID"].astype(str).value_counts().items()
    }
    X_browser_all = build_browser_feature_matrix(df, rescuer_counts=full_counts)
    median_b_iter = int(np.median(browser_best_iters))
    final_browser_model = lgb.LGBMClassifier(**_lgb_params("binary", median_b_iter, seed))
    final_browser_model.fit(X_browser_all, y_bin)
    with (artifacts_dir / "adoption_browser_model.pkl").open("wb") as fh:
        pickle.dump(final_browser_model, fh)

    ece, cal_bins = _calibration_metrics(y_bin, oof_prob, n_bins=10)

    # Subgroup error & fairness slices
    state_map = {
        int(row["StateID"]): str(row["StateName"])
        for _, row in labels["states"].iterrows()
    }
    top_states = df["State"].value_counts().head(4).index.tolist()
    desc_lens = df["Description"].fillna("").astype(str).str.strip().str.len().to_numpy()
    ages = pd.to_numeric(df["Age"], errors="coerce").fillna(12.0).to_numpy()
    types = pd.to_numeric(df["Type"], errors="coerce").fillna(1).to_numpy()
    has_photo = (pd.to_numeric(df["PhotoAmt"], errors="coerce").fillna(0.0).to_numpy() > 0.0)
    is_mixed = (
        (pd.to_numeric(df["Breed1"], errors="coerce").fillna(0).to_numpy() == 307)
        | (pd.to_numeric(df["Breed2"], errors="coerce").fillna(0).to_numpy() > 0)
    )

    subgroups: dict[str, dict[str, float | int | None]] = {
        "Type_Dog": _subgroup_stats(y_bin, oof_prob, types == 1),
        "Type_Cat": _subgroup_stats(y_bin, oof_prob, types == 2),
        "Age_<6m": _subgroup_stats(y_bin, oof_prob, ages < 6),
        "Age_6_24m": _subgroup_stats(y_bin, oof_prob, (ages >= 6) & (ages < 24)),
        "Age_24_84m": _subgroup_stats(y_bin, oof_prob, (ages >= 24) & (ages < 84)),
        "Age_84m+": _subgroup_stats(y_bin, oof_prob, ages >= 84),
        "has_photo_0": _subgroup_stats(y_bin, oof_prob, ~has_photo),
        "has_photo_1": _subgroup_stats(y_bin, oof_prob, has_photo),
        "desc_len_0": _subgroup_stats(y_bin, oof_prob, desc_lens == 0),
        "desc_len_1_100": _subgroup_stats(y_bin, oof_prob, (desc_lens > 0) & (desc_lens <= 100)),
        "desc_len_101_300": _subgroup_stats(y_bin, oof_prob, (desc_lens > 100) & (desc_lens <= 300)),
        "desc_len_300+": _subgroup_stats(y_bin, oof_prob, desc_lens > 300),
        "is_mixed_breed_0": _subgroup_stats(y_bin, oof_prob, ~is_mixed),
        "is_mixed_breed_1": _subgroup_stats(y_bin, oof_prob, is_mixed),
    }
    for sid in top_states:
        sname = state_map.get(int(sid), str(sid))
        subgroups[f"State_{sname}"] = _subgroup_stats(y_bin, oof_prob, df["State"].to_numpy() == sid)

    np.savez(
        artifacts_dir / "adoption_full_oof.npz",
        y_speed=y_speed,
        y_bin=y_bin,
        oof_prob=oof_prob,
        oof_reg=oof_reg,
        oof_ord_pred=oof_ord_pred,
        oof_browser_prob=oof_browser_prob,
        types=types,
        ages=ages,
    )

    label_maps = {
        "breeds": [
            {"id": int(r["BreedID"]), "type": int(r["Type"]), "name": str(r["BreedName"])}
            for _, r in labels["breeds"].iterrows()
        ],
        "colors": [
            {"id": int(r["ColorID"]), "name": str(r["ColorName"])}
            for _, r in labels["colors"].iterrows()
        ],
        "states": [
            {"id": int(r["StateID"]), "name": str(r["StateName"])}
            for _, r in labels["states"].iterrows()
        ],
    }

    result: dict[str, object] = {
        "cv": f"{folds}-fold GroupKFold(RescuerID)",
        "seed": seed,
        "n_samples": int(n),
        "n_unique_rescuers": int(df["RescuerID"].nunique()),
        "zero_rescuer_overlap_verified": zero_overlap_verified,
        "adoption_full": {
            "cv": f"{folds}-fold GroupKFold(RescuerID)",
            "zero_rescuer_overlap_verified": zero_overlap_verified,
            "baselines": {
                "majority_brier": round(float(brier_score_loss(y_bin, oof_maj_prob)), 4),
                "logreg_roc_auc": round(float(roc_auc_score(y_bin, oof_logreg_prob)), 4),
                "logreg_pr_auc": round(float(average_precision_score(y_bin, oof_logreg_prob)), 4),
                "logreg_brier": round(float(brier_score_loss(y_bin, oof_logreg_prob)), 4),
                "logreg_qwk": round(
                    float(cohen_kappa_score(y_speed, oof_logreg_ord, weights="quadratic")), 4
                ),
            },
            "binary_long_stayer": {
                "roc_auc": round(float(roc_auc_score(y_bin, oof_prob)), 4),
                "pr_auc": round(float(average_precision_score(y_bin, oof_prob)), 4),
                "brier_score": round(float(brier_score_loss(y_bin, oof_prob)), 4),
                "ece": ece,
                "calibration_bins": cal_bins,
            },
            "ordinal": {
                "qwk": round(float(cohen_kappa_score(y_speed, oof_ord_pred, weights="quadratic")), 4),
            },
            "subgroups": subgroups,
        },
        "adoption_browser": {
            "cv": f"{folds}-fold GroupKFold(RescuerID)",
            "zero_rescuer_overlap_verified": zero_overlap_verified,
            "num_features": int(X_browser_all.shape[1]),
            "median_n_estimators": median_b_iter,
            "roc_auc": round(float(roc_auc_score(y_bin, oof_browser_prob)), 4),
            "pr_auc": round(float(average_precision_score(y_bin, oof_browser_prob)), 4),
            "brier_score": round(float(brier_score_loss(y_bin, oof_browser_prob)), 4),
        },
        "label_maps": label_maps,
    }

    with (artifacts_dir / "adoption_eval.json").open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Model B (Adoption Speed) with GroupKFold.")
    parser.add_argument("--data", type=str, default="petfinder-adoption-prediction")
    parser.add_argument("--cv", type=str, default="group-rescuer")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("reports/artifacts"))
    args = parser.parse_args()

    res = train_adoption(
        data_dir=args.data,
        cv=args.cv,
        folds=args.folds,
        seed=args.seed,
        artifacts_dir=args.artifacts_dir,
    )
    summary = {k: v for k, v in res.items() if k != "label_maps"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
