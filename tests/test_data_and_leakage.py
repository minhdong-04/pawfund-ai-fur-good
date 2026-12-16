"""Tests for dataset path resolution, loaders, and zero-leakage CV invariants."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from pawfund import resolve_dataset_dir
from pawfund.data import load_adoption, load_adoption_labels, load_pawpularity
from pawfund.features import (
    ADOPTION_BROWSER_FEATURES,
    PAWPULARITY_FLAGS,
    FoldFeatureTransformer,
    build_browser_feature_matrix,
    estimate_monthly_care_usd,
)


def test_resolve_dataset_dir_local_and_explicit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds_name = "my-mock-dataset"
    explicit_dir = tmp_path / "custom" / ds_name
    explicit_dir.mkdir(parents=True)
    assert resolve_dataset_dir(ds_name, explicit=explicit_dir) == explicit_dir.resolve()

    local_root = tmp_path / "workspace"
    local_ds = local_root / ds_name
    local_ds.mkdir(parents=True)
    monkeypatch.chdir(local_root)
    assert resolve_dataset_dir(ds_name) == local_ds.resolve()


def test_resolve_dataset_dir_kaggle_mock_and_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    kaggle_target = Path("/kaggle/input/petfinder-ai-fur-good/mock-ds")
    orig_exists = Path.exists
    orig_is_dir = Path.is_dir
    orig_resolve = Path.resolve

    def fake_exists(self: Path) -> bool:
        if self == kaggle_target:
            return True
        return orig_exists(self)

    def fake_is_dir(self: Path) -> bool:
        if self == kaggle_target:
            return True
        return orig_is_dir(self)

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self == kaggle_target:
            return self
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "exists", fake_exists)
    monkeypatch.setattr(Path, "is_dir", fake_is_dir)
    monkeypatch.setattr(Path, "resolve", fake_resolve)

    resolved = resolve_dataset_dir("mock-ds")
    assert str(resolved).replace("\\", "/") == "/kaggle/input/petfinder-ai-fur-good/mock-ds"

    with pytest.raises(FileNotFoundError, match="Searched:"):
        resolve_dataset_dir("nonexistent-dataset-xyz")


def test_browser_feature_matrix_contract_and_defaults() -> None:
    df = pd.DataFrame(
        [
            {
                "Type": 1,
                "Age": 24,
                "Breed1": 307,
                "Breed2": 0,
                "Name": "  Kopi  ",
                "Description": "Friendly senior dog looking for home",
                "Fee": 0,
                "PhotoAmt": 2,
            },
            {
                "Type": 2,
                "Breed1": 266,
                "Breed2": 0,
                "Name": None,
                "Description": None,
                "Fee": 50,
                "PhotoAmt": 0,
            },
        ]
    )
    mat = build_browser_feature_matrix(df)
    assert mat.shape == (2, len(ADOPTION_BROWSER_FEATURES))
    assert mat.dtype == np.float32
    # Row 0: is_free=1, is_mixed_breed=1, has_photo=1, has_name=1, desc_word_count=6, rescuer=1
    assert mat[0, 19] == 1.0
    assert mat[0, 20] == 1.0
    assert mat[0, 21] == 1.0
    assert mat[0, 22] == 1.0
    assert mat[0, 24] == 6.0
    assert mat[0, 25] == 1.0
    # Row 1: defaults Age=12, is_free=0, has_photo=0, has_name=0, desc_len=0
    assert mat[1, 1] == 12.0
    assert mat[1, 19] == 0.0
    assert mat[1, 21] == 0.0
    assert mat[1, 22] == 0.0
    assert mat[1, 23] == 0.0


def test_fold_feature_transformer_zero_leakage() -> None:
    train_df = pd.DataFrame(
        [
            {"RescuerID": "r_train_1", "Description": "cute playful puppy vaccinated healthy", "Type": 1, "Age": 3, "Fee": 0, "PhotoAmt": 2, "Name": "A"},
            {"RescuerID": "r_train_1", "Description": "playful puppy loves children and walks", "Type": 1, "Age": 4, "Fee": 0, "PhotoAmt": 1, "Name": "B"},
            {"RescuerID": "r_train_1", "Description": "healthy vaccinated puppy ready for adoption", "Type": 1, "Age": 5, "Fee": 0, "PhotoAmt": 3, "Name": "C"},
            {"RescuerID": "r_train_2", "Description": "calm indoor cat sterilized vaccinated", "Type": 2, "Age": 24, "Fee": 50, "PhotoAmt": 1, "Name": "D"},
            {"RescuerID": "r_train_2", "Description": "calm cat loves sunny windowsills", "Type": 2, "Age": 30, "Fee": 0, "PhotoAmt": 2, "Name": "E"},
            {"RescuerID": "r_train_3", "Description": "gentle senior dog quiet family home", "Type": 1, "Age": 84, "Fee": 0, "PhotoAmt": 1, "Name": "F"},
        ]
    )
    val_df = pd.DataFrame(
        [
            {"RescuerID": "r_unseen_val", "Description": "zzyzx rare unseen words only", "Type": 2, "Age": 12, "Fee": 0, "PhotoAmt": 1, "Name": "G"},
            {"RescuerID": "r_train_1", "Description": "playful puppy healthy home", "Type": 1, "Age": 6, "Fee": 0, "PhotoAmt": 1, "Name": "H"},
        ]
    )

    tx = FoldFeatureTransformer(min_df=2, svd_components=4, random_state=42)
    X_train = tx.fit_transform(train_df)
    vocab_before = dict(tx.tfidf_.vocabulary_)
    svd_before = tx.svd_.components_.copy()

    X_val = tx.transform(val_df)
    assert X_train.shape[0] == len(train_df)
    assert X_val.shape[0] == len(val_df)
    assert X_train.shape[1] == X_val.shape[1]

    # Rescuer counts must reflect train_df only; unseen val rescuer gets 1.0, r_train_1 gets 3.0.
    rescuer_col = ADOPTION_BROWSER_FEATURES.index("rescuer_listing_count_default1")
    assert X_val[0, rescuer_col] == 1.0
    assert X_val[1, rescuer_col] == 3.0

    # Transforming val_df must never mutate vocabulary or SVD components.
    assert tx.tfidf_.vocabulary_ == vocab_before
    assert np.allclose(tx.svd_.components_, svd_before)


def test_actual_datasets_and_groupkfold_zero_rescuer_overlap() -> None:
    paw_df = load_pawpularity()
    assert len(paw_df) == 9912
    assert all(flag in paw_df.columns for flag in PAWPULARITY_FLAGS)
    assert Path(paw_df["image_path"].iloc[0]).exists()

    labels = load_adoption_labels()
    assert len(labels["breeds"]) > 0
    assert len(labels["colors"]) == 7
    assert len(labels["states"]) == 15

    adopt_df = load_adoption(include_json=False)
    assert len(adopt_df) == 14993
    assert adopt_df["RescuerID"].nunique() == 5595

    gkf = GroupKFold(n_splits=5)
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(adopt_df, adopt_df["AdoptionSpeed"], groups=adopt_df["RescuerID"])):
        tr_rescuers = set(adopt_df.iloc[tr_idx]["RescuerID"].astype(str))
        va_rescuers = set(adopt_df.iloc[va_idx]["RescuerID"].astype(str))
        assert tr_rescuers.isdisjoint(va_rescuers), f"Rescuer overlap found in fold {fold}"


def test_care_cost_formula() -> None:
    assert estimate_monthly_care_usd(1, 24, 1) == 45.0
    assert estimate_monthly_care_usd(2, 24, 1) == 30.0
    assert estimate_monthly_care_usd(1, 90, 3) == round(45.0 * 1.35 * 1.80, 2)
