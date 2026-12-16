"""Shared feature contracts and fold-safe feature transformers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

PAWPULARITY_FLAGS: list[str] = [
    "Subject Focus",
    "Eyes",
    "Face",
    "Near",
    "Action",
    "Accessory",
    "Group",
    "Collage",
    "Human",
    "Occlusion",
    "Info",
    "Blur",
]

ADOPTION_BROWSER_FEATURES: list[str] = [
    "Type",
    "Age",
    "Breed1",
    "Breed2",
    "Gender",
    "Color1",
    "Color2",
    "Color3",
    "MaturitySize",
    "FurLength",
    "Vaccinated",
    "Dewormed",
    "Sterilized",
    "Health",
    "Quantity",
    "Fee",
    "State",
    "VideoAmt",
    "PhotoAmt",
    "is_free",
    "is_mixed_breed",
    "has_photo",
    "has_name",
    "desc_len",
    "desc_word_count",
    "rescuer_listing_count_default1",
]

NL_SENTIMENT_FEATURES: list[str] = [
    "has_sentiment",
    "doc_score",
    "doc_magnitude",
    "sentence_count",
    "mean_sent_score",
    "mean_sent_mag",
    "entity_count",
]

VISION_META_FEATURES: list[str] = [
    "meta_count",
    "top_label_score",
    "has_dog_label",
    "has_cat_label",
    "has_face",
    "has_text",
    "dom_r",
    "dom_g",
    "dom_b",
    "crop_conf",
]

_NUMERIC_DEFAULTS: dict[str, float] = {
    "Type": 1.0,
    "Age": 12.0,
    "Breed1": 0.0,
    "Breed2": 0.0,
    "Gender": 1.0,
    "Color1": 0.0,
    "Color2": 0.0,
    "Color3": 0.0,
    "MaturitySize": 2.0,
    "FurLength": 1.0,
    "Vaccinated": 3.0,
    "Dewormed": 3.0,
    "Sterilized": 3.0,
    "Health": 1.0,
    "Quantity": 1.0,
    "Fee": 0.0,
    "State": 41326.0,
    "VideoAmt": 0.0,
    "PhotoAmt": 1.0,
}


def estimate_monthly_care_usd(
    species: int,
    age_months: int | float,
    health: int = 1,
) -> float:
    """Estimate monthly shelter care cost (USD) from species, age, and health."""
    base_usd = 45.0 if int(species) == 1 else 30.0
    age = float(age_months)
    if age < 6.0:
        age_mult = 1.20
    elif age >= 84.0:
        age_mult = 1.35
    else:
        age_mult = 1.00

    health_code = int(health)
    if health_code == 2:
        health_mult = 1.35
    elif health_code == 3:
        health_mult = 1.80
    else:
        health_mult = 1.00

    return round(base_usd * age_mult * health_mult, 2)


def build_browser_feature_matrix(
    df: pd.DataFrame,
    rescuer_counts: dict[str, int] | None = None,
) -> np.ndarray:
    """Build exact (N, 26) float32 matrix matching the TypeScript browser builder."""
    n = len(df)
    out = np.zeros((n, len(ADOPTION_BROWSER_FEATURES)), dtype=np.float32)
    if n == 0:
        return out

    cols = list(_NUMERIC_DEFAULTS.keys())
    for idx, col in enumerate(cols):
        default_val = _NUMERIC_DEFAULTS[col]
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").fillna(default_val).to_numpy(dtype=np.float32)
        else:
            vals = np.full(n, default_val, dtype=np.float32)
        out[:, idx] = vals

    breed1 = out[:, 2]
    breed2 = out[:, 3]
    fee = out[:, 15]
    photo_amt = out[:, 18]

    names = df["Name"].fillna("").astype(str) if "Name" in df.columns else pd.Series([""] * n)
    descs = df["Description"].fillna("").astype(str) if "Description" in df.columns else pd.Series([""] * n)
    stripped_descs = descs.str.strip()

    out[:, 19] = (fee == 0.0).astype(np.float32)  # is_free
    out[:, 20] = ((breed1 == 307.0) | (breed2 > 0.0)).astype(np.float32)  # is_mixed_breed
    out[:, 21] = (photo_amt > 0.0).astype(np.float32)  # has_photo
    out[:, 22] = (names.str.strip().str.len() > 0).astype(np.float32)  # has_name
    out[:, 23] = stripped_descs.str.len().to_numpy(dtype=np.float32)  # desc_len
    out[:, 24] = stripped_descs.str.split().str.len().fillna(0).to_numpy(dtype=np.float32)  # desc_word_count

    if rescuer_counts is not None and "RescuerID" in df.columns:
        counts = df["RescuerID"].astype(str).map(lambda rid: float(rescuer_counts.get(rid, 1)))
        out[:, 25] = counts.to_numpy(dtype=np.float32)
    elif "rescuer_listing_count_default1" in df.columns:
        out[:, 25] = (
            pd.to_numeric(df["rescuer_listing_count_default1"], errors="coerce")
            .fillna(1.0)
            .clip(lower=1.0)
            .to_numpy(dtype=np.float32)
        )
    else:
        out[:, 25] = 1.0

    return out


class FoldFeatureTransformer:
    """Fold-safe transformer for Model B full research features.

    Fits `rescuer_counts`, TF-IDF vocabulary, and TruncatedSVD strictly on `train_df`
    to prevent any cross-fold target or rescuer leakage.
    """

    def __init__(
        self,
        max_features: int = 300,
        svd_components: int = 16,
        min_df: int = 3,
        random_state: int = 42,
    ) -> None:
        self.max_features = max_features
        self.svd_components = svd_components
        self.min_df = min_df
        self.random_state = random_state

        self.rescuer_counts_: dict[str, int] = {}
        self.tfidf_: TfidfVectorizer | None = None
        self.svd_: TruncatedSVD | None = None
        self.feature_names_: list[str] = (
            list(ADOPTION_BROWSER_FEATURES)
            + list(NL_SENTIMENT_FEATURES)
            + list(VISION_META_FEATURES)
            + [f"desc_svd_{i}" for i in range(self.svd_components)]
        )

    def fit(self, train_df: pd.DataFrame) -> "FoldFeatureTransformer":
        if "RescuerID" in train_df.columns:
            self.rescuer_counts_ = {
                str(k): int(v)
                for k, v in train_df["RescuerID"].astype(str).value_counts().items()
            }
        else:
            self.rescuer_counts_ = {}

        texts = (
            train_df["Description"].fillna("").astype(str).tolist()
            if "Description" in train_df.columns
            else [""] * len(train_df)
        )

        # Keep min_df=3 on real data; only fall back to min_df=1 if a tiny unit-test df fails pruning.
        eff_min_df = self.min_df if len(texts) >= self.min_df else 1
        tfidf = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, 2),
            min_df=eff_min_df,
        )
        try:
            tfidf_mat = tfidf.fit_transform(texts)
        except ValueError:
            tfidf = TfidfVectorizer(max_features=self.max_features, ngram_range=(1, 2), min_df=1)
            tfidf_mat = tfidf.fit_transform(texts)

        self.tfidf_ = tfidf
        n_terms = tfidf_mat.shape[1]
        if n_terms > 1:
            n_comp = min(self.svd_components, n_terms - 1)
            self.svd_ = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
            self.svd_.fit(tfidf_mat)
        else:
            self.svd_ = None
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.tfidf_ is None:
            raise RuntimeError("FoldFeatureTransformer must be fit before calling transform().")

        n = len(df)
        browser_mat = build_browser_feature_matrix(df, rescuer_counts=self.rescuer_counts_)

        nl_mat = np.zeros((n, len(NL_SENTIMENT_FEATURES)), dtype=np.float32)
        for i, col in enumerate(NL_SENTIMENT_FEATURES):
            if col in df.columns:
                nl_mat[:, i] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)

        vis_mat = np.zeros((n, len(VISION_META_FEATURES)), dtype=np.float32)
        for i, col in enumerate(VISION_META_FEATURES):
            if col in df.columns:
                vis_mat[:, i] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)

        texts = (
            df["Description"].fillna("").astype(str).tolist()
            if "Description" in df.columns
            else [""] * n
        )
        tfidf_mat = self.tfidf_.transform(texts)
        svd_mat = np.zeros((n, self.svd_components), dtype=np.float32)
        if self.svd_ is not None and n > 0:
            reduced = self.svd_.transform(tfidf_mat).astype(np.float32)
            svd_mat[:, : reduced.shape[1]] = reduced

        return np.hstack([browser_mat, nl_mat, vis_mat, svd_mat]).astype(np.float32)

    def fit_transform(self, train_df: pd.DataFrame) -> np.ndarray:
        return self.fit(train_df).transform(train_df)
