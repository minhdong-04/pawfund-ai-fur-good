"""Dataset loaders for PetFinder Pawpularity and Adoption Prediction."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from pawfund import resolve_dataset_dir
from pawfund.features import (
    NL_SENTIMENT_FEATURES,
    PAWPULARITY_FLAGS,
    VISION_META_FEATURES,
)


def load_pawpularity(
    data_dir: str | Path | None = None,
    split: str = "train",
) -> pd.DataFrame:
    """Load `petfinder-pawpularity-score` CSV and attach local image paths."""
    root = resolve_dataset_dir("petfinder-pawpularity-score", explicit=data_dir)
    csv_path = root / f"{split}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing Pawpularity CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    img_dir = root / split
    df["image_path"] = df["Id"].astype(str).map(lambda pid: str(img_dir / f"{pid}.jpg"))
    for flag in PAWPULARITY_FLAGS:
        if flag in df.columns:
            df[flag] = df[flag].fillna(0).astype(np.int64)
    return df


def _read_label_csv(root: Path, names: tuple[str, ...]) -> pd.DataFrame:
    for name in names:
        path = root / name
        if path.exists():
            return pd.read_csv(path)
    raise FileNotFoundError(f"None of {names} found under {root}")


def load_adoption_labels(data_dir: str | Path | None = None) -> dict[str, pd.DataFrame]:
    """Load BreedLabels, ColorLabels, and StateLabels lookup tables."""
    root = resolve_dataset_dir("petfinder-adoption-prediction", explicit=data_dir)
    return {
        "breeds": _read_label_csv(root, ("BreedLabels.csv", "breed_labels.csv")),
        "colors": _read_label_csv(root, ("ColorLabels.csv", "color_labels.csv")),
        "states": _read_label_csv(root, ("StateLabels.csv", "state_labels.csv")),
    }


def _parse_sentiment_json(path: Path | None) -> dict[str, float]:
    out = {k: 0.0 for k in NL_SENTIMENT_FEATURES}
    if path is None or not path.exists():
        return out

    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return out

    doc = data.get("documentSentiment") or {}
    sentences = data.get("sentences") or []
    entities = data.get("entities") or []

    scores = [float((s.get("sentiment") or {}).get("score", 0.0)) for s in sentences]
    mags = [float((s.get("sentiment") or {}).get("magnitude", 0.0)) for s in sentences]

    out["has_sentiment"] = 1.0
    out["doc_score"] = float(doc.get("score", 0.0))
    out["doc_magnitude"] = float(doc.get("magnitude", 0.0))
    out["sentence_count"] = float(len(sentences))
    out["mean_sent_score"] = float(np.mean(scores)) if scores else 0.0
    out["mean_sent_mag"] = float(np.mean(mags)) if mags else 0.0
    out["entity_count"] = float(len(entities))
    return out


def _parse_vision_json(paths: list[Path]) -> dict[str, float]:
    out = {k: 0.0 for k in VISION_META_FEATURES}
    if not paths:
        return out

    out["meta_count"] = float(len(paths))
    primary = paths[0]
    try:
        with primary.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return out

    labels = data.get("labelAnnotations") or []
    if labels:
        scores = [float(item.get("score", 0.0)) for item in labels]
        out["top_label_score"] = max(scores) if scores else 0.0
        desc_text = " ".join(str(item.get("description", "")).lower() for item in labels)
        out["has_dog_label"] = 1.0 if ("dog" in desc_text or "puppy" in desc_text) else 0.0
        out["has_cat_label"] = 1.0 if ("cat" in desc_text or "kitten" in desc_text) else 0.0

    out["has_face"] = 1.0 if data.get("faceAnnotations") else 0.0
    out["has_text"] = 1.0 if data.get("textAnnotations") else 0.0

    dom_colors = (
        (data.get("imagePropertiesAnnotation") or {})
        .get("dominantColors", {})
        .get("colors", [])
    )
    if dom_colors:
        color = (dom_colors[0] or {}).get("color") or {}
        out["dom_r"] = float(color.get("red", 0.0))
        out["dom_g"] = float(color.get("green", 0.0))
        out["dom_b"] = float(color.get("blue", 0.0))

    crop_hints = (data.get("cropHintsAnnotation") or {}).get("cropHints") or []
    if crop_hints:
        out["crop_conf"] = float((crop_hints[0] or {}).get("confidence", 0.0))

    return out


def _index_metadata_files(meta_dir: Path) -> dict[str, list[Path]]:
    """Index `{PetID}-{idx}.json` files in one pass to avoid O(N) stat calls."""
    by_pet: dict[str, list[tuple[int, Path]]] = {}
    if not meta_dir.exists():
        return {}

    with os.scandir(meta_dir) as entries:
        for entry in entries:
            if not entry.is_file() or not entry.name.endswith(".json"):
                continue
            stem = entry.name[:-5]
            pet_id, _, idx_str = stem.partition("-")
            try:
                idx = int(idx_str) if idx_str else 999
            except ValueError:
                idx = 999
            by_pet.setdefault(pet_id, []).append((idx, Path(entry.path)))

    return {
        pid: [p for _, p in sorted(items, key=lambda pair: pair[0])]
        for pid, items in by_pet.items()
    }


def load_adoption(
    data_dir: str | Path | None = None,
    split: str = "train",
    include_json: bool = True,
) -> pd.DataFrame:
    """Load `petfinder-adoption-prediction` tabular rows and optional Vision/NL JSONs."""
    root = resolve_dataset_dir("petfinder-adoption-prediction", explicit=data_dir)
    csv_path = root / split / f"{split}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing Adoption CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    df["Name"] = df["Name"].fillna("").astype(str)
    df["Description"] = df["Description"].fillna("").astype(str)
    df["PhotoAmt"] = pd.to_numeric(df["PhotoAmt"], errors="coerce").fillna(0.0)

    if not include_json:
        return df

    sent_dir = root / f"{split}_sentiment"
    meta_index = _index_metadata_files(root / f"{split}_metadata")
    pet_ids = df["PetID"].astype(str).tolist()
    sent_paths = [sent_dir / f"{pid}.json" if sent_dir.exists() else None for pid in pet_ids]
    meta_lists = [meta_index.get(pid, []) for pid in pet_ids]

    with ThreadPoolExecutor(max_workers=8) as pool:
        sent_rows = list(pool.map(_parse_sentiment_json, sent_paths))
        meta_rows = list(pool.map(_parse_vision_json, meta_lists))

    sent_df = pd.DataFrame(sent_rows, index=df.index)
    meta_df = pd.DataFrame(meta_rows, index=df.index)
    return pd.concat([df, sent_df, meta_df], axis=1)
