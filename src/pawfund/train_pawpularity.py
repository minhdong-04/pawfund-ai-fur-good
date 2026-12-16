"""Model A: Multi-task MobileNetV3-Large trainer for Pawpularity & 12 composition flags."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from pawfund.data import load_pawpularity
from pawfund.features import PAWPULARITY_FLAGS

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PawpularityNet(nn.Module):
    """MobileNetV3-Large multi-task network predicting Pawpularity and 12 flags."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            "mobilenetv3_large_100", pretrained=pretrained, num_classes=0
        )
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(1280, 128),
            nn.Hardswish(),
        )
        self.pawpularity_logit = nn.Linear(128, 1)
        self.flag_logits = nn.Linear(128, len(PAWPULARITY_FLAGS))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.head(self.backbone(x))
        return self.pawpularity_logit(feat), self.flag_logits(feat)


class _PawpularityDataset(Dataset):
    def __init__(
        self,
        images: np.ndarray,
        indices: np.ndarray,
        transform: transforms.Compose,
        targets: np.ndarray | None = None,
        flags: np.ndarray | None = None,
    ) -> None:
        self.images = images
        self.indices = indices
        self.transform = transform
        self.targets = targets
        self.flags = flags

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        row_idx = int(self.indices[idx])
        tensor = self.transform(Image.fromarray(self.images[row_idx]))
        if self.targets is None or self.flags is None:
            return tensor
        return (
            tensor,
            torch.tensor(self.targets[row_idx], dtype=torch.float32),
            torch.tensor(self.flags[row_idx], dtype=torch.float32),
        )


def _preload_images(image_paths: list[str], size: int = 240) -> np.ndarray:
    """Decode and resize all dataset images once into uint8 RAM cache."""

    def _load_one(path: str) -> np.ndarray:
        with Image.open(path) as img:
            return np.asarray(img.convert("RGB").resize((size, size)), dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=8) as pool:
        arrays = list(pool.map(_load_one, image_paths))
    return np.stack(arrays, axis=0)


def _compute_zero_shot_species_proxy(
    images: np.ndarray,
    eval_tf: transforms.Compose,
    device: torch.device,
    use_amp: bool,
    num_workers: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Tag Dog_proxy (151..268) and Cat_proxy (281..285) via zero-shot ImageNet-1k logits."""
    model = timm.create_model("mobilenetv3_large_100", pretrained=True).eval().to(device)
    ds = _PawpularityDataset(
        images=images, indices=np.arange(len(images)), transform=eval_tf
    )
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=num_workers)
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for xb in loader:
            xb = xb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
            preds.append(logits.argmax(dim=1).cpu().numpy())
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cls_ids = np.concatenate(preds) if preds else np.array([], dtype=np.int64)
    is_dog = ((cls_ids >= 151) & (cls_ids <= 268)).astype(np.int64)
    is_cat = ((cls_ids >= 281) & (cls_ids <= 285)).astype(np.int64)
    return is_dog, is_cat


def _predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    paw_preds: list[np.ndarray] = []
    flag_preds: list[np.ndarray] = []
    with torch.no_grad():
        for xb, _, _ in loader:
            xb = xb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                paw_logit, flag_logits = model(xb)
            paw_prob = torch.sigmoid(paw_logit.squeeze(-1)).float().cpu().numpy() * 100.0
            flag_prob = torch.sigmoid(flag_logits).float().cpu().numpy()
            paw_preds.append(paw_prob)
            flag_preds.append(flag_prob)
    return np.concatenate(paw_preds), np.vstack(flag_preds)


def _pairwise_accuracy(
    y_true: np.ndarray, y_pred: np.ndarray, n_pairs: int = 10000, seed: int = 42
) -> float:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n < 2:
        return 0.0
    # Sample pairs with replacement and filter out ties in ground-truth Pawpularity.
    batch = max(n_pairs * 2, 1024)
    i_idx = rng.integers(0, n, size=batch)
    j_idx = rng.integers(0, n, size=batch)
    valid = (i_idx != j_idx) & (y_true[i_idx] != y_true[j_idx])
    i_idx, j_idx = i_idx[valid][:n_pairs], j_idx[valid][:n_pairs]
    if len(i_idx) == 0:
        return 0.0
    gt_diff = y_true[i_idx] - y_true[j_idx]
    pr_diff = y_pred[i_idx] - y_pred[j_idx]
    correct = np.where(pr_diff == 0.0, 0.5, ((gt_diff * pr_diff) > 0).astype(np.float64))
    return float(np.mean(correct))


def _subgroup_rmse(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> float | None:
    if int(np.sum(mask)) == 0:
        return None
    return round(float(np.sqrt(mean_squared_error(y_true[mask], y_pred[mask]))), 4)


def train_pawpularity(
    data_dir: str | Path | None = "petfinder-pawpularity-score",
    folds: int = 5,
    epochs: int = 4,
    seed: int = 42,
    artifacts_dir: Path = Path("reports/artifacts"),
    max_samples: int | None = None,
) -> dict[str, object]:
    """Train 5-fold StratifiedKFold MobileNetV3-Large and save OOF + fold-0 checkpoint."""
    _seed_everything(seed)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = load_pawpularity(data_dir=data_dir, split="train")
    if max_samples is not None and max_samples < len(df):
        df = df.sample(n=max_samples, random_state=seed).reset_index(drop=True)

    y_true = df["Pawpularity"].to_numpy(dtype=np.float32)
    flags = df[PAWPULARITY_FLAGS].to_numpy(dtype=np.float32)
    image_paths = df["image_path"].tolist()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    # Keep num_workers=0 on Windows to avoid spawn overhead and 4 GB VRAM OOMs.
    num_workers = 0 if os.name == "nt" else 2
    batch_size = 32

    train_tf = transforms.Compose(
        [
            transforms.RandomCrop((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    print(f"Preloading {len(image_paths)} Pawpularity images into RAM...", flush=True)
    images = _preload_images(image_paths, size=240)

    is_dog_proxy, is_cat_proxy = _compute_zero_shot_species_proxy(
        images=images,
        eval_tf=eval_tf,
        device=device,
        use_amp=use_amp,
        num_workers=num_workers,
    )

    n_bins = min(10, max(2, len(df) // max(folds, 2)))
    bins = pd.qcut(df["Pawpularity"], q=n_bins, labels=False, duplicates="drop").to_numpy()
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    oof_pred = np.zeros(len(df), dtype=np.float32)
    oof_flag_pred = np.zeros((len(df), len(PAWPULARITY_FLAGS)), dtype=np.float32)
    oof_mean = np.zeros(len(df), dtype=np.float32)
    oof_ridge = np.zeros(len(df), dtype=np.float32)

    bce = nn.BCEWithLogitsLoss()
    y_norm = (y_true / 100.0).astype(np.float32)

    for fold, (train_idx, val_idx) in enumerate(skf.split(df, bins)):
        # Inner 15% split strictly inside train_idx for best-epoch selection.
        try:
            inner_tr, inner_es = train_test_split(
                train_idx, test_size=0.15, stratify=bins[train_idx], random_state=seed + fold
            )
        except ValueError:
            inner_tr, inner_es = train_test_split(
                train_idx, test_size=0.15, random_state=seed + fold
            )

        tr_ds = _PawpularityDataset(images, inner_tr, train_tf, y_norm, flags)
        es_ds = _PawpularityDataset(images, inner_es, eval_tf, y_norm, flags)
        va_ds = _PawpularityDataset(images, val_idx, eval_tf, y_norm, flags)

        tr_loader = DataLoader(
            tr_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=use_amp
        )
        es_loader = DataLoader(
            es_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_amp
        )
        va_loader = DataLoader(
            va_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_amp
        )

        model = PawpularityNet(pretrained=True).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_es_rmse = float("inf")
        best_state: dict[str, torch.Tensor] | None = None

        for ep in range(epochs):
            model.train()
            for xb, yb, fb in tr_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                fb = fb.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    paw_logit, flag_logits = model(xb)
                    loss = 1.0 * bce(paw_logit.squeeze(-1), yb) + 0.25 * bce(flag_logits, fb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            scheduler.step()

            es_pred, _ = _predict_loader(model, es_loader, device, use_amp)
            es_rmse = float(np.sqrt(mean_squared_error(y_true[inner_es], es_pred)))
            print(
                f"[Pawpularity fold {fold} ep {ep + 1}/{epochs}] inner_val_rmse={es_rmse:.4f}",
                flush=True,
            )
            if es_rmse < best_es_rmse:
                best_es_rmse = es_rmse
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        if fold == 0:
            torch.save(best_state, artifacts_dir / "pawpularity_fold0.pt")

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        val_pred, val_flag_pred = _predict_loader(model, va_loader, device, use_amp)
        oof_pred[val_idx] = val_pred
        oof_flag_pred[val_idx] = val_flag_pred

        # Fold-aligned baselines
        oof_mean[val_idx] = float(np.mean(y_true[train_idx]))
        ridge = RidgeCV(alphas=np.logspace(-2, 4, 25))
        ridge.fit(flags[train_idx], y_true[train_idx])
        oof_ridge[val_idx] = np.clip(ridge.predict(flags[val_idx]), 1.0, 100.0).astype(np.float32)

        del model, optimizer, scheduler, scaler, best_state
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del images
    rmse = float(np.sqrt(mean_squared_error(y_true, oof_pred)))
    mean_rmse = float(np.sqrt(mean_squared_error(y_true, oof_mean)))
    ridge_rmse = float(np.sqrt(mean_squared_error(y_true, oof_ridge)))
    spearman_r = float(spearmanr(y_true, oof_pred).statistic)
    pairwise_acc = _pairwise_accuracy(y_true, oof_pred, n_pairs=10000, seed=seed)

    blur_col = flags[:, PAWPULARITY_FLAGS.index("Blur")]
    collage_col = flags[:, PAWPULARITY_FLAGS.index("Collage")]
    human_col = flags[:, PAWPULARITY_FLAGS.index("Human")]
    eyes_col = flags[:, PAWPULARITY_FLAGS.index("Eyes")]

    subgroups = {
        "Blur_1": _subgroup_rmse(y_true, oof_pred, blur_col == 1),
        "Blur_0": _subgroup_rmse(y_true, oof_pred, blur_col == 0),
        "Collage_1": _subgroup_rmse(y_true, oof_pred, collage_col == 1),
        "Human_1": _subgroup_rmse(y_true, oof_pred, human_col == 1),
        "Eyes_1": _subgroup_rmse(y_true, oof_pred, eyes_col == 1),
        "Dog_proxy": _subgroup_rmse(y_true, oof_pred, is_dog_proxy == 1),
        "Cat_proxy": _subgroup_rmse(y_true, oof_pred, is_cat_proxy == 1),
    }

    np.savez(
        artifacts_dir / "pawpularity_oof.npz",
        y_true=y_true,
        y_pred=oof_pred,
        flag_true=flags,
        flag_pred=oof_flag_pred,
        is_dog_proxy=is_dog_proxy,
        is_cat_proxy=is_cat_proxy,
    )

    result = {
        "cv": f"{folds}-fold StratifiedKFold (10 bins)",
        "seed": seed,
        "epochs": epochs,
        "n_samples": int(len(df)),
        "baselines": {
            "mean_rmse": round(mean_rmse, 4),
            "ridge_12flags_rmse": round(ridge_rmse, 4),
        },
        "model": {
            "backbone": "mobilenetv3_large_100",
            "rmse": round(rmse, 4),
            "spearman_r": round(spearman_r, 4),
            "pairwise_acc": round(pairwise_acc, 4),
        },
        "subgroups": subgroups,
    }
    with (artifacts_dir / "pawpularity_eval.json").open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Model A (Pawpularity) with 5-fold CV.")
    parser.add_argument("--data", type=str, default="petfinder-pawpularity-score")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("reports/artifacts"))
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    res = train_pawpularity(
        data_dir=args.data,
        folds=args.folds,
        epochs=args.epochs,
        seed=args.seed,
        artifacts_dir=args.artifacts_dir,
        max_samples=args.max_samples,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
