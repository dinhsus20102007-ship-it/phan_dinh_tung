"""Train or fine-tune Fazil-style MONAI 2D UNet on `export_preprocessed_2d` (.npz slices).

Improvements over the original Fazil training notebook:
  - Uses patient-level split manifests (`train_lung.csv` / `validation_lung.csv` / `test_lung.csv`
    or `train.csv` / `validation.csv` / `test.csv`) -> ZERO patient leakage.
  - Keeps negative lung slices during training (avoids `filter_empty=True` FP bias).
  - Consistent preprocessing across train/val/test (`hu_window`, `fazil_lung_mask`, or `raw_minmax`).
  - 2D data augmentation (flips, rot90, light brightness/contrast jitter).
  - Weighted Dice + BCE loss for small lung nodules.
  - Mixed precision (`amp` bf16/fp16) optimized for L4 GPUs.
  - Checkpointing (`best_model.pth` by val dice, `last_checkpoint.pt` for `--resume`),
    CSV epoch logs, and `run_config.json` recording exact preprocessing settings.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.data.components.lidc_dataset import apply_2d_train_augmentations  # noqa: E402


def _resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def preprocess_slice(
    ct_hu: np.ndarray,
    *,
    mode: str,
    hu_min: float = -1000.0,
    hu_max: float = 400.0,
) -> np.ndarray:
    """Convert a 2D CT slice in HU to float32 [0, 1] using a single consistent contract."""
    ct = np.asarray(ct_hu, dtype=np.float32)
    if mode == "hu_window":
        clipped = np.clip(ct, hu_min, hu_max)
        return (clipped - hu_min) / max(hu_max - hu_min, 1e-6)
    if mode == "raw_minmax":
        lo, hi = float(np.nanmin(ct)), float(np.nanmax(ct))
        return np.zeros_like(ct, dtype=np.float32) if hi - lo < 1e-6 else (ct - lo) / (hi - lo + 1e-6)
    if mode == "fazil_lung_mask":
        from run_fazil_inference import fazil_segment_lung, minmax

        masked, _, _ = fazil_segment_lung(ct)
        return minmax(masked)
    raise ValueError(f"Unsupported preprocess mode: {mode}")


def _crop_or_pad_2d(
    image: np.ndarray,
    mask: np.ndarray,
    patch_size: int,
    *,
    center_on_mask: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = image.shape
    pad_h = max(0, patch_size - h)
    pad_w = max(0, patch_size - w)
    if pad_h > 0 or pad_w > 0:
        pt = pad_h // 2
        pb = pad_h - pt
        pl = pad_w // 2
        pr = pad_w - pl
        image = np.pad(image, ((pt, pb), (pl, pr)), mode="constant", constant_values=0.0)
        mask = np.pad(mask, ((pt, pb), (pl, pr)), mode="constant", constant_values=0)
        h, w = image.shape

    if h == patch_size and w == patch_size:
        return image, mask

    if center_on_mask:
        ys, xs = np.where(mask > 0)
        if ys.size > 0:
            cy = int((ys.min() + ys.max()) // 2)
            cx = int((xs.min() + xs.max()) // 2)
            y1 = max(0, min(cy - patch_size // 2, h - patch_size))
            x1 = max(0, min(cx - patch_size // 2, w - patch_size))
            return image[y1 : y1 + patch_size, x1 : x1 + patch_size], mask[y1 : y1 + patch_size, x1 : x1 + patch_size]

    y1 = (h - patch_size) // 2
    x1 = (w - patch_size) // 2
    return image[y1 : y1 + patch_size, x1 : x1 + patch_size], mask[y1 : y1 + patch_size, x1 : x1 + patch_size]


def _random_crop_or_pad_2d(
    image: np.ndarray,
    mask: np.ndarray,
    patch_size: int,
    *,
    fg_prob: float = 0.67,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = image.shape
    pad_h = max(0, patch_size - h)
    pad_w = max(0, patch_size - w)
    if pad_h > 0 or pad_w > 0:
        pt = pad_h // 2
        pb = pad_h - pt
        pl = pad_w // 2
        pr = pad_w - pl
        image = np.pad(image, ((pt, pb), (pl, pr)), mode="constant", constant_values=0.0)
        mask = np.pad(mask, ((pt, pb), (pl, pr)), mode="constant", constant_values=0)
        h, w = image.shape

    if h == patch_size and w == patch_size:
        return image, mask

    ys, xs = np.where(mask > 0)
    if ys.size > 0 and random.random() < fg_prob:
        idx = random.randrange(len(ys))
        cy, cx = int(ys[idx]), int(xs[idx])
        jitter_y = random.randint(-patch_size // 6, patch_size // 6)
        jitter_x = random.randint(-patch_size // 6, patch_size // 6)
        y1 = max(0, min(cy + jitter_y - patch_size // 2, h - patch_size))
        x1 = max(0, min(cx + jitter_x - patch_size // 2, w - patch_size))
    else:
        y1 = random.randint(0, h - patch_size)
        x1 = random.randint(0, w - patch_size)

    return image[y1 : y1 + patch_size, x1 : x1 + patch_size], mask[y1 : y1 + patch_size, x1 : x1 + patch_size]


def _augment_2d(image: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Full 2D augmentation: repo affine/flip/rot90/noise/intensity + CT gamma + blur/sharpen."""
    img_aug, mask_aug = apply_2d_train_augmentations(
        image,
        (mask > 0).astype(np.uint8),
        rng,
        cfg={
            "p_flip": 0.5,
            "p_rot90": 0.5,
            "p_affine": 0.4,
            "max_angle_deg": 15.0,
            "scale_range": (0.88, 1.12),
            "p_noise": 0.2,
            "noise_std": 0.025,
            "p_intensity": 0.25,
            "contrast_range": (0.88, 1.12),
            "brightness_std": 0.04,
        },
    )
    img_aug = np.clip(img_aug, 0.0, 1.0)

    # Random gamma (simulates contrast/window perception shifts on GGO & solid nodules)
    if rng.random() < 0.25:
        gamma = float(rng.uniform(0.8, 1.25))
        img_aug = np.power(np.clip(img_aug, 1e-6, 1.0), gamma).astype(np.float32)

    # Random slight Gaussian blur OR mild unsharp mask (simulates multi-vendor CT reconstruction kernels)
    kernel_roll = rng.random()
    if kernel_roll < 0.15:
        sigma = float(rng.uniform(0.4, 0.9))
        img_aug = gaussian_filter(img_aug, sigma=sigma).astype(np.float32)
    elif kernel_roll < 0.25:
        blurred = gaussian_filter(img_aug, sigma=0.8)
        amount = float(rng.uniform(0.3, 0.8))
        img_aug = np.clip(img_aug + amount * (img_aug - blurred), 0.0, 1.0).astype(np.float32)

    return np.ascontiguousarray(img_aug, dtype=np.float32), np.ascontiguousarray((mask_aug > 0).astype(np.float32))


def _build_nodule_pool(
    train_df: pd.DataFrame,
    manifest_dir: Path,
    *,
    max_nodules: int = 400,
    pad: int = 4,
    seed: int = 42,
    preprocess_mode: str = "hu_window",
    hu_min: float = -1000.0,
    hu_max: float = 400.0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build a pool of real nodule crops (strictly from TRAIN positives) for copy-paste aug."""
    if "has_foreground" not in train_df.columns:
        return []
    pos_df = train_df[train_df["has_foreground"].astype(int) > 0]
    if pos_df.empty:
        return []
    if len(pos_df) > max_nodules:
        pos_df = pos_df.sample(n=max_nodules, random_state=seed)

    pool: list[tuple[np.ndarray, np.ndarray]] = []
    for _, row in pos_df.iterrows():
        img_path = Path(str(row["image"]))
        if not img_path.is_absolute():
            img_path = (manifest_dir / img_path).resolve()
        try:
            if img_path.suffix == ".npz":
                with np.load(img_path, allow_pickle=False) as z:
                    ct = np.asarray(z["image"], dtype=np.float32)
                    mask = (np.asarray(z["mask"], dtype=np.uint8) > 0)
            else:
                ct = np.load(img_path, allow_pickle=False).astype(np.float32, copy=False)
                mask_path = Path(str(row["mask"]))
                if not mask_path.is_absolute():
                    mask_path = (manifest_dir / mask_path).resolve()
                mask = (np.load(mask_path, allow_pickle=False) > 0)
        except Exception:
            continue

        ys, xs = np.where(mask)
        if ys.size < 6 or ys.size > 1200:
            continue
        img01 = preprocess_slice(ct, mode=preprocess_mode, hu_min=hu_min, hu_max=hu_max)
        y1 = max(0, int(ys.min()) - pad)
        y2 = min(img01.shape[0], int(ys.max()) + pad + 1)
        x1 = max(0, int(xs.min()) - pad)
        x2 = min(img01.shape[1], int(xs.max()) + pad + 1)
        crop_img = img01[y1:y2, x1:x2].copy()
        crop_mask = mask[y1:y2, x1:x2].astype(np.uint8).copy()
        if crop_img.shape[0] >= 5 and crop_img.shape[1] >= 5:
            pool.append((crop_img, crop_mask))
    print(f"[copy-paste] built nodule pool of {len(pool)} crops strictly from train positives")
    return pool


def _copy_paste_nodule_into_lung(
    image: np.ndarray,
    mask: np.ndarray,
    pool: list[tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Paste a real train nodule crop inside the lung parenchyma of a clean train slice.

    Uses soft Gaussian feathering around the mask boundary to prevent hard artificial seams.
    Returns `(image, mask, pasted)`.
    """
    if not pool:
        return image, mask, False

    crop_img, crop_mask = pool[int(rng.integers(0, len(pool)))]
    # Random flip/rot90 on the pasted nodule crop for extra diversity
    if rng.random() < 0.5:
        crop_img = np.flip(crop_img, axis=1)
        crop_mask = np.flip(crop_mask, axis=1)
    if rng.random() < 0.5:
        crop_img = np.flip(crop_img, axis=0)
        crop_mask = np.flip(crop_mask, axis=0)
    k = int(rng.integers(0, 4))
    if k > 0:
        crop_img = np.rot90(crop_img, k)
        crop_mask = np.rot90(crop_mask, k)

    ch, cw = crop_img.shape
    h, w = image.shape
    if ch >= h - 4 or cw >= w - 4:
        return image, mask, False

    # Candidate centers inside lung parenchyma (for hu_window [-1000, 400], lung is roughly [0.03, 0.50])
    lung_candidates = (image >= 0.03) & (image <= 0.50)
    ys, xs = np.where(lung_candidates)
    if ys.size < 50:
        return image, mask, False

    valid = (ys >= ch // 2) & (ys < h - ch + ch // 2) & (xs >= cw // 2) & (xs < w - cw + cw // 2)
    ys, xs = ys[valid], xs[valid]
    if ys.size == 0:
        return image, mask, False

    pick = int(rng.integers(0, ys.size))
    cy, cx = int(ys[pick]), int(xs[pick])
    y1, x1 = cy - ch // 2, cx - cw // 2
    y2, x2 = y1 + ch, x1 + cw

    # Feather alpha mask smoothly so pasted nodule blends naturally into surrounding lung tissue.
    alpha = gaussian_filter(crop_mask.astype(np.float32), sigma=1.2)
    max_a = float(alpha.max())
    if max_a < 1e-4:
        return image, mask, False
    alpha = np.clip(alpha / max_a, 0.0, 1.0)

    out_img = image.copy()
    out_mask = mask.copy()
    out_img[y1:y2, x1:x2] = alpha * crop_img + (1.0 - alpha) * out_img[y1:y2, x1:x2]
    out_mask[y1:y2, x1:x2] = np.maximum(out_mask[y1:y2, x1:x2], crop_mask.astype(np.float32))
    return out_img.astype(np.float32), out_mask.astype(np.float32), True


class LIDCSliceDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        manifest_dir: Path,
        *,
        patch_size: int = 256,
        preprocess_mode: str = "hu_window",
        hu_min: float = -1000.0,
        hu_max: float = 400.0,
        augment: bool = False,
        train_crop: bool = False,
        fg_prob: float = 0.67,
        nodule_pool: list[tuple[np.ndarray, np.ndarray]] | None = None,
        copy_paste_prob: float = 0.0,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.manifest_dir = manifest_dir
        self.patch_size = patch_size
        self.preprocess_mode = preprocess_mode
        self.hu_min = hu_min
        self.hu_max = hu_max
        self.augment = augment
        self.train_crop = train_crop
        self.fg_prob = fg_prob
        self.nodule_pool = nodule_pool
        self.copy_paste_prob = copy_paste_prob

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        row = self.df.iloc[idx]
        img_path = Path(str(row["image"]))
        if not img_path.is_absolute():
            img_path = (self.manifest_dir / img_path).resolve()

        if img_path.suffix == ".npz":
            with np.load(img_path, allow_pickle=False) as z:
                ct = np.asarray(z["image"], dtype=np.float32)
                mask = (np.asarray(z["mask"], dtype=np.uint8) > 0).astype(np.float32)
        else:
            ct = np.load(img_path, allow_pickle=False).astype(np.float32, copy=False)
            mask_path = Path(str(row["mask"]))
            if not mask_path.is_absolute():
                mask_path = (self.manifest_dir / mask_path).resolve()
            mask = (np.load(mask_path, allow_pickle=False) > 0).astype(np.float32)

        img = preprocess_slice(ct, mode=self.preprocess_mode, hu_min=self.hu_min, hu_max=self.hu_max)

        has_fg = int(mask.sum() > 0)
        if self.train_crop:
            img, mask = _random_crop_or_pad_2d(img, mask, self.patch_size, fg_prob=self.fg_prob)
        else:
            img, mask = _crop_or_pad_2d(img, mask, self.patch_size, center_on_mask=has_fg > 0)

        if self.augment:
            rng = np.random.default_rng()
            if (
                has_fg == 0
                and self.nodule_pool
                and self.copy_paste_prob > 0
                and rng.random() < self.copy_paste_prob
            ):
                img, mask, pasted = _copy_paste_nodule_into_lung(img, mask, self.nodule_pool, rng)
                if pasted:
                    has_fg = 1
            img, mask = _augment_2d(img, mask, rng)

        return (
            torch.from_numpy(img[None]).float(),
            torch.from_numpy(mask[None]).float(),
            has_fg,
        )


class WeightedDiceBCELoss(nn.Module):
    """Batch-level soft Dice + BCE loss (handles empty slices and tiny nodules cleanly)."""

    def __init__(self, pos_weight: float = 1.0, dice_weight: float = 0.5, bce_weight: float = 0.5) -> None:
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor([pos_weight], dtype=torch.float32))
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, target, pos_weight=self.pos_weight.to(logits.device)
        )
        probs = torch.sigmoid(logits)
        # Pooled (batch-level) Dice avoids dead gradients on empty negative slices.
        inter = (probs * target).sum()
        denom = probs.sum() + target.sum()
        dice_loss = 1.0 - (2.0 * inter + smooth) / (denom + smooth)
        return self.dice_weight * dice_loss + self.bce_weight * bce


def _init_final_bias(model: nn.Module, prior_prob: float = 0.01) -> None:
    """Initialize final 1-channel conv bias to logit(prior_prob) for rare foreground stability."""
    import math

    bias_val = math.log(prior_prob / (1.0 - prior_prob))
    last_conv: nn.Conv2d | None = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d) and m.out_channels == 1 and m.bias is not None:
            last_conv = m
    if last_conv is not None:
        nn.init.constant_(last_conv.bias, bias_val)


def _select_manifest(manifest_dir: Path, split: str, prefer_lung: bool) -> Path:
    if prefer_lung:
        lung_csv = manifest_dir / f"{split}_lung.csv"
        if lung_csv.is_file():
            return lung_csv
    raw_csv = manifest_dir / f"{split}.csv"
    if not raw_csv.is_file():
        raise FileNotFoundError(f"Manifest not found: {raw_csv}")
    return raw_csv


def _apply_neg_pos_ratio(df: pd.DataFrame, ratio: float, seed: int) -> pd.DataFrame:
    if ratio < 0 or "has_foreground" not in df.columns:
        return df.reset_index(drop=True)
    pos = df[df["has_foreground"].astype(int) > 0]
    neg = df[df["has_foreground"].astype(int) == 0]
    if pos.empty or neg.empty:
        return df.reset_index(drop=True)
    max_neg = int(round(len(pos) * ratio))
    if len(neg) > max_neg:
        neg = neg.sample(n=max_neg, random_state=seed)
    return pd.concat([pos, neg], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    threshold: float = 0.5,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    pos_dice_sum = 0.0
    pos_count = 0
    pos_overlap_hits = 0
    neg_fp_count = 0
    neg_count = 0

    with torch.inference_mode():
        for images, masks, _ in loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda", dtype=amp_dtype):
                logits = model(images)
                loss = criterion(logits, masks)
            total_loss += float(loss.item())
            n_batches += 1

            preds = (torch.sigmoid(logits) >= threshold).float()
            for p, g in zip(preds, masks):
                g_sum = float(g.sum().item())
                p_sum = float(p.sum().item())
                if g_sum > 0:
                    inter = float((p * g).sum().item())
                    pos_dice_sum += (2.0 * inter) / (p_sum + g_sum)
                    pos_count += 1
                    if inter > 0:
                        pos_overlap_hits += 1
                else:
                    neg_count += 1
                    if p_sum > 0:
                        neg_fp_count += 1

    return {
        "loss": total_loss / max(n_batches, 1),
        "pos_dice": pos_dice_sum / max(pos_count, 1) if pos_count > 0 else 0.0,
        "pos_overlap_recall": pos_overlap_hits / max(pos_count, 1) if pos_count > 0 else 0.0,
        "neg_fp_rate": neg_fp_count / max(neg_count, 1) if neg_count > 0 else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-2d-root", type=Path, default=ROOT / "data/processed/lidc_full/export_preprocessed_2d")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "outputs/fazil_unet_2d_v3")
    ap.add_argument("--prefer-lung-manifest", action="store_true", default=True)
    ap.add_argument("--no-prefer-lung-manifest", action="store_false", dest="prefer_lung_manifest")
    ap.add_argument("--preprocess-mode", choices=("hu_window", "fazil_lung_mask", "raw_minmax"), default="hu_window")
    ap.add_argument("--hu-min", type=float, default=-1000.0)
    ap.add_argument("--hu-max", type=float, default=400.0)
    ap.add_argument("--patch-size", type=int, default=256)
    ap.add_argument("--train-neg-pos-ratio", type=float, default=2.0)
    ap.add_argument("--copy-paste-prob", type=float, default=0.25, help="Probability of pasting a real train nodule into a clean train lung slice (0 disables).")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--early-stop-patience", type=int, default=0, help="Stop if val_pos_dice does not improve for N epochs (0 disables so Cosine LR settles cleanly).")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--pos-weight", type=float, default=1.0)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init-ckpt", type=Path, default=None, help="Optional pretrained best_model.pth for fine-tuning.")
    ap.add_argument("--resume", action="store_true", help="Resume training from output_dir/last_checkpoint.pt.")
    ap.add_argument("--max-train-slices", type=int, default=None)
    ap.add_argument("--max-val-slices", type=int, default=None)
    args = ap.parse_args(argv)

    from monai.networks.nets import UNet

    seed_everything(args.seed)
    preprocessed_root = _resolve(args.input_2d_root)
    manifest_dir = preprocessed_root / "manifests"
    out_dir = _resolve(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_csv = _select_manifest(manifest_dir, "train", args.prefer_lung_manifest)
    val_csv = _select_manifest(manifest_dir, "validation", args.prefer_lung_manifest)
    test_csv = _select_manifest(manifest_dir, "test", args.prefer_lung_manifest)

    train_df = _apply_neg_pos_ratio(pd.read_csv(train_csv), args.train_neg_pos_ratio, args.seed)
    val_df = pd.read_csv(val_csv)
    test_df = pd.read_csv(test_csv)
    if args.max_train_slices:
        train_df = train_df.head(args.max_train_slices)
    if args.max_val_slices:
        val_df = val_df.head(args.max_val_slices)

    print(f"Manifests: train={train_csv.name} ({len(train_df)}) | val={val_csv.name} ({len(val_df)}) | test={test_csv.name} ({len(test_df)})")

    nodule_pool = (
        _build_nodule_pool(
            train_df,
            manifest_dir,
            seed=args.seed,
            preprocess_mode=args.preprocess_mode,
            hu_min=args.hu_min,
            hu_max=args.hu_max,
        )
        if args.copy_paste_prob > 0
        else []
    )

    train_ds = LIDCSliceDataset(
        train_df, manifest_dir,
        patch_size=args.patch_size, preprocess_mode=args.preprocess_mode,
        hu_min=args.hu_min, hu_max=args.hu_max, augment=True, train_crop=True,
        nodule_pool=nodule_pool, copy_paste_prob=args.copy_paste_prob,
    )
    val_ds = LIDCSliceDataset(
        val_df, manifest_dir,
        patch_size=args.patch_size, preprocess_mode=args.preprocess_mode,
        hu_min=args.hu_min, hu_max=args.hu_max, augment=False, train_crop=False,
    )
    test_ds = LIDCSliceDataset(
        test_df, manifest_dir,
        patch_size=args.patch_size, preprocess_mode=args.preprocess_mode,
        hu_min=args.hu_min, hu_max=args.hu_max, augment=False, train_crop=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=use_amp, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=use_amp)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=use_amp)

    model = UNet(
        spatial_dims=2, in_channels=1, out_channels=1,
        channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2), num_res_units=2,
    ).to(device)

    criterion = WeightedDiceBCELoss(pos_weight=args.pos_weight).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    start_epoch = 1
    best_dice = -1.0
    epochs_no_improve = 0
    last_ckpt_path = out_dir / "last_checkpoint.pt"
    best_model_path = out_dir / "best_model.pth"
    log_csv_path = out_dir / "metrics_log.csv"

    if args.resume and last_ckpt_path.is_file():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_dice = float(ckpt["best_dice"])
        print(f"Resumed from epoch {start_epoch - 1} (best_val_dice={best_dice:.4f})")
    elif args.init_ckpt is not None:
        init_path = _resolve(args.init_ckpt)
        model.load_state_dict(torch.load(init_path, map_location=device, weights_only=True))
        print(f"Initialized weights from {init_path}")
    else:
        _init_final_bias(model, prior_prob=0.01)

    run_config: dict[str, Any] = {
        "architecture": "MONAI_UNet_2D_Fazil",
        "channels": [16, 32, 64, 128, 256],
        "strides": [2, 2, 2, 2],
        "num_res_units": 2,
        "preprocess_mode": args.preprocess_mode,
        "hu_window": [args.hu_min, args.hu_max],
        "patch_size": args.patch_size,
        "train_neg_pos_ratio": args.train_neg_pos_ratio,
        "copy_paste_prob": args.copy_paste_prob,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "early_stop_patience": args.early_stop_patience,
        "pos_weight": args.pos_weight,
        "threshold": args.threshold,
        "train_manifest": str(train_csv),
        "val_manifest": str(val_csv),
        "test_manifest": str(test_csv),
        "seed": args.seed,
        "device": str(device),
        "amp_dtype": str(amp_dtype) if use_amp else "fp32",
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    write_header = not (args.resume and log_csv_path.is_file())
    if write_header:
        with log_csv_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "epoch", "lr", "train_loss", "val_loss",
                "val_pos_dice", "val_pos_overlap_recall", "val_neg_fp_rate", "epoch_sec",
            ])

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        n_tr = 0
        for images, masks, _ in train_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                logits = model(images)
                loss = criterion(logits, masks)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
                optimizer.step()
            tr_loss += float(loss.item())
            n_tr += 1

        scheduler.step()
        tr_loss /= max(n_tr, 1)
        val_metrics = evaluate(model, val_loader, criterion, device, threshold=args.threshold, use_amp=use_amp, amp_dtype=amp_dtype)
        sec = time.time() - t0
        cur_lr = float(optimizer.param_groups[0]["lr"])

        print(
            f"[Epoch {epoch:03d}/{args.epochs:03d}] ({sec:.1f}s) lr={cur_lr:.2e} "
            f"train_loss={tr_loss:.4f} | val_loss={val_metrics['loss']:.4f} "
            f"val_dice={val_metrics['pos_dice']:.4f} val_recall={val_metrics['pos_overlap_recall']:.4f} "
            f"val_fp={val_metrics['neg_fp_rate']:.4f}"
        )

        with log_csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch, f"{cur_lr:.6e}", f"{tr_loss:.6f}", f"{val_metrics['loss']:.6f}",
                f"{val_metrics['pos_dice']:.6f}", f"{val_metrics['pos_overlap_recall']:.6f}",
                f"{val_metrics['neg_fp_rate']:.6f}", f"{sec:.2f}",
            ])

        if val_metrics["pos_dice"] > best_dice:
            best_dice = val_metrics["pos_dice"]
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"  -> New best val_dice={best_dice:.4f} saved to {best_model_path}")
        else:
            epochs_no_improve += 1

        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_dice": best_dice,
        }, last_ckpt_path)

        if args.early_stop_patience > 0 and epochs_no_improve >= args.early_stop_patience:
            print(
                f"Early stopping triggered at epoch {epoch} "
                f"(no val_dice improvement for {args.early_stop_patience} epochs; best={best_dice:.4f})."
            )
            break

    if best_model_path.is_file():
        model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    test_metrics = evaluate(model, test_loader, criterion, device, threshold=args.threshold, use_amp=use_amp, amp_dtype=amp_dtype)
    summary = {"best_val_pos_dice": best_dice, "test": test_metrics}
    (out_dir / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TEST SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
