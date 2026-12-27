"""Train a 2.5D (5-slice context stack) MONAI Residual UNet on `export_preprocessed_2d`.

Upgrades over the 2D baseline (`train_fazil_2d.py`):
  1. 2.5D input (`--context-slices 5` -> `[z-2, z-1, z, z+1, z+2]` as 5 input channels,
     mask kept on center slice `z`) — lets the network distinguish elongated vessels from
     spherical nodules in 3D space at near-2D GPU speed & memory.
  2. Stronger backbone: `channels=(32, 64, 128, 256, 320)`, `norm="INSTANCE"` (nnU-Net
     style, far more stable than BatchNorm under high background ratio), `dropout=0.1`.
  3. `Pooled Dice + Binary Focal Loss` (`gamma=2.0, alpha=0.75`) for small/faint nodules.
  4. Full synchronized 2.5D augmentation (flip, rot90, affine +/-15 deg & scale 0.88-1.12x
     applied identically across all Z channels + mask; intensity/gamma/blur/sharpen on stack).
     Synthetic copy-paste is removed to eliminate train/val distribution gap.
  5. EMA (Exponential Moving Average, decay=0.995) shadow weights used for validation &
     `best_model.pth` checkpoint selection -> dramatically smoother convergence curves.
  6. Automatic `training_curves.png` plot and full `run_config.json` / `test_summary.json`.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import affine_transform, gaussian_filter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]


def _resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _hu_window(ct_hu: np.ndarray, hu_min: float = -1000.0, hu_max: float = 400.0) -> np.ndarray:
    clipped = np.clip(np.asarray(ct_hu, dtype=np.float32), hu_min, hu_max)
    return (clipped - hu_min) / max(hu_max - hu_min, 1e-6)


def _load_image_only(img_path: Path, mask_path: Path | None = None) -> np.ndarray:
    if img_path.suffix == ".npz":
        with np.load(img_path, allow_pickle=False) as z:
            return np.asarray(z["image"], dtype=np.float32)
    return np.load(img_path, allow_pickle=False).astype(np.float32, copy=False)


def _load_image_and_mask(img_path: Path, mask_path: Path | None) -> tuple[np.ndarray, np.ndarray]:
    if img_path.suffix == ".npz":
        with np.load(img_path, allow_pickle=False) as z:
            return np.asarray(z["image"], dtype=np.float32), (np.asarray(z["mask"], dtype=np.uint8) > 0).astype(np.float32)
    ct = np.load(img_path, allow_pickle=False).astype(np.float32, copy=False)
    assert mask_path is not None
    mask = (np.load(mask_path, allow_pickle=False) > 0).astype(np.float32)
    return ct, mask


def build_slice_lookup(manifest_dir: Path) -> dict[tuple[str, int], Path]:
    """Index all available `.npz`/`.npy` slice paths by `(series_uid, slice_idx)`.

    Reads every split manifest present in `manifest_dir` (including non-lung CSVs if present)
    so boundary lung slices can borrow real adjacent anatomy slices.
    """
    lookup: dict[tuple[str, int], Path] = {}
    for csv_name in (
        "train.csv",
        "train_lung.csv",
        "train_non_lung.csv",
        "validation.csv",
        "validation_lung.csv",
        "validation_non_lung.csv",
        "test.csv",
        "test_lung.csv",
        "test_non_lung.csv",
    ):
        csv_path = manifest_dir / csv_name
        if not csv_path.is_file():
            continue
        df = pd.read_csv(csv_path, usecols=["series_uid", "slice_idx", "image"])
        for series_uid, slice_idx, img_str in df.itertuples(index=False, name=None):
            key = (str(series_uid), int(slice_idx))
            if key in lookup:
                continue
            p = Path(str(img_str))
            if not p.is_absolute():
                p = (manifest_dir / p).resolve()
            if p.is_file():
                lookup[key] = p
    return lookup


def _resolve_neighbor_path(
    lookup: dict[tuple[str, int], Path],
    series_uid: str,
    target_z: int,
    fallback_path: Path,
) -> Path:
    exact = lookup.get((series_uid, target_z))
    if exact is not None:
        return exact
    # Fall back by 1 step toward the center slice if an exact neighbor wasn't saved.
    return fallback_path


def _crop_or_pad_25d(
    stack: np.ndarray,
    mask: np.ndarray,
    patch_size: int,
    *,
    random_crop: bool,
    fg_prob: float = 0.67,
    center_on_mask: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop or pad `(C, H, W)` stack and `(H, W)` mask consistently."""
    _, h, w = stack.shape
    pad_h = max(0, patch_size - h)
    pad_w = max(0, patch_size - w)
    if pad_h > 0 or pad_w > 0:
        pt = pad_h // 2
        pb = pad_h - pt
        pl = pad_w // 2
        pr = pad_w - pl
        stack = np.pad(stack, ((0, 0), (pt, pb), (pl, pr)), mode="constant", constant_values=0.0)
        mask = np.pad(mask, ((pt, pb), (pl, pr)), mode="constant", constant_values=0.0)
        _, h, w = stack.shape

    if h == patch_size and w == patch_size:
        return stack, mask

    if random_crop:
        ys, xs = np.where(mask > 0)
        if ys.size > 0 and random.random() < fg_prob:
            idx = random.randrange(len(ys))
            cy, cx = int(ys[idx]), int(xs[idx])
            jy = random.randint(-patch_size // 6, patch_size // 6)
            jx = random.randint(-patch_size // 6, patch_size // 6)
            y1 = max(0, min(cy + jy - patch_size // 2, h - patch_size))
            x1 = max(0, min(cx + jx - patch_size // 2, w - patch_size))
        else:
            y1 = random.randint(0, h - patch_size)
            x1 = random.randint(0, w - patch_size)
    elif center_on_mask:
        ys, xs = np.where(mask > 0)
        if ys.size > 0:
            cy = int((ys.min() + ys.max()) // 2)
            cx = int((xs.min() + xs.max()) // 2)
            y1 = max(0, min(cy - patch_size // 2, h - patch_size))
            x1 = max(0, min(cx - patch_size // 2, w - patch_size))
        else:
            y1 = (h - patch_size) // 2
            x1 = (w - patch_size) // 2
    else:
        y1 = (h - patch_size) // 2
        x1 = (w - patch_size) // 2

    return stack[:, y1 : y1 + patch_size, x1 : x1 + patch_size], mask[y1 : y1 + patch_size, x1 : x1 + patch_size]


def _augment_25d(stack: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Synchronized spatial + CT-realistic intensity augmentation on `(C, H, W)` stack."""
    out = stack.astype(np.float32, copy=True)
    m = (mask > 0).astype(np.uint8, copy=True)
    c_dim, h, w = out.shape

    # 1. Random flips (Y, X)
    if rng.random() < 0.5:
        out = np.flip(out, axis=2)
        m = np.flip(m, axis=1)
    if rng.random() < 0.5:
        out = np.flip(out, axis=1)
        m = np.flip(m, axis=0)

    # 2. Random 90-degree rotation in-plane
    if rng.random() < 0.5:
        k = int(rng.integers(1, 4))
        out = np.rot90(out, k=k, axes=(1, 2))
        m = np.rot90(m, k=k, axes=(0, 1))

    out = np.ascontiguousarray(out)
    m = np.ascontiguousarray(m)

    # 3. Synchronized 2D affine rotation (+/-20 deg) + scale (0.85-1.15x)
    if rng.random() < 0.5:
        angle_rad = float(np.deg2rad(rng.uniform(-20.0, 20.0)))
        scale = float(rng.uniform(0.85, 1.15))
        ca, sa = np.cos(angle_rad), np.sin(angle_rad)
        mat = np.array([[ca, -sa], [sa, ca]], dtype=np.float64) / scale
        center = (np.array([h, w], dtype=np.float64) - 1.0) / 2.0
        offset = center - mat @ center
        for ch in range(c_dim):
            out[ch] = affine_transform(out[ch], mat, offset=offset, order=1, mode="constant", cval=0.0)
        m = (affine_transform(m, mat, offset=offset, order=0, mode="constant", cval=0) > 0).astype(np.uint8)

    # 3b. Slight outer Z-channel dropout (robustness to slice thickness & boundary slices)
    if c_dim >= 5 and rng.random() < 0.15:
        half = c_dim // 2
        if rng.random() < 0.5:
            out[0] = out[1]
        if rng.random() < 0.5:
            out[-1] = out[-2]
        if c_dim >= 7 and rng.random() < 0.1:
            out[1] = out[half - 1]
            out[-2] = out[half + 1]

    # 4. Contrast / brightness jitter (consistent across Z channels)
    if rng.random() < 0.25:
        scale_i = float(rng.uniform(0.88, 1.12))
        shift_i = float(rng.normal(0.0, 0.03))
        out = np.clip(out * scale_i + shift_i, 0.0, 1.0)

    # 5. Random gamma (consistent across Z channels)
    if rng.random() < 0.25:
        gamma = float(rng.uniform(0.82, 1.22))
        out = np.power(np.clip(out, 1e-6, 1.0), gamma).astype(np.float32)

    # 6. Slight Gaussian blur or mild unsharp mask (multi-vendor CT kernel robustness)
    roll = rng.random()
    if roll < 0.15:
        sigma = float(rng.uniform(0.35, 0.85))
        for ch in range(c_dim):
            out[ch] = gaussian_filter(out[ch], sigma=sigma)
    elif roll < 0.25:
        amount = float(rng.uniform(0.25, 0.7))
        for ch in range(c_dim):
            blurred = gaussian_filter(out[ch], sigma=0.8)
            out[ch] = np.clip(out[ch] + amount * (out[ch] - blurred), 0.0, 1.0)

    # 7. Mild Gaussian noise
    if rng.random() < 0.2:
        std = float(rng.uniform(0.005, 0.025))
        out = np.clip(out + rng.normal(0.0, std, size=out.shape).astype(np.float32), 0.0, 1.0)

    return np.ascontiguousarray(out, dtype=np.float32), np.ascontiguousarray(m.astype(np.float32))


class LIDC25DSliceDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        manifest_dir: Path,
        slice_lookup: dict[tuple[str, int], Path],
        *,
        context_slices: int = 5,
        patch_size: int = 256,
        hu_min: float = -1000.0,
        hu_max: float = 400.0,
        augment: bool = False,
        train_crop: bool = False,
        fg_prob: float = 0.67,
    ) -> None:
        if context_slices % 2 != 1 or context_slices < 1:
            raise ValueError(f"context_slices must be odd and >= 1, got {context_slices}")
        self.df = df.reset_index(drop=True)
        self.manifest_dir = manifest_dir
        self.slice_lookup = slice_lookup
        self.context_slices = context_slices
        self.half = context_slices // 2
        self.patch_size = patch_size
        self.hu_min = hu_min
        self.hu_max = hu_max
        self.augment = augment
        self.train_crop = train_crop
        self.fg_prob = fg_prob

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_row_path(self, raw: Any) -> Path:
        p = Path(str(raw))
        return p if p.is_absolute() else (self.manifest_dir / p).resolve()

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        row = self.df.iloc[idx]
        series_uid = str(row["series_uid"])
        center_z = int(row["slice_idx"])
        center_path = self._resolve_row_path(row["image"])
        mask_path = self._resolve_row_path(row["mask"]) if "mask" in row else None

        center_ct, mask = _load_image_and_mask(center_path, mask_path)
        center_img = _hu_window(center_ct, self.hu_min, self.hu_max)
        target_hw = center_img.shape

        channels: list[np.ndarray] = [center_img] * self.context_slices
        channels[self.half] = center_img

        # Fill outward from center so missing outer slices gracefully replicate the nearest valid slice.
        prev_pos_path = center_path
        prev_pos_img = center_img
        for offset in range(1, self.half + 1):
            p = _resolve_neighbor_path(self.slice_lookup, series_uid, center_z + offset, prev_pos_path)
            if p == prev_pos_path:
                img_n = prev_pos_img
            else:
                ct_n = _load_image_only(p)
                img_n = _hu_window(ct_n, self.hu_min, self.hu_max)
                if img_n.shape != target_hw:
                    img_n = prev_pos_img
                else:
                    prev_pos_path = p
                    prev_pos_img = img_n
            channels[self.half + offset] = img_n

        prev_neg_path = center_path
        prev_neg_img = center_img
        for offset in range(1, self.half + 1):
            p = _resolve_neighbor_path(self.slice_lookup, series_uid, center_z - offset, prev_neg_path)
            if p == prev_neg_path:
                img_n = prev_neg_img
            else:
                ct_n = _load_image_only(p)
                img_n = _hu_window(ct_n, self.hu_min, self.hu_max)
                if img_n.shape != target_hw:
                    img_n = prev_neg_img
                else:
                    prev_neg_path = p
                    prev_neg_img = img_n
            channels[self.half - offset] = img_n

        stack = np.stack(channels, axis=0)
        has_fg = int(mask.sum() > 0)

        stack, mask = _crop_or_pad_25d(
            stack,
            mask,
            self.patch_size,
            random_crop=self.train_crop,
            fg_prob=self.fg_prob,
            center_on_mask=has_fg > 0,
        )
        if self.augment:
            rng = np.random.default_rng()
            stack, mask = _augment_25d(stack, mask, rng)

        return torch.from_numpy(stack).float(), torch.from_numpy(mask[None]).float(), has_fg


class PooledDiceFocalLoss(nn.Module):
    """Pooled soft Dice + Binary Focal + Tversky loss for small/faint lung nodules."""

    def __init__(
        self,
        *,
        dice_weight: float = 0.4,
        focal_weight: float = 0.3,
        tversky_weight: float = 0.3,
        alpha: float = 0.75,
        gamma: float = 2.0,
        tversky_alpha: float = 0.4,
        tversky_beta: float = 0.6,
    ) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.tversky_weight = tversky_weight
        self.alpha = alpha
        self.gamma = gamma
        self.tversky_alpha = tversky_alpha
        self.tversky_beta = tversky_beta

    def forward(self, logits: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        tp = (probs * target).sum()
        fp = (probs * (1.0 - target)).sum()
        fn = ((1.0 - probs) * target).sum()

        dice_loss = 1.0 - (2.0 * tp + smooth) / (2.0 * tp + fp + fn + smooth)
        tversky_loss = 1.0 - (tp + smooth) / (tp + self.tversky_alpha * fp + self.tversky_beta * fn + smooth)

        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        pt = torch.where(target > 0.5, probs, 1.0 - probs)
        alpha_t = torch.where(target > 0.5, self.alpha, 1.0 - self.alpha)
        focal_loss = (alpha_t * ((1.0 - pt).clamp(min=0.0) ** self.gamma) * bce).mean()
        return self.dice_weight * dice_loss + self.focal_weight * focal_loss + self.tversky_weight * tversky_loss


class ModelEMA:
    """Exponential Moving Average of model weights for smoother validation & better generalization."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def _init_final_bias(model: nn.Module, prior_prob: float = 0.01) -> None:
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
    pix_tp = pix_fp = pix_fn = 0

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
            pix_tp += int((preds * masks).sum().item())
            pix_fp += int((preds * (1.0 - masks)).sum().item())
            pix_fn += int(((1.0 - preds) * masks).sum().item())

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

    pooled_f1 = (2.0 * pix_tp) / max(2.0 * pix_tp + pix_fp + pix_fn, 1.0)
    return {
        "loss": total_loss / max(n_batches, 1),
        "pos_dice": pos_dice_sum / max(pos_count, 1) if pos_count > 0 else 0.0,
        "pooled_pixel_f1": pooled_f1,
        "pos_overlap_recall": pos_overlap_hits / max(pos_count, 1) if pos_count > 0 else 0.0,
        "neg_fp_rate": neg_fp_count / max(neg_count, 1) if neg_count > 0 else 0.0,
    }


def _plot_curves(csv_path: Path, out_path: Path, label: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(csv_path)
    best_idx = df["val_pooled_pixel_f1"].idxmax()
    best_ep = int(df.loc[best_idx, "epoch"])
    best_f1 = float(df.loc[best_idx, "val_pooled_pixel_f1"])

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes[0, 0].plot(df["epoch"], df["train_loss"], label="train", linewidth=2)
    axes[0, 0].plot(df["epoch"], df["val_loss"], label="val (EMA)", linewidth=2, linestyle="--")
    axes[0, 0].set_title("Loss (Pooled Dice + Focal)")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].grid(alpha=0.3)
    axes[0, 0].legend()

    axes[0, 1].plot(df["epoch"], df["val_pos_dice"], label="val_pos_dice (EMA)", linewidth=2)
    axes[0, 1].plot(df["epoch"], df["val_pooled_pixel_f1"], label="val_pooled_pixel_f1 (EMA)", color="tab:green", linewidth=2)
    axes[0, 1].scatter([best_ep], [best_f1], color="red", zorder=5, label=f"Best ep {best_ep}: {best_f1:.4f}")
    axes[0, 1].set_title("Validation Dice / Pooled Pixel F1")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Dice / F1")
    axes[0, 1].grid(alpha=0.3)
    axes[0, 1].legend()

    axes[1, 0].plot(df["epoch"], df["val_pos_overlap_recall"], label="Recall", color="tab:blue", linewidth=2)
    axes[1, 0].plot(df["epoch"], df["val_neg_fp_rate"], label="FP Rate", color="tab:red", linewidth=2)
    axes[1, 0].set_title("Validation Overlap Recall vs Negative FP Rate")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Rate")
    axes[1, 0].grid(alpha=0.3)
    axes[1, 0].legend()

    axes[1, 1].plot(df["epoch"], df["lr"], color="tab:purple", linewidth=2)
    axes[1, 1].set_title("Learning Rate (CosineAnnealingLR)")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("LR")
    axes[1, 1].set_yscale("log")
    axes[1, 1].grid(alpha=0.3)

    fig.suptitle(f"2.5D Training Curves — {label} (best val_pooled_f1={best_f1:.4f} @ ep {best_ep})", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"Saved training graph: {out_path}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-2d-root", type=Path, default=ROOT / "data/processed/lidc_full/export_preprocessed_2d_np3")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "outputs/fazil_unet_25d_s7_v2")
    ap.add_argument("--prefer-lung-manifest", action="store_true", default=True)
    ap.add_argument("--no-prefer-lung-manifest", action="store_false", dest="prefer_lung_manifest")
    ap.add_argument("--context-slices", type=int, default=7, help="Odd number of axial slices stacked as channels (e.g. 3, 5, or 7).")
    ap.add_argument("--channels", type=int, nargs="+", default=[32, 64, 128, 256, 320])
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--hu-min", type=float, default=-1000.0)
    ap.add_argument("--hu-max", type=float, default=400.0)
    ap.add_argument("--patch-size", type=int, default=256)
    ap.add_argument("--train-neg-pos-ratio", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps (effective batch = batch_size * grad_accum).")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=3e-4)
    ap.add_argument("--focal-alpha", type=float, default=0.75)
    ap.add_argument("--focal-gamma", type=float, default=2.0)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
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

    slice_lookup = build_slice_lookup(manifest_dir)
    print(f"Indexed {len(slice_lookup)} unique (series_uid, slice_idx) slices for 2.5D context={args.context_slices}")

    train_df = _apply_neg_pos_ratio(pd.read_csv(train_csv), args.train_neg_pos_ratio, args.seed)
    val_df = pd.read_csv(val_csv)
    test_df = pd.read_csv(test_csv)
    if args.max_train_slices:
        train_df = train_df.head(args.max_train_slices)
    if args.max_val_slices:
        val_df = val_df.head(args.max_val_slices)

    print(
        f"Manifests: train={train_csv.name} ({len(train_df)}) | "
        f"val={val_csv.name} ({len(val_df)}) | test={test_csv.name} ({len(test_df)})"
    )

    train_ds = LIDC25DSliceDataset(
        train_df, manifest_dir, slice_lookup,
        context_slices=args.context_slices, patch_size=args.patch_size,
        hu_min=args.hu_min, hu_max=args.hu_max, augment=True, train_crop=True,
    )
    val_ds = LIDC25DSliceDataset(
        val_df, manifest_dir, slice_lookup,
        context_slices=args.context_slices, patch_size=args.patch_size,
        hu_min=args.hu_min, hu_max=args.hu_max, augment=False, train_crop=False,
    )
    test_ds = LIDC25DSliceDataset(
        test_df, manifest_dir, slice_lookup,
        context_slices=args.context_slices, patch_size=args.patch_size,
        hu_min=args.hu_min, hu_max=args.hu_max, augment=False, train_crop=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=use_amp)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=use_amp)

    channels = tuple(int(c) for c in args.channels)
    strides = tuple([2] * (len(channels) - 1))
    model = UNet(
        spatial_dims=2,
        in_channels=args.context_slices,
        out_channels=1,
        channels=channels,
        strides=strides,
        num_res_units=2,
        norm="INSTANCE",
        dropout=args.dropout,
    ).to(device)
    _init_final_bias(model, prior_prob=0.01)

    ema = ModelEMA(model, decay=args.ema_decay)
    criterion = PooledDiceFocalLoss(alpha=args.focal_alpha, gamma=args.focal_gamma).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def _lr_lambda(ep_idx: int) -> float:
        warmup = max(0, args.warmup_epochs)
        if warmup > 0 and ep_idx < warmup:
            return float(ep_idx + 1) / float(warmup)
        progress = float(ep_idx - warmup) / float(max(1, args.epochs - warmup))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    start_epoch = 1
    best_score = -1.0
    last_ckpt_path = out_dir / "last_checkpoint.pt"
    best_model_path = out_dir / "best_model.pth"
    log_csv_path = out_dir / "metrics_log.csv"

    if args.resume and last_ckpt_path.is_file():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema.ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt["best_score"])
        print(f"Resumed from epoch {start_epoch - 1} (best_val_pooled_f1={best_score:.4f})")

    run_config: dict[str, Any] = {
        "architecture": "MONAI_UNet_25D_InstanceNorm",
        "context_slices": args.context_slices,
        "in_channels": args.context_slices,
        "channels": list(channels),
        "strides": list(strides),
        "num_res_units": 2,
        "norm": "INSTANCE",
        "dropout": args.dropout,
        "loss": "PooledDiceFocalLoss",
        "focal_alpha": args.focal_alpha,
        "focal_gamma": args.focal_gamma,
        "ema_decay": args.ema_decay,
        "preprocess_mode": "hu_window",
        "hu_window": [args.hu_min, args.hu_max],
        "patch_size": args.patch_size,
        "train_neg_pos_ratio": args.train_neg_pos_ratio,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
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
                "val_pos_dice", "val_pooled_pixel_f1",
                "val_pos_overlap_recall", "val_neg_fp_rate", "epoch_sec",
            ])

    grad_accum = max(1, int(args.grad_accum))
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        n_tr = 0
        optimizer.zero_grad(set_to_none=True)
        for step_idx, (images, masks, _) in enumerate(train_loader, 1):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                logits = model(images)
                loss = criterion(logits, masks)
                scaled_loss = loss / grad_accum
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)

            tr_loss += float(loss.item())
            n_tr += 1

        scheduler.step()
        tr_loss /= max(n_tr, 1)
        val_metrics = evaluate(
            ema.ema, val_loader, criterion, device,
            threshold=args.threshold, use_amp=use_amp, amp_dtype=amp_dtype,
        )
        sec = time.time() - t0
        cur_lr = float(optimizer.param_groups[0]["lr"])

        print(
            f"[Epoch {epoch:03d}/{args.epochs:03d}] ({sec:.1f}s) lr={cur_lr:.2e} "
            f"train_loss={tr_loss:.4f} | val_loss={val_metrics['loss']:.4f} "
            f"val_dice={val_metrics['pos_dice']:.4f} val_pooled_f1={val_metrics['pooled_pixel_f1']:.4f} "
            f"val_recall={val_metrics['pos_overlap_recall']:.4f} val_fp={val_metrics['neg_fp_rate']:.4f}",
            flush=True,
        )

        with log_csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch, f"{cur_lr:.6e}", f"{tr_loss:.6f}", f"{val_metrics['loss']:.6f}",
                f"{val_metrics['pos_dice']:.6f}", f"{val_metrics['pooled_pixel_f1']:.6f}",
                f"{val_metrics['pos_overlap_recall']:.6f}", f"{val_metrics['neg_fp_rate']:.6f}",
                f"{sec:.2f}",
            ])

        if val_metrics["pooled_pixel_f1"] > best_score:
            best_score = val_metrics["pooled_pixel_f1"]
            torch.save(ema.ema.state_dict(), best_model_path)
            print(f"  -> New best EMA val_pooled_f1={best_score:.4f} saved to {best_model_path}", flush=True)

        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "ema": ema.ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_score": best_score,
        }, last_ckpt_path)

    _plot_curves(log_csv_path, out_dir / "training_curves.png", out_dir.name)

    if best_model_path.is_file():
        ema.ema.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    test_metrics = evaluate(
        ema.ema, test_loader, criterion, device,
        threshold=args.threshold, use_amp=use_amp, amp_dtype=amp_dtype,
    )
    summary = {"best_val_pooled_pixel_f1": best_score, "test": test_metrics}
    (out_dir / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TEST SUMMARY (EMA BEST CHECKPOINT) ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
