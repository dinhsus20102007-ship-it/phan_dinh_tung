"""Next-gen 2.5D Lung Nodule Segmentation Trainer (`SegResNet` / `AttentionUnet` / `UNet`).

Genuinely new architectural & physics-based upgrades (NOT just hyperparameter bumps):
  1. Multi-Window + 2.5D input (`7` channels total):
       - 5 axial slices `[z-2, z-1, z, z+1, z+2]` in Lung window `[-1000, 400]` HU
       - Center slice `z` in Soft-tissue/Mediastinal window `[-160, 240]` HU
       - Center slice `z` in Wide/Vessel-Bone window `[-1200, 600]` HU
     Gives the network the exact multi-window contrast cues radiologists use.
  2. New backbone families via `--arch`:
       - `segresnet` (default): MONAI `SegResNet` (ResNet blocks + GroupNorm + dropout)
       - `attunet`: MONAI `AttentionUnet` (Attention Gates suppressing background vessels)
       - `unet`: MONAI residual `UNet` (InstanceNorm) for ablation
  3. Screening-oriented loss (`FN < FP`):
       - Pooled soft Dice (0.40) + Focal (0.25, alpha=0.80, gamma=2.0)
         + Tversky (0.35, alpha=0.35, beta=0.65 -> penalizes FN 1.86x harder than FP).
  4. Optional Hard-Negative Mining via `--hard-neg-csv` (oversamples clean train slices
     where a prior model produced high false-positive probabilities).
  5. Synchronized 2.5D augmentation, `grad_accum=2` (eff. batch=64), warmup+cosine LR,
     and EMA shadow weights (`decay=0.996`) for smooth validation convergence.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_fazil_25d import (  # noqa: E402
    _apply_neg_pos_ratio,
    _augment_25d,
    _crop_or_pad_25d,
    _hu_window,
    _load_image_and_mask,
    _load_image_only,
    _plot_curves,
    _resolve_neighbor_path,
    _select_manifest,
    build_slice_lookup,
    evaluate,
    seed_everything,
)


def _resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def build_model(arch: str, *, in_channels: int, init_filters: int = 32, dropout: float = 0.15) -> nn.Module:
    from monai.networks.nets import AttentionUnet, SegResNet, UNet

    arch = arch.lower()
    if arch == "segresnet":
        return SegResNet(
            spatial_dims=2,
            init_filters=init_filters,
            in_channels=in_channels,
            out_channels=1,
            dropout_prob=dropout,
            blocks_down=(1, 2, 2, 4),
            blocks_up=(1, 1, 1),
        )
    if arch == "attunet":
        channels = (init_filters, init_filters * 2, init_filters * 4, init_filters * 8, init_filters * 10)
        return AttentionUnet(
            spatial_dims=2,
            in_channels=in_channels,
            out_channels=1,
            channels=channels,
            strides=(2, 2, 2, 2),
            dropout=dropout,
        )
    if arch == "unet":
        channels = (init_filters, init_filters * 2, init_filters * 4, init_filters * 8, init_filters * 10)
        return UNet(
            spatial_dims=2,
            in_channels=in_channels,
            out_channels=1,
            channels=channels,
            strides=(2, 2, 2, 2),
            num_res_units=2,
            norm="INSTANCE",
            dropout=dropout,
        )
    raise ValueError(f"Unsupported architecture: {arch!r} (choose segresnet, attunet, or unet)")


class MultiWindow25DDataset(Dataset):
    """Produces `(C, H, W)` where C = `context_slices` (lung window) + 2 extra HU windows on center slice."""

    def __init__(
        self,
        df: pd.DataFrame,
        manifest_dir: Path,
        slice_lookup: dict[tuple[str, int], Path],
        *,
        context_slices: int = 5,
        multi_window: bool = True,
        patch_size: int = 256,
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
        self.multi_window = multi_window
        self.patch_size = patch_size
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
        center_lung = _hu_window(center_ct, -1000.0, 400.0)
        target_hw = center_lung.shape

        channels: list[np.ndarray] = [center_lung] * self.context_slices
        channels[self.half] = center_lung

        prev_pos_path, prev_pos_img = center_path, center_lung
        for offset in range(1, self.half + 1):
            p = _resolve_neighbor_path(self.slice_lookup, series_uid, center_z + offset, prev_pos_path)
            if p == prev_pos_path:
                img_n = prev_pos_img
            else:
                img_n = _hu_window(_load_image_only(p), -1000.0, 400.0)
                if img_n.shape != target_hw:
                    img_n = prev_pos_img
                else:
                    prev_pos_path, prev_pos_img = p, img_n
            channels[self.half + offset] = img_n

        prev_neg_path, prev_neg_img = center_path, center_lung
        for offset in range(1, self.half + 1):
            p = _resolve_neighbor_path(self.slice_lookup, series_uid, center_z - offset, prev_neg_path)
            if p == prev_neg_path:
                img_n = prev_neg_img
            else:
                img_n = _hu_window(_load_image_only(p), -1000.0, 400.0)
                if img_n.shape != target_hw:
                    img_n = prev_neg_img
                else:
                    prev_neg_path, prev_neg_img = p, img_n
            channels[self.half - offset] = img_n

        if self.multi_window:
            # Mediastinal / soft-tissue window + Wide vessel/bone window on center slice z
            channels.append(_hu_window(center_ct, -160.0, 240.0))
            channels.append(_hu_window(center_ct, -1200.0, 600.0))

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


class ScreeningDiceFocalTverskyLoss(nn.Module):
    """Pooled Dice + Focal + Tversky loss tuned so FN is penalized harder than FP."""

    def __init__(
        self,
        *,
        dice_weight: float = 0.40,
        focal_weight: float = 0.25,
        tversky_weight: float = 0.35,
        focal_alpha: float = 0.80,
        focal_gamma: float = 2.0,
        tversky_alpha: float = 0.35,
        tversky_beta: float = 0.65,
    ) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.tversky_weight = tversky_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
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
        alpha_t = torch.where(target > 0.5, self.focal_alpha, 1.0 - self.focal_alpha)
        focal_loss = (alpha_t * ((1.0 - pt).clamp(min=0.0) ** self.focal_gamma) * bce).mean()
        return self.dice_weight * dice_loss + self.focal_weight * focal_loss + self.tversky_weight * tversky_loss


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.996) -> None:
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


def _build_hard_neg_sampler(train_df: pd.DataFrame, hard_neg_csv: Path, boost: float = 2.5) -> WeightedRandomSampler | None:
    if not hard_neg_csv.is_file():
        print(f"[warn] hard-neg CSV not found: {hard_neg_csv}; using uniform shuffle.")
        return None
    hn_df = pd.read_csv(hard_neg_csv)
    if not {"series_uid", "slice_idx", "max_prob"}.issubset(hn_df.columns):
        print("[warn] hard-neg CSV missing required columns (series_uid, slice_idx, max_prob); using uniform shuffle.")
        return None
    hard_keys = {
        (str(r["series_uid"]), int(r["slice_idx"]))
        for _, r in hn_df.iterrows()
        if int(r.get("gt_pixels", 0)) == 0 and float(r.get("max_prob", 0.0)) >= 0.5
    }
    weights = []
    boosted = 0
    for _, row in train_df.iterrows():
        key = (str(row["series_uid"]), int(row["slice_idx"]))
        if int(row.get("has_foreground", 0)) == 0 and key in hard_keys:
            weights.append(float(boost))
            boosted += 1
        else:
            weights.append(1.0)
    print(f"[hard-neg-mining] boosted {boosted}/{len(train_df)} clean train slices by {boost}x")
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", choices=("segresnet", "attunet", "unet"), default="segresnet")
    ap.add_argument("--init-filters", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--input-2d-root", type=Path, default=ROOT / "data/processed/lidc_full/export_preprocessed_2d_np3")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "outputs/segresnet_25d_mw")
    ap.add_argument("--prefer-lung-manifest", action="store_true", default=True)
    ap.add_argument("--no-prefer-lung-manifest", action="store_false", dest="prefer_lung_manifest")
    ap.add_argument("--context-slices", type=int, default=5)
    ap.add_argument("--multi-window", action="store_true", default=True)
    ap.add_argument("--no-multi-window", action="store_false", dest="multi_window")
    ap.add_argument("--patch-size", type=int, default=256)
    ap.add_argument("--train-neg-pos-ratio", type=float, default=2.0)
    ap.add_argument("--hard-neg-csv", type=Path, default=None, help="Optional train_predictions.csv from prior model for hard-negative mining.")
    ap.add_argument("--hard-neg-boost", type=float, default=2.5)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=3e-4)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-train-slices", type=int, default=None)
    ap.add_argument("--max-val-slices", type=int, default=None)
    args = ap.parse_args(argv)

    seed_everything(args.seed)
    preprocessed_root = _resolve(args.input_2d_root)
    manifest_dir = preprocessed_root / "manifests"
    out_dir = _resolve(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_csv = _select_manifest(manifest_dir, "train", args.prefer_lung_manifest)
    val_csv = _select_manifest(manifest_dir, "validation", args.prefer_lung_manifest)
    test_csv = _select_manifest(manifest_dir, "test", args.prefer_lung_manifest)

    slice_lookup = build_slice_lookup(manifest_dir)
    in_channels = args.context_slices + (2 if args.multi_window else 0)
    print(f"Arch={args.arch} | context_slices={args.context_slices} | multi_window={args.multi_window} -> in_channels={in_channels}")

    train_df = _apply_neg_pos_ratio(pd.read_csv(train_csv), args.train_neg_pos_ratio, args.seed)
    val_df = pd.read_csv(val_csv)
    test_df = pd.read_csv(test_csv)
    if args.max_train_slices:
        train_df = train_df.head(args.max_train_slices)
    if args.max_val_slices:
        val_df = val_df.head(args.max_val_slices)

    train_ds = MultiWindow25DDataset(
        train_df, manifest_dir, slice_lookup,
        context_slices=args.context_slices, multi_window=args.multi_window,
        patch_size=args.patch_size, augment=True, train_crop=True,
    )
    val_ds = MultiWindow25DDataset(
        val_df, manifest_dir, slice_lookup,
        context_slices=args.context_slices, multi_window=args.multi_window,
        patch_size=args.patch_size, augment=False, train_crop=False,
    )
    test_ds = MultiWindow25DDataset(
        test_df, manifest_dir, slice_lookup,
        context_slices=args.context_slices, multi_window=args.multi_window,
        patch_size=args.patch_size, augment=False, train_crop=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    sampler = (
        _build_hard_neg_sampler(train_df, _resolve(args.hard_neg_csv), boost=args.hard_neg_boost)
        if args.hard_neg_csv is not None
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=use_amp,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=use_amp)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=use_amp)

    model = build_model(args.arch, in_channels=in_channels, init_filters=args.init_filters, dropout=args.dropout).to(device)
    _init_final_bias(model, prior_prob=0.01)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params / 1e6:.2f}M | device={device} | amp={amp_dtype}")

    ema = ModelEMA(model, decay=args.ema_decay)
    criterion = ScreeningDiceFocalTverskyLoss().to(device)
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
        "architecture": args.arch,
        "init_filters": args.init_filters,
        "dropout": args.dropout,
        "context_slices": args.context_slices,
        "multi_window": args.multi_window,
        "windows_hu": [[-1000, 400], [-160, 240], [-1200, 600]] if args.multi_window else [[-1000, 400]],
        "in_channels": in_channels,
        "loss": "ScreeningDiceFocalTverskyLoss(dice=0.4,focal=0.25,tversky=0.35,a=0.35,b=0.65)",
        "patch_size": args.patch_size,
        "train_neg_pos_ratio": args.train_neg_pos_ratio,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "epochs": args.epochs,
        "warmup_epochs": args.warmup_epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "ema_decay": args.ema_decay,
        "threshold": args.threshold,
        "train_manifest": str(train_csv),
        "val_manifest": str(val_csv),
        "test_manifest": str(test_csv),
        "seed": args.seed,
        "device": str(device),
        "amp_dtype": str(amp_dtype) if use_amp else "fp32",
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    if not (args.resume and log_csv_path.is_file()):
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

    _plot_curves(log_csv_path, out_dir / "training_curves.png", f"{args.arch}_25d_mw")

    if best_model_path.is_file():
        ema.ema.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    test_metrics = evaluate(
        ema.ema, test_loader, criterion, device,
        threshold=args.threshold, use_amp=use_amp, amp_dtype=amp_dtype,
    )
    summary = {"best_val_pooled_pixel_f1": best_score, "test": test_metrics}
    (out_dir / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TEST SUMMARY (NEXTGEN EMA BEST) ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
