"""Export predictions (overlay PNGs, metrics CSV/JSON, and optional probability NPZ)
from a trained `train_fazil_2d.py` checkpoint (`best_model.pth` + `run_config.json`).

Designed for:
  1. Visual inspection of TP / FP / FN overlay PNGs (`CT | GT | Prob | Pred`).
  2. Handing off compact `float16` probability maps to teammates building postprocessing
     (so they can sweep `threshold` and `min_area` on CPU without re-running the model).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_fazil_2d import LIDCSliceDataset  # noqa: E402


def _resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _stats(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    return {
        "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "f1_dice": (2 * tp) / max(2 * tp + fp + fn, 1),
        "iou": tp / max(tp + fp + fn, 1),
    }


def _save_overlay_png(
    out_path: Path,
    img: np.ndarray,
    gt: np.ndarray,
    prob: np.ndarray,
    pred: np.ndarray,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("CT (windowed)")
    axes[1].imshow(img, cmap="gray")
    axes[1].imshow(gt, cmap="Reds", alpha=0.5 * (gt > 0))
    axes[1].set_title(f"GT ({int(gt.sum())} px)")
    axes[2].imshow(prob, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[2].set_title(f"Prob (max={float(prob.max()):.2f})")
    axes[3].imshow(img, cmap="gray")
    axes[3].imshow(gt, cmap="Reds", alpha=0.4 * (gt > 0))
    axes[3].imshow(pred, cmap="Blues", alpha=0.5 * (pred > 0))
    axes[3].set_title(f"Pred ({int(pred.sum())} px)")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def _predict_with_tta(model: torch.nn.Module, imgs: torch.Tensor, tta_mode: str) -> torch.Tensor:
    """Run 1x (none), 4x (flips), or 8x (D4 flips + rot90) test-time augmentation."""
    if tta_mode == "none":
        return torch.sigmoid(model(imgs))

    # 4x: identity, hflip, vflip, hvflip
    probs = torch.sigmoid(model(imgs))
    p_h = torch.sigmoid(model(torch.flip(imgs, dims=[3])))
    probs = probs + torch.flip(p_h, dims=[3])
    p_v = torch.sigmoid(model(torch.flip(imgs, dims=[2])))
    probs = probs + torch.flip(p_v, dims=[2])
    p_hv = torch.sigmoid(model(torch.flip(imgs, dims=[2, 3])))
    probs = probs + torch.flip(p_hv, dims=[2, 3])
    if tta_mode == "4x":
        return probs / 4.0

    # 8x: add 90-degree rotated variants (full D4 dihedral group)
    imgs_r = torch.rot90(imgs, k=1, dims=[2, 3])
    pr = torch.sigmoid(model(imgs_r))
    probs = probs + torch.rot90(pr, k=3, dims=[2, 3])
    pr_h = torch.sigmoid(model(torch.flip(imgs_r, dims=[3])))
    probs = probs + torch.rot90(torch.flip(pr_h, dims=[3]), k=3, dims=[2, 3])
    pr_v = torch.sigmoid(model(torch.flip(imgs_r, dims=[2])))
    probs = probs + torch.rot90(torch.flip(pr_v, dims=[2]), k=3, dims=[2, 3])
    pr_hv = torch.sigmoid(model(torch.flip(imgs_r, dims=[2, 3])))
    probs = probs + torch.rot90(torch.flip(pr_hv, dims=[2, 3]), k=3, dims=[2, 3])
    return probs / 8.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=ROOT / "outputs/fazil_unet_2d_full_e80",
        help="Training output directory containing best_model.pth and run_config.json.",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where to write overlays/metrics/prob maps (defaults to <run-dir>/exported_predictions).",
    )
    ap.add_argument("--split", choices=("validation", "test", "train"), default="test")
    ap.add_argument("--threshold", type=float, default=None, help="Override threshold from run_config.json.")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--save-overlays-per-type", type=int, default=15, help="Max overlay PNGs per bucket (TP/FP/FN).")
    ap.add_argument(
        "--save-prob-npz",
        action="store_true",
        help="Save compact float16 probability maps + GT masks per slice for postprocessing teammates.",
    )
    ap.add_argument(
        "--tta",
        choices=("none", "4x", "8x"),
        default="none",
        help="Test-time augmentation: 'none' (1x), '4x' (flips), or '8x' (full D4 flips + rot90).",
    )
    ap.add_argument("--max-slices", type=int, default=None)
    args = ap.parse_args(argv)

    from monai.networks.nets import UNet

    run_dir = _resolve(args.run_dir)
    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    out_dir = _resolve(args.output_dir) if args.output_dir is not None else (run_dir / "exported_predictions")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_key = {"train": "train_manifest", "validation": "val_manifest", "test": "test_manifest"}[args.split]
    manifest_path = Path(cfg[manifest_key])
    df = pd.read_csv(manifest_path)
    if args.max_slices is not None and args.max_slices > 0:
        df = df.head(args.max_slices).reset_index(drop=True)

    threshold = float(args.threshold if args.threshold is not None else cfg.get("threshold", 0.5))
    ds = LIDCSliceDataset(
        df,
        manifest_path.parent,
        patch_size=int(cfg["patch_size"]),
        preprocess_mode=str(cfg["preprocess_mode"]),
        hu_min=float(cfg["hu_window"][0]),
        hu_max=float(cfg["hu_window"][1]),
        augment=False,
        train_crop=False,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=1,
        channels=tuple(cfg["channels"]),
        strides=tuple(cfg["strides"]),
        num_res_units=int(cfg["num_res_units"]),
    ).to(device)
    model.load_state_dict(torch.load(run_dir / "best_model.pth", map_location=device, weights_only=True))
    model.eval()

    overlay_dir = out_dir / "overlays" / args.split
    prob_dir = out_dir / "prob_maps" / args.split
    if args.save_prob_npz:
        prob_dir.mkdir(parents=True, exist_ok=True)

    saved_counts = {"TP": 0, "FP": 0, "FN": 0}
    pix_tp = pix_fp = pix_fn = pix_tn = 0
    sl_tp = sl_fp = sl_fn = sl_tn = 0
    records: list[dict[str, Any]] = []

    row_idx = 0
    with torch.inference_mode():
        for imgs, masks, _ in loader:
            probs = _predict_with_tta(model, imgs.to(device, non_blocking=True), args.tta).cpu().numpy()[:, 0]
            imgs_np = imgs.numpy()[:, 0]
            gt_np = (masks.numpy()[:, 0] > 0.5).astype(np.uint8)
            pred_np = (probs >= threshold).astype(np.uint8)

            for i in range(probs.shape[0]):
                r = df.iloc[row_idx]
                row_idx += 1

                p = pred_np[i]
                g = gt_np[i]
                pr = probs[i]

                inter = int((p & g).sum())
                p_px = int(p.sum())
                g_px = int(g.sum())
                union = int((p | g).sum())

                pix_tp += inter
                pix_fp += p_px - inter
                pix_fn += g_px - inter
                pix_tn += int(p.size) - union

                g_pos = g_px > 0
                p_pos = p_px > 0
                if g_pos and p_pos:
                    status = "TP"
                    sl_tp += 1
                elif not g_pos and p_pos:
                    status = "FP"
                    sl_fp += 1
                elif g_pos and not p_pos:
                    status = "FN"
                    sl_fn += 1
                else:
                    status = "TN"
                    sl_tn += 1

                dice = (2.0 * inter / (p_px + g_px)) if g_pos else np.nan
                patient_id = str(r["patient_id"])
                series_tail = str(r["series_uid"]).split(".")[-1][-8:]
                slice_idx = int(r["slice_idx"])
                stem = f"{patient_id}_{series_tail}_s{slice_idx:04d}"

                if args.save_prob_npz and (g_pos or p_pos or float(pr.max()) >= 0.1):
                    np.savez_compressed(
                        prob_dir / f"{stem}.npz",
                        prob=pr.astype(np.float16),
                        mask=g.astype(np.uint8),
                    )

                if status in saved_counts and saved_counts[status] < args.save_overlays_per_type:
                    dice_txt = f"{dice:.3f}" if g_pos else "n/a"
                    _save_overlay_png(
                        overlay_dir / status.lower() / f"{stem}.png",
                        imgs_np[i],
                        g,
                        pr,
                        p,
                        f"{args.split} | {status} | {stem} | dice={dice_txt} | thr={threshold}",
                    )
                    saved_counts[status] += 1

                records.append({
                    "patient_id": patient_id,
                    "series_uid": str(r["series_uid"]),
                    "slice_idx": slice_idx,
                    "status": status,
                    "gt_pixels": g_px,
                    "pred_pixels": p_px,
                    "inter_pixels": inter,
                    "dice_pos": dice,
                    "max_prob": float(pr.max()),
                    "saved_prob_npz": bool(args.save_prob_npz and (g_pos or p_pos or float(pr.max()) >= 0.1)),
                })

            if row_idx % 2000 == 0 or row_idx == len(df):
                print(f"  [{row_idx}/{len(df)}] exported")

    pred_df = pd.DataFrame(records)
    pred_df.to_csv(out_dir / f"{args.split}_predictions.csv", index=False)

    summary = {
        "split": args.split,
        "threshold": threshold,
        "tta": args.tta,
        "total_slices": len(df),
        "slice_level": _stats(sl_tp, sl_fp, sl_fn, sl_tn),
        "slice_confusion": {"TP": sl_tp, "FP": sl_fp, "FN": sl_fn, "TN": sl_tn},
        "pixel_level_pooled": _stats(pix_tp, pix_fp, pix_fn, pix_tn),
        "saved_overlays": saved_counts,
        "saved_prob_npz": bool(args.save_prob_npz),
    }
    (out_dir / f"{args.split}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== EXPORT SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
