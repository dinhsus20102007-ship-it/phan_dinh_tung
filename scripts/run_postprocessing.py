"""Run 2-stage (2D -> 3D Z-continuity) denoising postprocessing on exported 2D probability maps.

Reads:
  - <pred_dir>/{split}_predictions.csv
  - <pred_dir>/prob_maps/{split}/<patient_id>_<uid_last8>_s<slice_idx:04d>.npz

Writes (into --out-dir):
  - {split}_postprocess_summary.json  (Baseline vs Postprocessed metrics + delta)
  - {split}_postprocessed_predictions.csv
  - {split}_detected_nodules_3d.csv
  - overlays/ (optional comparison PNGs: GT | Prob | Baseline | Postprocessed)
  - cleaned_masks/ (optional cleaned 2D uint8 masks as .npz)

Note: Slices with `saved_prob_npz == False` (clean TN slices with max_prob < 0.1 and GT == 0)
are counted accurately in slice-level and pixel-level TN totals.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.postprocessing.lidc_postprocess import PostprocessConfig, filter_series_3d  # noqa: E402


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def compute_metrics_from_counts(
    tp: int, fp: int, fn: int, tn: int
) -> dict[str, float]:
    acc = _safe_div(tp + tn, tp + fp + fn + tn)
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    spec = _safe_div(tn, tn + fp)
    f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
    iou = _safe_div(tp, tp + fp + fn)
    return {
        "accuracy": round(acc, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "specificity": round(spec, 6),
        "f1_dice": round(f1, 6),
        "iou": round(iou, 6),
    }


def _save_comparison_overlay(
    prob: np.ndarray,
    gt: np.ndarray,
    base_pred: np.ndarray,
    clean_pred: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    axes[0].imshow(gt, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"GT ({int(gt.sum())} px)")
    axes[1].imshow(prob, cmap="inferno", vmin=0.0, vmax=1.0)
    axes[1].set_title(f"Prob (max={float(prob.max()):.2f})")
    axes[2].imshow(base_pred, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title(f"Baseline ({int(base_pred.sum())} px)")
    axes[3].imshow(clean_pred, cmap="gray", vmin=0, vmax=1)
    axes[3].set_title(f"Postprocessed ({int(clean_pred.sum())} px)")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def run_split_postprocessing(
    pred_dir: Path,
    split: str,
    cfg: PostprocessConfig,
    out_dir: Path,
    save_masks: bool = False,
    max_overlays_per_category: int = 10,
) -> dict[str, Any]:
    csv_path = pred_dir / f"{split}_predictions.csv"
    prob_dir = pred_dir / "prob_maps" / split
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing predictions CSV: {csv_path}")
    if not prob_dir.is_dir():
        raise FileNotFoundError(f"Missing prob_maps dir: {prob_dir}")

    df = pd.read_csv(csv_path)
    total_slices = len(df)
    saved_df = df[df["saved_prob_npz"].astype(str).str.lower() == "true"].copy()
    unsaved_df = df[df["saved_prob_npz"].astype(str).str.lower() != "true"]

    # Group saved slices by series_uid for Stage 2 (3D Z-continuity)
    by_series: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in saved_df.to_dict("records"):
        by_series[str(row["series_uid"])].append(row)

    # Counters for baseline (prob >= cfg.threshold) and postprocessed
    s_base = {"TP": 0, "FP": 0, "FN": 0, "TN": len(unsaved_df)}
    s_post = {"TP": 0, "FP": 0, "FN": 0, "TN": len(unsaved_df)}
    p_base = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    p_post = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}

    slice_shape: tuple[int, int] | None = None
    post_rows: list[dict[str, Any]] = []
    nodule_rows: list[dict[str, Any]] = []
    overlay_counts = {"fp_removed": 0, "tp_kept": 0, "tp_lost_to_fn": 0}

    for series_uid, rows in sorted(by_series.items()):
        patient_id = str(rows[0]["patient_id"])
        uid_suffix = series_uid[-8:]

        probs_by_z: dict[int, np.ndarray] = {}
        gts_by_z: dict[int, np.ndarray] = {}
        row_by_z: dict[int, dict[str, Any]] = {}
        for r in rows:
            z = int(r["slice_idx"])
            npz_path = prob_dir / f"{patient_id}_{uid_suffix}_s{z:04d}.npz"
            if not npz_path.is_file():
                raise FileNotFoundError(f"Missing prob_map NPZ: {npz_path}")
            with np.load(npz_path, allow_pickle=False) as payload:
                prob = payload["prob"].astype(np.float32)
                gt = (payload["mask"] > 0).astype(np.uint8)
            if slice_shape is None:
                slice_shape = prob.shape
            probs_by_z[z] = prob
            gts_by_z[z] = gt
            row_by_z[z] = r

        cleaned_by_z, nodules_3d = filter_series_3d(probs_by_z, cfg)
        for nod in nodules_3d:
            nodule_rows.append({"patient_id": patient_id, "series_uid": series_uid, **nod})

        for z in sorted(probs_by_z.keys()):
            prob = probs_by_z[z]
            gt = gts_by_z[z]
            base_pred = (prob >= float(cfg.threshold)).astype(np.uint8)
            clean_pred = cleaned_by_z[z]

            gt_pos = bool(gt.any())
            base_pos = bool(base_pred.any())
            post_pos = bool(clean_pred.any())

            base_status = ("TP" if base_pos else "FN") if gt_pos else ("FP" if base_pos else "TN")
            post_status = ("TP" if post_pos else "FN") if gt_pos else ("FP" if post_pos else "TN")
            s_base[base_status] += 1
            s_post[post_status] += 1

            # Pixel-level confusion
            gt_b = gt > 0
            for pred_arr, acc in ((base_pred > 0, p_base), (clean_pred > 0, p_post)):
                tp_px = int((pred_arr & gt_b).sum())
                fp_px = int((pred_arr & ~gt_b).sum())
                fn_px = int((~pred_arr & gt_b).sum())
                tn_px = int(pred_arr.size - tp_px - fp_px - fn_px)
                acc["TP"] += tp_px
                acc["FP"] += fp_px
                acc["FN"] += fn_px
                acc["TN"] += tn_px

            inter_post = int(((clean_pred > 0) & gt_b).sum())
            gt_px = int(gt_b.sum())
            pred_px = int(clean_pred.sum())
            post_rows.append({
                "patient_id": patient_id,
                "series_uid": series_uid,
                "slice_idx": z,
                "baseline_status": base_status,
                "post_status": post_status,
                "gt_pixels": gt_px,
                "baseline_pred_pixels": int(base_pred.sum()),
                "post_pred_pixels": pred_px,
                "post_inter_pixels": inter_post,
                "max_prob": round(float(prob.max()), 6),
            })

            if save_masks and (post_pos or gt_pos):
                mask_out = out_dir / "cleaned_masks" / split / f"{patient_id}_{uid_suffix}_s{z:04d}.npz"
                mask_out.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(mask_out, mask=clean_pred)

            if max_overlays_per_category > 0:
                cat = None
                if base_status == "FP" and post_status == "TN":
                    cat = "fp_removed"
                elif base_status == "TP" and post_status == "TP":
                    cat = "tp_kept"
                elif base_status == "TP" and post_status == "FN":
                    cat = "tp_lost_to_fn"
                if cat is not None and overlay_counts[cat] < max_overlays_per_category:
                    overlay_counts[cat] += 1
                    _save_comparison_overlay(
                        prob, gt, base_pred, clean_pred,
                        f"{patient_id} s{z:04d} | {base_status} -> {post_status}",
                        out_dir / "overlays" / split / cat / f"{patient_id}_{uid_suffix}_s{z:04d}.png",
                    )

    # Add unsaved clean TN slices' pixels into pixel TN totals
    pixels_per_slice = (slice_shape[0] * slice_shape[1]) if slice_shape else (256 * 256)
    unsaved_tn_pixels = int(len(unsaved_df) * pixels_per_slice)
    p_base["TN"] += unsaved_tn_pixels
    p_post["TN"] += unsaved_tn_pixels

    base_slice_m = compute_metrics_from_counts(s_base["TP"], s_base["FP"], s_base["FN"], s_base["TN"])
    post_slice_m = compute_metrics_from_counts(s_post["TP"], s_post["FP"], s_post["FN"], s_post["TN"])
    base_pix_m = compute_metrics_from_counts(p_base["TP"], p_base["FP"], p_base["FN"], p_base["TN"])
    post_pix_m = compute_metrics_from_counts(p_post["TP"], p_post["FP"], p_post["FN"], p_post["TN"])

    summary = {
        "split": split,
        "total_slices": total_slices,
        "saved_prob_slices_processed": len(saved_df),
        "unsaved_tn_slices": len(unsaved_df),
        "series_processed": len(by_series),
        "detected_nodules_3d": len(nodule_rows),
        "config": cfg.to_dict(),
        "baseline": {
            "slice_confusion": s_base,
            "slice_level": base_slice_m,
            "pixel_level_pooled": base_pix_m,
        },
        "postprocessed": {
            "slice_confusion": s_post,
            "slice_level": post_slice_m,
            "pixel_level_pooled": post_pix_m,
        },
        "delta": {
            "fp_slices_removed": s_base["FP"] - s_post["FP"],
            "fp_reduction_pct": round(_safe_div(s_base["FP"] - s_post["FP"], s_base["FP"]) * 100.0, 2),
            "tp_slices_delta": s_post["TP"] - s_base["TP"],
            "slice_precision_delta": round(post_slice_m["precision"] - base_slice_m["precision"], 6),
            "slice_recall_delta": round(post_slice_m["recall"] - base_slice_m["recall"], 6),
            "slice_f1_delta": round(post_slice_m["f1_dice"] - base_slice_m["f1_dice"], 6),
            "pixel_precision_delta": round(post_pix_m["precision"] - base_pix_m["precision"], 6),
            "pixel_recall_delta": round(post_pix_m["recall"] - base_pix_m["recall"], 6),
            "pixel_dice_delta": round(post_pix_m["f1_dice"] - base_pix_m["f1_dice"], 6),
        },
        "saved_overlays": overlay_counts,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{split}_postprocess_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(post_rows).to_csv(out_dir / f"{split}_postprocessed_predictions.csv", index=False)
    pd.DataFrame(nodule_rows).to_csv(out_dir / f"{split}_detected_nodules_3d.csv", index=False)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--pred-dir",
        type=Path,
        default=ROOT / "outputs/fazil_unet_2d_full_e80/exported_predictions",
    )
    ap.add_argument("--split", choices=("validation", "test"), default="validation")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/postprocessing/lidc_2d_clean.yaml")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "outputs/fazil_unet_2d_full_e80/postprocessed",
    )
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--min-area-2d", type=int, default=None)
    ap.add_argument("--min-max-prob-2d", type=float, default=None)
    ap.add_argument("--min-mean-prob-2d", type=float, default=None)
    ap.add_argument("--min-z-slices", type=int, default=None)
    ap.add_argument("--min-volume-3d", type=int, default=None)
    ap.add_argument("--min-max-prob-3d", type=float, default=None)
    ap.add_argument("--min-mean-prob-3d", type=float, default=None)
    ap.add_argument("--save-masks", action="store_true")
    ap.add_argument("--max-overlays", type=int, default=10)
    args = ap.parse_args(argv)

    raw_cfg: dict[str, Any] = {}
    if args.config and args.config.is_file():
        raw_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    overrides = {
        "threshold": args.threshold,
        "min_area_2d": args.min_area_2d,
        "min_component_max_prob_2d": args.min_max_prob_2d,
        "min_component_mean_prob_2d": args.min_mean_prob_2d,
        "min_z_slices": args.min_z_slices,
        "min_volume_3d": args.min_volume_3d,
        "min_component_max_prob_3d": args.min_max_prob_3d,
        "min_component_mean_prob_3d": args.min_mean_prob_3d,
    }
    for k, v in overrides.items():
        if v is not None:
            raw_cfg[k] = v

    cfg = PostprocessConfig(**raw_cfg)
    summary = run_split_postprocessing(
        pred_dir=args.pred_dir.resolve(),
        split=args.split,
        cfg=cfg,
        out_dir=args.out_dir.resolve(),
        save_masks=args.save_masks,
        max_overlays_per_category=args.max_overlays,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
