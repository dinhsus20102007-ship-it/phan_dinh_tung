"""Postprocessing sweep & evaluation for `export_fazil_predictions.py` probability maps.

Tunes `(threshold, min_area)` STRICTLY on `validation` (`prob_maps/validation/*.npz`),
then applies the single selected configuration ONCE to `test` (`prob_maps/test/*.npz`).

Note: `export_fazil_predictions.py --save-prob-npz` only writes slices with
`GT > 0 or pred > 0 or max_prob >= 0.1`. Total slice counts are read from
`{split}_summary.json` so all omitted clean slices (`max_prob < 0.1`) are counted
accurately as `TN` for slice-level Accuracy and Specificity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import label as nd_label

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_THRESHOLDS = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85)
DEFAULT_MIN_AREAS = (0, 5, 10, 15, 20, 30, 40)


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


def _filter_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 0 or not mask.any():
        return mask
    labeled, n_comp = nd_label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    if n_comp == 0:
        return mask
    sizes = np.bincount(labeled.ravel())
    keep = sizes >= min_area
    keep[0] = False
    return keep[labeled].astype(np.uint8)


def _load_split_data(exported_dir: Path, split: str) -> tuple[list[tuple[np.ndarray, np.ndarray]], int, int]:
    prob_dir = exported_dir / "prob_maps" / split
    if not prob_dir.is_dir():
        raise FileNotFoundError(
            f"Missing probability maps directory: {prob_dir}. "
            f"Run export_fazil_predictions.py --split {split} --save-prob-npz first."
        )
    files = sorted(prob_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz files found in {prob_dir}")

    summary_path = exported_dir / f"{split}_summary.json"
    if summary_path.is_file():
        meta = json.loads(summary_path.read_text(encoding="utf-8"))
        total_slices = int(meta["total_slices"])
    else:
        total_slices = len(files)

    omitted_clean = max(0, total_slices - len(files))
    items: list[tuple[np.ndarray, np.ndarray]] = []
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            items.append((np.asarray(z["prob"], dtype=np.float32), np.asarray(z["mask"], dtype=np.uint8)))
    print(f"[{split}] loaded {len(items)} saved prob maps (omitted clean TN slices: {omitted_clean}, total: {total_slices})")
    return items, omitted_clean, total_slices


def evaluate_config(
    items: list[tuple[np.ndarray, np.ndarray]],
    omitted_clean: int,
    *,
    threshold: float,
    min_area: int,
) -> dict[str, Any]:
    pix_tp = pix_fp = pix_fn = pix_tn = 0
    sl_tp = sl_fp = sl_fn = 0
    sl_tn = omitted_clean

    for pr, gt in items:
        pred = (pr >= threshold).astype(np.uint8)
        if min_area > 0:
            pred = _filter_small_components(pred, min_area)

        inter = int((pred & gt).sum())
        p_px = int(pred.sum())
        g_px = int(gt.sum())
        union = int((pred | gt).sum())

        pix_tp += inter
        pix_fp += p_px - inter
        pix_fn += g_px - inter
        pix_tn += int(pred.size) - union

        g_pos = g_px > 0
        p_pos = p_px > 0
        if g_pos and p_pos:
            sl_tp += 1
        elif not g_pos and p_pos:
            sl_fp += 1
        elif g_pos and not p_pos:
            sl_fn += 1
        else:
            sl_tn += 1

    pix_tn += omitted_clean * int(items[0][0].size)
    return {
        "threshold": float(threshold),
        "min_area": int(min_area),
        "slice_level": _stats(sl_tp, sl_fp, sl_fn, sl_tn),
        "slice_confusion": {"TP": sl_tp, "FP": sl_fp, "FN": sl_fn, "TN": sl_tn},
        "pixel_level_pooled": _stats(pix_tp, pix_fp, pix_fn, pix_tn),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--exported-dir",
        type=Path,
        default=ROOT / "outputs/fazil_unet_2d_full_e80/exported_predictions",
        help="Directory created by export_fazil_predictions.py containing prob_maps/{validation,test}/.",
    )
    ap.add_argument("--thresholds", type=float, nargs="+", default=list(DEFAULT_THRESHOLDS))
    ap.add_argument("--min-areas", type=int, nargs="+", default=list(DEFAULT_MIN_AREAS))
    ap.add_argument(
        "--optimize-for",
        choices=("pixel_f1", "slice_f1"),
        default="pixel_f1",
        help="Primary validation metric used to select the best (threshold, min_area).",
    )
    args = ap.parse_args(argv)

    exported_dir = _resolve(args.exported_dir)
    val_items, val_omitted, _ = _load_split_data(exported_dir, "validation")
    test_items, test_omitted, _ = _load_split_data(exported_dir, "test")

    val_baseline = evaluate_config(val_items, val_omitted, threshold=0.5, min_area=0)
    test_baseline = evaluate_config(test_items, test_omitted, threshold=0.5, min_area=0)

    sweep_rows: list[dict[str, Any]] = []
    best_score = -1.0
    best_cfg: dict[str, Any] | None = None

    for thr in args.thresholds:
        for area in args.min_areas:
            res = evaluate_config(val_items, val_omitted, threshold=thr, min_area=area)
            pix_f1 = res["pixel_level_pooled"]["f1_dice"]
            sl_f1 = res["slice_level"]["f1_dice"]
            score = pix_f1 if args.optimize_for == "pixel_f1" else sl_f1
            sweep_rows.append({
                "threshold": thr,
                "min_area": area,
                "val_pixel_precision": res["pixel_level_pooled"]["precision"],
                "val_pixel_recall": res["pixel_level_pooled"]["recall"],
                "val_pixel_f1": pix_f1,
                "val_pixel_iou": res["pixel_level_pooled"]["iou"],
                "val_slice_accuracy": res["slice_level"]["accuracy"],
                "val_slice_precision": res["slice_level"]["precision"],
                "val_slice_recall": res["slice_level"]["recall"],
                "val_slice_f1": sl_f1,
                "val_slice_fp": res["slice_confusion"]["FP"],
            })
            if score > best_score:
                best_score = score
                best_cfg = res

    assert best_cfg is not None
    best_thr = best_cfg["threshold"]
    best_area = best_cfg["min_area"]

    test_post = evaluate_config(test_items, test_omitted, threshold=best_thr, min_area=best_area)

    sweep_df = pd.DataFrame(sweep_rows).sort_values(
        "val_pixel_f1" if args.optimize_for == "pixel_f1" else "val_slice_f1",
        ascending=False,
    )
    sweep_csv = exported_dir / "postprocess_val_sweep.csv"
    sweep_df.to_csv(sweep_csv, index=False)

    report = {
        "optimize_for": args.optimize_for,
        "selected_on_validation": {"threshold": best_thr, "min_area": best_area},
        "validation_before_thr0.5_area0": val_baseline,
        "validation_after_postprocess": best_cfg,
        "test_before_thr0.5_area0": test_baseline,
        "test_after_postprocess": test_post,
    }
    report_json = exported_dir / "postprocess_report.json"
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== TOP 10 VALIDATION CONFIGS ===")
    print(sweep_df.head(10).to_string(index=False))
    print(f"\n=== SELECTED (from validation): threshold={best_thr}, min_area={best_area} ===")
    print(json.dumps(report, indent=2))
    print(f"\nSaved:\n  - {sweep_csv}\n  - {report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
