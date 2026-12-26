"""Ensemble (`opt_np3` + `e80`) + 3D Z-continuity connected-component postprocessing.

Runs purely on CPU using the compact `float16` probability maps already exported by
`export_fazil_predictions.py --save-prob-npz` (ZERO GPU / retraining required).

Key idea:
  1. Ensemble: p = w * p_opt + (1 - w) * p_e80 over the union of saved slice `.npz` files
     (any slice omitted from one model had max_prob < 0.1 and is safely treated as 0).
  2. 3D Z-filtering: group contiguous axial slices per `(patient_id, series_tail)`, run
     26-connected 3D component labeling, and keep only components with:
       - `z_span >= min_z_slices` (drops isolated 1-slice FP blobs!)
       - `volume_voxels >= min_vol` (keeps tiny edge slices of real multi-slice nodules!)
  3. Tunes `(w, threshold, min_z_slices, min_vol)` STRICTLY on `validation`, then evaluates
     the single selected config ONCE on `test`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import label as nd_label

ROOT = Path(__file__).resolve().parents[1]
STEM_RE = re.compile(r"^(.+_\d+)_s(\d+)$")
STRUCT_3D = np.ones((3, 3, 3), dtype=np.uint8)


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


def _parse_stem(stem: str) -> tuple[str, int]:
    m = STEM_RE.match(stem)
    if not m:
        raise ValueError(f"Unexpected prob map filename stem: {stem}")
    return m.group(1), int(m.group(2))


def _load_total_slices(exported_dir: Path, split: str, fallback: int) -> int:
    summary_path = exported_dir / f"{split}_summary.json"
    if summary_path.is_file():
        return int(json.loads(summary_path.read_text(encoding="utf-8"))["total_slices"])
    return fallback


def load_ensemble_split(
    opt_dir: Path,
    e80_dir: Path | None,
    split: str,
) -> tuple[list[tuple[str, int, np.ndarray, np.ndarray, np.ndarray]], int, int]:
    """Load union of saved `.npz` probability maps per series, grouped cleanly for 3D filtering."""
    opt_prob_dir = opt_dir / "prob_maps" / split
    if not opt_prob_dir.is_dir():
        raise FileNotFoundError(f"Missing directory: {opt_prob_dir}")
    opt_files = {p.name: p for p in sorted(opt_prob_dir.glob("*.npz"))}

    e80_files: dict[str, Path] = {}
    if e80_dir is not None:
        e80_prob_dir = e80_dir / "prob_maps" / split
        if e80_prob_dir.is_dir():
            e80_files = {p.name: p for p in sorted(e80_prob_dir.glob("*.npz"))}
        else:
            print(f"[warn] {e80_prob_dir} not found; running single-model 3D postprocess on opt only.")

    all_names = sorted(set(opt_files) | set(e80_files))
    total_slices = _load_total_slices(opt_dir, split, len(all_names))
    omitted_clean = max(0, total_slices - len(all_names))

    items: list[tuple[str, int, np.ndarray, np.ndarray, np.ndarray]] = []
    for name in all_names:
        stem = name[:-4]
        series_key, slice_idx = _parse_stem(stem)
        p_opt: np.ndarray | None = None
        p_e80: np.ndarray | None = None
        mask: np.ndarray | None = None

        if name in opt_files:
            with np.load(opt_files[name], allow_pickle=False) as z:
                p_opt = np.asarray(z["prob"], dtype=np.float32)
                mask = np.asarray(z["mask"], dtype=np.uint8)
        if name in e80_files:
            with np.load(e80_files[name], allow_pickle=False) as z:
                p_e80 = np.asarray(z["prob"], dtype=np.float32)
                if mask is None:
                    mask = np.asarray(z["mask"], dtype=np.uint8)

        assert mask is not None
        if p_opt is None:
            p_opt = np.zeros_like(mask, dtype=np.float32)
        if p_e80 is None:
            p_e80 = np.zeros_like(mask, dtype=np.float32)
        items.append((series_key, slice_idx, p_opt, p_e80, mask))

    print(
        f"[{split}] loaded union={len(items)} slices (opt={len(opt_files)}, e80={len(e80_files)}, "
        f"omitted_clean_TN={omitted_clean}, total={total_slices})"
    )
    return items, omitted_clean, total_slices


def _group_contiguous_runs(
    items: list[tuple[str, int, np.ndarray, np.ndarray, np.ndarray]],
) -> list[list[int]]:
    """Return index lists for contiguous Z-slice runs within each `(patient_id, series_tail)`."""
    by_series: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for idx, (series_key, slice_idx, _, _, _) in enumerate(items):
        by_series[series_key].append((slice_idx, idx))

    runs: list[list[int]] = []
    for _, entries in sorted(by_series.items()):
        entries.sort(key=lambda x: x[0])
        cur_run = [entries[0][1]]
        prev_z = entries[0][0]
        for z, idx in entries[1:]:
            if z == prev_z + 1:
                cur_run.append(idx)
            else:
                runs.append(cur_run)
                cur_run = [idx]
            prev_z = z
        runs.append(cur_run)
    return runs


def _precompute_runs(
    items: list[tuple[str, int, np.ndarray, np.ndarray, np.ndarray]],
    runs: list[list[int]],
    *,
    w_opt: float,
    threshold: float,
) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]]:
    """Run 3D connected-component labeling ONCE per `(w_opt, threshold)` and reuse across `(min_z, min_vol)`."""
    w_e80 = 1.0 - w_opt
    cached: list[tuple[int, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]] = []
    for run_idxs in runs:
        d = len(run_idxs)
        if w_opt >= 1.0:
            probs_3d = np.stack([items[i][2] for i in run_idxs], axis=0)
        elif w_opt <= 0.0:
            probs_3d = np.stack([items[i][3] for i in run_idxs], axis=0)
        else:
            probs_3d = np.stack([w_opt * items[i][2] + w_e80 * items[i][3] for i in run_idxs], axis=0)

        gt_3d = np.stack([items[i][4] for i in run_idxs], axis=0)
        pred_3d = (probs_3d >= threshold).astype(np.uint8)

        if pred_3d.any():
            labeled, n_comp = nd_label(pred_3d, structure=STRUCT_3D)
            vols = np.bincount(labeled.ravel())
            min_z = np.full(n_comp + 1, d + 1, dtype=np.int32)
            max_z = np.full(n_comp + 1, -1, dtype=np.int32)
            for z in range(d):
                u = np.unique(labeled[z])
                nz = u[u != 0]
                if nz.size > 0:
                    min_z[nz] = np.minimum(min_z[nz], z)
                    max_z[nz] = np.maximum(max_z[nz], z)
            z_span = max_z - min_z + 1
            cached.append((d, gt_3d, pred_3d, labeled, vols, z_span))
        else:
            empty = np.zeros(1, dtype=np.int32)
            cached.append((d, gt_3d, pred_3d, None, empty, empty))
    return cached


def _score_cached_runs(
    cached: list[tuple[int, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]],
    omitted_clean: int,
    patch_pixels: int,
    *,
    w_opt: float,
    threshold: float,
    min_z_slices: int,
    min_vol: int,
) -> dict[str, Any]:
    pix_tp = pix_fp = pix_fn = pix_tn = 0
    sl_tp = sl_fp = sl_fn = 0
    sl_tn = omitted_clean

    for d, gt_3d, pred_3d, labeled, vols, z_span in cached:
        if labeled is not None and (min_z_slices > 1 or min_vol > 0):
            keep = (vols >= min_vol) & (z_span >= min_z_slices)
            keep[0] = False
            pred_cur = keep[labeled].astype(np.uint8)
        else:
            pred_cur = pred_3d

        inter_3d = pred_cur & gt_3d
        p_px_arr = pred_cur.sum(axis=(1, 2))
        g_px_arr = gt_3d.sum(axis=(1, 2))
        i_px_arr = inter_3d.sum(axis=(1, 2))

        pix_tp += int(i_px_arr.sum())
        pix_fp += int((p_px_arr - i_px_arr).sum())
        pix_fn += int((g_px_arr - i_px_arr).sum())
        pix_tn += int((patch_pixels - (p_px_arr + g_px_arr - i_px_arr)).sum())

        g_pos = g_px_arr > 0
        p_pos = p_px_arr > 0
        sl_tp += int((g_pos & p_pos).sum())
        sl_fp += int((~g_pos & p_pos).sum())
        sl_fn += int((g_pos & ~p_pos).sum())
        sl_tn += int((~g_pos & ~p_pos).sum())

    pix_tn += omitted_clean * patch_pixels
    return {
        "w_opt": float(w_opt),
        "threshold": float(threshold),
        "min_z_slices": int(min_z_slices),
        "min_vol": int(min_vol),
        "slice_level": _stats(sl_tp, sl_fp, sl_fn, sl_tn),
        "slice_confusion": {"TP": sl_tp, "FP": sl_fp, "FN": sl_fn, "TN": sl_tn},
        "pixel_level_pooled": _stats(pix_tp, pix_fp, pix_fn, pix_tn),
    }


def evaluate_3d(
    items: list[tuple[str, int, np.ndarray, np.ndarray, np.ndarray]],
    runs: list[list[int]],
    omitted_clean: int,
    *,
    w_opt: float,
    threshold: float,
    min_z_slices: int,
    min_vol: int,
) -> dict[str, Any]:
    cached = _precompute_runs(items, runs, w_opt=w_opt, threshold=threshold)
    return _score_cached_runs(
        cached,
        omitted_clean,
        int(items[0][4].size),
        w_opt=w_opt,
        threshold=threshold,
        min_z_slices=min_z_slices,
        min_vol=min_vol,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--opt-dir",
        type=Path,
        default=ROOT / "outputs/fazil_unet_2d_opt/exported_predictions",
    )
    ap.add_argument(
        "--e80-dir",
        type=Path,
        default=ROOT / "outputs/fazil_unet_2d_full_e80/exported_predictions",
    )
    ap.add_argument("--weights-opt", type=float, nargs="+", default=[1.0, 0.7, 0.5, 0.3])
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.50, 0.60, 0.70, 0.80, 0.85, 0.90])
    ap.add_argument("--min-z-slices", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--min-vols", type=int, nargs="+", default=[0, 15, 25, 40])
    ap.add_argument("--optimize-for", choices=("slice_f1", "pixel_f1"), default="pixel_f1")
    args = ap.parse_args(argv)

    opt_dir = _resolve(args.opt_dir)
    e80_dir = _resolve(args.e80_dir) if args.e80_dir is not None else None

    val_items, val_omitted, _ = load_ensemble_split(opt_dir, e80_dir, "validation")
    test_items, test_omitted, _ = load_ensemble_split(opt_dir, e80_dir, "test")
    val_runs = _group_contiguous_runs(val_items)
    test_runs = _group_contiguous_runs(test_items)

    print(f"Contiguous 3D runs: val={len(val_runs)} | test={len(test_runs)}")

    rows: list[dict[str, Any]] = []
    best_score = -1.0
    best_res: dict[str, Any] | None = None

    patch_pixels = int(val_items[0][4].size)
    total_pairs = len(args.weights_opt) * len(args.thresholds)
    pair_idx = 0

    for w_opt in args.weights_opt:
        for thr in args.thresholds:
            pair_idx += 1
            cached = _precompute_runs(val_items, val_runs, w_opt=w_opt, threshold=thr)
            pair_best = -1.0
            for min_z in args.min_z_slices:
                for min_v in args.min_vols:
                    res = _score_cached_runs(
                        cached,
                        val_omitted,
                        patch_pixels,
                        w_opt=w_opt,
                        threshold=thr,
                        min_z_slices=min_z,
                        min_vol=min_v,
                    )
                    pix_f1 = res["pixel_level_pooled"]["f1_dice"]
                    sl_f1 = res["slice_level"]["f1_dice"]
                    score = pix_f1 if args.optimize_for == "pixel_f1" else sl_f1
                    if score > pair_best:
                        pair_best = score
                    rows.append({
                        "w_opt": w_opt,
                        "threshold": thr,
                        "min_z_slices": min_z,
                        "min_vol": min_v,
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
                        best_res = res
            print(f"  [{pair_idx:02d}/{total_pairs:02d}] w_opt={w_opt:.2f} thr={thr:.2f} -> best_{args.optimize_for}={pair_best:.4f}", flush=True)

    assert best_res is not None
    sweep_df = pd.DataFrame(rows).sort_values(
        "val_pixel_f1" if args.optimize_for == "pixel_f1" else "val_slice_f1",
        ascending=False,
    )
    sweep_csv = opt_dir / "ensemble_3d_val_sweep.csv"
    sweep_df.to_csv(sweep_csv, index=False)

    test_res = evaluate_3d(
        test_items,
        test_runs,
        test_omitted,
        w_opt=best_res["w_opt"],
        threshold=best_res["threshold"],
        min_z_slices=best_res["min_z_slices"],
        min_vol=best_res["min_vol"],
    )
    report = {
        "optimize_for": args.optimize_for,
        "selected_on_validation": {
            "w_opt": best_res["w_opt"],
            "threshold": best_res["threshold"],
            "min_z_slices": best_res["min_z_slices"],
            "min_vol": best_res["min_vol"],
        },
        "validation_selected": best_res,
        "test_selected": test_res,
    }
    report_json = opt_dir / "ensemble_3d_report.json"
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== TOP 10 VALIDATION CONFIGS (ENSEMBLE + 3D Z-FILTER) ===")
    print(sweep_df.head(10).to_string(index=False))
    print("\n=== TEST RESULT (USING VAL-SELECTED CONFIG) ===")
    print(json.dumps(report["test_selected"], indent=2))
    print(f"\nSaved:\n  - {sweep_csv}\n  - {report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
