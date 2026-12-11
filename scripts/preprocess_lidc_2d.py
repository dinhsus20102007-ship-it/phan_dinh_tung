"""Offline 2D axial slicing, resampling, and train-only CT normalization stats for LIDC.

Reads pre-exported native-spacing 3D manifests (train/validation/test) without modifying
any native NIfTI or raw DICOM files. Outputs:
  - Resampled 2D axial CT slices (linear interpolation, float32 HU) and binary mask slices
    (nearest-neighbor, uint8 {0, 1}) saved as compressed `.npz` (default) or `.npy`.
  - Train-only foreground CT intensity statistics (0.5th/99.5th percentiles, mean, std)
    following the nnU-Net CT normalization scheme.
  - Per-slice train/validation/test manifests (`manifests/{train,validation,test}.csv`)
    with zero patient-level leakage across splits.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess_lidc_nifti import (  # noqa: E402
    CT_DEFAULT_PAD_HU,
    DEFAULT_TARGET_SPACING,
    compute_nnunet_ct_stats,
    read_manifest,
    resample_image,
    write_manifest,
)


def _resolve_path(manifest_dir: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (manifest_dir / p).resolve()


def _deterministic_seed(series_uid: str, base_seed: int) -> int:
    digest = hashlib.sha256(f"{base_seed}:{series_uid}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _select_slice_indices(
    ct_arr: np.ndarray,
    mask_arr: np.ndarray,
    neg_pos_ratio: float,
    series_uid: str,
    seed: int,
) -> list[int]:
    """Select all foreground slices plus an optional deterministic sample of background slices."""
    pos_indices = np.flatnonzero(mask_arr.any(axis=(1, 2))).tolist()
    if not pos_indices:
        raise ValueError(f"{series_uid}: foreground mask vanished after resampling")

    if neg_pos_ratio < 0:
        return list(range(ct_arr.shape[0]))
    if neg_pos_ratio == 0:
        return pos_indices

    neg_candidates = np.flatnonzero(~mask_arr.any(axis=(1, 2)))
    if len(neg_candidates) == 0:
        return pos_indices

    # Prefer negative slices that actually contain body/lung tissue (> -950 HU) over pure air/padding.
    body_neg = [int(z) for z in neg_candidates if float(ct_arr[z].max()) > -500.0]
    pool = body_neg if body_neg else [int(z) for z in neg_candidates]
    target_neg = min(len(pool), max(0, int(round(len(pos_indices) * neg_pos_ratio))))
    if target_neg == 0:
        return pos_indices

    rng = np.random.default_rng(_deterministic_seed(series_uid, seed))
    chosen_neg = rng.choice(pool, size=target_neg, replace=False).tolist()
    return sorted(set(pos_indices) | {int(z) for z in chosen_neg})


def _center_crop_or_pad_2d(
    array: np.ndarray,
    target_hw: tuple[int, int],
    pad_value: float,
) -> np.ndarray:
    """Center-crop or pad a 2D array to `target_hw`."""
    h, w = array.shape
    th, tw = target_hw
    out = np.full((th, tw), pad_value, dtype=array.dtype)

    src_y0 = max(0, (h - th) // 2)
    src_x0 = max(0, (w - tw) // 2)
    dst_y0 = max(0, (th - h) // 2)
    dst_x0 = max(0, (tw - w) // 2)

    copy_h = min(h - src_y0, th - dst_y0)
    copy_w = min(w - src_x0, tw - dst_x0)
    out[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = array[
        src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
    ]
    return out


def slice_case_to_2d(
    record: dict[str, str],
    manifest_dir: Path,
    output_root: Path,
    target_spacing_xyz: tuple[float, float, float] = DEFAULT_TARGET_SPACING,
    *,
    keep_native_z: bool = False,
    save_format: str = "npz",
    train_neg_pos_ratio: float = 1.0,
    eval_neg_pos_ratio: float = -1.0,
    output_shape_hw: tuple[int, int] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Resample one 3D CT/mask pair, slice axially into 2D files, and collect train foreground HU."""
    if save_format not in ("npz", "npy"):
        raise ValueError(f"unsupported save_format: {save_format}")

    src_ct = _resolve_path(manifest_dir, record["image"])
    src_mask = _resolve_path(manifest_dir, record["mask"])
    ct_img = sitk.ReadImage(str(src_ct))
    mask_img = sitk.ReadImage(str(src_mask))

    if ct_img.GetDimension() != 3 or mask_img.GetDimension() != 3:
        raise ValueError(f"{record['series_uid']}: expected 3D CT and mask")
    if ct_img.GetSize() != mask_img.GetSize():
        raise ValueError(f"{record['series_uid']}: native CT/mask size mismatch")

    orig_spacing = ct_img.GetSpacing()
    eff_spacing = (
        float(target_spacing_xyz[0]),
        float(target_spacing_xyz[1]),
        float(orig_spacing[2]) if keep_native_z else float(target_spacing_xyz[2]),
    )

    ct_res = resample_image(ct_img, eff_spacing, is_mask=False, default_value=CT_DEFAULT_PAD_HU)
    mask_res = resample_image(mask_img, eff_spacing, is_mask=True, default_value=0)

    if ct_res.GetSize() != mask_res.GetSize():
        raise ValueError(f"{record['series_uid']}: resampled CT/mask size mismatch")
    if not np.allclose(ct_res.GetSpacing(), eff_spacing, atol=1e-6):
        raise ValueError(f"{record['series_uid']}: resampled spacing mismatch")
    if not np.allclose(ct_res.GetOrigin(), mask_res.GetOrigin(), atol=1e-5):
        raise ValueError(f"{record['series_uid']}: resampled origin mismatch")
    if not np.allclose(ct_res.GetDirection(), mask_res.GetDirection(), atol=1e-6):
        raise ValueError(f"{record['series_uid']}: resampled direction mismatch")

    ct_arr = sitk.GetArrayFromImage(ct_res)
    mask_arr = sitk.GetArrayFromImage(mask_res)
    if ct_arr.dtype != np.float32 or not np.isfinite(ct_arr).all():
        raise ValueError(f"{record['series_uid']}: resampled CT is not finite float32")
    unique_labels = set(np.unique(mask_arr).tolist())
    if not unique_labels.issubset({0, 1}):
        raise ValueError(f"{record['series_uid']}: resampled mask has non-binary labels {unique_labels}")
    fg_voxels = int(mask_arr.sum())
    if fg_voxels == 0:
        raise ValueError(f"{record['series_uid']}: foreground mask vanished after resampling")

    ratio = train_neg_pos_ratio if record["split"] == "train" else eval_neg_pos_ratio
    selected_z = _select_slice_indices(ct_arr, mask_arr, ratio, record["series_uid"], seed)

    case_dir = output_root / "cases" / record["patient_id"] / record["series_uid"]
    case_dir.mkdir(parents=True, exist_ok=True)

    res_spacing = ct_res.GetSpacing()
    spacing_xy_mm = [round(float(res_spacing[0]), 6), round(float(res_spacing[1]), 6)]
    origin_z = float(ct_res.GetOrigin()[2])
    slice_rows: list[dict[str, Any]] = []

    for z in selected_z:
        ct_slice = np.ascontiguousarray(ct_arr[z], dtype=np.float32)
        mask_slice = np.ascontiguousarray(mask_arr[z], dtype=np.uint8)
        if output_shape_hw is not None:
            ct_slice = _center_crop_or_pad_2d(ct_slice, output_shape_hw, pad_value=CT_DEFAULT_PAD_HU)
            mask_slice = _center_crop_or_pad_2d(mask_slice, output_shape_hw, pad_value=0)

        if save_format == "npz":
            npz_path = case_dir / f"slice_{z:04d}.npz"
            np.savez_compressed(npz_path, image=ct_slice, mask=mask_slice)
            img_path = npz_path
            mask_path = npz_path
        else:
            img_path = case_dir / f"slice_{z:04d}_image.npy"
            mask_path = case_dir / f"slice_{z:04d}_mask.npy"
            np.save(img_path, ct_slice)
            np.save(mask_path, mask_slice)

        fg_pixels = int(mask_slice.sum())
        z_mm = round(origin_z + z * float(res_spacing[2]), 4)
        slice_rows.append({
            "patient_id": record["patient_id"],
            "series_uid": record["series_uid"],
            "slice_idx": int(z),
            "z_mm": z_mm,
            "split": record["split"],
            "image_abs": str(img_path),
            "mask_abs": str(mask_path),
            "has_foreground": int(fg_pixels > 0),
            "mask_pixels": fg_pixels,
            "spacing_xy_mm": json.dumps(spacing_xy_mm),
            "slice_shape_hw": json.dumps(list(ct_slice.shape)),
            "volume_shape_dhw": json.dumps(list(ct_arr.shape)),
            "qc_status": record.get("qc_status", ""),
            "annotation_source": record.get("annotation_source", ""),
        })

    # Fit normalization stats strictly on all training foreground pixels before any slice filtering.
    fg_values = ct_arr[mask_arr > 0].astype(np.float32, copy=True) if record["split"] == "train" else None
    case_meta = {
        "patient_id": record["patient_id"],
        "series_uid": record["series_uid"],
        "split": record["split"],
        "native_size_xyz": list(ct_img.GetSize()),
        "native_spacing_xyz_mm": [round(float(v), 6) for v in orig_spacing],
        "resampled_shape_dhw": list(ct_arr.shape),
        "resampled_spacing_xyz_mm": [round(float(v), 6) for v in res_spacing],
        "total_slices": int(ct_arr.shape[0]),
        "positive_slices": int(mask_arr.any(axis=(1, 2)).sum()),
        "saved_slices": len(slice_rows),
        "save_format": save_format,
        "resampled_mask_voxels": fg_voxels,
    }
    (case_dir / "slice_2d_meta.json").write_text(json.dumps(case_meta, indent=2), encoding="utf-8")
    return {"case_meta": case_meta, "slice_rows": slice_rows, "fg_values": fg_values}


def _worker(args: tuple[Any, ...]) -> dict[str, Any]:
    (
        record,
        manifest_dir_str,
        output_root_str,
        target_spacing,
        keep_native_z,
        save_format,
        train_neg_pos_ratio,
        eval_neg_pos_ratio,
        output_shape_hw,
        seed,
    ) = args
    return slice_case_to_2d(
        record,
        Path(manifest_dir_str),
        Path(output_root_str),
        target_spacing,
        keep_native_z=keep_native_z,
        save_format=save_format,
        train_neg_pos_ratio=train_neg_pos_ratio,
        eval_neg_pos_ratio=eval_neg_pos_ratio,
        output_shape_hw=output_shape_hw,
        seed=seed,
    )


def preprocess_cohort_2d(
    input_manifests_dir: Path,
    output_root: Path,
    target_spacing_xyz: tuple[float, float, float] = DEFAULT_TARGET_SPACING,
    *,
    keep_native_z: bool = False,
    save_format: str = "npz",
    train_neg_pos_ratio: float = 1.0,
    eval_neg_pos_ratio: float = -1.0,
    output_shape_hw: tuple[int, int] | None = None,
    workers: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Slice train/validation/test 3D NIfTI volumes into 2D axial samples with train-only normalization."""
    splits = ("train", "validation", "test")
    jobs: list[tuple[Any, ...]] = []
    for split in splits:
        manifest_path = input_manifests_dir / f"{split}.csv"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"missing native manifest: {manifest_path}")
        for row in read_manifest(manifest_path):
            row_copy = {**row, "split": split}
            jobs.append((
                row_copy,
                str(input_manifests_dir),
                str(output_root),
                target_spacing_xyz,
                keep_native_z,
                save_format,
                train_neg_pos_ratio,
                eval_neg_pos_ratio,
                output_shape_hw,
                seed,
            ))

    output_root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for item in pool.map(_worker, jobs):
                results.append(item)
    else:
        for job in jobs:
            results.append(_worker(job))

    train_fg = [
        item["fg_values"]
        for item in results
        if item["case_meta"]["split"] == "train" and item["fg_values"] is not None
    ]
    norm_stats = compute_nnunet_ct_stats(train_fg)
    norm_stats["spatial_dims"] = 2
    norm_stats["slicing_axis"] = "axial_z"
    norm_stats["target_spacing_xyz_mm"] = list(target_spacing_xyz)
    norm_stats["keep_native_z"] = bool(keep_native_z)
    norm_stats["ct_interpolation"] = "linear"
    norm_stats["mask_interpolation"] = "nearest"
    norm_stats["train_series_count"] = len(train_fg)
    norm_path = output_root / "normalization_stats.json"
    norm_path.write_text(json.dumps(norm_stats, indent=2), encoding="utf-8")

    manifest_dir = output_root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    by_split: dict[str, list[dict[str, Any]]] = {s: [] for s in splits}
    for item in results:
        for srow in item["slice_rows"]:
            row_out = {k: v for k, v in srow.items() if k not in ("image_abs", "mask_abs")}
            row_out["image"] = os.path.relpath(Path(srow["image_abs"]), manifest_dir).replace("\\", "/")
            row_out["mask"] = os.path.relpath(Path(srow["mask_abs"]), manifest_dir).replace("\\", "/")
            by_split[srow["split"]].append(row_out)

    fields = [
        "patient_id",
        "series_uid",
        "slice_idx",
        "z_mm",
        "split",
        "image",
        "mask",
        "has_foreground",
        "mask_pixels",
        "spacing_xy_mm",
        "slice_shape_hw",
        "volume_shape_dhw",
        "qc_status",
        "annotation_source",
    ]
    patient_splits: dict[str, set[str]] = {}
    for split, rows in by_split.items():
        rows.sort(key=lambda r: (r["patient_id"], r["series_uid"], int(r["slice_idx"])))
        for r in rows:
            patient_splits.setdefault(r["patient_id"], set()).add(split)
        write_manifest(manifest_dir / f"{split}.csv", fields, rows)

    if any(len(s) > 1 for s in patient_splits.values()):
        raise ValueError("patient leakage detected across 2D preprocessed split manifests")

    summary = {
        "status": "PASS",
        "spatial_dims": 2,
        "slicing_axis": "axial_z",
        "save_format": save_format,
        "target_spacing_xyz_mm": list(target_spacing_xyz),
        "keep_native_z": bool(keep_native_z),
        "train_neg_pos_ratio": float(train_neg_pos_ratio),
        "eval_neg_pos_ratio": float(eval_neg_pos_ratio),
        "output_shape_hw": list(output_shape_hw) if output_shape_hw is not None else None,
        "total_series": len(results),
        "splits": {
            s: {
                "slices": len(rows),
                "positive_slices": sum(int(r["has_foreground"]) for r in rows),
                "negative_slices": sum(1 - int(r["has_foreground"]) for r in rows),
                "series": len({r["series_uid"] for r in rows}),
                "patients": len({r["patient_id"] for r in rows}),
            }
            for s, rows in by_split.items()
        },
        "patient_split_leakage": False,
        "normalization_stats_path": str(norm_path),
        "normalization_stats": norm_stats,
        "native_data_modified": False,
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-manifests-dir",
        type=Path,
        default=ROOT / "data/processed/lidc_full/export/manifests",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "data/processed/lidc_full/export_preprocessed_2d",
    )
    parser.add_argument("--spacing", type=float, nargs=3, default=list(DEFAULT_TARGET_SPACING))
    parser.add_argument(
        "--keep-native-z",
        action="store_true",
        help="Resample only in-plane (x, y) and keep native slice thickness along z before slicing.",
    )
    parser.add_argument("--save-format", choices=("npz", "npy"), default="npz")
    parser.add_argument(
        "--train-neg-pos-ratio",
        type=float,
        default=1.0,
        help="Max negative slices per positive slice in train (-1 keeps all slices, 0 keeps positive only).",
    )
    parser.add_argument(
        "--eval-neg-pos-ratio",
        type=float,
        default=-1.0,
        help="Max negative slices per positive slice in val/test (-1 keeps all slices for unbiased eval).",
    )
    parser.add_argument(
        "--output-shape",
        type=int,
        nargs=2,
        default=None,
        metavar=("H", "W"),
        help="Optional fixed 2D HxW center-crop/pad size applied when saving slices.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    in_dir = args.input_manifests_dir if args.input_manifests_dir.is_absolute() else ROOT / args.input_manifests_dir
    out_dir = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    out_hw = (int(args.output_shape[0]), int(args.output_shape[1])) if args.output_shape is not None else None

    summary = preprocess_cohort_2d(
        in_dir.resolve(),
        out_dir.resolve(),
        tuple(args.spacing),
        keep_native_z=args.keep_native_z,
        save_format=args.save_format,
        train_neg_pos_ratio=args.train_neg_pos_ratio,
        eval_neg_pos_ratio=args.eval_neg_pos_ratio,
        output_shape_hw=out_hw,
        workers=args.workers,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
