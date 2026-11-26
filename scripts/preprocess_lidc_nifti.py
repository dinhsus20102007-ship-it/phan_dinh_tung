"""Offline isotropic resampling and train-only CT normalization stats for LIDC 3D NIfTI pairs.

Reads pre-exported native-spacing manifests (train/validation/test) without modifying
any native NIfTI or raw DICOM files. Outputs:
  - Resampled 3D CT (linear interpolation, float32 HU) and binary mask (nearest-neighbor, uint8)
    at the configured isotropic target spacing (default 1.0 x 1.0 x 1.0 mm).
  - Train-only foreground CT intensity statistics (0.5th/99.5th percentiles, mean, std)
    following the nnU-Net CT normalization scheme.
  - Updated train/validation/test pair manifests and validation summary.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGET_SPACING = (1.0, 1.0, 1.0)
CT_DEFAULT_PAD_HU = -1024.0


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_manifest(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def resample_image(
    image: sitk.Image,
    target_spacing_xyz: tuple[float, float, float],
    *,
    is_mask: bool,
    default_value: float,
) -> sitk.Image:
    """Resample a 3D SimpleITK image to target spacing while preserving physical origin & direction."""
    orig_size = image.GetSize()
    orig_spacing = image.GetSpacing()
    new_size = [
        max(1, int(round(orig_size[i] * (orig_spacing[i] / target_spacing_xyz[i]))))
        for i in range(3)
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(tuple(float(v) for v in target_spacing_xyz))
    resampler.SetSize(new_size)
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(float(default_value))
    if is_mask:
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        resampler.SetOutputPixelType(sitk.sitkUInt8)
    else:
        resampler.SetInterpolator(sitk.sitkLinear)
        resampler.SetOutputPixelType(sitk.sitkFloat32)
    return resampler.Execute(image)


def _resolve_path(manifest_dir: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (manifest_dir / p).resolve()


def resample_case(
    record: dict[str, str],
    manifest_dir: Path,
    output_root: Path,
    target_spacing_xyz: tuple[float, float, float],
) -> dict[str, Any]:
    """Resample one CT/mask pair, verify geometry & non-empty foreground, and collect train foreground HU."""
    src_ct = _resolve_path(manifest_dir, record["image"])
    src_mask = _resolve_path(manifest_dir, record["mask"])
    ct_img = sitk.ReadImage(str(src_ct))
    mask_img = sitk.ReadImage(str(src_mask))

    if ct_img.GetDimension() != 3 or mask_img.GetDimension() != 3:
        raise ValueError(f"{record['series_uid']}: expected 3D CT and mask")
    if ct_img.GetSize() != mask_img.GetSize():
        raise ValueError(f"{record['series_uid']}: native CT/mask size mismatch")

    ct_res = resample_image(ct_img, target_spacing_xyz, is_mask=False, default_value=CT_DEFAULT_PAD_HU)
    mask_res = resample_image(mask_img, target_spacing_xyz, is_mask=True, default_value=0)

    if ct_res.GetSize() != mask_res.GetSize():
        raise ValueError(f"{record['series_uid']}: resampled CT/mask size mismatch")
    if not np.allclose(ct_res.GetSpacing(), target_spacing_xyz, atol=1e-6):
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

    case_dir = output_root / "cases" / record["patient_id"] / record["series_uid"]
    case_dir.mkdir(parents=True, exist_ok=True)
    prefix = record["patient_id"]
    out_ct = case_dir / f"{prefix}_0000.nii.gz"
    out_mask = case_dir / f"{prefix}.nii.gz"
    sitk.WriteImage(ct_res, str(out_ct), True)
    sitk.WriteImage(mask_res, str(out_mask), True)

    fg_values = ct_arr[mask_arr > 0].astype(np.float32, copy=True) if record["split"] == "train" else None
    report = {
        "patient_id": record["patient_id"],
        "series_uid": record["series_uid"],
        "split": record["split"],
        "qc_status": record.get("qc_status", ""),
        "annotation_source": record.get("annotation_source", ""),
        "native_size_xyz": list(ct_img.GetSize()),
        "native_spacing_xyz_mm": [round(float(v), 6) for v in ct_img.GetSpacing()],
        "resampled_size_xyz": list(ct_res.GetSize()),
        "resampled_shape_dhw": list(ct_arr.shape),
        "resampled_spacing_xyz_mm": [round(float(v), 6) for v in ct_res.GetSpacing()],
        "resampled_mask_voxels": fg_voxels,
        "ct_path": str(out_ct),
        "mask_path": str(out_mask),
    }
    (case_dir / "resample_meta.json").write_text(
        json.dumps({k: v for k, v in report.items() if not k.endswith("_path")}, indent=2),
        encoding="utf-8",
    )
    return {"report": report, "fg_values": fg_values}


def _worker(args: tuple[dict[str, str], str, str, tuple[float, float, float]]) -> dict[str, Any]:
    record, manifest_dir_str, output_root_str, target_spacing = args
    return resample_case(record, Path(manifest_dir_str), Path(output_root_str), target_spacing)


def compute_nnunet_ct_stats(foreground_arrays: list[np.ndarray]) -> dict[str, Any]:
    """Compute nnU-Net CT foreground intensity clipping and Z-score statistics on training voxels only."""
    if not foreground_arrays:
        raise ValueError("cannot compute CT normalization stats without training foreground voxels")
    all_fg = np.concatenate(foreground_arrays).astype(np.float64, copy=False)
    p005 = float(np.percentile(all_fg, 0.5))
    p995 = float(np.percentile(all_fg, 99.5))
    clipped = np.clip(all_fg, p005, p995)
    mean = float(clipped.mean())
    std = float(clipped.std())
    if not np.isfinite(std) or std <= 1e-6:
        raise ValueError(f"invalid training foreground std: {std}")
    return {
        "method": "nnunet_ct_zscore",
        "fit_split": "train_only",
        "val_test_used_for_fitting": False,
        "train_foreground_voxels": int(all_fg.size),
        "clip_min_hu": round(p005, 4),
        "clip_max_hu": round(p995, 4),
        "mean_hu": round(mean, 4),
        "std_hu": round(std, 4),
        "raw_fg_min_hu": round(float(all_fg.min()), 4),
        "raw_fg_median_hu": round(float(np.median(all_fg)), 4),
        "raw_fg_max_hu": round(float(all_fg.max()), 4),
    }


def preprocess_cohort(
    input_manifests_dir: Path,
    output_root: Path,
    target_spacing_xyz: tuple[float, float, float] = DEFAULT_TARGET_SPACING,
    workers: int = 4,
) -> dict[str, Any]:
    """Resample train/validation/test manifests and fit train-only nnU-Net CT normalization stats."""
    splits = ("train", "validation", "test")
    jobs: list[tuple[dict[str, str], str, str, tuple[float, float, float]]] = []
    for split in splits:
        manifest_path = input_manifests_dir / f"{split}.csv"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"missing native manifest: {manifest_path}")
        for row in read_manifest(manifest_path):
            row_copy = {**row, "split": split}
            jobs.append((row_copy, str(input_manifests_dir), str(output_root), target_spacing_xyz))

    output_root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for item in pool.map(_worker, jobs):
                results.append(item)
    else:
        for job in jobs:
            results.append(_worker(job))

    # Fit normalization stats strictly on training foreground voxels (zero val/test leakage).
    train_fg = [item["fg_values"] for item in results if item["report"]["split"] == "train" and item["fg_values"] is not None]
    norm_stats = compute_nnunet_ct_stats(train_fg)
    norm_stats["target_spacing_xyz_mm"] = list(target_spacing_xyz)
    norm_stats["ct_interpolation"] = "linear"
    norm_stats["mask_interpolation"] = "nearest"
    norm_stats["train_series_count"] = len(train_fg)
    norm_path = output_root / "normalization_stats.json"
    norm_path.write_text(json.dumps(norm_stats, indent=2), encoding="utf-8")

    manifest_dir = output_root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    by_split: dict[str, list[dict[str, Any]]] = {s: [] for s in splits}
    for item in results:
        rep = item["report"]
        by_split[rep["split"]].append({
            "patient_id": rep["patient_id"],
            "series_uid": rep["series_uid"],
            "split": rep["split"],
            "image": os.path.relpath(Path(rep["ct_path"]), manifest_dir).replace("\\", "/"),
            "mask": os.path.relpath(Path(rep["mask_path"]), manifest_dir).replace("\\", "/"),
            "qc_status": rep["qc_status"],
            "annotation_source": rep["annotation_source"],
            "spacing_xyz_mm": json.dumps(rep["resampled_spacing_xyz_mm"]),
            "shape_dhw": json.dumps(rep["resampled_shape_dhw"]),
            "mask_voxels": rep["resampled_mask_voxels"],
        })

    fields = [
        "patient_id", "series_uid", "split", "image", "mask",
        "qc_status", "annotation_source", "spacing_xyz_mm", "shape_dhw", "mask_voxels",
    ]
    patient_splits: dict[str, set[str]] = {}
    for split, rows in by_split.items():
        rows.sort(key=lambda r: (r["patient_id"], r["series_uid"]))
        for r in rows:
            patient_splits.setdefault(r["patient_id"], set()).add(split)
        write_manifest(manifest_dir / f"{split}.csv", fields, rows)
    if any(len(s) > 1 for s in patient_splits.values()):
        raise ValueError("patient leakage detected across preprocessed split manifests")

    summary = {
        "status": "PASS",
        "target_spacing_xyz_mm": list(target_spacing_xyz),
        "ct_interpolation": "linear",
        "mask_interpolation": "nearest",
        "total_series": len(results),
        "splits": {
            s: {"series": len(rows), "patients": len({r["patient_id"] for r in rows})}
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
        default=ROOT / "data/processed/lidc_full/export_preprocessed",
    )
    parser.add_argument("--spacing", type=float, nargs=3, default=list(DEFAULT_TARGET_SPACING))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    in_dir = args.input_manifests_dir if args.input_manifests_dir.is_absolute() else ROOT / args.input_manifests_dir
    out_dir = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    summary = preprocess_cohort(in_dir.resolve(), out_dir.resolve(), tuple(args.spacing), workers=args.workers)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
