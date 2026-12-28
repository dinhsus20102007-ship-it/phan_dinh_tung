"""Restore postprocessed 2D 256x256 predictions back to native 3D NIfTI DICOM grid (3D Slicer ready).

For every series present in both `--pred-dir` and `--native-cases-dir`:
  1. Applies 2-stage denoising (`filter_series_3d`) on the 2D probability maps.
  2. Computes exact inverse 2D crop/pad boxes (handling both mask-centered eval slices and centered slices).
  3. Reconstructs the 3D 1.0x1.0x1.0 mm volume at true `slice_idx` coordinates.
  4. Inverse-resamples back to the exact native 3D CT grid (`sitkNearestNeighbor`, `uint8 {0, 1}`).
  5. Verifies strict 3D geometry match (`size`, `spacing`, `origin`, `direction`) + GT round-trip alignment.
  6. Exports native-grid 3D NIfTI masks (`<patient>_pred_native.nii.gz`) for 3D Slicer and writes
     native 3D clinical nodule measurements (`mm`, `mm^3`, physical centroid, HU).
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
import SimpleITK as sitk
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from preprocess_lidc_nifti import resample_image  # noqa: E402
from src.postprocessing.geometry_restore import (  # noqa: E402
    compute_crop_pad_box_2d,
    compute_resampled_size_xyz,
    inverse_resample_to_native,
    measure_nodules_native_3d,
    reconstruct_resampled_volume_3d,
    verify_geometry_match,
)
from src.postprocessing.lidc_postprocess import PostprocessConfig, filter_series_3d  # noqa: E402


def _dice_3d(a: np.ndarray, b: np.ndarray) -> float:
    a_b = a > 0
    b_b = b > 0
    denom = int(a_b.sum()) + int(b_b.sum())
    if denom == 0:
        return 1.0
    return float(2 * int((a_b & b_b).sum()) / denom)


def restore_split_to_native_3d(
    pred_dir: Path,
    native_cases_dir: Path,
    split: str,
    cfg: PostprocessConfig,
    out_dir: Path,
    *,
    target_spacing_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0),
    patch_size: int = 256,
    eval_used_mask_centered_crop: bool = True,
) -> dict[str, Any]:
    csv_path = pred_dir / f"{split}_predictions.csv"
    prob_dir = pred_dir / "prob_maps" / split
    df = pd.read_csv(csv_path)
    saved_df = df[df["saved_prob_npz"].astype(str).str.lower() == "true"]

    by_series: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in saved_df.to_dict("records"):
        by_series[str(row["series_uid"])].append(row)

    native_map = {p.name: p for p in native_cases_dir.glob("*/*") if p.is_dir()}
    matched_uids = sorted(set(by_series.keys()) & set(native_map.keys()))

    case_reports: list[dict[str, Any]] = []
    all_nodules: list[dict[str, Any]] = []

    for uid in matched_uids:
        case_dir = native_map[uid]
        patient_id = case_dir.parent.name
        native_ct_path = case_dir / f"{patient_id}_0000.nii.gz"
        native_gt_path = case_dir / f"{patient_id}.nii.gz"
        if not native_ct_path.is_file() or not native_gt_path.is_file():
            continue

        native_ct_img = sitk.ReadImage(str(native_ct_path))
        native_gt_img = sitk.ReadImage(str(native_gt_path))
        native_gt_arr = (sitk.GetArrayFromImage(native_gt_img) > 0).astype(np.uint8)

        # Compute exact 1.0 mm resampled 3D grid geometry matching preprocess_lidc_2d.py
        res_size_xyz = compute_resampled_size_xyz(
            native_ct_img.GetSize(), native_ct_img.GetSpacing(), target_spacing_xyz
        )
        res_shape_dhw = (res_size_xyz[2], res_size_xyz[1], res_size_xyz[0])

        # Only needed to reproduce the exact mask-centered crop coordinates used during val/test export
        res_gt_arr = None
        if eval_used_mask_centered_crop:
            res_gt_img = resample_image(native_gt_img, target_spacing_xyz, is_mask=True, default_value=0)
            res_gt_arr = (sitk.GetArrayFromImage(res_gt_img) > 0).astype(np.uint8)

        uid_suffix = uid[-8:]
        probs_by_z: dict[int, np.ndarray] = {}
        gt_patches_by_z: dict[int, np.ndarray] = {}
        crop_boxes_by_z: dict[int, dict[str, int]] = {}

        for r in by_series[uid]:
            z = int(r["slice_idx"])
            npz_path = prob_dir / f"{patient_id}_{uid_suffix}_s{z:04d}.npz"
            with np.load(npz_path, allow_pickle=False) as payload:
                probs_by_z[z] = payload["prob"].astype(np.float32)
                gt_patches_by_z[z] = (payload["mask"] > 0).astype(np.uint8)

            gt_slice_full = res_gt_arr[z] if (res_gt_arr is not None and 0 <= z < res_shape_dhw[0]) else None
            has_fg = bool(gt_slice_full is not None and gt_slice_full.any())
            crop_boxes_by_z[z] = compute_crop_pad_box_2d(
                (res_shape_dhw[1], res_shape_dhw[2]),
                patch_size,
                mask_2d=gt_slice_full,
                center_on_mask=eval_used_mask_centered_crop and has_fg,
            )

        # 1. Apply 2-stage denoising
        cleaned_by_z, _ = filter_series_3d(probs_by_z, cfg)

        # 2. Reconstruct 3D 1.0 mm volume & inverse-resample to exact native DICOM grid
        pred_res_img = reconstruct_resampled_volume_3d(
            cleaned_by_z,
            resampled_shape_dhw=res_shape_dhw,
            spacing_xyz=target_spacing_xyz,
            origin_xyz=native_ct_img.GetOrigin(),
            direction=native_ct_img.GetDirection(),
            crop_boxes_by_z=crop_boxes_by_z,
            is_mask=True,
        )
        pred_native_img = inverse_resample_to_native(pred_res_img, native_ct_img, is_mask=True)
        geom_check = verify_geometry_match(pred_native_img, native_ct_img, is_mask=True)

        # Round-trip alignment QA: restore exported 2D GT patches back to native 3D & compare to native GT
        gt_res_rebuilt = reconstruct_resampled_volume_3d(
            gt_patches_by_z,
            resampled_shape_dhw=res_shape_dhw,
            spacing_xyz=target_spacing_xyz,
            origin_xyz=native_ct_img.GetOrigin(),
            direction=native_ct_img.GetDirection(),
            crop_boxes_by_z=crop_boxes_by_z,
            is_mask=True,
        )
        gt_native_rebuilt = inverse_resample_to_native(gt_res_rebuilt, native_ct_img, is_mask=True)
        gt_roundtrip_dice = _dice_3d(sitk.GetArrayFromImage(gt_native_rebuilt), native_gt_arr)

        pred_native_arr = sitk.GetArrayFromImage(pred_native_img)
        pred_native_dice = _dice_3d(pred_native_arr, native_gt_arr)

        # 3. Extract physical clinical measurements in native space
        nodules = measure_nodules_native_3d(pred_native_img, native_ct_img)
        for nod in nodules:
            all_nodules.append({"patient_id": patient_id, "series_uid": uid, **nod})

        # 4. Write 3D Slicer-ready native prediction mask NIfTI
        case_out = out_dir / "native_3d_cases" / split / patient_id / uid
        case_out.mkdir(parents=True, exist_ok=True)
        out_mask_path = case_out / f"{patient_id}_pred_native.nii.gz"
        sitk.WriteImage(pred_native_img, str(out_mask_path), True)

        case_reports.append({
            "patient_id": patient_id,
            "series_uid": uid,
            "geometry_verified": geom_check["geometry_verified"],
            "native_size_xyz": geom_check["size_xyz"],
            "native_spacing_xyz_mm": geom_check["spacing_xyz_mm"],
            "native_gt_voxels": int(native_gt_arr.sum()),
            "native_pred_voxels": int(pred_native_arr.sum()),
            "gt_roundtrip_dice_3d": round(gt_roundtrip_dice, 4),
            "pred_native_dice_3d": round(pred_native_dice, 4),
            "detected_nodules_native_3d": len(nodules),
            "pred_nifti_path": str(out_mask_path.relative_to(ROOT)).replace("\\", "/"),
            "native_ct_path": str(native_ct_path.relative_to(ROOT)).replace("\\", "/"),
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "split": split,
        "cases_restored": len(case_reports),
        "all_geometry_verified": all(r["geometry_verified"] for r in case_reports),
        "mean_gt_roundtrip_dice_3d": round(
            float(np.mean([r["gt_roundtrip_dice_3d"] for r in case_reports])) if case_reports else 0.0, 4
        ),
        "mean_pred_native_dice_3d": round(
            float(np.mean([r["pred_native_dice_3d"] for r in case_reports])) if case_reports else 0.0, 4
        ),
        "total_detected_nodules_native_3d": len(all_nodules),
        "cases": case_reports,
    }
    (out_dir / f"{split}_geometry_restore_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(all_nodules).to_csv(out_dir / f"{split}_native_nodules_3d.csv", index=False)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred-dir", type=Path, default=ROOT / "outputs/fazil_unet_2d_full_e80/exported_predictions")
    ap.add_argument("--native-cases-dir", type=Path, default=ROOT / "data/processed/lidc_full/export/cases")
    ap.add_argument("--split", choices=("validation", "test"), default="validation")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/postprocessing/lidc_2d_clean.yaml")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/fazil_unet_2d_full_e80/postprocessed")
    args = ap.parse_args(argv)

    raw_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) if args.config.is_file() else {}
    cfg = PostprocessConfig(**(raw_cfg or {}))
    summary = restore_split_to_native_3d(
        pred_dir=args.pred_dir.resolve(),
        native_cases_dir=args.native_cases_dir.resolve(),
        split=args.split,
        cfg=cfg,
        out_dir=args.out_dir.resolve(),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
