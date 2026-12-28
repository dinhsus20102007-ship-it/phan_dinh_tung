"""Inverse geometry restoration from 2D 256x256 predictions back to native 3D DICOM/NIfTI space.

Exact mathematical inverse of:
  1. `preprocess_lidc_2d.py`: Native 3D CT/mask -> isotropic 1.0x1.0x1.0 mm 3D volume -> axial 2D slices.
  2. `train_fazil_2d._crop_or_pad_2d`: 2D slice (H_res, W_res) -> padded/cropped 256x256 patch.

Restoration steps:
  1. `uncrop_unpad_2d`: place each 256x256 slice back onto the exact (H_res, W_res) 1.0 mm axial grid.
  2. `reconstruct_resampled_volume_3d`: stack slices at true `slice_idx` with exact 1.0 mm 3D geometry.
  3. `inverse_resample_to_native`: resample back to the exact native CT `Size`, `Spacing`, `Origin`,
     and `Direction` (`sitkNearestNeighbor` for binary masks, `sitkLinear` for probability maps).
  4. `verify_geometry_match`: assert strict 3D geometry + binary uint8 integrity.
  5. `measure_nodules_native_3d`: compute physical nodule measurements (mm, mm^3, physical centroid, HU).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import generate_binary_structure, label
import SimpleITK as sitk


def compute_crop_pad_box_2d(
    orig_hw: tuple[int, int],
    patch_size: int,
    *,
    mask_2d: np.ndarray | None = None,
    center_on_mask: bool = False,
) -> dict[str, int]:
    """Compute the exact (pt, pl, y1, x1) parameters used by `train_fazil_2d._crop_or_pad_2d`."""
    h, w = int(orig_hw[0]), int(orig_hw[1])
    pad_h = max(0, patch_size - h)
    pad_w = max(0, patch_size - w)
    pt = pad_h // 2
    pl = pad_w // 2
    h_pad = h + pad_h
    w_pad = w + pad_w

    y1 = (h_pad - patch_size) // 2
    x1 = (w_pad - patch_size) // 2

    if center_on_mask and mask_2d is not None:
        ys, xs = np.where(mask_2d > 0)
        if ys.size > 0:
            # Account for padding offset identically to _crop_or_pad_2d
            cy = int((int(ys.min()) + pt + int(ys.max()) + pt) // 2)
            cx = int((int(xs.min()) + pl + int(xs.max()) + pl) // 2)
            y1 = max(0, min(cy - patch_size // 2, h_pad - patch_size))
            x1 = max(0, min(cx - patch_size // 2, w_pad - patch_size))

    return {
        "orig_h": h,
        "orig_w": w,
        "pt": pt,
        "pl": pl,
        "h_pad": h_pad,
        "w_pad": w_pad,
        "y1": y1,
        "x1": x1,
        "patch_size": int(patch_size),
    }


def uncrop_unpad_2d(
    patch_2d: np.ndarray,
    box: dict[str, int],
    *,
    fill_value: float = 0,
) -> np.ndarray:
    """Exact inverse of `_crop_or_pad_2d`: restore a 256x256 patch back to `(orig_h, orig_w)`."""
    ps = box["patch_size"]
    if patch_2d.shape != (ps, ps):
        raise ValueError(f"Expected patch shape {(ps, ps)}, got {patch_2d.shape}")

    padded = np.full((box["h_pad"], box["w_pad"]), fill_value, dtype=patch_2d.dtype)
    y1, x1 = box["y1"], box["x1"]
    padded[y1 : y1 + ps, x1 : x1 + ps] = patch_2d

    pt, pl = box["pt"], box["pl"]
    return np.ascontiguousarray(padded[pt : pt + box["orig_h"], pl : pl + box["orig_w"]])


def compute_resampled_size_xyz(
    native_size_xyz: tuple[int, int, int],
    native_spacing_xyz: tuple[float, float, float],
    target_spacing_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> tuple[int, int, int]:
    """Exact resampled size formula used by `preprocess_lidc_nifti.resample_image`."""
    return tuple(
        max(1, int(round(native_size_xyz[i] * (native_spacing_xyz[i] / target_spacing_xyz[i]))))
        for i in range(3)
    )


def reconstruct_resampled_volume_3d(
    slices_by_z: dict[int, np.ndarray],
    *,
    resampled_shape_dhw: tuple[int, int, int],
    spacing_xyz: tuple[float, float, float],
    origin_xyz: tuple[float, float, float],
    direction: tuple[float, ...],
    crop_boxes_by_z: dict[int, dict[str, int]] | None = None,
    is_mask: bool = True,
) -> sitk.Image:
    """Place 2D slices (optionally un-cropped from 256x256) at true Z indices into a 3D sitk.Image."""
    d, h, w = (int(v) for v in resampled_shape_dhw)
    dtype = np.uint8 if is_mask else np.float32
    vol = np.zeros((d, h, w), dtype=dtype)

    for z, arr in slices_by_z.items():
        zi = int(z)
        if not (0 <= zi < d):
            raise IndexError(f"slice_idx {zi} out of bounds for resampled depth {d}")
        if crop_boxes_by_z is not None and zi in crop_boxes_by_z:
            restored_2d = uncrop_unpad_2d(arr, crop_boxes_by_z[zi], fill_value=0)
        elif arr.shape == (h, w):
            restored_2d = arr
        else:
            box = compute_crop_pad_box_2d((h, w), arr.shape[0], center_on_mask=False)
            restored_2d = uncrop_unpad_2d(arr, box, fill_value=0)
        vol[zi] = (restored_2d > 0).astype(np.uint8) if is_mask else restored_2d.astype(np.float32)

    img = sitk.GetImageFromArray(vol)
    img.SetSpacing(tuple(float(v) for v in spacing_xyz))
    img.SetOrigin(tuple(float(v) for v in origin_xyz))
    img.SetDirection(tuple(float(v) for v in direction))
    return img


def inverse_resample_to_native(
    resampled_img: sitk.Image,
    reference_native_img: sitk.Image,
    *,
    is_mask: bool = True,
    default_value: float = 0.0,
) -> sitk.Image:
    """Resample a 3D resampled prediction back onto the exact native DICOM/NIfTI CT grid."""
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(reference_native_img)
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(float(default_value))
    if is_mask:
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        resampler.SetOutputPixelType(sitk.sitkUInt8)
    else:
        resampler.SetInterpolator(sitk.sitkLinear)
        resampler.SetOutputPixelType(sitk.sitkFloat32)
    return resampler.Execute(resampled_img)


def verify_geometry_match(
    restored_img: sitk.Image,
    reference_native_img: sitk.Image,
    *,
    is_mask: bool = True,
) -> dict[str, Any]:
    """Strictly verify restored 3D image matches the native CT reference in every geometric attribute."""
    if restored_img.GetDimension() != 3 or reference_native_img.GetDimension() != 3:
        raise ValueError("Both restored and reference images must be 3D")
    if restored_img.GetSize() != reference_native_img.GetSize():
        raise ValueError(f"Size mismatch: {restored_img.GetSize()} vs {reference_native_img.GetSize()}")
    if not np.allclose(restored_img.GetSpacing(), reference_native_img.GetSpacing(), atol=1e-6):
        raise ValueError(f"Spacing mismatch: {restored_img.GetSpacing()} vs {reference_native_img.GetSpacing()}")
    if not np.allclose(restored_img.GetOrigin(), reference_native_img.GetOrigin(), atol=1e-5):
        raise ValueError(f"Origin mismatch: {restored_img.GetOrigin()} vs {reference_native_img.GetOrigin()}")
    if not np.allclose(restored_img.GetDirection(), reference_native_img.GetDirection(), atol=1e-6):
        raise ValueError("Direction cosine matrix mismatch")

    arr = sitk.GetArrayFromImage(restored_img)
    if is_mask:
        if arr.dtype != np.uint8:
            raise TypeError(f"Restored mask must be uint8, got {arr.dtype}")
        labels = set(np.unique(arr).tolist())
        if not labels.issubset({0, 1}):
            raise ValueError(f"Restored mask has non-binary labels: {labels}")

    return {
        "geometry_verified": True,
        "size_xyz": list(restored_img.GetSize()),
        "spacing_xyz_mm": [round(float(v), 6) for v in restored_img.GetSpacing()],
        "origin_xyz": [round(float(v), 5) for v in restored_img.GetOrigin()],
        "foreground_voxels": int((arr > 0).sum()) if is_mask else None,
    }


def measure_nodules_native_3d(
    mask_native_img: sitk.Image,
    ct_native_img: sitk.Image | None = None,
) -> list[dict[str, Any]]:
    """Extract physical 3D clinical measurements (mm, mm^3, physical centroid, HU) in native space."""
    mask_arr = (sitk.GetArrayFromImage(mask_native_img) > 0).astype(np.uint8)
    if not mask_arr.any():
        return []

    ct_arr = sitk.GetArrayFromImage(ct_native_img).astype(np.float32) if ct_native_img is not None else None
    sx, sy, sz = (float(v) for v in mask_native_img.GetSpacing())
    voxel_vol_mm3 = sx * sy * sz

    struct3d = generate_binary_structure(3, 3)
    labeled, n_comp = label(mask_arr, structure=struct3d)
    nodules: list[dict[str, Any]] = []

    for comp_id in range(1, n_comp + 1):
        coords = np.argwhere(labeled == comp_id)  # (N, 3) in (z, y, x)
        vox = int(len(coords))
        vol_mm3 = float(vox * voxel_vol_mm3)
        equiv_diam_mm = float((6.0 * vol_mm3 / math.pi) ** (1.0 / 3.0))

        z_min, y_min, x_min = (int(v) for v in coords.min(axis=0))
        z_max, y_max, x_max = (int(v) for v in coords.max(axis=0))
        extent_mm = (
            (x_max - x_min + 1) * sx,
            (y_max - y_min + 1) * sy,
            (z_max - z_min + 1) * sz,
        )
        centroid_zyx = coords.mean(axis=0)
        # SimpleITK TransformContinuousIndexToPhysicalPoint expects (x, y, z)
        centroid_phys_xyz = mask_native_img.TransformContinuousIndexToPhysicalPoint(
            (float(centroid_zyx[2]), float(centroid_zyx[1]), float(centroid_zyx[0]))
        )

        item: dict[str, Any] = {
            "nodule_index": comp_id,
            "voxel_count_native": vox,
            "volume_mm3": round(vol_mm3, 2),
            "equiv_diameter_mm": round(equiv_diam_mm, 2),
            "bbox_extent_xyz_mm": [round(v, 2) for v in extent_mm],
            "z_min_native": z_min,
            "z_max_native": z_max,
            "z_center_native": int(round(float(centroid_zyx[0]))),
            "centroid_xyz_mm": [round(float(v), 2) for v in centroid_phys_xyz],
        }
        if ct_arr is not None:
            hu_vals = ct_arr[coords[:, 0], coords[:, 1], coords[:, 2]]
            item["mean_hu"] = round(float(hu_vals.mean()), 1)
            item["max_hu"] = round(float(hu_vals.max()), 1)
        nodules.append(item)

    nodules.sort(key=lambda d: d["volume_mm3"], reverse=True)
    for idx, item in enumerate(nodules, 1):
        item["nodule_index"] = idx
    return nodules
