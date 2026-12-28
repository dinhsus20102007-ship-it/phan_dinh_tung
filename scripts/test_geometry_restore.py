"""Unit tests for inverse geometry restoration (2D 256x256 -> 3D 1mm -> Native 3D DICOM grid)."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from preprocess_lidc_nifti import resample_image  # noqa: E402
from train_fazil_2d import _crop_or_pad_2d  # noqa: E402
from src.postprocessing.geometry_restore import (  # noqa: E402
    compute_crop_pad_box_2d,
    compute_resampled_size_xyz,
    inverse_resample_to_native,
    measure_nodules_native_3d,
    reconstruct_resampled_volume_3d,
    uncrop_unpad_2d,
    verify_geometry_match,
)


@pytest.mark.parametrize("orig_hw,center_on_mask", [
    ((360, 360), False),
    ((360, 360), True),
    ((200, 220), False),
    ((200, 220), True),
    ((256, 256), False),
])
def test_uncrop_unpad_2d_exact_inverse_of_forward_crop_pad(orig_hw, center_on_mask):
    h, w = orig_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    # Place a small nodule off-center (inside the crop window if centered, or anywhere if center_on_mask)
    cy = h // 2 - 20 if center_on_mask else h // 2 + 5
    cx = w // 2 + 25 if center_on_mask else w // 2 - 5
    mask[max(0, cy - 5) : min(h, cy + 5), max(0, cx - 5) : min(w, cx + 5)] = 1
    img = mask.astype(np.float32)

    _, cropped_mask = _crop_or_pad_2d(img, mask, 256, center_on_mask=center_on_mask)
    box = compute_crop_pad_box_2d(orig_hw, 256, mask_2d=mask, center_on_mask=center_on_mask)
    restored = uncrop_unpad_2d(cropped_mask.astype(np.uint8), box, fill_value=0)

    assert restored.shape == orig_hw
    assert np.array_equal(restored, mask)


def test_full_3d_roundtrip_anisotropic_native_to_2d_and_back():
    # Anisotropic native CT: spacing (0.7, 0.7, 2.5) mm, non-zero origin, 3D sphere nodule
    native_shape_dhw = (32, 160, 160)
    native_spacing_xyz = (0.7, 0.7, 2.5)
    native_origin_xyz = (-120.5, -145.25, -310.0)
    native_direction = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

    zz, yy, xx = np.mgrid[:32, :160, :160]
    # Physical distance from sphere center (radius 8 mm -> ~16 mm diameter)
    dist2 = ((xx - 90) * 0.7) ** 2 + ((yy - 70) * 0.7) ** 2 + ((zz - 16) * 2.5) ** 2
    native_mask_arr = (dist2 <= 8.0 ** 2).astype(np.uint8)
    native_ct_arr = np.full(native_shape_dhw, -850.0, dtype=np.float32)
    native_ct_arr[native_mask_arr > 0] = -50.0

    native_ct_img = sitk.GetImageFromArray(native_ct_arr)
    native_mask_img = sitk.GetImageFromArray(native_mask_arr)
    for img in (native_ct_img, native_mask_img):
        img.SetSpacing(native_spacing_xyz)
        img.SetOrigin(native_origin_xyz)
        img.SetDirection(native_direction)

    # Forward: resample to 1.0 mm -> slice 2D -> crop/pad 256x256
    res_mask_img = resample_image(native_mask_img, (1.0, 1.0, 1.0), is_mask=True, default_value=0)
    res_mask_arr = sitk.GetArrayFromImage(res_mask_img)
    expected_size_xyz = compute_resampled_size_xyz(native_ct_img.GetSize(), native_spacing_xyz, (1.0, 1.0, 1.0))
    assert res_mask_img.GetSize() == expected_size_xyz

    patches_by_z, boxes_by_z = {}, {}
    for z in range(res_mask_arr.shape[0]):
        s = res_mask_arr[z]
        if s.any():
            _, p = _crop_or_pad_2d(s.astype(np.float32), s, 256, center_on_mask=True)
            patches_by_z[z] = p.astype(np.uint8)
            boxes_by_z[z] = compute_crop_pad_box_2d(s.shape, 256, mask_2d=s, center_on_mask=True)

    # Inverse: uncrop -> reconstruct 3D 1mm -> inverse resample to native grid
    rebuilt_res = reconstruct_resampled_volume_3d(
        patches_by_z,
        resampled_shape_dhw=res_mask_arr.shape,
        spacing_xyz=(1.0, 1.0, 1.0),
        origin_xyz=native_origin_xyz,
        direction=native_direction,
        crop_boxes_by_z=boxes_by_z,
        is_mask=True,
    )
    restored_native = inverse_resample_to_native(rebuilt_res, native_ct_img, is_mask=True)
    geom = verify_geometry_match(restored_native, native_ct_img, is_mask=True)
    assert geom["geometry_verified"] is True

    restored_arr = sitk.GetArrayFromImage(restored_native)
    inter = int(((restored_arr > 0) & (native_mask_arr > 0)).sum())
    dice = 2 * inter / (int(restored_arr.sum()) + int(native_mask_arr.sum()))
    assert dice > 0.90

    # Check physical clinical measurements on restored native mask
    nodules = measure_nodules_native_3d(restored_native, native_ct_img)
    assert len(nodules) == 1
    expected_vol = (4.0 / 3.0) * math.pi * (8.0 ** 3)  # ~2144.66 mm^3
    assert nodules[0]["volume_mm3"] == pytest.approx(expected_vol, rel=0.15)
    assert nodules[0]["z_center_native"] == 16
    assert nodules[0]["mean_hu"] == pytest.approx(-50.0, abs=100.0)
