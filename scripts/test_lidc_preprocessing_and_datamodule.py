"""Unit tests for offline LIDC preprocessing, CT normalization, 3D augmentation, and LIDCDataModule."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import export_biomedparse_2d as exp_bp2d  # noqa: E402
import preprocess_lidc_2d as prep2d  # noqa: E402
import preprocess_lidc_nifti as prep  # noqa: E402
from src.data.components.lidc_dataset import (  # noqa: E402
    LIDC2DSliceDataset,
    LIDCNiftiDataset,
    apply_2d_train_augmentations,
    apply_3d_train_augmentations,
    normalize_ct_hu,
)
from src.data.lidc_datamodule import LIDCDataModule  # noqa: E402


def _make_nifti_pair(
    out_dir: Path,
    patient_id: str,
    spacing_xyz: tuple[float, float, float] = (0.7, 0.7, 2.0),
    shape_dhw: tuple[int, int, int] = (24, 64, 64),
    nodule_hu: float = -100.0,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ct = np.full(shape_dhw, -850.0, dtype=np.float32)
    mask = np.zeros(shape_dhw, dtype=np.uint8)
    d, h, w = shape_dhw
    ct[d // 2 - 2 : d // 2 + 3, h // 2 - 4 : h // 2 + 5, w // 2 - 4 : w // 2 + 5] = nodule_hu
    mask[d // 2 - 2 : d // 2 + 3, h // 2 - 4 : h // 2 + 5, w // 2 - 4 : w // 2 + 5] = 1
    # Put an extreme outlier outside the nodule to test clipping
    ct[0, 0, 0] = -2048.0
    ct[-1, -1, -1] = 3071.0

    ct_img = sitk.GetImageFromArray(ct)
    mask_img = sitk.GetImageFromArray(mask)
    for img in (ct_img, mask_img):
        img.SetSpacing(spacing_xyz)
        img.SetOrigin((10.0, 20.0, -50.0))
        img.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))

    ct_path = out_dir / f"{patient_id}_0000.nii.gz"
    mask_path = out_dir / f"{patient_id}.nii.gz"
    sitk.WriteImage(ct_img, str(ct_path), True)
    sitk.WriteImage(mask_img, str(mask_path), True)
    return ct_path, mask_path


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_offline_resample_and_train_only_normalization_stats(tmp_path: Path):
    native_manifests = tmp_path / "native" / "manifests"
    # Create train, validation, and test cases; give test a wildly different nodule HU to verify zero leakage.
    p_train1_ct, p_train1_m = _make_nifti_pair(tmp_path / "native/c1", "P01", (0.7, 0.7, 2.0), (20, 48, 48), nodule_hu=-100.0)
    p_train2_ct, p_train2_m = _make_nifti_pair(tmp_path / "native/c2", "P02", (0.8, 0.8, 1.5), (24, 48, 48), nodule_hu=50.0)
    p_val_ct, p_val_m = _make_nifti_pair(tmp_path / "native/c3", "P03", (0.6, 0.6, 2.5), (18, 48, 48), nodule_hu=999.0)
    p_test_ct, p_test_m = _make_nifti_pair(tmp_path / "native/c4", "P04", (0.6, 0.6, 2.5), (18, 48, 48), nodule_hu=2500.0)

    _write_manifest(native_manifests / "train.csv", [
        {"patient_id": "P01", "series_uid": "u1", "split": "train", "image": str(p_train1_ct), "mask": str(p_train1_m)},
        {"patient_id": "P02", "series_uid": "u2", "split": "train", "image": str(p_train2_ct), "mask": str(p_train2_m)},
    ])
    _write_manifest(native_manifests / "validation.csv", [
        {"patient_id": "P03", "series_uid": "u3", "split": "validation", "image": str(p_val_ct), "mask": str(p_val_m)},
    ])
    _write_manifest(native_manifests / "test.csv", [
        {"patient_id": "P04", "series_uid": "u4", "split": "test", "image": str(p_test_ct), "mask": str(p_test_m)},
    ])

    out_root = tmp_path / "preprocessed"
    summary = prep.preprocess_cohort(native_manifests, out_root, target_spacing_xyz=(1.0, 1.0, 1.0), workers=1)
    assert summary["status"] == "PASS"
    assert summary["patient_split_leakage"] is False

    stats = json.loads((out_root / "normalization_stats.json").read_text(encoding="utf-8"))
    assert stats["fit_split"] == "train_only"
    assert stats["val_test_used_for_fitting"] is False
    assert stats["train_series_count"] == 2
    # Val (999 HU) and test (2500 HU) must NOT influence train foreground max!
    assert stats["raw_fg_max_hu"] <= 60.0

    # Check resampled image & mask geometry + binary labels
    res_ct = sitk.ReadImage(str(out_root / "cases/P01/u1/P01_0000.nii.gz"))
    res_mask = sitk.ReadImage(str(out_root / "cases/P01/u1/P01.nii.gz"))
    assert res_ct.GetSpacing() == pytest.approx((1.0, 1.0, 1.0))
    assert res_mask.GetSpacing() == pytest.approx((1.0, 1.0, 1.0))
    assert res_ct.GetSize() == res_mask.GetSize()
    mask_arr = sitk.GetArrayFromImage(res_mask)
    assert mask_arr.dtype == np.uint8 and set(np.unique(mask_arr)).issubset({0, 1}) and mask_arr.sum() > 0


def test_normalize_ct_hu_clips_outliers_and_zscores():
    stats = {"clip_min_hu": -1000.0, "clip_max_hu": 400.0, "mean_hu": -300.0, "std_hu": 200.0}
    arr = np.array([-2048.0, -300.0, 3071.0], dtype=np.float32)
    out = normalize_ct_hu(arr, stats)
    assert out.dtype == np.float32
    assert out.tolist() == pytest.approx([-3.5, 0.0, 3.5])


def test_3d_train_augmentations_preserve_shapes_dtypes_and_binary_mask():
    ct = np.random.default_rng(0).normal(0.0, 1.0, size=(32, 32, 32)).astype(np.float32)
    mask = np.zeros((32, 32, 32), dtype=np.uint8)
    mask[10:22, 10:22, 10:22] = 1
    rng = np.random.default_rng(42)
    ct_aug, mask_aug = apply_3d_train_augmentations(
        ct, mask, rng, {"p_flip": 1.0, "p_rot90": 1.0, "p_affine": 1.0, "p_noise": 1.0, "p_intensity": 1.0}
    )
    assert ct_aug.shape == ct.shape and ct_aug.dtype == np.float32
    assert mask_aug.shape == mask.shape and mask_aug.dtype == np.uint8
    assert set(np.unique(mask_aug)).issubset({0, 1})
    assert mask_aug.sum() > 0


def test_datamodule_train_val_test_patch_and_full_volume_modes(tmp_path: Path):
    ct1, m1 = _make_nifti_pair(tmp_path / "d1", "P01", (1.0, 1.0, 1.0), (40, 48, 48))
    ct2, m2 = _make_nifti_pair(tmp_path / "d2", "P02", (1.0, 1.0, 1.0), (36, 48, 48))
    ct3, m3 = _make_nifti_pair(tmp_path / "d3", "P03", (1.0, 1.0, 1.0), (50, 48, 48))
    stats_path = tmp_path / "normalization_stats.json"
    stats_path.write_text(
        json.dumps({"clip_min_hu": -900.0, "clip_max_hu": 200.0, "mean_hu": -400.0, "std_hu": 250.0}),
        encoding="utf-8",
    )
    tr_csv = tmp_path / "train.csv"
    va_csv = tmp_path / "val.csv"
    te_csv = tmp_path / "test.csv"
    _write_manifest(tr_csv, [{"patient_id": "P01", "series_uid": "u1", "image": str(ct1), "mask": str(m1)}])
    _write_manifest(va_csv, [{"patient_id": "P02", "series_uid": "u2", "image": str(ct2), "mask": str(m2)}])
    _write_manifest(te_csv, [{"patient_id": "P03", "series_uid": "u3", "image": str(ct3), "mask": str(m3)}])

    # 1. Patch evaluation mode
    dm_patch = LIDCDataModule(
        train_manifest=tr_csv,
        val_manifest=va_csv,
        test_manifest=te_csv,
        batch_size=1,
        patch_size=(32, 32, 32),
        normalization_stats=stats_path,
        augment_train=True,
        eval_mode="patch",
        geometry={"volume_policy": "resampled_isotropic", "target_spacing_mm": [1.0, 1.0, 1.0]},
    )
    dm_patch.setup()
    assert dm_patch.train_dataset.augment is True
    assert dm_patch.val_dataset.augment is False
    assert dm_patch.test_dataset.augment is False
    b_tr = next(iter(dm_patch.train_dataloader()))
    b_va = next(iter(dm_patch.val_dataloader()))
    b_te = next(iter(dm_patch.test_dataloader()))
    assert list(b_tr["image"].shape) == [1, 1, 32, 32, 32] and b_tr["image"].dtype == torch.float32
    assert list(b_va["mask"].shape) == [1, 1, 32, 32, 32] and b_va["mask"].dtype == torch.uint8
    assert list(b_te["image"].shape) == [1, 1, 32, 32, 32]

    # 2. Full-volume evaluation mode (forces eval batch_size=1, returns full scan shape)
    dm_full = LIDCDataModule(
        train_manifest=tr_csv,
        val_manifest=va_csv,
        test_manifest=te_csv,
        batch_size=3,
        patch_size=(32, 32, 32),
        normalization_stats=stats_path,
        augment_train=True,
        eval_mode="full_volume",
        geometry={"volume_policy": "resampled_isotropic", "target_spacing_mm": [1.0, 1.0, 1.0]},
    )
    dm_full.setup()
    b_va_full = next(iter(dm_full.val_dataloader()))
    b_te_full = next(iter(dm_full.test_dataloader()))
    assert list(b_va_full["image"].shape) == [1, 1, 36, 48, 48]
    assert list(b_te_full["image"].shape) == [1, 1, 50, 48, 48]
    assert dm_full.val_dataloader().batch_size == 1
    assert dm_full.test_dataloader().batch_size == 1


def test_eval_dataset_rejects_augmentation(tmp_path: Path):
    ct1, m1 = _make_nifti_pair(tmp_path / "d1", "P01", (1.0, 1.0, 1.0), (32, 32, 32))
    with pytest.raises(ValueError, match="online augmentation may only be enabled for training"):
        LIDCNiftiDataset([{"patient_id": "P01", "image": str(ct1), "mask": str(m1)}], random_crop=False, augment=True)


def test_offline_2d_slicing_and_train_only_normalization_stats(tmp_path: Path):
    native_manifests = tmp_path / "native2d" / "manifests"
    p_tr1_ct, p_tr1_m = _make_nifti_pair(tmp_path / "native2d/c1", "P01", (0.7, 0.7, 2.0), (20, 48, 48), nodule_hu=-100.0)
    p_tr2_ct, p_tr2_m = _make_nifti_pair(tmp_path / "native2d/c2", "P02", (0.8, 0.8, 1.5), (24, 48, 48), nodule_hu=50.0)
    p_va_ct, p_va_m = _make_nifti_pair(tmp_path / "native2d/c3", "P03", (0.6, 0.6, 2.5), (18, 48, 48), nodule_hu=999.0)
    p_te_ct, p_te_m = _make_nifti_pair(tmp_path / "native2d/c4", "P04", (0.6, 0.6, 2.5), (18, 48, 48), nodule_hu=2500.0)

    _write_manifest(native_manifests / "train.csv", [
        {"patient_id": "P01", "series_uid": "u1", "split": "train", "image": str(p_tr1_ct), "mask": str(p_tr1_m)},
        {"patient_id": "P02", "series_uid": "u2", "split": "train", "image": str(p_tr2_ct), "mask": str(p_tr2_m)},
    ])
    _write_manifest(native_manifests / "validation.csv", [
        {"patient_id": "P03", "series_uid": "u3", "split": "validation", "image": str(p_va_ct), "mask": str(p_va_m)},
    ])
    _write_manifest(native_manifests / "test.csv", [
        {"patient_id": "P04", "series_uid": "u4", "split": "test", "image": str(p_te_ct), "mask": str(p_te_m)},
    ])

    out_root = tmp_path / "preprocessed_2d"
    summary = prep2d.preprocess_cohort_2d(
        native_manifests,
        out_root,
        target_spacing_xyz=(1.0, 1.0, 1.0),
        save_format="npz",
        train_neg_pos_ratio=1.0,
        eval_neg_pos_ratio=-1.0,
        workers=1,
    )
    assert summary["status"] == "PASS"
    assert summary["spatial_dims"] == 2
    assert summary["patient_split_leakage"] is False

    stats = json.loads((out_root / "normalization_stats.json").read_text(encoding="utf-8"))
    assert stats["fit_split"] == "train_only"
    assert stats["val_test_used_for_fitting"] is False
    assert stats["raw_fg_max_hu"] <= 60.0

    # Train keeps positive + up to 1x negative slices; val/test keep all slices.
    assert summary["splits"]["train"]["negative_slices"] <= summary["splits"]["train"]["positive_slices"]
    assert summary["splits"]["validation"]["negative_slices"] > 0
    assert summary["splits"]["test"]["negative_slices"] > 0

    # Verify DataModule 2D patch + full_slice modes
    dm_patch = LIDCDataModule(
        train_manifest=out_root / "manifests/train.csv",
        val_manifest=out_root / "manifests/validation.csv",
        test_manifest=out_root / "manifests/test.csv",
        batch_size=2,
        patch_size=(24, 24),
        spatial_dims=2,
        sample_layout="CHW",
        batch_layout="BCHW",
        normalization_stats=out_root / "normalization_stats.json",
        augment_train=True,
        eval_mode="patch",
        geometry={"volume_policy": "resampled_isotropic", "target_spacing_mm": [1.0, 1.0, 1.0]},
        training_export={"format": "NPZ", "extension": ".npz", "dimensions": 2},
    )
    dm_patch.setup()
    b_tr = next(iter(dm_patch.train_dataloader()))
    b_va = next(iter(dm_patch.val_dataloader()))
    assert list(b_tr["image"].shape) == [2, 1, 24, 24] and b_tr["image"].dtype == torch.float32
    assert list(b_va["mask"].shape) == [2, 1, 24, 24] and b_va["mask"].dtype == torch.uint8

    dm_full = LIDCDataModule(
        train_manifest=out_root / "manifests/train.csv",
        val_manifest=out_root / "manifests/validation.csv",
        test_manifest=out_root / "manifests/test.csv",
        batch_size=4,
        patch_size=(24, 24),
        spatial_dims=2,
        sample_layout="CHW",
        batch_layout="BCHW",
        normalization_stats=out_root / "normalization_stats.json",
        augment_train=True,
        eval_mode="full_slice",
        geometry={"volume_policy": "resampled_isotropic", "target_spacing_mm": [1.0, 1.0, 1.0]},
        training_export={"format": "NPZ", "extension": ".npz", "dimensions": 2},
    )
    dm_full.setup()
    b_va_full = next(iter(dm_full.val_dataloader()))
    assert dm_full.val_dataloader().batch_size == 1
    assert b_va_full["image"].ndim == 4 and b_va_full["image"].shape[:2] == (1, 1)


def test_2d_train_augmentations_preserve_shapes_dtypes_and_binary_mask():
    ct = np.random.default_rng(0).normal(0.0, 1.0, size=(48, 48)).astype(np.float32)
    mask = np.zeros((48, 48), dtype=np.uint8)
    mask[16:32, 16:32] = 1
    rng = np.random.default_rng(42)
    ct_aug, mask_aug = apply_2d_train_augmentations(
        ct, mask, rng, {"p_flip": 1.0, "p_rot90": 1.0, "p_affine": 1.0, "p_noise": 1.0, "p_intensity": 1.0}
    )
    assert ct_aug.shape == ct.shape and ct_aug.dtype == np.float32
    assert mask_aug.shape == mask.shape and mask_aug.dtype == np.uint8
    assert set(np.unique(mask_aug)).issubset({0, 1})
    assert mask_aug.sum() > 0


def test_2d_eval_dataset_rejects_augmentation(tmp_path: Path):
    npz_path = tmp_path / "slice_0000.npz"
    np.savez_compressed(npz_path, image=np.zeros((32, 32), dtype=np.float32), mask=np.zeros((32, 32), dtype=np.uint8))
    with pytest.raises(ValueError, match="online augmentation may only be enabled for training"):
        LIDC2DSliceDataset([{"patient_id": "P01", "image": str(npz_path), "mask": str(npz_path)}], random_crop=False, augment=True)


def test_export_biomedparse_2d_format(tmp_path: Path):
    native_manifests = tmp_path / "native_bp" / "manifests"
    p_tr_ct, p_tr_m = _make_nifti_pair(tmp_path / "native_bp/c1", "LIDC-IDRI-0001", (0.7, 0.7, 2.0), (16, 48, 48), nodule_hu=-100.0)
    p_va_ct, p_va_m = _make_nifti_pair(tmp_path / "native_bp/c2", "LIDC-IDRI-0002", (0.7, 0.7, 2.0), (16, 48, 48), nodule_hu=-50.0)
    p_te_ct, p_te_m = _make_nifti_pair(tmp_path / "native_bp/c3", "LIDC-IDRI-0003", (0.7, 0.7, 2.0), (16, 48, 48), nodule_hu=0.0)

    _write_manifest(native_manifests / "train.csv", [
        {"patient_id": "LIDC-IDRI-0001", "series_uid": "1.2.3.45678901", "split": "train", "image": str(p_tr_ct), "mask": str(p_tr_m)},
    ])
    _write_manifest(native_manifests / "validation.csv", [
        {"patient_id": "LIDC-IDRI-0002", "series_uid": "1.2.3.45678902", "split": "validation", "image": str(p_va_ct), "mask": str(p_va_m)},
    ])
    _write_manifest(native_manifests / "test.csv", [
        {"patient_id": "LIDC-IDRI-0003", "series_uid": "1.2.3.45678903", "split": "test", "image": str(p_te_ct), "mask": str(p_te_m)},
    ])

    prep_2d_root = tmp_path / "prep_2d"
    prep2d.preprocess_cohort_2d(native_manifests, prep_2d_root, train_neg_pos_ratio=1.0, eval_neg_pos_ratio=1.0, workers=1)

    bp_root = tmp_path / "biomedparse_2d"
    summary = exp_bp2d.export_biomedparse_2d(prep_2d_root, bp_root)
    assert summary["status"] == "PASS"
    for split in ("train", "val", "test"):
        payload = json.loads((bp_root / f"{split}.json").read_text(encoding="utf-8"))
        assert payload["annotations"]
        ann = payload["annotations"][0]
        assert ann["file_name"].endswith("_CT_lung.png")
        assert ann["mask_file"].endswith("_CT_lung_lung+nodule.png")
        assert (bp_root / split / ann["file_name"]).is_file()
        assert (bp_root / f"{split}_mask" / ann["mask_file"]).is_file()
