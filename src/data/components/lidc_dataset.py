"""Geometry-aware 3D NIfTI & 2D slice datasets with nnU-Net CT normalization and augmentation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import affine_transform
import SimpleITK as sitk
import torch
from torch.utils.data import Dataset


def read_pair_manifest(path: str | Path) -> list[dict[str, str]]:
    """Read a CSV with ``image`` and ``mask`` file path columns."""
    manifest = Path(path).resolve()
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or not {"image", "mask"}.issubset(rows[0]):
        raise ValueError(f"{manifest} must contain non-empty image and mask columns")

    for row in rows:
        for key in ("image", "mask"):
            value = Path(row[key])
            row[key] = str(value if value.is_absolute() else manifest.parent / value)
        for key in ("image", "mask"):
            if not Path(row[key]).is_file():
                raise FileNotFoundError(f"{key} file from {manifest} does not exist: {row[key]}")
    return rows


def load_normalization_stats(source: str | Path | dict[str, Any] | None) -> dict[str, Any] | None:
    """Load nnU-Net CT intensity normalization parameters from a dict or JSON file."""
    if source is None:
        return None
    if isinstance(source, dict):
        stats = dict(source)
    else:
        path = Path(source)
        stats = json.loads(path.read_text(encoding="utf-8"))
    required = {"clip_min_hu", "clip_max_hu", "mean_hu", "std_hu"}
    if not required.issubset(stats):
        missing = sorted(required - set(stats))
        raise ValueError(f"normalization stats missing required keys: {missing}")
    if float(stats["std_hu"]) <= 0:
        raise ValueError("normalization std_hu must be positive")
    return stats


def normalize_ct_hu(ct: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    """Apply train-fitted nnU-Net CT clipping and Z-score normalization."""
    lo = float(stats["clip_min_hu"])
    hi = float(stats["clip_max_hu"])
    mean = float(stats["mean_hu"])
    std = float(stats["std_hu"])
    clipped = np.clip(ct.astype(np.float32, copy=False), lo, hi)
    return ((clipped - mean) / std).astype(np.float32, copy=False)


def _apply_intensity_augmentations(
    ct_out: np.ndarray,
    rng: np.random.Generator,
    cfg: dict[str, Any],
) -> np.ndarray:
    """Apply CT-only Gaussian noise and brightness/contrast perturbations."""
    p_noise = float(cfg.get("p_noise", 0.15))
    noise_std = float(cfg.get("noise_std", 0.05))
    p_intensity = float(cfg.get("p_intensity", 0.2))
    contrast_range = tuple(float(v) for v in cfg.get("contrast_range", (0.9, 1.1)))
    brightness_std = float(cfg.get("brightness_std", 0.05))

    if p_noise > 0 and rng.random() < p_noise:
        sigma = float(rng.uniform(0.0, noise_std))
        if sigma > 0:
            ct_out = ct_out + rng.normal(0.0, sigma, size=ct_out.shape).astype(np.float32)

    if p_intensity > 0 and rng.random() < p_intensity:
        factor = float(rng.uniform(contrast_range[0], contrast_range[1]))
        shift = float(rng.normal(0.0, brightness_std))
        ct_out = ct_out * factor + shift

    return ct_out


def _random_affine_3d(
    ct: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    max_angle_deg: float = 15.0,
    scale_range: tuple[float, float] = (0.9, 1.1),
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a small 3D rotation + isotropic scale around patch center (linear CT, nearest mask)."""
    angles_rad = np.deg2rad(rng.uniform(-max_angle_deg, max_angle_deg, size=3))
    scale = float(rng.uniform(scale_range[0], scale_range[1]))

    cz, sz = np.cos(angles_rad[0]), np.sin(angles_rad[0])
    cy, sy = np.cos(angles_rad[1]), np.sin(angles_rad[1])
    cx, sx = np.cos(angles_rad[2]), np.sin(angles_rad[2])

    rz = np.array([[1.0, 0.0, 0.0], [0.0, cz, -sz], [0.0, sz, cz]], dtype=np.float64)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rx = np.array([[cx, -sx, 0.0], [sx, cx, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Inverse mapping matrix for scipy.ndimage.affine_transform
    matrix = (rz @ ry @ rx) / scale
    center = (np.array(ct.shape, dtype=np.float64) - 1.0) / 2.0
    offset = center - matrix @ center

    ct_fill = float(ct.min())
    ct_aug = affine_transform(ct, matrix, offset=offset, order=1, mode="constant", cval=ct_fill)
    mask_aug = affine_transform(mask, matrix, offset=offset, order=0, mode="constant", cval=0)
    return ct_aug.astype(np.float32, copy=False), (mask_aug > 0).astype(np.uint8, copy=False)


def _random_affine_2d(
    ct: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    max_angle_deg: float = 15.0,
    scale_range: tuple[float, float] = (0.9, 1.1),
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a small 2D rotation + isotropic scale around patch center (linear CT, nearest mask)."""
    angle_rad = float(np.deg2rad(rng.uniform(-max_angle_deg, max_angle_deg)))
    scale = float(rng.uniform(scale_range[0], scale_range[1]))
    c, s = np.cos(angle_rad), np.sin(angle_rad)

    matrix = np.array([[c, -s], [s, c]], dtype=np.float64) / scale
    center = (np.array(ct.shape, dtype=np.float64) - 1.0) / 2.0
    offset = center - matrix @ center

    ct_fill = float(ct.min())
    ct_aug = affine_transform(ct, matrix, offset=offset, order=1, mode="constant", cval=ct_fill)
    mask_aug = affine_transform(mask, matrix, offset=offset, order=0, mode="constant", cval=0)
    return ct_aug.astype(np.float32, copy=False), (mask_aug > 0).astype(np.uint8, copy=False)


def apply_3d_train_augmentations(
    ct: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    cfg: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply balanced online 3D augmentations to a training CT/mask patch pair.

    Spatial transforms are applied identically to CT (linear) and mask (nearest);
    intensity transforms are applied to CT only.
    """
    cfg = cfg or {}
    p_flip = float(cfg.get("p_flip", 0.5))
    p_rot90 = float(cfg.get("p_rot90", 0.5))
    p_affine = float(cfg.get("p_affine", 0.3))
    max_angle_deg = float(cfg.get("max_angle_deg", 15.0))
    scale_range = tuple(float(v) for v in cfg.get("scale_range", (0.9, 1.1)))

    ct_out = ct.astype(np.float32, copy=True)
    mask_out = mask.astype(np.uint8, copy=True)

    # 1. Random flips along Z, Y, X
    for axis in (0, 1, 2):
        if rng.random() < p_flip:
            ct_out = np.flip(ct_out, axis=axis)
            mask_out = np.flip(mask_out, axis=axis)

    # 2. Random 90-degree rotation in the axial (Y, X) plane
    if rng.random() < p_rot90:
        k = int(rng.integers(1, 4))
        ct_out = np.rot90(ct_out, k=k, axes=(1, 2))
        mask_out = np.rot90(mask_out, k=k, axes=(1, 2))

    # Ensure contiguous arrays before affine / tensor conversion
    ct_out = np.ascontiguousarray(ct_out)
    mask_out = np.ascontiguousarray(mask_out)

    # 3. Random small 3D rotation and scale
    if p_affine > 0 and rng.random() < p_affine:
        ct_out, mask_out = _random_affine_3d(
            ct_out, mask_out, rng, max_angle_deg=max_angle_deg, scale_range=scale_range
        )

    # 4-5. Random Gaussian noise + brightness/contrast (CT only)
    ct_out = _apply_intensity_augmentations(ct_out, rng, cfg)
    return np.ascontiguousarray(ct_out, dtype=np.float32), np.ascontiguousarray(mask_out, dtype=np.uint8)


def apply_2d_train_augmentations(
    ct: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    cfg: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply balanced online 2D augmentations to a training CT/mask slice pair.

    Spatial transforms are applied identically to CT (linear) and mask (nearest);
    intensity transforms are applied to CT only.
    """
    cfg = cfg or {}
    p_flip = float(cfg.get("p_flip", 0.5))
    p_rot90 = float(cfg.get("p_rot90", 0.5))
    p_affine = float(cfg.get("p_affine", 0.3))
    max_angle_deg = float(cfg.get("max_angle_deg", 15.0))
    scale_range = tuple(float(v) for v in cfg.get("scale_range", (0.9, 1.1)))

    ct_out = ct.astype(np.float32, copy=True)
    mask_out = mask.astype(np.uint8, copy=True)

    # 1. Random flips along Y, X
    for axis in (0, 1):
        if rng.random() < p_flip:
            ct_out = np.flip(ct_out, axis=axis)
            mask_out = np.flip(mask_out, axis=axis)

    # 2. Random 90-degree rotation in-plane (Y, X)
    if rng.random() < p_rot90:
        k = int(rng.integers(1, 4))
        ct_out = np.rot90(ct_out, k=k, axes=(0, 1))
        mask_out = np.rot90(mask_out, k=k, axes=(0, 1))

    ct_out = np.ascontiguousarray(ct_out)
    mask_out = np.ascontiguousarray(mask_out)

    # 3. Random small 2D rotation and scale
    if p_affine > 0 and rng.random() < p_affine:
        ct_out, mask_out = _random_affine_2d(
            ct_out, mask_out, rng, max_angle_deg=max_angle_deg, scale_range=scale_range
        )

    # 4-5. Random Gaussian noise + brightness/contrast (CT only)
    ct_out = _apply_intensity_augmentations(ct_out, rng, cfg)
    return np.ascontiguousarray(ct_out, dtype=np.float32), np.ascontiguousarray(mask_out, dtype=np.uint8)


def crop_or_pad_nd(
    array: np.ndarray,
    target_shape: tuple[int, ...],
    rng: np.random.Generator,
    *,
    random_crop: bool,
    center: tuple[int, ...] | None = None,
    pad_value: float = 0.0,
    starts_override: tuple[int, ...] | None = None,
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Crop or pad an N-D array to `target_shape`, optionally centered at `center`."""
    source = array.shape
    if starts_override is not None:
        starts = list(starts_override)
    else:
        starts = []
        for axis, (actual, wanted) in enumerate(zip(source, target_shape)):
            if actual > wanted and center is not None:
                start = max(0, min(center[axis] - wanted // 2, actual - wanted))
            elif actual > wanted:
                maximum = actual - wanted
                start = int(rng.integers(0, maximum + 1)) if random_crop else maximum // 2
            else:
                start = -((wanted - actual) // 2)
            starts.append(start)

    output = np.full(target_shape, pad_value, dtype=array.dtype)
    source_slices = []
    output_slices = []
    for actual, wanted, start in zip(source, target_shape, starts):
        src_start = max(start, 0)
        src_stop = min(start + wanted, actual)
        dst_start = max(-start, 0)
        dst_stop = dst_start + max(src_stop - src_start, 0)
        source_slices.append(slice(src_start, src_stop))
        output_slices.append(slice(dst_start, dst_stop))
    output[tuple(output_slices)] = array[tuple(source_slices)]
    return output, tuple(starts)


def _sample_foreground_center(
    mask: np.ndarray,
    patch_size: tuple[int, ...],
    rng: np.random.Generator,
    *,
    random_crop: bool,
    foreground_prob: float,
) -> tuple[int, ...] | None:
    """Pick a foreground-centered crop coordinate (with +/-25% jitter during train) or None."""
    use_foreground = bool(np.any(mask)) and ((not random_crop) or (rng.random() < foreground_prob))
    if not use_foreground:
        return None
    positives = np.argwhere(mask > 0)
    if random_crop:
        selected = positives[int(rng.integers(0, len(positives)))]
        jitter = [int(rng.integers(-p // 4, p // 4 + 1)) for p in patch_size]
        return tuple(max(0, min(int(selected[a]) + jitter[a], mask.shape[a] - 1)) for a in range(mask.ndim))
    return tuple(int(round(v)) for v in positives.mean(axis=0))


def _normalized_pad_value(normalization: dict[str, Any] | None) -> float:
    if normalization is None:
        return 0.0
    return float(
        (float(normalization["clip_min_hu"]) - float(normalization["mean_hu"]))
        / float(normalization["std_hu"])
    )


class LIDCNiftiDataset(Dataset[dict[str, Any]]):
    """Load aligned 3D CT/mask pairs as ``[1, D, H, W]`` tensors.

    Supports:
    - Train-fitted nnU-Net CT intensity normalization (clip + Z-score).
    - Balanced foreground/random patch sampling (e.g. 67% foreground / 33% random for train).
    - Online 3D data augmentation (train only; strictly disabled on validation/test).
    - Two evaluation modes: fixed ``patch`` (128^3 centered on foreground) or ``full_volume``
      (for full-scan sliding-window inference).
    """

    def __init__(
        self,
        records: list[dict[str, str]],
        patch_size: tuple[int, int, int] = (128, 128, 128),
        random_crop: bool = False,
        foreground_prob: float = 1.0,
        normalization: str | Path | dict[str, Any] | None = None,
        augment: bool = False,
        augmentation_cfg: dict[str, Any] | None = None,
        eval_mode: str = "patch",
        seed: int | None = None,
    ) -> None:
        self.records = records
        self.patch_size = tuple(int(v) for v in patch_size)
        self.random_crop = bool(random_crop)
        self.foreground_prob = float(foreground_prob)
        self.normalization = load_normalization_stats(normalization)
        self.augment = bool(augment)
        self.augmentation_cfg = dict(augmentation_cfg or {})
        self.eval_mode = str(eval_mode)
        self._rng = np.random.default_rng(seed)

        if len(self.patch_size) != 3 or any(v <= 0 for v in self.patch_size):
            raise ValueError("patch_size must contain three positive D,H,W values")
        if not (0.0 <= self.foreground_prob <= 1.0):
            raise ValueError("foreground_prob must lie in [0.0, 1.0]")
        if self.eval_mode not in ("patch", "full_volume"):
            raise ValueError(f"unsupported eval_mode: {self.eval_mode}")
        if self.augment and not self.random_crop:
            raise ValueError("online augmentation may only be enabled for training (random_crop=True)")
        if not records:
            raise ValueError("dataset requires at least one image/mask pair")

    def __len__(self) -> int:
        return len(self.records)

    def _crop_pad(
        self,
        array: np.ndarray,
        center_zyx: tuple[int, int, int] | None = None,
        pad_value: float = 0.0,
        starts_override: tuple[int, int, int] | None = None,
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        return crop_or_pad_nd(
            array,
            self.patch_size,
            self._rng,
            random_crop=self.random_crop,
            center=center_zyx,
            pad_value=pad_value,
            starts_override=starts_override,
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        ct_image = sitk.ReadImage(record["image"])
        mask_image = sitk.ReadImage(record["mask"])
        if ct_image.GetDimension() != 3 or mask_image.GetDimension() != 3:
            raise ValueError(f"sample {index}: CT and mask must both be 3D")
        if ct_image.GetSize() != mask_image.GetSize():
            raise ValueError(f"sample {index}: CT/mask size mismatch")
        if not np.allclose(ct_image.GetSpacing(), mask_image.GetSpacing(), atol=1e-5):
            raise ValueError(f"sample {index}: CT/mask spacing mismatch")
        if not np.allclose(ct_image.GetOrigin(), mask_image.GetOrigin(), atol=1e-4):
            raise ValueError(f"sample {index}: CT/mask origin mismatch")
        if not np.allclose(ct_image.GetDirection(), mask_image.GetDirection(), atol=1e-5):
            raise ValueError(f"sample {index}: CT/mask direction mismatch")

        ct = sitk.GetArrayFromImage(ct_image).astype(np.float32, copy=False)
        mask = sitk.GetArrayFromImage(mask_image)
        if mask.dtype.kind not in "iu":
            raise TypeError(f"sample {index}: mask must be an integer label map, got {mask.dtype}")
        if mask.size and (int(mask.min()) < 0 or int(mask.max()) > 255):
            raise ValueError(f"sample {index}: mask labels must fit the configured uint8 dtype")
        if not np.isfinite(ct).all():
            raise ValueError(f"sample {index}: CT contains non-finite values")

        if self.normalization is not None:
            ct = normalize_ct_hu(ct, self.normalization)
        ct_pad_value = _normalized_pad_value(self.normalization)

        # Full-volume evaluation mode (validation/test sliding-window inference)
        if not self.random_crop and self.eval_mode == "full_volume":
            return {
                "image": torch.from_numpy(np.ascontiguousarray(ct[None, ...], dtype=np.float32)),
                "mask": torch.from_numpy(np.ascontiguousarray(mask.astype(np.uint8, copy=False)[None, ...])),
                "spacing_xyz": torch.tensor(ct_image.GetSpacing(), dtype=torch.float64),
                "origin_xyz": torch.tensor(ct_image.GetOrigin(), dtype=torch.float64),
                "direction": torch.tensor(ct_image.GetDirection(), dtype=torch.float64).reshape(3, 3),
                "patient_id": record.get("patient_id", Path(record["image"]).name),
                "series_uid": record.get("series_uid", ""),
            }

        center_zyx = _sample_foreground_center(
            mask,
            self.patch_size,
            self._rng,
            random_crop=self.random_crop,
            foreground_prob=self.foreground_prob,
        )

        ct_patch, starts_zyx = self._crop_pad(ct, center_zyx, pad_value=ct_pad_value)
        mask_patch, mask_starts_zyx = self._crop_pad(
            mask.astype(np.uint8, copy=False), center_zyx, pad_value=0, starts_override=starts_zyx
        )
        if starts_zyx != mask_starts_zyx or ct_patch.shape != mask_patch.shape:
            raise RuntimeError(f"sample {index}: CT and mask patch transform diverged")

        if self.augment:
            ct_patch, mask_patch = apply_3d_train_augmentations(
                ct_patch, mask_patch, self._rng, self.augmentation_cfg
            )

        # SimpleITK index order is x,y,z; NumPy arrays are z,y,x.
        starts_xyz = tuple(reversed(starts_zyx))
        patch_origin = ct_image.TransformIndexToPhysicalPoint(starts_xyz)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(ct_patch[None, ...], dtype=np.float32)),
            "mask": torch.from_numpy(np.ascontiguousarray(mask_patch.astype(np.uint8, copy=False)[None, ...])),
            "spacing_xyz": torch.tensor(ct_image.GetSpacing(), dtype=torch.float64),
            "origin_xyz": torch.tensor(patch_origin, dtype=torch.float64),
            "direction": torch.tensor(ct_image.GetDirection(), dtype=torch.float64).reshape(3, 3),
            "patient_id": record.get("patient_id", Path(record["image"]).name),
            "series_uid": record.get("series_uid", ""),
        }


def _load_2d_slice_pair(record: dict[str, str], index: int) -> tuple[np.ndarray, np.ndarray]:
    """Load a 2D CT/mask pair from a compressed `.npz` or a pair of `.npy` files."""
    img_path = Path(record["image"])
    mask_path = Path(record["mask"])
    if img_path.suffix == ".npz":
        with np.load(img_path, allow_pickle=False) as data:
            if "image" not in data or "mask" not in data:
                raise ValueError(f"sample {index}: {img_path} must contain 'image' and 'mask' arrays")
            ct = np.asarray(data["image"], dtype=np.float32)
            mask = np.asarray(data["mask"])
    elif img_path.suffix == ".npy" and mask_path.suffix == ".npy":
        ct = np.load(img_path, allow_pickle=False).astype(np.float32, copy=False)
        mask = np.load(mask_path, allow_pickle=False)
    else:
        raise ValueError(f"sample {index}: unsupported 2D slice format ({img_path.suffix}, {mask_path.suffix})")
    return ct, mask


class LIDC2DSliceDataset(Dataset[dict[str, Any]]):
    """Load pre-sliced 2D axial CT/mask pairs as ``[1, H, W]`` tensors.

    Supports:
    - `.npz` (single compressed file with `image` & `mask`) and `.npy` pairs.
    - Train-fitted nnU-Net CT intensity normalization (clip + Z-score).
    - Foreground-centered or random 2D patch cropping/padding (e.g. 256x256).
    - Online 2D data augmentation (train only; strictly disabled on validation/test).
    - Evaluation modes: ``patch`` (fixed 2D patch size) or ``full_slice`` (full 2D slice).
    """

    def __init__(
        self,
        records: list[dict[str, str]],
        patch_size: tuple[int, int] = (256, 256),
        random_crop: bool = False,
        foreground_prob: float = 0.67,
        normalization: str | Path | dict[str, Any] | None = None,
        augment: bool = False,
        augmentation_cfg: dict[str, Any] | None = None,
        eval_mode: str = "patch",
        seed: int | None = None,
    ) -> None:
        self.records = records
        self.patch_size = tuple(int(v) for v in patch_size)
        self.random_crop = bool(random_crop)
        self.foreground_prob = float(foreground_prob)
        self.normalization = load_normalization_stats(normalization)
        self.augment = bool(augment)
        self.augmentation_cfg = dict(augmentation_cfg or {})
        self.eval_mode = str(eval_mode)
        self._rng = np.random.default_rng(seed)

        if len(self.patch_size) != 2 or any(v <= 0 for v in self.patch_size):
            raise ValueError("patch_size must contain two positive H,W values for 2D")
        if not (0.0 <= self.foreground_prob <= 1.0):
            raise ValueError("foreground_prob must lie in [0.0, 1.0]")
        if self.eval_mode not in ("patch", "full_slice"):
            raise ValueError(f"unsupported 2D eval_mode: {self.eval_mode}")
        if self.augment and not self.random_crop:
            raise ValueError("online augmentation may only be enabled for training (random_crop=True)")
        if not records:
            raise ValueError("dataset requires at least one 2D image/mask pair")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        ct, mask = _load_2d_slice_pair(record, index)

        if ct.ndim != 2 or mask.ndim != 2:
            raise ValueError(f"sample {index}: CT and mask must both be 2D, got {ct.shape} / {mask.shape}")
        if ct.shape != mask.shape:
            raise ValueError(f"sample {index}: 2D CT/mask shape mismatch ({ct.shape} vs {mask.shape})")
        if mask.dtype.kind not in "iu":
            raise TypeError(f"sample {index}: mask must be an integer label map, got {mask.dtype}")
        if mask.size and (int(mask.min()) < 0 or int(mask.max()) > 255):
            raise ValueError(f"sample {index}: mask labels must fit uint8")
        if not np.isfinite(ct).all():
            raise ValueError(f"sample {index}: CT contains non-finite values")

        if self.normalization is not None:
            ct = normalize_ct_hu(ct, self.normalization)
        ct_pad_value = _normalized_pad_value(self.normalization)

        spacing_raw = record.get("spacing_xy_mm")
        spacing_xy = json.loads(spacing_raw) if spacing_raw else [1.0, 1.0]
        slice_idx = int(record["slice_idx"]) if record.get("slice_idx", "") != "" else -1

        if not self.random_crop and self.eval_mode == "full_slice":
            return {
                "image": torch.from_numpy(np.ascontiguousarray(ct[None, ...], dtype=np.float32)),
                "mask": torch.from_numpy(np.ascontiguousarray(mask.astype(np.uint8, copy=False)[None, ...])),
                "spacing_xy": torch.tensor(spacing_xy, dtype=torch.float64),
                "patient_id": record.get("patient_id", Path(record["image"]).name),
                "series_uid": record.get("series_uid", ""),
                "slice_idx": slice_idx,
            }

        center_yx = _sample_foreground_center(
            mask,
            self.patch_size,
            self._rng,
            random_crop=self.random_crop,
            foreground_prob=self.foreground_prob,
        )
        ct_patch, starts_yx = crop_or_pad_nd(
            ct,
            self.patch_size,
            self._rng,
            random_crop=self.random_crop,
            center=center_yx,
            pad_value=ct_pad_value,
        )
        mask_patch, mask_starts_yx = crop_or_pad_nd(
            mask.astype(np.uint8, copy=False),
            self.patch_size,
            self._rng,
            random_crop=self.random_crop,
            center=center_yx,
            pad_value=0,
            starts_override=starts_yx,
        )
        if starts_yx != mask_starts_yx or ct_patch.shape != mask_patch.shape:
            raise RuntimeError(f"sample {index}: CT and mask 2D patch transform diverged")

        if self.augment:
            ct_patch, mask_patch = apply_2d_train_augmentations(
                ct_patch, mask_patch, self._rng, self.augmentation_cfg
            )

        return {
            "image": torch.from_numpy(np.ascontiguousarray(ct_patch[None, ...], dtype=np.float32)),
            "mask": torch.from_numpy(np.ascontiguousarray(mask_patch.astype(np.uint8, copy=False)[None, ...])),
            "spacing_xy": torch.tensor(spacing_xy, dtype=torch.float64),
            "patient_id": record.get("patient_id", Path(record["image"]).name),
            "series_uid": record.get("series_uid", ""),
            "slice_idx": slice_idx,
        }
