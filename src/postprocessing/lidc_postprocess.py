"""Two-stage (2D slice -> 3D Z-continuity) denoising postprocessing for LIDC-IDRI predictions.

Design decisions implemented:
  - 1C: Two-stage filtering: 2D per-slice cleaning first, followed by 3D Z-continuity filtering
        across slices of the same SeriesInstanceUID (respecting exact slice_idx spacing).
  - 2B: Morphological hole filling only (`binary_fill_holes`); no opening/closing erosion/dilation.
  - 3C: Component-level filtering combining size (`area_px` / `volume_voxels` / `z_span`) with
        component probability confidence (`max_prob` and `mean_prob`).
  - 4A: No spatial border or lung-mask exclusion (preserves juxtapleural / near-border nodules).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.ndimage import binary_fill_holes, generate_binary_structure, label


@dataclass
class PostprocessConfig:
    """Configurable parameters for 2-stage 2D->3D denoising (tuned externally on validation only)."""

    # Binarization threshold
    threshold: float = 0.50

    # Stage 1 (2D slice-level) — Choice 2B + 3C
    fill_holes_2d: bool = True
    connectivity_2d: int = 2  # 1 = 4-connectivity, 2 = 8-connectivity
    min_area_2d: int = 10
    min_component_max_prob_2d: float = 0.65
    min_component_mean_prob_2d: float = 0.0

    # Stage 2 (3D series Z-continuity) — Choice 1C + 3C
    connectivity_3d: int = 3  # 1 = 6-conn, 2 = 18-conn, 3 = 26-conn
    min_z_slices: int = 2
    min_volume_3d: int = 20
    min_component_max_prob_3d: float = 0.70
    min_component_mean_prob_3d: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def clean_slice_2d(
    prob_2d: np.ndarray,
    cfg: PostprocessConfig,
) -> tuple[np.ndarray, dict[str, int]]:
    """Stage 1: Binarize, fill internal holes (2B), and filter 2D components by size + prob (3C).

    Does NOT apply opening/closing (preserves small nodule boundaries) and does NOT apply
    spatial border/lung-ROI filtering (4A).
    """
    if prob_2d.ndim != 2:
        raise ValueError(f"Expected 2D probability map, got shape {prob_2d.shape}")

    prob = prob_2d.astype(np.float32, copy=False)
    binary = prob >= float(cfg.threshold)
    if not binary.any():
        return np.zeros(prob.shape, dtype=np.uint8), {"raw_components": 0, "kept_components": 0}

    if cfg.fill_holes_2d:
        binary = binary_fill_holes(binary)

    struct2d = generate_binary_structure(2, int(cfg.connectivity_2d))
    labeled, n_comp = label(binary, structure=struct2d)
    if n_comp == 0:
        return np.zeros(prob.shape, dtype=np.uint8), {"raw_components": 0, "kept_components": 0}

    cleaned = np.zeros(prob.shape, dtype=np.uint8)
    kept = 0
    for comp_id in range(1, n_comp + 1):
        comp_mask = labeled == comp_id
        area_px = int(comp_mask.sum())
        if area_px < cfg.min_area_2d:
            continue
        comp_probs = prob[comp_mask]
        max_p = float(comp_probs.max())
        mean_p = float(comp_probs.mean())
        if max_p < cfg.min_component_max_prob_2d:
            continue
        if mean_p < cfg.min_component_mean_prob_2d:
            continue
        cleaned[comp_mask] = 1
        kept += 1

    return cleaned, {"raw_components": int(n_comp), "kept_components": kept}


def filter_series_3d(
    slice_probs_by_z: dict[int, np.ndarray],
    cfg: PostprocessConfig,
) -> tuple[dict[int, np.ndarray], list[dict[str, Any]]]:
    """Stage 1 + Stage 2: Clean each 2D slice, stack at true Z indices, and filter 3D components.

    Args:
        slice_probs_by_z: Mapping from integer ``slice_idx`` to 2D probability array ``(H, W)``.
            Missing ``slice_idx`` values between present slices are treated as empty (zeros) so
            non-adjacent slices never falsely merge into a single 3D component.
        cfg: Postprocessing parameters.

    Returns:
        (cleaned_masks_by_z, nodules_3d) where ``cleaned_masks_by_z`` has the same keys as
        ``slice_probs_by_z`` (uint8 0/1 arrays) and ``nodules_3d`` lists metadata for every
        retained 3D connected component.
    """
    if not slice_probs_by_z:
        return {}, []

    z_indices = sorted(int(z) for z in slice_probs_by_z.keys())
    sample_shape = next(iter(slice_probs_by_z.values())).shape
    h, w = sample_shape

    # Stage 1: Per-slice 2D cleaning
    stage1_masks: dict[int, np.ndarray] = {}
    any_foreground = False
    for z in z_indices:
        p = slice_probs_by_z[z]
        if p.shape != sample_shape:
            raise ValueError(f"Inconsistent slice shape at z={z}: {p.shape} != {sample_shape}")
        m2d, _ = clean_slice_2d(p, cfg)
        stage1_masks[z] = m2d
        if m2d.any():
            any_foreground = True

    if not any_foreground:
        return {z: np.zeros(sample_shape, dtype=np.uint8) for z in z_indices}, []

    # Build sparse-safe 3D stack indexed by true z offset so non-adjacent slices stay separated.
    nonempty_zs = [z for z in z_indices if stage1_masks[z].any()]
    z_min, z_max = nonempty_zs[0], nonempty_zs[-1]
    depth = z_max - z_min + 1

    vol_mask = np.zeros((depth, h, w), dtype=np.uint8)
    vol_prob = np.zeros((depth, h, w), dtype=np.float32)
    for z in nonempty_zs:
        zr = z - z_min
        vol_mask[zr] = stage1_masks[z]
        vol_prob[zr] = slice_probs_by_z[z].astype(np.float32, copy=False)

    # Stage 2: 3D connected-component filtering (1C + 3C)
    struct3d = generate_binary_structure(3, int(cfg.connectivity_3d))
    labeled_3d, n_comp_3d = label(vol_mask > 0, structure=struct3d)

    final_vol = np.zeros_like(vol_mask)
    nodules_3d: list[dict[str, Any]] = []

    for comp_id in range(1, n_comp_3d + 1):
        coords = np.argwhere(labeled_3d == comp_id)
        volume_voxels = int(len(coords))
        if volume_voxels < cfg.min_volume_3d:
            continue

        zs_rel = coords[:, 0]
        unique_z_count = int(np.unique(zs_rel).size)
        if unique_z_count < cfg.min_z_slices:
            continue

        comp_probs = vol_prob[coords[:, 0], coords[:, 1], coords[:, 2]]
        max_p = float(comp_probs.max())
        mean_p = float(comp_probs.mean())
        if max_p < cfg.min_component_max_prob_3d:
            continue
        if mean_p < cfg.min_component_mean_prob_3d:
            continue

        final_vol[coords[:, 0], coords[:, 1], coords[:, 2]] = 1
        z_start = int(zs_rel.min()) + z_min
        z_end = int(zs_rel.max()) + z_min
        centroid = coords.mean(axis=0)
        nodules_3d.append({
            "nodule_index": len(nodules_3d) + 1,
            "volume_voxels": volume_voxels,
            "z_span_slices": unique_z_count,
            "z_min": z_start,
            "z_max": z_end,
            "z_center": int(round(float(centroid[0]) + z_min)),
            "y_center": round(float(centroid[1]), 2),
            "x_center": round(float(centroid[2]), 2),
            "max_prob": round(max_p, 4),
            "mean_prob": round(mean_p, 4),
        })

    cleaned_by_z: dict[int, np.ndarray] = {}
    for z in z_indices:
        if z_min <= z <= z_max:
            cleaned_by_z[z] = final_vol[z - z_min].copy()
        else:
            cleaned_by_z[z] = np.zeros(sample_shape, dtype=np.uint8)
    return cleaned_by_z, nodules_3d
