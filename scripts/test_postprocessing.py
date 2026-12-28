"""Unit tests for 2-stage (2D -> 3D Z-continuity) LIDC postprocessing (choices 1C, 2B, 3C, 4A)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_postprocessing as rp  # noqa: E402
from src.postprocessing.lidc_postprocess import (  # noqa: E402
    PostprocessConfig,
    clean_slice_2d,
    filter_series_3d,
)


def test_choice_2b_fill_holes_without_dilating_outer_boundary():
    prob = np.zeros((32, 32), dtype=np.float32)
    # 7x7 ring with a 3x3 hole inside
    prob[10:17, 10:17] = 0.85
    prob[12:15, 12:15] = 0.10
    cfg = PostprocessConfig(
        threshold=0.5, fill_holes_2d=True, min_area_2d=5,
        min_component_max_prob_2d=0.5, min_component_mean_prob_2d=0.0,
    )
    mask, _ = clean_slice_2d(prob, cfg)
    # Hole is filled (total 7*7 = 49 px) and outer boundary is NOT expanded
    assert int(mask.sum()) == 49
    assert int(mask[12:15, 12:15].sum()) == 9
    assert int(mask[9, :].sum()) == 0 and int(mask[17, :].sum()) == 0


def test_choice_3c_filters_2d_components_by_size_and_prob_confidence():
    prob = np.zeros((64, 64), dtype=np.float32)
    # Component 1: large enough (16 px) and high confidence (0.90) -> KEEP
    prob[5:9, 5:9] = 0.90
    # Component 2: too small (4 px) even though high confidence -> REMOVE
    prob[20:22, 20:22] = 0.95
    # Component 3: large enough (25 px) but weak peak prob (0.58 < 0.70) -> REMOVE
    prob[40:45, 40:45] = 0.58

    cfg = PostprocessConfig(
        threshold=0.5, fill_holes_2d=False, min_area_2d=10,
        min_component_max_prob_2d=0.70, min_component_mean_prob_2d=0.55,
    )
    mask, stats = clean_slice_2d(prob, cfg)
    assert stats == {"raw_components": 3, "kept_components": 1}
    assert int(mask[5:9, 5:9].sum()) == 16
    assert int(mask[20:22, 20:22].sum()) == 0
    assert int(mask[40:45, 40:45].sum()) == 0


def test_choice_1c_3d_z_continuity_removes_single_slice_fp_and_respects_z_gaps():
    # Slice 10 & 11: true 3D nodule spanning 2 adjacent slices (32 voxels total) -> KEEP
    # Slice 20: isolated single-slice FP (16 voxels, z_span=1) -> REMOVE
    # Slice 30 & 35: two single-slice FPs separated by a 5-slice Z gap -> MUST NOT MERGE -> REMOVE BOTH
    def blank():
        return np.zeros((32, 32), dtype=np.float32)

    s10, s11, s20, s30, s35 = blank(), blank(), blank(), blank(), blank()
    s10[8:12, 8:12] = 0.88
    s11[8:12, 8:12] = 0.86
    s20[20:24, 20:24] = 0.90
    s30[14:18, 14:18] = 0.90
    s35[14:18, 14:18] = 0.90

    cfg = PostprocessConfig(
        threshold=0.5, fill_holes_2d=True,
        min_area_2d=10, min_component_max_prob_2d=0.65, min_component_mean_prob_2d=0.0,
        min_z_slices=2, min_volume_3d=20, min_component_max_prob_3d=0.70, min_component_mean_prob_3d=0.0,
    )
    cleaned, nodules = filter_series_3d({10: s10, 11: s11, 20: s20, 30: s30, 35: s35}, cfg)
    assert len(nodules) == 1
    assert nodules[0]["z_min"] == 10 and nodules[0]["z_max"] == 11 and nodules[0]["z_span_slices"] == 2
    assert int(cleaned[10].sum()) == 16 and int(cleaned[11].sum()) == 16
    assert int(cleaned[20].sum()) == 0
    assert int(cleaned[30].sum()) == 0 and int(cleaned[35].sum()) == 0


def test_choice_4a_preserves_juxtapleural_border_touching_nodule():
    # Nodule touching row 0 & col 0 (border of 256x256) must NOT be removed under choice 4A
    s1 = np.zeros((32, 32), dtype=np.float32)
    s2 = np.zeros((32, 32), dtype=np.float32)
    s1[0:4, 0:4] = 0.92
    s2[0:4, 0:4] = 0.91
    cfg = PostprocessConfig(
        threshold=0.5, min_area_2d=10, min_component_max_prob_2d=0.65,
        min_z_slices=2, min_volume_3d=20, min_component_max_prob_3d=0.70,
    )
    cleaned, nodules = filter_series_3d({5: s1, 6: s2}, cfg)
    assert len(nodules) == 1
    assert int(cleaned[5].sum()) == 16 and int(cleaned[6].sum()) == 16


def test_run_postprocessing_end_to_end_counts_unsaved_tn_slices(tmp_path: Path):
    pred_dir = tmp_path / "exported_predictions"
    prob_dir = pred_dir / "prob_maps" / "validation"
    prob_dir.mkdir(parents=True)

    uid = "1.3.6.1.4.1.14519.5.2.1.6279.6001.12345678"
    # Slice 10 & 11: TP nodule; Slice 20: single-slice FP; Slices 1..5: 5 unsaved TN slices
    for z, gt_val, prob_val in ((10, 1, 0.85), (11, 1, 0.85), (20, 0, 0.80)):
        prob = np.zeros((32, 32), dtype=np.float16)
        gt = np.zeros((32, 32), dtype=np.uint8)
        prob[10:14, 10:14] = prob_val
        if gt_val:
            gt[10:14, 10:14] = 1
        np.savez_compressed(prob_dir / f"LIDC-IDRI-0001_12345678_s{z:04d}.npz", prob=prob, mask=gt)

    rows = [
        {"patient_id": "LIDC-IDRI-0001", "series_uid": uid, "slice_idx": z, "saved_prob_npz": True}
        for z in (10, 11, 20)
    ] + [
        {"patient_id": "LIDC-IDRI-0001", "series_uid": uid, "slice_idx": z, "saved_prob_npz": False}
        for z in range(1, 6)
    ]
    pd.DataFrame(rows).to_csv(pred_dir / "validation_predictions.csv", index=False)

    cfg = PostprocessConfig(
        threshold=0.5, min_area_2d=10, min_component_max_prob_2d=0.65,
        min_z_slices=2, min_volume_3d=20, min_component_max_prob_3d=0.70,
    )
    out_dir = tmp_path / "post_out"
    summary = rp.run_split_postprocessing(pred_dir, "validation", cfg, out_dir, max_overlays_per_category=0)
    assert summary["total_slices"] == 8
    assert summary["baseline"]["slice_confusion"] == {"TP": 2, "FP": 1, "FN": 0, "TN": 5}
    assert summary["postprocessed"]["slice_confusion"] == {"TP": 2, "FP": 0, "FN": 0, "TN": 6}
    assert summary["delta"]["fp_slices_removed"] == 1
    assert summary["detected_nodules_3d"] == 1
