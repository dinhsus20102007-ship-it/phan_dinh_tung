"""Export 2D LIDC slices (`export_preprocessed_2d`) to Microsoft BiomedParse 2D dataset format.

BiomedParseDataset2D (`src/datasets/biomedparse_dataset_2D.py` in microsoft/BiomedParse)
expects 8-bit grayscale/RGB PNG images and 0/255 binary PNG masks organized as:
  <output_root>/
    train.json
    train/<id>_CT_lung.png
    train_mask/<id>_CT_lung_lung+nodule.png
    val.json      (mapped from validation.csv)
    val/...
    val_mask/...
    test.json     (mapped from test.csv)
    test/...
    test_mask/...

HU values from `.npz`/`.npy` slices are windowed (default lung window: [-1000, 400] HU)
and scaled linearly to uint8 [0, 255].
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPTS = (
    "lung nodule in lung CT",
    "pulmonary nodule in chest CT",
    "lung nodule",
)


def _read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _load_slice(row: dict[str, str], manifest_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    img_path = Path(row["image"])
    mask_path = Path(row["mask"])
    if not img_path.is_absolute():
        img_path = (manifest_dir / img_path).resolve()
    if not mask_path.is_absolute():
        mask_path = (manifest_dir / mask_path).resolve()

    if img_path.suffix == ".npz":
        with np.load(img_path, allow_pickle=False) as data:
            ct = np.asarray(data["image"], dtype=np.float32)
            mask = np.asarray(data["mask"], dtype=np.uint8)
    else:
        ct = np.load(img_path, allow_pickle=False).astype(np.float32, copy=False)
        mask = np.load(mask_path, allow_pickle=False).astype(np.uint8, copy=False)
    return ct, mask


def hu_to_uint8(ct_hu: np.ndarray, hu_min: float = -1000.0, hu_max: float = 400.0) -> np.ndarray:
    """Apply CT windowing [hu_min, hu_max] and linearly map to uint8 [0, 255]."""
    if hu_max <= hu_min:
        raise ValueError(f"hu_max ({hu_max}) must be greater than hu_min ({hu_min})")
    clipped = np.clip(ct_hu.astype(np.float32, copy=False), hu_min, hu_max)
    scaled = (clipped - hu_min) / (hu_max - hu_min) * 255.0
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def export_biomedparse_2d(
    preprocessed_2d_root: Path,
    output_root: Path,
    *,
    hu_min: float = -1000.0,
    hu_max: float = 400.0,
    prompts: tuple[str, ...] = DEFAULT_PROMPTS,
    only_positive: bool = False,
    max_slices_per_split: int | None = None,
) -> dict[str, Any]:
    """Convert `export_preprocessed_2d` splits into BiomedParse 2D PNG + JSON dataset."""
    manifest_dir = preprocessed_2d_root / "manifests"
    if not manifest_dir.is_dir():
        raise FileNotFoundError(f"missing 2D manifests directory: {manifest_dir}")

    split_map = {
        "train": "train",
        "validation": "val",
        "test": "test",
    }
    output_root.mkdir(parents=True, exist_ok=True)
    summary_splits: dict[str, Any] = {}

    for src_split, dst_split in split_map.items():
        csv_path = manifest_dir / f"{src_split}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"missing 2D split manifest: {csv_path}")
        rows = _read_manifest(csv_path)
        if only_positive:
            rows = [r for r in rows if int(r.get("has_foreground", 0)) > 0]
        if max_slices_per_split is not None and max_slices_per_split > 0:
            rows = rows[:max_slices_per_split]

        img_dir = output_root / dst_split
        mask_dir = output_root / f"{dst_split}_mask"
        img_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        images_json: list[dict[str, Any]] = []
        annotations_json: list[dict[str, Any]] = []
        pos_count = 0

        for idx, row in enumerate(rows):
            ct, mask = _load_slice(row, manifest_dir)
            ct_u8 = hu_to_uint8(ct, hu_min=hu_min, hu_max=hu_max)
            mask_u8 = ((mask > 0).astype(np.uint8) * 255)
            if mask_u8.any():
                pos_count += 1

            series_tail = row["series_uid"][-8:]
            slice_idx = int(row["slice_idx"])
            # BiomedParseDataset2D parses [IMAGE]_[MODALITY]_[SITE]_[TARGET].png via rsplit("_", 3).
            stem = f"{row['patient_id']}-{series_tail}-s{slice_idx:04d}".replace("_", "-")
            img_name = f"{stem}_CT_lung.png"
            mask_name = f"{stem}_CT_lung_lung+nodule.png"

            Image.fromarray(ct_u8, mode="L").save(img_dir / img_name)
            Image.fromarray(mask_u8, mode="L").save(mask_dir / mask_name)

            images_json.append({"id": idx, "file_name": img_name})
            annotations_json.append({
                "image_id": idx,
                "file_name": img_name,
                "mask_file": mask_name,
                "sentences": [{"raw": p} for p in prompts],
            })

        payload = {"images": images_json, "annotations": annotations_json}
        (output_root / f"{dst_split}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        summary_splits[dst_split] = {
            "total_slices": len(rows),
            "positive_slices": pos_count,
            "negative_slices": len(rows) - pos_count,
        }

    summary = {
        "status": "PASS",
        "format": "BiomedParseDataset2D",
        "hu_window": [hu_min, hu_max],
        "prompts": list(prompts),
        "only_positive": bool(only_positive),
        "splits": summary_splits,
    }
    (output_root / "biomedparse_export_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-2d-root",
        type=Path,
        default=ROOT / "data/processed/lidc_full/export_preprocessed_2d",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "data/processed/lidc_full/biomedparse_2d",
    )
    parser.add_argument("--hu-min", type=float, default=-1000.0)
    parser.add_argument("--hu-max", type=float, default=400.0)
    parser.add_argument("--only-positive", action="store_true")
    parser.add_argument("--max-slices-per-split", type=int, default=None)
    args = parser.parse_args()

    in_dir = args.input_2d_root if args.input_2d_root.is_absolute() else ROOT / args.input_2d_root
    out_dir = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    summary = export_biomedparse_2d(
        in_dir.resolve(),
        out_dir.resolve(),
        hu_min=args.hu_min,
        hu_max=args.hu_max,
        only_positive=args.only_positive,
        max_slices_per_split=args.max_slices_per_split,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
