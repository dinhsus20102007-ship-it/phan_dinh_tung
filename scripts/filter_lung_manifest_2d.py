"""One-time lung-slice filter for `export_preprocessed_2d` manifests.

Scans `manifests/{train,validation,test}.csv`, computes `lung_fraction` and `lung_pixels`
using the HU parenchyma window [-950, -300] inside the body mask (excluding external air
connected to image borders), and writes:
  - `{split}_lung.csv`     (lung slices only — ready for fast training/eval without re-filtering)
  - `{split}_non_lung.csv` (non-lung slices for separate auditing)
  - `lung_filter_summary.json`

Leaves all original `.npz` / `.npy` files and original CSV manifests untouched.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import binary_fill_holes, label as nd_label

ROOT = Path(__file__).resolve().parents[1]


def _resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def estimate_lung_fraction(ct_hu: np.ndarray) -> tuple[float, int]:
    """Estimate lung parenchyma fraction inside body mask from a 2D axial CT slice in HU."""
    ct = np.asarray(ct_hu, dtype=np.float32)
    if not np.isfinite(ct).any():
        return 0.0, 0

    air = ct <= -500.0
    border_mask = np.zeros_like(air, dtype=bool)
    border_mask[0, :] = True
    border_mask[-1, :] = True
    border_mask[:, 0] = True
    border_mask[:, -1] = True

    labeled, n_comp = nd_label(air)
    if n_comp > 0:
        border_labels = np.unique(labeled[border_mask & air])
        ext_air = np.isin(labeled, border_labels)
    else:
        ext_air = np.zeros_like(air, dtype=bool)

    body = binary_fill_holes(~ext_air)
    body_px = int(body.sum())
    if body_px < 100:
        return 0.0, 0

    lung_px = int((body & (ct >= -950.0) & (ct <= -300.0)).sum())
    return float(lung_px / body_px), lung_px


def _score_row(task: tuple[dict[str, str], str, float, int]) -> dict[str, str]:
    row, manifest_dir_str, lung_min_frac, lung_min_pixels = task
    manifest_dir = Path(manifest_dir_str)
    img_path = Path(row["image"])
    if not img_path.is_absolute():
        img_path = (manifest_dir / img_path).resolve()

    if img_path.suffix == ".npz":
        with np.load(img_path, allow_pickle=False) as z:
            ct = np.asarray(z["image"], dtype=np.float32)
            mask = np.asarray(z["mask"], dtype=np.uint8)
    else:
        ct = np.load(img_path, allow_pickle=False).astype(np.float32, copy=False)
        mask_path = Path(row["mask"])
        if not mask_path.is_absolute():
            mask_path = (manifest_dir / mask_path).resolve()
        mask = np.load(mask_path, allow_pickle=False).astype(np.uint8, copy=False)

    lung_frac, lung_px = estimate_lung_fraction(ct)
    is_lung = bool(lung_frac >= lung_min_frac and lung_px >= lung_min_pixels)
    has_fg = int(mask.sum() > 0)

    out = dict(row)
    out["is_lung_slice"] = "1" if is_lung else "0"
    out["lung_fraction"] = f"{lung_frac:.6f}"
    out["lung_pixels"] = str(lung_px)
    out["has_foreground"] = str(has_fg)
    return out


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def filter_manifests(
    preprocessed_2d_root: Path,
    *,
    lung_min_frac: float = 0.05,
    lung_min_pixels: int = 500,
    workers: int = 4,
) -> dict[str, Any]:
    manifest_dir = preprocessed_2d_root / "manifests"
    if not manifest_dir.is_dir():
        raise FileNotFoundError(f"Manifests directory not found: {manifest_dir}")

    summary: dict[str, Any] = {
        "input_root": str(preprocessed_2d_root),
        "lung_min_frac": lung_min_frac,
        "lung_min_pixels": lung_min_pixels,
        "splits": {},
    }

    for split in ("train", "validation", "test"):
        src_csv = manifest_dir / f"{split}.csv"
        if not src_csv.is_file():
            continue
        with src_csv.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            continue

        tasks = [(r, str(manifest_dir), lung_min_frac, lung_min_pixels) for r in rows]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                scored = list(pool.map(_score_row, tasks, chunksize=64))
        else:
            scored = [_score_row(t) for t in tasks]

        fieldnames = list(scored[0].keys())
        lung_rows = [r for r in scored if r["is_lung_slice"] == "1"]
        non_lung_rows = [r for r in scored if r["is_lung_slice"] == "0"]

        _write_csv(manifest_dir / f"{split}_lung.csv", fieldnames, lung_rows)
        _write_csv(manifest_dir / f"{split}_non_lung.csv", fieldnames, non_lung_rows)

        total_pos = sum(int(r["has_foreground"]) for r in scored)
        lung_pos = sum(int(r["has_foreground"]) for r in lung_rows)
        summary["splits"][split] = {
            "total_slices": len(scored),
            "total_pos_slices": total_pos,
            "lung_slices": len(lung_rows),
            "lung_pos_slices": lung_pos,
            "lung_neg_slices": len(lung_rows) - lung_pos,
            "non_lung_slices": len(non_lung_rows),
            "non_lung_pos_slices": total_pos - lung_pos,
            "pos_retention_rate": round(lung_pos / total_pos, 6) if total_pos > 0 else None,
            "lung_patients": len({r["patient_id"] for r in lung_rows}),
        }
        print(
            f"[{split}] lung={len(lung_rows)}/{len(scored)} slices | "
            f"pos_kept={lung_pos}/{total_pos} | non_lung={len(non_lung_rows)}"
        )

    out_json = manifest_dir / "lung_filter_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary: {out_json}")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--input-2d-root",
        type=Path,
        default=ROOT / "data/processed/lidc_full/export_preprocessed_2d",
    )
    ap.add_argument("--lung-min-frac", type=float, default=0.05)
    ap.add_argument("--lung-min-pixels", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    filter_manifests(
        _resolve(args.input_2d_root),
        lung_min_frac=args.lung_min_frac,
        lung_min_pixels=args.lung_min_pixels,
        workers=max(1, args.workers),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
