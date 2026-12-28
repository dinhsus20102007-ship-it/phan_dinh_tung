"""CLI to package restored native 3D lung nodule masks into DICOM-SEG and Basic Text SR.

Reads the restored native 3D NIfTI masks produced by ``scripts/restore_geometry_3d.py``,
resolves each series's native DICOM directory from ``cohort_input_manifest.csv``,
merges nearby nodule components within ``--merge-distance-mm`` into single segments,
exports one multi-segment DICOM-SEG (skipped on 0-nodule cases per policy 4A) and
one Basic Text DICOM-SR per series, and verifies pixel & UID round-trip integrity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.postprocessing.dicom_packaging import (
    DicomPackagingConfig,
    package_case_to_dicom,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Package restored native 3D masks into PACS-ready DICOM-SEG and Basic Text SR."
    )
    parser.add_argument(
        "--split",
        type=str,
        default="validation",
        choices=["validation", "test"],
        help="Dataset split to package (default: validation).",
    )
    parser.add_argument(
        "--postprocessed-dir",
        type=Path,
        default=Path("outputs/fazil_unet_2d_full_e80/postprocessed"),
        help="Directory containing <split>_geometry_restore_summary.json.",
    )
    parser.add_argument(
        "--manifest-csv",
        type=Path,
        default=Path("data/processed/lidc_full/cohort_input_manifest.csv"),
        help="Manifest CSV mapping series_uid -> raw dicom_dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output root for DICOM-SEG/SR files (default: <postprocessed-dir>/dicom_pacs/<split>).",
    )
    parser.add_argument(
        "--merge-distance-mm",
        type=float,
        default=5.0,
        help="Physical surface-to-surface distance (mm) within which nearby nodules merge into 1 segment.",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=0,
        help="Optional cap on number of cases to process (0 = all available).",
    )
    return parser.parse_args()


def _resolve_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (REPO_ROOT / p)


def main() -> None:
    args = parse_args()
    post_dir = _resolve_path(args.postprocessed_dir)
    summary_path = post_dir / f"{args.split}_geometry_restore_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Geometry restore summary not found: {summary_path}. "
            f"Run scripts/restore_geometry_3d.py --split {args.split} first."
        )

    manifest_path = _resolve_path(args.manifest_csv)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest CSV not found: {manifest_path}")

    with summary_path.open("r", encoding="utf-8") as f:
        geo_summary = json.load(f)

    manifest_df = pd.read_csv(manifest_path)
    uid_to_dicom_dir: dict[str, str] = {}
    for _, row in manifest_df.iterrows():
        uid = str(row["series_uid"]).strip()
        ddir = str(row.get("dicom_dir", "")).strip()
        if uid and ddir and ddir.lower() != "nan":
            uid_to_dicom_dir[uid] = ddir

    out_root = (
        _resolve_path(args.output_dir)
        if args.output_dir is not None
        else (post_dir / "dicom_pacs" / args.split)
    )
    out_root.mkdir(parents=True, exist_ok=True)

    cfg = DicomPackagingConfig(merge_distance_mm=float(args.merge_distance_mm))
    cases: list[dict[str, Any]] = geo_summary.get("cases", [])
    if args.max_cases > 0:
        cases = cases[: args.max_cases]

    packaged_results: list[dict[str, Any]] = []
    skipped_cases: list[dict[str, str]] = []
    all_nodule_rows: list[dict[str, Any]] = []

    for case in cases:
        patient_id = str(case["patient_id"])
        series_uid = str(case["series_uid"])
        pred_nifti = _resolve_path(case["pred_nifti_path"])
        native_ct = _resolve_path(case["native_ct_path"]) if case.get("native_ct_path") else None

        dicom_dir_rel = uid_to_dicom_dir.get(series_uid)
        if not dicom_dir_rel:
            skipped_cases.append(
                {
                    "patient_id": patient_id,
                    "series_uid": series_uid,
                    "reason": "series_uid_not_in_manifest",
                }
            )
            continue

        dicom_dir = _resolve_path(dicom_dir_rel)
        if not dicom_dir.is_dir():
            skipped_cases.append(
                {
                    "patient_id": patient_id,
                    "series_uid": series_uid,
                    "reason": f"dicom_dir_missing:{dicom_dir_rel}",
                }
            )
            continue

        case_out_dir = out_root / patient_id / series_uid
        result = package_case_to_dicom(
            dicom_dir=dicom_dir,
            native_pred_nifti_path=pred_nifti,
            output_dir=case_out_dir,
            patient_id=patient_id,
            series_uid=series_uid,
            native_ct_nifti_path=native_ct,
            config=cfg,
        )

        # Store repo-relative paths for clean JSON output
        seg_rel = (
            str(Path(result["seg_path"]).relative_to(REPO_ROOT)).replace("\\", "/")
            if result["seg_path"]
            else None
        )
        sr_rel = str(Path(result["sr_path"]).relative_to(REPO_ROOT)).replace("\\", "/")
        result["seg_path"] = seg_rel
        result["sr_path"] = sr_rel

        for nod in result["nodules"]:
            row = {"patient_id": patient_id, "series_uid": series_uid, **nod}
            all_nodule_rows.append(row)

        packaged_results.append(result)
        status = "OK" if result["verification"]["all_verified"] else "FAIL"
        print(
            f"[{status}] {patient_id} | raw_comp={result['raw_3d_components']} -> "
            f"merged_seg={result['merged_nodule_segments']} | "
            f"SEG={'yes' if seg_rel else 'skipped(0)'} | SR=yes"
        )

    total_raw = sum(r["raw_3d_components"] for r in packaged_results)
    total_merged = sum(r["merged_nodule_segments"] for r in packaged_results)
    all_verified = all(r["verification"]["all_verified"] for r in packaged_results)

    summary_out = {
        "split": args.split,
        "merge_distance_mm": float(args.merge_distance_mm),
        "cases_packaged": len(packaged_results),
        "cases_skipped": len(skipped_cases),
        "all_verified": all_verified,
        "total_raw_3d_components": total_raw,
        "total_merged_nodule_segments": total_merged,
        "cases": packaged_results,
        "skipped": skipped_cases,
    }

    summary_out_path = post_dir / f"{args.split}_dicom_packaging_summary.json"
    with summary_out_path.open("w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)

    nodules_csv_path = post_dir / f"{args.split}_dicom_merged_nodules.csv"
    pd.DataFrame(all_nodule_rows).to_csv(nodules_csv_path, index=False)

    print(
        f"\nDone: packaged {len(packaged_results)} cases "
        f"(all_verified={all_verified}, raw_components={total_raw} -> "
        f"merged_segments={total_merged})."
    )
    print(f"Summary JSON: {summary_out_path}")
    print(f"Merged nodules CSV: {nodules_csv_path}")

    if not all_verified:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
