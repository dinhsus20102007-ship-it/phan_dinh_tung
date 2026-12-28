"""Batch runner: run ONNX 2.5D Ensemble inference -> DICOM-SEG (.dcm) + 3D STL + JSON summary
on every case in a manifest CSV (e.g. `data/processed/lidc_full/export/manifests/test.csv`).
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from export_dicom_seg import export_dicom_seg  # noqa: E402


def _resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data/processed/lidc_full/export/manifests/test.csv",
        help="3D native export manifest CSV (must contain image / patient_id / series_uid).",
    )
    ap.add_argument(
        "--raw-dicom-root",
        type=Path,
        default=Path("/data/datasets/dicom-lidc-idri-nodules/images"),
        help="Root directory containing per-series DICOM folders named by SeriesInstanceUID.",
    )
    ap.add_argument("--onnx-dir", type=Path, default=ROOT / "deploy_onnx")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "deploy_dicom_seg/test")
    ap.add_argument("--providers", nargs="+", default=["CUDAExecutionProvider", "CPUExecutionProvider"])
    ap.add_argument("--export-stl", action="store_true", help="Also export 3D .stl mesh per case with nodules.")
    ap.add_argument("--max-cases", type=int, default=None, help="Optional limit for quick smoke testing.")
    args = ap.parse_args(argv)

    manifest_path = _resolve(args.manifest)
    onnx_dir = _resolve(args.onnx_dir)
    out_dir = _resolve(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with manifest_path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if args.max_cases is not None and args.max_cases > 0:
        rows = rows[: args.max_cases]

    print(f"Processing {len(rows)} cases from {manifest_path.name} -> {out_dir}")
    summary_rows: list[dict] = []
    ok = 0
    failed = 0

    for idx, row in enumerate(rows, 1):
        patient_id = str(row["patient_id"]).strip()
        series_uid = str(row["series_uid"]).strip()
        series_tail = series_uid.split(".")[-1][-8:]
        ct_raw = Path(str(row["image"]))
        ct_nifti = ct_raw if ct_raw.is_absolute() else (manifest_path.parent / ct_raw).resolve()
        dicom_dir = args.raw_dicom_root / series_uid
        if not dicom_dir.is_dir():
            # Fallback: look inside `dicom_dir` column if present.
            col_dir = row.get("dicom_dir", "")
            if col_dir:
                cand = Path(col_dir)
                dicom_dir = cand if cand.is_absolute() else (ROOT / cand).resolve()

        case_out = out_dir / f"{patient_id}_{series_tail}"
        mask_out = case_out / f"{patient_id}_{series_tail}_pred_mask.nii.gz"
        dcm_out = case_out / f"{patient_id}_{series_tail}_seg.dcm"
        stl_out = (case_out / f"{patient_id}_{series_tail}_nodules.stl") if args.export_stl else None
        rep_out = case_out / f"{patient_id}_{series_tail}_report.json"

        try:
            if not dicom_dir.is_dir():
                raise FileNotFoundError(f"DICOM series directory not found: {dicom_dir}")
            if not mask_out.is_file():
                subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "scripts/infer_onnx_volume.py"),
                        "--input-nifti", str(ct_nifti),
                        "--onnx-dir", str(onnx_dir),
                        "--output-mask", str(mask_out),
                        "--providers", *args.providers,
                    ],
                    check=True,
                )
            report = export_dicom_seg(
                dicom_dir=dicom_dir,
                mask_nifti=mask_out,
                output_dcm=dcm_out,
                output_stl=stl_out,
                output_report=rep_out,
            )
            ok += 1
            summary_rows.append({
                "patient_id": patient_id,
                "series_uid": series_uid,
                "status": "PASS",
                "n_nodules": report["n_nodules"],
                "total_volume_mm3": report["total_volume_mm3"],
                "output_dcm": str(dcm_out),
                "output_stl": report["output_stl"] or "",
                "error": "",
            })
            print(f"  [{idx}/{len(rows)}] PASS {patient_id} ({series_tail}) | nodules={report['n_nodules']} vol={report['total_volume_mm3']} mm3", flush=True)
        except Exception as exc:
            failed += 1
            summary_rows.append({
                "patient_id": patient_id,
                "series_uid": series_uid,
                "status": "FAIL",
                "n_nodules": 0,
                "total_volume_mm3": 0.0,
                "output_dcm": "",
                "output_stl": "",
                "error": f"{type(exc).__name__}: {exc}",
            })
            print(f"  [{idx}/{len(rows)}] FAIL {patient_id} ({series_tail}): {type(exc).__name__}: {exc}", flush=True)

    summary_csv = out_dir / "batch_dicom_seg_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["patient_id", "series_uid", "status", "n_nodules", "total_volume_mm3", "output_dcm", "output_stl", "error"],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    summary_json = {
        "total_cases": len(rows),
        "passed": ok,
        "failed": failed,
        "summary_csv": str(summary_csv),
    }
    (out_dir / "batch_dicom_seg_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print("\n=== BATCH DICOM-SEG SUMMARY ===")
    print(json.dumps(summary_json, indent=2))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
