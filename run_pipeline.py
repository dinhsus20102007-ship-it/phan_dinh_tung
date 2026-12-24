"""Unified Pipeline 1 runner: Select N Patients & Download Missing CT Series from TCIA ->
Raw Inventory & Seed -> QC (pre9_schema3) -> Consensus Masks -> Split -> 3D NIfTI Export ->
Offline 1.0 mm Isotropic Resampling & Train-only CT Normalization -> DataModule verification.

Zero dependency on `metadata/pilot_*` files: works seamlessly for ANY chosen cohort size
(`--n-patients 1..1010` or `--all-patients`), automatically skipping already-downloaded scans.

Examples:
    # Preview all 15 steps without executing:
    .venv\\Scripts\\python.exe run_pipeline.py --n-patients 200 --dry-run

    # List available step names:
    .venv\\Scripts\\python.exe run_pipeline.py --list-steps

    # Run 100 patients (reuses local disk, 0 downloads) and promote to data/processed/lidc_full:
    .venv\\Scripts\\python.exe run_pipeline.py --n-patients 100 --workers 4 --promote

    # Download & process 250 CT patients (downloads only the 150 missing patients, reuses 100 local):
    .venv\\Scripts\\python.exe run_pipeline.py --n-patients 250 --workers 4 --promote

    # Download & process ALL 1,010 CT patients in LIDC-IDRI:
    .venv\\Scripts\\python.exe run_pipeline.py --all-patients --workers 4 --promote
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
PREPROCESSING_VERSION = 9
CACHE_SCHEMA_VERSION = 3
QC_VERSION_TAG = f"pre{PREPROCESSING_VERSION}_schema{CACHE_SCHEMA_VERSION}"

STEPS = (
    "select_and_download",
    "raw_inventory",
    "seed_manifest",
    "m2_geometry",
    "m3_hu_qc",
    "audit_uids",
    "extract_masks",
    "eligible_split",
    "finalize_manifest",
    "export_probe",
    "export_full",
    "validate_export",
    "report_coverage",
    "preprocess_nifti",
    "verify_datamodule",
)


def _resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def _run_cmd(cmd: list[str], dry_run: bool) -> None:
    printable = " ".join(f'"{c}"' if " " in c else c for c in cmd)
    print(f"  $ {printable}")
    if dry_run:
        return
    t0 = time.time()
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    print(f"  -> done in {time.time() - t0:.1f}s")


def _write_selected_patient_ids(seed_csv: Path, out_txt: Path, dry_run: bool) -> None:
    print(f"  [helper] write unique Patient IDs from {_rel(seed_csv)} -> {_rel(out_txt)}")
    if dry_run:
        return
    with seed_csv.open(newline="", encoding="utf-8-sig") as stream:
        patients = sorted({row["patient_id"].strip() for row in csv.DictReader(stream) if row.get("patient_id")})
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(patients) + "\n", encoding="utf-8")
    print(f"  -> wrote {len(patients)} patient IDs")


def _verify_datamodule(
    preprocessed_root: Path,
    batch_size: int,
    dry_run: bool,
    *,
    dim: str = "2d",
    save_format: str = "npz",
) -> dict[str, Any] | None:
    print(f"  [helper] live LIDCDataModule ({dim}) check on {_rel(preprocessed_root)}")
    if dry_run:
        return None
    sys.path.insert(0, str(ROOT))
    from src.data.lidc_datamodule import LIDCDataModule

    manifests = preprocessed_root / "manifests"
    norm_stats = preprocessed_root / "normalization_stats.json"
    if dim == "2d":
        common = dict(
            train_manifest=manifests / "train.csv",
            val_manifest=manifests / "validation.csv",
            test_manifest=manifests / "test.csv",
            normalization_stats=norm_stats,
            batch_size=batch_size,
            patch_size=(256, 256),
            num_workers=0,
            pin_memory=False,
            spatial_dims=2,
            sample_layout="CHW",
            batch_layout="BCHW",
            foreground_prob=0.67,
            augment_train=True,
            geometry={"volume_policy": "resampled_isotropic", "target_spacing_mm": [1.0, 1.0, 1.0]},
            training_export={
                "format": save_format.upper(),
                "extension": f".{save_format}",
                "dimensions": 2,
            },
        )
        full_eval_mode = "full_slice"
    else:
        common = dict(
            train_manifest=manifests / "train.csv",
            val_manifest=manifests / "validation.csv",
            test_manifest=manifests / "test.csv",
            normalization_stats=norm_stats,
            batch_size=batch_size,
            patch_size=(128, 128, 128),
            num_workers=0,
            pin_memory=False,
            spatial_dims=3,
            sample_layout="CDHW",
            batch_layout="BCDHW",
            foreground_prob=0.67,
            augment_train=True,
            geometry={"volume_policy": "resampled_isotropic", "target_spacing_mm": [1.0, 1.0, 1.0]},
        )
        full_eval_mode = "full_volume"

    dm_patch = LIDCDataModule(**common, eval_mode="patch")
    dm_patch.setup()
    b_tr = next(iter(dm_patch.train_dataloader()))
    b_va = next(iter(dm_patch.val_dataloader()))
    b_te = next(iter(dm_patch.test_dataloader()))

    dm_full = LIDCDataModule(**common, eval_mode=full_eval_mode)
    dm_full.setup("validate")
    dm_full.setup("test")
    b_va_f = next(iter(dm_full.val_dataloader()))
    b_te_f = next(iter(dm_full.test_dataloader()))

    spacing_key = "spacing_xy" if dim == "2d" else "spacing_xyz"
    result = {
        "dim": dim,
        "train_samples": len(dm_patch.train_dataset),
        "val_samples": len(dm_patch.val_dataset),
        "test_samples": len(dm_patch.test_dataset),
        "patch_train_shape": list(b_tr["image"].shape),
        "patch_val_shape": list(b_va["image"].shape),
        "patch_test_shape": list(b_te["image"].shape),
        "full_val_shape": list(b_va_f["image"].shape),
        "full_test_shape": list(b_te_f["image"].shape),
        spacing_key: b_tr[spacing_key][0].tolist(),
        "image_dtype": str(b_tr["image"].dtype),
        "mask_dtype": str(b_tr["mask"].dtype),
    }
    print("  -> DataModule verification PASS:", json.dumps(result))
    return result


def _promote_staging(
    staging: Path,
    target: Path,
    split_seed: int,
    dry_run: bool,
    *,
    dim: str = "2d",
    save_format: str = "npz",
) -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = target.parent / f"{target.name}_backup_{timestamp}"
    print(f"\n=== PROMOTE: {_rel(staging)} -> {_rel(target)} (backup: {_rel(backup)}) ===")
    if dry_run:
        return
    staging_name = staging.name
    target_name = target.name
    if target.exists():
        shutil.move(str(target), str(backup))
    shutil.move(str(staging), str(target))

    rewrite_files = [
        target / "cohort_input_manifest.csv",
        target / "cohort_selection" / "download_summary.json",
        target / "export" / "summary.json",
        target / "export" / "export_run.json",
        target / "export" / "probe_report.json",
        target / "export" / "exclusions.csv",
        target / "export_preprocessed" / "summary.json",
        target / "export_preprocessed_2d" / "summary.json",
    ]
    rewrite_files.extend((target / "export" / "cases").rglob("validation.json"))
    for path in rewrite_files:
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            if staging_name in text:
                path.write_text(text.replace(staging_name, target_name), encoding="utf-8")

    py = sys.executable
    split_csv = target / f"patient_split_data_seed{split_seed}.csv"
    _run_cmd(
        [py, "scripts/validate_lidc_full_output.py",
         "--staging-root", str(target),
         "--split-csv", str(split_csv)],
        dry_run=False,
    )
    _run_cmd(
        [py, "scripts/report_lidc_full_run.py", "--staging-root", str(target)],
        dry_run=False,
    )
    prep_subdir = "export_preprocessed_2d" if dim == "2d" else "export_preprocessed"
    _verify_datamodule(target / prep_subdir, batch_size=3, dry_run=False, dim=dim, save_format=save_format)
    print(f"=== PROMOTE COMPLETE: {_rel(target)} ===")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_staging = ROOT / "data" / "processed" / f"lidc_full_staging_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list-steps", action="store_true", help="Print ordered pipeline step names and exit.")
    ap.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    ap.add_argument("--staging-dir", type=Path, default=default_staging,
                    help="Dedicated staging directory (must contain 'lidc_full_staging_' in its name).")
    ap.add_argument("--from-step", choices=STEPS, default=STEPS[0], help="First step to run (inclusive).")
    ap.add_argument("--to-step", choices=STEPS, default=STEPS[-1], help="Last step to run (inclusive).")
    ap.add_argument("--promote", action="store_true",
                    help="After full validation passes, back up and replace data/processed/lidc_full.")
    ap.add_argument("--target-dir", type=Path, default=ROOT / "data/processed/lidc_full",
                    help="Official output root used only when --promote is set.")

    # Cohort selection & download arguments
    ap.add_argument("--n-patients", type=int, default=100,
                    help="Number of CT patients (1..1010) to select and download/process.")
    ap.add_argument("--all-patients", action="store_true",
                    help="Select and download all 1,010 CT patients in LIDC-IDRI.")
    ap.add_argument("--cohort-seed", type=int, default=42,
                    help="Seed for deterministic CT patient selection from the TCIA digest.")
    ap.add_argument("--skip-download", action="store_true",
                    help="Select cohort and verify local disk without making network download calls.")
    ap.add_argument("--use-local-only", action="store_true",
                    help="Use only valid LIDC-IDRI lung CT series already present in --raw-dicom (implies --skip-download).")
    ap.add_argument("--download-workers", type=int, default=4,
                    help="Parallel threads when downloading missing CT series from TCIA REST API.")
    ap.add_argument("--nbia-cli", type=Path, default=None,
                    help="Optional path to NBIA Data Retriever CLI executable instead of REST API.")

    # Master source manifests (committed in data/manifests/) & raw directories
    ap.add_argument("--digest", type=Path, default=ROOT / "data/manifests/TCIA_LIDC-IDRI_20200921-nbia-digest.xlsx")
    ap.add_argument("--full-tcia", type=Path, default=ROOT / "data/manifests/TCIA_LIDC-IDRI_20200921.tcia")
    ap.add_argument("--xml-zip", type=Path, default=ROOT / "data/manifests/LIDC-XML-only.zip")
    ap.add_argument("--raw-dicom", type=Path, default=ROOT / "data/raw/LIDC-IDRI/lidc_idri")
    ap.add_argument("--raw-xml", type=Path, default=ROOT / "data/raw/LIDC-XML")

    # Optional legacy audit files (completely optional; not needed for any N-patient or full run)
    ap.add_argument("--download-report", type=Path, default=None)
    ap.add_argument("--pilot-index", type=Path, default=None)
    ap.add_argument("--legacy-split", type=Path, default=None)

    # Processing parameters
    ap.add_argument("--dim", choices=("2d", "3d"), default="2d",
                    help="Final preprocessed training output format: '2d' axial slices or '3d' NIfTI volumes.")
    ap.add_argument("--workers", type=int, default=4, help="Worker processes for M3 QC, NIfTI export, and resampling.")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for patient-level 70/15/15 split.")
    ap.add_argument("--probe-count", type=int, default=5, help="Number of probe overlays exported before full export.")
    ap.add_argument("--spacing", type=float, nargs=3, default=[1.0, 1.0, 1.0],
                    help="Target isotropic spacing in mm (x y z) for offline resampling.")
    ap.add_argument("--keep-native-z", action="store_true",
                    help="2D mode only: resample x,y only and keep native slice thickness along z before slicing.")
    ap.add_argument("--save-format", choices=("npz", "npy"), default="npz",
                    help="2D mode only: slice file format ('npz' compressed or 'npy' pairs).")
    ap.add_argument("--train-neg-pos-ratio", type=float, default=1.0,
                    help="2D mode only: max negative slices per positive slice in train (-1 keeps all).")
    ap.add_argument("--eval-neg-pos-ratio", type=float, default=-1.0,
                    help="2D mode only: max negative slices per positive slice in val/test (-1 keeps all).")
    ap.add_argument("--output-shape", type=int, nargs=2, default=None, metavar=("H", "W"),
                    help="2D mode only: optional fixed HxW slice crop/pad size on disk.")
    ap.add_argument("--batch-size", type=int, default=3, help="Batch size for final DataModule verification.")
    ap.add_argument("--force-qc", action="store_true", help="Pass --force to M3 QC (ignore existing cache).")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list_steps:
        for i, name in enumerate(STEPS, 1):
            print(f"{i:2d}. {name}")
        return 0

    start_idx = STEPS.index(args.from_step)
    end_idx = STEPS.index(args.to_step)
    if start_idx > end_idx:
        raise ValueError(f"--from-step ({args.from_step}) comes after --to-step ({args.to_step})")

    staging = _resolve(args.staging_dir)
    if not any(part.startswith(("lidc_full_staging_", ".staging_lidc_full_")) for part in staging.parts):
        raise ValueError(
            f"staging directory must include a folder starting with 'lidc_full_staging_': {staging}"
        )

    py = sys.executable
    raw_dicom = _resolve(args.raw_dicom)
    raw_xml = _resolve(args.raw_xml)
    digest = _resolve(args.digest)
    full_tcia = _resolve(args.full_tcia)
    xml_zip = _resolve(args.xml_zip)

    sel_dir = staging / "cohort_selection"
    tcia_manifest = sel_dir / "selected_cohort.tcia"
    tcia_metadata = sel_dir / "selected_series_metadata.csv"

    inv_dir = staging / "input_inventory"
    in_dir = staging / "input"
    qc_root = staging / "qc"
    qc_geom = qc_root / "geometry"
    qc_m3 = qc_root / QC_VERSION_TAG
    qc_figs = qc_root / "figures"
    ann_dir = staging / "annotations"
    export_dir = staging / "export"
    prep_dir = staging / ("export_preprocessed_2d" if args.dim == "2d" else "export_preprocessed")

    seed_csv = in_dir / "cohort_seed.csv"
    avail_index = in_dir / "available_series_index.csv"
    discrepancy_csv = in_dir / "pilot_index_discrepancy.csv"
    patient_ids_txt = in_dir / "selected_patient_ids.txt"
    m2_csv = qc_geom / "series_headers.csv"
    m3_csv = qc_m3 / "hu_check.csv"
    uid_audit_csv = qc_root / "annotation_uid_audit.csv"
    ann_manifest_csv = ann_dir / "annotation_mask_manifest.csv"
    split_csv = staging / f"patient_split_data_seed{args.seed}.csv"
    canonical_manifest = staging / "cohort_input_manifest.csv"

    selected_steps = STEPS[start_idx : end_idx + 1]
    cohort_desc = "ALL 1010 CT patients" if args.all_patients else f"{args.n_patients} CT patients"
    print(f"=== LIDC PIPELINE 1 ({QC_VERSION_TAG}) ===")
    print(f"Cohort target: {cohort_desc} (seed={args.cohort_seed})")
    print(f"Staging root : {_rel(staging)}")
    print(f"Steps ({len(selected_steps):2d})   : {' -> '.join(selected_steps)}")
    print(f"Dry run      : {args.dry_run}")

    t_all = time.time()
    for step_num, step in enumerate(selected_steps, start_idx + 1):
        print(f"\n[{step_num:2d}/{len(STEPS)}] {step}")
        if step == "select_and_download":
            cmd = [
                py, "scripts/download_lidc_cohort.py",
                "--out-dir", str(sel_dir),
                "--raw-dicom", str(raw_dicom),
                "--raw-xml", str(raw_xml),
                "--digest", str(digest),
                "--full-tcia", str(full_tcia),
                "--xml-zip", str(xml_zip),
                "--seed", str(args.cohort_seed),
                "--download-workers", str(args.download_workers),
            ]
            if args.all_patients:
                cmd.append("--all-patients")
            else:
                cmd.extend(["--n-patients", str(args.n_patients)])
            if args.skip_download:
                cmd.append("--skip-download")
            if args.use_local_only:
                cmd.append("--use-local-only")
            if args.nbia_cli is not None:
                cmd.extend(["--backend", "nbia-cli", "--nbia-cli", str(_resolve(args.nbia_cli))])
            _run_cmd(cmd, args.dry_run)

        elif step == "raw_inventory":
            cmd = [
                py, "scripts/lidc_raw_inventory.py",
                "--raw-root", str(raw_dicom),
                "--out-dir", str(inv_dir),
                "--tcia", str(tcia_manifest),
                "--metadata", str(tcia_metadata),
            ]
            if args.download_report is not None:
                cmd.extend(["--download-report", str(_resolve(args.download_report))])
            _run_cmd(cmd, args.dry_run)

        elif step == "seed_manifest":
            cmd = [
                py, "scripts/build_lidc_input_manifest.py", "seed",
                "--tcia-manifest", str(tcia_manifest),
                "--tcia-metadata", str(tcia_metadata),
                "--raw-root", str(raw_dicom),
                "--raw-inventory-csv", str(inv_dir / "raw_series_inventory.csv"),
                "--seed-csv", str(seed_csv),
                "--available-index-csv", str(avail_index),
                "--discrepancy-csv", str(discrepancy_csv),
            ]
            if args.download_report is not None:
                cmd.extend(["--download-report", str(_resolve(args.download_report))])
            if args.pilot_index is not None:
                cmd.extend(["--pilot-index", str(_resolve(args.pilot_index))])
            if args.legacy_split is not None:
                cmd.extend(["--split-csv", str(_resolve(args.legacy_split))])
            _run_cmd(cmd, args.dry_run)
            _write_selected_patient_ids(seed_csv, patient_ids_txt, args.dry_run)

        elif step == "m2_geometry":
            _run_cmd([
                py, "scripts/day1_m2_dicom_headers.py",
                "--index", str(avail_index),
                "--raw", str(raw_dicom),
                "--out", str(m2_csv),
                "--fig", str(qc_geom / "series_overview.png"),
            ], args.dry_run)

        elif step == "m3_hu_qc":
            cmd = [
                py, "scripts/day1_m3_hu_check.py",
                "--headers", str(m2_csv),
                "--raw", str(raw_dicom),
                "--meta-dir", str(qc_m3),
                "--fig-dir", str(qc_figs),
                "--workers", str(args.workers),
            ]
            if args.force_qc:
                cmd.append("--force")
            _run_cmd(cmd, args.dry_run)

        elif step == "audit_uids":
            _run_cmd([
                py, "scripts/lidc_manifest.py", "audit-uids",
                "--xml", str(raw_xml),
                "--dicom", str(raw_dicom),
                "--out", str(uid_audit_csv),
            ], args.dry_run)

        elif step == "extract_masks":
            _run_cmd([
                py, "scripts/extract_pylidc_masks.py",
                "--uid-audit", str(uid_audit_csv),
                "--out", str(ann_dir),
                "--patient-ids-file", str(patient_ids_txt),
            ], args.dry_run)

        elif step == "eligible_split":
            _run_cmd([
                py, "scripts/make_lidc_eligible_split.py",
                "--seed-csv", str(seed_csv),
                "--m2-csv", str(m2_csv),
                "--qc-csv", str(m3_csv),
                "--annotation-csv", str(ann_manifest_csv),
                "--annotation-root", str(ann_dir),
                "--output-csv", str(split_csv),
                "--seed", str(args.seed),
            ], args.dry_run)

        elif step == "finalize_manifest":
            _run_cmd([
                py, "scripts/build_lidc_input_manifest.py", "finalize",
                "--seed-csv", str(seed_csv),
                "--m2-csv", str(m2_csv),
                "--qc-csv", str(m3_csv),
                "--annotation-csv", str(ann_manifest_csv),
                "--annotation-root", str(ann_dir),
                "--qc-root", str(qc_root),
                "--output-csv", str(canonical_manifest),
                "--split-csv", str(split_csv),
            ], args.dry_run)

        elif step == "export_probe":
            _run_cmd([
                py, "scripts/lidc_nifti_exporter.py",
                "--phase", "probe",
                "--manifest", str(canonical_manifest),
                "--qc-root", str(qc_root),
                "--split-csv", str(split_csv),
                "--output-root", str(export_dir),
                "--probe-count", str(args.probe_count),
            ], args.dry_run)

        elif step == "export_full":
            _run_cmd([
                py, "scripts/lidc_nifti_exporter.py",
                "--phase", "full",
                "--manifest", str(canonical_manifest),
                "--qc-root", str(qc_root),
                "--split-csv", str(split_csv),
                "--output-root", str(export_dir),
                "--workers", str(args.workers),
            ], args.dry_run)

        elif step == "validate_export":
            _run_cmd([
                py, "scripts/validate_lidc_full_output.py",
                "--staging-root", str(staging),
                "--split-csv", str(split_csv),
            ], args.dry_run)

        elif step == "report_coverage":
            _run_cmd([
                py, "scripts/report_lidc_full_run.py",
                "--staging-root", str(staging),
            ], args.dry_run)

        elif step == "preprocess_nifti":
            if args.dim == "2d":
                cmd = [
                    py, "scripts/preprocess_lidc_2d.py",
                    "--input-manifests-dir", str(export_dir / "manifests"),
                    "--output-root", str(prep_dir),
                    "--spacing", *(str(v) for v in args.spacing),
                    "--save-format", args.save_format,
                    "--train-neg-pos-ratio", str(args.train_neg_pos_ratio),
                    "--eval-neg-pos-ratio", str(args.eval_neg_pos_ratio),
                    "--workers", str(args.workers),
                    "--seed", str(args.seed),
                ]
                if args.keep_native_z:
                    cmd.append("--keep-native-z")
                if args.output_shape is not None:
                    cmd.extend(["--output-shape", str(args.output_shape[0]), str(args.output_shape[1])])
                _run_cmd(cmd, args.dry_run)
            else:
                _run_cmd([
                    py, "scripts/preprocess_lidc_nifti.py",
                    "--input-manifests-dir", str(export_dir / "manifests"),
                    "--output-root", str(prep_dir),
                    "--spacing", *(str(v) for v in args.spacing),
                    "--workers", str(args.workers),
                ], args.dry_run)

        elif step == "verify_datamodule":
            _verify_datamodule(
                prep_dir,
                batch_size=args.batch_size,
                dry_run=args.dry_run,
                dim=args.dim,
                save_format=args.save_format,
            )

    if args.promote:
        if end_idx < STEPS.index("verify_datamodule"):
            raise ValueError("--promote requires running through the final 'verify_datamodule' step")
        _promote_staging(
            staging,
            _resolve(args.target_dir),
            split_seed=args.seed,
            dry_run=args.dry_run,
            dim=args.dim,
            save_format=args.save_format,
        )

    print(f"\n=== PIPELINE 1 FINISHED in {time.time() - t_all:.1f}s (dry_run={args.dry_run}) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
