"""Independent integrity checks for staged LIDC full-run exports."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from build_lidc_input_manifest import (
    QC_VERSION_TAG,
    _consensus_status,
    exact_uid_map,
    require_exact_uids,
    uid_digest,
    validate_qc_rows,
)


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument("--split-csv", type=Path, required=True)
    args = parser.parse_args()
    root = args.staging_root.resolve()
    manifest_rows = rows(root / "cohort_input_manifest.csv")
    canonical = exact_uid_map(manifest_rows, "series_uid", "canonical manifest")
    expected_count = int(manifest_rows[0]["cohort_source_uid_count"])
    if len(canonical) != expected_count or uid_digest(canonical) != manifest_rows[0]["cohort_uid_sha256"]:
        raise ValueError("canonical manifest full cohort digest/count mismatch")

    approved_rows = rows(args.split_csv.resolve())
    approved = {}
    for row in approved_rows:
        patient = row["patient_id"]
        if patient in approved:
            raise ValueError(f"duplicate patient in split manifest: {patient}")
        approved[patient] = row["split"]
    for uid, record in canonical.items():
        split = approved.get(record["patient_id"], "")
        if split != record["split"]:
            raise ValueError(f"patient/split assignment differs from new split manifest: {uid}")

    seed_rows = rows(root / "input" / "cohort_seed.csv")
    raw_rows = rows(root / "input_inventory" / "roster_vs_raw_inventory.csv")
    seed_map = exact_uid_map(seed_rows, "series_uid", "cohort seed")
    raw_map = exact_uid_map(raw_rows, "series_uid", "raw roster inventory")
    require_exact_uids(raw_map, seed_map, "raw inventory vs selected cohort")
    for uid, seed_row in seed_map.items():
        observed = raw_map[uid]
        if (int(observed["actual_dicom_file_count"]) != int(seed_row["actual_n_files"])
                or int(observed["unique_sop_uid_count"]) != int(seed_row["unique_sop_uid_count"])
                or observed["availability_decision"] != "complete_count_uid_unique"):
            raise ValueError(f"raw inventory and canonical seed disagree: {uid}")

    m2 = rows(root / "qc" / "geometry" / "series_headers.csv")
    m3 = rows(root / "qc" / QC_VERSION_TAG / "hu_check.csv")
    available = {uid for uid, row in seed_map.items() if row["source_status"] == "available"}
    m2_by_uid = exact_uid_map(m2, "series_uid", "M2 full geometry QC")
    require_exact_uids(m2_by_uid, available, "M2 vs available roster")
    m3_by_uid = exact_uid_map(m3, "series_uid", "M3 full HU/padding QC")
    validate_qc_rows(m3, m2_by_uid, available, seed_map)

    eligible = {uid for uid, row in canonical.items() if row["eligible"].lower() == "true"}
    annotation_rows = rows(root / "annotations" / "annotation_mask_manifest.csv")
    annotation_by_uid = exact_uid_map(annotation_rows, "series_uid", "pylidc annotation extraction")
    require_exact_uids(annotation_by_uid, canonical, "annotation extraction vs full cohort")
    for uid in eligible:
        mask_status, reason, _, _ = _consensus_status(
            annotation_by_uid[uid], root / "annotations", m2_by_uid.get(uid)
        )
        if mask_status != "verified":
            raise ValueError(f"eligible row has invalid annotation provenance {uid}: {reason}")

    export_root = root / "export"
    summary = json.loads((export_root / "summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "PASS" or summary["exported_series"] != summary["eligible_series"]:
        raise ValueError("full export summary is not a complete PASS")
    exported, patients_by_split = set(), {}
    for split_name in ("train", "validation", "test"):
        split_rows = rows(export_root / "manifests" / f"{split_name}.csv")
        for row in split_rows:
            uid, patient = row["series_uid"], row["patient_id"]
            if uid in exported or uid not in eligible:
                raise ValueError(f"duplicate or noneligible exported UID: {uid}")
            exported.add(uid)
            if canonical[uid]["split"] != split_name or canonical[uid]["patient_id"] != patient:
                raise ValueError(f"split manifest differs from canonical assignment: {uid}")
            prev = patients_by_split.setdefault(patient, split_name)
            if prev != split_name:
                raise ValueError(f"patient leakage: {patient}")
            manifest_dir = export_root / "manifests"
            image_path, mask_path = tuple((manifest_dir / row[k]).resolve() for k in ("image", "mask"))
            if not image_path.is_file() or not mask_path.is_file():
                raise FileNotFoundError(f"missing CT/mask output for {uid}")
            image, mask = sitk.ReadImage(str(image_path)), sitk.ReadImage(str(mask_path))
            if image.GetDimension() != 3 or mask.GetDimension() != 3:
                raise ValueError(f"non-3D output: {uid}")
            if (image.GetSize() != mask.GetSize()
                    or not np.allclose(image.GetSpacing(), mask.GetSpacing(), atol=1e-6)
                    or not np.allclose(image.GetOrigin(), mask.GetOrigin(), atol=1e-5)
                    or not np.allclose(image.GetDirection(), mask.GetDirection(), atol=1e-6)):
                raise ValueError(f"CT-mask geometry mismatch: {uid}")
            ct, label = sitk.GetArrayFromImage(image), sitk.GetArrayFromImage(mask)
            if ct.dtype != np.float32 or label.dtype.kind not in "ui" or not set(np.unique(label)).issubset({0, 1}):
                raise ValueError(f"invalid CT or mask dtype/labels: {uid}")
            if not label.any():
                raise ValueError(f"empty consensus mask: {uid}")
    require_exact_uids(exported, eligible, "exported series vs canonical eligible set")
    print(json.dumps({"status": "PASS", "cohort_series": len(canonical), "eligible_exported": len(exported),
                      "split_series": {name: summary["split_manifests"][name]["series"] for name in ("train", "validation", "test")},
                      "patient_split_leakage": False, "all_exported_ct_mask_geometry_dtype_valid": True}, indent=2))


if __name__ == "__main__":
    main()
