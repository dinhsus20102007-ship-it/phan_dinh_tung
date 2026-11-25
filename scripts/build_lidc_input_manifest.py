"""Build the authoritative, one-row-per-Series-UID LIDC input manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from day1_m3_hu_check import (  # noqa: E402
    ACCEPTABLE_PADDING_STATUSES,
    CACHE_SCHEMA_VERSION,
    PREPROCESSING_VERSION,
)

QC_VERSION_TAG = f"pre{PREPROCESSING_VERSION}_schema{CACHE_SCHEMA_VERSION}"
REQUIRED_QC_COLUMNS = {
    "patient_id", "series_uid", "preprocessing_version", "cache_schema_version",
    "qc_status", "qc_reason", "padding_status", "hu_transform_status", "n_sampled",
}


def rooted(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def uid_digest(uids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(uids)).encode("utf-8")).hexdigest()


def resolve_patient_split(patient_id: str, split_by_patient: dict[str, str]) -> str:
    """Never infer or auto-assign a patient absent from the selected split manifest."""
    return split_by_patient.get(patient_id, "")


def exact_uid_map(rows: list[dict[str, str]], column: str, label: str) -> dict[str, dict[str, str]]:
    result = {}
    for row in rows:
        uid = row.get(column, "").strip()
        if not uid:
            raise ValueError(f"empty Series UID in {label}")
        if uid in result:
            raise ValueError(f"duplicate Series UID in {label}: {uid}")
        result[uid] = row
    return result


def require_exact_uids(observed: Iterable[str], expected: Iterable[str], label: str) -> None:
    observed_set, expected_set = set(observed), set(expected)
    missing, unexpected = expected_set - observed_set, observed_set - expected_set
    if missing or unexpected:
        raise ValueError(f"{label} UID coverage mismatch: missing={sorted(missing)[:5]}, unexpected={sorted(unexpected)[:5]}")


def validate_qc_rows(qc_rows: list[dict[str, str]], m2_by_uid: dict[str, dict[str, str]],
                     available_uids: set[str], seed_by_uid: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    qc_by_uid = exact_uid_map(qc_rows, "series_uid", f"full {QC_VERSION_TAG} QC output")
    require_exact_uids(qc_by_uid, available_uids, f"{QC_VERSION_TAG} M3 QC vs available cohort")
    if not REQUIRED_QC_COLUMNS.issubset(qc_rows[0] if qc_rows else {}):
        missing = REQUIRED_QC_COLUMNS - set(qc_rows[0] if qc_rows else {})
        raise ValueError(f"M3 output is schema-only or lacks required QC columns: {sorted(missing)}")
    for uid, row in qc_by_uid.items():
        version, schema = row.get("preprocessing_version", "").strip(), row.get("cache_schema_version", "").strip()
        if not version or not schema:
            stage_failure = row.get("stage_failure", "")
            m2_row = m2_by_uid[uid]
            if not (stage_failure == "module2_headers" and str(m2_row.get("ok", "")).lower() == "false"
                    and row.get("qc_status", "").upper() == "REVIEW"):
                raise ValueError(f"QC row lacks {QC_VERSION_TAG} provenance and is not an explicit M2 failure: {uid}")
        elif int(float(version)) != PREPROCESSING_VERSION or int(float(schema)) != CACHE_SCHEMA_VERSION:
            raise ValueError(f"wrong QC version/schema for UID {uid}")
        if row["patient_id"] != seed_by_uid[uid]["patient_id"]:
            raise ValueError(f"QC Patient ID mismatch for UID {uid}")
    return qc_by_uid


def validate_full_manifest(rows: list[dict[str, str]], expected_count: int, expected_digest: str,
                           approved_by_uid: dict[str, dict[str, str]],
                           allow_split_reassignment: bool = False) -> None:
    by_uid = exact_uid_map(rows, "series_uid", "canonical full-cohort manifest")
    if len(by_uid) != expected_count:
        raise ValueError(f"canonical manifest is a subset: {len(by_uid)} rows, expected {expected_count}")
    for uid, row in by_uid.items():
        if row.get("cohort_uid_sha256") != expected_digest or int(row.get("cohort_source_uid_count", 0)) != expected_count:
            raise ValueError(f"manifest row has subset or inconsistent cohort provenance: {uid}")
        if uid in approved_by_uid:
            approved = approved_by_uid[uid]
            if row["patient_id"] != approved["patient_id"]:
                raise ValueError(f"Patient ID changed from approved split source: {uid}")
            if not allow_split_reassignment and row.get("split") != approved["split"]:
                raise ValueError(f"split changed from approved assignment: {uid}")
    assigned: dict[str, set[str]] = {}
    for row in rows:
        if row.get("split"):
            assigned.setdefault(row["patient_id"], set()).add(row["split"])
    if any(len(values) != 1 for values in assigned.values()):
        raise ValueError("patient leakage: a patient appears in multiple splits")


def parse_tcia_uids(path: Path) -> set[str]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    marker = next((i for i, ln in enumerate(lines) if ln.strip().startswith("ListOfSeriesToDownload")), -1)
    if marker >= 0:
        return {ln.strip() for ln in lines[marker + 1 :] if ln.strip()}
    return {line.strip() for line in lines if line.strip().startswith("1.3.6.1.4.1.")}


def build_seed(
    *, download_report: Path | None = None, tcia_manifest: Path, tcia_metadata: Path,
    pilot_index: Path | None = None, split_csv: Path | None = None,
    raw_root: Path, raw_inventory_csv: Path, seed_csv: Path,
    available_index_csv: Path, discrepancy_csv: Path,
) -> dict[str, Any]:
    tcia_manifest, tcia_metadata = map(rooted, (tcia_manifest, tcia_metadata))
    raw_root, raw_inventory_csv = map(rooted, (raw_root, raw_inventory_csv))
    seed_csv, available_index_csv, discrepancy_csv = map(rooted, (seed_csv, available_index_csv, discrepancy_csv))
    download_report = rooted(download_report) if download_report is not None else None
    pilot_index = rooted(pilot_index) if pilot_index is not None else None
    split_csv = rooted(split_csv) if split_csv is not None else None

    selected_uids = parse_tcia_uids(tcia_manifest)
    metadata_rows = read_csv(tcia_metadata)
    uid_col = "SeriesInstanceUID" if (metadata_rows and "SeriesInstanceUID" in metadata_rows[0]) else "Series Instance UID"
    metadata_map = exact_uid_map(metadata_rows, uid_col, "TCIA source metadata")
    raw_series_rows = read_csv(raw_inventory_csv)
    raw_by_uid = exact_uid_map(raw_series_rows, "series_uid", "observed raw series inventory")
    require_exact_uids(metadata_map, selected_uids, "TCIA metadata vs TCIA manifest")

    report_map: dict[str, dict[str, str]] = {}
    if download_report is not None and download_report.is_file():
        report_rows = read_csv(download_report)
        report_map = exact_uid_map(report_rows, "Series Instance UID", "download report")
        require_exact_uids(report_map, selected_uids, "download report vs TCIA manifest")
        for uid in selected_uids:
            meta_pid = metadata_map[uid].get("PatientID") or metadata_map[uid].get("Patient ID", "")
            if report_map[uid]["Patient ID"] != meta_pid:
                raise ValueError(f"Patient ID mismatch across selected sources: {uid}")

    pilot_map: dict[str, dict[str, str]] = {}
    pilot_missing: set[str] = set()
    if pilot_index is not None and pilot_index.is_file():
        pilot_rows = read_csv(pilot_index)
        pilot_map = exact_uid_map(pilot_rows, "series_uid", "pilot index")
        pilot_missing = selected_uids - set(pilot_map)

    split_by_patient: dict[str, str] = {}
    split_by_uid: dict[str, dict[str, str]] = {}
    if split_csv is not None and split_csv.is_file():
        split_rows = read_csv(split_csv)
        split_by_uid = exact_uid_map(split_rows, "series_uid", "approved split") if (split_rows and "series_uid" in split_rows[0]) else {}
        for row in split_rows:
            p, split = row["patient_id"], row["split"]
            if p in split_by_patient and split_by_patient[p] != split:
                raise ValueError(f"patient appears in multiple approved splits: {p}")
            split_by_patient[p] = split

    seed_rows: list[dict[str, Any]] = []
    available_rows: list[dict[str, Any]] = []
    both_uids: set[str] = set()
    for uid in sorted(selected_uids):
        metadata = metadata_map[uid]
        source = report_map.get(uid, {})
        patient = source.get("Patient ID") or metadata.get("PatientID") or metadata.get("Patient ID", "")
        study_expected = metadata.get("StudyInstanceUID") or metadata.get("Study Instance UID", "")
        observed = raw_by_uid.get(uid)
        expected_raw = (
            source.get("Image Count")
            or metadata.get("ImageCount")
            or metadata.get("Image Count")
            or metadata.get("Number of Images")
            or 0
        )
        expected_files = int(float(expected_raw))
        actual_files = int(float(observed.get("actual_dicom_files") or 0)) if observed else 0
        unique_sops = int(float(observed.get("unique_sop_uids") or 0)) if observed else 0
        patient_ok = bool(observed and observed["patient_ids"] == patient)
        study_ok = bool(observed and (not study_expected or observed["study_uids"] == study_expected))
        modality_ok = bool(observed and observed["modalities"] == "CT" and metadata.get("Modality") == "CT")
        headers_ok = bool(observed and observed.get("patient_study_modality_consistent") == "true")
        if actual_files == 0:
            raw_status = "absent_local"
        elif not (headers_ok and actual_files == unique_sops and patient_ok and study_ok and modality_ok):
            raw_status = "inconsistent_or_duplicate"
        elif expected_files and actual_files < expected_files:
            raw_status = "partial"
        elif expected_files and actual_files == expected_files:
            raw_status = "complete_count_uid_unique"
        elif expected_files and actual_files > expected_files:
            raw_status = "count_exceeds_roster"
        else:
            raw_status = "observed_no_expected_count"
        available = raw_status == "complete_count_uid_unique"
        report_state = source.get("_merge") or ("both" if available else "left_only")
        if report_state == "both":
            both_uids.add(uid)
        paths = observed.get("paths", "").split(";") if observed else []
        parent_dirs = {str((ROOT / Path(p)).parent.relative_to(raw_root)).replace("\\", "/")
                       for p in paths if p}
        folder = next(iter(parent_dirs)) if len(parent_dirs) == 1 else ""
        if len(parent_dirs) > 1:
            raw_status, available = "inconsistent_or_duplicate", False
        dicom_dir = raw_root / Path(folder) if available and folder else None
        exact_split = split_by_uid.get(uid)
        patient_split = split_by_patient.get(patient, "")
        if exact_split and exact_split["patient_id"] != patient:
            raise ValueError(f"split Patient ID/UID mismatch: {uid}")
        if exact_split and exact_split["split"] != patient_split:
            raise ValueError(f"series split differs from patient split: {uid}")
        split = patient_split
        split_assignment_source = "exact_series_uid" if exact_split else ("patient_id_only" if split else "unassigned")
        expected_source = (
            "download_report_Image_Count;cross-checked_TCIA_metadata_FileSize"
            if download_report is not None and download_report.is_file()
            else "TCIA_digest_ImageCount_and_FileSize"
        )
        annot_flag = source.get("Annotations Flag") or metadata.get("AnnotationsFlag") or metadata.get("Annotations Flag", "")
        seed_rows.append({
            "patient_id": patient, "series_uid": uid, "source_status": "available" if available else "dicom_unavailable",
            "availability_decision_source": "current_raw_header_inventory_exact_series_sop_patient_study_modality_and_count",
            "raw_availability_status": raw_status, "download_merge_status": report_state,
            "report_disk_discrepancy": str((report_state == "both") != available).lower(),
            "source_folder": folder,
            "dicom_dir": str(dicom_dir.relative_to(ROOT)).replace("\\", "/") if dicom_dir else "",
            "expected_n_files": expected_files, "actual_n_files": actual_files,
            "unique_sop_uid_count": unique_sops,
            "expected_n_files_source": expected_source,
            "split": split, "legacy_split": split,
            "split_assignment_source": split_assignment_source,
            "pilot_index_present": str(uid in pilot_map).lower() if pilot_map else "",
            "cohort_source_uid_count": len(selected_uids), "cohort_uid_sha256": uid_digest(selected_uids),
            "download_report": str(download_report.relative_to(ROOT)).replace("\\", "/") if download_report and download_report.is_file() else "",
            "tcia_manifest": str(tcia_manifest.relative_to(ROOT)).replace("\\", "/"),
            "tcia_metadata": str(tcia_metadata.relative_to(ROOT)).replace("\\", "/"),
        })
        if available:
            available_rows.append({
                "patient_id": patient, "series_uid": uid, "folder": folder,
                "n_files": expected_files, "annotations_flag": annot_flag,
            })

    left_uids = selected_uids - both_uids
    seed_csv.parent.mkdir(parents=True, exist_ok=True)
    write_rows(seed_csv, list(seed_rows[0]), seed_rows)
    write_rows(available_index_csv, ["patient_id", "series_uid", "folder", "n_files", "annotations_flag"], available_rows)
    missing_from_pilot = [row for row in seed_rows if row["series_uid"] in pilot_missing]
    write_rows(discrepancy_csv, list(seed_rows[0]), missing_from_pilot)
    return {
        "selected_uid_count": len(selected_uids),
        "selected_patient_count": len({r["patient_id"] for r in seed_rows}),
        "download_report_both_uid_count": len(both_uids),
        "disk_complete_uid_count": sum(r["source_status"] == "available" for r in seed_rows),
        "report_left_only_disk_complete_uid_count": sum(r["download_merge_status"] != "both" and r["source_status"] == "available" for r in seed_rows),
        "download_unavailable_uid_count": len(left_uids), "pilot_index_uid_count": len(pilot_map),
        "pilot_index_missing_uid_count": len(pilot_missing), "pilot_index_missing_uids": sorted(pilot_missing),
        "cohort_uid_sha256": uid_digest(selected_uids), "split_patient_count": len(split_by_patient),
    }


def _consensus_status(row: dict[str, str], annotation_root: Path, m2: dict[str, str] | None) -> tuple[str, str, list[str], int]:
    if row.get("uid_status") != "matched":
        return "invalid", f"annotation_uid_{row.get('uid_status','missing')}", [], 0
    if row.get("mask_status") != "created":
        return "missing", f"mask_{row.get('mask_status','missing')}", [], 0
    paths = [p for p in row.get("mask_files", "").split(";") if p.endswith("consensus_gt50.npz")]
    if not paths:
        return "missing", "consensus_gt50_npz_missing", [], 0
    collected: list[str] = []
    voxel_count = 0
    for rel in paths:
        path = annotation_root / Path(rel)
        if not path.is_file():
            return "invalid", f"consensus_npz_missing:{rel}", [], 0
        with np.load(path, allow_pickle=False) as data:
            if not {"mask", "bbox", "provenance"}.issubset(data.files):
                return "invalid", f"consensus_npz_schema_invalid:{rel}", [], 0
            mask, bbox = data["mask"], np.asarray(data["bbox"], dtype=np.int64)
            provenance = json.loads(str(data["provenance"].item()))
        if mask.ndim != 3 or mask.dtype.kind not in "bu" or bbox.shape != (3, 2):
            return "invalid", f"consensus_npz_shape_dtype_invalid:{rel}", [], 0
        if tuple((bbox[:, 1]-bbox[:, 0]).tolist()) != mask.shape:
            return "invalid", f"consensus_bbox_shape_mismatch:{rel}", [], 0
        if provenance.get("patient_id") != row["patient_id"] or provenance.get("series_uid") != row["series_uid"]:
            return "invalid", f"consensus_provenance_uid_mismatch:{rel}", [], 0
        if provenance.get("uid_audit") != "all referenced SOP UIDs matched":
            return "invalid", f"consensus_uid_audit_unverified:{rel}", [], 0
        if provenance.get("reader_vote_threshold") != ">50%" or provenance.get("mask_source") != "pylidc consensus-aligned boolean masks":
            return "invalid", f"consensus_source_or_threshold_unverified:{rel}", [], 0
        if m2 and all(k in m2 and m2[k] not in ("", None) for k in ("rows", "cols", "n_slices")):
            dimensions = (int(float(m2["rows"])), int(float(m2["cols"])), int(float(m2["n_slices"])))
            if any(bbox[i, 0] < 0 or bbox[i, 1] > dimensions[i] for i in range(3)):
                return "invalid", f"consensus_bbox_outside_m2_geometry:{rel}", [], 0
        count = int(mask.sum())
        if count == 0:
            return "empty", f"consensus_gt50_empty_unverified:{rel}", [], 0
        voxel_count += count
        collected.append(str(path.relative_to(ROOT)).replace("\\", "/"))
    return "verified", "", collected, voxel_count


def finalize_manifest(
    *, seed_csv: Path, m2_csv: Path, qc_csv: Path, annotation_csv: Path,
    annotation_root: Path, qc_root: Path, output_csv: Path, split_csv: Path | None = None,
) -> dict[str, Any]:
    seed_csv, m2_csv, qc_csv, annotation_csv = map(rooted, (seed_csv, m2_csv, qc_csv, annotation_csv))
    annotation_root, qc_root, output_csv = map(rooted, (annotation_root, qc_root, output_csv))
    if split_csv is not None:
        split_csv = rooted(split_csv)
    seed = read_csv(seed_csv)
    m2_rows = read_csv(m2_csv)
    qc_rows = read_csv(qc_csv)
    ann_rows = read_csv(annotation_csv)
    seed_by_uid = exact_uid_map(seed, "series_uid", "cohort seed manifest")
    available_uids = {r["series_uid"] for r in seed if r["source_status"] == "available"}
    m2_by_uid = exact_uid_map(m2_rows, "series_uid", "full M2 geometry output")
    annotation_by_uid = exact_uid_map(ann_rows, "series_uid", "annotation mask manifest")
    require_exact_uids(m2_by_uid, available_uids, "M2 vs available cohort")
    qc_by_uid = validate_qc_rows(qc_rows, m2_by_uid, available_uids, seed_by_uid)
    for uid, row in m2_by_uid.items():
        if row["patient_id"] != seed_by_uid[uid]["patient_id"]:
            raise ValueError(f"M2 Patient ID mismatch for UID {uid}")

    cohort_count = len(seed)
    digest = seed[0]["cohort_uid_sha256"]
    if any(int(r["cohort_source_uid_count"]) != cohort_count or r["cohort_uid_sha256"] != digest for r in seed):
        raise ValueError("cohort seed is a subset or has inconsistent full-cohort provenance")
    result_rows = []
    split_by_patient = {}
    if split_csv is not None:
        split_rows = read_csv(split_csv)
        for row in split_rows:
            patient, split = row["patient_id"], row["split"]
            if patient in split_by_patient:
                raise ValueError(f"duplicate Patient ID in new eligible split: {patient}")
            if split not in {"train", "validation", "test"}:
                raise ValueError(f"invalid split value for {patient}: {split}")
            split_by_patient[patient] = split
    for base in seed:
        uid, patient = base["series_uid"], base["patient_id"]
        reasons: list[str] = []
        m2 = m2_by_uid.get(uid)
        qc = qc_by_uid.get(uid)
        ann = annotation_by_uid.get(uid)
        if base["source_status"] != "available":
            qc_status, qc_reason = "NOT_ASSESSED", "dicom_unavailable_in_download_report"
            m2_status, padding_status, hu_status = "NOT_ASSESSED", "unavailable", "unavailable"
            reasons.append("dicom_unavailable_in_download_report")
        else:
            if m2 is None or str(m2.get("ok", "")).lower() != "true":
                m2_status = "REVIEW"
                reasons.append("m2_geometry_or_read_failure:" + str((m2 or {}).get("loi", "missing_m2_row")))
            else:
                m2_status = "PASS"
            qc_status = qc.get("qc_status", "REVIEW") if qc else "REVIEW"
            qc_reason = qc.get("qc_reason", "missing_m3_row") if qc else "missing_m3_row"
            padding_status = qc.get("padding_status", "unavailable") if qc else "unavailable"
            hu_status = qc.get("hu_transform_status", "unavailable") if qc else "unavailable"
            if qc_status.upper() not in {"PASS", "WARNING"}:
                reasons.append("qc_" + qc_status.lower())
            if padding_status not in ACCEPTABLE_PADDING_STATUSES:
                reasons.append("padding_" + padding_status)
            if hu_status != "verified":
                reasons.append("hu_transform_" + hu_status)
        assigned_split = resolve_patient_split(patient, split_by_patient) if split_csv is not None else base["split"]
        if not assigned_split:
            reasons.append("patient_not_assigned_in_training_split" if split_csv is not None
                           else "patient_missing_from_approved_split")
        mask_status, mask_reason, mask_paths, mask_voxels = ("missing", "annotation_manifest_row_missing", [], 0)
        if ann is not None:
            mask_status, mask_reason, mask_paths, mask_voxels = _consensus_status(ann, annotation_root, m2)
        if mask_status != "verified":
            point_only_reason = (ann or {}).get("annotation_failure_reason", "")
            reasons.append(point_only_reason if "xml_point_only_no_contour" in point_only_reason else mask_reason)
        eligible = (base["source_status"] == "available" and m2_status == "PASS"
                    and qc_status.upper() in {"PASS", "WARNING"} and padding_status in ACCEPTABLE_PADDING_STATUSES
                    and hu_status == "verified" and bool(assigned_split) and mask_status == "verified")
        row = {
            **base,
            "split": assigned_split,
            "legacy_split": base.get("legacy_split", base.get("split", "")),
            "split_assignment_source": "eligible_patient_split_manifest" if split_csv is not None and assigned_split else base.get("split_assignment_source", "unassigned"),
            "m2_status": m2_status,
            "m2_reason": str((m2 or {}).get("loi", "")) if m2 else "",
            "m2_spacing_xyz": json.dumps([
                float(m2.get("spacing_x")), float(m2.get("spacing_y")), float(m2.get("dz_median"))
            ]) if m2 and m2.get("spacing_x") and m2.get("spacing_y") and m2.get("dz_median") else "",
            "m2_shape_zyx": json.dumps([int(float(m2.get("n_slices"))), int(float(m2.get("rows"))), int(float(m2.get("cols")))]) if m2 and all(m2.get(k) for k in ("n_slices", "rows", "cols")) else "",
            "qc_run": str(qc_csv.relative_to(ROOT)).replace("\\", "/"),
            "qc_preprocessing_version": qc.get("preprocessing_version", "") if qc else "",
            "qc_cache_schema_version": qc.get("cache_schema_version", "") if qc else "",
            "qc_status": qc_status, "qc_reason": qc_reason,
            "padding_status": padding_status, "hu_transform_status": hu_status,
            "padding_artifact_dir": str((qc_root / QC_VERSION_TAG / f"padding_masks_{QC_VERSION_TAG}" / patient / uid).relative_to(ROOT)).replace("\\", "/") if base["source_status"] == "available" else "",
            "annotation_uid_status": ann.get("uid_status", "missing") if ann else "missing",
            "annotation_status": ann.get("mask_status", "missing") if ann else "missing",
            "annotation_reason": (ann.get("annotation_failure_reason") or ann.get("reason", "")) if ann else "",
            "consensus_mask_files": json.dumps(mask_paths),
            "consensus_mask_status": mask_status, "consensus_mask_voxels_crop_sum": mask_voxels,
            "annotation_source": "consensus_gt50_union_of_existing_nodule_masks" if mask_status == "verified" else "",
            "eligible": str(bool(eligible)).lower(), "exclusion_reason": ";".join(dict.fromkeys(reasons)),
        }
        result_rows.append(row)
    if len(result_rows) != cohort_count:
        raise ValueError("canonical manifest does not cover full source cohort")
    require_exact_uids((r["series_uid"] for r in result_rows), (r["series_uid"] for r in seed), "canonical input manifest")
    validate_full_manifest(result_rows, cohort_count, digest, seed_by_uid,
                           allow_split_reassignment=split_csv is not None)
    fieldnames = list(result_rows[0])
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_rows(output_csv, fieldnames, result_rows)
    eligible_rows = [r for r in result_rows if r["eligible"] == "true"]
    return {
        "cohort_rows": len(result_rows), "cohort_patients": len({r["patient_id"] for r in result_rows}),
        "available_dicom_uids": len(available_uids), "qc_uid_count": len(qc_by_uid),
        "eligible_series": len(eligible_rows), "excluded_series": len(result_rows)-len(eligible_rows),
        "eligible_by_split": {s: sum(r["split"] == s for r in eligible_rows) for s in ("train", "validation", "test")},
        "manifest_path": str(output_csv.relative_to(ROOT)).replace("\\", "/"),
        "qc_root": str(qc_root.relative_to(ROOT)).replace("\\", "/"),
        "qc_run_version": QC_VERSION_TAG,
        "split_source": str(split_csv.relative_to(ROOT)).replace("\\", "/") if split_csv else "approved_split_from_seed",
        "uid_sha256": digest,
    }


def write_rows(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    seed_p = sub.add_parser("seed")
    seed_p.add_argument("--download-report", type=Path, default=None)
    seed_p.add_argument("--tcia-manifest", type=Path, required=True)
    seed_p.add_argument("--tcia-metadata", type=Path, required=True)
    seed_p.add_argument("--pilot-index", type=Path, default=None)
    seed_p.add_argument("--split-csv", type=Path, default=None)
    seed_p.add_argument("--raw-root", type=Path, required=True)
    seed_p.add_argument("--raw-inventory-csv", type=Path, required=True)
    seed_p.add_argument("--seed-csv", type=Path, required=True)
    seed_p.add_argument("--available-index-csv", type=Path, required=True)
    seed_p.add_argument("--discrepancy-csv", type=Path, required=True)
    final = sub.add_parser("finalize")
    final.add_argument("--seed-csv", type=Path, required=True)
    final.add_argument("--m2-csv", type=Path, required=True)
    final.add_argument("--qc-csv", type=Path, required=True)
    final.add_argument("--annotation-csv", type=Path, required=True)
    final.add_argument("--annotation-root", type=Path, required=True)
    final.add_argument("--qc-root", type=Path, required=True)
    final.add_argument("--output-csv", type=Path, required=True)
    final.add_argument("--split-csv", type=Path, default=None)
    args = parser.parse_args()
    if args.command == "seed":
        summary = build_seed(**{k.replace("-", "_"): getattr(args, k.replace("-", "_")) for k in (
            "download_report", "tcia_manifest", "tcia_metadata", "pilot_index", "split_csv", "raw_root", "raw_inventory_csv",
            "seed_csv", "available_index_csv", "discrepancy_csv")})
    else:
        summary = finalize_manifest(**{k: getattr(args, k) for k in (
            "seed_csv", "m2_csv", "qc_csv", "annotation_csv", "annotation_root", "qc_root", "output_csv", "split_csv")})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
