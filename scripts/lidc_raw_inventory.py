"""Inventory raw LIDC DICOM headers and compare exact Series/SOP UIDs to source rosters."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pydicom

ROOT = Path(__file__).resolve().parents[1]
HEADER_TAGS = ["PatientID", "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "Modality"]
SKIP_DIRS = {"venv", ".venv", ".git", ".downloading", "__pycache__"}


def _rel_or_abs(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def _resolve_inv_path(raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (ROOT / p)


def classify_availability(*, actual: int, unique_sops: int, expected: int,
                          patient_ok: bool, study_ok: bool, modality_ok: bool,
                          header_ok: bool = True) -> str:
    """Classify disk evidence independently from the historical download merge state."""
    if actual == 0:
        return "absent_local"
    if not (header_ok and actual == unique_sops and patient_ok and study_ok and modality_ok):
        return "inconsistent_or_duplicate"
    if expected > actual:
        return "partial"
    if expected and actual == expected:
        return "complete_count_uid_unique"
    if expected and actual > expected:
        return "count_exceeds_roster"
    return "observed_no_expected_count"


def classify_sop_reference(series_uid: str, sop_uid: str,
                           known_pairs: set[tuple[str, str]]) -> str:
    """Classify an exact XML (Series UID, SOP UID) reference without fuzzy remapping."""
    if (series_uid, sop_uid) in known_pairs:
        return "matched"
    local_series = {series for series, _ in known_pairs}
    sop_series = {series for series, sop in known_pairs if sop == sop_uid}
    if series_uid not in local_series:
        return "series_uid_absent_local"
    if sop_series:
        return "sop_uid_found_in_other_series"
    return "sop_uid_missing_in_series"


def inventory(raw_root: Path, out_dir: Path) -> dict[str, Any]:
    raw_root, out_dir = raw_root.resolve(), out_dir.resolve()
    files = sorted(
        path
        for path in raw_root.rglob("*.dcm")
        if not any(part in SKIP_DIRS for part in path.relative_to(raw_root).parts[:-1])
    )
    records: list[dict[str, str]] = []
    errors = []
    by_sop: dict[str, list[dict[str, str]]] = defaultdict(list)
    by_series: dict[str, list[dict[str, str]]] = defaultdict(list)
    for path in files:
        rel = _rel_or_abs(path)
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True, specific_tags=HEADER_TAGS)
            record = {"patient_id": str(getattr(ds, "PatientID", "")),
                      "study_uid": str(getattr(ds, "StudyInstanceUID", "")),
                      "series_uid": str(getattr(ds, "SeriesInstanceUID", "")),
                      "sop_uid": str(getattr(ds, "SOPInstanceUID", "")),
                      "modality": str(getattr(ds, "Modality", "")),
                      "path": rel, "header_read_status": "ok", "error": ""}
            if not record["series_uid"] or not record["sop_uid"]:
                record["header_read_status"] = "missing_required_uid"
                errors.append({"path": rel, "error": "missing_series_or_sop_uid"})
            records.append(record)
            if record["series_uid"]:
                by_series[record["series_uid"]].append(record)
            if record["sop_uid"]:
                by_sop[record["sop_uid"]].append(record)
        except Exception as exc:  # inventory must retain unreadable paths
            errors.append({"path": rel, "error": f"{type(exc).__name__}:{exc}"})
            records.append({"patient_id": "", "study_uid": "", "series_uid": "", "sop_uid": "",
                            "modality": "", "path": rel, "header_read_status": "error",
                            "error": f"{type(exc).__name__}:{exc}"})

    series_rows = []
    for uid, group in sorted(by_series.items()):
        counts = {key: sorted({r[key] for r in group}) for key in ("patient_id", "study_uid", "modality")}
        sops = [r["sop_uid"] for r in group if r["sop_uid"]]
        series_rows.append({"series_uid": uid, "patient_ids": "|".join(counts["patient_id"]),
                            "study_uids": "|".join(counts["study_uid"]), "modalities": "|".join(counts["modality"]),
                            "actual_dicom_files": len(group), "unique_sop_uids": len(set(sops)),
                            "duplicate_sop_count_within_series": len(sops) - len(set(sops)),
                            "patient_study_modality_consistent": str(all(len(v) == 1 for v in counts.values())).lower(),
                            "paths": ";".join(r["path"] for r in group)})
    duplicate_sop = [{"sop_uid": sop, "occurrences": len(group),
                      "series_uids": "|".join(sorted({r["series_uid"] for r in group})),
                      "paths": ";".join(r["path"] for r in group)}
                     for sop, group in sorted(by_sop.items()) if len(group) > 1]

    out_dir.mkdir(parents=True, exist_ok=True)
    _write(out_dir / "raw_dicom_header_inventory.csv", list(records[0]) if records else HEADER_TAGS, records)
    _write(out_dir / "raw_series_inventory.csv", list(series_rows[0]) if series_rows else ["series_uid"], series_rows)
    _write(out_dir / "raw_header_errors.csv", ["path", "error"], errors)
    _write(out_dir / "raw_duplicate_sop_uids.csv", ["sop_uid", "occurrences", "series_uids", "paths"], duplicate_sop)
    report = {"raw_root": str(raw_root), "dicom_paths_observed": len(files),
              "headers_read_ok": sum(r["header_read_status"] == "ok" for r in records),
              "header_errors": len(errors), "series_uids_observed": len(by_series),
              "duplicate_sop_uids": len(duplicate_sop), "series_with_patient_study_modality_inconsistency":
                  sum(r["patient_study_modality_consistent"] == "false" for r in series_rows)}
    (out_dir / "raw_inventory_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {"records": records, "series_rows": series_rows, "duplicate_sop_rows": duplicate_sop,
            "errors": errors, "summary": report}


def _write(path: Path, fields: list[str], values: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(values)


def audit_roster(inventory_result: dict[str, Any], tcia_path: Path, metadata_path: Path,
                 download_path: Path | None, out_path: Path) -> list[dict[str, str]]:
    def load(path: Path) -> list[dict[str, str]]:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))

    lines = tcia_path.read_text(encoding="utf-8").splitlines()
    marker = next((i for i, ln in enumerate(lines) if ln.strip().startswith("ListOfSeriesToDownload")), -1)
    tcia_uids = (
        {ln.strip() for ln in lines[marker + 1 :] if ln.strip()}
        if marker >= 0
        else {ln.strip() for ln in lines if ln.strip().startswith("1.3.6.1.4.1.")}
    )
    metadata = {r.get("SeriesInstanceUID") or r.get("Series Instance UID", ""): r for r in load(metadata_path)}
    download = (
        {r["Series Instance UID"]: r for r in load(download_path)}
        if download_path is not None and download_path.is_file()
        else {}
    )
    raw_series = {r["series_uid"]: r for r in inventory_result["series_rows"]}
    by_series: dict[str, list[dict[str, str]]] = defaultdict(list)
    by_sop: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in inventory_result["records"]:
        if r["series_uid"]:
            by_series[r["series_uid"]].append(r)
        if r["sop_uid"]:
            by_sop[r["sop_uid"]].append(r)

    rows = []
    for uid in sorted(tcia_uids):
        meta, report = metadata.get(uid, {}), download.get(uid, {})
        observed = by_series.get(uid, [])
        actual = len(observed)
        unique_sops = {r["sop_uid"] for r in observed if r["sop_uid"]}
        expected_raw = (
            report.get("Image Count")
            or meta.get("ImageCount")
            or meta.get("Image Count")
            or meta.get("Number of Images")
            or 0
        )
        expected = int(float(expected_raw))
        expected_patient = meta.get("PatientID") or meta.get("Patient ID") or report.get("Patient ID", "")
        expected_study = meta.get("StudyInstanceUID") or meta.get("Study Instance UID", "")
        observed_patients = {r["patient_id"] for r in observed if r["patient_id"]}
        observed_studies = {r["study_uid"] for r in observed if r["study_uid"]}
        observed_modalities = {r["modality"] for r in observed if r["modality"]}
        sop_cross_series = sorted({r["series_uid"] for sop in unique_sops for r in by_sop[sop]
                                   if r["series_uid"] != uid})
        status = classify_availability(actual=actual, unique_sops=len(unique_sops), expected=expected,
                                       patient_ok=not actual or (len(observed_patients) == 1 and expected_patient in observed_patients),
                                       study_ok=len(observed_studies) == 1 and bool(observed_studies),
                                       modality_ok=observed_modalities == {"CT"},
                                       header_ok=all(r["header_read_status"] == "ok" for r in observed))
        actual_size_bytes = sum(_resolve_inv_path(r["path"]).stat().st_size for r in observed)
        source_size_raw = meta.get("FileSize") or meta.get("File Size") or 0
        source_size_bytes = int(float(source_size_raw)) if source_size_raw else 0
        merge_state = report.get("_merge") or ("both" if status == "complete_count_uid_unique" else "left_only")
        rows.append({"series_uid": uid, "patient_id_expected": expected_patient,
                     "patient_id_observed": "|".join(sorted(observed_patients)),
                     "study_uid_expected": expected_study,
                     "study_uid_observed": "|".join(sorted(observed_studies)),
                     "expected_file_count_download_report": str(expected), "actual_dicom_file_count": str(actual),
                     "unique_sop_uid_count": str(len(unique_sops)), "duplicate_sop_count": str(actual-len(unique_sops)),
                     "observed_modality": "|".join(sorted(observed_modalities)),
                     "download_report_merge": merge_state, "availability_decision": status,
                     "sop_uid_found_in_other_series": "|".join(sop_cross_series),
                     "source_metadata_file_size": str(source_size_bytes) if source_size_bytes else "",
                     "actual_file_size_bytes": str(actual_size_bytes),
                     "source_file_size_delta_bytes": str(actual_size_bytes - source_size_bytes) if source_size_bytes else ""})
    _write(out_path, list(rows[0]) if rows else ["series_uid"], rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data/raw/LIDC-IDRI/lidc_idri")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tcia", type=Path, default=ROOT / "data/manifests/pilot_100.tcia")
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/raw/LIDC-IDRI/metadata/metadata.csv")
    parser.add_argument("--download-report", type=Path, default=None)
    args = parser.parse_args()
    result = inventory(args.raw_root, args.out_dir)
    rows = audit_roster(result, args.tcia, args.metadata, args.download_report,
                        args.out_dir / "roster_vs_raw_inventory.csv")
    observed_uids = {x["series_uid"] for x in result["series_rows"]}
    selected_uids = {r["series_uid"] for r in rows}
    print(json.dumps({**result["summary"], "roster_uids": sum(r["series_uid"] in observed_uids for r in rows),
                      "roster_series_rows": len(rows),
                      "unselected_local_series_count": len(observed_uids - selected_uids),
                      "availability_counts": dict(Counter(r["availability_decision"] for r in rows))}, indent=2))


if __name__ == "__main__":
    main()
