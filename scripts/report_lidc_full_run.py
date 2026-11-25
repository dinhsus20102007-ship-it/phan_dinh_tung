"""Write compact coverage, exclusions, and focused XML/DICOM audit reports."""

from __future__ import annotations

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from day1_m3_hu_check import (  # noqa: E402
    ACCEPTABLE_PADDING_STATUSES,
    CACHE_SCHEMA_VERSION,
    PREPROCESSING_VERSION,
)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_rows(path: Path, values: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]) if values else ["series_uid"])
        writer.writeheader()
        writer.writerows(values)


def _tag(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1].lower()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging-root", type=Path, required=True)
    args = parser.parse_args()
    run = args.staging_root.resolve()
    rows = read_rows(run / "cohort_input_manifest.csv")
    ann = read_rows(run / "annotations" / "annotation_mask_manifest.csv")
    split_rows = read_rows(run / "patient_split_data_seed42.csv")
    exports = {r["series_uid"]: r for name in ("train", "validation", "test")
               for r in read_rows(run / "export" / "manifests" / f"{name}.csv")}
    ann_by_uid = {r["series_uid"]: r for r in ann}
    series_fields = ["patient_id", "series_uid", "expected_n_files", "expected_n_files_source",
                     "actual_n_files", "unique_sop_uid_count", "availability_decision_source",
                     "raw_availability_status", "download_merge_status", "report_disk_discrepancy",
                     "m2_status", "m2_reason", "qc_status", "qc_reason", "padding_status",
                     "hu_transform_status", "annotation_uid_status", "annotation_status",
                     "annotation_reason", "consensus_mask_status", "split", "eligible", "exclusion_reason"]
    write_rows(run / "series_status_audit.csv", [{k: r.get(k, "") for k in series_fields} for r in rows])

    raw_complete = [r for r in rows if r["raw_availability_status"] == "complete_count_uid_unique"]
    m2_pass = [r for r in rows if r["m2_status"] == "PASS"]
    qc_pass = [r for r in rows if r["qc_status"] in {"PASS", "WARNING"}]
    qc_version_key = f"pre{PREPROCESSING_VERSION}_schema{CACHE_SCHEMA_VERSION}_completed_series"
    qc_version_complete = [
        r for r in rows
        if r["qc_preprocessing_version"] in {str(PREPROCESSING_VERSION), f"{PREPROCESSING_VERSION}.0"}
        and r["qc_cache_schema_version"] in {str(CACHE_SCHEMA_VERSION), f"{CACHE_SCHEMA_VERSION}.0"}
    ]
    qc_padding_pass = [r for r in rows if r["qc_status"] in {"PASS", "WARNING"}
                       and r["padding_status"] in ACCEPTABLE_PADDING_STATUSES
                       and r["hu_transform_status"] == "verified"]
    mask_valid = [r for r in rows if r["consensus_mask_status"] == "verified"]
    assigned = [r for r in rows if r["split"]]
    reason_counts = Counter()
    for r in rows:
        reason_counts.update(set(filter(None, r["exclusion_reason"].split(";"))))
    split_summary = {name: {"series": sum(r["split"] == name and r["eligible"] == "true" for r in rows),
                            "patients": sum(r["split"] == name for r in split_rows)}
                     for name in ("train", "validation", "test")}
    coverage = {
        "cohort_series": len(rows), "cohort_patients": len({r["patient_id"] for r in rows}),
        "raw_complete_series": len(raw_complete), "m2_geometry_pass_series": len(m2_pass),
        qc_version_key: len(qc_version_complete),
        "m3_not_run_after_m2_failure_series": len(rows) - len(qc_version_complete),
        "qc_pass_or_warning_series": len(qc_pass), "qc_and_padding_hu_verified_series": len(qc_padding_pass),
        "consensus_mask_valid_series": len(mask_valid), "series_with_any_split_assignment": len(assigned),
        "training_eligible_series": sum(r["eligible"] == "true" for r in rows),
        "exported_series": len(exports), "exported_by_split": split_summary,
        "qc_status_counts": dict(Counter(r["qc_status"] for r in rows)),
        "annotation_manifest_status_counts": dict(Counter(r["mask_status"] for r in ann)),
        "annotation_uid_status_counts": dict(Counter(r["uid_status"] for r in ann)),
        "reader_annotations_total": sum(int(r["n_reader_annotations"] or 0) for r in ann),
        "pylidc_series_rows": len(ann), "exclusion_reason_counts_overlapping": dict(reason_counts),
    }
    (run / "cohort_coverage_summary.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")

    audit = read_rows(run / "qc" / "annotation_uid_audit.csv")
    focus = []
    for r in rows:
        if r["patient_id"] in {"LIDC-IDRI-0548", "LIDC-IDRI-0618", "LIDC-IDRI-0683", "LIDC-IDRI-0916", "LIDC-IDRI-0952", "LIDC-IDRI-0365"}:
            m = ann_by_uid.get(r["series_uid"], {})
            xml_names = sorted({a["xml_file"] for a in audit if a["series_uid"] == r["series_uid"]})
            edge_count = 0
            for name in xml_names:
                xroot = ET.parse(ROOT / Path(name.replace("\\", "/"))).getroot()
                edge_count += sum(_tag(e) == "edgemap" for e in xroot.iter())
            focus.append({"record_type": "cohort_series", "source_xml_file": ";".join(xml_names),
                          "patient_id": r["patient_id"], "series_uid": r["series_uid"],
                          "expected_files": r["expected_n_files"], "observed_files": r["actual_n_files"],
                          "unique_sop_uids": r["unique_sop_uid_count"], "report_merge": r["download_merge_status"],
                          "expected_count_source": r["expected_n_files_source"],
                          "availability_decision_source": r["availability_decision_source"],
                          "raw_status": r["raw_availability_status"], "m2_status": r["m2_status"],
                          "qc_status": r["qc_status"], "padding_status": r["padding_status"],
                          "xml_nodule_records": m.get("xml_nodule_records", ""),
                          "xml_edgeMap_entries": str(edge_count),
                          "xml_roi_count": m.get("xml_roi_count", ""),
                          "xml_point_only_roi_count": m.get("xml_point_only_roi_count", ""),
                          "xml_contour_roi_count": m.get("xml_contour_roi_count", ""),
                          "reader_annotations": m.get("n_reader_annotations", ""),
                          "mask_status": r["consensus_mask_status"], "annotation_reason": r["annotation_reason"],
                          "split": r["split"], "eligible": r["eligible"], "exclusion_reason": r["exclusion_reason"]})

    for xml_rel in ("data/raw/LIDC-XML/tcia-lidc-xml/187/108.xml",
                    "data/raw/LIDC-XML/tcia-lidc-xml/157/160.xml"):
        xml_path = ROOT / xml_rel
        if not xml_path.is_file():
            continue
        xml_root = ET.parse(xml_path).getroot()
        series = next((e.text.strip() for e in xml_root.iter() if _tag(e) == "seriesinstanceuid" and e.text), "")
        sop_refs = {e.text.strip() for e in xml_root.iter()
                    if _tag(e) in {"imagesop_uid", "sopinstanceuid", "sop_instance_uid"} and e.text}
        refs = [r for r in audit if r["xml_file"].replace("\\", "/").endswith(xml_rel.replace("\\", "/")) and r["sop_uid"]]
        focus.append({"record_type": "xml_only_case", "source_xml_file": xml_rel,
                      "patient_id": "", "series_uid": series, "expected_files": "", "observed_files": "",
                      "unique_sop_uids": "", "report_merge": "", "raw_status": "",
                      "m2_status": "not_in_selected_cohort", "qc_status": "not_in_selected_cohort",
                      "padding_status": "", "xml_nodule_records": str(sum(_tag(e) == "unblindedreadnodule" for e in xml_root.iter())),
                      "xml_edgeMap_entries": str(sum(_tag(e) == "edgemap" for e in xml_root.iter())),
                      "xml_roi_count": "", "xml_point_only_roi_count": "",
                      "xml_contour_roi_count": "", "reader_annotations": "not queried (Series UID unavailable)",
                      "mask_status": "not_created", "annotation_reason": "xml_series_uid_audit_only",
                      "split": "", "eligible": "false",
                      "exclusion_reason": f"{len(sop_refs)} exact SOP references; audit={dict(Counter(r['status'] for r in refs))}"})
    write_rows(run / "annotation_focus_cases.csv", focus)
    print(json.dumps(coverage, indent=2))


if __name__ == "__main__":
    main()
