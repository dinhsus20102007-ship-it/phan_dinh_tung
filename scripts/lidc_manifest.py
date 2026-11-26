"""Create reproducible patient splits and audit LIDC XML annotation UIDs."""
from __future__ import annotations

import argparse
import csv
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd


def patient_splits(patient_ids, seed=42):
    patients = sorted({str(p).strip() for p in patient_ids if pd.notna(p) and str(p).strip()})
    shuffled = patients.copy()
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_train, n_val = int(n * .8), int(n * .1)
    assignments = {p: "train" for p in shuffled[:n_train]}
    assignments.update({p: "validation" for p in shuffled[n_train:n_train + n_val]})
    assignments.update({p: "test" for p in shuffled[n_train + n_val:]})
    return assignments


def write_split_manifest(index_csv, output_csv, seed=42):
    frame = pd.read_csv(index_csv)
    if "patient_id" not in frame:
        raise ValueError("Input index must contain patient_id")
    split = patient_splits(frame.patient_id, seed)
    frame["split"] = frame.patient_id.astype(str).map(split)
    frame["split_seed"] = seed
    sets = [set(frame.loc[frame.split == s, "patient_id"]) for s in ("train", "validation", "test")]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    return frame


def _tag_texts(element):
    for child in element.iter():
        tag = child.tag.rsplit("}", 1)[-1].lower()
        if child.text and child.text.strip():
            yield tag, child.text.strip()


def classify_sop_reference(series_uid, sop_uid, known_pairs):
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


def audit_xml_uids(xml_root, dicom_root, output_csv):
    """Audit XML image UIDs against DICOM headers (metadata only; pixel data is not read)."""
    import pydicom
    dicom_root = Path(dicom_root)
    known = {}
    header_errors = 0
    for dcm in dicom_root.rglob("*.dcm"):
        try:
            ds = pydicom.dcmread(str(dcm), stop_before_pixels=True, force=True,
                                 specific_tags=["PatientID", "SeriesInstanceUID", "SOPInstanceUID"])
            patient, series, sop = (str(getattr(ds, key, "")) for key in
                                    ("PatientID", "SeriesInstanceUID", "SOPInstanceUID"))
            if series and sop:
                known[(series, sop)] = patient
        except Exception:
            header_errors += 1
    series_by_sop = {}
    for (series_uid, sop_uid), patient_id in known.items():
        series_by_sop.setdefault(sop_uid, set()).add(series_uid)
    known_series = {series_uid for series_uid, _ in known}
    rows = []
    xml_files = sorted(Path(xml_root).rglob("*.xml"))
    for path in xml_files:
        try:
            root = ET.parse(path).getroot()
            values = list(_tag_texts(root))
            series_ids = sorted({v for tag, v in values if tag in {"seriesinstanceuid", "series_instance_uid"}})
            sop_ids = sorted({v for tag, v in values if tag in {"imagesop_uid", "sopinstanceuid", "sop_instance_uid"}})
            series_uid = series_ids[0] if len(series_ids) == 1 else ""
            patient_ids = sorted({v for tag, v in values if tag in {"patientid", "patient_id"}})
            xml_patient_id = patient_ids[0] if len(patient_ids) == 1 else ""
            # Emit every image reference; duplicate refs in one XML are collapsed.
            for sop_uid in sop_ids:
                found_patient = known.get((series_uid, sop_uid))
                other_series = series_by_sop.get(sop_uid, set())
                status = classify_sop_reference(series_uid, sop_uid, set(known))
                rows.append({"xml_file": str(path), "patient_id": xml_patient_id, "series_uid": series_uid,
                             "sop_uid": sop_uid, "status": status, "matched_patient_id": found_patient or "",
                             "observed_series_uids_for_sop": "|".join(sorted(other_series)),
                             "parse_error": ""})
            if not sop_ids:
                rows.append({"xml_file": str(path), "patient_id": xml_patient_id, "series_uid": series_uid,
                             "sop_uid": "", "status": "no_image_uid_found", "matched_patient_id": "",
                             "observed_series_uids_for_sop": "",
                             "parse_error": ""})
        except (ET.ParseError, OSError) as exc:
            rows.append({"xml_file": str(path), "patient_id": "", "series_uid": "", "sop_uid": "",
                         "status": "xml_read_error", "matched_patient_id": "",
                         "observed_series_uids_for_sop": "",
                         "parse_error": f"{type(exc).__name__}:{exc}"})
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["xml_file", "patient_id", "series_uid", "sop_uid", "status",
                                "matched_patient_id", "observed_series_uids_for_sop", "parse_error"]).to_csv(out, index=False)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    split = sub.add_parser("split")
    split.add_argument("--index", default="metadata/pilot_index.csv")
    split.add_argument("--out", default="metadata/patient_split_seed42.csv")
    split.add_argument("--seed", type=int, default=42)
    audit = sub.add_parser("audit-uids")
    audit.add_argument("--xml", default="data/raw/LIDC-XML")
    audit.add_argument("--dicom", default="data/raw/LIDC-IDRI/lidc_idri")
    audit.add_argument("--out", default="metadata/annotation_uid_audit.csv")
    args = parser.parse_args()
    if args.command == "split":
        df = write_split_manifest(args.index, args.out, args.seed)
        print(f"Wrote {len(df)} series for {df.patient_id.nunique()} patients to {args.out}")
    else:
        df = audit_xml_uids(args.xml, args.dicom, args.out)
        print(f"Audited {len(df)} annotation image references; statuses: {df.status.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
