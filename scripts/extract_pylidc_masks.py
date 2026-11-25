"""Create per-annotation and strict-majority masks for UID-verified pylidc scans."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd


@contextmanager
def _pylidc_numpy_compat():
    """Provide removed NumPy scalar aliases only while pylidc 0.2.3 code is executing."""
    aliases = {"int": int, "float": float, "bool": bool}
    missing = {name: value for name, value in aliases.items() if not hasattr(np, name)}
    for name, value in missing.items():
        setattr(np, name, value)
    try:
        yield
    finally:
        for name in missing:
            delattr(np, name)


def strict_majority(reader_masks):
    """A voxel is positive only when more than half the contributing readers marked it."""
    stack = np.asarray(reader_masks, dtype=bool)
    if stack.ndim < 2 or stack.shape[0] == 0:
        raise ValueError("reader_masks must contain at least one equally shaped mask")
    return stack.mean(axis=0) > 0.5


def xml_roi_contour_counts(root):
    """Return ROI count, point-only ROIs, and polygon-like ROIs from LIDC XML."""
    roi_count = point_only = contour = 0
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1].lower() != "roi":
            continue
        edges = [child for child in element.iter()
                 if child.tag.rsplit("}", 1)[-1].lower() == "edgemap"]
        if edges:
            roi_count += 1
            point_only += len(edges) == 1
            contour += len(edges) >= 3
    return roi_count, point_only, contour


def extract_masks(uid_audit_csv, output_dir, patient_ids=None):
    """Keep every pylidc scan in the report; write no masks for UID-incomplete scans."""
    import pylidc as pl
    from pylidc.utils import consensus

    audit = pd.read_csv(uid_audit_csv, dtype=str).fillna("")
    scans = pl.query(pl.Scan).all()
    wanted = set(patient_ids or [])
    rows = []
    out = Path(output_dir)
    for scan in scans:
        if wanted and scan.patient_id not in wanted:
            continue
        refs = audit[audit.series_uid == str(scan.series_instance_uid)]
        statuses = set(refs.status)
        uid_ok = bool(len(refs)) and statuses == {"matched"}
        xml_nodules, xml_non_nodules, xml_errors = 0, 0, 0
        xml_rois, xml_point_only_rois, xml_contour_rois = 0, 0, 0
        for xml_file in refs.xml_file.unique():
            try:
                root = ET.parse(xml_file).getroot()
                for element in root.iter():
                    tag = element.tag.rsplit("}", 1)[-1].lower()
                    xml_nodules += tag == "unblindedreadnodule"
                    xml_non_nodules += tag == "nonnodule"
                roi_count, point_count, contour_count = xml_roi_contour_counts(root)
                xml_rois += roi_count
                xml_point_only_rois += point_count
                xml_contour_rois += contour_count
            except (ET.ParseError, OSError):
                xml_errors += 1
        base = {"patient_id": scan.patient_id, "series_uid": scan.series_instance_uid,
                "study_uid": scan.study_instance_uid, "n_annotation_refs": len(refs),
                "xml_nodule_records": xml_nodules, "xml_non_nodule_records": xml_non_nodules,
                "xml_roi_count": xml_rois, "xml_point_only_roi_count": xml_point_only_rois,
                "xml_contour_roi_count": xml_contour_rois,
                "xml_parse_errors": xml_errors,
                "uid_status": "matched" if uid_ok else ("missing_audit" if refs.empty else ";".join(sorted(statuses))),
                "n_reader_annotations": len(scan.annotations), "n_nodules": 0,
                "mask_status": "not_created_uid_mismatch" if not uid_ok else "no_nodule_annotations",
                "annotation_failure_reason": "uid_audit_not_fully_matched" if not uid_ok else "",
                "mask_files": "", "reason": ""}
        if not uid_ok:
            rows.append(base)
            continue
        if not scan.annotations:
            if xml_nodules and xml_rois and xml_point_only_rois == xml_rois:
                base["annotation_failure_reason"] = "xml_point_only_no_contour;pylidc_import_has_zero_reader_annotations"
            elif xml_nodules:
                base["annotation_failure_reason"] = "xml_nodule_records_not_indexed_by_pylidc;xml_requires_review"
            rows.append(base)
            continue
        try:
            with _pylidc_numpy_compat():
                groups = scan.cluster_annotations()
            written = []
            for nodule_idx, anns in enumerate(groups):
                if not anns:
                    continue
                # pylidc supplies one Annotation per reader; keep every one separately.
                with _pylidc_numpy_compat():
                    _, bbox, reader_masks = consensus(anns, clevel=0.0, ret_masks=True)
                stack = np.stack(reader_masks, axis=0).astype(bool)
                for ann_pos, (ann, mask) in enumerate(zip(anns, stack)):
                    rel = Path(scan.patient_id) / str(scan.series_instance_uid) / \
                        f"nodule_{nodule_idx:03d}_annotation_{ann.id}.npz"
                    target = out / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(target, mask=mask,
                                        bbox=np.asarray([[s.start, s.stop] for s in bbox], dtype=np.int32),
                                        provenance=np.asarray(json.dumps({
                                            "patient_id": scan.patient_id,
                                            "series_uid": scan.series_instance_uid,
                                            "study_uid": scan.study_instance_uid,
                                            "pylidc_annotation_id": ann.id,
                                            "pylidc_nodule_id": ann._nodule_id,
                                            "reader_annotation_index_in_nodule": ann_pos,
                                            "reader_id": None,
                                            "source_xml_files": sorted(refs.xml_file.unique().tolist()),
                                            "uid_audit": "all referenced SOP UIDs matched",
                                            "mask_source": "pylidc.Annotation.boolean_mask",
                                        }, sort_keys=True)))
                    written.append(str(rel))
                # Use strict > 50% of the reader annotations, not pylidc's >= clevel rule.
                consensus_mask = strict_majority(stack)
                rel = Path(scan.patient_id) / str(scan.series_instance_uid) / f"nodule_{nodule_idx:03d}_consensus_gt50.npz"
                target = out / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(target, mask=consensus_mask,
                                    bbox=np.asarray([[s.start, s.stop] for s in bbox], dtype=np.int32),
                                    provenance=np.asarray(json.dumps({
                                        "patient_id": scan.patient_id,
                                        "series_uid": scan.series_instance_uid,
                                        "study_uid": scan.study_instance_uid,
                                        "pylidc_annotation_ids": [ann.id for ann in anns],
                                        "pylidc_nodule_id": [ann._nodule_id for ann in anns],
                                        "reader_vote_threshold": ">50%",
                                        "reader_count": len(anns),
                                        "reader_identity_source": "one pylidc Annotation per reader; ID unavailable",
                                        "source_xml_files": sorted(refs.xml_file.unique().tolist()),
                                        "uid_audit": "all referenced SOP UIDs matched",
                                        "mask_source": "pylidc consensus-aligned boolean masks",
                                    }, sort_keys=True)))
                written.append(str(rel))
            base.update(n_nodules=len(groups), mask_status="created" if written else "no_nodule_annotations",
                        mask_files=";".join(written))
        except Exception as exc:
            # Series remains represented; no partial output is described as successful.
            base.update(mask_status="mask_error", reason=f"{type(exc).__name__}:{str(exc)[:300]}")
        rows.append(base)
    report = pd.DataFrame(rows)
    report_path = out / "annotation_mask_manifest.csv"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(report_path, index=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uid-audit", default="metadata/annotation_uid_audit.csv")
    parser.add_argument("--out", default="metadata/annotation_masks_pre6_schema1")
    parser.add_argument("--patient-ids-file", type=Path,
                        help="Optional newline-separated Patient IDs; omit to process all pylidc scans.")
    args = parser.parse_args()
    patients = None
    if args.patient_ids_file:
        patients = [line.strip() for line in args.patient_ids_file.read_text(encoding="utf-8-sig").splitlines()
                    if line.strip()]
    report = extract_masks(args.uid_audit, args.out, patient_ids=patients)
    print(f"Scans retained: {len(report)}; mask status: {report.mask_status.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
