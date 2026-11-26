"""Create a deterministic patient-level 70/15/15 split of verified trainable cases."""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from build_lidc_input_manifest import ACCEPTABLE_PADDING_STATUSES, _consensus_status, exact_uid_map, read_csv

ROOT = Path(__file__).resolve().parents[1]


def create_split(seed_csv: Path, m2_csv: Path, qc_csv: Path, annotation_csv: Path,
                 annotation_root: Path, output_csv: Path, seed: int = 42) -> dict:
    seed_rows, m2_rows, qc_rows, ann_rows = map(read_csv, (seed_csv, m2_csv, qc_csv, annotation_csv))
    m2 = exact_uid_map(m2_rows, "series_uid", "M2 full QC")
    qc = exact_uid_map(qc_rows, "series_uid", "M3 full QC")
    ann = exact_uid_map(ann_rows, "series_uid", "annotation manifest")
    patients: dict[str, dict] = {}
    excluded: dict[str, str] = {}
    for row in seed_rows:
        uid, patient = row["series_uid"], row["patient_id"]
        reasons = []
        q, g, a = qc.get(uid), m2.get(uid), ann.get(uid)
        if row["source_status"] != "available":
            reasons.append("raw_dicom_not_complete")
        if not g or g.get("ok", "").lower() != "true":
            reasons.append("m2_geometry_not_pass")
        if not q or q.get("qc_status", "").upper() not in {"PASS", "WARNING"}:
            reasons.append("qc_not_pass_or_warning")
        if not q or q.get("padding_status") not in ACCEPTABLE_PADDING_STATUSES:
            reasons.append("padding_not_acceptable")
        if not q or q.get("hu_transform_status") != "verified":
            reasons.append("hu_transform_not_verified")
        mask_status, mask_reason, mask_paths, mask_voxels = _consensus_status(a or {}, annotation_root, g)
        if mask_status != "verified":
            reasons.append(mask_reason or "consensus_mask_not_valid")
        if reasons:
            excluded[uid] = ";".join(dict.fromkeys(reasons))
            continue
        item = patients.setdefault(patient, {"patient_id": patient, "eligible_series_count": 0,
                                             "consensus_nodule_mask_count": 0, "consensus_mask_crop_voxels": 0,
                                             "series_uids": []})
        item["eligible_series_count"] += 1
        item["consensus_nodule_mask_count"] += len(mask_paths)
        item["consensus_mask_crop_voxels"] += mask_voxels
        item["series_uids"].append(uid)
    patient_ids = sorted(patients)
    if len(patient_ids) < 3:
        raise ValueError(f"cannot make non-empty train/validation/test patient splits from {len(patient_ids)} eligible patients")
    shuffled = patient_ids.copy()
    random.Random(seed).shuffle(shuffled)
    n_train = max(1, round(0.70 * len(shuffled)))
    n_val = max(1, round(0.15 * len(shuffled)))
    if n_train + n_val >= len(shuffled):
        n_train, n_val = len(shuffled) - 2, 1
    assignments = {p: "train" for p in shuffled[:n_train]}
    assignments.update({p: "validation" for p in shuffled[n_train:n_train+n_val]})
    assignments.update({p: "test" for p in shuffled[n_train+n_val:]})
    out_rows = []
    for patient, item in sorted(patients.items()):
        out_rows.append({**item, "split": assignments[patient], "split_seed": seed,
                         "split_rule": "patient-level shuffled eligible cohort; 70/15/15; no leakage",
                         "legacy_split_values": ""})
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(out_rows[0]))
        writer.writeheader()
        writer.writerows(out_rows)
    return {"eligible_patients": len(patient_ids), "eligible_series": sum(r["eligible_series_count"] for r in out_rows),
            "split_patients": {s: sum(r["split"] == s for r in out_rows) for s in ("train", "validation", "test")},
            "excluded_series_before_split": len(excluded), "seed": seed, "output": str(output_csv)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("seed-csv", "m2-csv", "qc-csv", "annotation-csv", "annotation-root", "output-csv"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    values = {k.replace("_", "-"): v for k, v in vars(args).items()}
    paths = [args.seed_csv, args.m2_csv, args.qc_csv, args.annotation_csv, args.annotation_root, args.output_csv]
    paths = [p if p.is_absolute() else ROOT / p for p in paths]
    result = create_split(*paths, seed=args.seed)
    print(result)


if __name__ == "__main__":
    main()
