"""Verify downloaded pilot DICOM folders against metadata/pilot_<N>_series.csv.

Layout produced by NBIA Data Retriever:
    data/raw/LIDC-IDRI/lidc_idri/<PatientID>/<study>/<series>/*.dcm
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import pydicom

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "LIDC-IDRI" / "lidc_idri"
META = ROOT / "metadata"
TAGS = ["SeriesInstanceUID", "SOPInstanceUID", "Modality"]


def scan_series_dir(series_dir: Path) -> dict:
    """Read the DICOM headers (no pixel data) of every .dcm file in one series folder."""
    files = sorted(series_dir.glob("*.dcm"))
    series_uids, sop_uids, modalities, n_bad = set(), set(), set(), 0
    for f in files:
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True, specific_tags=TAGS)
            series_uids.add(str(ds.get("SeriesInstanceUID")))
            sop_uids.add(str(ds.get("SOPInstanceUID")))
            modalities.add(str(ds.get("Modality")))
        except Exception:
            n_bad += 1
    if len(series_uids) == 1:
        series_uid = next(iter(series_uids))
    else:
        series_uid = "MIXED_OR_EMPTY:" + ",".join(sorted(series_uids))
    return {
        "series_uid": series_uid,
        "n_files": len(files),
        "n_unique_sop": len(sop_uids),
        "modalities": ",".join(sorted(modalities)),
        "n_bad": n_bad,
    }


def main(n_patients: int) -> int:
    exp = pd.read_csv(META / f"pilot_{n_patients}_series.csv")
    exp["Image Count"] = exp["Image Count"].astype(int)

    rows = []
    for d in sorted(p for p in RAW.glob("*/*/*") if p.is_dir()):
        info = scan_series_dir(d)
        info.update(folder_patient=d.parents[1].name, folder=str(d.relative_to(RAW)))
        rows.append(info)
    got = pd.DataFrame(rows)

    print(f"Series folders on disk: {len(got)} | expected: {len(exp)}")
    print(f"Patients on disk: {got['folder_patient'].nunique()} | expected: {exp['Patient ID'].nunique()}")
    print(f"DICOM files on disk: {got['n_files'].sum()} | expected images: {exp['Image Count'].sum()}")
    per_patient = got.groupby("folder_patient").size()
    print("Patients with >1 series folder:", per_patient[per_patient > 1].index.tolist())

    m = exp.merge(got, left_on="Series Instance UID", right_on="series_uid",
                  how="outer", indicator=True)
    both = m[m["_merge"] == "both"]
    checks = {
        "expected but missing on disk": m[m["_merge"] == "left_only"],
        "on disk but not expected": m[m["_merge"] == "right_only"],
        "file count != Image Count": both[both["n_files"] != both["Image Count"]],
        "duplicate SOPInstanceUID": both[both["n_unique_sop"] != both["n_files"]],
        "patient folder != Patient ID": both[both["folder_patient"] != both["Patient ID"]],
        "modality is not CT": both[both["modalities"] != "CT"],
        "unreadable DICOM files": both[both["n_bad"] > 0],
    }
    n_problems = 0
    for name, df in checks.items():
        print(f"[{'OK ' if df.empty else 'BAD'}] {name}: {len(df)}")
        if not df.empty:
            n_problems += len(df)
            print(df.head(5).to_string())

    report = META / f"pilot_{n_patients}_download_report.csv"
    m.to_csv(report, index=False)
    print("Report:", report)
    print("PASS" if n_problems == 0 else f"FAIL ({n_problems} problems)")
    return 0 if n_problems == 0 else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-patients", type=int, default=100)
    sys.exit(main(ap.parse_args().n_patients))
