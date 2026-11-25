"""Build metadata/pilot_index.csv from the verified download report.

Only series that are on disk AND passed every check are kept. The folder column is
relative to data/raw/LIDC-IDRI/lidc_idri.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "metadata"


def main() -> None:
    rep = pd.read_csv(META / "pilot_100_download_report.csv")
    ok = rep[rep["_merge"] == "both"].copy()
    ok["n_files"] = ok["n_files"].astype(int)

    assert ok["Series Instance UID"].is_unique
    assert (ok["n_files"] == ok["Image Count"]).all()
    assert (ok["n_unique_sop"] == ok["n_files"]).all()
    assert (ok["modalities"] == "CT").all()
    assert (ok["n_bad"] == 0).all()
    assert (ok["folder_patient"] == ok["Patient ID"]).all()

    idx = ok[["Patient ID", "Series Instance UID", "folder", "n_files", "Annotations Flag"]].copy()
    idx.columns = ["patient_id", "series_uid", "folder", "n_files", "annotations_flag"]
    idx = idx.sort_values(["patient_id", "folder"]).reset_index(drop=True)

    out = META / "pilot_index.csv"
    idx.to_csv(out, index=False)
    per_patient = idx.groupby("patient_id").size()
    print(f"Series: {len(idx)} | patients: {idx['patient_id'].nunique()} | files: {idx['n_files'].sum()}")
    print("Patients with >1 series:", per_patient[per_patient > 1].index.tolist())
    print("Written:", out)


if __name__ == "__main__":
    main()
