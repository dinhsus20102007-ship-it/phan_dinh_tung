"""Tạo manifest .tcia cho tập pilot gồm N bệnh nhân CT của LIDC-IDRI."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FULL_MANIFEST = ROOT / "data" / "manifests" / "TCIA_LIDC-IDRI_20200921.tcia"
DIGEST = ROOT / "data" / "manifests" / "TCIA_LIDC-IDRI_20200921-nbia-digest.xlsx"
OUT_DIR = ROOT / "data" / "manifests"
META_DIR = ROOT / "metadata"

COL_SERIES = "Series Instance UID"
COL_SUBJECT = "Patient ID"
COL_MODALITY = "Modality"
COL_NIMAGES = "Image Count"
COL_SIZE = "File Size"
COL_ANNOT = "Annotations Flag"


def read_manifest(path: Path) -> tuple[list[str], list[str]]:
    """Trả về (header gồm cả dòng ListOfSeriesToDownload=, danh sách series UID)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    marker = next(i for i, ln in enumerate(lines) if ln.strip().startswith("ListOfSeriesToDownload"))
    header = lines[: marker + 1]
    uids = [ln.strip() for ln in lines[marker + 1 :] if ln.strip()]
    return header, uids


def write_manifest(header: list[str], uids: list[str], out_path: Path) -> None:
    out_path.write_text("\n".join(header + uids) + "\n", encoding="utf-8", newline="\n")


def choose_patients(ct_df: pd.DataFrame, n: int, seed: int, n_first: int = 10) -> list[str]:
    """Chọn n bệnh nhân cho tập pilot, trả về danh sách Patient ID đã sắp xếp.

    Gồm ba nhóm, theo thứ tự ưu tiên:
      1) n_first bệnh nhân đầu theo ID (để đối chiếu với bản Kaggle);
      2) mọi bệnh nhân có hơn 1 series CT (ca biên, để kiểm thử logic chống rò rỉ);
      3) phần còn lại lấy ngẫu nhiên có seed cố định.
    """
    all_ids = sorted(ct_df[COL_SUBJECT].unique())
    if not 0 < n <= len(all_ids):
        raise ValueError(f"n={n} nằm ngoài khoảng 1..{len(all_ids)}")

    scans_per_patient = ct_df.groupby(COL_SUBJECT).size()
    multi_scan = sorted(scans_per_patient[scans_per_patient > 1].index)

    anchors = list(dict.fromkeys(all_ids[:n_first] + multi_scan))[:n]

    anchor_set = set(anchors)
    pool = [pid for pid in all_ids if pid not in anchor_set]
    rng = np.random.default_rng(seed)
    random_part = rng.choice(pool, size=n - len(anchors), replace=False).tolist()

    return sorted(anchors + random_part)


def main(n_patients: int, seed: int) -> None:
    header, full_uids = read_manifest(FULL_MANIFEST)
    print("Header manifest:", *header, sep="\n  ")
    print("Số series trong manifest đầy đủ:", len(full_uids))

    df = pd.read_excel(DIGEST, sheet_name="Metadata")
    print("Digest khớp manifest:", set(df[COL_SERIES]) == set(full_uids))
    print(df[COL_MODALITY].value_counts())

    ct = df[df[COL_MODALITY] == "CT"]
    print("Series CT:", len(ct), "| bệnh nhân có CT:", ct[COL_SUBJECT].nunique())

    patients = choose_patients(ct, n_patients, seed)
    sel = ct[ct[COL_SUBJECT].isin(patients)]

    # --- kiểm tra ---
    assert len(patients) == n_patients and len(set(patients)) == n_patients
    assert sel[COL_SUBJECT].nunique() == n_patients
    assert sel[COL_SERIES].is_unique
    missing = set(sel[COL_SERIES]) - set(full_uids)
    assert not missing, f"{len(missing)} series không có trong manifest đầy đủ"

    per_patient = sel.groupby(COL_SUBJECT).size()
    print("Bệnh nhân có >1 series CT:", per_patient[per_patient > 1].index.tolist())
    print("Số series chọn:", len(sel), "| tổng ảnh dự kiến:", int(sel[COL_NIMAGES].sum()))
    print(f"Dung lượng dự kiến: {sel[COL_SIZE].sum() / 1e9:.2f} GB")
    print("Annotations Flag trong mẫu:", sel[COL_ANNOT].value_counts(dropna=False).to_dict())

    META_DIR.mkdir(exist_ok=True)
    cols = [COL_SUBJECT, COL_SERIES, COL_MODALITY, COL_NIMAGES, COL_SIZE, COL_ANNOT]
    csv_path = META_DIR / f"pilot_{n_patients}_series.csv"
    sel[cols].sort_values(COL_SUBJECT).to_csv(csv_path, index=False)
    manifest_path = OUT_DIR / f"pilot_{n_patients}.tcia"
    write_manifest(header, sel[COL_SERIES].tolist(), manifest_path)
    print("Đã ghi:", csv_path, "và", manifest_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-patients", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    main(a.n_patients, a.seed)