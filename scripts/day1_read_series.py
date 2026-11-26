r"""Day 1 - Module 1 (viet lai): doc MOT series CT bang SimpleITK, CHI chap nhan series hop le.

"Hop le" = dong cua series do trong metadata\series_headers.csv (ket qua Module 2) co ok = True.
Script khong tu doan series nao; no lay thu muc va UID tu series_headers.csv.

Cach chay:
    python scripts\day1_read_series.py                                   # series hop le dau tien
    python scripts\day1_read_series.py LIDC-IDRI-0001                    # chi dinh benh nhan
    python scripts\day1_read_series.py LIDC-IDRI-0132 --series-uid <UID> # benh nhan co 2 scan
    python scripts\day1_read_series.py --list                            # liet ke hop le / khong hop le
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-3  # mm: sai so cho phep khi doi chieu spacing voi series_headers.csv


def load_headers(path):
    hdr = pd.read_csv(path)
    # cot ok co the duoc doc thanh bool hoac chuoi 'True'/'False'
    hdr["ok"] = hdr["ok"].astype(str).str.strip().str.lower().eq("true")
    return hdr


def select_valid_series(hdr, patient=None, series_uid=None):
    """Tra ve (dong_series_hop_le, danh_sach_series_khac_cua_benh_nhan).

    Nem ValueError (kem ly do) neu khong co series hop le de dung.
    """
    rows = hdr
    if patient:
        rows = rows[rows["patient_id"] == patient]
        if rows.empty:
            raise ValueError(f"{patient} khong co trong series_headers.csv "
                             f"(chua qua Module 2, hoac khong thuoc pilot).")
    if series_uid:
        rows = rows[rows["series_uid"] == series_uid]
        if rows.empty:
            raise ValueError("series_uid khong co trong series_headers.csv (cho benh nhan da chon).")
    valid = rows[rows["ok"]]
    if valid.empty:
        reasons = "; ".join(f"{r.patient_id} [{r.series_uid[-8:]}]: {r.loi}" for r in rows.itertuples())
        raise ValueError(f"Khong co series HOP LE. Ly do tu Module 2 -> {reasons}")
    if len(valid) > 1 and not series_uid:
        # benh nhan co nhieu series hop le (vd 2 scan): khong tu chon am tham
        if patient:
            uids = ", ".join(valid["series_uid"])
            raise ValueError(f"{patient} co {len(valid)} series hop le, hay chon bang --series-uid. "
                             f"Cac UID: {uids}")
    chosen = valid.iloc[0]
    others = rows[rows["series_uid"] != chosen["series_uid"]]
    return chosen, others


def list_series(hdr):
    n_ok = int(hdr["ok"].sum())
    print(f"Hop le: {n_ok}/{len(hdr)} series")
    bad = hdr[~hdr["ok"]]
    if len(bad):
        print("\nKHONG hop le (se bi tu choi):")
        print(bad[["patient_id", "n_files_actual", "loi"]].to_string(index=False))
    multi = hdr[hdr["ok"]].groupby("patient_id").size()
    multi = multi[multi > 1]
    if len(multi):
        print("\nBenh nhan co nhieu series hop le (can --series-uid):", list(multi.index))


def read_series(raw_root, rec):
    """Doc series dung theo folder + UID trong series_headers.csv. Tra ve (img, files)."""
    import SimpleITK as sitk
    folder = Path(raw_root) / str(rec["folder"]).replace("\\", "/")
    if not folder.exists():
        raise FileNotFoundError(f"Khong thay thu muc: {folder}")
    files = list(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), rec["series_uid"]))
    if not files:
        raise RuntimeError("SimpleITK khong tim thay series voi UID nay trong thu muc.")
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    return reader.Execute(), files


def verify_against_headers(img, files, rec):
    """Doi chieu volume vua doc voi dong tuong ung trong series_headers.csv. Tra ve danh sach (ten, dat)."""
    sp, size = img.GetSpacing(), img.GetSize()
    checks = [
        ("so file doc == n_files_index", len(files) == int(rec["n_files_index"])),
        ("size z == so lat", size[2] == int(rec["n_slices"])),
        ("spacing x == header", abs(sp[0] - float(rec["spacing_x"])) < TOL),
        ("spacing y == header", abs(sp[1] - float(rec["spacing_y"])) < TOL),
        ("spacing z == dz_median header", abs(sp[2] - float(rec["dz_median"])) < 0.01),
    ]
    return checks


def make_figure(img, rec, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import SimpleITK as sitk
    arr = sitk.GetArrayFromImage(img)  # (z, y, x)
    spacing = img.GetSpacing()
    zc, yc = arr.shape[0] // 2, arr.shape[1] // 2
    aspect = spacing[2] / spacing[0]
    fig, ax = plt.subplots(2, 2, figsize=(11, 10))
    ax[0, 0].imshow(arr[zc], cmap="gray", vmin=-1000, vmax=400)
    ax[0, 0].set_title(f"Axial, z={zc}")
    ax[0, 1].imshow(arr[:, yc, :], cmap="gray", vmin=-1000, vmax=400, origin="lower")
    ax[0, 1].set_title("Coronal - KHÔNG chỉnh tỉ lệ (pixel vuông)")
    ax[1, 0].imshow(arr[:, yc, :], cmap="gray", vmin=-1000, vmax=400, origin="lower", aspect=aspect)
    ax[1, 0].set_title(f"Coronal - đã chỉnh aspect={aspect:.2f}")
    ax[1, 1].hist(arr.ravel()[::10], bins=200, log=True)
    ax[1, 1].set_title("Histogram giá trị voxel (log)")
    fig.suptitle(f"{rec['patient_id']}  spacing={tuple(round(s, 3) for s in spacing)}")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    return arr


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("patient", nargs="?", default=None)
    ap.add_argument("--series-uid", default=None)
    ap.add_argument("--headers", default=ROOT / "metadata" / "series_headers.csv")
    ap.add_argument("--raw", default=ROOT / "data" / "raw" / "LIDC-IDRI" / "lidc_idri")
    ap.add_argument("--out-dir", default=ROOT / "reports" / "figures")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)

    if not Path(a.headers).exists():
        sys.exit(f"Chua co {a.headers}. Hay chay Module 2 (day1_m2_dicom_headers.py) truoc.")
    hdr = load_headers(a.headers)
    if a.list:
        list_series(hdr)
        return 0
    try:
        rec, others = select_valid_series(hdr, a.patient, a.series_uid)
    except ValueError as e:
        print("TU CHOI:", e)
        return 1

    print(f"Series hop le (ok=True o Module 2): {rec['patient_id']}  UID ...{rec['series_uid'][-12:]}")
    print("Thu muc:", rec["folder"])
    if len(others):
        print(f"Luu y: benh nhan nay con {len(others)} series khac, khong dung: "
              + "; ".join(f"...{r.series_uid[-8:]} ({'hop le' if r.ok else 'khong hop le: ' + str(r.loi)})"
                          for r in others.itertuples()))
    img, files = read_series(a.raw, rec)
    size, spacing = img.GetSize(), img.GetSpacing()
    print(f"\nSố file đọc    : {len(files)}")
    print(f"Size (x,y,z)   : {size}")
    print(f"Spacing (mm)   : {spacing}")
    print(f"Origin         : {img.GetOrigin()}")
    print(f"Direction      : {img.GetDirection()}")

    print("\nĐối chiếu với series_headers.csv (Module 2):")
    all_ok = True
    for name, ok in verify_against_headers(img, files, rec):
        print(f"  [{'OK' if ok else 'SAI'}] {name}")
        all_ok &= ok

    out = Path(a.out_dir) / f"day1_m1_{rec['patient_id']}.png"
    arr = make_figure(img, rec, out)
    print(f"\nNumPy shape    : {arr.shape}  (z, y, x)")
    print(f"dtype          : {arr.dtype}")
    print(f"Min / Max      : {arr.min()} / {arr.max()}")
    is_cube = np.allclose(spacing[0], spacing[2], rtol=0.01) and np.allclose(spacing[0], spacing[1], rtol=0.01)
    print(f"Voxel lập phương? {is_cube}")
    assert arr.shape == (size[2], size[1], size[0]), "shape NumPy không khớp size SimpleITK"
    print("\nĐã lưu ảnh:", out)
    return 0 if all_ok else 2


if __name__ == "__main__":
    sys.exit(main())