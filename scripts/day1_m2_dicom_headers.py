r"""Day 1 - Module 2: kiem tra cheo header DICOM voi pilot_index.csv va SimpleITK.

Khong sua du lieu raw, khong nap anh (chi doc header), chay tren ca 103 series.

Cach chay (tu thu muc goc repo):
    python scripts\day1_m2_dicom_headers.py
    python scripts\day1_m2_dicom_headers.py --limit 5     # chay thu 5 series dau

Dau ra:
    metadata\series_headers.csv                 (1 dong / series, cot ok, loi, canh_bao)
    reports\figures\day1_m2_series_overview.png (phan bo spacing z va so lat)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom

ROOT = Path(__file__).resolve().parents[1]
TOL_DZ = 0.1        # mm: do lech cho phep cua khoang cach giua cac lat (Cau 4B)
TOL_DUP = 0.01      # mm: hai lat cach nhau < 0.01 mm coi la trung vi tri
TOL_SPACING = 1e-4  # mm: so sanh PixelSpacing


# ---------- doc header ----------
def _floats(v, n):
    return [float(x) for x in v] if v is not None and len(v) == n else None


def read_header(path):
    """Doc header 1 file DICOM, bo qua phan anh (Cau 2A)."""
    ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
    g = lambda name: getattr(ds, name, None)
    st = g("SliceThickness")
    return {
        "path": str(path),
        "uid": str(g("SeriesInstanceUID")),
        "modality": g("Modality"),
        "iop": _floats(g("ImageOrientationPatient"), 6),
        "ipp": _floats(g("ImagePositionPatient"), 3),
        "pixel_spacing": _floats(g("PixelSpacing"), 2),
        "rows": g("Rows"), "cols": g("Columns"),
        "slice_thickness": float(st) if st not in (None, "") else None,
        "slope": float(g("RescaleSlope")) if g("RescaleSlope") is not None else None,
        "intercept": float(g("RescaleIntercept")) if g("RescaleIntercept") is not None else None,
        "manufacturer": g("Manufacturer"),
        "kernel": str(g("ConvolutionKernel")) if g("ConvolutionKernel") is not None else None,
        "bits_stored": g("BitsStored"),
        "pixel_repr": g("PixelRepresentation"),
    }


def _uniq(values):
    """Gia tri duy nhat -> 'a' ; nhieu gia tri -> 'a|b'."""
    vals = sorted({v for v in values if v is not None}, key=str)
    return "|".join(str(v) for v in vals) if vals else ""


# ---------- logic kiem tra (ham thuan, de test) ----------
def analyze_headers(hs, expected_uid, expected_n):
    """Kiem tra mot danh sach header cua 1 series. Tra ve (row, sorted_paths)."""
    loi, canh_bao = [], []
    row = {"n_files_actual": len(hs)}

    # Nhom A: khop voi index
    if len(hs) != expected_n:
        loi.append(f"so_file_khac_index({len(hs)}!={expected_n})")
    uids = {h["uid"] for h in hs}
    row["n_uid_distinct"] = len(uids)
    if uids != {expected_uid}:
        loi.append(f"uid_khac_index({len(uids)}_uid)")
    row["modalities"] = _uniq(h["modality"] for h in hs)
    if row["modalities"] != "CT":
        loi.append(f"modality_khong_phai_CT({row['modalities']})")

    # Nhom B: hinh hoc
    if any(h["ipp"] is None or h["iop"] is None for h in hs):
        loi.append("thieu_ImagePositionPatient_hoac_Orientation")
        row.update(ok=False, loi=";".join(loi), canh_bao="")
        return row, [h["path"] for h in hs]

    iops = {tuple(round(x, 4) for x in h["iop"]) for h in hs}
    if len(iops) > 1:
        loi.append("orientation_khong_dong_nhat")
    iop = np.array(hs[0]["iop"], dtype=float)
    normal = np.cross(iop[:3], iop[3:])
    normal /= np.linalg.norm(normal)
    row["tilt_deg"] = round(float(np.degrees(np.arccos(min(1.0, abs(normal[2]))))), 3)
    if row["tilt_deg"] > 0.5:
        canh_bao.append(f"mat_lat_nghieng({row['tilt_deg']}do)")

    # Cau 3C: sap theo hinh chieu vi tri len phap tuyen mat lat
    pos = np.array([np.dot(h["ipp"], normal) for h in hs])
    order = np.argsort(pos, kind="stable")
    sorted_paths = [hs[i]["path"] for i in order]
    dz = np.diff(pos[order])
    row["n_slices"] = len(hs)
    if len(dz):
        med = float(np.median(dz))
        row.update(dz_median=round(med, 4), dz_min=round(float(dz.min()), 4),
                   dz_max=round(float(dz.max()), 4),
                   dz_max_dev=round(float(np.abs(dz - med).max()), 4),
                   n_duplicate=int((dz < TOL_DUP).sum()),
                   z_extent_mm=round(float(pos.max() - pos.min()), 2))
        if row["n_duplicate"]:
            loi.append(f"lat_trung_vi_tri({row['n_duplicate']})")
        if row["dz_max_dev"] > TOL_DZ:
            loi.append(f"khoang_cach_khong_deu(lech_toi_da={row['dz_max_dev']}mm)")  # Cau 4B
        # Cau 6B: SliceThickness chi la canh bao
        row["slice_thickness"] = _uniq(h["slice_thickness"] for h in hs)
        sts = [h["slice_thickness"] for h in hs if h["slice_thickness"] is not None]
        if not sts:
            canh_bao.append("thieu_SliceThickness")
        elif abs(float(np.median(sts)) - med) > TOL_DZ:
            canh_bao.append(f"SliceThickness({np.median(sts):g})!=dz({med:g})")
    else:
        loi.append("chi_co_1_lat")

    # Mat phang anh
    row["rows"], row["cols"] = _uniq(h["rows"] for h in hs), _uniq(h["cols"] for h in hs)
    if "|" in row["rows"] or "|" in row["cols"]:
        loi.append("kich_thuoc_anh_khong_dong_nhat")
    ps = {tuple(round(x, 6) for x in h["pixel_spacing"]) for h in hs if h["pixel_spacing"]}
    if len(ps) != 1:
        loi.append("PixelSpacing_thieu_hoac_khong_dong_nhat")
    else:
        (row["spacing_y"], row["spacing_x"]), = ps  # PixelSpacing = (giua cac hang = y, giua cac cot = x)
    # Cau 10B: slope / intercept
    row["slope"] = _uniq(h["slope"] for h in hs)
    row["intercept"] = _uniq(h["intercept"] for h in hs)
    if "|" in row["slope"] or "|" in row["intercept"]:
        canh_bao.append("slope_intercept_khac_nhau_giua_cac_lat")
    if row["slope"] == "" or row["intercept"] == "":
        canh_bao.append("thieu_slope_hoac_intercept")
    # Cau 11B: thong tin may chup
    row["manufacturer"] = _uniq(h["manufacturer"] for h in hs)
    row["kernel"] = _uniq(h["kernel"] for h in hs)
    row["bits_stored"] = _uniq(h["bits_stored"] for h in hs)
    row["pixel_repr"] = _uniq(h["pixel_repr"] for h in hs)

    row["ok"] = not loi
    row["loi"] = ";".join(loi)
    row["canh_bao"] = ";".join(canh_bao)
    return row, sorted_paths


def check_sitk(folder, uid, my_sorted_paths, row):
    """Doi chieu SimpleITK (Cau 7B): khong nap ca series, chi doc 2 lat dau."""
    import SimpleITK as sitk
    loi = []
    files = list(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), uid))
    if not files:
        row["sitk_order_match"] = False
        return ["sitk_khong_tim_thay_series"]
    row["sitk_order_match"] = ([Path(f).resolve() for f in files]
                               == [Path(p).resolve() for p in my_sorted_paths])
    if not row["sitk_order_match"]:
        loi.append("sitk_thu_tu_lat_khac_cach_sap_cua_minh")
    if len(files) >= 2:
        r = sitk.ImageSeriesReader()
        r.SetFileNames(files[:2])
        sp = r.Execute().GetSpacing()
        row["sitk_spacing_x"], row["sitk_spacing_y"] = round(sp[0], 6), round(sp[1], 6)
        row["sitk_dz_first2"] = round(sp[2], 4)
        if "spacing_x" in row and (abs(sp[0] - row["spacing_x"]) > TOL_SPACING
                                   or abs(sp[1] - row["spacing_y"]) > TOL_SPACING):
            loi.append("spacing_xy_sitk_khac_header")
        if "dz_median" in row and abs(sp[2] - row["dz_median"]) > TOL_DZ:
            loi.append(f"dz_sitk({sp[2]:.3f})!=dz_header({row['dz_median']})")
    return loi


def check_series(raw_root, rec):
    folder = Path(raw_root) / str(rec["folder"]).replace("\\", "/")
    files = sorted(folder.rglob("*.dcm"))
    base = {"patient_id": rec["patient_id"], "series_uid": rec["series_uid"],
            "folder": rec["folder"], "n_files_index": int(rec["n_files"])}
    if not files:
        return {**base, "n_files_actual": 0, "ok": False, "loi": "khong_co_file_dcm", "canh_bao": ""}
    hs = [read_header(f) for f in files]
    row, sorted_paths = analyze_headers(hs, rec["series_uid"], int(rec["n_files"]))
    row = {**base, **row}
    if "n_slices" in row and row["n_uid_distinct"] == 1:  # chi so voi SimpleITK khi series sach UID
        extra = check_sitk(folder, rec["series_uid"], sorted_paths, row)
        if extra:
            row["loi"] = ";".join(filter(None, [row["loi"]] + extra))
            row["ok"] = False
    return row


# ---------- chay ca index ----------
def summarize(df):
    print(f"\n=== TOM TAT: {len(df)} series ===")
    print(f"ok = True : {int(df['ok'].sum())}   |   co loi : {int((~df['ok']).sum())}")
    for col, name in (("loi", "LOI"), ("canh_bao", "CANH BAO")):
        s = df[col].fillna("").str.split(";").explode()
        s = s[s != ""].str.replace(r"\(.*\)", "", regex=True)
        print(f"\n{name}:", "khong co" if s.empty else "")
        if not s.empty:
            print(s.value_counts().to_string())
    for col in ("dz_median", "spacing_x", "slope", "intercept", "manufacturer", "kernel",
                "bits_stored", "pixel_repr"):
        if col in df:
            print(f"\nPhan bo {col}:")
            print(df[col].value_counts(dropna=False).head(12).to_string())
    if "n_slices" in df:
        print("\nSo lat: min/median/max =",
              df["n_slices"].min(), df["n_slices"].median(), df["n_slices"].max())
    bad = df[~df["ok"]]
    if len(bad):
        print("\nCAC SERIES LOI:")
        print(bad[["patient_id", "n_files_actual", "loi"]].to_string(index=False))


def make_figure(df, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = df.dropna(subset=["dz_median"]) if "dz_median" in df else df.iloc[0:0]
    if d.empty:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(d["dz_median"], bins=30)
    ax[0].set_xlabel("khoang cach giua cac lat (mm)")
    ax[0].set_ylabel("so series")
    ax[0].set_title("Spacing z cua cac series")
    ax[1].hist(d["n_slices"], bins=30)
    ax[1].set_xlabel("so lat / series")
    ax[1].set_title("So lat cat")
    bad = d[~d["ok"]]
    fig.suptitle(f"{len(d)} series, {len(bad)} co loi")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print("Da luu hinh:", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=ROOT / "metadata" / "pilot_index.csv")
    ap.add_argument("--raw", default=ROOT / "data" / "raw" / "LIDC-IDRI" / "lidc_idri")
    ap.add_argument("--out", default=ROOT / "metadata" / "series_headers.csv")
    ap.add_argument("--fig", default=ROOT / "reports" / "figures" / "day1_m2_series_overview.png")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    idx = pd.read_csv(a.index)
    if a.limit:
        idx = idx.head(a.limit)
    rows = []
    for i, rec in enumerate(idx.to_dict("records"), 1):
        r = check_series(a.raw, rec)
        rows.append(r)
        flag = "OK " if r["ok"] else "LOI"
        print(f"[{i:3d}/{len(idx)}] {flag} {rec['patient_id']}  {r.get('loi', '')}")
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print("Da ghi:", a.out)
    summarize(df)
    make_figure(df, Path(a.fig))

if __name__ == "__main__":
    main()
