r"""Day 1 - Module 2b: soi ky cac series bi 'lat trung vi tri' / 'khoang cach khong deu'.

Chi DOC, khong sua gi. Cho moi series in ra:
  - dz nho nhat / lon nhat / trung vi, so cho nhay (thieu lat) va so cap lat trung vi tri
  - voi moi cap trung: InstanceNumber, SOPInstanceUID co khac nhau khong, anh co GIONG HET nhau khong

Cach chay:
    python scripts\day1_m2b_duplicates.py                                  # 0085 va 0418
    python scripts\day1_m2b_duplicates.py LIDC-IDRI-0085
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom

sys.path.insert(0, str(Path(__file__).resolve().parent))
import day1_m2_dicom_headers as m2  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "LIDC-IDRI" / "lidc_idri"
INDEX = ROOT / "metadata" / "pilot_index.csv"


def diagnose(raw, rec, max_groups=10):
    folder = Path(raw) / str(rec["folder"]).replace("\\", "/")
    files = sorted(folder.rglob("*.dcm"))
    hs = [m2.read_header(f) for f in files]
    iop = np.array(hs[0]["iop"], dtype=float)
    normal = np.cross(iop[:3], iop[3:])
    normal /= np.linalg.norm(normal)
    pos = np.array([np.dot(h["ipp"], normal) for h in hs])
    order = np.argsort(pos, kind="stable")
    ps = pos[order]
    dz = np.diff(ps)
    med = float(np.median(dz))
    print(f"\n=== {rec['patient_id']}  {len(files)} file ===")
    print(f"dz: min={dz.min():.4f}  median={med:.4f}  max={dz.max():.4f}")
    n_dup = int((dz < m2.TOL_DUP).sum())
    n_gap = int((dz > 1.5 * med).sum())
    print(f"cap lat trung vi tri: {n_dup}   |   cho nhay (dz > 1.5*median, nghi thieu lat): {n_gap}")
    if n_gap:
        for k in np.where(dz > 1.5 * med)[0][:max_groups]:
            print(f"  nhay {dz[k]:.3f} mm tai z={ps[k]:.2f}")

    groups = defaultdict(list)
    for i in range(len(hs)):
        groups[round(float(pos[i]) / m2.TOL_DUP)].append(i)
    shown = 0
    for key, idx in groups.items():
        if len(idx) < 2:
            continue
        shown += 1
        if shown > max_groups:
            print("  ... con nhieu nhom trung khac")
            break
        dss = [pydicom.dcmread(hs[i]["path"], force=True) for i in idx]
        sop = [str(d.SOPInstanceUID) for d in dss]
        inst = [getattr(d, "InstanceNumber", None) for d in dss]
        px = [d.pixel_array for d in dss]
        same_pixels = all(np.array_equal(px[0], p) for p in px[1:])
        print(f"  z={pos[idx[0]]:.2f}: {len(idx)} file | InstanceNumber={inst} | "
              f"SOPInstanceUID khac nhau={len(set(sop)) == len(sop)} | anh GIONG HET={same_pixels}")
        for i in idx:
            print("     ", Path(hs[i]["path"]).name)


def main():
    ids = sys.argv[1:] or ["LIDC-IDRI-0085", "LIDC-IDRI-0418"]
    idx = pd.read_csv(INDEX)
    for pid in ids:
        for rec in idx[idx["patient_id"] == pid].to_dict("records"):
            diagnose(RAW, rec)


if __name__ == "__main__":
    main()