"""Unit tests for N-patient cohort selection, resumable download, and pilot-decoupled manifest seeding."""

from __future__ import annotations

import csv
import io
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
import pydicom
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_lidc_input_manifest as bm  # noqa: E402
import download_lidc_cohort as dl  # noqa: E402
import lidc_raw_inventory as inv  # noqa: E402
from test_m2_headers import make_series  # noqa: E402


def test_select_ct_patients_nests_cleanly_and_matches_pilot_100():
    df = pd.read_excel(dl.DEFAULT_DIGEST, sheet_name="Metadata")
    ct = df[df["Modality"] == "CT"]

    p25 = dl.select_ct_patients(ct, 25, seed=42)
    p100 = dl.select_ct_patients(ct, 100, seed=42)
    p250 = dl.select_ct_patients(ct, 250, seed=42)
    p1010 = dl.select_ct_patients(ct, 1010, seed=42)

    assert len(p25) == 25 and len(p100) == 100 and len(p250) == 250 and len(p1010) == 1010
    # Nested property: smaller/larger selections reuse the exact 100-patient base
    assert set(p25).issubset(set(p100))
    assert set(p100).issubset(set(p250))
    assert set(p250).issubset(set(p1010))

    # Exact backward compatibility with pilot_100.tcia
    pilot_path = ROOT / "data/manifests/pilot_100.tcia"
    if pilot_path.is_file():
        _, pilot_uids = dl.read_tcia_header_and_uids(pilot_path)
        sel_uids = set(ct[ct["Patient ID"].isin(p100)]["Series Instance UID"])
        assert sel_uids == set(pilot_uids)


def test_scan_local_complete_series_and_pilot_free_seed(tmp_path: Path):
    raw_dicom = tmp_path / "raw_dicom"
    uid_ok = make_series(raw_dicom / "P001" / "study1" / "ser1", [0.0, 2.5, 5.0])
    uid_extra = make_series(raw_dicom / "P999" / "study9" / "ser9", [0.0, 2.5])
    for f in (raw_dicom / "P001").rglob("*.dcm"):
        ds = pydicom.dcmread(f)
        ds.PatientID = "LIDC-IDRI-0001"
        ds.StudyInstanceUID = "1.2.3.100"
        ds.save_as(f)
    for f in (raw_dicom / "P999").rglob("*.dcm"):
        ds = pydicom.dcmread(f)
        ds.PatientID = "LIDC-IDRI-0999"
        ds.StudyInstanceUID = "1.2.3.999"
        ds.save_as(f)

    expected = {
        uid_ok: {"PatientID": "LIDC-IDRI-0001", "StudyInstanceUID": "1.2.3.100", "SeriesInstanceUID": uid_ok, "Modality": "CT", "ImageCount": 3},
        "1.3.6.1.4.1.14519.5.2.1.6279.6001.000000": {"PatientID": "LIDC-IDRI-0002", "StudyInstanceUID": "1.2.3.200", "SeriesInstanceUID": "1.3.6.1.4.1.14519.5.2.1.6279.6001.000000", "Modality": "CT", "ImageCount": 5},
    }
    complete = dl.scan_local_complete_series(raw_dicom, expected)
    assert complete == {uid_ok}

    # Verify inventory + seed_manifest work with ZERO pilot files (no download_report, pilot_index, or split_csv)
    # even when raw_dicom contains extra unselected series (uid_extra)!
    tcia_file = tmp_path / "selected.tcia"
    dl.write_tcia_manifest(["ListOfSeriesToDownload="], [uid_ok], tcia_file)
    meta_file = tmp_path / "selected_meta.csv"
    with meta_file.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["PatientID", "StudyInstanceUID", "SeriesInstanceUID", "Modality", "ImageCount", "FileSize", "AnnotationsFlag"])
        w.writeheader()
        w.writerow({**expected[uid_ok], "FileSize": 1000, "AnnotationsFlag": "1.0"})

    # Monkeypatch ROOT to tmp_path so relative paths resolve cleanly inside tmp_path
    orig_inv_root, orig_bm_root = inv.ROOT, bm.ROOT
    inv.ROOT = bm.ROOT = tmp_path
    try:
        inv_res = inv.inventory(raw_dicom, tmp_path / "inv")
        roster = inv.audit_roster(inv_res, tcia_file, meta_file, None, tmp_path / "inv/roster_vs_raw_inventory.csv")
        assert len(roster) == 1 and roster[0]["series_uid"] == uid_ok
        assert roster[0]["availability_decision"] == "complete_count_uid_unique"

        seed_summary = bm.build_seed(
            tcia_manifest=tcia_file,
            tcia_metadata=meta_file,
            raw_root=raw_dicom,
            raw_inventory_csv=tmp_path / "inv/raw_series_inventory.csv",
            seed_csv=tmp_path / "in/cohort_seed.csv",
            available_index_csv=tmp_path / "in/available_series_index.csv",
            discrepancy_csv=tmp_path / "in/discrepancy.csv",
        )
        assert seed_summary["selected_uid_count"] == 1
        assert seed_summary["disk_complete_uid_count"] == 1
    finally:
        inv.ROOT, bm.ROOT = orig_inv_root, orig_bm_root


def test_rest_downloader_extracts_and_verifies_zip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    src_dir = tmp_path / "source_dcm"
    uid = make_series(src_dir, [0.0, 2.5])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for dcm in sorted(src_dir.glob("*.dcm")):
            ds = pydicom.dcmread(dcm)
            ds.PatientID = "LIDC-IDRI-0010"
            ds.StudyInstanceUID = "1.2.3.456789012345"
            ds.save_as(dcm)
            zf.write(dcm, arcname=dcm.name)
    zip_bytes = buf.getvalue()

    class _FakeResp:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return zip_bytes

    monkeypatch.setattr(dl.urllib.request, "urlopen", lambda req, timeout=300: _FakeResp())
    target_raw = tmp_path / "raw_out"
    ok_uid, ok, err = dl._download_one_series_rest(
        {"SeriesInstanceUID": uid, "PatientID": "LIDC-IDRI-0010", "StudyInstanceUID": "1.2.3.456789012345", "ImageCount": 2},
        target_raw,
    )
    assert ok is True and err == "" and ok_uid == uid
    assert len(list(target_raw.rglob("*.dcm"))) == 2
