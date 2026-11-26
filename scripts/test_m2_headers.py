"""Test Module 2 bang du lieu DICOM gia: bo kiem tra phai BAT DUOC loi, khong chi bao 'dat'."""
import sys
from pathlib import Path

import numpy as np
import pydicom
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import day1_m2_dicom_headers as m2  # noqa: E402

CT_SOP = "1.2.840.10008.5.1.4.1.1.2"


def make_series(folder, z_positions, uid=None, modality="CT", ps=(0.7, 0.6), slope=1, intercept=-1024,
                thickness=2.5):
    """Tao series DICOM nho (8x8). ps = (giua cac hang, giua cac cot)."""
    folder.mkdir(parents=True, exist_ok=True)
    uid = uid or generate_uid()
    study = generate_uid()
    for i, z in enumerate(z_positions):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CT_SOP
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(str(folder / f"{i:03d}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = CT_SOP, meta.MediaStorageSOPInstanceUID
        ds.Modality, ds.SeriesInstanceUID, ds.StudyInstanceUID = modality, uid, study
        ds.PatientID = "TEST"
        ds.ImagePositionPatient = [0.0, 0.0, float(z)]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing = list(ps)
        ds.SliceThickness = thickness
        ds.InstanceNumber = i + 1
        ds.Rows = ds.Columns = 8
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.RescaleSlope, ds.RescaleIntercept = slope, intercept
        ds.Manufacturer, ds.ConvolutionKernel = "FAKE", "B30f"
        ds.PixelData = np.zeros((8, 8), dtype=np.int16).tobytes()
        ds.save_as(str(folder / f"{i:03d}.dcm"))
    return uid


def rec(folder_rel, uid, n):
    return {"patient_id": "TEST", "series_uid": uid, "folder": folder_rel, "n_files": n}


@pytest.fixture
def raw(tmp_path):
    return tmp_path


def run(raw, name, z, expected_n=None, expected_uid=None, **kw):
    uid = make_series(raw / name, z, **kw)
    return m2.check_series(raw, rec(name, expected_uid or uid, expected_n or len(z)))


def test_series_tot_dat_toan_bo(raw):
    r = run(raw, "good", [i * 2.5 for i in range(10)])
    assert r["ok"], r["loi"]
    assert r["dz_median"] == 2.5 and r["n_slices"] == 10
    assert r["sitk_order_match"] is True
    assert abs(r["sitk_dz_first2"] - 2.5) < 1e-3


def test_pixel_spacing_khong_vuong_khong_bi_dao_xy(raw):
    r = run(raw, "aniso", [i * 2.5 for i in range(5)], ps=(0.7, 0.6))
    assert r["ok"], r["loi"]
    assert r["spacing_y"] == 0.7 and r["spacing_x"] == 0.6
    assert r["sitk_spacing_x"] == 0.6 and r["sitk_spacing_y"] == 0.7


def test_bat_duoc_thieu_lat(raw):
    z = [i * 2.5 for i in range(10)]
    del z[4]  # mat 1 lat => 1 khoang cach 5.0 mm
    r = run(raw, "missing", z)
    assert not r["ok"] and "khoang_cach_khong_deu" in r["loi"]


def test_file_dem_theo_thu_tu_dao_van_dung(raw):
    # ghi lat theo thu tu z giam dan: viec sap xep phai van cho dz duong, deu
    r = run(raw, "reversed", [i * 2.5 for i in range(10)][::-1])
    assert r["ok"], r["loi"]
    assert r["dz_median"] == 2.5


def test_bat_duoc_uid_khac_index(raw):
    r = run(raw, "baduid", [0, 2.5, 5], expected_uid=generate_uid())
    assert not r["ok"] and "uid_khac_index" in r["loi"]


def test_bat_duoc_khong_phai_CT(raw):
    r = run(raw, "xray", [0, 2.5, 5], modality="DX")
    assert not r["ok"] and "modality_khong_phai_CT" in r["loi"]


def test_bat_duoc_so_file_khac_index(raw):
    r = run(raw, "count", [0, 2.5, 5], expected_n=4)
    assert not r["ok"] and "so_file_khac_index" in r["loi"]


def test_bat_duoc_lat_trung_vi_tri(raw):
    r = run(raw, "dup", [0, 2.5, 2.5, 5])
    assert not r["ok"] and "lat_trung_vi_tri" in r["loi"]


def test_slice_thickness_lech_chi_la_canh_bao(raw):
    r = run(raw, "thick", [i * 2.5 for i in range(6)], thickness=5.0)
    assert r["ok"], r["loi"]
    assert "SliceThickness" in r["canh_bao"]


def test_analyze_headers_slope_khac_nhau_la_canh_bao():
    base = dict(uid="u", modality="CT", iop=[1, 0, 0, 0, 1, 0], pixel_spacing=[0.7, 0.7], rows=8, cols=8,
                slice_thickness=2.5, intercept=-1024.0, manufacturer="X", kernel="K", bits_stored=16,
                pixel_repr=1)
    hs = [dict(base, path=f"{i}.dcm", ipp=[0, 0, 2.5 * i], slope=1.0 if i else 2.0) for i in range(4)]
    row, _ = m2.analyze_headers(hs, "u", 4)
    assert row["ok"] and "slope_intercept_khac_nhau" in row["canh_bao"]
