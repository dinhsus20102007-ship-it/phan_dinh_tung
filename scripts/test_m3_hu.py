"""Test Module 3 v2: ban CT gia (khi -1000, phoi -850, mo mem 40) + cac ca loi co y."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import pytest
from pydicom.dataset import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from test_m2_headers import make_series  # noqa: E402
import day1_m3_hu_check as m3  # noqa: E402

N = 96


def fake_hu_slice(seed, n=N, pad_corners=None, noise=15.0, fat=False, pad_ring=None, scale=1.0):
    """scale < 1: nguoi nho trong khung quet (nhieu khong khi ngoai co the, nhu anh that)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n]
    d2 = (yy - n / 2) ** 2
    hu = np.full((n, n), -1000.0)
    body = d2 + (xx - n / 2) ** 2 < (0.45 * n * scale) ** 2
    hu[body] = 40
    if fat:  # lop mo (-100 HU) dai, loi mo mem nho: dinh mo cao hon dinh mo mem
        hu[body & (d2 + (xx - n / 2) ** 2 >= (0.30 * n * scale) ** 2)] = -100
    for sign in (-1, 1):
        cx = n / 2 + sign * 0.15 * n * scale
        hu[d2 + (xx - cx) ** 2 < (0.15 * n * scale) ** 2] = -850
    hu = (hu + rng.normal(0, noise, hu.shape)).round()
    if pad_corners is not None:
        hu[~m3.fov_mask((n, n))] = pad_corners
    if pad_ring is not None:  # may chup dung vong padding NHO hon vong cua minh: lap padding tu mep vao pad_ring diem anh
        hu[~m3.fov_mask((n, n), margin=pad_ring)] = -2048
    return hu


def build(raw, name, intercept=-1024, repr_=0, bits=12, n_slices=40, header_intercept=None, pad_corners=None,
          blank_idx=(), oor_inside_idx=(), noise=15.0, fat=False, pad_ring=None, scale=1.0):
    z = [i * 2.5 for i in range(n_slices)]
    uid = make_series(raw / name, z, intercept=intercept)
    dtype = np.uint16 if repr_ == 0 else np.int16
    files = sorted((raw / name).glob("*.dcm"))
    for i, f in enumerate(files):
        ds = pydicom.dcmread(f)
        ds.Rows = ds.Columns = N
        hu = fake_hu_slice(i, pad_corners=pad_corners, noise=noise, fat=fat, pad_ring=pad_ring, scale=scale)
        if i in blank_idx:
            hu[:] = -1000
        if i in oor_inside_idx:
            hu[40:50, 40:55] = -2048          # vung ngoai thang nam TRONG khung quet
        if repr_ == 0:
            hu = np.maximum(hu, intercept)
        stored = (hu - intercept).astype(dtype)
        ds.PixelRepresentation, ds.BitsStored, ds.HighBit = repr_, bits, bits - 1
        pad_vr = "SS" if repr_ == 1 else "US"
        pad_value = (1 << (bits - 1)) - 1 if repr_ == 1 else (1 << bits) - 1
        ds.add_new(0x00280120, pad_vr, pad_value)
        if header_intercept is not None:
            ds.RescaleIntercept = header_intercept
        ds.PixelData = stored.tobytes()
        ds.save_as(f)
    return {"patient_id": name, "series_uid": uid, "folder": name}


def run(tmp_path, rec, k=12):
    return m3.process_series((str(tmp_path), rec, k, str(tmp_path / "cache"), True))


@pytest.mark.parametrize("intercept,repr_,bits", [(-1024, 0, 12), (0, 1, 16), (-1000, 0, 16)])
def test_ba_kieu_luu_khong_bi_gan_co(tmp_path, intercept, repr_, bits):
    s, rows, _, _ = run(tmp_path, build(tmp_path, "s", intercept, repr_, bits))
    assert s["n_flagged"] == 0 and not s["loai"]
    assert abs(s["lung_peak"] + 850) <= 20 and abs(s["soft_peak"] - 40) <= 20
    assert all(r["sitk_equals_manual"] for r in rows)       # SimpleITK da ap slope/intercept
    assert s["canh_bao"] == ""


def _padding_dataset(rep=1, bits=12, high_bit=None):
    ds = Dataset()
    ds.PixelRepresentation = rep
    ds.BitsAllocated = 16
    ds.BitsStored = bits
    ds.HighBit = bits - 1 if high_bit is None else high_bit
    ds.PhotometricInterpretation = "MONOCHROME2"
    return ds


def test_padding_signed_vr_va_range_dung_mien_gia_tri_da_decode():
    ds = _padding_dataset(rep=1, bits=12)
    ds.add_new(0x00280120, "SS", -2048)
    ds.add_new(0x00280121, "SS", -2000)
    stored = np.array([[-2047, -2048, -2024], [-2000, -1999, 0]], dtype=np.int16)
    mask, meta = m3._padding_metadata(ds, stored)
    assert mask.tolist() == [[True, True, True], [True, False, False]]
    assert meta["padding_status"] == "verified"
    assert meta["padding_value_stored"] == -2048
    assert meta["padding_range_limit_stored"] == -2000
    assert meta["padding_fraction"] == pytest.approx(4 / 6)


def test_padding_vr_unsigned_khong_duoc_tu_y_dien_giai_lai_sang_signed():
    ds = _padding_dataset(rep=1, bits=16)
    ds.add_new(0x00280120, "US", 63536)  # bits resemble -2000, but VR conflicts with signed representation
    stored = np.array([[-2000, 0]], dtype=np.int16)
    mask, meta = m3._padding_metadata(ds, stored)
    assert not mask.any()
    assert meta["padding_status"] == "review"
    assert meta["padding_reason"] == "VR_padding_khong_khop_PixelRepresentation"


def test_padding_unsigned_uses_bitsstored_and_unsigned_vr():
    ds = _padding_dataset(rep=0, bits=12)
    ds.add_new(0x00280120, "US", 4095)
    stored = np.array([[0, 4094, 4095]], dtype=np.uint16)
    mask, meta = m3._padding_metadata(ds, stored)
    assert mask.tolist() == [[False, False, True]]
    assert meta["padding_status"] == "verified"


def test_padding_thieu_metadata_or_highbit_mau_thuan_thanh_review():
    ds = _padding_dataset(rep=1, bits=12, high_bit=15)
    ds.add_new(0x00280120, "SS", -2048)
    mask, meta = m3._padding_metadata(ds, np.array([[-2048, 0]], dtype=np.int16))
    assert not mask.any() and meta["padding_status"] == "review"
    assert meta["padding_reason"] == "HighBit_khong_bang_BitsStored_tru_1"

    missing = _padding_dataset(rep=1, bits=12)
    missing.add_new(0x00280120, "SS", -2048)
    del missing.BitsStored
    mask, meta = m3._padding_metadata(missing, np.array([[-2048, 0]], dtype=np.int16))
    assert not mask.any() and meta["padding_status"] == "review"


def test_no_padding_tag_means_no_inferred_mask():
    ds = _padding_dataset()
    stored = np.array([[-2048, 0]], dtype=np.int16)
    mask, meta = m3._padding_metadata(ds, stored)
    assert not mask.any() and meta["padding_status"] == "not_present"
    assert meta["padding_reason"] == "pixel_padding_tags_absent"


def test_absent_padding_tag_clean_hu_passes_like_siemens(tmp_path):
    rec = build(tmp_path, "siemens_clean", intercept=-1024, repr_=0, bits=12, n_slices=12)
    for path in (tmp_path / rec["folder"]).glob("*.dcm"):
        ds = pydicom.dcmread(path)
        del ds[0x00280120]
        ds.save_as(path)
    series, rows, _, _ = run(tmp_path, rec, k=12)
    assert series["padding_status"] == "not_present_clean"
    assert series["qc_status"] == "PASS"
    assert series["n_flag_padding_review"] == 0
    assert all(r["qc_status"] == "PASS" for r in rows)


def test_absent_padding_tag_out_of_fov_only_is_warning_like_toshiba(tmp_path):
    rec = build(tmp_path, "toshiba_out_fov", intercept=0, repr_=1, bits=16, n_slices=12, pad_corners=-2048)
    for path in (tmp_path / rec["folder"]).glob("*.dcm"):
        ds = pydicom.dcmread(path)
        del ds[0x00280120]
        ds.save_as(path)
    series, rows, _, _ = run(tmp_path, rec, k=12)
    assert series["padding_status"] == "not_present_out_of_fov_only"
    assert series["qc_status"] == "WARNING"
    assert "padding_out_of_fov_untagged" in series["qc_reason"]
    assert series["n_flag_padding_review"] == 0


def test_absent_padding_tag_with_oor_inside_fov_is_review(tmp_path):
    rec = build(tmp_path, "toshiba_in_fov", intercept=0, repr_=1, bits=16, n_slices=12, oor_inside_idx=(2,))
    for path in (tmp_path / rec["folder"]).glob("*.dcm"):
        ds = pydicom.dcmread(path)
        del ds[0x00280120]
        ds.save_as(path)
    series, _, _, _ = run(tmp_path, rec, k=12)
    assert series["padding_status"] == "review"
    assert series["qc_status"] == "REVIEW"
    assert series["n_flag_padding_review"] >= 1


def test_vr_mismatch_with_clean_fov_is_warning_without_reinterpreting_tag(tmp_path):
    rec = build(tmp_path, "ge_vr_clean", intercept=-1024, repr_=1, bits=16, n_slices=12, pad_corners=-2048)
    for path in (tmp_path / rec["folder"]).glob("*.dcm"):
        ds = pydicom.dcmread(path)
        del ds[0x00280120]
        ds.add_new(0x00280120, "US", 63536)
        ds.save_as(path)
    series, rows, _, _ = run(tmp_path, rec, k=12)
    assert series["padding_status"] == "vr_mismatch_clean_in_fov"
    assert series["qc_status"] == "WARNING"
    assert "padding_vr_mismatch_clean_in_fov" in series["qc_reason"]
    assert series["n_flag_padding_review"] == 0
    assert all(r["padding_fraction"] == 0.0 for r in rows)


def test_3d_lung_boundary_leak_recovered_by_2d_fallback(tmp_path):
    rec = build(tmp_path, "lung_leak_2d", intercept=-1024, repr_=0, bits=12, n_slices=12)
    files = sorted((tmp_path / rec["folder"]).glob("*.dcm"))
    # Open a narrow air channel from both lungs to the border on slice 0 so 3D connectivity leaks out.
    ds = pydicom.dcmread(files[0])
    arr = ds.pixel_array.copy()
    arr[N // 2 - 2:N // 2 + 2, :] = 0  # -1024 HU air channel across the slice
    ds.PixelData = arr.tobytes()
    ds.save_as(files[0])
    series, rows, _, _ = run(tmp_path, rec, k=12)
    assert series["lung_confidence"] == "fallback_2d"
    assert series["lung_slice_frac"] >= 0.8
    assert series["qc_status"] == "WARNING"
    assert "lung_mask_2d_fallback" in series["qc_reason"]
    assert abs(series["lung_median"] + 850) < 30


def test_hu_transform_requires_valid_slope_and_intercept():
    ds = Dataset()
    slope, intercept, status, reason = m3._hu_transform(ds)
    assert (slope, intercept, status) == (None, None, "review")
    assert "thieu_RescaleSlope" in reason
    ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
    assert m3._hu_transform(ds) == (1.0, -1024.0, "verified", "")
    ds.RescaleSlope = float("nan")
    assert m3._hu_transform(ds)[2] == "review"


def test_missing_hu_transform_is_review_and_never_silently_passes():
    flags = m3.slice_flags({"read_ok": True, "hu_valid": False, "hu_transform_status": "review",
                            "padding_status": "verified"})
    assert flags["flag_hu_transform_review"] and flags["flagged"]
    assert not flags["flag_padding_review"]


def test_sampling_gioi_han_30_cong_15_khong_lap_lai():
    initial = m3.even_sample_indices(61, 30)
    extra = m3.even_sample_indices(61, 15, excluded=initial)
    assert len(initial) == 30 and len(extra) == 15
    assert len(set(initial) & set(extra)) == 0
    assert list(initial) == sorted(initial) and list(extra) == sorted(extra)


def test_qc_mapping_cung_co_va_luu_reason():
    assert m3.classify_slice({"read_ok": True, "hu_valid": True, "flag_sitk_mismatch": True}) == (
        "REVIEW", "sitk_mismatch")
    assert m3.classify_slice({"read_ok": True, "hu_valid": True, "flag_oor_in_fov": True}) == (
        "WARNING", "oor_in_fov")
    assert m3.classify_series({"loai": True, "flag_ratio": 0.5}) == (
        "REJECT", "flag_ratio_gt_40_percent")
    assert m3.classify_series({"loai": False, "n_flag_padding_review": 1}) == (
        "REVIEW", "padding_metadata_review")
    assert m3.classify_series({"loai": False}) == ("PASS", "")


def test_padding_review_and_ambiguous_oor_are_review_not_reject(tmp_path):
    rec = build(tmp_path, "padding_vr_review", intercept=0, repr_=1, bits=16, n_slices=40,
                oor_inside_idx=tuple(range(40)))
    for path in (tmp_path / rec["folder"]).glob("*.dcm"):
        ds = pydicom.dcmread(path)
        del ds[0x00280120]
        ds.add_new(0x00280120, "US", 65535)  # VR conflicts with signed PixelRepresentation.
        ds.save_as(path)

    series, rows, _, _ = run(tmp_path, rec, k=30)
    assert series["n_flag_padding_review"] == series["n_sampled"] == 40
    assert series["n_flagged"] == 40
    assert series["n_flag_oor_in_fov"] == 40
    assert series["n_flagged_for_reject"] == 0
    assert series["flag_ratio"] == 0.0 and not series["loai"]
    assert series["qc_status"] == "REVIEW"
    assert all(row["qc_status"] == "REVIEW" for row in rows)


def test_co_flag_thi_mo_rong_them_15_lat(tmp_path):
    rec = build(tmp_path, "adaptive", intercept=0, repr_=1, n_slices=61, oor_inside_idx=(0,))
    series, rows, _, _ = run(tmp_path, rec, k=30)
    assert series["n_initial_sampled"] == 30
    assert series["n_expanded_sampled"] == 15
    assert series["n_sampled"] == 45
    assert sum(row["sample_stage"] == "expanded" for row in rows) == 15
    assert len({row["z_index"] for row in rows}) == 45


def test_khong_co_flag_thi_chi_giu_30_lat_ban_dau(tmp_path):
    rec = build(tmp_path, "no_expand", n_slices=61)
    series, rows, _, _ = run(tmp_path, rec, k=30)
    assert series["n_initial_sampled"] == 30
    assert series["n_expanded_sampled"] == 0
    assert all(row["sample_stage"] == "initial" for row in rows)


def test_analyze_slice_persists_separate_padding_mask_without_changing_pixeldata(tmp_path):
    uid = make_series(tmp_path / "series", [0.0])
    dcm = next((tmp_path / "series").glob("*.dcm"))
    ds = pydicom.dcmread(dcm)
    ds.Rows = ds.Columns = 8
    ds.PixelData = np.array([[-2048, -2048, 0, 0, 0, 0, 0, 0]] * 8, dtype=np.int16).tobytes()
    ds.PixelRepresentation, ds.BitsAllocated, ds.BitsStored, ds.HighBit = 1, 16, 16, 15
    ds.add_new(0x00280120, "SS", -2048)
    ds.save_as(dcm)
    original_pixel_data = pydicom.dcmread(dcm).PixelData
    mask_dir = tmp_path / "padding_masks_v1"
    row, hist, _ = m3.analyze_slice(dcm, mask_dir, "TEST", uid)
    artifact = mask_dir / "TEST" / uid / f"{ds.SOPInstanceUID}.npz"
    mask, provenance = m3.load_padding_mask(artifact)
    valid_fov = m3.load_valid_fov_mask(artifact)
    assert row["padding_status"] == "verified" and row["padding_value_stored"] == -2048
    assert "pad_hu" not in row and row["hu_min"] == -1024.0
    assert mask.shape == (8, 8) and mask.sum() == 16
    assert provenance["raw_pixel_data_modified"] is False
    assert provenance["padding_source_tags"] == ["0028,0120", "0028,0121"]
    assert valid_fov.tolist() == m3.fov_mask((8, 8), m3.FOV_MARGIN).tolist()
    assert hist.sum() == int((m3.fov_mask((8, 8), m3.FOV_MARGIN) & ~mask).sum())
    assert pydicom.dcmread(dcm).PixelData == original_pixel_data


def test_nhan_dien_phoi_va_do_nhieu(tmp_path):
    s, rows, _, _ = run(tmp_path, build(tmp_path, "organ"))
    lung_rows = [r for r in rows if r["lung_found"]]
    assert len(lung_rows) == len(rows)                       # moi lat gia deu co 2 phoi
    assert all(abs(r["lung_median"] + 850) < 25 for r in lung_rows)
    assert all(0.1 < r["lung_frac"] < 0.3 for r in lung_rows)    # 2 phoi ~ 18% khung quet
    assert 8 < s["noise_median"] < 22                        # nhieu gia lap = 15 HU
    assert s["lung_confidence"] == "reliable" and s["lung_components_3d"] >= 2


def test_lung_mask_3d_keeps_two_lungs_removes_tiny_and_boundary_air(tmp_path):
    make_series(tmp_path / "lung3d", [i * 2.5 for i in range(8)])
    yy, xx = np.mgrid[:48, :48]
    body = (yy - 23.5) ** 2 + (xx - 23.5) ** 2 < 18 ** 2
    left = (yy - 23.5) ** 2 + (xx - 15.0) ** 2 < 5 ** 2
    right = (yy - 23.5) ** 2 + (xx - 32.0) ** 2 < 5 ** 2
    files = sorted((tmp_path / "lung3d").glob("*.dcm"))
    for index, path in enumerate(files):
        ds = pydicom.dcmread(path)
        ds.add_new(0x00280120, "SS", 32767)
        hu = np.full((48, 48), -1000, dtype=np.int16)
        hu[body] = 40
        if 1 <= index <= 6:
            hu[left | right] = -850
        if index == 4:
            hu[10, 23] = -850
        ds.Rows = ds.Columns = 48
        ds.PixelData = (hu + 1024).astype(np.int16).tobytes()
        ds.save_as(path)
    mask, crop, shape, confidence, reason, components, _ = m3.build_lung_mask_3d(files)
    assert shape == (48, 48) and confidence == "reliable" and reason == ""
    assert components == 2
    assert mask.sum() > 500
    assert mask[:, 0, :].sum() == 0 and mask[:, -1, :].sum() == 0
    artifact = tmp_path / "lung.npz"
    m3.save_lung_mask(mask, crop, shape, confidence, reason, ["sop"] * len(files), artifact)
    loaded, loaded_crop, loaded_shape, loaded_confidence, loaded_reason = m3.load_lung_mask(artifact)
    assert np.array_equal(loaded, mask)
    assert (loaded_crop, loaded_shape, loaded_confidence, loaded_reason) == (crop, shape, confidence, reason)


def test_lung_mask_3d_reports_no_lung_without_inventing_mask(tmp_path):
    make_series(tmp_path / "no_lung3d", [i * 2.5 for i in range(4)])
    yy, xx = np.mgrid[:48, :48]
    body = (yy - 23.5) ** 2 + (xx - 23.5) ** 2 < 18 ** 2
    for path in (tmp_path / "no_lung3d").glob("*.dcm"):
        ds = pydicom.dcmread(path)
        ds.add_new(0x00280120, "SS", 32767)
        hu = np.full((48, 48), -1000, dtype=np.int16)
        hu[body] = 40
        ds.Rows = ds.Columns = 48
        ds.PixelData = (hu + 1024).astype(np.int16).tobytes()
        ds.save_as(path)
    mask, _, _, confidence, reason, components, _ = m3.build_lung_mask_3d(
        sorted((tmp_path / "no_lung3d").glob("*.dcm")))
    assert not mask.any() and components == 0
    assert confidence == "no_lung_found" and "khong_tim_thay" in reason


def test_lung_mask_3d_is_used_by_series_pipeline(tmp_path):
    rec = build(tmp_path, "lung_series3d", n_slices=12)
    series, rows, _, _ = run(tmp_path, rec, k=6)
    assert series["lung_confidence"] == "reliable"
    assert series["lung_components_3d"] >= 2
    lung_root = m3._mask_dir_name("lung_masks")
    assert (tmp_path / lung_root / Path(series["lung_mask_file"]).relative_to(lung_root)).is_file()
    assert all(row["lung_mask_confidence"] == "reliable" for row in rows)


def test_lung_mask_confidence_maps_to_review_not_reject():
    assert m3.classify_series({"loai": False, "lung_confidence": "review"}) == (
        "REVIEW", "lung_mask_review")
    assert m3.classify_series({"loai": False, "lung_confidence": "no_lung_found"}) == (
        "REVIEW", "lung_mask_no_lung_found")


def test_padding_ngoai_khung_quet_chi_ghi_nhan_khong_gan_co(tmp_path):
    s, rows, _, _ = run(tmp_path, build(tmp_path, "pad", intercept=0, repr_=1, bits=16, pad_corners=-2048))
    assert s["frac_oor_out_fov_mean"] == 1.0 and s["frac_oor_in_fov_max"] == 0.0
    assert s["n_flag_oor_in_fov"] == 0 and not s["loai"]
    assert s["hu_min"] > -2048 and s["lung_median"] == pytest.approx(-850, abs=25)  # bo vung ngoai FOV


def test_ngoai_thang_trong_khung_quet_bi_gan_co(tmp_path):
    rec = build(tmp_path, "oor", intercept=0, repr_=1, bits=16, oor_inside_idx=tuple(range(10)))
    s, rows, _, _ = run(tmp_path, rec, k=40)                 # lay het 40 lat
    assert s["n_flag_oor_in_fov"] == 10
    assert s["flag_ratio"] == 0.25 and not s["loai"]         # duoi 40%: chi ghi co


def test_tren_40_phan_tram_lat_co_thi_loai(tmp_path):
    rec = build(tmp_path, "blank", blank_idx=tuple(range(0, 20)))   # 20/40 = 50% lat trong
    s, _, _, _ = run(tmp_path, rec, k=40)
    assert s["n_flag_blank"] == 20 and s["flag_ratio"] == 0.5 and s["loai"]


def test_intercept_sai_trong_header_bi_bat_o_muc_series(tmp_path):
    # anh luu voi -1024 nhung header ghi 0: toan bo HU cao hon that 1024.
    # Hanh vi hien tai (ghi lai co chu y): KHONG lat nao bi gan co nen KHONG bi loai boi quy tac 40%;
    # chi con canh bao "nhan_dien_phoi_kem" (khong tim thay phoi o lat nao) bat duoc.
    s, rows, _, _ = run(tmp_path, build(tmp_path, "wrong", header_intercept=0))
    assert s["lung_slice_frac"] == 0.0 and np.isnan(s["lung_peak"])
    assert "nhan_dien_phoi_kem" in s["canh_bao"]
    assert s["flag_ratio"] == 0.0 and s["loai"] is False


def test_dinh_phoi_do_tren_mat_na_phoi_khong_bi_khong_khi_lan_at(tmp_path):
    # nguoi nho + nhieu manh (60 HU): khong khi ngoai co the chiem ~70% khung quet, duoi dinh cua no
    # tran vao cua so phoi; do tren toan anh se cho dinh o mep (-945). Do tren mat na phoi thi khong.
    s, _, _, _ = run(tmp_path, build(tmp_path, "noisy", noise=60.0, scale=0.6))
    assert abs(s["lung_peak"] + 850) <= 30
    assert "o_bien" not in s["canh_bao"]


def test_dinh_mo_mem_khong_bi_dinh_mo_lan_at(tmp_path):
    s, _, _, _ = run(tmp_path, build(tmp_path, "fat", fat=True))
    assert abs(s["soft_peak"] - 40) <= 20     # cua so (-20, 150) loai dinh mo o -100


def test_vanh_padding_lech_vai_diem_anh_khong_bi_gan_co(tmp_path):
    # vong padding cua may nho hon vong cua minh ~2 diem anh: khong duoc gan co (bo vanh 3 diem anh)
    s, _, _, _ = run(tmp_path, build(tmp_path, "ring2", intercept=0, repr_=1, bits=16, pad_ring=2.0))
    assert s["n_flag_oor_in_fov"] == 0 and s["loai"] is False


def test_vanh_padding_lon_hon_vanh_bo_van_bi_gan_co(tmp_path):
    # vanh padding day 8 diem anh nam trong khung quet: van phai bi bat
    s, _, _, _ = run(tmp_path, build(tmp_path, "ring8", intercept=0, repr_=1, bits=16, pad_ring=8.0))
    assert s["n_flag_oor_in_fov"] > 0 and s["loai"] is True


def test_lay_mau_cach_deu_theo_z_khong_phu_thuoc_ten_file(tmp_path):
    s, rows, _, _ = run(tmp_path, build(tmp_path, "even", n_slices=61), k=7)
    assert [r["z_index"] for r in rows] == [0, 10, 20, 30, 40, 50, 60]
    zs = [r["z_pos"] for r in rows]
    assert zs == sorted(zs) and np.allclose(np.diff(zs), 25.0)


def test_tukey_iqr():
    out, (q1, q3, iqr) = m3.tukey(pd.Series([1.0] * 5 + [2.0] * 5 + [100.0]))
    assert out.iloc[-1] and out.sum() == 1
    out0, _ = m3.tukey(pd.Series([5.0] * 10 + [6.0]))        # IQR = 0: khong ket luan
    assert not out0.any()


def test_iqr_toan_bo_va_theo_nhom():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"intercept": [-1024] * 10 + [0] * 3, "bits_stored": [12] * 10 + [16] * 3,
                       "pixel_repr": [0] * 10 + [1] * 3,
                       "lung_peak": list(-850 + rng.normal(0, 5, 10)) + [-840, -845, -850],
                       "soft_peak": [40.0] * 13, "lung_median": [-850.0] * 13, "noise_median": [15.0] * 13,
                       "loai": False, "canh_bao": ""})
    df.loc[3, "lung_peak"] = -600                            # 1 series lech trong nhom 10 series
    out = m3.add_iqr_flags(df)
    assert "lung_peak;" in out.loc[3, "iqr_group"] and "lung_peak;" in out.loc[3, "iqr_global"]
    assert out.loc[10:, "iqr_group"].eq("").all()            # nhom 3 series: khong so sanh nhom
    assert out.loc[10, "iqr_group_note"].startswith("nhom<")
    assert bool(out.loc[3, "can_xem_lai"]) and not out.loc[0, "can_xem_lai"]


def test_cache_chay_tiep(tmp_path, monkeypatch):
    rec = build(tmp_path, "cache", n_slices=10)
    job = (str(tmp_path), rec, 5, str(tmp_path / "c"), False)
    first = m3.process_series(job)
    second = m3.process_series(job)
    assert first[3] is False and second[3] is True and first[0]["n_sampled"] == second[0]["n_sampled"]
    monkeypatch.setattr(m3, "PREPROCESSING_VERSION", m3.PREPROCESSING_VERSION + 1)
    pre_changed = m3.process_series(job)
    assert pre_changed[3] is False
    monkeypatch.setattr(m3, "CACHE_SCHEMA_VERSION", m3.CACHE_SCHEMA_VERSION + 1)
    schema_changed = m3.process_series(job)
    assert schema_changed[3] is False
    assert m3.process_series((str(tmp_path), rec, 5, str(tmp_path / "c"), True))[3] is False  # --force
    assert m3.process_series((str(tmp_path), rec, 6, str(tmp_path / "c"), False))[3] is False  # doi tham so


def test_series_exception_is_recorded_as_review_and_does_not_escape(tmp_path, monkeypatch):
    rec = build(tmp_path, "broken")
    def fail(_args):
        raise ValueError("bad geometry")
    monkeypatch.setattr(m3, "process_series", fail)
    series, slices, counts, cache_hit = m3.safe_process_series((str(tmp_path), rec, 30, str(tmp_path / "cache"), False))
    assert not slices and not cache_hit
    assert series["qc_status"] == "REVIEW"
    assert "ValueError:bad geometry" in series["qc_reason"]
    rows = m3.add_iqr_flags(pd.DataFrame([{**series, "intercept": 0, "bits_stored": 16, "pixel_repr": 1,
                                           **{m: np.nan for m in m3.IQR_METRICS}}]))
    assert rows.loc[0, "qc_status"] == "REVIEW"


def test_dau_cuoi_main_ghi_du_file_va_loai_dung(tmp_path):
    raw = tmp_path / "raw"
    recs = [build(raw, f"G{i}", n_slices=30) for i in range(2)]
    recs.append(build(raw, "BAD", n_slices=30, blank_idx=tuple(range(0, 20))))
    rows = []
    for r in recs:
        rows.append({**r, "ok": True, "loi": "", "slope": 1.0, "intercept": -1024.0, "bits_stored": 12,
                     "pixel_repr": 0, "manufacturer": "FAKE", "kernel": "K"})
    rows.append({"patient_id": "M2BAD", "series_uid": "u", "folder": "x", "ok": False,
                 "loi": "lat_trung_vi_tri(1)", "slope": 1.0, "intercept": 0.0, "bits_stored": 16,
                 "pixel_repr": 1, "manufacturer": "F", "kernel": "K"})
    pd.DataFrame(rows).to_csv(tmp_path / "h.csv", index=False)
    code = m3.main(["--headers", str(tmp_path / "h.csv"), "--raw", str(raw), "--meta-dir", str(tmp_path / "meta"),
                    "--fig-dir", str(tmp_path / "fig"), "--k", "30", "--workers", "1"])
    assert code == 0
    for f in ("hu_check.csv", "hu_check_slices.csv", "hu_series_rules.csv", "excluded_series.csv"):
        assert (tmp_path / "meta" / f).exists()
    result = pd.read_csv(tmp_path / "meta" / "hu_check.csv").set_index("patient_id")
    assert result.loc["M2BAD", "qc_status"] == "REVIEW"
    assert result.loc["BAD", "qc_status"] == "REJECT"
    slice_report = pd.read_csv(tmp_path / "meta" / "hu_check_slices.csv")
    assert {"sample_stage", "qc_status", "qc_reason"}.issubset(slice_report.columns)
    ex = pd.read_csv(tmp_path / "meta" / "excluded_series.csv")
    assert set(ex["patient_id"]) == {"M2BAD", "BAD"}
    assert set(ex["nguon"]) == {"module2_series_headers", "module3_hu_check"}
    assert (tmp_path / "fig" / "day1_m3_hu_overview.png").exists()
    assert len(pd.read_csv(tmp_path / "meta" / "hu_check_slices.csv")) == 90
