r"""Day 1 - Module 3 (v3): kiem tra HU, QC thich ung va lung mask heuristic 3D.

Khong sua DICOM raw hoac resample. QC, padding mask va lung mask duoc ghi rieng theo version.

Quy trinh moi series (chi series ok=True o Module 2):
  1. Sap lat theo geometry; doc 30 lat cach deu, them 15 lat neu phat hien co.
  2. Connected components 3D tao lung mask; padding duoc tach khoi HU chi khi metadata duoc xac minh.
  3. Tren lat QC: doi chieu HU pydicom/SimpleITK; do khoang HU, noise va flag theo quy tac co dinh.
  4. Gop histogram: dinh phoi [-950,-650], dinh mo mem [-100,150]; tu phan vi Q1/Q2/Q3.
  5. Lat co co ky thuat neu: khong doc duoc anh | vung ngoai thang TRONG khung quet | SimpleITK != HU tu tinh |
     anh trong | trung vi HU phoi nam ngoai [-1000,-500].
     Series bi LOAI neu ty le lat gan co > 40%. Duoi 40% chi ghi co.
  6. Ngoai le theo IQR (Tukey, k=1.5) tren cac chi so lien tuc cua series: so voi TOAN BO series
     va so voi NHOM CUNG KIEU LUU (intercept, bits_stored, pixel_repr; nhom >= 8 series).

Cach chay:
    python scripts\day1_m3_hu_check.py --limit 3
    python scripts\day1_m3_hu_check.py                 # 4 tien trinh song song, co luu de chay tiep
    python scripts\day1_m3_hu_check.py --force         # do lai tu dau, bo qua cache
    python scripts\day1_m3_hu_check.py --workers 1     # chay tuan tu (de go loi)

Dau ra (thu muc metadata\ va reports\figures\):
    hu_check.csv (1 dong/series), hu_check_slices.csv (1 dong/lat mau), hu_series_rules.csv,
    qc_pre8_schema3\ (reports/cache/masks versioned separately),
    day1_m3_hu_overview.png, m3_flagged\<benh nhan>.png (series can xem lai)
"""
import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom

sys.path.insert(0, str(Path(__file__).resolve().parent))
import day1_m2_dicom_headers as m2  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# ---- Tham so (gia tri khoi dau, do bang so lieu that o lan chay dau roi chinh) ----
PREPROCESSING_VERSION = 9
CACHE_SCHEMA_VERSION = 3
ACCEPTABLE_PADDING_STATUSES = frozenset({
    "verified",
    "not_present_clean",
    "not_present_out_of_fov_only",
    "vr_mismatch_clean_in_fov",
})
K_SLICES = 30            # Cau 2C
EXPANDED_SLICES = 15
FLAG_RATIO = 0.40        # Cau 8A: loai neu > 40% lat mau bi gan co
OOR_LO, OOR_HI = -1100, 4100        # ngoai thang HU
OOR_IN_FOV_MAX = 0.001   # ty le voxel ngoai thang TRONG khung quet de gan co
LUNG_FOUND_MIN = 0.02    # dien tich phoi / dien tich khung quet de coi la "co phoi"
LUNG_MIN_COMPONENT = 0.005
LUNG_MEDIAN_RANGE = (-1000, -500)   # trung vi HU phoi hop le
LUNG_SLICE_FRAC_MIN = 0.30          # ty le lat mau co phoi toi thieu (canh bao nhan dien)
FOV_MARGIN = 3           # bo vanh 3 diem anh o mep khung quet khi xet "ngoai thang trong khung quet"
LUNG_PEAK_WIN, SOFT_WIN = (-1000, -500), (-20, 150)   # dinh phoi (tren mat na phoi), dinh mo mem (loai dinh mo)
BIN = 10
EDGES = np.arange(-2100, 3300 + BIN, BIN)
IQR_K = 1.5
IQR_METRICS = ["lung_peak", "soft_peak", "lung_median", "noise_median"]
GROUP_KEYS = ["intercept", "bits_stored", "pixel_repr"]
MIN_GROUP = 8


def _mask_dir_name(kind):
    return f"{kind}_pre{PREPROCESSING_VERSION}_schema{CACHE_SCHEMA_VERSION}"


def _output_version_name():
    return f"pre{PREPROCESSING_VERSION}_schema{CACHE_SCHEMA_VERSION}"


# ---------- cac phep do tren mot lat ----------
def fov_mask(shape, margin=0):
    """Khung quet hinh tron noi tiep trong anh. margin > 0: thu nho ban kinh de bo vanh o mep."""
    h, w = shape
    yy, xx = np.ogrid[:h, :w]
    ry, rx = max(h / 2 - margin, 1e-6), max(w / 2 - margin, 1e-6)
    return ((yy - (h - 1) / 2) / ry) ** 2 + ((xx - (w - 1) / 2) / rx) ** 2 <= 1.0


def local_noise(hu, fov, valid=None):
    """Do nhieu: trung vi do lech chuan cuc bo (cua so 5x5) tren vung mo mem dong nhat (HU 0..80)."""
    from numpy.lib.stride_tricks import sliding_window_view as swv
    if min(hu.shape) < 8:
        return float("nan")
    win = swv(hu.astype(np.float32), (5, 5))
    mean, sd = win.mean(axis=(-1, -2)), win.std(axis=(-1, -2))
    sel = fov[2:-2, 2:-2] & (mean >= 0) & (mean <= 80) & (sd < 40)
    if valid is not None:
        valid_windows = swv(valid, (5, 5)).all(axis=(-1, -2))
        sel &= valid_windows
    return float(np.median(sd[sel])) if sel.sum() >= 200 else float("nan")


def build_lung_mask_2d_slice(hu, fov, valid=None):
    """Build a 2D internal-air lung mask for a single slice."""
    import SimpleITK as sitk

    def label(mask):
        return sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray(mask.astype(np.uint8))))

    if valid is None:
        valid = np.ones(hu.shape, dtype=bool)
    lab = label((hu > -400) & valid)
    if lab.max() == 0:
        return np.zeros(hu.shape, dtype=bool)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    body = lab == sizes.argmax()
    rows, cols = np.where(body.any(1))[0], np.where(body.any(0))[0]
    r0, r1 = rows[0], rows[-1] + 1
    c0, c1 = cols[0], cols[-1] + 1
    box = hu[r0:r1, c0:c1]
    valid_box = valid[r0:r1, c0:c1]
    lab2 = label((box < -400) & valid_box)
    border = set(np.unique(np.concatenate([lab2[0], lab2[-1], lab2[:, 0], lab2[:, -1]])).tolist())
    sizes2 = np.bincount(lab2.ravel())
    min_area = LUNG_MIN_COMPONENT * fov.sum()
    keep = [i for i in range(1, len(sizes2)) if i not in border and sizes2[i] >= min_area]
    if not keep:
        return np.zeros(hu.shape, dtype=bool)
    out = np.zeros(hu.shape, dtype=bool)
    out[r0:r1, c0:c1] = np.isin(lab2, keep) & valid_box
    return out


def lung_stats(hu, fov, valid=None, lung_mask=None):
    """Nhan dien phoi: khong khi (HU<-400) nam KIN trong khung bao cua than (khong cham bien khung)."""
    if valid is None:
        valid = np.ones(hu.shape, dtype=bool)
    if lung_mask is None:
        lung_mask = build_lung_mask_2d_slice(hu, fov, valid)
    lung = lung_mask & valid & fov
    if not lung.any():
        return 0.0, float("nan"), np.empty(0)
    return float(lung.sum() / max(1, (fov & valid).sum())), float(np.median(hu[lung])), hu[lung]


def _largest_body_bbox(hu, valid):
    """Find the largest 2D soft-tissue component and return its inclusive image bounds."""
    import SimpleITK as sitk
    labels_img = sitk.ConnectedComponent(sitk.GetImageFromArray(((hu > -400) & valid).astype(np.uint8)))
    labels = sitk.GetArrayViewFromImage(labels_img)
    sizes = np.bincount(labels.ravel())
    if len(sizes) <= 1:
        return None
    sizes[0] = 0
    body_id = int(sizes.argmax())
    yy, xx = np.where(labels == body_id)
    if not len(yy):
        return None
    return int(yy.min()), int(yy.max()) + 1, int(xx.min()), int(xx.max()) + 1


def build_lung_mask_3d(files):
    """Build a 3D internal-air mask, cropped to the union body box to bound memory use."""
    import SimpleITK as sitk
    files = list(files)
    boxes, source_sops, review_reasons = [], [], set()
    image_shape = None
    for path in files:
        ds = pydicom.dcmread(str(path), force=True)
        stored = ds.pixel_array
        if image_shape is None:
            image_shape = stored.shape
        elif stored.shape != image_shape:
            raise ValueError(f"kich_thuoc_slice_khong_dong_nhat:{path}")
        slope, intercept, hu_status, _ = _hu_transform(ds)
        padding_mask, padding = _padding_metadata(ds, stored)
        source_sops.append(str(getattr(ds, "SOPInstanceUID", "")))
        if hu_status != "verified":
            review_reasons.add("hu_transform_review")
            boxes.append(None)
            continue
        valid = ~padding_mask if padding["padding_status"] == "verified" else np.ones(stored.shape, bool)
        hu = stored.astype(np.float32) * slope + intercept
        resolved_pad = _resolve_padding_status(padding, hu, valid, fov_mask(stored.shape, FOV_MARGIN), fov_mask(stored.shape))
        if resolved_pad["padding_status"] == "review":
            review_reasons.add("padding_metadata_review")
        boxes.append(_largest_body_bbox(hu, valid))

    if not files or image_shape is None:
        raise ValueError("series_khong_co_slice")
    usable = [box for box in boxes if box is not None]
    if not usable:
        return np.zeros((len(files), 1, 1), np.uint8), (0, 1, 0, 1), image_shape, \
            "no_lung_found", "khong_tim_thay_body_component", 0, source_sops
    y0, y1 = min(b[0] for b in usable), max(b[1] for b in usable)
    x0, x1 = min(b[2] for b in usable), max(b[3] for b in usable)
    air_volume = np.zeros((len(files), y1 - y0, x1 - x0), dtype=np.uint8)
    fov = fov_mask(image_shape, FOV_MARGIN)[y0:y1, x0:x1]
    for index, path in enumerate(files):
        ds = pydicom.dcmread(str(path), force=True)
        stored = ds.pixel_array
        slope, intercept, hu_status, _ = _hu_transform(ds)
        padding_mask, padding = _padding_metadata(ds, stored)
        if hu_status != "verified":
            continue
        hu = stored.astype(np.float32) * slope + intercept
        valid = ~padding_mask if padding["padding_status"] == "verified" else np.ones(stored.shape, bool)
        crop_valid = valid[y0:y1, x0:x1]
        air_volume[index] = ((hu[y0:y1, x0:x1] < -400) & crop_valid & fov).astype(np.uint8)

    component_filter = sitk.ConnectedComponentImageFilter()
    component_filter.SetFullyConnected(True)
    labels_img = component_filter.Execute(sitk.GetImageFromArray(air_volume))
    del air_volume
    labels = sitk.GetArrayViewFromImage(labels_img)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    border = set(np.unique(np.concatenate((labels[:, 0, :].ravel(), labels[:, -1, :].ravel(),
                                           labels[:, :, 0].ravel(), labels[:, :, -1].ravel()))).tolist())
    min_voxels = max(1, int(round(LUNG_MIN_COMPONENT * fov.sum())))
    keep = np.asarray([i for i in range(1, len(sizes)) if sizes[i] >= min_voxels and i not in border],
                      dtype=np.uint32)
    n_kept = int(len(keep))
    lung_volume = np.isin(labels, keep).astype(np.uint8) if n_kept else np.zeros(labels.shape, np.uint8)
    del labels, labels_img
    if n_kept == 0:
        confidence, reason = "no_lung_found", "khong_tim_thay_component_phoi_3d"
    elif review_reasons:
        confidence, reason = "review", ";".join(sorted(review_reasons))
    else:
        confidence, reason = "reliable", ""
    return lung_volume, (y0, y1, x0, x1), image_shape, confidence, reason, n_kept, source_sops


def build_lung_mask_2d_volume(files, crop, image_shape):
    """Fallback slice-wise 2D lung mask when 3D connectivity leaks to the body-box border."""
    y0, y1, x0, x1 = crop
    fov_full = fov_mask(image_shape, FOV_MARGIN)
    lung_volume = np.zeros((len(files), y1 - y0, x1 - x0), dtype=np.uint8)
    for index, path in enumerate(files):
        ds = pydicom.dcmread(str(path), force=True)
        stored = ds.pixel_array
        slope, intercept, hu_status, _ = _hu_transform(ds)
        if hu_status != "verified":
            continue
        padding_mask, padding = _padding_metadata(ds, stored)
        valid = ~padding_mask if padding["padding_status"] == "verified" else np.ones(stored.shape, bool)
        hu = stored.astype(np.float32) * slope + intercept
        slice_mask = build_lung_mask_2d_slice(hu, fov_full, valid)
        lung_volume[index] = slice_mask[y0:y1, x0:x1].astype(np.uint8)
    return lung_volume


def save_lung_mask(mask, crop, image_shape, confidence, reason, source_sops, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    packed = np.packbits(mask.reshape(-1), bitorder="little")
    np.savez_compressed(path, mask_bits=packed, shape=np.asarray(mask.shape, np.int32),
                        crop=np.asarray(crop, np.int32), image_shape=np.asarray(image_shape, np.int32),
                        confidence=np.asarray(confidence), reason=np.asarray(reason),
                        source_sop_uids=np.asarray(source_sops, dtype=str))


def load_lung_mask(path):
    with np.load(path, allow_pickle=False) as payload:
        shape = tuple(int(x) for x in payload["shape"])
        count = int(np.prod(shape))
        mask = np.unpackbits(payload["mask_bits"], bitorder="little", count=count).reshape(shape).astype(bool)
        crop = tuple(int(x) for x in payload["crop"])
        image_shape = tuple(int(x) for x in payload["image_shape"])
        confidence = str(payload["confidence"].item())
        reason = str(payload["reason"].item())
    return mask, crop, image_shape, confidence, reason


def _padding_metadata(ds, stored):
    """Build a padding mask only when the DICOM stored-value metadata is self-consistent."""
    zeros = np.zeros(stored.shape, dtype=bool)
    value_elem = ds.get(0x00280120)
    limit_elem = ds.get(0x00280121)
    if value_elem is None and limit_elem is None:
        return zeros, {"padding_status": "not_present", "padding_reason": "pixel_padding_tags_absent",
                       "padding_value_stored": None,
                       "padding_range_limit_stored": None, "padding_vr": "", "padding_range_vr": "",
                       "padding_fraction": 0.0}

    def review(reason, value=None, limit=None, vr="", range_vr=""):
        return zeros, {"padding_status": "review", "padding_reason": reason,
                       "padding_value_stored": value, "padding_range_limit_stored": limit,
                       "padding_vr": vr, "padding_range_vr": range_vr, "padding_fraction": 0.0}

    rep = getattr(ds, "PixelRepresentation", None)
    allocated = getattr(ds, "BitsAllocated", None)
    bits = getattr(ds, "BitsStored", None)
    high = getattr(ds, "HighBit", None)
    try:
        rep, allocated, bits, high = int(rep), int(allocated), int(bits), int(high)
    except (TypeError, ValueError):
        return review("thieu_hoac_khong_doc_duoc_PixelRepresentation_BitsAllocated_BitsStored_HighBit",
                      vr=value_elem.VR if value_elem else "", range_vr=limit_elem.VR if limit_elem else "")
    if rep not in (0, 1) or allocated not in (8, 16, 32, 64) or not (1 <= bits <= allocated):
        return review("PixelRepresentation_hoac_bit_depth_khong_hop_le",
                      vr=value_elem.VR if value_elem else "", range_vr=limit_elem.VR if limit_elem else "")
    if high != bits - 1:
        return review("HighBit_khong_bang_BitsStored_tru_1",
                      vr=value_elem.VR if value_elem else "", range_vr=limit_elem.VR if limit_elem else "")
    if (rep == 1 and stored.dtype.kind != "i") or (rep == 0 and stored.dtype.kind != "u"):
        return review("pixel_array_dtype_khong_khop_PixelRepresentation",
                      vr=value_elem.VR if value_elem else "", range_vr=limit_elem.VR if limit_elem else "")
    if value_elem is None:
        return review("co_PixelPaddingRangeLimit_nhung_thieu_PixelPaddingValue",
                      range_vr=limit_elem.VR if limit_elem else "")

    expected_vr = "SS" if rep == 1 else "US"
    value_vr = value_elem.VR
    range_vr = limit_elem.VR if limit_elem else ""
    if value_vr != expected_vr or (limit_elem is not None and range_vr != expected_vr):
        return review("VR_padding_khong_khop_PixelRepresentation", vr=value_vr, range_vr=range_vr)

    lower, upper = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if rep else (0, (1 << bits) - 1)

    def scalar(elem):
        v = elem.value
        if isinstance(v, (list, tuple)) or not isinstance(v, (int, np.integer)):
            raise ValueError("padding_value_khong_phai_so_nguyen_don")
        return int(v)

    try:
        value = scalar(value_elem)
        limit = scalar(limit_elem) if limit_elem is not None else None
    except (TypeError, ValueError) as e:
        return review(str(e), vr=value_vr, range_vr=range_vr)
    if not lower <= value <= upper or (limit is not None and not lower <= limit <= upper):
        return review("gia_tri_padding_nam_ngoai_BitsStored", value, limit, value_vr, range_vr)
    if limit is not None:
        photo = str(getattr(ds, "PhotometricInterpretation", ""))
        if photo == "MONOCHROME1" and value < limit:
            return review("thu_tu_PixelPaddingValue_RangeLimit_mau_thuan_Monochrome1",
                          value, limit, value_vr, range_vr)
        if photo in ("MONOCHROME2", "PALETTE COLOR") and value > limit:
            return review("thu_tu_PixelPaddingValue_RangeLimit_mau_thuan", value, limit, value_vr, range_vr)
        if photo not in ("MONOCHROME1", "MONOCHROME2", "PALETTE COLOR"):
            return review("PhotometricInterpretation_khong_ho_tro_cho_padding_range",
                          value, limit, value_vr, range_vr)
        lo, hi = sorted((value, limit))
        mask = (stored >= lo) & (stored <= hi)
    else:
        mask = stored == value
    return mask, {"padding_status": "verified", "padding_reason": "", "padding_value_stored": value,
                  "padding_range_limit_stored": limit, "padding_vr": value_vr,
                  "padding_range_vr": range_vr, "padding_fraction": float(mask.mean())}


def _resolve_padding_status(padmeta, hu, valid, valid_fov_mask, fov_full):
    """Resolve padding QC status using HU range evidence when optional padding tags are absent or VR-mismatched."""
    resolved = dict(padmeta)
    status = resolved.get("padding_status")
    if status == "verified":
        return resolved
    oor = (hu < OOR_LO) | (hu > OOR_HI)
    valid_in_fov = valid & valid_fov_mask
    valid_outer = valid & ~fov_full
    frac_oor_in_fov = float(oor[valid_in_fov].mean()) if valid_in_fov.any() else 0.0
    frac_oor_out_fov = float(oor[valid_outer].mean()) if valid_outer.any() else 0.0
    if status == "not_present":
        if frac_oor_in_fov > OOR_IN_FOV_MAX:
            resolved["padding_status"] = "review"
            resolved["padding_reason"] = "pixel_padding_tags_absent_oor_in_fov"
        elif frac_oor_out_fov > 0.0:
            resolved["padding_status"] = "not_present_out_of_fov_only"
            resolved["padding_reason"] = "pixel_padding_tags_absent_clean_in_fov"
        else:
            resolved["padding_status"] = "not_present_clean"
            resolved["padding_reason"] = "pixel_padding_tags_absent_clean"
    elif status == "review" and resolved.get("padding_reason") == "VR_padding_khong_khop_PixelRepresentation":
        if frac_oor_in_fov <= OOR_IN_FOV_MAX:
            resolved["padding_status"] = "vr_mismatch_clean_in_fov"
    return resolved


def _hu_transform(ds):
    """Return a validated linear transform; do not silently invent missing HU metadata."""
    if "ModalityLUTSequence" in ds:
        return None, None, "review", "ModalityLUTSequence_khong_duoc_module_HU_xu_ly"
    if "RescaleSlope" not in ds or "RescaleIntercept" not in ds:
        return None, None, "review", "thieu_RescaleSlope_hoac_RescaleIntercept"
    try:
        slope = float(ds.RescaleSlope)
        intercept = float(ds.RescaleIntercept)
    except (TypeError, ValueError):
        return None, None, "review", "RescaleSlope_hoac_RescaleIntercept_khong_doc_duoc"
    if not math.isfinite(slope) or not math.isfinite(intercept) or slope == 0:
        return None, None, "review", "RescaleSlope_hoac_RescaleIntercept_khong_hop_le"
    return slope, intercept, "verified", ""


def _save_padding_mask(mask, path, provenance, valid_fov_mask=None):
    """Persist independent padding and valid-FOV masks without changing source pixels."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    packed = np.packbits(mask.reshape(-1), bitorder="little")
    payload = {"mask_bits": packed, "shape": np.asarray(mask.shape, dtype=np.int32),
               "provenance": np.asarray(json.dumps(provenance, sort_keys=True))}
    if valid_fov_mask is not None:
        payload["valid_fov_bits"] = np.packbits(valid_fov_mask.reshape(-1), bitorder="little")
    np.savez_compressed(path, **payload)


def load_padding_mask(path):
    """Load a persisted bit-packed mask and its provenance for auditing or downstream QC."""
    with np.load(path, allow_pickle=False) as payload:
        shape = tuple(int(x) for x in payload["shape"])
        count = int(np.prod(shape))
        mask = np.unpackbits(payload["mask_bits"], bitorder="little", count=count).reshape(shape).astype(bool)
        provenance = json.loads(str(payload["provenance"].item()))
    return mask, provenance


def load_valid_fov_mask(path):
    """Load the separately persisted analysis-FOV mask, or None for legacy artifacts."""
    with np.load(path, allow_pickle=False) as payload:
        if "valid_fov_bits" not in payload:
            return None
        shape = tuple(int(x) for x in payload["shape"])
        count = int(np.prod(shape))
        return np.unpackbits(payload["valid_fov_bits"], bitorder="little", count=count).reshape(shape).astype(bool)


def analyze_slice(path, padding_mask_dir=None, patient_id=None, series_uid=None, lung_mask=None,
                  lung_confidence="unavailable"):
    """Analyze a DICOM slice and persist a separate, bit-packed padding mask when requested."""
    import SimpleITK as sitk
    row = {"file": Path(path).name, "read_ok": False}
    try:
        ds = pydicom.dcmread(str(path), force=True)
        stored = ds.pixel_array
        valid_fov_mask = fov_mask(stored.shape, FOV_MARGIN)
        fov_full = fov_mask(stored.shape)
        slope, inter, hu_status, hu_reason = _hu_transform(ds)
        padding_mask, padmeta = _padding_metadata(ds, stored)
        bits_meta = {k: getattr(ds, k, None) for k in
                     ("BitsAllocated", "BitsStored", "HighBit", "PixelRepresentation")}
        hu = None
        valid = ~padding_mask if padmeta["padding_status"] == "verified" else np.ones(stored.shape, dtype=bool)
        if hu_status == "verified":
            hu = stored.astype(np.float32) * slope + inter
            padmeta = _resolve_padding_status(padmeta, hu, valid, valid_fov_mask, fov_full)
        provenance = {
            "source_file": str(path), "series_instance_uid": str(getattr(ds, "SeriesInstanceUID", "")),
            "sop_instance_uid": str(getattr(ds, "SOPInstanceUID", "")),
            "padding_source_tags": ["0028,0120", "0028,0121"],
            "pixel_metadata_source_tags": ["0028,0100", "0028,0101", "0028,0102", "0028,0103"],
            "hu_source_tags": ["0028,1053", "0028,1052"],
            "pixel_metadata": bits_meta, **padmeta,
            "hu_transform_status": hu_status, "rescale_slope": slope,
            "rescale_intercept": inter, "hu_formula": "stored_decoded * RescaleSlope + RescaleIntercept"
            if hu_status == "verified" else None,
            "pixel_array_stage": "pydicom_decoded_before_modality_transform",
            "valid_fov_margin_pixels": FOV_MARGIN,
            "raw_pixel_data_modified": False,
        }
        if padding_mask_dir is not None:
            mask_rel = Path(str(patient_id or getattr(ds, "PatientID", "unknown"))) \
                / str(series_uid or getattr(ds, "SeriesInstanceUID", "unknown")) \
                / f"{getattr(ds, 'SOPInstanceUID', Path(path).stem)}.npz"
            padding_mask_path = Path(padding_mask_dir) / mask_rel
            _save_padding_mask(padding_mask, padding_mask_path, provenance, valid_fov_mask)
            row["padding_mask_file"] = str(mask_rel)
    except Exception as e:
        row.update(err=f"{type(e).__name__}:{str(e)[:60]}")
        return row, None, None
    row.update(
        stored_dtype=str(stored.dtype), stored_min=int(stored.min()), stored_max=int(stored.max()),
        bits_allocated=bits_meta["BitsAllocated"], bits_stored=bits_meta["BitsStored"],
        high_bit=bits_meta["HighBit"], pixel_representation=bits_meta["PixelRepresentation"],
        hu_transform_status=hu_status, hu_transform_reason=hu_reason,
        rescale_slope=slope, rescale_intercept=inter,
        padding_source_tags="0028,0120;0028,0121", **padmeta)
    if hu_status != "verified":
        row.update(read_ok=True, hu_valid=False, sitk_equals_manual=None)
        return row, None, None
    if not valid.any():
        row.update(read_ok=True, hu_valid=False, hu_transform_status="review",
                   hu_transform_reason="toan_bo_pixel_la_padding", padding_status="review",
                   padding_reason="toan_bo_pixel_la_padding", sitk_equals_manual=None)
        return row, None, None
    valid_in_fov = valid & valid_fov_mask
    if not valid_in_fov.any():
        row.update(read_ok=True, hu_valid=False, padding_reason="khong_co_pixel_hop_le_trong_FOV",
                   sitk_equals_manual=None)
        return row, None, None
    try:
        sitk_arr = np.squeeze(sitk.GetArrayFromImage(sitk.ReadImage(str(path))))
    except Exception as e:
        row.update(err=f"SimpleITK:{type(e).__name__}:{str(e)[:48]}", read_ok=False, hu_valid=False)
        return row, None, None
    fov = valid_fov_mask                     # trong khung quet, da bo vanh mep
    oor = (hu < OOR_LO) | (hu > OOR_HI)
    lung_frac, lung_med, lung_vals = lung_stats(hu, fov, valid, lung_mask)
    valid_outer = valid & ~fov_full
    sitk_match = sitk_arr.shape == hu.shape and np.allclose(sitk_arr[valid], hu[valid], atol=0.5)
    row.update(
        read_ok=True, hu_valid=True, sitk_equals_manual=bool(sitk_match),
        hu_min=float(hu[valid_in_fov].min()), hu_max=float(hu[valid_in_fov].max()),
        hu_p50=float(np.median(hu[valid_in_fov])),
        frac_oor_total=float(oor[valid].mean()),
        frac_oor_in_fov=float(oor[valid_in_fov].mean()),
        frac_oor_out_fov=float(oor[valid_outer].mean()) if valid_outer.any() else 0.0,
        blank=bool(hu[valid_in_fov].std() < 1.0), noise=local_noise(hu, fov, valid),
        lung_frac=lung_frac, lung_found=bool(lung_frac >= LUNG_FOUND_MIN), lung_median=lung_med,
        lung_mask_confidence=lung_confidence)
    return row, np.histogram(hu[valid_in_fov], bins=EDGES)[0], np.histogram(lung_vals, bins=EDGES)[0]

def slice_flags(r):
    if not r["read_ok"]:
        return {"flag_unreadable": True, "flag_padding_review": False, "flag_hu_transform_review": False,
                "flag_oor_in_fov": False, "flag_sitk_mismatch": False,
                "flag_blank": False, "flag_lung_hu_invalid": False, "flagged": True,
                "flagged_for_reject": True}
    if not r.get("hu_valid", True):
        flags = {"flag_unreadable": False, "flag_padding_review": r.get("padding_status") == "review",
                 "flag_hu_transform_review": r.get("hu_transform_status") != "verified",
                "flag_oor_in_fov": False, "flag_sitk_mismatch": False,
                 "flag_blank": False, "flag_lung_hu_invalid": False, "flagged": True}
        flags["flagged_for_reject"] = any(value for key, value in flags.items()
                                           if key not in ("flag_padding_review", "flagged"))
        if r.get("padding_status") != "review" and not flags["flagged_for_reject"]:
            flags["flagged_for_reject"] = True
        return flags
    lo, hi = LUNG_MEDIAN_RANGE
    f = {"flag_unreadable": False,
         "flag_padding_review": r.get("padding_status") == "review",
         "flag_hu_transform_review": r.get("hu_transform_status") != "verified" or not r.get("hu_valid", True),
         "flag_oor_in_fov": r["frac_oor_in_fov"] > OOR_IN_FOV_MAX,
         "flag_sitk_mismatch": not r["sitk_equals_manual"],
         "flag_blank": r["blank"],
         "flag_lung_hu_invalid": bool(r["lung_found"] and not (lo <= r["lung_median"] <= hi))}
    f["flagged"] = any(f.values())
    reject_exclusions = {"flag_padding_review", "flagged"}
    if r.get("padding_status") == "review":
        # With unknown padding semantics, extreme stored values may be padding, not confirmed HU errors.
        reject_exclusions.add("flag_oor_in_fov")
    f["flagged_for_reject"] = any(value for key, value in f.items() if key not in reject_exclusions)
    return f


def classify_slice(r):
    """Apply the approved deterministic slice-level QC mapping."""
    review = ("flag_unreadable", "flag_padding_review", "flag_hu_transform_review", "flag_sitk_mismatch")
    warning = ("flag_oor_in_fov", "flag_blank", "flag_lung_hu_invalid")
    reasons = [name.removeprefix("flag_") for name in review + warning if r.get(name, False)]
    pad_status = r.get("padding_status")
    if pad_status == "vr_mismatch_clean_in_fov":
        reasons.append("padding_vr_mismatch_clean_in_fov")
    elif pad_status == "not_present_out_of_fov_only":
        reasons.append("padding_out_of_fov_untagged")
    if any(r.get(name, False) for name in review):
        return "REVIEW", ";".join(reasons)
    if any(r.get(name, False) for name in warning) or pad_status in ("vr_mismatch_clean_in_fov", "not_present_out_of_fov_only"):
        return "WARNING", ";".join(reasons)
    return "PASS", ""


def even_sample_indices(n, k, excluded=()):
    """Choose up to k evenly distributed indices from the not-yet-sampled positions."""
    candidates = np.asarray([i for i in range(n) if i not in set(excluded)], dtype=int)
    if not len(candidates) or k <= 0:
        return np.asarray([], dtype=int)
    chosen = np.round(np.linspace(0, len(candidates) - 1, min(k, len(candidates)))).astype(int)
    return candidates[np.unique(chosen)]


def classify_series(s):
    """Apply the approved deterministic series-level QC mapping."""
    loai = s.get("loai", False)
    if pd.notna(loai) and bool(loai):
        return "REJECT", "flag_ratio_gt_40_percent"
    review_reasons = []
    lung_confidence = s.get("lung_confidence", "reliable")
    if lung_confidence not in ("reliable", "fallback_2d", "unavailable", None) and pd.notna(lung_confidence):
        review_reasons.append("lung_mask_" + str(lung_confidence))
    for key, label in (("n_flag_unreadable", "slice_unreadable"),
                       ("n_flag_padding_review", "padding_metadata_review"),
                       ("n_flag_hu_transform_review", "hu_transform_review"),
                       ("n_flag_sitk_mismatch", "sitk_mismatch"),
                       ("n_flag_blank", "blank_slice")):
        value = s.get(key, 0)
        if pd.notna(value) and int(value) > 0:
            review_reasons.append(label)
    if "nhan_dien_phoi_kem" in str(s.get("canh_bao", "")):
        review_reasons.append("lung_heuristic_low_confidence")
    if review_reasons:
        return "REVIEW", ";".join(review_reasons)
    warning_reasons = []
    if lung_confidence == "fallback_2d":
        warning_reasons.append("lung_mask_2d_fallback")
    pad_status = s.get("padding_status")
    if pad_status == "vr_mismatch_clean_in_fov":
        warning_reasons.append("padding_vr_mismatch_clean_in_fov")
    elif pad_status == "not_present_out_of_fov_only":
        warning_reasons.append("padding_out_of_fov_untagged")
    for key, label in (("n_flag_oor_in_fov", "hu_range_signal"),
                       ("n_flag_lung_hu_invalid", "lung_hu_signal")):
        value = s.get(key, 0)
        if pd.notna(value) and int(value) > 0:
            warning_reasons.append(label)
    for key in ("iqr_global", "iqr_group"):
        if str(s.get(key, "")):
            warning_reasons.append("series_iqr_signal")
    if warning_reasons:
        return "WARNING", ";".join(dict.fromkeys(warning_reasons))
    return "PASS", ""


# ---------- tong hop mot series ----------
def peak_from_counts(counts, lo, hi):
    """Dinh histogram (bin 10 HU) trong [lo,hi]. Tra ve (HU, o_bien_hoac_khong_co)."""
    sel = (EDGES[:-1] >= lo) & (EDGES[:-1] <= hi - BIN)
    c = counts[sel]
    if c.sum() == 0:
        return float("nan"), True
    k = int(c.argmax())
    return float(EDGES[:-1][sel][k] + BIN / 2), bool(k == 0 or k == len(c) - 1)


def quantile_from_counts(counts, q):
    cum = counts.cumsum()
    if cum[-1] == 0:
        return float("nan")
    return float(EDGES[min(int(np.searchsorted(cum, q * cum[-1])), len(EDGES) - 2)] + BIN / 2)


def tukey(s, k=IQR_K):
    """Ngoai le Tukey. Tra ve (mask_ngoai_le, (q1, q3, iqr)). IQR = 0 thi khong ket luan."""
    s = pd.to_numeric(s, errors="coerce")
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    if not np.isfinite(iqr) or iqr == 0:
        return pd.Series(False, index=s.index), (q1, q3, iqr)
    return (s < q1 - k * iqr) | (s > q3 + k * iqr), (q1, q3, iqr)


def summarize_series(rec, rows, counts_sum, lung_counts):
    s = {"patient_id": rec["patient_id"], "series_uid": rec["series_uid"], "folder": rec["folder"]}
    s["preprocessing_version"] = PREPROCESSING_VERSION
    s["cache_schema_version"] = CACHE_SCHEMA_VERSION
    for key in ("lung_mask_file", "lung_confidence", "lung_confidence_reason", "lung_components_3d"):
        if key in rec:
            s[key] = rec[key]
    df = pd.DataFrame(rows)
    readable = df[df["read_ok"]]
    ok = readable[readable.get("hu_valid", pd.Series(True, index=readable.index)).fillna(False)]
    s["n_sampled"], s["n_read_ok"], s["n_hu_valid"] = len(df), len(readable), len(ok)
    s["n_initial_sampled"] = int(df.get("sample_stage", pd.Series("initial", index=df.index)).eq("initial").sum())
    s["n_expanded_sampled"] = int(df.get("sample_stage", pd.Series("initial", index=df.index)).eq("expanded").sum())
    s["n_flagged"] = int(df["flagged"].sum())
    s["n_flagged_for_reject"] = int(df["flagged_for_reject"].sum())
    s["flag_ratio"] = round(s["n_flagged_for_reject"] / max(1, len(df)), 4)
    for c in ("flag_unreadable", "flag_padding_review", "flag_hu_transform_review", "flag_oor_in_fov",
              "flag_sitk_mismatch", "flag_blank", "flag_lung_hu_invalid"):
        s["n_" + c] = int(df[c].sum())
    s["loai"] = bool(s["flag_ratio"] > FLAG_RATIO)
    cb = []
    pad_values = set(readable["padding_status"].dropna().astype(str))
    for candidate in ("review", "vr_mismatch_clean_in_fov", "not_present_out_of_fov_only",
                      "not_present_clean", "verified"):
        if candidate in pad_values:
            s["padding_status"] = candidate
            break
    else:
        s["padding_status"] = "not_present"
    s["hu_transform_status"] = "review" if (readable["hu_transform_status"] != "verified").any() \
        else ("verified" if len(readable) else "unavailable")
    verified_padding = readable[readable["padding_status"] == "verified"]
    s["padding_fraction_mean"] = float(verified_padding["padding_fraction"].mean()) \
        if len(verified_padding) else 0.0
    if len(ok):
        s.update(stored_dtype=ok["stored_dtype"].iloc[0], hu_min=ok["hu_min"].min(), hu_max=ok["hu_max"].max(),
                 frac_oor_total_mean=round(float(ok["frac_oor_total"].mean()), 4),
                 frac_oor_in_fov_max=round(float(ok["frac_oor_in_fov"].max()), 5),
                 frac_oor_out_fov_mean=round(float(ok["frac_oor_out_fov"].mean()), 4),
                 noise_median=float(ok["noise"].median()), lung_slice_frac=round(float(ok["lung_found"].mean()), 3))
        lung = ok[ok["lung_found"]]
        s["lung_median"] = float(lung["lung_median"].median()) if len(lung) else float("nan")
        within = {"lung": lung["lung_median"] if len(lung) else pd.Series(dtype=float), "noise": ok["noise"]}
        for name, vals in within.items():  # Cau 4: tu phan vi / IQR giua cac lat trong series
            out, (q1, q3, iqr) = tukey(vals)
            s[f"{name}_q1"], s[f"{name}_q3"], s[f"{name}_iqr"] = q1, q3, iqr
            s[f"{name}_n_out_slices"] = int(out.sum())
        if s["lung_slice_frac"] < LUNG_SLICE_FRAC_MIN:
            cb.append(f"nhan_dien_phoi_kem({s['lung_slice_frac']:.0%}_lat_co_phoi)")
    s["hu_q1"], s["hu_q2"], s["hu_q3"] = (quantile_from_counts(counts_sum, q) for q in (0.25, 0.5, 0.75))
    s["lung_peak"], _ = peak_from_counts(lung_counts, *LUNG_PEAK_WIN)   # do tren mat na phoi
    s["soft_peak"], _ = peak_from_counts(counts_sum, *SOFT_WIN)         # cua so moi, loai dinh mo
    s["canh_bao"] = ";".join(cb)
    if len(ok):
        representative = ok.sort_values("lung_frac").iloc[-1]
        s["rep_file"] = representative["file"]
        s["rep_z_index"] = int(representative["z_index"])
    s["qc_status"], s["qc_reason"] = classify_series(s)
    return s


# ---------- xu ly 1 series (chay trong tien trinh con) ----------
def process_series(args):
    raw, rec, k, cache_dir, force = args
    cache = Path(cache_dir) / f"{rec['patient_id']}_{str(rec['series_uid'])[-12:]}.json"
    params = {"preprocessing_version": PREPROCESSING_VERSION, "cache_schema_version": CACHE_SCHEMA_VERSION,
              "k": k, "expanded_slices": EXPANDED_SLICES, "fov_margin": FOV_MARGIN}
    if cache.exists() and not force:
        try:
            d = json.loads(cache.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            d = None
        output_root = Path(cache_dir).parent
        masks_exist = False
        if isinstance(d, dict):
            masks_exist = all((output_root / _mask_dir_name("padding_masks") / row["padding_mask_file"]).is_file()
                              for row in d.get("slices", []) if row.get("padding_mask_file"))
            lung_mask_file = d.get("series", {}).get("lung_mask_file")
            masks_exist &= bool(lung_mask_file and (output_root / lung_mask_file).is_file())
        if isinstance(d, dict) and d.get("params") == params and masks_exist:
            return d["series"], d["slices"], d["counts"], True
    folder = Path(raw) / str(rec["folder"]).replace("\\", "/")
    files = sorted(folder.rglob("*.dcm"))
    with ThreadPoolExecutor(max_workers=8) as ex:
        hs = list(ex.map(m2.read_header, files))
    iop = np.array(hs[0]["iop"], dtype=float)
    normal = np.cross(iop[:3], iop[3:])
    normal /= np.linalg.norm(normal)
    pos = np.array([np.dot(h["ipp"], normal) for h in hs])
    order = np.argsort(pos, kind="stable")
    n = len(order)
    pick = even_sample_indices(n, k)  # sample stage 1: distributed along z
    rows, counts_sum = [], np.zeros(len(EDGES) - 1, dtype=np.int64)
    lung_counts = np.zeros(len(EDGES) - 1, dtype=np.int64)
    padding_mask_dir = Path(cache_dir).parent / _mask_dir_name("padding_masks")
    lung_mask_dir = Path(cache_dir).parent / _mask_dir_name("lung_masks")
    ordered_paths = [hs[i]["path"] for i in order]
    lung_volume, crop, image_shape, lung_confidence, lung_reason, lung_components, source_sops = \
        build_lung_mask_3d(ordered_paths)
    lung_mask_rel = Path(rec["patient_id"]) / f"{rec['series_uid']}.npz"
    lung_mask_path = lung_mask_dir / lung_mask_rel
    save_lung_mask(lung_volume, crop, image_shape, lung_confidence, lung_reason, source_sops, lung_mask_path)

    def process_indices(indices, stage):
        for zi in indices:
            mask_slice = np.zeros(image_shape, dtype=bool)
            y0, y1, x0, x1 = crop
            mask_slice[y0:y1, x0:x1] = lung_volume[zi].astype(bool)
            r, c, cl = analyze_slice(hs[order[zi]]["path"], padding_mask_dir,
                                     rec["patient_id"], rec["series_uid"], mask_slice, lung_confidence)
            r.update(z_index=int(zi), z_pos=float(pos[order[zi]]), patient_id=rec["patient_id"],
                     series_uid=rec["series_uid"], sample_stage=stage)
            r.update(slice_flags(r))
            r["qc_status"], r["qc_reason"] = classify_slice(r)
            if r.get("err"):
                r["qc_status"] = "REVIEW"
                r["qc_reason"] = f"slice_read_error:{r['err']}"
                r["source_path"] = hs[order[zi]]["path"]
                r["sop_uid"] = hs[order[zi]].get("sop_uid", "")
            rows.append(r)
            if c is not None:
                counts_sum[:] += c
                lung_counts[:] += cl

    process_indices(pick, "initial")
    initial_hu = [r for r in rows if r.get("hu_valid")]
    lung_found_frac = (sum(bool(r.get("lung_found")) for r in initial_hu) / len(initial_hu)) \
        if initial_hu else 0.0
    if (lung_confidence == "no_lung_found" or lung_found_frac < LUNG_SLICE_FRAC_MIN) and initial_hu:
        fallback_volume = build_lung_mask_2d_volume(ordered_paths, crop, image_shape)
        if fallback_volume.any():
            fb_rows, fb_counts = [], np.zeros(len(EDGES) - 1, dtype=np.int64)
            fb_lung_counts = np.zeros(len(EDGES) - 1, dtype=np.int64)
            fb_conf = "fallback_2d" if lung_confidence != "review" else "review"
            fb_reason = (
                "3d_boundary_connected_recovered_by_2d"
                if lung_confidence != "review"
                else ";".join(filter(None, (lung_reason, "3d_boundary_connected_recovered_by_2d")))
            )
            for zi in pick:
                mask_slice = np.zeros(image_shape, dtype=bool)
                y0, y1, x0, x1 = crop
                mask_slice[y0:y1, x0:x1] = fallback_volume[zi].astype(bool)
                r, c, cl = analyze_slice(hs[order[zi]]["path"], padding_mask_dir,
                                         rec["patient_id"], rec["series_uid"], mask_slice, fb_conf)
                r.update(z_index=int(zi), z_pos=float(pos[order[zi]]), patient_id=rec["patient_id"],
                         series_uid=rec["series_uid"], sample_stage="initial")
                r.update(slice_flags(r))
                r["qc_status"], r["qc_reason"] = classify_slice(r)
                if r.get("err"):
                    r["qc_status"] = "REVIEW"
                    r["qc_reason"] = f"slice_read_error:{r['err']}"
                    r["source_path"] = hs[order[zi]]["path"]
                    r["sop_uid"] = hs[order[zi]].get("sop_uid", "")
                fb_rows.append(r)
                if c is not None:
                    fb_counts[:] += c
                    fb_lung_counts[:] += cl
            fb_hu = [r for r in fb_rows if r.get("hu_valid")]
            fb_lung_frac = (sum(bool(r.get("lung_found")) for r in fb_hu) / len(fb_hu)) if fb_hu else 0.0
            if fb_lung_frac >= LUNG_SLICE_FRAC_MIN:
                lung_volume = fallback_volume
                lung_confidence, lung_reason = fb_conf, fb_reason
                rows, counts_sum, lung_counts = fb_rows, fb_counts, fb_lung_counts
                lung_found_frac = fb_lung_frac
                save_lung_mask(lung_volume, crop, image_shape, lung_confidence, lung_reason, source_sops, lung_mask_path)
    if any(r["flagged"] for r in rows) or lung_found_frac < LUNG_SLICE_FRAC_MIN:
        extra_pick = even_sample_indices(n, EXPANDED_SLICES, excluded=pick)
        process_indices(extra_pick, "expanded")
    series_rec = {**rec, "lung_mask_file": str(Path(_mask_dir_name("lung_masks")) / lung_mask_rel),
                  "lung_confidence": lung_confidence, "lung_confidence_reason": lung_reason,
                  "lung_components_3d": lung_components}
    series = summarize_series(series_rec, rows, counts_sum, lung_counts)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"params": params, "series": series, "slices": rows,
                                 "counts": counts_sum.tolist()},
                                default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    return series, rows, counts_sum.tolist(), False


def safe_process_series(args):
    """Isolate unrecoverable errors to one series and retain an actionable failure record."""
    raw, rec, k, cache_dir, force = args
    try:
        return process_series(args)
    except Exception as exc:
        message = f"{type(exc).__name__}:{str(exc)[:300]}"
        failure = {**rec, "stage_failure": "module3_series", "qc_status": "REVIEW",
                   "qc_reason": f"series_processing_error:{message}", "lung_confidence": "unavailable",
                   "n_sampled": 0, "n_read_ok": 0, "n_hu_valid": 0, "n_initial_sampled": 0,
                   "n_expanded_sampled": 0, "flag_ratio": float("nan"), "loai": False,
                   "n_flagged": 0, "n_flagged_for_reject": 0,
                   "canh_bao": "", "rep_file": None, "error_type": type(exc).__name__,
                   "error_message": str(exc)[:1000], "error_stage": "process_series"}
        return failure, [], np.zeros(len(EDGES) - 1, dtype=np.int64).tolist(), False


# ---------- gop ket qua cua ca bo ----------
def add_iqr_flags(df):
    df["iqr_global"], df["iqr_group"], df["group_n"] = "", "", 0
    for m in IQR_METRICS:
        out, _ = tukey(df[m])
        df.loc[out[out].index, "iqr_global"] += m + ";"
    for _, g in df.groupby(GROUP_KEYS, dropna=False):
        df.loc[g.index, "group_n"] = len(g)
        if len(g) < MIN_GROUP:
            continue
        for m in IQR_METRICS:
            out, _ = tukey(g[m])
            df.loc[out[out].index, "iqr_group"] += m + ";"
    df["iqr_group_note"] = np.where(df["group_n"] < MIN_GROUP, f"nhom<{MIN_GROUP}_khong_so_sanh_nhom", "")
    statuses, reasons = [], []
    for row in df.to_dict("records"):
        if row.get("stage_failure") == "module3_series":
            statuses.append("REVIEW")
            reasons.append(row.get("qc_reason", "module3_series_error"))
            continue
        if row.get("stage_failure") == "module2_headers":
            statuses.append("REVIEW")
            reasons.append(row.get("qc_reason", "module2_header_review"))
            continue
        status, reason = classify_series(row)
        iqr_reason = "series_iqr_signal" if row.get("iqr_global") or row.get("iqr_group") else ""
        if status == "PASS" and iqr_reason:
            status, reason = "WARNING", iqr_reason
        elif status == "WARNING" and iqr_reason:
            reason = ";".join(dict.fromkeys(filter(None, (reason, iqr_reason))))
        statuses.append(status)
        reasons.append(reason)
    df["qc_status"], df["qc_reason"] = statuses, reasons
    df["can_xem_lai"] = df["loai"].fillna(False) | (df["canh_bao"].fillna("") != "") \
        | (df["iqr_global"] != "") | (df["iqr_group"] != "") | df["qc_status"].isin(("REVIEW", "REJECT"))
    return df


def write_rules(df, path):
    cols = ["patient_id", "series_uid", "slope", "intercept", "bits_stored", "pixel_repr", "stored_dtype",
            "padding_status", "hu_transform_status", "padding_fraction_mean", "hu_min", "hu_max",
            "frac_oor_total_mean", "frac_oor_in_fov_max", "frac_oor_out_fov_mean"]
    r = df[[c for c in cols if c in df]].copy()
    r["co_ngoai_thang_trong_FOV"] = df["n_flag_oor_in_fov"] > 0
    r["co_ngoai_thang_ngoai_FOV"] = df["frac_oor_out_fov_mean"] > 0
    r["bi_loai_o_module3"] = df["loai"]
    r.to_csv(path, index=False)


def write_excluded(hdr, ser, path):
    m2bad = hdr[~hdr["ok"]][["patient_id", "series_uid", "folder", "loi"]].rename(columns={"loi": "ly_do"})
    m2bad["nguon"] = "module2_series_headers"
    m3bad = ser[ser["loai"]][["patient_id", "series_uid", "folder"]].copy()
    m3bad["ly_do"] = ser[ser["loai"]].apply(
        lambda r: f"lat_gan_co_{r['flag_ratio']:.0%}>40%(khong_doc={r['n_flag_unreadable']},"
                  f"ngoai_thang_trong_FOV={r['n_flag_oor_in_fov']},sitk_khac={r['n_flag_sitk_mismatch']},"
                  f"trong={r['n_flag_blank']},HU_phoi_sai={r['n_flag_lung_hu_invalid']})", axis=1)
    m3bad["nguon"] = "module3_hu_check"
    out = pd.concat([m2bad, m3bad], ignore_index=True)
    out.to_csv(path, index=False)
    return out


def make_figures(df, counts, raw, fig_dir, mask_root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    if "intercept" in df:
        intercept_labels = df["intercept"].map(lambda value: "unknown" if pd.isna(value) else str(value))
        bit_labels = df["bits_stored"].map(lambda value: "unknown" if pd.isna(value) else str(value))
        label = intercept_labels + " | " + bit_labels + "b"
    else:
        label = pd.Series("all", index=df.index)
    category_labels = sorted(set(label.astype(str)), key=str)
    category_x = {value: index for index, value in enumerate(category_labels)}
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    for a, col, title in zip(ax.ravel(), ("lung_peak", "soft_peak", "lung_median", "noise_median"),
                             ("Dinh phoi (HU)", "Dinh mo mem (HU)", "Trung vi HU vung phoi", "Nhieu (HU)")):
        for lab in category_labels:
            m = label == lab
            norm = ~df["can_xem_lai"] & m
            a.scatter([category_x[lab]] * int(norm.sum()), df.loc[norm, col], alpha=0.6)
            flg = df["can_xem_lai"] & m
            a.scatter([category_x[lab]] * int(flg.sum()), df.loc[flg, col], marker="x", c="red")
        a.set_xticks(range(len(category_labels)), category_labels)
        a.set_title(title + "   (x do = can xem lai)")
        a.tick_params(axis="x", rotation=25)
    fig.suptitle(f"Module 3: {len(df)} series, {int(df['can_xem_lai'].sum())} can xem lai, "
                 f"{int(df['loai'].sum())} bi loai")
    fig.tight_layout()
    fig.savefig(fig_dir / "day1_m3_hu_overview.png", dpi=120)
    plt.close(fig)
    print("Da luu hinh:", fig_dir / "day1_m3_hu_overview.png")

    flagged = df[df["can_xem_lai"] & df["rep_file"].notna()] if "rep_file" in df else df.iloc[0:0]
    (fig_dir / "m3_flagged").mkdir(exist_ok=True)
    for r in flagged.to_dict("records"):  # Cau 10C: hinh rieng cho series can xem lai
        try:
            folder = Path(raw) / str(r["folder"]).replace("\\", "/")
            f = next(folder.rglob(r["rep_file"]))
            ds = pydicom.dcmread(str(f), force=True)
            hu = ds.pixel_array.astype(np.float32) * float(getattr(ds, "RescaleSlope", 1)) \
                + float(getattr(ds, "RescaleIntercept", 0))
            fg, ax2 = plt.subplots(1, 2, figsize=(11, 5))
            ax2[0].imshow(hu, cmap="gray", vmin=-1000, vmax=400)
            slice_title = f"{r['patient_id']}  lat {r['rep_file'][:12]}"
            if pd.notna(r.get("lung_mask_file")) and pd.notna(r.get("rep_z_index")):
                lung_volume, crop, image_shape, confidence, _ = load_lung_mask(Path(mask_root) / r["lung_mask_file"])
                z = int(r["rep_z_index"])
                y0, y1, x0, x1 = crop
                overlay = np.zeros(image_shape, dtype=bool)
                overlay[y0:y1, x0:x1] = lung_volume[z]
                ax2[0].imshow(np.ma.masked_where(~overlay, overlay), cmap="autumn", alpha=0.45,
                              interpolation="nearest")
                slice_title = f"{r['patient_id']}  {confidence} lung mask  z={z}"
            ax2[0].set_title(slice_title)
            ax2[1].bar(EDGES[:-1], counts[r["series_uid"]], width=BIN)
            ax2[1].set_yscale("log")
            ax2[1].set_title("Histogram HU (lat mau, trong khung quet)")
            fg.suptitle(" | ".join(x for x in (r["canh_bao"], r["iqr_global"], r["iqr_group"],
                                                "LOAI" if r["loai"] else "") if x))
            fg.tight_layout()
            fg.savefig(fig_dir / "m3_flagged" / f"{r['patient_id']}_{str(r['series_uid'])[-8:]}.png", dpi=100)
            plt.close(fg)
        except Exception as e:
            print(f"  (khong ve duoc hinh cho {r['patient_id']}: {type(e).__name__})")


def summarize_print(df):
    print(f"\n=== TOM TAT MODULE 3: {len(df)} series ===")
    print(f"Bi loai (>40% lat gan co): {int(df['loai'].sum())} | can xem lai: {int(df['can_xem_lai'].sum())}")
    for c in ("flag_unreadable", "flag_padding_review", "flag_hu_transform_review", "flag_oor_in_fov",
              "flag_sitk_mismatch", "flag_blank", "flag_lung_hu_invalid"):
        n_s = int((df["n_" + c] > 0).sum())
        print(f"  {c:22s}: {int(df['n_' + c].sum()):4d} lat tren {n_s} series")
    print("\nPhan bo ty le lat gan co moi series:")
    print(df["flag_ratio"].describe().round(3).to_string())
    keys = [c for c in GROUP_KEYS if c in df]
    if keys:
        print("\nTheo nhom (intercept, bits_stored, pixel_repr):")
        g = df.groupby(keys, dropna=False)
        print(g.size().rename("n").to_string())
        for m in IQR_METRICS:
            print(f"\n{m} (min / trung vi / max):")
            print(g[m].agg(["min", "median", "max"]).round(1).to_string())
    print("\nNgoai le IQR (toan bo):")
    for m in IQR_METRICS:
        ids = [f"{r.patient_id}" for r in df.itertuples() if m + ";" in r.iqr_global]
        print(f"  {m:13s}: {len(ids):3d}  {ids[:12]}")
    print("Ngoai le IQR (trong nhom >= 8 series):")
    for m in IQR_METRICS:
        ids = [f"{r.patient_id}" for r in df.itertuples() if m + ";" in r.iqr_group]
        print(f"  {m:13s}: {len(ids):3d}  {ids[:12]}")
    cb = df["canh_bao"].str.split(";").explode()
    cb = cb[cb != ""].str.replace(r"\(.*\)", "", regex=True)
    print("\nCanh bao muc series:", "khong co" if cb.empty else "")
    if not cb.empty:
        print(cb.value_counts().to_string())
    print("\nVung ngoai thang (da do): series co padding ngoai FOV =",
          int((df["frac_oor_out_fov_mean"] > 0).sum()), "| series co ngoai thang TRONG FOV =",
          int((df["n_flag_oor_in_fov"] > 0).sum()))
    print("Padding status:", df["padding_status"].value_counts(dropna=False).to_dict())
    print("HU transform status:", df["hu_transform_status"].value_counts(dropna=False).to_dict())
    show = df[df["can_xem_lai"]]
    if len(show):
        print("\nCAC SERIES CAN XEM LAI:")
        print(show[["patient_id", "flag_ratio", "loai", "canh_bao", "iqr_global", "iqr_group"]].to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--headers", default=ROOT / "metadata" / "series_headers.csv")
    ap.add_argument("--raw", default=ROOT / "data" / "raw" / "LIDC-IDRI" / "lidc_idri")
    ap.add_argument("--meta-dir", default=ROOT / "metadata" / f"qc_{_output_version_name()}")
    ap.add_argument("--fig-dir", default=ROOT / "reports" / "figures" / f"qc_{_output_version_name()}")
    ap.add_argument("--k", type=int, default=K_SLICES)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)

    meta = Path(a.meta_dir)
    hdr = pd.read_csv(a.headers)
    hdr["ok"] = hdr["ok"].astype(str).str.strip().str.lower().eq("true")
    good = hdr[hdr["ok"]]
    print(f"Series hop le (ok=True o Module 2): {len(good)}/{len(hdr)}")
    if a.limit:
        good = good.head(a.limit)
    # Keep legacy cache files intact while the padding/HU semantics have changed.
    cache_dir = meta / f"hu_cache_{_output_version_name()}"
    jobs = [(str(a.raw), rec, a.k, str(cache_dir), a.force) for rec in good.to_dict("records")]
    t0, results = time.time(), []
    if a.workers > 1:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for i, res in enumerate(ex.map(safe_process_series, jobs), 1):
                results.append(res)
                s = res[0]
                print(f"[{i:3d}/{len(jobs)}] {s['patient_id']} {'(cache) ' if res[3] else ''}"
                      f"gan co {s['flag_ratio']:.0%} {'LOAI ' if s['loai'] else ''}{s['canh_bao']} "
                      f"(tong {time.time() - t0:.0f}s)")
    else:
        for i, j in enumerate(jobs, 1):
            res = safe_process_series(j)
            results.append(res)
            s = res[0]
            print(f"[{i:3d}/{len(jobs)}] {s['patient_id']} {'(cache) ' if res[3] else ''}"
                  f"gan co {s['flag_ratio']:.0%} {'LOAI ' if s['loai'] else ''}{s['canh_bao']} "
                  f"(tong {time.time() - t0:.0f}s)")

    good_series = [r[0] for r in results]
    sl = pd.DataFrame([x for r in results for x in r[1]])
    counts = {r[0]["series_uid"]: np.array(r[2]) for r in results}
    bad_rows = []
    flag_columns = ("flag_unreadable", "flag_padding_review", "flag_hu_transform_review", "flag_oor_in_fov",
                    "flag_sitk_mismatch", "flag_blank", "flag_lung_hu_invalid")
    for rec in hdr[~hdr["ok"]].to_dict("records"):
        bad = {key: rec.get(key) for key in ("patient_id", "series_uid", "folder")}
        bad.update(stage_failure="module2_headers", qc_status="REVIEW", qc_reason=f"module2:{rec.get('loi', '')}",
                   canh_bao="", loai=False, flag_ratio=float("nan"), n_sampled=0, n_read_ok=0, n_hu_valid=0,
                   n_initial_sampled=0, n_expanded_sampled=0, n_flagged=0, n_flagged_for_reject=0,
                   padding_status="unavailable",
                   hu_transform_status="unavailable", padding_fraction_mean=0.0, rep_file=None)
        bad.update({f"n_{flag}": 0 for flag in flag_columns})
        bad.update({flag: 0 for flag in flag_columns})
        bad_rows.append(bad)
    ser = pd.DataFrame(good_series + bad_rows)
    for col in tuple(IQR_METRICS) + ("loai", "canh_bao", "flag_ratio"):
        if col not in ser:
            ser[col] = np.nan if col in tuple(IQR_METRICS) + ("flag_ratio",) else ""
    ser["loai"] = ser["loai"].fillna(False).astype(bool)
    ser["canh_bao"] = ser["canh_bao"].fillna("")
    for flag in flag_columns:
        if f"n_{flag}" not in ser:
            ser[f"n_{flag}"] = 0
        ser[f"n_{flag}"] = ser[f"n_{flag}"].fillna(0).astype(int)
    extra = [c for c in ("series_uid", "slope", "intercept", "bits_stored", "pixel_repr", "manufacturer", "kernel")
             if c in good]
    ser = ser.merge(good[extra], on="series_uid", how="left")
    ser = add_iqr_flags(ser)
    failures = ser[ser.get("stage_failure", pd.Series(index=ser.index, dtype=object)).eq("module3_series")]

    meta.mkdir(parents=True, exist_ok=True)
    ser.drop(columns=["rep_file"]).to_csv(meta / "hu_check.csv", index=False)
    sl.to_csv(meta / "hu_check_slices.csv", index=False)
    write_rules(ser, meta / "hu_series_rules.csv")
    failures.to_csv(meta / "series_errors.csv", index=False)
    ex_df = write_excluded(hdr, ser, meta / "excluded_series.csv")
    print(f"\nDa ghi: hu_check.csv, hu_check_slices.csv, hu_series_rules.csv, excluded_series.csv "
          f"({len(ex_df)} series bi loai tong cong) -> {meta}")
    summarize_print(ser)
    make_figures(ser, counts, a.raw, a.fig_dir, meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
