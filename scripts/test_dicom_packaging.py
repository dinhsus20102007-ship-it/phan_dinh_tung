"""Unit tests for PACS DICOM-SEG and Basic Text SR packaging."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import highdicom as hd
import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, CTImageStorage, generate_uid
import SimpleITK as sitk

from src.postprocessing.dicom_packaging import (
    DicomPackagingConfig,
    merge_nearby_nodules_3d,
    package_case_to_dicom,
)


def _create_synthetic_ct_dicom_series(
    out_dir: Path,
    num_slices: int = 12,
    rows: int = 64,
    cols: int = 64,
    spacing_xyz: tuple[float, float, float] = (1.0, 1.0, 2.0),
) -> tuple[list[Path], str, str]:
    """Write a minimal valid multi-slice CT DICOM series to disk."""
    out_dir.mkdir(parents=True, exist_ok=True)
    study_uid = generate_uid()
    series_uid = generate_uid()
    frame_uid = generate_uid()
    sx, sy, sz = spacing_xyz

    paths: list[Path] = []
    for idx in range(num_slices):
        sop_uid = generate_uid()
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = CTImageStorage
        file_meta.MediaStorageSOPInstanceUID = sop_uid
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        file_meta.ImplementationClassUID = generate_uid()

        ds = FileDataset(str(out_dir / f"slice_{idx:03d}.dcm"), {}, file_meta=file_meta, preamble=b"\0" * 128)

        ds.PatientName = "TEST^PATIENT"
        ds.PatientID = "SYNTH-0001"
        ds.PatientBirthDate = ""
        ds.PatientSex = "O"

        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = sop_uid
        ds.FrameOfReferenceUID = frame_uid
        ds.PositionReferenceIndicator = ""

        ds.StudyDate = "20260101"
        ds.StudyTime = "120000"
        ds.AccessionNumber = ""
        ds.ReferringPhysicianName = ""
        ds.StudyID = "1"
        ds.SeriesNumber = 1
        ds.InstanceNumber = idx + 1
        ds.Modality = "CT"
        ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]

        ds.Rows = rows
        ds.Columns = cols
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.PixelSpacing = [sy, sx]
        ds.SliceThickness = sz
        ds.ImagePositionPatient = [-32.0, -32.0, float(idx) * sz]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.RescaleIntercept = -1024.0
        ds.RescaleSlope = 1.0

        arr = np.full((rows, cols), 300, dtype=np.int16)  # -724 HU lung background
        ds.PixelData = arr.tobytes()

        fpath = out_dir / f"slice_{idx:03d}.dcm"
        ds.save_as(str(fpath), enforce_file_format=True)
        paths.append(fpath)

    return paths, study_uid, series_uid


def _write_matching_nifti(
    mask_zyx: np.ndarray,
    spacing_xyz: tuple[float, float, float],
    origin_xyz: tuple[float, float, float],
    out_path: Path,
) -> Path:
    img = sitk.GetImageFromArray(mask_zyx.astype(np.uint8))
    img.SetSpacing(spacing_xyz)
    img.SetOrigin(origin_xyz)
    img.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    sitk.WriteImage(img, str(out_path))
    return out_path


def test_merge_nearby_nodules_3d_merges_close_and_keeps_distant() -> None:
    mask = np.zeros((16, 64, 64), dtype=bool)
    # Cluster A: two close components separated by 3 mm along X (spacing = 1 mm)
    mask[4:7, 10:15, 10:14] = True  # 3*5*4 = 60 voxels
    mask[4:7, 10:15, 17:20] = True  # gap = 3 mm (14..16 empty -> dist 3 mm)
    # Cluster B: far away at (10:13, 45:50, 45:50) -> 75 voxels
    mask[10:13, 45:50, 45:50] = True

    labels, counts = merge_nearby_nodules_3d(
        mask, spacing_xyz_mm=(1.0, 1.0, 2.0), merge_distance_mm=5.0
    )
    assert len(counts) == 2
    assert set(counts) == {2, 1}
    # Largest cluster (Cluster A = 60 + 45 = 105 voxels) must be label 1
    assert counts[0] == 2
    assert int((labels == 1).sum()) == 105
    assert int((labels == 2).sum()) == 75
    assert labels[5, 12, 12] == labels[5, 12, 18] == 1
    assert labels[11, 47, 47] == 2


def test_package_case_positive_roundtrip_seg_and_sr(tmp_path: Path) -> None:
    spacing = (1.0, 1.0, 2.0)
    origin = (-32.0, -32.0, 0.0)
    dicom_dir = tmp_path / "raw_dicom"
    _, study_uid, series_uid = _create_synthetic_ct_dicom_series(
        dicom_dir, num_slices=12, rows=64, cols=64, spacing_xyz=spacing
    )

    # 3 raw components: 2 close fragments + 1 distant nodule -> 2 segments in 1 SEG file
    mask = np.zeros((12, 64, 64), dtype=np.uint8)
    mask[3:6, 12:18, 12:17] = 1
    mask[3:6, 12:18, 20:23] = 1  # 3 mm gap from first fragment -> merges into Segment 1
    mask[8:10, 44:50, 44:50] = 1  # distant -> Segment 2

    pred_nifti = _write_matching_nifti(mask, spacing, origin, tmp_path / "pred.nii.gz")
    ct_arr = np.full((12, 64, 64), -700, dtype=np.int16)
    ct_arr[mask > 0] = -150
    ct_img = sitk.GetImageFromArray(ct_arr)
    ct_img.SetSpacing(spacing)
    ct_img.SetOrigin(origin)
    ct_nifti = tmp_path / "ct.nii.gz"
    sitk.WriteImage(ct_img, str(ct_nifti))

    out_dir = tmp_path / "pacs_out"
    res = package_case_to_dicom(
        dicom_dir=dicom_dir,
        native_pred_nifti_path=pred_nifti,
        output_dir=out_dir,
        patient_id="SYNTH-0001",
        series_uid=series_uid,
        native_ct_nifti_path=ct_nifti,
        config=DicomPackagingConfig(merge_distance_mm=5.0),
    )

    assert res["raw_3d_components"] == 3
    assert res["merged_nodule_segments"] == 2
    assert res["verification"]["all_verified"] is True
    assert res["verification"]["seg_exact_pixel_match"] is True
    assert res["verification"]["seg_segment_count"] == 2

    seg_path = Path(res["seg_path"])
    sr_path = Path(res["sr_path"])
    assert seg_path.is_file()
    assert sr_path.is_file()

    seg_ds = hd.seg.segread(str(seg_path))
    assert str(seg_ds.StudyInstanceUID) == study_uid
    assert len(seg_ds.SegmentSequence) == 2

    sr_ds = pydicom.dcmread(str(sr_path))
    assert str(sr_ds.StudyInstanceUID) == study_uid
    assert str(sr_ds.Modality) == "SR"
    # Root summary text mentions 2 nodule(s)
    summary_val = str(sr_ds.ContentSequence[0].TextValue)
    assert "2 nodule(s) detected" in summary_val


def test_package_case_zero_nodules_policy_4a_skips_seg(tmp_path: Path) -> None:
    spacing = (1.0, 1.0, 2.0)
    origin = (-32.0, -32.0, 0.0)
    dicom_dir = tmp_path / "raw_dicom_empty"
    _, study_uid, series_uid = _create_synthetic_ct_dicom_series(
        dicom_dir, num_slices=8, rows=64, cols=64, spacing_xyz=spacing
    )

    empty_mask = np.zeros((8, 64, 64), dtype=np.uint8)
    pred_nifti = _write_matching_nifti(empty_mask, spacing, origin, tmp_path / "empty_pred.nii.gz")

    out_dir = tmp_path / "pacs_out_empty"
    res = package_case_to_dicom(
        dicom_dir=dicom_dir,
        native_pred_nifti_path=pred_nifti,
        output_dir=out_dir,
        patient_id="SYNTH-0001",
        series_uid=series_uid,
        config=DicomPackagingConfig(merge_distance_mm=5.0),
    )

    assert res["raw_3d_components"] == 0
    assert res["merged_nodule_segments"] == 0
    assert res["seg_path"] is None
    assert not (out_dir / "SYNTH-0001_seg.dcm").exists()
    assert Path(res["sr_path"]).is_file()
    assert res["verification"]["all_verified"] is True
    assert res["verification"]["seg_created"] is False

    sr_ds = pydicom.dcmread(str(res["sr_path"]))
    assert str(sr_ds.StudyInstanceUID) == study_uid
    assert "No lung nodules detected" in str(sr_ds.ContentSequence[0].TextValue)
