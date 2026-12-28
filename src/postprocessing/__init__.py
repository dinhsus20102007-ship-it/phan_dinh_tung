"""Postprocessing and inverse geometry restoration utilities for LIDC-IDRI."""

from src.postprocessing.dicom_packaging import (
    DicomPackagingConfig,
    MergedNoduleRecord,
    build_basic_text_dicom_sr,
    build_dicom_seg,
    compute_merged_nodule_records,
    load_sorted_dicom_series,
    merge_nearby_nodules_3d,
    package_case_to_dicom,
    verify_packaged_dicom,
)
from src.postprocessing.geometry_restore import (
    compute_crop_pad_box_2d,
    compute_resampled_size_xyz,
    inverse_resample_to_native,
    measure_nodules_native_3d,
    reconstruct_resampled_volume_3d,
    uncrop_unpad_2d,
    verify_geometry_match,
)
from src.postprocessing.lidc_postprocess import (
    PostprocessConfig,
    clean_slice_2d,
    filter_series_3d,
)

__all__ = [
    "PostprocessConfig",
    "clean_slice_2d",
    "filter_series_3d",
    "compute_crop_pad_box_2d",
    "compute_resampled_size_xyz",
    "uncrop_unpad_2d",
    "reconstruct_resampled_volume_3d",
    "inverse_resample_to_native",
    "verify_geometry_match",
    "measure_nodules_native_3d",
    "DicomPackagingConfig",
    "MergedNoduleRecord",
    "load_sorted_dicom_series",
    "merge_nearby_nodules_3d",
    "compute_merged_nodule_records",
    "build_dicom_seg",
    "build_basic_text_dicom_sr",
    "verify_packaged_dicom",
    "package_case_to_dicom",
]
