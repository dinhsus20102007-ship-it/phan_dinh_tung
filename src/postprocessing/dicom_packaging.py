"""PACS-ready DICOM-SEG and Basic Text DICOM-SR packaging for 3D lung nodules.

Implements the user-approved PACS packaging design:
- 1B (with spatial clustering): Each detected 3D nodule becomes an individual
  segment inside ONE DICOM-SEG file per series; nearby fragments within
  ``merge_distance_mm`` (physical Euclidean surface distance) are merged into
  a single nodule segment before packaging.
- 2A: Uses ``highdicom`` on top of ``pydicom`` for standards-compliant DICOM
  generation.
- 3A: Generates a human-readable structured text report (``EnhancedSR`` with
  ``ContainerContentItem`` / ``TextContentItem``) summarizing findings and
  per-nodule physical measurements.
- 4A: For zero-nodule cases, skips DICOM-SEG creation and emits only the
  DICOM-SR confirming "No lung nodules detected".
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import highdicom as hd
from highdicom.content import AlgorithmIdentificationSequence
from highdicom.seg import (
    SegmentAlgorithmTypeValues,
    SegmentDescription,
    Segmentation,
    SegmentationTypeValues,
)
from highdicom.sr import (
    CodedConcept,
    ContainerContentItem,
    EnhancedSR,
    RelationshipTypeValues,
    TextContentItem,
)
from pydicom.sr.codedict import codes
import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.uid import generate_uid
from scipy import ndimage
from scipy.spatial import cKDTree
import SimpleITK as sitk


# Distinct display colors (RGB 0-255 -> CIELab via highdicom) for multi-nodule SEG
_DEFAULT_SEGMENT_RGB_PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 65, 54),    # Red
    (0, 180, 216),    # Cyan
    (255, 195, 0),    # Amber
    (46, 204, 64),    # Green
    (177, 13, 201),   # Purple
    (255, 133, 27),   # Orange
    (240, 18, 190),   # Magenta
    (57, 204, 204),   # Teal
)


@dataclass(frozen=True)
class DicomPackagingConfig:
    """Configuration for DICOM-SEG and DICOM-SR generation."""

    merge_distance_mm: float = 5.0
    manufacturer: str = "LIDC-AI-Research"
    manufacturer_model_name: str = "MONAI-UNet2D-Postprocessed"
    software_versions: str = "1.0.0"
    device_serial_number: str = "LIDC-PIPELINE-001"
    algorithm_name: str = "LIDC-Lung-Nodule-Seg-2D-to-3D"
    algorithm_version: str = "1.0.0"
    content_creator_name: str = "AI^LIDC^Pipeline"
    seg_series_number: int = 9001
    sr_series_number: int = 9002
    omit_empty_frames: bool = True


@dataclass(frozen=True)
class MergedNoduleRecord:
    """Physical and DICOM metadata for one merged 3D nodule segment."""

    segment_number: int
    segment_label: str
    merged_component_count: int
    voxel_count: int
    volume_mm3: float
    equiv_diameter_mm: float
    size_x_mm: float
    size_y_mm: float
    size_z_mm: float
    z_min_idx: int
    z_max_idx: int
    z_span_slices: int
    centroid_x_mm: float
    centroid_y_mm: float
    centroid_z_mm: float
    mean_hu: float | None
    min_hu: float | None
    max_hu: float | None
    p90_hu: float | None


def load_sorted_dicom_series(
    dicom_dir: str | Path,
    expected_series_uid: str | None = None,
) -> list[Dataset]:
    """Load all DICOM slices in a series sorted in SimpleITK/GDCM physical order.

    Using ``SimpleITK.ImageSeriesReader.GetGDCMSeriesFileNames`` guarantees the
    exact same slice order (ascending Z / ImagePositionPatient) that was used
    to export native NIfTI volumes in the preprocessing pipeline.
    """
    dicom_dir_path = Path(dicom_dir)
    if not dicom_dir_path.is_dir():
        raise FileNotFoundError(f"DICOM directory not found: {dicom_dir_path}")

    series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(dicom_dir_path))
    if not series_ids:
        raise ValueError(f"No DICOM series found in {dicom_dir_path}")

    target_uid = expected_series_uid if expected_series_uid in series_ids else series_ids[0]
    if expected_series_uid and expected_series_uid not in series_ids:
        raise ValueError(
            f"Expected SeriesInstanceUID {expected_series_uid} not found in "
            f"{dicom_dir_path} (found: {list(series_ids)})"
        )

    file_names = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(dicom_dir_path), target_uid)
    if not file_names:
        raise ValueError(f"No DICOM slice files returned for series {target_uid}")

    return [pydicom.dcmread(f) for f in file_names]


def _extract_surface_coords_mm(
    comp_mask_zyx: np.ndarray,
    bbox_slices: tuple[slice, slice, slice],
    spacing_xyz_mm: tuple[float, float, float],
) -> np.ndarray:
    """Return physical (z_mm, y_mm, x_mm) coordinates of boundary voxels."""
    sx, sy, sz = spacing_xyz_mm
    sub = comp_mask_zyx[bbox_slices]
    if sub.size <= 27:
        surface = sub
    else:
        eroded = ndimage.binary_erosion(sub, structure=np.ones((3, 3, 3), dtype=bool), border_value=0)
        surface = sub & ~eroded
        if not np.any(surface):
            surface = sub

    zz, yy, xx = np.nonzero(surface)
    z0 = bbox_slices[0].start
    y0 = bbox_slices[1].start
    x0 = bbox_slices[2].start
    coords = np.column_stack(
        (
            (zz + z0).astype(np.float64) * sz,
            (yy + y0).astype(np.float64) * sy,
            (xx + x0).astype(np.float64) * sx,
        )
    )
    return coords


def merge_nearby_nodules_3d(
    mask_zyx: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
    merge_distance_mm: float = 5.0,
) -> tuple[np.ndarray, list[int]]:
    """Label 3D nodules and merge nearby components within ``merge_distance_mm``.

    Uses 26-connectivity for initial 3D connected components, then merges any
    pair of components whose minimum physical surface-to-surface Euclidean
    distance is ``<= merge_distance_mm`` (using Union-Find for transitive
    clusters). Final labels ``1..K`` are sorted by descending physical volume.

    Returns:
        ``(merged_label_map_zyx, merged_counts)`` where ``merged_label_map_zyx``
        is a ``uint16`` array with values ``0..K`` and ``merged_counts[i]`` is
        the number of initial components merged into final label ``i + 1``.
    """
    binary = np.asarray(mask_zyx, dtype=bool)
    if binary.ndim != 3:
        raise ValueError(f"Expected 3D mask (Z, Y, X), got shape {binary.shape}")
    if not np.any(binary):
        return np.zeros(binary.shape, dtype=np.uint16), []

    structure = np.ones((3, 3, 3), dtype=np.int8)
    raw_labels, num_raw = ndimage.label(binary, structure=structure)
    if num_raw == 1:
        return raw_labels.astype(np.uint16), [1]

    parent = list(range(num_raw + 1))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    if merge_distance_mm > 0.0:
        sx, sy, sz = spacing_xyz_mm
        slices_list = ndimage.find_objects(raw_labels)
        # Precompute physical bounding boxes [z0, z1, y0, y1, x0, x1] in mm
        phys_boxes: list[tuple[float, float, float, float, float, float]] = []
        for sl in slices_list:
            phys_boxes.append(
                (
                    sl[0].start * sz,
                    (sl[0].stop - 1) * sz,
                    sl[1].start * sy,
                    (sl[1].stop - 1) * sy,
                    sl[2].start * sx,
                    (sl[2].stop - 1) * sx,
                )
            )

        surface_cache: dict[int, np.ndarray] = {}
        tree_cache: dict[int, cKDTree] = {}

        for i in range(1, num_raw + 1):
            bi = phys_boxes[i - 1]
            for j in range(i + 1, num_raw + 1):
                if find(i) == find(j):
                    continue
                bj = phys_boxes[j - 1]
                # Fast physical bounding-box gap check
                dz = max(0.0, bi[0] - bj[1], bj[0] - bi[1])
                dy = max(0.0, bi[2] - bj[3], bj[2] - bi[3])
                dx = max(0.0, bi[4] - bj[5], bj[4] - bi[5])
                if math.sqrt(dx * dx + dy * dy + dz * dz) > merge_distance_mm:
                    continue

                if i not in surface_cache:
                    surface_cache[i] = _extract_surface_coords_mm(
                        raw_labels == i, slices_list[i - 1], spacing_xyz_mm
                    )
                if j not in surface_cache:
                    surface_cache[j] = _extract_surface_coords_mm(
                        raw_labels == j, slices_list[j - 1], spacing_xyz_mm
                    )
                if i not in tree_cache:
                    tree_cache[i] = cKDTree(surface_cache[i])

                dists, _ = tree_cache[i].query(surface_cache[j], k=1)
                if float(np.min(dists)) <= merge_distance_mm:
                    union(i, j)

    # Group raw components by cluster root and sort clusters by descending voxel count
    groups: dict[int, list[int]] = {}
    for cid in range(1, num_raw + 1):
        root = find(cid)
        groups.setdefault(root, []).append(cid)

    counts_per_raw = np.bincount(raw_labels.ravel(), minlength=num_raw + 1)
    cluster_items: list[tuple[int, list[int]]] = []
    for members in groups.values():
        total_vox = int(sum(int(counts_per_raw[m]) for m in members))
        cluster_items.append((total_vox, members))
    cluster_items.sort(key=lambda item: item[0], reverse=True)

    remap = np.zeros(num_raw + 1, dtype=np.uint16)
    merged_counts: list[int] = []
    for new_id, (_, members) in enumerate(cluster_items, start=1):
        for m in members:
            remap[m] = new_id
        merged_counts.append(len(members))

    merged_label_map = remap[raw_labels]
    return merged_label_map, merged_counts


def compute_merged_nodule_records(
    merged_label_map_zyx: np.ndarray,
    merged_counts: list[int],
    native_image_sitk: sitk.Image,
    native_ct_zyx: np.ndarray | None = None,
) -> list[MergedNoduleRecord]:
    """Compute physical measurements for each merged segment ``1..K``."""
    num_segments = len(merged_counts)
    if num_segments == 0:
        return []

    sx, sy, sz = (float(v) for v in native_image_sitk.GetSpacing())
    voxel_vol_mm3 = sx * sy * sz
    slices_list = ndimage.find_objects(merged_label_map_zyx)
    records: list[MergedNoduleRecord] = []

    for seg_num in range(1, num_segments + 1):
        sl = slices_list[seg_num - 1]
        if sl is None:
            continue
        sub_mask = merged_label_map_zyx[sl] == seg_num
        voxel_count = int(sub_mask.sum())
        vol_mm3 = float(voxel_count * voxel_vol_mm3)
        equiv_diam_mm = float((6.0 * vol_mm3 / math.pi) ** (1.0 / 3.0))

        z_min = int(sl[0].start)
        z_max = int(sl[0].stop - 1)
        y_min = int(sl[1].start)
        y_max = int(sl[1].stop - 1)
        x_min = int(sl[2].start)
        x_max = int(sl[2].stop - 1)

        size_x_mm = float((x_max - x_min + 1) * sx)
        size_y_mm = float((y_max - y_min + 1) * sy)
        size_z_mm = float((z_max - z_min + 1) * sz)

        zz, yy, xx = np.nonzero(sub_mask)
        cz = float(zz.mean() + z_min)
        cy = float(yy.mean() + y_min)
        cx = float(xx.mean() + x_min)
        phys_x, phys_y, phys_z = native_image_sitk.TransformContinuousIndexToPhysicalPoint(
            (cx, cy, cz)
        )

        mean_hu = min_hu = max_hu = p90_hu = None
        if native_ct_zyx is not None:
            hu_vals = native_ct_zyx[sl][sub_mask].astype(np.float64)
            mean_hu = round(float(hu_vals.mean()), 2)
            min_hu = round(float(hu_vals.min()), 2)
            max_hu = round(float(hu_vals.max()), 2)
            p90_hu = round(float(np.percentile(hu_vals, 90)), 2)

        records.append(
            MergedNoduleRecord(
                segment_number=seg_num,
                segment_label=f"Lung Nodule #{seg_num}",
                merged_component_count=int(merged_counts[seg_num - 1]),
                voxel_count=voxel_count,
                volume_mm3=round(vol_mm3, 2),
                equiv_diameter_mm=round(equiv_diam_mm, 2),
                size_x_mm=round(size_x_mm, 2),
                size_y_mm=round(size_y_mm, 2),
                size_z_mm=round(size_z_mm, 2),
                z_min_idx=z_min,
                z_max_idx=z_max,
                z_span_slices=int(z_max - z_min + 1),
                centroid_x_mm=round(float(phys_x), 2),
                centroid_y_mm=round(float(phys_y), 2),
                centroid_z_mm=round(float(phys_z), 2),
                mean_hu=mean_hu,
                min_hu=min_hu,
                max_hu=max_hu,
                p90_hu=p90_hu,
            )
        )

    return records


def build_dicom_seg(
    source_images: list[Dataset],
    merged_label_map_zyx: np.ndarray,
    nodule_records: list[MergedNoduleRecord],
    config: DicomPackagingConfig | None = None,
) -> Segmentation:
    """Create ONE multi-segment DICOM-SEG dataset from merged 3D nodules.

    Args:
        source_images: Sorted list of native CT ``pydicom.Dataset`` slices
            (length ``Z``, matching ``merged_label_map_zyx.shape[0]``).
        merged_label_map_zyx: Integer label map ``(Z, Y, X)`` with values
            ``0..K`` (``K >= 1``).
        nodule_records: List of ``MergedNoduleRecord`` matching labels ``1..K``.
        config: Packaging metadata configuration.
    """
    cfg = config or DicomPackagingConfig()
    if not nodule_records:
        raise ValueError("Cannot build DICOM-SEG with zero nodules (policy 4A skips SEG).")

    num_slices = len(source_images)
    if merged_label_map_zyx.shape[0] != num_slices:
        raise ValueError(
            f"Slice count mismatch: mask has {merged_label_map_zyx.shape[0]} slices "
            f"but source_images has {num_slices} DICOM slices."
        )

    rows = int(source_images[0].Rows)
    cols = int(source_images[0].Columns)
    if merged_label_map_zyx.shape[1:] != (rows, cols):
        raise ValueError(
            f"In-plane shape mismatch: mask has {merged_label_map_zyx.shape[1:]} "
            f"but DICOM has ({rows}, {cols})."
        )

    algo_id = AlgorithmIdentificationSequence(
        name=cfg.algorithm_name,
        version=cfg.algorithm_version,
        family=codes.DCM.ArtificialIntelligence,
    )

    segment_descriptions: list[SegmentDescription] = []
    num_segments = len(nodule_records)
    pixel_array = np.zeros((num_slices, rows, cols, num_segments), dtype=bool)

    for idx, rec in enumerate(nodule_records):
        rgb = _DEFAULT_SEGMENT_RGB_PALETTE[idx % len(_DEFAULT_SEGMENT_RGB_PALETTE)]
        cielab = hd.color.CIELabColor.from_rgb(*rgb)
        pixel_array[:, :, :, idx] = merged_label_map_zyx == rec.segment_number

        segment_descriptions.append(
            SegmentDescription(
                segment_number=rec.segment_number,
                segment_label=rec.segment_label,
                segmented_property_category=codes.SCT.MorphologicallyAbnormalStructure,
                segmented_property_type=codes.SCT.Nodule,
                algorithm_type=SegmentAlgorithmTypeValues.AUTOMATIC,
                algorithm_identification=algo_id,
                tracking_id=f"LIDC-Nodule-{rec.segment_number:03d}",
                tracking_uid=generate_uid(),
                anatomic_regions=[codes.SCT.Lung],
                display_color=cielab,
            )
        )

    seg_ds = Segmentation(
        source_images=source_images,
        pixel_array=pixel_array,
        segmentation_type=SegmentationTypeValues.BINARY,
        segment_descriptions=segment_descriptions,
        series_instance_uid=generate_uid(),
        series_number=cfg.seg_series_number,
        sop_instance_uid=generate_uid(),
        instance_number=1,
        manufacturer=cfg.manufacturer,
        manufacturer_model_name=cfg.manufacturer_model_name,
        software_versions=cfg.software_versions,
        device_serial_number=cfg.device_serial_number,
        content_description="AI Lung Nodule 3D Segmentation",
        content_label="LUNG_NODULE_SEG",
        content_creator_name=cfg.content_creator_name,
        omit_empty_frames=cfg.omit_empty_frames,
    )
    return seg_ds


def build_basic_text_dicom_sr(
    source_images: list[Dataset],
    nodule_records: list[MergedNoduleRecord],
    seg_dataset: Dataset | None = None,
    config: DicomPackagingConfig | None = None,
) -> EnhancedSR:
    """Create a Basic Text Structured Report (``EnhancedSR`` with text items).

    Works for both positive cases (links both source CT and DICOM-SEG as
    evidence, lists every merged nodule's physical measurements) and
    zero-nodule cases (policy 4A: links source CT only and records
    "No lung nodules detected").
    """
    cfg = config or DicomPackagingConfig()

    root = ContainerContentItem(
        name=codes.DCM.ImagingMeasurementReport,
        is_content_continuous=True,
    )
    root.ContentSequence = []

    raw_total = sum(r.merged_component_count for r in nodule_records)
    if nodule_records:
        summary_text = (
            f"AI Lung Nodule Detection Summary: {len(nodule_records)} nodule(s) detected "
            f"(consolidated from {raw_total} raw 3D component(s) using "
            f"merge_distance_mm={cfg.merge_distance_mm:.1f} mm)."
        )
    else:
        summary_text = (
            "AI Lung Nodule Detection Summary: No lung nodules detected (0 findings)."
        )

    root.ContentSequence.append(
        TextContentItem(
            name=codes.DCM.Summary,
            value=summary_text,
            relationship_type=RelationshipTypeValues.CONTAINS,
        )
    )

    algo_summary = (
        f"Algorithm: {cfg.algorithm_name} v{cfg.algorithm_version} | "
        f"Model: {cfg.manufacturer_model_name} | "
        f"DICOM-SEG Linked: {'Yes' if seg_dataset is not None else 'No (0 findings)'}"
    )
    root.ContentSequence.append(
        TextContentItem(
            name=CodedConcept(
                value="111001",
                scheme_designator="DCM",
                meaning="Algorithm Name",
            ),
            value=algo_summary,
            relationship_type=RelationshipTypeValues.CONTAINS,
        )
    )

    for rec in nodule_records:
        nodule_container = ContainerContentItem(
            name=codes.DCM.Finding,
            is_content_continuous=True,
            relationship_type=RelationshipTypeValues.CONTAINS,
        )
        nodule_container.ContentSequence = []

        merge_note = (
            f" (merged from {rec.merged_component_count} nearby components)"
            if rec.merged_component_count > 1
            else ""
        )
        nodule_container.ContentSequence.append(
            TextContentItem(
                name=codes.DCM.TrackingIdentifier,
                value=f"Segment #{rec.segment_number} - {rec.segment_label}{merge_note}",
                relationship_type=RelationshipTypeValues.CONTAINS,
            )
        )
        nodule_container.ContentSequence.append(
            TextContentItem(
                name=CodedConcept(
                    value="121206",
                    scheme_designator="DCM",
                    meaning="Distance",
                ),
                value=(
                    f"Volume: {rec.volume_mm3:.2f} mm3 | "
                    f"Equivalent Diameter: {rec.equiv_diameter_mm:.2f} mm | "
                    f"BBox (X x Y x Z): {rec.size_x_mm:.2f} x {rec.size_y_mm:.2f} x {rec.size_z_mm:.2f} mm | "
                    f"Voxels: {rec.voxel_count}"
                ),
                relationship_type=RelationshipTypeValues.CONTAINS,
            )
        )
        nodule_container.ContentSequence.append(
            TextContentItem(
                name=codes.SCT.FindingSite,
                value=(
                    f"Axial Slices (1-based): {rec.z_min_idx + 1}-{rec.z_max_idx + 1} "
                    f"({rec.z_span_slices} slices) | "
                    f"Physical Centroid (mm): ({rec.centroid_x_mm:.2f}, {rec.centroid_y_mm:.2f}, {rec.centroid_z_mm:.2f})"
                ),
                relationship_type=RelationshipTypeValues.CONTAINS,
            )
        )
        if rec.mean_hu is not None:
            nodule_container.ContentSequence.append(
                TextContentItem(
                    name=CodedConcept(
                        value="112031",
                        scheme_designator="DCM",
                        meaning="Attenuation Coefficient",
                    ),
                    value=(
                        f"Mean HU: {rec.mean_hu:.2f} | "
                        f"Min/Max HU: [{rec.min_hu:.2f}, {rec.max_hu:.2f}] | "
                        f"P90 HU: {rec.p90_hu:.2f}"
                    ),
                    relationship_type=RelationshipTypeValues.CONTAINS,
                )
            )
        root.ContentSequence.append(nodule_container)

    evidence: list[Dataset] = list(source_images)
    if seg_dataset is not None:
        evidence.append(seg_dataset)

    sr_ds = EnhancedSR(
        evidence=evidence,
        content=root,
        series_instance_uid=generate_uid(),
        series_number=cfg.sr_series_number,
        sop_instance_uid=generate_uid(),
        instance_number=1,
        manufacturer=cfg.manufacturer,
        is_complete=True,
        is_final=True,
        is_verified=False,
        record_evidence=True,
    )
    sr_ds.SeriesDescription = "AI Lung Nodule Structured Report"
    return sr_ds


def verify_packaged_dicom(
    source_images: list[Dataset],
    seg_path: Path | None,
    sr_path: Path,
    expected_label_map_zyx: np.ndarray,
    expected_num_segments: int,
) -> dict[str, Any]:
    """Read back saved DICOM-SEG / DICOM-SR from disk and verify integrity."""
    src_study_uid = str(source_images[0].StudyInstanceUID)
    src_series_uid = str(source_images[0].SeriesInstanceUID)
    src_patient_id = str(getattr(source_images[0], "PatientID", ""))
    src_sop_uids = {str(ds.SOPInstanceUID) for ds in source_images}

    sr_ds = pydicom.dcmread(str(sr_path))
    sr_ok = (
        str(sr_ds.StudyInstanceUID) == src_study_uid
        and str(getattr(sr_ds, "PatientID", "")) == src_patient_id
        and str(sr_ds.Modality) == "SR"
        and len(getattr(sr_ds, "ContentSequence", [])) >= 2
    )

    result: dict[str, Any] = {
        "study_uid_match_sr": str(sr_ds.StudyInstanceUID) == src_study_uid,
        "patient_id_match_sr": str(getattr(sr_ds, "PatientID", "")) == src_patient_id,
        "sr_modality": str(sr_ds.Modality),
        "sr_sop_instance_uid": str(sr_ds.SOPInstanceUID),
        "sr_verified": sr_ok,
        "seg_created": seg_path is not None,
        "seg_verified": True if seg_path is None else False,
        "seg_exact_pixel_match": None,
        "seg_segment_count": 0,
    }

    if seg_path is not None:
        seg_ds = hd.seg.segread(str(seg_path))
        seg_num_list = list(range(1, expected_num_segments + 1))
        # Read back binary masks aligned to source_images
        reconstructed = seg_ds.get_pixels_by_source_instance(
            source_sop_instance_uids=[str(ds.SOPInstanceUID) for ds in source_images],
            segment_numbers=seg_num_list,
            combine_segments=False,
        )
        # Reconstruct integer label map from boolean (Z, Y, X, K)
        reconstructed_labels = np.zeros(expected_label_map_zyx.shape, dtype=np.uint16)
        for idx, seg_num in enumerate(seg_num_list):
            reconstructed_labels[reconstructed[:, :, :, idx] > 0] = seg_num

        exact_match = bool(np.array_equal(reconstructed_labels, expected_label_map_zyx))

        # Check referenced series & SOP UIDs
        ref_series_uids = {
            str(item.SeriesInstanceUID)
            for item in getattr(seg_ds, "ReferencedSeriesSequence", [])
        }
        ref_sops = {
            str(inst.ReferencedSOPInstanceUID)
            for item in getattr(seg_ds, "ReferencedSeriesSequence", [])
            for inst in getattr(item, "ReferencedInstanceSequence", [])
        }
        seg_ok = (
            str(seg_ds.StudyInstanceUID) == src_study_uid
            and str(getattr(seg_ds, "PatientID", "")) == src_patient_id
            and str(seg_ds.Modality) == "SEG"
            and src_series_uid in ref_series_uids
            and ref_sops.issubset(src_sop_uids)
            and len(seg_ds.SegmentSequence) == expected_num_segments
            and exact_match
        )
        result.update(
            {
                "seg_sop_instance_uid": str(seg_ds.SOPInstanceUID),
                "seg_series_instance_uid": str(seg_ds.SeriesInstanceUID),
                "seg_segment_count": int(len(seg_ds.SegmentSequence)),
                "seg_exact_pixel_match": exact_match,
                "seg_verified": seg_ok,
            }
        )

    result["all_verified"] = bool(result["sr_verified"] and result["seg_verified"])
    return result


def package_case_to_dicom(
    dicom_dir: str | Path,
    native_pred_nifti_path: str | Path,
    output_dir: str | Path,
    patient_id: str,
    series_uid: str | None = None,
    native_ct_nifti_path: str | Path | None = None,
    config: DicomPackagingConfig | None = None,
) -> dict[str, Any]:
    """End-to-end packaging of one restored native 3D mask into DICOM-SEG + SR."""
    cfg = config or DicomPackagingConfig()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    source_images = load_sorted_dicom_series(dicom_dir, expected_series_uid=series_uid)
    pred_img = sitk.ReadImage(str(native_pred_nifti_path))
    pred_mask_zyx = sitk.GetArrayFromImage(pred_img) > 0
    spacing_xyz = tuple(float(v) for v in pred_img.GetSpacing())

    ct_zyx: np.ndarray | None = None
    if native_ct_nifti_path is not None and Path(native_ct_nifti_path).is_file():
        ct_img = sitk.ReadImage(str(native_ct_nifti_path))
        ct_zyx = sitk.GetArrayFromImage(ct_img)

    raw_labels, num_raw_components = ndimage.label(
        pred_mask_zyx, structure=np.ones((3, 3, 3), dtype=np.int8)
    )
    del raw_labels

    merged_labels, merged_counts = merge_nearby_nodules_3d(
        pred_mask_zyx,
        spacing_xyz_mm=spacing_xyz,
        merge_distance_mm=cfg.merge_distance_mm,
    )
    nodule_records = compute_merged_nodule_records(
        merged_labels,
        merged_counts=merged_counts,
        native_image_sitk=pred_img,
        native_ct_zyx=ct_zyx,
    )

    seg_ds: Segmentation | None = None
    seg_path: Path | None = None
    if nodule_records:
        seg_ds = build_dicom_seg(
            source_images=source_images,
            merged_label_map_zyx=merged_labels,
            nodule_records=nodule_records,
            config=cfg,
        )
        seg_path = out_dir / f"{patient_id}_seg.dcm"
        seg_ds.save_as(str(seg_path))

    sr_ds = build_basic_text_dicom_sr(
        source_images=source_images,
        nodule_records=nodule_records,
        seg_dataset=seg_ds,
        config=cfg,
    )
    sr_path = out_dir / f"{patient_id}_sr.dcm"
    sr_ds.save_as(str(sr_path))

    verification = verify_packaged_dicom(
        source_images=source_images,
        seg_path=seg_path,
        sr_path=sr_path,
        expected_label_map_zyx=merged_labels,
        expected_num_segments=len(nodule_records),
    )

    return {
        "patient_id": patient_id,
        "series_uid": str(source_images[0].SeriesInstanceUID),
        "study_uid": str(source_images[0].StudyInstanceUID),
        "source_slice_count": len(source_images),
        "raw_3d_components": int(num_raw_components),
        "merged_nodule_segments": len(nodule_records),
        "merge_distance_mm": cfg.merge_distance_mm,
        "seg_path": str(seg_path) if seg_path is not None else None,
        "sr_path": str(sr_path),
        "verification": verification,
        "nodules": [asdict(r) for r in nodule_records],
    }
