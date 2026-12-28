"""Export a native-grid 3D binary NIfTI nodule mask to standards-compliant DICOM-SEG (+ optional 3D STL mesh).

Uses `highdicom` + `pydicom` so the output `.dcm` references the exact source CT
`StudyInstanceUID`, `SeriesInstanceUID`, and `SOPInstanceUID`s — ready to push straight
to Orthanc / OHIF Viewer / 3D Slicer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
from scipy.ndimage import label as nd_label
import SimpleITK as sitk

STRUCT_3D = np.ones((3, 3, 3), dtype=np.uint8)


def _load_sorted_dicom_series(dicom_dir: Path) -> list[pydicom.Dataset]:
    files = sorted(dicom_dir.glob("*.dcm"))
    if not files:
        raise FileNotFoundError(f"No .dcm files found in {dicom_dir}")
    datasets = [pydicom.dcmread(str(f)) for f in files]

    def _sort_key(ds: pydicom.Dataset) -> float:
        ipp = getattr(ds, "ImagePositionPatient", None)
        iop = getattr(ds, "ImageOrientationPatient", None)
        if ipp is not None and iop is not None and len(ipp) == 3 and len(iop) == 6:
            row = np.array([float(v) for v in iop[:3]], dtype=np.float64)
            col = np.array([float(v) for v in iop[3:]], dtype=np.float64)
            normal = np.cross(row, col)
            pos = np.array([float(v) for v in ipp], dtype=np.float64)
            return float(np.dot(pos, normal))
        return float(getattr(ds, "InstanceNumber", 0))

    datasets.sort(key=_sort_key)
    return datasets


def _export_stl_mesh(mask_zyx: np.ndarray, spacing_xyz: tuple[float, float, float], out_stl: Path) -> int:
    """Write a binary ASCII STL surface mesh in physical mm coordinates via marching cubes."""
    from skimage.measure import marching_cubes

    if not mask_zyx.any():
        return 0
    # Marching cubes expects (z, y, x) spacing matching array axes.
    sz, sy, sx = float(spacing_xyz[2]), float(spacing_xyz[1]), float(spacing_xyz[0])
    padded = np.pad(mask_zyx.astype(np.float32), pad_width=1, mode="constant", constant_values=0.0)
    verts, faces, normals, _ = marching_cubes(padded, level=0.5, spacing=(sz, sy, sx))

    out_stl.parent.mkdir(parents=True, exist_ok=True)
    with out_stl.open("w", encoding="utf-8") as f:
        f.write("solid lidc_nodules\n")
        for tri in faces:
            v0, v1, v2 = verts[tri[0]], verts[tri[1]], verts[tri[2]]
            n = np.cross(v1 - v0, v2 - v0)
            norm = float(np.linalg.norm(n))
            if norm > 1e-8:
                n = n / norm
            else:
                n = np.array([0.0, 0.0, 0.0])
            f.write(f"  facet normal {n[2]:.6f} {n[1]:.6f} {n[0]:.6f}\n")
            f.write("    outer loop\n")
            for v in (v0, v1, v2):
                f.write(f"      vertex {v[2]:.6f} {v[1]:.6f} {v[0]:.6f}\n")
            f.write("    endloop\n")
            f.write("  endfacet\n")
        f.write("endsolid lidc_nodules\n")
    return int(len(faces))


def export_dicom_seg(
    *,
    dicom_dir: Path,
    mask_nifti: Path,
    output_dcm: Path,
    output_stl: Path | None = None,
    output_report: Path | None = None,
    series_number: int = 900,
    series_description: str = "AI Lung Nodule Segmentation (2.5D Ensemble)",
) -> dict[str, Any]:
    import highdicom as hd
    from highdicom.sr.coding import CodedConcept

    source_images = _load_sorted_dicom_series(dicom_dir)
    mask_img = sitk.ReadImage(str(mask_nifti))
    mask_zyx = (sitk.GetArrayFromImage(mask_img) > 0).astype(np.uint8)  # (Z, Y, X)

    n_slices = len(source_images)
    rows = int(source_images[0].Rows)
    cols = int(source_images[0].Columns)
    if mask_zyx.shape != (n_slices, rows, cols):
        raise ValueError(
            f"Mask shape {mask_zyx.shape} does not match DICOM series shape {(n_slices, rows, cols)}. "
            "Mask must be in exact native DICOM grid."
        )

    spacing_xyz = mask_img.GetSpacing()
    voxel_vol_mm3 = float(spacing_xyz[0] * spacing_xyz[1] * spacing_xyz[2])
    total_voxels = int(mask_zyx.sum())

    # Connected component summary (in native space).
    nodules: list[dict[str, Any]] = []
    if total_voxels > 0:
        labeled, n_comp = nd_label(mask_zyx, structure=STRUCT_3D)
        vols = np.bincount(labeled.ravel())
        for lbl in range(1, n_comp + 1):
            vox = int(vols[lbl])
            if vox <= 0:
                continue
            zs, ys, xs = np.where(labeled == lbl)
            nodules.append({
                "id": len(nodules) + 1,
                "voxels": vox,
                "volume_mm3": round(vox * voxel_vol_mm3, 2),
                "centroid_zyx": [round(float(zs.mean()), 2), round(float(ys.mean()), 2), round(float(xs.mean()), 2)],
                "z_range": [int(zs.min()), int(zs.max())],
            })

    segment_description = hd.seg.SegmentDescription(
        segment_number=1,
        segment_label="Lung Nodule",
        segmented_property_category=CodedConcept(
            value="49755003", scheme_designator="SCT", meaning="Morphologically Abnormal Structure"
        ),
        segmented_property_type=CodedConcept(
            value="427359005", scheme_designator="SCT", meaning="Solitary nodule of lung"
        ),
        algorithm_type=hd.seg.SegmentAlgorithmTypeValues.AUTOMATIC,
        algorithm_identification=hd.AlgorithmIdentificationSequence(
            name="SegResNet-MW+UNet-2.5D-Ensemble",
            version="1.0",
            family=CodedConcept(
                value="123109", scheme_designator="DCM", meaning="Artificial Intelligence"
            ),
        ),
    )

    seg = hd.seg.Segmentation(
        source_images=source_images,
        pixel_array=mask_zyx,
        segmentation_type=hd.seg.SegmentationTypeValues.BINARY,
        segment_descriptions=[segment_description],
        series_instance_uid=hd.UID(),
        series_number=series_number,
        sop_instance_uid=hd.UID(),
        instance_number=1,
        manufacturer="LIDC-AI-Research",
        manufacturer_model_name="SegResNet-MW+UNet-2.5D",
        software_versions="1.0",
        device_serial_number="0001",
        series_description=series_description,
    )

    output_dcm.parent.mkdir(parents=True, exist_ok=True)
    seg.save_as(str(output_dcm))

    n_faces = 0
    if output_stl is not None and total_voxels > 0:
        n_faces = _export_stl_mesh(mask_zyx, spacing_xyz, output_stl)

    report = {
        "patient_id": str(getattr(source_images[0], "PatientID", "")),
        "study_uid": str(getattr(source_images[0], "StudyInstanceUID", "")),
        "source_series_uid": str(getattr(source_images[0], "SeriesInstanceUID", "")),
        "seg_series_uid": str(seg.SeriesInstanceUID),
        "seg_sop_uid": str(seg.SOPInstanceUID),
        "output_dcm": str(output_dcm),
        "output_stl": str(output_stl) if (output_stl is not None and n_faces > 0) else None,
        "stl_faces": n_faces,
        "native_shape_zyx": [n_slices, rows, cols],
        "native_spacing_xyz_mm": [float(v) for v in spacing_xyz],
        "total_mask_voxels": total_voxels,
        "total_volume_mm3": round(total_voxels * voxel_vol_mm3, 2),
        "n_nodules": len(nodules),
        "nodules": nodules,
    }
    if output_report is not None:
        output_report.parent.mkdir(parents=True, exist_ok=True)
        output_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dicom-dir", type=Path, required=True, help="Directory containing source CT .dcm slices.")
    ap.add_argument("--mask-nifti", type=Path, required=True, help="Native-grid binary NIfTI mask.")
    ap.add_argument("--output-dcm", type=Path, required=True, help="Output DICOM-SEG .dcm path.")
    ap.add_argument("--output-stl", type=Path, default=None, help="Optional 3D STL surface mesh output path.")
    ap.add_argument("--output-report", type=Path, default=None, help="Optional JSON summary output path.")
    ap.add_argument("--series-number", type=int, default=900)
    args = ap.parse_args(argv)

    report = export_dicom_seg(
        dicom_dir=args.dicom_dir,
        mask_nifti=args.mask_nifti,
        output_dcm=args.output_dcm,
        output_stl=args.output_stl,
        output_report=args.output_report,
        series_number=args.series_number,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
