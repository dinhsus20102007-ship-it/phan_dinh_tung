"""Export a verified full-cohort manifest to native-grid CT/mask NIfTI pairs."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _rel_or_abs(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(resolved).replace("\\", "/")
from build_lidc_input_manifest import (  # noqa: E402
    QC_VERSION_TAG,
    exact_uid_map,
    require_exact_uids,
    uid_digest,
    validate_qc_rows,
)
from day1_m3_hu_check import (  # noqa: E402
    ACCEPTABLE_PADDING_STATUSES,
    FOV_MARGIN,
    _hu_transform,
    _padding_metadata,
    _resolve_padding_status,
    fov_mask,
)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_rows(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _manifest_preflight(manifest: Path, qc_root: Path) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    rows = read_rows(manifest)
    if not rows:
        raise ValueError("canonical input manifest is empty")
    by_uid = exact_uid_map(rows, "series_uid", "canonical input manifest")
    count = int(rows[0]["cohort_source_uid_count"])
    digest = rows[0]["cohort_uid_sha256"]
    if len(rows) != count or uid_digest(by_uid) != digest:
        raise ValueError(f"subset/fake-full manifest detected: rows={len(rows)}, declared={count}")
    if any(int(row["cohort_source_uid_count"]) != count or row["cohort_uid_sha256"] != digest for row in rows):
        raise ValueError("inconsistent full-cohort provenance across manifest rows")
    if len({row["series_uid"] for row in rows}) != len(rows):
        raise ValueError("duplicate Series UID in canonical manifest")

    m2_path, qc_path = qc_root / "geometry" / "series_headers.csv", qc_root / QC_VERSION_TAG / "hu_check.csv"
    if not m2_path.is_file() or not qc_path.is_file():
        raise FileNotFoundError(f"required full QC outputs missing under {qc_root}")
    m2_rows, qc_rows = read_rows(m2_path), read_rows(qc_path)
    available = {row["series_uid"] for row in rows if row["source_status"] == "available"}
    m2_by_uid = exact_uid_map(m2_rows, "series_uid", "M2 full geometry table")
    require_exact_uids(m2_by_uid, available, "M2 vs canonical available DICOM set")
    seed_by_uid = {r["series_uid"]: r for r in rows}
    for uid, m2 in m2_by_uid.items():
        if m2["patient_id"] != seed_by_uid[uid]["patient_id"]:
            raise ValueError(f"M2 Patient ID mismatch: {uid}")
    qc_by_uid = validate_qc_rows(qc_rows, m2_by_uid, available, seed_by_uid)
    for row in rows:
        if row["source_status"] == "available":
            qc = qc_by_uid[row["series_uid"]]
            if row["qc_status"] != qc["qc_status"] or row["qc_preprocessing_version"] != qc.get("preprocessing_version", ""):
                raise ValueError(f"canonical manifest QC fields disagree with full QC source: {row['series_uid']}")
            if row["qc_cache_schema_version"] != qc.get("cache_schema_version", ""):
                raise ValueError(f"canonical manifest QC schema provenance disagrees: {row['series_uid']}")
    eligible = [row for row in rows if row["eligible"].strip().lower() == "true"]
    eligible_uids = {row["series_uid"] for row in eligible}
    for row in rows:
        declared = row["eligible"].strip().lower() == "true"
        qc = qc_by_uid.get(row["series_uid"])
        should_be_eligible = bool(
            row["source_status"] == "available"
            and str(m2_by_uid.get(row["series_uid"], {}).get("ok", "")).lower() == "true"
            and qc is not None
            and qc.get("qc_status", "").upper() in {"PASS", "WARNING"}
            and qc.get("padding_status") in ACCEPTABLE_PADDING_STATUSES
            and qc.get("hu_transform_status") == "verified"
            and row["consensus_mask_status"] == "verified"
            and bool(row["split"])
        )
        if declared != should_be_eligible:
            raise ValueError(f"eligible field does not follow QC/annotation/split criteria: {row['series_uid']}")
    patient_split: dict[str, set[str]] = {}
    for row in rows:
        if row["split"]:
            patient_split.setdefault(row["patient_id"], set()).add(row["split"])
    if any(len(v) > 1 for v in patient_split.values()):
        raise ValueError("patient leakage in canonical manifest")
    if not eligible_uids:
        raise ValueError("canonical manifest contains no eligible series")
    return rows, eligible


def _load_mask_crop(path: Path, case: dict[str, str]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    with np.load(path, allow_pickle=False) as data:
        if not {"mask", "bbox", "provenance"}.issubset(data.files):
            raise ValueError(f"consensus NPZ missing expected fields: {path}")
        crop = np.asarray(data["mask"])
        bbox = np.asarray(data["bbox"], dtype=np.int64)
        provenance = json.loads(str(data["provenance"].item()))
    if crop.ndim != 3 or crop.dtype.kind not in "bu" or bbox.shape != (3, 2):
        raise ValueError(f"consensus NPZ has invalid mask type/shape/bbox: {path}")
    if tuple((bbox[:, 1] - bbox[:, 0]).tolist()) != crop.shape or not crop.any():
        raise ValueError(f"consensus NPZ crop/bbox is invalid or empty: {path}")
    if provenance.get("patient_id") != case["patient_id"] or provenance.get("series_uid") != case["series_uid"]:
        raise ValueError(f"consensus NPZ Patient/Series UID provenance mismatch: {path}")
    if provenance.get("uid_audit") != "all referenced SOP UIDs matched":
        raise ValueError(f"consensus NPZ lacks matched SOP UID provenance: {path}")
    if provenance.get("reader_vote_threshold") != ">50%" or provenance.get("mask_source") != "pylidc consensus-aligned boolean masks":
        raise ValueError(f"consensus NPZ source/threshold provenance invalid: {path}")
    return crop.astype(bool, copy=False), bbox, provenance


def _read_padding_artifact(path: Path, uid: str, sop_uid: str, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    artifact_path = path / f"{sop_uid}.npz"
    if not artifact_path.is_file():
        return None
    with np.load(artifact_path, allow_pickle=False) as data:
        if not {"mask_bits", "valid_fov_bits", "shape", "provenance"}.issubset(data.files):
            raise ValueError(f"padding artifact lacks expected keys: {artifact_path}")
        stored_shape = tuple(int(v) for v in data["shape"])
        n = math.prod(stored_shape)
        pad = np.unpackbits(data["mask_bits"], bitorder="little", count=n).reshape(stored_shape).astype(bool)
        fov = np.unpackbits(data["valid_fov_bits"], bitorder="little", count=n).reshape(stored_shape).astype(bool)
        provenance = json.loads(str(data["provenance"].item()))
    if stored_shape != shape or pad.shape != shape or fov.shape != shape:
        raise ValueError(f"padding artifact shape mismatch: {artifact_path}")
    if provenance.get("series_instance_uid") != uid or provenance.get("sop_instance_uid") != sop_uid:
        raise ValueError(f"padding artifact UID provenance mismatch: {artifact_path}")
    if provenance.get("padding_status") not in ACCEPTABLE_PADDING_STATUSES or provenance.get("hu_transform_status") != "verified":
        raise ValueError(f"padding artifact not acceptable/verified: {artifact_path}")
    return pad, fov, provenance


def _load_volume(case: dict[str, str], qc_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    raw_dicom_dir = Path(case["dicom_dir"])
    dicom_dir = raw_dicom_dir if raw_dicom_dir.is_absolute() else (ROOT / raw_dicom_dir)
    if not dicom_dir.is_dir():
        raise FileNotFoundError(f"DICOM directory missing: {dicom_dir}")
    paths = sorted(dicom_dir.glob("*.dcm"))
    expected_n = int(case["expected_n_files"])
    if len(paths) != expected_n:
        raise ValueError(f"local DICOM count changed: {case['series_uid']} {len(paths)} != {expected_n}")
    records = []
    seen_sops = set()
    for path in paths:
        ds = pydicom.dcmread(str(path), force=True)
        if str(getattr(ds, "SeriesInstanceUID", "")) != case["series_uid"]:
            raise ValueError(f"DICOM Series UID mismatch in {path}")
        if str(getattr(ds, "PatientID", "")) != case["patient_id"] or str(getattr(ds, "Modality", "")) != "CT":
            raise ValueError(f"DICOM Patient ID/modality mismatch in {path}")
        sop = str(getattr(ds, "SOPInstanceUID", ""))
        if not sop or sop in seen_sops:
            raise ValueError(f"missing/duplicate SOP UID in {path}")
        seen_sops.add(sop)
        records.append({"ds": ds, "sop": sop})
    orientations = [np.asarray(r["ds"].ImageOrientationPatient, dtype=np.float64) for r in records]
    if any(v.shape != (6,) for v in orientations) or any(not np.allclose(v, orientations[0], atol=1e-5) for v in orientations[1:]):
        raise ValueError("inconsistent or invalid ImageOrientationPatient")
    iop = orientations[0]
    normal = np.cross(iop[:3], iop[3:])
    normal /= np.linalg.norm(normal)
    positions = np.asarray([r["ds"].ImagePositionPatient for r in records], dtype=np.float64)
    z_order = np.argsort(positions[:, 2], kind="stable")
    projection_order = np.argsort(positions @ normal, kind="stable")
    if normal[2] <= 0 or not np.array_equal(z_order, projection_order):
        raise ValueError("DICOM index order conflicts with pylidc ascending image-z mask indexing")
    records = [records[int(i)] for i in z_order]
    positions = positions[z_order]
    dz = np.diff(positions @ normal)
    if not len(dz) or np.any(dz <= 0) or float(np.max(np.abs(dz - np.median(dz)))) > 0.1:
        raise ValueError("DICOM slice spacing is duplicate or non-uniform")
    first = records[0]["ds"]
    rows, cols = int(first.Rows), int(first.Columns)
    pixel_spacing = tuple(float(v) for v in first.PixelSpacing)
    if any((int(r["ds"].Rows), int(r["ds"].Columns)) != (rows, cols)
           or not np.allclose(r["ds"].PixelSpacing, pixel_spacing, atol=1e-5) for r in records):
        raise ValueError("DICOM slice dimensions or PixelSpacing vary")
    m2_shape = json.loads(case["m2_shape_zyx"])
    if m2_shape != [len(records), rows, cols]:
        raise ValueError(f"decoded DICOM dimensions disagree with M2 full geometry: {m2_shape} vs {(len(records),rows,cols)}")
    m2_spacing = json.loads(case["m2_spacing_xyz"])
    spacing = (pixel_spacing[1], pixel_spacing[0], float(np.median(dz)))
    if not np.allclose(spacing, m2_spacing, atol=0.01):
        raise ValueError(f"decoded DICOM spacing differs from M2: {spacing} vs {m2_spacing}")
    origin = tuple(float(v) for v in positions[0])
    direction = (
        float(iop[0]), float(iop[3]), float(normal[0]),
        float(iop[1]), float(iop[4]), float(normal[1]),
        float(iop[2]), float(iop[5]), float(normal[2]),
    )
    artifact_dir = ROOT / Path(case["padding_artifact_dir"])
    fov_slice = fov_mask((rows, cols), FOV_MARGIN)
    fov_full_slice = fov_mask((rows, cols))
    ct_slices, pad_slices, fov_slices, hu_min, hu_max = [], [], [], float("inf"), float("-inf")
    for rec in records:
        ds, sop = rec["ds"], rec["sop"]
        stored = ds.pixel_array
        if stored.shape != (rows, cols):
            raise ValueError(f"pixel array shape mismatch for SOP {sop}")
        slope, intercept, status, reason = _hu_transform(ds)
        if status != "verified" or slope is None or intercept is None:
            raise ValueError(f"HU transform unverified for SOP {sop}: {reason}")
        hu = stored.astype(np.float32) * slope + intercept
        if not np.isfinite(hu).all():
            raise ValueError(f"non-finite HU values in SOP {sop}")
        pad, raw_padmeta = _padding_metadata(ds, stored)
        valid_slice = ~pad if raw_padmeta["padding_status"] == "verified" else np.ones((rows, cols), dtype=bool)
        padmeta = _resolve_padding_status(raw_padmeta, hu, valid_slice, fov_slice, fov_full_slice)
        if padmeta["padding_status"] not in ACCEPTABLE_PADDING_STATUSES:
            raise ValueError(f"Pixel Padding status unverified for SOP {sop}: {padmeta['padding_status']} ({padmeta['padding_reason']})")
        artifact = _read_padding_artifact(artifact_dir, case["series_uid"], sop, (rows, cols))
        if artifact is None:
            fov = fov_slice
        else:
            artifact_pad, fov, provenance = artifact
            if not np.array_equal(pad, artifact_pad):
                raise ValueError(f"full pixel decode disagrees with QC padding artifact for SOP {sop}")
            if not np.isclose(float(provenance["rescale_slope"]), slope, atol=1e-7) or not np.isclose(float(provenance["rescale_intercept"]), intercept, atol=1e-5):
                raise ValueError(f"full HU transform disagrees with QC artifact for SOP {sop}")
        ct_slices.append(hu)
        pad_slices.append(pad)
        fov_slices.append(fov)
        hu_min, hu_max = min(hu_min, float(hu.min())), max(hu_max, float(hu.max()))
    ct = np.stack(ct_slices).astype(np.float32, copy=False)
    padding = np.stack(pad_slices)
    valid_fov = np.stack(fov_slices)

    consensus_paths = json.loads(case["consensus_mask_files"])
    if not consensus_paths:
        raise ValueError("eligible manifest row has no consensus_gt50 NPZ paths")
    full_mask = np.zeros(ct.shape, dtype=np.uint8)
    sources = []
    for rel in consensus_paths:
        path = ROOT / Path(rel)
        crop, bbox, provenance = _load_mask_crop(path, case)
        (y0, y1), (x0, x1), (z0, z1) = bbox.tolist()
        if not (0 <= y0 < y1 <= rows and 0 <= x0 < x1 <= cols and 0 <= z0 < z1 <= len(records)):
            raise ValueError(f"consensus bbox outside CT grid: {path}")
        full_mask[z0:z1, y0:y1, x0:x1] |= crop.transpose(2, 0, 1).astype(np.uint8)
        sources.append({"path": rel, "reader_count": provenance.get("reader_count"),
                        "nodule_id": provenance.get("pylidc_nodule_id"), "voxels": int(crop.sum()),
                        "bbox_ijk_half_open": bbox.tolist()})
    if not full_mask.any():
        raise ValueError("union of existing consensus masks is empty")
    if np.any(full_mask.astype(bool) & padding) or np.any(full_mask.astype(bool) & ~valid_fov):
        raise ValueError("consensus foreground overlaps padding or lies outside valid-FOV")
    meta = {
        "shape_DHW": list(ct.shape), "size_xyz": [cols, rows, len(records)],
        "spacing_xyz_mm": list(spacing), "origin_xyz": list(origin), "direction": list(direction),
        "dicom_count": len(records), "unique_sop_count": len(seen_sops), "slice_spacing_mm": spacing[2],
        "hu_min_including_padding": hu_min, "hu_max_including_padding": hu_max,
        "padding_voxels": int(padding.sum()), "padding_fraction": float(padding.mean()),
        "valid_fov_voxels": int(valid_fov.sum()), "mask_voxels": int(full_mask.sum()),
        "consensus_sources": sources,
    }
    return ct, full_mask, padding.astype(np.uint8), valid_fov.astype(np.uint8), meta


def _image(array: np.ndarray, meta: dict[str, Any]) -> sitk.Image:
    image = sitk.GetImageFromArray(array)
    image.SetSpacing(tuple(meta["spacing_xyz_mm"]))
    image.SetOrigin(tuple(meta["origin_xyz"]))
    image.SetDirection(tuple(meta["direction"]))
    return image


def _export_one(case: dict[str, str], qc_root: Path, output_root: Path) -> dict[str, Any]:
    ct, mask, padding, valid_fov, meta = _load_volume(case, qc_root)
    case_dir = output_root / "cases" / case["patient_id"] / case["series_uid"]
    if case_dir.exists():
        raise FileExistsError(f"refusing to overwrite case output: {case_dir}")
    case_dir.mkdir(parents=True, exist_ok=False)
    prefix = case["patient_id"]
    outputs = {
        "image": case_dir / f"{prefix}_0000.nii.gz",
        "mask": case_dir / f"{prefix}.nii.gz",
        "padding_mask": case_dir / f"{prefix}_padding.nii.gz",
        "valid_fov_mask": case_dir / f"{prefix}_valid_fov.nii.gz",
    }
    arrays = {"image": ct, "mask": mask, "padding_mask": padding, "valid_fov_mask": valid_fov}
    for key, array in arrays.items():
        sitk.WriteImage(_image(array, meta), str(outputs[key]), True)
    images = {key: sitk.ReadImage(str(path)) for key, path in outputs.items()}
    ref = images["image"]
    for key, image in images.items():
        if image.GetDimension() != 3 or image.GetSize() != ref.GetSize():
            raise ValueError(f"NIfTI dimension/size mismatch for {key}")
        if (not np.allclose(image.GetSpacing(), ref.GetSpacing(), atol=1e-6)
                or not np.allclose(image.GetOrigin(), ref.GetOrigin(), atol=1e-5)
                or not np.allclose(image.GetDirection(), ref.GetDirection(), atol=1e-6)):
            raise ValueError(f"NIfTI geometry mismatch for {key}")
    ct_check = sitk.GetArrayFromImage(images["image"])
    mask_check = sitk.GetArrayFromImage(images["mask"])
    if ct_check.dtype != np.float32 or mask_check.dtype.kind not in "ui" or set(np.unique(mask_check)).difference({0, 1}):
        raise ValueError("exported CT/mask dtype or label-map values invalid")
    if int(mask_check.sum()) != meta["mask_voxels"]:
        raise ValueError("mask voxel count changed during NIfTI write/read")
    report = {
        **meta,
        "patient_id": case["patient_id"], "series_uid": case["series_uid"],
        "split": case["split"], "qc_status": case["qc_status"], "qc_reason": case["qc_reason"],
        "qc_preprocessing_version": case["qc_preprocessing_version"],
        "qc_cache_schema_version": case["qc_cache_schema_version"],
        "source_consensus": "consensus_gt50_union_of_existing_nodule_masks",
        "ct_dtype": "float32", "mask_dtype": str(mask_check.dtype),
        "padding_status": case["padding_status"], "hu_transform_status": "verified_all_slices",
        "checks": {"same_3d_size_spacing_origin_direction": True, "integer_binary_mask": True,
                    "mask_nonempty": True, "all_slice_padding_and_hu_verified": True,
                    "native_spacing_direction_origin_preserved": True, "resampled": False,
                    "crop_or_pad": False, "raw_dicom_modified": False},
        "files": {key: _rel_or_abs(path) for key, path in outputs.items()},
    }
    (case_dir / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _overlay(image_path: Path, mask_path: Path, out_path: Path) -> list[int]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ct = sitk.GetArrayFromImage(sitk.ReadImage(str(image_path)))
    mask = sitk.GetArrayFromImage(sitk.ReadImage(str(mask_path))).astype(bool)
    zs = np.flatnonzero(mask.any(axis=(1, 2)))
    if not len(zs):
        raise ValueError("probe consensus mask is empty")
    chosen = sorted({int(zs[0]), int(zs[len(zs)//2]), int(zs[-1])})
    fig, axes = plt.subplots(1, len(chosen), figsize=(5*len(chosen), 5), squeeze=False)
    for ax, z in zip(axes[0], chosen):
        ax.imshow(ct[z], cmap="gray", vmin=-1000, vmax=400)
        ax.imshow(np.ma.masked_where(~mask[z], mask[z]), cmap="autumn", alpha=0.55, vmin=0, vmax=1)
        ax.set_title(f"z={z}, foreground={int(mask[z].sum())}")
        ax.axis("off")
    fig.suptitle("CT with existing consensus_gt50 mask")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=125, bbox_inches="tight")
    plt.close(fig)
    return chosen


def _probe_candidates(eligible: list[dict[str, str]], limit: int,
                      preferred_uids: list[str] | None = None) -> list[dict[str, str]]:
    chosen: list[dict[str, str]] = []
    def add(row: dict[str, str] | None) -> None:
        if row and row not in chosen and len(chosen) < limit:
            chosen.append(row)
    for uid in preferred_uids or []:
        add(next((r for r in eligible if r["series_uid"] == uid), None))
    for status in ("PASS", "WARNING"):
        add(next((r for r in eligible if r["qc_status"].upper() == status), None))
    add(min(eligible, key=lambda r: float(r.get("padding_fraction_mean", 0) or 0), default=None))
    add(max(eligible, key=lambda r: float(r.get("padding_fraction_mean", 0) or 0), default=None))
    add(max(eligible, key=lambda r: float(json.loads(r["m2_spacing_xyz"])[2]), default=None))
    for row in eligible:
        add(row)
    return chosen


def _safe_staging_path(path: Path) -> Path:
    path = path.resolve()
    if path == (ROOT / "data/processed/lidc_full").resolve():
        raise ValueError("probe/pilot export may not write directly to official output root")
    staging_names = (".staging_lidc_full_", "lidc_full_staging_")
    if not any(part.startswith(prefix) for part in path.parts for prefix in staging_names):
        raise ValueError("export output must be inside a dedicated LIDC full-run staging directory")
    return path


def _phase_probe(rows: list[dict[str, str]], eligible: list[dict[str, str]], manifest: Path, qc_root: Path, output_root: Path, probe_limit: int,
                 preferred_uids: list[str] | None = None) -> None:
    output_root = _safe_staging_path(output_root)
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite export staging output: {output_root}")
    output_root.mkdir(parents=True, exist_ok=False)
    identity = {"manifest": _rel_or_abs(manifest), "cohort_uid_sha256": rows[0]["cohort_uid_sha256"],
                "cohort_count": len(rows), "qc_root": _rel_or_abs(qc_root), "phase": "probe"}
    (output_root / "export_run.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")
    reports = []
    for case in _probe_candidates(eligible, probe_limit, preferred_uids):
        try:
            report = _export_one(case, qc_root, output_root)
            case_dir = output_root / "cases" / case["patient_id"] / case["series_uid"]
            overlay_rel = Path("overlays") / f"{case['patient_id']}_{case['series_uid'][-12:]}.png"
            z = _overlay(ROOT / report["files"]["image"], ROOT / report["files"]["mask"], output_root / overlay_rel)
            report["probe"] = True
            report["overlay"] = str(overlay_rel).replace("\\", "/")
            report["overlay_slices"] = z
            (case_dir / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            reports.append({"patient_id": case["patient_id"], "series_uid": case["series_uid"], "status": "PASS", "mask_voxels": report["mask_voxels"], "overlay": report["overlay"], "case": _rel_or_abs(case_dir)})
        except Exception as exc:
            reports.append({"patient_id": case["patient_id"], "series_uid": case["series_uid"], "status": "FAIL", "reason": f"{type(exc).__name__}:{exc}"})
            (output_root / "probe_report.json").write_text(json.dumps({"status": "FAIL", "probes": reports}, indent=2), encoding="utf-8")
            raise
    payload = {"status": "PASS" if reports and all(r["status"] == "PASS" for r in reports) else "FAIL", "probes": reports, "eligible_total": len(eligible), "note": "Inspect overlays before continuing full export."}
    (output_root / "probe_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


def _export_worker(args: tuple[dict[str, str], str, str]) -> tuple[str, dict[str, Any] | None, str | None]:
    case, qc_root_str, output_root_str = args
    try:
        return case["series_uid"], _export_one(case, Path(qc_root_str), Path(output_root_str)), None
    except Exception as exc:
        return case["series_uid"], None, f"{type(exc).__name__}:{exc}"


def _phase_full(rows: list[dict[str, str]], eligible: list[dict[str, str]], manifest: Path, qc_root: Path, output_root: Path, split_csv: Path, workers: int = 1) -> None:
    output_root = _safe_staging_path(output_root)
    run_path, probe_path = output_root / "export_run.json", output_root / "probe_report.json"
    if not run_path.is_file() or not probe_path.is_file():
        raise FileNotFoundError("full export requires the successful probe phase in the same staging root")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    if run.get("cohort_uid_sha256") != rows[0]["cohort_uid_sha256"] or run.get("manifest") != _rel_or_abs(manifest):
        raise ValueError("probe/full input manifest provenance mismatch")
    if probe.get("status") != "PASS":
        raise RuntimeError("full export blocked because the probe did not pass")
    if (output_root / "summary.json").exists() or (output_root / "manifests").exists():
        raise FileExistsError(f"refusing to overwrite completed/full export artifacts: {output_root}")
    exported: dict[str, dict[str, Any]] = {}
    for sample in probe["probes"]:
        exported[sample["series_uid"]] = json.loads((ROOT / sample["case"] / "validation.json").read_text(encoding="utf-8"))
    failures = []
    remaining = [case for case in eligible if case["series_uid"] not in exported]
    case_by_uid = {case["series_uid"]: case for case in remaining}
    if workers > 1 and remaining:
        jobs = [(case, str(qc_root), str(output_root)) for case in remaining]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for uid, report, error in pool.map(_export_worker, jobs):
                if error is None and report is not None:
                    exported[uid] = report
                else:
                    failures.append({**case_by_uid[uid], "export_failure": error or "unknown_error"})
    else:
        for case in remaining:
            try:
                exported[case["series_uid"]] = _export_one(case, qc_root, output_root)
            except Exception as exc:
                failures.append({**case, "export_failure": f"{type(exc).__name__}:{exc}"})

    split_rows = read_rows(split_csv)
    approved_by_patient: dict[str, str] = {}
    for row in split_rows:
        if row["patient_id"] in approved_by_patient and approved_by_patient[row["patient_id"]] != row["split"]:
            raise ValueError(f"patient assigned to multiple splits in approved CSV: {row['patient_id']}")
        approved_by_patient[row["patient_id"]] = row["split"]
    split_names = sorted(set(approved_by_patient.values()))
    fields = ["patient_id", "series_uid", "split", "image", "mask", "padding_mask", "valid_fov_mask", "qc_status", "annotation_source"]
    manifests: dict[str, list[dict[str, Any]]] = {name: [] for name in split_names}
    exported_by_uid = {r["series_uid"]: r for r in eligible if r["series_uid"] in exported}
    for uid, report in exported.items():
        case = exported_by_uid[uid]
        manifest_dir = output_root / "manifests"
        values = {"patient_id": case["patient_id"], "series_uid": uid, "split": case["split"],
                  "qc_status": case["qc_status"], "annotation_source": case["annotation_source"]}
        for key in ("image", "mask", "padding_mask", "valid_fov_mask"):
            values[key] = os.path.relpath(ROOT / report["files"][key], manifest_dir).replace("\\", "/")
        manifests[case["split"]].append(values)
    manifest_dir.mkdir(parents=True, exist_ok=False)
    for split, values in manifests.items():
        seen = set()
        for row in values:
            if row["series_uid"] in seen:
                raise ValueError(f"duplicate series in {split} manifest: {row['series_uid']}")
            seen.add(row["series_uid"])
            if approved_by_patient.get(row["patient_id"]) != split:
                raise ValueError(f"manifest split changed from patient assignment: {row['patient_id']}")
            for key in ("image", "mask", "padding_mask", "valid_fov_mask"):
                if not (manifest_dir / row[key]).is_file():
                    raise FileNotFoundError(f"manifest file path does not resolve: {split} {row[key]}")
        write_rows(manifest_dir / f"{split}.csv", fields, values)

    excluded = []
    for row in rows:
        if row["series_uid"] not in exported:
            reason = row["exclusion_reason"]
            failure = next((f["export_failure"] for f in failures if f["series_uid"] == row["series_uid"]), "")
            if failure:
                reason = ";".join(filter(None, [reason, "export_validation_failed", failure]))
            excluded.append({**row, "final_status": "EXPORT_FAILED" if failure else "EXCLUDED", "exclusion_reason": reason})
    exclude_fields = list(excluded[0]) if excluded else list(rows[0]) + ["final_status", "exclusion_reason"]
    write_rows(output_root / "exclusions.csv", exclude_fields, excluded)
    write_rows(output_root / "export_failures.csv", list(failures[0]) if failures else ["patient_id", "series_uid", "export_failure"], failures)
    counts = {split: {"series": len(values), "patients": len({r["patient_id"] for r in values})} for split, values in manifests.items()}
    qc_counts = {}
    for row in rows:
        qc_counts[row["qc_status"]] = qc_counts.get(row["qc_status"], 0) + 1
    summary = {
        "status": "PASS" if len(exported) == len(eligible) else "PARTIAL",
        "cohort_series": len(rows), "cohort_patients": len({r["patient_id"] for r in rows}),
        "available_dicom_series": sum(r["source_status"] == "available" for r in rows),
        "unavailable_dicom_series": sum(r["source_status"] != "available" for r in rows),
        "eligible_series": len(eligible), "exported_series": len(exported), "export_failures": len(failures),
        "qc_status_counts": qc_counts, "split_manifests": counts,
        "patient_split_leakage": False, "test_manifest_created": "test" in manifests,
        "test_dataloader_supported": False,
        "manifest_input": _rel_or_abs(manifest),
        "qc_root": _rel_or_abs(qc_root),
        "manifest_paths": {k: _rel_or_abs(manifest_dir / f"{k}.csv") for k in manifests},
        "excluded_path": _rel_or_abs(output_root / "exclusions.csv"),
        "config_updated": False,
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    run["full_export_status"] = summary["status"]
    run_path.write_text(json.dumps(run, indent=2), encoding="utf-8")
    if summary["status"] != "PASS":
        raise RuntimeError(f"full export had {len(failures)} per-series failure(s); see export_failures.csv")

    # Load actual exported samples through the project Dataset. Never duplicate cases to fake a batch.
    sys.path.insert(0, str(ROOT))
    from src.data.components.lidc_dataset import LIDCNiftiDataset, read_pair_manifest
    train_path = manifest_dir / "train.csv"
    train_records = read_pair_manifest(train_path) if train_path.is_file() else []
    loader_check = {"sample_count": len(train_records), "batch_shape": None, "patient_ids": []}
    if train_records:
        from torch.utils.data import DataLoader
        # Match the training Dataset's foreground-centered random crop policy.
        dataset = LIDCNiftiDataset(train_records, (128, 128, 128), random_crop=True)
        batch_size = min(3, len(dataset))
        batch = next(iter(DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)))
        loader_check = {"sample_count": len(train_records), "batch_shape": list(batch["image"].shape),
                        "mask_shape": list(batch["mask"].shape), "patient_ids": list(batch["patient_id"]),
                        "image_dtype": str(batch["image"].dtype), "mask_dtype": str(batch["mask"].dtype),
                        "mask_voxels_per_sample": [int(v) for v in batch["mask"].sum(dim=(1, 2, 3, 4)).tolist()]}
    summary["cpu_dataset_batch_check"] = loader_check
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("probe", "full"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--qc-root", type=Path, required=True)
    parser.add_argument("--split-csv", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--probe-count", type=int, default=5)
    parser.add_argument("--probe-series-uid", action="append", default=[],
                        help="Optionally put a specific eligible UID first in the probe set.")
    parser.add_argument("--workers", type=int, default=4,
                        help="Number of parallel worker processes for full NIfTI export.")
    args = parser.parse_args()
    manifest = (args.manifest if args.manifest.is_absolute() else ROOT / args.manifest).resolve()
    qc_root = (args.qc_root if args.qc_root.is_absolute() else ROOT / args.qc_root).resolve()
    split_csv = (args.split_csv if args.split_csv.is_absolute() else ROOT / args.split_csv).resolve()
    output_root = (args.output_root if args.output_root.is_absolute() else ROOT / args.output_root).resolve()
    rows, eligible = _manifest_preflight(manifest, qc_root)
    if args.phase == "probe":
        _phase_probe(rows, eligible, manifest, qc_root, output_root, args.probe_count, args.probe_series_uid)
    else:
        _phase_full(rows, eligible, manifest, qc_root, output_root, split_csv, workers=args.workers)


if __name__ == "__main__":
    main()
