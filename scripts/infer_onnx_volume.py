"""Pure ONNXRuntime 3D CT Nodule Segmentation Inference (NO PyTorch / NO MONAI required).

Pipeline:
  1. Load native 3D NIfTI CT volume (`*_0000.nii.gz`) with SimpleITK.
  2. Resample CT to isotropic `1.0 x 1.0 x 1.0 mm` (`sitkLinear`).
  3. Build 2.5D multi-window input (`7` ch for SegResNet-MW, `5` ch for UNet 2.5D_s5)
     for every axial slice (centered/tiled `256 x 256` sliding window).
  4. Run both ONNX models (`w_seg * p_seg + w_unet * p_unet`).
  5. Apply 3D Z-continuity postprocessing (`threshold=0.90, min_z_slices=2, min_vol=15`).
  6. Inverse-resample binary mask back to EXACT native NIfTI geometry (`size, spacing,
     origin, direction`, `sitkNearestNeighbor`).
  7. Save output NIfTI mask + JSON nodule summary (count, voxel/mm^3 volume, slice range).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.ndimage import label as nd_label
import SimpleITK as sitk

STRUCT_3D = np.ones((3, 3, 3), dtype=np.uint8)


def _hu_window(ct_hu: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (np.clip(ct_hu, lo, hi) - lo) / max(hi - lo, 1e-6)


def _resample_to_spacing(img: sitk.Image, target_spacing: tuple[float, float, float], is_mask: bool = False) -> sitk.Image:
    orig_spacing = np.array(img.GetSpacing(), dtype=np.float64)
    orig_size = np.array(img.GetSize(), dtype=np.int64)
    target_sp = np.array(target_spacing, dtype=np.float64)
    new_size = np.maximum(1, np.rint(orig_size * orig_spacing / target_sp).astype(np.int64))

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(tuple(float(v) for v in target_sp))
    resampler.SetSize([int(v) for v in new_size])
    resampler.SetOutputDirection(img.GetDirection())
    resampler.SetOutputOrigin(img.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(0 if is_mask else -1000)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor if is_mask else sitk.sitkLinear)
    return resampler.Execute(img)


def _inverse_resample_to_native(mask_iso: sitk.Image, ref_native: sitk.Image) -> sitk.Image:
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(ref_native)
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(0)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    return sitk.Cast(resampler.Execute(mask_iso), sitk.sitkUInt8)


def _starts(length: int, size: int = 256, stride: int = 192) -> list[int]:
    if length <= size:
        return [0]
    vals = list(range(0, length - size + 1, stride))
    if vals[-1] != length - size:
        vals.append(length - size)
    return vals


def _predict_tiled_2d(
    sess_seg: ort.InferenceSession,
    sess_unet: ort.InferenceSession,
    stack_7ch: np.ndarray,
    *,
    w_seg: float,
    w_unet: float,
    patch_size: int = 256,
    stride: int = 192,
) -> np.ndarray:
    """Sliding-window ensemble inference on one `(7, H, W)` slice."""
    _, h, w = stack_7ch.shape
    prob_sum = np.zeros((h, w), dtype=np.float32)
    hits = np.zeros((h, w), dtype=np.float32)

    tiles_7: list[np.ndarray] = []
    coords: list[tuple[int, int, int, int]] = []
    for y in _starts(h, patch_size, stride):
        for x in _starts(w, patch_size, stride):
            tile = stack_7ch[:, y : min(y + patch_size, h), x : min(x + patch_size, w)]
            ph = patch_size - tile.shape[1]
            pw = patch_size - tile.shape[2]
            if ph > 0 or pw > 0:
                tile = np.pad(tile, ((0, 0), (0, max(ph, 0)), (0, max(pw, 0))), mode="constant", constant_values=0.0)
            tiles_7.append(tile)
            coords.append((y, x, min(patch_size, h - y), min(patch_size, w - x)))

    batch_7 = np.stack(tiles_7, axis=0).astype(np.float32, copy=False)
    batch_5 = batch_7[:, :5, :, :]

    p_seg = sess_seg.run(["prob"], {"input": batch_7})[0][:, 0]
    p_unet = sess_unet.run(["prob"], {"input": batch_5})[0][:, 0]
    p_mix = w_seg * p_seg + w_unet * p_unet

    for (y, x, th, tw), pr in zip(coords, p_mix):
        prob_sum[y : y + th, x : x + tw] += pr[:th, :tw]
        hits[y : y + th, x : x + tw] += 1.0
    return prob_sum / np.maximum(hits, 1.0)


def _postprocess_3d(probs_3d: np.ndarray, *, threshold: float, min_z: int, min_vol: int) -> tuple[np.ndarray, list[dict]]:
    pred_3d = (probs_3d >= threshold).astype(np.uint8)
    if not pred_3d.any():
        return pred_3d, []
    labeled, n_comp = nd_label(pred_3d, structure=STRUCT_3D)
    if n_comp == 0:
        return np.zeros_like(pred_3d), []

    vols = np.bincount(labeled.ravel())
    nodules: list[dict] = []
    keep = np.zeros(n_comp + 1, dtype=bool)
    d = pred_3d.shape[0]
    min_z_arr = np.full(n_comp + 1, d + 1, dtype=np.int32)
    max_z_arr = np.full(n_comp + 1, -1, dtype=np.int32)
    for z in range(d):
        nz = np.unique(labeled[z])
        nz = nz[nz != 0]
        if nz.size:
            min_z_arr[nz] = np.minimum(min_z_arr[nz], z)
            max_z_arr[nz] = np.maximum(max_z_arr[nz], z)

    for lbl in range(1, n_comp + 1):
        z_span = int(max_z_arr[lbl] - min_z_arr[lbl] + 1)
        vol = int(vols[lbl])
        if z_span >= min_z and vol >= min_vol:
            keep[lbl] = True
            nodules.append({
                "id": len(nodules) + 1,
                "volume_mm3": vol,
                "z_start_iso": int(min_z_arr[lbl]),
                "z_end_iso": int(max_z_arr[lbl]),
                "z_span_slices": z_span,
            })

    return keep[labeled].astype(np.uint8), nodules


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-nifti", type=Path, required=True, help="Input native CT NIfTI (*_0000.nii.gz).")
    ap.add_argument("--onnx-dir", type=Path, default=Path("deploy_onnx"))
    ap.add_argument("--output-mask", type=Path, required=True, help="Output binary NIfTI mask in native grid.")
    ap.add_argument("--output-report", type=Path, default=None, help="Optional JSON nodule summary report.")
    ap.add_argument("--providers", nargs="+", default=["CUDAExecutionProvider", "CPUExecutionProvider"])
    ap.add_argument("--stride", type=int, default=192)
    args = ap.parse_args(argv)

    meta = json.loads((args.onnx_dir / "ensemble_onnx_meta.json").read_text(encoding="utf-8"))
    w_seg = float(meta["ensemble"]["segresnet"]["weight"])
    w_unet = float(meta["ensemble"]["unet"]["weight"])
    thr = float(meta["postprocessing"]["threshold"])
    min_z = int(meta["postprocessing"]["min_z_slices"])
    min_vol = int(meta["postprocessing"]["min_vol_voxels"])
    patch_size = int(meta["preprocessing"]["patch_size"])
    target_sp = tuple(float(v) for v in meta["preprocessing"]["target_spacing_mm"])

    sess_seg = ort.InferenceSession(str(args.onnx_dir / "segresnet_25d_mw.onnx"), providers=args.providers)
    sess_unet = ort.InferenceSession(str(args.onnx_dir / "unet_25d_s5.onnx"), providers=args.providers)

    ct_native = sitk.ReadImage(str(args.input_nifti))
    ct_iso = _resample_to_spacing(ct_native, target_sp, is_mask=False)
    vol_hu = sitk.GetArrayFromImage(ct_iso).astype(np.float32)  # (Z, H, W)
    d, h, w = vol_hu.shape

    lung = _hu_window(vol_hu, -1000.0, 400.0)
    soft = _hu_window(vol_hu, -160.0, 240.0)
    wide = _hu_window(vol_hu, -1200.0, 600.0)

    probs_3d = np.zeros((d, h, w), dtype=np.float32)
    for z in range(d):
        z_idx = [max(0, min(d - 1, z + o)) for o in (-2, -1, 0, 1, 2)]
        stack_7 = np.stack([lung[i] for i in z_idx] + [soft[z], wide[z]], axis=0)
        probs_3d[z] = _predict_tiled_2d(
            sess_seg, sess_unet, stack_7,
            w_seg=w_seg, w_unet=w_unet, patch_size=patch_size, stride=args.stride,
        )

    mask_3d_iso, nodules = _postprocess_3d(probs_3d, threshold=thr, min_z=min_z, min_vol=min_vol)
    mask_iso_img = sitk.GetImageFromArray(mask_3d_iso.astype(np.uint8))
    mask_iso_img.CopyInformation(ct_iso)
    mask_native_img = _inverse_resample_to_native(mask_iso_img, ct_native)

    args.output_mask.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(mask_native_img, str(args.output_mask))

    report = {
        "input_nifti": str(args.input_nifti),
        "output_mask": str(args.output_mask),
        "native_size": list(ct_native.GetSize()),
        "native_spacing": list(ct_native.GetSpacing()),
        "iso_shape_zhw": [d, h, w],
        "n_nodules": len(nodules),
        "nodules": nodules,
    }
    if args.output_report is not None:
        args.output_report.parent.mkdir(parents=True, exist_ok=True)
        args.output_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
