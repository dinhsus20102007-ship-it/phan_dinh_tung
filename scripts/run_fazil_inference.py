"""Run Fazil Kagdi pretrained 2D Lung Nodule Segmentation (MONAI UNet) + Classification (ResNet18)
inference directly on `export_preprocessed_2d` (.npz slices + manifests) on a local/GPU server.

Converted from `LIDC_Fazil_Inference_Colab.ipynb` with all Google Colab / Drive dependencies removed:
  - Reads `.npz` slices directly from `data/processed/lidc_full/export_preprocessed_2d/manifests/`
  - Optionally exports Fazil-compatible `Image/`, `Mask/`, `Meta/meta_info.csv` (`--export-compat-dir`)
  - Downloads pretrained checkpoints automatically via `gdown` if missing (`--seg-ckpt` / `--cls-ckpt`)
  - Runs 256x256 tiled sliding-window segmentation (stride 192) + ResNet18 patch classification
  - Saves per-slice CSV, per-patient macro metrics CSV, summary JSON, and headless overlay PNGs.

Note: Research inference using pretrained weights trained with a different preprocessing pipeline;
do not use for clinical diagnosis.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SEG_GDRIVE_ID = "196mID1SP9VXOjTiSONt3Oh_Ek0Xmg-in"
CLS_GDRIVE_ID = "1hYrXjUZSZKT-t5ucD89ESvbKHI3_kPzN"
SEG_GDRIVE_URL = f"https://drive.google.com/file/d/{SEG_GDRIVE_ID}/view"
CLS_GDRIVE_URL = f"https://drive.google.com/file/d/{CLS_GDRIVE_ID}/view"


def _resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _ensure_checkpoint(path: Path, gdrive_id: str, *, auto_download: bool) -> Path:
    path = _resolve(path)
    if path.is_file() and path.stat().st_size > 0:
        return path
    if not auto_download:
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. Pass --auto-download (requires gdown) or download ID {gdrive_id}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "gdown", gdrive_id, "-O", str(path)],
        check=True,
    )
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Failed to download checkpoint to {path}")
    return path


def minmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    return np.zeros_like(x, dtype=np.float32) if hi - lo < 1e-6 else (x - lo) / (hi - lo + 1e-6)


def fazil_segment_lung(ct_hu: np.ndarray) -> tuple[np.ndarray, float, int]:
    """Apply Fazil Kagdi's exact LIDC-IDRI-Preprocessing `segment_lung()` (scaled safely to any HxW).

    Original training pipeline (`LIDC-IDRI-Preprocessing-master/utils.py`):
      1. z-score normalize the slice: (img - mean) / std
      2. replace exact min/max underflow/overflow bins with middle-region mean
      3. median_filter(size=3)
      4. 2-cluster KMeans threshold on the center crop
      5. erosion(4x4) -> dilation(10x10) -> keep interior lung connected components -> dilation(10x10)
      6. return mask * img (zeroing out everything outside the lungs)

    Computes the lung mask at 512x512 (matching original hardcoded bbox & kernel sizes),
    then resizes the mask back to the input (H, W) shape if needed.
    """
    from scipy.ndimage import median_filter
    from skimage import measure, morphology
    from skimage.transform import resize

    ct = np.asarray(ct_hu, dtype=np.float32)
    orig_h, orig_w = ct.shape
    if not np.isfinite(ct).any():
        return np.zeros_like(ct, dtype=np.float32), 0.0, 0

    work = ct if (orig_h, orig_w) == (512, 512) else resize(
        ct, (512, 512), order=1, preserve_range=True, anti_aliasing=True
    ).astype(np.float32)

    std = float(np.std(work))
    if std < 1e-6:
        return np.zeros_like(ct, dtype=np.float32), 0.0, 0

    img = (work - float(np.mean(work))) / std
    middle = img[100:400, 100:400]
    mid_mean = float(np.mean(middle))
    img_max = float(np.max(img))
    img_min = float(np.min(img))
    img[img == img_max] = mid_mean
    img[img == img_min] = mid_mean

    img = median_filter(img, size=3)

    # Fast exact 1D 2-means equivalent to KMeans(n_clusters=2) on middle crop (no sklearn overhead).
    flat = middle.ravel()
    c0, c1 = float(np.percentile(flat, 25)), float(np.percentile(flat, 75))
    for _ in range(15):
        mid_t = 0.5 * (c0 + c1)
        lo_vals = flat[flat <= mid_t]
        hi_vals = flat[flat > mid_t]
        if lo_vals.size == 0 or hi_vals.size == 0:
            break
        nc0, nc1 = float(lo_vals.mean()), float(hi_vals.mean())
        if abs(nc0 - c0) < 1e-4 and abs(nc1 - c1) < 1e-4:
            c0, c1 = nc0, nc1
            break
        c0, c1 = nc0, nc1
    threshold = 0.5 * (c0 + c1)

    thresh_img = (img < threshold).astype(np.float32)
    eroded = morphology.erosion(thresh_img, np.ones((4, 4), dtype=np.uint8))
    dilation = morphology.dilation(eroded, np.ones((10, 10), dtype=np.uint8))
    labels = measure.label(dilation)
    regions = measure.regionprops(labels)

    mask_512 = np.zeros((512, 512), dtype=np.uint8)
    for prop in regions:
        b = prop.bbox
        if b[2] - b[0] < 475 and b[3] - b[1] < 475 and b[0] > 40 and b[2] < 472:
            mask_512[labels == prop.label] = 1
    mask_512 = morphology.dilation(mask_512, np.ones((10, 10), dtype=np.uint8)).astype(np.uint8)

    if (orig_h, orig_w) == (512, 512):
        out = mask_512.astype(np.float32) * img
        lung_px = int(mask_512.sum())
    else:
        mask_orig = resize(mask_512.astype(np.float32), (orig_h, orig_w), order=0, preserve_range=True) > 0.5
        ct_std = float(np.std(ct))
        img_orig = (ct - float(np.mean(ct))) / (ct_std if ct_std > 1e-6 else 1.0)
        img_orig = median_filter(img_orig, size=3)
        out = img_orig * mask_orig.astype(np.float32)
        lung_px = int(mask_orig.sum())

    out[out == -0.0] = 0.0
    lung_frac = float(lung_px / (orig_h * orig_w)) if orig_h * orig_w > 0 else 0.0
    return out.astype(np.float32), lung_frac, lung_px


def estimate_lung_fraction(ct_hu: np.ndarray) -> tuple[float, int]:
    """Estimate lung parenchyma fraction inside the body mask from a 2D axial CT slice in HU.

    Excludes external air connected to the image borders (HU <= -500), then counts internal
    voxels in the standard lung parenchyma window [-950, -300] HU.
    """
    from scipy.ndimage import binary_fill_holes, label as nd_label

    ct = np.asarray(ct_hu, dtype=np.float32)
    if not np.isfinite(ct).any():
        return 0.0, 0

    air = ct <= -500.0
    # Mark external air regions touching the 2D image border.
    border_mask = np.zeros_like(air, dtype=bool)
    border_mask[0, :] = True
    border_mask[-1, :] = True
    border_mask[:, 0] = True
    border_mask[:, -1] = True

    labeled, n_comp = nd_label(air)
    if n_comp > 0:
        border_labels = np.unique(labeled[border_mask & air])
        ext_air = np.isin(labeled, border_labels)
    else:
        ext_air = np.zeros_like(air, dtype=bool)

    body = binary_fill_holes(~ext_air)
    body_px = int(body.sum())
    if body_px < 100:
        return 0.0, 0

    lung_px = int((body & (ct >= -950.0) & (ct <= -300.0)).sum())
    return float(lung_px / body_px), lung_px


def starts(length: int, size: int = 256, stride: int = 192) -> list[int]:
    if length <= size:
        return [0]
    vals = list(range(0, length - size + 1, stride))
    if vals[-1] != length - size:
        vals.append(length - size)
    return vals


def load_manifest_df(manifest_dir: Path, split: str) -> pd.DataFrame:
    if split == "all":
        split_names = ["train", "validation", "val", "test"]
        csv_files = [manifest_dir / f"{s}.csv" for s in split_names if (manifest_dir / f"{s}.csv").is_file()]
        if not csv_files:
            csv_files = sorted(manifest_dir.glob("*.csv"))
    else:
        candidates = [manifest_dir / f"{split}.csv"]
        if split == "val":
            candidates.append(manifest_dir / "validation.csv")
        elif split == "validation":
            candidates.append(manifest_dir / "val.csv")
        csv_files = [p for p in candidates if p.is_file()][:1]

    if not csv_files:
        raise FileNotFoundError(f"No manifest CSV found for split={split!r} in {manifest_dir}")

    df = pd.concat([pd.read_csv(p) for p in csv_files], ignore_index=True)
    df = df.drop_duplicates(subset=["patient_id", "series_uid", "slice_idx"]).reset_index(drop=True)
    print(f"Loaded {len(df)} slices from {[p.name for p in csv_files]}")
    return df


def _load_slice(row: pd.Series, manifest_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    img_path = Path(str(row["image"]))
    if not img_path.is_absolute():
        img_path = (manifest_dir / img_path).resolve()
    if img_path.suffix == ".npz":
        with np.load(img_path, allow_pickle=False) as z:
            return np.asarray(z["image"], dtype=np.float32), np.asarray(z["mask"], dtype=np.uint8)
    mask_path = Path(str(row["mask"]))
    if not mask_path.is_absolute():
        mask_path = (manifest_dir / mask_path).resolve()
    return (
        np.load(img_path, allow_pickle=False).astype(np.float32, copy=False),
        np.load(mask_path, allow_pickle=False).astype(np.uint8, copy=False),
    )


def _format_patient_id(raw_pid: Any) -> tuple[str, str]:
    num_str = str(int(str(raw_pid).split("-")[-1]))
    return num_str, f"LIDC-IDRI-{num_str.zfill(4)}"


def export_compat(df: pd.DataFrame, manifest_dir: Path, compat_root: Path) -> pd.DataFrame:
    """Optionally materialize Fazil's Image/, Mask/, Meta/meta_info.csv layout."""
    image_dir = compat_root / "Image"
    mask_dir = compat_root / "Mask"
    meta_dir = compat_root / "Meta"
    for p in (image_dir, mask_dir, meta_dir):
        p.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        img, mask = _load_slice(r, manifest_dir)
        patient_id, pid_dir = _format_patient_id(r["patient_id"])
        series_tail = str(r["series_uid"]).split(".")[-1][-8:]
        slice_idx = int(r["slice_idx"])
        stem = f"{series_tail}_slice_{slice_idx:04d}"
        (image_dir / pid_dir).mkdir(parents=True, exist_ok=True)
        (mask_dir / pid_dir).mkdir(parents=True, exist_ok=True)
        np.save(image_dir / pid_dir / f"NI{stem}.npy", img)
        np.save(mask_dir / pid_dir / f"MA{stem}.npy", mask)
        rows.append({
            "patient_id": patient_id,
            "original_image": f"NI{stem}",
            "mask_image": f"MA{stem}",
            "is_cancer": "Unknown",
            "is_clean": False,
            "series_uid": r["series_uid"],
            "slice_idx": slice_idx,
            "split": r.get("split", "unknown"),
            "z_mm": r.get("z_mm", ""),
        })

    meta = pd.DataFrame(rows)
    meta.to_csv(meta_dir / "meta_info.csv", index=False)
    print(f"Exported Fazil-compatible layout to {compat_root} ({len(meta)} rows)")
    return meta


def evaluate_patient(g: pd.DataFrame) -> pd.Series:
    pos = g[g["gt_has_nodule"]]
    neg = g[~g["gt_has_nodule"]]

    n_pos = len(pos)
    n_neg = len(neg)

    pos_dice_mean = float(pos["dice_pos"].mean()) if n_pos > 0 else np.nan
    pos_iou_mean = float(pos["iou_pos"].mean()) if n_pos > 0 else np.nan
    pos_inter = int(pos["inter_pixels"].sum())
    pos_pred = int(pos["predicted_pixels"].sum())
    pos_gt = int(pos["gt_pixels"].sum())
    pos_union = int(pos["union_pixels"].sum())
    pos_dice_pooled = (
        (2.0 * pos_inter / (pos_pred + pos_gt))
        if (pos_pred + pos_gt) > 0
        else (0.0 if n_pos > 0 else np.nan)
    )
    pos_iou_pooled = (pos_inter / pos_union) if pos_union > 0 else (0.0 if n_pos > 0 else np.nan)

    n_tp_any = int(pos["pred_has_nodule"].sum()) if n_pos > 0 else 0
    n_tp_overlap = int((pos["inter_pixels"] > 0).sum()) if n_pos > 0 else 0
    pos_slice_recall = (n_tp_any / n_pos) if n_pos > 0 else np.nan
    pos_slice_overlap_recall = (n_tp_overlap / n_pos) if n_pos > 0 else np.nan
    patient_detected_any = bool(n_tp_any > 0) if n_pos > 0 else np.nan
    patient_detected_overlap = bool(n_tp_overlap > 0) if n_pos > 0 else np.nan

    n_fp_slices = int(neg["pred_has_nodule"].sum()) if n_neg > 0 else 0
    neg_fp_rate = (n_fp_slices / n_neg) if n_neg > 0 else np.nan
    neg_fp_mean_pixels = float(neg["predicted_pixels"].mean()) if n_neg > 0 else np.nan
    neg_fp_total_regions = int(neg["fp_regions"].sum()) if n_neg > 0 else 0
    neg_fp_regions_per_slice = (neg_fp_total_regions / n_neg) if n_neg > 0 else np.nan

    return pd.Series({
        "splits": ",".join(sorted(g["split"].astype(str).unique())),
        "n_slices": len(g),
        "n_pos_slices": n_pos,
        "n_neg_slices": n_neg,
        "pos_dice_mean": pos_dice_mean,
        "pos_iou_mean": pos_iou_mean,
        "pos_dice_pooled": pos_dice_pooled,
        "pos_iou_pooled": pos_iou_pooled,
        "n_tp_slices_any": n_tp_any,
        "n_tp_slices_overlap": n_tp_overlap,
        "pos_slice_recall": pos_slice_recall,
        "pos_slice_overlap_recall": pos_slice_overlap_recall,
        "patient_detected_any": patient_detected_any,
        "patient_detected_overlap": patient_detected_overlap,
        "n_fp_slices": n_fp_slices,
        "neg_fp_rate": neg_fp_rate,
        "neg_fp_mean_pixels": neg_fp_mean_pixels,
        "neg_fp_total_regions": neg_fp_total_regions,
        "neg_fp_regions_per_slice": neg_fp_regions_per_slice,
    })


def _safe_mean(series: pd.Series) -> float | None:
    if len(series) == 0:
        return None
    val = float(series.mean())
    return None if np.isnan(val) else val


def summarize_subset(sub_df: pd.DataFrame, *, split: str, domain: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    if sub_df.empty:
        return pd.DataFrame(), {
            "split": split,
            "domain": domain,
            "total_patients": 0,
            "patients_with_nodule": 0,
            "patients_with_neg_slices": 0,
            "total_slices": 0,
            "total_pos_slices": 0,
            "total_neg_slices": 0,
            "patient_macro_dice_on_pos": None,
            "patient_macro_iou_on_pos": None,
            "patient_macro_pooled_dice_on_pos": None,
            "patient_macro_pooled_iou_on_pos": None,
            "patient_macro_pos_slice_recall": None,
            "patient_macro_pos_slice_overlap_recall": None,
            "case_detection_rate_any": None,
            "case_detection_rate_overlap": None,
            "patient_macro_neg_fp_rate": None,
            "patient_macro_neg_fp_regions_per_slice": None,
            "patient_macro_neg_fp_mean_pixels": None,
            "slice_micro_dice_on_pos": None,
            "slice_micro_iou_on_pos": None,
            "slice_micro_neg_fp_rate": None,
            "slice_micro_neg_fp_regions_per_slice": None,
        }

    patient_df = (
        sub_df.groupby("patient_id", sort=True)
        .apply(evaluate_patient, include_groups=False)
        .reset_index()
    )
    pos_patients = patient_df[patient_df["n_pos_slices"] > 0]
    neg_patients = patient_df[patient_df["n_neg_slices"] > 0]
    pos_slices_all = sub_df[sub_df["gt_has_nodule"]]
    neg_slices_all = sub_df[~sub_df["gt_has_nodule"]]

    summary: dict[str, Any] = {
        "split": split,
        "domain": domain,
        "total_patients": int(len(patient_df)),
        "patients_with_nodule": int(len(pos_patients)),
        "patients_with_neg_slices": int(len(neg_patients)),
        "total_slices": int(len(sub_df)),
        "total_pos_slices": int(len(pos_slices_all)),
        "total_neg_slices": int(len(neg_slices_all)),
        "patient_macro_dice_on_pos": _safe_mean(pos_patients["pos_dice_mean"]),
        "patient_macro_iou_on_pos": _safe_mean(pos_patients["pos_iou_mean"]),
        "patient_macro_pooled_dice_on_pos": _safe_mean(pos_patients["pos_dice_pooled"]),
        "patient_macro_pooled_iou_on_pos": _safe_mean(pos_patients["pos_iou_pooled"]),
        "patient_macro_pos_slice_recall": _safe_mean(pos_patients["pos_slice_recall"]),
        "patient_macro_pos_slice_overlap_recall": _safe_mean(pos_patients["pos_slice_overlap_recall"]),
        "case_detection_rate_any": _safe_mean(pos_patients["patient_detected_any"].astype(float)) if len(pos_patients) else None,
        "case_detection_rate_overlap": _safe_mean(pos_patients["patient_detected_overlap"].astype(float)) if len(pos_patients) else None,
        "patient_macro_neg_fp_rate": _safe_mean(neg_patients["neg_fp_rate"]),
        "patient_macro_neg_fp_regions_per_slice": _safe_mean(neg_patients["neg_fp_regions_per_slice"]),
        "patient_macro_neg_fp_mean_pixels": _safe_mean(neg_patients["neg_fp_mean_pixels"]),
        "slice_micro_dice_on_pos": _safe_mean(pos_slices_all["dice_pos"]),
        "slice_micro_iou_on_pos": _safe_mean(pos_slices_all["iou_pos"]),
        "slice_micro_neg_fp_rate": _safe_mean(neg_slices_all["pred_has_nodule"]),
        "slice_micro_neg_fp_regions_per_slice": _safe_mean(neg_slices_all["fp_regions"]),
    }
    return patient_df, summary


def run_inference(args: argparse.Namespace) -> int:
    import torch
    import torch.nn as nn
    from monai.networks.nets import UNet
    from skimage.measure import label as cc_label
    from skimage.transform import resize
    from torchvision import models, transforms

    preprocessed_root = _resolve(args.input_2d_root)
    manifest_dir = preprocessed_root / "manifests"
    out_dir = _resolve(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_manifest_df(manifest_dir, args.split)
    if args.export_compat_dir is not None:
        export_compat(df, manifest_dir, _resolve(args.export_compat_dir))

    seg_ckpt = _ensure_checkpoint(args.seg_ckpt, SEG_GDRIVE_ID, auto_download=args.auto_download)
    cls_ckpt = _ensure_checkpoint(args.cls_ckpt, CLS_GDRIVE_ID, auto_download=args.auto_download)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    seg_model = UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=1,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    ).to(device)
    seg_model.load_state_dict(torch.load(seg_ckpt, map_location=device, weights_only=True))
    seg_model.eval()

    cls_model = models.resnet18(weights=None)
    cls_model.fc = nn.Linear(cls_model.fc.in_features, 2)
    cls_model.load_state_dict(torch.load(cls_ckpt, map_location=device, weights_only=True))
    cls_model.to(device).eval()

    patch_to_model = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224)),
        transforms.Normalize([0.5], [0.5]),
    ])

    def predict_slice(image01: np.ndarray) -> np.ndarray:
        h, w = image01.shape
        prob_sum = np.zeros((h, w), np.float32)
        hits = np.zeros((h, w), np.float32)
        tiles: list[np.ndarray] = []
        coords: list[tuple[int, int, int, int]] = []
        for y in starts(h, size=256, stride=args.stride):
            for x in starts(w, size=256, stride=args.stride):
                tile = image01[y : min(y + 256, h), x : min(x + 256, w)]
                ph, pw = 256 - tile.shape[0], 256 - tile.shape[1]
                if ph > 0 or pw > 0:
                    tile = np.pad(tile, ((0, max(ph, 0)), (0, max(pw, 0))), mode="edge")
                tiles.append(tile[None])
                coords.append((y, x, min(256, h - y), min(256, w - x)))

        batch_tensor = torch.from_numpy(np.stack(tiles, axis=0)).float()
        probs_list: list[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(batch_tensor), args.batch_size):
                xb = batch_tensor[i : i + args.batch_size].to(device)
                probs_list.append(torch.sigmoid(seg_model(xb))[:, 0].cpu().numpy())
        probs_all = np.concatenate(probs_list, axis=0)

        for (y, x, th, tw), probs in zip(coords, probs_all):
            prob_sum[y : y + th, x : x + tw] += probs[:th, :tw]
            hits[y : y + th, x : x + tw] += 1
        return (prob_sum / np.maximum(hits, 1)) >= args.threshold

    def make_patch(image01: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
        yy, xx = np.where(mask)
        if not len(yy):
            return None
        pad = 8
        y1 = max(int(yy.min()) - pad, 0)
        y2 = min(int(yy.max()) + pad + 1, image01.shape[0])
        x1 = max(int(xx.min()) - pad, 0)
        x2 = min(int(xx.max()) + pad + 1, image01.shape[1])
        return resize(image01[y1:y2, x1:x2], (64, 64), preserve_range=True, anti_aliasing=True).astype(np.float32)

    records: list[dict[str, Any]] = []
    overlay_samples: list[tuple[str, int, np.ndarray, np.ndarray, np.ndarray]] = []
    total = len(df) if args.max_slices is None else min(len(df), args.max_slices)

    for idx, (_, r) in enumerate(df.iterrows()):
        if args.max_slices is not None and idx >= args.max_slices:
            break
        _, pid = _format_patient_id(r["patient_id"])
        img, gt = _load_slice(r, manifest_dir)
        lung_frac, lung_px = estimate_lung_fraction(img)
        is_lung = bool(lung_frac >= args.lung_min_frac and lung_px >= args.lung_min_pixels)
        domain = "lung" if is_lung else "non_lung"

        if args.domain_filter != "all" and domain != args.domain_filter:
            continue

        if args.preprocess_mode == "fazil_lung_mask":
            img_proc, _, _ = fazil_segment_lung(img)
            img01 = minmax(img_proc)
        else:
            img01 = minmax(img)
        pred = predict_slice(img01).astype(np.uint8)

        patch = make_patch(img01, pred > 0)
        if patch is None:
            class_name, class_conf = "No nodule", np.nan
        else:
            pt = patch_to_model(patch).unsqueeze(0).repeat(1, 3, 1, 1).to(device)
            with torch.inference_mode():
                probs = torch.softmax(cls_model(pt), dim=1)[0].cpu().numpy()
            class_name = ["Benign", "Malignant"][int(probs.argmax())]
            class_conf = float(probs.max())

        pred_bin = pred > 0
        gt_bin = gt > 0
        pred_px = int(pred_bin.sum())
        gt_px = int(gt_bin.sum())
        inter_px = int((pred_bin & gt_bin).sum())
        union_px = int((pred_bin | gt_bin).sum())
        denom = pred_px + gt_px

        dice_pos = (2.0 * inter_px / denom) if gt_px > 0 else np.nan
        iou_pos = (inter_px / union_px) if gt_px > 0 else np.nan
        fp_regions = int(cc_label(pred_bin, connectivity=2).max()) if (gt_px == 0 and pred_px > 0) else 0

        slice_idx = int(r["slice_idx"])
        records.append({
            "patient_id": pid,
            "series_uid": r["series_uid"],
            "split": r.get("split", "unknown"),
            "slice_idx": slice_idx,
            "is_lung_slice": is_lung,
            "lung_fraction": round(lung_frac, 6),
            "lung_pixels": lung_px,
            "domain": domain,
            "gt_has_nodule": gt_px > 0,
            "pred_has_nodule": pred_px > 0,
            "predicted_pixels": pred_px,
            "gt_pixels": gt_px,
            "inter_pixels": inter_px,
            "union_pixels": union_px,
            "dice_pos": dice_pos,
            "iou_pos": iou_pos,
            "fp_regions": fp_regions,
            "classification": class_name,
            "class_confidence": class_conf,
        })
        if len(overlay_samples) < args.save_overlays and (gt_px > 0 or pred_px > 0):
            overlay_samples.append((pid, slice_idx, img01, gt_bin.astype(np.uint8), pred_bin.astype(np.uint8)))
        if (idx + 1) % 100 == 0 or (idx + 1) == total:
            print(f"  [{idx + 1}/{total}] processed")

    results = pd.DataFrame(records)
    if results.empty:
        print(f"No slices matched domain_filter={args.domain_filter!r}.")
        return 0

    lung_df = results[results["domain"] == "lung"].copy()
    non_lung_df = results[results["domain"] == "non_lung"].copy()

    patient_df, overall_summary = summarize_subset(results, split=args.split, domain="all")
    lung_patient_df, lung_summary = summarize_subset(lung_df, split=args.split, domain="lung")
    non_lung_patient_df, non_lung_summary = summarize_subset(non_lung_df, split=args.split, domain="non_lung")

    summary: dict[str, Any] = {
        **overall_summary,
        "lung_filter": {
            "preprocess_mode": args.preprocess_mode,
            "threshold": args.threshold,
            "domain_filter": args.domain_filter,
            "lung_min_frac": args.lung_min_frac,
            "lung_min_pixels": args.lung_min_pixels,
            "lung_slices": int(len(lung_df)),
            "non_lung_slices": int(len(non_lung_df)),
            "lung_patients": int(lung_df["patient_id"].nunique()) if not lung_df.empty else 0,
            "non_lung_patients": int(non_lung_df["patient_id"].nunique()) if not non_lung_df.empty else 0,
        },
        "by_domain": {
            "lung": lung_summary,
            "non_lung": non_lung_summary,
        },
    }

    pred_csv = out_dir / f"{args.split}_predictions.csv"
    pat_csv = out_dir / f"{args.split}_patient_metrics.csv"
    sum_json = out_dir / f"{args.split}_summary_metrics.json"
    results.to_csv(pred_csv, index=False)
    patient_df.to_csv(pat_csv, index=False)
    sum_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Always write separate CSV/JSON files for lung vs non-lung so metrics are cleanly isolated.
    lung_df.to_csv(out_dir / f"{args.split}_lung_predictions.csv", index=False)
    lung_patient_df.to_csv(out_dir / f"{args.split}_lung_patient_metrics.csv", index=False)
    (out_dir / f"{args.split}_lung_summary_metrics.json").write_text(json.dumps(lung_summary, indent=2), encoding="utf-8")

    non_lung_df.to_csv(out_dir / f"{args.split}_non_lung_predictions.csv", index=False)
    non_lung_patient_df.to_csv(out_dir / f"{args.split}_non_lung_patient_metrics.csv", index=False)
    (out_dir / f"{args.split}_non_lung_summary_metrics.json").write_text(json.dumps(non_lung_summary, indent=2), encoding="utf-8")

    if overlay_samples:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        overlay_dir = out_dir / "overlays"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        for pid, slice_idx, img01, gt_bin, pred_bin in overlay_samples:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            axes[0].imshow(img01, cmap="gray")
            axes[0].set_title(f"{pid} s{slice_idx:04d} CT")
            axes[1].imshow(img01, cmap="gray")
            axes[1].imshow(gt_bin, cmap="Reds", alpha=0.5)
            axes[1].set_title("Ground truth overlay")
            axes[2].imshow(img01, cmap="gray")
            axes[2].imshow(pred_bin, cmap="Blues", alpha=0.5)
            axes[2].set_title("Fazil prediction overlay")
            for ax in axes:
                ax.axis("off")
            fig.tight_layout()
            fig.savefig(overlay_dir / f"{pid}_s{slice_idx:04d}.png", dpi=120)
            plt.close(fig)

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved outputs to: {out_dir}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--input-2d-root",
        type=Path,
        default=ROOT / "data/processed/lidc_full/export_preprocessed_2d",
        help="Path to export_preprocessed_2d directory produced by run_pipeline.py --dim 2d.",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data/processed/lidc_full/fazil_inference_results",
        help="Directory to write predictions CSV, patient metrics CSV, summary JSON, and overlays.",
    )
    ap.add_argument("--split", choices=("all", "train", "validation", "val", "test"), default="all")
    ap.add_argument("--seg-ckpt", type=Path, default=ROOT / "weights/fazil/best_model.pth")
    ap.add_argument("--cls-ckpt", type=Path, default=ROOT / "weights/fazil/best_classifier.pth")
    ap.add_argument(
        "--auto-download",
        action="store_true",
        help="Automatically download missing Fazil checkpoints from Google Drive via gdown.",
    )
    ap.add_argument(
        "--export-compat-dir",
        type=Path,
        default=None,
        help="Optional directory to materialize Fazil Image/, Mask/, Meta/meta_info.csv layout.",
    )
    ap.add_argument("--device", default="auto", help="Torch device: 'auto', 'cuda', or 'cpu'.")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--stride", type=int, default=192)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument(
        "--preprocess-mode",
        choices=("fazil_lung_mask", "raw_minmax"),
        default="fazil_lung_mask",
        help="Input preprocessing: 'fazil_lung_mask' (matches Fazil training: z-score + lung mask + minmax) or 'raw_minmax'.",
    )
    ap.add_argument("--max-slices", type=int, default=None)
    ap.add_argument(
        "--domain-filter",
        choices=("all", "lung", "non_lung"),
        default="all",
        help="Run inference on 'all' slices (and split metrics), only 'lung' slices, or only 'non_lung' slices.",
    )
    ap.add_argument(
        "--lung-min-frac",
        type=float,
        default=0.05,
        help="Minimum fraction of body pixels in [-950, -300] HU to classify a slice as lung.",
    )
    ap.add_argument(
        "--lung-min-pixels",
        type=int,
        default=500,
        help="Minimum number of pixels in [-950, -300] HU inside body mask to classify a slice as lung.",
    )
    ap.add_argument("--save-overlays", type=int, default=5, help="Number of positive/predicted overlay PNGs to save.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return run_inference(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
