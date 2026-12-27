"""Export predictions (overlay PNGs, CSV/JSON metrics, and float16 probability NPZ)
from a trained `train_fazil_25d.py` checkpoint (`best_model.pth` + `run_config.json`).

Output layout matches `export_fazil_predictions.py` so `postprocess_and_eval_2d.py` and
`ensemble_and_postprocess_3d.py` work directly on the exported `prob_maps/`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from export_fazil_predictions import _predict_with_tta, _save_overlay_png, _stats  # noqa: E402
from train_fazil_25d import LIDC25DSliceDataset, build_slice_lookup  # noqa: E402


def _resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, default=ROOT / "outputs/fazil_unet_25d_s7_v2")
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--split", choices=("validation", "test", "train"), default="test")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--tta", choices=("none", "4x", "8x"), default="8x")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--save-overlays-per-type", type=int, default=15)
    ap.add_argument("--save-prob-npz", action="store_true")
    ap.add_argument("--max-slices", type=int, default=None)
    args = ap.parse_args(argv)

    from monai.networks.nets import UNet

    run_dir = _resolve(args.run_dir)
    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    out_dir = _resolve(args.output_dir) if args.output_dir is not None else (run_dir / "exported_predictions")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_key = {"train": "train_manifest", "validation": "val_manifest", "test": "test_manifest"}[args.split]
    manifest_path = Path(cfg[manifest_key])
    df = pd.read_csv(manifest_path)
    if args.max_slices is not None and args.max_slices > 0:
        df = df.head(args.max_slices).reset_index(drop=True)

    slice_lookup = build_slice_lookup(manifest_path.parent)
    context_slices = int(cfg["context_slices"])
    center_ch = context_slices // 2
    threshold = float(args.threshold if args.threshold is not None else cfg.get("threshold", 0.5))

    ds = LIDC25DSliceDataset(
        df,
        manifest_path.parent,
        slice_lookup,
        context_slices=context_slices,
        patch_size=int(cfg["patch_size"]),
        hu_min=float(cfg["hu_window"][0]),
        hu_max=float(cfg["hu_window"][1]),
        augment=False,
        train_crop=False,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(
        spatial_dims=2,
        in_channels=int(cfg["in_channels"]),
        out_channels=1,
        channels=tuple(cfg["channels"]),
        strides=tuple(cfg["strides"]),
        num_res_units=int(cfg["num_res_units"]),
        norm=str(cfg.get("norm", "INSTANCE")),
        dropout=float(cfg.get("dropout", 0.0)),
    ).to(device)
    model.load_state_dict(torch.load(run_dir / "best_model.pth", map_location=device, weights_only=True))
    model.eval()

    overlay_dir = out_dir / "overlays" / args.split
    prob_dir = out_dir / "prob_maps" / args.split
    if args.save_prob_npz:
        prob_dir.mkdir(parents=True, exist_ok=True)

    saved_counts = {"TP": 0, "FP": 0, "FN": 0}
    pix_tp = pix_fp = pix_fn = pix_tn = 0
    sl_tp = sl_fp = sl_fn = sl_tn = 0
    records: list[dict[str, Any]] = []

    row_idx = 0
    with torch.inference_mode():
        for imgs, masks, _ in loader:
            probs = _predict_with_tta(model, imgs.to(device, non_blocking=True), args.tta).cpu().numpy()[:, 0]
            imgs_np = imgs.numpy()[:, center_ch]
            gt_np = (masks.numpy()[:, 0] > 0.5).astype(np.uint8)
            pred_np = (probs >= threshold).astype(np.uint8)

            for i in range(probs.shape[0]):
                r = df.iloc[row_idx]
                row_idx += 1

                p = pred_np[i]
                g = gt_np[i]
                pr = probs[i]

                inter = int((p & g).sum())
                p_px = int(p.sum())
                g_px = int(g.sum())
                union = int((p | g).sum())

                pix_tp += inter
                pix_fp += p_px - inter
                pix_fn += g_px - inter
                pix_tn += int(p.size) - union

                g_pos = g_px > 0
                p_pos = p_px > 0
                if g_pos and p_pos:
                    status = "TP"
                    sl_tp += 1
                elif not g_pos and p_pos:
                    status = "FP"
                    sl_fp += 1
                elif g_pos and not p_pos:
                    status = "FN"
                    sl_fn += 1
                else:
                    status = "TN"
                    sl_tn += 1

                dice = (2.0 * inter / (p_px + g_px)) if g_pos else np.nan
                patient_id = str(r["patient_id"])
                series_tail = str(r["series_uid"]).split(".")[-1][-8:]
                slice_idx = int(r["slice_idx"])
                stem = f"{patient_id}_{series_tail}_s{slice_idx:04d}"

                if args.save_prob_npz and (g_pos or p_pos or float(pr.max()) >= 0.1):
                    np.savez_compressed(prob_dir / f"{stem}.npz", prob=pr.astype(np.float16), mask=g.astype(np.uint8))

                if status in saved_counts and saved_counts[status] < args.save_overlays_per_type:
                    dice_txt = f"{dice:.3f}" if g_pos else "n/a"
                    _save_overlay_png(
                        overlay_dir / status.lower() / f"{stem}.png",
                        imgs_np[i],
                        g,
                        pr,
                        p,
                        f"2.5D({context_slices}) {args.split} | {status} | {stem} | dice={dice_txt} | thr={threshold}",
                    )
                    saved_counts[status] += 1

                records.append({
                    "patient_id": patient_id,
                    "series_uid": str(r["series_uid"]),
                    "slice_idx": slice_idx,
                    "status": status,
                    "gt_pixels": g_px,
                    "pred_pixels": p_px,
                    "inter_pixels": inter,
                    "dice_pos": dice,
                    "max_prob": float(pr.max()),
                    "saved_prob_npz": bool(args.save_prob_npz and (g_pos or p_pos or float(pr.max()) >= 0.1)),
                })

            if row_idx % 2000 == 0 or row_idx == len(df):
                print(f"  [{row_idx}/{len(df)}] exported", flush=True)

    pd.DataFrame(records).to_csv(out_dir / f"{args.split}_predictions.csv", index=False)
    summary = {
        "split": args.split,
        "context_slices": context_slices,
        "threshold": threshold,
        "tta": args.tta,
        "total_slices": len(df),
        "slice_level": _stats(sl_tp, sl_fp, sl_fn, sl_tn),
        "slice_confusion": {"TP": sl_tp, "FP": sl_fp, "FN": sl_fn, "TN": sl_tn},
        "pixel_level_pooled": _stats(pix_tp, pix_fp, pix_fn, pix_tn),
        "saved_overlays": saved_counts,
        "saved_prob_npz": bool(args.save_prob_npz),
    }
    (out_dir / f"{args.split}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== 2.5D EXPORT SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
