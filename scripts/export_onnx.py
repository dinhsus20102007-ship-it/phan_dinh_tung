"""Export trained 2.5D PyTorch models (`SegResNet-MW` and `UNet 2.5D_s5`) to ONNX and verify outputs.

Wraps each model with `torch.sigmoid` so the ONNX output is directly a probability map
`[B, 1, H, W]` in `[0, 1]`. Also writes `ensemble_onnx_meta.json` recording exact preprocessing
and postprocessing parameters needed by `infer_onnx_volume.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_25d_nextgen import build_model  # noqa: E402


def _resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


class _ProbWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(x))


def _export_one(run_dir: Path, out_onnx: Path, *, opset: int = 17, verify: bool = True) -> dict:
    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    ckpt_path = run_dir / "best_model.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    arch = str(cfg.get("architecture", "unet"))
    if arch.lower().startswith("monai_unet"):
        arch = "unet"
    in_channels = int(cfg["in_channels"])
    patch_size = int(cfg.get("patch_size", 256))
    init_filters = int(cfg.get("init_filters", cfg.get("channels", [32])[0]))

    base_model = build_model(arch, in_channels=in_channels, init_filters=init_filters, dropout=0.0)
    base_model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    wrapped = _ProbWrapper(base_model).eval()

    dummy = torch.randn(1, in_channels, patch_size, patch_size, dtype=torch.float32)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapped,
        dummy,
        str(out_onnx),
        input_names=["input"],
        output_names=["prob"],
        dynamic_axes={"input": {0: "batch"}, "prob": {0: "batch"}},
        opset_version=opset,
        do_constant_folding=True,
    )
    size_mb = out_onnx.stat().st_size / (1024 * 1024)
    info = {
        "onnx_path": str(out_onnx),
        "architecture": arch,
        "in_channels": in_channels,
        "patch_size": patch_size,
        "size_mb": round(size_mb, 2),
        "max_abs_diff": None,
    }

    if verify:
        import onnxruntime as ort

        with torch.no_grad():
            pt_out = wrapped(dummy).numpy()
        sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
        ort_out = sess.run(["prob"], {"input": dummy.numpy()})[0]
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        info["max_abs_diff"] = max_diff
        print(f"  [verified] {out_onnx.name} ({size_mb:.1f} MB) | max_abs_diff={max_diff:.2e}")
        if max_diff > 1e-3:
            print(f"  [warn] max_abs_diff={max_diff:.2e} is higher than 1e-3!")
    else:
        print(f"  [exported] {out_onnx.name} ({size_mb:.1f} MB)")
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segresnet-dir", type=Path, default=ROOT / "outputs/segresnet_25d_mw")
    ap.add_argument("--unet-dir", type=Path, default=ROOT / "outputs/fazil_unet_25d_s5")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "deploy_onnx")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--w-segresnet", type=float, default=0.7)
    ap.add_argument("--w-unet", type=float, default=0.3)
    ap.add_argument("--threshold", type=float, default=0.90)
    ap.add_argument("--min-z-slices", type=int, default=2)
    ap.add_argument("--min-vol", type=int, default=15)
    args = ap.parse_args(argv)

    out_dir = _resolve(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Exporting SegResNet-MW 2.5D -> ONNX ...")
    seg_info = _export_one(
        _resolve(args.segresnet_dir),
        out_dir / "segresnet_25d_mw.onnx",
        opset=args.opset,
        verify=not args.no_verify,
    )

    print("Exporting UNet 2.5D_s5 -> ONNX ...")
    unet_info = _export_one(
        _resolve(args.unet_dir),
        out_dir / "unet_25d_s5.onnx",
        opset=args.opset,
        verify=not args.no_verify,
    )

    meta = {
        "ensemble": {
            "segresnet": {**seg_info, "weight": args.w_segresnet},
            "unet": {**unet_info, "weight": args.w_unet},
        },
        "preprocessing": {
            "target_spacing_mm": [1.0, 1.0, 1.0],
            "context_slices": 5,
            "patch_size": 256,
            "windows_hu": {
                "lung": [-1000.0, 400.0],
                "soft_tissue": [-160.0, 240.0],
                "wide_vessel": [-1200.0, 600.0],
            },
        },
        "postprocessing": {
            "threshold": args.threshold,
            "min_z_slices": args.min_z_slices,
            "min_vol_voxels": args.min_vol,
        },
    }
    meta_path = out_dir / "ensemble_onnx_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved ONNX bundle + metadata to: {out_dir}")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
