"""Plot clean training curves (Loss, Val Dice, Recall/FP, Learning Rate) from `metrics_log.csv`."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=ROOT / "outputs/fazil_unet_2d_opt",
        help="Training output directory containing metrics_log.csv.",
    )
    ap.add_argument(
        "--compare-dir",
        type=Path,
        default=None,
        help="Optional second run directory to overlay for comparison (e.g. outputs/fazil_unet_2d_full_e80).",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output PNG path (defaults to <run-dir>/training_curves.png).",
    )
    args = ap.parse_args(argv)

    run_dir = _resolve(args.run_dir)
    csv_path = run_dir / "metrics_log.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing metrics_log.csv: {csv_path}")

    df = pd.read_csv(csv_path)
    out_path = _resolve(args.out) if args.out is not None else (run_dir / "training_curves.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmp_df = None
    cmp_label = ""
    if args.compare_dir is not None:
        cmp_dir = _resolve(args.compare_dir)
        cmp_csv = cmp_dir / "metrics_log.csv"
        if cmp_csv.is_file():
            cmp_df = pd.read_csv(cmp_csv)
            cmp_label = cmp_dir.name

    run_label = run_dir.name
    best_idx = df["val_pos_dice"].idxmax()
    best_ep = int(df.loc[best_idx, "epoch"])
    best_dice = float(df.loc[best_idx, "val_pos_dice"])

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # 1. Loss
    ax = axes[0, 0]
    ax.plot(df["epoch"], df["train_loss"], label=f"{run_label} train", linewidth=2)
    ax.plot(df["epoch"], df["val_loss"], label=f"{run_label} val", linewidth=2, linestyle="--")
    if cmp_df is not None:
        ax.plot(cmp_df["epoch"], cmp_df["val_loss"], label=f"{cmp_label} val", linewidth=1.5, alpha=0.7, linestyle=":")
    ax.set_title("Loss (Pooled Dice + BCE)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3)
    ax.legend()

    # 2. Val Dice
    ax = axes[0, 1]
    ax.plot(df["epoch"], df["val_pos_dice"], label=run_label, color="tab:green", linewidth=2)
    ax.scatter([best_ep], [best_dice], color="red", zorder=5, label=f"Best ep {best_ep}: {best_dice:.4f}")
    if cmp_df is not None:
        ax.plot(cmp_df["epoch"], cmp_df["val_pos_dice"], label=cmp_label, color="tab:gray", linewidth=1.5, linestyle="--")
    ax.set_title("Validation Positive Dice (F1)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Dice")
    ax.grid(alpha=0.3)
    ax.legend()

    # 3. Recall vs FP Rate
    ax = axes[1, 0]
    ax.plot(df["epoch"], df["val_pos_overlap_recall"], label=f"{run_label} Recall", color="tab:blue", linewidth=2)
    ax.plot(df["epoch"], df["val_neg_fp_rate"], label=f"{run_label} FP Rate", color="tab:red", linewidth=2)
    if cmp_df is not None:
        ax.plot(cmp_df["epoch"], cmp_df["val_neg_fp_rate"], label=f"{cmp_label} FP Rate", color="tab:orange", linewidth=1.5, linestyle="--")
    ax.set_title("Validation Overlap Recall vs Negative FP Rate")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Rate")
    ax.grid(alpha=0.3)
    ax.legend()

    # 4. Learning Rate
    ax = axes[1, 1]
    ax.plot(df["epoch"], df["lr"], color="tab:purple", linewidth=2)
    ax.set_title("Learning Rate Schedule (CosineAnnealingLR)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("LR")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)

    fig.suptitle(f"Training Curves — {run_label} (best val_dice={best_dice:.4f} @ epoch {best_ep})", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"Saved training graph to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
