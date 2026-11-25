"""Lightning data module for preprocessed/exported LIDC 3D NIfTI pairs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from lightning import LightningDataModule
from torch.utils.data import DataLoader

from src.data.components.lidc_dataset import LIDCNiftiDataset, read_pair_manifest


class LIDCDataModule(LightningDataModule):
    """Build 3D loaders from explicit train/validation/test pair manifests."""

    def __init__(
        self,
        train_manifest: str | Path,
        val_manifest: str | Path,
        test_manifest: str | Path | None = None,
        batch_size: int = 3,
        patch_size: tuple[int, int, int] = (128, 128, 128),
        num_workers: int = 0,
        pin_memory: bool = True,
        spatial_dims: int = 3,
        sample_layout: str = "CDHW",
        batch_layout: str = "BCDHW",
        in_channels: int = 1,
        ct_dtype: str = "float32",
        mask_dtype: str = "uint8",
        mask_interpolation: str = "nearest",
        patch_sampling: str = "foreground_oversampling_67_33",
        foreground_prob: float = 0.67,
        eval_mode: str = "patch",
        normalization_stats: str | Path | dict[str, Any] | None = None,
        augment_train: bool = True,
        augmentation: dict[str, Any] | None = None,
        geometry: dict[str, Any] | None = None,
        training_export: dict[str, Any] | None = None,
        pacs_export: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if spatial_dims != 3 or sample_layout != "CDHW" or batch_layout != "BCDHW" or in_channels != 1:
            raise ValueError("LIDC inputs must use one-channel 3D CDHW samples and BCDHW batches")
        if ct_dtype != "float32" or mask_dtype != "uint8" or mask_interpolation != "nearest":
            raise ValueError("unsupported CT/mask dtype or mask interpolation configuration")
        if patch_sampling not in ("foreground_center_if_mask_nonempty", "foreground_oversampling_67_33"):
            raise ValueError(f"unsupported patch_sampling policy: {patch_sampling}")
        if eval_mode not in ("patch", "full_volume"):
            raise ValueError(f"unsupported eval_mode: {eval_mode}")
        if geometry is not None:
            policy = geometry.get("volume_policy")
            if policy == "preserve_native_spacing":
                if geometry.get("target_spacing_mm") is not None:
                    raise ValueError("target_spacing_mm must remain unset when preserving native spacing")
            elif policy == "resampled_isotropic":
                spacing = geometry.get("target_spacing_mm")
                if not spacing or len(spacing) != 3 or any(float(v) <= 0 for v in spacing):
                    raise ValueError("resampled_isotropic requires a positive 3D target_spacing_mm")
            else:
                raise ValueError(f"unsupported geometry.volume_policy: {policy}")
        if training_export is not None and (
            training_export.get("format") != "NIfTI"
            or training_export.get("extension") != ".nii.gz"
            or training_export.get("dimensions") != 3
        ):
            raise ValueError("training export must be 3D NIfTI .nii.gz")

        self.save_hyperparameters(logger=False)
        self.train_manifest = Path(train_manifest)
        self.val_manifest = Path(val_manifest)
        self.test_manifest = Path(test_manifest) if test_manifest is not None else None
        self.batch_size = int(batch_size)
        self.patch_size = tuple(int(v) for v in patch_size)
        self.num_workers = int(num_workers)
        self.pin_memory = bool(pin_memory)
        self.foreground_prob = float(foreground_prob)
        self.eval_mode = str(eval_mode)
        self.normalization_stats = normalization_stats
        self.augment_train = bool(augment_train)
        self.augmentation = dict(augmentation or {})
        self.pacs_export = pacs_export

        self.train_dataset: Optional[LIDCNiftiDataset] = None
        self.val_dataset: Optional[LIDCNiftiDataset] = None
        self.test_dataset: Optional[LIDCNiftiDataset] = None

    def setup(self, stage: str | None = None) -> None:
        if stage in (None, "fit"):
            self.train_dataset = LIDCNiftiDataset(
                read_pair_manifest(self.train_manifest),
                self.patch_size,
                random_crop=True,
                foreground_prob=self.foreground_prob,
                normalization=self.normalization_stats,
                augment=self.augment_train,
                augmentation_cfg=self.augmentation,
                eval_mode="patch",
            )
        if stage in (None, "fit", "validate"):
            self.val_dataset = LIDCNiftiDataset(
                read_pair_manifest(self.val_manifest),
                self.patch_size,
                random_crop=False,
                foreground_prob=1.0,
                normalization=self.normalization_stats,
                augment=False,
                eval_mode=self.eval_mode,
            )
        if stage in (None, "test") and self.test_manifest is not None:
            self.test_dataset = LIDCNiftiDataset(
                read_pair_manifest(self.test_manifest),
                self.patch_size,
                random_crop=False,
                foreground_prob=1.0,
                normalization=self.normalization_stats,
                augment=False,
                eval_mode=self.eval_mode,
            )

    def _eval_batch_size(self) -> int:
        # Full 3D volumes have varying shapes per scan and must be yielded with batch_size=1.
        return 1 if self.eval_mode == "full_volume" else self.batch_size

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            self.setup("fit")
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            self.setup("validate")
        return DataLoader(
            self.val_dataset,
            batch_size=self._eval_batch_size(),
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def test_dataloader(self) -> DataLoader:
        if self.test_manifest is None:
            raise ValueError("test_manifest is not configured in LIDCDataModule")
        if self.test_dataset is None:
            self.setup("test")
        return DataLoader(
            self.test_dataset,
            batch_size=self._eval_batch_size(),
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )
