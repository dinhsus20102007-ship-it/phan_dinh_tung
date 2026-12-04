from typing import Any, Dict, Tuple

import torch
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric
from torchmetrics.segmentation import DiceScore


class SegLitModule(LightningModule):
 
    def __init__(self, net, optimizer, scheduler, num_classes=2, compile= False):

        super().__init__()

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(logger=False, ignore=["net"]) # net not recored as hyperparameter

        self.net = net

        # loss function
        self.ce = torch.nn.CrossEntropyLoss()


        # for averaging loss across batches
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

        # for tracking best so far validation dice
        self.val_dice = DiceScore(
            num_classes=num_classes,
            include_background=False,
            average="micro",
            input_format="index",
        )
        self.test_dice = DiceScore(
            num_classes=num_classes,
            include_background=False,
            average="micro",
            input_format="index",
        )
        # compare similarity between prediction & mask(real)
        self.val_dice_best = MaxMetric()

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        return self.net(x)

    def on_train_start(self) -> None:
        """Lightning hook that is called when training begins."""
        # by default lightning executes validation step sanity checks before training starts,
        # so it's worth to make sure validation metrics don't store results from these checks
        self.val_loss.reset()
        self.val_dice.reset()
        self.val_dice_best.reset()

    def dice_loss(self, logits: torch.Tensor, y: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        """Compute soft Dice loss across all spatial dimensions (supports 2D and 3D)."""
        probs = torch.softmax(logits.float(), dim=1)
        y1h = torch.nn.functional.one_hot(y, probs.shape[1]).movedim(-1, 1).float()
        dims = tuple(range(2, probs.ndim))
        inter = (probs * y1h).sum(dim=dims)
        denom = probs.sum(dim=dims) + y1h.sum(dim=dims)
        return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()

    def _unpack_batch(self, batch: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract `(image, mask)` tensors from dict or tuple batches and normalize mask shape/dtype."""
        if isinstance(batch, dict):
            x, y = batch["image"], batch["mask"]
        else:
            x, y = batch
        if y.ndim == x.ndim and y.shape[1] == 1:
            y = y.squeeze(1)
        return x, y.long()

    def model_step(self, batch: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Perform a single model step on a batch of data.

        :param batch: A batch of data (a dict or tuple) containing the input images and target masks.

        :return: A tuple containing (in order):
            - A tensor of losses.
            - A tensor of predictions.
            - A tensor of target labels.
        """
        x, y = self._unpack_batch(batch)
        logits = self.forward(x)
        loss = self.ce(logits.float(), y) + self.dice_loss(logits, y)
        preds = torch.argmax(logits, dim=1)
        return loss, preds, y


    def training_step(self, batch, batch_idx):
        loss, _, _ = self.model_step(batch)
        self.train_loss(loss)
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss


    def validation_step(self, batch, batch_idx):
        """Perform a single validation step on a batch of data from the validation set.

        :param batch: A batch of data (a tuple) containing the input tensor of images and target
            labels.
        :param batch_idx: The index of the current batch.
        """
        loss, preds, y = self.model_step(batch)

        # update and log metrics
        self.val_loss(loss)
        self.val_dice(preds, y)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/dice", self.val_dice, on_step=False, on_epoch=True, prog_bar=True)

    def on_validation_epoch_end(self):
        val_dice = self.val_dice.compute()
        if torch.isfinite(val_dice):
            self.val_dice_best(val_dice)
        self.log("val/dice_best", self.val_dice_best.compute(), sync_dist=True, prog_bar=True)

    def test_step(self, batch, batch_idx):
        loss, preds, y = self.model_step(batch)
        self.test_loss(loss)
        self.test_dice(preds, y)
        self.log("test/loss", self.test_loss, on_step=False, on_epoch=True)
        self.log("test/dice", self.test_dice, on_step=False, on_epoch=True)

    def setup(self, stage: str) -> None:
        """Lightning hook that is called at the beginning of fit (train + validate), validate,
        test, or predict.

        This is a good hook when you need to build models dynamically or adjust something about
        them. This hook is called on every process when using DDP.

        :param stage: Either `"fit"`, `"validate"`, `"test"`, or `"predict"`.
        """
        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)

    def configure_optimizers(self):
        optimizer = self.hparams.optimizer(params=self.trainer.model.parameters())
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {"optimizer": optimizer,
                    "lr_scheduler": {"scheduler": scheduler, "monitor": "val/loss",
                                     "interval": "epoch", "frequency": 1}}


if __name__ == "__main__":
    _ = SegLitModule(None, None, None, None)
