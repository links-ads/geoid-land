import math
from typing import Any, Callable, List

import torch
from torch import Tensor
from torch.nn import BatchNorm2d, CrossEntropyLoss, GroupNorm

from geoid_land.models.heads.seco import SeCoHead
from geoid_land.modules.base import BaseModule


class SegmentationModule(BaseModule):
    """Single-date segmentation model (single-season, random-season and SeCo experiments).

    - ``seasonal=False``: batches are single-date crops ``[B, C, H, W]``.
    - ``seasonal=True``: batches hold all seasons of a tile ``[B, S, C, H, W]`` (padded to S=4,
      with ``season_mask [B, S]``). Training/validation treat every season as an independent
      sample; testing performs seasonal test-time augmentation (TTA): per-season logits are
      summed over the valid seasons and compared to the season-invariant label.
    - ``use_seco=True`` adds the dense seasonal contrastive loss (SeCoHead) on the decoder
      features; it requires ``seasonal=True``. The SeCo head is not used at test time.
    """

    def __init__(
        self,
        config: dict,
        tiler: Callable[..., Any] | None = None,
        predict_callback: Callable[..., Any] | None = None,
        loss: str = "ce",
        class_weights: List[float] = None,
        class_labels: List[str] = None,
        average: str = "macro",
        seasonal: bool = False,
        gn_decoder: bool = True,
        use_seco: bool = False,
        seco_config: dict = None,
        lambda_contrastive: float = 0.1,
        lambda_warmup_epochs: int = 0,
        seco_pretrain_epochs: int = 0,
    ):
        super().__init__(config, tiler, predict_callback, class_labels, average)
        if gn_decoder and hasattr(self.model, "decoder"):  # TSViT has no convolutional decoder
            # every BatchNorm2d of the decoder is replaced by GroupNorm (32 groups, or gcd(32, channels))
            self._replace_bn_with_gn(self.model.decoder)
        if class_weights:
            class_weights = torch.Tensor(class_weights)
        if loss == "ce":
            self.criterion_decode = CrossEntropyLoss(weight=class_weights, ignore_index=255)
        else:
            raise ValueError(f"Loss {loss} not implemented")
        self.seasonal = seasonal

        self.lambda_contrastive = lambda_contrastive
        self.lambda_warmup_epochs = lambda_warmup_epochs
        self.seco_pretrain_epochs = seco_pretrain_epochs
        if use_seco:
            assert seasonal, "use_seco requires seasonal=True (multi-season batches)."
            in_dim = self.model.segmentation_head[0].in_channels
            self.seco_head = SeCoHead(in_dim=in_dim, **(seco_config or {}))
        else:
            self.seco_head = None

    @staticmethod
    def _replace_bn_with_gn(module: torch.nn.Module, num_groups: int = 32) -> None:
        for name, child in module.named_children():
            if isinstance(child, BatchNorm2d):
                gn = GroupNorm(math.gcd(num_groups, child.num_features), child.num_features, eps=child.eps, affine=child.affine)
                setattr(module, name, gn)
            else:
                SegmentationModule._replace_bn_with_gn(child, num_groups)

    def _training_step_seco(self, x: Tensor, y: Tensor, season_mask: Tensor):
        """Joint segmentation CE + SeCo contrastive training step.

        Shares a single encoder/decoder forward pass between the segmentation
        head and the SeCoHead (which reuses the raw decoder features), and
        supports an optional contrastive-only "pretrain" phase before the
        segmentation loss is added in (config: seco_pretrain_epochs, lambda_warmup_epochs).
        """
        B, S, C, H, W = x.shape

        enc_features = self.model.encoder(x.view(B * S, C, H, W))
        dec_feats = self.model.decoder(*enc_features)  # [B*S, D, Hf, Wf]
        D, Hf, Wf = dec_feats.shape[1:]

        # None when the batch has no usable season/class pairs at all (e.g. a tile
        # with only one valid season in this crop), see SeCoHead.forward.
        contrastive_loss = self.seco_head(dec_feats.view(B, S, D, Hf, Wf), y, season_mask)

        in_pretrain = self.seco_pretrain_epochs > 0 and self.current_epoch < self.seco_pretrain_epochs
        if in_pretrain:
            if contrastive_loss is None:
                # Nothing to train on this step (pure contrastive phase); skip it
                # rather than backward()-ing a grad-less tensor.
                return None
            self.log("train_contrastive_loss", contrastive_loss, on_step=True, prog_bar=False)
            self.log("train_loss", contrastive_loss, on_step=True, prog_bar=True)
            return contrastive_loss

        logits = self.model.segmentation_head(dec_feats)  # [B*S, K, H, W]
        y_flat = y.view(B * S, H, W)
        seg_loss = self.criterion_decode(logits, y_flat)

        if self.lambda_warmup_epochs > 0:
            phase2_epoch = self.current_epoch - self.seco_pretrain_epochs
            warmup_factor = min(1.0, phase2_epoch / self.lambda_warmup_epochs)
        else:
            warmup_factor = 1.0
        effective_lambda = self.lambda_contrastive * warmup_factor
        loss = seg_loss if contrastive_loss is None else seg_loss + effective_lambda * contrastive_loss

        self.log("train_seg_loss", seg_loss, on_step=True, prog_bar=False)
        if contrastive_loss is not None:
            self.log("train_contrastive_loss", contrastive_loss, on_step=True, prog_bar=False)
        self.log("train_lambda_contrastive", effective_lambda, on_step=True, prog_bar=False)
        self.log("train_loss", loss, on_step=True, prog_bar=True)

        for metric_name, metric in self.train_macro_metrics.items():
            metric(logits, y_flat)
            self.log(metric_name, metric, on_epoch=True, prog_bar=True)
        for metric_name, metric in self.train_classwise_metrics.items():
            metric(logits, y_flat)
        return loss

    def training_step(self, batch: Any, batch_idx: int):
        x = batch["image"]
        y = batch["mask"]

        if self.seco_head is not None:
            return self._training_step_seco(x, y, batch["season_mask"])

        if self.seasonal:
            B, S, C, H, W = x.shape
            x = x.view(B * S, C, H, W)
            y = y.view(B * S, H, W)

        decode_out = self.model(x)
        loss = self.criterion_decode(decode_out, y)

        self.log("train_loss", loss, on_step=True, prog_bar=True)
        for metric_name, metric in self.train_macro_metrics.items():
            metric(decode_out, y)
            self.log(metric_name, metric, on_epoch=True, prog_bar=True)
        for metric_name, metric in self.train_classwise_metrics.items():
            metric(decode_out, y)
        return loss

    def on_train_epoch_end(self) -> None:
        self.log_dict(self.train_classwise_metrics.compute())
        self.train_classwise_metrics.reset()

    def validation_step(self, batch: Any, batch_idx: int):
        x = batch["image"]
        y = batch["mask"]

        if self.seasonal:
            B, S, C, H, W = x.shape
            x = x.view(B * S, C, H, W)
            y = y.view(B * S, H, W)

        decode_out = self.model(x)
        loss = self.criterion_decode(decode_out, y)

        self.log("val_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        for metric_name, metric in self.val_macro_metrics.items():
            metric(decode_out, y)
            self.log(metric_name, metric, on_epoch=True, prog_bar=True)
        for metric_name, metric in self.val_classwise_metrics.items():
            metric(decode_out, y)
        return loss

    def on_validation_epoch_end(self) -> None:
        self.log_dict(self.val_classwise_metrics.compute())
        self.val_classwise_metrics.reset()

    def test_step(self, batch: Any, batch_idx: int):
        x = batch["image"]
        y = batch["mask"]

        if self.seasonal:
            B, S, C, H, W = x.shape
            # invalid (nodata) pixels: all bands are zero
            pixel_mask = (x == 0).all(dim=2)
            x = x.view(B * S, C, H, W)
            # season-invariant label: padded season slots are 255, so min() keeps the valid label
            y = y.min(dim=1).values

        decode_out = self.model(x)

        if self.seasonal:
            season_mask = batch["season_mask"]  # [B, S] True = valid season
            decode_out = decode_out.view(B, S, -1, H, W)
            # zero out padded (invalid) season slots
            decode_out.masked_fill_((~season_mask)[:, :, None, None, None], 0)
            # zero out invalid pixels (all-zero channels)
            decode_out.masked_fill_(pixel_mask.unsqueeze(2), 0)
            # seasonal TTA: sum of the per-season logits
            decode_out = decode_out.sum(dim=1)

        loss = self.criterion_decode(decode_out, y)

        self.log("test_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        for metric_name, metric in self.test_macro_metrics.items():
            metric(decode_out, y)
            self.log(metric_name, metric, on_epoch=True, prog_bar=True)
        for metric_name, metric in self.test_classwise_metrics.items():
            metric(decode_out, y)
        return loss

    def on_test_epoch_end(self) -> None:
        self.log_dict(self.test_classwise_metrics.compute())
        self.test_classwise_metrics.reset()

    def predict_step(self, batch: Any, batch_idx: int) -> Any:
        full_image = batch["image"]

        def callback(x: Tensor) -> Tensor:
            return self.model(x)

        if self.seasonal:
            # seasonal TTA: sum logits over all available seasons, then argmax.
            images = full_image[0]  # [S, C, H, W]
            full_pred = None
            for s in range(images.shape[0]):
                pred_s = self.tiler(images[s], callback=callback)  # [K, H, W]
                full_pred = pred_s if full_pred is None else full_pred + pred_s
        else:
            full_pred = self.tiler(full_image[0], callback=callback)

        batch["pred"] = torch.argmax(full_pred, dim=0).unsqueeze(0)
        return batch

    def on_predict_batch_end(self, outputs: Any | None, batch: Any, batch_idx: int) -> None:
        self.predict_callback(batch)
