"""Seasonal-experts baseline: four single-season models used together at test time.

Each test image is sent to the model trained on its own season, and the metrics are
accumulated over the whole test set in one pass, so the result is the same metric as
the "ALL" rows of the other models (not an average of the four per-season numbers).

- seasonal=False ("ALL"): CropDataset with season="*"; crop i of season s goes
  through experts[s].
- seasonal=True ("ALL (TTA)"): SeasonalCropDataset; every season slot of a tile
  goes through the expert of that season, then logits are masked and summed over the
  seasons exactly as in SegmentationModule.test_step.

Test only: the experts are loaded from their checkpoints, nothing is trained.
"""

from typing import Any, Dict, List

import torch
from pytorch_lightning import LightningModule
from torch import Tensor
from torch.nn import ModuleDict
from torchmetrics import F1Score, JaccardIndex, MetricCollection, Precision, Recall
from torchmetrics.wrappers import ClasswiseWrapper

from geoid_land.datasets import SEASON_TO_IDX
from geoid_land.modules.segmentation import SegmentationModule

NUM_CLASSES = 10


class SeasonExpertsModule(LightningModule):
    def __init__(
        self,
        experts: Dict[str, SegmentationModule],
        seasonal: bool = False,
        class_labels: List[str] | None = None,
        average: str = "macro",
    ):
        super().__init__()
        assert set(experts) == set(SEASON_TO_IDX), f"need one expert per season {list(SEASON_TO_IDX)}, got {list(experts)}"
        self.experts = ModuleDict(experts)
        self.idx_to_season = {i: s for s, i in SEASON_TO_IDX.items()}
        self.seasonal = seasonal
        # same class weights in every expert config: use one expert's criterion for test_loss
        self.criterion_decode = experts["SP"].criterion_decode
        # same test metrics as BaseModule
        self.test_macro_metrics = MetricCollection(
            {
                "test_precision": Precision(task="multiclass", num_classes=NUM_CLASSES, ignore_index=255, average=average),
                "test_recall": Recall(task="multiclass", num_classes=NUM_CLASSES, ignore_index=255, average=average),
                "test_f1": F1Score(task="multiclass", num_classes=NUM_CLASSES, ignore_index=255, average=average),
                "test_iou": JaccardIndex(task="multiclass", num_classes=NUM_CLASSES, ignore_index=255, average=average),
            }
        )
        self.test_classwise_metrics = MetricCollection(
            {
                "test_f1_classwise": ClasswiseWrapper(
                    F1Score(task="multiclass", num_classes=NUM_CLASSES, ignore_index=255, average=None),
                    labels=class_labels,
                    prefix="test_f1_",
                ),
                "test_iou_classwise": ClasswiseWrapper(
                    JaccardIndex(task="multiclass", num_classes=NUM_CLASSES, ignore_index=255, average=None),
                    labels=class_labels,
                    prefix="test_iou_",
                ),
            }
        )

    def _route(self, x: Tensor, season_ids: Tensor, valid: Tensor) -> Tensor:
        """Run x[i] ([N,C,H,W]) through the expert of season_ids[i]; invalid slots get zero logits."""
        out = None
        for sid in season_ids[valid].unique().tolist():
            sel = valid & (season_ids == sid)
            logits = self.experts[self.idx_to_season[sid]].model(x[sel])
            if out is None:
                out = logits.new_zeros((x.shape[0],) + logits.shape[1:])
            out[sel] = logits
        assert out is not None, "batch without any valid image"
        return out

    def test_step(self, batch: Any, batch_idx: int):
        x = batch["image"]
        y = batch["mask"]

        if self.seasonal:
            B, S, C, H, W = x.shape
            pixel_mask = (x == 0).all(dim=2)  # [B, S, H, W] invalid pixels
            season_mask = batch["season_mask"]  # [B, S] True = real season slot
            decode_out = self._route(x.view(B * S, C, H, W), batch["season_ids"].view(B * S), season_mask.view(B * S))
            decode_out = decode_out.view(B, S, -1, H, W)
            # identical to SegmentationModule.test_step (seasonal TTA)
            decode_out.masked_fill_((~season_mask)[:, :, None, None, None], 0)
            decode_out.masked_fill_(pixel_mask.unsqueeze(2), 0)
            decode_out = decode_out.sum(dim=1)
            y = y.min(dim=1).values
        else:
            season_ids = batch["season_id"]  # [B]
            decode_out = self._route(x, season_ids, torch.ones_like(season_ids, dtype=torch.bool))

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
