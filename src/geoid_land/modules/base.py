from typing import Any, Callable, List, Optional

from pytorch_lightning import LightningModule
from torch.optim import AdamW
from torchmetrics import F1Score, JaccardIndex, Precision, Recall, MetricCollection
from torchmetrics.wrappers import ClasswiseWrapper

from geoid_land.models import build_model


class BaseModule(LightningModule):
    """Builds the smp model, the train/val/test metrics (macro and per-class F1/IoU) and the optimiser."""

    def __init__(
        self,
        config: dict,
        tiler: Optional[Callable] = None,
        predict_callback: Optional[Callable] = None,
        class_labels: List[str] = None,
        average: str = "macro",
    ):
        super().__init__()
        self.model = build_model(config)
        self.model.cfg = config
        self.tiler = tiler
        self.predict_callback = predict_callback
        self.train_macro_metrics = MetricCollection(
            {
                "train_f1": F1Score(task="multiclass", num_classes=10, ignore_index=255, average=average),
                "train_iou": JaccardIndex(task="multiclass", num_classes=10, ignore_index=255, average=average),
            }
        )
        self.train_classwise_metrics = MetricCollection(
            {
                "train_f1_classwise": ClasswiseWrapper(
                    F1Score(task="multiclass", num_classes=10, ignore_index=255, average=None),
                    labels=class_labels,
                    prefix="train_f1_",
                ),
                "train_iou_classwise": ClasswiseWrapper(
                    JaccardIndex(task="multiclass", num_classes=10, ignore_index=255, average=None),
                    labels=class_labels,
                    prefix="train_iou_",
                ),
            }
        )
        self.val_macro_metrics = MetricCollection(
            {
                "val_f1": F1Score(task="multiclass", num_classes=10, ignore_index=255, average=average),
                "val_iou": JaccardIndex(task="multiclass", num_classes=10, ignore_index=255, average=average),
            }
        )
        self.val_classwise_metrics = MetricCollection(
            {
                "val_f1_classwise": ClasswiseWrapper(
                    F1Score(task="multiclass", num_classes=10, ignore_index=255, average=None),
                    labels=class_labels,
                    prefix="val_f1_",
                ),
                "val_iou_classwise": ClasswiseWrapper(
                    JaccardIndex(task="multiclass", num_classes=10, ignore_index=255, average=None),
                    labels=class_labels,
                    prefix="val_iou_",
                ),
            }
        )
        self.test_macro_metrics = MetricCollection(
            {
                "test_precision": Precision(task="multiclass", num_classes=10, ignore_index=255, average=average),
                "test_recall": Recall(task="multiclass", num_classes=10, ignore_index=255, average=average),
                "test_f1": F1Score(task="multiclass", num_classes=10, ignore_index=255, average=average),
                "test_iou": JaccardIndex(task="multiclass", num_classes=10, ignore_index=255, average=average),
            }
        )
        self.test_classwise_metrics = MetricCollection(
            {
                "test_f1_classwise": ClasswiseWrapper(
                    F1Score(task="multiclass", num_classes=10, ignore_index=255, average=None),
                    labels=class_labels,
                    prefix="test_f1_",
                ),
                "test_iou_classwise": ClasswiseWrapper(
                    JaccardIndex(task="multiclass", num_classes=10, ignore_index=255, average=None),
                    labels=class_labels,
                    prefix="test_iou_",
                ),
            }
        )

    def configure_optimizers(self) -> Any:
        # constant learning rate, no scheduler (all experiments of the paper)
        return AdamW(self.parameters(), lr=1e-4, weight_decay=1e-4)
