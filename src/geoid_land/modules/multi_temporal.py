import copy
from typing import Any, Callable, List

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from geoid_land.modules.segmentation import SegmentationModule

FUSION_MODES = ("early", "late", "utae", "temporal")
# natively temporal networks taking x [B, T, C, H, W], day of year [B, T] and pad_mask [B, T] (geoid_land.models)
TEMPORAL_SOURCES = ("utae", "tsvit", "prithvi", "galileo")
FUSION_LEVELS = ("logits", "features")
POOLINGS = ("mean", "max", "attention")
# temporal position given to the natively temporal models: day of year of each season's reference date
# (Jan/Apr/Jul/Oct 15th), indexed by SEASON_TO_IDX (WI, SP, SU, AU).
SEASON_DOY = (15, 105, 196, 288)


class MultiTemporalModule(SegmentationModule):
    """Multi-temporal segmentation baseline: one prediction per tile from all its seasons.

    Uses the same data pipeline as the SeCo/seasonal runs (SeasonalCropDataset +
    seasonal_collate_fn: x [B, S, C, H, W], season_mask [B, S], season_ids [B, S]) and the
    same target as the seasonal test protocol (y.min over seasons, i.e. the static label).

    Fusion strategies:
      - early: seasons are placed in fixed slots (WI, SP, SU, AU) and stacked along the channel
        axis; missing seasons/pixels are zero-filled and, optionally, flagged by per-season
        availability channels. The backbone in_channels is expanded automatically.
      - late: a shared single-date network processes each season; outputs are pooled over the
        valid seasons, either at the decoder features ("features", then a single seg head) or
        at the logits ("logits"; the trained counterpart of the seasonal TTA logit sum).
        Pooling: masked mean, masked max or per-pixel attention (+ learned season bias).
      - utae: a natively temporal network (U-TAE, geoid_land.models.utae; model source="utae") takes the
        whole [B,S,C,H,W] sequence. Padded/dropped/fully-nodata seasons are masked in the L-TAE
        attention, and the season positions are their days of year (SEASON_DOY). fusion_level,
        pooling and availability_channels are ignored.
      - temporal: the same contract for the other natively temporal networks (model source "tsvit", "prithvi",
        "galileo"; also accepts "utae"). Seasons are placed in fixed chronological slots (WI, SP, SU, AU, as in
        early fusion), so every model sees T = num_seasons frames in the same order; missing, padded, dropped
        and fully-nodata slots are zero-filled and flagged in pad_mask, which each model excludes from attention.

    warmup_steps > 0 adds a linear learning-rate warmup over the first optimizer steps (constant lr afterwards).

    Single-date batches (x [B, C, H, W], e.g. `test -s SU` without --seasonal) are handled as
    S=1, which gives the missing-season robustness numbers comparable to the per-season tests.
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
        gn_decoder: bool = True,
        fusion: str = "early",
        fusion_level: str = "logits",
        pooling: str = "mean",
        availability_channels: bool = True,
        season_dropout: float = 0.0,
        num_seasons: int = 4,
        seasonal: bool = True,  # unused: the input shape decides (kept for launch.py test compatibility)
        lr: float = 1e-4,
        warmup_steps: int = 0,
    ):
        assert fusion in FUSION_MODES, f"fusion must be one of {FUSION_MODES}, got {fusion}"
        assert fusion_level in FUSION_LEVELS, f"fusion_level must be one of {FUSION_LEVELS}, got {fusion_level}"
        assert pooling in POOLINGS, f"pooling must be one of {POOLINGS}, got {pooling}"
        assert 0.0 <= season_dropout < 1.0, "season_dropout must be in [0, 1)"

        self.in_channels_per_season = config["backbone"]["in_channels"]
        if fusion == "early":
            config = copy.deepcopy(config)
            extra = num_seasons if availability_channels else 0
            config["backbone"]["in_channels"] = num_seasons * self.in_channels_per_season + extra
        elif fusion == "utae":
            assert config.get("source") == "utae", "fusion='utae' requires model source='utae'."
        elif fusion == "temporal":
            assert config.get("source") in TEMPORAL_SOURCES, f"fusion='temporal' requires a source in {TEMPORAL_SOURCES}."
        elif fusion_level == "features":
            assert config.get("source", "smp") == "smp", "feature-level late fusion requires an SMP model."

        super().__init__(
            config,
            tiler=tiler,
            predict_callback=predict_callback,
            loss=loss,
            class_weights=class_weights,
            class_labels=class_labels,
            average=average,
            seasonal=True,
            gn_decoder=gn_decoder,
        )
        self.fusion = fusion
        self.fusion_level = fusion_level
        self.pooling = pooling
        self.availability_channels = availability_channels
        self.season_dropout = season_dropout
        self.num_seasons = num_seasons
        self.lr = lr
        self.warmup_steps = warmup_steps
        self.register_buffer("season_doy", torch.tensor(SEASON_DOY, dtype=torch.float), persistent=False)

        if fusion == "late" and pooling == "attention":
            if fusion_level == "features":
                dim = self.model.segmentation_head[0].in_channels
            else:
                dim = self.model.segmentation_head[0].out_channels
            self.attn_score = nn.Conv2d(dim, 1, kernel_size=1)
            self.attn_season_bias = nn.Parameter(torch.zeros(num_seasons))

    # ------------------------------------------------------------------ inputs

    @staticmethod
    def _as_multi_temporal(batch: dict) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return x [B,S,C,H,W], y [B,H,W], season_mask [B,S], season_ids [B,S] for any batch type."""
        x, y = batch["image"], batch["mask"]
        if x.dim() == 4:
            # single-date batch from CropDataset
            B = x.shape[0]
            season_mask = torch.ones(B, 1, dtype=torch.bool, device=x.device)
            return x.unsqueeze(1), y, season_mask, batch["season_id"].view(B, 1)
        # static label: padded slots are 255, so min() keeps the valid label (as in SegmentationModule.test_step)
        return x, y.min(dim=1).values, batch["season_mask"], batch["season_ids"]

    def _drop_seasons(self, season_mask: Tensor) -> Tensor:
        """Randomly drop valid seasons during training, always keeping at least one per tile."""
        if not self.training or self.season_dropout == 0:
            return season_mask
        keep = (torch.rand(season_mask.shape, device=season_mask.device) >= self.season_dropout) & season_mask
        empty = (~keep.any(dim=1)).nonzero().squeeze(1)
        if empty.numel():
            scores = torch.rand(season_mask.shape, device=season_mask.device).masked_fill(~season_mask, -1)
            keep[empty, scores[empty].argmax(dim=1)] = True
        return keep

    # ------------------------------------------------------------------ fusion

    def _early_fusion(self, x: Tensor, valid: Tensor, season_mask: Tensor, season_ids: Tensor) -> Tensor:
        B, S, C, H, W = x.shape
        slots = x.new_zeros(B, self.num_seasons, C, H, W)
        avail = x.new_zeros(B, self.num_seasons, H, W)
        b_idx = torch.arange(B, device=x.device)
        for s in range(S):
            m = season_mask[:, s]
            if m.any():
                slots[b_idx[m], season_ids[m, s]] = x[m, s]
                avail[b_idx[m], season_ids[m, s]] = valid[m, s].to(x.dtype)
        inputs = slots.flatten(1, 2)
        if self.availability_channels:
            inputs = torch.cat([inputs, avail], dim=1)
        return self.model(inputs)

    def _to_slots(self, x: Tensor, valid: Tensor, season_mask: Tensor, season_ids: Tensor) -> tuple[Tensor, Tensor]:
        """Place seasons in fixed chronological slots: x [B,S,C,H,W] -> [B,num_seasons,C,H,W] and pad_mask
        [B,num_seasons] (True = slot missing, padded, dropped or entirely nodata)."""
        B, S, C, H, W = x.shape
        slots = x.new_zeros(B, self.num_seasons, C, H, W)
        pad_mask = torch.ones(B, self.num_seasons, dtype=torch.bool, device=x.device)
        has_data = valid.flatten(2).any(dim=2)  # [B, S]
        b_idx = torch.arange(B, device=x.device)
        for s in range(S):
            m = season_mask[:, s]
            if m.any():
                slots[b_idx[m], season_ids[m, s]] = x[m, s]
                pad_mask[b_idx[m], season_ids[m, s]] = ~has_data[m, s]
        # a tile with no usable season at all: unmask everything rather than produce NaNs (all-masked attention)
        pad_mask[pad_mask.all(dim=1)] = False
        return slots, pad_mask

    def _pool(self, z: Tensor, valid: Tensor, season_ids: Tensor) -> Tensor:
        """Pool z [B,S,D,h,w] over the valid seasons (valid [B,S,h,w]) -> [B,D,h,w]."""
        v = valid.unsqueeze(2)
        any_valid = v.any(dim=1)
        if self.pooling == "mean":
            return (z * v).sum(dim=1) / v.sum(dim=1).clamp(min=1)
        if self.pooling == "max":
            pooled = z.masked_fill(~v, float("-inf")).amax(dim=1)
            return torch.where(any_valid, pooled, torch.zeros_like(pooled))
        B, S, D, h, w = z.shape
        scores = self.attn_score(z.flatten(0, 1)).view(B, S, h, w)
        scores = scores + self.attn_season_bias[season_ids][:, :, None, None]
        scores = scores.masked_fill(~valid, float("-inf"))
        scores = torch.where(any_valid, scores, torch.zeros_like(scores))
        weights = scores.softmax(dim=1) * valid
        return (z * weights.unsqueeze(2)).sum(dim=1)

    def _late_fusion(self, x: Tensor, valid: Tensor, season_mask: Tensor, season_ids: Tensor) -> Tensor:
        B, S, C, H, W = x.shape
        # only forward real (non-padded, non-dropped) seasons through the shared network
        x_valid = x[season_mask]
        if self.fusion_level == "features":
            dec = self.model.decoder(*self.model.encoder(x_valid))  # [N, D, Hf, Wf]
            out = dec.new_zeros(B, S, *dec.shape[1:])
            out[season_mask] = dec
            valid = F.adaptive_max_pool2d(valid.float(), dec.shape[-2:]) > 0
            return self.model.segmentation_head(self._pool(out, valid, season_ids))
        logits = self.model(x_valid)  # [N, K, H, W]
        out = logits.new_zeros(B, S, *logits.shape[1:])
        out[season_mask] = logits
        return self._pool(out, valid, season_ids)

    def forward_fused(self, x: Tensor, season_mask: Tensor, season_ids: Tensor) -> Tensor:
        """x [B,S,C,H,W] -> fused logits [B,K,H,W]."""
        # pixel validity: real season and not nodata (all-zero bands), as in SegmentationModule.test_step
        valid = ~(x == 0).all(dim=2) & season_mask[:, :, None, None]
        if self.fusion == "early":
            return self._early_fusion(x, valid, season_mask, season_ids)
        if self.fusion == "utae":
            # a real season whose frame is entirely nodata carries no information: mask it too
            pad_mask = ~valid.flatten(2).any(dim=2)
            return self.model(x, self.season_doy[season_ids], pad_mask)
        if self.fusion == "temporal":
            slots, pad_mask = self._to_slots(x, valid, season_mask, season_ids)
            return self.model(slots, self.season_doy.expand(x.shape[0], -1), pad_mask)
        return self._late_fusion(x, valid, season_mask, season_ids)

    def configure_optimizers(self) -> Any:
        optimizer = AdamW(self.parameters(), lr=self.lr, weight_decay=1e-4)
        if self.warmup_steps <= 0:
            return optimizer
        warmup = LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / self.warmup_steps))
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": warmup, "interval": "step"}}

    # ------------------------------------------------------------------ steps

    def _shared_step(self, batch: Any, stage: str) -> Tensor:
        x, y, season_mask, season_ids = self._as_multi_temporal(batch)
        if stage == "train":
            season_mask = self._drop_seasons(season_mask)
        decode_out = self.forward_fused(x, season_mask, season_ids)
        loss = self.criterion_decode(decode_out, y)

        macro = getattr(self, f"{stage}_macro_metrics")
        classwise = getattr(self, f"{stage}_classwise_metrics")
        if stage == "train":
            self.log("train_loss", loss, on_step=True, prog_bar=True)
        else:
            self.log(f"{stage}_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        for metric_name, metric in macro.items():
            metric(decode_out, y)
            self.log(metric_name, metric, on_epoch=True, prog_bar=True)
        for metric in classwise.values():
            metric(decode_out, y)
        return loss

    def training_step(self, batch: Any, batch_idx: int):
        return self._shared_step(batch, "train")

    def validation_step(self, batch: Any, batch_idx: int):
        return self._shared_step(batch, "val")

    def test_step(self, batch: Any, batch_idx: int):
        return self._shared_step(batch, "test")

    def predict_step(self, batch: Any, batch_idx: int) -> Any:
        x = batch["image"]
        if x.dim() == 4:
            x, season_ids = x.unsqueeze(1), batch["season_id"].view(1, 1)
        else:
            season_ids = batch["season_ids"]
        _, S, C, H, W = x.shape
        season_mask = torch.ones(1, S, dtype=torch.bool, device=x.device)

        def callback(tiles: Tensor) -> Tensor:
            b = tiles.shape[0]
            tiles = tiles.view(b, S, C, *tiles.shape[-2:])
            return self.forward_fused(tiles, season_mask.expand(b, -1), season_ids.expand(b, -1))

        # the tiler works on [channels, H, W]: flatten seasons into channels and unflatten in the callback
        full_pred = self.tiler(x[0].flatten(0, 1), callback=callback)
        batch["pred"] = torch.argmax(full_pred, dim=0).unsqueeze(0)
        return batch
