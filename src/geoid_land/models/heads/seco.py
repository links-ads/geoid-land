"""Seasonal Contrastive (SeCo) decode head.

Dense (per-pixel) adaptation of the MoCo v2 objective from
ServiceNow/seasonal-contrast (https://github.com/ServiceNow/seasonal-contrast),
which trains on whole-image embeddings of the same location at two dates. Here
the same mechanism — a momentum-updated key encoder plus a FIFO negative queue,
optimised with a single-positive InfoNCE loss — is applied to per-pixel decoder
features so it can run as an auxiliary loss alongside supervised segmentation.

Since segmentation and contrastive losses share one backbone/decoder forward
pass (no separate query/key backbones), only the lightweight projection head is
momentum-updated; the backbone itself is the same one being trained end-to-end
by the segmentation loss.

Two pairing modes, chosen via ``pairing_mode``:
    "location": paper-faithful — positive = same spatial pixel across two
        seasons of the same tile, no label information used.
    "class":    positive additionally requires the pixel to keep the same GT
        class in both seasons; negatives drawn from the queue exclude that
        class.

Typical usage in a training step, on top of the shared decoder features::

    enc_features = model.encoder(x_flat)             # x_flat: [B*S, C, H, W]
    dec_feats = model.decoder(*enc_features)          # [B*S, D, Hf, Wf]
    logits = model.segmentation_head(dec_feats)        # [B*S, K, H, W]

    seg_loss = criterion(logits, y_flat)
    contrastive_loss = seco_head(dec_feats.view(B, S, D, Hf, Wf), y, season_mask)

    total_loss = seg_loss + lambda_contrastive * contrastive_loss
"""

import itertools
import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)


class ProjectionHead(nn.Module):
    """Two-layer MLP projection head (Linear -> ReLU -> Linear)."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SeCoHead(nn.Module):
    """Seasonal Contrastive decode head: MoCo v2 style InfoNCE over decoder features.

    Args:
        in_dim: Channel dimension of the decoder output (e.g. 256 for UPerNet).
        projection_dim: Output dimension of the MLP projection head (default 128).
        hidden_dim: Hidden dimension of the projection MLP. Defaults to ``in_dim``.
        temperature: InfoNCE temperature (default 0.07).
        n_pixels: Max pixels sampled per season-pair (per class, in "class" mode)
            for the loss (default 256).
        use_projection: Whether to project decoder features before the loss
            (default True). When False, the queue stores raw decoder features.
        queue_size: Capacity of the FIFO negative queue (default 4096).
        momentum: EMA coefficient for the momentum-updated key head ``proj_k``
            (default 0.999, as in MoCo v2).
        pairing_mode: "location" (paper-faithful, label-free) or "class"
            (positives/negatives additionally constrained by GT class).
            Default "class".
    """

    def __init__(
        self,
        in_dim: int,
        projection_dim: int = 128,
        hidden_dim: Optional[int] = None,
        temperature: float = 0.07,
        n_pixels: int = 256,
        use_projection: bool = True,
        queue_size: int = 4096,
        momentum: float = 0.999,
        pairing_mode: str = "class",
    ):
        super().__init__()
        assert pairing_mode in ("location", "class"), f"Unknown pairing_mode: {pairing_mode!r}"
        self.use_projection = use_projection
        self.temperature = temperature
        self.n_pixels = n_pixels
        self.momentum = momentum
        self.pairing_mode = pairing_mode
        self.queue_size = queue_size

        if use_projection:
            self.proj_q = ProjectionHead(in_dim, hidden_dim or in_dim, projection_dim)
            self.proj_k = ProjectionHead(in_dim, hidden_dim or in_dim, projection_dim)
            self.proj_k.load_state_dict(self.proj_q.state_dict())
            for p in self.proj_k.parameters():
                p.requires_grad_(False)
            feat_dim = projection_dim
        else:
            self.proj_q = None
            self.proj_k = None
            feat_dim = in_dim

        # FIFO negative queue (MoCo v2): decouples the negative pool size from
        # the mini-batch size, important here since batch_size_train is often 1.
        self.register_buffer("queue", F.normalize(torch.randn(queue_size, feat_dim), dim=1))
        self.register_buffer("queue_labels", torch.full((queue_size,), -1, dtype=torch.long))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    # ------------------------------------------------------------------
    # Momentum encoder / queue bookkeeping
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _momentum_update(self) -> None:
        for pq, pk in zip(self.proj_q.parameters(), self.proj_k.parameters()):
            pk.data.mul_(self.momentum).add_(pq.data, alpha=1.0 - self.momentum)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys: torch.Tensor, labels: torch.Tensor) -> None:
        keys = keys.detach()
        batch_size = keys.shape[0]
        if batch_size > self.queue_size:
            # Keep only the most recent entries if a single step overflows the queue.
            keys = keys[-self.queue_size:]
            labels = labels[-self.queue_size:]
            batch_size = self.queue_size

        ptr = int(self.queue_ptr.item())
        end = ptr + batch_size
        if end <= self.queue_size:
            self.queue[ptr:end] = keys
            self.queue_labels[ptr:end] = labels
        else:
            first = self.queue_size - ptr
            self.queue[ptr:] = keys[:first]
            self.queue_labels[ptr:] = labels[:first]
            rest = batch_size - first
            self.queue[:rest] = keys[first:]
            self.queue_labels[:rest] = labels[first:]
        self.queue_ptr[0] = end % self.queue_size

    def _subsample(self, idx: torch.Tensor) -> torch.Tensor:
        if len(idx) > self.n_pixels:
            perm = torch.randperm(len(idx), device=idx.device)[: self.n_pixels]
            idx = idx[perm]
        return idx

    def _infonce(self, anchors: torch.Tensor, positives: torch.Tensor, negatives: torch.Tensor) -> torch.Tensor:
        """Single-positive InfoNCE: cross-entropy with the positive at index 0."""
        pos_sim = (anchors * positives).sum(-1, keepdim=True) / self.temperature  # [N, 1]
        neg_sim = anchors @ negatives.T / self.temperature  # [N, M]
        logits = torch.cat([pos_sim, neg_sim], dim=1)
        labels = torch.zeros(len(anchors), dtype=torch.long, device=anchors.device)
        return F.cross_entropy(logits, labels)

    def _project(self, feats: torch.Tensor, proj: Optional[nn.Module]) -> torch.Tensor:
        """[B, S, D, Hf, Wf] -> L2-normalised [B, S, D', Hf, Wf]."""
        B, S, D, Hf, Wf = feats.shape
        if proj is not None:
            # Move channels last before flattening — feats is [B,S,D,Hf,Wf], so a
            # bare .view(B*S*Hf*Wf, D) would reinterpret raw memory instead of
            # gathering per-pixel channel vectors.
            f = feats.permute(0, 1, 3, 4, 2).reshape(B * S * Hf * Wf, D)
            f = proj(f)
            feats = f.view(B, S, Hf, Wf, -1).permute(0, 1, 4, 2, 3)
        return F.normalize(feats, dim=2, eps=1e-6)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        feats: torch.Tensor,  # [B, S, D, Hf, Wf] raw decoder features
        masks: torch.Tensor,  # [B, S, H, W] int64, 255 = ignore
        season_mask: torch.Tensor,  # [B, S] bool, True = valid (non-padded) season
    ) -> Optional[torch.Tensor]:
        """Returns None if the batch has no usable season/class pairs at all."""
        B, S, _, Hf, Wf = feats.shape
        _, _, H, W = masks.shape

        if H != Hf or W != Wf:
            masks_down = (
                F.interpolate(masks.float().view(B * S, 1, H, W), size=(Hf, Wf), mode="nearest")
                .long()
                .squeeze(1)
                .view(B, S, Hf, Wf)
            )
        else:
            masks_down = masks

        query_feats = self._project(feats, self.proj_q)

        with torch.no_grad():
            if self.training and self.proj_q is not None:
                self._momentum_update()
            key_feats = self._project(feats.detach(), self.proj_k)

        feat_dim = query_feats.shape[2]
        loss_vals: list[torch.Tensor] = []
        enqueue_feats: list[torch.Tensor] = []
        enqueue_labels: list[torch.Tensor] = []

        for b in range(B):
            valid_seasons = season_mask[b].nonzero(as_tuple=True)[0].tolist()
            if len(valid_seasons) < 2:
                continue

            if self.pairing_mode == "location":
                # Clone: self.queue is mutated in-place by _dequeue_and_enqueue
                # below, which would otherwise invalidate the autograd graph's
                # saved version of this tensor before backward() runs.
                negatives = self.queue.clone()
                for s_i, s_j in itertools.combinations(valid_seasons, 2):
                    mask_i = masks_down[b, s_i].view(-1)
                    mask_j = masks_down[b, s_j].view(-1)
                    idx = self._subsample(((mask_i != 255) & (mask_j != 255)).nonzero(as_tuple=True)[0])
                    if len(idx) == 0:
                        continue
                    anchor = query_feats[b, s_i].view(feat_dim, -1)[:, idx].T
                    positive = key_feats[b, s_j].view(feat_dim, -1)[:, idx].T
                    loss_vals.append(self._infonce(anchor, positive, negatives))
                    enqueue_feats.append(positive)
                    enqueue_labels.append(mask_j[idx])
            else:
                classes_per_season = {
                    s: {c.item() for c in masks_down[b, s].unique() if c.item() != 255} for s in valid_seasons
                }
                all_classes = set().union(*classes_per_season.values()) if classes_per_season else set()
                for c in all_classes:
                    seasons_with_c = [s for s in valid_seasons if c in classes_per_season[s]]
                    if len(seasons_with_c) < 2:
                        continue
                    negatives = self.queue[self.queue_labels != c]
                    if negatives.shape[0] == 0:
                        continue
                    for s_i, s_j in itertools.combinations(seasons_with_c, 2):
                        mask_i = masks_down[b, s_i].view(-1)
                        mask_j = masks_down[b, s_j].view(-1)
                        idx = self._subsample(((mask_i == c) & (mask_j == c)).nonzero(as_tuple=True)[0])
                        if len(idx) == 0:
                            continue
                        anchor = query_feats[b, s_i].view(feat_dim, -1)[:, idx].T
                        positive = key_feats[b, s_j].view(feat_dim, -1)[:, idx].T
                        loss_vals.append(self._infonce(anchor, positive, negatives))
                        enqueue_feats.append(positive)
                        enqueue_labels.append(torch.full((len(idx),), c, dtype=torch.long, device=feats.device))

        if not loss_vals:
            # No overlapping season/class pairs anywhere in this batch (e.g. a tile with
            # only one valid season this crop). Return None rather than a zero tensor:
            # a fresh zero has no grad_fn, and using it as the whole loss (pretrain
            # phase) would crash backward() with "does not require grad".
            log.warning("SeCo: no valid season pairs in batch — skipping contrastive loss this step.")
            return None

        loss = torch.stack(loss_vals).mean()

        if self.training and enqueue_feats:
            self._dequeue_and_enqueue(torch.cat(enqueue_feats, dim=0), torch.cat(enqueue_labels, dim=0))

        return loss
