"""TSViT (Tarasiou, Chavez & Zafeiriou, "ViTs for SITS: Vision Transformers for Satellite Image Time Series",
CVPR 2023), ported from https://github.com/michaeltrs/DeepSatModels (models/TSViT/TSViTdense.py, class TSViT, and
models/TSViT/module.py; Apache License 2.0).

Architecture, layers and initialisation follow the reference: per-patch temporal transformer with one learned
temporal token per class and a one-hot(day of year) -> Linear temporal position encoding, then a per-class
spatial transformer with a learned spatial position embedding, and a per-patch linear head to patch_size**2 pixels.
Differences:
  - forward(x [B, T, C, H, W], batch_positions [B, T] (day of year, 0..365), pad_mask [B, T] (True = padded))
    instead of a channel-last tensor with the time feature appended as the last channel.
  - pad_mask is a key-padding mask in the temporal attention (the reference has none), so padded / missing
    seasons are ignored. The class tokens are never masked.
  - the spatial position embedding is learned for a fixed img_res x img_res input, as in the reference, which was
    trained on 24 x 24 crops of the PASTIS tiles. Larger inputs are split into non-overlapping img_res windows
    (zero-padded to a multiple of img_res), processed independently, and stitched back.
  - attention uses F.scaled_dot_product_attention (same maths as the reference einsum / softmax).
  - optional gradient checkpointing per transformer layer (grad_checkpointing=True), to fit the long temporal
    sequences (one per patch) of a 512 x 512 tile in memory.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


def window_partition(x: Tensor, size: int) -> tuple[Tensor, tuple[int, int, int, int]]:
    """[B, T, C, H, W] -> [B * nh * nw, T, C, size, size], zero-padding H, W up to a multiple of size."""
    B, T, C, H, W = x.shape
    ph, pw = (-H) % size, (-W) % size
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph))
    nh, nw = (H + ph) // size, (W + pw) // size
    x = x.view(B, T, C, nh, size, nw, size).permute(0, 3, 5, 1, 2, 4, 6)
    return x.reshape(B * nh * nw, T, C, size, size), (nh, nw, H, W)


def window_merge(y: Tensor, B: int, grid: tuple[int, int, int, int], scale: int = 1) -> Tensor:
    """Inverse of window_partition for per-window maps y [B * nh * nw, D, h, w] -> [B, D, H // scale, W // scale].

    scale is the input pixels per output pixel (1 for logits, the patch size for patch features)."""
    nh, nw, H, W = grid
    _, D, h, w = y.shape
    y = y.view(B, nh, nw, D, h, w).permute(0, 3, 1, 4, 2, 5).reshape(B, D, nh * h, nw * w)
    return y[:, :, : H // scale, : W // scale]


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, dim), nn.Dropout(dropout)
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout)) if project_out else nn.Identity()

    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        b, n, _ = x.shape
        q, k, v = (t.view(b, n, self.heads, -1).transpose(1, 2) for t in self.to_qkv(x).chunk(3, dim=-1))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)  # scale = dim_head ** -0.5
        return self.to_out(out.transpose(1, 2).reshape(b, n, -1))


class PreNorm(nn.Module):
    def __init__(self, dim: int, fn: nn.Module):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x: Tensor, **kwargs) -> Tensor:
        return self.fn(self.norm(x), **kwargs)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.0, grad_checkpointing: bool = False):
        super().__init__()
        self.grad_checkpointing = grad_checkpointing
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                        PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout)),
                    ]
                )
                for _ in range(depth)
            ]
        )

    @staticmethod
    def _layer(attn: nn.Module, ff: nn.Module, x: Tensor, attn_mask: Tensor | None) -> Tensor:
        x = attn(x, attn_mask=attn_mask) + x
        return ff(x) + x

    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        for attn, ff in self.layers:
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(self._layer, attn, ff, x, attn_mask, use_reentrant=False)
            else:
                x = self._layer(attn, ff, x, attn_mask)
        return self.norm(x)


class TSViT(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        img_res: int = 64,
        patch_size: int = 4,
        dim: int = 128,
        temporal_depth: int = 4,
        spatial_depth: int = 4,
        heads: int = 4,
        dim_head: int = 32,
        scale_dim: int = 4,
        dropout: float = 0.0,
        emb_dropout: float = 0.0,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        assert img_res % patch_size == 0, "img_res must be divisible by patch_size"
        self.img_res = img_res
        self.patch_size = patch_size
        self.num_patches_1d = img_res // patch_size
        self.num_classes = num_classes
        self.dim = dim
        num_patches = self.num_patches_1d**2
        self.to_patch_embedding = nn.Linear(input_dim * patch_size**2, dim)
        self.to_temporal_embedding_input = nn.Linear(366, dim)
        self.temporal_token = nn.Parameter(torch.randn(1, num_classes, dim))
        self.temporal_transformer = Transformer(
            dim, temporal_depth, heads, dim_head, dim * scale_dim, dropout, grad_checkpointing
        )
        self.space_pos_embedding = nn.Parameter(torch.randn(1, num_patches, dim))
        self.space_transformer = Transformer(
            dim, spatial_depth, heads, dim_head, dim * scale_dim, dropout, grad_checkpointing
        )
        self.dropout = nn.Dropout(emb_dropout)
        self.mlp_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, patch_size**2))

    def _forward_window(self, x: Tensor, doy: Tensor, pad_mask: Tensor) -> Tensor:
        """x [b, T, C, r, r] (r = img_res) -> logits [b, K, r, r]."""
        b, T, C, r, _ = x.shape
        p, n1, K = self.patch_size, self.num_patches_1d, self.num_classes
        N = n1 * n1
        # 'b t c (h p1) (w p2) -> (b h w) t (p1 p2 c)'
        x = x.view(b, T, C, n1, p, n1, p).permute(0, 3, 5, 1, 4, 6, 2).reshape(b * N, T, p * p * C)
        x = self.to_patch_embedding(x).view(b, N, T, self.dim)
        xt = F.one_hot(doy.long().clamp(0, 365), num_classes=366).to(x.dtype)
        x = x + self.to_temporal_embedding_input(xt).unsqueeze(1)  # [b, 1, T, dim]
        x = x.reshape(b * N, T, self.dim)
        x = torch.cat([self.temporal_token.expand(b * N, -1, -1), x], dim=1)
        attn_mask = None
        if pad_mask.any():
            keep = torch.cat([pad_mask.new_ones(b, K), ~pad_mask], dim=1)  # True = attend
            attn_mask = keep.repeat_interleave(N, dim=0)[:, None, None, :]
        x = self.temporal_transformer(x, attn_mask)[:, :K]
        x = x.reshape(b, N, K, self.dim).permute(0, 2, 1, 3).reshape(b * K, N, self.dim)
        x = self.dropout(x + self.space_pos_embedding)
        x = self.space_transformer(x)
        x = self.mlp_head(x).view(b, K, n1, n1, p, p)  # 'b c (h1 w1) (p1 p2) -> b c (h1 p1) (w1 p2)'
        return x.permute(0, 1, 2, 4, 3, 5).reshape(b, K, r, r)

    def forward(self, x: Tensor, batch_positions: Tensor, pad_mask: Tensor) -> Tensor:
        """x [B, T, C, H, W], batch_positions [B, T] (day of year), pad_mask [B, T] (True = padded)."""
        B = x.shape[0]
        windows, grid = window_partition(x, self.img_res)
        nw = windows.shape[0] // B
        doy = batch_positions.repeat_interleave(nw, dim=0)
        pad = pad_mask.repeat_interleave(nw, dim=0)
        return window_merge(self._forward_window(windows, doy, pad), B, grid)


def build_tsvit(cfg: dict) -> TSViT:
    return TSViT(
        input_dim=cfg["backbone"]["in_channels"],
        num_classes=cfg["decode_head"]["num_classes"],
        **cfg.get("tsvit", {}),
    )
