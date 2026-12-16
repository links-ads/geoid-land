"""Multi-temporal remote-sensing foundation models for segmentation: Prithvi-EO-2.0 and Galileo.

Both take the same input as U-TAE / TSViT (built by MultiTemporalModule with fusion='temporal'):
    forward(x [B, T, C, H, W], batch_positions [B, T] (day of year), pad_mask [B, T] (True = padded))
with x the reflectance as delivered by the dataset (L2A / 10000, clipped to [0, 1]) and the channel order given
by `band_names` (Sentinel-2 band names, e.g. "B04"). Each wrapper rescales to the units and normalisation of its
pretraining. Padded / missing seasons are excluded from attention (their tokens are never attended to) and from
the temporal pooling, so a single-date input sees only that date.

The encoder features are pooled over the valid dates (masked mean of the per-date tokens), turned into a 4-level
pyramid at strides 4/8/16/32 with a ViTDet-style simple feature pyramid, and decoded by the SMP UPerNet decoder
+ 1x1 segmentation head (the same decoder as the UPerNet baselines). The neck and the UPerNet decoder are stored
together as `decoder`, so SegmentationModule's BN->GN replacement applies.

Prithvi-EO-2.0 (Szwarcman et al., 2024; terratorch.models.backbones.prithvi_vit): a ViT over 3D (1 x 16 x 16)
    patches of a 4-frame HLS time series, with year / day-of-year encodings in the "-TL" variants. Runs on the whole
    tile with num_frames = number of season slots. The 6 HLS bands are loaded from the checkpoint, the other S2
    bands get a freshly initialised patch-embedding slice (terratorch's select_patch_embed_weights).
Galileo (Tseng et al., ICML 2025; geoid_land.models.galileo_single_file): a ViT over (patch, date, band-group) tokens of
    S1 / S2 / NDVI and other modalities. Only the S2 groups and NDVI are given; all other modalities are masked.
    The token count grows with H * W * T * groups, so the tile is encoded in non-overlapping windows that are
    stitched back before the decoder (which sees the whole tile).
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from segmentation_models_pytorch.base import SegmentationHead
from segmentation_models_pytorch.decoders.upernet.decoder import UPerNetDecoder
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from geoid_land.models import galileo_single_file as galileo
from geoid_land.models.tsvit import window_merge, window_partition

# Default channel order of the fuel datasets: bands=[3, 2, 1, 4, ..., 10] of the s2l2a rasters, which are written
# as B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12 (band order of the GEOID-Land rasters).
DEFAULT_BANDS = ("B04", "B03", "B02", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
REFLECTANCE_SCALE = 10000.0  # the dataset divides L2A digital numbers by 10000

# Galileo pretraining statistics of its S2 bands (github.com/nasaharvest/galileo, config/normalization.json, key
# "13"). Galileo normalises with shift = mean - 2 std, div = 4 std (src/data/dataset.py, Normalizer).
GALILEO_S2_MEAN = {
    "B02": 1395.3408730676722, "B03": 1338.4026921784578, "B04": 1343.09883810357, "B05": 1543.8607982512297,
    "B06": 2186.2022069512263, "B07": 2525.0932853316694, "B08": 2410.3377187373408, "B8A": 2750.2854646886753,
    "B11": 2234.911100061487, "B12": 1474.5311266077113,
}
GALILEO_S2_STD = {
    "B02": 917.7041440370853, "B03": 913.2988423581528, "B04": 1092.678723527555, "B05": 1047.2206083460424,
    "B06": 1048.0101611156767, "B07": 1143.6903026819996, "B08": 1098.979177731649, "B8A": 1204.472755085893,
    "B11": 1145.9774063078878, "B12": 980.2429840007796,
}
# Prithvi-EO-2.0 pretraining statistics of its 6 HLS bands (terratorch PRITHVI_V2_MEAN / _STD). The S2 bands HLS
# does not use in Prithvi (red edge, broad NIR) fall back to the Galileo S2 statistics above.
PRITHVI_MEAN = {"B02": 1087.0, "B03": 1342.0, "B04": 1433.0, "B8A": 2734.0, "B11": 1958.0, "B12": 1363.0}
PRITHVI_STD = {"B02": 2248.0, "B03": 2179.0, "B04": 2178.0, "B8A": 1850.0, "B11": 1242.0, "B12": 1049.0}
S2_TO_HLS = {
    "B02": "BLUE", "B03": "GREEN", "B04": "RED", "B05": "RED_EDGE_1", "B06": "RED_EDGE_2", "B07": "RED_EDGE_3",
    "B08": "NIR_BROAD", "B8A": "NIR_NARROW", "B11": "SWIR_1", "B12": "SWIR_2",
}
# first day of year of each month (non-leap), to turn a day of year into Galileo's month index (0..11)
MONTH_START_DOY = (1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335)


def _depth_indices(depth: int, n: int = 4) -> list[int]:
    """n evenly spaced block indices ending at the last block, e.g. 24 -> [5, 11, 17, 23]."""
    return [depth * (i + 1) // n - 1 for i in range(n)]


def _masked_time_mean(z: Tensor, valid: Tensor) -> Tensor:
    """z [B, T, ...], valid [B, T] -> mean over the valid dates [B, ...]."""
    v = valid.to(z.dtype).view(*valid.shape, *([1] * (z.dim() - 2)))
    return (z * v).sum(dim=1) / v.sum(dim=1).clamp(min=1)


class SimplePyramid(nn.Module):
    """ViTDet simple feature pyramid: 4 maps at a single stride -> maps at strides (4, 8, 16, 32)."""

    def __init__(self, dim: int, in_stride: int, out_strides=(4, 8, 16, 32)):
        super().__init__()

        def gn(c):
            return nn.GroupNorm(min(32, c), c)

        self.stages = nn.ModuleList()
        self.out_channels = []
        for s in out_strides:
            if s * 4 == in_stride:
                stage = nn.Sequential(
                    nn.ConvTranspose2d(dim, dim // 2, 2, stride=2), gn(dim // 2), nn.GELU(),
                    nn.ConvTranspose2d(dim // 2, dim // 4, 2, stride=2),
                )
                ch = dim // 4
            elif s * 2 == in_stride:
                stage, ch = nn.ConvTranspose2d(dim, dim // 2, 2, stride=2), dim // 2
            elif s == in_stride:
                stage, ch = nn.Identity(), dim
            elif s > in_stride and s % in_stride == 0:
                stage, ch = nn.MaxPool2d(s // in_stride), dim
            else:
                raise ValueError(f"unsupported strides: input {in_stride}, output {s}")
            self.stages.append(stage)
            self.out_channels.append(ch)

    def forward(self, features: list[Tensor]) -> list[Tensor]:
        return [stage(f) for stage, f in zip(self.stages, features)]


class PyramidUPerNetDecoder(nn.Module):
    """SimplePyramid + SMP UPerNet decoder: 4 single-stride maps -> decoder features at stride 4."""

    def __init__(self, dim: int, in_stride: int, pyramid_channels: int = 256, segmentation_channels: int = 64):
        super().__init__()
        self.neck = SimplePyramid(dim, in_stride)
        # SMP's decoder expects [input-resolution placeholder, stride 4, 8, 16, 32]; it only reads the
        # placeholder's spatial size (output = 1/4 of it). Its last FPN stage (for the placeholder) stays unused.
        self.upernet = UPerNetDecoder(
            encoder_channels=[1, *self.neck.out_channels],
            encoder_depth=4,
            pyramid_channels=pyramid_channels,
            segmentation_channels=segmentation_channels,
        )

    def forward(self, features: list[Tensor], out_size: tuple[int, int]) -> Tensor:
        pyramid = self.neck(features)
        placeholder = pyramid[0].new_empty(pyramid[0].shape[0], 0, *out_size)
        return self.upernet(placeholder, *pyramid)


class _TemporalSegBase(nn.Module):
    def __init__(self, num_classes: int, dim: int, stride: int, pyramid_channels: int, segmentation_channels: int):
        super().__init__()
        self.decoder = PyramidUPerNetDecoder(dim, stride, pyramid_channels, segmentation_channels)
        self.segmentation_head = SegmentationHead(segmentation_channels, num_classes, kernel_size=1, upsampling=4)

    def _decode(self, features: list[Tensor], size: tuple[int, int]) -> Tensor:
        out = self.segmentation_head(self.decoder(features, size))
        if out.shape[-2:] != size:
            out = F.interpolate(out, size=size, mode="bilinear", align_corners=False)
        return out


class PrithviSeg(_TemporalSegBase):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        variant: str = "prithvi_eo_v2_300_tl",
        ckpt_path: str | None = None,
        pretrained: bool = True,
        num_frames: int = 4,
        img_size: int = 512,
        year: int = 2018,
        band_names=DEFAULT_BANDS,
        out_indices: list[int] | None = None,
        drop_path: float = 0.0,
        grad_checkpointing: bool = False,
        pyramid_channels: int = 256,
        segmentation_channels: int = 64,
    ):
        from terratorch.datasets import HLSBands
        from terratorch.models.backbones import prithvi_vit

        assert len(band_names) == input_dim, f"{len(band_names)} band names for {input_dim} input channels"
        encoder = getattr(prithvi_vit, variant)(
            pretrained=pretrained,
            ckpt_path=ckpt_path,
            bands=[HLSBands[S2_TO_HLS[b]] for b in band_names],
            num_frames=num_frames,
            img_size=img_size,
            drop_path=drop_path,
        )
        dim = encoder.embed_dim
        super().__init__(num_classes, dim, encoder.patch_embed.patch_size[1], pyramid_channels, segmentation_channels)
        self.encoder = encoder
        self.num_frames = num_frames
        self.year = year
        self.grad_checkpointing = grad_checkpointing
        self.out_indices = out_indices or _depth_indices(len(encoder.blocks))
        mean = [PRITHVI_MEAN.get(b, GALILEO_S2_MEAN[b]) for b in band_names]
        std = [PRITHVI_STD.get(b, GALILEO_S2_STD[b]) for b in band_names]
        self.register_buffer("mean", torch.tensor(mean).view(1, 1, -1, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 1, -1, 1, 1), persistent=False)

    def _encode(self, x: Tensor, temporal_coords: Tensor, pad_mask: Tensor) -> list[Tensor]:
        """Re-implements PrithviViT.forward_features with a key-padding mask on the padded frames.

        x [B, C, T, H, W] -> list of [B, 1 + T * h * w, D] token maps at out_indices (the last one normalised)."""
        enc = self.encoder
        B, _, T = x.shape[:3]
        sample_shape = x.shape[-3:]
        x = enc.patch_embed(x)
        pos_embed = enc.interpolate_pos_encoding(sample_shape)
        x = x + pos_embed[:, 1:, :]
        if enc.temporal_encoding:
            x = x + enc.temporal_embed_enc(temporal_coords, x.shape[1] // T)
        cls_tokens = (enc.cls_token + pos_embed[:, :1, :]).expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        attn_mask = None
        if pad_mask.any():
            tokens_per_frame = (x.shape[1] - 1) // T
            keep = torch.cat([pad_mask.new_ones(B, 1), (~pad_mask).repeat_interleave(tokens_per_frame, dim=1)], 1)
            attn_mask = keep[:, None, None, :]
        out = []
        for idx, block in enumerate(enc.blocks):
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, attn_mask, use_reentrant=False)
            else:
                x = block(x, attn_mask=attn_mask)
            if idx in self.out_indices:
                out.append(enc.norm(x) if idx == len(enc.blocks) - 1 else x)
        return out

    def forward(self, x: Tensor, batch_positions: Tensor, pad_mask: Tensor) -> Tensor:
        B, T, C, H, W = x.shape
        assert T == self.num_frames, f"Prithvi was built for {self.num_frames} frames, got {T}"
        nodata = (x == 0).all(dim=2, keepdim=True)
        x = ((x * REFLECTANCE_SCALE - self.mean) / self.std).masked_fill(nodata, 0.0)
        x = x.masked_fill(pad_mask[:, :, None, None, None], 0.0)
        temporal_coords = torch.stack([torch.full_like(batch_positions, self.year), batch_positions], dim=-1).float()
        tokens = self._encode(x.transpose(1, 2), temporal_coords, pad_mask)
        p = self.encoder.patch_embed.patch_size[1]
        h, w = H // p, W // p
        valid = ~pad_mask
        features = [
            _masked_time_mean(t[:, 1:].reshape(B, T, h, w, -1), valid).permute(0, 3, 1, 2).contiguous() for t in tokens
        ]
        return self._decode(features, (H, W))


class GalileoSeg(_TemporalSegBase):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        weights: str = "pretrained/galileo/base",
        pretrained: bool = True,
        patch_size: int = 8,
        window: int = 128,
        band_names=DEFAULT_BANDS,
        out_indices: list[int] | None = None,
        drop_path: float | None = None,
        grad_checkpointing: bool = False,
        pyramid_channels: int = 256,
        segmentation_channels: int = 64,
    ):
        import json

        assert len(band_names) == input_dim, f"{len(band_names)} band names for {input_dim} input channels"
        assert window % patch_size == 0, "window must be divisible by patch_size"
        folder = Path(weights)
        if pretrained:
            encoder = galileo.Encoder.load_from_folder(folder, device=torch.device("cpu"))
        else:
            with (folder / galileo.CONFIG_FILENAME).open() as f:
                encoder = galileo.Encoder(**json.load(f)["model"]["encoder"])
        if drop_path is not None:
            for blk in encoder.blocks:
                blk.drop_path = galileo.DropPath(drop_path) if drop_path > 0 else nn.Identity()
        super().__init__(num_classes, encoder.embedding_size, patch_size, pyramid_channels, segmentation_channels)
        self.encoder = encoder
        self.patch_size = patch_size
        self.window = window
        self.grad_checkpointing = grad_checkpointing
        self.out_indices = out_indices or _depth_indices(len(encoder.blocks))

        # input channel -> position in Galileo's SPACE_TIME_BANDS (S1 VV, VH, S2 B2..B12, NDVI)
        s2_names = [b.replace("B0", "B") for b in band_names]  # "B02" -> "B2", "B8A" stays
        self.register_buffer(
            "st_index", torch.tensor([galileo.SPACE_TIME_BANDS.index(b) for b in s2_names]), persistent=False
        )
        shift = [GALILEO_S2_MEAN[b] - 2 * GALILEO_S2_STD[b] for b in band_names]
        div = [4 * GALILEO_S2_STD[b] for b in band_names]
        self.register_buffer("shift", torch.tensor(shift), persistent=False)
        self.register_buffer("div", torch.tensor(div), persistent=False)
        self.red = list(band_names).index("B04")
        self.nir = list(band_names).index("B08")
        groups = list(galileo.SPACE_TIME_BANDS_GROUPS_IDX)
        self.register_buffer(
            "visible_groups", torch.tensor([g != "S1" for g in groups]), persistent=False
        )  # S2 groups + NDVI
        self.register_buffer("month_start", torch.tensor(MONTH_START_DOY, dtype=torch.float), persistent=False)

    def _inputs(self, x: Tensor, doy: Tensor, pad_mask: Tensor):
        """x [b, T, C, r, r] reflectance -> Galileo (s_t_x, sp_x, t_x, st_x, masks..., months)."""
        g = galileo
        b, T, C, r, _ = x.shape
        raw = x * REFLECTANCE_SCALE
        nodata = (x == 0).all(dim=2)  # [b, T, r, r]
        s2 = ((raw - self.shift.view(1, 1, -1, 1, 1)) / self.div.view(1, 1, -1, 1, 1)).masked_fill(nodata[:, :, None], 0)
        red, nir = raw[:, :, self.red], raw[:, :, self.nir]
        ndvi = ((nir - red) / (nir + red).clamp(min=1e-6)).masked_fill(nodata, 0)
        s_t_x = x.new_zeros(b, r, r, T, len(g.SPACE_TIME_BANDS))
        s_t_x[..., self.st_index] = s2.permute(0, 3, 4, 1, 2)
        s_t_x[..., g.SPACE_TIME_BANDS.index("NDVI")] = ndvi.permute(0, 2, 3, 1)
        n_groups = len(g.SPACE_TIME_BANDS_GROUPS_IDX)
        visible = (~pad_mask)[:, None, None, :, None] & self.visible_groups.view(1, 1, 1, 1, -1)  # [b,1,1,T,G]
        s_t_m = (~visible).to(x.dtype).expand(b, r, r, T, n_groups)
        sp_x = x.new_zeros(b, r, r, len(g.SPACE_BANDS))
        sp_m = x.new_ones(b, r, r, len(g.SPACE_BAND_GROUPS_IDX))
        t_x = x.new_zeros(b, T, len(g.TIME_BANDS))
        t_m = x.new_ones(b, T, len(g.TIME_BAND_GROUPS_IDX))
        st_x = x.new_zeros(b, len(g.STATIC_BANDS))
        st_m = x.new_ones(b, len(g.STATIC_BAND_GROUPS_IDX))
        months = torch.bucketize(doy.float(), self.month_start, right=True) - 1
        return s_t_x, sp_x, t_x, st_x, s_t_m, sp_m, t_m, st_m, months.clamp(0, 11).long()

    def _encode(self, s_t_x, sp_x, t_x, st_x, s_t_m, sp_m, t_m, st_m, months) -> list[Tensor]:
        """Re-implements Encoder.forward / apply_attn (no token exit) and returns the per-pixel features at
        out_indices, each LayerNorm'ed and averaged over the visible (date, band group) tokens: [b, D, h, w]."""
        enc, p = self.encoder, self.patch_size
        s_t_x, sp_x, t_x, st_x, s_t_m, sp_m, t_m, st_m = enc.apply_linear_projection(
            s_t_x, sp_x, t_x, st_x, s_t_m, sp_m, t_m, st_m, p
        )
        _, h, w, t, s_t_c_g, _ = s_t_x.shape
        sp_c_g, t_c_g, st_c_g = sp_x.shape[3], t_x.shape[-2], st_x.shape[-2]
        s_t_x, sp_x, t_x, st_x = enc.apply_encodings(s_t_x, sp_x, t_x, st_x, months, p, galileo.BASE_GSD)
        x, m = enc.collapse_and_combine_hwtc(s_t_x, sp_x, t_x, st_x, s_t_m, sp_m, t_m, st_m)
        x, indices, new_m = enc.remove_masked_tokens(x, m >= 1)
        attn_mask = ~new_m.bool()
        if attn_mask.all():
            attn_mask = None  # nothing padded: let SDPA use its unmasked kernels
        visible = (s_t_m == 0).to(x.dtype).unsqueeze(-1)  # [b, h, w, t, c_g, 1]
        out = []
        for idx, blk in enumerate(enc.blocks):
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(blk, x, None, attn_mask, use_reentrant=False)
            else:
                x = blk(x=x, y=None, attn_mask=attn_mask)
            if idx in self.out_indices:
                full, _ = enc.add_removed_tokens(enc.norm(x), indices, new_m)
                s_t = enc.split_and_expand_hwtc(full, h, w, t, s_t_c_g, sp_c_g, t_c_g, st_c_g)[0]
                pooled = (s_t * visible).sum(dim=(3, 4)) / visible.sum(dim=(3, 4)).clamp(min=1)
                out.append(pooled.permute(0, 3, 1, 2).contiguous())
        return out

    def forward(self, x: Tensor, batch_positions: Tensor, pad_mask: Tensor) -> Tensor:
        B, T, C, H, W = x.shape
        windows, grid = window_partition(x, self.window)
        nw = windows.shape[0] // B
        doy = batch_positions.repeat_interleave(nw, dim=0)
        pad = pad_mask.repeat_interleave(nw, dim=0)
        features = self._encode(*self._inputs(windows, doy, pad))
        features = [window_merge(f, B, grid, scale=self.patch_size) for f in features]
        return self._decode(features, (H, W))


def build_prithvi(cfg: dict) -> PrithviSeg:
    return PrithviSeg(
        input_dim=cfg["backbone"]["in_channels"], num_classes=cfg["decode_head"]["num_classes"], **cfg.get("prithvi", {})
    )


def build_galileo(cfg: dict) -> GalileoSeg:
    return GalileoSeg(
        input_dim=cfg["backbone"]["in_channels"], num_classes=cfg["decode_head"]["num_classes"], **cfg.get("galileo", {})
    )
