"""U-TAE (Garnot & Landrieu, ICCV 2021), ported from https://github.com/VSainteuf/utae-paps (MIT License,
Copyright (c) 2021 VSainteuf): src/backbones/{utae,ltae,positional_encoding}.py.

Layers, initialisation and default hyper-parameters are those of the reference implementation. Differences:
  - pad_mask [B, T] is an explicit forward argument (the reference infers it from all-zero frames). The caller
    marks padded / dropped season slots and fully-nodata frames.
  - the shared spatial encoder runs only on the non-padded frames; padded slots are filled with zeros, as the
    reference does with pad_value=0.
  - the up-sampling blocks are stored as `decoder` (reference: `up_blocks`) so that SegmentationModule's BN->GN
    decoder replacement treats it like the SMP decoders.
  - the output head ends with a plain conv producing the logits. The reference `out_conv` puts BatchNorm+ReLU
    after the class scores, which clips negative logits.
"""

import copy

import numpy as np
import torch
from torch import Tensor, nn


class PositionalEncoder(nn.Module):
    def __init__(self, d: int, T: int = 1000, repeat: int | None = None, offset: int = 0):
        super().__init__()
        self.d = d
        self.T = T
        self.repeat = repeat
        self.register_buffer("denom", torch.pow(T, 2 * (torch.arange(offset, offset + d).float() // 2) / d), persistent=False)

    def forward(self, batch_positions: Tensor) -> Tensor:
        table = batch_positions[:, :, None].float() / self.denom[None, None, :]  # B x T x C
        table[:, :, 0::2] = torch.sin(table[:, :, 0::2])
        table[:, :, 1::2] = torch.cos(table[:, :, 1::2])
        if self.repeat is not None:
            table = torch.cat([table for _ in range(self.repeat)], dim=-1)
        return table


class ScaledDotProductAttention(nn.Module):
    def __init__(self, temperature: float, attn_dropout: float = 0.1):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)
        self.softmax = nn.Softmax(dim=2)

    def forward(self, q, k, v, pad_mask=None):
        attn = torch.matmul(q.unsqueeze(1), k.transpose(1, 2)) / self.temperature
        if pad_mask is not None:
            attn = attn.masked_fill(pad_mask.unsqueeze(1), -1e3)
        attn = self.dropout(self.softmax(attn))
        return torch.matmul(attn, v), attn


class MultiHeadAttention(nn.Module):
    """Lightweight multi-head attention with a learned master query per head (L-TAE)."""

    def __init__(self, n_head: int, d_k: int, d_in: int):
        super().__init__()
        self.n_head = n_head
        self.d_k = d_k
        self.d_in = d_in
        self.Q = nn.Parameter(torch.zeros((n_head, d_k))).requires_grad_(True)
        nn.init.normal_(self.Q, mean=0, std=np.sqrt(2.0 / d_k))
        self.fc1_k = nn.Linear(d_in, n_head * d_k)
        nn.init.normal_(self.fc1_k.weight, mean=0, std=np.sqrt(2.0 / d_k))
        self.attention = ScaledDotProductAttention(temperature=np.power(d_k, 0.5))

    def forward(self, v, pad_mask=None):
        d_k, d_in, n_head = self.d_k, self.d_in, self.n_head
        sz_b, seq_len, _ = v.size()
        q = self.Q.unsqueeze(1).expand(-1, sz_b, -1).reshape(-1, d_k)  # (n*b) x d_k
        k = self.fc1_k(v).view(sz_b, seq_len, n_head, d_k)
        k = k.permute(2, 0, 1, 3).contiguous().view(-1, seq_len, d_k)  # (n*b) x lk x dk
        if pad_mask is not None:
            pad_mask = pad_mask.repeat((n_head, 1))  # (n*b) x lk
        v = torch.stack(v.split(v.shape[-1] // n_head, dim=-1)).view(n_head * sz_b, seq_len, -1)
        output, attn = self.attention(q, k, v, pad_mask=pad_mask)
        attn = attn.view(n_head, sz_b, seq_len)
        output = output.view(n_head, sz_b, d_in // n_head)
        return output, attn


class LTAE2d(nn.Module):
    """Lightweight Temporal Attention Encoder applied independently to every pixel of a feature map sequence."""

    def __init__(self, in_channels=128, n_head=16, d_k=4, mlp=(256, 128), dropout=0.2, d_model=256, T=1000,
                 positional_encoding=True):
        super().__init__()
        self.in_channels = in_channels
        mlp = list(copy.deepcopy(mlp))
        self.n_head = n_head
        if d_model is not None:
            self.d_model = d_model
            self.inconv = nn.Conv1d(in_channels, d_model, 1)
        else:
            self.d_model = in_channels
            self.inconv = None
        assert mlp[0] == self.d_model
        self.positional_encoder = (
            PositionalEncoder(self.d_model // n_head, T=T, repeat=n_head) if positional_encoding else None
        )
        self.attention_heads = MultiHeadAttention(n_head=n_head, d_k=d_k, d_in=self.d_model)
        self.in_norm = nn.GroupNorm(num_groups=n_head, num_channels=in_channels)
        self.out_norm = nn.GroupNorm(num_groups=n_head, num_channels=mlp[-1])
        layers = []
        for i in range(len(mlp) - 1):
            layers.extend([nn.Linear(mlp[i], mlp[i + 1]), nn.BatchNorm1d(mlp[i + 1]), nn.ReLU()])
        self.mlp = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, batch_positions: Tensor, pad_mask: Tensor | None = None):
        sz_b, seq_len, d, h, w = x.shape
        if pad_mask is not None:
            pad_mask = pad_mask[:, None, None, :].expand(-1, h, w, -1).reshape(sz_b * h * w, seq_len)

        out = x.permute(0, 3, 4, 1, 2).reshape(sz_b * h * w, seq_len, d)
        out = self.in_norm(out.permute(0, 2, 1)).permute(0, 2, 1)
        if self.inconv is not None:
            out = self.inconv(out.permute(0, 2, 1)).permute(0, 2, 1)
        if self.positional_encoder is not None:
            bp = batch_positions[:, None, None, :].expand(-1, h, w, -1).reshape(sz_b * h * w, seq_len)
            out = out + self.positional_encoder(bp)

        out, attn = self.attention_heads(out, pad_mask=pad_mask)
        out = out.permute(1, 0, 2).reshape(sz_b * h * w, -1)  # concatenate heads
        out = self.dropout(self.mlp(out))
        out = self.out_norm(out)
        out = out.view(sz_b, h, w, -1).permute(0, 3, 1, 2)
        attn = attn.view(self.n_head, sz_b, h, w, seq_len).permute(0, 1, 4, 2, 3)  # head x B x T x h x w
        return out, attn


class ConvLayer(nn.Module):
    def __init__(self, nkernels, norm="batch", k=3, s=1, p=1, n_groups=4, last_relu=True, padding_mode="reflect"):
        super().__init__()
        if norm == "batch":
            nl = nn.BatchNorm2d
        elif norm == "instance":
            nl = nn.InstanceNorm2d
        elif norm == "group":
            nl = lambda num_feats: nn.GroupNorm(num_channels=num_feats, num_groups=n_groups)  # noqa: E731
        else:
            nl = None
        layers = []
        for i in range(len(nkernels) - 1):
            layers.append(nn.Conv2d(nkernels[i], nkernels[i + 1], kernel_size=k, padding=p, stride=s, padding_mode=padding_mode))
            if nl is not None:
                layers.append(nl(nkernels[i + 1]))
            if last_relu or i < len(nkernels) - 2:
                layers.append(nn.ReLU())
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)


class TemporallySharedBlock(nn.Module):
    """Applies the block to every non-padded frame of a [B, T, C, H, W] sequence; padded frames are zero."""

    def shared_forward(self, x: Tensor, pad_mask: Tensor) -> Tensor:
        b, t = x.shape[:2]
        valid = ~pad_mask
        y = self.forward(x[valid])  # [N, C', H', W']
        out = y.new_zeros(b, t, *y.shape[1:])
        out[valid] = y
        return out


class ConvBlock(TemporallySharedBlock):
    def __init__(self, nkernels, norm="batch", last_relu=True, padding_mode="reflect"):
        super().__init__()
        self.conv = ConvLayer(nkernels=nkernels, norm=norm, last_relu=last_relu, padding_mode=padding_mode)

    def forward(self, x):
        return self.conv(x)


class DownConvBlock(TemporallySharedBlock):
    def __init__(self, d_in, d_out, k, s, p, norm="batch", padding_mode="reflect"):
        super().__init__()
        self.down = ConvLayer(nkernels=[d_in, d_in], norm=norm, k=k, s=s, p=p, padding_mode=padding_mode)
        self.conv1 = ConvLayer(nkernels=[d_in, d_out], norm=norm, padding_mode=padding_mode)
        self.conv2 = ConvLayer(nkernels=[d_out, d_out], norm=norm, padding_mode=padding_mode)

    def forward(self, x):
        out = self.conv1(self.down(x))
        return out + self.conv2(out)


class UpConvBlock(nn.Module):
    def __init__(self, d_in, d_out, k, s, p, norm="batch", d_skip=None, padding_mode="reflect"):
        super().__init__()
        d = d_out if d_skip is None else d_skip
        self.skip_conv = nn.Sequential(nn.Conv2d(d, d, kernel_size=1), nn.BatchNorm2d(d), nn.ReLU())
        self.up = nn.Sequential(
            nn.ConvTranspose2d(d_in, d_out, kernel_size=k, stride=s, padding=p), nn.BatchNorm2d(d_out), nn.ReLU()
        )
        self.conv1 = ConvLayer(nkernels=[d_out + d, d_out], norm=norm, padding_mode=padding_mode)
        self.conv2 = ConvLayer(nkernels=[d_out, d_out], norm=norm, padding_mode=padding_mode)

    def forward(self, x, skip):
        out = torch.cat([self.up(x), self.skip_conv(skip)], dim=1)
        out = self.conv1(out)
        return out + self.conv2(out)


class TemporalAggregator(nn.Module):
    """Collapses the time axis of a skip connection with the (resampled) L-TAE attention masks."""

    def __init__(self, mode: str = "att_group"):
        super().__init__()
        assert mode in ("att_group", "att_mean", "mean"), f"unknown agg_mode {mode}"
        self.mode = mode

    def forward(self, x: Tensor, pad_mask: Tensor, attn_mask: Tensor) -> Tensor:
        keep = (~pad_mask).to(x.dtype)  # B x T
        if self.mode == "att_group":
            n_heads, b, t, h, w = attn_mask.shape
            attn = attn_mask.reshape(n_heads * b, t, h, w)
            if x.shape[-2] > h:
                attn = nn.functional.interpolate(attn, size=x.shape[-2:], mode="bilinear", align_corners=False)
            else:
                attn = nn.functional.avg_pool2d(attn, kernel_size=h // x.shape[-2])
            attn = attn.view(n_heads, b, t, *x.shape[-2:]) * keep[None, :, :, None, None]
            out = torch.stack(x.chunk(n_heads, dim=2))  # h x B x T x C/h x H x W
            out = (attn[:, :, :, None] * out).sum(dim=2)  # h x B x C/h x H x W
            return torch.cat(list(out), dim=1)  # B x C x H x W
        if self.mode == "att_mean":
            attn = attn_mask.mean(dim=0)  # B x T x h x w
            attn = nn.functional.interpolate(attn, size=x.shape[-2:], mode="bilinear", align_corners=False)
            attn = attn * keep[:, :, None, None]
            return (x * attn[:, :, None]).sum(dim=1)
        out = (x * keep[:, :, None, None, None]).sum(dim=1)
        return out / keep.sum(dim=1).clamp(min=1)[:, None, None, None]


class UTAE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        encoder_widths=(64, 64, 64, 128),
        decoder_widths=(32, 32, 64, 128),
        out_conv_width: int = 32,
        str_conv_k: int = 4,
        str_conv_s: int = 2,
        str_conv_p: int = 1,
        agg_mode: str = "att_group",
        encoder_norm: str = "group",
        n_head: int = 16,
        d_model: int = 256,
        d_k: int = 4,
        T: int = 1000,
        padding_mode: str = "reflect",
    ):
        super().__init__()
        encoder_widths, decoder_widths = list(encoder_widths), list(decoder_widths)
        assert len(encoder_widths) == len(decoder_widths)
        assert encoder_widths[-1] == decoder_widths[-1]
        self.n_stages = len(encoder_widths)

        self.in_conv = ConvBlock(
            nkernels=[input_dim, encoder_widths[0], encoder_widths[0]], norm=encoder_norm, padding_mode=padding_mode
        )
        self.down_blocks = nn.ModuleList(
            DownConvBlock(encoder_widths[i], encoder_widths[i + 1], k=str_conv_k, s=str_conv_s, p=str_conv_p,
                          norm=encoder_norm, padding_mode=padding_mode)
            for i in range(self.n_stages - 1)
        )
        self.decoder = nn.ModuleList(
            UpConvBlock(decoder_widths[i], decoder_widths[i - 1], d_skip=encoder_widths[i - 1], k=str_conv_k,
                        s=str_conv_s, p=str_conv_p, norm="batch", padding_mode=padding_mode)
            for i in range(self.n_stages - 1, 0, -1)
        )
        self.temporal_encoder = LTAE2d(
            in_channels=encoder_widths[-1], d_model=d_model, n_head=n_head, mlp=[d_model, encoder_widths[-1]], d_k=d_k, T=T
        )
        self.temporal_aggregator = TemporalAggregator(mode=agg_mode)
        self.out_conv = nn.Sequential(
            ConvLayer(nkernels=[decoder_widths[0], out_conv_width], norm="batch", padding_mode=padding_mode),
            nn.Conv2d(out_conv_width, num_classes, kernel_size=3, padding=1, padding_mode=padding_mode),
        )

    def forward(self, x: Tensor, batch_positions: Tensor, pad_mask: Tensor, return_att: bool = False):
        """x [B, T, C, H, W], batch_positions [B, T] (e.g. day of year), pad_mask [B, T] (True = padded)."""
        assert x.shape[-1] % 2 ** (self.n_stages - 1) == 0 and x.shape[-2] % 2 ** (self.n_stages - 1) == 0, (
            f"U-TAE needs H, W divisible by {2 ** (self.n_stages - 1)}, got {tuple(x.shape[-2:])}"
        )
        feature_maps = [self.in_conv.shared_forward(x, pad_mask)]
        for block in self.down_blocks:
            feature_maps.append(block.shared_forward(feature_maps[-1], pad_mask))
        out, att = self.temporal_encoder(feature_maps[-1], batch_positions=batch_positions, pad_mask=pad_mask)
        for i, block in enumerate(self.decoder):
            skip = self.temporal_aggregator(feature_maps[-(i + 2)], pad_mask=pad_mask, attn_mask=att)
            out = block(out, skip)
        out = self.out_conv(out)
        return (out, att) if return_att else out


def build_utae(cfg: dict) -> UTAE:
    return UTAE(
        input_dim=cfg["backbone"]["in_channels"],
        num_classes=cfg["decode_head"]["num_classes"],
        **cfg.get("utae", {}),
    )
