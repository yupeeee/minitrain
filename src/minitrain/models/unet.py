"""Predict diffusion noise with a configurable block-skip U-Net."""

from __future__ import annotations

from collections.abc import Sequence
from math import gcd, log

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .weights import WeightsMixin


def _norm(channels: int, groups: int) -> nn.GroupNorm:
    return nn.GroupNorm(gcd(groups, channels), channels, eps=1e-6)


class ResidualBlock(nn.Module):
    def __init__(
        self, before: int, after: int, time_width: int, groups: int, dropout: float
    ) -> None:
        super().__init__()
        self.first = nn.Sequential(
            _norm(before, groups), nn.SiLU(), nn.Conv2d(before, after, 3, padding=1)
        )
        self.time = nn.Linear(time_width, after)
        self.last = nn.Sequential(
            _norm(after, groups),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(after, after, 3, padding=1),
        )
        self.skip = nn.Identity() if before == after else nn.Conv2d(before, after, 1)

    def forward(self, features: Tensor, time: Tensor) -> Tensor:
        features_out = self.first(features) + self.time(time)[:, :, None, None]
        return self.skip(features) + self.last(features_out)


class SpatialAttention(nn.Module):
    def __init__(self, channels: int, heads: int, groups: int) -> None:
        super().__init__()
        if channels % heads:
            raise ValueError("attention_heads must divide each attended level's width")
        self.heads = heads
        self.norm = _norm(channels, groups)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.project = nn.Conv2d(channels, channels, 1)

    def forward(self, features: Tensor) -> Tensor:
        batch, channels, height, width = features.shape
        qkv = self.qkv(self.norm(features)).reshape(
            batch, 3, self.heads, channels // self.heads, height * width
        )
        # Attention operates on (batch, heads, spatial_tokens, head_width).
        q, k, v = qkv.transpose(-1, -2).contiguous().unbind(dim=1)
        attended = F.scaled_dot_product_attention(q, k, v)
        attended = attended.transpose(-1, -2).reshape_as(features)
        return features + self.project(attended)


class Downsample(nn.Conv2d):
    def __init__(self, channels: int) -> None:
        super().__init__(channels, channels, 3, stride=2)

    def forward(self, features: Tensor) -> Tensor:
        return super().forward(F.pad(features, (0, 1, 0, 1)))


class DiffusionUNet(WeightsMixin, nn.Module):
    """Predict diffusion noise with a timestep-conditioned U-Net.

    ``channel_mult`` and ``res_blocks`` control widths and depths from highest
    to lowest resolution. ``attention_levels`` selects levels for spatial
    attention. Takes noisy NCHW images and one integer timestep per image.
    Returns predicted noise with the same shape as the images.

    Parameters
    ----------
    in_channels : int
        Number of input image channels.
    width : int
        Base channel width.
    channel_mult : Sequence[int]
        Channel multipliers in order of decreasing resolution.
    res_blocks : int | Sequence[int]
        Residual block count shared across levels or specified per
        level.
    attention_levels : Sequence[int]
        Zero-based resolution levels with spatial attention.
    attention_heads : int
        Number of spatial attention heads.
    dropout : float
        Dropout probability.
    norm_groups : int
        Requested group count for group normalization.
    resample_conv : bool
        Use learned convolutions for resolution changes when true.
    initialization : str
        Weight initialization scheme, "ddpm" or "default".
    """

    def __init__(
        self,
        in_channels: int,
        *,
        width: int = 32,
        channel_mult: Sequence[int] = (1, 2, 4),
        res_blocks: int | Sequence[int] = 2,
        attention_levels: Sequence[int] = (),
        attention_heads: int = 4,
        dropout: float = 0.0,
        norm_groups: int = 32,
        resample_conv: bool = True,
        initialization: str = "ddpm",
    ) -> None:
        super().__init__()
        channel_mult = tuple(channel_mult)
        widths = [width * multiplier for multiplier in channel_mult]
        levels = len(widths)
        if width < 4 or not levels or any(mult < 1 for mult in channel_mult):
            raise ValueError("Expected width >= 4 and positive channel multipliers")
        depths = (
            (res_blocks,) * levels if type(res_blocks) is int else tuple(res_blocks)
        )
        if len(depths) != levels or any(
            type(depth) is not int or depth < 1 for depth in depths
        ):
            raise ValueError(
                "res_blocks must be positive, with one depth per level if specified as a list"
            )
        attention_levels = tuple(sorted(set(attention_levels)))
        if any(not 0 <= level < levels for level in attention_levels):
            raise ValueError(
                "attention_levels must index levels from highest to lowest resolution"
            )
        if attention_heads < 0 or norm_groups < 1 or not 0 <= dropout < 1:
            raise ValueError(
                "Expected nonnegative attention heads, positive norm groups, and dropout in [0, 1)"
            )
        if initialization not in ("ddpm", "default"):
            raise ValueError("initialization must be ddpm or default")
        self._minitrain_spec = dict(
            name="unet",
            in_channels=in_channels,
            width=width,
            channel_mult=list(channel_mult),
            res_blocks=list(depths),
            attention_levels=list(attention_levels),
            attention_heads=attention_heads,
            dropout=dropout,
            norm_groups=norm_groups,
            resample_conv=resample_conv,
            initialization=initialization,
        )
        self.factor = 2 ** (levels - 1)
        half = width // 2
        frequencies = torch.exp(-log(10_000) * torch.arange(half) / (half - 1))
        self.register_buffer("frequencies", frequencies, persistent=False)
        time_width = 4 * width
        self.time_embedding = nn.Sequential(
            nn.Linear(2 * half, time_width),
            nn.SiLU(),
            nn.Linear(time_width, time_width),
        )
        self.stem = nn.Conv2d(in_channels, width, 3, padding=1)

        def block(before: int, after: int, attend: bool) -> nn.ModuleList:
            return nn.ModuleList(
                [
                    ResidualBlock(before, after, time_width, norm_groups, dropout),
                    (
                        SpatialAttention(after, attention_heads, norm_groups)
                        if attend and attention_heads
                        else nn.Identity()
                    ),
                ]
            )

        channels = width
        skip_widths = [width]
        self.encoder = nn.ModuleList()
        self.downsample = nn.ModuleList()
        for level, (out, depth) in enumerate(zip(widths, depths)):
            stage = nn.ModuleList()
            for _ in range(depth):
                stage.append(block(channels, out, level in attention_levels))
                channels = out
                skip_widths.append(channels)
            self.encoder.append(stage)
            if level < levels - 1:
                self.downsample.append(
                    Downsample(channels) if resample_conv else nn.AvgPool2d(2)
                )
                skip_widths.append(channels)

        self.middle = block(channels, channels, True)
        self.middle_out = ResidualBlock(
            channels, channels, time_width, norm_groups, dropout
        )
        self.decoder = nn.ModuleList()
        self.upsample = nn.ModuleList()
        for level in reversed(range(levels)):
            stage = nn.ModuleList()
            for _ in range(depths[level] + 1):
                out = widths[level]
                stage.append(
                    block(channels + skip_widths.pop(), out, level in attention_levels)
                )
                channels = out
            self.decoder.append(stage)
            if level:
                self.upsample.append(
                    nn.Sequential(
                        nn.Upsample(scale_factor=2, mode="nearest"),
                        (
                            nn.Conv2d(channels, channels, 3, padding=1)
                            if resample_conv
                            else nn.Identity()
                        ),
                    )
                )
        self.output = nn.Sequential(
            _norm(channels, norm_groups),
            nn.SiLU(),
            nn.Conv2d(channels, in_channels, 3, padding=1),
        )
        if initialization == "ddpm":
            self._initialize_ddpm()

    @torch.no_grad()
    def _initialize_ddpm(self) -> None:
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        for layer in self.modules():
            if isinstance(layer, ResidualBlock):
                layer.last[-1].weight.mul_(1e-5)
            elif isinstance(layer, SpatialAttention):
                for projection in layer.qkv.weight.chunk(3):
                    nn.init.xavier_uniform_(projection)
                layer.project.weight.mul_(1e-5)
        self.output[-1].weight.mul_(1e-5)

    def forward(self, images: Tensor, timesteps: Tensor) -> Tensor:
        """Predict noise for NCHW images and a timestep tensor of shape (N,).

        Parameters
        ----------
        images : Tensor
            Floating-point image batch of shape (N, C, H, W).
        timesteps : Tensor
            Integer timestep tensor of shape (N,).

        Returns
        -------
        Tensor
            Predicted noise with the same shape as images.
        """
        height, width = images.shape[-2:]
        pad_h, pad_w = (-height) % self.factor, (-width) % self.factor
        top, left = pad_h // 2, pad_w // 2
        images = F.pad(images, (left, pad_w - left, top, pad_h - top), value=-1)
        angles = timesteps[:, None].float() * self.frequencies
        embedding = torch.cat((angles.sin(), angles.cos()), dim=1)
        time = F.silu(
            self.time_embedding(embedding.to(self.time_embedding[0].weight.dtype))
        )

        features = self.stem(images)
        skips = [features]
        for level, stage in enumerate(self.encoder):
            for block, attention in stage:
                features = attention(block(features, time))
                skips.append(features)
            if level < len(self.downsample):
                features = self.downsample[level](features)
                skips.append(features)

        block, attention = self.middle
        features = self.middle_out(attention(block(features, time)), time)
        # Each decoder block concatenates one same-resolution skip along channels.
        for level, stage in enumerate(self.decoder):
            for block, attention in stage:
                features = attention(
                    block(torch.cat((features, skips.pop()), dim=1), time)
                )
            if level < len(self.upsample):
                features = self.upsample[level](features)
        return self.output(features)[:, :, top : top + height, left : left + width]
