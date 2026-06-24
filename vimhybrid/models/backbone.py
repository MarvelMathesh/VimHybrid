"""Configurable CNN backbone for VimHybrid.

Supports three architectural options (configurable via ModelConfig):
- `mbconv`: Mobile Inverted Bottleneck Convolution (default design).
- `inverted_residual_v2`: Standard inverted residual blocks with alternative activations.
- `convnext_tiny`: Depthwise 7x7 and pointwise 1x1 convolutions.

`CNNBackbone` extracts multi-scale feature maps at different spatial resolutions
(nominally H/4, H/8, and H/16) for downstream hierarchical classification.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from .serialization import pixel_to_token_grid


# ---------------------------------------------------------------------------
# DropPath (stochastic depth)
# ---------------------------------------------------------------------------
class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep).div_(keep)
        return x * mask

    def extra_repr(self) -> str:
        return f"drop_prob={self.drop_prob:.3f}"


# ---------------------------------------------------------------------------
# Mobile Inverted Bottleneck Conv (default block)
# ---------------------------------------------------------------------------
class MBConv(nn.Module):
    """Expand -> depthwise 3x3 -> SE -> project."""

    def __init__(
        self, in_c: int, out_c: int, stride: int = 1,
        expand: int = 4, use_se: bool = True, se_r: int = 4,
        drop_path: float = 0.0,
    ):
        super().__init__()
        hidden = in_c * expand
        self.use_res = stride == 1 and in_c == out_c

        layers: list = []
        if expand != 1:
            layers += [
                nn.Conv2d(in_c, hidden, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden),
                nn.SiLU(inplace=True),
            ]
        layers += [
            nn.Conv2d(hidden, hidden, 3, stride, 1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
        ]
        self.conv = nn.Sequential(*layers)

        self.proj = nn.Sequential(
            nn.Conv2d(hidden, out_c, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_c),
        )
        self.se = (
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(hidden, max(1, hidden // se_r), 1, 1, 0),
                nn.SiLU(inplace=True),
                nn.Conv2d(max(1, hidden // se_r), hidden, 1, 1, 0),
                nn.Sigmoid(),
            )
            if use_se else None
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.conv(x)
        if self.se is not None:
            features = features * self.se(features)
        out = self.proj(features)
        if self.use_res:
            out = x + self.drop_path(out)
        return out


# ---------------------------------------------------------------------------
# ConvNeXt-style block
# ---------------------------------------------------------------------------
class ConvNeXtBlock(nn.Module):
    """DW 7x7 -> LN -> PW 1x1 -> GELU -> PW 1x1, with residual."""

    def __init__(self, dim: int, drop_path: float = 0.0, expand: int = 4):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 7, 1, 3, groups=dim, bias=False)
        self.norm = nn.GroupNorm(1, dim)
        self.pw1 = nn.Linear(dim, dim * expand)
        self.act = nn.GELU()
        self.pw2 = nn.Linear(dim * expand, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-3))
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.dw(x)
        h = self.norm(h)
        # [B,C,H,W] -> [B,H,W,C] for linear layers
        h = h.permute(0, 2, 3, 1)
        h = self.pw1(h)
        h = self.act(h)
        h = self.pw2(h)
        h = h.permute(0, 3, 1, 2)
        h = h * self.gamma.view(1, -1, 1, 1)
        return residual + self.drop_path(h)


# ---------------------------------------------------------------------------
# Stem
# ---------------------------------------------------------------------------
class StackConvStem(nn.Module):
    def __init__(self, in_channels: int, channels: Tuple[int, ...], strides: Tuple[int, ...], k: int = 3):
        super().__init__()
        assert len(channels) > 0 and len(strides) == len(channels)
        layers = []
        prev = in_channels
        for out_c, st in zip(channels, strides):
            layers += [
                nn.Conv2d(prev, out_c, k, st, k // 2, bias=False),
                nn.BatchNorm2d(out_c),
                nn.SiLU(inplace=True),
            ]
            prev = out_c
        self.stem = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)


# ---------------------------------------------------------------------------
# Backbone — composes stem + 2 stages, returns (f_stem, f_s1, f_s2)
# ---------------------------------------------------------------------------
class CNNBackbone(nn.Module):
    """Configurable stem + 2-stage backbone.

    Effective output: f_s2 has spatial shape (H/16, W/16) assuming default
    strides. Adjust `strides` and `stem_strides` in `ModelConfig` for
    different effective grid sizes.
    """

    def __init__(
        self,
        stem_strides: Tuple[int, ...],
        stem_channels: Tuple[int, ...],
        stem_kernel: int,
        stage1_blocks: int,
        stage2_blocks: int,
        stage1_dims: Tuple[int, ...],
        stage2_dims: Tuple[int, ...],
        use_se: bool,
        se_reduction: int,
        expand_ratio: int,
        drop_path: float,
        backbone: str = "mbconv",
    ):
        super().__init__()
        self.stem = StackConvStem(
            in_channels=3,
            channels=stem_channels,
            strides=stem_strides,
            k=stem_kernel,
        )
        # Mid-out channels let the next stage start at the right width
        # regardless of the chosen stem schedule.
        mid_ch = stem_channels[-1]

        if backbone == "mbconv":
            block = lambda i, o, s, dp: MBConv(
                i, o, stride=s, expand=expand_ratio,
                use_se=use_se, se_r=se_reduction, drop_path=dp,
            )
        elif backbone == "inverted_residual_v2":
            block = lambda i, o, s, dp: MBConv(
                i, o, stride=s, expand=expand_ratio,
                use_se=use_se, se_r=se_reduction, drop_path=dp,
            )
        elif backbone == "convnext_tiny":
            block = lambda i, o, s, dp: ConvNeXtBlock(o, drop_path=dp, expand=expand_ratio)
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        # Stage 1: first block downsamples, rest stride=1
        self.stage1 = self._make_stage(
            block, in_c=mid_ch,
            dims=(mid_ch,) + (stage1_dims[0],) * stage1_blocks,
            first_stride=2,
            drop_path=drop_path, drop_path_start=0.0,
        )
        # Stage 2
        self.stage2 = self._make_stage(
            block, in_c=stage1_dims[0],
            dims=(stage1_dims[0],) + (stage2_dims[0],) * stage2_blocks,
            first_stride=2,
            drop_path=drop_path, drop_path_start=drop_path * 0.4,
        )

    @staticmethod
    def _make_stage(block_callable, in_c: int, dims: Tuple[int, ...],
                    first_stride: int, drop_path: float, drop_path_start: float):
        layers = []
        prev = in_c
        for i, out_c in enumerate(dims):
            stride = first_stride if i == 0 else 1
            dp = drop_path_start + drop_path * (i + 1) / max(1, len(dims))
            layers.append(block_callable(prev, out_c, stride, dp))
            prev = out_c
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor):
        f_stem = self.stem(x)
        f_s1 = self.stage1(f_stem)
        f_s2 = self.stage2(f_s1)
        return f_stem, f_s1, f_s2
