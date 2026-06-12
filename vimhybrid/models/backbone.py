"""CNN backbone: StackedConvStem + MBConv stages.

Provides local feature extraction before handing off to the SSM stage.
The stem downsamples by 4x, stage1 by 8x, stage2 by 16x (relative to input).
"""
from __future__ import annotations

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# DropPath (stochastic depth)
# ---------------------------------------------------------------------------
class DropPath(nn.Module):
    """Stochastic depth per-sample drop path (Huang et al., 2016)."""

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
# Squeeze-and-Excitation MBConv block
# ---------------------------------------------------------------------------
class MBConv(nn.Module):
    """Mobile Inverted Bottleneck Convolution with SE attention.

    Follows EfficientNet (Tan & Le, 2019) conventions:
      - Expansion -> Depthwise -> SE -> Projection
      - Residual connection when stride=1 and channels match.
    """

    def __init__(
        self,
        in_c: int,
        out_c: int,
        stride: int = 1,
        expand: int = 4,
        use_se: bool = True,
        se_r: int = 4,
        drop_path: float = 0.0,
    ):
        super().__init__()
        hidden = in_c * expand
        self.use_res = stride == 1 and in_c == out_c

        layers: list[nn.Module] = []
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
            if use_se
            else None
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
# Stacked Convolutional Stem
# ---------------------------------------------------------------------------
class StackedConvStem(nn.Module):
    """Three-layer stem: 3 -> 32 -> 64 -> out_channels.

    Total spatial downsampling: 4x (two stride-2 convolutions).
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, out_channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)


# ---------------------------------------------------------------------------
# CNN Backbone: stem + stage1 + stage2
# ---------------------------------------------------------------------------
class CNNBackbone(nn.Module):
    """Three-stage CNN backbone producing multi-scale feature maps.

    Spatial resolution (relative to 224 input):
        stem  -> H/4  x W/4   (56x56)   64 ch
        stage1 -> H/8  x W/8   (28x28)  128 ch
        stage2 -> H/16 x W/16  (14x14)  192 ch
    """

    def __init__(self, drop_path: float = 0.1):
        super().__init__()
        self.stem = StackedConvStem(in_channels=3, out_channels=64)

        self.stage1 = nn.Sequential(
            MBConv(64, 128, stride=2, expand=4, use_se=True, se_r=4,
                   drop_path=drop_path * 0.25),
            MBConv(128, 128, stride=1, expand=4, use_se=True, se_r=4,
                   drop_path=drop_path * 0.25),
            MBConv(128, 128, stride=1, expand=4, use_se=True, se_r=4,
                   drop_path=drop_path * 0.25),
        )

        self.stage2 = nn.Sequential(
            MBConv(128, 192, stride=2, expand=4, use_se=True, se_r=4,
                   drop_path=drop_path * 0.50),
            MBConv(192, 192, stride=1, expand=4, use_se=True, se_r=4,
                   drop_path=drop_path * 0.50),
            MBConv(192, 192, stride=1, expand=4, use_se=True, se_r=4,
                   drop_path=drop_path * 0.50),
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (stem_features, stage1_features, stage2_features)."""
        f_stem = self.stem(x)
        f_s1 = self.stage1(f_stem)
        f_s2 = self.stage2(f_s1)
        return f_stem, f_s1, f_s2
