"""VimHybrid: CNN-SSM hybrid for hierarchical open-set vehicle recognition.

Architecture:
  CNNBackbone (stem + MBConv stages) -> 2-level FPN skip -> CDSF blocks ->
  GeM pooling -> classification head.

Supports return_features=True for OOD scoring.
"""
from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import CNNBackbone
from .ssm import CrossDirectionalSSMBlock
from .pooling import GeMPooling


class VimHybrid(nn.Module):
    """VimHybrid: compact CNN-SSM hybrid for hierarchical open-set recognition.

    Final architecture (best-performing configuration):
      - CNN backbone: stem (4x down) + stage1 (8x) + stage2 (16x)
      - 2-level FPN skip: stage1 -> SSM stage via 1x1 conv + avgpool
      - 4x CrossDirectionalSSMBlock (2-directional gated scan)
      - GeM pooling (learnable p)
      - Linear classification head with dropout
    """

    def __init__(self, num_classes: int = 6, dim: int = 192, d_state: int = 32,
                 expand: int = 2, headdim: int = 32, drop_path: float = 0.1,
                 return_features: bool = False, use_mamba3: bool = True,
                 num_scan_directions: int = 2, gem_p: float = 3.0):
        super().__init__()
        self.return_features = return_features
        self.dim = dim

        # CNN backbone
        self.backbone = CNNBackbone(drop_path=drop_path)

        # FPN skip: stage1 (128ch) -> dim, downsample 2x
        self.s1_proj = nn.Sequential(
            nn.Conv2d(128, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
        )
        self.s1_down = nn.AvgPool2d(kernel_size=2, stride=2)

        # Stage2 projection: 192 -> dim
        self.proj = nn.Sequential(
            nn.Conv2d(192, dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
        )

        # Learnable positional embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, dim, 14, 14))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # CDSF blocks
        self.ssm_blocks = nn.Sequential(*[
            CrossDirectionalSSMBlock(
                dim=dim, d_state=d_state, expand=expand, headdim=headdim,
                drop_path=drop_path, use_mamba3=use_mamba3,
                num_directions=num_scan_directions,
            )
            for _ in range(4)
        ])

        self.norm = nn.LayerNorm(dim)
        self.pool = GeMPooling(p=gem_p, learnable=True)
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Linear(dim, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d)):
                nn.init.zeros_(m.bias)
                nn.init.ones_(m.weight)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        f_stem, f_s1, f_s2 = self.backbone(x)
        x = self.proj(f_s2) + self.s1_down(self.s1_proj(f_s1))  # FPN skip

        pe = F.interpolate(self.pos_embed, size=x.shape[-2:],
                           mode="bilinear", align_corners=False)
        x = x + pe
        B, C, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        tokens = self.ssm_blocks(tokens)
        return tokens, (H, W)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens, _ = self.forward_features(x)
        pooled = self.pool(self.norm(tokens))
        if self.return_features:
            return pooled
        return self.head(self.dropout(pooled))

    def parameter_summary(self) -> str:
        n_params = sum(p.numel() for p in self.parameters())
        n_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        lines = [f"VimHybrid: {n_params/1e6:.3f}M total ({n_train/1e6:.3f}M trainable)"]
        groups: OrderedDict[str, int] = OrderedDict()
        for name, p in self.named_parameters():
            g = name.split(".")[0]
            groups[g] = groups.get(g, 0) + p.numel()
        for g, n in groups.items():
            lines.append(f"  {g:18s} {n/1e3:8.1f}k")
        return "\n".join(lines)
