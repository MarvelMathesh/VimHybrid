"""VimHybrid: Configurable CNN-SSM hybrid architecture for fine-grained vehicle classification.

state-space model (SSM) and convolutional neural network
(CNN) hybrid designed for hierarchical multi-class categorization.

Features:
- Configurable backbone stages, normalization methods, and serialization grids via `ModelConfig`.
- Hierarchical classification logic separating civilian and military vehicle domains.
- Flexible feature representation, spatial routing, and multi-head outputs.

Output Shape Contract:
    forward(x, return_features=False) -> logits [B, 6] (6 subclass logits)
    forward(x, return_features=True)  -> pooled features [B, D]
    forward(x, return_heads=True)     -> dict containing:
                                            - "sub_logits": subclass logits [B, 6]
                                            - "binary_logits": binary domain logits [B, 2]
                                            - "pooled": pooled features [B, D]
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import CNNBackbone
from .ssm import VimHybridSSMStack
from .pooling import GeMPool, AttentionPool, CLSGeMPool, build_pool


def _mlp_head(in_dim: int, hidden: int, out_dim: int, dropout: float) -> nn.Module:
    if hidden <= 0:
        return nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, out_dim))
    return nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_dim, hidden),
        nn.SiLU(inplace=True),
        nn.Dropout(dropout),
        nn.Linear(hidden, out_dim),
    )


# ---------------------------------------------------------------------------
# VimHybrid Architecture
# ---------------------------------------------------------------------------
class VimHybrid(nn.Module):
    """Hierarchical CNN-SSM hybrid model."""

    def __init__(self, model_cfg=None, drop_path: float = 0.10, dropout: float = 0.20):
        super().__init__()
        if model_cfg is None:
            from ..config import ModelConfig
            model_cfg = ModelConfig()
        model_cfg._validate()
        cfg = model_cfg
        # ----------------------- backbone -----------------------
        self.backbone = CNNBackbone(
            stem_strides=cfg.stem_strides,
            stem_channels=cfg.stem_channels,
            stem_kernel=cfg.stem_kernel,
            stage1_blocks=cfg.stage1_blocks,
            stage2_blocks=cfg.stage2_blocks,
            stage1_dims=cfg.stage1_dims,
            stage2_dims=cfg.stage2_dims,
            use_se=cfg.use_se,
            se_reduction=cfg.se_reduction,
            expand_ratio=cfg.expand_ratio,
            drop_path=drop_path,
            backbone=cfg.backbone,
        )

        # ----------------------- head projections -----------------------
        self.s1_proj = nn.Sequential(
            nn.Conv2d(cfg.stage1_dims[0], cfg.dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(cfg.dim),
            nn.SiLU(inplace=True),
        ) if cfg.fpn else None
        self.s1_down = nn.AvgPool2d(2, 2) if cfg.fpn else None
        self.proj = nn.Sequential(
            nn.Conv2d(cfg.stage2_dims[0], cfg.dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(cfg.dim),
            nn.SiLU(inplace=True),
        )

        # ----------------------- positional encoding -----------------------
        if cfg.use_learned_pe:
            self.pos_embed = nn.Parameter(torch.zeros(1, cfg.dim, cfg.final_grid, cfg.final_grid))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        else:
            self.register_parameter("pos_embed", None)

        # ----------------------- SSM stack -----------------------
        self.ssm = VimHybridSSMStack(
            num_blocks=cfg.num_ssm_blocks,
            final_grid=cfg.final_grid,
            dim=cfg.dim,
            d_state=cfg.d_state,
            expand=cfg.expand,
            head_dim=cfg.head_dim,
            rope_fraction=cfg.rope_fraction,
            use_outproj_norm=cfg.use_outproj_norm,
            num_scan_directions=cfg.num_scan_directions,
            serialization=cfg.serialization,
            use_gate=cfg.use_gate,
            gate_init=cfg.gate_init,
            gate_warmup_epochs=cfg.gate_warmup_epochs,
            pre_ssm_window_attn=cfg.pre_ssm_window_attn,
            pre_ssm_window=cfg.pre_ssm_window,
            drop_path=drop_path,
            norm_kind=cfg.norm_kind,
        )

        self.norm = nn.LayerNorm(cfg.dim)

        # ----------------------- pool -----------------------
        if cfg.pool == "gem":
            feat_dim = cfg.dim
            self.pool = GeMPool(p=cfg.gem_p_init, learnable=cfg.gem_p_learnable)
        elif cfg.pool == "mean":
            feat_dim = cfg.dim
            self.pool = lambda x: x.mean(dim=1)
        elif cfg.pool == "max":
            feat_dim = cfg.dim
            self.pool = lambda x: x.max(dim=1).values
        elif cfg.pool == "attention":
            feat_dim = cfg.dim
            self.pool = AttentionPool(dim=cfg.dim, num_heads=4)
        elif cfg.pool == "cls_gem":
            feat_dim = cfg.dim * 2
            self.pool = CLSGeMPool(dim=cfg.dim, gem_p=cfg.gem_p_init)
        else:
            raise ValueError(cfg.pool)
        self._feat_dim = feat_dim

        self.dropout = nn.Dropout(dropout)

        # ----------------------- heads -----------------------
        if cfg.head == "two_head_shared_backbone":
            self.sub_head = _mlp_head(feat_dim, cfg.subclass_hidden, cfg.num_classes, dropout)
            self.bin_head = _mlp_head(feat_dim, cfg.binary_hidden, cfg.num_binary_classes, dropout)
        elif cfg.head == "single_6class":
            self.sub_head = _mlp_head(feat_dim, cfg.subclass_hidden, cfg.num_classes, dropout)
            self.bin_head = nn.Linear(feat_dim, cfg.num_binary_classes)  # auxiliary only
        else:
            raise ValueError(cfg.head)
        self.head_kind = cfg.head

        self._init_weights()

    # ------------------------------------------------------------------
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear) and not isinstance(m, nn.LayerNorm):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.zeros_(m.bias)
                nn.init.ones_(m.weight)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    # ------------------------------------------------------------------
    def feature_extractor(self, x: torch.Tensor) -> torch.Tensor:
        f_stem, f_s1, f_s2 = self.backbone(x)
        feat = self.proj(f_s2)
        if self.s1_proj is not None:
            f_skip = self.s1_down(self.s1_proj(f_s1))
            # Align spatial dims if needed
            if f_skip.shape[-2:] != feat.shape[-2:]:
                f_skip = F.adaptive_avg_pool2d(f_skip, feat.shape[-2:])
            feat = feat + f_skip
        if self.pos_embed is not None:
            pe = F.interpolate(self.pos_embed, size=feat.shape[-2:],
                               mode="bilinear", align_corners=False)
            feat = feat + pe
        B, C, H, W = feat.shape
        return feat.flatten(2).transpose(1, 2)  # [B, L, D]

    # ------------------------------------------------------------------
    def forward_features(self, x: torch.Tensor, epoch: int = 0) -> torch.Tensor:
        tokens = self.feature_extractor(x)
        tokens = self.ssm(tokens, epoch=epoch)
        return tokens

    def forward(self, x: torch.Tensor, return_features: bool = False,
                return_heads: bool = False, epoch: int = 0):
        tokens = self.forward_features(x, epoch=epoch)
        pooled = self.pool(self.norm(tokens))
        if return_features:
            return pooled
        sub_logits = self.sub_head(self.dropout(pooled))
        if return_heads:
            bin_logits = self.bin_head(self.dropout(pooled))
            return {
                "sub_logits": sub_logits,
                "binary_logits": bin_logits,
                "pooled": pooled,
            }
        return sub_logits

    # ------------------------------------------------------------------
    @torch.no_grad()
    def parameter_summary(self) -> str:
        n = sum(p.numel() for p in self.parameters())
        n_tr = sum(p.numel() for p in self.parameters() if p.requires_grad)
        groups: "OrderedDict[str, int]" = OrderedDict()
        for n_, p in self.named_parameters():
            g = ".".join(n_.split(".")[:2])
            groups[g] = groups.get(g, 0) + p.numel()
        lines = [f"VimHybrid: {n/1e6:.3f}M total ({n_tr/1e6:.3f}M trainable)"]
        for g, v in sorted(groups.items(), key=lambda kv: -kv[1]):
            lines.append(f"  {g:30s} {v/1e3:8.1f}k")
        return "\n".join(lines)

