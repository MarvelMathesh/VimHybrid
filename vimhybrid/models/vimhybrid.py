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
                 return_features: bool = False,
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
                drop_path=drop_path, num_directions=num_scan_directions,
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

    @torch.no_grad()
    def extract_ood_features(self, x: torch.Tensor) -> dict:
        """Extract multi-layer features for OOD detection.

        Runs the full forward pass while collecting intermediate
        representations from each CDSF block: gate weights, per-direction
        scan outputs, and layer-wise pooled features.

        Returns dict with:
            "pooled": [B, dim] — standard GeM-pooled features
            "logits": [B, num_classes] — classification logits
            "gate_stats": [B, n_layers * n_dirs] — mean gate per direction per layer
            "gate_entropy": [B, n_layers] — Shannon entropy of gate weights per layer
            "layer_pools": [B, n_layers * dim] — GeM pool of each layer's fused output
            "ood_vector": [B, ood_dim] — concatenated OOD feature vector
        """
        # Backbone + FPN
        f_stem, f_s1, f_s2 = self.backbone(x)
        feat = self.proj(f_s2) + self.s1_down(self.s1_proj(f_s1))
        pe = F.interpolate(self.pos_embed, size=feat.shape[-2:],
                           mode="bilinear", align_corners=False)
        feat = feat + pe
        B, C, H, W = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)

        # Pass through CDSF blocks with intermediates
        all_gates = []
        all_layer_pools = []
        for block in self.ssm_blocks:
            tokens, intermediates = block(tokens, return_intermediates=True)
            gate_w = intermediates["gate_weights"]     # [B, L, n_dirs]
            fused = intermediates["fused"]              # [B, L, D]

            # Gate statistics: mean gate weight per direction
            all_gates.append(gate_w.mean(dim=1))        # [B, n_dirs]

            # Layer-wise pooled features
            layer_pool = self.pool(self.norm(fused))    # [B, dim]
            all_layer_pools.append(layer_pool)

        # Final pooled features + logits
        final_pooled = self.pool(self.norm(tokens))     # [B, dim]
        logits = self.head(final_pooled)                 # [B, num_classes]

        # Gate stats: [B, n_layers * n_dirs]
        gate_stats = torch.cat(all_gates, dim=1)

        # Gate entropy per layer: H = -sum(p * log(p))
        gate_entropies = []
        for g in all_gates:
            g_clamped = g.clamp(min=1e-7, max=1.0 - 1e-7)
            entropy = -(g_clamped * torch.log(g_clamped)).sum(dim=-1)  # [B]
            gate_entropies.append(entropy.unsqueeze(1))
        gate_entropy = torch.cat(gate_entropies, dim=1)  # [B, n_layers]

        # Layer pools: [B, n_layers * dim]
        layer_pools = torch.cat(all_layer_pools, dim=1)

        # Concatenated OOD vector
        ood_vector = torch.cat([final_pooled, gate_stats, gate_entropy, layer_pools], dim=1)

        return {
            "pooled": final_pooled,
            "logits": logits,
            "gate_stats": gate_stats,
            "gate_entropy": gate_entropy,
            "layer_pools": layer_pools,
            "ood_vector": ood_vector,
        }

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
