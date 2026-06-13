"""State Space Model modules: Cross-Directional SSM Fusion with Mamba3.

Core contribution: the Cross-Directional SSM Fusion (CDSF) block performs
directional selective scans via Mamba3 and fuses them via a learnable
directional gate.

IMPORTANT: Mamba3 has its own built-in data-dependent rotary embedding.
No external positional encoding (e.g. RoPE2D) should be applied before Mamba3.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from mamba_ssm import Mamba3

from .backbone import DropPath


# ---------------------------------------------------------------------------
# Cross-Directional SSM Fusion Block (CDSF)
# ---------------------------------------------------------------------------
class CrossDirectionalSSMBlock(nn.Module):
    """Cross-Directional SSM Fusion (CDSF) block.

    Performs directional selective scans via Mamba3 and fuses them via a
    learnable directional gate:
        gate_i = sigmoid(Linear(LayerNorm(x)))
        out = sum_i gate_i * scan_i

    Mamba3 handles its own positional encoding internally via data-dependent
    rotary embeddings. No external positional encoding is applied.

    Args:
        dim: Model dimension.
        num_directions: 2 (H-fwd + H-bwd) or 4 (H-fwd, H-bwd, V-fwd, V-bwd).
    """

    def __init__(self, dim: int, d_state: int = 32, expand: int = 2,
                 headdim: int = 32, drop_path: float = 0.1,
                 rope_fraction: float = 0.5, use_outproj_norm: bool = True,
                 num_directions: int = 2):
        super().__init__()
        assert num_directions in (2, 4)
        self.num_directions = num_directions

        self.norm = nn.LayerNorm(dim)

        kw = dict(d_model=dim, d_state=d_state, expand=expand, headdim=headdim,
                  is_mimo=False, rope_fraction=rope_fraction,
                  is_outproj_norm=use_outproj_norm)
        self.ssm_scans = nn.ModuleList([Mamba3(**kw) for _ in range(num_directions)])

        # Learnable directional gate
        self.gate_norm = nn.LayerNorm(dim)
        self.gate_proj = nn.Linear(dim, num_directions)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)

        self.drop_path = DropPath(drop_path)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-3))

    def _scan_horizontal(self, ssm: nn.Module, x: torch.Tensor,
                         reverse: bool = False) -> torch.Tensor:
        if reverse:
            x = x.flip(1)
        y = ssm(x)
        if reverse:
            y = y.flip(1)
        return y

    def _scan_vertical(self, ssm: nn.Module, x: torch.Tensor,
                       B: int, H: int, W: int, D: int,
                       reverse: bool = False) -> torch.Tensor:
        x_2d = x.view(B, H, W, D).transpose(1, 2).reshape(B, H * W, D)
        if reverse:
            x_2d = x_2d.flip(1)
        y = ssm(x_2d)
        if reverse:
            y = y.flip(1)
        y = y.view(B, W, H, D).transpose(1, 2).reshape(B, H * W, D)
        return y

    def forward(self, x: torch.Tensor,
                return_intermediates: bool = False
                ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        """Forward pass.

        Args:
            x: Input tensor [B, L, D].
            return_intermediates: If True, also return gate weights and
                per-direction scan outputs for OOD analysis.

        Returns:
            If return_intermediates=False: output tensor [B, L, D].
            If return_intermediates=True: (output, intermediates_dict).
        """
        B, L, D = x.shape
        H = int(round(math.sqrt(L)))
        W = L // H
        assert H * W == L

        x_norm = self.norm(x)

        # Directional gate weights
        gate_weights = torch.sigmoid(self.gate_proj(self.gate_norm(x)))

        # Directional scans — Mamba3 applies its own data-dependent RoPE
        scan_outputs = [
            self._scan_horizontal(self.ssm_scans[0], x_norm, reverse=False),
            self._scan_horizontal(self.ssm_scans[1], x_norm, reverse=True),
        ]
        if self.num_directions == 4:
            scan_outputs.append(self._scan_vertical(self.ssm_scans[2], x_norm, B, H, W, D, reverse=False))
            scan_outputs.append(self._scan_vertical(self.ssm_scans[3], x_norm, B, H, W, D, reverse=True))

        # Gated fusion
        fused = torch.zeros_like(x_norm)
        for i, scan_out in enumerate(scan_outputs):
            fused = fused + gate_weights[..., i:i + 1] * scan_out

        out = x + self.drop_path(self.gamma * fused)

        if return_intermediates:
            intermediates = {
                "gate_weights": gate_weights,       # [B, L, num_dir]
                "scan_outputs": scan_outputs,        # list of [B, L, D]
                "fused": fused,                      # [B, L, D] (pre-residual)
            }
            return out, intermediates

        return out
