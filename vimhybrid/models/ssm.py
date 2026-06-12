"""State Space Model modules: Cross-Directional SSM Fusion, RoPE2D, RefSSM.

Core contribution: the Cross-Directional SSM Fusion (CDSF) block performs
directional selective scans and fuses them via a learnable directional gate.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import DropPath

# ---------------------------------------------------------------------------
# Mamba3 import (Triton kernel, optional)
# ---------------------------------------------------------------------------
try:
    from mamba_ssm import Mamba3
    MAMBA3_OK = True
except ImportError:
    MAMBA3_OK = False


# ---------------------------------------------------------------------------
# Reference pure-PyTorch SSM (fallback when Triton unavailable)
# ---------------------------------------------------------------------------
class RefSSM(nn.Module):
    """Pure-PyTorch Mamba3-compatible SSM fallback.

    Implements selective scan with gated input, 1D causal convolution,
    data-dependent A/B/C projections, and multi-head state space recurrence.
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, headdim: int = 32, **kw):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.d_inner = expand * d_model
        assert self.d_inner % headdim == 0
        self.headdim = headdim
        self.nheads = self.d_inner // headdim
        self.dt_rank = max(1, d_model // 16)

        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv,
                                padding=d_conv - 1, groups=self.d_inner)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * self.d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.D._no_weight_decay = True
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        with torch.no_grad():
            dt = torch.exp(torch.rand(self.d_inner) *
                           (math.log(0.1) - math.log(0.001)) + math.log(0.001))
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        zx = self.in_proj(x)
        z, x = zx.chunk(2, dim=-1)
        x = x.transpose(1, 2)
        u = self.act(self.conv1d(x)[..., :L])
        x = u.transpose(1, 2)

        x_dbl = self.x_proj(x)
        dt, Bp, Cp = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log.float())

        h = x.view(B, L, self.nheads, self.headdim)
        dB = dt.unsqueeze(-1) * Bp.unsqueeze(-2)
        state = h.new_zeros(B, self.nheads, self.headdim, self.d_state)
        ys = []
        for t in range(L):
            dA_t = torch.exp(dt[:, t].view(B, self.nheads, self.headdim, 1) *
                             A.view(self.nheads, self.headdim, self.d_state))
            dB_t = dB[:, t].view(B, self.nheads, self.headdim, self.d_state) * \
                   x[:, t].view(B, self.nheads, self.headdim, 1)
            state = state * dA_t + dB_t
            ys.append((state * Cp[:, t].view(B, 1, 1, self.d_state)).sum(-1))

        y_ssm = torch.stack(ys, dim=1).reshape(B, L, self.d_inner)
        y = (y_ssm + self.D * x) * self.act(z)
        return self.out_proj(y)


# ---------------------------------------------------------------------------
# 2D Rotary Position Embedding
# ---------------------------------------------------------------------------
class RoPE2D(nn.Module):
    """2D Rotary Position Embedding for flattened image token sequences."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim // 2, 2).float() / (dim // 2)))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, L, D = x.shape
        device, dtype = x.device, x.dtype
        y_coords = torch.arange(H, device=device, dtype=torch.float32)
        x_coords = torch.arange(W, device=device, dtype=torch.float32)
        sinusoid_y = torch.ger(y_coords, self.inv_freq)
        sinusoid_x = torch.ger(x_coords, self.inv_freq)
        sin_y = sinusoid_y.unsqueeze(1).repeat(1, W, 1).view(L, -1)
        sin_x = sinusoid_x.unsqueeze(0).repeat(H, 1, 1).view(L, -1)
        emb = torch.cat([sin_y, sin_x], dim=-1)
        cos_emb = torch.cos(emb).repeat(1, 2).to(dtype)
        sin_emb = torch.sin(emb).repeat(1, 2).to(dtype)
        x_rot = torch.cat([-x[..., D // 2:], x[..., :D // 2]], dim=-1)
        return x * cos_emb.unsqueeze(0) + x_rot * sin_emb.unsqueeze(0)


# ---------------------------------------------------------------------------
# Cross-Directional SSM Fusion Block (CDSF)
# ---------------------------------------------------------------------------
class CrossDirectionalSSMBlock(nn.Module):
    """Cross-Directional SSM Fusion (CDSF) block.

    Performs directional selective scans and fuses them via a learnable
    directional gate:
        gate_i = sigmoid(Linear(LayerNorm(x)))
        out = sum_i gate_i * scan_i

    Args:
        dim: Model dimension.
        num_directions: 2 (H-fwd + H-bwd) or 4 (H-fwd, H-bwd, V-fwd, V-bwd).
    """

    def __init__(self, dim: int, d_state: int = 32, expand: int = 2,
                 headdim: int = 32, drop_path: float = 0.1,
                 rope_fraction: float = 0.5, use_outproj_norm: bool = True,
                 use_mamba3: bool = True, num_directions: int = 2):
        super().__init__()
        assert num_directions in (2, 4)
        self.num_directions = num_directions

        self.norm = nn.LayerNorm(dim)
        self.rope2d = RoPE2D(dim)
        self.use_mamba3 = use_mamba3 and MAMBA3_OK

        ssm_list = nn.ModuleList()
        for _ in range(num_directions):
            if self.use_mamba3:
                kw = dict(d_model=dim, d_state=d_state, expand=expand, headdim=headdim,
                          is_mimo=False, rope_fraction=rope_fraction,
                          is_outproj_norm=use_outproj_norm)
                ssm_list.append(Mamba3(**kw))
            else:
                kw = dict(d_state=d_state, expand=expand, headdim=headdim)
                ssm_list.append(RefSSM(dim, **kw))
        self.ssm_scans = ssm_list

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        H = int(round(math.sqrt(L)))
        W = L // H
        assert H * W == L

        x_norm = self.norm(x)
        x_rope = self.rope2d(x_norm, H, W)

        # Directional gate weights
        gate_logits = self.gate_proj(self.gate_norm(x))
        gate_weights = torch.sigmoid(gate_logits)

        # Directional scans
        scan_outputs = []
        scan_outputs.append(self._scan_horizontal(self.ssm_scans[0], x_rope, reverse=False))
        scan_outputs.append(self._scan_horizontal(self.ssm_scans[1], x_rope, reverse=True))

        if self.num_directions == 4:
            scan_outputs.append(self._scan_vertical(self.ssm_scans[2], x_rope, B, H, W, D, reverse=False))
            scan_outputs.append(self._scan_vertical(self.ssm_scans[3], x_rope, B, H, W, D, reverse=True))

        # Gated fusion
        fused = torch.zeros_like(x_rope)
        for i, scan_out in enumerate(scan_outputs):
            fused = fused + gate_weights[..., i:i + 1] * scan_out

        return x + self.drop_path(self.gamma * fused)
