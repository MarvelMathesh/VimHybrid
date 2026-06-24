"""VimHybridSSMBlock: Configurable state-space model (SSM) stack using Mamba-3.

Integrates multiple serialization orders and multidirectional scan patterns:
- Directional scans (horizontal and vertical scan directions)
- Re-ordering methods (row-major, serpentine, hilbert, z-order)
- Custom state dimension (d_state)
- Optional directional gating to dynamically fuse scan paths
- Local window self-attention prior to state-space operations

Composes 1D sequence transfers with multi-directional projections for
spatial modeling.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mamba_ssm import Mamba3

from .backbone import DropPath
from .serialization import (
    apply_serialization, compute_serialization, compute_serialization_inv,
    invert_serialization,
)
from .window_attn import WindowedLocalAttention


class VimHybridSSMBlock(nn.Module):
    """Single-configurable SSM block.

    Forward signature:
        x_token: [B, L, D]
    where L = final_grid**2.

    Returns:
        [B, L, D]
    """

    def __init__(
        self,
        final_grid: int,
        dim: int,
        d_state: int = 32,
        expand: int = 2,
        head_dim: int = 32,
        rope_fraction: float = 0.5,
        use_outproj_norm: bool = True,
        num_scan_directions: int = 2,
        serialization: str = "row_major",
        use_gate: bool = True,
        gate_init: str = "zeros",
        gate_warmup_epochs: int = 0,
        pre_ssm_window_attn: bool = False,
        pre_ssm_window: int = 3,
        drop_path: float = 0.0,
        norm_kind: str = "pre_ln",
    ):
        super().__init__()
        assert num_scan_directions in (2, 4)
        assert rope_fraction in (0.5, 1.0)
        assert serialization in ("row_major", "serpentine", "hilbert", "z_order")
        self.final_grid = final_grid
        self.num_scan_directions = num_scan_directions
        self.serialization = serialization
        self.use_gate = use_gate
        self.gate_warmup_epochs = gate_warmup_epochs

        self.norm_kind = norm_kind
        if norm_kind == "sandwich_ln":
            self.norm_pre = nn.LayerNorm(dim)
            self.norm_post = nn.LayerNorm(dim)
        else:
            self.norm_pre = nn.LayerNorm(dim)
            self.norm_post = None

        # Optional local window self-attention
        if pre_ssm_window_attn:
            self.local_attn = WindowedLocalAttention(
                dim, grid_size=final_grid, window=pre_ssm_window,
            )
        else:
            self.local_attn = None

        # Mamba-3 instances per scan direction
        kw = dict(
            d_model=dim, d_state=d_state, expand=expand,
            headdim=head_dim, is_mimo=False,
            rope_fraction=rope_fraction, is_outproj_norm=use_outproj_norm,
        )
        # Slight randomness in init avoids redundancy if we use same Mamba3
        self.scan_h_fwd = Mamba3(**kw)
        self.scan_h_bwd = Mamba3(**kw)
        if num_scan_directions == 4:
            self.scan_v_fwd = Mamba3(**kw)
            self.scan_v_bwd = Mamba3(**kw)

        # Learnable directional gate
        if use_gate:
            self.gate_proj = nn.Linear(dim, num_scan_directions)
            if gate_init == "zeros":
                nn.init.zeros_(self.gate_proj.weight)
                nn.init.zeros_(self.gate_proj.bias)
            else:
                nn.init.normal_(self.gate_proj.weight, std=0.02)
                nn.init.zeros_(self.gate_proj.bias)
        else:
            self.gate_proj = None

        self.drop_path = DropPath(drop_path)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-3))

        # Serialization permutation (cached)
        self._register_perm_buffers()

    def _register_perm_buffers(self) -> None:
        perm = compute_serialization(self.final_grid, self.serialization)
        inv = compute_serialization_inv(self.final_grid, self.serialization)
        self.register_buffer("_perm", perm, persistent=False)
        self.register_buffer("_inv_perm", inv, persistent=False)

    # ------------------------------------------------------------------
    # Scan helpers
    # ------------------------------------------------------------------
    def _scan_dir(self, m: nn.Module, x_flat: torch.Tensor, reverse: bool) -> torch.Tensor:
        if reverse:
            y = m(x_flat.flip(1)).flip(1)
        else:
            y = m(x_flat)
        return y

    def _scan_vertical(
        self, m: nn.Module, x_flat: torch.Tensor, reverse: bool,
        B: int, H: int, W: int, D: int,
    ) -> torch.Tensor:
        x_2d = x_flat.view(B, H, W, D).transpose(1, 2).reshape(B, H * W, D)
        x_2d = apply_serialization(x_2d, self._permutation(self.serialization, H))
        if reverse:
            x_2d = x_2d.flip(1)
        y = m(x_2d)
        if reverse:
            y = y.flip(1)
        y = invert_serialization(y, self._inv_permutation(self.serialization, H))
        y = y.view(B, W, H, D).transpose(1, 2).reshape(B, H * W, D)
        return y

    @staticmethod
    def _permutation(ser: str, grid: int):
        return compute_serialization(grid, ser)

    @staticmethod
    def _inv_permutation(ser: str, grid: int):
        return compute_serialization_inv(grid, ser)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor, epoch: int = 0,
                return_intermediates: bool = False):
        """Args:
            x: [B, L, D]
            epoch: current epoch (used for gate warm-up)
        """
        B, L, D = x.shape
        H = W = self.final_grid
        assert H * W == L, f"Got L={L}, expected {H*W}"

        x_in = x

        # ---- Local window self-attention ----
        if self.local_attn is not None:
            x_in = x_in + self.local_attn(self.norm_pre(x_in) if self.norm_kind == "post_ln" else x_in)

        # ---- main norm ----
        if self.norm_kind == "pre_ln":
            x_norm = self.norm_pre(x_in)
        elif self.norm_kind == "post_ln":
            x_norm = x_in
        else:  # sandwich_ln, we already LN'd pre
            x_norm = self.norm_pre(x_in)

        # ---- serialization ----
        x_ser = apply_serialization(x_norm, self._permutation(self.serialization, H))
        x_ser_inv = invert_serialization  # alias

        # ---- scans ----
        scan_outputs = [self._scan_dir(self.scan_h_fwd, x_ser, reverse=False)]
        scan_outputs.append(self._scan_dir(self.scan_h_bwd, x_ser, reverse=True))
        if self.num_scan_directions == 4:
            scan_outputs.append(self._scan_vertical(self.scan_v_fwd, x_norm, False, B, H, W, D))
            scan_outputs.append(self._scan_vertical(self.scan_v_bwd, x_norm, True, B, H, W, D))

        # If serialised scans were used, we already get serialized-output;
        # for 4-dir, the vertical scans used x_norm (non-serialized)
        # so we need to bring everything back to the row-major grid
        # before fusion.
        scan_outputs_unser = []
        for i, s in enumerate(scan_outputs):
            if i < 2:  # horizontal scans on serialized input
                s = invert_serialization(s, self._inv_permutation(self.serialization, H))
            scan_outputs_unser.append(s)
        scan_outputs = scan_outputs_unser

        # ---- fusion ----
        stacked = torch.stack(scan_outputs, dim=-1)  # [B, L, D, n_dirs]
        if self.use_gate:
            if self.gate_warmup_epochs > 0 and epoch < self.gate_warmup_epochs:
                # Average during warmup so the gate doesn't punish non-dominant dirs
                fused = stacked.mean(dim=-1)
            else:
                gate_w = torch.sigmoid(self.gate_proj(x_norm))  # [B, L, n_dirs]
                # gate_w: [B, L, n_dirs] -> [B, L, 1, n_dirs] to broadcast over D
                fused = (gate_w.unsqueeze(-2) * stacked).sum(dim=-1)
        else:
            fused = stacked.mean(dim=-1)

        # ---- residual + drop_path + gamma scaling ----
        out = x + self.drop_path(self.gamma * fused)

        if self.norm_kind == "post_ln":
            out = self.norm_pre(out)
        elif self.norm_kind == "sandwich_ln":
            out = self.norm_post(out)

        return out


# ---------------------------------------------------------------------------
# Stack of SSM blocks
# ---------------------------------------------------------------------------
class VimHybridSSMStack(nn.Module):
    def __init__(self, *, num_blocks: int, **block_kwargs):
        super().__init__()
        self.blocks = nn.ModuleList([VimHybridSSMBlock(**block_kwargs) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor, epoch: int = 0) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x, epoch=epoch)
        return x


# ---------------------------------------------------------------------------
# Backward-compat shim for legacy checkpoint loading
# ---------------------------------------------------------------------------
CrossDirectionalSSMBlock = None  # placeholder; importable for old ckpts
