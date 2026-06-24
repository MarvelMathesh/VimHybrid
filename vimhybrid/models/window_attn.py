"""Windowed local self-attention layer.

Applies multi-head self-attention inside non-overlapping spatial windows
as a pre-processing stage before sequential modeling.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class WindowedLocalAttention(nn.Module):
    """Multi-head self-attention inside local windows with no positional bias.

    Operates on a flat token sequence [B, L, D] where L = grid*grid.
    We reshape to [B, grid, grid, D], pad to a multiple of `window`,
    unfold into windows, do scaled dot-product attention, fold back.
    """

    def __init__(self, dim: int, grid_size: int, window: int = 3, num_heads: int = 4):
        super().__init__()
        if grid_size % window == 0:
            self.grid_padded = grid_size
        else:
            self.grid_padded = (grid_size // window + 1) * window
        self.grid = grid_size
        self.window = window
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert dim == self.head_dim * num_heads, "dim must be divisible by num_heads"
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, L, D]"""
        B, L, D = x.shape
        H = W = self.grid
        hp = self.grid_padded
        # Reshape to grid
        y = x.view(B, H, W, D)
        if hp != H:
            pad = hp - H
            y = F.pad(y, (0, 0, 0, pad, 0, pad))  # pad H and W
        # [B, hp, hp, D] -> [B, hp/w, hp/w, w, w, D]
        w = self.window
        gh = hp // w
        y = y.view(B, gh, w, gh, w, D).permute(0, 1, 3, 2, 4, 5).contiguous()
        # windows last: shape [B, gh*gh, w*w, D]
        y = y.view(B, gh * gh, w * w, D)
        T = w * w  # tokens per window
        # QKV
        qkv = self.qkv(y)  # [B, gh*gh, T, 3*D]
        q, k, v = qkv.chunk(3, dim=-1)
        # Multi-head
        q = q.view(B, gh * gh, T, self.num_heads, self.head_dim).transpose(2, 3)
        k = k.view(B, gh * gh, T, self.num_heads, self.head_dim).transpose(2, 3)
        v = v.view(B, gh * gh, T, self.num_heads, self.head_dim).transpose(2, 3)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = attn.softmax(dim=-1)
        out = attn @ v  # [B, gh*gh, n_heads, T, head_dim]
        out = out.transpose(2, 3).contiguous().view(B, gh * gh, T, D)
        out = self.proj(out)
        # Fold back: [B, gh, gh, w, w, D] -> [B, hp, hp, D]
        out = out.view(B, gh, gh, w, w, D).permute(0, 1, 3, 2, 4, 5).contiguous()
        out = out.view(B, hp, hp, D)
        if hp != H:
            out = out[:, :H, :W, :]
        out = out.view(B, L, D)
        return out
