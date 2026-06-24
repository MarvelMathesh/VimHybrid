"""Pooling layers for feature aggregation.

Provides pooling operators for aggregating token representations:
- GeM: Generalized Mean Pooling with learnable scale parameter.
- Mean: Average pooling over spatial tokens.
- Max: Maximum value selection over tokens.
- Attention: Multi-head query-based attention pooling.
- CLS-GeM: Learned classification token concatenation with GeM pooling.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GeMPool(nn.Module):
    def __init__(self, p: float = 3.0, learnable: bool = True, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        if learnable:
            self.p = nn.Parameter(torch.ones(1) * p)
        else:
            self.register_buffer("p", torch.ones(1) * p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D]
        x = x.clamp(min=self.eps)
        return (x.pow(self.p).mean(dim=1)).pow(1.0 / self.p)

    def extra_repr(self) -> str:
        return f"p={float(self.p):.2f}"


class AttentionPool(nn.Module):
    """Single learned query attends to all tokens; output is query state.

    Generalized mean of `softmax(Q K^T / sqrt(d)) V` over heads.
    """

    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert dim == self.head_dim * num_heads
        self.q = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.kv = nn.Linear(dim, dim * 2, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        H = self.num_heads
        q = self.q.expand(B, -1, -1)  # [B, 1, D]
        kv = self.kv(x)  # [B, L, 2D]
        k, v = kv.chunk(2, dim=-1)
        q = q.view(B, 1, H, self.head_dim).transpose(1, 2)  # [B, H, 1, d]
        k = k.view(B, L, H, self.head_dim).transpose(1, 2)
        v = v.view(B, L, H, self.head_dim).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, 1, D)
        out = self.proj(out).squeeze(1)
        return self.norm(out)


class CLSGeMPool(nn.Module):
    """Concatenation of a learned CLS-token pool with GeM pool.

    Adds D parameters for the CLS token (small).
    """

    def __init__(self, dim: int, gem_p: float = 3.0):
        super().__init__()
        self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.gem = GeMPool(p=gem_p, learnable=True)
        self.norm = nn.LayerNorm(dim * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        cls = self.cls.expand(B, -1, -1)  # [B, 1, D]
        x = torch.cat([x, cls], dim=1)
        gem = self.gem(x)
        return self.norm(torch.cat([gem, gem], dim=-1))  # 2D, but normalized

    @property
    def out_dim(self) -> int:
        return self.cls.shape[-1] * 2


def build_pool(mode: str, dim: int, gem_p: float = 3.0) -> nn.Module:
    if mode == "gem":
        return GeMPool(p=gem_p, learnable=True)
    if mode == "mean":
        return lambda x: x.mean(dim=1)  # ad-hoc
    if mode == "max":
        return lambda x: x.max(dim=1).values
    if mode == "attention":
        return AttentionPool(dim=dim, num_heads=4)
    if mode == "cls_gem":
        return CLSGeMPool(dim=dim, gem_p=gem_p)
    raise ValueError(f"Unknown pool mode {mode}")


PoolHead = GeMPool  # legacy alias
