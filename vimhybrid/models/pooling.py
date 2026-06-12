"""GeM (Generalized Mean) Pooling.

GeM pooling (Radenovic et al., 2019) with a learnable power parameter p:
    GeM(x) = (mean(x^p))^(1/p)
When p=1 this is GAP; when p->inf this approaches GMP.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class GeMPooling(nn.Module):
    """Generalized Mean (GeM) Pooling over the sequence dimension.

    Args:
        p: Initial power parameter (default 3.0, learnable).
        eps: Small constant for numerical stability.
        learnable: Whether p is a learnable parameter.
    """

    def __init__(self, p: float = 3.0, eps: float = 1e-6, learnable: bool = True):
        super().__init__()
        self.eps = eps
        if learnable:
            self.p = nn.Parameter(torch.ones(1) * p)
        else:
            self.register_buffer("p", torch.ones(1) * p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, L, D] -> [B, D]"""
        x_clamped = x.clamp(min=self.eps)
        x_pow = x_clamped.pow(self.p)
        x_mean = x_pow.mean(dim=1)
        return x_mean.pow(1.0 / self.p)

    def extra_repr(self) -> str:
        return f"p={self.p.item():.2f}, learnable={isinstance(self.p, nn.Parameter)}"
